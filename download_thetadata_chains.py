"""Download historical intraday option chains from ThetaData for HistoricalChainFileAdapter."""

from __future__ import annotations

import argparse
import math
import os
import time as pytime
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from dotenv import load_dotenv

_SQRT_2PI = math.sqrt(2.0 * math.pi)
_DEFAULT_RATE = 0.045
_DEFAULT_DIVIDEND_YIELD = 0.013


def _format_occ_symbol(underlying: str, expiration: date, right: str, strike: float) -> str:
    root = underlying.strip().upper()[:6].ljust(6)
    strike_mills = int(round(strike * 1000.0))
    return f"{root}{expiration:%y%m%d}{right}{strike_mills:08d}"


def _vectorized_bs_gamma(
    spot: np.ndarray,
    strike: np.ndarray,
    t_years: np.ndarray,
    iv: np.ndarray,
    *,
    rate: float = _DEFAULT_RATE,
    dividend_yield: float = _DEFAULT_DIVIDEND_YIELD,
) -> np.ndarray:
    """Compute European BS gamma matching ``rth_backtest.options.pricing.bs_greeks``."""
    gamma = np.zeros_like(spot, dtype=float)
    valid = (spot > 0.0) & (strike > 0.0) & (t_years > 1e-12) & (iv > 1e-12)
    if not np.any(valid):
        return gamma

    s_v = spot[valid]
    k_v = strike[valid]
    t_v = t_years[valid]
    iv_v = iv[valid]

    sqrt_t = np.sqrt(t_v)
    vol_sqrt_t = iv_v * sqrt_t
    d1 = (
        np.log(s_v / k_v) + (rate - dividend_yield + 0.5 * iv_v * iv_v) * t_v
    ) / vol_sqrt_t
    pdf_d1 = np.exp(-0.5 * d1 * d1) / _SQRT_2PI
    df_q = np.exp(-dividend_yield * t_v)
    gamma[valid] = (df_q * pdf_d1) / (s_v * vol_sqrt_t)
    return gamma


def normalize_thetadata_frame(
    greeks_df: pd.DataFrame,
    *,
    symbol: str,
    oi_df: pd.DataFrame | None = None,
    ohlc_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Normalize ThetaData Greeks + OI + OHLC into ``HistoricalChainFileAdapter`` schema."""
    if greeks_df.empty:
        return pd.DataFrame()

    df = greeks_df.copy()
    right_map = {"CALL": "C", "PUT": "P", "C": "C", "P": "P"}
    df["right"] = df["right"].astype(str).str.strip().str.upper().map(right_map)
    df = df[df["right"].isin(["C", "P"])].copy()
    if df.empty:
        return pd.DataFrame()

    ts_raw = pd.to_datetime(df["timestamp"])
    ts_idx = pd.DatetimeIndex(ts_raw)
    if ts_idx.tz is None:
        ts_idx = ts_idx.tz_localize("America/New_York")
    else:
        ts_idx = ts_idx.tz_convert("America/New_York")
    df["as_of_et"] = ts_idx
    df["trade_date"] = ts_idx.date
    exp_idx = pd.DatetimeIndex(pd.to_datetime(df["expiration"]))
    df["expiration_date"] = exp_idx.date
    df["expiration"] = df["expiration_date"].astype(str)

    df["strike"] = df["strike"].astype(float)
    df["bid"] = np.maximum(0.0, df["bid"].astype(float))
    df["ask"] = np.maximum(df["bid"], df["ask"].astype(float))
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["spot_price"] = df["underlying_price"].astype(float)
    df["iv"] = np.maximum(0.0, df["implied_vol"].astype(float))
    df["delta"] = df["delta"].astype(float)
    df["theta"] = df["theta"].astype(float)
    df["vega"] = df["vega"].astype(float) / 100.0

    # Compute time-to-expiry in calendar years to 16:00 ET on expiration date
    exp_close_idx = pd.DatetimeIndex(
        pd.to_datetime(df["expiration_date"].astype(str) + " 16:00:00")
    ).tz_localize("America/New_York")
    delta_idx = pd.TimedeltaIndex(exp_close_idx - ts_idx)
    secs_to_exp = delta_idx.total_seconds().to_numpy(dtype=float)
    t_years = np.maximum(0.0, secs_to_exp / (365.0 * 86400.0))
    df["gamma"] = _vectorized_bs_gamma(
        np.asarray(df["spot_price"], dtype=float),
        np.asarray(df["strike"], dtype=float),
        t_years,
        np.asarray(df["iv"], dtype=float),
    )

    if oi_df is not None and not oi_df.empty:
        oi_work = oi_df.copy()
        oi_work["right"] = oi_work["right"].astype(str).str.strip().str.upper().map(right_map)
        oi_work["strike"] = oi_work["strike"].astype(float)
        oi_work["trade_date"] = pd.DatetimeIndex(pd.to_datetime(oi_work["timestamp"])).date
        oi_work = oi_work.drop_duplicates(subset=["strike", "right", "trade_date"], keep="last")
        df = df.merge(
            oi_work[["strike", "right", "trade_date", "open_interest"]],
            on=["strike", "right", "trade_date"],
            how="left",
        )
        df["open_interest"] = df["open_interest"].fillna(0).astype(int)
    else:
        df["open_interest"] = 0

    if ohlc_df is not None and not ohlc_df.empty:
        vol_work = ohlc_df.copy()
        vol_work["right"] = vol_work["right"].astype(str).str.strip().str.upper().map(right_map)
        vol_work["strike"] = vol_work["strike"].astype(float)
        vol_idx = pd.DatetimeIndex(pd.to_datetime(vol_work["timestamp"]))
        if vol_idx.tz is None:
            vol_idx = vol_idx.tz_localize("America/New_York")
        else:
            vol_idx = vol_idx.tz_convert("America/New_York")
        vol_work["as_of_et"] = vol_idx
        vol_work = vol_work.drop_duplicates(subset=["strike", "right", "as_of_et"], keep="last")
        df = df.merge(
            vol_work[["strike", "right", "as_of_et", "volume"]],
            on=["strike", "right", "as_of_et"],
            how="left",
        )
        df["volume"] = df["volume"].fillna(0).astype(int)
    else:
        df["volume"] = 0

    sym = symbol.strip().upper()
    df["underlying"] = sym
    df["option_symbol"] = [
        _format_occ_symbol(sym, exp_d, r_val, k_val)
        for exp_d, r_val, k_val in zip(
            df["expiration_date"], df["right"], df["strike"], strict=True
        )
    ]

    cols = [
        "as_of_et",
        "underlying",
        "spot_price",
        "option_symbol",
        "expiration",
        "right",
        "strike",
        "bid",
        "ask",
        "mid",
        "iv",
        "delta",
        "gamma",
        "theta",
        "vega",
        "open_interest",
        "volume",
    ]
    out_df = cast(pd.DataFrame, df[cols])
    return out_df.sort_values(by=["as_of_et", "expiration", "strike", "right"]).reset_index(
        drop=True
    )


def _with_retry(fn: Any, *, retries: int = 4, base_delay: float = 2.0) -> Any:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= retries:
                raise
            pytime.sleep(base_delay * (2**attempt))
    if last_exc is not None:
        raise last_exc
    return None


def _redact_secret(text: str, secret: str) -> str:
    """Replace occurrences of a non-empty secret string with ``<REDACTED>``."""
    return text.replace(secret, "<REDACTED>") if secret else text


def _download_single_expiration(
    *,
    client: Any,
    symbol: str,
    expiration: date,
    win_start: date,
    win_end: date,
    interval: str,
    strike_range: int,
    include_ohlc: bool,
    cache_path: Path,
    api_key: str = "",
) -> tuple[date, int, str | None]:
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return (expiration, -1, None)

    try:
        greeks_df = cast(
            pd.DataFrame,
            _with_retry(
                lambda: client.option_history_greeks_first_order(
                    symbol=symbol,
                    expiration=expiration,
                    start_date=win_start,
                    end_date=win_end,
                    interval=interval,
                    strike_range=strike_range,
                    start_time=time(9, 30, 0),
                    end_time=time(16, 0, 0),
                )
            ),
        )
        if greeks_df.empty:
            return (expiration, 0, None)

        oi_df = cast(
            pd.DataFrame,
            _with_retry(
                lambda: client.option_history_open_interest(
                    symbol=symbol,
                    expiration=expiration,
                    start_date=win_start,
                    end_date=win_end,
                )
            ),
        )

        ohlc_df: pd.DataFrame | None = None
        if include_ohlc:
            ohlc_df = cast(
                pd.DataFrame,
                _with_retry(
                    lambda: client.option_history_ohlc(
                        symbol=symbol,
                        expiration=expiration,
                        start_date=win_start,
                        end_date=win_end,
                        interval=interval,
                    )
                ),
            )

        norm = normalize_thetadata_frame(
            greeks_df,
            symbol=symbol,
            oi_df=oi_df,
            ohlc_df=ohlc_df,
        )
        if norm.empty:
            return (expiration, 0, None)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        norm.to_parquet(cache_path, index=False)
        return (expiration, len(norm), None)
    except Exception as exc:
        return (expiration, 0, _redact_secret(str(exc), api_key))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download ThetaData intraday option chains for HistoricalChainFileAdapter."
    )
    parser.add_argument("--symbols", nargs="+", default=["SPY", "QQQ"])
    parser.add_argument("--start-date", type=str, default="2026-06-01")
    parser.add_argument("--end-date", type=str, default="2026-12-17")
    parser.add_argument("--max-dte", type=int, default=14)
    parser.add_argument("--interval", type=str, default="5m")
    parser.add_argument("--strike-range", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-ohlc", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("./data/option_chains"))
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="ThetaData API key (prefer THETADATA_API_KEY in .env/environment over CLI flags).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    api_key = args.api_key or os.environ.get("THETADATA_API_KEY", "").strip()
    if not api_key:
        print("ERROR: Set THETADATA_API_KEY in environment/.env or pass --api-key.")
        return 1

    from thetadata.client import ThetaClient

    start_d = datetime.strptime(args.start_date, "%Y-%m-%d").date()
    end_d = datetime.strptime(args.end_date, "%Y-%m-%d").date()
    max_exp_d = end_d + timedelta(days=int(args.max_dte))

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        client: Any = ThetaClient(api_key=api_key, dataframe_type="pandas")
    except Exception as exc:
        print(f"ERROR: Failed to initialize ThetaClient: {_redact_secret(str(exc), api_key)}")
        return 1

    for raw_sym in args.symbols:
        sym = raw_sym.strip().upper()
        try:
            exps_df = cast(
                pd.DataFrame, _with_retry(lambda s=sym: client.option_list_expirations(symbol=s))
            )
        except Exception as exc:
            print(
                f"ERROR: [{sym}] Failed to list expirations: {_redact_secret(str(exc), api_key)}"
            )
            return 1
        exp_idx = pd.DatetimeIndex(pd.to_datetime(exps_df["expiration"]))
        all_exps = sorted(set(exp_idx.date.tolist()))
        target_exps = [d for d in all_exps if start_d <= d <= max_exp_d]
        print(
            f"[{sym}] {len(target_exps)} expirations in "
            f"[{start_d}..{max_exp_d}] (interval={args.interval}, strike_range={args.strike_range})"
        )

        cache_dir = out_dir / "_cache" / sym
        jobs: list[tuple[date, date, date, Path]] = []
        for exp_d in target_exps:
            w_start = max(start_d, exp_d - timedelta(days=int(args.max_dte)))
            w_end = min(end_d, exp_d)
            if w_start > w_end:
                continue
            jobs.append((exp_d, w_start, w_end, cache_dir / f"{exp_d:%Y-%m-%d}.parquet"))

        done_count = 0
        err_count = 0
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futs = [
                pool.submit(
                    _download_single_expiration,
                    client=client,
                    symbol=sym,
                    expiration=exp_d,
                    win_start=w_start,
                    win_end=w_end,
                    interval=args.interval,
                    strike_range=int(args.strike_range),
                    include_ohlc=not args.skip_ohlc,
                    cache_path=c_path,
                    api_key=api_key,
                )
                for exp_d, w_start, w_end, c_path in jobs
            ]
            for fut in as_completed(futs):
                exp_d, row_cnt, err = fut.result()
                done_count += 1
                if err is not None:
                    err_count += 1
                    print(f"[{sym}] {exp_d} ERROR: {_redact_secret(err, api_key)}")
                elif done_count % 10 == 0 or done_count == len(jobs):
                    status = "cached" if row_cnt == -1 else f"{row_cnt} rows"
                    print(f"[{sym}] {done_count}/{len(jobs)} ({exp_d}: {status})")

        parts: list[pd.DataFrame] = []
        for _, _, _, c_path in jobs:
            if c_path.exists() and c_path.stat().st_size > 0:
                parts.append(pd.read_parquet(c_path))

        if not parts:
            print(f"[{sym}] WARNING: No chain rows downloaded (errors={err_count}).")
            continue

        merged = pd.concat(parts, ignore_index=True)
        merged = merged.sort_values(["as_of_et", "expiration", "strike", "right"]).reset_index(
            drop=True
        )
        final_path = out_dir / f"{sym}_chains.parquet"
        merged.to_parquet(final_path, index=False)
        print(
            f"[{sym}] Saved {len(merged):,} rows -> {final_path} "
            f"(errors={err_count})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
