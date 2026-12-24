"""ThetaData historical OHLCV downloader for equities/ETFs, VIX, and TICK with Schwab priority.

Usage:
    python download_thetadata_ohlcv.py --start-date 2026-06-15 --end-date 2026-12-16
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import os
import random
import re
import time as pytime
import urllib.parse
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from rth_backtest.bar_store import (
    ET_TZ,
    OHLCV_COLUMNS,
    RthBarStore,
    Timeframe,
    clean_ohlcv_bars,
    empty_ohlcv_df,
    is_signed_internal_symbol,
    validate_timeframe,
)

_MAX_CHUNK_DAYS = 28
_EXT_START_TIME = "04:00:00"
_EXT_END_TIME = "20:00:00"
_RTH_START_TIME = "09:30:00"
_RTH_END_TIME = "16:00:00"
_INDEX_START_TIME = "09:30:00"
_INDEX_END_TIME = "16:00:00"
_RTH_OPEN_MINUTES = 9 * 60 + 30
_RTH_CLOSE_MINUTES = 16 * 60

_NON_RETRYABLE_CLASS_NAMES = frozenset(
    {
        "NoDataFoundError",
        "AuthenticationError",
        "InvalidArgumentError",
        "PermissionError",
        "ValueError",
        "TypeError",
    }
)
_NON_RETRYABLE_TOKENS = (
    "NOT_FOUND",
    "NO DATA FOUND",
    "INVALID_ARGUMENT",
    "PERMISSION_DENIED",
    "UNAUTHENTICATED",
    "401 UNAUTHORIZED",
    "403 FORBIDDEN",
)
_TZ_OFFSET_RE = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$", re.IGNORECASE)
_TIMEFRAME_FREQ_MAP: dict[Timeframe, str] = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "1d": "1D",
}

T = TypeVar("T")
RetryCallback = Callable[[Exception, int, float], None]


def _extract_session_uuid(client: Any) -> str:
    """Return ``client.auth_token.session_uuid`` when present as a non-empty string."""
    if client is None:
        return ""
    auth_token = getattr(client, "auth_token", None)
    raw_uuid = getattr(auth_token, "session_uuid", None)
    if not isinstance(raw_uuid, str):
        return ""
    return raw_uuid.strip()


def _percent_encoded_pattern(encoded: str) -> str:
    """Build a quantifier-free regex matching ``encoded`` with case-insensitive ``%XX`` hex."""
    parts: list[str] = []
    i = 0
    n = len(encoded)
    while i < n:
        if (
            encoded[i] == "%"
            and i + 2 < n
            and all(ch in "0123456789abcdefABCDEF" for ch in encoded[i + 1 : i + 3])
        ):
            parts.append("%")
            for hx in encoded[i + 1 : i + 3]:
                if hx.isalpha():
                    parts.append(f"[{hx.lower()}{hx.upper()}]")
                else:
                    parts.append(hx)
            i += 3
        else:
            parts.append(re.escape(encoded[i]))
            i += 1
    return "".join(parts)


def _redact_secret(text: str, secret: str) -> str:
    """Replace raw and URL-encoded occurrences of ``secret`` with ``<REDACTED>``."""
    if not secret:
        return text
    out = text.replace(secret, "<REDACTED>")
    variants = dict.fromkeys(
        (
            urllib.parse.quote(secret, safe=""),
            urllib.parse.quote_plus(secret, safe=""),
        )
    )
    for variant in variants:
        if variant and variant != secret:
            out = re.sub(_percent_encoded_pattern(variant), "<REDACTED>", out)
    return out


def _redact_secrets(text: str, *secrets: str) -> str:
    """Scrub multiple secrets (such as ``api_key`` and ``session_uuid``) from text."""
    out = text
    for sec in secrets:
        if sec:
            out = _redact_secret(out, sec)
    return out


def _is_no_data_error(exc: BaseException) -> bool:
    """Return True if ``exc`` represents a ThetaData NoDataFound / NOT_FOUND response."""
    if any(base.__name__ == "NoDataFoundError" for base in type(exc).__mro__):
        return True
    code_fn = getattr(exc, "code", None)
    if callable(code_fn):
        with contextlib.suppress(Exception):
            if "NOT_FOUND" in str(code_fn()).upper():
                return True
    return False


def _is_permission_denied_error(exc: BaseException) -> bool:
    """Return True if ``exc`` represents a ThetaData PERMISSION_DENIED / 403 error."""
    if any(base.__name__ == "PermissionError" for base in type(exc).__mro__):
        return True
    msg_upper = str(exc).upper()
    if "PERMISSION_DENIED" in msg_upper or "403 FORBIDDEN" in msg_upper:
        return True
    code_fn = getattr(exc, "code", None)
    if callable(code_fn):
        with contextlib.suppress(Exception):
            code_upper = str(code_fn()).upper()
            if "PERMISSION_DENIED" in code_upper or "403" in code_upper:
                return True
    return False


def _is_non_retryable_error(exc: BaseException) -> bool:
    """Return True if ``exc`` should fast-fail without retry."""
    if any(base.__name__ in _NON_RETRYABLE_CLASS_NAMES for base in type(exc).__mro__):
        return True
    msg_upper = str(exc).upper()
    if any(tok in msg_upper for tok in _NON_RETRYABLE_TOKENS):
        return True
    code_fn = getattr(exc, "code", None)
    if callable(code_fn):
        with contextlib.suppress(Exception):
            code_upper = str(code_fn()).upper()
            if any(tok in code_upper for tok in _NON_RETRYABLE_TOKENS):
                return True
    return False


def _with_retry(
    fn: Callable[[], T],
    *,
    retries: int = 4,
    base_delay: float = 2.0,
    on_retry: RetryCallback | None = None,
    jitter_fn: Callable[[float], float] | None = None,
) -> T:
    """Invoke ``fn`` with jittered backoff and fast-fail on non-retryable errors."""
    attempts = max(1, int(retries))
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if _is_non_retryable_error(exc) or attempt + 1 >= attempts:
                raise
            raw_delay = base_delay * (2**attempt)
            delay = (
                float(jitter_fn(raw_delay))
                if jitter_fn is not None
                else random.uniform(0.5 * raw_delay, 1.5 * raw_delay)
            )
            if on_retry is not None:
                on_retry(exc, attempt, delay)
            pytime.sleep(delay)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Retry loop exited unexpectedly without result or exception.")


def iter_date_chunks(
    start_date: date,
    end_date: date,
    *,
    max_days: int = _MAX_CHUNK_DAYS,
) -> list[tuple[date, date]]:
    """Split inclusive ``[start_date, end_date]`` into chunks of at most ``max_days`` days."""
    if start_date > end_date:
        return []
    span = max(1, int(max_days))
    chunks: list[tuple[date, date]] = []
    cur = start_date
    while cur <= end_date:
        chunk_end = min(end_date, cur + timedelta(days=span - 1))
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return chunks


def _series_has_explicit_tz(series: pd.Series) -> bool:
    """Return True when non-null entries carry explicit timezone info or ISO offsets."""
    sample = series.dropna()
    if sample.empty:
        return False
    for val in sample.head(16):
        if isinstance(val, (datetime, pd.Timestamp)):
            if val.tzinfo is not None:
                return True
        elif isinstance(val, str) and _TZ_OFFSET_RE.search(val.strip()):
            return True
    return False


def _parse_theta_timestamps_utc(raw: pd.Series | pd.Index) -> pd.DatetimeIndex:
    """Parse ThetaData timestamp values into UTC ``DatetimeIndex`` (naive assumed ET)."""
    if isinstance(raw, pd.DatetimeIndex):
        if raw.tz is None:
            return raw.tz_localize(ET_TZ, ambiguous=False, nonexistent="shift_forward").tz_convert(
                UTC
            )
        return raw.tz_convert(UTC)

    series = raw if isinstance(raw, pd.Series) else pd.Series(raw)
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return pd.DatetimeIndex(series).tz_convert(UTC)
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return (
            pd.DatetimeIndex(series)
            .tz_localize(ET_TZ, ambiguous=False, nonexistent="shift_forward")
            .tz_convert(UTC)
        )

    if _series_has_explicit_tz(series):
        parsed_utc = pd.to_datetime(series, utc=True, errors="coerce")
        return pd.DatetimeIndex(parsed_utc)

    parsed_naive = pd.to_datetime(series, errors="coerce")
    return (
        pd.DatetimeIndex(parsed_naive)
        .tz_localize(ET_TZ, ambiguous=False, nonexistent="shift_forward")
        .tz_convert(UTC)
    )


def _extract_timestamp_values(df: pd.DataFrame) -> pd.Series | pd.Index | None:
    """Locate timestamp column or ``DatetimeIndex`` in a ThetaData response frame."""
    for col in ("timestamp", "datetime", "as_of_et"):
        if col in df.columns:
            return cast(pd.Series, df[col])
    if isinstance(df.index, pd.DatetimeIndex):
        return df.index
    return None


def _normalize_ohlcv_response(
    df: pd.DataFrame,
    *,
    default_volume: float | None = None,
) -> pd.DataFrame:
    """Normalize a ThetaData OHLC response into UTC-indexed ``OHLCV_COLUMNS``."""
    if df.empty:
        return empty_ohlcv_df(tz=UTC)
    ts_raw = _extract_timestamp_values(df)
    if ts_raw is None:
        return empty_ohlcv_df(tz=UTC)
    price_cols = ("open", "high", "low", "close")
    if not set(price_cols).issubset(df.columns):
        return empty_ohlcv_df(tz=UTC)

    idx_utc = _parse_theta_timestamps_utc(ts_raw)
    data: dict[str, np.ndarray] = {
        col: np.asarray(pd.to_numeric(df[col], errors="coerce"), dtype=float)
        for col in price_cols
    }
    if "volume" in df.columns:
        vol_arr = np.asarray(pd.to_numeric(df["volume"], errors="coerce"), dtype=float)
        if default_volume is not None:
            vol_arr = np.where(np.isfinite(vol_arr), vol_arr, default_volume)
        data["volume"] = vol_arr
    elif default_volume is not None:
        data["volume"] = np.full(len(df), default_volume, dtype=float)
    else:
        return empty_ohlcv_df(tz=UTC)

    out = pd.DataFrame(data, index=idx_utc)
    out = out.loc[out.index.notna()]
    out.index.name = "timestamp"
    return cast(pd.DataFrame, out[list(OHLCV_COLUMNS)])


def _aggregate_index_price_to_ohlcv(price_df: pd.DataFrame, timeframe: Timeframe) -> pd.DataFrame:
    """Causally aggregate ``index_history_price`` ticks to left-labeled RTH OHLC bars."""
    tf = validate_timeframe(timeframe)
    if price_df.empty:
        return empty_ohlcv_df(tz=UTC)
    ts_raw = _extract_timestamp_values(price_df)
    if ts_raw is None:
        return empty_ohlcv_df(tz=UTC)
    price_col: str | None = None
    for candidate in ("price", "close", "last", "value"):
        if candidate in price_df.columns:
            price_col = candidate
            break
    if price_col is None:
        return empty_ohlcv_df(tz=UTC)

    idx_utc = _parse_theta_timestamps_utc(ts_raw)
    prices = np.asarray(pd.to_numeric(price_df[price_col], errors="coerce"), dtype=float)
    ticks = pd.DataFrame({"price": prices}, index=idx_utc)
    ticks = ticks.loc[ticks.index.notna() & np.isfinite(ticks["price"].to_numpy(dtype=float))]
    if ticks.empty:
        return empty_ohlcv_df(tz=UTC)
    ticks = ticks.sort_index(kind="mergesort")

    et_idx = pd.DatetimeIndex(ticks.index).tz_convert(ET_TZ)
    et_minutes = et_idx.hour * 60 + et_idx.minute
    rth_mask = (et_minutes >= _RTH_OPEN_MINUTES) & (et_minutes < _RTH_CLOSE_MINUTES)
    ticks = cast(pd.DataFrame, ticks.loc[rth_mask])
    if ticks.empty:
        return empty_ohlcv_df(tz=UTC)

    freq = _TIMEFRAME_FREQ_MAP[tf]
    buckets = pd.DatetimeIndex(ticks.index).floor(freq)
    agg_df = cast(
        pd.DataFrame,
        ticks["price"]
        .groupby(buckets, sort=True)
        .agg(open="first", high="max", low="min", close="last"),
    )
    agg_df["volume"] = 0.0
    agg_df.index = pd.DatetimeIndex(agg_df.index, tz=UTC)
    agg_df.index.name = "timestamp"
    return cast(pd.DataFrame, agg_df[list(OHLCV_COLUMNS)])


def _merge_and_save_symbol(
    store: RthBarStore,
    symbol: str,
    theta_raw: pd.DataFrame,
    *,
    overwrite: bool = False,
) -> tuple[Path | None, int]:
    """Merge ``theta_raw`` with existing CSV giving priority to existing Schwab rows."""
    allow_signed = is_signed_internal_symbol(symbol)
    theta_df = clean_ohlcv_bars(
        theta_raw,
        timeframe=store.timeframe,
        rth_only=store.rth_only,
        tz=UTC,
        allow_non_positive_prices=allow_signed,
    )
    if theta_df.empty:
        return None, 0

    if overwrite:
        target_df = theta_df
    else:
        existing_df = store.load_symbol(symbol)
        # Put ThetaData first and existing Schwab bars last so ~duplicated(keep="last")
        # preserves existing Schwab rows on timestamp overlap.
        target_df = pd.concat([theta_df, existing_df]) if not existing_df.empty else theta_df

    saved_path = store.save_symbol(symbol, target_df)
    return saved_path, len(theta_df)


def sync_equity_symbol(
    client: Any,
    symbol: str,
    *,
    interval: Timeframe,
    start_date: date,
    end_date: date,
    out_dir: Path,
    rth_only: bool = False,
    venue: str | None = None,
    overwrite: bool = False,
    retries: int = 4,
    base_delay: float = 2.0,
) -> tuple[Path | None, int]:
    """Download equity/ETF OHLCV from ThetaData and merge into ``RthBarStore``."""
    tf = validate_timeframe(interval)
    sym = symbol.strip().upper()
    start_t = _RTH_START_TIME if rth_only else _EXT_START_TIME
    end_t = _RTH_END_TIME if rth_only else _EXT_END_TIME

    frames: list[pd.DataFrame] = []
    for c_start, c_end in iter_date_chunks(start_date, end_date, max_days=_MAX_CHUNK_DAYS):
        try:
            raw = cast(
                pd.DataFrame | None,
                _with_retry(
                    functools.partial(
                        client.stock_history_ohlc,
                        symbol=sym,
                        interval=tf,
                        start_date=c_start,
                        end_date=c_end,
                        start_time=start_t,
                        end_time=end_t,
                        venue=venue,
                    ),
                    retries=retries,
                    base_delay=base_delay,
                ),
            )
        except Exception as exc:
            if _is_no_data_error(exc):
                continue
            raise
        if raw is None or raw.empty:
            continue
        norm = _normalize_ohlcv_response(raw, default_volume=None)
        if not norm.empty:
            frames.append(norm)

    if not frames:
        return None, 0
    combined_raw = pd.concat(frames)
    store = RthBarStore(out_dir, timeframe=tf, rth_only=rth_only)
    return _merge_and_save_symbol(store, sym, combined_raw, overwrite=overwrite)


def sync_index_symbol(
    client: Any,
    index_symbol: str,
    *,
    interval: Timeframe,
    start_date: date,
    end_date: date,
    out_dir: Path,
    out_symbol: str | None = None,
    rth_only: bool = False,
    overwrite: bool = False,
    retries: int = 4,
    base_delay: float = 2.0,
) -> tuple[Path | None, int]:
    """Download index OHLC (with causal price fallback) and merge into ``RthBarStore``."""
    tf = validate_timeframe(interval)
    idx_sym = index_symbol.strip().upper().lstrip("$")
    store_sym = (out_symbol or f"${idx_sym}").strip().upper()
    store_rth_only = True if is_signed_internal_symbol(store_sym) else rth_only

    frames: list[pd.DataFrame] = []
    use_price_fallback = False
    for c_start, c_end in iter_date_chunks(start_date, end_date, max_days=_MAX_CHUNK_DAYS):
        norm = empty_ohlcv_df(tz=UTC)
        need_price_fallback = use_price_fallback
        if not use_price_fallback:
            try:
                raw_ohlc = cast(
                    pd.DataFrame | None,
                    _with_retry(
                        functools.partial(
                            client.index_history_ohlc,
                            symbol=idx_sym,
                            start_date=c_start,
                            end_date=c_end,
                            interval=tf,
                            start_time=_INDEX_START_TIME,
                            end_time=_INDEX_END_TIME,
                        ),
                        retries=retries,
                        base_delay=base_delay,
                    ),
                )
                if raw_ohlc is not None and not raw_ohlc.empty:
                    norm = _normalize_ohlcv_response(raw_ohlc, default_volume=0.0)
            except Exception as exc:
                if _is_permission_denied_error(exc):
                    use_price_fallback = True
                    need_price_fallback = True
                elif _is_no_data_error(exc):
                    need_price_fallback = True
                else:
                    raise

        if need_price_fallback:
            try:
                raw_price = cast(
                    pd.DataFrame | None,
                    _with_retry(
                        functools.partial(
                            client.index_history_price,
                            symbol=idx_sym,
                            interval="1m",
                            start_date=c_start,
                            end_date=c_end,
                            start_time=_INDEX_START_TIME,
                            end_time=_INDEX_END_TIME,
                        ),
                        retries=retries,
                        base_delay=base_delay,
                    ),
                )
            except Exception as price_exc:
                if _is_no_data_error(price_exc):
                    continue
                raise
            if raw_price is not None and not raw_price.empty:
                norm = _aggregate_index_price_to_ohlcv(raw_price, tf)
        if not norm.empty:
            frames.append(norm)

    if not frames:
        return None, 0
    combined_raw = pd.concat(frames)
    store = RthBarStore(out_dir, timeframe=tf, rth_only=store_rth_only)
    return _merge_and_save_symbol(store, store_sym, combined_raw, overwrite=overwrite)


def _extract_symbol_list(raw: Any) -> set[str]:
    """Extract uppercase index symbols from a ThetaData ``index_list_symbols()`` response."""
    if raw is None:
        return set()
    if isinstance(raw, pd.DataFrame):
        if raw.empty:
            return set()
        col = "symbol" if "symbol" in raw.columns else raw.columns[0]
        return {str(val).strip().upper() for val in raw[col].dropna().tolist() if str(val).strip()}
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return {str(val).strip().upper() for val in raw if str(val).strip()}
    return set()


def probe_and_sync_tick(
    client: Any,
    *,
    intervals: Sequence[Timeframe],
    start_date: date,
    end_date: date,
    out_dirs: dict[Timeframe, Path],
    overwrite: bool = False,
    retries: int = 4,
    base_delay: float = 2.0,
) -> dict[Timeframe, tuple[Path | None, int]]:
    """Probe ThetaData for ``TICK``/``TICKQ`` index symbols and sync available data to ``$TICK``."""
    raw_symbols = _with_retry(
        client.index_list_symbols,
        retries=retries,
        base_delay=base_delay,
    )
    listed = _extract_symbol_list(raw_symbols)
    candidates = [cand for cand in ("TICK", "TICKQ") if cand in listed]
    if not candidates:
        print(
            "INFO: ThetaData index_list_symbols() reported neither TICK nor TICKQ; "
            "skipping $TICK sync.",
            flush=True,
        )
        return {}

    for cand in candidates:
        results: dict[Timeframe, tuple[Path | None, int]] = {}
        total_rows = 0
        for tf in intervals:
            saved_path, row_cnt = sync_index_symbol(
                client,
                cand,
                interval=tf,
                start_date=start_date,
                end_date=end_date,
                out_dir=out_dirs[tf],
                out_symbol="$TICK",
                rth_only=True,
                overwrite=overwrite,
                retries=retries,
                base_delay=base_delay,
            )
            results[tf] = (saved_path, row_cnt)
            total_rows += row_cnt
        if total_rows > 0:
            print(
                f"INFO: Synced ThetaData index '{cand}' -> '$TICK' ({total_rows} rows).",
                flush=True,
            )
            return results
    print(
        f"INFO: ThetaData TICK candidate(s) {candidates} returned 0 rows for "
        f"{start_date.isoformat()}..{end_date.isoformat()}.",
        flush=True,
    )
    return {}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ThetaData OHLCV backfill."""
    parser = argparse.ArgumentParser(
        description="Backfill SPY/QQQ/VIX/TICK OHLCV bars from ThetaData with Schwab priority."
    )
    parser.add_argument("--symbols", nargs="*", default=["SPY", "QQQ"])
    parser.add_argument("--indices", nargs="*", default=["VIX"])
    parser.add_argument("--probe-tick", action="store_true")
    parser.add_argument("--intervals", nargs="+", default=["5m", "1m"])
    parser.add_argument("--start-date", required=True, type=str)
    parser.add_argument("--end-date", required=True, type=str)
    parser.add_argument("--rth-only", action="store_true")
    parser.add_argument("--venue", type=str, default=None)
    parser.add_argument("--out-5m-dir", type=Path, default=Path("./data/ohlcv_5m"))
    parser.add_argument("--out-1m-dir", type=Path, default=Path("./data/ohlcv_1m"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--base-delay", type=float, default=2.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, client: Any | None = None) -> int:
    """Authenticate once with ThetaData and backfill requested OHLCV series."""
    load_dotenv()
    args = parse_args(argv)
    start_d = datetime.strptime(args.start_date, "%Y-%m-%d").date()
    end_d = datetime.strptime(args.end_date, "%Y-%m-%d").date()
    intervals: list[Timeframe] = [validate_timeframe(tf) for tf in args.intervals]
    out_dirs: dict[Timeframe, Path] = {
        tf: (args.out_1m_dir if tf == "1m" else args.out_5m_dir) for tf in intervals
    }

    api_key = (args.api_key or os.environ.get("THETADATA_API_KEY", "")).strip()
    active_client = client
    if active_client is None:
        if not api_key:
            print(
                "ERROR: Set THETADATA_API_KEY in environment/.env or pass --api-key.",
                flush=True,
            )
            return 1
        from thetadata.client import ThetaClient

        try:
            active_client = ThetaClient(api_key=api_key, dataframe_type="pandas")
        except Exception as exc:
            print(
                f"ERROR: Failed to initialize ThetaClient: {_redact_secret(str(exc), api_key)}",
                flush=True,
            )
            return 1
    elif not api_key:
        injected_key = getattr(active_client, "api_key", None)
        if isinstance(injected_key, str):
            api_key = injected_key.strip()

    session_uuid = _extract_session_uuid(active_client)
    retries = max(1, int(args.retries))
    base_delay = max(0.0, float(args.base_delay))

    for raw_sym in args.symbols:
        sym = raw_sym.strip().upper()
        if not sym:
            continue
        for tf in intervals:
            try:
                saved_path, row_cnt = sync_equity_symbol(
                    active_client,
                    sym,
                    interval=tf,
                    start_date=start_d,
                    end_date=end_d,
                    out_dir=out_dirs[tf],
                    rth_only=bool(args.rth_only),
                    venue=args.venue,
                    overwrite=bool(args.overwrite),
                    retries=retries,
                    base_delay=base_delay,
                )
            except Exception as exc:
                redacted = _redact_secrets(str(exc), api_key, session_uuid)
                print(
                    f"ERROR: [{sym} {tf}] Failed to sync equity OHLCV: {redacted}",
                    flush=True,
                )
                return 1
            if saved_path is not None:
                print(
                    f"INFO: [{sym} {tf}] Synced {row_cnt} ThetaData rows -> {saved_path}",
                    flush=True,
                )
            else:
                print(f"INFO: [{sym} {tf}] No ThetaData rows returned.", flush=True)

    for raw_idx in args.indices:
        idx_clean = raw_idx.strip().upper().lstrip("$")
        if not idx_clean:
            continue
        out_sym = f"${idx_clean}"
        for tf in intervals:
            try:
                saved_path, row_cnt = sync_index_symbol(
                    active_client,
                    idx_clean,
                    interval=tf,
                    start_date=start_d,
                    end_date=end_d,
                    out_dir=out_dirs[tf],
                    out_symbol=out_sym,
                    rth_only=bool(args.rth_only),
                    overwrite=bool(args.overwrite),
                    retries=retries,
                    base_delay=base_delay,
                )
            except Exception as exc:
                redacted = _redact_secrets(str(exc), api_key, session_uuid)
                print(
                    f"ERROR: [{out_sym} {tf}] Failed to sync index OHLCV: {redacted}",
                    flush=True,
                )
                return 1
            if saved_path is not None:
                print(
                    f"INFO: [{out_sym} {tf}] Synced {row_cnt} ThetaData rows -> {saved_path}",
                    flush=True,
                )
            else:
                print(f"INFO: [{out_sym} {tf}] No ThetaData rows returned.", flush=True)

    if args.probe_tick:
        try:
            probe_and_sync_tick(
                active_client,
                intervals=intervals,
                start_date=start_d,
                end_date=end_d,
                out_dirs=out_dirs,
                overwrite=bool(args.overwrite),
                retries=retries,
                base_delay=base_delay,
            )
        except Exception as exc:
            redacted = _redact_secrets(str(exc), api_key, session_uuid)
            print(f"ERROR: [$TICK] Failed to probe/sync TICK: {redacted}", flush=True)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
