"""Thin CLI entrypoint for the 3-Layer Institutional Short-DTE Options Engine (SPY/QQQ)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, time
from pathlib import Path
from typing import cast

import pandas as pd

from rth_backtest.bar_store import ET_TZ, RthBarStore
from rth_backtest.options.chain_store import HistoricalChainFileAdapter
from rth_backtest.strategies.institutional_short_dte import (
    DailyTrendBias,
    ExecutionVehicle,
    InstitutionalOptionsConfig,
    InstitutionalShortDteRunner,
    TelemetryStore,
    resolve_required_bar_symbols,
)
from rth_backtest.visualize import generate_tearsheets


def _normalize_tick_et(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with an ``ET_TZ``-aware, chronologically sorted ``DatetimeIndex``."""
    out = df.copy()
    idx = pd.DatetimeIndex(out.index)
    out.index = idx.tz_localize(ET_TZ) if idx.tz is None else idx.tz_convert(ET_TZ)
    return out.sort_index()


def splice_tick_bars(
    tick_1m: pd.DataFrame | None,
    tick_5m: pd.DataFrame | None,
) -> tuple[pd.DataFrame | None, str | None]:
    """Prepend earlier ``5m`` ``$TICK`` sessions strictly before the first ``1m`` ET date."""
    has_1m = tick_1m is not None and not tick_1m.empty
    has_5m = tick_5m is not None and not tick_5m.empty
    if not has_1m and not has_5m:
        return None, None
    if has_1m and not has_5m:
        assert tick_1m is not None
        return _normalize_tick_et(tick_1m), None
    if has_5m and not has_1m:
        assert tick_5m is not None
        return _normalize_tick_et(tick_5m), None

    assert tick_1m is not None and tick_5m is not None
    t1 = _normalize_tick_et(tick_1m)
    t5 = _normalize_tick_et(tick_5m)
    first_1m_date = min(pd.DatetimeIndex(t1.index).date)
    t5_dates = pd.DatetimeIndex(t5.index).date
    t5_prefix = cast(pd.DataFrame, t5.loc[t5_dates < first_1m_date])
    if t5_prefix.empty:
        return t1, None
    older_dates = sorted(set(pd.DatetimeIndex(t5_prefix.index).date))
    spliced = pd.concat([t5_prefix, t1]).sort_index()
    info_msg = (
        f"INFO: Spliced {len(t5_prefix)} 5m TICK bars across {len(older_dates)} earlier "
        f"session(s) ({older_dates[0].isoformat()}..{older_dates[-1].isoformat()}) "
        f"ahead of 1m TICK start ({first_1m_date.isoformat()})."
    )
    return spliced, info_msg


def _rth_et_session_dates(
    df: pd.DataFrame | None,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> set[date]:
    """Extract sorted RTH ET session dates (09:30 <= t < 16:00) within optional date bounds."""
    if df is None or df.empty:
        return set()
    idx = pd.DatetimeIndex(df.index)
    et_idx = idx.tz_localize(ET_TZ) if idx.tz is None else idx.tz_convert(ET_TZ)
    et_times = et_idx.time
    rth_mask = (et_times >= time(9, 30, 0)) & (et_times < time(16, 0, 0))
    dates_set = set(et_idx[rth_mask].date)
    if start_date is not None:
        dates_set = {d for d in dates_set if d >= start_date}
    if end_date is not None:
        dates_set = {d for d in dates_set if d <= end_date}
    return dates_set


def check_1m_session_coverage(
    bars_5m: dict[str, pd.DataFrame],
    bars_1m: dict[str, pd.DataFrame] | None,
    *,
    symbols: Sequence[str],
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[str]:
    """Return ``WARNING:`` messages for any ``5m`` RTH session lacking ``1m`` bars."""
    start_d = date.fromisoformat(start_date) if start_date else None
    end_d = date.fromisoformat(end_date) if end_date else None
    warnings: list[str] = []
    for sym in symbols:
        dates_5m = _rth_et_session_dates(bars_5m.get(sym), start_date=start_d, end_date=end_d)
        if not dates_5m:
            continue
        df_1m = bars_1m.get(sym) if bars_1m is not None else None
        dates_1m = _rth_et_session_dates(df_1m, start_date=start_d, end_date=end_d)
        missing = sorted(dates_5m - dates_1m)
        if missing:
            warnings.append(
                f"WARNING: 1m data for '{sym}' is missing {len(missing)} of {len(dates_5m)} "
                f"RTH session(s) ({missing[0].isoformat()}..{missing[-1].isoformat()})."
            )
    return warnings


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the 3-Layer Institutional Short-DTE options engine."""
    parser = argparse.ArgumentParser(
        description="Run 3-Layer Institutional Short-DTE Options backtest (SPY/QQQ)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./data/ohlcv_5m"))
    parser.add_argument("--data-1m-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs/institutional_short_dte"))
    parser.add_argument("--config-json", type=Path, default=None)
    parser.add_argument("--chain-dir", type=Path, default=None)
    parser.add_argument("--max-chain-staleness-min", type=float, default=10.0)
    parser.add_argument("--account-equity", type=float, default=None)
    parser.add_argument(
        "--vehicle",
        choices=["ETF", "INDEX_CASH_SETTLED"],
        default=None,
    )
    parser.add_argument(
        "--bias",
        choices=["BEARISH", "BULLISH", "NEUTRAL"],
        default=None,
    )
    parser.add_argument("--vix-symbol", type=str, default="$VIX_BC")
    parser.add_argument("--tick-symbol", type=str, default="$TICK")
    parser.add_argument("--breadth-symbol", type=str, default=None)
    parser.add_argument("--primary-symbols", nargs="+", default=None)
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--sqlite-path", type=Path, default=None)
    parser.add_argument("--render-tearsheet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the 3-Layer Institutional Short-DTE backtest."""
    args = parse_args(argv)
    cfg = (
        InstitutionalOptionsConfig.from_json_file(args.config_json)
        if args.config_json is not None
        else InstitutionalOptionsConfig()
    )
    cfg = replace(
        cfg,
        account_equity=(
            float(args.account_equity) if args.account_equity is not None else cfg.account_equity
        ),
        execution_vehicle=(
            cast(ExecutionVehicle, args.vehicle)
            if args.vehicle is not None
            else cfg.execution_vehicle
        ),
        daily_trend_bias=(
            cast(DailyTrendBias, args.bias) if args.bias is not None else cfg.daily_trend_bias
        ),
    )
    if args.primary_symbols is not None:
        normalized_symbols = [
            s.strip().upper() for s in args.primary_symbols if s and s.strip()
        ]
        if not normalized_symbols:
            raise ValueError("--primary-symbols must contain at least one non-empty symbol")
        cfg = replace(cfg, primary_symbols=tuple(dict.fromkeys(normalized_symbols)))

    store_5m = RthBarStore(args.data_dir, timeframe="5m", rth_only=False)
    bars_5m = store_5m.load_universe(
        resolve_required_bar_symbols(
            cfg.primary_symbols,
            confirmation_symbols=(cfg.layer2.confirmation_symbol,),
        )
    )

    bars_1m: dict[str, pd.DataFrame] | None = None
    if args.data_1m_dir is not None:
        if args.data_1m_dir.exists():
            store_1m = RthBarStore(args.data_1m_dir, timeframe="1m", rth_only=False)
            bars_1m = store_1m.load_universe(cfg.primary_symbols)
        for warn_msg in check_1m_session_coverage(
            bars_5m,
            bars_1m,
            symbols=cfg.primary_symbols,
            start_date=args.start_date,
            end_date=args.end_date,
        ):
            print(warn_msg)

    vix_5m = store_5m.load_symbol(args.vix_symbol) if args.vix_symbol else pd.DataFrame()
    if args.vix_symbol and vix_5m.empty:
        print(
            f"WARNING: VIX bars missing for --vix-symbol '{args.vix_symbol}' in "
            f"{args.data_dir}; Put/Call VIX alignment gates will reject entries. "
            "Check --vix-symbol '$VIX_BC', --vix-symbol '$VIX', "
            "--vix-symbol '$VIX.X', or --vix-symbol VIXY."
        )

    tick_1m: pd.DataFrame | None = None
    if args.tick_symbol:
        raw_tick_1m: pd.DataFrame | None = None
        if args.data_1m_dir is not None and args.data_1m_dir.exists():
            raw_tick_1m = RthBarStore(args.data_1m_dir, timeframe="1m", rth_only=True).load_symbol(
                args.tick_symbol
            )
        raw_tick_5m = RthBarStore(args.data_dir, timeframe="5m", rth_only=True).load_symbol(
            args.tick_symbol
        )
        if (raw_tick_1m is None or raw_tick_1m.empty) and not raw_tick_5m.empty:
            tick_1m, _ = splice_tick_bars(None, raw_tick_5m)
            print(
                f"INFO: No 1m TICK CSV for '{args.tick_symbol}'; "
                f"using 5m TICK fallback from {args.data_dir}."
            )
        else:
            tick_1m, splice_info = splice_tick_bars(raw_tick_1m, raw_tick_5m)
            if splice_info is not None:
                print(splice_info)
            if tick_1m is None or tick_1m.empty:
                print(
                    f"WARNING: TICK bars missing for --tick-symbol '{args.tick_symbol}' "
                    "(checked 1m and 5m stores); CALL TICK gate will reject entries."
                )

    breadth_5m: pd.DataFrame | None = None
    if args.breadth_symbol:
        loaded_breadth = store_5m.load_symbol(args.breadth_symbol)
        if loaded_breadth.empty:
            print(
                f"WARNING: Breadth bars missing for --breadth-symbol '{args.breadth_symbol}' "
                f"in {args.data_dir}; BREADTH_ETF_VWAP gate will reject CALL entries."
            )
        else:
            breadth_5m = loaded_breadth

    chain_port = (
        HistoricalChainFileAdapter(
            args.chain_dir,
            max_staleness_minutes=args.max_chain_staleness_min,
        )
        if args.chain_dir is not None
        else None
    )
    runner = InstitutionalShortDteRunner(cfg, chain_port=chain_port)
    result = runner.run(
        bars_5m,
        bars_1m_by_symbol=bars_1m,
        vix_5m=vix_5m if not vix_5m.empty else None,
        tick_1m=tick_1m if tick_1m is not None and not tick_1m.empty else None,
        breadth_5m=breadth_5m,
        start_date=args.start_date,
        end_date=args.end_date,
        show_progress=True,
    )

    out_dir = Path(args.out_dir)
    artifacts = result.to_artifacts()
    artifacts.save(out_dir)
    TelemetryStore.save_json(result.telemetry_records, out_dir / "telemetry_records.json")
    TelemetryStore.save_csv(result.telemetry_records, out_dir / "telemetry_records.csv")
    if args.sqlite_path is not None:
        TelemetryStore.save_sqlite(result.telemetry_records, args.sqlite_path)

    if args.render_tearsheet:
        generate_tearsheets(out_dir, artifacts)

    s = result.portfolio.summary
    print(
        f"Institutional Short-DTE Complete | days={s.trading_days} trades={s.trades} "
        f"rejected={s.rejected_trades} win_rate={s.win_rate_pct:.1f}% "
        f"net_pnl=${s.net_pnl:,.2f} vix_mode={result.vix_vwap_mode}"
    )
    if result.call_efficiency_alert.triggered and result.call_efficiency_alert.warning_message:
        print(f"WARNING: {result.call_efficiency_alert.warning_message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
