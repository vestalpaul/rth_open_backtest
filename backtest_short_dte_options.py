"""Thin CLI entrypoint for the 3-Layer Institutional Short-DTE Options Engine (SPY/QQQ)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import pandas as pd

from rth_backtest.bar_store import RthBarStore
from rth_backtest.options.chain_store import HistoricalChainFileAdapter
from rth_backtest.strategies.institutional_short_dte import (
    DailyTrendBias,
    ExecutionVehicle,
    InstitutionalOptionsConfig,
    InstitutionalShortDteRunner,
    TelemetryStore,
)
from rth_backtest.visualize import generate_tearsheets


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
    parser.add_argument("--vix-symbol", type=str, default="$VIX.X")
    parser.add_argument("--tick-symbol", type=str, default="$TICK")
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

    store_5m = RthBarStore(args.data_dir, timeframe="5m", rth_only=False)
    bars_5m = store_5m.load_universe(cfg.primary_symbols)

    bars_1m: dict[str, pd.DataFrame] | None = None
    if args.data_1m_dir is not None and args.data_1m_dir.exists():
        store_1m = RthBarStore(args.data_1m_dir, timeframe="1m", rth_only=False)
        bars_1m = store_1m.load_universe(cfg.primary_symbols)

    vix_5m = store_5m.load_symbol(args.vix_symbol) if args.vix_symbol else pd.DataFrame()
    tick_1m: pd.DataFrame | None = None
    if args.data_1m_dir is not None and args.data_1m_dir.exists() and args.tick_symbol:
        tick_1m = RthBarStore(args.data_1m_dir, timeframe="1m", rth_only=True).load_symbol(
            args.tick_symbol
        )

    chain_port = HistoricalChainFileAdapter(args.chain_dir) if args.chain_dir is not None else None
    runner = InstitutionalShortDteRunner(cfg, chain_port=chain_port)
    result = runner.run(
        bars_5m,
        bars_1m_by_symbol=bars_1m,
        vix_5m=vix_5m if not vix_5m.empty else None,
        tick_1m=tick_1m if tick_1m is not None and not tick_1m.empty else None,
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
