"""Thin CLI entrypoint for sensitivity sweep, friction stress test, and disjoint WFA."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from rth_backtest.analytics import PortfolioConfig
from rth_backtest.bar_store import RthBarStore, resolve_symbol_list
from rth_backtest.engine import (
    ENGINE_TIMEFRAMES,
    PreparedBacktestUniverse,
    StrategyConfig,
    validate_session_date_bounds,
)
from rth_backtest.options import (
    INSTRUMENT_TYPES,
    HistoricalChainFileAdapter,
    InstrumentType,
    OptionsConfig,
)
from rth_backtest.validation import (
    FRICTION_MULTIPLIERS,
    MIN_DISP_GRID,
    MIN_RVOL_GRID,
    OPTIONS_DELTA_GRID,
    OPTIONS_DTE_GRID,
    ValidationSuite,
    ValidationSuiteResult,
    WalkForwardConfig,
    build_options_sensitivity_configs,
    build_sensitivity_configs,
    build_walk_forward_folds,
)
from rth_backtest.visualize import generate_tearsheets

__all__ = [
    "FRICTION_MULTIPLIERS",
    "INSTRUMENT_TYPES",
    "MIN_DISP_GRID",
    "MIN_RVOL_GRID",
    "OPTIONS_DELTA_GRID",
    "OPTIONS_DTE_GRID",
    "ValidationSuite",
    "ValidationSuiteResult",
    "WalkForwardConfig",
    "build_options_sensitivity_configs",
    "build_sensitivity_configs",
    "build_walk_forward_folds",
    "main",
    "parse_args",
]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the sensitivity sweep and walk-forward validation."""
    parser = argparse.ArgumentParser(
        description="Run parameter sensitivity sweep, friction stress test, and walk-forward WFA."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./data/ohlcv_5m"))
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    parser.add_argument(
        "--timeframe",
        choices=list(ENGINE_TIMEFRAMES),
        default="5m",
        help="Intraday bar timeframe (default: 5m).",
    )
    parser.add_argument("--initial-capital", type=float, default=20_000.0)
    parser.add_argument("--dollar-risk", type=float, default=100.0)
    parser.add_argument("--train-days", type=int, default=60)
    parser.add_argument("--test-days", type=int, default=20)
    parser.add_argument("--step-days", type=int, default=20)
    parser.add_argument("--anchored", action="store_true")
    parser.add_argument("--min-is-trades", type=int, default=10)
    parser.add_argument(
        "--instrument",
        choices=list(INSTRUMENT_TYPES),
        default="equity",
        help="Execution instrument (default: equity).",
    )
    parser.add_argument(
        "--sweep-options",
        action="store_true",
        help="Sweep target_delta x dte_days instead of the 48-combo equity signal grid.",
    )
    parser.add_argument("--dte-days", type=int, default=5)
    parser.add_argument(
        "--chain-dir",
        type=Path,
        default=None,
        help="Optional historical option chain CSV/Parquet directory.",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Optional explicit ticker symbols to load.",
    )
    parser.add_argument(
        "--tickers-file",
        type=Path,
        default=None,
        help="Optional file containing one ticker symbol per line (# comments ignored).",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Optional inclusive evaluation start date (YYYY-MM-DD); warmup remains causal.",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="Optional inclusive evaluation end date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--modified-sharpe",
        action="store_true",
        help="Rank qualified IS folds using Israelsen (2005) Modified Sharpe.",
    )
    parser.add_argument(
        "--render-tearsheet",
        action="store_true",
        help="Render PNG and HTML tearsheets after saving validation artifacts.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint running baseline, 48-combo sweep, friction stress test, and WFA."""
    args = parse_args(argv)
    start_date, end_date = validate_session_date_bounds(args.start_date, args.end_date)
    symbols = resolve_symbol_list(args.tickers, args.tickers_file)
    universe = RthBarStore(args.data_dir, timeframe=args.timeframe, rth_only=True).load_universe(
        symbols,
        exclude_internals=(symbols is None),
    )
    opt_cfg = OptionsConfig(
        instrument=cast(InstrumentType, args.instrument),
        dte_days=int(args.dte_days),
    )
    base_cfg = StrategyConfig(
        timeframe=args.timeframe,
        dollar_risk=args.dollar_risk,
        options=opt_cfg,
    )
    p_cfg = PortfolioConfig(initial_capital=args.initial_capital)
    wf_cfg = WalkForwardConfig(
        train_days=args.train_days,
        test_days=args.test_days,
        step_days=args.step_days,
        anchored=args.anchored,
        min_is_trades=args.min_is_trades,
        use_modified_sharpe=bool(args.modified_sharpe),
    )

    chain_port = HistoricalChainFileAdapter(args.chain_dir) if args.chain_dir is not None else None
    prepared = PreparedBacktestUniverse(universe, timeframe=args.timeframe, chain_port=chain_port)
    suite = ValidationSuite(
        prepared,
        base_cfg=base_cfg,
        p_cfg=p_cfg,
        sweep_options=bool(args.sweep_options),
        start_date=start_date,
        end_date=end_date,
    )
    result = suite.run_all(wf_cfg=wf_cfg)
    artifacts = result.to_artifacts()
    artifacts.save(args.out_dir)
    if args.render_tearsheet:
        generate_tearsheets(args.out_dir, artifacts)

    oos_s = result.stitched_oos.summary
    top_sharpe = float(result.sensitivity_grid["sharpe_ratio"].iloc[0])
    print(
        f"Sweep Complete ({len(result.sensitivity_grid)} combos) | Top Sharpe={top_sharpe:.2f} "
        f"| WFA Folds={len(result.walk_forward_folds)} OOS Trades={oos_s.trades} "
        f"OOS Net P&L=${oos_s.net_pnl:,.2f} OOS Sharpe={oos_s.sharpe_ratio:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
