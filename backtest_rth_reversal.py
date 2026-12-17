"""Thin CLI entrypoint and public exports for the RTH Open reversal backtest engine."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

from rth_backtest.analytics import (
    BacktestArtifacts,
    PortfolioConfig,
    PortfolioResult,
    PortfolioSummary,
    RejectedTradeRecord,
    TradeRecord,
    VwapMode,
    compute_portfolio_analytics,
    trades_to_dataframe,
)
from rth_backtest.bar_store import ET_TZ, RthBarStore
from rth_backtest.engine import (
    ENGINE_TIMEFRAMES,
    EngineTimeframe,
    PreparedBacktestUniverse,
    StrategyConfig,
    apply_portfolio_constraints,
    compute_slippage_per_share,
    generate_universe_candidates,
    get_valid_session_dates,
    prepare_features,
    run_portfolio_backtest,
    run_ticker_backtest,
)
from rth_backtest.options import (
    INSTRUMENT_TYPES,
    HistoricalChainFileAdapter,
    InstrumentType,
    OptionsConfig,
)

__all__ = [
    "ET_TZ",
    "INSTRUMENT_TYPES",
    "BacktestArtifacts",
    "InstrumentType",
    "OptionsConfig",
    "PortfolioConfig",
    "PortfolioResult",
    "PortfolioSummary",
    "PreparedBacktestUniverse",
    "RejectedTradeRecord",
    "StrategyConfig",
    "TradeRecord",
    "VwapMode",
    "apply_portfolio_constraints",
    "compute_portfolio_analytics",
    "compute_slippage_per_share",
    "generate_universe_candidates",
    "get_valid_session_dates",
    "main",
    "parse_args",
    "prepare_features",
    "run_portfolio_backtest",
    "run_ticker_backtest",
    "trades_to_dataframe",
]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the portfolio backtest engine."""
    parser = argparse.ArgumentParser(description="Run RTH Open reversal portfolio backtest.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data/ohlcv_5m"))
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    parser.add_argument(
        "--timeframe",
        choices=list(ENGINE_TIMEFRAMES),
        default=None,
        help="Intraday bar timeframe (default: 5m, or preserved from --config-json).",
    )
    parser.add_argument(
        "--config-json",
        type=Path,
        default=None,
        help="Optional JSON file defining StrategyConfig overrides.",
    )
    parser.add_argument(
        "--vwap-mode",
        choices=["off", "avoid_opposing", "strict_confluence"],
        default=None,
    )
    parser.add_argument("--initial-capital", type=float, default=20_000.0)
    parser.add_argument("--dollar-risk", type=float, default=None)
    parser.add_argument("--slippage-bps", type=float, default=None)
    parser.add_argument("--slippage-atr-mult", type=float, default=None)
    parser.add_argument(
        "--instrument",
        choices=list(INSTRUMENT_TYPES),
        default=None,
        help="Execution instrument (default: equity, or preserved from --config-json).",
    )
    parser.add_argument("--dte-days", type=int, default=None)
    parser.add_argument("--long-delta", type=float, default=None)
    parser.add_argument(
        "--chain-dir",
        type=Path,
        default=None,
        help="Optional historical option chain CSV/Parquet directory.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the RTH Open reversal portfolio backtest."""
    args = parse_args(argv)
    cfg = (
        StrategyConfig.from_json_file(args.config_json)
        if args.config_json is not None
        else StrategyConfig(timeframe=cast(EngineTimeframe, args.timeframe or "5m"))
    )
    opt_cfg = replace(
        cfg.options,
        instrument=(
            cast(InstrumentType, args.instrument)
            if args.instrument is not None
            else cfg.options.instrument
        ),
        dte_days=int(args.dte_days) if args.dte_days is not None else cfg.options.dte_days,
        long_delta=(
            float(args.long_delta) if args.long_delta is not None else cfg.options.long_delta
        ),
    )
    cfg = replace(
        cfg,
        timeframe=(
            cast(EngineTimeframe, args.timeframe) if args.timeframe is not None else cfg.timeframe
        ),
        vwap_mode=cast(VwapMode, args.vwap_mode) if args.vwap_mode is not None else cfg.vwap_mode,
        dollar_risk=float(args.dollar_risk) if args.dollar_risk is not None else cfg.dollar_risk,
        slippage_bps=(
            float(args.slippage_bps) if args.slippage_bps is not None else cfg.slippage_bps
        ),
        slippage_atr_mult=(
            float(args.slippage_atr_mult)
            if args.slippage_atr_mult is not None
            else cfg.slippage_atr_mult
        ),
        options=opt_cfg,
    )

    p_cfg = PortfolioConfig(initial_capital=args.initial_capital)
    chain_port = HistoricalChainFileAdapter(args.chain_dir) if args.chain_dir is not None else None
    universe = RthBarStore(args.data_dir, timeframe=cfg.timeframe, rth_only=True).load_universe()
    prepared = PreparedBacktestUniverse(universe, timeframe=cfg.timeframe, chain_port=chain_port)
    result = prepared.run(cfg, p_cfg)
    BacktestArtifacts.from_portfolio_result(result).save(args.out_dir)

    s = result.summary
    print(
        f"Portfolio Backtest Complete | days={s.trading_days} trades={s.trades} "
        f"rejected={s.rejected_trades} win_rate={s.win_rate_pct:.1f}% "
        f"avg_r={s.avg_r:.3f} net_pnl=${s.net_pnl:,.2f} "
        f"sharpe={s.sharpe_ratio:.2f} max_dd={s.max_drawdown_pct:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
