"""Thin CLI entrypoint for disjoint 6-quarter Institutional Short-DTE walk-forward validation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from backtest_short_dte_options import check_1m_session_coverage, splice_tick_bars
from rth_backtest.analytics import BacktestArtifacts, trades_to_dataframe
from rth_backtest.bar_store import RthBarStore
from rth_backtest.options.chain_store import HistoricalChainFileAdapter
from rth_backtest.strategies.institutional_short_dte import (
    DEFAULT_WAVE4_QUARTERS,
    DEFAULT_WAVE9_MULTIYEAR_QUARTERS,
    InstitutionalOptionsConfig,
    ShortDteWalkForwardConfig,
    ShortDteWalkForwardResult,
    TelemetryStore,
    build_wave4_hypothesis_grid,
    build_wave5_hypothesis_grid,
    build_wave6a_hypothesis_grid,
    build_wave7a_hypothesis_grid,
    build_wave7b_hypothesis_grid,
    build_wave8a_hypothesis_grid,
    build_wave8b_hypothesis_grid,
    build_wave9_hypothesis_grid,
    build_wave10_hypothesis_grid,
    build_wave11_hypothesis_grid,
    evaluate_candidates_by_quarter,
    resolve_required_bar_symbols,
    run_short_dte_walk_forward,
    select_modal_consensus_candidate,
)
from rth_backtest.visualize import generate_tearsheets


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the disjoint 6-quarter Short-DTE WFA runner."""
    parser = argparse.ArgumentParser(
        description="Run disjoint 6-quarter walk-forward validation (12 candidates)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./data/ohlcv_5m"))
    parser.add_argument("--data-1m-dir", type=Path, default=None)
    parser.add_argument("--chain-dir", type=Path, default=None)
    parser.add_argument("--config-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs/w4_walk_forward"))
    parser.add_argument("--vix-symbol", type=str, default="$VIX_BC")
    parser.add_argument("--tick-symbol", type=str, default="$TICK")
    parser.add_argument("--breadth-symbol", type=str, default=None)
    parser.add_argument(
        "--grid",
        choices=(
            "wave4",
            "wave5",
            "wave6a",
            "wave7a",
            "wave7b",
            "wave8a",
            "wave8b",
            "wave9",
            "wave10",
            "wave11",
        ),
        default="wave4",
    )
    parser.add_argument(
        "--quarters",
        choices=("wave4_6q", "multiyear_12q"),
        default="wave4_6q",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--min-is-trades", type=int, default=15)
    parser.add_argument("--min-is-trades-per-quarter", type=int, default=None)
    parser.add_argument("--modified-sharpe", action="store_true")
    parser.add_argument("--defensive-is-fallback", action="store_true")
    parser.add_argument("--train-quarters-rolling", type=int, default=2)
    parser.add_argument("--render-tearsheet", action="store_true")
    return parser.parse_args(argv)


def _save_oos_bundle(
    wfa_res: ShortDteWalkForwardResult,
    out_dir: Path,
    prefix: str,
    folds_filename: str,
    *,
    render_tearsheet: bool,
) -> None:
    wfa_res.folds_df.to_csv(out_dir / folds_filename, index=False)
    trades_to_dataframe(wfa_res.stitched_oos.trades).to_csv(
        out_dir / f"{prefix}_trade_log.csv", index=False
    )
    wfa_res.stitched_oos.equity_curve.to_csv(
        out_dir / f"{prefix}_equity_curve.csv", index=False
    )
    summary_payload = {
        **wfa_res.stitched_oos.summary.to_json_dict(),
        **{
            k: ("Infinity" if v == float("inf") else v)
            for k, v in wfa_res.oos_1lot_metrics.items()
        },
    }
    (out_dir / f"{prefix}_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    TelemetryStore.save_csv(
        wfa_res.stitched_oos_telemetry, out_dir / f"{prefix}_telemetry.csv"
    )
    if render_tearsheet:
        ts_dir = out_dir / prefix
        artifacts = BacktestArtifacts.from_portfolio_result(wfa_res.stitched_oos)
        artifacts.save(ts_dir)
        generate_tearsheets(ts_dir, artifacts)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the single 12x6 quarter cache once and emit anchored 5-fold and rolling 4-fold WFA."""
    args = parse_args(argv)
    if isinstance(args.workers, bool) or args.workers < 1:
        raise ValueError(f"--workers must be an int >= 1, got {args.workers!r}")
    base_cfg = (
        InstitutionalOptionsConfig.from_json_file(args.config_json)
        if args.config_json is not None
        else InstitutionalOptionsConfig()
    )
    if args.grid == "wave11":
        candidates = build_wave11_hypothesis_grid(base_cfg)
    elif args.grid == "wave10":
        candidates = build_wave10_hypothesis_grid(base_cfg)
    elif args.grid == "wave9":
        candidates = build_wave9_hypothesis_grid(base_cfg)
    elif args.grid == "wave8b":
        candidates = build_wave8b_hypothesis_grid(base_cfg)
    elif args.grid == "wave8a":
        candidates = build_wave8a_hypothesis_grid(base_cfg)
    elif args.grid == "wave7b":
        candidates = build_wave7b_hypothesis_grid(base_cfg)
    elif args.grid == "wave7a":
        candidates = build_wave7a_hypothesis_grid(base_cfg)
    elif args.grid == "wave6a":
        candidates = build_wave6a_hypothesis_grid(base_cfg)
    elif args.grid == "wave5":
        candidates = build_wave5_hypothesis_grid(base_cfg)
    else:
        candidates = build_wave4_hypothesis_grid(base_cfg)
    quarters = (
        DEFAULT_WAVE9_MULTIYEAR_QUARTERS
        if args.quarters == "multiyear_12q"
        else DEFAULT_WAVE4_QUARTERS
    )

    raw_symbols = (
        *(sym for c in candidates for sym in c.config.primary_symbols),
        *base_cfg.primary_symbols,
    )
    universe_symbols = tuple(
        dict.fromkeys(sym.strip().upper() for sym in raw_symbols if sym and sym.strip())
    )

    store_5m = RthBarStore(args.data_dir, timeframe="5m", rth_only=False)
    bars_5m = store_5m.load_universe(
        resolve_required_bar_symbols(
            universe_symbols,
            confirmation_symbols=tuple(
                c.config.layer2.confirmation_symbol for c in candidates
            ),
        )
    )

    bars_1m: dict[str, pd.DataFrame] | None = None
    if args.data_1m_dir is not None:
        if args.data_1m_dir.exists():
            store_1m = RthBarStore(args.data_1m_dir, timeframe="1m", rth_only=False)
            bars_1m = store_1m.load_universe(universe_symbols)
        for warn_msg in check_1m_session_coverage(
            bars_5m,
            bars_1m,
            symbols=universe_symbols,
            start_date=quarters[0].start_date,
            end_date=quarters[-1].end_date,
        ):
            print(warn_msg)

    vix_5m = store_5m.load_symbol(args.vix_symbol) if args.vix_symbol else pd.DataFrame()
    if args.vix_symbol and vix_5m.empty:
        print(
            f"WARNING: VIX bars missing for --vix-symbol '{args.vix_symbol}' in "
            f"{args.data_dir}; Put/Call VIX alignment gates will reject entries."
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
        tick_1m, splice_info = splice_tick_bars(raw_tick_1m, raw_tick_5m)
        if splice_info is not None:
            print(splice_info)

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
        HistoricalChainFileAdapter(args.chain_dir) if args.chain_dir is not None else None
    )

    quarter_cache = evaluate_candidates_by_quarter(
        candidates,
        quarters,
        bars_5m,
        bars_1m_by_symbol=bars_1m,
        vix_5m=vix_5m if not vix_5m.empty else None,
        tick_1m=tick_1m if tick_1m is not None and not tick_1m.empty else None,
        breadth_5m=breadth_5m,
        chain_port=chain_port,
        chain_dir=args.chain_dir,
        workers=args.workers,
        show_progress=True,
    )

    anchored_res = run_short_dte_walk_forward(
        candidates,
        quarters,
        ShortDteWalkForwardConfig(
            train_quarters=1,
            anchored=True,
            min_is_trades=args.min_is_trades,
            min_is_trades_per_quarter=args.min_is_trades_per_quarter,
            use_modified_sharpe=args.modified_sharpe,
            defensive_fallback_when_eligible_negative=args.defensive_is_fallback,
        ),
        quarter_cache=quarter_cache,
    )
    rolling_res = run_short_dte_walk_forward(
        candidates,
        quarters,
        ShortDteWalkForwardConfig(
            train_quarters=args.train_quarters_rolling,
            anchored=False,
            min_is_trades=args.min_is_trades,
            min_is_trades_per_quarter=args.min_is_trades_per_quarter,
            use_modified_sharpe=args.modified_sharpe,
            defensive_fallback_when_eligible_negative=args.defensive_is_fallback,
        ),
        quarter_cache=quarter_cache,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    anchored_res.candidate_quarter_matrix.to_csv(
        out_dir / "candidate_quarter_matrix.csv", index=False
    )
    if args.quarters == "multiyear_12q":
        anchored_label = f"anchored_{len(anchored_res.folds_df)}fold"
        rolling_label = f"rolling_{len(rolling_res.folds_df)}fold"
        anchored_folds_filename = f"wfa_{anchored_label}.csv"
        rolling_folds_filename = f"wfa_{rolling_label}.csv"
    else:
        anchored_label = "anchored_5fold"
        rolling_label = "rolling_4fold"
        anchored_folds_filename = "wfa_anchored_5fold.csv"
        rolling_folds_filename = "wfa_rolling_4fold.csv"

    _save_oos_bundle(
        anchored_res,
        out_dir,
        "oos_anchored",
        anchored_folds_filename,
        render_tearsheet=args.render_tearsheet,
    )
    _save_oos_bundle(
        rolling_res,
        out_dir,
        "oos_rolling",
        rolling_folds_filename,
        render_tearsheet=args.render_tearsheet,
    )

    modal_cand, modal_wins = select_modal_consensus_candidate(
        anchored_res.folds_df, candidates
    )
    (out_dir / "selected_consensus_config.json").write_text(
        modal_cand.config.to_json(), encoding="utf-8"
    )
    consensus_meta = {
        "candidate_id": modal_cand.candidate_id,
        "complexity_rank": modal_cand.complexity_rank,
        "description": modal_cand.description,
        "anchored_fold_wins": modal_wins,
        "total_anchored_folds": int(len(anchored_res.folds_df)),
    }
    (out_dir / "selected_consensus_meta.json").write_text(
        json.dumps(consensus_meta, indent=2), encoding="utf-8"
    )

    a_s = anchored_res.stitched_oos.summary
    r_s = rolling_res.stitched_oos.summary
    a_1l = anchored_res.oos_1lot_metrics["one_lot_net_pnl"]
    r_1l = rolling_res.oos_1lot_metrics["one_lot_net_pnl"]
    print(
        f"WFA Complete | {anchored_label}: trades={a_s.trades} pf={a_s.profit_factor:.2f} "
        f"net_pnl=${a_s.net_pnl:,.2f} 1lot_pnl=${a_1l:,.2f} "
        f"| {rolling_label}: trades={r_s.trades} pf={r_s.profit_factor:.2f} "
        f"net_pnl=${r_s.net_pnl:,.2f} 1lot_pnl=${r_1l:,.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
