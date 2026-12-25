"""Thin CLI entrypoint for calendar-aligned two-sleeve portfolio combination."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from rth_backtest.analytics import BacktestArtifacts
from rth_backtest.portfolio_combine import (
    ALIGNMENT_MODES,
    AlignmentMode,
    combine_portfolio_sleeves,
    load_sleeve_from_dir,
)
from rth_backtest.visualize import generate_tearsheets

__all__ = ["main", "parse_args"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for combining two portfolio sleeves."""
    parser = argparse.ArgumentParser(
        description="Combine two portfolio sleeves with calendar alignment and orthogonality KPIs."
    )
    parser.add_argument("--sleeve-a-dir", type=Path, required=True)
    parser.add_argument("--sleeve-a-name", type=str, default="short_dte")
    parser.add_argument("--sleeve-a-capital", type=float, default=50_000.0)
    parser.add_argument("--sleeve-a-weight", type=float, default=1.0)
    parser.add_argument("--sleeve-a-equity-file", type=str, default=None)
    parser.add_argument("--sleeve-a-trades-file", type=str, default=None)
    parser.add_argument("--sleeve-b-dir", type=Path, required=True)
    parser.add_argument("--sleeve-b-name", type=str, default="equities_rth")
    parser.add_argument("--sleeve-b-capital", type=float, default=20_000.0)
    parser.add_argument("--sleeve-b-weight", type=float, default=1.0)
    parser.add_argument("--sleeve-b-equity-file", type=str, default=None)
    parser.add_argument("--sleeve-b-trades-file", type=str, default=None)
    parser.add_argument(
        "--alignment",
        choices=list(ALIGNMENT_MODES),
        default="intersection",
        help="Calendar alignment mode across sleeves (default: intersection).",
    )
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs/wave6b_combined"))
    parser.add_argument(
        "--render-tearsheet",
        action="store_true",
        help="Save BacktestArtifacts and render PNG/HTML tearsheets in --out-dir.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint combining two saved sleeve directories into canonical outputs."""
    args = parse_args(argv)
    sleeve_a = load_sleeve_from_dir(
        args.sleeve_a_dir,
        name=args.sleeve_a_name,
        initial_capital=float(args.sleeve_a_capital),
        weight=float(args.sleeve_a_weight),
        equity_file=args.sleeve_a_equity_file,
        trades_file=args.sleeve_a_trades_file,
    )
    sleeve_b = load_sleeve_from_dir(
        args.sleeve_b_dir,
        name=args.sleeve_b_name,
        initial_capital=float(args.sleeve_b_capital),
        weight=float(args.sleeve_b_weight),
        equity_file=args.sleeve_b_equity_file,
        trades_file=args.sleeve_b_trades_file,
    )
    combined = combine_portfolio_sleeves(
        sleeve_a,
        sleeve_b,
        alignment_mode=cast(AlignmentMode, args.alignment),
        start_date=args.start_date,
        end_date=args.end_date,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    combined.combined_equity_curve.to_csv(out_dir / "combined_equity_curve.csv", index=False)
    combined.combined_trades.to_csv(out_dir / "combined_trade_log.csv", index=False)
    (out_dir / "combined_summary.json").write_text(
        json.dumps(combined.to_summary_dict(), indent=2),
        encoding="utf-8",
    )

    if args.render_tearsheet:
        artifacts = BacktestArtifacts(
            equity_curve=combined.combined_equity_curve.copy(),
            trades=combined.combined_trades.copy(),
            summary=combined.combined_summary,
        )
        artifacts.save(out_dir)
        generate_tearsheets(out_dir, artifacts)

    cs = combined.combined_summary
    print(
        f"Combined Portfolio ({combined.alignment_mode}) | days={len(combined.session_dates)} "
        f"capital=${combined.combined_initial_capital:,.2f} trades={cs.trades} "
        f"net_pnl=${cs.net_pnl:,.2f} sharpe={cs.sharpe_ratio:.2f} "
        f"mod_sharpe={combined.combined_mod_sharpe:.2f} max_dd={cs.max_drawdown_pct:.2f}% "
        f"corr={combined.daily_return_corr:.3f} dd_red={combined.drawdown_reduction_pct:.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
