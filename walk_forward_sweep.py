"""Parameter sensitivity sweep, friction stress test, and zero-leakage walk-forward analysis."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_rth_reversal import (
    PortfolioConfig,
    PortfolioResult,
    RejectedTradeRecord,
    StrategyConfig,
    TradeRecord,
    VwapMode,
    apply_portfolio_constraints,
    build_portfolio_analytics,
    export_portfolio_results,
    generate_universe_candidates,
    get_valid_session_dates,
    load_universe_csvs,
    prepare_features,
    run_portfolio_backtest,
    trades_to_dataframe,
)

VWAP_MODES: tuple[VwapMode, ...] = ("off", "avoid_opposing", "strict_confluence")
MIN_DISP_GRID: tuple[float, ...] = (0.20, 0.25, 0.30, 0.35)
MIN_RVOL_GRID: tuple[float, ...] = (1.25, 1.50, 1.75, 2.00)
FRICTION_MULTIPLIERS: tuple[float, ...] = (1.0, 2.0, 3.0)


def precompute_universe_features(
    universe: dict[str, pd.DataFrame],
    base_cfg: StrategyConfig | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute ``prepare_features()`` once per ticker for fast parameter sweeps."""
    base_cfg = base_cfg or StrategyConfig()
    return {symbol: prepare_features(df, base_cfg) for symbol, df in sorted(universe.items())}


def build_sensitivity_configs(base_cfg: StrategyConfig | None = None) -> list[StrategyConfig]:
    """Return the 48 StrategyConfig combinations for the sensitivity grid."""
    base_cfg = base_cfg or StrategyConfig()
    return [
        replace(
            base_cfg,
            vwap_mode=vwap_mode,
            min_disp_atr=min_disp,
            min_session_rvol=min_rvol,
        )
        for vwap_mode, min_disp, min_rvol in product(VWAP_MODES, MIN_DISP_GRID, MIN_RVOL_GRID)
    ]


def run_sensitivity_sweep(
    universe: dict[str, pd.DataFrame],
    base_cfg: StrategyConfig | None = None,
    p_cfg: PortfolioConfig | None = None,
    *,
    precomputed_universe: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict[tuple[VwapMode, float, float], list[TradeRecord]], list[str]]:
    """Evaluate the 48-combo grid and return sorted summary + cached candidate lists."""
    base_cfg = base_cfg or StrategyConfig()
    p_cfg = p_cfg or PortfolioConfig()
    pre = precomputed_universe or precompute_universe_features(universe, base_cfg)
    valid_dates = get_valid_session_dates(pre)

    rows: list[dict[str, float | int | str]] = []
    candidate_cache: dict[tuple[VwapMode, float, float], list[TradeRecord]] = {}

    for cfg in build_sensitivity_configs(base_cfg):
        candidates, _ = generate_universe_candidates(universe, cfg, precomputed_universe=pre)
        key = (cfg.vwap_mode, cfg.min_disp_atr, cfg.min_session_rvol)
        candidate_cache[key] = candidates

        accepted, rejected, _ = apply_portfolio_constraints(candidates, p_cfg)
        res = build_portfolio_analytics(accepted, rejected, valid_dates, p_cfg)
        s = res.summary
        rows.append(
            {
                "vwap_mode": cfg.vwap_mode,
                "min_disp_atr": cfg.min_disp_atr,
                "min_session_rvol": cfg.min_session_rvol,
                "trades": int(s["trades"]),
                "rejected_trades": int(s["rejected_trades"]),
                "win_rate_pct": float(s["win_rate_pct"]),
                "avg_r": float(s["avg_r"]),
                "median_r": float(s["median_r"]),
                "profit_factor": float(s["profit_factor"]),
                "net_pnl": float(s["net_pnl"]),
                "total_return_pct": float(s["total_return_pct"]),
                "cagr_pct": float(s["cagr_pct"]),
                "sharpe_ratio": float(s["sharpe_ratio"]),
                "sortino_ratio": float(s["sortino_ratio"]),
                "calmar_ratio": float(s["calmar_ratio"]),
                "max_drawdown_pct": float(s["max_drawdown_pct"]),
                "max_drawdown_days": int(s["max_drawdown_days"]),
                "volume_capped_trades": int(s["volume_capped_trades"]),
            }
        )

    grid_df = pd.DataFrame(rows).sort_values(
        by=["sharpe_ratio", "net_pnl"],
        ascending=[False, False],
    ).reset_index(drop=True)
    return grid_df, candidate_cache, valid_dates


def run_friction_stress_test(
    universe: dict[str, pd.DataFrame],
    base_cfg: StrategyConfig | None = None,
    p_cfg: PortfolioConfig | None = None,
    *,
    precomputed_universe: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Evaluate baseline strategy at 1x, 2x, and 3x slippage friction."""
    base_cfg = base_cfg or StrategyConfig()
    p_cfg = p_cfg or PortfolioConfig()
    pre = precomputed_universe or precompute_universe_features(universe, base_cfg)

    rows: list[dict[str, float | int | str]] = []
    for mult in FRICTION_MULTIPLIERS:
        stressed_cfg = replace(
            base_cfg,
            slippage_bps=base_cfg.slippage_bps * mult,
            slippage_atr_mult=base_cfg.slippage_atr_mult * mult,
        )
        res = run_portfolio_backtest(universe, stressed_cfg, p_cfg, precomputed_universe=pre)
        s = res.summary
        rows.append(
            {
                "multiplier": f"{int(mult)}x",
                "slippage_bps": stressed_cfg.slippage_bps,
                "slippage_atr_mult": stressed_cfg.slippage_atr_mult,
                "trades": int(s["trades"]),
                "win_rate_pct": float(s["win_rate_pct"]),
                "avg_r": float(s["avg_r"]),
                "profit_factor": float(s["profit_factor"]),
                "net_pnl": float(s["net_pnl"]),
                "cagr_pct": float(s["cagr_pct"]),
                "sharpe_ratio": float(s["sharpe_ratio"]),
                "max_drawdown_pct": float(s["max_drawdown_pct"]),
            }
        )
    return pd.DataFrame(rows)


def build_walk_forward_folds(
    session_dates: Sequence[str],
    train_days: int = 60,
    test_days: int = 20,
    step_days: int = 20,
    anchored: bool = False,
) -> list[tuple[list[str], list[str]]]:
    """Generate strictly disjoint chronological (train_dates, test_dates) folds."""
    dates = sorted(dict.fromkeys(str(d) for d in session_dates))
    n_dates = len(dates)
    if train_days <= 0 or test_days <= 0 or step_days <= 0:
        raise ValueError("train_days, test_days, and step_days must be positive integers")
    if step_days < test_days:
        raise ValueError(
            "step_days must be >= test_days to guarantee disjoint OOS test windows"
        )

    folds: list[tuple[list[str], list[str]]] = []
    fold_idx = 0
    while True:
        train_start = 0 if anchored else fold_idx * step_days
        train_end = train_days + fold_idx * step_days
        test_start = train_end
        test_end = min(test_start + test_days, n_dates)
        if test_start >= n_dates or test_end <= test_start:
            break
        folds.append((dates[train_start:train_end], dates[test_start:test_end]))
        if test_end == n_dates:
            break
        fold_idx += 1

    return folds


def run_walk_forward(
    candidate_cache: dict[tuple[VwapMode, float, float], list[TradeRecord]],
    session_dates: Sequence[str],
    base_cfg: StrategyConfig | None = None,
    p_cfg: PortfolioConfig | None = None,
    *,
    train_days: int = 60,
    test_days: int = 20,
    step_days: int = 20,
    anchored: bool = False,
    min_is_trades: int = 10,
) -> tuple[pd.DataFrame, PortfolioResult]:
    """Run zero-leakage walk-forward parameter selection and OOS stitching."""
    base_cfg = base_cfg or StrategyConfig()
    p_cfg = p_cfg or PortfolioConfig()
    folds = build_walk_forward_folds(
        session_dates=session_dates,
        train_days=train_days,
        test_days=test_days,
        step_days=step_days,
        anchored=anchored,
    )

    if not candidate_cache:
        raise ValueError("candidate_cache must not be empty")

    baseline_key = (base_cfg.vwap_mode, base_cfg.min_disp_atr, base_cfg.min_session_rvol)
    if baseline_key not in candidate_cache:
        baseline_key = next(iter(candidate_cache))

    fold_rows: list[dict[str, float | int | str]] = []
    all_oos_trades: list[TradeRecord] = []
    all_oos_rejected: list[RejectedTradeRecord] = []
    all_oos_dates: list[str] = []
    peak_oos_concurrent = 0

    for fold_num, (train_dates, test_dates) in enumerate(folds, start=1):
        train_set = set(train_dates)
        test_set = set(test_dates)

        qualified: list[tuple[float, float, tuple[VwapMode, float, float], PortfolioResult]] = []
        fallback_nonempty: list[
            tuple[float, float, tuple[VwapMode, float, float], PortfolioResult]
        ] = []

        for key, candidates in candidate_cache.items():
            is_cands = [c for c in candidates if c.session_date in train_set]
            is_acc, is_rej, is_peak = apply_portfolio_constraints(is_cands, p_cfg)
            is_res = build_portfolio_analytics(is_acc, is_rej, train_dates, p_cfg, is_peak)
            is_trades = int(is_res.summary["trades"])
            is_sharpe = float(is_res.summary["sharpe_ratio"])
            is_pnl = float(is_res.summary["net_pnl"])

            if is_trades >= min_is_trades:
                qualified.append((is_sharpe, is_pnl, key, is_res))
            elif is_trades > 0:
                fallback_nonempty.append((is_pnl, is_sharpe, key, is_res))

        if qualified:
            qualified.sort(key=lambda item: (item[0], item[1]), reverse=True)
            _, _, best_key, best_is_res = qualified[0]
        elif fallback_nonempty:
            fallback_nonempty.sort(key=lambda item: (item[0], item[1]), reverse=True)
            _, _, best_key, best_is_res = fallback_nonempty[0]
        else:
            best_key = baseline_key
            is_cands = [c for c in candidate_cache[best_key] if c.session_date in train_set]
            is_acc, is_rej, is_peak = apply_portfolio_constraints(is_cands, p_cfg)
            best_is_res = build_portfolio_analytics(is_acc, is_rej, train_dates, p_cfg, is_peak)

        oos_cands = [c for c in candidate_cache[best_key] if c.session_date in test_set]
        oos_acc, oos_rej, oos_peak = apply_portfolio_constraints(oos_cands, p_cfg)
        oos_res = build_portfolio_analytics(oos_acc, oos_rej, test_dates, p_cfg, oos_peak)

        all_oos_trades.extend(oos_acc)
        all_oos_rejected.extend(oos_rej)
        all_oos_dates.extend(test_dates)
        peak_oos_concurrent = max(peak_oos_concurrent, oos_peak)

        is_cagr = float(best_is_res.summary["cagr_pct"])
        oos_cagr = float(oos_res.summary["cagr_pct"])
        wfe = (oos_cagr / is_cagr) if is_cagr > 0 else float("nan")

        fold_rows.append(
            {
                "fold": fold_num,
                "train_start": train_dates[0],
                "train_end": train_dates[-1],
                "test_start": test_dates[0],
                "test_end": test_dates[-1],
                "selected_vwap_mode": best_key[0],
                "selected_min_disp_atr": best_key[1],
                "selected_min_session_rvol": best_key[2],
                "is_trades": int(best_is_res.summary["trades"]),
                "is_sharpe": float(best_is_res.summary["sharpe_ratio"]),
                "is_cagr_pct": is_cagr,
                "is_net_pnl": float(best_is_res.summary["net_pnl"]),
                "oos_trades": int(oos_res.summary["trades"]),
                "oos_sharpe": float(oos_res.summary["sharpe_ratio"]),
                "oos_cagr_pct": oos_cagr,
                "oos_net_pnl": float(oos_res.summary["net_pnl"]),
                "oos_max_dd_pct": float(oos_res.summary["max_drawdown_pct"]),
                "wfe": wfe if np.isfinite(wfe) else np.nan,
            }
        )

    if len(all_oos_dates) != len(set(all_oos_dates)):
        raise ValueError("Overlapping OOS test dates detected across walk-forward folds")

    folds_df = pd.DataFrame(fold_rows)
    stitched_oos = build_portfolio_analytics(
        accepted=all_oos_trades,
        rejected=all_oos_rejected,
        session_dates=all_oos_dates,
        p_cfg=p_cfg,
        peak_concurrent=peak_oos_concurrent,
    )
    return folds_df, stitched_oos


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the sensitivity sweep and walk-forward validation."""
    parser = argparse.ArgumentParser(
        description="Run parameter sensitivity sweep, friction stress test, and walk-forward WFA."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./data/ohlcv_5m"))
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    parser.add_argument("--initial-capital", type=float, default=100_000.0)
    parser.add_argument("--dollar-risk", type=float, default=500.0)
    parser.add_argument("--train-days", type=int, default=60)
    parser.add_argument("--test-days", type=int, default=20)
    parser.add_argument("--step-days", type=int, default=20)
    parser.add_argument("--anchored", action="store_true")
    parser.add_argument("--min-is-trades", type=int, default=10)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint running baseline, 48-combo sweep, friction stress test, and WFA."""
    args = parse_args(argv)
    universe = load_universe_csvs(args.data_dir)
    base_cfg = StrategyConfig(dollar_risk=args.dollar_risk)
    p_cfg = PortfolioConfig(initial_capital=args.initial_capital)
    pre = precompute_universe_features(universe, base_cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Export baseline portfolio run so tearsheets always have baseline + OOS comparison.
    baseline_res = run_portfolio_backtest(universe, base_cfg, p_cfg, precomputed_universe=pre)
    export_portfolio_results(baseline_res, args.out_dir)

    grid_df, candidate_cache, valid_dates = run_sensitivity_sweep(
        universe,
        base_cfg,
        p_cfg,
        precomputed_universe=pre,
    )
    grid_df.to_csv(args.out_dir / "sensitivity_grid.csv", index=False)

    stress_df = run_friction_stress_test(universe, base_cfg, p_cfg, precomputed_universe=pre)
    stress_df.to_csv(args.out_dir / "friction_stress_test.csv", index=False)

    folds_df, stitched_oos = run_walk_forward(
        candidate_cache=candidate_cache,
        session_dates=valid_dates,
        base_cfg=base_cfg,
        p_cfg=p_cfg,
        train_days=args.train_days,
        test_days=args.test_days,
        step_days=args.step_days,
        anchored=args.anchored,
        min_is_trades=args.min_is_trades,
    )
    folds_df.to_csv(args.out_dir / "walk_forward_folds.csv", index=False)
    stitched_oos.equity_curve.to_csv(args.out_dir / "oos_equity_curve.csv", index=False)
    trades_to_dataframe(stitched_oos.trades).to_csv(
        args.out_dir / "oos_trade_log.csv",
        index=False,
    )

    oos_s = stitched_oos.summary
    top_sharpe = float(grid_df["sharpe_ratio"].iloc[0])
    print(
        f"Sweep Complete ({len(grid_df)} combos) | Top Sharpe={top_sharpe:.2f} "
        f"| WFA Folds={len(folds_df)} OOS Trades={oos_s['trades']} "
        f"OOS Net P&L=${oos_s['net_pnl']:,.2f} OOS Sharpe={oos_s['sharpe_ratio']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
