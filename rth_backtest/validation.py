"""Parameter sensitivity sweep, friction stress test, and disjoint walk-forward validation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
import pandas as pd

from rth_backtest.analytics import (
    VWAP_MODES,
    BacktestArtifacts,
    PortfolioConfig,
    PortfolioResult,
    RejectedTradeRecord,
    TradeRecord,
    compute_modified_sharpe_from_daily_returns,
    compute_portfolio_analytics,
)
from rth_backtest.engine import (
    PreparedBacktestUniverse,
    StrategyConfig,
    validate_session_date_bounds,
)

MIN_DISP_GRID: tuple[float, ...] = (0.20, 0.25, 0.30, 0.35)
MIN_RVOL_GRID: tuple[float, ...] = (1.25, 1.50, 1.75, 2.00)
FRICTION_MULTIPLIERS: tuple[float, ...] = (1.0, 2.0, 3.0)
OPTIONS_DTE_GRID: tuple[int, ...] = (2, 5, 10, 14)
OPTIONS_DELTA_GRID: tuple[float, ...] = (0.35, 0.45, 0.55, 0.65)
CREDIT_DELTA_GRID: tuple[float, ...] = (0.20, 0.25, 0.30, 0.35)


@dataclass(frozen=True)
class WalkForwardConfig:
    """Configuration for strictly disjoint chronological walk-forward folds."""

    train_days: int = 60
    test_days: int = 20
    step_days: int = 20
    anchored: bool = False
    min_is_trades: int = 10
    use_modified_sharpe: bool = False

    def __post_init__(self) -> None:
        for field_name, val in (
            ("train_days", self.train_days),
            ("test_days", self.test_days),
            ("step_days", self.step_days),
            ("min_is_trades", self.min_is_trades),
        ):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{field_name} must be an integer (not bool)")
        if not isinstance(self.anchored, bool):
            raise ValueError("anchored must be a bool")
        if not isinstance(self.use_modified_sharpe, bool):
            raise ValueError("use_modified_sharpe must be a bool")
        if self.train_days <= 0 or self.test_days <= 0 or self.step_days <= 0:
            raise ValueError("train_days, test_days, and step_days must be positive integers")
        if self.step_days < self.test_days:
            raise ValueError(
                "step_days must be >= test_days to guarantee disjoint OOS test windows"
            )
        if self.min_is_trades < 0:
            raise ValueError("min_is_trades must be non-negative")


def _score_sharpe_key(val: float, *, modified: bool) -> float:
    """Return a deterministic rounded Sharpe ranking key."""
    if not math.isfinite(val):
        return 0.0
    if modified and val < 0.0:
        return float(f"{val:.4g}")
    return round(val, 4)


def _result_modified_sharpe(res: PortfolioResult) -> float:
    """Compute Israelsen Modified Sharpe from a ``PortfolioResult`` equity curve."""
    if res.equity_curve.empty or "daily_return" not in res.equity_curve.columns:
        return 0.0
    return compute_modified_sharpe_from_daily_returns(
        res.equity_curve["daily_return"].to_numpy(dtype=float)
    )


def build_sensitivity_configs(base_cfg: StrategyConfig | None = None) -> list[StrategyConfig]:
    """Return the 48 StrategyConfig combinations for the default signal sensitivity grid."""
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


def build_options_sensitivity_configs(
    base_cfg: StrategyConfig,
    *,
    deltas: Sequence[float] | None = None,
    dte_grid: Sequence[int] | None = None,
) -> list[StrategyConfig]:
    """Build a ``target_delta x dte_days`` grid for non-equity options instruments."""
    inst = base_cfg.options.instrument
    if inst == "equity":
        raise ValueError(
            "build_options_sensitivity_configs requires options.instrument != 'equity'"
        )

    resolved_dtes = list(dte_grid) if dte_grid is not None else list(OPTIONS_DTE_GRID)
    if deltas is not None:
        resolved_deltas = list(deltas)
    elif inst == "credit_spread":
        resolved_deltas = list(CREDIT_DELTA_GRID)
    else:
        resolved_deltas = list(OPTIONS_DELTA_GRID)

    configs: list[StrategyConfig] = []
    for delta, dte in product(resolved_deltas, resolved_dtes):
        if inst == "long_option":
            opt = replace(base_cfg.options, long_delta=float(delta), dte_days=int(dte))
        elif inst == "debit_spread":
            short_d = min(
                base_cfg.options.debit_short_delta,
                max(0.05, round(float(delta) - 0.15, 4))
                if float(delta) > 0.15
                else round(float(delta) * 0.5, 4),
            )
            opt = replace(
                base_cfg.options,
                debit_long_delta=float(delta),
                debit_short_delta=short_d,
                dte_days=int(dte),
            )
        else:
            long_d = min(
                base_cfg.options.credit_long_delta,
                max(0.02, round(float(delta) - 0.10, 4))
                if float(delta) > 0.10
                else round(float(delta) * 0.5, 4),
            )
            opt = replace(
                base_cfg.options,
                credit_short_delta=float(delta),
                credit_long_delta=long_d,
                dte_days=int(dte),
            )
        configs.append(replace(base_cfg, options=opt))
    return configs


def build_walk_forward_folds(
    session_dates: Sequence[str],
    wf_cfg: WalkForwardConfig | None = None,
) -> list[tuple[list[str], list[str]]]:
    """Generate strictly disjoint chronological ``(train_dates, test_dates)`` folds."""
    wf_cfg = wf_cfg or WalkForwardConfig()
    dates = sorted(dict.fromkeys(str(d) for d in session_dates))
    n_dates = len(dates)

    folds: list[tuple[list[str], list[str]]] = []
    fold_idx = 0
    while True:
        train_start = 0 if wf_cfg.anchored else fold_idx * wf_cfg.step_days
        train_end = wf_cfg.train_days + fold_idx * wf_cfg.step_days
        test_start = train_end
        test_end = min(test_start + wf_cfg.test_days, n_dates)
        if test_start >= n_dates or test_end <= test_start:
            break
        folds.append((dates[train_start:train_end], dates[test_start:test_end]))
        if test_end == n_dates:
            break
        fold_idx += 1

    return folds


@dataclass
class ValidationSuiteResult:
    """Typed output bundle returned by ``ValidationSuite.run_all()``."""

    baseline: PortfolioResult
    sensitivity_grid: pd.DataFrame
    friction_stress: pd.DataFrame
    walk_forward_folds: pd.DataFrame
    stitched_oos: PortfolioResult

    def to_artifacts(self) -> BacktestArtifacts:
        """Convert validation suite outputs into a canonical ``BacktestArtifacts`` bundle."""
        return BacktestArtifacts.from_portfolio_result(
            self.baseline,
            sensitivity_grid=self.sensitivity_grid,
            friction_stress=self.friction_stress,
            walk_forward_folds=self.walk_forward_folds,
            oos_result=self.stitched_oos,
        )


class ValidationSuite:
    """Deep validation engine with internal ``StrategyConfig``-keyed candidate caching."""

    def __init__(
        self,
        prepared_universe: PreparedBacktestUniverse,
        base_cfg: StrategyConfig | None = None,
        p_cfg: PortfolioConfig | None = None,
        *,
        grid_configs: Sequence[StrategyConfig] | None = None,
        sweep_options: bool = False,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> None:
        s_norm, e_norm = validate_session_date_bounds(start_date, end_date)
        self.prepared_universe = prepared_universe
        self.base_cfg = base_cfg or StrategyConfig(timeframe=prepared_universe.timeframe)
        self.p_cfg = p_cfg or PortfolioConfig()
        self.start_date: str | None = s_norm
        self.end_date: str | None = e_norm
        if grid_configs is not None:
            self.grid_configs: list[StrategyConfig] = list(grid_configs)
        elif sweep_options:
            self.grid_configs = build_options_sensitivity_configs(self.base_cfg)
        else:
            self.grid_configs = build_sensitivity_configs(self.base_cfg)
        self._candidate_cache: dict[StrategyConfig, list[TradeRecord]] = {}

    def _get_candidates(self, cfg: StrategyConfig) -> list[TradeRecord]:
        if cfg not in self._candidate_cache:
            self._candidate_cache[cfg] = self.prepared_universe.generate_candidates(
                cfg,
                p_cfg=self.p_cfg,
                start_date=self.start_date,
                end_date=self.end_date,
            )
        return self._candidate_cache[cfg]

    def _evaluate_subset(
        self,
        cfg: StrategyConfig,
        session_dates: Sequence[str],
    ) -> PortfolioResult:
        date_set = set(session_dates)
        subset = [c for c in self._get_candidates(cfg) if c.session_date in date_set]
        return self.prepared_universe.evaluate_candidates(
            subset,
            self.p_cfg,
            session_dates=session_dates,
            cfg=cfg,
            start_date=self.start_date,
            end_date=self.end_date,
        )

    def run_sensitivity_sweep(
        self,
        grid_configs: Sequence[StrategyConfig] | None = None,
    ) -> pd.DataFrame:
        """Evaluate ``grid_configs`` with coupled constraints and peak_concurrent analytics."""
        configs = list(grid_configs) if grid_configs is not None else self.grid_configs
        if not configs:
            raise ValueError("grid_configs must not be empty")

        rows: list[dict[str, float | int | str]] = []
        for cfg in configs:
            candidates = self._get_candidates(cfg)
            res = self.prepared_universe.evaluate_candidates(
                candidates,
                self.p_cfg,
                cfg=cfg,
                start_date=self.start_date,
                end_date=self.end_date,
            )
            s = res.summary
            rows.append(
                {
                    "vwap_mode": cfg.vwap_mode,
                    "min_disp_atr": cfg.min_disp_atr,
                    "min_session_rvol": cfg.min_session_rvol,
                    "timeframe": cfg.timeframe,
                    "instrument": cfg.options.instrument,
                    "dte_days": cfg.options.dte_days,
                    "target_delta": cfg.options.primary_target_delta,
                    "trades": s.trades,
                    "rejected_trades": s.rejected_trades,
                    "peak_concurrent_positions": s.peak_concurrent_positions,
                    "win_rate_pct": s.win_rate_pct,
                    "avg_r": s.avg_r,
                    "median_r": s.median_r,
                    "profit_factor": s.profit_factor,
                    "net_pnl": s.net_pnl,
                    "total_return_pct": s.total_return_pct,
                    "cagr_pct": s.cagr_pct,
                    "sharpe_ratio": s.sharpe_ratio,
                    "mod_sharpe_ratio": _result_modified_sharpe(res),
                    "sortino_ratio": s.sortino_ratio,
                    "calmar_ratio": s.calmar_ratio,
                    "max_drawdown_pct": s.max_drawdown_pct,
                    "max_drawdown_days": s.max_drawdown_days,
                    "volume_capped_trades": s.volume_capped_trades,
                }
            )

        return (
            pd.DataFrame(rows)
            .sort_values(by=["sharpe_ratio", "net_pnl"], ascending=[False, False])
            .reset_index(drop=True)
        )

    def run_friction_stress_test(
        self,
        multipliers: Sequence[float] = FRICTION_MULTIPLIERS,
    ) -> pd.DataFrame:
        """Evaluate baseline strategy across slippage friction multipliers."""
        rows: list[dict[str, float | int | str]] = []
        for mult in multipliers:
            stressed_opt = (
                replace(
                    self.base_cfg.options,
                    min_half_spread=self.base_cfg.options.min_half_spread * mult,
                    spread_pct_of_mid=self.base_cfg.options.spread_pct_of_mid * mult,
                )
                if self.base_cfg.options.instrument != "equity"
                else self.base_cfg.options
            )
            stressed_cfg = replace(
                self.base_cfg,
                slippage_bps=self.base_cfg.slippage_bps * mult,
                slippage_atr_mult=self.base_cfg.slippage_atr_mult * mult,
                options=stressed_opt,
            )
            res = self.prepared_universe.run(
                stressed_cfg,
                self.p_cfg,
                start_date=self.start_date,
                end_date=self.end_date,
            )
            s = res.summary
            rows.append(
                {
                    "multiplier": f"{int(mult)}x" if float(mult).is_integer() else f"{mult:g}x",
                    "slippage_bps": stressed_cfg.slippage_bps,
                    "slippage_atr_mult": stressed_cfg.slippage_atr_mult,
                    "trades": s.trades,
                    "win_rate_pct": s.win_rate_pct,
                    "avg_r": s.avg_r,
                    "profit_factor": s.profit_factor,
                    "net_pnl": s.net_pnl,
                    "cagr_pct": s.cagr_pct,
                    "sharpe_ratio": s.sharpe_ratio,
                    "max_drawdown_pct": s.max_drawdown_pct,
                }
            )
        return pd.DataFrame(rows)

    def _select_best_fold_config(
        self,
        configs: Sequence[StrategyConfig],
        train_dates: Sequence[str],
        wf_cfg: WalkForwardConfig,
    ) -> tuple[StrategyConfig, PortfolioResult]:
        """Unified fold scorer: qualified >= min_is_trades -> fallback_nonempty -> baseline."""
        qualified: list[tuple[float, float, int, StrategyConfig, PortfolioResult]] = []
        fallback_nonempty: list[tuple[float, float, int, StrategyConfig, PortfolioResult]] = []

        for idx, cfg in enumerate(configs):
            is_res = self._evaluate_subset(cfg, train_dates)
            is_trades = is_res.summary.trades
            is_sharpe = is_res.summary.sharpe_ratio
            is_mod_sharpe = _result_modified_sharpe(is_res)
            is_pnl = is_res.summary.net_pnl

            if is_trades >= wf_cfg.min_is_trades:
                if wf_cfg.use_modified_sharpe:
                    qualified.append(
                        (
                            _score_sharpe_key(is_mod_sharpe, modified=True),
                            round(is_pnl, 2),
                            -idx,
                            cfg,
                            is_res,
                        )
                    )
                else:
                    qualified.append((is_sharpe, is_pnl, -idx, cfg, is_res))
            elif is_trades > 0:
                if wf_cfg.use_modified_sharpe:
                    fallback_nonempty.append(
                        (
                            round(is_pnl, 2),
                            _score_sharpe_key(is_mod_sharpe, modified=True),
                            -idx,
                            cfg,
                            is_res,
                        )
                    )
                else:
                    fallback_nonempty.append((is_pnl, is_sharpe, -idx, cfg, is_res))

        if qualified:
            qualified.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            _, _, _, best_cfg, best_is_res = qualified[0]
            return best_cfg, best_is_res

        if fallback_nonempty:
            fallback_nonempty.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            _, _, _, best_cfg, best_is_res = fallback_nonempty[0]
            return best_cfg, best_is_res

        baseline_cfg = self.base_cfg if self.base_cfg in configs else configs[0]
        return baseline_cfg, self._evaluate_subset(baseline_cfg, train_dates)

    def run_walk_forward(
        self,
        wf_cfg: WalkForwardConfig | None = None,
        *,
        grid_configs: Sequence[StrategyConfig] | None = None,
    ) -> tuple[pd.DataFrame, PortfolioResult]:
        """Run strictly disjoint zero-leakage walk-forward selection and OOS stitching."""
        wf_cfg = wf_cfg or WalkForwardConfig()
        configs = list(grid_configs) if grid_configs is not None else self.grid_configs
        if not configs:
            raise ValueError("grid_configs must not be empty")

        session_dates = self.prepared_universe.valid_session_dates(
            self.base_cfg,
            start_date=self.start_date,
            end_date=self.end_date,
        )
        folds = build_walk_forward_folds(session_dates, wf_cfg)

        fold_rows: list[dict[str, float | int | str]] = []
        all_oos_trades: list[TradeRecord] = []
        all_oos_rejected: list[RejectedTradeRecord] = []
        all_oos_dates: list[str] = []
        peak_oos_concurrent = 0

        for fold_num, (train_dates, test_dates) in enumerate(folds, start=1):
            best_cfg, best_is_res = self._select_best_fold_config(configs, train_dates, wf_cfg)
            oos_res = self._evaluate_subset(best_cfg, test_dates)

            all_oos_trades.extend(oos_res.trades)
            all_oos_rejected.extend(oos_res.rejected_trades)
            all_oos_dates.extend(test_dates)
            peak_oos_concurrent = max(
                peak_oos_concurrent, oos_res.summary.peak_concurrent_positions
            )

            is_cagr = best_is_res.summary.cagr_pct
            oos_cagr = oos_res.summary.cagr_pct
            wfe = (oos_cagr / is_cagr) if is_cagr > 0 else float("nan")

            fold_rows.append(
                {
                    "fold": fold_num,
                    "train_start": train_dates[0],
                    "train_end": train_dates[-1],
                    "test_start": test_dates[0],
                    "test_end": test_dates[-1],
                    "selected_vwap_mode": best_cfg.vwap_mode,
                    "selected_min_disp_atr": best_cfg.min_disp_atr,
                    "selected_min_session_rvol": best_cfg.min_session_rvol,
                    "selected_instrument": best_cfg.options.instrument,
                    "selected_dte_days": best_cfg.options.dte_days,
                    "selected_target_delta": best_cfg.options.primary_target_delta,
                    "is_trades": best_is_res.summary.trades,
                    "is_sharpe": best_is_res.summary.sharpe_ratio,
                    "is_mod_sharpe": _result_modified_sharpe(best_is_res),
                    "is_cagr_pct": is_cagr,
                    "is_net_pnl": best_is_res.summary.net_pnl,
                    "oos_trades": oos_res.summary.trades,
                    "oos_sharpe": oos_res.summary.sharpe_ratio,
                    "oos_mod_sharpe": _result_modified_sharpe(oos_res),
                    "oos_cagr_pct": oos_cagr,
                    "oos_net_pnl": oos_res.summary.net_pnl,
                    "oos_max_dd_pct": oos_res.summary.max_drawdown_pct,
                    "wfe": wfe if np.isfinite(wfe) else np.nan,
                }
            )

        if len(all_oos_dates) != len(set(all_oos_dates)):
            raise ValueError("Overlapping OOS test dates detected across walk-forward folds")

        folds_df = pd.DataFrame(fold_rows)
        stitched_oos = compute_portfolio_analytics(
            accepted=all_oos_trades,
            rejected=all_oos_rejected,
            session_dates=all_oos_dates,
            p_cfg=self.p_cfg,
            peak_concurrent=peak_oos_concurrent,
        )
        return folds_df, stitched_oos

    def run_all(self, wf_cfg: WalkForwardConfig | None = None) -> ValidationSuiteResult:
        """Execute baseline, sensitivity sweep, friction stress test, and disjoint WFA."""
        baseline = self.prepared_universe.run(
            self.base_cfg,
            self.p_cfg,
            start_date=self.start_date,
            end_date=self.end_date,
        )
        grid_df = self.run_sensitivity_sweep()
        stress_df = self.run_friction_stress_test()
        folds_df, stitched_oos = self.run_walk_forward(wf_cfg=wf_cfg)
        return ValidationSuiteResult(
            baseline=baseline,
            sensitivity_grid=grid_df,
            friction_stress=stress_df,
            walk_forward_folds=folds_df,
            stitched_oos=stitched_oos,
        )
