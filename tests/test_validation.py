"""Interface-level tests for ``rth_backtest.validation`` and ``walk_forward_sweep``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from rth_backtest.analytics import PortfolioConfig
from rth_backtest.bar_store import RthBarStore
from rth_backtest.engine import PreparedBacktestUniverse, StrategyConfig
from rth_backtest.validation import (
    ValidationSuite,
    WalkForwardConfig,
    build_walk_forward_folds,
)
from tests.conftest import generate_synthetic_rth_universe
from walk_forward_sweep import main as sweep_main


def test_walk_forward_config_rejects_overlapping_steps_and_empty_grid() -> None:
    """step_days < test_days and empty grid_configs must raise ValueError."""
    with pytest.raises(ValueError, match="step_days must be >= test_days"):
        WalkForwardConfig(train_days=60, test_days=20, step_days=10)

    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-02", periods=120, freq="B")]
    wf = WalkForwardConfig(train_days=60, test_days=20, step_days=20)
    folds = build_walk_forward_folds(dates, wf)
    assert len(folds) == 3

    universe = generate_synthetic_rth_universe(n_days=90, symbols=("AAPL",), seed=42)
    prepared = PreparedBacktestUniverse(universe, timeframe="5m")
    suite = ValidationSuite(prepared, grid_configs=[])
    with pytest.raises(ValueError, match="grid_configs must not be empty"):
        suite.run_walk_forward(WalkForwardConfig(train_days=40, test_days=10, step_days=10))


def test_validation_suite_sweep_stress_disjoint_wfa_and_cli(tmp_path: Path) -> None:
    """48-combo sweep preserves peak_concurrent, custom grids avoid tuple leaks, WFA is disjoint."""
    universe = generate_synthetic_rth_universe(n_days=140, symbols=("AAPL", "TSLA"), seed=42)
    cfg = StrategyConfig()
    p_cfg = PortfolioConfig()
    prepared = PreparedBacktestUniverse(universe, timeframe="5m")
    suite = ValidationSuite(prepared, base_cfg=cfg, p_cfg=p_cfg)

    grid_df = suite.run_sensitivity_sweep()
    assert len(grid_df) == 48
    assert "peak_concurrent_positions" in grid_df.columns
    assert int(grid_df["peak_concurrent_positions"].to_numpy(dtype=int).max()) >= 1

    stress_df = suite.run_friction_stress_test()
    assert list(stress_df["multiplier"]) == ["1x", "2x", "3x"]

    wf_cfg = WalkForwardConfig(train_days=60, test_days=20, step_days=20, min_is_trades=2)
    folds_df, oos_res = suite.run_walk_forward(wf_cfg=wf_cfg)
    assert not folds_df.empty
    prev_test_end = ""
    for _, row in folds_df.iterrows():
        assert str(row["train_end"]) < str(row["test_start"])
        if prev_test_end:
            assert prev_test_end < str(row["test_start"])
        prev_test_end = str(row["test_end"])
    assert oos_res.summary.trading_days > 0
    assert oos_res.summary.trades > 0

    # Custom grid varying max_disp_atr (not in old 3-tuple key) works cleanly without collisions
    custom_grid = [
        StrategyConfig(max_disp_atr=0.30, min_disp_atr=0.25),
        StrategyConfig(max_disp_atr=1.20, min_disp_atr=0.25),
    ]
    custom_suite = ValidationSuite(prepared, base_cfg=cfg, p_cfg=p_cfg, grid_configs=custom_grid)
    custom_df = custom_suite.run_sensitivity_sweep()
    assert len(custom_df) == 2
    assert (
        int(custom_df["trades"].iloc[0]) != int(custom_df["trades"].iloc[1])
        or float(custom_df["net_pnl"].iloc[0]) != float(custom_df["net_pnl"].iloc[1])
    )

    # End-to-end walk_forward_sweep CLI writes canonical artifacts
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    store = RthBarStore(data_dir, timeframe="5m")
    for sym, df in universe.items():
        store.save_symbol(sym, df)

    assert (
        sweep_main(
            [
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(out_dir),
                "--train-days",
                "60",
                "--test-days",
                "20",
                "--step-days",
                "20",
                "--min-is-trades",
                "2",
            ]
        )
        == 0
    )
    for expected in (
        "portfolio_trade_log.csv",
        "portfolio_equity_curve.csv",
        "portfolio_summary.json",
        "sensitivity_grid.csv",
        "friction_stress_test.csv",
        "walk_forward_folds.csv",
        "oos_equity_curve.csv",
        "oos_trade_log.csv",
    ):
        assert (out_dir / expected).exists()
