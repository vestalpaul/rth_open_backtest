"""Interface-level tests for ``rth_backtest.analytics`` and ``rth_backtest.visualize``."""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import pytest

import visualize_backtest as vis_cli
from rth_backtest.analytics import (
    BacktestArtifacts,
    PortfolioConfig,
    compute_kpis_from_frames,
    compute_portfolio_analytics,
    pivot_sensitivity_grid,
    trades_to_dataframe,
)
from rth_backtest.engine import PreparedBacktestUniverse, StrategyConfig
from rth_backtest.validation import ValidationSuite, WalkForwardConfig
from rth_backtest.visualize import generate_tearsheets, render_html_report, render_png_tearsheet
from tests.conftest import generate_synthetic_rth_universe, make_trade_record


def test_single_kpi_source_wipeout_cagr_and_artifacts_roundtrip(tmp_path: Path) -> None:
    """Analytics summary & frame-derived KPIs match identically including wipeout CAGR -100%."""
    assert not hasattr(vis_cli, "_compute_kpis")
    assert list(trades_to_dataframe([]).columns)  # dynamic dataclass-derived columns

    wipeout_trade = make_trade_record(
        "BOOM",
        "2025-05-01T09:40:00-04:00",
        "2025-05-01T09:50:00-04:00",
        net_pnl=-120_000.0,
    )
    wipe_res = compute_portfolio_analytics(
        accepted=[wipeout_trade],
        rejected=[],
        session_dates=["2025-05-01", "2025-05-02"],
        p_cfg=PortfolioConfig(initial_capital=100_000.0),
        peak_concurrent=1,
    )
    assert wipe_res.summary.final_equity == pytest.approx(-20_000.0)
    assert wipe_res.summary.cagr_pct == pytest.approx(-100.0)

    from_frames = compute_kpis_from_frames(
        wipe_res.equity_curve,
        trades_to_dataframe(wipe_res.trades),
        initial_capital=100_000.0,
        peak_concurrent=1,
    )
    assert from_frames == wipe_res.summary

    # Full artifact bundle round-trip
    bundle = BacktestArtifacts.from_portfolio_result(wipe_res)
    bundle.save(tmp_path)
    reloaded = BacktestArtifacts.load(tmp_path)
    assert reloaded.resolved_summary() == wipe_res.summary


def test_partial_grid_and_full_tearsheet_rendering(tmp_path: Path) -> None:
    """Render PNG + HTML tearsheets from in-memory and disk BacktestArtifacts."""
    partial_grid = pd.DataFrame(
        [
            {
                "vwap_mode": "off",
                "min_disp_atr": 0.25,
                "min_session_rvol": 1.50,
                "sharpe_ratio": 1.25,
                "avg_r": 0.35,
            }
        ]
    )
    assert pivot_sensitivity_grid(partial_grid, "strict_confluence") is None
    assert pivot_sensitivity_grid(partial_grid, "off") is not None

    partial_bundle = BacktestArtifacts(sensitivity_grid=partial_grid)
    html_partial = render_html_report(tmp_path / "partial", partial_bundle)
    assert '"visible":true' in html_partial.read_text(encoding="utf-8")

    # Full tearsheets from real ValidationSuiteResult
    universe = generate_synthetic_rth_universe(n_days=140, symbols=("AAPL", "TSLA"), seed=42)
    prepared = PreparedBacktestUniverse(universe, timeframe="5m")
    suite = ValidationSuite(prepared, base_cfg=StrategyConfig(), p_cfg=PortfolioConfig())
    val_res = suite.run_all(
        wf_cfg=WalkForwardConfig(train_days=60, test_days=20, step_days=20, min_is_trades=2)
    )
    artifacts = val_res.to_artifacts()

    in_mem_dir = tmp_path / "in_mem"
    png_path = render_png_tearsheet(in_mem_dir, artifacts)
    html_path = render_html_report(in_mem_dir, artifacts)
    assert png_path.exists() and png_path.stat().st_size > 10_000
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert html_path.exists() and html_path.stat().st_size > 50_000
    assert "Portfolio Equity Curve" in html_path.read_text(encoding="utf-8")

    # Save to disk and verify CLI / generate_tearsheets(out_dir) round-trip
    disk_dir = tmp_path / "disk"
    artifacts.save(disk_dir)
    png_disk, html_disk = generate_tearsheets(disk_dir)
    assert png_disk.exists() and html_disk.exists()
    assert vis_cli.main(["--out-dir", str(disk_dir)]) == 0


def test_render_png_tearsheet_empty_sensitivity_and_wfa_emits_zero_warnings(
    tmp_path: Path,
) -> None:
    """Empty sensitivity & WFA frames (equity and options) emit zero constrained_layout warnings."""
    eq_trade = make_trade_record(
        "AAPL",
        "2026-12-10T09:40:00-05:00",
        "2026-12-10T10:15:00-05:00",
        net_pnl=125.0,
    )
    eq_res = compute_portfolio_analytics(
        accepted=[eq_trade],
        rejected=[],
        session_dates=["2026-12-10", "2026-12-11"],
        p_cfg=PortfolioConfig(initial_capital=50_000.0),
        peak_concurrent=1,
    )
    eq_art = BacktestArtifacts.from_portfolio_result(eq_res)

    opt_trade = make_trade_record(
        "SPY",
        "2026-12-10T09:50:00-05:00",
        "2026-12-10T10:30:00-05:00",
        net_pnl=250.0,
    )
    opt_trade.instrument = "long_option"
    opt_trade.exit_reason = "T1+RUNNER_LOCK+BREAKEVEN_STOP"
    opt_res = compute_portfolio_analytics(
        accepted=[opt_trade],
        rejected=[],
        session_dates=["2026-12-10", "2026-12-11"],
        p_cfg=PortfolioConfig(initial_capital=50_000.0),
        peak_concurrent=1,
    )
    opt_art = BacktestArtifacts.from_portfolio_result(opt_res)

    for label, art in (("equity", eq_art), ("options", opt_art)):
        out_sub = tmp_path / label
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            png_path = render_png_tearsheet(out_sub, art)
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert user_warnings == [], (
            f"{label} emitted UserWarnings: {[str(w.message) for w in user_warnings]}"
        )
        assert png_path.exists() and png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
