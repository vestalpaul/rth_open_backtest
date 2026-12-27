"""Interface-level tests for ``rth_backtest.validation`` and ``walk_forward_sweep``."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest

from backtest_rth_reversal import main as backtest_main
from combine_portfolio_sleeves import main as combine_main
from rth_backtest.analytics import (
    EQUITY_CURVE_COLUMNS,
    PortfolioConfig,
    PortfolioResult,
    compute_kpis_from_frames,
    compute_modified_sharpe_from_daily_returns,
    trades_to_dataframe,
)
from rth_backtest.bar_store import (
    ET_TZ,
    RthBarStore,
    is_market_internal_symbol,
    resolve_symbol_list,
)
from rth_backtest.engine import (
    PreparedBacktestUniverse,
    StrategyConfig,
    validate_session_date_bounds,
)
from rth_backtest.portfolio_combine import (
    SleeveSpec,
    combine_portfolio_sleeves,
    load_sleeve_from_dir,
)
from rth_backtest.schwab_sync import load_tickers
from rth_backtest.validation import (
    ValidationSuite,
    WalkForwardConfig,
    build_walk_forward_folds,
)
from tests.conftest import build_session_bars, generate_synthetic_rth_universe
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


def _build_synthetic_eq_result(
    session_dates: list[str],
    daily_pnls: list[float],
    *,
    initial_capital: float = 20_000.0,
    trades_count: int = 12,
) -> PortfolioResult:
    rows: list[dict[str, float | int | str]] = []
    equity = initial_capital
    peak = initial_capital
    for idx, (d, pnl) in enumerate(zip(session_dates, daily_pnls, strict=True)):
        prev_eq = equity
        equity += pnl
        ret = pnl / prev_eq if prev_eq > 0.0 else 0.0
        peak = max(peak, equity)
        dd_d = equity - peak
        dd_p = (dd_d / peak) * 100.0 if peak > 0.0 else 0.0
        rows.append(
            {
                "session_date": d,
                "daily_pnl": pnl,
                "daily_return": ret,
                "trades_count": 1 if idx < trades_count else 0,
                "equity": equity,
                "peak_equity": peak,
                "drawdown_dollars": dd_d,
                "drawdown_pct": dd_p,
            }
        )
    eq_df = pd.DataFrame(rows, columns=EQUITY_CURVE_COLUMNS)
    tr_df = pd.DataFrame({"net_pnl": [float(sum(daily_pnls))] * max(trades_count, 0)})
    summary = compute_kpis_from_frames(eq_df, tr_df, initial_capital=initial_capital)
    return PortfolioResult(
        trades=[],
        rejected_trades=[],
        equity_curve=eq_df,
        summary=summary,
        per_ticker=pd.DataFrame(),
    )


def test_wave6b_load_universe_excludes_internals_and_tickers_file_cli(tmp_path: Path) -> None:
    """exclude_internals drops $VIX/$TICK and --tickers-file isolates SPY 2024 dates in CLIs."""
    assert is_market_internal_symbol("$VIX")
    assert is_market_internal_symbol("$TICK")
    assert is_market_internal_symbol("nyse_tick")
    assert not is_market_internal_symbol("AAPL")

    data_dir = tmp_path / "data"
    store = RthBarStore(data_dir, timeframe="5m", rth_only=True)
    universe = generate_synthetic_rth_universe(n_days=140, symbols=("AAPL", "TSLA"), seed=42)
    for sym, df in universe.items():
        store.save_symbol(sym, df)

    # Add earlier 2024 SPY sessions (post-warmup dates in 2024)
    spy_frames = [
        build_session_bars(
            bday.strftime("%Y-%m-%d"),
            [400.0 + (i % 2)] * 78,
            [402.0 + (i % 2)] * 78,
            [399.0 + (i % 2)] * 78,
            [401.0 + (i % 2)] * 78,
            [150_000.0] * 78,
        )
        for i, bday in enumerate(pd.bdate_range("2024-01-02", periods=30, freq="B"))
    ]
    store.save_symbol("SPY", pd.concat(spy_frames).sort_index())

    # Add $VIX across 25 business days in 2023-06 with non-zero volume and reversal bars (M1c)
    vix_frames = [
        build_session_bars(
            bday.strftime("%Y-%m-%d"),
            [18.0 + (i % 3)] * 78,
            [20.0 + (i % 3)] * 78,
            [17.0 + (i % 3)] * 78,
            [19.0 + (i % 3)] * 78,
            [250_000.0] * 78,
        )
        for i, bday in enumerate(pd.bdate_range("2023-06-01", periods=25, freq="B"))
    ]
    vix_df = pd.concat(vix_frames).sort_index()
    tick_df = build_session_bars(
        "2025-01-02",
        [-300.0, 0.0, 250.0] * 26,
        [-100.0, 50.0, 400.0] * 26,
        [-500.0, -50.0, 100.0] * 26,
        [-250.0, 0.0, 300.0] * 26,
        [0.0] * 78,
    )
    store.save_symbol("$VIX", vix_df)
    store.save_symbol("$TICK", tick_df)

    filtered = store.load_universe(exclude_internals=True)
    assert set(filtered.keys()) == {"AAPL", "TSLA", "SPY"}
    assert "$VIX" not in filtered
    assert "$TICK" not in filtered

    legacy_all = store.load_universe(exclude_internals=False)
    assert "$VIX" in legacy_all
    assert "$TICK" in legacy_all

    explicit_tick = store.load_universe(symbols=["$TICK"])
    assert list(explicit_tick.keys()) == ["$TICK"]

    # Error handling for resolve_symbol_list
    with pytest.raises(ValueError, match="at least one non-empty symbol"):
        resolve_symbol_list([], None)
    with pytest.raises(FileNotFoundError, match="Tickers file not found"):
        resolve_symbol_list(None, tmp_path / "missing.txt")
    empty_tickers = tmp_path / "empty_tickers.txt"
    empty_tickers.write_text("# comment only\n   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid ticker symbols"):
        resolve_symbol_list(None, empty_tickers)

    tickers_file = tmp_path / "tickers.txt"
    tickers_file.write_text("# equities only\nAAPL # mega cap\ntsla\nAAPL\n", encoding="utf-8")
    assert resolve_symbol_list(None, tickers_file) == ["AAPL", "TSLA"]

    # W6B-HIGH-1: UTF-8 BOM safety across resolve_symbol_list and load_tickers
    bom_file = tmp_path / "bom_tickers.txt"
    bom_file.write_bytes(b"\xef\xbb\xbfNVDA\nAAPL # comment\n")
    assert resolve_symbol_list(None, bom_file) == ["NVDA", "AAPL"]
    assert load_tickers(None, bom_file) == ["NVDA", "AAPL"]
    assert resolve_symbol_list(["\ufeffnvda"], None) == ["NVDA"]

    # Backtest CLI with --tickers-file excludes SPY 2024 sessions and internals
    bt_out = tmp_path / "bt_out"
    assert (
        backtest_main(
            [
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(bt_out),
                "--tickers-file",
                str(tickers_file),
            ]
        )
        == 0
    )
    bt_eq = pd.read_csv(bt_out / "portfolio_equity_curve.csv")
    assert not bt_eq.empty
    assert str(bt_eq["session_date"].iloc[0]) >= "2025-01-01"
    assert not any(str(d).startswith("2024-") for d in bt_eq["session_date"].tolist())

    # Unscoped backtest CLI cleanly ignores $VIX/$TICK internals and 2023-$VIX dates
    bt_unscoped = tmp_path / "bt_unscoped"
    assert backtest_main(["--data-dir", str(data_dir), "--out-dir", str(bt_unscoped)]) == 0
    bt_unscoped_eq = pd.read_csv(bt_unscoped / "portfolio_equity_curve.csv")
    assert not any(str(d).startswith("2023-") for d in bt_unscoped_eq["session_date"].tolist())
    bt_trades = pd.read_csv(bt_unscoped / "portfolio_trade_log.csv")
    if not bt_trades.empty:
        assert "$VIX" not in set(bt_trades["symbol"].astype(str))
        assert "$TICK" not in set(bt_trades["symbol"].astype(str))

    # Unscoped WFA CLI cleanly ignores $VIX/$TICK internals and 2023-$VIX dates
    wfa_unscoped = tmp_path / "wfa_unscoped"
    assert (
        sweep_main(
            [
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(wfa_unscoped),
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
    wfa_unscoped_folds = pd.read_csv(wfa_unscoped / "walk_forward_folds.csv")
    assert not wfa_unscoped_folds.empty
    assert not any(
        str(d).startswith("2023-") for d in wfa_unscoped_folds["train_start"].tolist()
    )
    wfa_unscoped_trades = pd.read_csv(wfa_unscoped / "portfolio_trade_log.csv")
    if not wfa_unscoped_trades.empty:
        assert "$VIX" not in set(wfa_unscoped_trades["symbol"].astype(str))
        assert "$TICK" not in set(wfa_unscoped_trades["symbol"].astype(str))

    # WFA CLI with --tickers-file excludes SPY 2024 sessions
    wfa_out = tmp_path / "wfa_out"
    assert (
        sweep_main(
            [
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(wfa_out),
                "--tickers-file",
                str(tickers_file),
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
    folds_df = pd.read_csv(wfa_out / "walk_forward_folds.csv")
    assert not folds_df.empty
    assert str(folds_df["train_start"].iloc[0]) >= "2025-01-01"


def test_wave6b_prepared_universe_causal_warmup_date_slicing_and_hide_future(
    tmp_path: Path,
) -> None:
    """Date slicing keeps pre-T1 warmup, blocks future leaks >T2, and rejects inverted bounds."""
    universe = generate_synthetic_rth_universe(n_days=140, symbols=("AAPL", "TSLA"), seed=42)
    cfg = StrategyConfig()
    p_cfg = PortfolioConfig()
    prepared = PreparedBacktestUniverse(universe, timeframe="5m")

    full_res = prepared.run(cfg, p_cfg)
    trade_dates = sorted({t.session_date for t in full_res.trades})
    assert len(trade_dates) >= 6
    t1 = trade_dates[0]
    t2 = trade_dates[len(trade_dates) // 2]
    assert t2 < trade_dates[-1]

    sliced_res = prepared.run(cfg, p_cfg, start_date=t1, end_date=t2)
    sliced_eq_dates = sliced_res.equity_curve["session_date"].astype(str).tolist()
    assert sliced_eq_dates
    assert min(sliced_eq_dates) == t1
    assert max(sliced_eq_dates) <= t2
    assert any(t.session_date == t1 for t in sliced_res.trades)
    assert all(t1 <= t.session_date <= t2 for t in sliced_res.trades)

    # Cold-sliced raw bars starting at T1 lack ATR(14)/RVOL warmup and cannot trade on T1
    cold_raw = {
        sym: df.loc[pd.DatetimeIndex(df.index).tz_convert(ET_TZ).strftime("%Y-%m-%d") >= t1].copy()
        for sym, df in universe.items()
    }
    cold_res = PreparedBacktestUniverse(cold_raw, timeframe="5m").run(cfg, p_cfg)
    assert not any(t.session_date == t1 for t in cold_res.trades)

    # Hide-future invariance: mutate OHLC x10 and volume x100 strictly after T2
    shocked_raw: dict[str, pd.DataFrame] = {}
    for sym, df in universe.items():
        mutated = df.copy()
        et_dates = pd.DatetimeIndex(mutated.index).tz_convert(ET_TZ).strftime("%Y-%m-%d")
        future_mask = et_dates > t2
        assert bool(np.any(future_mask))
        mutated.loc[future_mask, ["open", "high", "low", "close"]] *= 10.0
        mutated.loc[future_mask, "volume"] *= 100.0
        shocked_raw[sym] = mutated

    shocked_res = PreparedBacktestUniverse(shocked_raw, timeframe="5m").run(
        cfg, p_cfg, start_date=t1, end_date=t2
    )
    pd.testing.assert_frame_equal(
        sliced_res.equity_curve, shocked_res.equity_curve, check_exact=True
    )
    pd.testing.assert_frame_equal(
        trades_to_dataframe(sliced_res.trades),
        trades_to_dataframe(shocked_res.trades),
        check_exact=True,
    )

    # ValidationSuite honors start_date/end_date consistently
    small_grid = [StrategyConfig(min_disp_atr=0.25), StrategyConfig(min_disp_atr=0.35)]
    suite = ValidationSuite(
        prepared,
        base_cfg=cfg,
        p_cfg=p_cfg,
        grid_configs=small_grid,
        start_date=t1,
        end_date=t2,
    )
    suite_res = suite.run_all(
        wf_cfg=WalkForwardConfig(train_days=20, test_days=10, step_days=10, min_is_trades=1)
    )
    base_dates = suite_res.baseline.equity_curve["session_date"].astype(str).tolist()
    assert min(base_dates) >= t1
    assert max(base_dates) <= t2
    if not suite_res.walk_forward_folds.empty:
        assert str(suite_res.walk_forward_folds["train_start"].min()) >= t1
        assert str(suite_res.walk_forward_folds["test_end"].max()) <= t2
    assert all(t1 <= t.session_date <= t2 for t in suite_res.stitched_oos.trades)
    base_grid_1x = suite_res.friction_stress.loc[suite_res.friction_stress["multiplier"] == "1x"]
    assert len(base_grid_1x) == 1
    assert int(base_grid_1x["trades"].iloc[0]) == sliced_res.summary.trades
    assert not suite_res.sensitivity_grid.empty
    assert int(suite_res.sensitivity_grid["trades"].iloc[0]) == sliced_res.summary.trades

    # CLI --start-date / --end-date flags on backtest_main and sweep_main
    data_dir = tmp_path / "slice_data"
    store = RthBarStore(data_dir, timeframe="5m", rth_only=True)
    for sym, df in universe.items():
        store.save_symbol(sym, df)
    bt_sliced_out = tmp_path / "bt_sliced"
    assert (
        backtest_main(
            [
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(bt_sliced_out),
                "--start-date",
                t1,
                "--end-date",
                t2,
            ]
        )
        == 0
    )
    bt_sliced_eq = pd.read_csv(bt_sliced_out / "portfolio_equity_curve.csv")
    assert str(bt_sliced_eq["session_date"].min()) == t1
    assert str(bt_sliced_eq["session_date"].max()) <= t2

    wfa_sliced_out = tmp_path / "wfa_sliced"
    assert (
        sweep_main(
            [
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(wfa_sliced_out),
                "--start-date",
                t1,
                "--end-date",
                t2,
                "--train-days",
                "20",
                "--test-days",
                "10",
                "--step-days",
                "10",
                "--min-is-trades",
                "1",
            ]
        )
        == 0
    )
    wfa_sliced_eq = pd.read_csv(wfa_sliced_out / "portfolio_equity_curve.csv")
    assert str(wfa_sliced_eq["session_date"].min()) >= t1
    assert str(wfa_sliced_eq["session_date"].max()) <= t2

    with pytest.raises(ValueError, match="start_date must be <= end_date"):
        validate_session_date_bounds("2025-06-01", "2025-05-01")
    with pytest.raises(ValueError, match="start_date must be <= end_date"):
        prepared.run(cfg, p_cfg, start_date="2025-06-01", end_date="2025-05-01")


def test_wave6b_equities_wfa_modified_sharpe_fixes_negative_is_inversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modified Sharpe penalizes high-variance losers when negative IS folds are ranked."""
    # Degenerate and positive/negative checks
    assert compute_modified_sharpe_from_daily_returns(np.array([0.01])) == 0.0
    assert compute_modified_sharpe_from_daily_returns(np.array([0.01, 0.01, 0.01])) == 0.0
    pos_rets = np.array([0.01, 0.02, 0.005, 0.015], dtype=float)
    assert compute_modified_sharpe_from_daily_returns(pos_rets) == pytest.approx(
        float(np.sqrt(252.0) * np.mean(pos_rets) / np.std(pos_rets, ddof=1))
    )

    # Bool validation guards on WalkForwardConfig
    with pytest.raises(ValueError, match="integer \\(not bool\\)"):
        WalkForwardConfig(min_is_trades=True)
    with pytest.raises(ValueError, match="must be a bool"):
        WalkForwardConfig(use_modified_sharpe=cast(bool, 1))

    universe = generate_synthetic_rth_universe(n_days=90, symbols=("AAPL",), seed=42)
    prepared = PreparedBacktestUniverse(universe, timeframe="5m")
    cand_a = StrategyConfig(min_disp_atr=0.25)
    cand_b = StrategyConfig(min_disp_atr=0.35)
    suite = ValidationSuite(prepared, base_cfg=cand_a, grid_configs=[cand_a, cand_b])

    # Candidate A: -$150 IS, tiny std -> MORE negative raw Sharpe, LESS negative Modified Sharpe
    pnls_a = [-10.0, -5.0, -10.0, -5.0, -10.0, -5.0, -10.0, -5.0, -10.0, -5.0] * 3
    # Candidate B: -$1,200 IS, huge std -> LESS negative raw Sharpe, MORE negative Modified Sharpe
    pnls_b = [200.0, -280.0, 200.0, -280.0, 200.0, -280.0, 200.0, -280.0, 200.0, -280.0] * 3

    def _fake_eval(cfg: StrategyConfig, session_dates: list[str]) -> PortfolioResult:
        n = len(session_dates)
        if cfg == cand_a:
            seq = (pnls_a * ((n // len(pnls_a)) + 1))[:n]
        else:
            seq = (pnls_b * ((n // len(pnls_b)) + 1))[:n]
        return _build_synthetic_eq_result(session_dates, seq, trades_count=min(n, 15))

    monkeypatch.setattr(suite, "_evaluate_subset", _fake_eval)

    # Confirm the raw Sharpe inversion actually holds on the synthetic curves
    train_dates = prepared.valid_session_dates(cand_a)[:30]
    res_a = _fake_eval(cand_a, train_dates)
    res_b = _fake_eval(cand_b, train_dates)
    assert res_a.summary.net_pnl == pytest.approx(-225.0)
    assert res_b.summary.net_pnl == pytest.approx(-1200.0)
    assert res_b.summary.sharpe_ratio > res_a.summary.sharpe_ratio
    mod_a = compute_modified_sharpe_from_daily_returns(
        res_a.equity_curve["daily_return"].to_numpy(dtype=float)
    )
    mod_b = compute_modified_sharpe_from_daily_returns(
        res_b.equity_curve["daily_return"].to_numpy(dtype=float)
    )
    assert mod_a > mod_b

    folds_raw, _ = suite.run_walk_forward(
        WalkForwardConfig(
            train_days=30, test_days=20, step_days=20, min_is_trades=5, use_modified_sharpe=False
        )
    )
    assert float(folds_raw["selected_min_disp_atr"].iloc[0]) == pytest.approx(0.35)

    folds_mod, _ = suite.run_walk_forward(
        WalkForwardConfig(
            train_days=30, test_days=20, step_days=20, min_is_trades=5, use_modified_sharpe=True
        )
    )
    assert float(folds_mod["selected_min_disp_atr"].iloc[0]) == pytest.approx(0.25)
    assert float(folds_mod["is_mod_sharpe"].iloc[0]) == pytest.approx(mod_a)
    assert np.isfinite(float(folds_mod["oos_mod_sharpe"].iloc[0]))

    grid_df = suite.run_sensitivity_sweep()
    assert "mod_sharpe_ratio" in grid_df.columns
    assert bool(np.all(np.isfinite(grid_df["mod_sharpe_ratio"].to_numpy(dtype=float))))


def test_wave6b_portfolio_combine_dollar_conservation_orthogonality_and_cli(
    tmp_path: Path,
) -> None:
    """Two-sleeve combiner conserves weighted dollars, uses prev_equity, and renders tearsheet."""
    eq_a = pd.DataFrame(
        {
            "session_date": [
                "2026-01-02",
                "2026-01-05",
                "2026-01-06",
                "2026-01-07",
                "2026-01-08",
            ],
            "daily_pnl": [500.0, -1000.0, 800.0, -400.0, 600.0],
            "trades_count": [1, 1, 1, 1, 1],
        }
    )
    tr_a = pd.DataFrame(
        {
            "symbol": ["SPY"] * 5,
            "session_date": eq_a["session_date"].tolist(),
            "net_pnl": eq_a["daily_pnl"].tolist(),
            "r_multiple": [1.0, -1.0, 1.5, -0.5, 1.2],
            "exit_reason": ["TP", "SL", "TP", "SL", "TP"],
        }
    )
    eq_b = pd.DataFrame(
        {
            "session_date": [
                "2026-01-05",
                "2026-01-06",
                "2026-01-07",
                "2026-01-08",
                "2026-01-09",
            ],
            "daily_pnl": [400.0, -320.0, 160.0, -240.0, 200.0],
            "trades_count": [1, 1, 1, 1, 1],
        }
    )
    tr_b = pd.DataFrame(
        {
            "symbol": ["AAPL"] * 5,
            "session_date": eq_b["session_date"].tolist(),
            "net_pnl": eq_b["daily_pnl"].tolist(),
            "gross_pnl": [410.0, -310.0, 170.0, -230.0, 210.0],
            "commission": [10.0, 10.0, 10.0, 10.0, 10.0],
            "r_multiple": [2.0, -1.0, 0.8, -0.9, 1.0],
            "exit_reason": ["eod_flatten", "stop_loss", "scale1", "stop_loss", "eod_flatten"],
            "volume_capped": [True, False, False, False, False],
        }
    )

    sleeve_a = SleeveSpec(
        name="short_dte", equity_curve=eq_a, trades=tr_a, initial_capital=50_000.0, weight=1.0
    )
    sleeve_b = SleeveSpec(
        name="equities_rth", equity_curve=eq_b, trades=tr_b, initial_capital=20_000.0, weight=2.5
    )

    # Intersection: 2026-01-05..2026-01-08
    inter = combine_portfolio_sleeves(sleeve_a, sleeve_b, alignment_mode="intersection")
    assert inter.combined_initial_capital == pytest.approx(100_000.0)
    assert inter.session_dates == ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
    expected_inter_pnl = 1.0 * (-1000.0 + 800.0 - 400.0 + 600.0) + 2.5 * (
        400.0 - 320.0 + 160.0 - 240.0
    )
    assert inter.combined_summary.net_pnl == pytest.approx(expected_inter_pnl)
    assert inter.daily_return_corr < 0.0
    assert inter.drawdown_reduction_pct > 0.0
    # Verify volume_capped NaN from sleeve A sanitized to False (only 1 True from sleeve B)
    assert inter.combined_summary.volume_capped_trades == 1

    # Verify compounding uses previous-day equity, not current-day equity
    ceq = inter.combined_equity_curve
    prev_eq = float(ceq["equity"].iloc[0])
    cur_eq = float(ceq["equity"].iloc[1])
    day_pnl = float(ceq["daily_pnl"].iloc[1])
    assert day_pnl == pytest.approx(0.0)
    # Check day index 2 (2026-01-07) where combined pnl is non-zero (-400 + 2.5*160 = 0)
    # Check day index 3 (2026-01-08) where combined pnl = +600 + 2.5*(-240) = 0 -> test non-zero pnl
    assert prev_eq == pytest.approx(100_000.0)
    assert cur_eq == pytest.approx(100_000.0)

    # Distinct non-zero day-2 PnL check to strictly kill M7 (pnl / equity vs pnl / prev_equity)
    eq_a2 = pd.DataFrame(
        {"session_date": ["2026-01-02", "2026-01-05"], "daily_pnl": [10_000.0, 5_000.0]}
    )
    eq_b2 = pd.DataFrame(
        {"session_date": ["2026-01-02", "2026-01-05"], "daily_pnl": [0.0, 0.0]}
    )
    res2 = combine_portfolio_sleeves(
        SleeveSpec(
            name="a", equity_curve=eq_a2, trades=pd.DataFrame(), initial_capital=50_000.0
        ),
        SleeveSpec(
            name="b", equity_curve=eq_b2, trades=pd.DataFrame(), initial_capital=50_000.0
        ),
    )
    assert float(res2.combined_equity_curve["daily_return"].iloc[1]) == pytest.approx(
        5_000.0 / 110_000.0
    )
    assert float(res2.combined_equity_curve["daily_return"].iloc[1]) != pytest.approx(
        5_000.0 / 115_000.0
    )

    # Verify trade scaling & unscaled_net_pnl provenance (strictly kills M5c)
    b_rows = inter.combined_trades.loc[inter.combined_trades["sleeve"] == "equities_rth"]
    assert str(b_rows["session_date"].iloc[0]) == "2026-01-05"
    assert len(b_rows) == 4
    assert b_rows["net_pnl"].tolist() == pytest.approx([1000.0, -800.0, 400.0, -600.0])
    assert b_rows["gross_pnl"].tolist() == pytest.approx(
        [2.5 * x for x in [410.0, -310.0, 170.0, -230.0]]
    )
    assert b_rows["commission"].tolist() == pytest.approx([25.0, 25.0, 25.0, 25.0])
    assert float(b_rows["net_pnl"].sum()) == pytest.approx(
        2.5 * float(b_rows["unscaled_net_pnl"].sum())
    )

    # Union: 2026-01-02..2026-01-09
    union = combine_portfolio_sleeves(sleeve_a, sleeve_b, alignment_mode="union")
    assert len(union.session_dates) == 6
    expected_union_pnl = 1.0 * 500.0 + expected_inter_pnl + 2.5 * 200.0
    assert union.combined_summary.net_pnl == pytest.approx(expected_union_pnl)
    assert (
        float(
            union.combined_trades.loc[
                union.combined_trades["sleeve"] == "equities_rth", "net_pnl"
            ].sum()
        )
        == pytest.approx(500.0)
    )

    # W6B-LOW-3a: explicit *_equity_curve.csv pairs with matching *_trade_log.csv
    pair_dir = tmp_path / "pair_test"
    pair_dir.mkdir()
    eq_a.to_csv(pair_dir / "oos_rolling_equity_curve.csv", index=False)
    tr_a.to_csv(pair_dir / "oos_rolling_trade_log.csv", index=False)
    tr_b.to_csv(pair_dir / "oos_anchored_trade_log.csv", index=False)
    paired_sleeve = load_sleeve_from_dir(
        pair_dir,
        name="rolling_test",
        initial_capital=50_000.0,
        equity_file="oos_rolling_equity_curve.csv",
    )
    assert set(paired_sleeve.trades["symbol"].astype(str)) == {"SPY"}

    # W6B-LOW-1: non-finite trades_count rejected with ValueError
    inf_eq = pd.DataFrame(
        {
            "session_date": ["2026-01-02"],
            "daily_pnl": [10.0],
            "trades_count": [float("inf")],
        }
    )
    with pytest.raises(ValueError, match="Invalid trades_count"):
        SleeveSpec(name="inf_cnt", equity_curve=inf_eq, trades=pd.DataFrame(), initial_capital=1e4)

    # Guard checks
    dup_eq = pd.DataFrame(
        {"session_date": ["2026-01-02", "2026-01-02"], "daily_pnl": [10.0, 20.0]}
    )
    with pytest.raises(ValueError, match="Duplicate session_date"):
        SleeveSpec(name="dup", equity_curve=dup_eq, trades=pd.DataFrame(), initial_capital=10_000.0)
    with pytest.raises(ValueError, match="weight must be a finite number >= 0"):
        SleeveSpec(
            name="neg",
            equity_curve=eq_a,
            trades=pd.DataFrame(),
            initial_capital=10_000.0,
            weight=-0.5,
        )
    with pytest.raises(ValueError, match="At least one sleeve must have weight > 0"):
        combine_portfolio_sleeves(
            SleeveSpec(
                name="a",
                equity_curve=eq_a,
                trades=pd.DataFrame(),
                initial_capital=10_000.0,
                weight=0.0,
            ),
            SleeveSpec(
                name="b",
                equity_curve=eq_b,
                trades=pd.DataFrame(),
                initial_capital=10_000.0,
                weight=0.0,
            ),
        )
    disjoint_b = SleeveSpec(
        name="disjoint",
        equity_curve=pd.DataFrame({"session_date": ["2026-02-02"], "daily_pnl": [100.0]}),
        trades=pd.DataFrame(),
        initial_capital=10_000.0,
    )
    with pytest.raises(ValueError, match="No overlapping session_dates"):
        combine_portfolio_sleeves(sleeve_a, disjoint_b, alignment_mode="intersection")

    # End-to-end CLI with --render-tearsheet
    dir_a = tmp_path / "sleeve_a"
    dir_b = tmp_path / "sleeve_b"
    out_dir = tmp_path / "combined_out"
    dir_a.mkdir()
    dir_b.mkdir()
    eq_a.to_csv(dir_a / "oos_anchored_equity_curve.csv", index=False)
    tr_a.to_csv(dir_a / "oos_anchored_trade_log.csv", index=False)
    eq_b.to_csv(dir_b / "oos_equity_curve.csv", index=False)
    tr_b.to_csv(dir_b / "oos_trade_log.csv", index=False)

    assert (
        combine_main(
            [
                "--sleeve-a-dir",
                str(dir_a),
                "--sleeve-a-capital",
                "50000",
                "--sleeve-a-weight",
                "1.0",
                "--sleeve-b-dir",
                str(dir_b),
                "--sleeve-b-capital",
                "20000",
                "--sleeve-b-weight",
                "2.5",
                "--alignment",
                "intersection",
                "--out-dir",
                str(out_dir),
                "--render-tearsheet",
            ]
        )
        == 0
    )
    for fname in (
        "combined_equity_curve.csv",
        "combined_trade_log.csv",
        "combined_summary.json",
        "backtest_tearsheet.png",
        "backtest_report.html",
    ):
        assert (out_dir / fname).exists()
