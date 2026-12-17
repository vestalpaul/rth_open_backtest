"""Interface-level tests for ``rth_backtest.engine`` parity, caching, and multi-TF execution."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

import backtest_rth_reversal
from rth_backtest.analytics import PortfolioConfig
from rth_backtest.bar_store import RthBarStore, resample_ohlcv
from rth_backtest.engine import (
    EngineTimeframe,
    PreparedBacktestUniverse,
    StrategyConfig,
    apply_portfolio_constraints,
    compute_slippage_per_share,
    prepare_features,
    run_portfolio_backtest,
    run_ticker_backtest,
)
from tests.conftest import (
    build_session_bars,
    generate_synthetic_rth_universe,
    make_trade_record,
    make_warmup_and_test_df,
)


def test_golden_equity_baseline_parity() -> None:
    """Refactored engine must preserve exact bit-for-bit golden equity baseline metrics."""
    universe = generate_synthetic_rth_universe(n_days=140, symbols=("AAPL", "TSLA"), seed=42)
    cfg = StrategyConfig()
    p_cfg = PortfolioConfig()

    prepared = PreparedBacktestUniverse(universe, timeframe="5m")
    res = prepared.run(cfg, p_cfg)
    s = res.summary

    assert s.trading_days == 126
    assert s.trades == 7
    assert s.rejected_trades == 0
    assert s.volume_capped_trades == 0
    assert s.peak_concurrent_positions == 1
    assert s.win_rate_pct == pytest.approx(85.71428571428571)
    assert s.avg_r == pytest.approx(1.2400105927928762)
    assert s.median_r == pytest.approx(1.8572332975919297)
    assert s.profit_factor == pytest.approx(8.921591809442099)
    assert s.net_pnl == pytest.approx(862.2716807223761)
    assert s.final_equity == pytest.approx(20862.271680722377)
    assert s.total_return_pct == pytest.approx(4.311358403611876)
    assert s.cagr_pct == pytest.approx(8.80859492006769)
    assert s.sharpe_ratio == pytest.approx(2.9228545266221526)
    assert s.sortino_ratio == pytest.approx(11.30115452206051)
    assert s.calmar_ratio == pytest.approx(16.591728318407018)
    assert s.max_drawdown_dollars == pytest.approx(108.85080946667586)
    assert s.max_drawdown_pct == pytest.approx(0.5309027939117924)
    assert s.max_drawdown_days == 1
    assert s.avg_mfe_r == pytest.approx(2.334742135981746)
    assert s.avg_mae_r == pytest.approx(0.29123188983537246)

    first_3 = [
        (t.symbol, t.direction, t.session_date, round(t.net_pnl, 6), t.exit_reason)
        for t in res.trades[:3]
    ]
    assert first_3 == [
        ("AAPL", "short", "2025-01-31", 190.577854, "ema_trail"),
        ("AAPL", "long", "2025-02-05", 194.98373, "ema_trail"),
        ("TSLA", "long", "2025-02-06", 117.402559, "eod_flatten"),
    ]

    # Convenience run_portfolio_backtest matches PreparedBacktestUniverse.run identically
    std_res = run_portfolio_backtest(universe, cfg, p_cfg)
    assert std_res.trades == res.trades
    assert std_res.summary == res.summary
    pd.testing.assert_frame_equal(std_res.equity_curve, res.equity_curve)


def test_prepared_universe_feature_cache_invalidation_and_peak_concurrent() -> None:
    """Cache invalidates when atr_period/ema_period/rvol_lookback change; peak_concurrent kept."""
    universe = generate_synthetic_rth_universe(n_days=60, symbols=("AAPL", "TSLA"), seed=42)
    prepared = PreparedBacktestUniverse(universe, timeframe="5m")

    cfg_a = StrategyConfig(atr_period=14, ema_period=9, rvol_lookback_days=20)
    cfg_b = StrategyConfig(atr_period=7, ema_period=5, rvol_lookback_days=10)
    feat_a = prepared.get_features(cfg_a)
    feat_b = prepared.get_features(cfg_b)

    assert not feat_a["AAPL"]["atr14"].equals(feat_b["AAPL"]["atr14"])
    assert not feat_a["AAPL"]["ema_runner"].equals(feat_b["AAPL"]["ema_runner"])
    assert not feat_a["AAPL"]["avg_cum_vol_tod"].equals(feat_b["AAPL"]["avg_cum_vol_tod"])

    # evaluate_candidates couples constraints + analytics so peak_concurrent is never dropped
    c1 = make_trade_record("AAPL", "2025-05-01T09:40:00-04:00", "2025-05-01T10:15:00-04:00")
    c2 = make_trade_record("TSLA", "2025-05-01T09:45:00-04:00", "2025-05-01T10:20:00-04:00")
    res = prepared.evaluate_candidates(
        [c1, c2],
        PortfolioConfig(max_concurrent_positions=5),
        session_dates=["2025-05-01"],
    )
    assert res.summary.peak_concurrent_positions == 2


def test_zero_lookahead_and_tod_bar_rvol() -> None:
    """Future perturbations never alter past features/trades; ToD bar_rvol uses same HH:MM."""
    universe = generate_synthetic_rth_universe(n_days=45, symbols=("SPY",), seed=7)
    base_df = universe["SPY"].copy()
    feat_orig = prepare_features(base_df)

    perturbed = base_df.copy()
    cutoff_date = sorted(feat_orig["session_date"].unique())[-10]
    mask_future = feat_orig["session_date"] >= cutoff_date
    perturbed.loc[mask_future.to_numpy(), ["open", "high", "low", "close"]] *= 5.0
    perturbed.loc[mask_future.to_numpy(), "volume"] *= 20.0
    feat_pert = prepare_features(perturbed)

    mask_past = feat_orig["session_date"] < cutoff_date
    for col in (
        "atr14",
        "rth_open",
        "vwap",
        "avg_cum_vol_tod",
        "avg_bar_vol_tod",
        "session_rvol",
        "bar_rvol",
        "ema_runner",
    ):
        pd.testing.assert_series_equal(
            feat_orig.loc[mask_past, col],
            feat_pert.loc[mask_past, col],
            check_exact=True,
        )

    res_orig = run_portfolio_backtest({"SPY": base_df})
    res_pert = run_portfolio_backtest({"SPY": perturbed})
    past_orig = [t for t in res_orig.trades if t.session_date < cutoff_date]
    past_pert = [t for t in res_pert.trades if t.session_date < cutoff_date]
    assert len(past_orig) > 0
    assert past_orig == past_pert

    warmup_df, test_date = make_warmup_and_test_df(
        warmup_days=20, morning_vol=100_000.0, afternoon_vol=50.0
    )
    target_day = build_session_bars(
        test_date,
        opens=[100.0, 100.0],
        highs=[101.0, 101.0],
        lows=[99.0, 99.0],
        closes=[100.5, 100.5],
        volumes=[100_000.0, 100_000.0],
    )
    feat = prepare_features(pd.concat([warmup_df, target_day]))
    bar_0935 = feat[(feat["session_date"] == test_date) & (feat["bar_time"] == "09:35")].iloc[0]
    assert float(bar_0935["avg_bar_vol_tod"]) == pytest.approx(100_000.0)
    assert float(bar_0935["bar_rvol"]) == pytest.approx(1.0)


def test_conservative_execution_invariants() -> None:
    """Verify ATR slippage, 1.5x stop mult, $0.01 trade-through, 1% vol cap, and same-bar BE."""
    cfg = StrategyConfig(
        slippage_bps=3.0,
        slippage_atr_mult=0.005,
        stop_slippage_mult=1.5,
        commission_per_share=0.005,
        vwap_mode="off",
        min_disp_atr=0.20,
        max_disp_atr=1.50,
        min_session_rvol=1.10,
        min_bar_rvol=1.10,
    )
    assert compute_slippage_per_share(100.0, 10.0, cfg, is_stop=False) == pytest.approx(0.05)
    assert compute_slippage_per_share(100.0, 10.0, cfg, is_stop=True) == pytest.approx(0.075)

    warmup_df, test_date = make_warmup_and_test_df(warmup_days=20)
    cfg_atr = replace(cfg, slippage_atr_mult=0.01, stop_slippage_mult=2.0)
    day_stop = build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 99.0],
        highs=[100.2, 100.6, 100.6, 99.5],
        lows=[98.8, 99.4, 98.0, 98.0],
        closes=[99.5, 100.5, 98.5, 98.5],
        volumes=[250_000.0, 250_000.0, 500_000.0, 100_000.0],
    )
    stop_trades = run_ticker_backtest("TEST", pd.concat([warmup_df, day_stop]), cfg_atr)
    assert len(stop_trades) == 1
    st = stop_trades[0]
    assert st.exit_reason == "initial_stop"
    exp_stop_slip = compute_slippage_per_share(st.stop_price, st.atr14, cfg_atr, is_stop=True)
    assert st.gross_pnl == pytest.approx(
        ((st.stop_price - exp_stop_slip) - st.entry_fill_price) * st.shares
    )

    # Limit trade-through ($0.01) for long & short
    cfg_tt = replace(cfg, time_stop_bars=20)
    bars_touch = build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 101.0, 101.0],
        highs=[100.2, 100.6, 103.35, 102.0, 102.0],
        lows=[98.8, 99.4, 100.4, 100.8, 100.8],
        closes=[99.5, 100.5, 101.5, 101.5, 101.5],
        volumes=[250_000.0, 250_000.0, 500_000.0, 100_000.0, 100_000.0],
    )
    touch_trades = run_ticker_backtest("TEST", pd.concat([warmup_df, bars_touch]), cfg_tt)
    assert touch_trades[0].scale1_hit is False
    bars_through = bars_touch.copy()
    bars_through.iloc[2, bars_through.columns.get_loc("high")] = 103.36
    through_trades = run_ticker_backtest("TEST", pd.concat([warmup_df, bars_through]), cfg_tt)
    assert through_trades[0].scale1_hit is True

    # Short marubozu & short trade-through
    short_marubozu = build_session_bars(
        test_date,
        opens=[100.0, 100.5, 99.5, 94.0, 93.5],
        highs=[101.2, 100.6, 99.5, 94.5, 94.0],
        lows=[99.8, 99.4, 94.0, 93.2, 93.0],
        closes=[100.5, 99.5, 94.0, 93.5, 93.2],
        volumes=[250_000.0, 250_000.0, 250_000.0, 100_000.0, 100_000.0],
    )
    short_trades = run_ticker_backtest("SHT", pd.concat([warmup_df, short_marubozu]), cfg_tt)
    assert len(short_trades) == 1
    assert short_trades[0].scale1_hit is True
    assert short_trades[0].scale2_hit is True

    # Same-bar BE conservative toggle
    same_bar_be = build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 101.0],
        highs=[100.2, 100.6, 104.0, 102.0],
        lows=[98.8, 99.4, 100.4, 100.8],
        closes=[99.5, 100.5, 101.0, 101.2],
        volumes=[250_000.0, 250_000.0, 500_000.0, 100_000.0],
    )
    assert (
        run_ticker_backtest("BE", pd.concat([warmup_df, same_bar_be]), cfg)[0].exit_reason
        == "same_bar_be_stop"
    )
    assert (
        run_ticker_backtest(
            "BE",
            pd.concat([warmup_df, same_bar_be]),
            replace(cfg, conservative_same_bar_be=False),
        )[0].exit_reason
        != "same_bar_be_stop"
    )

    # 1% causal pre-entry bar-volume cap invariant to entry-bar volume
    warmup_5k, test_date_5k = make_warmup_and_test_df(warmup_days=20, morning_vol=5_000.0)
    cfg_cap = replace(cfg, dollar_risk=500.0, max_bar_vol_pct=0.01)
    day_hi_vol = build_session_bars(
        test_date_5k,
        opens=[100.0, 99.5, 100.5, 100.5],
        highs=[100.2, 100.6, 101.0, 101.0],
        lows=[98.8, 99.4, 100.0, 100.0],
        closes=[99.5, 100.5, 100.8, 100.8],
        volumes=[10_000.0, 10_000.0, 500_000.0, 100_000.0],
    )
    day_lo_vol = day_hi_vol.copy()
    day_lo_vol.iloc[2, day_lo_vol.columns.get_loc("volume")] = 100.0
    t_a = run_ticker_backtest("CAP", pd.concat([warmup_5k, day_hi_vol]), cfg_cap)
    t_b = run_ticker_backtest("CAP", pd.concat([warmup_5k, day_lo_vol]), cfg_cap)
    assert t_a == t_b
    assert t_a[0].volume_capped is True
    assert t_a[0].shares == 50


def test_gap_stops_small_shares_time_stop_ema_and_portfolio_gates() -> None:
    """Verify gap stops, small share conservation, time stop, 9-EMA trail, and portfolio rules."""
    warmup_df, test_date = make_warmup_and_test_df(warmup_days=20)
    base_cfg = StrategyConfig(
        vwap_mode="off",
        min_disp_atr=0.20,
        max_disp_atr=1.50,
        min_session_rvol=1.10,
        min_bar_rvol=1.10,
    )

    # Gap-through stop
    gap_bars = build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 97.0, 97.0],
        highs=[100.2, 100.6, 101.0, 97.5, 97.5],
        lows=[98.8, 99.4, 100.0, 96.5, 96.5],
        closes=[99.5, 100.5, 100.4, 97.0, 97.0],
        volumes=[250_000.0, 250_000.0, 250_000.0, 100_000.0, 100_000.0],
    )
    gt = run_ticker_backtest("GAP", pd.concat([warmup_df, gap_bars]), base_cfg)[0]
    assert gt.exit_reason == "initial_stop"
    stop_slip = compute_slippage_per_share(97.0, gt.atr14, base_cfg, is_stop=True)
    assert gt.gross_pnl == pytest.approx(((97.0 - stop_slip) - gt.entry_fill_price) * gt.shares)

    # Small share conservation
    for target_shares in (1, 2, 3, 5, 7):
        small_cfg = replace(base_cfg, dollar_risk=target_shares * 1.90 + 0.01, time_stop_bars=20)
        bars_scale = build_session_bars(
            test_date,
            opens=[100.0, 99.5, 100.5, 104.0, 106.0, 105.0],
            highs=[100.2, 100.6, 104.0, 106.0, 106.5, 105.5],
            lows=[98.8, 99.4, 100.5, 103.5, 105.5, 104.5],
            closes=[99.5, 100.5, 104.0, 105.8, 106.0, 105.0],
            volumes=[250_000.0, 250_000.0, 250_000.0, 100_000.0, 100_000.0, 100_000.0],
        )
        sm = run_ticker_backtest("SM", pd.concat([warmup_df, bars_scale]), small_cfg)[0]
        assert sm.shares == target_shares
        assert sm.commission == pytest.approx(2.0 * target_shares * small_cfg.commission_per_share)

    # 30-min time stop (6 bars) & MFE exemption
    flat_bars = build_session_bars(
        test_date,
        opens=[100.0, 99.5] + [100.5] * 8,
        highs=[100.2, 100.6] + [101.0] * 8,
        lows=[98.8, 99.4] + [100.1] * 8,
        closes=[99.5, 100.5] + [100.6] * 8,
        volumes=[250_000.0, 250_000.0] + [100_000.0] * 8,
    )
    ts_trade = run_ticker_backtest("TS", pd.concat([warmup_df, flat_bars]), base_cfg)[0]
    assert ts_trade.exit_reason == "time_stop"
    assert ts_trade.bars_held == 6

    mfe_exempt = flat_bars.copy()
    mfe_exempt.iloc[4, mfe_exempt.columns.get_loc("high")] = 101.6
    assert (
        run_ticker_backtest("EX", pd.concat([warmup_df, mfe_exempt]), base_cfg)[0].exit_reason
        == "eod_flatten"
    )

    # 9-EMA runner trail
    ema_bars = build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 106.0, 106.5, 106.0, 101.5, 101.5],
        highs=[100.2, 100.6, 106.0, 106.8, 107.0, 106.2, 102.0, 102.0],
        lows=[98.8, 99.4, 100.5, 105.8, 106.0, 101.5, 101.0, 101.0],
        closes=[99.5, 100.5, 106.0, 106.5, 106.8, 101.5, 101.5, 101.5],
        volumes=[250_000.0, 250_000.0, 250_000.0, 100_000.0, 100_000.0, 100_000.0, 100_000.0, 1e5],
    )
    assert (
        run_ticker_backtest("EMA", pd.concat([warmup_df, ema_bars]), base_cfg)[0].exit_reason
        == "ema_trail"
    )

    # Portfolio constraints: RVOL tie-break, same-symbol overlap, planned-risk loss, leverage
    t_a = make_trade_record(
        "AAPL", "2025-05-01T09:40:00-04:00", "2025-05-01T10:10:00-04:00", session_rvol=1.8
    )
    t_b = make_trade_record(
        "TSLA", "2025-05-01T09:40:00-04:00", "2025-05-01T10:10:00-04:00", session_rvol=3.4
    )
    acc, rej, _ = apply_portfolio_constraints(
        [t_a, t_b], PortfolioConfig(max_concurrent_positions=1)
    )
    assert [t.symbol for t in acc] == ["TSLA"]
    assert [(r.symbol, r.reject_reason) for r in rej] == [("AAPL", "max_concurrent_positions")]

    t_l = make_trade_record(
        "NVDA", "2025-05-01T09:40:00-04:00", "2025-05-01T10:00:00-04:00", direction="long"
    )
    t_s = make_trade_record(
        "NVDA", "2025-05-01T09:50:00-04:00", "2025-05-01T10:05:00-04:00", direction="short"
    )
    _, rej_sym, _ = apply_portfolio_constraints(
        [t_l, t_s], PortfolioConfig(max_concurrent_positions=5)
    )
    assert [(r.symbol, r.reject_reason) for r in rej_sym] == [("NVDA", "symbol_already_open")]

    full_losses = [
        make_trade_record(
            sym,
            f"2025-05-01T09:{40 + idx * 5:02d}:00-04:00",
            f"2025-05-01T09:{45 + idx * 5:02d}:00-04:00",
            net_pnl=-500.0,
            planned_dollar_risk=500.0,
            actual_dollar_risk=500.0,
        )
        for idx, sym in enumerate(("A", "B", "C"))
    ]
    cand_d = make_trade_record("D", "2025-05-01T10:00:00-04:00", "2025-05-01T10:15:00-04:00")
    _, rej_loss, _ = apply_portfolio_constraints(
        [*full_losses, cand_d], PortfolioConfig(max_daily_loss_r=3.0)
    )
    assert [(r.symbol, r.reject_reason) for r in rej_loss] == [("D", "max_daily_loss_r")]

    # Tiny volume-capped losses use planned_dollar_risk (-0.8R vs -4.0R actual), so 5th enters.
    tiny_capped_losses = [
        make_trade_record(
            sym,
            f"2025-05-01T09:{35 + idx * 5:02d}:00-04:00",
            f"2025-05-01T09:{40 + idx * 5:02d}:00-04:00",
            net_pnl=-20.0,
            planned_dollar_risk=100.0,
            actual_dollar_risk=20.0,
        )
        for idx, sym in enumerate(("T1", "T2", "T3", "T4"))
    ]
    cand_t5 = make_trade_record("T5", "2025-05-01T10:05:00-04:00", "2025-05-01T10:20:00-04:00")
    acc_tiny, rej_tiny, _ = apply_portfolio_constraints(
        [*tiny_capped_losses, cand_t5], PortfolioConfig(max_daily_loss_r=3.0)
    )
    assert [t.symbol for t in acc_tiny] == ["T1", "T2", "T3", "T4", "T5"]
    assert rej_tiny == []

    big_cand = make_trade_record(
        "BIG",
        "2025-05-01T09:40:00-04:00",
        "2025-05-01T09:50:00-04:00",
        entry_notional=250_000.0,
    )
    _, rej_lev, _ = apply_portfolio_constraints(
        [big_cand],
        PortfolioConfig(initial_capital=100_000.0, max_gross_leverage=2.0),
    )
    assert [(r.symbol, r.reject_reason) for r in rej_lev] == [("BIG", "max_gross_leverage")]


def test_generalized_bar_duration_1m_5m_15m_and_json_configs() -> None:
    """time_stop_minutes=30 scales cleanly to 30/6/2 bars across 1m/5m/15m; JSON round-trips."""
    tf_specs: tuple[tuple[EngineTimeframe, int, int], ...] = (
        ("1m", 1, 30),
        ("5m", 5, 6),
        ("15m", 15, 2),
    )
    for tf, mins, expected_bars in tf_specs:
        cfg = StrategyConfig(
            timeframe=tf,
            vwap_mode="off",
            min_disp_atr=0.20,
            max_disp_atr=1.50,
            min_session_rvol=1.10,
            min_bar_rvol=1.10,
            trigger_start_time="09:31" if tf == "1m" else ("09:45" if tf == "15m" else "09:35"),
            time_stop_minutes=30,
        )
        assert cfg.effective_time_stop_bars == expected_bars
        assert cfg.bar_timedelta == pd.Timedelta(minutes=mins)

        warmup_df, test_date = make_warmup_and_test_df(warmup_days=20, bar_minutes=mins)
        n_extra = expected_bars + 3
        day_bars = build_session_bars(
            test_date,
            opens=[100.0, 99.5] + [100.5] * n_extra,
            highs=[100.2, 100.6] + [101.0] * n_extra,
            lows=[98.8, 99.4] + [100.1] * n_extra,
            closes=[99.5, 100.5] + [100.6] * n_extra,
            volumes=[250_000.0, 250_000.0] + [100_000.0] * n_extra,
            bar_minutes=mins,
        )
        trades = run_ticker_backtest("TF", pd.concat([warmup_df, day_bars]), cfg)
        assert len(trades) == 1
        assert trades[0].exit_reason == "time_stop"
        assert trades[0].bars_held == expected_bars
        assert trades[0].exit_time == cast(
            pd.Timestamp,
            trades[0].entry_time + pd.Timedelta(minutes=mins * expected_bars),
        )

    # JSON round-trip on StrategyConfig and PortfolioConfig
    cfg_orig = StrategyConfig(timeframe="15m", vwap_mode="avoid_opposing", dollar_risk=250.0)
    assert StrategyConfig.from_json(cfg_orig.to_json()) == cfg_orig
    p_orig = PortfolioConfig(initial_capital=50_000.0, max_concurrent_positions=3)
    assert PortfolioConfig.from_json(p_orig.to_json()) == p_orig


def test_prepared_universe_rejects_timeframe_mismatch_and_cli_preserves_config_json_tf(
    tmp_path: Path,
) -> None:
    """PreparedBacktestUniverse rejects mismatched timeframe; CLI honors --config-json timeframe."""
    universe_5m = generate_synthetic_rth_universe(n_days=40, symbols=("AAPL",), seed=42)
    prepared_5m = PreparedBacktestUniverse(universe_5m, timeframe="5m")
    with pytest.raises(ValueError, match="does not match PreparedBacktestUniverse timeframe"):
        prepared_5m.run(StrategyConfig(timeframe="15m"))

    data_dir = tmp_path / "data_15m"
    out_dir = tmp_path / "out_15m"
    store_15m = RthBarStore(data_dir, timeframe="15m", rth_only=True)
    for sym, df_5m in universe_5m.items():
        store_15m.save_symbol(sym, resample_ohlcv(df_5m, "5m", "15m"))

    cfg_15m_path = tmp_path / "cfg_15m.json"
    cfg_15m_path.write_text(
        StrategyConfig(timeframe="15m", trigger_start_time="09:45").to_json(),
        encoding="utf-8",
    )

    rc = backtest_rth_reversal.main(
        [
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(out_dir),
            "--config-json",
            str(cfg_15m_path),
        ]
    )
    assert rc == 0
    assert (out_dir / "portfolio_summary.json").exists()
    assert (out_dir / "portfolio_equity_curve.csv").exists()
