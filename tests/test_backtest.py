"""Comprehensive unit and integration tests for RTH Open reversal backtesting."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
import pytest

import download_schwab_5m as dschwab
from backtest_rth_reversal import (
    PortfolioConfig,
    StrategyConfig,
    TradeRecord,
    apply_portfolio_constraints,
    build_portfolio_analytics,
    compute_slippage_per_share,
    prepare_features,
    run_portfolio_backtest,
    run_ticker_backtest,
)
from download_schwab_5m import (
    MonotonicRateLimiter,
    create_schwab_client,
    fetch_with_retry,
    load_schwab_credentials,
    merge_with_existing_csv,
    parse_and_clean_candles,
    save_ohlcv_csv,
)
from visualize_backtest import _compute_kpis, generate_tearsheets, render_html_report
from walk_forward_sweep import (
    build_walk_forward_folds,
    precompute_universe_features,
    run_friction_stress_test,
    run_sensitivity_sweep,
    run_walk_forward,
)
from walk_forward_sweep import (
    main as sweep_main,
)

ET_TZ = ZoneInfo("America/New_York")


def _build_session_bars(
    session_date: str,
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    volumes: list[float],
) -> pd.DataFrame:
    """Construct a single-session 5m RTH DataFrame starting at 09:30 ET."""
    base_dt = datetime.fromisoformat(f"{session_date}T09:30:00").replace(tzinfo=ET_TZ)
    timestamps = [
        (base_dt + timedelta(minutes=5 * idx)).astimezone(UTC) for idx in range(len(opens))
    ]
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        },
        index=pd.DatetimeIndex(timestamps, name="timestamp"),
    )


def generate_synthetic_rth_universe(
    n_days: int = 140,
    symbols: tuple[str, ...] = ("AAPL", "TSLA"),
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate deterministic multi-ticker 140-day 5m RTH OHLCV data with reversal setups."""
    rng = np.random.default_rng(seed)
    bdays = pd.bdate_range("2025-01-02", periods=n_days, freq="B")
    bars_per_day = 78  # 09:30 to 15:55 inclusive

    universe: dict[str, pd.DataFrame] = {}
    for sym_idx, symbol in enumerate(symbols):
        rows: list[pd.DataFrame] = []
        price = 150.0 + sym_idx * 75.0
        for d_idx, bday in enumerate(bdays):
            session_str = bday.strftime("%Y-%m-%d")
            day_open = price * (1.0 + rng.normal(0.0, 0.002))
            opens = np.zeros(bars_per_day, dtype=float)
            highs = np.zeros(bars_per_day, dtype=float)
            lows = np.zeros(bars_per_day, dtype=float)
            closes = np.zeros(bars_per_day, dtype=float)
            volumes = np.full(bars_per_day, 120_000.0, dtype=float)

            # Create periodic high-RVOL reversal mornings after warmup so sweep/WFA stay active.
            is_reversal_day = d_idx >= 20 and (d_idx % 3 == sym_idx % 2)
            is_long_setup = (d_idx + sym_idx) % 2 == 0

            cur = day_open
            for b in range(bars_per_day):
                if is_reversal_day and b == 0:
                    # 09:30 bar displaces away from RTH open (~0.45% move).
                    move = -0.0045 * day_open if is_long_setup else 0.0045 * day_open
                    o = day_open
                    c = day_open + move
                    h = max(o, c) + 0.001 * day_open
                    l_px = min(o, c) - 0.0015 * day_open
                    vol = 280_000.0
                elif is_reversal_day and b == 1:
                    # 09:35 trigger bar reclaims RTH open cleanly.
                    o = cur
                    c = day_open + (0.0020 * day_open if is_long_setup else -0.0020 * day_open)
                    h = max(o, c) + 0.0010 * day_open
                    l_px = min(o, c) - 0.0005 * day_open
                    vol = 260_000.0
                elif is_reversal_day and 2 <= b <= 10:
                    # Post-entry follow-through or reversal so Scale 1/2/stops exercise.
                    drift = (0.0022 if is_long_setup else -0.0022) * day_open
                    if d_idx % 9 == 0:
                        drift = -drift * 1.4  # losing reversal day
                    o = cur
                    c = max(5.0, o + drift)
                    h = max(o, c) + 0.0012 * day_open
                    l_px = min(o, c) - 0.0012 * day_open
                    vol = 190_000.0
                else:
                    o = cur
                    step = rng.normal(0.0, 0.0012) * day_open
                    c = max(5.0, o + step)
                    wick_up = abs(rng.normal(0.0008, 0.0004)) * day_open
                    wick_dn = abs(rng.normal(0.0008, 0.0004)) * day_open
                    h = max(o, c) + wick_up
                    l_px = max(1.0, min(o, c) - wick_dn)
                    tod_factor = 1.6 if b < 6 else (1.3 if b > 70 else 0.9)
                    raw_vol = 100_000.0 * tod_factor * (1.0 + rng.normal(0.0, 0.1))
                    vol = float(max(20_000.0, raw_vol))

                opens[b] = round(o, 4)
                highs[b] = round(h, 4)
                lows[b] = round(l_px, 4)
                closes[b] = round(c, 4)
                volumes[b] = round(vol, 0)
                cur = closes[b]

            price = closes[-1]
            rows.append(
                _build_session_bars(
                    session_str,
                    opens.tolist(),
                    highs.tolist(),
                    lows.tolist(),
                    closes.tolist(),
                    volumes.tolist(),
                )
            )

        universe[symbol] = pd.concat(rows).sort_index()
    return universe


def _make_warmup_and_test_df(
    warmup_days: int = 20,
    morning_vol: float = 100_000.0,
    afternoon_vol: float = 100_000.0,
) -> tuple[pd.DataFrame, str]:
    """Create 20 clean warmup days (100 -> 102 range) plus one target test date."""
    bdays = pd.bdate_range("2025-03-03", periods=warmup_days + 1, freq="B")
    frames: list[pd.DataFrame] = []
    for idx, bday in enumerate(bdays[:-1]):
        s_date = bday.strftime("%Y-%m-%d")
        n_bars = 78
        base = 100.0 + (idx % 2) * 0.2
        opens = [base] * n_bars
        highs = [base + 2.0] * n_bars
        lows = [base - 2.0] * n_bars
        closes = [base + 0.5] * n_bars
        vols = [morning_vol if b <= 10 else afternoon_vol for b in range(n_bars)]
        frames.append(_build_session_bars(s_date, opens, highs, lows, closes, vols))
    last_date = str(bdays.strftime("%Y-%m-%d")[-1])
    return pd.concat(frames).sort_index(), last_date


def test_zero_lookahead_features() -> None:
    """Perturbing future days must never alter past features or past executed trades."""
    universe = generate_synthetic_rth_universe(n_days=45, symbols=("SPY",), seed=7)
    base_df = universe["SPY"].copy()
    feat_orig = prepare_features(base_df)

    # Corrupt the last 10 sessions dramatically.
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


def test_tod_bar_rvol_ignores_prior_afternoon_bars() -> None:
    """09:35 bar_rvol must compare strictly against prior days' 09:35 bars."""
    warmup_df, test_date = _make_warmup_and_test_df(
        warmup_days=20,
        morning_vol=100_000.0,
        afternoon_vol=50.0,  # Tiny afternoon volume on prior days
    )
    # Add target day 09:30 and 09:35 bars with 100_000 volume (should be 1.0x bar_rvol, not 2000x).
    target_day = _build_session_bars(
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


def test_atr_scaled_slippage_and_stop_multiplier() -> None:
    """Verify ATR-scaled slippage floor and stop_slippage_mult on stop fills."""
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
    # With price=100, atr=10 -> bps slip = 0.03, atr slip = 0.05 -> atr floor wins!
    assert compute_slippage_per_share(100.0, 10.0, cfg, is_stop=False) == pytest.approx(0.05)
    assert compute_slippage_per_share(100.0, 10.0, cfg, is_stop=True) == pytest.approx(0.075)

    warmup_df, test_date = _make_warmup_and_test_df(warmup_days=20)
    # Daily warmup range is 4.0 (high 102 - low 98), so ATR14 == 4.0.
    # For price=100, atr=4 -> bps=0.03, atr=0.02 -> let's raise atr mult so ATR floor dominates.
    cfg_atr = replace(cfg, slippage_atr_mult=0.01, stop_slippage_mult=2.0)
    # 09:30 opens 100, dips to 98.8 (-0.30 ATR), closes 99.5.
    # 09:35 closes at 100.5 > 100 (long trigger), low 99.4.
    # 09:40 entry open = 100.5; stop = 98.8 - 0.05*4 = 98.60; risk = 1.90 <= 2.0 (0.5*ATR).
    # Entry bar drops immediately to low 98.0 -> initial stop hit at 98.60 with 2x stop slippage.
    day_bars = _build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 99.0],
        highs=[100.2, 100.6, 100.6, 99.5],
        lows=[98.8, 99.4, 98.0, 98.0],
        closes=[99.5, 100.5, 98.5, 98.5],
        volumes=[250_000.0, 250_000.0, 500_000.0, 100_000.0],
    )
    df = pd.concat([warmup_df, day_bars])
    trades = run_ticker_backtest("TEST", df, cfg_atr)
    assert len(trades) == 1
    t = trades[0]
    assert t.exit_reason == "initial_stop"
    expected_entry_slip = compute_slippage_per_share(100.5, t.atr14, cfg_atr, is_stop=False)
    expected_stop_slip = compute_slippage_per_share(t.stop_price, t.atr14, cfg_atr, is_stop=True)
    assert t.entry_fill_price == pytest.approx(100.5 + expected_entry_slip)
    expected_gross = ((t.stop_price - expected_stop_slip) - t.entry_fill_price) * t.shares
    assert t.gross_pnl == pytest.approx(expected_gross)


def test_limit_trade_through_rejects_touch_and_fills_exceed() -> None:
    """Exact target touch must NOT fill Scale 1; exceeding by limit_trade_through MUST fill."""
    warmup_df, test_date = _make_warmup_and_test_df(warmup_days=20)
    base_cfg = StrategyConfig(
        vwap_mode="off",
        min_disp_atr=0.20,
        max_disp_atr=1.50,
        min_session_rvol=1.10,
        min_bar_rvol=1.10,
        limit_trade_through=0.01,
        time_stop_bars=20,
    )
    # 09:30 opens 100, low 98.8; 09:35 closes 100.5; 09:40 entry=100.5.
    # stop = 98.8 - 0.05*4 = 98.60; risk_per_share = 1.90; target_1 = 100.5 + 1.5*1.90 = 103.35.
    bars_touch = _build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 101.0, 101.0],
        highs=[100.2, 100.6, 103.35, 102.0, 102.0],  # exact touch at 103.35 (no trade-through)
        lows=[98.8, 99.4, 100.4, 100.8, 100.8],
        closes=[99.5, 100.5, 101.5, 101.5, 101.5],
        volumes=[250_000.0, 250_000.0, 500_000.0, 100_000.0, 100_000.0],
    )
    trades_touch = run_ticker_backtest("TEST", pd.concat([warmup_df, bars_touch]), base_cfg)
    assert len(trades_touch) == 1
    assert trades_touch[0].scale1_hit is False

    bars_through = bars_touch.copy()
    bars_through.iloc[2, bars_through.columns.get_loc("high")] = 103.36  # +0.01 trade-through
    trades_through = run_ticker_backtest("TEST", pd.concat([warmup_df, bars_through]), base_cfg)
    assert len(trades_through) == 1
    assert trades_through[0].scale1_hit is True


def test_bar_volume_participation_cap() -> None:
    """Causal pre-entry volume caps shares and is strictly invariant to entry-bar volume."""
    warmup_df, test_date = _make_warmup_and_test_df(warmup_days=20, morning_vol=5_000.0)
    cfg = StrategyConfig(
        vwap_mode="off",
        min_disp_atr=0.20,
        max_disp_atr=1.50,
        min_session_rvol=1.10,
        min_bar_rvol=1.10,
        dollar_risk=500.0,
        max_bar_vol_pct=0.01,
    )
    # risk_per_share = 1.90 -> risk_shares = 263.
    # Trigger bar vol = 10_000, prior TOD avg at entry bar = 5_000 -> causal vol = 5_000 -> 50 sh.
    day_bars_high_entry_vol = _build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 100.5],
        highs=[100.2, 100.6, 101.0, 101.0],
        lows=[98.8, 99.4, 100.0, 100.0],
        closes=[99.5, 100.5, 100.8, 100.8],
        volumes=[10_000.0, 10_000.0, 500_000.0, 100_000.0],
    )
    trades_a = run_ticker_backtest("TEST", pd.concat([warmup_df, day_bars_high_entry_vol]), cfg)
    assert len(trades_a) == 1
    t = trades_a[0]
    assert t.volume_capped is True
    assert t.max_vol_shares == 50
    assert t.shares == 50
    assert t.actual_dollar_risk == pytest.approx(50 * t.risk_per_share)
    assert t.r_multiple == pytest.approx(t.net_pnl / t.actual_dollar_risk)

    # Mutating ONLY entry-bar (i + 1) volume must not alter open-of-bar sizing (H-3).
    day_bars_low_entry_vol = day_bars_high_entry_vol.copy()
    day_bars_low_entry_vol.iloc[2, day_bars_low_entry_vol.columns.get_loc("volume")] = 100.0
    trades_b = run_ticker_backtest("TEST", pd.concat([warmup_df, day_bars_low_entry_vol]), cfg)
    assert trades_b == trades_a

    # When trigger bar volume is smaller than historical TOD avg, trigger bar volume governs.
    warmup_hi, test_date_hi = _make_warmup_and_test_df(warmup_days=20, morning_vol=100_000.0)
    day_bars_trig_cap = _build_session_bars(
        test_date_hi,
        opens=[100.0, 99.5, 100.5, 100.5],
        highs=[100.2, 100.6, 101.0, 101.0],
        lows=[98.8, 99.4, 100.0, 100.0],
        closes=[99.5, 100.5, 100.8, 100.8],
        volumes=[250_000.0, 8_000.0, 500_000.0, 100_000.0],
    )
    cfg_low_bar_rvol = replace(cfg, min_bar_rvol=0.05)
    trades_c = run_ticker_backtest(
        "TEST",
        pd.concat([warmup_hi, day_bars_trig_cap]),
        cfg_low_bar_rvol,
    )
    assert len(trades_c) == 1
    assert trades_c[0].max_vol_shares == 80
    assert trades_c[0].shares == 80
    assert trades_c[0].volume_capped is True


def test_same_bar_breakeven_conservative_check() -> None:
    """A bar hitting 1.5R and reversing to entry stops out when conservative_same_bar_be=True."""
    warmup_df, test_date = _make_warmup_and_test_df(warmup_days=20)
    day_bars = _build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 101.0],
        highs=[100.2, 100.6, 104.0, 102.0],  # Exceeds target_1=103.35 on entry bar
        lows=[98.8, 99.4, 100.4, 100.8],  # Also breaches entry_price=100.5 (100.4 <= 100.5)
        closes=[99.5, 100.5, 101.0, 101.2],
        volumes=[250_000.0, 250_000.0, 500_000.0, 100_000.0],
    )
    df = pd.concat([warmup_df, day_bars])

    cfg_cons = StrategyConfig(
        vwap_mode="off",
        min_disp_atr=0.20,
        max_disp_atr=1.50,
        min_session_rvol=1.10,
        min_bar_rvol=1.10,
        conservative_same_bar_be=True,
    )
    t_cons = run_ticker_backtest("TEST", df, cfg_cons)
    assert len(t_cons) == 1
    assert t_cons[0].exit_reason == "same_bar_be_stop"

    cfg_opt = replace(cfg_cons, conservative_same_bar_be=False)
    t_opt = run_ticker_backtest("TEST", df, cfg_opt)
    assert len(t_opt) == 1
    assert t_opt[0].exit_reason != "same_bar_be_stop"


def test_rvol_ranked_tie_breaking() -> None:
    """Higher session_rvol ticker (TSLA) beats alphabetically earlier AAPL on same entry_time."""
    ts_entry = cast(pd.Timestamp, pd.Timestamp("2025-05-01T13:40:00+00:00"))
    ts_exit = cast(pd.Timestamp, pd.Timestamp("2025-05-01T14:30:00+00:00"))
    ts_trig = cast(pd.Timestamp, pd.Timestamp("2025-05-01T13:35:00+00:00"))

    def _cand(symbol: str, rvol: float) -> TradeRecord:
        return TradeRecord(
            symbol=symbol,
            direction="long",
            session_date="2025-05-01",
            trigger_time=ts_trig,
            entry_time=ts_entry,
            exit_time=ts_exit,
            entry_price=100.0,
            entry_fill_price=100.05,
            stop_price=98.0,
            risk_per_share=2.0,
            atr14=4.0,
            session_rvol=rvol,
            bar_rvol=2.0,
            vwap_dist_atr=0.2,
            disp_atr=0.4,
            shares=100,
            risk_shares=100,
            max_vol_shares=500,
            volume_capped=False,
            planned_dollar_risk=500.0,
            actual_dollar_risk=200.0,
            gross_pnl=300.0,
            commission=1.0,
            net_pnl=299.0,
            r_multiple=1.495,
            mfe_r=1.8,
            mae_r=0.2,
            bars_held=10,
            scale1_hit=True,
            scale2_hit=False,
            exit_reason="eod_flatten",
            entry_notional=10_000.0,
        )

    accepted, rejected, _ = apply_portfolio_constraints(
        [_cand("AAPL", 1.80), _cand("TSLA", 3.40)],
        PortfolioConfig(max_concurrent_positions=1),
    )
    assert [t.symbol for t in accepted] == ["TSLA"]
    assert [r.symbol for r in rejected] == ["AAPL"]
    assert rejected[0].reject_reason == "max_concurrent_positions"


def test_precomputed_matches_standard_and_wfa_and_visuals(tmp_path: Path) -> None:
    """Verify bit-for-bit precomputed parity, 48-combo sweep, disjoint WFA, and tearsheets."""
    universe = generate_synthetic_rth_universe(n_days=140, symbols=("AAPL", "TSLA"), seed=42)
    cfg = StrategyConfig()
    p_cfg = PortfolioConfig()

    std_res = run_portfolio_backtest(universe, cfg, p_cfg)
    pre = precompute_universe_features(universe, cfg)
    pre_res = run_portfolio_backtest(universe, cfg, p_cfg, precomputed_universe=pre)

    assert len(std_res.trades) > 0
    assert std_res.trades == pre_res.trades
    assert std_res.summary == pre_res.summary
    pd.testing.assert_frame_equal(std_res.equity_curve, pre_res.equity_curve)

    # Sensitivity grid (48 combos), stress test (3 tiers), and WFA disjoint fold verification.
    grid_df, candidate_cache, valid_dates = run_sensitivity_sweep(
        universe, cfg, p_cfg, precomputed_universe=pre
    )
    assert len(grid_df) == 48

    stress_df = run_friction_stress_test(universe, cfg, p_cfg, precomputed_universe=pre)
    assert list(stress_df["multiplier"]) == ["1x", "2x", "3x"]

    folds_df, oos_res = run_walk_forward(
        candidate_cache=candidate_cache,
        session_dates=valid_dates,
        base_cfg=cfg,
        p_cfg=p_cfg,
        train_days=60,
        test_days=20,
        step_days=20,
        min_is_trades=2,
    )
    assert not folds_df.empty
    prev_test_end = ""
    for _, row in folds_df.iterrows():
        assert str(row["train_end"]) < str(row["test_start"])
        if prev_test_end:
            assert prev_test_end < str(row["test_start"])
        prev_test_end = str(row["test_end"])
    assert int(oos_res.summary["trading_days"]) > 0
    assert int(oos_res.summary["trades"]) > 0

    # End-to-end CLI sweep + visualization generation in tmp_path.
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    for sym, df in universe.items():
        out = df.copy()
        utc_ts = pd.DatetimeIndex(out.index).tz_convert(UTC)
        out.insert(0, "timestamp", utc_ts.strftime("%Y-%m-%dT%H:%M:%S+00:00"))
        out.to_csv(data_dir / f"{sym}_5m.csv", index=False)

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

    png_path, html_path = generate_tearsheets(out_dir)
    assert png_path.exists() and png_path.stat().st_size > 10_000
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert html_path.exists() and html_path.stat().st_size > 50_000
    assert "Portfolio Equity Curve" in html_path.read_text(encoding="utf-8")


def test_downloader_helpers_offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify credential validation and strict RTH candle filtering without Schwab API calls."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SCHWAB_API_KEY", raising=False)
    monkeypatch.delenv("SCHWAB_APP_SECRET", raising=False)
    with pytest.raises(OSError):
        load_schwab_credentials()

    # Build 3 candles: 09:25 ET (premarket), 09:30 ET (RTH), 16:00 ET (after-hours).
    dt_pre = datetime(2025, 6, 2, 9, 25, tzinfo=ET_TZ)
    dt_rth = datetime(2025, 6, 2, 9, 30, tzinfo=ET_TZ)
    dt_post = datetime(2025, 6, 2, 16, 0, tzinfo=ET_TZ)
    candles = [
        {
            "datetime": int(dt.astimezone(UTC).timestamp() * 1000),
            "open": 100.0,
            "high": 101.0,
            "low": 99.5,
            "close": 100.5,
            "volume": 1000,
        }
        for dt in (dt_pre, dt_rth, dt_post)
    ]
    cleaned = parse_and_clean_candles(candles)
    assert len(cleaned) == 1
    first_et = cast(pd.Timestamp, pd.DatetimeIndex(cleaned.index).tz_convert(ET_TZ)[0])
    assert first_et.to_pydatetime().time() == time(9, 30)


def _make_trade_record(
    symbol: str,
    entry_iso: str,
    exit_iso: str,
    *,
    direction: Literal["long", "short"] = "long",
    session_date: str = "2025-05-01",
    session_rvol: float = 2.0,
    net_pnl: float = 100.0,
    planned_dollar_risk: float = 500.0,
    actual_dollar_risk: float = 500.0,
    entry_notional: float = 10_000.0,
    exit_reason: str = "eod_flatten",
) -> TradeRecord:
    """Create a synthetic TradeRecord for deterministic portfolio-constraint tests."""
    entry_ts = cast(pd.Timestamp, pd.Timestamp(entry_iso))
    exit_ts = cast(pd.Timestamp, pd.Timestamp(exit_iso))
    trig_ts = cast(pd.Timestamp, entry_ts - pd.Timedelta(minutes=5))
    r_mult = net_pnl / actual_dollar_risk if actual_dollar_risk > 0 else 0.0
    return TradeRecord(
        symbol=symbol,
        direction=direction,
        session_date=session_date,
        trigger_time=trig_ts,
        entry_time=entry_ts,
        exit_time=exit_ts,
        entry_price=100.0,
        entry_fill_price=100.05,
        stop_price=98.0 if direction == "long" else 102.0,
        risk_per_share=2.0,
        atr14=4.0,
        session_rvol=session_rvol,
        bar_rvol=2.0,
        vwap_dist_atr=0.2,
        disp_atr=0.4,
        shares=max(1, int(entry_notional // 100.0)),
        risk_shares=250,
        max_vol_shares=500,
        volume_capped=actual_dollar_risk < planned_dollar_risk,
        planned_dollar_risk=planned_dollar_risk,
        actual_dollar_risk=actual_dollar_risk,
        gross_pnl=net_pnl + 1.0,
        commission=1.0,
        net_pnl=net_pnl,
        r_multiple=r_mult,
        mfe_r=1.0,
        mae_r=0.2,
        bars_held=1,
        scale1_hit=False,
        scale2_hit=False,
        exit_reason=exit_reason,
        entry_notional=entry_notional,
    )


def test_exit_time_bar_end_prevents_same_bar_and_close_lookahead() -> None:
    """Bar-end exit_time prevents same-bar concurrency bypass and 5m settlement lookahead (C-1)."""
    warmup_df, test_date = _make_warmup_and_test_df(warmup_days=20)
    cfg = StrategyConfig(
        vwap_mode="off",
        min_disp_atr=0.20,
        max_disp_atr=1.50,
        min_session_rvol=1.10,
        min_bar_rvol=1.10,
    )
    # Same-bar initial stop on bar 2 (09:40 ET): exit_time must be 09:45 ET, never 09:40 ET.
    day_stop = _build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 99.0],
        highs=[100.2, 100.6, 100.6, 99.5],
        lows=[98.8, 99.4, 98.0, 98.0],
        closes=[99.5, 100.5, 98.5, 98.5],
        volumes=[250_000.0, 250_000.0, 250_000.0, 100_000.0],
    )
    day_hold = _build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 100.8],
        highs=[100.2, 100.6, 101.2, 101.5],
        lows=[98.8, 99.4, 100.2, 100.5],
        closes=[99.5, 100.5, 100.8, 101.2],
        volumes=[200_000.0, 200_000.0, 200_000.0, 100_000.0],
    )
    res = run_portfolio_backtest(
        {"TSLA": pd.concat([warmup_df, day_stop]), "AAPL": pd.concat([warmup_df, day_hold])},
        cfg,
        PortfolioConfig(max_concurrent_positions=1),
    )
    assert len(res.trades) == 1
    assert res.trades[0].symbol == "TSLA"
    assert res.trades[0].exit_reason == "initial_stop"
    assert res.trades[0].exit_time == res.trades[0].entry_time + pd.Timedelta(minutes=5)
    assert [r.symbol for r in res.rejected_trades] == ["AAPL"]
    assert res.rejected_trades[0].reject_reason == "max_concurrent_positions"

    # Close-of-bar time_stop at 10:05 bar close (10:10 ET) must block 10:05 open, allow 10:10 open.
    t_a = _make_trade_record(
        "A",
        "2025-05-01T09:40:00-04:00",
        "2025-05-01T10:10:00-04:00",
        exit_reason="time_stop",
    )
    t_b_early = _make_trade_record(
        "B",
        "2025-05-01T10:05:00-04:00",
        "2025-05-01T10:20:00-04:00",
    )
    t_c_settled = _make_trade_record(
        "C",
        "2025-05-01T10:10:00-04:00",
        "2025-05-01T10:25:00-04:00",
    )
    acc, rej, peak = apply_portfolio_constraints(
        [t_a, t_b_early, t_c_settled],
        PortfolioConfig(max_concurrent_positions=1),
    )
    assert [t.symbol for t in acc] == ["A", "C"]
    assert [(r.symbol, r.reject_reason) for r in rej] == [("B", "max_concurrent_positions")]
    assert peak == 1


def test_entry_bar_marubozu_no_false_be_stop_and_short_trade_through() -> None:
    """Zero-drawdown entry-bar marubozus must not trigger same_bar_be_stop (H-1) + short limits."""
    warmup_df, test_date = _make_warmup_and_test_df(warmup_days=20)
    cfg = StrategyConfig(
        vwap_mode="off",
        min_disp_atr=0.20,
        max_disp_atr=1.50,
        min_session_rvol=1.10,
        min_bar_rvol=1.10,
        conservative_same_bar_be=True,
        limit_trade_through=0.01,
        time_stop_bars=20,
    )

    # Long marubozu: entry=100.5, low=100.5 (no dip), high=106.0 -> hits Scale 1 (103.35) & 2.
    long_marubozu = _build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 106.0, 106.5],
        highs=[100.2, 100.6, 106.0, 106.8, 107.0],
        lows=[98.8, 99.4, 100.5, 105.5, 106.0],
        closes=[99.5, 100.5, 106.0, 106.5, 106.8],
        volumes=[250_000.0, 250_000.0, 250_000.0, 100_000.0, 100_000.0],
    )
    long_trades = run_ticker_backtest("LNG", pd.concat([warmup_df, long_marubozu]), cfg)
    assert len(long_trades) == 1
    assert long_trades[0].scale1_hit is True
    assert long_trades[0].scale2_hit is True
    assert long_trades[0].exit_reason == "eod_flatten"
    assert long_trades[0].bars_held == 3

    # Short marubozu: 09:30 spikes up to 101.2, 09:35 closes 99.5 < 100, entry=99.5.
    # stop = 101.2 + 0.05*4 = 101.40, risk = 1.90, target_1 = 96.65, target_2 = 94.75.
    short_marubozu = _build_session_bars(
        test_date,
        opens=[100.0, 100.5, 99.5, 94.0, 93.5],
        highs=[101.2, 100.6, 99.5, 94.5, 94.0],
        lows=[99.8, 99.4, 94.0, 93.2, 93.0],
        closes=[100.5, 99.5, 94.0, 93.5, 93.2],
        volumes=[250_000.0, 250_000.0, 250_000.0, 100_000.0, 100_000.0],
    )
    short_trades = run_ticker_backtest("SHT", pd.concat([warmup_df, short_marubozu]), cfg)
    assert len(short_trades) == 1
    assert short_trades[0].direction == "short"
    assert short_trades[0].scale1_hit is True
    assert short_trades[0].scale2_hit is True
    assert short_trades[0].exit_reason == "eod_flatten"

    # Short limit trade-through: exact touch at 96.65 must NOT fill; 96.64 MUST fill.
    short_touch = _build_session_bars(
        test_date,
        opens=[100.0, 100.5, 99.5, 98.0, 98.0],
        highs=[101.2, 100.6, 99.5, 98.5, 98.5],
        lows=[99.8, 99.4, 96.65, 97.5, 97.5],
        closes=[100.5, 99.5, 98.0, 98.0, 98.0],
        volumes=[250_000.0, 250_000.0, 250_000.0, 100_000.0, 100_000.0],
    )
    s_touch = run_ticker_backtest("SHT", pd.concat([warmup_df, short_touch]), cfg)
    assert len(s_touch) == 1 and s_touch[0].scale1_hit is False

    short_through = short_touch.copy()
    short_through.iloc[2, short_through.columns.get_loc("low")] = 96.64
    s_through = run_ticker_backtest("SHT", pd.concat([warmup_df, short_through]), cfg)
    assert len(s_through) == 1 and s_through[0].scale1_hit is True


def test_walk_forward_rejects_overlapping_step_and_empty_cache() -> None:
    """step_days < test_days and empty candidate_cache must raise ValueError (H-2, L-2)."""
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-02", periods=120, freq="B")]
    with pytest.raises(ValueError, match="step_days must be >= test_days"):
        build_walk_forward_folds(dates, train_days=60, test_days=20, step_days=10)

    with pytest.raises(ValueError, match="candidate_cache must not be empty"):
        run_walk_forward({}, dates, train_days=60, test_days=20, step_days=20)


def test_tz_naive_datetime_index_normalization() -> None:
    """tz-naive UTC DatetimeIndex must localize cleanly without TypeError (H-4)."""
    naive_ts = pd.date_range("2025-06-02 13:30:00", periods=10, freq="5min")
    naive_df = pd.DataFrame(
        {
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.5] * 10,
            "volume": [50_000.0] * 10,
        },
        index=naive_ts,
    )
    feat = prepare_features(naive_df)
    assert len(feat) == 10
    assert str(pd.DatetimeIndex(feat.index).tz) == "America/New_York"
    assert feat["bar_time"].iloc[0] == "09:30"


def test_portfolio_constraints_same_symbol_planned_loss_blowup_and_partial_grid(
    tmp_path: Path,
) -> None:
    """Verify M-2 same-symbol block, M-3 planned-risk daily loss, M-4 wipeout CAGR, L-2 heatmap."""
    # M-2: Opposing Long + Short on same symbol overlapping must reject second trade.
    t_long = _make_trade_record(
        "NVDA",
        "2025-05-01T09:40:00-04:00",
        "2025-05-01T10:00:00-04:00",
        direction="long",
    )
    t_short_overlap = _make_trade_record(
        "NVDA",
        "2025-05-01T09:50:00-04:00",
        "2025-05-01T10:05:00-04:00",
        direction="short",
    )
    t_short_after = _make_trade_record(
        "NVDA",
        "2025-05-01T10:00:00-04:00",
        "2025-05-01T10:15:00-04:00",
        direction="short",
    )
    acc, rej, _ = apply_portfolio_constraints(
        [t_long, t_short_overlap, t_short_after],
        PortfolioConfig(max_concurrent_positions=5),
    )
    assert [(t.symbol, t.direction) for t in acc] == [("NVDA", "long"), ("NVDA", "short")]
    assert [(r.symbol, r.reject_reason) for r in rej] == [("NVDA", "symbol_already_open")]

    # M-3: Three tiny -$5 volume-capped trades (-1.0 trade R each, -0.03 planned R total)
    # must NOT halt the day under max_daily_loss_r=3.0; three full -$500 losses MUST halt it.
    tiny_losses = [
        _make_trade_record(
            sym,
            f"2025-05-01T09:{40 + idx * 5:02d}:00-04:00",
            f"2025-05-01T09:{45 + idx * 5:02d}:00-04:00",
            net_pnl=-5.0,
            planned_dollar_risk=500.0,
            actual_dollar_risk=5.0,
        )
        for idx, sym in enumerate(("A", "B", "C"))
    ]
    cand_d = _make_trade_record(
        "D",
        "2025-05-01T10:00:00-04:00",
        "2025-05-01T10:15:00-04:00",
        net_pnl=1000.0,
    )
    acc_tiny, rej_tiny, _ = apply_portfolio_constraints(
        [*tiny_losses, cand_d],
        PortfolioConfig(max_daily_loss_r=3.0, max_daily_trades=10),
    )
    assert "D" in [t.symbol for t in acc_tiny]
    assert rej_tiny == []

    full_losses = [
        _make_trade_record(
            sym,
            f"2025-05-01T09:{40 + idx * 5:02d}:00-04:00",
            f"2025-05-01T09:{45 + idx * 5:02d}:00-04:00",
            net_pnl=-500.0,
            planned_dollar_risk=500.0,
            actual_dollar_risk=500.0,
        )
        for idx, sym in enumerate(("A", "B", "C"))
    ]
    _, rej_full, _ = apply_portfolio_constraints(
        [*full_losses, cand_d],
        PortfolioConfig(max_daily_loss_r=3.0, max_daily_trades=10),
    )
    assert [(r.symbol, r.reject_reason) for r in rej_full] == [("D", "max_daily_loss_r")]

    # Verify max_daily_trades and max_gross_leverage gates as well.
    _, rej_daily, _ = apply_portfolio_constraints(
        [
            _make_trade_record("X", "2025-05-01T09:40:00-04:00", "2025-05-01T09:45:00-04:00"),
            _make_trade_record("Y", "2025-05-01T09:50:00-04:00", "2025-05-01T09:55:00-04:00"),
        ],
        PortfolioConfig(max_daily_trades=1),
    )
    assert [(r.symbol, r.reject_reason) for r in rej_daily] == [("Y", "max_daily_trades")]

    _, rej_lev, _ = apply_portfolio_constraints(
        [
            _make_trade_record(
                "BIG",
                "2025-05-01T09:40:00-04:00",
                "2025-05-01T09:50:00-04:00",
                entry_notional=250_000.0,
            )
        ],
        PortfolioConfig(initial_capital=100_000.0, max_gross_leverage=2.0),
    )
    assert [(r.symbol, r.reject_reason) for r in rej_lev] == [("BIG", "max_gross_leverage")]

    # M-4: Wipeout (final_equity <= 0) must report cagr_pct == -100.0 in engine & visualizer.
    wipeout_trade = _make_trade_record(
        "BOOM",
        "2025-05-01T09:40:00-04:00",
        "2025-05-01T09:50:00-04:00",
        net_pnl=-120_000.0,
    )
    wipe_res = build_portfolio_analytics(
        accepted=[wipeout_trade],
        rejected=[],
        session_dates=["2025-05-01", "2025-05-02"],
        p_cfg=PortfolioConfig(initial_capital=100_000.0),
    )
    assert float(wipe_res.summary["final_equity"]) == pytest.approx(-20_000.0)
    assert float(wipe_res.summary["cagr_pct"]) == pytest.approx(-100.0)
    vis_kpis = _compute_kpis(
        wipe_res.equity_curve,
        pd.DataFrame([{"net_pnl": -120_000.0, "r_multiple": -240.0}]),
    )
    assert float(vis_kpis["cagr_pct"]) == pytest.approx(-100.0)

    # L-2: Partial sensitivity grid without "strict_confluence" must render a visible trace.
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
    html_path = render_html_report(
        out_dir=tmp_path,
        eq_df=pd.DataFrame(),
        trade_df=pd.DataFrame(),
        oos_eq_df=pd.DataFrame(),
        grid_df=partial_grid,
        stress_df=pd.DataFrame(),
    )
    html_text = html_path.read_text(encoding="utf-8")
    assert '"visible":true' in html_text


def test_gap_stops_small_shares_time_stop_and_ema_trail() -> None:
    """Cover gap-through stops, small share conservation, time stop + MFE exemption, 9-EMA trail."""
    warmup_df, test_date = _make_warmup_and_test_df(warmup_days=20)
    base_cfg = StrategyConfig(
        vwap_mode="off",
        min_disp_atr=0.20,
        max_disp_atr=1.50,
        min_session_rvol=1.10,
        min_bar_rvol=1.10,
        conservative_same_bar_be=True,
        limit_trade_through=0.01,
    )

    # 1. Gap-through-stop (long): bar 3 opens at 97.0 below stop 98.60 -> fills off 97.0 open.
    gap_bars = _build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 97.0, 97.0],
        highs=[100.2, 100.6, 101.0, 97.5, 97.5],
        lows=[98.8, 99.4, 100.0, 96.5, 96.5],
        closes=[99.5, 100.5, 100.4, 97.0, 97.0],
        volumes=[250_000.0, 250_000.0, 250_000.0, 100_000.0, 100_000.0],
    )
    gap_trades = run_ticker_backtest("GAP", pd.concat([warmup_df, gap_bars]), base_cfg)
    assert len(gap_trades) == 1
    gt = gap_trades[0]
    assert gt.exit_reason == "initial_stop"
    exp_stop_slip = compute_slippage_per_share(97.0, gt.atr14, base_cfg, is_stop=True)
    exp_gross = ((97.0 - exp_stop_slip) - gt.entry_fill_price) * gt.shares
    assert gt.gross_pnl == pytest.approx(exp_gross)

    # 2. Small share conservation (shares in {1, 2, 3, 5, 7}): exact round-trip commission.
    for target_shares in (1, 2, 3, 5, 7):
        small_cfg = replace(base_cfg, dollar_risk=target_shares * 1.90 + 0.01, time_stop_bars=20)
        bars_scale = _build_session_bars(
            test_date,
            opens=[100.0, 99.5, 100.5, 104.0, 106.0, 105.0],
            highs=[100.2, 100.6, 104.0, 106.0, 106.5, 105.5],
            lows=[98.8, 99.4, 100.5, 103.5, 105.5, 104.5],
            closes=[99.5, 100.5, 104.0, 105.8, 106.0, 105.0],
            volumes=[250_000.0, 250_000.0, 250_000.0, 100_000.0, 100_000.0, 100_000.0],
        )
        sm_trades = run_ticker_backtest("SM", pd.concat([warmup_df, bars_scale]), small_cfg)
        assert len(sm_trades) == 1
        assert sm_trades[0].shares == target_shares
        assert sm_trades[0].commission == pytest.approx(
            2.0 * target_shares * small_cfg.commission_per_share
        )
        if target_shares == 1:
            assert sm_trades[0].exit_reason == "scale1_full"

    # 3. 30-min time stop (bars_held == 6, mfe_r < 0.50) vs MFE exemption (mfe_r >= 0.50).
    flat_bars = _build_session_bars(
        test_date,
        opens=[100.0, 99.5] + [100.5] * 8,
        highs=[100.2, 100.6] + [101.0] * 8,  # mfe = 0.5 / 1.90 = 0.263R < 0.50R
        lows=[98.8, 99.4] + [100.1] * 8,
        closes=[99.5, 100.5] + [100.6] * 8,
        volumes=[250_000.0, 250_000.0] + [100_000.0] * 8,
    )
    ts_trades = run_ticker_backtest("TS", pd.concat([warmup_df, flat_bars]), base_cfg)
    assert len(ts_trades) == 1
    assert ts_trades[0].exit_reason == "time_stop"
    assert ts_trades[0].bars_held == 6

    mfe_exempt_bars = flat_bars.copy()
    # Raise bar 4 high to 101.6 -> mfe = 1.1 / 1.90 = 0.579R >= 0.50R (exempt from time stop).
    mfe_exempt_bars.iloc[4, mfe_exempt_bars.columns.get_loc("high")] = 101.6
    ex_trades = run_ticker_backtest("EX", pd.concat([warmup_df, mfe_exempt_bars]), base_cfg)
    assert len(ex_trades) == 1
    assert ex_trades[0].exit_reason == "eod_flatten"

    # 4. 9-EMA runner trail post-Scale 2.
    ema_bars = _build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 106.0, 106.5, 106.0, 101.5, 101.5],
        highs=[100.2, 100.6, 106.0, 106.8, 107.0, 106.2, 102.0, 102.0],
        lows=[98.8, 99.4, 100.5, 105.8, 106.0, 101.5, 101.0, 101.0],
        closes=[99.5, 100.5, 106.0, 106.5, 106.8, 101.5, 101.5, 101.5],
        volumes=[250_000.0, 250_000.0, 250_000.0, 100_000.0, 100_000.0, 100_000.0, 100_000.0, 1e5],
    )
    ema_trades = run_ticker_backtest("EMA", pd.concat([warmup_df, ema_bars]), base_cfg)
    assert len(ema_trades) == 1
    assert ema_trades[0].scale2_hit is True
    assert ema_trades[0].exit_reason == "ema_trail"


def test_downloader_safety_retries_merge_and_dst_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Verify M-1 redaction, M-5 corrupt/0-byte CSV merge, rate limiter, OAuth warn, and DST."""
    sleeps: list[float] = []
    monkeypatch.setattr(dschwab.time, "sleep", lambda s: sleeps.append(float(s)))

    # M-1: HTTP 4xx must never leak response body secrets in exception messages.
    limiter = MonotonicRateLimiter(max_requests=100, period_seconds=60.0)
    resp_401 = SimpleNamespace(
        status_code=401,
        text='{"error":"invalid_token","bearer":"SUPER_SECRET_TOKEN_XYZ"}',
        headers={},
    )
    with pytest.raises(RuntimeError) as exc_info:
        fetch_with_retry(lambda: resp_401, rate_limiter=limiter, max_retries=2)
    assert "HTTP 401" in str(exc_info.value)
    assert "SUPER_SECRET_TOKEN_XYZ" not in str(exc_info.value)

    # Bounded 429 retries + transient network retry recovery.
    calls_429 = 0

    def _always_429() -> Any:
        nonlocal calls_429
        calls_429 += 1
        return SimpleNamespace(status_code=429, headers={"Retry-After": "1"})

    with pytest.raises(RuntimeError, match="HTTP 429"):
        fetch_with_retry(_always_429, rate_limiter=limiter, max_retries=2)
    assert calls_429 == 3

    net_attempts = 0

    def _flaky_net() -> Any:
        nonlocal net_attempts
        net_attempts += 1
        if net_attempts == 1:
            raise httpx.ConnectError("transient")
        return SimpleNamespace(status_code=200, json=lambda: {"candles": []})

    ok_resp = fetch_with_retry(_flaky_net, rate_limiter=limiter, max_retries=2)
    assert ok_resp.status_code == 200
    assert net_attempts == 2

    # MonotonicRateLimiter blocks when window is saturated.
    now_box = [100.0]

    def _fake_monotonic() -> float:
        return now_box[0]

    def _advancing_sleep(sec: float) -> None:
        sleeps.append(float(sec))
        now_box[0] += float(sec) + 0.01

    monkeypatch.setattr(dschwab.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(dschwab.time, "sleep", _advancing_sleep)
    tight_limiter = MonotonicRateLimiter(max_requests=2, period_seconds=10.0)
    tight_limiter.acquire()
    tight_limiter.acquire()
    before_sleeps = len(sleeps)
    tight_limiter.acquire()
    assert len(sleeps) == before_sleeps + 1
    assert sleeps[-1] == pytest.approx(10.0)

    # create_schwab_client warns on missing token file without leaking secrets.
    monkeypatch.setenv("SCHWAB_API_KEY", "KEY_SHOULD_NOT_PRINT")
    monkeypatch.setenv("SCHWAB_APP_SECRET", "SECRET_SHOULD_NOT_PRINT")
    sentinel_client = object()
    monkeypatch.setattr(dschwab, "easy_client", lambda **kwargs: sentinel_client)
    token_path = tmp_path / "missing_token.json"
    assert create_schwab_client(token_path) is sentinel_client
    captured = capsys.readouterr().out
    assert "rotates the Schwab refresh token" in captured
    assert "KEY_SHOULD_NOT_PRINT" not in captured
    assert "SECRET_SHOULD_NOT_PRINT" not in captured

    # M-5: merge_with_existing_csv handles 0-byte CSV and filters corrupt OHLCV/NaT rows.
    valid_new = _build_session_bars(
        "2025-03-10",
        opens=[100.0],
        highs=[101.0],
        lows=[99.5],
        closes=[100.5],
        volumes=[50_000.0],
    )
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    merged_empty = merge_with_existing_csv(valid_new, empty_csv)
    assert len(merged_empty) == 1

    corrupt_csv = tmp_path / "corrupt.csv"
    corrupt_csv.write_text(
        "timestamp,open,high,low,close,volume\n"
        "not-a-timestamp,100,101,99,100.5,1000\n"
        "2025-03-07T14:30:00+00:00,100,101,99,100.5,-50\n"
        "2025-03-07T14:35:00+00:00,100,98,102,100.5,1000\n"
        "2025-03-07T14:40:00+00:00,100,101,99,100.5,1000\n",
        encoding="utf-8",
    )
    merged_clean = merge_with_existing_csv(valid_new, corrupt_csv)
    assert len(merged_clean) == 2
    assert bool((merged_clean["volume"] >= 0).all())
    assert bool((merged_clean["high"] >= merged_clean["low"]).all())

    # DST spring-forward round-trip: 2025-03-07 (EST, 14:30Z) and 2025-03-10 (EDT, 13:30Z).
    est_bar = _build_session_bars("2025-03-07", [100.0], [101.0], [99.0], [100.5], [10_000.0])
    edt_bar = _build_session_bars("2025-03-10", [101.0], [102.0], [100.0], [101.5], [10_000.0])
    dst_path = tmp_path / "DST_5m.csv"
    save_ohlcv_csv(pd.concat([est_bar, edt_bar]), dst_path)
    reloaded_feat = prepare_features(pd.read_csv(dst_path))
    assert list(reloaded_feat["bar_time"]) == ["09:30", "09:30"]
    assert list(reloaded_feat["session_date"]) == ["2025-03-07", "2025-03-10"]


def test_downloader_incremental_skips_existing_and_avoids_redownload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify up-to-date skip (0 API calls), tail-only fetch, --skip-existing, and --backfill."""
    import os

    out_dir = tmp_path / "ohlcv"
    csv_path = out_dir / "NVDA_5m.csv"

    # Build an existing CSV covering 2025-06-02 09:30 ET through 2025-06-06 15:55 ET (Friday).
    fri_close_bar_ts = datetime(2025, 6, 6, 15, 55, tzinfo=ET_TZ).astimezone(UTC)
    mon_open_bar_ts = datetime(2025, 6, 2, 9, 30, tzinfo=ET_TZ).astimezone(UTC)
    existing_df = pd.DataFrame(
        {
            "open": [100.0, 105.0],
            "high": [101.0, 106.0],
            "low": [99.0, 104.0],
            "close": [100.5, 105.5],
            "volume": [10_000.0, 12_000.0],
        },
        index=pd.DatetimeIndex([mon_open_bar_ts, fri_close_bar_ts], name="timestamp"),
    )
    save_ohlcv_csv(existing_df, csv_path)

    # Set file mtime to Friday 17:00 ET (after 16:00 ET close) and test on Sunday 2025-06-08.
    fri_after_close = datetime(2025, 6, 6, 17, 0, tzinfo=ET_TZ).astimezone(UTC)
    os.utime(csv_path, (fri_after_close.timestamp(), fri_after_close.timestamp()))
    sunday_now = datetime(2025, 6, 8, 18, 0, tzinfo=ET_TZ).astimezone(UTC)

    loaded = dschwab.load_existing_csv(csv_path)
    assert dschwab.is_rth_data_up_to_date(loaded, csv_path, now_utc=sunday_now) is True
    assert (
        dschwab.plan_incremental_windows(loaded, csv_path, lookback_days=270, now_utc=sunday_now)
        == []
    )

    # Half-day (e.g. Friday 12:55 ET saved after 16:00 ET) is also treated as up-to-date.
    half_day_csv = out_dir / "HALF_5m.csv"
    half_bar_ts = datetime(2025, 6, 6, 12, 55, tzinfo=ET_TZ).astimezone(UTC)
    half_df = pd.DataFrame(
        {"open": [50.0], "high": [51.0], "low": [49.0], "close": [50.5], "volume": [5_000.0]},
        index=pd.DatetimeIndex([half_bar_ts], name="timestamp"),
    )
    save_ohlcv_csv(half_df, half_day_csv)
    os.utime(half_day_csv, (fri_after_close.timestamp(), fri_after_close.timestamp()))
    assert dschwab.is_rth_data_up_to_date(half_df, half_day_csv, now_utc=sunday_now) is True

    # Mid-session capture (mtime Friday 11:00 ET < 16:00 ET) must NOT be skipped after close.
    mid_session = datetime(2025, 6, 6, 11, 0, tzinfo=ET_TZ).astimezone(UTC)
    os.utime(half_day_csv, (mid_session.timestamp(), mid_session.timestamp()))
    assert dschwab.is_rth_data_up_to_date(half_df, half_day_csv, now_utc=sunday_now) is False

    # Next week (Wednesday 2025-06-11 17:00 ET): only fetch missing tail [fri_close_bar, wed_now].
    wed_now = datetime(2025, 6, 11, 17, 0, tzinfo=ET_TZ).astimezone(UTC)
    tail_windows = dschwab.plan_incremental_windows(
        loaded, csv_path, lookback_days=270, now_utc=wed_now
    )
    assert tail_windows == [(fri_close_bar_ts, wed_now)]

    # --skip-existing returns no windows even when stale.
    assert (
        dschwab.plan_incremental_windows(
            loaded, csv_path, lookback_days=270, skip_existing=True, now_utc=wed_now
        )
        == []
    )

    # --backfill fetches both missing newer tail and missing older history, skipping the middle.
    backfill_windows = dschwab.plan_incremental_windows(
        loaded, csv_path, lookback_days=270, backfill=True, now_utc=wed_now
    )
    assert len(backfill_windows) == 2
    assert backfill_windows[0] == (fri_close_bar_ts, wed_now)
    assert backfill_windows[1] == (
        wed_now - timedelta(days=270),
        mon_open_bar_ts - timedelta(milliseconds=1),
    )

    # CLI end-to-end: up-to-date ticker skips client initialization & makes 0 API calls.
    client_created = 0
    api_calls: list[tuple[str, datetime, datetime]] = []

    class _FakeClient:
        def get_price_history_every_five_minutes(
            self,
            symbol: str,
            *,
            start_datetime: datetime,
            end_datetime: datetime,
            need_extended_hours_data: bool = False,
            need_previous_close: bool = False,
        ) -> Any:
            del need_extended_hours_data, need_previous_close
            api_calls.append((symbol, start_datetime, end_datetime))
            new_ts = datetime(2025, 6, 11, 15, 55, tzinfo=ET_TZ).astimezone(UTC)
            candle = {
                "datetime": int(new_ts.timestamp() * 1000),
                "open": 110.0,
                "high": 111.0,
                "low": 109.0,
                "close": 110.5,
                "volume": 20_000,
            }
            return SimpleNamespace(status_code=200, json=lambda: {"candles": [candle]})

    def _fake_create_client(_token_path: Path) -> Any:
        nonlocal client_created
        client_created += 1
        return _FakeClient()

    monkeypatch.setattr(dschwab, "create_schwab_client", _fake_create_client)

    # 1) --skip-existing on existing CSV: 0 client creations, 0 API calls.
    assert (
        dschwab.main(
            [
                "--tickers",
                "NVDA",
                "--out-dir",
                str(out_dir),
                "--skip-existing",
            ]
        )
        == 0
    )
    assert client_created == 0
    assert api_calls == []

    # 2) Normal incremental run on stale CSV: only 1 narrow API call starting at fri_close_bar_ts.
    orig_plan = dschwab.plan_incremental_windows
    monkeypatch.setattr(
        dschwab,
        "plan_incremental_windows",
        lambda *args, **kwargs: orig_plan(*args, **{**kwargs, "now_utc": wed_now}),
    )
    assert dschwab.main(["--tickers", "NVDA", "--out-dir", str(out_dir)]) == 0
    assert client_created == 1
    assert len(api_calls) == 1
    assert api_calls[0][0] == "NVDA"
    assert api_calls[0][1] == fri_close_bar_ts
    assert api_calls[0][2] == wed_now

    # Merged CSV preserves old history + newly fetched bar (3 bars total).
    merged_after = dschwab.load_existing_csv(csv_path)
    assert len(merged_after) == 3
    assert pd.DatetimeIndex(merged_after.index).min() == pd.Timestamp(mon_open_bar_ts)
    assert pd.DatetimeIndex(merged_after.index).max() == pd.Timestamp(
        datetime(2025, 6, 11, 15, 55, tzinfo=ET_TZ).astimezone(UTC)
    )
