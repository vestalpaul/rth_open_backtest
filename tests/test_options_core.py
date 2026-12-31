"""Comprehensive Phase 2A tests for options pricing, causal chains, execution, WFA, and UI."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import backtest_rth_reversal
import download_thetadata_chains
import download_thetadata_ohlcv
import walk_forward_sweep
from rth_backtest.analytics import PortfolioConfig
from rth_backtest.bar_store import ET_TZ, RthBarStore
from rth_backtest.engine import PreparedBacktestUniverse, StrategyConfig, run_ticker_backtest
from rth_backtest.options import (
    CausalSyntheticChainAdapter,
    HistoricalChainFileAdapter,
    OptionChainSnapshot,
    OptionContract,
    OptionRight,
    OptionsConfig,
    bs_greeks,
    bs_price,
    compute_causal_daily_hv,
    round_strike,
    solve_strike_for_delta,
    strike_increment,
    to_et_timestamp,
    trading_days_to_expiry,
    years_to_expiry,
)
from rth_backtest.validation import ValidationSuite, WalkForwardConfig
from rth_backtest.visualize import generate_tearsheets
from tests.conftest import (
    build_session_bars,
    generate_synthetic_rth_universe,
    make_warmup_and_test_df,
)


def test_bs_put_call_parity_and_boundary_convergence() -> None:
    """Black-Scholes satisfies put-call parity, T->0 intrinsic convergence, and sigma=0."""
    for spot in (85.0, 100.0, 125.0):
        for strike in (90.0, 100.0, 115.0):
            for t_exp in (1.0 / 252.0, 10.0 / 252.0, 0.5):
                for rate, div_y, sigma in ((0.045, 0.0, 0.25), (0.05, 0.02, 0.45)):
                    c = bs_price(spot, strike, t_exp, rate, sigma, "C", dividend_yield=div_y)
                    p = bs_price(spot, strike, t_exp, rate, sigma, "P", dividend_yield=div_y)
                    rhs = spot * math.exp(-div_y * t_exp) - strike * math.exp(-rate * t_exp)
                    assert c - p == pytest.approx(rhs, abs=1e-10)

    # T -> 0 intrinsic convergence and exact T <= 0 / sigma == 0 guards
    for spot, strike in ((110.0, 100.0), (100.0, 100.0), (90.0, 100.0)):
        c_tiny = bs_price(spot, strike, 1e-12, 0.045, 0.30, "C")
        p_tiny = bs_price(spot, strike, 1e-12, 0.045, 0.30, "P")
        assert c_tiny == pytest.approx(max(spot - strike, 0.0), abs=1e-4)
        assert p_tiny == pytest.approx(max(strike - spot, 0.0), abs=1e-4)

        assert bs_price(spot, strike, 0.0, 0.045, 0.30, "C") == max(spot - strike, 0.0)
        assert bs_price(spot, strike, -0.01, 0.045, 0.30, "P") == max(strike - spot, 0.0)

        g_zero_t = bs_greeks(spot, strike, 0.0, 0.045, 0.30, "C")
        assert all(
            math.isfinite(v)
            for v in (g_zero_t.delta, g_zero_t.gamma, g_zero_t.theta, g_zero_t.vega)
        )
        assert g_zero_t.gamma == 0.0 and g_zero_t.theta == 0.0 and g_zero_t.vega == 0.0

    # Zero volatility discounted forward intrinsic & finite Greeks
    c_zv = bs_price(105.0, 100.0, 0.25, 0.04, 0.0, "C")
    assert c_zv == pytest.approx(105.0 - 100.0 * math.exp(-0.04 * 0.25), abs=1e-12)
    g_zv = bs_greeks(105.0, 100.0, 0.25, 0.04, 0.0, "P")
    assert g_zv.delta == 0.0 and g_zv.gamma == 0.0


def test_analytical_greeks_vs_finite_differences_and_strike_helpers() -> None:
    """Analytical Greeks match central finite differences; strike solver & ET DTE work."""
    spot, strike, t_exp, rate, div_y, sigma = 152.5, 150.0, 15.0 / 252.0, 0.045, 0.01, 0.32
    ds = 1e-4
    dt = 1e-6
    dsig = 1e-5

    for right in ("C", "P"):
        g = bs_greeks(spot, strike, t_exp, rate, sigma, right, dividend_yield=div_y)

        p_up = bs_price(spot + ds, strike, t_exp, rate, sigma, right, dividend_yield=div_y)
        p_dn = bs_price(spot - ds, strike, t_exp, rate, sigma, right, dividend_yield=div_y)
        p_mid = bs_price(spot, strike, t_exp, rate, sigma, right, dividend_yield=div_y)
        fd_delta = (p_up - p_dn) / (2.0 * ds)
        fd_gamma = (p_up - 2.0 * p_mid + p_dn) / (ds * ds)

        p_t_up = bs_price(spot, strike, t_exp + dt, rate, sigma, right, dividend_yield=div_y)
        p_t_dn = bs_price(spot, strike, t_exp - dt, rate, sigma, right, dividend_yield=div_y)
        fd_theta = -((p_t_up - p_t_dn) / (2.0 * dt)) / 365.0

        p_v_up = bs_price(spot, strike, t_exp, rate, sigma + dsig, right, dividend_yield=div_y)
        p_v_dn = bs_price(spot, strike, t_exp, rate, sigma - dsig, right, dividend_yield=div_y)
        fd_vega = 0.01 * ((p_v_up - p_v_dn) / (2.0 * dsig))

        assert g.delta == pytest.approx(fd_delta, rel=1e-5, abs=1e-6)
        assert g.gamma == pytest.approx(fd_gamma, rel=1e-4, abs=1e-5)
        assert g.theta == pytest.approx(fd_theta, rel=1e-4, abs=1e-5)
        assert g.vega == pytest.approx(fd_vega, rel=1e-5, abs=1e-6)

    # US equity strike increment tiers & rounding
    assert strike_increment(18.0) == 0.50
    assert strike_increment(100.0) == 1.00
    assert strike_increment(350.0) == 2.50
    assert strike_increment(550.0) == 5.00
    assert round_strike(18.3, 18.0) == 18.5
    assert round_strike(351.4, 350.0) == 352.5
    assert round_strike(553.0, 550.0) == 555.0

    # Inverse-delta strike solver
    raw_call_k = solve_strike_for_delta(
        100.0, 10.0 / 252.0, 0.045, 0.30, "C", 0.30, round_to_increment=False
    )
    assert bs_greeks(100.0, raw_call_k, 10.0 / 252.0, 0.045, 0.30, "C").delta == pytest.approx(
        0.30, abs=1e-7
    )
    raw_put_k = solve_strike_for_delta(
        100.0, 10.0 / 252.0, 0.045, 0.30, "P", -0.25, round_to_increment=False
    )
    assert bs_greeks(100.0, raw_put_k, 10.0 / 252.0, 0.045, 0.30, "P").delta == pytest.approx(
        -0.25, abs=1e-7
    )

    # America/New_York continuous trading-days / years-to-expiry helpers
    exp_same_day = date(2025, 5, 1)
    assert trading_days_to_expiry("2025-05-01T09:30:00-04:00", exp_same_day) == pytest.approx(1.0)
    assert trading_days_to_expiry("2025-05-01T12:45:00-04:00", exp_same_day) == pytest.approx(0.5)
    assert trading_days_to_expiry("2025-05-01T16:00:00-04:00", exp_same_day) == pytest.approx(0.0)
    assert years_to_expiry("2025-05-01T16:00:00-04:00", date(2025, 5, 8)) == pytest.approx(
        5.0 / 252.0
    )


def test_causal_daily_hv_zero_lookahead_and_c2c_fallback() -> None:
    """Mutating session d and future bars never changes causal_hv on or before session d."""
    universe = generate_synthetic_rth_universe(n_days=40, symbols=("AAPL",), seed=11)
    df_orig = universe["AAPL"].copy()
    hv_orig = compute_causal_daily_hv(df_orig, window=20, min_periods=5)

    assert hv_orig.isna().iloc[0]
    assert hv_orig.dropna().min() >= 0.05
    assert hv_orig.dropna().max() <= 3.00

    # Mutate session d = index[20] and all subsequent sessions massively
    cutoff_date = str(hv_orig.index[20])
    et_dates = pd.DatetimeIndex(df_orig.index).tz_convert(ET_TZ).strftime("%Y-%m-%d")
    perturbed = df_orig.copy()
    mask_mut = et_dates >= cutoff_date
    perturbed.loc[mask_mut, ["open", "high", "low", "close"]] *= 4.5
    hv_pert = compute_causal_daily_hv(perturbed, window=20, min_periods=5)

    pd.testing.assert_series_equal(
        hv_orig.loc[:cutoff_date],
        hv_pert.loc[:cutoff_date],
        check_exact=True,
    )
    # Next session after cutoff reflects the mutated volatility regime
    next_date = str(hv_orig.index[21])
    assert hv_orig.loc[next_date] != pytest.approx(hv_pert.loc[next_date])

    # Close-to-close fallback when intraday bars are completely flat (O == H == L == C each day)
    bdays = pd.bdate_range("2025-02-03", periods=10, freq="B")
    flat_frames = []
    for idx, bday in enumerate(bdays):
        px = 100.0 + (2.0 if idx % 2 == 0 else -1.5) + idx * 0.4
        flat_frames.append(
            build_session_bars(
                bday.strftime("%Y-%m-%d"),
                opens=[px, px],
                highs=[px, px],
                lows=[px, px],
                closes=[px, px],
                volumes=[10_000.0, 10_000.0],
            )
        )
    hv_flat = compute_causal_daily_hv(pd.concat(flat_frames), window=10, min_periods=4)
    assert float(hv_flat.dropna().iloc[-1]) > 0.05


def test_causal_synthetic_and_historical_chain_adapters(tmp_path: Path) -> None:
    """Verify CausalSyntheticChainAdapter schema and HistoricalChainFileAdapter <= lookup."""
    synth = CausalSyntheticChainAdapter(iv_rv_multiplier=1.10, risk_free_rate=0.045)
    ts_entry = to_et_timestamp("2025-05-01T09:40:00-04:00")
    snap = synth.get_chain("SPY", ts_entry, 500.0, causal_iv=0.20, min_dte=0, max_dte=30)
    assert snap.underlying == "SPY"
    assert snap.spot_price == 500.0
    assert len(snap.contracts) > 0
    for c in snap.contracts:
        assert c.iv == pytest.approx(0.22)
        assert c.ask - c.mid >= 0.03 - 1e-12
        if c.bid > 0.0:
            assert c.half_spread >= 0.03 - 1e-12
        assert c.bid <= c.mid <= c.ask
        assert 0 <= c.dte_calendar <= 30

    # HistoricalChainFileAdapter strict <= as_of_et causal lookup
    t1 = to_et_timestamp("2025-05-01T09:35:00-04:00")
    t2 = to_et_timestamp("2025-05-01T10:00:00-04:00")
    exp = date(2025, 5, 9)
    rows = [
        {
            "as_of_et": t1.isoformat(),
            "underlying": "SPY",
            "spot_price": 500.0,
            "expiration": exp.isoformat(),
            "right": "C",
            "strike": 500.0,
            "bid": 4.90,
            "ask": 5.10,
            "mid": 5.00,
            "iv": 0.21,
            "delta": 0.52,
            "gamma": 0.03,
            "theta": -0.15,
            "vega": 0.30,
            "open_interest": 1200,
            "volume": 300,
        },
        {
            "as_of_et": t2.isoformat(),
            "underlying": "SPY",
            "spot_price": 505.0,
            "expiration": exp.isoformat(),
            "right": "C",
            "strike": 500.0,
            "bid": 8.40,
            "ask": 8.60,
            "mid": 8.50,
            "iv": 0.22,
            "delta": 0.70,
            "gamma": 0.02,
            "theta": -0.14,
            "vega": 0.25,
            "open_interest": 1500,
            "volume": 450,
        },
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "SPY_chains.csv", index=False)
    hist = HistoricalChainFileAdapter(tmp_path)

    # Before first quote -> empty
    before = hist.get_chain("SPY", to_et_timestamp("2025-05-01T09:30:00-04:00"), 499.0)
    assert before.contracts == ()

    # Between t1 and t2 -> returns t1 ONLY (never peeks ahead to t2!)
    between = hist.get_chain("SPY", to_et_timestamp("2025-05-01T09:50:00-04:00"), 502.0)
    assert between.as_of_et == t1
    assert len(between.contracts) == 1
    assert between.contracts[0].mid == pytest.approx(5.00)

    # Exact t2 -> returns t2
    exact = hist.get_chain("SPY", t2, 505.0)
    assert exact.as_of_et == t2
    assert exact.contracts[0].mid == pytest.approx(8.50)


class _DeterministicChainPort:
    """In-memory deterministic chain port for exact commission & slippage verification."""

    def __init__(
        self,
        quotes_by_hhmm: dict[str, list[tuple[OptionRight, float, float, float, float]]],
    ) -> None:
        self.quotes_by_hhmm = quotes_by_hhmm

    def get_chain(
        self,
        underlying: str,
        as_of_et: pd.Timestamp,
        spot_price: float,
        *,
        causal_iv: float | None = None,
        min_dte: int = 0,
        max_dte: int = 60,
    ) -> OptionChainSnapshot:
        del causal_iv, min_dte, max_dte
        ts = to_et_timestamp(as_of_et)
        hhmm = ts.strftime("%H:%M")
        exp = date(2025, 4, 7)  # 5 trading days after 2025-03-31
        rows = self.quotes_by_hhmm.get(hhmm)
        if rows is None:
            last_key = sorted(self.quotes_by_hhmm.keys())[-1]
            rows = self.quotes_by_hhmm[last_key]
        contracts = []
        for right, strike, bid, ask, delta in rows:
            mid = 0.5 * (bid + ask)
            contracts.append(
                OptionContract(
                    as_of_et=ts,
                    underlying=underlying,
                    spot_price=spot_price,
                    option_symbol=f"{underlying}{strike}{right}",
                    expiration=exp,
                    dte_calendar=(exp - ts.date()).days,
                    dte_trading=trading_days_to_expiry(ts, exp),
                    right=right,
                    strike=strike,
                    bid=bid,
                    ask=ask,
                    mid=mid,
                    iv=0.30,
                    delta=delta,
                    gamma=0.04,
                    theta=-0.10,
                    vega=0.15,
                    open_interest=1000,
                    volume=250,
                )
            )
        return OptionChainSnapshot(
            as_of_et=ts, underlying=underlying, spot_price=spot_price, contracts=tuple(contracts)
        )


def test_options_structures_sizing_and_exact_friction_math() -> None:
    """Test long_option, debit_spread, credit_spread, <1 contract rejection, and exact fills."""
    warmup_df, test_date = make_warmup_and_test_df(warmup_days=20)
    win_bars = build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 102.5, 104.5, 105.0],
        highs=[100.2, 100.6, 103.5, 105.5, 106.0, 105.5],
        lows=[98.8, 99.4, 100.5, 102.0, 104.0, 104.5],
        closes=[99.5, 100.5, 103.0, 105.0, 105.5, 105.0],
        volumes=[250_000.0, 250_000.0, 250_000.0, 150_000.0, 150_000.0, 150_000.0],
    )
    loss_bars = build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 97.5, 97.0],
        highs=[100.2, 100.6, 100.6, 98.0, 97.5],
        lows=[98.8, 99.4, 97.5, 97.0, 96.5],
        closes=[99.5, 100.5, 98.0, 97.2, 97.0],
        volumes=[250_000.0, 250_000.0, 250_000.0, 150_000.0, 150_000.0],
    )

    for inst in ("long_option", "debit_spread", "credit_spread"):
        cfg = StrategyConfig(
            vwap_mode="off",
            min_disp_atr=0.20,
            max_disp_atr=1.50,
            min_session_rvol=1.10,
            min_bar_rvol=1.10,
            dollar_risk=1_500.0,
            options=OptionsConfig(
                instrument=inst,
                dte_days=5,
                option_profit_target_pct=0.40 if inst == "credit_spread" else None,
            ),
        )
        win_trades = run_ticker_backtest("OPT", pd.concat([warmup_df, win_bars]), cfg)
        assert len(win_trades) == 1
        wt = win_trades[0]
        assert wt.instrument == inst
        assert wt.contracts is not None and wt.contracts >= 1
        assert wt.max_risk is not None and wt.max_risk <= cfg.dollar_risk + 1e-6
        assert wt.net_pnl > 0.0

        loss_trades = run_ticker_backtest("OPT", pd.concat([warmup_df, loss_bars]), cfg)
        assert len(loss_trades) == 1
        lt = loss_trades[0]
        assert lt.exit_reason == "initial_stop"
        assert lt.net_pnl < 0.0
        assert lt.net_pnl >= -(lt.max_risk or 0.0) - lt.commission - 1e-6

        # Too-small dollar_risk rejects when contracts < 1
        tiny_cfg = replace(cfg, dollar_risk=1.0)
        assert run_ticker_backtest("OPT", pd.concat([warmup_df, win_bars]), tiny_cfg) == []

        # Buying power cap rejects when max_notional < 1 contract's max risk
        assert (
            run_ticker_backtest("OPT", pd.concat([warmup_df, win_bars]), cfg, max_notional=1.0)
            == []
        )

    # Multi-contract scaling (contracts >= 2) & option_stop_loss_pct trigger
    scale_cfg = StrategyConfig(
        vwap_mode="off",
        min_disp_atr=0.20,
        max_disp_atr=1.50,
        min_session_rvol=1.10,
        min_bar_rvol=1.10,
        dollar_risk=2_500.0,
        options=OptionsConfig(
            instrument="long_option",
            dte_days=5,
            option_profit_target_pct=None,
            option_stop_loss_pct=0.25,
        ),
    )
    opt_win = run_ticker_backtest("OPT", pd.concat([warmup_df, win_bars]), scale_cfg)[0]
    assert opt_win.contracts is not None and opt_win.contracts >= 2
    assert opt_win.scale1_hit is True

    # Mild drop triggers option_stop_loss before underlying initial_stop
    mild_drop = build_session_bars(
        test_date,
        opens=[100.0, 99.5, 100.5, 99.3, 99.3],
        highs=[100.2, 100.6, 100.6, 99.6, 99.6],
        lows=[98.8, 99.4, 99.1, 99.0, 99.0],
        closes=[99.5, 100.5, 99.3, 99.2, 99.2],
        volumes=[250_000.0, 250_000.0, 250_000.0, 150_000.0, 150_000.0],
    )
    opt_sl_trade = run_ticker_backtest("OPT", pd.concat([warmup_df, mild_drop]), scale_cfg)[0]
    assert opt_sl_trade.exit_reason == "option_stop_loss"

    # Exact arithmetic check: 1-leg long_option & 2-leg debit_spread half-spread, 1.5x stop, $0.65
    det_port = _DeterministicChainPort(
        {
            # Entry at 09:40 ET: 100C bid=2.90 ask=3.10 (mid=3.00, half=0.10)
            #                  105C bid=0.95 ask=1.05 (mid=1.00, half=0.05)
            "09:40": [
                ("C", 100.0, 2.90, 3.10, 0.55),
                ("C", 105.0, 0.95, 1.05, 0.30),
            ],
            # Exit bar end 09:45 ET (stop hit!): 100C mid=2.00 half=0.10; 105C mid=0.50 half=0.05
            "09:45": [
                ("C", 100.0, 1.90, 2.10, 0.35),
                ("C", 105.0, 0.45, 0.55, 0.15),
            ],
        }
    )
    cfg_1leg = StrategyConfig(
        vwap_mode="off",
        min_disp_atr=0.20,
        max_disp_atr=1.50,
        min_session_rvol=1.10,
        min_bar_rvol=1.10,
        dollar_risk=700.0,  # 2 contracts @ $310/contract = $620 max risk
        options=OptionsConfig(
            instrument="long_option",
            dte_days=5,
            stop_slippage_mult=1.5,
            commission_per_contract=0.65,
            option_profit_target_pct=None,
        ),
    )
    t_1leg = run_ticker_backtest(
        "DET", pd.concat([warmup_df, loss_bars]), cfg_1leg, chain_port=det_port
    )[0]
    assert t_1leg.contracts == 2
    assert t_1leg.entry_fill_price == pytest.approx(3.10)
    # Stop exit: bid = mid - 1.5 * half_spread = 2.00 - 1.5 * 0.10 = 1.85
    # Gross PnL = (1.85 - 3.10) * 2 * 100 = -250.0; Comm = 2 * 2 * 1 * 0.65 = 2.60
    assert t_1leg.gross_pnl == pytest.approx(-250.0)
    assert t_1leg.commission == pytest.approx(2.60)
    assert t_1leg.net_pnl == pytest.approx(-252.60)

    cfg_2leg = replace(
        cfg_1leg,
        dollar_risk=500.0,  # entry debit = 3.10 - 0.95 = 2.15 ($215/ct) -> 2 contracts
        options=replace(cfg_1leg.options, instrument="debit_spread"),
    )
    t_2leg = run_ticker_backtest(
        "DET", pd.concat([warmup_df, loss_bars]), cfg_2leg, chain_port=det_port
    )[0]
    assert t_2leg.contracts == 2
    assert t_2leg.entry_fill_price == pytest.approx(2.15)
    # Stop exit: sell 100C @ 1.85 (2.00 - 0.15), buy 105C @ 0.575 (0.50 + 0.075) -> 1.275
    # Gross PnL = (1.275 - 2.15) * 2 * 100 = -175.0; Comm = 2 * 2 * 2 * 0.65 = 5.20
    assert t_2leg.gross_pnl == pytest.approx(-175.0)
    assert t_2leg.commission == pytest.approx(5.20)
    assert t_2leg.net_pnl == pytest.approx(-180.20)


def test_options_validation_wfa_cli_and_tearsheets(tmp_path: Path) -> None:
    """Options WFA, delta x DTE sweep, friction spread scaling, CLIs, and tearsheets work."""
    universe = generate_synthetic_rth_universe(n_days=140, symbols=("AAPL", "TSLA"), seed=42)
    prepared = PreparedBacktestUniverse(universe, timeframe="5m")
    opt_base = StrategyConfig(
        vwap_mode="off",
        min_disp_atr=0.20,
        min_session_rvol=1.25,
        dollar_risk=1_000.0,
        options=OptionsConfig(instrument="long_option", dte_days=5, long_delta=0.50),
    )
    p_cfg = PortfolioConfig(initial_capital=25_000.0)

    suite = ValidationSuite(prepared, base_cfg=opt_base, p_cfg=p_cfg, sweep_options=True)
    val_res = suite.run_all(
        wf_cfg=WalkForwardConfig(train_days=60, test_days=20, step_days=20, min_is_trades=1)
    )

    assert len(val_res.sensitivity_grid) == 16  # 4 deltas x 4 DTEs
    assert set(val_res.sensitivity_grid["instrument"]) == {"long_option"}
    assert list(val_res.friction_stress["multiplier"]) == ["1x", "2x", "3x"]
    assert not val_res.walk_forward_folds.empty
    assert "selected_dte_days" in val_res.walk_forward_folds.columns
    assert val_res.stitched_oos.summary.trades > 0

    # Render PNG + HTML tearsheets with Options & Greeks cards and options sensitivity heatmap
    artifacts = val_res.to_artifacts()
    out_viz = tmp_path / "viz"
    png_path, html_path = generate_tearsheets(out_viz, artifacts)
    assert png_path.exists() and png_path.stat().st_size > 10_000
    assert html_path.exists() and "Options &amp; Greeks Summary" in html_path.read_text(
        encoding="utf-8"
    )
    assert "Options Sensitivity Heatmap" in html_path.read_text(encoding="utf-8")

    # Root CLI smoke runs (--instrument & --sweep-options)
    data_dir = tmp_path / "data"
    store = RthBarStore(data_dir, timeframe="5m", rth_only=True)
    for sym, df in universe.items():
        store.save_symbol(sym, df)

    cli_bt_out = tmp_path / "cli_bt"
    assert (
        backtest_rth_reversal.main(
            [
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(cli_bt_out),
                "--vwap-mode",
                "off",
                "--instrument",
                "debit_spread",
                "--dte-days",
                "5",
                "--dollar-risk",
                "1000",
            ]
        )
        == 0
    )
    bt_trades = pd.read_csv(cli_bt_out / "portfolio_trade_log.csv")
    assert not bt_trades.empty
    assert set(bt_trades["instrument"]) == {"debit_spread"}

    cli_wfa_out = tmp_path / "cli_wfa"
    assert (
        walk_forward_sweep.main(
            [
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(cli_wfa_out),
                "--instrument",
                "long_option",
                "--sweep-options",
                "--dollar-risk",
                "1000",
                "--min-is-trades",
                "1",
            ]
        )
        == 0
    )
    assert (cli_wfa_out / "sensitivity_grid.csv").exists()
    assert (cli_wfa_out / "walk_forward_folds.csv").exists()


def test_historical_chain_naive_et_no_lookahead_and_bs_finite_validation(tmp_path: Path) -> None:
    """H-1 & L-1 regressions: tz-naive as_of_et stays ET; non-finite BS inputs raise ValueError."""
    exp = date(2025, 5, 9)
    rows = [
        {
            "as_of_et": "2025-05-01 09:35:00",
            "underlying": "SPY",
            "spot_price": 500.0,
            "expiration": exp.isoformat(),
            "right": "C",
            "strike": 500.0,
            "bid": 4.90,
            "ask": 5.10,
            "mid": 5.00,
            "iv": 0.21,
            "delta": 0.52,
            "gamma": 0.03,
            "theta": -0.15,
            "vega": 0.30,
            "open_interest": 1200,
            "volume": 300,
        },
        {
            "as_of_et": "2025-05-01 14:00:00",
            "underlying": "SPY",
            "spot_price": 510.0,
            "expiration": exp.isoformat(),
            "right": "C",
            "strike": 500.0,
            "bid": 11.90,
            "ask": 12.10,
            "mid": 12.00,
            "iv": 0.23,
            "delta": 0.80,
            "gamma": 0.02,
            "theta": -0.12,
            "vega": 0.20,
            "open_interest": 1500,
            "volume": 450,
        },
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "SPY_chains.csv", index=False)
    hist = HistoricalChainFileAdapter(tmp_path)

    # Querying at 10:30 EDT must NEVER see the 14:00 EDT naive row (no 4h UTC shift leak).
    snap_1030 = hist.get_chain("SPY", to_et_timestamp("2025-05-01T10:30:00-04:00"), 501.0)
    assert snap_1030.as_of_et == to_et_timestamp("2025-05-01T09:35:00-04:00")
    assert snap_1030.contracts[0].mid == pytest.approx(5.00)

    # Querying at 14:00 EDT returns the 14:00 EDT row cleanly.
    snap_1400 = hist.get_chain("SPY", to_et_timestamp("2025-05-01T14:00:00-04:00"), 510.0)
    assert snap_1400.as_of_et == to_et_timestamp("2025-05-01T14:00:00-04:00")
    assert snap_1400.contracts[0].mid == pytest.approx(12.00)

    # Mixed tz-aware + tz-naive rows also preserve ET wall time for naive rows.
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    mixed_rows = [
        {**rows[0], "as_of_et": "2025-05-01T09:35:00-04:00"},
        rows[1],  # naive 14:00:00
    ]
    pd.DataFrame(mixed_rows).to_csv(mixed_dir / "SPY_chains.csv", index=False)
    hist_mixed = HistoricalChainFileAdapter(mixed_dir)
    snap_mixed_1030 = hist_mixed.get_chain(
        "SPY", to_et_timestamp("2025-05-01T10:30:00-04:00"), 501.0
    )
    assert snap_mixed_1030.contracts[0].mid == pytest.approx(5.00)

    # L-1: Non-finite time_to_expiry, rate, or dividend_yield raise ValueError.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="time_to_expiry"):
            bs_price(100.0, 100.0, bad_val, 0.045, 0.25, "C")
        with pytest.raises(ValueError, match="time_to_expiry"):
            bs_greeks(100.0, 100.0, bad_val, 0.045, 0.25, "P")
        with pytest.raises(ValueError, match="time_to_expiry"):
            solve_strike_for_delta(100.0, bad_val, 0.045, 0.25, "C", 0.50)
        with pytest.raises(ValueError, match="rate"):
            bs_price(100.0, 100.0, 0.05, bad_val, 0.25, "C")
        with pytest.raises(ValueError, match="dividend_yield"):
            bs_price(100.0, 100.0, 0.05, 0.045, 0.25, "C", dividend_yield=bad_val)


def test_historical_chain_quote_hygiene_ratio_and_same_session_guard(tmp_path: Path) -> None:
    """Drop NaN/non-positive-ask rows, preserve bid=0/ask=0.01, enforce valid ratio & same-day."""
    d1 = date(2025, 5, 1)
    d2 = date(2025, 5, 2)
    exp = date(2025, 5, 9)

    def _row(
        ts_str: str,
        strike: float,
        *,
        bid: float | None,
        ask: float | None,
        mid: float | None = None,
        iv: float | None = 0.22,
        delta: float | None = -0.35,
        gamma: float | None = 0.03,
        theta: float | None = -0.10,
        vega: float | None = 0.20,
        oi: float | None = 1200.0,
        vol: float | None = 250.0,
    ) -> dict[str, Any]:
        return {
            "as_of_et": ts_str,
            "underlying": "SPY",
            "spot_price": 500.0,
            "expiration": exp.isoformat(),
            "right": "P",
            "strike": strike,
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "iv": iv,
            "delta": delta,
            "gamma": gamma,
            "theta": theta,
            "vega": vega,
            "open_interest": oi,
            "volume": vol,
        }

    rows: list[dict[str, Any]] = [
        # Day 1 16:00:00 valid close snapshot (also tests ask=max(bid, ask) and NaN Greeks/OI)
        _row(
            f"{d1.isoformat()} 16:00:00",
            500.0,
            bid=2.40,
            ask=2.30,  # crossed ask clamped to 2.40
            mid=float("nan"),  # falls back to 0.5*(bid+ask) = 2.40
            iv=float("nan"),
            delta=float("inf"),
            gamma=float("-inf"),
            theta=float("nan"),
            vega=float("nan"),
            oi=float("nan"),
            vol=float("nan"),
        ),
        # Day 2 09:30:00: 70% NaN/bad rows (7 bad out of 10 -> 0.30 < min_valid_quote_ratio=0.5)
        *[
            _row(f"{d2.isoformat()} 09:30:00", 490.0 + k, bid=float("nan"), ask=0.50)
            for k in range(4)
        ],
        *[_row(f"{d2.isoformat()} 09:30:00", 495.0 + k, bid=0.0, ask=0.0) for k in range(3)],
        *[_row(f"{d2.isoformat()} 09:30:00", 500.0 + k, bid=1.95, ask=2.05) for k in range(3)],
        # Day 2 09:35:00: 100% valid, includes deep-OTM bid=0.0, ask=0.01 AND dropped bad rows
        _row(f"{d2.isoformat()} 09:35:00", 470.0, bid=0.0, ask=0.01, mid=0.0),
        _row(f"{d2.isoformat()} 09:35:00", 500.0, bid=2.10, ask=2.20, mid=2.15),
        _row(f"{d2.isoformat()} 09:35:00", 505.0, bid=3.10, ask=3.20, mid=3.15),
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "SPY_chains.csv", index=False)

    # Default min_valid_quote_ratio=0.5, same_session_only=True
    hist = HistoricalChainFileAdapter(tmp_path)

    # Day 1 16:00 sanitized cleanly
    snap_d1 = hist.get_chain("SPY", to_et_timestamp(f"{d1.isoformat()} 16:00:00"), 500.0)
    assert len(snap_d1.contracts) == 1
    c_d1 = snap_d1.contracts[0]
    assert c_d1.bid == pytest.approx(2.40)
    assert c_d1.ask == pytest.approx(2.40)
    assert c_d1.mid == pytest.approx(2.40)
    assert c_d1.iv == pytest.approx(0.0)
    assert c_d1.delta == pytest.approx(0.0)
    assert c_d1.open_interest == 0
    assert c_d1.volume == 0

    # Day 2 09:30:00 was dropped (30% valid < 50%) AND same_session_only blocks Day 1 16:00 fallback
    snap_d2_0930 = hist.get_chain("SPY", to_et_timestamp(f"{d2.isoformat()} 09:30:00"), 500.0)
    assert snap_d2_0930.contracts == ()

    # With same_session_only=False and no staleness cap, Day 2 09:30 falls back to Day 1 16:00
    hist_cross = HistoricalChainFileAdapter(tmp_path, same_session_only=False)
    snap_d2_cross = hist_cross.get_chain(
        "SPY", to_et_timestamp(f"{d2.isoformat()} 09:30:00"), 500.0
    )
    assert snap_d2_cross.as_of_et == to_et_timestamp(f"{d1.isoformat()} 16:00:00")
    assert len(snap_d2_cross.contracts) == 1

    # Day 2 09:35:00 preserves deep-OTM bid=0.0, ask=0.01 (mid falls back from 0.0 -> 0.005)
    snap_d2_0935 = hist.get_chain("SPY", to_et_timestamp(f"{d2.isoformat()} 09:35:00"), 500.0)
    assert len(snap_d2_0935.contracts) == 3
    deep_otm = snap_d2_0935.find_contract("P", 470.0, exp)
    assert deep_otm is not None
    assert deep_otm.bid == pytest.approx(0.0)
    assert deep_otm.ask == pytest.approx(0.01)
    assert deep_otm.mid == pytest.approx(0.005)


def test_parquet_mmap_cache_bit_identical_and_invalidation(tmp_path: Path) -> None:
    """Parquet cold compile vs warm mmap reload is bit-identical and auto-invalidates on change."""
    d1 = date(2026, 6, 15)
    d2 = date(2026, 6, 16)
    exp1 = date(2026, 6, 16)
    exp2 = date(2026, 6, 18)

    def _make_rows(put_bid: float, put_ask: float, extra_strike: float | None = None) -> list[dict]:
        rows: list[dict] = [
            {
                "as_of_et": to_et_timestamp(f"{d1.isoformat()} 09:35:00"),
                "underlying": "SPY",
                "spot_price": 500.0,
                "expiration": exp1,
                "right": "P",
                "strike": 470.0,
                "bid": 0.0,
                "ask": 0.01,
                "mid": 0.0,
                "iv": 0.28,
                "delta": -0.02,
                "gamma": 0.001,
                "theta": -0.05,
                "vega": 0.02,
                "open_interest": 2500,
                "volume": 120,
            },
            {
                "as_of_et": to_et_timestamp(f"{d1.isoformat()} 09:35:00"),
                "underlying": "SPY",
                "spot_price": 500.0,
                "expiration": exp1,
                "right": "P",
                "strike": 500.0,
                "bid": put_bid,
                "ask": put_ask,
                "mid": 0.5 * (put_bid + put_ask),
                "iv": 0.21,
                "delta": -0.49,
                "gamma": 0.042,
                "theta": -0.35,
                "vega": 0.14,
                "open_interest": 9000,
                "volume": 1400,
            },
            {
                "as_of_et": to_et_timestamp(f"{d2.isoformat()} 10:00:00"),
                "underlying": "SPY",
                "spot_price": 498.5,
                "expiration": exp2,
                "right": "C",
                "strike": 500.0,
                "bid": 2.40,
                "ask": 2.50,
                "mid": 2.45,
                "iv": 0.195,
                "delta": 0.46,
                "gamma": 0.031,
                "theta": -0.22,
                "vega": 0.18,
                "open_interest": 7500,
                "volume": 950,
            },
        ]
        if extra_strike is not None:
            rows.append(
                {
                    "as_of_et": to_et_timestamp(f"{d1.isoformat()} 09:35:00"),
                    "underlying": "SPY",
                    "spot_price": 500.0,
                    "expiration": exp1,
                    "right": "C",
                    "strike": extra_strike,
                    "bid": 1.10,
                    "ask": 1.20,
                    "mid": 1.15,
                    "iv": 0.20,
                    "delta": 0.30,
                    "gamma": 0.025,
                    "theta": -0.18,
                    "vega": 0.11,
                    "open_interest": 4100,
                    "volume": 300,
                }
            )
        return rows

    pq_path = tmp_path / "SPY_chains.parquet"
    pd.DataFrame(_make_rows(2.10, 2.20)).to_parquet(pq_path, index=False)

    # 1. Cold compile with mmap cache enabled.
    ts_d1 = to_et_timestamp(f"{d1.isoformat()} 09:35:00")
    ts_d2 = to_et_timestamp(f"{d2.isoformat()} 10:00:00")
    cold_adapter = HistoricalChainFileAdapter(tmp_path, enable_mmap_cache=True)
    snap_d1_cold = cold_adapter.get_chain("SPY", ts_d1, 500.0)
    snap_d2_cold = cold_adapter.get_chain("SPY", ts_d2, 498.5)

    cache_dir = tmp_path / ".chain_mmap_cache" / "SPY"
    assert (cache_dir / "meta.json").is_file()
    assert (cache_dir / "ts_ns.npy").is_file()
    assert (cache_dir / "strike.npy").is_file()

    # 2. Warm mmap reload in a new adapter instance is bit-identical.
    warm_adapter = HistoricalChainFileAdapter(tmp_path, enable_mmap_cache=True)
    snap_d1_warm = warm_adapter.get_chain("SPY", ts_d1, 500.0)
    snap_d2_warm = warm_adapter.get_chain("SPY", ts_d2, 498.5)
    assert snap_d1_warm == snap_d1_cold
    assert snap_d2_warm == snap_d2_cold

    # Deep-OTM quote preserved (bid=0.0, ask=0.01 -> mid=0.005) and O(1) find_contract works.
    deep_otm = snap_d1_warm.find_contract("P", 470.0, exp1)
    assert deep_otm is not None
    assert deep_otm.bid == 0.0
    assert deep_otm.ask == 0.01
    assert deep_otm.mid == 0.005

    atm_put = snap_d1_warm.find_contract("P", 500.0, exp1)
    assert atm_put is not None
    assert atm_put.bid == 2.10
    assert atm_put.ask == 2.20
    assert atm_put.iv == 0.21
    assert atm_put.delta == -0.49
    assert atm_put.gamma == 0.042
    assert atm_put.theta == -0.35
    assert atm_put.vega == 0.14

    # 3. Modify Parquet file -> cache auto-invalidates and rebuilds with updated quotes.
    pd.DataFrame(_make_rows(2.55, 2.65, extra_strike=505.0)).to_parquet(pq_path, index=False)
    rebuilt_adapter = HistoricalChainFileAdapter(tmp_path, enable_mmap_cache=True)
    snap_d1_new = rebuilt_adapter.get_chain(
        "SPY", to_et_timestamp(f"{d1.isoformat()} 09:35:00"), 500.0
    )
    assert len(snap_d1_new.contracts) == 3
    atm_put_new = snap_d1_new.find_contract("P", 500.0, exp1)
    assert atm_put_new is not None
    assert atm_put_new.bid == pytest.approx(2.55)
    assert atm_put_new.ask == pytest.approx(2.65)
    assert snap_d1_new.find_contract("C", 505.0, exp1) is not None


def test_parquet_mmap_preserves_custom_dte_and_survives_triple_concurrent_ratio_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Custom DTE survives mmap round-trip; 3 concurrent ratio locks & OSError meta writes pass."""
    d1 = date(2026, 6, 15)
    exp1 = date(2026, 6, 16)
    ts_d1 = to_et_timestamp(f"{d1.isoformat()} 09:35:00")
    rows = [
        {
            "as_of_et": ts_d1,
            "underlying": "SPY",
            "spot_price": 500.0,
            "expiration": exp1,
            "right": "P",
            "strike": 500.0,
            "bid": 2.10,
            "ask": 2.20,
            "mid": 2.15,
            "iv": 0.21,
            "delta": -0.49,
            "gamma": 0.042,
            "theta": -0.35,
            "vega": 0.14,
            "open_interest": 9000,
            "volume": 1400,
            "dte_calendar": 7,
            "dte_trading": 4.5,
        },
        {
            "as_of_et": ts_d1,
            "underlying": "SPY",
            "spot_price": 500.0,
            "expiration": exp1,
            "right": "C",
            "strike": 505.0,
            "bid": 0.0,
            "ask": 0.05,
            "mid": 0.025,
            "iv": 0.20,
            "delta": 0.30,
            "gamma": 0.025,
            "theta": -0.18,
            "vega": 0.11,
            "open_interest": 4100,
            "volume": 300,
            "dte_calendar": 7,
            "dte_trading": 4.5,
        },
    ]
    pq_path = tmp_path / "SPY_chains.parquet"
    pd.DataFrame(rows).to_parquet(pq_path, index=False)

    # 1. Cold compile writes schema v2 + custom DTE sidecar arrays.
    a1 = HistoricalChainFileAdapter(tmp_path, min_valid_quote_ratio=0.0, enable_mmap_cache=True)
    snap1_cold = a1.get_chain("SPY", ts_d1, 500.0, min_dte=0, max_dte=30)
    assert len(snap1_cold.contracts) == 2
    assert all(c.dte_calendar == 7 for c in snap1_cold.contracts)
    assert all(c.dte_trading == pytest.approx(4.5) for c in snap1_cold.contracts)

    cache_dir = tmp_path / ".chain_mmap_cache" / "SPY"
    meta1 = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta1["schema_version"] == 2
    assert meta1["has_custom_dte_calendar"] is True
    assert meta1["has_custom_dte_trading"] is True
    assert (cache_dir / "custom_dte_calendar.npy").is_file()
    assert (cache_dir / "custom_dte_trading.npy").is_file()

    # 2. Warm mmap reload preserves custom DTE bit-for-bit.
    a1_warm = HistoricalChainFileAdapter(
        tmp_path, min_valid_quote_ratio=0.0, enable_mmap_cache=True
    )
    snap1_warm = a1_warm.get_chain("SPY", ts_d1, 500.0, min_dte=0, max_dte=30)
    assert snap1_warm == snap1_cold

    # 3. Three distinct min_valid_quote_ratio adapters open simultaneously (simulated lock nonce).
    orig_save = download_thetadata_chains.pd.DataFrame.to_parquet
    del orig_save
    import numpy as np

    orig_np_save = np.save
    lock_state = {"calls": 0}

    def _fail_first_root_save(file: Any, arr: Any, allow_pickle: bool = True) -> None:
        target = Path(str(file))
        if target.parent == cache_dir and lock_state["calls"] < 2:
            lock_state["calls"] += 1
            raise OSError("Simulated Windows locked memmap")
        orig_np_save(file, arr, allow_pickle=allow_pickle)

    monkeypatch.setattr(np, "save", _fail_first_root_save)
    a2 = HistoricalChainFileAdapter(tmp_path, min_valid_quote_ratio=0.25, enable_mmap_cache=True)
    snap2 = a2.get_chain("SPY", ts_d1, 500.0, min_dte=0, max_dte=30)
    meta2 = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    subdir2 = str(meta2["arrays_subdir"])
    assert subdir2.startswith("rev_")
    assert "0p250000" in subdir2
    assert len(subdir2.rsplit("_", 1)[-1]) == 8

    a3 = HistoricalChainFileAdapter(tmp_path, min_valid_quote_ratio=0.50, enable_mmap_cache=True)
    snap3 = a3.get_chain("SPY", ts_d1, 500.0, min_dte=0, max_dte=30)
    meta3 = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    subdir3 = str(meta3["arrays_subdir"])
    assert subdir3.startswith("rev_")
    assert "0p500000" in subdir3
    assert subdir3 != subdir2
    assert all(c.dte_calendar == 7 for c in snap2.contracts)
    assert all(c.dte_calendar == 7 for c in snap3.contracts)

    # 4. Graceful swallow if fallback write itself raises OSError.
    def _always_oserror(file: Any, arr: Any, allow_pickle: bool = True) -> None:
        del file, arr, allow_pickle
        raise OSError("Disk read-only")

    monkeypatch.setattr(np, "save", _always_oserror)
    a4 = HistoricalChainFileAdapter(tmp_path, min_valid_quote_ratio=0.75, enable_mmap_cache=True)
    snap4 = a4.get_chain("SPY", ts_d1, 500.0, min_dte=0, max_dte=30)
    assert len(snap4.contracts) == 2


def test_thetadata_downloader_redacts_api_key_in_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Downloader must never leak api_key in per-expiration or main() CLI errors."""
    import sys
    import types

    secret = "THETA_SUPER_SECRET_TOKEN_XYZ"

    class _FailingClient:
        def option_history_greeks_first_order(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            raise RuntimeError(f"401 Unauthorized for api_key={secret}")

    _, row_cnt, err = download_thetadata_chains._download_single_expiration(
        client=_FailingClient(),
        symbol="SPY",
        expiration=date(2026, 6, 16),
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 16),
        interval="5m",
        strike_range=60,
        include_ohlc=False,
        cache_path=tmp_path / "exp.parquet",
        api_key=secret,
    )
    assert row_cnt == 0
    assert err is not None
    assert secret not in err
    assert "<REDACTED>" in err

    # Case 1: ThetaClient(...) init failure containing secret escapes main() redacted with rc=1.
    class _InitFailClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            raise RuntimeError(f"Auth handshake failed for key={secret}")

    fake_pkg = types.ModuleType("thetadata")
    fake_client_mod = types.ModuleType("thetadata.client")
    monkeypatch.setattr(fake_client_mod, "ThetaClient", _InitFailClient, raising=False)
    monkeypatch.setattr(fake_pkg, "client", fake_client_mod, raising=False)
    monkeypatch.setitem(sys.modules, "thetadata", fake_pkg)
    monkeypatch.setitem(sys.modules, "thetadata.client", fake_client_mod)
    monkeypatch.setattr(download_thetadata_chains.pytime, "sleep", lambda _: None)

    rc_init = download_thetadata_chains.main(
        ["--symbols", "SPY", "--api-key", secret, "--out-dir", str(tmp_path)]
    )
    captured_init = capsys.readouterr()
    combined_init = captured_init.out + captured_init.err
    assert rc_init == 1
    assert "<REDACTED>" in combined_init
    assert secret not in combined_init

    # Case 2: option_list_expirations(...) failure containing secret is redacted with rc=1.
    class _ExpFailClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def option_list_expirations(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            raise RuntimeError(f"Expiration list denied for api_key={secret}")

    monkeypatch.setattr(fake_client_mod, "ThetaClient", _ExpFailClient, raising=False)
    rc_exp = download_thetadata_chains.main(
        ["--symbols", "SPY", "--api-key", secret, "--out-dir", str(tmp_path)]
    )
    captured_exp = capsys.readouterr()
    combined_exp = captured_exp.out + captured_exp.err
    assert rc_exp == 1
    assert "<REDACTED>" in combined_exp
    assert secret not in combined_exp


def test_vectorized_trading_days_to_expiry_matches_scalar_mon_to_sun_no_warnings() -> None:
    """_vectorized_trading_days_to_expiry matches scalar across Mon-Sun with zero warnings."""
    import warnings

    import numpy as np

    from rth_backtest.options.chain_store import _vectorized_trading_days_to_expiry

    # Monday 2026-06-15 through Sunday 2026-06-21 across pre-market, RTH, and post-close.
    timestamps: list[pd.Timestamp] = []
    expirations: list[date] = []
    for day_offset in range(7):
        day = date(2026, 6, 15 + day_offset)
        for hh, mm in ((9, 0), (10, 15), (15, 30), (16, 30)):
            ts = pd.Timestamp(day.year, day.month, day.day, hh, mm, tz=ET_TZ)
            assert isinstance(ts, pd.Timestamp)
            for exp_offset in (0, 1, 4):
                timestamps.append(ts)
                expirations.append(date(2026, 6, 15 + day_offset + exp_offset))

    ts_ns = np.asarray(
        [int(ts.tz_convert("UTC").value) for ts in timestamps],
        dtype=np.int64,
    )
    exp_ord = np.asarray([d.toordinal() for d in expirations], dtype=np.int64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vec_dte = _vectorized_trading_days_to_expiry(ts_ns, exp_ord)

    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    for idx, (ts, exp_d) in enumerate(zip(timestamps, expirations, strict=True)):
        scalar_dte = trading_days_to_expiry(ts, exp_d)
        assert vec_dte[idx] == pytest.approx(scalar_dte, abs=1e-12)


def _make_sample_thetadata_frames(
    *,
    timestamps: list[str],
    expirations: list[str],
    strikes: list[float],
    rights: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build synthetic ThetaData Greeks, OI, and OHLC frames for ground-truth parity tests."""
    greeks_rows: list[dict[str, Any]] = []
    oi_rows: list[dict[str, Any]] = []
    ohlc_rows: list[dict[str, Any]] = []
    for ts_s, exp_s, strike, right in zip(timestamps, expirations, strikes, rights, strict=True):
        greeks_rows.append(
            {
                "timestamp": ts_s,
                "expiration": exp_s,
                "strike": strike,
                "right": right,
                "bid": 2.10,
                "ask": 2.30,
                "underlying_price": 550.25,
                "implied_vol": 0.22,
                "delta": 0.45 if right.upper().startswith("C") else -0.45,
                "theta": -0.12,
                "vega": 14.5,
            }
        )
        day_s = ts_s.split(" ")[0]
        oi_rows.append(
            {
                "timestamp": f"{day_s} 00:00:00",
                "strike": strike,
                "right": right,
                "open_interest": int(strike * 10),
            }
        )
        ohlc_rows.append(
            {
                "timestamp": ts_s,
                "strike": strike,
                "right": right,
                "volume": int(strike),
            }
        )
    return pd.DataFrame(greeks_rows), pd.DataFrame(oi_rows), pd.DataFrame(ohlc_rows)


def test_normalize_thetadata_frame_vectorized_parity_single_and_multi_exp() -> None:
    """Vectorized normalizer matches BS greeks, OCC formatting, and joins on 1 & N expirations."""
    expected_cols = [
        "as_of_et",
        "underlying",
        "spot_price",
        "option_symbol",
        "expiration",
        "right",
        "strike",
        "bid",
        "ask",
        "mid",
        "iv",
        "delta",
        "gamma",
        "theta",
        "vega",
        "open_interest",
        "volume",
    ]

    # Single-expiration fast path
    g1, oi1, ohlc1 = _make_sample_thetadata_frames(
        timestamps=[
            "2026-06-15 10:00:00",
            "2026-06-15 09:35:00",
            "2026-06-15 09:35:00",
        ],
        expirations=["2026-06-19", "2026-06-19", "2026-06-19"],
        strikes=[555.0, 550.0, 550.0],
        rights=["CALL", "PUT", "CALL"],
    )
    # Duplicate OI row verifies keep="last"
    oi1_dup = pd.concat(
        [
            oi1,
            pd.DataFrame(
                [
                    {
                        "timestamp": "2026-06-15 00:00:00",
                        "strike": 550.0,
                        "right": "CALL",
                        "open_interest": 9999,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    norm1 = download_thetadata_chains.normalize_thetadata_frame(
        g1, symbol="spy", oi_df=oi1_dup, ohlc_df=ohlc1
    )
    assert list(norm1.columns) == expected_cols
    assert len(norm1) == 3
    assert norm1["underlying"].tolist() == ["SPY", "SPY", "SPY"]
    # Sorted by [as_of_et, expiration, strike, right]
    assert norm1["option_symbol"].tolist() == [
        "SPY   260619C00550000",
        "SPY   260619P00550000",
        "SPY   260619C00555000",
    ]
    assert norm1["open_interest"].tolist() == [9999, 5500, 5550]
    assert norm1["volume"].tolist() == [550, 550, 555]
    assert norm1["vega"].iloc[0] == pytest.approx(0.145, abs=1e-12)

    # Independent ground-truth gamma check against rth_backtest.options.pricing.bs_greeks
    for row in norm1.to_dict(orient="records"):
        exp_close = pd.Timestamp(f"{row['expiration']} 16:00:00", tz=ET_TZ)
        t_yr = max(0.0, (exp_close - row["as_of_et"]).total_seconds() / (365.0 * 86400.0))
        right_val: OptionRight = "C" if row["right"] == "C" else "P"
        ref_greeks = bs_greeks(
            spot=float(row["spot_price"]),
            strike=float(row["strike"]),
            time_to_expiry=t_yr,
            rate=0.045,
            volatility=float(row["iv"]),
            right=right_val,
            dividend_yield=0.013,
        )
        assert float(row["gamma"]) == pytest.approx(ref_greeks.gamma, rel=1e-11, abs=1e-12)

    # Multi-expiration fallback path (2 distinct expirations)
    g2, oi2, ohlc2 = _make_sample_thetadata_frames(
        timestamps=["2026-06-15 10:00:00", "2026-06-15 10:00:00"],
        expirations=["2026-06-26", "2026-06-19"],
        strikes=[560.0, 550.0],
        rights=["PUT", "CALL"],
    )
    norm2 = download_thetadata_chains.normalize_thetadata_frame(
        g2, symbol="SPY", oi_df=oi2, ohlc_df=ohlc2
    )
    assert list(norm2.columns) == expected_cols
    assert norm2["expiration"].tolist() == ["2026-06-19", "2026-06-26"]
    assert norm2["option_symbol"].tolist() == [
        "SPY   260619C00550000",
        "SPY   260626P00560000",
    ]
    for row in norm2.to_dict(orient="records"):
        exp_close = pd.Timestamp(f"{row['expiration']} 16:00:00", tz=ET_TZ)
        t_yr = max(0.0, (exp_close - row["as_of_et"]).total_seconds() / (365.0 * 86400.0))
        right_val2: OptionRight = "C" if row["right"] == "C" else "P"
        ref_greeks = bs_greeks(
            spot=float(row["spot_price"]),
            strike=float(row["strike"]),
            time_to_expiry=t_yr,
            rate=0.045,
            volatility=float(row["iv"]),
            right=right_val2,
            dividend_yield=0.013,
        )
        assert float(row["gamma"]) == pytest.approx(ref_greeks.gamma, rel=1e-11, abs=1e-12)


def test_thetadata_no_data_fast_fail_and_graceful_oi_ohlc_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NoDataFoundError & auth/arg errors do 0 retries; OI/OHLC NoData keeps valid Greeks."""
    sleeps: list[float] = []
    monkeypatch.setattr(download_thetadata_chains.pytime, "sleep", sleeps.append)

    class NoDataFoundError(Exception):
        pass

    class AuthenticationError(Exception):
        pass

    class _GrpcInvalidArgError(Exception):
        def code(self) -> str:
            return "StatusCode.INVALID_ARGUMENT"

    for exc_cls in (NoDataFoundError, AuthenticationError, _GrpcInvalidArgError):
        calls = 0

        def _failing(cls: type[Exception] = exc_cls) -> None:
            nonlocal calls
            calls += 1
            raise cls("non-retryable")

        with pytest.raises(exc_cls):
            download_thetadata_chains._with_retry(_failing, retries=4, base_delay=1.0)
        assert calls == 1
    assert sleeps == []

    # Case 1: Greeks raises NoDataFoundError -> returns (exp, 0, None) with 0 sleeps
    class _NoGreeksClient:
        def __init__(self) -> None:
            self.greeks_calls = 0

        def option_history_greeks_first_order(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            self.greeks_calls += 1
            raise NoDataFoundError("no greeks")

    c1 = _NoGreeksClient()
    cache1 = tmp_path / "no_greeks.parquet"
    _, rows1, err1 = download_thetadata_chains._download_single_expiration(
        client=c1,
        symbol="SPY",
        expiration=date(2026, 6, 19),
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 19),
        interval="5m",
        strike_range=60,
        include_ohlc=True,
        cache_path=cache1,
    )
    assert rows1 == 0
    assert err1 is None
    assert c1.greeks_calls == 1
    assert not cache1.exists()
    assert sleeps == []

    # Case 2: Greeks succeeds, OI and OHLC raise NoDataFoundError -> valid Greeks saved with 0s
    g_df, _, _ = _make_sample_thetadata_frames(
        timestamps=["2026-06-15 10:00:00"],
        expirations=["2026-06-19"],
        strikes=[550.0],
        rights=["CALL"],
    )

    class _AuxNoDataClient:
        def option_history_greeks_first_order(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            return g_df

        def option_history_open_interest(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            raise NoDataFoundError("no oi")

        def option_history_ohlc(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            raise NoDataFoundError("no ohlc")

    cache2 = tmp_path / "greeks_only.parquet"
    _, rows2, err2 = download_thetadata_chains._download_single_expiration(
        client=_AuxNoDataClient(),
        symbol="SPY",
        expiration=date(2026, 6, 19),
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 19),
        interval="5m",
        strike_range=60,
        include_ohlc=True,
        cache_path=cache2,
    )
    assert err2 is None
    assert rows2 == 1
    assert cache2.exists()
    saved = pd.read_parquet(cache2)
    assert saved["open_interest"].tolist() == [0]
    assert saved["volume"].tolist() == [0]
    assert float(saved["gamma"].iloc[0]) > 0.0
    assert sleeps == []


def test_thetadata_strike_range_rth_time_and_chunking_gt_30_days(tmp_path: Path) -> None:
    """Downloader forwards strike_range & RTH times and splits >30-day windows cleanly."""
    from datetime import time

    greeks_calls: list[dict[str, Any]] = []
    oi_calls: list[dict[str, Any]] = []
    ohlc_calls: list[dict[str, Any]] = []

    class _RecordingClient:
        def option_history_greeks_first_order(self, **kwargs: Any) -> pd.DataFrame:
            greeks_calls.append(dict(kwargs))
            ts = f"{kwargs['start_date'].isoformat()} 10:00:00"
            g_df, _, _ = _make_sample_thetadata_frames(
                timestamps=[ts],
                expirations=["2026-07-17"],
                strikes=[550.0],
                rights=["CALL"],
            )
            return g_df

        def option_history_open_interest(self, **kwargs: Any) -> pd.DataFrame:
            oi_calls.append(dict(kwargs))
            ts = f"{kwargs['start_date'].isoformat()} 10:00:00"
            _, oi_df, _ = _make_sample_thetadata_frames(
                timestamps=[ts],
                expirations=["2026-07-17"],
                strikes=[550.0],
                rights=["CALL"],
            )
            return oi_df

        def option_history_ohlc(self, **kwargs: Any) -> pd.DataFrame:
            ohlc_calls.append(dict(kwargs))
            ts = f"{kwargs['start_date'].isoformat()} 10:00:00"
            _, _, ohlc_df = _make_sample_thetadata_frames(
                timestamps=[ts],
                expirations=["2026-07-17"],
                strikes=[550.0],
                rights=["CALL"],
            )
            return ohlc_df

    cache_path = tmp_path / "chunked.parquet"
    _, row_cnt, err = download_thetadata_chains._download_single_expiration(
        client=_RecordingClient(),
        symbol="SPY",
        expiration=date(2026, 7, 17),
        win_start=date(2026, 6, 1),
        win_end=date(2026, 7, 16),
        interval="5m",
        strike_range=60,
        include_ohlc=True,
        cache_path=cache_path,
    )
    assert err is None
    assert row_cnt == 2

    expected_chunks = [
        (date(2026, 6, 1), date(2026, 7, 1)),
        (date(2026, 7, 2), date(2026, 7, 16)),
    ]
    assert [(c["start_date"], c["end_date"]) for c in greeks_calls] == expected_chunks
    assert [(c["start_date"], c["end_date"]) for c in oi_calls] == expected_chunks
    assert [(c["start_date"], c["end_date"]) for c in ohlc_calls] == expected_chunks

    for call in greeks_calls:
        assert call["strike_range"] == 60
        assert call["start_time"] == time(9, 30, 0)
        assert call["end_time"] == time(16, 0, 0)
    for call in oi_calls:
        assert call["strike_range"] == 60
    for call in ohlc_calls:
        assert call["strike_range"] == 60
        assert call["start_time"] == time(9, 30, 0)
        assert call["end_time"] == time(16, 0, 0)


def test_thetadata_atomic_write_corrupt_cache_and_metadata_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Atomic writes clean .tmp on failure; corrupt & narrower-meta caches re-download."""
    g_df, oi_df, ohlc_df = _make_sample_thetadata_frames(
        timestamps=["2026-06-15 10:00:00"],
        expirations=["2026-06-19"],
        strikes=[550.0],
        rights=["CALL"],
    )
    norm = download_thetadata_chains.normalize_thetadata_frame(
        g_df, symbol="SPY", oi_df=oi_df, ohlc_df=ohlc_df
    )

    # 1. Atomic write failure cleans up sibling .tmp file
    fail_target = tmp_path / "atomic_fail.parquet"

    def _boom_replace(src: Any, dst: Any) -> None:
        del src, dst
        raise OSError("simulated replace failure")

    with monkeypatch.context() as mp:
        mp.setattr(download_thetadata_chains.os, "replace", _boom_replace)
        with pytest.raises(OSError, match="simulated replace failure"):
            download_thetadata_chains._write_parquet_atomic(norm, fail_target)
    assert not fail_target.exists()
    assert list(tmp_path.glob("*.tmp")) == []

    # 2. Corrupt/truncated cache file is detected and re-downloaded
    corrupt_path = tmp_path / "corrupt.parquet"
    corrupt_path.write_bytes(b"TRUNCATED_NOT_PARQUET")
    assert not download_thetadata_chains._is_valid_cache_file(
        corrupt_path,
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 19),
        interval="5m",
        strike_range=20,
        include_ohlc=False,
    )

    class _GoodClient:
        def __init__(self) -> None:
            self.downloads = 0

        def option_history_greeks_first_order(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            self.downloads += 1
            return g_df

        def option_history_open_interest(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            return oi_df

        def option_history_ohlc(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            return ohlc_df

    client = _GoodClient()
    _, rows_repaired, err = download_thetadata_chains._download_single_expiration(
        client=client,
        symbol="SPY",
        expiration=date(2026, 6, 19),
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 19),
        interval="5m",
        strike_range=20,
        include_ohlc=False,
        cache_path=corrupt_path,
    )
    assert err is None
    assert rows_repaired == 1
    assert client.downloads == 1

    # Matching request -> cache hit (-1), no new download
    _, rows_hit, err_hit = download_thetadata_chains._download_single_expiration(
        client=client,
        symbol="SPY",
        expiration=date(2026, 6, 19),
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 19),
        interval="5m",
        strike_range=20,
        include_ohlc=False,
        cache_path=corrupt_path,
    )
    assert err_hit is None
    assert rows_hit == -1
    assert client.downloads == 1

    # Wider strike_range=60 invalidates strike_range=20 cache
    _, rows_wide, err_wide = download_thetadata_chains._download_single_expiration(
        client=client,
        symbol="SPY",
        expiration=date(2026, 6, 19),
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 19),
        interval="5m",
        strike_range=60,
        include_ohlc=False,
        cache_path=corrupt_path,
    )
    assert err_wide is None
    assert rows_wide == 1
    assert client.downloads == 2

    # Requiring include_ohlc=True invalidates include_ohlc=False cache
    _, rows_ohlc, err_ohlc = download_thetadata_chains._download_single_expiration(
        client=client,
        symbol="SPY",
        expiration=date(2026, 6, 19),
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 19),
        interval="5m",
        strike_range=60,
        include_ohlc=True,
        cache_path=corrupt_path,
    )
    assert err_ohlc is None
    assert rows_ohlc == 1
    assert client.downloads == 3

    # 3. Legacy Parquet without custom metadata passes default check, fails strict_cache_meta
    legacy_path = tmp_path / "legacy.parquet"
    norm.to_parquet(legacy_path, index=False)
    assert download_thetadata_chains._is_valid_cache_file(
        legacy_path,
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 19),
        interval="5m",
        strike_range=60,
        include_ohlc=True,
        strict_cache_meta=False,
    )
    assert not download_thetadata_chains._is_valid_cache_file(
        legacy_path,
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 19),
        interval="5m",
        strike_range=60,
        include_ohlc=True,
        strict_cache_meta=True,
    )


def test_thetadata_aimd_controller_and_jitter_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """AIMD scales down on 429 + cooldown, scales up on gain, holds on plateau/blip/no_data."""
    now = [100.0]
    sleeps: list[float] = []

    def _fake_clock() -> float:
        return now[0]

    def _fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    ctrl = download_thetadata_chains.AdaptiveConcurrencyController(
        start_workers=12,
        min_workers=2,
        max_workers=16,
        window_size=4,
        window_seconds=60.0,
        cooldown_seconds=3.0,
        blip_threshold=3,
        plateau_gain_ratio=0.05,
        clock=_fake_clock,
        sleep_fn=_fake_sleep,
    )

    # 1. Rate-limit -> multiplicative decrease 12 -> int(12 * 0.7) == 8 + cooldown gate
    ctrl.record_retry(RuntimeError("HTTP 429 RESOURCE_EXHAUSTED"), attempt=0, delay=2.0)
    assert ctrl.current_workers == 8
    assert ctrl.cooldown_remaining() == pytest.approx(3.0)
    # Concurrent 429 inside cooldown does not double-collapse workers
    ctrl.record_retry(RuntimeError("429 throttle"), attempt=0, delay=2.0)
    assert ctrl.current_workers == 8
    ctrl.wait_if_cooling_down()
    assert sleeps == [pytest.approx(3.0)]
    assert ctrl.cooldown_remaining() == 0.0

    # Drain window with the rate-limit event present -> holds at 8
    action: str | None = None
    for _ in range(4):
        now[0] += 1.0
        _, action = ctrl.record_completion(ok=True)
    assert ctrl.current_workers == 8
    assert action is not None and "HOLD" in action

    # 2. Clean window 1 (4 completions in 4.0s = 60 exp/min) -> AI 8 -> 9
    for _ in range(4):
        now[0] += 1.0
        _, action = ctrl.record_completion(ok=True)
    assert ctrl.current_workers == 9
    assert action is not None and "AI 8->9" in action

    # 3. Clean window 2 with throughput gain (4 completions in 2.0s = 120 exp/min) -> AI 9 -> 10
    for _ in range(4):
        now[0] += 0.5
        _, action = ctrl.record_completion(ok=True)
    assert ctrl.current_workers == 10
    assert action is not None and "AI 9->10" in action

    # 4. Clean window 3 with throughput plateau (4 completions in 2.0s = 120 exp/min) -> HOLD 10
    for _ in range(4):
        now[0] += 0.5
        _, action = ctrl.record_completion(ok=True)
    assert ctrl.current_workers == 10
    assert action is not None and "plateau" in action

    # 5. Isolated non-429 blip below threshold (1 timeout < 3) -> HOLD 10
    ctrl.record_retry(RuntimeError("read timed out"), attempt=0, delay=1.0)
    for _ in range(4):
        now[0] += 0.5
        _, action = ctrl.record_completion(ok=True)
    assert ctrl.current_workers == 10
    assert action is not None and "blip=1" in action

    # 6. NoDataFoundError never penalizes workers
    class NoDataFoundError(Exception):
        pass

    ctrl.record_retry(NoDataFoundError("empty"), attempt=0, delay=0.0)
    for _ in range(4):
        now[0] += 0.5
        _, action = ctrl.record_completion(ok=True, no_data=True)
    assert ctrl.current_workers == 10
    assert action is not None and "no_data" in action

    # 7. Jittered exponential backoff bounds in _with_retry
    retry_sleeps: list[float] = []
    monkeypatch.setattr(download_thetadata_chains.pytime, "sleep", retry_sleeps.append)
    seen_callbacks: list[tuple[int, float]] = []
    calls = 0

    def _flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 4:
            raise RuntimeError("transient 503")
        return "ok"

    res = download_thetadata_chains._with_retry(
        _flaky,
        retries=4,
        base_delay=2.0,
        on_retry=lambda _exc, att, dly: seen_callbacks.append((att, dly)),
    )
    assert res == "ok"
    assert len(retry_sleeps) == 3
    assert len(seen_callbacks) == 3
    for attempt_idx, delay_val in enumerate(retry_sleeps):
        raw = 2.0 * (2**attempt_idx)
        assert 0.5 * raw <= delay_val <= 1.5 * raw
        assert seen_callbacks[attempt_idx] == (attempt_idx, delay_val)


def test_thetadata_streaming_merge_parity_and_adapter_compatibility(tmp_path: Path) -> None:
    """Streaming month-by-month ParquetWriter merge is bit-identical to in-memory concat+sort."""
    # Expiration 1 spans May 29 -> June 2 (crosses May/June boundary)
    g1, oi1, ohlc1 = _make_sample_thetadata_frames(
        timestamps=[
            "2026-05-29 15:55:00",
            "2026-06-01 09:35:00",
            "2026-06-02 10:00:00",
        ],
        expirations=["2026-06-05", "2026-06-05", "2026-06-05"],
        strikes=[540.0, 545.0, 540.0],
        rights=["CALL", "PUT", "CALL"],
    )
    # Expiration 2 spans June 1 -> July 2 (crosses June/July boundary, overlaps Exp 1)
    g2, oi2, ohlc2 = _make_sample_thetadata_frames(
        timestamps=[
            "2026-06-01 09:35:00",
            "2026-06-30 15:55:00",
            "2026-07-01 09:35:00",
            "2026-07-02 10:05:00",
        ],
        expirations=["2026-07-03", "2026-07-03", "2026-07-03", "2026-07-03"],
        strikes=[545.0, 550.0, 555.0, 560.0],
        rights=["CALL", "PUT", "CALL", "PUT"],
    )
    # Expiration 3 purely in July with earlier timestamp than Exp 2's last bar
    g3, oi3, ohlc3 = _make_sample_thetadata_frames(
        timestamps=["2026-07-01 09:35:00"],
        expirations=["2026-07-10"],
        strikes=[550.0],
        rights=["PUT"],
    )

    norm_fn = download_thetadata_chains.normalize_thetadata_frame
    frames = [
        norm_fn(g1, symbol="SPY", oi_df=oi1, ohlc_df=ohlc1),
        norm_fn(g2, symbol="SPY", oi_df=oi2, ohlc_df=ohlc2),
        norm_fn(g3, symbol="SPY", oi_df=oi3, ohlc_df=ohlc3),
    ]
    cache_paths: list[Path] = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"exp_{idx}.parquet"
        download_thetadata_chains._write_parquet_atomic(frame, p)
        cache_paths.append(p)

    # Pass cache_paths out of chronological order to verify strict global sort
    streamed_path = tmp_path / "SPY_chains.parquet"
    written_rows = download_thetadata_chains.merge_cached_parquets_streaming(
        [cache_paths[2], cache_paths[0], cache_paths[1]],
        streamed_path,
    )

    ref_df = (
        pd.concat([pd.read_parquet(p) for p in cache_paths], ignore_index=True)
        .sort_values(by=["as_of_et", "expiration", "strike", "right"], kind="mergesort")
        .reset_index(drop=True)
    )
    streamed_df = pd.read_parquet(streamed_path)
    assert written_rows == len(ref_df)
    pd.testing.assert_frame_equal(streamed_df, ref_df, check_exact=True)
    assert list(tmp_path.glob("*.tmp")) == []

    # Verify HistoricalChainFileAdapter loads streamed Parquet cleanly with America/New_York tz
    adapter = HistoricalChainFileAdapter(tmp_path)
    target_ts = to_et_timestamp("2026-06-01T09:35:00-04:00")
    snap = adapter.get_chain("SPY", target_ts, 550.25)
    assert len(snap.contracts) == 2
    assert snap.as_of_et == target_ts


def test_thetadata_permanent_failure_writes_redacted_json_and_exits_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Permanent expiration failures write redacted *_failed_expirations.json and return 1."""
    import sys
    import types

    secret = "THETA_FAIL_JSON_SECRET_999"
    good_exp = date(2026, 6, 16)
    bad_exp = date(2026, 6, 17)

    g_good, oi_good, _ = _make_sample_thetadata_frames(
        timestamps=["2026-06-15 10:00:00"],
        expirations=["2026-06-16"],
        strikes=[550.0],
        rights=["CALL"],
    )

    class _PartialFailClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def option_list_expirations(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            return pd.DataFrame({"expiration": ["2026-06-16", "2026-06-17"]})

        def option_history_greeks_first_order(self, **kwargs: Any) -> pd.DataFrame:
            if kwargs["expiration"] == bad_exp:
                raise RuntimeError(f"500 Server Error for api_key={secret}")
            return g_good

        def option_history_open_interest(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            return oi_good

    fake_pkg = types.ModuleType("thetadata")
    fake_client_mod = types.ModuleType("thetadata.client")
    monkeypatch.setattr(fake_client_mod, "ThetaClient", _PartialFailClient, raising=False)
    monkeypatch.setattr(fake_pkg, "client", fake_client_mod, raising=False)
    monkeypatch.setitem(sys.modules, "thetadata", fake_pkg)
    monkeypatch.setitem(sys.modules, "thetadata.client", fake_client_mod)
    monkeypatch.setattr(download_thetadata_chains.pytime, "sleep", lambda _: None)

    rc = download_thetadata_chains.main(
        [
            "--symbols",
            "SPY",
            "--start-date",
            "2026-06-15",
            "--end-date",
            "2026-06-18",
            "--max-dte",
            "5",
            "--skip-ohlc",
            "--max-requeue",
            "1",
            "--api-key",
            secret,
            "--out-dir",
            str(tmp_path),
        ]
    )
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert rc == 1
    assert secret not in combined
    assert "<REDACTED>" in combined

    failed_json = tmp_path / "SPY_failed_expirations.json"
    assert failed_json.exists()
    raw_text = failed_json.read_text(encoding="utf-8")
    assert secret not in raw_text
    assert "<REDACTED>" in raw_text
    payload = json.loads(raw_text)
    assert payload["symbol"] == "SPY"
    assert payload["failed_count"] == 1
    assert payload["failures"][0]["expiration"] == bad_exp.isoformat()
    assert payload["failures"][0]["attempts"] == 2

    # Successful expiration was still cached and merged
    merged_path = tmp_path / "SPY_chains.parquet"
    assert merged_path.exists()
    merged_df = pd.read_parquet(merged_path)
    assert len(merged_df) == 1
    assert merged_df["expiration"].tolist() == [good_exp.isoformat()]


def test_thetadata_corrupt_cache_survives_nodata_and_streaming_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Corrupt cache files are unlinked on empty re-download and skipped by streaming merge."""
    import sys
    import types

    good_exp = date(2026, 6, 16)
    bad_exp = date(2026, 6, 17)
    cache_dir = tmp_path / "_cache" / "SPY"
    cache_dir.mkdir(parents=True, exist_ok=True)
    corrupt_path = cache_dir / f"{bad_exp.isoformat()}.parquet"
    corrupt_path.write_bytes(b"TRUNCATED_CORRUPT_FILE")

    g_good, oi_good, _ = _make_sample_thetadata_frames(
        timestamps=["2026-06-15 10:00:00"],
        expirations=["2026-06-16"],
        strikes=[550.0],
        rights=["CALL"],
    )

    class NoDataFoundError(Exception):
        pass

    class _NoDataClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def option_list_expirations(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            return pd.DataFrame({"expiration": [good_exp.isoformat(), bad_exp.isoformat()]})

        def option_history_greeks_first_order(self, **kwargs: Any) -> pd.DataFrame:
            if kwargs["expiration"] == bad_exp:
                raise NoDataFoundError("No data for expiration")
            return g_good

        def option_history_open_interest(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            return oi_good

    fake_pkg = types.ModuleType("thetadata")
    fake_client_mod = types.ModuleType("thetadata.client")
    monkeypatch.setattr(fake_client_mod, "ThetaClient", _NoDataClient, raising=False)
    monkeypatch.setattr(fake_pkg, "client", fake_client_mod, raising=False)
    monkeypatch.setitem(sys.modules, "thetadata", fake_pkg)
    monkeypatch.setitem(sys.modules, "thetadata.client", fake_client_mod)

    rc = download_thetadata_chains.main(
        [
            "--symbols",
            "SPY",
            "--start-date",
            "2026-06-15",
            "--end-date",
            "2026-06-18",
            "--max-dte",
            "5",
            "--skip-ohlc",
            "--api-key",
            "DUMMY_KEY",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert not corrupt_path.exists()
    merged_path = tmp_path / "SPY_chains.parquet"
    assert merged_path.exists()
    merged_df = pd.read_parquet(merged_path)
    assert len(merged_df) == 1
    assert merged_df["expiration"].tolist() == [good_exp.isoformat()]

    # Direct streaming merge skips corrupt file with warning and merges healthy rows
    corrupt_direct = tmp_path / "corrupt_direct.parquet"
    corrupt_direct.write_bytes(b"TRUNCATED_CORRUPT_FILE")
    valid_path = cache_dir / f"{good_exp.isoformat()}.parquet"
    direct_out = tmp_path / "direct_merged.parquet"
    capsys.readouterr()
    merged_rows = download_thetadata_chains.merge_cached_parquets_streaming(
        [valid_path, corrupt_direct], direct_out
    )
    captured = capsys.readouterr()
    assert merged_rows == 1
    assert "[MERGE] WARNING:" in captured.out
    assert "corrupt_direct.parquet" in captured.out
    assert pd.read_parquet(direct_out)["expiration"].tolist() == [good_exp.isoformat()]


def test_thetadata_broken_process_pool_records_redacted_failures_and_exits_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """BrokenProcessPool aborts cleanly on submit/result, redacts secrets, and exits 1."""
    import sys
    import types
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool

    secret = "THETA_POOL_SECRET_+/=%99"
    cached_exp = date(2026, 6, 16)
    exp1 = date(2026, 6, 17)
    exp2 = date(2026, 6, 18)
    exp3 = date(2026, 6, 19)

    g_cached, oi_cached, _ = _make_sample_thetadata_frames(
        timestamps=["2026-06-15 10:00:00"],
        expirations=[cached_exp.isoformat()],
        strikes=[550.0],
        rights=["CALL"],
    )
    cache_dir = tmp_path / "_cache" / "SPY"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_df = download_thetadata_chains.normalize_thetadata_frame(
        g_cached, symbol="SPY", oi_df=oi_cached
    )
    cached_meta = download_thetadata_chains._build_cache_meta(
        symbol="SPY",
        expiration=cached_exp,
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 16),
        interval="5m",
        strike_range=40,
        include_ohlc=False,
    )
    download_thetadata_chains._write_parquet_atomic(
        cached_df, cache_dir / f"{cached_exp.isoformat()}.parquet", meta=cached_meta
    )

    # 1. Direct _init_worker_process secret-redaction check
    class _BrokenInitClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            raise RuntimeError(f"auth failed for key={secret}")

    fake_pkg = types.ModuleType("thetadata")
    fake_client_mod = types.ModuleType("thetadata.client")
    monkeypatch.setattr(fake_client_mod, "ThetaClient", _BrokenInitClient, raising=False)
    monkeypatch.setattr(fake_pkg, "client", fake_client_mod, raising=False)
    monkeypatch.setitem(sys.modules, "thetadata", fake_pkg)
    monkeypatch.setitem(sys.modules, "thetadata.client", fake_client_mod)

    with pytest.raises(RuntimeError) as init_exc:
        download_thetadata_chains._init_worker_process(secret)
    assert secret not in str(init_exc.value)
    assert "<REDACTED>" in str(init_exc.value)

    # 2. Direct _run_process_job check
    class _StubWorkerClient:
        def option_history_greeks_first_order(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            return g_cached

        def option_history_open_interest(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            return oi_cached

    monkeypatch.setattr(download_thetadata_chains, "_WORKER_CLIENT", _StubWorkerClient())
    monkeypatch.setattr(download_thetadata_chains, "_WORKER_API_KEY", secret)
    pjob_ok = download_thetadata_chains._ProcessJob(
        symbol="SPY",
        expiration=cached_exp,
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 16),
        interval="5m",
        strike_range=40,
        include_ohlc=False,
        cache_path=tmp_path / "run_job_ok.parquet",
        strict_cache_meta=False,
    )
    j_exp, j_rows, j_err, j_retries = download_thetadata_chains._run_process_job(pjob_ok)
    assert j_exp == cached_exp
    assert j_rows == 1
    assert j_err is None
    assert j_retries == []

    # 3. main() with BrokenProcessPool raised from fut.result()
    class _ListOnlyClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def option_list_expirations(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            return pd.DataFrame(
                {
                    "expiration": [
                        cached_exp.isoformat(),
                        exp1.isoformat(),
                        exp2.isoformat(),
                        exp3.isoformat(),
                    ]
                }
            )

    monkeypatch.setattr(fake_client_mod, "ThetaClient", _ListOnlyClient, raising=False)

    shutdown_calls: list[tuple[bool, bool]] = []

    class _FakeBrokenOnResultPool:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Future[Any]:
            del fn, args, kwargs
            fut: Future[Any] = Future()
            fut.set_exception(BrokenProcessPool(f"worker died for api_key={secret}"))
            return fut

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))

    monkeypatch.setattr(
        download_thetadata_chains, "ProcessPoolExecutor", _FakeBrokenOnResultPool
    )

    rc = download_thetadata_chains.main(
        [
            "--symbols",
            "SPY",
            "--start-date",
            "2026-06-15",
            "--end-date",
            "2026-06-20",
            "--max-dte",
            "5",
            "--strike-range",
            "40",
            "--skip-ohlc",
            "--processes",
            "2",
            "--workers",
            "2",
            "--api-key",
            secret,
            "--out-dir",
            str(tmp_path),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert secret not in (captured.out + captured.err)
    assert "<REDACTED>" in (captured.out + captured.err)
    assert shutdown_calls == [(True, True)]

    failed_json = tmp_path / "SPY_failed_expirations.json"
    assert failed_json.exists()
    raw_json = failed_json.read_text(encoding="utf-8")
    assert secret not in raw_json
    assert "<REDACTED>" in raw_json
    payload = json.loads(raw_json)
    failed_exps = {item["expiration"] for item in payload["failures"]}
    assert failed_exps == {exp1.isoformat(), exp2.isoformat(), exp3.isoformat()}

    merged_path = tmp_path / "SPY_chains.parquet"
    assert merged_path.exists()
    assert pd.read_parquet(merged_path)["expiration"].tolist() == [cached_exp.isoformat()]

    # 4. BrokenProcessPool raised directly from executor.submit()
    class _FakeBrokenOnSubmitPool:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Future[Any]:
            del fn, args, kwargs
            raise BrokenProcessPool(f"submit died for key={secret}")

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))

    monkeypatch.setattr(
        download_thetadata_chains, "ProcessPoolExecutor", _FakeBrokenOnSubmitPool
    )
    _, submit_failures = download_thetadata_chains._execute_symbol_jobs(
        sym="SPY",
        pending_jobs=[
            (exp1, date(2026, 6, 15), exp1, tmp_path / "e1.parquet"),
            (exp2, date(2026, 6, 15), exp2, tmp_path / "e2.parquet"),
        ],
        total_jobs=2,
        cached_count=0,
        client=None,
        interval="5m",
        strike_range=40,
        include_ohlc=False,
        api_key=secret,
        strict_cache_meta=False,
        adaptive=False,
        start_workers=2,
        min_workers=1,
        max_workers=2,
        processes=2,
        max_requeue=2,
    )
    assert set(submit_failures.keys()) == {exp1, exp2}
    for _, _, tries, msg in submit_failures.values():
        assert tries == 1
        assert secret not in msg
        assert "<REDACTED>" in msg


def test_thetadata_remediation_polish_low_items(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify L-1 AIMD cap re-read, L-2 URL redaction, L-3 class fast-fail, and L-4 strike=0."""
    import urllib.parse
    from concurrent.futures import Future

    # L-1: no submission overshoot when current_workers drops during wait_if_cooling_down()
    submitted_exps: list[date] = []

    class _DroppingController:
        def __init__(self) -> None:
            self.current_workers = 2
            self.wait_calls = 0

        def wait_if_cooling_down(self) -> None:
            self.wait_calls += 1
            if self.wait_calls == 2:
                self.current_workers = 1

        def record_retry(self, exc: BaseException, attempt: int, delay: float) -> None:
            del exc, attempt, delay

        def record_retry_kind(self, kind: str) -> None:
            del kind

        def record_completion(
            self, *, ok: bool, no_data: bool = False, err: str | None = None
        ) -> tuple[int, str | None]:
            del ok, no_data, err
            return (self.current_workers, None)

    dropping_ctrl = _DroppingController()

    class _CapturingThreadPool:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Future[Any]:
            del fn, args
            submitted_exps.append(kwargs["expiration"])
            fut: Future[Any] = Future()
            fut.set_result((kwargs["expiration"], 1, None))
            return fut

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            del wait, cancel_futures

    def _fake_wait(
        fs: Any, return_when: Any = None
    ) -> tuple[set[Future[Any]], set[Future[Any]]]:
        del return_when
        done = set(fs)
        assert len(done) == 1
        return (done, set())

    monkeypatch.setattr(
        download_thetadata_chains,
        "AdaptiveConcurrencyController",
        lambda **kwargs: dropping_ctrl,
    )
    monkeypatch.setattr(download_thetadata_chains, "ThreadPoolExecutor", _CapturingThreadPool)
    monkeypatch.setattr(download_thetadata_chains, "wait", _fake_wait)

    ok_cnt, fail_map = download_thetadata_chains._execute_symbol_jobs(
        sym="SPY",
        pending_jobs=[
            (date(2026, 6, 16), date(2026, 6, 15), date(2026, 6, 16), tmp_path / "a.parquet"),
            (date(2026, 6, 17), date(2026, 6, 15), date(2026, 6, 17), tmp_path / "b.parquet"),
        ],
        total_jobs=2,
        cached_count=0,
        client=object(),
        interval="5m",
        strike_range=40,
        include_ohlc=False,
        api_key="DUMMY",
        strict_cache_meta=False,
        adaptive=True,
        start_workers=2,
        min_workers=1,
        max_workers=2,
        processes=1,
        max_requeue=0,
    )
    assert ok_cnt == 2
    assert fail_map == {}
    assert len(submitted_exps) == 2

    # L-2: _redact_secret scrubs both raw and URL-encoded secrets containing +/=%
    raw_secret = "Ab+Cd/Ef=Gh%Ij"
    encoded_secret = urllib.parse.quote(raw_secret, safe="")
    assert encoded_secret != raw_secret
    msg = f"raw={raw_secret} enc={encoded_secret}"
    scrubbed = download_thetadata_chains._redact_secret(msg, raw_secret)
    assert raw_secret not in scrubbed
    assert encoded_secret not in scrubbed
    assert scrubbed == "raw=<REDACTED> enc=<REDACTED>"

    # L-3: AuthenticationError("bad creds") fast-fails _execute_symbol_jobs with attempts == 1
    monkeypatch.undo()

    class AuthenticationError(Exception):
        pass

    class _AuthFailClient:
        def option_history_greeks_first_order(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            raise AuthenticationError("bad creds")

    auth_exp = date(2026, 6, 16)
    _, auth_fails = download_thetadata_chains._execute_symbol_jobs(
        sym="SPY",
        pending_jobs=[(auth_exp, date(2026, 6, 15), auth_exp, tmp_path / "auth.parquet")],
        total_jobs=1,
        cached_count=0,
        client=_AuthFailClient(),
        interval="5m",
        strike_range=40,
        include_ohlc=False,
        api_key="DUMMY",
        strict_cache_meta=False,
        adaptive=False,
        start_workers=1,
        min_workers=1,
        max_workers=1,
        processes=1,
        max_requeue=3,
    )
    assert auth_exp in auth_fails
    assert auth_fails[auth_exp][2] == 1
    assert "AuthenticationError:" in auth_fails[auth_exp][3]
    assert not download_thetadata_chains._is_non_retryable_message("RuntimeError: transient 500")

    # L-4: strike_range=0 treated as unbounded in _is_valid_cache_file
    g_sample, oi_sample, _ = _make_sample_thetadata_frames(
        timestamps=["2026-06-15 10:00:00"],
        expirations=["2026-06-16"],
        strikes=[550.0],
        rights=["CALL"],
    )
    norm_sample = download_thetadata_chains.normalize_thetadata_frame(
        g_sample, symbol="SPY", oi_df=oi_sample
    )
    unbounded_path = tmp_path / "unbounded_sr0.parquet"
    meta_sr0 = download_thetadata_chains._build_cache_meta(
        symbol="SPY",
        expiration=date(2026, 6, 16),
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 16),
        interval="5m",
        strike_range=0,
        include_ohlc=False,
    )
    download_thetadata_chains._write_parquet_atomic(norm_sample, unbounded_path, meta=meta_sr0)
    assert download_thetadata_chains._is_valid_cache_file(
        unbounded_path,
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 16),
        interval="5m",
        strike_range=60,
        include_ohlc=False,
        strict_cache_meta=True,
    )

    finite_path = tmp_path / "finite_sr40.parquet"
    meta_sr40 = download_thetadata_chains._build_cache_meta(
        symbol="SPY",
        expiration=date(2026, 6, 16),
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 16),
        interval="5m",
        strike_range=40,
        include_ohlc=False,
    )
    download_thetadata_chains._write_parquet_atomic(norm_sample, finite_path, meta=meta_sr40)
    assert not download_thetadata_chains._is_valid_cache_file(
        finite_path,
        win_start=date(2026, 6, 15),
        win_end=date(2026, 6, 16),
        interval="5m",
        strike_range=0,
        include_ohlc=False,
        strict_cache_meta=True,
    )


def test_thetadata_l6_l7_defense_in_depth(tmp_path: Path) -> None:
    """Verify L-6 case-insensitive percent/quote_plus redaction and L-7 MRO/gRPC fast-fail."""
    import urllib.parse

    # L-6: case-insensitive %XX hex and quote_plus redaction without over-redacting literal case
    secret = "Ab+Cd/Ef=Gh%Ij Kl"
    q_upper = urllib.parse.quote(secret, safe="")
    q_lower = "Ab%2bCd%2fEf%3dGh%25Ij%20Kl"
    q_mixed = "Ab%2bCd%2FEf%3dGh%25Ij%20Kl"
    qp_lower = "Ab%2bCd%2fEf%3dGh%25Ij+Kl"
    diff_case = "ab%2bcd/ef=gh%25ij kl"
    msg = (
        f"raw={secret} qu={q_upper} ql={q_lower} qm={q_mixed} "
        f"qpl={qp_lower} dc={diff_case}"
    )
    scrubbed = download_thetadata_chains._redact_secret(msg, secret)
    assert scrubbed == (
        "raw=<REDACTED> qu=<REDACTED> ql=<REDACTED> qm=<REDACTED> "
        f"qpl=<REDACTED> dc={diff_case}"
    )

    # L-7a: subclass of non-retryable base preserves base in prefix and fast-fails
    class AuthenticationError(Exception):
        pass

    class ThetaAuthError(AuthenticationError):
        pass

    class _SubclassAuthClient:
        def option_history_greeks_first_order(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            raise ThetaAuthError("bad creds")

    sub_exp = date(2026, 6, 16)
    _, sub_fails = download_thetadata_chains._execute_symbol_jobs(
        sym="SPY",
        pending_jobs=[(sub_exp, date(2026, 6, 15), sub_exp, tmp_path / "sub_auth.parquet")],
        total_jobs=1,
        cached_count=0,
        client=_SubclassAuthClient(),
        interval="5m",
        strike_range=40,
        include_ohlc=False,
        api_key="DUMMY",
        strict_cache_meta=False,
        adaptive=False,
        start_workers=1,
        min_workers=1,
        max_workers=1,
        processes=1,
        max_requeue=3,
    )
    assert sub_exp in sub_fails
    assert sub_fails[sub_exp][2] == 1
    assert "ThetaAuthError(AuthenticationError):" in sub_fails[sub_exp][3]

    # L-7b: exception with gRPC code() token not present in message fast-fails
    class _GrpcPermDeniedError(Exception):
        def code(self) -> str:
            return "StatusCode.PERMISSION_DENIED"

    class _GrpcClient:
        def option_history_greeks_first_order(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            raise _GrpcPermDeniedError("denied")

    grpc_exp = date(2026, 6, 17)
    _, grpc_fails = download_thetadata_chains._execute_symbol_jobs(
        sym="SPY",
        pending_jobs=[(grpc_exp, date(2026, 6, 15), grpc_exp, tmp_path / "grpc_denied.parquet")],
        total_jobs=1,
        cached_count=0,
        client=_GrpcClient(),
        interval="5m",
        strike_range=40,
        include_ohlc=False,
        api_key="DUMMY",
        strict_cache_meta=False,
        adaptive=False,
        start_workers=1,
        min_workers=1,
        max_workers=1,
        processes=1,
        max_requeue=3,
    )
    assert grpc_exp in grpc_fails
    assert grpc_fails[grpc_exp][2] == 1
    assert "[PERMISSION_DENIED]" in grpc_fails[grpc_exp][3]

    # L-7c: generic transient RuntimeError remains retryable
    assert not download_thetadata_chains._is_non_retryable_message(
        download_thetadata_chains._format_exception_error(RuntimeError("transient 500"))
    )


def test_thetadata_multiprocess_reuses_single_session_without_revocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Spawned worker processes reuse parent's session_uuid without revoking SPY/QQQ auth."""
    import importlib
    import os
    import pickle
    import sys
    import threading
    import types

    fake_site = tmp_path / "fake_site"
    pkg_dir = fake_site / "thetadata"
    proto_dir = pkg_dir / "_proto"
    proto_dir.mkdir(parents=True)
    state_dir = tmp_path / "auth_state"
    (state_dir / "inits").mkdir(parents=True)
    (state_dir / "jobs").mkdir(parents=True)

    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "errors.py").write_text(
        "class AuthenticationError(Exception):\n    pass\n\n"
        "class NoDataFoundError(Exception):\n    pass\n",
        encoding="utf-8",
    )
    (proto_dir / "__init__.py").write_text("", encoding="utf-8")
    (proto_dir / "endpoints_pb2.py").write_text(
        "class AuthToken:\n"
        "    def __init__(self, session_uuid: str = '') -> None:\n"
        "        self.session_uuid = session_uuid\n",
        encoding="utf-8",
    )
    (pkg_dir / "client.py").write_text(
        "from __future__ import annotations\n"
        "import json, os, time\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "from ._proto.endpoints_pb2 import AuthToken\n\n"
        "class _RevokedSessionRpcError(Exception):\n"
        "    def code(self) -> str:\n"
        "        return 'StatusCode.UNAUTHENTICATED'\n\n"
        "class ThetaClient:\n"
        "    def __init__(\n"
        "        self,\n"
        "        api_key: str | None = None,\n"
        "        existing_authorized_client: object | None = None,\n"
        "        dataframe_type: str = 'polars',\n"
        "        **kwargs: object,\n"
        "    ) -> None:\n"
        "        del kwargs\n"
        "        self.dataframe_type = dataframe_type\n"
        "        st = Path(os.environ['THETA_TEST_STATE_DIR'])\n"
        "        if existing_authorized_client is not None:\n"
        "            self.auth_token = existing_authorized_client.auth_token\n"
        "            self.mdds_type = existing_authorized_client.mdds_type\n"
        "            self.mdds_host = getattr(existing_authorized_client, 'mdds_host', 'x')\n"
        "            self.mdds_port = getattr(existing_authorized_client, 'mdds_port', '443')\n"
        "            self.email = getattr(existing_authorized_client, 'email', '')\n"
        "            self.api_key = getattr(existing_authorized_client, 'api_key', None)\n"
        "            self.stock_subscription = existing_authorized_client.stock_subscription\n"
        "            self.options_subscription = existing_authorized_client.options_subscription\n"
        "            self.index_subscription = existing_authorized_client.index_subscription\n"
        "            self.creds_file = getattr(existing_authorized_client, 'creds_file', None)\n"
        "            (st / 'inits' / f'{os.getpid()}.json').write_text(\n"
        "                json.dumps({\n"
        "                    'pid': os.getpid(),\n"
        "                    'session_uuid': self.auth_token.session_uuid,\n"
        "                    'mdds_type': self.mdds_type,\n"
        "                    'mdds_host': self.mdds_host,\n"
        "                    'mdds_port': self.mdds_port,\n"
        "                    'email': self.email,\n"
        "                }),\n"
        "                encoding='utf-8',\n"
        "            )\n"
        "        else:\n"
        "            cnt_file = st / 'auth_count.txt'\n"
        "            prev = int(cnt_file.read_text(encoding='utf-8')) if cnt_file.exists() else 0\n"
        "            cnt = prev + 1\n"
        "            cnt_file.write_text(str(cnt), encoding='utf-8')\n"
        "            sess = f'SESS_TOKEN_{cnt}_+/=%'\n"
        "            (st / 'active_session.txt').write_text(sess, encoding='utf-8')\n"
        "            self.auth_token = AuthToken(session_uuid=sess)\n"
        "            self.mdds_type = 'STAGE'\n"
        "            self.mdds_host = '127.0.0.1'\n"
        "            self.mdds_port = '1443'\n"
        "            self.email = 'quant@test.local'\n"
        "            self.api_key = api_key\n"
        "            self.stock_subscription = 'PRO'\n"
        "            self.options_subscription = 'PRO'\n"
        "            self.index_subscription = 'PRO'\n"
        "            self.creds_file = None\n\n"
        "    def _assert_active_session(self) -> None:\n"
        "        st = Path(os.environ['THETA_TEST_STATE_DIR'])\n"
        "        active = (st / 'active_session.txt').read_text(encoding='utf-8').strip()\n"
        "        if self.auth_token.session_uuid != active:\n"
        "            raise _RevokedSessionRpcError(\n"
        "                f'revoked session {self.auth_token.session_uuid}'\n"
        "            )\n\n"
        "    def option_list_expirations(self, symbol: str) -> pd.DataFrame:\n"
        "        del symbol\n"
        "        self._assert_active_session()\n"
        "        return pd.DataFrame({\n"
        "            'expiration': ['2026-06-16', '2026-06-17', '2026-06-18', '2026-06-19'],\n"
        "        })\n\n"
        "    def option_history_greeks_first_order(self, **kwargs: object) -> pd.DataFrame:\n"
        "        self._assert_active_session()\n"
        "        time.sleep(0.03)\n"
        "        st = Path(os.environ['THETA_TEST_STATE_DIR'])\n"
        "        sym = str(kwargs['symbol'])\n"
        "        exp_s = str(kwargs['expiration'])\n"
        "        job_file = st / 'jobs' / f'{sym}_{exp_s}_{os.getpid()}.txt'\n"
        "        job_file.write_text('ok', encoding='utf-8')\n"
        "        return pd.DataFrame([{\n"
        "            'timestamp': '2026-06-15 10:00:00',\n"
        "            'expiration': exp_s,\n"
        "            'strike': 550.0,\n"
        "            'right': 'CALL',\n"
        "            'bid': 2.40,\n"
        "            'ask': 2.60,\n"
        "            'underlying_price': 550.25,\n"
        "            'implied_vol': 0.18,\n"
        "            'delta': 0.51,\n"
        "            'theta': -0.42,\n"
        "            'vega': 14.5,\n"
        "        }])\n\n"
        "    def option_history_open_interest(self, **kwargs: object) -> pd.DataFrame:\n"
        "        del kwargs\n"
        "        self._assert_active_session()\n"
        "        return pd.DataFrame([{\n"
        "            'timestamp': '2026-06-15 00:00:00',\n"
        "            'strike': 550.0,\n"
        "            'right': 'CALL',\n"
        "            'open_interest': 1200,\n"
        "        }])\n",
        encoding="utf-8",
    )

    repo_root = str(Path(download_thetadata_chains.__file__).resolve().parent)
    existing_pp = os.environ.get("PYTHONPATH", "")
    pp_parts = [str(fake_site), repo_root] + ([existing_pp] if existing_pp else [])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(pp_parts))
    monkeypatch.setenv("THETA_TEST_STATE_DIR", str(state_dir))
    monkeypatch.syspath_prepend(str(fake_site))
    for mod_name in (
        "thetadata",
        "thetadata.client",
        "thetadata.errors",
        "thetadata._proto",
        "thetadata._proto.endpoints_pb2",
    ):
        if mod_name in sys.modules:
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    importlib.invalidate_caches()

    out_dir = tmp_path / "out_chains"
    rc = download_thetadata_chains.main(
        [
            "--symbols",
            "SPY",
            "QQQ",
            "--start-date",
            "2026-06-15",
            "--end-date",
            "2026-06-20",
            "--max-dte",
            "5",
            "--strike-range",
            "40",
            "--skip-ohlc",
            "--adaptive",
            "--processes",
            "3",
            "--start-workers",
            "3",
            "--min-workers",
            "1",
            "--max-workers",
            "3",
            "--api-key",
            "API_KEY_SECRET_123",
            "--out-dir",
            str(out_dir),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert int((state_dir / "auth_count.txt").read_text(encoding="utf-8")) == 1
    active_sess = (state_dir / "active_session.txt").read_text(encoding="utf-8").strip()
    assert active_sess not in (captured.out + captured.err)
    assert "API_KEY_SECRET_123" not in (captured.out + captured.err)

    for sym in ("SPY", "QQQ"):
        assert not (out_dir / f"{sym}_failed_expirations.json").exists()
        merged_df = pd.read_parquet(out_dir / f"{sym}_chains.parquet")
        assert sorted(merged_df["expiration"].unique().tolist()) == [
            "2026-06-16",
            "2026-06-17",
            "2026-06-18",
            "2026-06-19",
        ]

    init_records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((state_dir / "inits").glob("*.json"))
    ]
    assert len(init_records) >= 2
    for rec in init_records:
        assert rec["pid"] != os.getpid()
        assert rec["session_uuid"] == active_sess
        assert rec["mdds_type"] == "STAGE"
        assert rec["mdds_host"] == "127.0.0.1"
        assert rec["mdds_port"] == "1443"
        assert rec["email"] == "quant@test.local"

    # Unpicklable optional subscription metadata degrades safely and session_uuid redacts on errors
    unpicklable_client = types.SimpleNamespace(
        auth_token=types.SimpleNamespace(session_uuid="SESS_BAD_+/=%77"),
        mdds_type="PROD",
        mdds_host="mdds-01.thetadata.us",
        mdds_port="443",
        email="u@x.com",
        api_key="KEY_BAD_99",
        stock_subscription=threading.Lock(),
        options_subscription="PRO",
        index_subscription="PRO",
        creds_file=None,
    )
    extracted = download_thetadata_chains._extract_authorized_session_state(
        unpicklable_client, "KEY_BAD_99"
    )
    assert extracted is not None
    roundtripped = pickle.loads(pickle.dumps(extracted))
    assert roundtripped.session_uuid == "SESS_BAD_+/=%77"

    class _ExplodingReauthClient:
        def __init__(self, **kwargs: Any) -> None:
            existing = kwargs.get("existing_authorized_client")
            tok = getattr(getattr(existing, "auth_token", None), "session_uuid", "")
            raise RuntimeError(f"channel fail token={tok} key=KEY_BAD_99")

    fake_mod = types.ModuleType("thetadata.client")
    monkeypatch.setattr(fake_mod, "ThetaClient", _ExplodingReauthClient, raising=False)
    monkeypatch.setitem(sys.modules, "thetadata.client", fake_mod)
    with pytest.raises(RuntimeError) as exc_info:
        download_thetadata_chains._init_worker_process("KEY_BAD_99", roundtripped)
    err_str = str(exc_info.value)
    assert "SESS_BAD_+/=%77" not in err_str
    assert "KEY_BAD_99" not in err_str
    assert "<REDACTED>" in err_str


def test_thetadata_ohlcv_chunking_merge_indices_tick_redaction_and_fast_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline tests for download_thetadata_ohlcv.py contracts."""
    import types
    import urllib.parse

    # 1. Inclusive <= 28-day chunking across a multi-month span
    chunks = download_thetadata_ohlcv.iter_date_chunks(date(2026, 6, 1), date(2026, 8, 15))
    assert chunks == [
        (date(2026, 6, 1), date(2026, 6, 28)),
        (date(2026, 6, 29), date(2026, 7, 26)),
        (date(2026, 7, 27), date(2026, 8, 15)),
    ]
    for c_s, c_e in chunks:
        assert (c_e - c_s).days + 1 <= 28

    # 2. Fake ThetaClient covering default 04:00..20:00 vs --rth-only, venue=None vs explicit,
    #    VIX -> $VIX (volume=0.0), index_history_price causal left-labeled fallback, and TICK probe.
    class NoDataFoundError(Exception):
        pass

    class _FakeOhlcvClient:
        def __init__(self, *, tick_symbol: str = "TICKQ") -> None:
            self.stock_calls: list[dict[str, Any]] = []
            self.index_ohlc_calls: list[dict[str, Any]] = []
            self.index_price_calls: list[dict[str, Any]] = []
            self.tick_symbol = tick_symbol
            self.auth_token = types.SimpleNamespace(session_uuid="SESS_OHLCV_+/=%42")

        def stock_history_ohlc(self, **kwargs: Any) -> pd.DataFrame:
            self.stock_calls.append(dict(kwargs))
            c_s: date = kwargs["start_date"]
            tf = str(kwargs["interval"])
            if c_s == date(2026, 6, 1):
                rows = [
                    {
                        "timestamp": "2026-06-01 08:00:00",
                        "open": 548.0,
                        "high": 548.5,
                        "low": 547.8,
                        "close": 548.2,
                        "volume": 1200.0,
                    },
                    {
                        "timestamp": "2026-06-01 09:30:00",
                        "open": 550.0,
                        "high": 550.5,
                        "low": 549.5,
                        "close": 550.2,
                        "volume": 50_000.0,
                    },
                    {
                        "timestamp": "2026-06-01 18:15:00",
                        "open": 552.0,
                        "high": 552.4,
                        "low": 551.9,
                        "close": 552.1,
                        "volume": 900.0,
                    },
                ]
                return pd.DataFrame(rows)
            if tf == "5m" and c_s == date(2026, 7, 27):
                return pd.DataFrame(
                    [
                        {
                            "timestamp": "2026-07-27 09:35:00",
                            "open": 560.0,
                            "high": 560.5,
                            "low": 559.5,
                            "close": 560.1,
                            "volume": 30_000.0,
                        }
                    ]
                )
            return pd.DataFrame()

        def index_history_ohlc(self, **kwargs: Any) -> pd.DataFrame:
            self.index_ohlc_calls.append(dict(kwargs))
            sym = str(kwargs["symbol"])
            c_s: date = kwargs["start_date"]
            if sym == "VIX" and c_s == date(2026, 6, 1):
                # Omit volume column to verify volume=0.0 fill
                return pd.DataFrame(
                    [
                        {
                            "timestamp": "2026-06-01 09:30:00",
                            "open": 18.0,
                            "high": 18.5,
                            "low": 17.8,
                            "close": 18.2,
                        }
                    ]
                )
            if sym == "VIX" and c_s == date(2026, 6, 29):
                raise NoDataFoundError("fallback to price")
            if sym == self.tick_symbol and c_s == date(2026, 6, 1):
                return pd.DataFrame(
                    [
                        {
                            "timestamp": "2026-06-01 09:30:00",
                            "open": -350.0,
                            "high": 120.0,
                            "low": -420.0,
                            "close": 0.0,
                        },
                        {
                            "timestamp": "2026-06-01 09:35:00",
                            "open": -100.0,
                            "high": -50.0,
                            "low": -520.0,
                            "close": -280.0,
                        },
                    ]
                )
            raise NoDataFoundError("no index ohlc")

        def index_history_price(self, **kwargs: Any) -> pd.DataFrame:
            self.index_price_calls.append(dict(kwargs))
            if kwargs["symbol"] == "VIX" and kwargs["start_date"] == date(2026, 6, 29):
                return pd.DataFrame(
                    [
                        {"timestamp": "2026-06-29 09:30:00", "price": 20.0},
                        {"timestamp": "2026-06-29 09:32:00", "price": 21.5},
                        {"timestamp": "2026-06-29 09:34:59", "price": 19.5},
                        {"timestamp": "2026-06-29 09:35:00", "price": 24.0},
                        {"timestamp": "2026-06-29 16:00:00", "price": 99.0},
                    ]
                )
            raise NoDataFoundError("no index price")

        def index_list_symbols(self) -> pd.DataFrame:
            return pd.DataFrame({"symbol": ["SPX", "VIX", self.tick_symbol]})

    out_5m = tmp_path / "ohlcv_5m"
    out_1m = tmp_path / "ohlcv_1m"
    # Pre-seed a Schwab SPY 5m bar at 2026-06-01 09:30:00 ET (13:30:00 UTC)
    schwab_ts = pd.Timestamp("2026-06-01 09:30:00", tz=ET_TZ)
    seed_df = pd.DataFrame(
        {
            "open": [999.0],
            "high": [999.5],
            "low": [998.5],
            "close": [999.2],
            "volume": [777_777.0],
        },
        index=pd.DatetimeIndex([schwab_ts]),
    )
    RthBarStore(out_5m, timeframe="5m", rth_only=False).save_symbol("SPY", seed_df)

    fake_c = _FakeOhlcvClient(tick_symbol="TICKQ")
    rc = download_thetadata_ohlcv.main(
        [
            "--symbols",
            "SPY",
            "--indices",
            "VIX",
            "--probe-tick",
            "--intervals",
            "5m",
            "1m",
            "--start-date",
            "2026-06-01",
            "--end-date",
            "2026-08-15",
            "--out-5m-dir",
            str(out_5m),
            "--out-1m-dir",
            str(out_1m),
        ],
        client=fake_c,
    )
    assert rc == 0
    # 3 chunks * 2 intervals = 6 equity calls with default extended hours & venue=None
    assert len(fake_c.stock_calls) == 6
    assert all(c["start_time"] == "04:00:00" for c in fake_c.stock_calls)
    assert all(c["end_time"] == "20:00:00" for c in fake_c.stock_calls)
    assert all(c["venue"] is None for c in fake_c.stock_calls)

    # Schwab-priority merge keeps pre-existing Schwab bar on overlap and adds new bars
    spy_5m_loaded = RthBarStore(out_5m, timeframe="5m", rth_only=False).load_symbol("SPY", tz=ET_TZ)
    assert float(spy_5m_loaded.loc[schwab_ts, "close"]) == pytest.approx(999.2)
    assert float(spy_5m_loaded.loc[schwab_ts, "volume"]) == pytest.approx(777_777.0)
    assert pd.Timestamp("2026-06-01 08:00:00", tz=ET_TZ) in spy_5m_loaded.index
    assert pd.Timestamp("2026-06-01 18:15:00", tz=ET_TZ) in spy_5m_loaded.index
    assert pd.Timestamp("2026-07-27 09:35:00", tz=ET_TZ) in spy_5m_loaded.index

    # 1m routed to out_1m
    spy_1m_loaded = RthBarStore(out_1m, timeframe="1m", rth_only=False).load_symbol("SPY", tz=ET_TZ)
    assert len(spy_1m_loaded) == 3

    # VIX -> $VIX with volume=0.0 and causal left-labeled index_history_price fallback
    vix_5m_loaded = RthBarStore(out_5m, timeframe="5m", rth_only=False).load_symbol(
        "$VIX", tz=ET_TZ
    )
    vix_t0 = pd.Timestamp("2026-06-01 09:30:00", tz=ET_TZ)
    assert float(vix_5m_loaded.loc[vix_t0, "volume"]) == pytest.approx(0.0)
    fb_t0 = pd.Timestamp("2026-06-29 09:30:00", tz=ET_TZ)
    fb_t1 = pd.Timestamp("2026-06-29 09:35:00", tz=ET_TZ)
    assert float(vix_5m_loaded.loc[fb_t0, "open"]) == pytest.approx(20.0)
    assert float(vix_5m_loaded.loc[fb_t0, "high"]) == pytest.approx(21.5)
    assert float(vix_5m_loaded.loc[fb_t0, "low"]) == pytest.approx(19.5)
    assert float(vix_5m_loaded.loc[fb_t0, "close"]) == pytest.approx(19.5)
    assert float(vix_5m_loaded.loc[fb_t1, "open"]) == pytest.approx(24.0)
    assert pd.Timestamp("2026-06-29 16:00:00", tz=ET_TZ) not in vix_5m_loaded.index

    # --probe-tick discovered TICKQ -> $TICK preserving negative and zero values
    tick_5m_loaded = RthBarStore(out_5m, timeframe="5m", rth_only=True).load_symbol(
        "$TICK", tz=ET_TZ
    )
    assert len(tick_5m_loaded) == 2
    assert float(tick_5m_loaded.loc[vix_t0, "open"]) == pytest.approx(-350.0)
    assert float(tick_5m_loaded.loc[vix_t0, "close"]) == pytest.approx(0.0)
    assert float(
        tick_5m_loaded.loc[pd.Timestamp("2026-06-01 09:35:00", tz=ET_TZ), "low"]
    ) == pytest.approx(-520.0)

    # 3. --rth-only, explicit --venue, and --overwrite replace Schwab row and filter hours
    rth_c = _FakeOhlcvClient(tick_symbol="TICK")
    rc_ow = download_thetadata_ohlcv.main(
        [
            "--symbols",
            "SPY",
            "--indices",
            "--intervals",
            "5m",
            "--start-date",
            "2026-06-01",
            "--end-date",
            "2026-06-05",
            "--rth-only",
            "--venue",
            "utp_cta",
            "--overwrite",
            "--out-5m-dir",
            str(out_5m),
        ],
        client=rth_c,
    )
    assert rc_ow == 0
    assert rth_c.stock_calls[0]["start_time"] == "09:30:00"
    assert rth_c.stock_calls[0]["end_time"] == "16:00:00"
    assert rth_c.stock_calls[0]["venue"] == "utp_cta"
    spy_ow = RthBarStore(out_5m, timeframe="5m", rth_only=True).load_symbol("SPY", tz=ET_TZ)
    assert float(spy_ow.loc[schwab_ts, "close"]) == pytest.approx(550.2)
    assert pd.Timestamp("2026-06-01 08:00:00", tz=ET_TZ) not in spy_ow.index

    # 4. Dual-secret redaction (raw, lower/upper %XX quote, quote_plus) + fast-fail attempts == 1
    api_secret = "OHLCV_KEY_ +/=%99"
    sess_secret = "OHLCV_SESS_ +/=%88"
    sleeps: list[float] = []
    monkeypatch.setattr(download_thetadata_ohlcv.pytime, "sleep", sleeps.append)

    class AuthenticationError(Exception):
        pass

    class _GrpcPermError(Exception):
        def code(self) -> str:
            return "StatusCode.PERMISSION_DENIED"

    class InvalidArgumentError(Exception):
        pass

    for exc_cls in (AuthenticationError, _GrpcPermError, InvalidArgumentError, NoDataFoundError):
        attempts = 0

        def _fail_once(cls: type[Exception] = exc_cls) -> None:
            nonlocal attempts
            attempts += 1
            raise cls("boom")

        with pytest.raises(exc_cls):
            download_thetadata_ohlcv._with_retry(_fail_once, retries=4, base_delay=1.0)
        assert attempts == 1
    assert sleeps == []

    class _LeakingAuthClient:
        def __init__(self) -> None:
            self.calls = 0
            self.auth_token = types.SimpleNamespace(session_uuid=sess_secret)

        def stock_history_ohlc(self, **kwargs: Any) -> pd.DataFrame:
            import re

            del kwargs
            self.calls += 1
            q_api = re.sub(
                r"%[0-9A-Fa-f]{2}",
                lambda m: m.group(0).lower(),
                urllib.parse.quote(api_secret, safe=""),
            )
            qp_sess = re.sub(
                r"%[0-9A-Fa-f]{2}",
                lambda m: m.group(0).upper(),
                urllib.parse.quote_plus(sess_secret, safe=""),
            )
            raise AuthenticationError(
                f"raw={api_secret} enc={q_api} raw_s={sess_secret} qp_s={qp_sess}"
            )

    leaker = _LeakingAuthClient()
    capsys.readouterr()
    rc_fail = download_thetadata_ohlcv.main(
        [
            "--symbols",
            "SPY",
            "--indices",
            "--intervals",
            "5m",
            "--start-date",
            "2026-06-01",
            "--end-date",
            "2026-06-05",
            "--api-key",
            api_secret,
            "--out-5m-dir",
            str(tmp_path / "fail_5m"),
        ],
        client=leaker,
    )
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert rc_fail == 1
    assert leaker.calls == 1
    assert sleeps == []
    assert api_secret not in combined
    assert sess_secret not in combined
    assert urllib.parse.quote(api_secret, safe="") not in combined
    assert urllib.parse.quote_plus(sess_secret, safe="") not in combined
    assert "enc=<REDACTED>" in combined
    assert "qp_s=<REDACTED>" in combined
    assert "<REDACTED>" in combined


def test_sync_index_symbol_permission_denied_falls_back_to_1m_price(
    tmp_path: Path,
) -> None:
    """Index=VALUE PERMISSION_DENIED on OHLC falls back once to 1m price aggregation."""

    class _GrpcPermDeniedError(Exception):
        def code(self) -> str:
            return "StatusCode.PERMISSION_DENIED"

    class _ValueTierClient:
        def __init__(self, *, deny_price: bool = False) -> None:
            self.ohlc_calls = 0
            self.price_calls: list[dict[str, Any]] = []
            self.deny_price = deny_price

        def index_history_ohlc(self, **kwargs: Any) -> pd.DataFrame:
            del kwargs
            self.ohlc_calls += 1
            raise _GrpcPermDeniedError("requires STANDARD subscription")

        def index_history_price(self, **kwargs: Any) -> pd.DataFrame:
            self.price_calls.append(dict(kwargs))
            if self.deny_price:
                raise _GrpcPermDeniedError("requires VALUE subscription")
            c_s: date = kwargs["start_date"]
            if c_s == date(2025, 6, 2):
                return pd.DataFrame(
                    [
                        {"timestamp": "2025-06-02 09:30:00", "price": 19.5},
                        {"timestamp": "2025-06-02 09:31:00", "price": 19.8},
                        {"timestamp": "2025-06-02 09:32:00", "price": 19.2},
                        {"timestamp": "2025-06-02 09:34:00", "price": 19.4},
                        {"timestamp": "2025-06-02 16:00:00", "price": 25.0},
                    ]
                )
            return pd.DataFrame(
                [
                    {"timestamp": "2025-07-01 09:35:00", "price": 18.0},
                    {"timestamp": "2025-07-01 09:37:00", "price": 18.3},
                ]
            )

    out_dir = tmp_path / "ohlcv_5m"
    client = _ValueTierClient()
    saved_path, row_cnt = download_thetadata_ohlcv.sync_index_symbol(
        client,
        "VIX",
        interval="5m",
        start_date=date(2025, 6, 2),
        end_date=date(2025, 7, 5),
        out_dir=out_dir,
        rth_only=True,
    )
    assert saved_path is not None
    assert row_cnt == 2
    assert client.ohlc_calls == 1
    assert len(client.price_calls) == 2
    assert all(call["interval"] == "1m" for call in client.price_calls)

    vix_5m = RthBarStore(out_dir, timeframe="5m", rth_only=True).load_symbol("$VIX", tz=ET_TZ)
    t0 = pd.Timestamp("2025-06-02 09:30:00", tz=ET_TZ)
    assert float(vix_5m.loc[t0, "open"]) == pytest.approx(19.5)
    assert float(vix_5m.loc[t0, "high"]) == pytest.approx(19.8)
    assert float(vix_5m.loc[t0, "low"]) == pytest.approx(19.2)
    assert float(vix_5m.loc[t0, "close"]) == pytest.approx(19.4)
    assert float(vix_5m.loc[t0, "volume"]) == pytest.approx(0.0)
    assert pd.Timestamp("2025-06-02 16:00:00", tz=ET_TZ) not in vix_5m.index

    free_client = _ValueTierClient(deny_price=True)
    with pytest.raises(_GrpcPermDeniedError):
        download_thetadata_ohlcv.sync_index_symbol(
            free_client,
            "VIX",
            interval="5m",
            start_date=date(2025, 6, 2),
            end_date=date(2025, 6, 5),
            out_dir=tmp_path / "ohlcv_5m_free",
            rth_only=True,
        )


def test_parquet_low_ram_cold_build_parity_canonical_custom_and_unsorted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-row-group Parquet cold build matches CSV bit-identically and rebinds to memmap."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from rth_backtest.options import chain_store as cs_mod

    # Helper to compare CSV adapter vs Parquet adapter snapshots & .chain_mmap_cache arrays
    def _assert_parquet_csv_parity(
        df: pd.DataFrame,
        *,
        case_name: str,
        expect_custom: bool,
        batch_size: int | None = None,
        check_timestamps: list[pd.Timestamp],
    ) -> None:
        csv_dir = tmp_path / f"{case_name}_csv"
        pq_dir = tmp_path / f"{case_name}_pq"
        csv_dir.mkdir(parents=True, exist_ok=True)
        pq_dir.mkdir(parents=True, exist_ok=True)

        df.to_csv(csv_dir / "SPY_chains.csv", index=False)
        table = pa.Table.from_pandas(df, preserve_index=False)
        # Ensure no custom b"rth_thetadata_meta" key exists
        pq.write_table(table, pq_dir / "SPY_chains.parquet", row_group_size=2)

        csv_adapter = HistoricalChainFileAdapter(csv_dir, min_valid_quote_ratio=0.5)
        pq_adapter = HistoricalChainFileAdapter(
            pq_dir, min_valid_quote_ratio=0.5, enable_mmap_cache=True
        )
        with monkeypatch.context() as mp:
            if batch_size is not None:
                mp.setattr(cs_mod, "_PARQUET_OPTION_SYMBOL_BATCH_SIZE", batch_size)
            pq_store = pq_adapter._get_store("SPY")

        # Post-cold-build Parquet store must be rebound to mmap_mode="r"
        assert isinstance(pq_store.strike, np.memmap)
        meta_path = pq_dir / ".chain_mmap_cache" / "SPY" / "meta.json"
        assert meta_path.is_file()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert bool(meta["has_custom_symbols"]) is expect_custom
        if not expect_custom:
            assert pq_store.option_symbol_codes is None
            assert pq_store.option_symbol_table is None
        else:
            assert pq_store.option_symbol_codes is not None
            assert pq_store.option_symbol_table is not None

        csv_store = csv_adapter._get_store("SPY")
        assert np.array_equal(pq_store.ts_ns, csv_store.ts_ns)
        assert np.array_equal(pq_store.indptr, csv_store.indptr)
        assert np.array_equal(pq_store.snap_spot, csv_store.snap_spot)
        assert np.array_equal(pq_store.exp_ord, csv_store.exp_ord)
        assert np.array_equal(pq_store.is_call, csv_store.is_call)
        assert np.array_equal(pq_store.strike, csv_store.strike)
        assert np.array_equal(pq_store.bid, csv_store.bid)
        assert np.array_equal(pq_store.ask, csv_store.ask)
        assert np.array_equal(pq_store.mid, csv_store.mid)
        assert np.array_equal(pq_store.iv, csv_store.iv)
        assert np.array_equal(pq_store.delta, csv_store.delta)
        assert np.array_equal(pq_store.gamma, csv_store.gamma)
        assert np.array_equal(pq_store.theta, csv_store.theta)
        assert np.array_equal(pq_store.vega, csv_store.vega)
        assert np.array_equal(pq_store.open_interest, csv_store.open_interest)
        assert np.array_equal(pq_store.volume, csv_store.volume)
        if expect_custom:
            assert pq_store.option_symbol_table == csv_store.option_symbol_table
            assert pq_store.option_symbol_codes is not None
            assert csv_store.option_symbol_codes is not None
            assert np.array_equal(pq_store.option_symbol_codes, csv_store.option_symbol_codes)

        for ts in check_timestamps:
            s_csv = csv_adapter.get_chain("SPY", ts, 550.0)
            s_pq = pq_adapter.get_chain("SPY", ts, 550.0)
            assert s_pq == s_csv

    def _row(
        ts_str: str,
        exp_str: str,
        right: str,
        strike: float,
        bid: float,
        ask: float,
        opt_sym: str | None,
    ) -> dict[str, Any]:
        return {
            "as_of_et": ts_str,
            "underlying": "SPY",
            "spot_price": 550.0,
            "option_symbol": opt_sym,
            "expiration": exp_str,
            "right": right,
            "strike": strike,
            "bid": bid,
            "ask": ask,
            "mid": 0.5 * (bid + ask),
            "iv": 0.20,
            "delta": 0.50 if right == "C" else -0.50,
            "gamma": 0.05,
            "theta": -0.10,
            "vega": 0.12,
            "open_interest": 1000,
            "volume": 250,
        }

    ts1 = to_et_timestamp("2026-06-15T09:35:00-04:00")
    ts3 = to_et_timestamp("2026-06-15T09:45:00-04:00")
    ts4 = to_et_timestamp("2026-06-15T09:50:00-04:00")

    # (a) Monotonic canonical OCC with mid-file dropped invalid-quote snapshot (keep_group=False)
    df_canon = pd.DataFrame(
        [
            _row(
                "2026-06-15T09:35:00-04:00",
                "2026-06-19",
                "C",
                550.0,
                2.0,
                2.2,
                "SPY   260619C00550000",
            ),
            _row(
                "2026-06-15T09:35:00-04:00",
                "2026-06-19",
                "P",
                550.0,
                1.8,
                2.0,
                "SPY   260619P00550000",
            ),
            # Dropped snapshot: bid=-1, ask=0 -> valid_ratio = 0.0 < 0.5
            _row(
                "2026-06-15T09:40:00-04:00",
                "2026-06-19",
                "C",
                550.0,
                -1.0,
                0.0,
                "SPY   260619C00550000",
            ),
            _row(
                "2026-06-15T09:40:00-04:00",
                "2026-06-19",
                "P",
                550.0,
                -1.0,
                0.0,
                "SPY   260619P00550000",
            ),
            _row("2026-06-15T09:45:00-04:00", "2026-06-19", "C", 555.0, 1.0, 1.2, ""),
            _row("2026-06-15T09:45:00-04:00", "2026-06-19", "P", 555.0, 3.0, 3.2, None),
        ]
    )
    _assert_parquet_csv_parity(
        df_canon,
        case_name="canon",
        expect_custom=False,
        batch_size=2,
        check_timestamps=[ts1, ts3],
    )

    # (b) Multi-batch Parquet where non-canonical custom option_symbol appears in batch >= 2
    df_custom = pd.DataFrame(
        [
            _row(
                "2026-06-15T09:35:00-04:00",
                "2026-06-19",
                "C",
                550.0,
                2.0,
                2.2,
                "SPY   260619C00550000",
            ),
            _row(
                "2026-06-15T09:35:00-04:00",
                "2026-06-19",
                "P",
                550.0,
                1.8,
                2.0,
                "SPY   260619P00550000",
            ),
            _row(
                "2026-06-15T09:40:00-04:00",
                "2026-06-19",
                "C",
                550.0,
                -1.0,
                0.0,
                "DROPPED_INVALID",
            ),
            _row(
                "2026-06-15T09:40:00-04:00",
                "2026-06-19",
                "P",
                550.0,
                -1.0,
                0.0,
                "DROPPED_INVALID_2",
            ),
            # Batch 2 (rows 4..5) carries non-canonical custom symbol
            _row(
                "2026-06-15T09:45:00-04:00",
                "2026-06-19",
                "C",
                555.0,
                1.0,
                1.2,
                "SPY_CUSTOM_260619C555",
            ),
            _row("2026-06-15T09:45:00-04:00", "2026-06-19", "P", 555.0, 3.0, 3.2, ""),
            _row("2026-06-15T09:50:00-04:00", "2026-06-19", "C", 560.0, 0.5, 0.7, None),
        ]
    )
    _assert_parquet_csv_parity(
        df_custom,
        case_name="custom_batch2",
        expect_custom=True,
        batch_size=2,
        check_timestamps=[ts1, ts3, ts4],
    )
    cust_adapter = HistoricalChainFileAdapter(tmp_path / "custom_batch2_pq")
    snap_cust = cust_adapter.get_chain("SPY", ts3, 550.0)
    assert snap_cust.contracts[0].option_symbol == "SPY_CUSTOM_260619C555"
    assert snap_cust.contracts[1].option_symbol == "SPY   260619P00555000"

    # (c) Unsorted Parquet timestamps with an invalid timestamp row and dropped snapshot
    df_unsorted = df_custom.iloc[[6, 4, 2, 0, 5, 3, 1]].copy()
    bad_ts_row = pd.DataFrame(
        [_row("NOT_A_TIMESTAMP", "2026-06-19", "C", 550.0, 1.0, 1.1, "BAD_TS_SYM")]
    )
    df_unsorted = pd.concat([df_unsorted, bad_ts_row], ignore_index=True)
    _assert_parquet_csv_parity(
        df_unsorted,
        case_name="unsorted",
        expect_custom=True,
        batch_size=2,
        check_timestamps=[ts1, ts3, ts4],
    )


def test_wave10_m1_parquet_streaming_cold_build_and_cache_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 10 M1: streaming Parquet cold build, DTE/spot edge cases, OSError & cache release."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from rth_backtest.options import chain_store as cs_mod

    orig_read_parquet = pd.read_parquet
    orig_np_save = np.save

    def _forbid_read_parquet(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("pd.read_parquet must not be called on monotonic Parquet")

    def _row(
        ts_str: str,
        exp_str: str,
        right: str,
        strike: float,
        bid: float,
        ask: float,
        opt_sym: str | None,
        spot_price: float = 550.0,
        dte_calendar: int | None = None,
        dte_trading: float | None = None,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "as_of_et": ts_str,
            "underlying": "SPY",
            "spot_price": spot_price,
            "option_symbol": opt_sym,
            "expiration": exp_str,
            "right": right,
            "strike": strike,
            "bid": bid,
            "ask": ask,
            "mid": 0.5 * (bid + ask),
            "iv": 0.20,
            "delta": 0.50 if right == "C" else -0.50,
            "gamma": 0.05,
            "theta": -0.10,
            "vega": 0.12,
            "open_interest": 1000,
            "volume": 250,
        }
        if dte_calendar is not None:
            rec["dte_calendar"] = dte_calendar
        if dte_trading is not None:
            rec["dte_trading"] = dte_trading
        return rec

    def _assert_stores_equal(
        pq_store: Any,
        csv_store: Any,
        *,
        expect_custom_sym: bool,
        expect_custom_cal: bool,
        expect_custom_trad: bool,
    ) -> None:
        assert np.array_equal(pq_store.ts_ns, csv_store.ts_ns)
        assert np.array_equal(pq_store.indptr, csv_store.indptr)
        assert np.array_equal(pq_store.snap_spot, csv_store.snap_spot)
        assert np.array_equal(pq_store.exp_ord, csv_store.exp_ord)
        assert np.array_equal(pq_store.is_call, csv_store.is_call)
        assert np.array_equal(pq_store.strike, csv_store.strike)
        assert np.array_equal(pq_store.bid, csv_store.bid)
        assert np.array_equal(pq_store.ask, csv_store.ask)
        assert np.array_equal(pq_store.mid, csv_store.mid)
        assert np.array_equal(pq_store.iv, csv_store.iv)
        assert np.array_equal(pq_store.delta, csv_store.delta)
        assert np.array_equal(pq_store.gamma, csv_store.gamma)
        assert np.array_equal(pq_store.theta, csv_store.theta)
        assert np.array_equal(pq_store.vega, csv_store.vega)
        assert np.array_equal(pq_store.open_interest, csv_store.open_interest)
        assert np.array_equal(pq_store.volume, csv_store.volume)
        if expect_custom_sym:
            assert pq_store.option_symbol_table == csv_store.option_symbol_table
            assert pq_store.option_symbol_codes is not None
            assert csv_store.option_symbol_codes is not None
            assert np.array_equal(pq_store.option_symbol_codes, csv_store.option_symbol_codes)
        else:
            assert pq_store.option_symbol_codes is None
            assert pq_store.option_symbol_table is None
        if expect_custom_cal:
            assert pq_store.custom_dte_calendar is not None
            assert csv_store.custom_dte_calendar is not None
            assert np.array_equal(pq_store.custom_dte_calendar, csv_store.custom_dte_calendar)
        else:
            assert pq_store.custom_dte_calendar is None
        if expect_custom_trad:
            assert pq_store.custom_dte_trading is not None
            assert csv_store.custom_dte_trading is not None
            assert np.array_equal(pq_store.custom_dte_trading, csv_store.custom_dte_trading)
        else:
            assert pq_store.custom_dte_trading is None

    ts1_str = "2026-06-15T09:35:00-04:00"
    ts2_str = "2026-06-15T09:40:00-04:00"
    ts3_str = "2026-06-15T09:45:00-04:00"
    ts4_str = "2026-06-15T09:50:00-04:00"
    ts1 = to_et_timestamp(ts1_str)
    ts3 = to_et_timestamp(ts3_str)
    ts4 = to_et_timestamp(ts4_str)
    exp_d = date(2026, 6, 19)
    def_cal_1 = (exp_d - ts1.date()).days
    def_trad_1 = float(trading_days_to_expiry(ts1, exp_d))
    def_cal_3 = (exp_d - ts3.date()).days
    def_trad_3 = float(trading_days_to_expiry(ts3, exp_d))
    def_cal_4 = (exp_d - ts4.date()).days
    def_trad_4 = float(trading_days_to_expiry(ts4, exp_d))

    # Rich monotonic fixture:
    # - Batch 1 (rows 0..1): ts1 leading rows with spot_price <= 0 (0.0, -1.0) & default DTE
    # - Batch 2 (rows 2..3): ts1 rows with spot_price=551.25 then 552.0 & custom DTE
    # - Batch 3 (rows 4..5): dropped invalid-quote snapshot at ts2 (valid_ratio = 0 < 0.5)
    # - Batch 4 (rows 6..7): ts3 with custom non-canonical option_symbol & custom DTE
    # - Batch 5 (rows 8..9): ts4 boundary valid_ratio = 1/2 = 0.50 with inverted ask < bid
    df_rich = pd.DataFrame(
        [
            _row(
                ts1_str, "2026-06-19", "C", 550.0, 2.0, 2.2,
                "SPY   260619C00550000", spot_price=0.0,
                dte_calendar=def_cal_1, dte_trading=def_trad_1,
            ),
            _row(
                ts1_str, "2026-06-19", "P", 550.0, 1.8, 2.0,
                "SPY   260619P00550000", spot_price=-1.0,
                dte_calendar=def_cal_1, dte_trading=def_trad_1,
            ),
            _row(
                ts1_str, "2026-06-19", "C", 555.0, 1.0, 1.2,
                "SPY   260619C00555000", spot_price=551.25,
                dte_calendar=9, dte_trading=6.25,
            ),
            _row(
                ts1_str, "2026-06-19", "P", 555.0, 3.0, 3.2,
                "SPY   260619P00555000", spot_price=552.0,
                dte_calendar=def_cal_1, dte_trading=def_trad_1,
            ),
            _row(
                ts2_str, "2026-06-19", "C", 550.0, -1.0, 0.0,
                "DROPPED_1", spot_price=550.0,
                dte_calendar=def_cal_1, dte_trading=def_trad_1,
            ),
            _row(
                ts2_str, "2026-06-19", "P", 550.0, -1.0, 0.0,
                "DROPPED_2", spot_price=550.0,
                dte_calendar=def_cal_1, dte_trading=def_trad_1,
            ),
            _row(
                ts3_str, "2026-06-19", "C", 560.0, 0.5, 0.7,
                "SPY_CUSTOM_260619C560", spot_price=553.0,
                dte_calendar=11, dte_trading=7.5,
            ),
            _row(
                ts3_str, "2026-06-19", "P", 560.0, 4.0, 4.2,
                "", spot_price=553.5,
                dte_calendar=def_cal_3, dte_trading=def_trad_3,
            ),
            _row(
                ts4_str, "2026-06-19", "C", 565.0, 2.5, 2.1,
                "SPY   260619C00565000", spot_price=554.0,
                dte_calendar=def_cal_4, dte_trading=def_trad_4,
            ),
            _row(
                ts4_str, "2026-06-19", "P", 565.0, -1.0, 0.0,
                "DROPPED_HALF", spot_price=554.0,
                dte_calendar=def_cal_4, dte_trading=def_trad_4,
            ),
        ]
    )

    rich_csv_dir = tmp_path / "m1_rich_csv"
    rich_pq_dir = tmp_path / "m1_rich_pq"
    rich_csv_dir.mkdir()
    rich_pq_dir.mkdir()
    df_rich.to_csv(rich_csv_dir / "SPY_chains.csv", index=False)
    pq.write_table(
        pa.Table.from_pandas(df_rich, preserve_index=False),
        rich_pq_dir / "SPY_chains.parquet",
        row_group_size=2,
    )

    csv_rich_adapter = HistoricalChainFileAdapter(rich_csv_dir, min_valid_quote_ratio=0.5)
    csv_rich_store = csv_rich_adapter._get_store("SPY")

    with monkeypatch.context() as mp:
        mp.setattr(pd, "read_parquet", _forbid_read_parquet)
        mp.setattr(cs_mod, "_PARQUET_STREAM_BATCH_SIZE", 2)
        mp.setattr(cs_mod, "_PARQUET_OPTION_SYMBOL_BATCH_SIZE", 2)

        # (1) Cold streaming build -> rebound to memmap with exact parity
        pq_rich_adapter = HistoricalChainFileAdapter(
            rich_pq_dir, min_valid_quote_ratio=0.5, enable_mmap_cache=True
        )
        pq_rich_store = pq_rich_adapter._get_store("SPY")
        assert isinstance(pq_rich_store.strike, np.memmap)
        meta_rich = json.loads(
            (rich_pq_dir / ".chain_mmap_cache" / "SPY" / "meta.json").read_text(encoding="utf-8")
        )
        assert meta_rich["has_custom_symbols"] is True
        assert meta_rich["has_custom_dte_calendar"] is True
        assert meta_rich["has_custom_dte_trading"] is True
        assert pq_rich_store.snap_spot[0] == pytest.approx(551.25)
        _assert_stores_equal(
            pq_rich_store,
            csv_rich_store,
            expect_custom_sym=True,
            expect_custom_cal=True,
            expect_custom_trad=True,
        )
        assert len(pq_rich_store.ts_ns) == 3
        for ts in (ts1, ts3, ts4):
            assert pq_rich_adapter.get_chain("SPY", ts, 550.0) == csv_rich_adapter.get_chain(
                "SPY", ts, 550.0
            )
        snap_ts4 = pq_rich_adapter.get_chain("SPY", ts4, 550.0)
        assert snap_ts4 is not None
        assert len(snap_ts4.contracts) == 1
        assert snap_ts4.contracts[0].bid == pytest.approx(2.5)
        assert snap_ts4.contracts[0].ask == pytest.approx(2.5)

        # (2) clear_materialized_cache releases Python dicts while keeping memmap backing
        assert len(pq_rich_store.materialized) > 0
        assert len(pq_rich_store.ts_et_cache) > 0
        snap_before_clear = pq_rich_adapter.get_chain("SPY", ts3, 550.0)
        pq_rich_adapter.clear_materialized_cache()
        assert len(pq_rich_store.materialized) == 0
        assert len(pq_rich_store.ts_et_cache) == 0
        assert isinstance(pq_rich_store.strike, np.memmap)
        assert pq_rich_adapter.get_chain("SPY", ts3, 550.0) == snap_before_clear

        # (3) Default DTE columns -> meta False and temporary custom_dte_*.npy removed
        df_def_dte = pd.DataFrame(
            [
                _row(
                    ts1_str, "2026-06-19", "C", 550.0, 2.0, 2.2,
                    "SPY   260619C00550000", spot_price=550.0,
                    dte_calendar=def_cal_1, dte_trading=def_trad_1,
                ),
                _row(
                    ts1_str, "2026-06-19", "P", 550.0, 1.8, 2.0,
                    "SPY   260619P00550000", spot_price=550.0,
                    dte_calendar=def_cal_1, dte_trading=def_trad_1,
                ),
                _row(
                    ts4_str, "2026-06-19", "C", 555.0, 1.0, 1.2,
                    "SPY   260619C00555000", spot_price=551.0,
                    dte_calendar=def_cal_4, dte_trading=def_trad_4,
                ),
            ]
        )
        def_csv_dir = tmp_path / "m1_def_csv"
        def_pq_dir = tmp_path / "m1_def_pq"
        def_csv_dir.mkdir()
        def_pq_dir.mkdir()
        df_def_dte.to_csv(def_csv_dir / "SPY_chains.csv", index=False)
        pq.write_table(
            pa.Table.from_pandas(df_def_dte, preserve_index=False),
            def_pq_dir / "SPY_chains.parquet",
            row_group_size=2,
        )
        def_pq_adapter = HistoricalChainFileAdapter(
            def_pq_dir, min_valid_quote_ratio=0.5, enable_mmap_cache=True
        )
        def_pq_store = def_pq_adapter._get_store("SPY")
        def_csv_adapter = HistoricalChainFileAdapter(def_csv_dir, min_valid_quote_ratio=0.5)
        def_csv_store = def_csv_adapter._get_store("SPY")
        def_cache_dir = def_pq_dir / ".chain_mmap_cache" / "SPY"
        meta_def = json.loads((def_cache_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta_def["has_custom_dte_calendar"] is False
        assert meta_def["has_custom_dte_trading"] is False
        assert not (def_cache_dir / "custom_dte_calendar.npy").exists()
        assert not (def_cache_dir / "custom_dte_trading.npy").exists()
        _assert_stores_equal(
            def_pq_store,
            def_csv_store,
            expect_custom_sym=False,
            expect_custom_cal=False,
            expect_custom_trad=False,
        )

        # (4) enable_mmap_cache=False: streaming in-memory path creates no cache dir
        nommap_dir = tmp_path / "m1_nommap_pq"
        nommap_dir.mkdir()
        pq.write_table(
            pa.Table.from_pandas(df_rich, preserve_index=False),
            nommap_dir / "SPY_chains.parquet",
            row_group_size=2,
        )
        nommap_adapter = HistoricalChainFileAdapter(
            nommap_dir, min_valid_quote_ratio=0.5, enable_mmap_cache=False
        )
        nommap_store = nommap_adapter._get_store("SPY")
        assert not isinstance(nommap_store.strike, np.memmap)
        assert not (nommap_dir / ".chain_mmap_cache").exists()
        _assert_stores_equal(
            nommap_store,
            csv_rich_store,
            expect_custom_sym=True,
            expect_custom_cal=True,
            expect_custom_trad=True,
        )
        for ts in (ts1, ts3):
            assert nommap_adapter.get_chain("SPY", ts, 550.0) == csv_rich_adapter.get_chain(
                "SPY", ts, 550.0
            )

        # (5a) Root cache_dir OSError -> rev_... retry subdir written with exact parity
        rev_dir = tmp_path / "m1_rev_pq"
        rev_dir.mkdir()
        pq.write_table(
            pa.Table.from_pandas(df_rich, preserve_index=False),
            rev_dir / "SPY_chains.parquet",
            row_group_size=2,
        )
        rev_cache_root = rev_dir / ".chain_mmap_cache" / "SPY"

        def _fail_root_save(file: Any, arr: Any, allow_pickle: bool = True) -> None:
            target = Path(str(file))
            if target.parent == rev_cache_root:
                raise OSError("Simulated Windows root lock")
            orig_np_save(file, arr, allow_pickle=allow_pickle)

        with mp.context() as mp_rev:
            mp_rev.setattr(np, "save", _fail_root_save)
            rev_adapter = HistoricalChainFileAdapter(
                rev_dir, min_valid_quote_ratio=0.5, enable_mmap_cache=True
            )
            rev_store = rev_adapter._get_store("SPY")
            assert isinstance(rev_store.strike, np.memmap)
            meta_rev = json.loads((rev_cache_root / "meta.json").read_text(encoding="utf-8"))
            assert str(meta_rev["arrays_subdir"]).startswith("rev_")
            assert (rev_cache_root / str(meta_rev["arrays_subdir"])).is_dir()
            for ts in (ts1, ts3):
                assert rev_adapter.get_chain("SPY", ts, 550.0) == csv_rich_adapter.get_chain(
                    "SPY", ts, 550.0
                )

        # (5b) Double OSError -> in-memory fallback without calling _save_mmap_cache again
        ro_dir = tmp_path / "m1_ro_pq"
        ro_dir.mkdir()
        pq.write_table(
            pa.Table.from_pandas(df_rich, preserve_index=False),
            ro_dir / "SPY_chains.parquet",
            row_group_size=2,
        )
        save_calls = 0

        def _always_fail_save(file: Any, arr: Any, allow_pickle: bool = True) -> None:
            del file, arr, allow_pickle
            raise OSError("Simulated read-only filesystem")

        def _spy_save_mmap(
            self: HistoricalChainFileAdapter, sym: str, path: Path, store: Any
        ) -> None:
            nonlocal save_calls
            save_calls += 1
            del self, sym, path, store

        with mp.context() as mp_ro:
            mp_ro.setattr(np, "save", _always_fail_save)
            mp_ro.setattr(HistoricalChainFileAdapter, "_save_mmap_cache", _spy_save_mmap)
            ro_adapter = HistoricalChainFileAdapter(
                ro_dir, min_valid_quote_ratio=0.5, enable_mmap_cache=True
            )
            ro_store = ro_adapter._get_store("SPY")
            assert not isinstance(ro_store.strike, np.memmap)
            assert save_calls == 0
            for ts in (ts1, ts3):
                assert ro_adapter.get_chain("SPY", ts, 550.0) == csv_rich_adapter.get_chain(
                    "SPY", ts, 550.0
                )

    # (6) Unsorted timestamps fallback calls pd.read_parquet exactly once with mergesort parity
    df_unsorted = df_rich.iloc[[7, 3, 5, 1, 6, 2, 4, 0]].copy()
    df_unsorted = pd.concat(
        [
            df_unsorted,
            pd.DataFrame(
                [_row("NOT_A_TIMESTAMP", "2026-06-19", "C", 550.0, 1.0, 1.1, "BAD_TS_SYM")]
            ),
        ],
        ignore_index=True,
    )
    uns_csv_dir = tmp_path / "m1_uns_csv"
    uns_pq_dir = tmp_path / "m1_uns_pq"
    uns_csv_dir.mkdir()
    uns_pq_dir.mkdir()
    df_unsorted.to_csv(uns_csv_dir / "SPY_chains.csv", index=False)
    pq.write_table(
        pa.Table.from_pandas(df_unsorted, preserve_index=False),
        uns_pq_dir / "SPY_chains.parquet",
        row_group_size=2,
    )

    read_pq_calls = 0

    def _counting_read_parquet(*args: Any, **kwargs: Any) -> Any:
        nonlocal read_pq_calls
        read_pq_calls += 1
        return orig_read_parquet(*args, **kwargs)

    with monkeypatch.context() as mp_uns:
        mp_uns.setattr(pd, "read_parquet", _counting_read_parquet)
        mp_uns.setattr(cs_mod, "_PARQUET_STREAM_BATCH_SIZE", 2)
        mp_uns.setattr(cs_mod, "_PARQUET_OPTION_SYMBOL_BATCH_SIZE", 2)
        uns_pq_adapter = HistoricalChainFileAdapter(
            uns_pq_dir, min_valid_quote_ratio=0.5, enable_mmap_cache=True
        )
        uns_pq_store = uns_pq_adapter._get_store("SPY")

    assert read_pq_calls == 1
    assert isinstance(uns_pq_store.strike, np.memmap)
    uns_csv_adapter = HistoricalChainFileAdapter(uns_csv_dir, min_valid_quote_ratio=0.5)
    uns_csv_store = uns_csv_adapter._get_store("SPY")
    _assert_stores_equal(
        uns_pq_store,
        uns_csv_store,
        expect_custom_sym=True,
        expect_custom_cal=True,
        expect_custom_trad=True,
    )
    for ts in (ts1, ts3):
        assert uns_pq_adapter.get_chain("SPY", ts, 550.0) == uns_csv_adapter.get_chain(
            "SPY", ts, 550.0
        )







