"""Acceptance & integration test suite for Phase 2B (Section 8.2, Tests 1-12)."""

from __future__ import annotations

import math
import sqlite3
from dataclasses import fields, replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import pytest

import backtest_short_dte_options as bt_cli_mod
import walk_forward_short_dte as wfa_cli_mod
from backtest_short_dte_options import main as cli_main
from backtest_short_dte_options import splice_tick_bars
from rth_backtest.analytics import TradeRecord
from rth_backtest.bar_store import ET_TZ, RthBarStore
from rth_backtest.options.chain_store import (
    HistoricalChainFileAdapter,
    OptionChainSnapshot,
    OptionContract,
)
from rth_backtest.options.pricing import (
    OptionRight,
    bs_greeks,
    bs_price,
    calendar_years_to_expiry,
    to_et_timestamp,
    years_to_expiry,
)
from rth_backtest.strategies.institutional_short_dte import (
    ALLOWED_DRIVER_TAGS,
    CALL_EFFICIENCY_WARNING_MSG,
    DEFAULT_WAVE4_QUARTERS,
    DEFAULT_WAVE9_MULTIYEAR_QUARTERS,
    WAVE9_PRE2025_06_MACRO_CATALYSTS_ET,
    WAVE9_PRE2025_06_OPEX_DATES,
    ClosedBarContext,
    InstitutionalBacktestResult,
    InstitutionalOptionsConfig,
    InstitutionalShortDteRunner,
    Layer1Config,
    Layer2Config,
    Layer3Config,
    MacroCatalyst,
    OpenOptionPosition,
    QuarterSlice,
    RiskLimitsConfig,
    SessionLiquidityLevels,
    SessionRiskTracker,
    SetupSignal,
    SetupStateMachine,
    ShortDteCandidateSpec,
    ShortDteWalkForwardConfig,
    TargetLadder,
    TelemetryStore,
    TradeTelemetryRecord,
    VolumeProfile,
    build_ab_comparison_table,
    build_quarterly_wfa_folds,
    build_target_ladder,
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
    check_anti_chase_cancel,
    check_overextension_guard,
    compute_anchored_vwap,
    compute_asymmetric_position_size,
    compute_causal_daily_trend_regime,
    compute_causal_vpa_5m_features,
    compute_chain_iv_term_ratio,
    compute_credit_entry_limit_price,
    compute_entry_limit_price,
    compute_expectancy,
    compute_expected_move_envelopes,
    compute_fib_confluence,
    compute_gex_profile,
    compute_intraday_vwap_bands,
    compute_modified_sharpe_from_daily_returns,
    compute_one_lot_metrics,
    compute_rolling_multi_anchor_avwaps,
    compute_rvol_5m,
    compute_session_liquidity,
    compute_straddle_expected_move,
    compute_vega_theta_efficiency,
    compute_vix_intraday_vwap,
    compute_volume_profile,
    evaluate_80_percent_rule,
    evaluate_calendar_gates,
    evaluate_call_alignment_gate,
    evaluate_call_efficiency_alert,
    evaluate_candidates_by_quarter,
    evaluate_free_spread_runner_lock,
    evaluate_put_alignment_gate,
    evaluate_target_reachability,
    evaluate_three_layer_stops,
    evaluate_time_gate,
    resolve_execution_symbol,
    resolve_required_bar_symbols,
    run_short_dte_walk_forward,
    select_modal_consensus_candidate,
    select_option_contract,
    select_option_contract_with_reason,
    stitch_quarter_evaluations,
    trading_session_dte,
    validate_disjoint_quarters,
    validate_unique_candidates,
)
from rth_backtest.strategies.institutional_short_dte import (
    runner as runner_mod,
)
from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
    IncrementalVolumeProfile,
    evaluate_profit_scaling,
    rth_minutes_between,
)
from rth_backtest.strategies.institutional_short_dte.regime import GexRegimeState
from rth_backtest.strategies.institutional_short_dte.runner import (
    _ActiveExecutionState,
    _build_causal_liquidity,
    _default_anchors_for,
    _mark_position_quotes,
    _preindex_session_liquidity,
)
from rth_backtest.strategies.institutional_short_dte.signals import (
    _PendingBreakdown,
    _RecentSweep,
)
from rth_backtest.visualize import generate_tearsheets
from walk_forward_short_dte import main as wfa_cli_main


def _ts(raw: str) -> pd.Timestamp:
    return to_et_timestamp(raw)


def _make_contract(
    *,
    as_of_et: pd.Timestamp,
    underlying: str,
    spot: float,
    expiration: date,
    right: OptionRight,
    strike: float,
    bid: float,
    ask: float,
    iv: float = 0.24,
    delta: float | None = None,
    gamma: float | None = None,
    oi: int = 2000,
) -> OptionContract:
    cal_dte = max(0, (expiration - as_of_et.date()).days)
    trad_dte = max(0.05, float(cal_dte))
    t_years = trad_dte / 252.0
    g = bs_greeks(spot, strike, t_years, 0.045, iv, right)
    use_delta = float(delta) if delta is not None else g.delta
    use_gamma = float(gamma) if gamma is not None else g.gamma
    mid = 0.5 * (bid + ask)
    return OptionContract(
        as_of_et=as_of_et,
        underlying=underlying,
        spot_price=spot,
        option_symbol=f"{underlying}_{expiration:%y%m%d}{right}{int(round(strike))}",
        expiration=expiration,
        dte_calendar=cal_dte,
        dte_trading=trad_dte,
        right=right,
        strike=strike,
        bid=bid,
        ask=ask,
        mid=mid,
        iv=iv,
        delta=use_delta,
        gamma=use_gamma,
        theta=g.theta,
        vega=g.vega,
        open_interest=oi,
        volume=max(100, oi // 4),
    )


def _make_rth_bars(
    dates: list[date],
    *,
    base_price: float = 688.0,
    step_per_bar: float = 0.0,
    volume: float = 100_000.0,
    timeframe_minutes: int = 5,
) -> pd.DataFrame:
    if not dates:
        return pd.DataFrame(
            {
                "open": pd.Series(dtype=np.float64),
                "high": pd.Series(dtype=np.float64),
                "low": pd.Series(dtype=np.float64),
                "close": pd.Series(dtype=np.float64),
                "volume": pd.Series(dtype=np.float64),
            },
            index=pd.DatetimeIndex([], tz=ET_TZ, name="timestamp"),
        )
    bars_per_day = 390 // timeframe_minutes
    offsets = np.arange(bars_per_day, dtype=np.int64) * (timeframe_minutes * 60_000_000_000)
    day_ns = [
        to_et_timestamp(datetime.combine(d, time(9, 30, 0))).value + offsets
        for d in dates
    ]
    all_ns = np.concatenate(day_ns)
    idx = pd.DatetimeIndex(
        pd.DatetimeIndex(all_ns, tz="UTC").tz_convert(ET_TZ),
        name="timestamp",
    )
    n_total = len(all_ns)
    if step_per_bar == 0.0:
        opens = np.full(n_total, float(base_price), dtype=np.float64)
        closes = np.full(n_total, float(base_price), dtype=np.float64)
    else:
        seq = np.empty(n_total + 1, dtype=np.float64)
        seq[0] = float(base_price)
        seq[1:] = float(step_per_bar)
        acc = np.add.accumulate(seq)
        opens = acc[:-1]
        closes = acc[1:]
    highs = np.maximum(opens, closes) + 0.15
    lows = np.minimum(opens, closes) - 0.15
    volumes = np.full(n_total, float(volume), dtype=np.float64)
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        },
        index=idx,
    )


# ---------------------------------------------------------------------------
# Test 1: EM Cone & Tail-Trap Rejection
# ---------------------------------------------------------------------------
def test_01_em_cone_and_tail_trap_rejection() -> None:
    s0 = 626.53
    iv = 0.28
    n_days = 2.0
    envs = compute_expected_move_envelopes(s0, iv, horizons=(n_days,))
    em_1d = envs[n_days].em_1sigma
    assert em_1d == pytest.approx(15.63, abs=0.01)

    # $615.64 passes (z <= 1.0)
    pass_verdict = evaluate_target_reachability(s0, 615.64, em_1d, is_t1=True)
    assert pass_verdict.passed is True
    assert pass_verdict.tier == "STANDARD_TARGET"
    assert pass_verdict.z_score <= 1.0

    # $597.16 as T1 is HARD REJECTED (z > 1.5 -> TAIL_TRAP)
    reject_verdict = evaluate_target_reachability(s0, 597.16, em_1d, is_t1=True)
    assert reject_verdict.passed is False
    assert reject_verdict.tier == "TAIL_TRAP"
    assert reject_verdict.z_score > 1.5

    # STRETCH_MOVE (1.0 < z <= 1.5) rejected for T1, allowed for T2
    stretch_target = s0 - 1.25 * em_1d
    assert evaluate_target_reachability(s0, stretch_target, em_1d, is_t1=True).passed is False
    assert evaluate_target_reachability(s0, stretch_target, em_1d, is_t1=False).passed is True

    # Live straddle method: 0.85 * (call + put)
    assert compute_straddle_expected_move(6.0, 5.0) == pytest.approx(9.35)


# ---------------------------------------------------------------------------
# Test 2: AVWAP & Intraday Sigma Precision
# ---------------------------------------------------------------------------
def test_02_avwap_zero_pre_anchor_bleed_and_vwap_bands() -> None:
    d1 = date(2026, 12, 14)
    d2 = date(2026, 12, 15)
    d3 = date(2026, 12, 16)
    bars = _make_rth_bars([d1, d2, d3], base_price=680.0, step_per_bar=0.05)

    avwap = compute_anchored_vwap(bars, d2)
    et_dates = pd.DatetimeIndex(avwap.index).tz_convert(ET_TZ).date
    # Strictly NaN prior to anchor_date
    assert bool(avwap.loc[et_dates < d2].isna().all())
    assert bool(avwap.loc[et_dates >= d2].notna().all())

    # Mutating pre-anchor bars produces zero bleed into post-anchor AVWAP
    mutated = bars.copy()
    mutated.loc[et_dates < d2, ["open", "high", "low", "close"]] = 9999.0
    mutated.loc[et_dates < d2, "volume"] = 9e9
    avwap_mut = compute_anchored_vwap(mutated, d2)
    pd.testing.assert_series_equal(
        avwap.loc[et_dates >= d2],
        avwap_mut.loc[et_dates >= d2],
    )

    # Intraday VWAP resets at 09:30 ET each day
    vwap_df = compute_intraday_vwap_bands(bars)
    d3_mask = et_dates == d3
    first_d3 = vwap_df.loc[d3_mask].iloc[0]
    first_bar_d3 = bars.loc[d3_mask].iloc[0]
    expected_tp = (first_bar_d3["high"] + first_bar_d3["low"] + first_bar_d3["close"]) / 3.0
    assert float(first_d3["intraday_vwap"]) == pytest.approx(float(expected_tp), abs=1e-6)
    assert float(first_d3["vwap_sigma"]) == pytest.approx(0.0, abs=1e-6)

    # VWAP_Minus2 blocks oversold PUT; VWAP_Plus2 blocks overextended CALL
    assert check_overextension_guard("PUT", 670.0, 695.0, 675.0).passed is False
    assert check_overextension_guard("CALL", 698.0, 695.0, 675.0).passed is False
    assert check_overextension_guard("PUT", 678.0, 695.0, 675.0).passed is True


# ---------------------------------------------------------------------------
# Test 3: Zero-Gamma & Wall Identification
# ---------------------------------------------------------------------------
def test_03_zero_gamma_flip_walls_and_positive_gex_haircut() -> None:
    as_of = _ts("2026-12-16 10:00:00")
    exp = date(2026, 12, 18)
    spot = 690.0
    contracts = (
        _make_contract(
            as_of_et=as_of,
            underlying="SPY",
            spot=spot,
            expiration=exp,
            right="P",
            strike=680.0,
            bid=1.50,
            ask=1.53,
            iv=0.25,
            oi=50_000,
        ),
        _make_contract(
            as_of_et=as_of,
            underlying="SPY",
            spot=spot,
            expiration=exp,
            right="C",
            strike=680.0,
            bid=11.00,
            ask=11.04,
            iv=0.25,
            oi=500,
        ),
        _make_contract(
            as_of_et=as_of,
            underlying="SPY",
            spot=spot,
            expiration=exp,
            right="P",
            strike=700.0,
            bid=11.10,
            ask=11.14,
            iv=0.25,
            oi=500,
        ),
        _make_contract(
            as_of_et=as_of,
            underlying="SPY",
            spot=spot,
            expiration=exp,
            right="C",
            strike=700.0,
            bid=1.40,
            ask=1.43,
            iv=0.25,
            oi=50_000,
        ),
    )
    chain = OptionChainSnapshot(
        as_of_et=as_of, underlying="SPY", spot_price=spot, contracts=contracts
    )
    gex = compute_gex_profile(chain)
    assert gex.put_wall == pytest.approx(680.0)
    assert gex.call_wall == pytest.approx(700.0)
    assert gex.gamma_flip is not None
    assert 680.0 < gex.gamma_flip < 700.0

    # Test spot >= S_flip -> POSITIVE_GEX -> 35% sizing reduction (0.65)
    high_spot_contracts = tuple(
        _make_contract(
            as_of_et=as_of,
            underlying="SPY",
            spot=696.0,
            expiration=exp,
            right=c.right,
            strike=c.strike,
            bid=c.bid,
            ask=c.ask,
            iv=c.iv,
            oi=c.open_interest,
        )
        for c in contracts
    )
    pos_chain = OptionChainSnapshot(
        as_of_et=as_of, underlying="SPY", spot_price=696.0, contracts=high_spot_contracts
    )
    pos_gex = compute_gex_profile(pos_chain)
    assert pos_gex.regime == "POSITIVE_GEX"
    assert pos_gex.sizing_multiplier == pytest.approx(0.65)

    cfg = InstitutionalOptionsConfig(account_equity=50_000.0)
    sz_neg = compute_asymmetric_position_size(
        account_equity=50_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=2.00,
        config=cfg,
    )
    sz_pos = compute_asymmetric_position_size(
        account_equity=50_000.0,
        direction="PUT",
        gex_regime="POSITIVE_GEX",
        entry_limit_price=2.00,
        config=cfg,
    )
    assert sz_pos.alloc_pct == pytest.approx(sz_neg.alloc_pct * 0.65)
    assert sz_pos.contracts < sz_neg.contracts

    # VIX proxy fallback when chain gamma/OI incomplete
    empty_chain = OptionChainSnapshot(
        as_of_et=as_of, underlying="SPY", spot_price=spot, contracts=()
    )
    assert compute_gex_profile(empty_chain, vix_value=23.0).regime == "NEGATIVE_GEX_PROXY"
    assert compute_gex_profile(empty_chain, vix_value=14.5).regime == "POSITIVE_GEX_PROXY"


# ---------------------------------------------------------------------------
# Test 4: OpEx Pin Gate Roll
# ---------------------------------------------------------------------------
def test_04_opex_pin_gate_and_macro_catalyst_gates() -> None:
    cfg = InstitutionalOptionsConfig(opex_dates=("2026-12-18",))
    as_of = _ts("2026-12-17 13:00:00")
    cal = evaluate_calendar_gates(as_of, cfg)
    assert cal.opex_pin_gate_active is True
    assert cal.min_allowed_expiration == date(2026, 12, 21)

    spot = 688.0
    exp_opex = date(2026, 12, 18)
    exp_next = date(2026, 12, 21)
    contracts = (
        _make_contract(
            as_of_et=as_of,
            underlying="SPY",
            spot=spot,
            expiration=exp_opex,
            right="P",
            strike=688.0,
            bid=2.40,
            ask=2.43,
            delta=-0.52,
            oi=5000,
        ),
        _make_contract(
            as_of_et=as_of,
            underlying="SPY",
            spot=spot,
            expiration=exp_next,
            right="P",
            strike=690.0,
            bid=4.10,
            ask=4.13,
            delta=-0.56,
            oi=5000,
        ),
    )
    chain = OptionChainSnapshot(
        as_of_et=as_of, underlying="SPY", spot_price=spot, contracts=contracts
    )
    plan = select_option_contract(
        symbol="SPY",
        direction="PUT",
        chain=chain,
        config=cfg,
        calendar_gate=cal,
    )
    assert plan is not None
    assert plan.position_spec.expiration >= date(2026, 12, 21)
    assert plan.position_spec.expiration != exp_opex

    # Pre-catalyst 15:45 ET overnight block & post-08:30 ET observe-only check
    cal_post = evaluate_calendar_gates(_ts("2026-12-16 09:35:00"), cfg)
    assert cal_post.post_catalyst_observe_only is True
    cal_pre = evaluate_calendar_gates(_ts("2026-12-16 15:46:00"), cfg)
    assert cal_pre.prohibit_overnight_0_2_dte is True


# ---------------------------------------------------------------------------
# Test 5: Midday Chop Ban & 15:30 0DTE Flatten
# ---------------------------------------------------------------------------
def test_05_midday_chop_ban_and_1530_0dte_flatten() -> None:
    midday = evaluate_time_gate(
        _ts("2026-12-16 12:15:00"),
        dte_calendar=1,
        execution_vehicle="ETF",
    )
    assert midday.window == "MIDDAY_CHOP_BAN"
    assert midday.entries_allowed is False
    assert midday.stops_active is True

    flatten = evaluate_time_gate(
        _ts("2026-12-16 15:30:00"),
        dte_calendar=0,
        execution_vehicle="ETF",
    )
    assert flatten.window == "HARD_0DTE_FLATTEN"
    assert flatten.entries_allowed is False
    assert flatten.force_flatten_0dte_etf is True

    pos = OpenOptionPosition(
        trade_id="T0",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-16 14:15:00"),
        dte_at_entry=0,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 12, 16),
        entry_fill_price=2.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=690.0,
        t1_price=685.0,
        t2_price=682.0,
    )
    stop_dec = evaluate_three_layer_stops(
        pos,
        as_of_et=_ts("2026-12-16 15:30:00"),
        current_mark_mid=2.10,
        current_bid=2.08,
        execution_vehicle="ETF",
    )
    assert stop_dec.triggered is True
    assert stop_dec.layer == "EOD_0DTE_FLATTEN"


# ---------------------------------------------------------------------------
# Test 6: VIX / TICK Call Rejection
# ---------------------------------------------------------------------------
def test_06_vix_and_tick_call_rejection_and_vix_twap_fallback() -> None:
    liq = SessionLiquidityLevels(
        as_of_et=_ts("2026-12-16 10:15:00"),
        session_date="2026-12-16",
        pdh=692.0,
        pdl=686.0,
        pdc=688.0,
        onh=690.0,
        onl=685.5,
        orh_15=689.0,
        orl_15=686.5,
        or_mid=687.75,
        ibh_60=None,
        ibl_60=None,
        unfilled_gap_zones=(),
    )

    def _run_call_a(vix_close: float, vix_vwap: float, tick_close: float) -> int:
        sm = SetupStateMachine()
        # Bar 1: sweep below PDL (686.0)
        b1 = ClosedBarContext(
            symbol="SPY",
            bar_timestamp_et=_ts("2026-12-16 10:05:00"),
            is_closed_bar=True,
            open_5m=686.5,
            high_5m=686.6,
            low_5m=685.6,
            close_5m=685.9,
            volume_5m=150_000.0,
            prev_open_5m=687.0,
            prev_high_5m=687.1,
            prev_low_5m=686.4,
            prev_close_5m=686.5,
            rvol_5m=1.4,
            intraday_vwap=686.4,
            vwap_plus1=687.5,
            vwap_minus1=685.3,
            vwap_plus2=688.6,
            vwap_minus2=684.2,
            liquidity=liq,
            paired_spot=625.0,
            paired_vwap=626.0,
            vix_close=vix_close,
            vix_vwap=vix_vwap,
            tick_close=tick_close,
            tick_3bar_avg=tick_close,
        )
        assert [s for s in sm.evaluate_bar(b1) if s.setup_type == "CALL_SETUP_A"] == []
        # Bar 2: reclaim above PDL (686.0) and Intraday VWAP (686.4)
        b2 = ClosedBarContext(
            symbol="SPY",
            bar_timestamp_et=_ts("2026-12-16 10:10:00"),
            is_closed_bar=True,
            open_5m=685.9,
            high_5m=687.2,
            low_5m=685.8,
            close_5m=687.1,
            volume_5m=160_000.0,
            prev_open_5m=686.5,
            prev_high_5m=686.6,
            prev_low_5m=685.6,
            prev_close_5m=685.9,
            rvol_5m=1.35,
            intraday_vwap=686.4,
            vwap_plus1=687.5,
            vwap_minus1=685.3,
            vwap_plus2=688.6,
            vwap_minus2=684.2,
            liquidity=liq,
            paired_spot=627.5,
            paired_vwap=626.0,
            vix_close=vix_close,
            vix_vwap=vix_vwap,
            tick_close=tick_close,
            tick_3bar_avg=tick_close,
        )
        return len([s for s in sm.evaluate_bar(b2) if s.setup_type == "CALL_SETUP_A"])

    # VIX >= VIX_VWAP -> hard reject
    assert _run_call_a(vix_close=22.5, vix_vwap=22.1, tick_close=520.0) == 0
    # NYSE_TICK = +150 (< +400) -> hard reject
    assert _run_call_a(vix_close=21.5, vix_vwap=22.1, tick_close=150.0) == 0
    # Both aligned -> CALL_SETUP_A fires
    assert _run_call_a(vix_close=21.5, vix_vwap=22.1, tick_close=480.0) == 1

    # VIX TWAP fallback when volume is zero
    vix_bars = _make_rth_bars([date(2026, 12, 16)], base_price=22.0, step_per_bar=0.1, volume=0.0)
    vix_ser, mode = compute_vix_intraday_vwap(vix_bars)
    assert mode == "TWAP_FALLBACK"
    assert bool(vix_ser.notna().all())


# ---------------------------------------------------------------------------
# Test 7: Cross-Asset Divergence Rejection
# ---------------------------------------------------------------------------
def test_07_cross_asset_divergence_rejects_put_setup_b() -> None:
    liq = SessionLiquidityLevels(
        as_of_et=_ts("2026-12-16 10:15:00"),
        session_date="2026-12-16",
        pdh=692.0,
        pdl=686.0,
        pdc=688.0,
        onh=690.0,
        onl=685.5,
        orh_15=689.0,
        orl_15=686.5,
        or_mid=687.75,
        ibh_60=None,
        ibl_60=None,
        unfilled_gap_zones=(),
    )
    sm = SetupStateMachine()
    # Phase 1: SPY breaks below PDL (686.0)
    b1 = ClosedBarContext(
        symbol="SPY",
        bar_timestamp_et=_ts("2026-12-16 10:05:00"),
        is_closed_bar=True,
        open_5m=686.4,
        high_5m=686.5,
        low_5m=685.2,
        close_5m=685.4,
        volume_5m=200_000.0,
        prev_open_5m=686.8,
        prev_high_5m=686.9,
        prev_low_5m=686.1,
        prev_close_5m=686.3,
        rvol_5m=1.5,
        intraday_vwap=687.0,
        vwap_plus1=688.0,
        vwap_minus1=686.0,
        vwap_plus2=689.0,
        vwap_minus2=684.0,
        liquidity=liq,
        paired_spot=627.5,  # QQQ ABOVE its VWAP -> divergence!
        paired_vwap=626.0,
        vix_close=23.0,
        vix_vwap=22.4,
    )
    assert sm.evaluate_bar(b1) == ()

    # Phase 2 retest while QQQ STILL above VWAP -> blocked!
    b2 = ClosedBarContext(
        symbol="SPY",
        bar_timestamp_et=_ts("2026-12-16 10:10:00"),
        is_closed_bar=True,
        open_5m=685.5,
        high_5m=685.9,
        low_5m=684.9,
        close_5m=685.1,
        volume_5m=180_000.0,
        prev_open_5m=686.4,
        prev_high_5m=686.5,
        prev_low_5m=685.2,
        prev_close_5m=685.4,
        rvol_5m=1.3,
        intraday_vwap=687.0,
        vwap_plus1=688.0,
        vwap_minus1=686.0,
        vwap_plus2=689.0,
        vwap_minus2=684.0,
        liquidity=liq,
        paired_spot=627.5,
        paired_vwap=626.0,
        vix_close=23.0,
        vix_vwap=22.4,
    )
    assert [s for s in sm.evaluate_bar(b2) if s.setup_type == "PUT_SETUP_B"] == []


# ---------------------------------------------------------------------------
# Test 8: Two-Phase Breakdown Retest State Machine
# ---------------------------------------------------------------------------
def test_08_two_phase_put_setup_b_retest_and_reclaim_cancel() -> None:
    liq = SessionLiquidityLevels(
        as_of_et=_ts("2026-12-16 10:30:00"),
        session_date="2026-12-16",
        pdh=692.0,
        pdl=686.0,
        pdc=688.0,
        onh=690.0,
        onl=685.5,
        orh_15=689.0,
        orl_15=686.5,
        or_mid=687.75,
        ibh_60=None,
        ibl_60=None,
        unfilled_gap_zones=(),
    )

    def _ctx(
        minute_offset: int,
        *,
        o: float,
        h: float,
        lo: float,
        c: float,
        rvol: float = 1.4,
        closed: bool = True,
    ) -> ClosedBarContext:
        ts_bar = cast(
            pd.Timestamp,
            _ts("2026-12-16 10:00:00") + pd.Timedelta(minutes=minute_offset),
        )
        return ClosedBarContext(
            symbol="SPY",
            bar_timestamp_et=ts_bar,
            is_closed_bar=closed,
            open_5m=o,
            high_5m=h,
            low_5m=lo,
            close_5m=c,
            volume_5m=180_000.0,
            prev_open_5m=686.6,
            prev_high_5m=686.8,
            prev_low_5m=686.1,
            prev_close_5m=686.3,
            rvol_5m=rvol,
            intraday_vwap=687.5,
            vwap_plus1=688.5,
            vwap_minus1=686.5,
            vwap_plus2=689.5,
            vwap_minus2=683.0,
            liquidity=liq,
            paired_spot=624.5,
            paired_vwap=626.0,
            vix_close=23.2,
            vix_vwap=22.5,
        )

    sm = SetupStateMachine()
    # Unclosed bar never triggers
    assert sm.evaluate_bar(_ctx(5, o=686.3, h=686.4, lo=685.2, c=685.4, closed=False)) == ()

    # Phase 1 break below PDL (686.0) -> MUST NOT fire PUT_SETUP_B on break bar
    sig_break = sm.evaluate_bar(_ctx(5, o=686.3, h=686.4, lo=685.2, c=685.4, rvol=1.45))
    assert [s for s in sig_break if s.setup_type == "PUT_SETUP_B"] == []

    # Phase 2 retest within 0.15% of PDL (686.0 * 0.9985 = 684.97) and bearish close below 686.0
    sig_retest = sm.evaluate_bar(_ctx(10, o=685.6, h=685.85, lo=684.9, c=685.05))
    put_b = [s for s in sig_retest if s.setup_type == "PUT_SETUP_B"]
    assert len(put_b) == 1
    assert put_b[0].reference_level_name == "PDL"

    # Reclaim cancellation: Phase 1 break, then bar closes > 686.5 -> cancels pending breakdown
    sm2 = SetupStateMachine()
    sm2.evaluate_bar(_ctx(5, o=686.3, h=686.4, lo=685.2, c=685.4, rvol=1.45))
    sm2.evaluate_bar(_ctx(10, o=685.5, h=686.8, lo=685.4, c=686.6))
    sig_after_reclaim = sm2.evaluate_bar(_ctx(15, o=685.6, h=685.85, lo=684.9, c=685.05))
    assert [s for s in sig_after_reclaim if s.setup_type == "PUT_SETUP_B"] == []


# ---------------------------------------------------------------------------
# Test 9: Asymmetric Contract & Sizing Math
# ---------------------------------------------------------------------------
def test_09_asymmetric_contract_delta_sizing_and_spread_routing() -> None:
    cfg = InstitutionalOptionsConfig(account_equity=50_000.0)
    as_of = _ts("2026-12-16 10:00:00")
    exp = date(2026, 12, 18)  # 2 DTE -> 1_2_DTE tier
    spot = 688.0

    contracts = (
        _make_contract(
            as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
            right="P", strike=687.0, bid=3.80, ask=3.83, delta=-0.52, oi=2000,
        ),
        _make_contract(
            as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
            right="P", strike=675.0, bid=0.90, ask=0.92, delta=-0.20, oi=2000,
        ),
        _make_contract(
            as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
            right="C", strike=685.0, bid=4.80, ask=4.84, delta=0.60, oi=2000,
        ),
        _make_contract(
            as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
            right="C", strike=693.0, bid=1.60, ask=1.63, delta=0.30, oi=2000,
        ),
    )
    chain = OptionChainSnapshot(
        as_of_et=as_of, underlying="SPY", spot_price=spot, contracts=contracts
    )

    put_plan = select_option_contract(symbol="SPY", direction="PUT", chain=chain, config=cfg)
    call_plan = select_option_contract(symbol="SPY", direction="CALL", chain=chain, config=cfg)
    assert put_plan is not None
    assert call_plan is not None
    assert 0.45 <= abs(put_plan.position_spec.entry_delta) <= 0.60
    assert 0.55 <= abs(call_plan.position_spec.entry_delta) <= 0.65

    sz_put = compute_asymmetric_position_size(
        account_equity=50_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=3.82,
        config=cfg,
    )
    sz_call = compute_asymmetric_position_size(
        account_equity=50_000.0,
        direction="CALL",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=3.75,
        config=cfg,
    )
    assert 0.010 <= sz_put.alloc_pct <= 0.020
    assert 0.005 <= sz_call.alloc_pct <= 0.0125
    assert sz_put.contracts == 1  # floor(750 / 382) = 1
    assert sz_call.contracts == 1  # floor(375 / 375) = 1

    # contracts == 0 rejects trade
    sz_zero = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="CALL",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=4.00,
        config=cfg,
    )
    assert sz_zero.accepted is False
    assert sz_zero.contracts == 0

    # High-IV Bull Call Debit Spread substitution ($5-$10 wide)
    hi_iv_call = select_option_contract(
        symbol="SPY",
        direction="CALL",
        chain=chain,
        config=cfg,
        vix_value=26.5,
        target_t2=693.0,
    )
    assert hi_iv_call is not None
    assert hi_iv_call.position_spec.structure == "debit_spread"
    assert hi_iv_call.position_spec.short_strike == pytest.approx(693.0)

    # Cash-settled routing
    assert (
        resolve_execution_symbol(
            "SPY",
            "INDEX_CASH_SETTLED",
            account_equity=50_000.0,
            large_account_spx_threshold=250_000.0,
        )
        == "XSP"
    )
    assert (
        resolve_execution_symbol(
            "SPY",
            "INDEX_CASH_SETTLED",
            account_equity=300_000.0,
            large_account_spx_threshold=250_000.0,
        )
        == "SPX"
    )
    assert (
        resolve_execution_symbol(
            "QQQ",
            "INDEX_CASH_SETTLED",
            account_equity=50_000.0,
            large_account_spx_threshold=250_000.0,
        )
        == "XND"
    )


# ---------------------------------------------------------------------------
# Test 10: Three-Layer Stop Precedence & Circuit Breakers
# ---------------------------------------------------------------------------
def test_10_three_layer_stops_circuit_breakers_and_no_add_guard() -> None:
    entry_ts = _ts("2026-12-16 10:00:00")
    put_pos = OpenOptionPosition(
        trade_id="P1",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=entry_ts,
        dte_at_entry=1,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 12, 17),
        entry_fill_price=4.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=690.0,
        t1_price=685.0,
        t2_price=682.0,
    )
    # Unclosed bar does NOT trigger 5m chart stop
    unclosed = evaluate_three_layer_stops(
        put_pos,
        as_of_et=cast(pd.Timestamp, entry_ts + pd.Timedelta(minutes=3)),
        current_mark_mid=3.90,
        current_bid=3.88,
        spot_5m_close=691.0,
        is_5m_bar_close=False,
    )
    assert unclosed.triggered is False

    # Hard premium stop (-25% put) triggers immediately
    hard_put = evaluate_three_layer_stops(
        put_pos,
        as_of_et=cast(pd.Timestamp, entry_ts + pd.Timedelta(minutes=4)),
        current_mark_mid=3.00,
        current_bid=2.98,
    )
    assert hard_put.triggered is True
    assert hard_put.layer == "HARD_PREMIUM_STOP"

    # Time stop (35m put with MFE < +12%)
    put_pos_time = OpenOptionPosition(
        trade_id="P2",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=entry_ts,
        dte_at_entry=1,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 12, 17),
        entry_fill_price=4.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=690.0,
        t1_price=685.0,
        t2_price=682.0,
    )
    time_stop = evaluate_three_layer_stops(
        put_pos_time,
        as_of_et=cast(pd.Timestamp, entry_ts + pd.Timedelta(minutes=35)),
        current_mark_mid=4.10,  # +2.5% < +12% MFE
        current_bid=4.08,
    )
    assert time_stop.triggered is True
    assert time_stop.layer == "TIME_STOP"

    # Call -20% hard premium stop & 25m time stop
    call_pos = OpenOptionPosition(
        trade_id="C1",
        symbol="SPY",
        vehicle="SPY",
        direction="CALL",
        entry_timestamp_et=entry_ts,
        dte_at_entry=1,
        right="C",
        long_strike=686.0,
        expiration=date(2026, 12, 17),
        entry_fill_price=4.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=685.0,
        t1_price=690.0,
        t2_price=693.0,
    )
    hard_call = evaluate_three_layer_stops(
        call_pos,
        as_of_et=cast(pd.Timestamp, entry_ts + pd.Timedelta(minutes=2)),
        current_mark_mid=3.20,
        current_bid=3.18,
    )
    assert hard_call.triggered is True
    assert hard_call.layer == "HARD_PREMIUM_STOP"

    # Circuit breakers: 2 call stops -> call lockout + global lockout (2 consecutive stops)
    tracker = SessionRiskTracker(start_of_day_equity=50_000.0)
    tracker.record_trade_close(direction="CALL", realized_pnl_usd=-150.0, is_full_stop=True)
    tracker.record_trade_close(direction="CALL", realized_pnl_usd=-150.0, is_full_stop=True)
    assert tracker.can_open_trade("CALL")[0] is False
    assert tracker.can_open_trade("PUT")[0] is False

    # Reset and verify -1.5% daily drawdown lockout & No-Add Guard & Anti-Chase
    tracker.reset_day(50_000.0)
    tracker.record_trade_close(direction="PUT", realized_pnl_usd=-750.0, is_full_stop=False)
    assert tracker.can_open_trade("PUT")[0] is False
    assert tracker.can_add_to_position(-50.0)[0] is False
    assert tracker.can_add_to_position(50.0)[0] is True

    assert compute_entry_limit_price(4.10, 4.13, 4.115) == pytest.approx(4.12)
    assert compute_entry_limit_price(4.10, 4.13, 4.12) == pytest.approx(4.13)
    assert check_anti_chase_cancel(
        signal_close=686.0, bar_1m_high=686.1, bar_1m_low=684.5, elapsed_seconds=30.0
    )[0] is True
    assert check_anti_chase_cancel(
        signal_close=686.0, bar_1m_high=686.2, bar_1m_low=685.9, elapsed_seconds=95.0
    )[0] is True


# ---------------------------------------------------------------------------
# Test 11: Free-Spread Runner Lock Math
# ---------------------------------------------------------------------------
def test_11_free_spread_runner_lock_math() -> None:
    as_of = _ts("2026-12-16 11:00:00")
    exp = date(2026, 12, 18)
    pos = OpenOptionPosition(
        trade_id="RL1",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-16 10:05:00"),
        dte_at_entry=2,
        right="P",
        long_strike=686.0,
        expiration=exp,
        entry_fill_price=4.10,
        initial_contracts=4,
        remaining_contracts=1,
        chart_invalidation_level=688.0,
        t1_price=684.0,
        t2_price=681.0,
        t1_done=True,
        t2_done=True,
    )
    chain = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=679.5,
        contracts=(
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=679.5, expiration=exp,
                right="P", strike=686.0, bid=6.98, ask=7.02, delta=-0.78, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=679.5, expiration=exp,
                right="P", strike=682.0, bid=4.25, ask=4.29, delta=-0.58, oi=5000,
            ),
        ),
    )
    lock = evaluate_free_spread_runner_lock(pos, current_long_mark=7.00, chain=chain)
    assert lock is not None
    assert lock.action == "SELL_TO_OPEN"
    assert lock.short_strike == pytest.approx(682.0)
    assert lock.short_leg_bid == pytest.approx(4.25)
    assert lock.net_locked_cost_basis == pytest.approx(-0.15)
    assert lock.net_locked_cost_basis <= 0.0


# ---------------------------------------------------------------------------
# Test 12: Telemetry Persistence & Vega/Theta Efficiency Audit
# ---------------------------------------------------------------------------
def test_12_telemetry_persistence_expectancy_and_call_efficiency_alert(tmp_path: Path) -> None:
    def _rec(
        idx: int,
        *,
        direction: str = "CALL",
        driver_tag: str = "AVWAP_LIQ_LVN",
        pnl: float = 120.0,
        r_mult: float = 1.2,
        spot_exit: float = 690.0,
        vte: float | None = 0.65,
    ) -> TradeTelemetryRecord:
        return TradeTelemetryRecord(
            trade_id=f"20261216-SPY-{idx:03d}",
            symbol="SPY",
            vehicle="SPY",
            direction="CALL" if direction == "CALL" else "PUT",
            setup_type="CALL_SETUP_A" if direction == "CALL" else "PUT_SETUP_B",
            driver_tag="AVWAP_LIQ_LVN" if driver_tag == "AVWAP_LIQ_LVN" else "FIB_ONLY",
            fib_confluence_flag=False,
            gex_regime="NEGATIVE_GEX",
            dte_at_entry=2,
            entry_timestamp_et="2026-12-16T10:05:00-05:00",
            exit_timestamp_et="2026-12-16T10:40:00-05:00",
            spot_entry=686.0,
            spot_exit=spot_exit,
            vix_entry=22.0,
            vix_exit=21.2,
            tick_at_entry=520.0,
            rvol_5m_at_entry=1.45,
            em_1d_dollars=10.40,
            target_t1_em_multiple=0.40,
            entry_delta=0.60 if direction == "CALL" else -0.52,
            entry_iv=0.24,
            exit_iv=0.22,
            entry_fill_mid=4.00,
            weighted_exit_mid=5.20 if pnl > 0 else 3.20,
            contracts=1,
            realized_pnl_usd=pnl,
            realized_pnl_pct=pnl / 400.0,
            risk_budget_usd=400.0,
            r_multiple=r_mult,
            time_to_t1_minutes=15.0 if pnl > 0 else None,
            mae_pct=-0.05,
            mfe_pct=0.35 if pnl > 0 else 0.02,
            exit_reason="T1+BE" if pnl > 0 else "TIME_STOP",
            vega_theta_efficiency=vte,
        )

    # Exact Vega/Theta efficiency formula verification
    calc_vte = compute_vega_theta_efficiency(
        direction="PUT",
        entry_delta=-0.52,
        spot_entry=686.40,
        spot_exit=682.95,
        contracts=2,
        realized_pnl_usd=366.0,
    )
    # Theoretical = 0.52 * 3.45 * 100 * 2 = 358.8 -> 366 / 358.8 = 1.02006
    assert calc_vte == pytest.approx(366.0 / (0.52 * 3.45 * 200.0), rel=1e-6)

    records = [_rec(i, vte=0.65) for i in range(1, 11)] + [
        _rec(
            11,
            direction="PUT",
            driver_tag="FIB_ONLY",
            pnl=-100.0,
            r_mult=-0.5,
            spot_exit=688.0,
            vte=None,
        )
    ]

    # Exact Expectancy check
    exp_stats = compute_expectancy(records)
    expected_usd = (10.0 / 11.0) * 120.0 - (1.0 / 11.0) * 100.0
    assert exp_stats.expectancy_usd == pytest.approx(expected_usd)

    # Rolling 10-trade Call efficiency < 0.80 triggers exact warning
    alert = evaluate_call_efficiency_alert(records)
    assert alert.triggered is True
    assert alert.rolling_avg_efficiency == pytest.approx(0.65)
    assert alert.warning_message == CALL_EFFICIENCY_WARNING_MSG

    # Persistence across JSON, CSV, and SQLite
    json_path = TelemetryStore.save_json(records, tmp_path / "telemetry.json")
    csv_path = TelemetryStore.save_csv(records, tmp_path / "telemetry.csv")
    db_path = tmp_path / "telemetry.db"
    TelemetryStore.save_sqlite(records, db_path)
    mem_conn = sqlite3.connect(":memory:")
    TelemetryStore.save_sqlite(records, mem_conn)

    assert len(TelemetryStore.load_json(json_path)) == 11
    assert len(TelemetryStore.load_csv(csv_path)) == 11
    assert len(TelemetryStore.load_sqlite(db_path)) == 11
    assert len(TelemetryStore.load_sqlite(mem_conn)) == 11
    mem_conn.close()

    ab_df = build_ab_comparison_table(records)
    assert set(ab_df["driver_tag"]) == {"AVWAP_LIQ_LVN", "FIB_ONLY"}


# ---------------------------------------------------------------------------
# Bonus Integration Tests: Causal VP, Fib Flag, Runner, CLI, HTML Report
# ---------------------------------------------------------------------------
def test_causal_volume_profile_80_pct_rule_and_dimmed_fib() -> None:
    d1 = date(2026, 12, 15)
    d2 = date(2026, 12, 16)
    bars = _make_rth_bars([d1, d2], base_price=684.0, step_per_bar=0.05)

    cutoff = _ts("2026-12-16 10:30:00")
    vp_causal = compute_volume_profile(bars, as_of_et=cutoff, start_date=d1, bar_minutes=5)

    mutated = bars.copy()
    future_mask = pd.DatetimeIndex(mutated.index).tz_convert(ET_TZ) >= cutoff
    mutated.loc[future_mask, ["open", "high", "low", "close"]] = 750.0
    mutated.loc[future_mask, "volume"] = 10_000_000.0
    vp_mut = compute_volume_profile(mutated, as_of_et=cutoff, start_date=d1, bar_minutes=5)

    assert vp_causal.poc == pytest.approx(vp_mut.poc)
    assert vp_causal.vah == pytest.approx(vp_mut.vah)
    assert vp_causal.val == pytest.approx(vp_mut.val)

    # 80% Rule requires open outside VA + 2 consecutive closed 30m bars inside VA
    sig_80 = evaluate_80_percent_rule(684.0, 688.0, 689.5, [687.5, 686.8])
    assert sig_80.active is True
    assert sig_80.direction == "PUT"
    assert sig_80.target_boundary == pytest.approx(684.0)

    cfg = InstitutionalOptionsConfig()
    spy_anchors = cfg.anchor_pivots["SPY"]
    # Disabled -> always False
    assert compute_fib_confluence((695.0,), spy_anchors, (695.0,), enabled=False) is False
    # Enabled -> True only when Fib extension aligns within +-0.15% of active structure
    fib_618 = spy_anchors.lower_high_C.price - 0.618 * (
        spy_anchors.macro_high_A.price - spy_anchors.climax_low_B.price
    )
    assert compute_fib_confluence((fib_618,), spy_anchors, (fib_618,), enabled=True) is True


def test_runner_cli_and_tearsheet_smoke(tmp_path: Path) -> None:
    dates = [
        date(2026, 12, 10) + timedelta(days=i)
        for i in range(7)
        if (date(2026, 12, 10) + timedelta(days=i)).weekday() < 5
    ]
    spy_5m = _make_rth_bars(dates, base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    qqq_5m = _make_rth_bars(dates, base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    vix_5m = _make_rth_bars(dates, base_price=21.5, step_per_bar=0.01, volume=0.0)

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    store = RthBarStore(data_dir, timeframe="5m", rth_only=False)
    store.save_symbol("SPY", spy_5m)
    store.save_symbol("QQQ", qqq_5m)
    store.save_symbol("$VIX_BC", vix_5m)

    cfg = InstitutionalOptionsConfig()
    cfg_path = cfg.to_json_file(tmp_path / "inst_cfg.json")
    reloaded = InstitutionalOptionsConfig.from_json_file(cfg_path)
    assert reloaded.account_equity == cfg.account_equity

    rc = cli_main(
        [
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(out_dir),
            "--config-json",
            str(cfg_path),
            "--sqlite-path",
            str(out_dir / "telemetry.db"),
            "--render-tearsheet",
        ]
    )
    assert rc == 0
    assert (out_dir / "telemetry_records.json").exists()
    assert (out_dir / "telemetry_records.csv").exists()
    assert (out_dir / "telemetry.db").exists()
    assert (out_dir / "backtest_tearsheet.png").exists()
    assert (out_dir / "backtest_report.html").exists()

    # M-1: Default InstitutionalShortDteRunner produces real trades and telemetry end-to-end.
    runner = InstitutionalShortDteRunner(cfg)
    res = runner.run({"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m)
    assert res.vix_vwap_mode == "TWAP_FALLBACK"
    assert res.portfolio.summary.trades > 0
    assert len(res.telemetry_records) == res.portfolio.summary.trades
    assert res.portfolio.summary.peak_concurrent_positions >= 1
    assert not res.ab_comparison.empty
    # L-3: entry_credit_debit uses per-share positive debit matching execution.py
    for tr in res.portfolio.trades:
        assert tr.entry_credit_debit is not None
        assert tr.entry_credit_debit > 0.0
        assert tr.entry_credit_debit == pytest.approx(tr.entry_fill_price)

    artifacts = res.to_artifacts()
    _, html_path = generate_tearsheets(tmp_path / "viz_ab", artifacts)
    html_text = html_path.read_text(encoding="utf-8")
    assert "A/B Strategy Telemetry Summary" in html_text
    assert res.telemetry_records[0].driver_tag in html_text


def test_c1_runner_lock_free_spread_stop_exemption_and_cashflow_reconciliation() -> None:
    """C-1: Runner Lock tracks short credit basis without false stops or double counting."""
    entry_ts = _ts("2026-12-16 10:05:00")
    exp = date(2026, 12, 18)
    pos = OpenOptionPosition(
        trade_id="RL_C1",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=entry_ts,
        dte_at_entry=2,
        right="P",
        long_strike=686.0,
        short_strike=682.0,
        expiration=exp,
        entry_fill_price=4.10,
        initial_contracts=4,
        remaining_contracts=1,
        chart_invalidation_level=692.0,
        t1_price=684.0,
        t2_price=681.0,
        t1_done=True,
        t2_done=True,
        breakeven_stop_active=True,
        runner_lock_active=True,
        locked_short_credit_per_share=4.25,
    )
    # Spread mid ($1.50) is below original entry ($4.10), but effective mark is $5.75 (free spread).
    stop_dec = evaluate_three_layer_stops(
        pos,
        as_of_et=_ts("2026-12-16 11:05:00"),
        current_mark_mid=1.50,
        current_bid=1.46,
        spot_5m_close=683.0,
        is_5m_bar_close=True,
    )
    assert stop_dec.triggered is False
    assert stop_dec.layer == "NONE"

    # Reconcile _finalize_position PnL:
    # T1 (2 @ 5.20) + T2 (1 @ 6.70) + Lock (1 @ 4.25) + Exit (1 @ 1.50)
    runner = InstitutionalShortDteRunner()
    sig = SetupSignal(
        symbol="SPY",
        timestamp_et=entry_ts,
        direction="PUT",
        setup_type="PUT_SETUP_B",
        reference_level_name="PDL",
        reference_level_price=686.0,
        chart_invalidation_level=692.0,
        signal_close=685.5,
        rvol_5m=1.5,
        reason="test",
    )
    ladder = TargetLadder(
        t1=684.0,
        t2=681.0,
        runner=678.0,
        t1_z_score=0.3,
        traverses_lvn=True,
        inside_hvn=False,
        driver_tag="AVWAP_LIQ_LVN",
        fib_confluence_flag=False,
    )
    gex = GexRegimeState(
        as_of_et=entry_ts,
        underlying="SPY",
        spot_price=685.5,
        per_strike=(),
        total_gex=-1e8,
        intraday_total_gex=-1e8,
        put_wall=680.0,
        call_wall=695.0,
        gamma_flip=688.0,
        regime="NEGATIVE_GEX",
        sizing_multiplier=1.0,
        used_vix_proxy=False,
    )
    act = _ActiveExecutionState(
        position=pos,
        signal=sig,
        ladder=ladder,
        gex_state=gex,
        vix_entry=22.0,
        tick_at_entry=-200.0,
        em_1d_dollars=8.0,
        entry_iv=0.25,
        entry_delta=-0.50,
        risk_budget_usd=1640.0,
        spot_entry=685.5,
        realized_cash_usd=(2.0 * 5.20 + 1.0 * 6.70) * 100.0,
        total_commission_usd=10.0,
        weighted_exit_num=2.0 * 5.20 + 1.0 * 6.70,
        weighted_exit_den=3,
        locked_short_credit=4.25 * 100.0,
    )
    tracker = SessionRiskTracker(start_of_day_equity=50_000.0)
    t_rec, tel_rec = runner._finalize_position(
        act,
        exit_ts_et=_ts("2026-12-16 14:00:00"),
        exit_price=1.50,
        exit_spot=683.0,
        exit_iv=0.24,
        vix_exit=22.0,
        exit_reason="EOD_EXIT",
        is_full_stop=False,
        risk_tracker=tracker,
    )
    expected_gross = (2.0 * 5.20 + 1.0 * 6.70 + 1.0 * 4.25 + 1.0 * 1.50 - 4.0 * 4.10) * 100.0
    # Final close of 1 spread adds 2 * 0.65 = 1.30 commission on top of 10.00
    expected_comm = 10.0 + 2.0 * runner.config.risk.commission_per_contract
    assert t_rec.gross_pnl == pytest.approx(expected_gross)
    assert t_rec.commission == pytest.approx(expected_comm)
    assert t_rec.net_pnl == pytest.approx(expected_gross - expected_comm)
    assert tel_rec.realized_pnl_usd == pytest.approx(expected_gross - expected_comm)


def test_c2_expiration_settlement_and_missing_quote_bs_reprice() -> None:
    """C-2: Missing quotes reprice via causal bs_price; expired OTM settles at 0.0 intrinsic."""
    as_of = _ts("2026-12-16 13:00:00")
    exp = date(2026, 12, 16)
    spread_pos = OpenOptionPosition(
        trade_id="EXP_MISS",
        symbol="SPY",
        vehicle="SPY",
        direction="CALL",
        entry_timestamp_et=_ts("2026-12-16 10:00:00"),
        dte_at_entry=0,
        right="C",
        long_strike=685.0,
        short_strike=690.0,
        expiration=exp,
        entry_fill_price=3.00,
        initial_contracts=1,
        remaining_contracts=1,
        chart_invalidation_level=680.0,
        t1_price=690.0,
        t2_price=694.0,
    )
    empty_chain = OptionChainSnapshot(
        as_of_et=as_of, underlying="SPY", spot_price=686.0, contracts=()
    )
    miss_mid, miss_bid, _ = _mark_position_quotes(
        spread_pos,
        empty_chain,
        as_of_et=as_of,
        spot_price=686.0,
        entry_iv=0.22,
    )
    # Never returns stale entry_fill_price (3.00)
    assert miss_mid != pytest.approx(3.00)
    assert 0.0 <= miss_bid <= miss_mid

    # Missing short leg still subtracts short-leg BS liability from long contract mid
    long_only_snap = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=688.0,
        contracts=(
            _make_contract(
                as_of_et=as_of,
                underlying="SPY",
                spot=688.0,
                expiration=exp,
                right="C",
                strike=685.0,
                bid=3.50,
                ask=3.54,
            ),
        ),
    )
    sp_mid, sp_bid, _ = _mark_position_quotes(
        spread_pos,
        long_only_snap,
        as_of_et=as_of,
        spot_price=688.0,
        entry_iv=0.22,
    )
    assert sp_mid < 3.52
    assert sp_bid < sp_mid

    # End-to-end 0-DTE expiration settlement at 16:00 ET for INDEX_CASH_SETTLED OTM PUT
    test_day = date(2026, 12, 14)
    spy_5m = _make_rth_bars([test_day], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    qqq_5m = _make_rth_bars([test_day], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    vix_5m = _make_rth_bars([test_day], base_price=21.5, step_per_bar=0.01, volume=0.0)

    class _ZeroDteOtmPort:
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
            strike = 682.0 if underlying == "SPY" else 620.0
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts,
                        underlying=underlying,
                        spot=spot_price,
                        expiration=test_day,
                        right="P",
                        strike=strike,
                        bid=1.99,
                        ask=2.01,
                        delta=-0.55,
                        oi=5000,
                    ),
                ),
            )

    tiers_hold = Layer3Config().contract_tiers.copy()
    z_tier = tiers_hold["0_DTE"]
    tiers_hold["0_DTE"] = type(z_tier)(
        name=z_tier.name,
        dte_min=z_tier.dte_min,
        dte_max=z_tier.dte_max,
        put_delta_min=z_tier.put_delta_min,
        put_delta_max=z_tier.put_delta_max,
        call_delta_min=z_tier.call_delta_min,
        call_delta_max=z_tier.call_delta_max,
        max_hold_minutes_put=600,
        max_hold_minutes_call=600,
    )
    cfg = InstitutionalOptionsConfig(
        execution_vehicle="INDEX_CASH_SETTLED",
        macro_catalysts_et=(),
        layer3=Layer3Config(default_dte_tier="0_DTE", contract_tiers=tiers_hold),
        risk=RiskLimitsConfig(
            put_hard_premium_stop_pct=-2.0,
            time_stop_max_dte=-1,
        ),
    )
    runner = InstitutionalShortDteRunner(cfg, chain_port=_ZeroDteOtmPort())
    res = runner.run({"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m)
    exp_trades = [t for t in res.portfolio.trades if t.exit_reason == "EXPIRATION_SETTLEMENT"]
    assert len(exp_trades) >= 1
    et = exp_trades[0]
    assert et.gross_pnl == pytest.approx(-et.entry_notional)
    assert et.net_pnl <= -et.entry_notional


def test_h3_default_anchors_invariant_to_future_bars() -> None:
    """H-3: _default_anchors_for never peeks past bar 0."""
    d1, d2 = date(2026, 12, 14), date(2026, 12, 15)
    df = _make_rth_bars([d1, d2], base_price=220.0, step_per_bar=0.10)
    anc_orig = _default_anchors_for("IWM", df)

    df_mut = df.copy()
    df_mut.iloc[1:, df_mut.columns.get_loc("high")] = 999.0
    df_mut.iloc[1:, df_mut.columns.get_loc("low")] = 10.0
    anc_mut = _default_anchors_for("IWM", df_mut)

    assert anc_orig == anc_mut
    assert anc_orig.macro_high_A.price == pytest.approx(220.0)
    assert anc_orig.climax_low_B.price == pytest.approx(220.0)


def test_h4_live_remaining_dte_flatten_and_pre_catalyst_dte() -> None:
    """H-4: Overnight 2-DTE ETF flattens at 15:30 ET on expiration day (remaining_dte == 0)."""
    pos = OpenOptionPosition(
        trade_id="H4_OVERNIGHT",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-14 10:05:00"),
        dte_at_entry=2,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 12, 16),
        entry_fill_price=3.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=695.0,
        t1_price=684.0,
        t2_price=680.0,
    )
    before_1530 = evaluate_three_layer_stops(
        pos,
        as_of_et=_ts("2026-12-16 15:25:00"),
        current_mark_mid=3.10,
        current_bid=3.08,
        execution_vehicle="ETF",
    )
    assert before_1530.triggered is False

    at_1530 = evaluate_three_layer_stops(
        pos,
        as_of_et=_ts("2026-12-16 15:30:00"),
        current_mark_mid=3.10,
        current_bid=3.08,
        execution_vehicle="ETF",
    )
    assert at_1530.triggered is True
    assert at_1530.layer == "EOD_0DTE_FLATTEN"

    # Pre-catalyst flatten uses live remaining_dte <= pre_catalyst_max_dte
    cfg_1 = RiskLimitsConfig(pre_catalyst_max_dte=1)
    cal = evaluate_calendar_gates(
        _ts("2026-12-16 15:45:00"),
        InstitutionalOptionsConfig(),
    )
    pos_2rem = OpenOptionPosition(
        trade_id="H4_CAT",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-15 10:05:00"),
        dte_at_entry=3,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 12, 18),
        entry_fill_price=3.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=695.0,
        t1_price=684.0,
        t2_price=680.0,
    )
    # remaining_dte=2 > pre_catalyst_max_dte=1 -> no flatten; default=2 -> flattens
    assert (
        evaluate_three_layer_stops(
            pos_2rem,
            as_of_et=_ts("2026-12-16 15:45:00"),
            current_mark_mid=3.10,
            current_bid=3.08,
            calendar_gate=cal,
            config=cfg_1,
        ).triggered
        is False
    )
    cat_hit = evaluate_three_layer_stops(
        pos_2rem,
        as_of_et=_ts("2026-12-16 15:45:00"),
        current_mark_mid=3.10,
        current_bid=3.08,
        calendar_gate=cal,
        config=RiskLimitsConfig(pre_catalyst_max_dte=2),
    )
    assert cat_hit.triggered is True
    assert cat_hit.layer == "PRE_CATALYST_FLATTEN"


def test_m2_m3_bounded_anti_chase_intrabar_hard_stop_and_peak_concurrent() -> None:
    """M-2 & M-3: Bounded 1m timeout, intrabar HARD_PREMIUM_STOP, and peak_concurrent == 2."""
    d_day = date(2026, 12, 15)
    spy_5m = _make_rth_bars([d_day], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    qqq_5m = _make_rth_bars([d_day], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    vix_5m = _make_rth_bars([d_day], base_price=21.5, step_per_bar=0.01, volume=0.0)

    # 1. Peak concurrent == 2 when SPY and QQQ both open positions simultaneously.
    cfg_concur = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        risk=RiskLimitsConfig(
            put_alloc_pct=0.015,
            put_hard_premium_stop_pct=-0.95,
            time_stop_max_dte=-1,
        ),
    )
    res_concur = InstitutionalShortDteRunner(cfg_concur).run(
        {"SPY": spy_5m, "QQQ": qqq_5m},
        vix_5m=vix_5m,
    )
    assert res_concur.portfolio.summary.trades >= 2
    assert res_concur.portfolio.summary.peak_concurrent_positions == 2

    # 2. Bounded 1m anti-chase: only a 1m bar at 15:00 ET exists -> earlier signals cancel.
    late_1m = _make_rth_bars(
        [d_day], base_price=689.0, step_per_bar=0.0, volume=30_000.0, timeframe_minutes=1
    )
    late_only = cast(
        pd.DataFrame,
        late_1m.loc[pd.DatetimeIndex(late_1m.index).time >= time(15, 0, 0)],
    )
    res_timeout = InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(account_equity=150_000.0)
    ).run(
        {"SPY": spy_5m, "QQQ": qqq_5m},
        bars_1m_by_symbol={"SPY": late_only},
        vix_5m=vix_5m,
    )
    timeout_rejs = [
        r for r in res_timeout.portfolio.rejected_trades if "ANTI_CHASE_TIMEOUT" in r.reject_reason
    ]
    assert len(timeout_rejs) > 0

    # 3. Intrabar HARD_PREMIUM_STOP on a 5m adverse high wick that closes back in profit.
    spy_entry_t = [t for t in res_concur.portfolio.trades if t.symbol == "SPY"][0].entry_time
    spy_wick = spy_5m.copy()
    wick_bar_idx = spy_entry_t
    spy_wick.loc[wick_bar_idx, "high"] = 708.0
    spy_wick.loc[wick_bar_idx, "close"] = float(spy_wick.loc[wick_bar_idx, "open"]) - 0.10
    spy_wick.loc[wick_bar_idx, "low"] = float(spy_wick.loc[wick_bar_idx, "close"]) - 0.10
    res_wick = InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            account_equity=150_000.0,
            primary_symbols=("SPY",),
            risk=RiskLimitsConfig(time_stop_max_dte=-1),
        )
    ).run({"SPY": spy_wick, "QQQ": qqq_5m}, vix_5m=vix_5m)
    hard_stops = [t for t in res_wick.portfolio.trades if t.exit_reason == "HARD_PREMIUM_STOP"]
    assert len(hard_stops) >= 1
    assert hard_stops[0].net_pnl < 0.0


def test_l4_day1_overnight_onh_onl_and_same_session_vix_rising() -> None:
    """L-4: Day-1 pre-market ONH/ONL works without prior RTH; VIX rising stays same-day."""
    # Day 1 pre-market bar at prior calendar evening (19:00 ET) + RTH 09:30..09:45
    ts_on = _ts("2026-12-15 19:00:00")
    ts_rth1 = _ts("2026-12-16 09:30:00")
    ts_rth2 = _ts("2026-12-16 09:35:00")
    df_day1 = pd.DataFrame(
        {
            "open": [689.0, 688.0, 687.5],
            "high": [691.5, 688.5, 688.0],
            "low": [684.2, 687.0, 686.8],
            "close": [688.5, 687.5, 687.0],
            "volume": [10_000.0, 100_000.0, 100_000.0],
        },
        index=pd.DatetimeIndex([ts_on, ts_rth1, ts_rth2]),
    )
    liq = compute_session_liquidity(df_day1, _ts("2026-12-16 09:40:00"), bar_minutes=5)
    assert liq.pdh is None
    assert liq.onh == pytest.approx(691.5)
    assert liq.onl == pytest.approx(684.2)

    # Same-session VIX check: Day 1 closes at 20.0; Day 2 opens at 25.0 and falls to 24.0 at bar 1.
    # On Day 2 bar 1 (only 2 bars today, falling intraday & below intraday VWAP), PUT must NOT fire.
    d1, d2 = date(2026, 12, 14), date(2026, 12, 15)
    spy_2d = _make_rth_bars([d1, d2], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    qqq_2d = _make_rth_bars([d1, d2], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    vix_2d = _make_rth_bars([d1, d2], base_price=20.0, step_per_bar=0.0, volume=0.0)
    d2_mask = pd.DatetimeIndex(vix_2d.index).date == d2
    d2_idx = vix_2d.index[d2_mask]
    # Day 2 opens high (25.0) and trends down so vix_close < vix_vwap and intraday falling
    for i, ts_v in enumerate(d2_idx):
        px = 25.0 - 0.3 * i
        vix_2d.loc[ts_v, ["open", "high", "low", "close"]] = [px, px + 0.05, px - 0.05, px]

    # Only run Day 2 by keeping Day 1 VIX history in vix_2d while SPY/QQQ start on Day 2
    spy_d2_early = cast(
        pd.DataFrame, spy_2d.loc[pd.DatetimeIndex(spy_2d.index).date == d2]
    ).iloc[:5]
    qqq_d2_early = cast(
        pd.DataFrame, qqq_2d.loc[pd.DatetimeIndex(qqq_2d.index).date == d2]
    ).iloc[:5]
    # Ensure evaluate_time_gate allows 09:40 ET by shifting prime_window_1_start_et temporarily
    cfg_vix = InstitutionalOptionsConfig(
        layer1=Layer1Config(),
        risk=RiskLimitsConfig(prime_window_1_start_et="09:35:00"),
    )
    spy_2bars = spy_d2_early.iloc[:2]
    qqq_2bars = qqq_d2_early.iloc[:2]
    res_vix = InstitutionalShortDteRunner(cfg_vix).run(
        {"SPY": spy_2bars, "QQQ": qqq_2bars},
        vix_5m=vix_2d,
    )
    assert res_vix.portfolio.summary.trades == 0


def test_preindexed_liquidity_and_incremental_vp_bit_identical_parity() -> None:
    """Pre-indexed liquidity + incremental VP match stateless oracles & Hide-the-Future."""
    d1 = date(2026, 12, 14)
    d2 = date(2026, 12, 15)
    d3 = date(2026, 12, 16)

    # Day 1 pre-market ONH/ONL bars + 3 RTH sessions with a gap-up and mid-day gap-fill on Day 2.
    pre_d1 = pd.DataFrame(
        [
            {
                "timestamp": _ts("2026-12-13 19:00:00"),
                "open": 688.0,
                "high": 692.25,
                "low": 684.50,
                "close": 689.0,
                "volume": 5_000.0,
            },
            {
                "timestamp": _ts("2026-12-14 08:15:00"),
                "open": 689.0,
                "high": 691.00,
                "low": 686.00,
                "close": 688.5,
                "volume": 8_000.0,
            },
        ]
    ).set_index("timestamp")
    rth_d1 = _make_rth_bars([d1], base_price=688.0, step_per_bar=0.02, volume=100_000.0)
    d1_close = float(rth_d1["close"].iloc[-1])

    # Day 2 gaps up by > 0.5% above d1_close, then trades down through d1_close on bar 10 (10:20).
    rth_d2 = _make_rth_bars([d2], base_price=d1_close + 4.0, step_per_bar=-0.04, volume=120_000.0)
    for b_i in range(10, 20):
        idx_b = rth_d2.index[b_i]
        rth_d2.loc[idx_b, "low"] = d1_close - 0.50
        rth_d2.loc[idx_b, "close"] = d1_close - 0.10

    rth_d3 = _make_rth_bars([d3], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    df_all = pd.concat([pre_d1, rth_d1, rth_d2, rth_d3]).sort_index()

    gap_min_pct = 0.0025
    liq_inv = _preindex_session_liquidity(df_all, gap_min_pct=gap_min_pct)
    inc_vp = IncrementalVolumeProfile(bucket_size=0.25)
    anchor_start = d1

    cur_sess: str | None = None
    min_low = 0.0
    max_high = 0.0
    saw_gap_unfilled = False
    saw_gap_filled = False
    saw_orb_locked = False
    saw_orb_unlocked = False
    saw_ib_locked = False
    saw_ib_unlocked = False

    et_idx = pd.DatetimeIndex(df_all.index)
    for i, ts_val in enumerate(et_idx):
        bar_ts = cast(pd.Timestamp, ts_val)
        if not (time(9, 30, 0) <= bar_ts.time() < time(16, 0, 0)):
            continue
        bar_close_et = to_et_timestamp(cast(pd.Timestamp, bar_ts + pd.Timedelta(minutes=5)))
        sess_str = bar_ts.date().isoformat()
        hi = float(df_all["high"].iloc[i])
        lo = float(df_all["low"].iloc[i])
        cl = float(df_all["close"].iloc[i])
        vol = float(df_all["volume"].iloc[i])

        if sess_str != cur_sess:
            cur_sess = sess_str
            min_low = lo
            max_high = hi
        else:
            min_low = min(min_low, lo)
            max_high = max(max_high, hi)

        if bar_ts.date() >= anchor_start:
            inc_vp.add_bar(hi, lo, cl, vol)

        fast_liq = _build_causal_liquidity(
            liq_inv[bar_ts.date()],
            bar_close_et,
            today_min_low=min_low,
            today_max_high=max_high,
        )
        oracle_liq = compute_session_liquidity(
            df_all, bar_close_et, bar_minutes=5, gap_min_pct=gap_min_pct
        )
        assert fast_liq == oracle_liq

        if bar_ts.date() == d1 and bar_close_et.time() < time(9, 45, 0):
            assert fast_liq.pdh is None
            assert fast_liq.onh == pytest.approx(692.25)
            assert fast_liq.onl == pytest.approx(684.50)
            assert fast_liq.orh_15 is None
            saw_orb_locked = True
        if bar_ts.date() == d1 and bar_close_et.time() == time(9, 45, 0):
            assert fast_liq.orh_15 is not None
            saw_orb_unlocked = True
        if bar_ts.date() == d1 and bar_close_et.time() < time(10, 30, 0):
            assert fast_liq.ibh_60 is None
            saw_ib_locked = True
        if bar_ts.date() == d1 and bar_close_et.time() == time(10, 30, 0):
            assert fast_liq.ibh_60 is not None
            saw_ib_unlocked = True
        if bar_ts.date() == d2 and fast_liq.unfilled_gap_zones:
            if not fast_liq.unfilled_gap_zones[0].filled:
                saw_gap_unfilled = True
            else:
                saw_gap_filled = True

        # Check VP parity across session transitions and sampled intraday checkpoints.
        if i % 13 == 0 or bar_ts.time() in (time(9, 30, 0), time(10, 25, 0), time(15, 55, 0)):
            fast_vp = inc_vp.snapshot()
            oracle_vp = compute_volume_profile(
                df_all,
                bucket_size=0.25,
                as_of_et=bar_close_et,
                start_date=anchor_start,
                bar_minutes=5,
            )
            assert fast_vp == oracle_vp

    assert saw_orb_locked and saw_orb_unlocked
    assert saw_ib_locked and saw_ib_unlocked
    assert saw_gap_unfilled and saw_gap_filled

    # Hide-the-Future invariance on full runner across d1..d2 vs violently corrupted d3.
    spy_full = pd.concat(
        [
            _make_rth_bars([d1, d2], base_price=690.0, step_per_bar=-0.03, volume=150_000.0),
            _make_rth_bars([d3], base_price=690.0, step_per_bar=-0.03, volume=150_000.0),
        ]
    )
    qqq_full = pd.concat(
        [
            _make_rth_bars([d1, d2], base_price=626.0, step_per_bar=-0.03, volume=140_000.0),
            _make_rth_bars([d3], base_price=626.0, step_per_bar=-0.03, volume=140_000.0),
        ]
    )
    vix_full = _make_rth_bars([d1, d2, d3], base_price=21.5, step_per_bar=0.01, volume=0.0)

    spy_corrupt = spy_full.copy()
    qqq_corrupt = qqq_full.copy()
    d3_mask_s = pd.DatetimeIndex(spy_corrupt.index).date > d2
    d3_mask_q = pd.DatetimeIndex(qqq_corrupt.index).date > d2
    for col in ("open", "high", "low", "close"):
        spy_corrupt.loc[d3_mask_s, col] = spy_corrupt.loc[d3_mask_s, col] * 10.0
        qqq_corrupt.loc[d3_mask_q, col] = qqq_corrupt.loc[d3_mask_q, col] * 10.0
    spy_corrupt.loc[d3_mask_s, "volume"] = spy_corrupt.loc[d3_mask_s, "volume"] * 100.0
    qqq_corrupt.loc[d3_mask_q, "volume"] = qqq_corrupt.loc[d3_mask_q, "volume"] * 100.0

    cfg = InstitutionalOptionsConfig(account_equity=150_000.0)
    res_clean = InstitutionalShortDteRunner(cfg).run(
        {"SPY": spy_full, "QQQ": qqq_full}, vix_5m=vix_full
    )
    res_corrupt = InstitutionalShortDteRunner(cfg).run(
        {"SPY": spy_corrupt, "QQQ": qqq_corrupt}, vix_5m=vix_full
    )
    cutoff_ts = _ts("2026-12-15 16:00:00")
    clean_pre = [t for t in res_clean.portfolio.trades if t.entry_time <= cutoff_ts]
    corrupt_pre = [t for t in res_corrupt.portfolio.trades if t.entry_time <= cutoff_ts]
    assert len(clean_pre) > 0
    assert clean_pre == corrupt_pre

    # M-1: Odd-k_min zero-range midpoint doji bars match compute_volume_profile() bit-identically.
    for bs, base_p, doji_p in ((0.50, 100.50, 100.75), (0.25, 100.25, 100.375)):
        df_doji = pd.DataFrame(
            [
                {
                    "timestamp": _ts("2026-12-14 09:30:00"),
                    "open": base_p,
                    "high": base_p,
                    "low": base_p,
                    "close": base_p,
                    "volume": 1000.0,
                },
                {
                    "timestamp": _ts("2026-12-14 09:35:00"),
                    "open": doji_p,
                    "high": doji_p,
                    "low": doji_p,
                    "close": doji_p,
                    "volume": 2000.0,
                },
            ]
        ).set_index("timestamp")
        inc_doji = IncrementalVolumeProfile(bucket_size=bs)
        for hi_v, lo_v, cl_v, vol_v in zip(
            df_doji["high"],
            df_doji["low"],
            df_doji["close"],
            df_doji["volume"],
            strict=True,
        ):
            inc_doji.add_bar(float(hi_v), float(lo_v), float(cl_v), float(vol_v))
        fast_doji = inc_doji.snapshot()
        oracle_doji = compute_volume_profile(
            df_doji,
            bucket_size=bs,
            as_of_et=_ts("2026-12-14 09:40:00"),
            start_date=date(2026, 12, 14),
            bar_minutes=5,
        )
        assert fast_doji.buckets == oracle_doji.buckets
        assert fast_doji.volumes == oracle_doji.volumes
        assert fast_doji.poc == oracle_doji.poc
        assert fast_doji.vah == oracle_doji.vah
        assert fast_doji.val == oracle_doji.val


def test_nl1_chart_stop_on_scaled_or_locked_runner_not_full_stop() -> None:
    """N-L1: CHART_STOP after T1 scale or zero-risk runner lock is not a full stop."""
    cfg_risk = RiskLimitsConfig(global_max_consecutive_stops=2, call_max_stops_per_day=1)

    # 1. T1-scaled PUT runner reversing through chart invalidation -> is_full_stop=False
    pos_t1 = OpenOptionPosition(
        trade_id="NL1_T1",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-15 10:00:00"),
        dte_at_entry=2,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 12, 17),
        entry_fill_price=3.00,
        initial_contracts=4,
        remaining_contracts=2,
        chart_invalidation_level=690.0,
        t1_price=684.0,
        t2_price=680.0,
        t1_done=True,
        breakeven_stop_active=True,
    )
    dec_t1 = evaluate_three_layer_stops(
        pos_t1,
        as_of_et=_ts("2026-12-15 10:35:00"),
        current_mark_mid=3.20,
        current_bid=3.18,
        spot_5m_close=690.50,
        is_5m_bar_close=True,
        config=cfg_risk,
    )
    assert dec_t1.triggered is True
    assert dec_t1.layer == "CHART_STOP"
    assert dec_t1.is_full_stop is False

    # 2. Zero-risk locked CALL runner breaching chart invalidation -> is_full_stop=False
    pos_locked = OpenOptionPosition(
        trade_id="NL1_LOCK",
        symbol="SPY",
        vehicle="SPY",
        direction="CALL",
        entry_timestamp_et=_ts("2026-12-15 10:00:00"),
        dte_at_entry=2,
        right="C",
        long_strike=688.0,
        short_strike=692.0,
        expiration=date(2026, 12, 17),
        entry_fill_price=2.00,
        initial_contracts=4,
        remaining_contracts=1,
        chart_invalidation_level=686.0,
        t1_price=692.0,
        t2_price=696.0,
        t1_done=False,
        runner_lock_active=True,
        locked_short_credit_per_share=2.05,
    )
    dec_locked = evaluate_three_layer_stops(
        pos_locked,
        as_of_et=_ts("2026-12-15 10:40:00"),
        current_mark_mid=0.50,
        current_bid=0.48,
        spot_5m_close=685.50,
        is_5m_bar_close=True,
        config=cfg_risk,
    )
    assert dec_locked.triggered is True
    assert dec_locked.layer == "CHART_STOP"
    assert dec_locked.is_full_stop is False

    # 3. After 1 prior full stop, closing a scaled/locked runner via CHART_STOP
    # does NOT trip GLOBAL_LOCKOUT.
    tracker = SessionRiskTracker(start_of_day_equity=100_000.0, config=cfg_risk)
    tracker.record_trade_close(direction="PUT", realized_pnl_usd=-300.0, is_full_stop=True)
    assert tracker.consecutive_full_stops == 1
    tracker.record_trade_close(
        direction="PUT", realized_pnl_usd=-25.0, is_full_stop=dec_t1.is_full_stop
    )
    assert tracker.consecutive_full_stops == 1
    ok, reason = tracker.can_open_trade("PUT")
    assert ok is True, reason

    # 4. Unscaled, unlocked position hitting CHART_STOP still counts as full stop.
    pos_unscaled = OpenOptionPosition(
        trade_id="NL1_RAW",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-15 10:00:00"),
        dte_at_entry=2,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 12, 17),
        entry_fill_price=3.00,
        initial_contracts=4,
        remaining_contracts=4,
        chart_invalidation_level=690.0,
        t1_price=684.0,
        t2_price=680.0,
    )
    dec_raw = evaluate_three_layer_stops(
        pos_unscaled,
        as_of_et=_ts("2026-12-15 10:20:00"),
        current_mark_mid=2.60,
        current_bid=2.58,
        spot_5m_close=690.50,
        is_5m_bar_close=True,
        config=cfg_risk,
    )
    assert dec_raw.triggered is True
    assert dec_raw.layer == "CHART_STOP"
    assert dec_raw.is_full_stop is True


def test_cli_missing_vix_warning_and_5m_tick_fallback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI warns on missing VIX and falls back to 5m TICK when --data-1m-dir is omitted."""
    d_day = date(2026, 12, 15)
    spy_5m = _make_rth_bars([d_day], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    qqq_5m = _make_rth_bars([d_day], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    tick_5m = _make_rth_bars([d_day], base_price=350.0, step_per_bar=2.0, volume=0.0)

    data_dir = tmp_path / "data_5m"
    out_dir = tmp_path / "out_cli"
    store = RthBarStore(data_dir, timeframe="5m", rth_only=False)
    store.save_symbol("SPY", spy_5m)
    store.save_symbol("QQQ", qqq_5m)
    store.save_symbol("$TICK", tick_5m)

    rc = cli_main(
        [
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "WARNING: VIX bars missing for --vix-symbol '$VIX_BC'" in captured
    assert "--vix-symbol '$VIX'" in captured
    assert "--vix-symbol '$VIX.X'" in captured
    assert "--vix-symbol VIXY" in captured
    assert "using 5m TICK fallback" in captured
    assert "[short-dte] progress: 1/1 sessions complete" in captured


def test_h1_globex_sunday_bars_do_not_wipe_monday_prior_vp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H-1: Sunday evening Globex bars must not wipe Monday's prior_vp."""
    friday = date(2026, 12, 11)
    monday = date(2026, 12, 14)

    fri_spy = _make_rth_bars([friday], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    fri_qqq = _make_rth_bars([friday], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    mon_spy = _make_rth_bars([monday], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    mon_qqq = _make_rth_bars([monday], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    sun_globex_spy = pd.DataFrame(
        [
            {
                "timestamp": _ts("2026-12-13 19:00:00"),
                "open": 689.0,
                "high": 689.5,
                "low": 688.5,
                "close": 689.2,
                "volume": 5_000.0,
            }
        ]
    ).set_index("timestamp")
    sun_globex_qqq = pd.DataFrame(
        [
            {
                "timestamp": _ts("2026-12-13 19:00:00"),
                "open": 625.0,
                "high": 625.5,
                "low": 624.5,
                "close": 625.2,
                "volume": 4_000.0,
            }
        ]
    ).set_index("timestamp")

    spy_all = pd.concat([fri_spy, sun_globex_spy, mon_spy]).sort_index()
    qqq_all = pd.concat([fri_qqq, sun_globex_qqq, mon_qqq]).sort_index()
    vix_all = _make_rth_bars([friday, monday], base_price=21.5, step_per_bar=0.01, volume=0.0)

    expected_fri_spy_vp = compute_volume_profile(
        fri_spy,
        bucket_size=InstitutionalOptionsConfig().layer3.vp_bucket_size,
        bar_minutes=5,
    )
    expected_fri_qqq_vp = compute_volume_profile(
        fri_qqq,
        bucket_size=InstitutionalOptionsConfig().layer3.vp_bucket_size,
        bar_minutes=5,
    )
    assert expected_fri_spy_vp.total_volume > 0.0
    assert expected_fri_qqq_vp.total_volume > 0.0

    captured_vps: list[tuple[date, VolumeProfile]] = []
    orig_compute_vp = runner_mod.compute_volume_profile

    def _spy_compute_vp(
        df: pd.DataFrame,
        *args: Any,
        **kwargs: Any,
    ) -> VolumeProfile:
        vp = orig_compute_vp(df, *args, **kwargs)
        if not df.empty:
            first_d = pd.DatetimeIndex(df.index).date[0]
            captured_vps.append((first_d, vp))
        return vp

    monkeypatch.setattr(runner_mod, "compute_volume_profile", _spy_compute_vp)

    cfg = InstitutionalOptionsConfig(account_equity=150_000.0)
    InstitutionalShortDteRunner(cfg).run(
        {"SPY": spy_all, "QQQ": qqq_all}, vix_5m=vix_all
    )

    # Every non-empty prior_vp lookup during Monday must be from Friday RTH, never Sunday.
    assert any(d == friday for d, _ in captured_vps)
    assert all(d != date(2026, 12, 13) for d, _ in captured_vps)
    fri_vps = [vp for d, vp in captured_vps if d == friday]
    assert len(fri_vps) >= 2
    spy_fri_vps = [vp for vp in fri_vps if vp.poc >= 650.0]
    qqq_fri_vps = [vp for vp in fri_vps if vp.poc < 650.0]
    assert spy_fri_vps and qqq_fri_vps
    for actual_vp, expected_vp in (
        (spy_fri_vps[0], expected_fri_spy_vp),
        (qqq_fri_vps[0], expected_fri_qqq_vp),
    ):
        assert actual_vp.total_volume > 0.0
        assert actual_vp.poc == expected_vp.poc
        assert actual_vp.vah == expected_vp.vah
        assert actual_vp.val == expected_vp.val


def test_configurable_profitability_levers_json_roundtrip_and_gates() -> None:
    """New Layer1/Layer2/Risk levers round-trip JSON with exact types and enforce gates."""
    default_cfg = InstitutionalOptionsConfig()
    assert default_cfg.layer1.block_positive_gex_entries is False
    assert default_cfg.layer1.min_vix_entry is None
    assert default_cfg.layer1.max_vix_entry is None
    assert default_cfg.layer2.put_setup_a_min_rvol == 0.0
    assert default_cfg.risk.allow_selective_trend_window is True
    assert default_cfg.risk.single_contract_t1_trail_be is False

    custom_cfg = InstitutionalOptionsConfig(
        layer1=Layer1Config(
            block_positive_gex_entries=True,
            min_vix_entry=14.5,
            max_vix_entry=32.0,
        ),
        layer2=Layer2Config(put_setup_a_min_rvol=1.35),
        risk=RiskLimitsConfig(
            allow_selective_trend_window=False,
            single_contract_t1_trail_be=True,
        ),
    )
    reloaded = InstitutionalOptionsConfig.from_json(custom_cfg.to_json())
    assert reloaded.layer1.block_positive_gex_entries is True
    assert type(reloaded.layer1.block_positive_gex_entries) is bool
    assert reloaded.layer1.min_vix_entry == pytest.approx(14.5)
    assert reloaded.layer1.max_vix_entry == pytest.approx(32.0)
    assert reloaded.layer2.put_setup_a_min_rvol == pytest.approx(1.35)
    assert reloaded.risk.allow_selective_trend_window is False
    assert type(reloaded.risk.allow_selective_trend_window) is bool
    assert reloaded.risk.single_contract_t1_trail_be is True
    assert type(reloaded.risk.single_contract_t1_trail_be) is bool

    # Selective trend time gate toggle
    sel_ts = _ts("2026-12-10 11:00:00")
    assert (
        evaluate_time_gate(
            sel_ts,
            dte_calendar=1,
            is_a_plus_lvn_avwap=True,
            config=RiskLimitsConfig(allow_selective_trend_window=True),
        ).entries_allowed
        is True
    )
    blocked_gate = evaluate_time_gate(
        sel_ts,
        dte_calendar=1,
        is_a_plus_lvn_avwap=True,
        config=RiskLimitsConfig(allow_selective_trend_window=False),
    )
    assert blocked_gate.entries_allowed is False
    assert "SELECTIVE_TREND_BLOCKED" in blocked_gate.reason

    # put_setup_a_min_rvol gate on PUT_SETUP_A
    ctx_low_rvol = ClosedBarContext(
        symbol="SPY",
        bar_timestamp_et=_ts("2026-12-10 09:50:00"),
        is_closed_bar=True,
        open_5m=600.2,
        high_5m=600.5,
        low_5m=599.2,
        close_5m=599.4,
        volume_5m=100_000.0,
        prev_open_5m=599.5,
        prev_high_5m=600.4,
        prev_low_5m=599.4,
        prev_close_5m=600.1,
        rvol_5m=0.90,
        intraday_vwap=600.4,
        vwap_plus1=601.0,
        vwap_minus1=599.8,
        vwap_plus2=602.0,
        vwap_minus2=598.0,
        liquidity=SessionLiquidityLevels(
            as_of_et=_ts("2026-12-10 09:50:00"),
            session_date="2026-12-10",
            pdh=601.5,
            pdl=597.0,
            pdc=600.0,
            onh=None,
            onl=None,
            orh_15=601.0,
            orl_15=599.0,
            or_mid=600.0,
            ibh_60=None,
            ibl_60=None,
            unfilled_gap_zones=(),
        ),
        paired_spot=520.0,
        paired_vwap=520.5,
        vix_close=21.0,
        vix_vwap=20.5,
        vix_rising_2bars=False,
    )
    default_sigs = SetupStateMachine().evaluate_bar(ctx_low_rvol)
    assert any(s.setup_type == "PUT_SETUP_A" for s in default_sigs)
    strict_sm = SetupStateMachine(config=Layer2Config(put_setup_a_min_rvol=1.20))
    assert not any(s.setup_type == "PUT_SETUP_A" for s in strict_sm.evaluate_bar(ctx_low_rvol))


def test_layer1_entry_gates_block_positive_gex_and_vix_bounds() -> None:
    """block_positive_gex_entries, min_vix_entry, and max_vix_entry emit expected rejections."""
    d_day = date(2026, 12, 15)
    spy = _make_rth_bars([d_day], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    qqq = _make_rth_bars([d_day], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)

    # VIX=14.0 -> below vix_positive_gex_threshold=16.0 -> POSITIVE_GEX (rising 0.01/bar)
    vix_low = _make_rth_bars([d_day], base_price=14.0, step_per_bar=0.01, volume=0.0)
    cfg_gex = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        layer1=Layer1Config(block_positive_gex_entries=True),
    )
    res_gex = InstitutionalShortDteRunner(cfg_gex).run({"SPY": spy, "QQQ": qqq}, vix_5m=vix_low)
    assert any(r.reject_reason == "POSITIVE_GEX_BLOCKED" for r in res_gex.portfolio.rejected_trades)
    assert all(
        t.gex_regime not in ("POSITIVE_GEX", "POSITIVE_GEX_PROXY")
        for t in res_gex.telemetry_records
    )

    cfg_min_vix = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        layer1=Layer1Config(min_vix_entry=18.0),
    )
    res_min = InstitutionalShortDteRunner(cfg_min_vix).run(
        {"SPY": spy, "QQQ": qqq}, vix_5m=vix_low
    )
    assert res_min.portfolio.summary.trades == 0
    assert any(r.reject_reason == "VIX_BELOW_MIN" for r in res_min.portfolio.rejected_trades)

    vix_high = _make_rth_bars([d_day], base_price=35.0, step_per_bar=0.01, volume=0.0)
    cfg_max_vix = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        layer1=Layer1Config(max_vix_entry=28.0),
    )
    res_max = InstitutionalShortDteRunner(cfg_max_vix).run(
        {"SPY": spy, "QQQ": qqq}, vix_5m=vix_high
    )
    assert res_max.portfolio.summary.trades == 0
    assert any(r.reject_reason == "VIX_ABOVE_MAX" for r in res_max.portfolio.rejected_trades)


def test_single_contract_t1_trail_be_unit_and_runner_accounting() -> None:
    """1-contract T1 trail-to-BE closes 0 contracts, charges 0 T1 commission, and trails to BE."""
    pos = OpenOptionPosition(
        trade_id="20261210-SPY-001",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-10 09:50:00"),
        dte_at_entry=1,
        right="P",
        long_strike=685.0,
        short_strike=None,
        expiration=date(2026, 12, 11),
        entry_fill_price=2.00,
        initial_contracts=1,
        remaining_contracts=1,
        chart_invalidation_level=692.0,
        t1_price=684.0,
        t2_price=680.0,
    )
    # Default behavior closes 1 contract at T1.
    default_act = evaluate_profit_scaling(
        pos, current_mark_mid=2.60, spot_price=685.0, config=RiskLimitsConfig()
    )
    assert default_act is not None
    assert default_act.contracts_to_close == 1

    # With single_contract_t1_trail_be=True: closes 0 contracts, arms breakeven stop.
    trail_cfg = RiskLimitsConfig(single_contract_t1_trail_be=True, commission_per_contract=0.65)
    trail_act = evaluate_profit_scaling(
        pos, current_mark_mid=2.60, spot_price=685.0, config=trail_cfg
    )
    assert trail_act is not None
    assert trail_act.tranche == "T1"
    assert trail_act.contracts_to_close == 0
    assert trail_act.move_stop_to_breakeven is True

    # Runner accounting check: simulate T1_BE followed by BREAKEVEN_STOP exit (0 phantom T1 comm).
    pos.t1_done = True
    pos.breakeven_stop_active = True
    act_state = _ActiveExecutionState(
        position=pos,
        signal=SetupSignal(
            symbol="SPY",
            timestamp_et=_ts("2026-12-10 09:50:00"),
            direction="PUT",
            setup_type="PUT_SETUP_A",
            reference_level_name="Intraday_VWAP",
            reference_level_price=690.0,
            chart_invalidation_level=692.0,
            signal_close=689.5,
            rvol_5m=1.5,
            reason="Test",
        ),
        ladder=TargetLadder(
            t1=684.0,
            t2=680.0,
            runner=675.0,
            t1_z_score=0.5,
            traverses_lvn=True,
            inside_hvn=False,
            driver_tag="AVWAP_LIQ_LVN",
            fib_confluence_flag=False,
        ),
        gex_state=GexRegimeState(
            as_of_et=_ts("2026-12-10 09:50:00"),
            underlying="SPY",
            spot_price=689.5,
            per_strike=(),
            total_gex=0.0,
            intraday_total_gex=0.0,
            put_wall=None,
            call_wall=None,
            gamma_flip=None,
            regime="NEGATIVE_GEX",
            sizing_multiplier=1.0,
            used_vix_proxy=True,
        ),
        vix_entry=21.0,
        tick_at_entry=0.0,
        em_1d_dollars=5.0,
        entry_iv=0.20,
        entry_delta=-0.45,
        risk_budget_usd=200.0,
        spot_entry=689.5,
        total_commission_usd=0.65,  # entry only (1 contract)
        time_to_t1_minutes=15.0,
        tranche_events=["T1_BE"],
    )
    runner = InstitutionalShortDteRunner(InstitutionalOptionsConfig(risk=trail_cfg))
    tracker = SessionRiskTracker(start_of_day_equity=50_000.0, config=trail_cfg)
    t_rec, _ = runner._finalize_position(
        act_state,
        exit_ts_et=_ts("2026-12-10 10:30:00"),
        exit_price=2.00,
        exit_spot=689.5,
        exit_iv=0.20,
        vix_exit=21.0,
        exit_reason="BREAKEVEN_STOP",
        is_full_stop=False,
        risk_tracker=tracker,
    )
    # Exact 2 legs total (1 entry + 1 exit) = $1.30 commission, $0 gross P&L -> -$1.30 net P&L.
    assert t_rec.commission == pytest.approx(1.30)
    assert t_rec.gross_pnl == pytest.approx(0.0)
    assert t_rec.net_pnl == pytest.approx(-1.30)
    assert t_rec.exit_reason == "T1_BE+BREAKEVEN_STOP"
    assert t_rec.scale1_hit is True

    # End-to-end runner verification with 1-contract sizing and sharp drop after 15:00 ET.
    d_day = date(2026, 12, 15)
    spy_drop = _make_rth_bars([d_day], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    qqq_drop = _make_rth_bars([d_day], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    vix_rise = _make_rth_bars([d_day], base_price=21.5, step_per_bar=0.01, volume=0.0)
    drop_mask = spy_drop.index >= _ts("2026-12-15 15:00:00")
    spy_drop.loc[drop_mask, ["open", "high", "low", "close"]] -= 4.0

    cfg_default_1ct = InstitutionalOptionsConfig(
        account_equity=55_000.0,
        primary_symbols=("SPY",),
        risk=RiskLimitsConfig(
            put_alloc_pct=0.015,
            time_stop_max_dte=-1,
            single_contract_t1_trail_be=False,
        ),
    )
    res_def_1ct = InstitutionalShortDteRunner(cfg_default_1ct).run(
        {"SPY": spy_drop, "QQQ": qqq_drop}, vix_5m=vix_rise
    )
    one_ct_def = [t for t in res_def_1ct.portfolio.trades if t.contracts == 1]
    assert one_ct_def and one_ct_def[0].exit_reason == "T1+TARGET_COMPLETE"
    assert one_ct_def[0].commission == pytest.approx(1.30)

    cfg_trail_1ct = InstitutionalOptionsConfig(
        account_equity=55_000.0,
        primary_symbols=("SPY",),
        risk=RiskLimitsConfig(
            put_alloc_pct=0.015,
            time_stop_max_dte=-1,
            single_contract_t1_trail_be=True,
        ),
    )
    res_trail_1ct = InstitutionalShortDteRunner(cfg_trail_1ct).run(
        {"SPY": spy_drop, "QQQ": qqq_drop}, vix_5m=vix_rise
    )
    t1_be_trades = [
        t for t in res_trail_1ct.portfolio.trades if t.contracts == 1 and "T1_BE+" in t.exit_reason
    ]
    assert len(t1_be_trades) >= 1
    tr_1ct = t1_be_trades[0]
    tel_1ct = next(
        r for r in res_trail_1ct.telemetry_records if r.exit_reason == tr_1ct.exit_reason
    )
    assert tr_1ct.scale1_hit is True
    assert tel_1ct.time_to_t1_minutes is not None
    expected_comm = 2.60 if "RUNNER_LOCK" in tr_1ct.exit_reason else 1.30
    assert tr_1ct.commission == pytest.approx(expected_comm)
    assert tr_1ct.gross_pnl - tr_1ct.commission == pytest.approx(tr_1ct.net_pnl)


def test_causal_start_end_date_windowing_hide_the_future_and_warmup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windowing [start_date, end_date] is strictly causal and warms up prior_vp."""
    d_warm = date(2026, 12, 10)
    d_in = date(2026, 12, 11)
    d_future = date(2026, 12, 14)

    spy = _make_rth_bars(
        [d_warm, d_in, d_future], base_price=690.0, step_per_bar=-0.03, volume=150_000.0
    )
    qqq = _make_rth_bars(
        [d_warm, d_in, d_future], base_price=626.0, step_per_bar=-0.03, volume=140_000.0
    )
    vix = _make_rth_bars([d_warm, d_in, d_future], base_price=21.5, step_per_bar=0.01, volume=0.0)

    # Corrupt all bars strictly after end_date (d_in) in a cloned universe.
    future_mask = pd.DatetimeIndex(spy.index).date > d_in
    spy_corrupt = spy.copy()
    qqq_corrupt = qqq.copy()
    vix_corrupt = vix.copy()
    for df_c in (spy_corrupt, qqq_corrupt, vix_corrupt):
        df_c.loc[future_mask, ["open", "high", "low", "close"]] = 99999.0
        df_c.loc[future_mask, "volume"] = 999_999_999.0

    captured_prior_vp_dates: list[date] = []
    orig_compute_vp = runner_mod.compute_volume_profile

    def _spy_vp(df: pd.DataFrame, *args: Any, **kwargs: Any) -> VolumeProfile:
        if not df.empty:
            captured_prior_vp_dates.append(pd.DatetimeIndex(df.index).date[0])
        return orig_compute_vp(df, *args, **kwargs)

    monkeypatch.setattr(runner_mod, "compute_volume_profile", _spy_vp)

    cfg = InstitutionalOptionsConfig(account_equity=150_000.0)
    res_clean = InstitutionalShortDteRunner(cfg).run(
        {"SPY": spy, "QQQ": qqq},
        vix_5m=vix,
        start_date=d_in.isoformat(),
        end_date=d_in.isoformat(),
    )
    res_corrupt = InstitutionalShortDteRunner(cfg).run(
        {"SPY": spy_corrupt, "QQQ": qqq_corrupt},
        vix_5m=vix_corrupt,
        start_date=d_in.isoformat(),
        end_date=d_in.isoformat(),
    )

    # Active window contains strictly [d_in], while warmup d_warm seeded prior_vp.
    assert res_clean.portfolio.equity_curve["session_date"].tolist() == [d_in.isoformat()]
    assert d_warm in captured_prior_vp_dates
    assert d_future not in captured_prior_vp_dates

    # Hide-the-Future invariance: post-end_date corruption produces bit-identical results.
    assert res_clean.portfolio.summary == res_corrupt.portfolio.summary
    assert res_clean.portfolio.trades == res_corrupt.portfolio.trades
    assert res_clean.portfolio.rejected_trades == res_corrupt.portfolio.rejected_trades
    pd.testing.assert_frame_equal(
        res_clean.portfolio.equity_curve, res_corrupt.portfolio.equity_curve
    )

    # Invalid range raises ValueError.
    with pytest.raises(ValueError, match="start_date"):
        InstitutionalShortDteRunner(cfg).run(
            {"SPY": spy, "QQQ": qqq},
            start_date=d_future.isoformat(),
            end_date=d_in.isoformat(),
        )

    # CLI --start-date / --end-date wiring smoke check.
    data_dir = tmp_path / "data_5m"
    out_dir = tmp_path / "out_cli_window"
    store = RthBarStore(data_dir, timeframe="5m", rth_only=False)
    store.save_symbol("SPY", spy)
    store.save_symbol("QQQ", qqq)
    store.save_symbol("$VIX_BC", vix)
    rc = cli_main(
        [
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(out_dir),
            "--start-date",
            d_in.isoformat(),
            "--end-date",
            d_in.isoformat(),
        ]
    )
    assert rc == 0
    eq_csv = pd.read_csv(out_dir / "portfolio_equity_curve.csv")
    assert eq_csv["session_date"].tolist() == [d_in.isoformat()]


def test_mark_position_quotes_treats_zero_and_nan_as_missing_and_preserves_deep_otm() -> None:
    """_mark_position_quotes treats bid=0/ask=0 and NaN as missing; keeps bid=0/ask=0.01."""
    as_of = _ts("2026-12-16 11:00:00")
    exp = date(2026, 12, 18)
    pos = OpenOptionPosition(
        trade_id="MARK_HYGIENE",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-16 10:00:00"),
        dte_at_entry=2,
        right="P",
        long_strike=685.0,
        expiration=exp,
        entry_fill_price=2.50,
        initial_contracts=1,
        remaining_contracts=1,
        chart_invalidation_level=692.0,
        t1_price=682.0,
        t2_price=679.0,
    )
    expected_bs = bs_price(685.0, 685.0, years_to_expiry(as_of, exp), 0.045, 0.24, "P")

    # 1. Zero quote (bid=0, ask=0, mid=0) -> repriced via causal BS
    zero_snap = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=685.0,
        contracts=(
            OptionContract(
                as_of_et=as_of,
                underlying="SPY",
                spot_price=685.0,
                option_symbol="SPY_ZERO",
                expiration=exp,
                dte_calendar=2,
                dte_trading=2.0,
                right="P",
                strike=685.0,
                bid=0.0,
                ask=0.0,
                mid=0.0,
                iv=0.0,
                delta=-0.5,
                gamma=0.02,
                theta=-0.10,
                vega=0.10,
                open_interest=500,
                volume=10,
            ),
        ),
    )
    z_mid, z_bid, z_iv = _mark_position_quotes(
        pos, zero_snap, as_of_et=as_of, spot_price=685.0, entry_iv=0.24
    )
    assert z_mid > 0.0
    assert z_mid == pytest.approx(expected_bs, rel=0.10)
    assert 0.0 <= z_bid <= z_mid
    assert z_iv == pytest.approx(0.24)

    # 2. NaN bid quote -> repriced via causal BS
    nan_snap = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=685.0,
        contracts=(
            OptionContract(
                as_of_et=as_of,
                underlying="SPY",
                spot_price=685.0,
                option_symbol="SPY_NAN",
                expiration=exp,
                dte_calendar=2,
                dte_trading=2.0,
                right="P",
                strike=685.0,
                bid=float("nan"),
                ask=2.10,
                mid=2.00,
                iv=0.24,
                delta=-0.5,
                gamma=0.02,
                theta=-0.10,
                vega=0.10,
                open_interest=500,
                volume=10,
            ),
        ),
    )
    n_mid, n_bid, n_iv = _mark_position_quotes(
        pos, nan_snap, as_of_et=as_of, spot_price=685.0, entry_iv=0.24
    )
    assert math.isfinite(n_mid) and n_mid > 0.0
    assert math.isfinite(n_bid) and 0.0 <= n_bid <= n_mid
    assert n_iv == pytest.approx(0.24)

    # 3. Valid deep-OTM quote (bid=0.0, ask=0.01, mid=0.005) with iv=0.0 -> keeps quote, entry_iv
    deep_snap = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=685.0,
        contracts=(
            OptionContract(
                as_of_et=as_of,
                underlying="SPY",
                spot_price=685.0,
                option_symbol="SPY_OTM",
                expiration=exp,
                dte_calendar=2,
                dte_trading=2.0,
                right="P",
                strike=685.0,
                bid=0.0,
                ask=0.01,
                mid=0.005,
                iv=0.0,
                delta=-0.01,
                gamma=0.001,
                theta=-0.01,
                vega=0.01,
                open_interest=500,
                volume=10,
            ),
        ),
    )
    d_mid, d_bid, d_iv = _mark_position_quotes(
        pos, deep_snap, as_of_et=as_of, spot_price=685.0, entry_iv=0.24
    )
    assert d_mid == pytest.approx(0.005)
    assert d_bid == pytest.approx(0.0)
    assert d_iv == pytest.approx(0.24)


def test_historical_overnight_gap_in_favor_no_phantom_exit_and_same_session_wick(
    tmp_path: Path,
) -> None:
    """2-day HistoricalChainFileAdapter: no 09:34:59 $0.01 exit; same-session BS wick stop."""
    d1 = date(2026, 12, 14)
    d2 = date(2026, 12, 15)
    exp = date(2026, 12, 18)

    spy_d1 = _make_rth_bars([d1], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    spy_d2 = _make_rth_bars([d2], base_price=684.5, step_per_bar=-0.02, volume=150_000.0)
    # Bar 1 of Day 2 (09:30..09:35, close 09:35:00): high wick 708.0 must NOT trigger synthetic
    # cross-session intrabar stop because last_valid_iv_date is still Day 1.
    spy_d2.iloc[0, spy_d2.columns.get_loc("high")] = 708.0
    # Bar 2 of Day 2 (09:35..09:40, close 09:40:00): same-session high wick 708.0 triggers BS
    # intrabar stop ONLY when historical_intrabar_bs_reprice=True.
    spy_d2.iloc[1, spy_d2.columns.get_loc("high")] = 708.0
    spy_5m = pd.concat([spy_d1, spy_d2])

    qqq_d1 = _make_rth_bars([d1], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    qqq_d2 = _make_rth_bars([d2], base_price=620.0, step_per_bar=-0.02, volume=140_000.0)
    qqq_5m = pd.concat([qqq_d1, qqq_d2])

    vix_5m = _make_rth_bars([d1, d2], base_price=21.5, step_per_bar=0.01, volume=0.0)

    chain_rows: list[dict[str, Any]] = []
    # Day 1 5m closes: steady $3.00 PUT quote so Day 1 position holds overnight cleanly.
    for bar_open_ts in spy_d1.index:
        bar_close = to_et_timestamp(cast(pd.Timestamp, bar_open_ts + pd.Timedelta(minutes=5)))
        chain_rows.append(
            {
                "as_of_et": bar_close.isoformat(),
                "underlying": "SPY",
                "spot_price": float(spy_d1.loc[bar_open_ts, "close"]),
                "expiration": exp.isoformat(),
                "right": "P",
                "strike": 688.0,
                "bid": 2.98,
                "ask": 3.02,
                "mid": 3.00,
                "iv": 0.22,
                "delta": -0.55,
                "gamma": 0.03,
                "theta": -0.10,
                "vega": 0.15,
                "open_interest": 5000,
                "volume": 500,
            }
        )
    # Day 2 09:30:00: 70% NaN quotes -> dropped by min_valid_quote_ratio=0.5.
    ts_d2_0930 = _ts("2026-12-15 09:30:00").isoformat()
    for k in range(7):
        chain_rows.append(
            {
                "as_of_et": ts_d2_0930,
                "underlying": "SPY",
                "spot_price": 683.0,
                "expiration": exp.isoformat(),
                "right": "P",
                "strike": 680.0 + k,
                "bid": float("nan"),
                "ask": float("nan"),
                "mid": float("nan"),
                "iv": float("nan"),
                "delta": float("nan"),
                "gamma": float("nan"),
                "theta": float("nan"),
                "vega": float("nan"),
                "open_interest": 5000,
                "volume": 0,
            }
        )
    for k in range(3):
        chain_rows.append(
            {
                "as_of_et": ts_d2_0930,
                "underlying": "SPY",
                "spot_price": 683.0,
                "expiration": exp.isoformat(),
                "right": "P",
                "strike": 688.0 + k,
                "bid": 3.53,
                "ask": 3.57,
                "mid": 3.55,
                "iv": 0.23,
                "delta": -0.60,
                "gamma": 0.03,
                "theta": -0.10,
                "vega": 0.15,
                "open_interest": 5000,
                "volume": 200,
            }
        )
    # Day 2 09:35:00..16:00:00: real profitable OPRA quotes ($3.55, +18.3% < +25% T1).
    for bar_open_ts in spy_d2.index:
        bar_close = to_et_timestamp(cast(pd.Timestamp, bar_open_ts + pd.Timedelta(minutes=5)))
        chain_rows.append(
            {
                "as_of_et": bar_close.isoformat(),
                "underlying": "SPY",
                "spot_price": float(spy_d2.loc[bar_open_ts, "close"]),
                "expiration": exp.isoformat(),
                "right": "P",
                "strike": 688.0,
                "bid": 3.53,
                "ask": 3.57,
                "mid": 3.55,
                "iv": 0.23,
                "delta": -0.60,
                "gamma": 0.03,
                "theta": -0.10,
                "vega": 0.15,
                "open_interest": 5000,
                "volume": 500,
            }
        )
    pd.DataFrame(chain_rows).to_csv(tmp_path / "SPY_chains.csv", index=False)

    adapter = HistoricalChainFileAdapter(tmp_path, max_staleness_minutes=10.0)

    def _run_case(bs_reprice: bool) -> tuple[list[Any], list[TradeTelemetryRecord]]:
        cfg = InstitutionalOptionsConfig(
            account_equity=150_000.0,
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer3=Layer3Config(default_dte_tier="3_5_DTE"),
            risk=RiskLimitsConfig(
                put_alloc_pct=0.015,
                time_stop_max_dte=-1,
                historical_intrabar_bs_reprice=bs_reprice,
            ),
        )
        res = InstitutionalShortDteRunner(cfg, chain_port=adapter).run(
            {"SPY": spy_5m, "QQQ": qqq_5m},
            vix_5m=vix_5m,
        )
        return res.portfolio.trades, res.telemetry_records

    trades_true, tels_true = _run_case(True)
    assert len(trades_true) >= 1
    d1_trade_true = trades_true[0]
    d1_tel_true = tels_true[0]
    # Never exits at 09:34:59 for $0.01 phantom quote
    assert d1_trade_true.exit_time != _ts("2026-12-15 09:34:59")
    assert d1_tel_true.weighted_exit_mid > 0.02
    # Same-session Bar 2 wick at 09:39:59 triggers causal BS HARD_PREMIUM_STOP
    assert d1_trade_true.exit_time == _ts("2026-12-15 09:39:59")
    assert d1_trade_true.exit_reason == "HARD_PREMIUM_STOP"

    trades_false, tels_false = _run_case(False)
    assert len(trades_false) >= 1
    d1_trade_false = trades_false[0]
    d1_tel_false = tels_false[0]
    # Bar-close-only mode ignores Bar 2 wick and governs by real 09:40:00 OPRA quote
    assert d1_trade_false.exit_time > _ts("2026-12-15 09:40:00")
    assert d1_tel_false.weighted_exit_mid > 0.02
    assert d1_trade_false.exit_reason != "HARD_PREMIUM_STOP"
    assert d1_trade_false.net_pnl > 0.0


def test_runner_lock_liquidity_and_quote_guards() -> None:
    """Runner lock rejects low-OI, wide-$ / wide-% / zero-or-NaN bid; accepts tight ITM."""
    as_of = _ts("2026-12-16 11:30:00")
    exp = date(2026, 12, 18)
    pos = OpenOptionPosition(
        trade_id="RL_LIQ",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-16 10:00:00"),
        dte_at_entry=2,
        right="P",
        long_strike=690.0,
        expiration=exp,
        entry_fill_price=3.00,
        initial_contracts=2,
        remaining_contracts=1,
        chart_invalidation_level=695.0,
        t1_price=686.0,
        t2_price=682.0,
        t1_done=True,
    )
    risk_cfg = RiskLimitsConfig(
        runner_lock_min_open_interest=500,
        runner_lock_max_spread_dollars=0.15,
        runner_lock_max_spread_pct_of_mid=0.02,
    )

    def _raw_c(strike: float, bid: float, ask: float, oi: int) -> OptionContract:
        return OptionContract(
            as_of_et=as_of,
            underlying="SPY",
            spot_price=675.0,
            option_symbol=f"SPY_{strike}",
            expiration=exp,
            dte_calendar=2,
            dte_trading=2.0,
            right="P",
            strike=strike,
            bid=bid,
            ask=ask,
            mid=0.5 * (bid + ask),
            iv=0.22,
            delta=-0.70,
            gamma=0.02,
            theta=-0.10,
            vega=0.12,
            open_interest=oi,
            volume=100,
        )

    bad_snap = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=675.0,
        contracts=(
            _raw_c(686.0, bid=10.76, ask=10.84, oi=499),  # low OI (< 500)
            _raw_c(686.0, bid=10.70, ask=10.86, oi=1000),  # wide $ ($0.16 > $0.15)
            _raw_c(687.0, bid=4.44, ask=4.56, oi=1000),  # wide % ($0.12 / $4.50 = 2.67% > 2%)
            _raw_c(685.0, bid=0.0, ask=0.05, oi=1000),  # zero bid
            _raw_c(685.0, bid=float("nan"), ask=4.50, oi=1000),  # NaN bid
        ),
    )
    assert (
        evaluate_free_spread_runner_lock(
            pos, current_long_mark=14.0, chain=bad_snap, config=risk_cfg
        )
        is None
    )

    good_snap = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=675.0,
        contracts=(
            _raw_c(686.0, bid=10.76, ask=10.84, oi=500),  # $0.08 on $10.80 = 0.74% <= 2%
        ),
    )
    ok_lock = evaluate_free_spread_runner_lock(
        pos, current_long_mark=14.0, chain=good_snap, config=risk_cfg
    )
    assert ok_lock is not None
    assert ok_lock.short_strike == pytest.approx(686.0)
    assert ok_lock.short_leg_bid == pytest.approx(10.76)


def test_runner_logs_option_selection_rejection_reasons() -> None:
    """select_option_contract_with_reason & runner log OPTION_* rejection reasons."""
    d_day = date(2026, 12, 15)
    spy_5m = _make_rth_bars([d_day], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    qqq_5m = _make_rth_bars([d_day], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    vix_5m = _make_rth_bars([d_day], base_price=21.5, step_per_bar=0.01, volume=0.0)

    class _ModePort:
        def __init__(self, mode: str) -> None:
            self.mode = mode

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
            if self.mode == "OPTION_CHAIN_EMPTY":
                return OptionChainSnapshot(
                    as_of_et=ts, underlying=underlying, spot_price=spot_price, contracts=()
                )
            if self.mode == "OPTION_LIQUIDITY_FILTER":
                c = _make_contract(
                    as_of_et=ts,
                    underlying=underlying,
                    spot=spot_price,
                    expiration=d_day + timedelta(days=2),
                    right="P",
                    strike=688.0,
                    bid=2.00,
                    ask=2.04,
                    delta=-0.45,
                    oi=1,  # fails min_option_open_interest
                )
                return OptionChainSnapshot(
                    as_of_et=ts, underlying=underlying, spot_price=spot_price, contracts=(c,)
                )
            if self.mode == "OPTION_DTE_TIER_MISSING":
                c = _make_contract(
                    as_of_et=ts,
                    underlying=underlying,
                    spot=spot_price,
                    expiration=d_day + timedelta(days=10),  # outside 1_2_DTE
                    right="P",
                    strike=688.0,
                    bid=3.00,
                    ask=3.04,
                    delta=-0.45,
                    oi=5000,
                )
                return OptionChainSnapshot(
                    as_of_et=ts, underlying=underlying, spot_price=spot_price, contracts=(c,)
                )
            # OPTION_DELTA_BAND_MISSING
            c = _make_contract(
                as_of_et=ts,
                underlying=underlying,
                spot=spot_price,
                expiration=d_day + timedelta(days=1),
                right="P",
                strike=620.0,
                bid=1.00,
                ask=1.02,
                delta=-0.05,  # outside put delta band
                oi=5000,
            )
            return OptionChainSnapshot(
                as_of_et=ts, underlying=underlying, spot_price=spot_price, contracts=(c,)
            )

    cfg = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
    )
    for expected_reason in (
        "OPTION_CHAIN_EMPTY",
        "OPTION_LIQUIDITY_FILTER",
        "OPTION_DTE_TIER_MISSING",
        "OPTION_DELTA_BAND_MISSING",
    ):
        port = _ModePort(expected_reason)
        snap = port.get_chain("SPY", _ts("2026-12-15 10:00:00"), 689.0)
        plan, reason = select_option_contract_with_reason(
            symbol="SPY", direction="PUT", chain=snap, config=cfg
        )
        assert plan is None
        assert reason == expected_reason

        res = InstitutionalShortDteRunner(cfg, chain_port=port).run(
            {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m
        )
        assert res.portfolio.summary.trades == 0
        reasons = {r.reject_reason for r in res.portfolio.rejected_trades}
        assert expected_reason in reasons


def test_historical_1dte_intrabar_bs365_does_not_inflate_mfe_or_suppress_time_stop() -> None:
    """Stalled 1-DTE PUT with intrabar BS365 repricing keeps mfe_pct==0 and TIME_STOPs."""
    d_day = date(2026, 6, 15)  # Monday
    exp_1dte = date(2026, 6, 16)  # Tuesday (1 trading DTE, 1 calendar DTE)

    # Confirm 365d calendar basis < 252d trading basis for a 1-DTE contract.
    ts_entry = _ts("2026-06-15 09:50:00")
    t_cal = calendar_years_to_expiry(ts_entry, exp_1dte)
    t_trad = years_to_expiry(ts_entry, exp_1dte)
    assert t_cal < t_trad

    # Build a flat/stalled session after entry with adverse high wicks every 5m bar.
    spy_5m = _make_rth_bars([d_day], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    qqq_5m = _make_rth_bars([d_day], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    vix_5m = _make_rth_bars([d_day], base_price=21.5, step_per_bar=0.01, volume=0.0)

    # Flatten SPY close after 09:50 ET while adding adverse upward wicks (+$1.20 high).
    idx_et = pd.DatetimeIndex(spy_5m.index)
    after_entry = idx_et >= _ts("2026-06-15 09:50:00")
    flat_px = float(spy_5m.loc[_ts("2026-06-15 09:45:00"), "close"])
    spy_5m.loc[after_entry, "open"] = flat_px
    spy_5m.loc[after_entry, "close"] = flat_px
    spy_5m.loc[after_entry, "low"] = flat_px - 0.05
    spy_5m.loc[after_entry, "high"] = flat_px + 1.20

    class _HistoricalStalledPutPort:
        """Non-synthetic chain port serving flat 1-DTE PUT quotes calibrated on 365d BS IV."""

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
            strike = round(flat_px)
            iv = 0.22
            # Keep quote flat at entry price so position is strictly stalled (mfe==0, mae==0).
            entry_t_365 = calendar_years_to_expiry(_ts("2026-06-15 09:50:00"), exp_1dte)
            mid_use = round(
                bs_price(flat_px, strike, entry_t_365, 0.045, iv, "P", dividend_yield=0.013), 2
            )
            put_c = _make_contract(
                as_of_et=ts,
                underlying=underlying,
                spot=spot_price,
                expiration=exp_1dte,
                right="P",
                strike=strike,
                bid=round(mid_use - 0.01, 2),
                ask=round(mid_use + 0.01, 2),
                iv=iv,
                delta=-0.50,
                oi=5000,
            )
            call_c = _make_contract(
                as_of_et=ts,
                underlying=underlying,
                spot=spot_price,
                expiration=exp_1dte,
                right="C",
                strike=strike,
                bid=round(mid_use - 0.01, 2),
                ask=round(mid_use + 0.01, 2),
                iv=iv,
                delta=0.50,
                oi=5000,
            )
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(put_c, call_c),
            )

    cfg = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer3=Layer3Config(default_dte_tier="1_2_DTE"),
        risk=RiskLimitsConfig(
            entry_limit_mid_offset=0.0,
            time_stop_max_dte=1,
            put_time_stop_minutes=35.0,
            put_time_stop_mfe_min_pct=0.12,
            put_hard_premium_stop_pct=-0.50,
            historical_intrabar_bs_reprice=True,
        ),
    )
    res = InstitutionalShortDteRunner(cfg, chain_port=_HistoricalStalledPutPort()).run(
        {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m
    )
    assert len(res.telemetry_records) >= 1
    first_tel = res.telemetry_records[0]
    assert first_tel.exit_reason == "TIME_STOP"
    assert first_tel.mfe_pct == pytest.approx(0.0, abs=1e-9)
    assert first_tel.mae_pct == pytest.approx(0.0, abs=1e-9)
    elapsed_rth = rth_minutes_between(first_tel.entry_timestamp_et, first_tel.exit_timestamp_et)
    assert elapsed_rth == pytest.approx(35.0, abs=1e-6)

    # Mut1: Direct _check_intrabar_stop_hit favorable (+15%) and adverse (-15%) non-trigger probes
    # must leave both mfe_pct == 0.0 and mae_pct == 0.0 unchanged.
    probe_pos = OpenOptionPosition(
        trade_id="PROBE_MUT1",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=ts_entry,
        dte_at_entry=1,
        dte_trading_at_entry=1,
        right="P",
        long_strike=round(flat_px),
        expiration=exp_1dte,
        entry_fill_price=4.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=round(flat_px) + 5.0,
        t1_price=round(flat_px) - 3.0,
        t2_price=round(flat_px) - 6.0,
    )
    probe_sig = SetupSignal(
        symbol="SPY",
        timestamp_et=ts_entry,
        direction="PUT",
        setup_type="PUT_SETUP_A",
        reference_level_name="VWAP",
        reference_level_price=flat_px,
        chart_invalidation_level=round(flat_px) + 5.0,
        signal_close=flat_px,
        rvol_5m=1.5,
        reason="probe",
    )
    probe_ladder = TargetLadder(
        t1=round(flat_px) - 3.0,
        t2=round(flat_px) - 6.0,
        runner=round(flat_px) - 9.0,
        t1_z_score=0.5,
        traverses_lvn=True,
        inside_hvn=False,
        driver_tag="AVWAP_LIQ_LVN",
        fib_confluence_flag=False,
    )
    probe_gex = compute_gex_profile(
        OptionChainSnapshot(as_of_et=ts_entry, underlying="SPY", spot_price=flat_px, contracts=()),
        vix_value=21.0,
    )
    probe_act = _ActiveExecutionState(
        position=probe_pos,
        signal=probe_sig,
        ladder=probe_ladder,
        gex_state=probe_gex,
        vix_entry=21.0,
        tick_at_entry=-400.0,
        em_1d_dollars=6.0,
        entry_iv=0.22,
        entry_delta=-0.50,
        risk_budget_usd=400.0,
        spot_entry=flat_px,
        last_valid_iv=0.22,
        last_valid_short_iv=0.22,
        last_valid_iv_date=d_day,
    )
    probe_runner = InstitutionalShortDteRunner(cfg, chain_port=_HistoricalStalledPutPort())
    probe_tracker = SessionRiskTracker(start_of_day_equity=150_000.0)
    assert (
        probe_runner._check_intrabar_stop_hit(
            probe_act,
            intra_ts=_ts("2026-06-15 10:00:00"),
            intra_spot=flat_px - 1.0,
            i_mid=4.60,
            i_bid=4.58,
            i_iv=0.22,
            hard_pct=-0.25,
            vix_close=21.0,
            risk_tracker=probe_tracker,
        )
        is None
    )
    assert (
        probe_runner._check_intrabar_stop_hit(
            probe_act,
            intra_ts=_ts("2026-06-15 10:05:00"),
            intra_spot=flat_px + 1.0,
            i_mid=3.40,
            i_bid=3.38,
            i_iv=0.22,
            hard_pct=-0.25,
            vix_close=21.0,
            risk_tracker=probe_tracker,
        )
        is None
    )
    assert probe_pos.mfe_pct == pytest.approx(0.0, abs=1e-9)
    assert probe_pos.mae_pct == pytest.approx(0.0, abs=1e-9)

    # Mut2A: Direct historical _mark_position_at uses 365d calendar BS + dividend_yield=0.013.
    ts_probe = _ts("2026-06-15 10:05:00")
    spot_probe = flat_px + 0.50
    empty_snap = OptionChainSnapshot(
        as_of_et=ts_probe, underlying="SPY", spot_price=spot_probe, contracts=()
    )
    m_mid, _, _ = probe_runner._mark_position_at(
        probe_act, "SPY", ts_probe, spot_probe, causal_iv=0.22, chain=empty_snap
    )
    expected_365 = bs_price(
        spot_probe,
        probe_pos.long_strike,
        calendar_years_to_expiry(ts_probe, exp_1dte),
        0.045,
        0.22,
        "P",
        dividend_yield=0.013,
    )
    wrong_252 = bs_price(
        spot_probe,
        probe_pos.long_strike,
        years_to_expiry(ts_probe, exp_1dte),
        0.045,
        0.22,
        "P",
        dividend_yield=0.0,
    )
    assert m_mid == pytest.approx(expected_365, abs=1e-9)
    assert abs(m_mid - wrong_252) > 0.15

    # Mut2A full-runner: find a bar_high strictly between BS-365 (<= -25%) and BS-252 (> -25%).
    wick_cfg = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer3=Layer3Config(default_dte_tier="1_2_DTE"),
        risk=RiskLimitsConfig(
            entry_limit_mid_offset=0.0,
            time_stop_max_dte=1,
            put_time_stop_minutes=35.0,
            put_time_stop_mfe_min_pct=0.12,
            put_hard_premium_stop_pct=-0.25,
            historical_intrabar_bs_reprice=True,
        ),
    )
    entry_t_365 = calendar_years_to_expiry(_ts("2026-06-15 09:50:00"), exp_1dte)
    entry_px_365 = round(
        bs_price(flat_px, round(flat_px), entry_t_365, 0.045, 0.22, "P", dividend_yield=0.013), 2
    )
    stop_ts = _ts("2026-06-15 09:54:59")
    t_365_s = calendar_years_to_expiry(stop_ts, exp_1dte)
    t_252_s = years_to_expiry(stop_ts, exp_1dte)
    chosen_high: float | None = None
    for cents in range(50, 800, 5):
        cand_s = flat_px + cents / 100.0
        p365 = bs_price(cand_s, round(flat_px), t_365_s, 0.045, 0.22, "P", dividend_yield=0.013)
        p252 = bs_price(cand_s, round(flat_px), t_252_s, 0.045, 0.22, "P", dividend_yield=0.0)
        if p365 <= entry_px_365 * 0.75 and p252 > entry_px_365 * 0.76:
            chosen_high = cand_s
            break
    assert chosen_high is not None
    spy_wick = spy_5m.copy()
    spy_wick.loc[_ts("2026-06-15 09:50:00"), "high"] = chosen_high
    res_wick = InstitutionalShortDteRunner(
        wick_cfg, chain_port=_HistoricalStalledPutPort()
    ).run({"SPY": spy_wick, "QQQ": qqq_5m}, vix_5m=vix_5m)
    assert len(res_wick.telemetry_records) >= 1
    assert res_wick.telemetry_records[0].exit_reason == "HARD_PREMIUM_STOP"


def test_friday_selects_monday_expiration_in_1_2_dte_tier() -> None:
    """Friday 10:00 ET signal selects Monday expiration (dte_calendar=3, trading DTE=1)."""
    friday_ts = _ts("2026-06-19 10:00:00")
    monday_exp = date(2026, 6, 22)
    assert friday_ts.weekday() == 4
    assert (monday_exp - friday_ts.date()).days == 3

    mon_put = _make_contract(
        as_of_et=friday_ts,
        underlying="SPY",
        spot=689.0,
        expiration=monday_exp,
        right="P",
        strike=689.0,
        bid=3.20,
        ask=3.24,
        iv=0.20,
        delta=-0.50,
        oi=5000,
    )
    assert mon_put.dte_calendar == 3
    chain = OptionChainSnapshot(
        as_of_et=friday_ts,
        underlying="SPY",
        spot_price=689.0,
        contracts=(mon_put,),
    )
    cfg = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        macro_catalysts_et=(),
        opex_dates=(),
        layer3=Layer3Config(default_dte_tier="1_2_DTE"),
    )
    plan, reason = select_option_contract_with_reason(
        symbol="SPY", direction="PUT", chain=chain, config=cfg
    )
    assert reason == ""
    assert plan is not None
    assert plan.position_spec.expiration == monday_exp
    assert plan.dte_tier == "1_2_DTE"


def test_rth_minutes_max_hold_flatten_runner_lock_exit_mid_and_exit_session_date() -> None:
    """Verify RTH-only duration, MAX_HOLD_FLATTEN, RUNNER_LOCK weighted_exit_mid, and exit date."""
    # 1. rth_minutes_between excludes 16:00-09:30 overnight and Sat-Sun weekends.
    assert rth_minutes_between(
        _ts("2026-06-18 15:50:00"), _ts("2026-06-19 09:40:00")
    ) == pytest.approx(20.0)
    assert rth_minutes_between(
        _ts("2026-06-19 15:45:00"), _ts("2026-06-22 09:45:00")
    ) == pytest.approx(30.0)
    assert rth_minutes_between(
        _ts("2026-06-15 10:00:00"), _ts("2026-06-17 10:00:00")
    ) == pytest.approx(780.0)

    # 2. MAX_HOLD_FLATTEN closes unlocked positions at intended_max_hold_minutes (RTH only).
    pos = OpenOptionPosition(
        trade_id="MAX_HOLD_TEST",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-06-15 15:00:00"),
        dte_at_entry=2,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 6, 17),
        entry_fill_price=3.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=695.0,
        t1_price=684.0,
        t2_price=680.0,
        max_hold_minutes=90,
    )
    # Next day 09:55 ET = 60m (Mon 15:00-16:00) + 25m (Tue 09:30-09:55) = 85 RTH min < 90.
    before_max = evaluate_three_layer_stops(
        pos,
        as_of_et=_ts("2026-06-16 09:55:00"),
        current_mark_mid=3.40,
        current_bid=3.38,
    )
    assert before_max.triggered is False

    # Next day 10:00 ET = 60m + 30m = 90 RTH min >= 90 -> MAX_HOLD_FLATTEN.
    at_max = evaluate_three_layer_stops(
        pos,
        as_of_et=_ts("2026-06-16 10:00:00"),
        current_mark_mid=3.40,
        current_bid=3.38,
    )
    assert at_max.triggered is True
    assert at_max.layer == "MAX_HOLD_FLATTEN"

    # Zero-risk locked runner is exempt from MAX_HOLD_FLATTEN.
    pos.runner_lock_active = True
    pos.locked_short_credit_per_share = 3.10
    locked_res = evaluate_three_layer_stops(
        pos,
        as_of_et=_ts("2026-06-16 10:00:00"),
        current_mark_mid=3.40,
        current_bid=3.38,
    )
    assert locked_res.triggered is False

    # 3. RUNNER_LOCK weighted_exit_mid reconciles with realized_pnl_usd & session_date == exit_date.
    runner = InstitutionalShortDteRunner(InstitutionalOptionsConfig())
    lock_pos = OpenOptionPosition(
        trade_id="LOCK_RECON",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-06-15 15:30:00"),
        dte_at_entry=2,
        right="P",
        long_strike=688.0,
        short_strike=684.0,
        expiration=date(2026, 6, 17),
        entry_fill_price=2.00,
        initial_contracts=2,
        remaining_contracts=1,
        chart_invalidation_level=695.0,
        t1_price=684.0,
        t2_price=680.0,
        t1_done=True,
        runner_lock_active=True,
        locked_short_credit_per_share=1.50,
    )
    dummy_sig = SetupSignal(
        symbol="SPY",
        timestamp_et=_ts("2026-06-15 15:30:00"),
        direction="PUT",
        setup_type="PUT_SETUP_A",
        reference_level_name="VWAP",
        reference_level_price=689.0,
        chart_invalidation_level=695.0,
        signal_close=688.0,
        rvol_5m=1.5,
        reason="unit test",
    )
    dummy_ladder = TargetLadder(
        t1=684.0,
        t2=680.0,
        runner=676.0,
        t1_z_score=0.5,
        traverses_lvn=True,
        inside_hvn=False,
        driver_tag="AVWAP_LIQ_LVN",
        fib_confluence_flag=False,
    )
    dummy_gex = compute_gex_profile(
        OptionChainSnapshot(
            as_of_et=_ts("2026-06-15 15:30:00"),
            underlying="SPY",
            spot_price=688.0,
            contracts=(),
        ),
        vix_value=21.0,
    )
    # T1 closed 1 ct @ 2.50 ($250), RUNNER_LOCK sold 1 short leg @ 1.50 ($150 credit).
    act = _ActiveExecutionState(
        position=lock_pos,
        signal=dummy_sig,
        ladder=dummy_ladder,
        gex_state=dummy_gex,
        vix_entry=21.0,
        tick_at_entry=-400.0,
        em_1d_dollars=6.0,
        entry_iv=0.22,
        entry_delta=-0.50,
        risk_budget_usd=400.0,
        spot_entry=688.0,
        realized_cash_usd=250.0,
        total_commission_usd=2.60,
        weighted_exit_num=2.50,
        weighted_exit_den=1,
        locked_short_credit=150.0,
        tranche_events=["T1", "RUNNER_LOCK"],
    )
    tracker = SessionRiskTracker(start_of_day_equity=50_000.0)
    exit_ts = _ts("2026-06-16 09:45:00")
    t_rec, tel_rec = runner._finalize_position(
        act,
        exit_ts_et=exit_ts,
        exit_price=1.00,
        exit_spot=683.0,
        exit_iv=0.21,
        vix_exit=20.5,
        exit_reason="EOD_0DTE_FLATTEN",
        is_full_stop=False,
        risk_tracker=tracker,
    )
    # Gross exit proceeds = 250 + 100 + 150 = $500 across 2 cts -> weighted_exit_mid == $2.50.
    assert tel_rec.weighted_exit_mid == pytest.approx(2.50)
    reconciled_pnl = (
        (tel_rec.weighted_exit_mid - tel_rec.entry_fill_mid)
        * float(tel_rec.contracts)
        * 100.0
        - t_rec.commission
    )
    assert tel_rec.realized_pnl_usd == pytest.approx(reconciled_pnl)
    assert t_rec.session_date == "2026-06-16"
    # Overnight RTH bars held: Mon 15:30-16:00 (30m) + Tue 09:30-09:45 (15m) = 45m / 5m = 9 bars.
    assert t_rec.bars_held == 9


def test_friday_1dte_monday_enforces_time_stop_pre_catalyst_midday_ban_and_blocks_expired_0dte(
) -> None:
    """M-3 & L-1: trading_session_dte governs Fri->Mon stops/gates; expired 0DTE rejected."""
    fri_d = date(2026, 6, 19)
    assert trading_session_dte(fri_d, date(2026, 6, 18)) == -1
    assert trading_session_dte(fri_d, date(2026, 6, 19)) == 0
    assert trading_session_dte(fri_d, date(2026, 6, 22)) == 1
    assert trading_session_dte(fri_d, date(2026, 6, 23)) == 2
    assert trading_session_dte(fri_d, date(2026, 6, 24)) == 3

    # L-1: Expired contract (expiration < as_of_date) must be rejected.
    fri_ts = _ts("2026-06-19 10:00:00")
    expired_put = _make_contract(
        as_of_et=fri_ts,
        underlying="SPY",
        spot=689.0,
        expiration=date(2026, 6, 18),
        right="P",
        strike=689.0,
        bid=3.20,
        ask=3.24,
        iv=0.20,
        delta=-0.50,
        oi=5000,
    )
    cfg_0dte = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        macro_catalysts_et=(),
        opex_dates=(),
        layer3=Layer3Config(default_dte_tier="0_DTE"),
    )
    exp_plan, exp_reason = select_option_contract_with_reason(
        symbol="SPY",
        direction="PUT",
        chain=OptionChainSnapshot(
            as_of_et=fri_ts, underlying="SPY", spot_price=689.0, contracts=(expired_put,)
        ),
        config=cfg_0dte,
    )
    assert exp_plan is None
    assert exp_reason == "OPTION_DTE_TIER_MISSING"

    # M-3: MIDDAY_CHOP_BAN blocks Fri->Mon (calendar DTE=3, trading DTE=1).
    midday_mon = evaluate_time_gate(
        _ts("2026-06-19 12:15:00"),
        dte_calendar=3,
        dte_trading_sessions=1,
        execution_vehicle="ETF",
    )
    assert midday_mon.window == "MIDDAY_CHOP_BAN"
    assert midday_mon.entries_allowed is False

    # M-3: TIME_STOP fires on Fri->Mon 1-trading-DTE even though calendar dte_at_entry==3.
    fri_mon_pos = OpenOptionPosition(
        trade_id="FRI_MON",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=fri_ts,
        dte_at_entry=3,
        dte_trading_at_entry=1,
        right="P",
        long_strike=689.0,
        expiration=date(2026, 6, 22),
        entry_fill_price=3.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=695.0,
        t1_price=685.0,
        t2_price=681.0,
    )
    ts_stop = evaluate_three_layer_stops(
        fri_mon_pos,
        as_of_et=_ts("2026-06-19 10:35:00"),
        current_mark_mid=3.00,
        current_bid=2.98,
    )
    assert ts_stop.triggered is True
    assert ts_stop.layer == "TIME_STOP"

    # M-3: Fri 15:45 ET before Mon 08:30 catalyst triggers PRE_CATALYST_FLATTEN (not EOD_0DTE).
    cfg_cat = InstitutionalOptionsConfig(
        macro_catalysts_et=(
            MacroCatalyst(
                timestamp_et="2026-06-22T08:30:00-04:00",
                name="Monday Catalyst",
                block_overnight_holds=True,
            ),
        ),
        opex_dates=(),
    )
    fri_close_ts = _ts("2026-06-19 15:45:00")
    cat_gate = evaluate_calendar_gates(fri_close_ts, cfg_cat)
    assert cat_gate.prohibit_overnight_0_2_dte is True
    pre_cat = evaluate_three_layer_stops(
        fri_mon_pos,
        as_of_et=fri_close_ts,
        current_mark_mid=3.50,
        current_bid=3.48,
        calendar_gate=cat_gate,
    )
    assert pre_cat.triggered is True
    assert pre_cat.layer == "PRE_CATALYST_FLATTEN"

    # Without catalyst, Fri->Mon does NOT EOD_0DTE_FLATTEN at Friday 15:30 ET; true 0DTE does.
    no_cat = evaluate_three_layer_stops(
        fri_mon_pos,
        as_of_et=_ts("2026-06-19 15:30:00"),
        current_mark_mid=3.50,
        current_bid=3.48,
        calendar_gate=None,
        config=RiskLimitsConfig(time_stop_max_dte=-1),
    )
    assert no_cat.triggered is False

    true_0dte = OpenOptionPosition(
        trade_id="FRI_0DTE",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=fri_ts,
        dte_at_entry=0,
        dte_trading_at_entry=0,
        right="P",
        long_strike=689.0,
        expiration=fri_d,
        entry_fill_price=3.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=695.0,
        t1_price=685.0,
        t2_price=681.0,
    )
    eod_0 = evaluate_three_layer_stops(
        true_0dte,
        as_of_et=_ts("2026-06-19 15:30:00"),
        current_mark_mid=3.50,
        current_bid=3.48,
    )
    assert eod_0.triggered is True
    assert eod_0.layer == "EOD_0DTE_FLATTEN"


def test_intraday_walls_front_run_t1_wall_magnet_driver_and_positive_gex_pin_gate() -> None:
    """Verify Part B intraday GEX walls/max pain, Rules 1-3, and Negative-GEX non-interference."""
    fri_ts = _ts("2026-06-19 10:00:00")
    mon_exp = date(2026, 6, 22)
    spot = 500.0

    # 3+ intraday strikes on Friday->Monday (dte_calendar=3, trading DTE=1 <= 2).
    contracts = (
        _make_contract(
            as_of_et=fri_ts, underlying="SPY", spot=spot, expiration=mon_exp,
            right="P", strike=495.0, bid=1.50, ask=1.54, iv=0.20, delta=-0.30, oi=8000,
        ),
        _make_contract(
            as_of_et=fri_ts, underlying="SPY", spot=spot, expiration=mon_exp,
            right="C", strike=495.0, bid=6.50, ask=6.54, iv=0.20, delta=0.70, oi=500,
        ),
        _make_contract(
            as_of_et=fri_ts, underlying="SPY", spot=spot, expiration=mon_exp,
            right="P", strike=500.0, bid=3.00, ask=3.04, iv=0.20, delta=-0.50, oi=6000,
        ),
        _make_contract(
            as_of_et=fri_ts, underlying="SPY", spot=spot, expiration=mon_exp,
            right="C", strike=500.0, bid=3.00, ask=3.04, iv=0.20, delta=0.50, oi=6000,
        ),
        _make_contract(
            as_of_et=fri_ts, underlying="SPY", spot=spot, expiration=mon_exp,
            right="C", strike=503.0, bid=1.40, ask=1.44, iv=0.20, delta=0.35, oi=9000,
        ),
        _make_contract(
            as_of_et=fri_ts, underlying="SPY", spot=spot, expiration=mon_exp,
            right="P", strike=503.0, bid=4.40, ask=4.44, iv=0.20, delta=-0.65, oi=400,
        ),
    )
    gex_pos = compute_gex_profile(
        OptionChainSnapshot(
            as_of_et=fri_ts, underlying="SPY", spot_price=spot, contracts=contracts
        ),
        config=Layer1Config(gex_intraday_dte_max=2),
    )
    assert gex_pos.intraday_total_gex != 0.0
    assert gex_pos.intraday_put_wall == 495.0
    assert gex_pos.intraday_call_wall == 503.0
    assert gex_pos.intraday_max_pain == 500.0

    # Fewer than 3 OI strikes -> intraday_max_pain is None.
    gex_two = compute_gex_profile(
        OptionChainSnapshot(
            as_of_et=fri_ts,
            underlying="SPY",
            spot_price=spot,
            contracts=contracts[:4],
        ),
        config=Layer1Config(gex_intraday_dte_max=2),
    )
    assert gex_two.intraday_max_pain is None

    empty_vp = VolumeProfile(
        buckets=(), volumes=(), poc=0.0, vah=0.0, val=0.0,
        hvns=(), lvns=(), total_volume=0.0, mean_volume=0.0, std_volume=0.0,
    )
    l3_rules = Layer3Config(
        front_run_intraday_walls_t1=True,
        min_wall_t1_room_em_mult=0.15,
        wall_break_proximity_dollars=1.50,
        tag_wall_magnet_driver=True,
        vp_front_run_dollars=0.35,
    )
    pos_state = replace_gex(gex_pos, regime="POSITIVE_GEX", put_wall=498.0, call_wall=502.0)
    neg_state = replace_gex(gex_pos, regime="NEGATIVE_GEX", put_wall=498.0, call_wall=502.0)

    # Rule 1: CALL front-runs intraday_call_wall - 0.35 = 501.65 (closer than 500 + 0.5*6 = 503).
    call_ladder = build_target_ladder(
        "CALL", 500.0, 6.0, empty_vp, empty_vp, pos_state, None, config=l3_rules
    )
    assert call_ladder is not None
    assert call_ladder.t1 == pytest.approx(501.65)
    # CALL rejected when room < 0.15 * 6.0 = 0.90.
    assert (
        build_target_ladder(
            "CALL", 501.0, 6.0, empty_vp, empty_vp, pos_state, None, config=l3_rules
        )
        is None
    )

    # Rule 1: Positive-GEX PUT front-runs intraday_put_wall + 0.35 = 498.35 & rejects tight room.
    put_pos = build_target_ladder(
        "PUT", 500.0, 6.0, empty_vp, empty_vp, pos_state, None, config=l3_rules
    )
    assert put_pos is not None
    assert put_pos.t1 == pytest.approx(498.35)
    assert (
        build_target_ladder(
            "PUT", 499.0, 6.0, empty_vp, empty_vp, pos_state, None, config=l3_rules
        )
        is None
    )

    # Rule 1: Negative-GEX PUT is NEVER capped or rejected by intraday_put_wall.
    put_neg = build_target_ladder(
        "PUT", 499.0, 6.0, empty_vp, empty_vp, neg_state, None, config=l3_rules
    )
    assert put_neg is not None
    assert put_neg.t1 == pytest.approx(496.0)

    # Rule 1 (L-3): Zero-room wall_t1 must be rejected even when min_wall_t1_room_em_mult == 0.0.
    l3_zero_room = Layer3Config(
        front_run_intraday_walls_t1=True,
        min_wall_t1_room_em_mult=0.0,
        vp_front_run_dollars=0.35,
    )
    pos_zero_put = replace_gex(gex_pos, regime="POSITIVE_GEX", put_wall=499.65, call_wall=505.0)
    neg_zero_put = replace_gex(gex_pos, regime="NEGATIVE_GEX", put_wall=499.65, call_wall=505.0)
    pos_zero_call = replace_gex(gex_pos, regime="POSITIVE_GEX", put_wall=495.0, call_wall=500.35)
    assert (
        build_target_ladder(
            "PUT", 500.0, 6.0, empty_vp, empty_vp, pos_zero_put, None, config=l3_zero_room
        )
        is None
    )
    put_pos_tiny_room = build_target_ladder(
        "PUT", 500.01, 6.0, empty_vp, empty_vp, pos_zero_put, None, config=l3_zero_room
    )
    assert put_pos_tiny_room is not None
    assert put_pos_tiny_room.t1 == pytest.approx(500.0)
    put_neg_zero_room = build_target_ladder(
        "PUT", 500.0, 6.0, empty_vp, empty_vp, neg_zero_put, None, config=l3_zero_room
    )
    assert put_neg_zero_room is not None
    assert (
        build_target_ladder(
            "CALL", 500.0, 6.0, empty_vp, empty_vp, pos_zero_call, None, config=l3_zero_room
        )
        is None
    )
    call_tiny_room = build_target_ladder(
        "CALL", 499.99, 6.0, empty_vp, empty_vp, pos_zero_call, None, config=l3_zero_room
    )
    assert call_tiny_room is not None
    assert call_tiny_room.t1 == pytest.approx(500.0)

    # Rule 2: Wall-magnet driver tag, 34-column schema unchanged, A/B table, and sizing haircut.
    assert "AVWAP_LIQ_LVN_WALL_MAGNET" in ALLOWED_DRIVER_TAGS
    from dataclasses import fields

    assert len(fields(TradeTelemetryRecord)) == 34
    assert put_neg.has_gex_wall_magnet is True
    assert put_neg.driver_tag == "AVWAP_LIQ_LVN_WALL_MAGNET"
    put_neg_default = build_target_ladder(
        "PUT",
        499.0,
        6.0,
        empty_vp,
        empty_vp,
        neg_state,
        None,
        config=Layer3Config(tag_wall_magnet_driver=False),
    )
    assert put_neg_default is not None
    assert put_neg_default.driver_tag == "AVWAP_LIQ_LVN"
    assert put_neg_default.has_gex_wall_magnet is True

    put_far = build_target_ladder(
        "PUT",
        510.0,
        6.0,
        empty_vp,
        empty_vp,
        neg_state,
        None,
        config=l3_rules,
    )
    assert put_far is not None
    assert put_far.has_gex_wall_magnet is False
    assert put_far.driver_tag == "AVWAP_LIQ_LVN"

    sz_cfg = InstitutionalOptionsConfig(
        account_equity=100_000.0,
        risk=RiskLimitsConfig(put_alloc_pct=0.02, dead_zone_put_sizing_mult=0.5),
    )
    sz_mag = compute_asymmetric_position_size(
        account_equity=100_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=2.00,
        config=sz_cfg,
        has_gex_wall_magnet=True,
    )
    sz_dead = compute_asymmetric_position_size(
        account_equity=100_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=2.00,
        config=sz_cfg,
        has_gex_wall_magnet=False,
    )
    assert sz_dead.contracts == sz_mag.contracts // 2
    sz_call = compute_asymmetric_position_size(
        account_equity=100_000.0,
        direction="CALL",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=2.00,
        config=sz_cfg,
        has_gex_wall_magnet=False,
    )
    assert sz_call.alloc_pct == pytest.approx(sz_cfg.risk.call_alloc_pct)

    # build_ab_comparison_table includes AVWAP_LIQ_LVN_WALL_MAGNET row.
    sample_tel = TradeTelemetryRecord(
        trade_id="WM1",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        setup_type="PUT_SETUP_A",
        driver_tag="AVWAP_LIQ_LVN_WALL_MAGNET",
        fib_confluence_flag=False,
        gex_regime="NEGATIVE_GEX",
        dte_at_entry=1,
        entry_timestamp_et=fri_ts.isoformat(),
        exit_timestamp_et=fri_ts.isoformat(),
        spot_entry=499.0,
        spot_exit=496.0,
        vix_entry=22.0,
        vix_exit=23.0,
        tick_at_entry=-500.0,
        rvol_5m_at_entry=1.5,
        em_1d_dollars=6.0,
        target_t1_em_multiple=0.5,
        entry_delta=-0.50,
        entry_iv=0.22,
        exit_iv=0.23,
        entry_fill_mid=2.00,
        weighted_exit_mid=2.60,
        contracts=2,
        realized_pnl_usd=120.0,
        realized_pnl_pct=0.30,
        risk_budget_usd=400.0,
        r_multiple=0.30,
        time_to_t1_minutes=20.0,
        mae_pct=-0.05,
        mfe_pct=0.35,
        exit_reason="T1+BE",
        vega_theta_efficiency=0.90,
    )
    ab_df = build_ab_comparison_table([sample_tel])
    assert "AVWAP_LIQ_LVN_WALL_MAGNET" in set(ab_df["driver_tag"])

    # Rule 3: Positive-GEX pin alignment rejects trades away from pin_center beyond deadband.
    d_day = date(2026, 6, 15)
    spy_5m = _make_rth_bars([d_day], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    qqq_5m = _make_rth_bars([d_day], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    vix_5m = _make_rth_bars([d_day], base_price=21.5, step_per_bar=0.01, volume=0.0)

    class _FixedWallPort:
        def __init__(self, neg: bool) -> None:
            self._neg = neg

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
            exp = date(2026, 6, 16)
            pin = round(spot_price) + 10.0  # PUT at spot < pin - 0.25 -> against pin in +GEX
            c_oi = 1000 if self._neg else 10000
            p_oi = 10000 if self._neg else 1000
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="P", strike=round(spot_price), bid=2.98, ask=3.02,
                        iv=0.22, delta=-0.50, oi=p_oi,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="P", strike=pin, bid=9.98, ask=10.02,
                        iv=0.22, delta=-0.90, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="C", strike=pin, bid=0.50, ask=0.54,
                        iv=0.22, delta=0.10, oi=c_oi,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="C", strike=pin + 5.0, bid=0.10, ask=0.14,
                        iv=0.22, delta=0.05, oi=c_oi,
                    ),
                ),
            )

    pin_cfg = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer1=Layer1Config(
            require_positive_gex_pin_alignment=True,
            pin_alignment_deadband_dollars=0.25,
        ),
    )
    res_pos_pin = InstitutionalShortDteRunner(pin_cfg, chain_port=_FixedWallPort(neg=False)).run(
        {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m
    )
    assert "POSITIVE_GEX_AGAINST_PIN" in {
        r.reject_reason for r in res_pos_pin.portfolio.rejected_trades
    }
    res_neg_pin = InstitutionalShortDteRunner(pin_cfg, chain_port=_FixedWallPort(neg=True)).run(
        {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m
    )
    assert "POSITIVE_GEX_AGAINST_PIN" not in {
        r.reject_reason for r in res_neg_pin.portfolio.rejected_trades
    }


def replace_gex(
    base: Any,
    *,
    regime: str,
    put_wall: float,
    call_wall: float,
) -> Any:
    """Return a copy of GexRegimeState with overridden regime and intraday walls."""
    from dataclasses import replace

    return replace(
        base,
        regime=regime,
        intraday_put_wall=put_wall,
        intraday_call_wall=call_wall,
    )


def test_config_from_json_file_accepts_utf8_bom(tmp_path: Path) -> None:
    """InstitutionalOptionsConfig.from_json_file() loads UTF-8 BOM JSON without error."""
    cfg = InstitutionalOptionsConfig()
    bom_path = tmp_path / "bom.json"
    bom_path.write_bytes(b"\xef\xbb\xbf" + cfg.to_json().encode("utf-8"))
    assert InstitutionalOptionsConfig.from_json_file(bom_path) == cfg


def test_tier1_stop_geometry_ratchet_eod_flatten_and_entry_gates() -> None:
    """Tier 1: validation, chart-stop geometry, 1m BE, next-bar ratchet, EOD flatten, gates."""
    # 1. Config JSON round-trip & validation errors for Tier 1-3 opt-in fields.
    cfg_all = InstitutionalOptionsConfig(
        layer1=Layer1Config(min_vix_entry_call=19.5, counter_trend_sizing_mult=0.5),
        layer2=Layer2Config(
            defer_vwap_pullback_latch_until_accepted=True,
            rolling_anchor_lookback_sessions=10,
            wire_profile_and_reclaim_context=True,
        ),
        layer3=Layer3Config(
            high_atm_iv_spread_threshold=0.24,
            iv_rank_lookback_sessions=40,
            iv_rank_min_periods=10,
            max_implied_chart_stop_pct=0.25,
        ),
        risk=RiskLimitsConfig(
            debit_spread_hard_stop_pct=-0.38,
            intrabar_breakeven_stop=True,
            breakeven_buffer_dollars=0.05,
            single_contract_ratchet_arm_pct=0.35,
            single_contract_ratchet_floor_pct=0.20,
            eod_unlocked_flatten_mode="SELECTIVE",
            eod_unlocked_flatten_et="15:45:00",
            eod_unlocked_flatten_max_dte=2,
            eod_unlocked_morning_hold_min=180.0,
            selective_trend_require_wall_magnet=True,
        ),
    )
    reloaded = InstitutionalOptionsConfig.from_json(cfg_all.to_json())
    assert reloaded == cfg_all
    assert RiskLimitsConfig.from_dict(
        {"debit_spread_hard_stop_pct": None, "single_contract_ratchet_arm_pct": None}
    ).debit_spread_hard_stop_pct is None

    with pytest.raises(ValueError, match="min_vix_entry_call"):
        Layer1Config(min_vix_entry_call=-1.0)
    with pytest.raises(ValueError, match="counter_trend_sizing_mult"):
        Layer1Config(counter_trend_sizing_mult=0.0)
    with pytest.raises(ValueError, match="rolling_anchor_lookback_sessions"):
        Layer2Config(rolling_anchor_lookback_sessions=4)
    with pytest.raises(ValueError, match="high_atm_iv_spread_threshold"):
        Layer3Config(high_atm_iv_spread_threshold=0.0)
    with pytest.raises(ValueError, match="iv_rank_min_periods"):
        Layer3Config(iv_rank_lookback_sessions=10, iv_rank_min_periods=11)
    with pytest.raises(ValueError, match="max_implied_chart_stop_pct"):
        Layer3Config(max_implied_chart_stop_pct=0.0)
    with pytest.raises(ValueError, match="debit_spread_hard_stop_pct"):
        RiskLimitsConfig(debit_spread_hard_stop_pct=0.0)
    with pytest.raises(ValueError, match="breakeven_buffer_dollars"):
        RiskLimitsConfig(breakeven_buffer_dollars=-0.01)
    with pytest.raises(ValueError, match="single_contract_ratchet_floor_pct"):
        RiskLimitsConfig(
            single_contract_ratchet_arm_pct=0.25,
            single_contract_ratchet_floor_pct=0.25,
        )
    with pytest.raises(ValueError, match="eod_unlocked_flatten_mode"):
        RiskLimitsConfig(eod_unlocked_flatten_mode=cast(Any, "BAD"))

    # 2. CHART_STOP_GEOMETRY_TOO_WIDE rejects wide single-leg, passes tight, exempts spreads.
    d_day = date(2026, 12, 15)  # Tuesday
    spy_5m = _make_rth_bars([d_day], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    qqq_5m = _make_rth_bars([d_day], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    vix_5m = _make_rth_bars([d_day], base_price=21.5, step_per_bar=0.01, volume=0.0)
    res_wide = InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            account_equity=150_000.0,
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer3=Layer3Config(max_implied_chart_stop_pct=0.001),
        )
    ).run({"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m)
    assert res_wide.portfolio.summary.trades == 0
    assert "CHART_STOP_GEOMETRY_TOO_WIDE" in {
        r.reject_reason for r in res_wide.portfolio.rejected_trades
    }

    res_tight = InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            account_equity=150_000.0,
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer3=Layer3Config(max_implied_chart_stop_pct=5.0),
        )
    ).run({"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m)
    assert "CHART_STOP_GEOMETRY_TOO_WIDE" not in {
        r.reject_reason for r in res_tight.portfolio.rejected_trades
    }

    # Debit spread substitution is exempt from max_implied_chart_stop_pct.
    vix_spread = _make_rth_bars([d_day], base_price=26.5, step_per_bar=0.01, volume=0.0)
    res_spread_exempt = InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            account_equity=150_000.0,
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer3=Layer3Config(
                allow_high_iv_put_debit_spread=True,
                high_vix_spread_threshold=25.0,
                max_implied_chart_stop_pct=0.001,
            ),
        )
    ).run({"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_spread)
    assert "CHART_STOP_GEOMETRY_TOO_WIDE" not in {
        r.reject_reason for r in res_spread_exempt.portfolio.rejected_trades
    }

    # 3. 1m mkt_limit BREAKEVEN_STOP (buffer + intrabar toggle).
    be_pos = OpenOptionPosition(
        trade_id="T1_BE",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-15 09:50:00"),
        dte_at_entry=1,
        dte_trading_at_entry=1,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 12, 16),
        entry_fill_price=2.00,
        initial_contracts=2,
        remaining_contracts=1,
        chart_invalidation_level=695.0,
        t1_price=684.0,
        t2_price=680.0,
        t1_done=True,
        breakeven_stop_active=True,
    )
    be_cfg_on = RiskLimitsConfig(
        intrabar_breakeven_stop=True,
        breakeven_buffer_dollars=0.05,
        stop_marketable_limit_offset=0.02,
    )
    dec_be_on = evaluate_three_layer_stops(
        be_pos,
        as_of_et=_ts("2026-12-15 10:10:00"),
        current_mark_mid=2.04,
        current_bid=2.02,
        is_5m_bar_close=False,
        config=be_cfg_on,
    )
    assert dec_be_on.triggered is True
    assert dec_be_on.layer == "BREAKEVEN_STOP"
    assert dec_be_on.exit_limit_price == pytest.approx(2.00)

    dec_be_off = evaluate_three_layer_stops(
        be_pos,
        as_of_et=_ts("2026-12-15 10:10:00"),
        current_mark_mid=2.00,
        current_bid=1.98,
        is_5m_bar_close=False,
        config=RiskLimitsConfig(intrabar_breakeven_stop=False, breakeven_buffer_dollars=0.0),
    )
    assert dec_be_off.triggered is True
    assert dec_be_off.exit_limit_price == pytest.approx(1.98)

    runner_be_off = InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            risk=RiskLimitsConfig(intrabar_breakeven_stop=False, breakeven_buffer_dollars=0.05)
        )
    )
    runner_be_on = InstitutionalShortDteRunner(InstitutionalOptionsConfig(risk=be_cfg_on))

    def _mk_state(p: OpenOptionPosition) -> _ActiveExecutionState:
        return _ActiveExecutionState(
            position=p,
            signal=SetupSignal(
                symbol="SPY",
                timestamp_et=p.entry_timestamp_et,
                direction=p.direction,
                setup_type="PUT_SETUP_A",
                reference_level_name="Intraday_VWAP",
                reference_level_price=690.0,
                chart_invalidation_level=p.chart_invalidation_level,
                signal_close=689.5,
                rvol_5m=1.5,
                reason="Test",
            ),
            ladder=TargetLadder(
                t1=p.t1_price,
                t2=p.t2_price,
                runner=675.0,
                t1_z_score=0.5,
                traverses_lvn=True,
                inside_hvn=False,
                driver_tag="AVWAP_LIQ_LVN",
                fib_confluence_flag=False,
            ),
            gex_state=GexRegimeState(
                as_of_et=p.entry_timestamp_et,
                underlying="SPY",
                spot_price=689.5,
                per_strike=(),
                total_gex=0.0,
                intraday_total_gex=0.0,
                put_wall=None,
                call_wall=None,
                gamma_flip=None,
                regime="NEGATIVE_GEX",
                sizing_multiplier=1.0,
                used_vix_proxy=True,
            ),
            vix_entry=21.0,
            tick_at_entry=0.0,
            em_1d_dollars=5.0,
            entry_iv=0.20,
            entry_delta=-0.50,
            risk_budget_usd=400.0,
            spot_entry=689.5,
        )

    tracker = SessionRiskTracker(start_of_day_equity=50_000.0)
    assert (
        runner_be_off._check_intrabar_stop_hit(
            _mk_state(be_pos),
            intra_ts=_ts("2026-12-15 10:11:00"),
            intra_spot=689.5,
            i_mid=2.03,
            i_bid=2.01,
            i_iv=0.20,
            hard_pct=-0.25,
            vix_close=21.0,
            risk_tracker=tracker,
        )
        is None
    )
    be_hit = runner_be_on._check_intrabar_stop_hit(
        _mk_state(be_pos),
        intra_ts=_ts("2026-12-15 10:11:00"),
        intra_spot=689.5,
        i_mid=2.03,
        i_bid=2.01,
        i_iv=0.20,
        hard_pct=-0.25,
        vix_close=21.0,
        risk_tracker=tracker,
    )
    assert be_hit is not None
    assert be_hit[0].exit_reason == "BREAKEVEN_STOP"
    assert be_hit[1].weighted_exit_mid == pytest.approx(1.99)

    # 4. Next-bar PROFIT_RATCHET_STOP for 1-contract only.
    rat_cfg = RiskLimitsConfig(
        single_contract_ratchet_arm_pct=0.35,
        single_contract_ratchet_floor_pct=0.20,
        stop_marketable_limit_offset=0.02,
    )
    pos_1ct = OpenOptionPosition(
        trade_id="T1_RAT1",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-15 09:50:00"),
        dte_at_entry=2,
        dte_trading_at_entry=2,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 12, 17),
        entry_fill_price=2.00,
        initial_contracts=1,
        remaining_contracts=1,
        chart_invalidation_level=695.0,
        t1_price=684.0,
        t2_price=680.0,
        profit_ratchet_active=False,
    )
    assert (
        evaluate_three_layer_stops(
            pos_1ct,
            as_of_et=_ts("2026-12-15 10:05:00"),
            current_mark_mid=2.36,
            current_bid=2.34,
            config=rat_cfg,
        ).triggered
        is False
    )
    pos_1ct.profit_ratchet_active = True
    rat_dec = evaluate_three_layer_stops(
        pos_1ct,
        as_of_et=_ts("2026-12-15 10:10:00"),
        current_mark_mid=2.40,
        current_bid=2.38,
        config=rat_cfg,
    )
    assert rat_dec.triggered is True
    assert rat_dec.layer == "PROFIT_RATCHET_STOP"
    assert rat_dec.is_full_stop is False
    assert rat_dec.exit_limit_price == pytest.approx(2.36)

    pos_2ct = OpenOptionPosition(
        trade_id="T1_RAT2",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-15 09:50:00"),
        dte_at_entry=2,
        dte_trading_at_entry=2,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 12, 17),
        entry_fill_price=2.00,
        initial_contracts=2,
        remaining_contracts=1,
        chart_invalidation_level=695.0,
        t1_price=684.0,
        t2_price=680.0,
        profit_ratchet_active=True,
    )
    assert (
        evaluate_three_layer_stops(
            pos_2ct,
            as_of_et=_ts("2026-12-15 10:10:00"),
            current_mark_mid=2.40,
            current_bid=2.38,
            config=rat_cfg,
        ).triggered
        is False
    )

    # 5. EOD_UNLOCKED_FLATTEN: SELECTIVE vs ALL at 15:45 ET.
    cfg_sel = RiskLimitsConfig(
        eod_unlocked_flatten_mode="SELECTIVE",
        eod_unlocked_flatten_et="15:45:00",
        eod_unlocked_flatten_max_dte=2,
        eod_unlocked_morning_hold_min=180.0,
    )
    cfg_all_flat = RiskLimitsConfig(
        eod_unlocked_flatten_mode="ALL",
        eod_unlocked_flatten_et="15:45:00",
        eod_unlocked_flatten_max_dte=2,
    )
    tue_pm_pos = OpenOptionPosition(
        trade_id="TUE_PM",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-15 14:15:00"),  # Tuesday afternoon, 90m elapsed
        dte_at_entry=2,
        dte_trading_at_entry=2,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 12, 17),
        entry_fill_price=2.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=695.0,
        t1_price=684.0,
        t2_price=680.0,
        t1_done=False,
    )
    assert (
        evaluate_three_layer_stops(
            tue_pm_pos,
            as_of_et=_ts("2026-12-15 15:45:00"),
            current_mark_mid=2.10,
            current_bid=2.08,
            config=cfg_sel,
        ).triggered
        is False
    )
    dec_all = evaluate_three_layer_stops(
        tue_pm_pos,
        as_of_et=_ts("2026-12-15 15:45:00"),
        current_mark_mid=2.10,
        current_bid=2.08,
        config=cfg_all_flat,
    )
    assert dec_all.triggered is True
    assert dec_all.layer == "EOD_UNLOCKED_FLATTEN"

    tue_pm_pos.t1_done = True
    assert (
        evaluate_three_layer_stops(
            tue_pm_pos,
            as_of_et=_ts("2026-12-15 15:45:00"),
            current_mark_mid=2.10,
            current_bid=2.08,
            config=cfg_sel,
        ).layer
        == "EOD_UNLOCKED_FLATTEN"
    )
    tue_pm_pos.t1_done = False
    tue_pm_pos.short_strike = 683.0  # Spread exempt
    assert (
        evaluate_three_layer_stops(
            tue_pm_pos,
            as_of_et=_ts("2026-12-15 15:45:00"),
            current_mark_mid=2.10,
            current_bid=2.08,
            config=cfg_all_flat,
        ).triggered
        is False
    )

    fri_pm_pos = OpenOptionPosition(
        trade_id="FRI_PM",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=_ts("2026-12-18 14:30:00"),  # Friday afternoon
        dte_at_entry=3,
        dte_trading_at_entry=1,
        right="P",
        long_strike=688.0,
        expiration=date(2026, 12, 21),
        entry_fill_price=2.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=695.0,
        t1_price=684.0,
        t2_price=680.0,
    )
    assert (
        evaluate_three_layer_stops(
            fri_pm_pos,
            as_of_et=_ts("2026-12-18 15:45:00"),
            current_mark_mid=2.10,
            current_bid=2.08,
            config=cfg_sel,
        ).layer
        == "EOD_UNLOCKED_FLATTEN"
    )

    # 6. selective_trend_require_wall_magnet gate.
    sel_ts = _ts("2026-12-15 11:00:00")
    sel_cfg = RiskLimitsConfig(selective_trend_require_wall_magnet=True)
    assert (
        evaluate_time_gate(
            sel_ts,
            is_a_plus_lvn_avwap=True,
            has_gex_wall_magnet=False,
            config=sel_cfg,
        ).entries_allowed
        is False
    )
    assert (
        evaluate_time_gate(
            sel_ts,
            is_a_plus_lvn_avwap=True,
            has_gex_wall_magnet=True,
            config=sel_cfg,
        ).entries_allowed
        is True
    )

    # 7. Deferred CALL_SETUP_B latch, min_vix_entry_call, and counter_trend_sizing_mult.
    call_ctx = ClosedBarContext(
        symbol="SPY",
        bar_timestamp_et=_ts("2026-12-15 10:05:00"),
        is_closed_bar=True,
        open_5m=600.0,
        high_5m=600.9,
        low_5m=600.0,
        close_5m=600.8,
        volume_5m=120_000.0,
        prev_open_5m=600.2,
        prev_high_5m=600.5,
        prev_low_5m=599.9,
        prev_close_5m=600.1,
        rvol_5m=1.1,
        intraday_vwap=600.2,
        vwap_plus1=601.5,
        vwap_minus1=599.0,
        vwap_plus2=603.0,
        vwap_minus2=597.5,
        liquidity=SessionLiquidityLevels(
            as_of_et=_ts("2026-12-15 10:05:00"),
            session_date="2026-12-15",
            pdh=605.0,
            pdl=595.0,
            pdc=599.0,
            onh=None,
            onl=None,
            orh_15=602.0,
            orl_15=599.0,
            or_mid=600.5,
            ibh_60=None,
            ibl_60=None,
            unfilled_gap_zones=(),
        ),
        paired_spot=520.8,
        paired_vwap=520.0,
        vix_close=19.0,
        vix_vwap=19.5,
        tick_close=500.0,
        tick_3bar_avg=450.0,
    )
    sm_def = SetupStateMachine(config=Layer2Config(defer_vwap_pullback_latch_until_accepted=True))
    sigs_1 = sm_def.evaluate_bar(call_ctx)
    cb1 = [s for s in sigs_1 if s.setup_type == "CALL_SETUP_B"]
    assert len(cb1) == 1
    assert cb1[0].reference_level_name == "Intraday_VWAP"
    # Not accepted yet -> fires again.
    sigs_2 = sm_def.evaluate_bar(call_ctx)
    assert any(s.setup_type == "CALL_SETUP_B" for s in sigs_2)
    sm_def.mark_signal_accepted(cb1[0], "2026-12-15")
    assert not any(s.setup_type == "CALL_SETUP_B" for s in sm_def.evaluate_bar(call_ctx))

    sz_base = compute_asymmetric_position_size(
        account_equity=50_000.0,
        direction="CALL",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=2.00,
        config=InstitutionalOptionsConfig(daily_trend_bias="BEARISH"),
    )
    sz_cut = compute_asymmetric_position_size(
        account_equity=50_000.0,
        direction="CALL",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=2.00,
        config=InstitutionalOptionsConfig(
            daily_trend_bias="BEARISH",
            layer1=Layer1Config(counter_trend_sizing_mult=0.5),
        ),
    )
    assert sz_cut.alloc_pct == pytest.approx(sz_base.alloc_pct * 0.5)

    # 8. M06: End-to-end next-bar profit_ratchet_active arming + 1m intrabar PROFIT_RATCHET_STOP.
    m06_day = date(2026, 6, 16)  # Tuesday
    m06_5m_spy = _make_rth_bars([m06_day], base_price=690.0, step_per_bar=-0.02, volume=150_000.0)
    m06_5m_qqq = _make_rth_bars([m06_day], base_price=626.0, step_per_bar=-0.02, volume=140_000.0)
    m06_5m_vix = _make_rth_bars([m06_day], base_price=21.0, step_per_bar=0.01, volume=0.0)
    m06_1m_idx = pd.date_range(
        pd.Timestamp(f"{m06_day.isoformat()} 09:30:00", tz=ET_TZ),
        periods=390,
        freq="1min",
    )
    m06_1m_spy = m06_5m_spy.reindex(m06_1m_idx, method="ffill").copy()
    m06_1m_spy["volume"] = 30_000.0

    class _RatchetChainPort:
        def __init__(self) -> None:
            self.entry_bar_close: pd.Timestamp | None = None
            self.arm_bar_close: pd.Timestamp | None = None
            self.pullback_1m_close: pd.Timestamp | None = None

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
            exp = m06_day + timedelta(days=2)  # Thu (DTE=2)
            # Determine mid quote based on phase relative to entry bar.
            bid, ask = 1.99, 2.01  # default entry mid = 2.00
            if self.entry_bar_close is not None and ts > self.entry_bar_close:
                if self.arm_bar_close is None:
                    if ts == self.entry_bar_close + pd.Timedelta(minutes=5):
                        self.arm_bar_close = ts
                        bid, ask = 2.89, 2.91  # +45% close -> arms ratchet
                    else:
                        bid, ask = 2.19, 2.21  # +10% (< +20% floor) prior to arming
                elif ts <= self.arm_bar_close:
                    bid, ask = 2.89, 2.91
                else:
                    # Next 5m bar after arming: intermediate 1m pullback to +17% (mid=2.34).
                    target_1m = self.arm_bar_close + pd.Timedelta(minutes=3)
                    if ts == target_1m:
                        self.pullback_1m_close = ts
                        bid, ask = 2.33, 2.35  # +17% <= +20% floor; mkt_limit = 2.31
                    else:
                        bid, ask = 2.89, 2.91  # 5m close rebounds to +45%
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="P", strike=690.0, bid=bid, ask=ask, iv=0.20, delta=-0.52, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="C", strike=690.0, bid=bid, ask=ask, iv=0.20, delta=0.52, oi=5000,
                    ),
                ),
            )

    ratchet_port = _RatchetChainPort()
    cfg_m06 = InstitutionalOptionsConfig(
        account_equity=15_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer3=Layer3Config(
            max_option_spread_pct_of_mid=0.05,
        ),
        risk=RiskLimitsConfig(
            single_contract_ratchet_arm_pct=0.35,
            single_contract_ratchet_floor_pct=0.20,
            stop_marketable_limit_offset=0.02,
            single_contract_t1_trail_be=True,
            runner_lock_put_gain_pct=0.95,
            time_stop_max_dte=-1,
        ),
    )

    # First pass to discover entry timestamp cleanly without touching runner internals.
    probe_m06 = InstitutionalShortDteRunner(cfg_m06, chain_port=_RatchetChainPort()).run(
        {"SPY": m06_5m_spy, "QQQ": m06_5m_qqq},
        bars_1m_by_symbol={"SPY": m06_1m_spy},
        vix_5m=m06_5m_vix,
    )
    assert len(probe_m06.telemetry_records) >= 1
    ratchet_port.entry_bar_close = to_et_timestamp(
        probe_m06.telemetry_records[0].entry_timestamp_et
    )
    res_m06 = InstitutionalShortDteRunner(cfg_m06, chain_port=ratchet_port).run(
        {"SPY": m06_5m_spy, "QQQ": m06_5m_qqq},
        bars_1m_by_symbol={"SPY": m06_1m_spy},
        vix_5m=m06_5m_vix,
    )
    assert ratchet_port.arm_bar_close is not None
    assert ratchet_port.pullback_1m_close is not None
    assert len(res_m06.telemetry_records) == 1
    m06_tel = res_m06.telemetry_records[0]
    assert m06_tel.contracts == 1
    assert "PROFIT_RATCHET_STOP" in m06_tel.exit_reason
    assert to_et_timestamp(m06_tel.exit_timestamp_et) == ratchet_port.pullback_1m_close
    assert m06_tel.weighted_exit_mid == pytest.approx(2.31)

    # 9. M12 (min_vix_entry_call) & M11 (setup_sm.mark_signal_accepted) end-to-end gates.
    m11_day = date(2026, 12, 15)  # Tuesday
    m11_idx = pd.date_range(
        pd.Timestamp(f"{m11_day.isoformat()} 09:30:00", tz=ET_TZ),
        periods=78,
        freq="5min",
    )
    # Build steady bullish SPY/QQQ session around 600/520 with elevated 09:30..09:40 high
    # so orh_15 is never crossed and CALL_SETUP_B fires strictly via Intraday_VWAP pullback.
    spy_o = [602.0] * 78
    spy_h = [602.1] * 78
    spy_l = [601.7] * 78
    spy_c = [601.8] * 78
    spy_v = [1_000.0] * 78
    # Bar 0 (09:30): establish elevated ORH_15 = 605.0 with low volume so VWAP stays ~600.4.
    spy_o[0], spy_h[0], spy_l[0], spy_c[0], spy_v[0] = 600.2, 605.0, 599.9, 600.1, 1_000.0
    # Bar 2 (09:40): bearish reset bar.
    spy_o[2], spy_h[2], spy_l[2], spy_c[2], spy_v[2] = 600.2, 600.3, 599.9, 600.0, 1_000.0
    # Three exact Intraday_VWAP pullback bars:
    # Bar A: idx=1 (09:35 -> 09:40 close in OBSERVE_ONLY)
    # Bar B: idx=6 (10:00 -> 10:05 close in PRIME_WINDOW_1)
    # Bar C: idx=13 (10:35 -> 10:40 close in PRIME_WINDOW_1, 10m after Bar B TIME_STOP)
    for pb_i in (1, 6, 13):
        if pb_i > 1:
            # Bearish prior bar sets prev_low_5m <= 600.0 without triggering CALL_SETUP_B.
            spy_o[pb_i - 1] = 600.5
            spy_h[pb_i - 1] = 600.6
            spy_l[pb_i - 1] = 599.9
            spy_c[pb_i - 1] = 600.0
            spy_v[pb_i - 1] = 1_000.0
        spy_o[pb_i] = 600.1
        spy_l[pb_i] = 600.0
        spy_c[pb_i] = 600.7
        spy_h[pb_i] = 600.8
        spy_v[pb_i] = 120_000.0
    m11_spy = pd.DataFrame(
        {"open": spy_o, "high": spy_h, "low": spy_l, "close": spy_c, "volume": spy_v},
        index=m11_idx,
    )
    m11_qqq = pd.DataFrame(
        {
            "open": [520.0] * 78,
            "high": [521.0] * 78,
            "low": [519.9] * 78,
            "close": [520.8] * 78,
            "volume": [110_000.0] * 78,
        },
        index=m11_idx,
    )
    # VIX ~ 20.0 drifting slightly downward so vix_close < vix_vwap (bullish VIX gate).
    m11_vix = _make_rth_bars([m11_day], base_price=20.2, step_per_bar=-0.005, volume=0.0)
    m11_tick_idx = pd.date_range(
        pd.Timestamp(f"{m11_day.isoformat()} 09:30:00", tz=ET_TZ),
        periods=390,
        freq="1min",
    )
    m11_tick = pd.DataFrame(
        {
            "open": [550.0] * 390,
            "high": [560.0] * 390,
            "low": [540.0] * 390,
            "close": [550.0] * 390,
            "volume": [0.0] * 390,
        },
        index=m11_tick_idx,
    )

    # M12a: min_vix_entry=18.0, min_vix_entry_call=22.0 rejects CALL at VIX ~ 20.0.
    res_m12_call_rej = InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            account_equity=500_000.0,
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer1=Layer1Config(min_vix_entry=18.0, min_vix_entry_call=22.0),
            layer2=Layer2Config(defer_vwap_pullback_latch_until_accepted=True),
        )
    ).run({"SPY": m11_spy, "QQQ": m11_qqq}, vix_5m=m11_vix, tick_1m=m11_tick)
    assert res_m12_call_rej.portfolio.summary.trades == 0
    assert "VIX_BELOW_MIN" in {
        r.reject_reason for r in res_m12_call_rej.portfolio.rejected_trades
    }

    # M12b: Same VIX ~ 20.0 admits PUT when min_vix_entry=18.0, min_vix_entry_call=22.0.
    m12_put_spy = _make_rth_bars([m11_day], base_price=690.0, step_per_bar=-0.03, volume=150_000.0)
    m12_put_qqq = _make_rth_bars([m11_day], base_price=626.0, step_per_bar=-0.03, volume=140_000.0)
    m12_put_vix = _make_rth_bars([m11_day], base_price=20.0, step_per_bar=0.005, volume=0.0)
    res_m12_put_ok = InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            account_equity=500_000.0,
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer1=Layer1Config(min_vix_entry=18.0, min_vix_entry_call=22.0),
        )
    ).run({"SPY": m12_put_spy, "QQQ": m12_put_qqq}, vix_5m=m12_put_vix)
    assert res_m12_put_ok.portfolio.summary.trades >= 1

    # M12c: min_vix_entry=22.0, min_vix_entry_call=18.0 admits CALL and rejects PUT.
    res_m12_call_ok = InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            account_equity=500_000.0,
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer1=Layer1Config(min_vix_entry=22.0, min_vix_entry_call=18.0),
            layer2=Layer2Config(defer_vwap_pullback_latch_until_accepted=True),
        )
    ).run({"SPY": m11_spy, "QQQ": m11_qqq}, vix_5m=m11_vix, tick_1m=m11_tick)
    assert res_m12_call_ok.portfolio.summary.trades >= 1

    res_m12_put_rej = InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            account_equity=500_000.0,
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer1=Layer1Config(min_vix_entry=22.0, min_vix_entry_call=18.0),
        )
    ).run({"SPY": m12_put_spy, "QQQ": m12_put_qqq}, vix_5m=m12_put_vix)
    assert res_m12_put_rej.portfolio.summary.trades == 0
    assert "VIX_BELOW_MIN" in {
        r.reject_reason for r in res_m12_put_rej.portfolio.rejected_trades
    }

    # M11: defer_vwap_pullback_latch_until_accepted=False burns latch on Bar A (0 trades);
    # True defers Bar A, accepts Bar B, and latches via mark_signal_accepted (blocking Bar C).
    res_m11_off = InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            account_equity=500_000.0,
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer2=Layer2Config(defer_vwap_pullback_latch_until_accepted=False),
            risk=RiskLimitsConfig(call_time_stop_minutes=25.0, time_stop_max_dte=14),
        )
    ).run({"SPY": m11_spy, "QQQ": m11_qqq}, vix_5m=m11_vix, tick_1m=m11_tick)
    assert (
        sum(1 for t in res_m11_off.telemetry_records if t.setup_type == "CALL_SETUP_B") == 0
    )

    res_m11_on = InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            account_equity=500_000.0,
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer2=Layer2Config(defer_vwap_pullback_latch_until_accepted=True),
            risk=RiskLimitsConfig(call_time_stop_minutes=25.0, time_stop_max_dte=14),
        )
    ).run({"SPY": m11_spy, "QQQ": m11_qqq}, vix_5m=m11_vix, tick_1m=m11_tick)
    cb_m11 = [t for t in res_m11_on.telemetry_records if t.setup_type == "CALL_SETUP_B"]
    assert len(cb_m11) == 1
    assert to_et_timestamp(cb_m11[0].entry_timestamp_et).time() == time(10, 5, 0)
    # Bar A (09:40 ET) is the sole rejection; Bar C (10:40 ET) suppressed by mark_signal_accepted.
    assert len(res_m11_on.portfolio.rejected_trades) == 1


def test_tier2_causal_iv_rank_atm_iv_spread_and_spread_hard_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier 2: causal prior-session IV Rank, ATM IV spread trigger, and spread hard stop."""
    d_days = [date(2026, 6, 15) + timedelta(days=i) for i in range(7)]
    d_days = [d for d in d_days if d.weekday() < 5]  # Mon..Fri (5 sessions)

    # 1. ATM IV threshold isolates QQQ (0.26) into $5 spread while SPY (0.18) stays single-leg.
    ts_now = _ts("2026-06-16 10:00:00")
    exp_1 = date(2026, 6, 17)
    cfg_atm = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            high_atm_iv_spread_threshold=0.24,
            high_vix_spread_threshold=25.0,
            spread_width_min_dollars=5.0,
            spread_width_max_dollars=5.0,
        )
    )
    qqq_chain = OptionChainSnapshot(
        as_of_et=ts_now,
        underlying="QQQ",
        spot_price=500.0,
        contracts=(
            _make_contract(
                as_of_et=ts_now, underlying="QQQ", spot=500.0, expiration=exp_1,
                right="C", strike=498.0, bid=4.98, ask=5.02, iv=0.26, delta=0.62, oi=2000,
            ),
            _make_contract(
                as_of_et=ts_now, underlying="QQQ", spot=500.0, expiration=exp_1,
                right="C", strike=503.0, bid=2.18, ask=2.22, iv=0.26, delta=0.30, oi=2000,
            ),
        ),
    )
    spy_chain = OptionChainSnapshot(
        as_of_et=ts_now,
        underlying="SPY",
        spot_price=600.0,
        contracts=(
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_1,
                right="C", strike=598.0, bid=4.48, ask=4.52, iv=0.18, delta=0.60, oi=2000,
            ),
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_1,
                right="C", strike=603.0, bid=1.98, ask=2.02, iv=0.18, delta=0.30, oi=2000,
            ),
        ),
    )
    qqq_plan = select_option_contract(
        symbol="QQQ", direction="CALL", chain=qqq_chain, config=cfg_atm, vix_value=20.0, atm_iv=0.26
    )
    spy_plan = select_option_contract(
        symbol="SPY", direction="CALL", chain=spy_chain, config=cfg_atm, vix_value=20.0, atm_iv=0.18
    )
    assert qqq_plan is not None and qqq_plan.is_spread_substitution is True
    assert qqq_plan.position_spec.short_strike == pytest.approx(503.0)
    assert spy_plan is not None and spy_plan.is_spread_substitution is False

    # 2. debit_spread_hard_stop_pct = -0.38 allows -30% on spread, stops at -39%.
    sp_pos = OpenOptionPosition(
        trade_id="SP_STOP",
        symbol="QQQ",
        vehicle="QQQ",
        direction="PUT",
        entry_timestamp_et=_ts("2026-06-16 09:50:00"),
        dte_at_entry=2,
        dte_trading_at_entry=2,
        right="P",
        long_strike=502.0,
        short_strike=497.0,
        expiration=date(2026, 6, 18),
        entry_fill_price=2.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=510.0,
        t1_price=497.0,
        t2_price=494.0,
    )
    sp_cfg = RiskLimitsConfig(debit_spread_hard_stop_pct=-0.38, put_hard_premium_stop_pct=-0.25)
    assert (
        evaluate_three_layer_stops(
            sp_pos,
            as_of_et=_ts("2026-06-16 10:05:00"),
            current_mark_mid=1.40,  # -30%
            current_bid=1.38,
            config=sp_cfg,
        ).triggered
        is False
    )
    sp_hit = evaluate_three_layer_stops(
        sp_pos,
        as_of_et=_ts("2026-06-16 10:10:00"),
        current_mark_mid=1.22,  # -39%
        current_bid=1.20,
        config=sp_cfg,
    )
    assert sp_hit.triggered is True
    assert sp_hit.layer == "HARD_PREMIUM_STOP"
    assert sp_hit.is_full_stop is True

    # L-1 (M16): single-leg position at -26% triggers HARD_PREMIUM_STOP (unit + runner intrabar),
    # while zero-risk RUNNER_LOCK spread at mark=0.05 does NOT trigger HARD_PREMIUM_STOP.
    sl_pos = OpenOptionPosition(
        trade_id="SL_STOP",
        symbol="QQQ",
        vehicle="QQQ",
        direction="PUT",
        entry_timestamp_et=_ts("2026-06-16 09:50:00"),
        dte_at_entry=2,
        dte_trading_at_entry=2,
        right="P",
        long_strike=502.0,
        short_strike=None,
        expiration=date(2026, 6, 18),
        entry_fill_price=2.00,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=510.0,
        t1_price=497.0,
        t2_price=494.0,
    )
    sl_hit = evaluate_three_layer_stops(
        sl_pos,
        as_of_et=_ts("2026-06-16 10:05:00"),
        current_mark_mid=1.48,  # -26% <= -25%
        current_bid=1.46,
        config=sp_cfg,
    )
    assert sl_hit.triggered is True
    assert sl_hit.layer == "HARD_PREMIUM_STOP"

    locked_pos = OpenOptionPosition(
        trade_id="RL_SAFE",
        symbol="QQQ",
        vehicle="QQQ",
        direction="PUT",
        entry_timestamp_et=_ts("2026-06-16 09:50:00"),
        dte_at_entry=2,
        dte_trading_at_entry=2,
        right="P",
        long_strike=502.0,
        short_strike=497.0,
        expiration=date(2026, 6, 18),
        entry_fill_price=2.00,
        initial_contracts=2,
        remaining_contracts=1,
        chart_invalidation_level=510.0,
        t1_price=497.0,
        t2_price=494.0,
        runner_lock_active=True,
        locked_short_credit_per_share=2.05,
    )
    assert (
        evaluate_three_layer_stops(
            locked_pos,
            as_of_et=_ts("2026-06-16 10:15:00"),
            current_mark_mid=0.05,
            current_bid=0.04,
            config=sp_cfg,
        ).triggered
        is False
    )

    # Partial-credit RUNNER_LOCK is NOT zero-risk; must use single-leg -25% hard stop (L-3).
    partial_locked_pos = OpenOptionPosition(
        trade_id="RL_PARTIAL",
        symbol="QQQ",
        vehicle="QQQ",
        direction="PUT",
        entry_timestamp_et=_ts("2026-06-16 09:50:00"),
        dte_at_entry=2,
        dte_trading_at_entry=2,
        right="P",
        long_strike=502.0,
        short_strike=497.0,
        expiration=date(2026, 6, 18),
        entry_fill_price=2.00,
        initial_contracts=2,
        remaining_contracts=1,
        chart_invalidation_level=510.0,
        t1_price=497.0,
        t2_price=494.0,
        runner_lock_active=True,
        locked_short_credit_per_share=1.00,
    )
    partial_locked_dec = evaluate_three_layer_stops(
        partial_locked_pos,
        as_of_et=_ts("2026-06-16 10:15:00"),
        current_mark_mid=0.48,
        current_bid=0.46,
        config=sp_cfg,
    )
    assert partial_locked_dec.triggered is True
    assert partial_locked_dec.layer == "HARD_PREMIUM_STOP"

    # Intrabar HARD_PREMIUM_STOP on single-leg replay under debit_spread_hard_stop_pct=-0.38.
    m16_day = date(2026, 6, 16)
    m16_spy = _make_rth_bars([m16_day], base_price=690.0, step_per_bar=-0.02, volume=150_000.0)
    m16_qqq = _make_rth_bars([m16_day], base_price=626.0, step_per_bar=-0.02, volume=140_000.0)
    m16_vix = _make_rth_bars([m16_day], base_price=21.0, step_per_bar=0.01, volume=0.0)
    m16_1m_idx = pd.date_range(
        pd.Timestamp(f"{m16_day.isoformat()} 09:30:00", tz=ET_TZ),
        periods=120,
        freq="1min",
    )
    m16_1m_spy = pd.DataFrame(
        {
            "open": [690.0] * 120,
            "high": [690.2] * 120,
            "low": [689.8] * 120,
            "close": [690.0] * 120,
            "volume": [30_000.0] * 120,
        },
        index=m16_1m_idx,
    )

    class _SlDropPort:
        def __init__(self, entry_close: pd.Timestamp | None = None) -> None:
            self.entry_close = entry_close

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
            exp = m16_day + timedelta(days=2)
            # Drop to -26% (mid=1.48) on the first 1m bar after entry.
            if self.entry_close is not None and ts > self.entry_close:
                bid, ask = 1.47, 1.49
            else:
                bid, ask = 1.99, 2.01
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="P", strike=690.0, bid=bid, ask=ask, iv=0.20, delta=-0.52, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="C", strike=690.0, bid=bid, ask=ask, iv=0.20, delta=0.52, oi=5000,
                    ),
                ),
            )

    m16_cfg = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer3=Layer3Config(max_option_spread_pct_of_mid=0.05),
        risk=sp_cfg,
    )
    m16_probe = InstitutionalShortDteRunner(m16_cfg, chain_port=_SlDropPort()).run(
        {"SPY": m16_spy, "QQQ": m16_qqq},
        bars_1m_by_symbol={"SPY": m16_1m_spy},
        vix_5m=m16_vix,
    )
    assert len(m16_probe.telemetry_records) >= 1
    m16_entry_ts = to_et_timestamp(m16_probe.telemetry_records[0].entry_timestamp_et)
    m16_res = InstitutionalShortDteRunner(m16_cfg, chain_port=_SlDropPort(m16_entry_ts)).run(
        {"SPY": m16_spy, "QQQ": m16_qqq},
        bars_1m_by_symbol={"SPY": m16_1m_spy},
        vix_5m=m16_vix,
    )
    assert len(m16_res.telemetry_records) >= 1
    assert m16_res.telemetry_records[0].exit_reason == "HARD_PREMIUM_STOP"
    assert (
        to_et_timestamp(m16_res.telemetry_records[0].exit_timestamp_et)
        == m16_entry_ts + pd.Timedelta(minutes=1)
    )

    # L-2: 2-lot single-leg trade hits T1 (+25% -> breakeven_stop_active=True), then an
    # intermediate 1m quote drops to -26% (mid=1.48) while 5m close rebounds to 2.05.
    # Must exit at that 1m timestamp via be_protected_hard (T1+BREAKEVEN_STOP),
    # pinning runner.py:1357.
    class _BeProtectedHardPort:
        def __init__(self, entry_close: pd.Timestamp) -> None:
            self.entry_close = entry_close
            self.t1_close = entry_close + pd.Timedelta(minutes=5)
            self.drop_ts = self.t1_close + pd.Timedelta(minutes=1)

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
            exp = m16_day + timedelta(days=2)
            if ts == self.t1_close:
                bid, ask = 2.49, 2.51
            elif ts == self.drop_ts:
                bid, ask = 1.47, 1.49
            elif ts > self.drop_ts:
                bid, ask = 2.04, 2.06
            else:
                bid, ask = 1.99, 2.01
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="P", strike=690.0, bid=bid, ask=ask, iv=0.20, delta=-0.52, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="C", strike=690.0, bid=bid, ask=ask, iv=0.20, delta=0.52, oi=5000,
                    ),
                ),
            )

    m16_be_cfg = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer3=Layer3Config(max_option_spread_pct_of_mid=0.05),
        risk=RiskLimitsConfig(
            debit_spread_hard_stop_pct=-0.38,
            put_hard_premium_stop_pct=-0.25,
            intrabar_breakeven_stop=False,
            put_t1_gain_pct=0.20,
        ),
    )
    m16_be_res = InstitutionalShortDteRunner(
        m16_be_cfg,
        chain_port=_BeProtectedHardPort(m16_entry_ts),
    ).run(
        {"SPY": m16_spy, "QQQ": m16_qqq},
        bars_1m_by_symbol={"SPY": m16_1m_spy},
        vix_5m=m16_vix,
    )
    assert len(m16_be_res.telemetry_records) >= 1
    m16_be_tel = m16_be_res.telemetry_records[0]
    assert m16_be_tel.exit_reason == "T1+BREAKEVEN_STOP"
    assert (
        to_et_timestamp(m16_be_tel.exit_timestamp_et)
        == m16_entry_ts + pd.Timedelta(minutes=6)
    )

    # 3. Causal prior-session IV Rank across replay + Hide-the-Future bit-identity (M17).
    spy_5m = _make_rth_bars(d_days, base_price=690.0, step_per_bar=-0.02, volume=150_000.0)
    qqq_5m = _make_rth_bars(d_days, base_price=626.0, step_per_bar=-0.02, volume=140_000.0)
    vix_5m = _make_rth_bars(d_days, base_price=21.0, step_per_bar=0.01, volume=0.0)

    iv_by_day = {
        d_days[0]: 0.16,
        d_days[1]: 0.18,
        d_days[2]: 0.20,
        d_days[3]: 0.16,
        d_days[4]: 0.25,
    }

    class _IvHistoryPort:
        def __init__(self, overrides: dict[date, float]) -> None:
            self._iv_map = overrides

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
            iv = self._iv_map.get(ts.date(), 0.20)
            exp = ts.date() + timedelta(days=1)
            if exp.weekday() >= 5:
                exp = exp + timedelta(days=7 - exp.weekday())
            k0 = round(spot_price)
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="P", strike=k0, bid=2.98, ask=3.02, iv=iv, delta=-0.55, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="P", strike=k0 - 5.0, bid=2.09, ask=2.11, iv=iv, delta=-0.30, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="C", strike=k0, bid=2.98, ask=3.02, iv=iv, delta=0.55, oi=5000,
                    ),
                ),
            )

    cfg_ivr = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer3=Layer3Config(
            allow_high_iv_put_debit_spread=True,
            high_iv_rank_threshold=60.0,
            high_vix_spread_threshold=50.0,
            iv_rank_lookback_sessions=5,
            iv_rank_min_periods=2,
            spread_width_min_dollars=5.0,
            spread_width_max_dollars=5.0,
        ),
    )
    orig_select = runner_mod.select_option_contract_with_reason
    selected_by_day: dict[date, list[tuple[float | None, str, float | None]]] = {}

    def _spy_select(*args: Any, **kwargs: Any) -> Any:
        res_pair = orig_select(*args, **kwargs)
        plan, _reason = res_pair
        if plan is not None:
            ch: OptionChainSnapshot = kwargs["chain"]
            selected_by_day.setdefault(ch.as_of_et.date(), []).append(
                (
                    kwargs.get("entry_iv_rank"),
                    "debit_spread" if plan.is_spread_substitution else "long_option",
                    plan.position_spec.short_strike,
                )
            )
        return res_pair

    monkeypatch.setattr(runner_mod, "select_option_contract_with_reason", _spy_select)
    res_clean = InstitutionalShortDteRunner(cfg_ivr, chain_port=_IvHistoryPort(iv_by_day)).run(
        {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m, end_date=None
    )
    assert d_days[0] in selected_by_day
    assert d_days[1] in selected_by_day
    assert d_days[2] in selected_by_day
    assert d_days[3] in selected_by_day
    assert all(inst == "long_option" for _r, inst, _ss in selected_by_day[d_days[0]])
    assert all(inst == "long_option" for _r, inst, _ss in selected_by_day[d_days[1]])
    assert any(
        inst == "debit_spread" and ss is not None and ivr == pytest.approx(100.0)
        for ivr, inst, ss in selected_by_day[d_days[2]]
    )
    assert all(
        inst == "long_option" and ivr == pytest.approx(0.0)
        for ivr, inst, _ss in selected_by_day[d_days[3]]
    )

    # True Hide-the-Future without end_date truncation: corrupt OHLC*10, vol*100, and IV on d3..d4.
    spy_corrupt = spy_5m.copy()
    qqq_corrupt = qqq_5m.copy()
    for df_c in (spy_corrupt, qqq_corrupt):
        fut_mask = pd.DatetimeIndex(df_c.index).date >= d_days[3]
        df_c.loc[fut_mask, ["open", "high", "low", "close"]] *= 10.0
        df_c.loc[fut_mask, "volume"] *= 100.0
    corrupt_iv = dict(iv_by_day)
    corrupt_iv[d_days[3]] = 0.99
    corrupt_iv[d_days[4]] = 0.99
    res_corrupt = InstitutionalShortDteRunner(cfg_ivr, chain_port=_IvHistoryPort(corrupt_iv)).run(
        {"SPY": spy_corrupt, "QQQ": qqq_corrupt}, vix_5m=vix_5m, end_date=None
    )
    clean_trades_pre = [
        t
        for t in res_clean.portfolio.trades
        if t.entry_time.date() <= d_days[2] and t.exit_time.date() <= d_days[2]
    ]
    corrupt_trades_pre = [
        t
        for t in res_corrupt.portfolio.trades
        if t.entry_time.date() <= d_days[2] and t.exit_time.date() <= d_days[2]
    ]
    assert clean_trades_pre == corrupt_trades_pre
    clean_rej_pre = [
        r for r in res_clean.portfolio.rejected_trades if r.entry_time.date() <= d_days[2]
    ]
    corrupt_rej_pre = [
        r for r in res_corrupt.portfolio.rejected_trades if r.entry_time.date() <= d_days[2]
    ]
    assert clean_rej_pre == corrupt_rej_pre


def test_tier3_rolling_multi_anchor_avwaps_context_wiring_and_default_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier 3: rolling A/B/C AVWAPs, profile/reclaim wiring, and default invariance."""
    d_days = [
        date(2026, 6, 15),
        date(2026, 6, 16),
        date(2026, 6, 17),
        date(2026, 6, 18),
        date(2026, 6, 19),
    ]
    bars = _make_rth_bars(d_days, base_price=600.0, step_per_bar=0.0, volume=100_000.0)
    et_dates = pd.DatetimeIndex(bars.index).date

    # Engineer deterministic tie-breaks:
    # d0, d1 both share high=610.0 -> d_A must be earliest (d0).
    # d1, d2 both share low=585.0 -> d_B must be latest (d2).
    # d3 has high=608.0 -> d_C on (d_B .. d3] = d3 for session d4.
    bars.loc[et_dates == d_days[0], "high"] = 610.0
    bars.loc[et_dates == d_days[1], "high"] = 610.0
    bars.loc[et_dates == d_days[1], "low"] = 585.0
    bars.loc[et_dates == d_days[2], "low"] = 585.0
    bars.loc[et_dates == d_days[3], "high"] = 608.0

    roll = compute_rolling_multi_anchor_avwaps(bars, lookback_sessions=5)
    assert list(roll.columns) == [
        "avwap_macro_high_A",
        "avwap_climax_low_B",
        "avwap_lower_high_C",
        "climax_low_B_price",
    ]
    # k=0 anchors at d0 open with zero pre-bleed / no intraday low lookahead.
    d0_mask = et_dates == d_days[0]
    assert float(roll.loc[d0_mask, "climax_low_B_price"].iloc[0]) == pytest.approx(
        float(bars.loc[d0_mask, "open"].iloc[0])
    )
    # On d4, verify exact parity with compute_anchored_vwap for d_A=d0, d_B=d2, d_C=d3.
    d4_mask = et_dates == d_days[4]
    exp_a = compute_anchored_vwap(bars, d_days[0]).loc[d4_mask]
    exp_b = compute_anchored_vwap(bars, d_days[2]).loc[d4_mask]
    exp_c = compute_anchored_vwap(bars, d_days[3]).loc[d4_mask]
    pd.testing.assert_series_equal(
        roll.loc[d4_mask, "avwap_macro_high_A"], exp_a, check_names=False
    )
    pd.testing.assert_series_equal(
        roll.loc[d4_mask, "avwap_climax_low_B"], exp_b, check_names=False
    )
    pd.testing.assert_series_equal(
        roll.loc[d4_mask, "avwap_lower_high_C"], exp_c, check_names=False
    )
    assert float(roll.loc[d4_mask, "climax_low_B_price"].iloc[0]) == pytest.approx(585.0)

    # Hide-the-Future: mutating d4 leaves d0..d3 bit-identical.
    mut = bars.copy()
    mut.loc[d4_mask, ["open", "high", "low", "close"]] = 9999.0
    mut.loc[d4_mask, "volume"] = 9e9
    roll_mut = compute_rolling_multi_anchor_avwaps(mut, lookback_sessions=5)
    pd.testing.assert_frame_equal(roll.loc[~d4_mask], roll_mut.loc[~d4_mask])

    # wire_profile_and_reclaim_context populates upper_hvn_edge & reclaim pivots when True.
    spy_2 = _make_rth_bars([d_days[0], d_days[1]], base_price=690.0, step_per_bar=-0.03)
    qqq_2 = _make_rth_bars([d_days[0], d_days[1]], base_price=626.0, step_per_bar=-0.03)
    vix_2 = _make_rth_bars([d_days[0], d_days[1]], base_price=21.5, step_per_bar=0.01, volume=0.0)

    captured_ctxs: list[ClosedBarContext] = []
    orig_eval = SetupStateMachine.evaluate_bar

    def _spy_eval(self: SetupStateMachine, ctx: ClosedBarContext) -> tuple[SetupSignal, ...]:
        if ctx.bar_timestamp_et.date() == d_days[1]:
            captured_ctxs.append(ctx)
        return orig_eval(self, ctx)

    monkeypatch.setattr(SetupStateMachine, "evaluate_bar", _spy_eval)
    InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            primary_symbols=("SPY",),
            layer2=Layer2Config(wire_profile_and_reclaim_context=False),
        )
    ).run({"SPY": spy_2, "QQQ": qqq_2}, vix_5m=vix_2)
    assert captured_ctxs
    assert all(c.primary_reclaim_pivot is None for c in captured_ctxs)
    assert all(c.paired_reclaim_pivot is None for c in captured_ctxs)
    assert all(c.upper_hvn_edge is None for c in captured_ctxs)

    captured_ctxs.clear()
    InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            primary_symbols=("SPY",),
            layer2=Layer2Config(wire_profile_and_reclaim_context=True),
        )
    ).run({"SPY": spy_2, "QQQ": qqq_2}, vix_5m=vix_2)
    assert captured_ctxs
    assert any(c.primary_reclaim_pivot is not None for c in captured_ctxs)
    assert any(c.paired_reclaim_pivot is not None for c in captured_ctxs)

    # M19: rolling_anchor_lookback_sessions runner wiring across 6 June 2026 sessions.
    d_6 = [date(2026, 6, 15) + timedelta(days=i) for i in range(8)]
    d_6 = [d for d in d_6 if d.weekday() < 5][:6]  # Mon 2026-06-15 .. Mon 2026-06-22
    spy_6 = _make_rth_bars(d_6, base_price=600.0, step_per_bar=-0.02, volume=150_000.0)
    qqq_6 = _make_rth_bars(d_6, base_price=520.0, step_per_bar=-0.02, volume=140_000.0)
    vix_6 = _make_rth_bars(d_6, base_price=21.0, step_per_bar=0.01, volume=0.0)
    spy_6_dates = pd.DatetimeIndex(spy_6.index).date
    spy_6.loc[spy_6_dates == d_6[0], "high"] = 612.0
    spy_6.loc[spy_6_dates == d_6[2], "low"] = 582.5
    spy_6.loc[spy_6_dates == d_6[4], "high"] = 609.0
    expected_roll_6 = compute_rolling_multi_anchor_avwaps(spy_6, lookback_sessions=5)
    prior_5_min_low = float(spy_6.loc[spy_6_dates < d_6[5], "low"].min())
    assert prior_5_min_low == pytest.approx(582.5)

    captured_m19: list[ClosedBarContext] = []

    def _spy_m19(self: SetupStateMachine, ctx: ClosedBarContext) -> tuple[SetupSignal, ...]:
        if ctx.bar_timestamp_et.date() == d_6[5]:
            captured_m19.append(ctx)
        return orig_eval(self, ctx)

    monkeypatch.setattr(SetupStateMachine, "evaluate_bar", _spy_m19)
    InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            primary_symbols=("SPY",),
            layer2=Layer2Config(rolling_anchor_lookback_sessions=None),
        )
    ).run({"SPY": spy_6, "QQQ": qqq_6}, vix_5m=vix_6)
    assert captured_m19
    assert all(c.avwap_macro_high_A is None for c in captured_m19)
    assert all(c.avwap_climax_low_B is None for c in captured_m19)
    assert all(c.avwap_lower_high_C is None for c in captured_m19)

    captured_m19.clear()
    InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            primary_symbols=("SPY",),
            layer2=Layer2Config(rolling_anchor_lookback_sessions=5),
        )
    ).run({"SPY": spy_6, "QQQ": qqq_6}, vix_5m=vix_6)
    assert captured_m19
    c_last = captured_m19[0]
    row_ref = expected_roll_6.loc[c_last.bar_timestamp_et - pd.Timedelta(minutes=5)]
    assert c_last.avwap_macro_high_A is not None and math.isfinite(c_last.avwap_macro_high_A)
    assert c_last.avwap_climax_low_B is not None and math.isfinite(c_last.avwap_climax_low_B)
    assert c_last.avwap_lower_high_C is not None and math.isfinite(c_last.avwap_lower_high_C)
    assert c_last.avwap_macro_high_A == pytest.approx(float(row_ref["avwap_macro_high_A"]))
    assert c_last.avwap_climax_low_B == pytest.approx(float(row_ref["avwap_climax_low_B"]))
    assert c_last.avwap_lower_high_C == pytest.approx(float(row_ref["avwap_lower_high_C"]))
    assert c_last.climax_low_B_price == pytest.approx(prior_5_min_low)
    assert c_last.climax_low_B_price != pytest.approx(686.75)

    # Default config invariance & 34-column TradeTelemetryRecord schema check.
    from dataclasses import fields

    default_cfg = InstitutionalOptionsConfig()
    assert default_cfg.layer1.min_vix_entry_call is None
    assert default_cfg.layer1.counter_trend_sizing_mult == 1.0
    assert default_cfg.layer2.defer_vwap_pullback_latch_until_accepted is False
    assert default_cfg.layer2.rolling_anchor_lookback_sessions is None
    assert default_cfg.layer2.wire_profile_and_reclaim_context is False
    assert default_cfg.layer3.high_atm_iv_spread_threshold is None
    assert default_cfg.layer3.max_implied_chart_stop_pct is None
    assert default_cfg.risk.debit_spread_hard_stop_pct is None
    assert default_cfg.risk.intrabar_breakeven_stop is False
    assert default_cfg.risk.single_contract_ratchet_arm_pct is None
    assert default_cfg.risk.eod_unlocked_flatten_mode == "OFF"
    assert default_cfg.risk.selective_trend_require_wall_magnet is False
    assert len(fields(TradeTelemetryRecord)) == 34


def test_wave1_splice_tick_bars_and_cli_1m_session_gap_warning(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Strict ET session-boundary $TICK splice and CLI WARNING on missing 1m RTH sessions."""
    d_oct29 = date(2026, 10, 29)
    d_oct30 = date(2026, 10, 30)
    d_nov02 = date(2026, 11, 2)
    d_nov03 = date(2026, 11, 3)

    # 5m $TICK has Oct 29, Oct 30 (negative values) plus overlapping Nov 02 (+999 sentinel).
    t5_oct = _make_rth_bars([d_oct29, d_oct30], base_price=-250.0, step_per_bar=1.0, volume=0.0)
    t5_nov_sentinel = _make_rth_bars([d_nov02], base_price=999.0, step_per_bar=0.0, volume=0.0)
    tick_5m = pd.concat([t5_oct, t5_nov_sentinel]).sort_index()

    # 1m $TICK starts mid-session at 09:45 on Nov 02 with negative -$325.0 values.
    t1_full = _make_rth_bars(
        [d_nov02, d_nov03], base_price=-325.0, step_per_bar=0.5, volume=0.0, timeframe_minutes=1
    )
    t1_mask = (pd.DatetimeIndex(t1_full.index).date > d_nov02) | (
        pd.DatetimeIndex(t1_full.index).time >= time(9, 45, 0)
    )
    tick_1m = cast(pd.DataFrame, t1_full.loc[t1_mask].copy())

    spliced, info_msg = splice_tick_bars(tick_1m, tick_5m)
    assert spliced is not None
    assert info_msg is not None and info_msg.startswith("INFO:")
    assert "2026-10-29..2026-10-30" in info_msg
    assert "2026-11-02" in info_msg

    sp_idx = pd.DatetimeIndex(spliced.index)
    # Zero intra-session mixing & zero +999 sentinel bleed on Nov 02
    nov02_rows = cast(pd.DataFrame, spliced.loc[sp_idx.date == d_nov02])
    assert pd.DatetimeIndex(nov02_rows.index).time.min() == time(9, 45, 0)
    assert bool((nov02_rows["close"] < 0.0).all())
    assert not bool((spliced["close"] == 999.0).any())
    # Pre-Nov 5m negative values preserved
    oct_rows = cast(pd.DataFrame, spliced.loc[sp_idx.date < d_nov02])
    assert len(oct_rows) == len(t5_oct)
    assert float(oct_rows["close"].iloc[0]) == pytest.approx(float(t5_oct["close"].iloc[0]))
    assert bool((oct_rows["close"] < 0.0).all())

    # CLI warns explicitly when --data-1m-dir lacks earlier 5m RTH session within [start, end]
    dir_5m = tmp_path / "ohlcv_5m"
    dir_1m = tmp_path / "ohlcv_1m"
    store_5m = RthBarStore(dir_5m, timeframe="5m", rth_only=False)
    store_1m = RthBarStore(dir_1m, timeframe="1m", rth_only=False)

    spy_5m = _make_rth_bars([d_oct30, d_nov02], base_price=680.0, step_per_bar=0.05)
    qqq_5m = _make_rth_bars([d_oct30, d_nov02], base_price=610.0, step_per_bar=0.05)
    vix_5m = _make_rth_bars([d_oct30, d_nov02], base_price=20.0, step_per_bar=0.0, volume=0.0)
    store_5m.save_symbol("SPY", spy_5m)
    store_5m.save_symbol("QQQ", qqq_5m)
    store_5m.save_symbol("$VIX_BC", vix_5m)
    RthBarStore(dir_5m, timeframe="5m", rth_only=True).save_symbol("$TICK", tick_5m)

    # Only provide Nov 02 in 1m store (missing Oct 30)
    spy_1m = _make_rth_bars([d_nov02], base_price=680.0, step_per_bar=0.01, timeframe_minutes=1)
    qqq_1m = _make_rth_bars([d_nov02], base_price=610.0, step_per_bar=0.01, timeframe_minutes=1)
    store_1m.save_symbol("SPY", spy_1m)
    store_1m.save_symbol("QQQ", qqq_1m)
    RthBarStore(dir_1m, timeframe="1m", rth_only=True).save_symbol("$TICK", tick_1m)

    capsys.readouterr()
    rc = cli_main(
        [
            "--data-dir",
            str(dir_5m),
            "--data-1m-dir",
            str(dir_1m),
            "--out-dir",
            str(tmp_path / "cli_out"),
            "--start-date",
            "2026-10-30",
            "--end-date",
            "2026-11-02",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "WARNING: 1m data for 'SPY' is missing 1 of 2 RTH session(s)" in out
    assert "2026-10-30" in out
    assert "INFO: Spliced" in out


def test_wave1_runner_same_session_tick_staleness_and_hide_future(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prior-session +650 $TICK never satisfies today's CALL gate or averages into today."""
    d1 = date(2026, 12, 14)
    d2 = date(2026, 12, 15)
    d3 = date(2026, 12, 16)

    spy_all = _make_rth_bars([d1, d2, d3], base_price=680.0, step_per_bar=0.04, volume=150_000.0)
    qqq_all = _make_rth_bars([d1, d2, d3], base_price=615.0, step_per_bar=0.04, volume=140_000.0)
    vix_all = _make_rth_bars([d1, d2, d3], base_price=19.0, step_per_bar=-0.01, volume=0.0)

    # d1 closes at +650 TICK; d2 has ZERO TICK bars; d3 starts at -100 then rises to +450.
    tick_d1 = _make_rth_bars(
        [d1], base_price=650.0, step_per_bar=0.0, volume=0.0, timeframe_minutes=1
    )
    d3_t0 = _ts("2026-12-16 09:30:00")
    d3_late_bars = _make_rth_bars(
        [d3], base_price=450.0, step_per_bar=0.0, volume=0.0, timeframe_minutes=1
    )
    d3_late_bars = cast(
        pd.DataFrame,
        d3_late_bars.loc[pd.DatetimeIndex(d3_late_bars.index).time >= time(10, 0, 0)],
    )
    tick_d3_first = pd.DataFrame(
        {"open": [-100.0], "high": [-100.0], "low": [-100.0], "close": [-100.0], "volume": [0.0]},
        index=pd.DatetimeIndex([d3_t0]),
    )
    tick_df = pd.concat([tick_d1, tick_d3_first, d3_late_bars]).sort_index()

    captured_by_date: dict[date, list[ClosedBarContext]] = {}
    orig_eval = SetupStateMachine.evaluate_bar

    def _spy_eval(self: SetupStateMachine, ctx: ClosedBarContext) -> tuple[SetupSignal, ...]:
        captured_by_date.setdefault(ctx.bar_timestamp_et.date(), []).append(ctx)
        return orig_eval(self, ctx)

    monkeypatch.setattr(SetupStateMachine, "evaluate_bar", _spy_eval)
    cfg = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        daily_trend_bias="BULLISH",
        macro_catalysts_et=(),
    )
    res_clean = InstitutionalShortDteRunner(cfg).run(
        {"SPY": spy_all, "QQQ": qqq_all},
        vix_5m=vix_all,
        tick_1m=tick_df,
    )

    # d2 has zero TICK bars -> all contexts on d2 must have None (no +650 bleed) & 0 CALL entries
    assert d2 in captured_by_date
    assert all(c.tick_close is None for c in captured_by_date[d2])
    assert all(c.tick_3bar_avg is None for c in captured_by_date[d2])
    d2_calls = [
        t for t in res_clean.portfolio.trades if t.entry_time.date() == d2 and t.direction == "long"
    ]
    assert d2_calls == []

    # d3 bar 1 (close 09:35): only 1 TICK bar (-100) in d3 -> sma_3 == -100, never +650 avg.
    assert d3 in captured_by_date
    d3_early = [c for c in captured_by_date[d3] if c.bar_timestamp_et == _ts("2026-12-16 09:35:00")]
    assert d3_early
    for ctx_e in d3_early:
        assert ctx_e.tick_close == pytest.approx(-100.0)
        assert ctx_e.tick_3bar_avg == pytest.approx(-100.0)

    # d3 at 10:05 has valid +450 same-session TICK bars
    d3_valid = [c for c in captured_by_date[d3] if c.bar_timestamp_et == _ts("2026-12-16 10:05:00")]
    assert d3_valid
    for ctx_v in d3_valid:
        assert ctx_v.tick_close == pytest.approx(450.0)
        assert ctx_v.tick_3bar_avg == pytest.approx(450.0)

    # Hide-the-Future: violently corrupt d3 bars & TICK -> d1..d2 trades/rejects stay bit-identical
    spy_mut = spy_all.copy()
    qqq_mut = qqq_all.copy()
    tick_mut = tick_df.copy()
    for df_m in (spy_mut, qqq_mut):
        fut = pd.DatetimeIndex(df_m.index).date >= d3
        df_m.loc[fut, ["open", "high", "low", "close"]] *= 5.0
        df_m.loc[fut, "volume"] *= 50.0
    t_fut = pd.DatetimeIndex(tick_mut.index).date >= d3
    tick_mut.loc[t_fut, ["open", "high", "low", "close"]] = -999.0

    monkeypatch.setattr(SetupStateMachine, "evaluate_bar", orig_eval)
    res_mut = InstitutionalShortDteRunner(cfg).run(
        {"SPY": spy_mut, "QQQ": qqq_mut},
        vix_5m=vix_all,
        tick_1m=tick_mut,
    )
    clean_pre = [
        t
        for t in res_clean.portfolio.trades
        if t.entry_time.date() <= d2 and t.exit_time.date() <= d2
    ]
    mut_pre = [
        t
        for t in res_mut.portfolio.trades
        if t.entry_time.date() <= d2 and t.exit_time.date() <= d2
    ]
    assert clean_pre == mut_pre
    clean_rej_pre = [r for r in res_clean.portfolio.rejected_trades if r.entry_time.date() <= d2]
    mut_rej_pre = [r for r in res_mut.portfolio.rejected_trades if r.entry_time.date() <= d2]
    assert clean_rej_pre == mut_rej_pre


def test_wave4_runner_lock_preserves_entry_option_structure() -> None:
    """Single-leg RUNNER_LOCK preserves long_option structure; spread entry records debit_spread."""
    from dataclasses import fields

    assert len(fields(TradeTelemetryRecord)) == 34

    runner = InstitutionalShortDteRunner(InstitutionalOptionsConfig(primary_symbols=("SPY",)))
    entry_ts = _ts("2026-06-16 09:50:00")
    exit_ts = _ts("2026-06-16 11:00:00")
    sig = SetupSignal(
        symbol="SPY",
        timestamp_et=entry_ts,
        direction="PUT",
        setup_type="PUT_SETUP_A",
        reference_level_name="Intraday_VWAP",
        reference_level_price=690.0,
        chart_invalidation_level=692.0,
        signal_close=689.5,
        rvol_5m=1.4,
        reason="test",
    )
    ladder = TargetLadder(
        t1=687.0,
        t2=684.0,
        runner=680.0,
        t1_z_score=0.4,
        traverses_lvn=True,
        inside_hvn=False,
        driver_tag="AVWAP_LIQ_LVN",
        fib_confluence_flag=False,
        has_gex_wall_magnet=True,
    )
    gex_state = GexRegimeState(
        as_of_et=entry_ts,
        underlying="SPY",
        spot_price=689.5,
        per_strike=(),
        total_gex=-1e6,
        intraday_total_gex=-1e6,
        put_wall=685.0,
        call_wall=695.0,
        gamma_flip=692.0,
        regime="NEGATIVE_GEX",
        sizing_multiplier=1.0,
        used_vix_proxy=False,
    )
    # 1. Single-leg entry that activates RUNNER_LOCK (mutates short_strike != None)
    pos_single = OpenOptionPosition(
        trade_id="W4-RL-SINGLE",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=entry_ts,
        dte_at_entry=2,
        right="P",
        long_strike=690.0,
        short_strike=685.0,
        expiration=date(2026, 6, 18),
        entry_fill_price=2.0,
        initial_contracts=2,
        remaining_contracts=1,
        chart_invalidation_level=692.0,
        t1_price=687.0,
        t2_price=684.0,
        t1_done=True,
        runner_lock_active=True,
        locked_short_credit_per_share=2.05,
        entry_structure="long_option",
    )
    act_single = _ActiveExecutionState(
        position=pos_single,
        signal=sig,
        ladder=ladder,
        gex_state=gex_state,
        vix_entry=21.0,
        tick_at_entry=-200.0,
        em_1d_dollars=5.0,
        entry_iv=0.20,
        entry_delta=-0.50,
        risk_budget_usd=400.0,
        spot_entry=689.5,
        tranche_events=["T1", "RUNNER_LOCK"],
    )
    tr_single, tel_single = runner._finalize_position(
        act_single,
        exit_ts_et=exit_ts,
        exit_price=3.0,
        exit_spot=684.0,
        exit_iv=0.21,
        vix_exit=22.0,
        exit_reason="TARGET_COMPLETE",
        is_full_stop=False,
        risk_tracker=SessionRiskTracker(50_000.0),
    )
    assert tr_single.instrument == "long_option"
    assert tr_single.option_structure == "long_option"
    assert tr_single.short_strike == pytest.approx(685.0)
    assert "RUNNER_LOCK" in tel_single.exit_reason

    # 2. High-IV entry debit spread records debit_spread
    pos_spread = OpenOptionPosition(
        trade_id="W4-RL-SPREAD",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=entry_ts,
        dte_at_entry=2,
        right="P",
        long_strike=690.0,
        short_strike=685.0,
        expiration=date(2026, 6, 18),
        entry_fill_price=2.0,
        initial_contracts=2,
        remaining_contracts=2,
        chart_invalidation_level=692.0,
        t1_price=687.0,
        t2_price=684.0,
        entry_structure="debit_spread",
    )
    act_spread = _ActiveExecutionState(
        position=pos_spread,
        signal=sig,
        ladder=ladder,
        gex_state=gex_state,
        vix_entry=27.0,
        tick_at_entry=-200.0,
        em_1d_dollars=5.0,
        entry_iv=0.28,
        entry_delta=-0.25,
        risk_budget_usd=400.0,
        spot_entry=689.5,
    )
    tr_spread, _tel_spread = runner._finalize_position(
        act_spread,
        exit_ts_et=exit_ts,
        exit_price=2.6,
        exit_spot=686.0,
        exit_iv=0.26,
        vix_exit=25.0,
        exit_reason="EOD_UNLOCKED_FLATTEN",
        is_full_stop=False,
        risk_tracker=SessionRiskTracker(50_000.0),
    )
    assert tr_spread.instrument == "debit_spread"
    assert tr_spread.option_structure == "debit_spread"


def test_wave4_pre_start_date_iv_rank_warmup_and_epoch_rvol_comp_vp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-start IV warmup parity, epoch-reset RVOL, strict warmup NaN safety, and rolling VP."""
    d_days = [
        date(2026, 5, 26),
        date(2026, 5, 27),
        date(2026, 5, 28),
        date(2026, 5, 29),
        date(2026, 6, 1),
        date(2026, 6, 2),
        date(2026, 6, 3),
        date(2026, 6, 4),
        date(2026, 6, 5),
        date(2026, 6, 8),
    ]
    spy_5m = _make_rth_bars(d_days, base_price=690.0, step_per_bar=-0.02, volume=100_000.0)
    qqq_5m = _make_rth_bars(d_days, base_price=626.0, step_per_bar=-0.02, volume=100_000.0)
    vix_5m = _make_rth_bars(d_days, base_price=21.0, step_per_bar=0.01, volume=0.0)

    # Simulate 40x volume jump starting on 2026-06-01 (IEX -> SIP splice date).
    spy_dates = pd.DatetimeIndex(spy_5m.index).date
    spy_5m.loc[spy_dates >= date(2026, 6, 1), "volume"] = 4_000_000.0
    qqq_dates = pd.DatetimeIndex(qqq_5m.index).date
    qqq_5m.loc[qqq_dates >= date(2026, 6, 1), "volume"] = 4_000_000.0

    # Without epoch reset, 2026-06-01 shows ~40x RVOL inflation.
    rvol_no_reset = compute_rvol_5m(spy_5m, lookback_sessions=20, min_periods=2)
    assert float(rvol_no_reset.loc[spy_dates == date(2026, 6, 1)].iloc[0]) == pytest.approx(40.0)

    # With epoch reset on 2026-06-01, warmup restarts cleanly (NaN on first 2 post-splice days).
    rvol_reset = compute_rvol_5m(
        spy_5m,
        lookback_sessions=20,
        min_periods=2,
        epoch_reset_dates=("2026-06-01",),
    )
    assert bool(rvol_reset.loc[spy_dates == date(2026, 6, 1)].isna().all())
    assert bool(rvol_reset.loc[spy_dates == date(2026, 6, 2)].isna().all())
    assert float(rvol_reset.loc[spy_dates == date(2026, 6, 3)].iloc[0]) == pytest.approx(1.0)

    # Strict RVOL warmup blocks put_setup_a_min_rvol=1.0 during NaN warmup.
    captured_rvol: list[float] = []
    orig_eval = SetupStateMachine.evaluate_bar

    def _spy_eval(self: SetupStateMachine, ctx: ClosedBarContext) -> tuple[SetupSignal, ...]:
        if ctx.symbol == "SPY" and ctx.bar_timestamp_et.date() == date(2026, 6, 1):
            captured_rvol.append(ctx.rvol_5m)
        return orig_eval(self, ctx)

    iv_by_day = {
        d_days[0]: 0.14,
        d_days[1]: 0.16,
        d_days[2]: 0.18,
        d_days[3]: 0.22,
        d_days[4]: 0.20,
        d_days[5]: 0.24,
        d_days[6]: 0.15,
        d_days[7]: 0.19,
        d_days[8]: 0.21,
        d_days[9]: 0.23,
    }

    class _WarmupIvPort:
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
            iv = iv_by_day.get(ts.date(), 0.20)
            exp = ts.date() + timedelta(days=1)
            if exp.weekday() >= 5:
                exp = exp + timedelta(days=7 - exp.weekday())
            k0 = round(spot_price)
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="P", strike=k0, bid=2.98, ask=3.02, iv=iv, delta=-0.52, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="P", strike=k0 - 5.0, bid=2.09, ask=2.11, iv=iv, delta=-0.30, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="C", strike=k0, bid=2.98, ask=3.02, iv=iv, delta=0.52, oi=5000,
                    ),
                ),
            )

    cfg_w = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer2=Layer2Config(
            rvol_min_periods=2,
            rvol_epoch_reset_dates=("2026-06-01",),
            strict_rvol_warmup=True,
            put_setup_a_min_rvol=1.0,
        ),
        layer3=Layer3Config(
            iv_rank_lookback_sessions=5,
            iv_rank_min_periods=2,
            vp_composite_lookback_sessions=5,
            allow_high_iv_put_debit_spread=True,
            high_iv_rank_threshold=60.0,
        ),
    )

    monkeypatch.setattr(SetupStateMachine, "evaluate_bar", _spy_eval)
    res_strict = InstitutionalShortDteRunner(cfg_w, chain_port=_WarmupIvPort()).run(
        {"SPY": spy_5m, "QQQ": qqq_5m},
        vix_5m=vix_5m,
        start_date="2026-06-01",
    )
    assert captured_rvol
    assert all(math.isnan(v) for v in captured_rvol)
    june1_trades = [
        t for t in res_strict.portfolio.trades if t.entry_time.date() == date(2026, 6, 1)
    ]
    assert june1_trades == []

    # Verify SQLite NOT NULL persistence succeeds with sanitized rvol (strict blocks all).
    db_path = tmp_path / "w4_telemetry.db"
    TelemetryStore.save_sqlite(res_strict.telemetry_records, db_path)
    assert db_path.exists()

    # Companion run with put_setup_a_min_rvol=0.0 during NaN RVOL warmup persists sanitized 0.0.
    db_open_path = tmp_path / "w4_open_telemetry.db"
    cfg_w_open = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer2=Layer2Config(
            rvol_min_periods=2,
            rvol_epoch_reset_dates=("2026-06-01",),
            strict_rvol_warmup=True,
            put_setup_a_min_rvol=0.0,
        ),
        layer3=Layer3Config(
            iv_rank_lookback_sessions=5,
            iv_rank_min_periods=2,
            vp_composite_lookback_sessions=5,
            allow_high_iv_put_debit_spread=True,
            high_iv_rank_threshold=60.0,
        ),
    )
    res_open = InstitutionalShortDteRunner(cfg_w_open, chain_port=_WarmupIvPort()).run(
        {"SPY": spy_5m, "QQQ": qqq_5m},
        vix_5m=vix_5m,
        start_date="2026-06-01",
        end_date="2026-06-02",
    )
    assert len(res_open.telemetry_records) >= 1
    TelemetryStore.save_sqlite(res_open.telemetry_records, db_open_path)
    loaded = TelemetryStore.load_sqlite(db_open_path)
    assert len(loaded) >= 1
    assert all(r.rvol_5m_at_entry == 0.0 for r in loaded)

    # Pre-start_date IV Rank bit-identity: Day 1 of sliced run matches continuous replay.
    monkeypatch.setattr(SetupStateMachine, "evaluate_bar", orig_eval)
    orig_select = runner_mod.select_option_contract_with_reason
    seen_full: list[float | None] = []
    seen_sliced: list[float | None] = []
    active_sink = seen_full

    def _spy_sel(*args: Any, **kwargs: Any) -> Any:
        ch: OptionChainSnapshot = kwargs["chain"]
        if ch.as_of_et.date() == date(2026, 6, 3):
            active_sink.append(kwargs.get("entry_iv_rank"))
        return orig_select(*args, **kwargs)

    # Keep pre-2026-06-03 sessions flat so no open position carries into 2026-06-03 while
    # still recording every session-close ATM IV into prior_session_atm_ivs.
    pre_d = [d for d in d_days if d < date(2026, 6, 3)]
    post_d = [d for d in d_days if d >= date(2026, 6, 3)]
    spy_iv_cmp = pd.concat(
        [
            _make_rth_bars(pre_d, base_price=690.0, step_per_bar=0.0, volume=100_000.0),
            _make_rth_bars(post_d, base_price=690.0, step_per_bar=-0.02, volume=100_000.0),
        ]
    ).sort_index()
    qqq_iv_cmp = pd.concat(
        [
            _make_rth_bars(pre_d, base_price=626.0, step_per_bar=0.0, volume=100_000.0),
            _make_rth_bars(post_d, base_price=626.0, step_per_bar=-0.02, volume=100_000.0),
        ]
    ).sort_index()
    vix_iv_cmp = pd.concat(
        [
            _make_rth_bars([d_i], base_price=21.0, step_per_bar=0.01, volume=0.0)
            for d_i in d_days
        ]
    ).sort_index()

    cfg_iv_cmp = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer2=Layer2Config(rvol_min_periods=2),
        layer3=Layer3Config(
            iv_rank_lookback_sessions=5,
            iv_rank_min_periods=2,
            vp_composite_lookback_sessions=5,
        ),
    )
    monkeypatch.setattr(runner_mod, "select_option_contract_with_reason", _spy_sel)
    InstitutionalShortDteRunner(cfg_iv_cmp, chain_port=_WarmupIvPort()).run(
        {"SPY": spy_iv_cmp, "QQQ": qqq_iv_cmp}, vix_5m=vix_iv_cmp
    )
    active_sink = seen_sliced
    InstitutionalShortDteRunner(cfg_iv_cmp, chain_port=_WarmupIvPort()).run(
        {"SPY": spy_iv_cmp, "QQQ": qqq_iv_cmp}, vix_5m=vix_iv_cmp, start_date="2026-06-03"
    )
    assert seen_full and seen_sliced
    assert seen_sliced[0] is not None
    assert seen_sliced[0] == pytest.approx(seen_full[0])


def test_wave4_causal_daily_sma_trend_atm_iv_put_gates_and_hide_future() -> None:
    """shift(1) CAUSAL_SMA ignores intraday/future spikes; enforces ATM IV & bull PUT_A gates."""
    base_d = date(2026, 5, 1)
    days: list[date] = []
    cur = base_d
    while len(days) < 25:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)

    # Steady uptrend across days 0..22 so day 23 is BULLISH causally.
    frames: list[pd.DataFrame] = []
    for i, d_i in enumerate(days):
        px = 500.0 + float(i) * 1.5
        frames.append(_make_rth_bars([d_i], base_price=px, step_per_bar=-0.02, volume=150_000.0))
    spy_up = pd.concat(frames).sort_index()
    qqq_up = spy_up.copy()
    vix_low = pd.concat(
        [_make_rth_bars([d_i], base_price=16.0, step_per_bar=0.01, volume=0.0) for d_i in days]
    ).sort_index()

    trend_clean = compute_causal_daily_trend_regime(
        spy_up, fast_sessions=5, slow_sessions=10, fallback_bias="BEARISH"
    )
    target_d = days[22]
    assert trend_clean[target_d.isoformat()] == "BULLISH"

    # Mutate target_d (+15% surge) and days[23:] (10x corruption): target_d regime unchanged.
    spy_mut = spy_up.copy()
    m_idx = pd.DatetimeIndex(spy_mut.index).date
    spy_mut.loc[m_idx == target_d, ["open", "high", "low", "close"]] *= 1.15
    spy_mut.loc[m_idx > target_d, ["open", "high", "low", "close"]] *= 10.0
    trend_mut = compute_causal_daily_trend_regime(
        spy_mut, fast_sessions=5, slow_sessions=10, fallback_bias="BEARISH"
    )
    assert trend_mut[target_d.isoformat()] == trend_clean[target_d.isoformat()]

    # Opposing -25% crash on target_d: shift(1) keeps target_d BULLISH and flips days[23] BEARISH.
    spy_crash = spy_up.copy()
    c_idx = pd.DatetimeIndex(spy_crash.index).date
    spy_crash.loc[c_idx == target_d, ["open", "high", "low", "close"]] *= 0.75
    trend_crash = compute_causal_daily_trend_regime(
        spy_crash, fast_sessions=5, slow_sessions=10, fallback_bias="BEARISH"
    )
    assert trend_crash[target_d.isoformat()] == "BULLISH"
    assert trend_crash[days[23].isoformat()] == "BEARISH"

    # Verify ATM_IV_BELOW_MIN_PUT rejects low-IV PUT entries.
    class _FixedIvPort:
        def __init__(self, iv_val: float) -> None:
            self.iv_val = iv_val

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
            exp = ts.date() + timedelta(days=2)
            k0 = round(spot_price)
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="P", strike=k0, bid=1.99, ask=2.01, iv=self.iv_val,
                        delta=-0.50, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp,
                        right="C", strike=k0, bid=1.99, ask=2.01, iv=self.iv_val,
                        delta=0.50, oi=5000,
                    ),
                ),
            )

    cfg_atm_iv = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer1=Layer1Config(min_atm_iv_entry_put=0.14),
    )
    res_low_iv = InstitutionalShortDteRunner(cfg_atm_iv, chain_port=_FixedIvPort(0.11)).run(
        {"SPY": spy_up, "QQQ": qqq_up}, vix_5m=vix_low, start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert any(
        r.reject_reason == "ATM_IV_BELOW_MIN_PUT" for r in res_low_iv.portfolio.rejected_trades
    )

    # Verify BULL_TREND_PUT_SETUP_A_BLOCKED enforces VIX override.
    cfg_bull_block = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer1=Layer1Config(
            daily_trend_mode="CAUSAL_SMA",
            daily_sma_fast_sessions=5,
            daily_sma_slow_sessions=10,
            block_put_setup_a_in_bull_trend=True,
            bull_trend_put_min_vix=20.0,
            disable_put_wall_magnet_boost_in_bull_trend=True,
            counter_trend_sizing_mult=0.65,
        ),
    )
    res_blocked = InstitutionalShortDteRunner(cfg_bull_block, chain_port=_FixedIvPort(0.20)).run(
        {"SPY": spy_up, "QQQ": qqq_up}, vix_5m=vix_low, start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert any(
        r.reject_reason == "BULL_TREND_PUT_SETUP_A_BLOCKED"
        for r in res_blocked.portfolio.rejected_trades
    )

    # Intraday -25% afternoon crash (>= 14:00 ET) must not flip morning target_d BULL_TREND gate.
    spy_intraday_crash = spy_up.copy()
    ic_idx = pd.DatetimeIndex(spy_intraday_crash.index)
    ic_mask = (ic_idx.date == target_d) & (ic_idx.time >= time(14, 0, 0))
    spy_intraday_crash.loc[ic_mask, ["open", "high", "low", "close"]] *= 0.75
    res_intraday_crash = InstitutionalShortDteRunner(
        cfg_bull_block, chain_port=_FixedIvPort(0.20)
    ).run(
        {"SPY": spy_intraday_crash, "QQQ": qqq_up},
        vix_5m=vix_low,
        start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert any(
        r.reject_reason == "BULL_TREND_PUT_SETUP_A_BLOCKED"
        for r in res_intraday_crash.portfolio.rejected_trades
    )
    vix_hi = pd.concat(
        [_make_rth_bars([d_i], base_price=22.0, step_per_bar=0.01, volume=0.0) for d_i in days]
    ).sort_index()
    res_override = InstitutionalShortDteRunner(cfg_bull_block, chain_port=_FixedIvPort(0.20)).run(
        {"SPY": spy_up, "QQQ": qqq_up}, vix_5m=vix_hi, start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert not any(
        r.reject_reason == "BULL_TREND_PUT_SETUP_A_BLOCKED"
        for r in res_override.portfolio.rejected_trades
    )

    # Suppressing has_gex_wall_magnet boost in BULLISH trend applies dead_zone_put_sizing_mult.
    cfg_sz = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        daily_trend_bias="BEARISH",
        layer1=Layer1Config(disable_put_wall_magnet_boost_in_bull_trend=True),
        risk=RiskLimitsConfig(dead_zone_put_sizing_mult=0.5),
    )
    sz_bull = compute_asymmetric_position_size(
        account_equity=50_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=2.0,
        config=cfg_sz,
        has_gex_wall_magnet=True,
        effective_daily_bias="BULLISH",
    )
    sz_bear = compute_asymmetric_position_size(
        account_equity=50_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=2.0,
        config=cfg_sz,
        has_gex_wall_magnet=True,
        effective_daily_bias="BEARISH",
    )
    assert sz_bull.alloc_pct == pytest.approx(sz_bear.alloc_pct * 0.5)


def test_wave4_non_tick_call_breadth_modes_and_call_b_rvol_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CROSS_INDEX_IMPULSE, BREADTH_ETF_VWAP, TICK_OR_NON_TICK_FALLBACK, and CALL_B RVOL floor."""
    common_kw: dict[str, Any] = {
        "primary_spot": 692.0,
        "primary_vwap": 690.0,
        "primary_reclaim_pivot": None,
        "paired_spot": 628.0,
        "paired_vwap": 625.0,
        "paired_reclaim_pivot": None,
        "vix_close": 18.0,
        "vix_vwap": 19.0,
        "vix_rising_2bars": False,
        "primary_ret_nbar": 0.0012,
        "paired_ret_nbar": 0.0015,
        "call_impulse_min_ret_pct": 0.0008,
    }
    # TICK_STRICT blocks when $TICK is None.
    assert not evaluate_call_alignment_gate(
        **common_kw, tick_close=None, tick_3bar_avg=None, call_breadth_mode="TICK_STRICT"
    ).passed
    # CROSS_INDEX_IMPULSE passes without $TICK when impulse + VWAP + VIX confirm.
    assert evaluate_call_alignment_gate(
        **common_kw, tick_close=None, tick_3bar_avg=None, call_breadth_mode="CROSS_INDEX_IMPULSE"
    ).passed
    # Fails when VIX rising 2 bars.
    rising_kw = dict(common_kw, vix_rising_2bars=True)
    assert not evaluate_call_alignment_gate(
        **rising_kw, tick_close=None, tick_3bar_avg=None, call_breadth_mode="CROSS_INDEX_IMPULSE"
    ).passed
    # BREADTH_ETF_VWAP requires breadth close > VWAP and positive impulse.
    assert evaluate_call_alignment_gate(
        **common_kw,
        tick_close=None,
        tick_3bar_avg=None,
        call_breadth_mode="BREADTH_ETF_VWAP",
        breadth_close=181.0,
        breadth_vwap=180.0,
        breadth_ret_nbar=0.0005,
    ).passed
    assert not evaluate_call_alignment_gate(
        **common_kw,
        tick_close=None,
        tick_3bar_avg=None,
        call_breadth_mode="BREADTH_ETF_VWAP",
        breadth_close=179.5,
        breadth_vwap=180.0,
        breadth_ret_nbar=0.0005,
    ).passed
    # TICK_OR_NON_TICK_FALLBACK respects negative same-session $TICK when present.
    assert not evaluate_call_alignment_gate(
        **common_kw,
        tick_close=-150.0,
        tick_3bar_avg=-100.0,
        call_breadth_mode="TICK_OR_NON_TICK_FALLBACK",
        breadth_close=181.0,
        breadth_vwap=180.0,
        breadth_ret_nbar=0.0005,
    ).passed
    # Falls back to breadth ETF when $TICK is missing.
    assert evaluate_call_alignment_gate(
        **common_kw,
        tick_close=None,
        tick_3bar_avg=None,
        call_breadth_mode="TICK_OR_NON_TICK_FALLBACK",
        breadth_close=181.0,
        breadth_vwap=180.0,
        breadth_ret_nbar=0.0005,
    ).passed

    # CALL_SETUP_B path1 respects call_setup_b_min_rvol.
    liq = SessionLiquidityLevels(
        as_of_et=_ts("2026-06-16 10:05:00"),
        session_date="2026-06-16",
        pdh=None,
        pdl=None,
        pdc=None,
        onh=None,
        onl=None,
        orh_15=695.0,
        orl_15=689.0,
        or_mid=692.0,
        ibh_60=None,
        ibl_60=None,
        unfilled_gap_zones=(),
    )
    ctx_b = ClosedBarContext(
        symbol="SPY",
        bar_timestamp_et=_ts("2026-06-16 10:05:00"),
        is_closed_bar=True,
        open_5m=690.1,
        high_5m=691.5,
        low_5m=690.0,
        close_5m=691.2,
        volume_5m=100_000.0,
        prev_open_5m=689.8,
        prev_high_5m=690.5,
        prev_low_5m=689.7,
        prev_close_5m=690.2,
        rvol_5m=0.8,
        intraday_vwap=690.0,
        vwap_plus1=691.5,
        vwap_minus1=688.5,
        vwap_plus2=693.0,
        vwap_minus2=687.0,
        liquidity=liq,
        paired_spot=628.0,
        paired_vwap=625.0,
        vix_close=18.0,
        vix_vwap=19.0,
        vix_rising_2bars=False,
        tick_close=None,
        tick_3bar_avg=None,
        primary_ret_nbar=0.0015,
        paired_ret_nbar=0.0015,
    )
    sm_floor = SetupStateMachine(
        Layer2Config(call_breadth_mode="CROSS_INDEX_IMPULSE", call_setup_b_min_rvol=1.0)
    )
    assert sm_floor.evaluate_bar(ctx_b) == ()
    sm_open = SetupStateMachine(
        Layer2Config(call_breadth_mode="CROSS_INDEX_IMPULSE", call_setup_b_min_rvol=0.0)
    )
    sigs_open = sm_open.evaluate_bar(ctx_b)
    assert any(s.setup_type == "CALL_SETUP_B" for s in sigs_open)

    # Direct unit test: _same_session_nbar_return must not cross session boundaries.
    d0 = date(2026, 6, 15)
    d1 = date(2026, 6, 16)
    closes_u = np.array([300.0, 300.0, 300.0, 599.0, 598.0, 597.0], dtype=float)
    dates_u = [d0, d0, d0, d1, d1, d1]
    is_rth_u = np.array([True, True, True, True, True, False], dtype=bool)
    assert runner_mod._same_session_nbar_return(
        closes_u, dates_u, is_rth_u, 3, d1, 3, 600.0
    ) == pytest.approx((599.0 - 600.0) / 600.0)
    assert runner_mod._same_session_nbar_return(
        closes_u, dates_u, is_rth_u, 4, d1, 3, 600.0
    ) == pytest.approx((598.0 - 600.0) / 600.0)
    assert runner_mod._same_session_nbar_return(
        closes_u, dates_u, is_rth_u, 5, d1, 3, 600.0
    ) is None
    assert runner_mod._same_session_nbar_return(
        closes_u, dates_u, is_rth_u, 3, d0, 3, 300.0
    ) is None
    assert runner_mod._same_session_nbar_return(
        closes_u, dates_u, is_rth_u, -1, d1, 3, 600.0
    ) is None

    # End-to-end 5-session BREADTH_ETF_VWAP replay:
    # d0 baseline, d1 +100% overnight gap + falling RTH bars, d2 missing breadth,
    # d3 bullish CALL entry, d4 violent future corruption (no end_date truncation).
    d2 = date(2026, 6, 17)
    d3 = date(2026, 6, 18)
    d4 = date(2026, 6, 19)
    all_b_days = [d0, d1, d2, d3, d4]

    spy_b = pd.concat(
        [
            _make_rth_bars([d0], base_price=300.0, step_per_bar=0.0, volume=100_000.0),
            _make_rth_bars([d1], base_price=600.0, step_per_bar=-1.0, volume=100_000.0),
            _make_rth_bars([d2], base_price=580.0, step_per_bar=0.25, volume=100_000.0),
            _make_rth_bars([d3], base_price=600.0, step_per_bar=0.25, volume=200_000.0),
            _make_rth_bars([d4], base_price=620.0, step_per_bar=0.0, volume=100_000.0),
        ]
    ).sort_index()
    qqq_b = pd.concat(
        [
            _make_rth_bars([d0], base_price=260.0, step_per_bar=0.0, volume=100_000.0),
            _make_rth_bars([d1], base_price=520.0, step_per_bar=-0.8, volume=100_000.0),
            _make_rth_bars([d2], base_price=500.0, step_per_bar=0.25, volume=100_000.0),
            _make_rth_bars([d3], base_price=520.0, step_per_bar=0.25, volume=200_000.0),
            _make_rth_bars([d4], base_price=540.0, step_per_bar=0.0, volume=100_000.0),
        ]
    ).sort_index()
    rsp_b = pd.concat(
        [
            _make_rth_bars([d0], base_price=100.0, step_per_bar=0.0, volume=50_000.0),
            _make_rth_bars([d1], base_price=200.0, step_per_bar=-0.3, volume=50_000.0),
            # Omit d2 completely from breadth_5m
            _make_rth_bars([d3], base_price=200.0, step_per_bar=0.10, volume=50_000.0),
            _make_rth_bars([d4], base_price=210.0, step_per_bar=0.0, volume=50_000.0),
        ]
    ).sort_index()
    vix_b = pd.concat(
        [
            _make_rth_bars([d_i], base_price=19.0, step_per_bar=-0.05, volume=0.0)
            for d_i in all_b_days
        ]
    ).sort_index()

    captured_b_ctxs: list[ClosedBarContext] = []
    orig_eval_b = SetupStateMachine.evaluate_bar

    def _spy_eval_b(self: SetupStateMachine, ctx: ClosedBarContext) -> tuple[SetupSignal, ...]:
        if ctx.symbol == "SPY":
            captured_b_ctxs.append(ctx)
        return orig_eval_b(self, ctx)

    cfg_b_replay = InstitutionalOptionsConfig(
        account_equity=500_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer2=Layer2Config(
            rvol_min_periods=1,
            call_breadth_mode="BREADTH_ETF_VWAP",
            call_impulse_lookback_bars=3,
        ),
        risk=RiskLimitsConfig(
            eod_unlocked_flatten_mode="ALL",
            runner_lock_call_gain_pct=10.0,
        ),
    )
    monkeypatch.setattr(SetupStateMachine, "evaluate_bar", _spy_eval_b)
    res_b_clean = InstitutionalShortDteRunner(cfg_b_replay).run(
        {"SPY": spy_b, "QQQ": qqq_b},
        vix_5m=vix_b,
        tick_1m=None,
        breadth_5m=rsp_b,
    )
    monkeypatch.setattr(SetupStateMachine, "evaluate_bar", orig_eval_b)

    d1_morning = [
        c
        for c in captured_b_ctxs
        if c.bar_timestamp_et.date() == d1
        and c.bar_timestamp_et.time() in (time(9, 35, 0), time(9, 40, 0), time(9, 45, 0))
    ]
    assert {c.bar_timestamp_et.time() for c in d1_morning} == {
        time(9, 35, 0),
        time(9, 40, 0),
        time(9, 45, 0),
    }
    for ctx_m in d1_morning:
        assert ctx_m.primary_ret_nbar is not None and ctx_m.primary_ret_nbar < 0.0
        assert ctx_m.paired_ret_nbar is not None and ctx_m.paired_ret_nbar < 0.0
        assert ctx_m.breadth_ret_nbar is not None and ctx_m.breadth_ret_nbar < 0.0
    assert not any(
        t.entry_time.date() == d1 and t.direction == "long" for t in res_b_clean.portfolio.trades
    )

    d2_ctxs = [c for c in captured_b_ctxs if c.bar_timestamp_et.date() == d2]
    assert d2_ctxs
    for ctx_d2 in d2_ctxs:
        assert ctx_d2.breadth_close is None
        assert ctx_d2.breadth_vwap is None
        assert ctx_d2.breadth_ret_nbar is None
    assert not any(
        t.entry_time.date() == d2 and t.direction == "long" for t in res_b_clean.portfolio.trades
    )

    d3_call_trades = [
        t
        for t in res_b_clean.portfolio.trades
        if t.entry_time.date() == d3 and t.direction == "long"
    ]
    assert len(d3_call_trades) >= 1

    # Corrupt d4 violently without end_date truncation; d0..d3 trades & rejections bit-identical.
    spy_b_corrupt = spy_b.copy()
    qqq_b_corrupt = qqq_b.copy()
    rsp_b_corrupt = rsp_b.copy()
    ohlc_cols = ["open", "high", "low", "close"]
    spy_d4 = pd.DatetimeIndex(spy_b_corrupt.index).date == d4
    qqq_d4 = pd.DatetimeIndex(qqq_b_corrupt.index).date == d4
    rsp_d4 = pd.DatetimeIndex(rsp_b_corrupt.index).date == d4
    spy_b_corrupt.loc[spy_d4, ohlc_cols] *= 10.0
    spy_b_corrupt.loc[spy_d4, "volume"] *= 100.0
    qqq_b_corrupt.loc[qqq_d4, ohlc_cols] *= 10.0
    qqq_b_corrupt.loc[qqq_d4, "volume"] *= 100.0
    rsp_b_corrupt.loc[rsp_d4, ohlc_cols] *= 0.01

    res_b_corrupt = InstitutionalShortDteRunner(cfg_b_replay).run(
        {"SPY": spy_b_corrupt, "QQQ": qqq_b_corrupt},
        vix_5m=vix_b,
        tick_1m=None,
        breadth_5m=rsp_b_corrupt,
    )
    clean_t_d03 = [t for t in res_b_clean.portfolio.trades if t.entry_time.date() <= d3]
    corrupt_t_d03 = [t for t in res_b_corrupt.portfolio.trades if t.entry_time.date() <= d3]
    assert corrupt_t_d03 == clean_t_d03
    clean_r_d03 = [
        r for r in res_b_clean.portfolio.rejected_trades if r.entry_time.date() <= d3
    ]
    corrupt_r_d03 = [
        r for r in res_b_corrupt.portfolio.rejected_trades if r.entry_time.date() <= d3
    ]
    assert corrupt_r_d03 == clean_r_d03


def test_wave4_concurrency_cap_primary_order_and_config_roundtrip() -> None:
    """JSON round-trip preserves all Wave 4 fields; cap=1 + PRIMARY_ORDER selects primary first."""
    cfg_rt = InstitutionalOptionsConfig(
        primary_symbols=("SPY", "QQQ"),
        layer1=Layer1Config(
            daily_trend_mode="CAUSAL_SMA",
            daily_sma_fast_sessions=15,
            daily_sma_slow_sessions=40,
            min_atm_iv_entry_put=0.14,
            block_put_setup_a_in_bull_trend=True,
            bull_trend_put_min_vix=20.0,
            block_calls_in_bear_trend=True,
            disable_put_wall_magnet_boost_in_bull_trend=True,
        ),
        layer2=Layer2Config(
            rvol_epoch_reset_dates=("2026-06-01", "2026-03-01", "2026-06-01"),
            strict_rvol_warmup=True,
            call_breadth_mode="TICK_OR_NON_TICK_FALLBACK",
            call_setup_b_min_rvol=1.1,
            call_impulse_lookback_bars=4,
            call_impulse_min_ret_pct=0.001,
        ),
        layer3=Layer3Config(vp_composite_lookback_sessions=30),
        risk=RiskLimitsConfig(
            max_concurrent_same_direction=1,
            same_bar_symbol_priority="PRIMARY_ORDER",
        ),
    )
    assert cfg_rt.layer2.rvol_epoch_reset_dates == ("2026-03-01", "2026-06-01")
    as_dict = cfg_rt.to_dict()
    assert isinstance(as_dict["layer2"]["rvol_epoch_reset_dates"], list)
    reloaded = InstitutionalOptionsConfig.from_json(cfg_rt.to_json())
    assert reloaded == cfg_rt

    # Reject bool for optional int fields in from_dict
    with pytest.raises(ValueError):
        RiskLimitsConfig.from_dict({"max_concurrent_same_direction": True})
    with pytest.raises(ValueError):
        Layer1Config.from_dict({"daily_sma_fast_sessions": True})
    with pytest.raises(ValueError):
        Layer3Config.from_dict({"vp_composite_lookback_sessions": False})

    # PRIMARY_ORDER prioritizes SPY over QQQ when both fire simultaneously; cap=1 rejects 2nd.
    d_day = date(2026, 6, 16)
    spy_5m = _make_rth_bars([d_day], base_price=690.0, step_per_bar=-0.02, volume=150_000.0)
    qqq_5m = _make_rth_bars([d_day], base_price=626.0, step_per_bar=-0.02, volume=150_000.0)
    vix_5m = _make_rth_bars([d_day], base_price=21.0, step_per_bar=0.01, volume=0.0)
    cfg_cap = InstitutionalOptionsConfig(
        account_equity=100_000.0,
        primary_symbols=("SPY", "QQQ"),
        macro_catalysts_et=(),
        risk=RiskLimitsConfig(
            max_concurrent_same_direction=1,
            same_bar_symbol_priority="PRIMARY_ORDER",
        ),
    )
    res_cap = InstitutionalShortDteRunner(cfg_cap).run(
        {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m
    )
    assert res_cap.portfolio.summary.peak_concurrent_positions <= 1
    assert any(
        r.reject_reason == "MAX_CONCURRENT_SAME_DIRECTION"
        for r in res_cap.portfolio.rejected_trades
    )
    assert res_cap.portfolio.trades
    assert res_cap.portfolio.trades[0].symbol == "SPY"


def test_wave4_disjoint_quarterly_walk_forward_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate 12-candidate grid, disjoint WFA folds, 1-lot metrics, stitching, and CLI."""
    base_cfg = InstitutionalOptionsConfig(account_equity=50_000.0, macro_catalysts_et=())
    grid = build_wave4_hypothesis_grid(base_cfg)
    assert len(grid) == 12
    assert grid[0].candidate_id == "C00_uga_control"
    assert grid[-1].candidate_id == "C11_c05_call_tick_fb"
    for spec in grid:
        assert spec.config.layer2.rvol_epoch_reset_dates == ("2026-06-01",)
        assert spec.config.layer2.strict_rvol_warmup is True
        assert spec.config.layer3.vp_composite_lookback_sessions == 30

    assert len(DEFAULT_WAVE4_QUARTERS) == 6
    validate_disjoint_quarters(DEFAULT_WAVE4_QUARTERS)
    with pytest.raises(ValueError):
        validate_disjoint_quarters(
            (
                QuarterSlice("A", "2026-01-02", "2026-03-31"),
                QuarterSlice("B", "2026-03-31", "2026-06-30"),
            )
        )

    anch_folds = build_quarterly_wfa_folds(
        DEFAULT_WAVE4_QUARTERS, ShortDteWalkForwardConfig(train_quarters=1, anchored=True)
    )
    roll_folds = build_quarterly_wfa_folds(
        DEFAULT_WAVE4_QUARTERS, ShortDteWalkForwardConfig(train_quarters=2, anchored=False)
    )
    assert len(anch_folds) == 5
    assert len(roll_folds) == 4
    assert [q.name for q in anch_folds[-1].train_quarters] == ["Q1", "Q2", "Q3", "Q4", "Q5"]
    assert [q.name for q in roll_folds[-1].train_quarters] == ["Q4", "Q5"]

    # 1-lot metrics sanity check
    t1 = TradeRecord(
        symbol="SPY",
        direction="short",
        session_date="2026-06-15",
        trigger_time=_ts("2026-06-15 09:50:00"),
        entry_time=_ts("2026-06-15 09:50:00"),
        exit_time=_ts("2026-06-15 10:15:00"),
        entry_price=2.0,
        entry_fill_price=2.0,
        stop_price=2.5,
        risk_per_share=2.0,
        atr14=5.0,
        session_rvol=1.2,
        bar_rvol=1.2,
        vwap_dist_atr=0.0,
        disp_atr=0.0,
        shares=200,
        risk_shares=200,
        max_vol_shares=200,
        volume_capped=False,
        planned_dollar_risk=400.0,
        actual_dollar_risk=400.0,
        gross_pnl=200.0,
        commission=2.6,
        net_pnl=197.4,
        r_multiple=0.4935,
        mfe_r=0.5,
        mae_r=0.1,
        bars_held=5,
        scale1_hit=True,
        scale2_hit=False,
        exit_reason="T1",
        entry_notional=400.0,
        contracts=2,
    )
    one_l = compute_one_lot_metrics([t1], ["2026-06-15", "2026-06-16"], 50_000.0)
    assert one_l["one_lot_net_pnl"] == pytest.approx(98.7)
    assert math.isinf(one_l["one_lot_pf"])

    # Synthetic 3-quarter WFA end-to-end
    q_syn = (
        QuarterSlice("Q1", "2026-06-15", "2026-06-16"),
        QuarterSlice("Q2", "2026-06-17", "2026-06-18"),
        QuarterSlice("Q3", "2026-06-19", "2026-06-22"),
    )
    all_d = [
        date(2026, 6, 15),
        date(2026, 6, 16),
        date(2026, 6, 17),
        date(2026, 6, 18),
        date(2026, 6, 19),
        date(2026, 6, 22),
    ]
    spy_5m = _make_rth_bars(all_d, base_price=690.0, step_per_bar=-0.02, volume=150_000.0)
    qqq_5m = _make_rth_bars(all_d, base_price=626.0, step_per_bar=-0.02, volume=150_000.0)
    vix_5m = _make_rth_bars(all_d, base_price=21.0, step_per_bar=0.01, volume=0.0)
    two_cands = (
        ShortDteCandidateSpec("C00", 0, "control", base_cfg),
        ShortDteCandidateSpec(
            "C01",
            1,
            "cap1",
            InstitutionalOptionsConfig(
                account_equity=50_000.0,
                macro_catalysts_et=(),
                risk=RiskLimitsConfig(max_concurrent_same_direction=1),
            ),
        ),
    )
    wfa_res = run_short_dte_walk_forward(
        two_cands,
        q_syn,
        ShortDteWalkForwardConfig(train_quarters=1, anchored=True, min_is_trades=1),
        {"SPY": spy_5m, "QQQ": qqq_5m},
        vix_5m=vix_5m,
    )
    assert len(wfa_res.folds_df) == 2
    assert len(wfa_res.candidate_quarter_matrix) == 6

    # Reject overlapping session_date in stitch_quarter_evaluations
    from rth_backtest.strategies.institutional_short_dte.walk_forward import QuarterCandidateEval

    dup_ev = QuarterCandidateEval(
        candidate_id="C00",
        complexity_rank=0,
        quarter=q_syn[0],
        result=InstitutionalShortDteRunner(base_cfg).run(
            {"SPY": spy_5m, "QQQ": qqq_5m},
            vix_5m=vix_5m,
            start_date="2026-06-15",
            end_date="2026-06-16",
        ),
        one_lot_metrics=one_l,
    )
    with pytest.raises(ValueError):
        stitch_quarter_evaluations([dup_ev, dup_ev], account_equity=50_000.0)

    # Reject duplicate candidate_ids in both WFA entrypoints and validate blank rejection.
    dup_cands = (
        ShortDteCandidateSpec("C00", 0, "first", base_cfg),
        ShortDteCandidateSpec("C00", 1, "dup", base_cfg),
    )
    with pytest.raises(ValueError, match="Duplicate candidate_id"):
        run_short_dte_walk_forward(
            dup_cands,
            q_syn,
            ShortDteWalkForwardConfig(train_quarters=1, anchored=True, min_is_trades=1),
            {"SPY": spy_5m, "QQQ": qqq_5m},
            vix_5m=vix_5m,
        )
    with pytest.raises(ValueError, match="Duplicate candidate_id"):
        evaluate_candidates_by_quarter(
            dup_cands,
            q_syn,
            {"SPY": spy_5m, "QQQ": qqq_5m},
            vix_5m=vix_5m,
        )
    with pytest.raises(ValueError, match="non-empty"):
        validate_unique_candidates((ShortDteCandidateSpec("   ", 0, "blank", base_cfg),))

    # Extended-hours 19:55 ET sentinel bar must not leak into END_OF_BACKTEST flatten.
    ext_d = date(2026, 6, 16)
    ext_ts = to_et_timestamp(datetime.combine(ext_d, time(19, 55, 0)))
    ext_row = pd.DataFrame(
        [{"open": 999.0, "high": 999.0, "low": 999.0, "close": 999.0, "volume": 1_000.0}],
        index=pd.DatetimeIndex([ext_ts], name="timestamp"),
    )
    spy_ext = pd.concat([spy_5m.loc[pd.DatetimeIndex(spy_5m.index).date <= ext_d], ext_row])
    qqq_ext = pd.concat([qqq_5m.loc[pd.DatetimeIndex(qqq_5m.index).date <= ext_d], ext_row])
    vix_ext = vix_5m.loc[pd.DatetimeIndex(vix_5m.index).date <= ext_d]
    cfg_eob = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer3=Layer3Config(default_dte_tier="3_5_DTE"),
        risk=RiskLimitsConfig(
            eod_unlocked_flatten_mode="OFF",
            time_stop_max_dte=-1,
        ),
    )
    res_eob = InstitutionalShortDteRunner(cfg_eob).run(
        {"SPY": spy_ext, "QQQ": qqq_ext},
        vix_5m=vix_ext,
        start_date="2026-06-15",
        end_date="2026-06-16",
    )
    eob_recs = [r for r in res_eob.telemetry_records if r.exit_reason == "END_OF_BACKTEST"]
    assert eob_recs
    for rec in eob_recs:
        assert to_et_timestamp(rec.exit_timestamp_et).time() == time(16, 0, 0)
        assert rec.spot_exit < 900.0

    # CLI smoke test on compact 2-candidate / 3-quarter fixture (72 -> 6 runs).
    monkeypatch.setattr(wfa_cli_mod, "DEFAULT_WAVE4_QUARTERS", q_syn)
    monkeypatch.setattr(wfa_cli_mod, "build_wave4_hypothesis_grid", lambda _cfg: two_cands)
    d_5m = tmp_path / "ohlcv_5m"
    store_5m = RthBarStore(d_5m, timeframe="5m", rth_only=False)
    store_5m.save_symbol("SPY", spy_5m)
    store_5m.save_symbol("QQQ", qqq_5m)
    store_5m.save_symbol("$VIX", vix_5m)
    out_wfa = tmp_path / "wfa_out"
    rc = wfa_cli_main(
        [
            "--data-dir",
            str(d_5m),
            "--out-dir",
            str(out_wfa),
            "--vix-symbol",
            "$VIX",
            "--train-quarters-rolling",
            "1",
            "--min-is-trades",
            "1",
        ]
    )
    assert rc == 0
    assert (out_wfa / "candidate_quarter_matrix.csv").exists()
    anch_folds_df = pd.read_csv(out_wfa / "wfa_anchored_5fold.csv")
    roll_folds_df = pd.read_csv(out_wfa / "wfa_rolling_4fold.csv")
    assert not anch_folds_df.empty
    assert not roll_folds_df.empty
    assert (out_wfa / "oos_anchored_summary.json").stat().st_size > 2
    assert (out_wfa / "oos_rolling_summary.json").stat().st_size > 2


def test_wave5_config_roundtrip_and_validation() -> None:
    """Validate legacy defaults, JSON round-trip, and bounds/bool checks for Wave 5 config."""
    base = InstitutionalOptionsConfig()
    assert base.layer1.block_put_setup_b_in_bull_trend is False
    assert base.layer2.enable_put_setup_b is True
    assert base.layer2.put_setup_b_retest_min_rvol == 0.0
    assert base.layer3.enforce_debit_spread_delta_band is False
    assert base.layer3.debit_spread_max_leg_spread_dollars is None
    assert base.layer3.debit_spread_fallback_to_long_option is False
    assert base.layer3.min_contract_iv_put is None
    assert base.layer3.apply_chart_stop_geometry_to_spreads is False
    wf_base = ShortDteWalkForwardConfig()
    assert wf_base.min_is_trades_per_quarter is None
    assert wf_base.use_modified_sharpe is False

    cfg = InstitutionalOptionsConfig(
        layer1=Layer1Config(block_put_setup_b_in_bull_trend=True),
        layer2=Layer2Config(enable_put_setup_b=False, put_setup_b_retest_min_rvol=1.05),
        layer3=Layer3Config(
            enforce_debit_spread_delta_band=True,
            debit_spread_max_leg_spread_dollars=0.12,
            debit_spread_fallback_to_long_option=True,
            min_contract_iv_put=0.14,
            apply_chart_stop_geometry_to_spreads=True,
        ),
    )
    as_dict = cfg.to_dict()
    assert as_dict["layer1"]["block_put_setup_b_in_bull_trend"] is True
    assert as_dict["layer2"]["enable_put_setup_b"] is False
    assert as_dict["layer2"]["put_setup_b_retest_min_rvol"] == pytest.approx(1.05)
    assert as_dict["layer3"]["enforce_debit_spread_delta_band"] is True
    assert as_dict["layer3"]["debit_spread_max_leg_spread_dollars"] == pytest.approx(0.12)
    assert as_dict["layer3"]["debit_spread_fallback_to_long_option"] is True
    assert as_dict["layer3"]["min_contract_iv_put"] == pytest.approx(0.14)
    assert as_dict["layer3"]["apply_chart_stop_geometry_to_spreads"] is True
    assert InstitutionalOptionsConfig.from_json(cfg.to_json()) == cfg

    # Float validation in __post_init__ and from_dict
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            Layer2Config(put_setup_b_retest_min_rvol=bad)
        with pytest.raises(ValueError):
            Layer2Config.from_dict({"put_setup_b_retest_min_rvol": bad})
    for bad in (0.0, -0.05, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            Layer3Config(debit_spread_max_leg_spread_dollars=bad)
        with pytest.raises(ValueError):
            Layer3Config.from_dict({"debit_spread_max_leg_spread_dollars": bad})
        with pytest.raises(ValueError):
            Layer3Config(min_contract_iv_put=bad)
        with pytest.raises(ValueError):
            Layer3Config.from_dict({"min_contract_iv_put": bad})

    # Bool rejection in from_dict / __post_init__
    for bad_bool in (True, False):
        with pytest.raises(ValueError):
            Layer2Config.from_dict({"put_setup_b_retest_min_rvol": bad_bool})
        with pytest.raises(ValueError):
            Layer3Config.from_dict({"debit_spread_max_leg_spread_dollars": bad_bool})
        with pytest.raises(ValueError):
            Layer3Config.from_dict({"min_contract_iv_put": bad_bool})
        with pytest.raises(ValueError):
            Layer3Config.from_dict({"min_option_open_interest": bad_bool})
        with pytest.raises(ValueError):
            Layer3Config.from_dict({"iv_rank_lookback_sessions": bad_bool})
        with pytest.raises(ValueError):
            Layer3Config.from_dict({"iv_rank_min_periods": bad_bool})
        with pytest.raises(ValueError):
            ShortDteWalkForwardConfig(min_is_trades_per_quarter=bad_bool)
    with pytest.raises(ValueError):
        ShortDteWalkForwardConfig(min_is_trades_per_quarter=0)


def test_wave5_debit_spread_delta_band_leg_spread_fallback_and_contract_iv() -> None:
    """Strict spread delta band, ITM leg spread cap, fallback, contract IV, and stop geometry."""
    as_of = _ts("2026-06-16 10:00:00")
    exp = date(2026, 6, 18)
    spot = 600.0

    # 1. OTM-only spread legs (-0.20/-0.12) vs chain adding a valid -0.50 single-leg put ($0.04)
    otm_only_chain = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=spot,
        contracts=(
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                right="P", strike=590.0, bid=1.50, ask=1.52, iv=0.22, delta=-0.20, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                right="P", strike=584.0, bid=1.00, ask=1.02, iv=0.22, delta=-0.12, oi=5000,
            ),
        ),
    )
    otm_plus_atm_chain = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=spot,
        contracts=(
            *otm_only_chain.contracts,
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                right="P", strike=599.0, bid=3.00, ask=3.04, iv=0.22, delta=-0.50, oi=5000,
            ),
        ),
    )
    cfg_legacy = InstitutionalOptionsConfig(
        layer3=Layer3Config(allow_high_iv_put_debit_spread=True)
    )
    p_leg, r_leg = select_option_contract_with_reason(
        symbol="SPY", direction="PUT", chain=otm_only_chain, config=cfg_legacy, vix_value=28.0
    )
    assert p_leg is not None and r_leg == ""
    assert p_leg.position_spec.structure == "debit_spread"
    assert abs(p_leg.position_spec.entry_delta) < 0.15

    cfg_strict_no_fb = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            allow_high_iv_put_debit_spread=True,
            enforce_debit_spread_delta_band=True,
            debit_spread_fallback_to_long_option=False,
        )
    )
    p_none, r_none = select_option_contract_with_reason(
        symbol="SPY",
        direction="PUT",
        chain=otm_plus_atm_chain,
        config=cfg_strict_no_fb,
        vix_value=28.0,
    )
    assert p_none is None
    assert r_none == "OPTION_SPREAD_DELTA_BAND_MISSING"

    cfg_strict_fb = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            allow_high_iv_put_debit_spread=True,
            enforce_debit_spread_delta_band=True,
            debit_spread_fallback_to_long_option=True,
        )
    )
    p_fb, r_fb = select_option_contract_with_reason(
        symbol="SPY",
        direction="PUT",
        chain=otm_plus_atm_chain,
        config=cfg_strict_fb,
        vix_value=28.0,
    )
    assert p_fb is not None and r_fb == ""
    assert p_fb.position_spec.structure == "long_option"
    assert p_fb.position_spec.long_strike == 599.0
    assert p_fb.position_spec.short_strike is None

    # 1b. Out-of-band long (-0.48) + valid short (-0.30, $6 width, net_delta=0.18 >= 0.15):
    #     kills M1 (`long_cands = exp_pool` fallback) under enforce_debit_spread_delta_band=True.
    oob_long_valid_short_chain = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=spot,
        contracts=(
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                right="P", strike=599.0, bid=3.00, ask=3.04, iv=0.22, delta=-0.48, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                right="P", strike=593.0, bid=1.60, ask=1.62, iv=0.22, delta=-0.30, oi=5000,
            ),
        ),
    )
    p_m1_leg, r_m1_leg = select_option_contract_with_reason(
        symbol="SPY",
        direction="PUT",
        chain=oob_long_valid_short_chain,
        config=cfg_legacy,
        vix_value=28.0,
    )
    assert p_m1_leg is not None and r_m1_leg == ""
    assert p_m1_leg.position_spec.structure == "debit_spread"
    assert p_m1_leg.position_spec.long_strike == 599.0
    assert p_m1_leg.position_spec.short_strike == 593.0

    p_m1_none, r_m1_none = select_option_contract_with_reason(
        symbol="SPY",
        direction="PUT",
        chain=oob_long_valid_short_chain,
        config=cfg_strict_no_fb,
        vix_value=28.0,
    )
    assert p_m1_none is None
    assert r_m1_none == "OPTION_SPREAD_DELTA_BAND_MISSING"

    p_m1_fb, r_m1_fb = select_option_contract_with_reason(
        symbol="SPY",
        direction="PUT",
        chain=oob_long_valid_short_chain,
        config=cfg_strict_fb,
        vix_value=28.0,
    )
    assert p_m1_fb is not None and r_m1_fb == ""
    assert p_m1_fb.position_spec.structure == "long_option"
    assert p_m1_fb.position_spec.long_strike == 599.0
    assert p_m1_fb.position_spec.short_strike is None

    # 1c. Valid long (-0.60) + out-of-band short (-0.20, $6 width, net_delta=0.40 >= 0.15):
    #     symmetrically isolates short-leg delta-band guard from net_delta >= 0.15.
    valid_long_oob_short_chain = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=spot,
        contracts=(
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                right="P", strike=603.0, bid=5.48, ask=5.52, iv=0.22, delta=-0.60, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                right="P", strike=597.0, bid=1.50, ask=1.52, iv=0.22, delta=-0.20, oi=5000,
            ),
        ),
    )
    p_s_leg, r_s_leg = select_option_contract_with_reason(
        symbol="SPY",
        direction="PUT",
        chain=valid_long_oob_short_chain,
        config=cfg_legacy,
        vix_value=28.0,
    )
    assert p_s_leg is not None and r_s_leg == ""
    assert p_s_leg.position_spec.structure == "debit_spread"
    assert p_s_leg.position_spec.long_strike == 603.0
    assert p_s_leg.position_spec.short_strike == 597.0

    p_s_none, r_s_none = select_option_contract_with_reason(
        symbol="SPY",
        direction="PUT",
        chain=valid_long_oob_short_chain,
        config=cfg_strict_no_fb,
        vix_value=28.0,
    )
    assert p_s_none is None
    assert r_s_none == "OPTION_SPREAD_DELTA_BAND_MISSING"

    p_s_fb, r_s_fb = select_option_contract_with_reason(
        symbol="SPY",
        direction="PUT",
        chain=valid_long_oob_short_chain,
        config=cfg_strict_fb,
        vix_value=28.0,
    )
    assert p_s_fb is not None and r_s_fb == ""
    assert p_s_fb.position_spec.structure == "long_option"
    assert p_s_fb.position_spec.long_strike == 603.0
    assert p_s_fb.position_spec.short_strike is None

    # 2. Out-of-band short leg & <0.15 net-delta pair rejected when strict
    narrow_delta_chain = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=spot,
        contracts=(
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                right="P", strike=602.0, bid=5.98, ask=6.02, iv=0.22, delta=-0.48, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                right="P", strike=596.0, bid=3.00, ask=3.04, iv=0.22, delta=-0.38, oi=5000,
            ),
        ),
    )
    cfg_narrow = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            allow_high_iv_put_debit_spread=True,
            enforce_debit_spread_delta_band=True,
            debit_spread_put_long_delta=(0.45, 0.55),
            debit_spread_put_short_delta=(0.35, 0.42),
        )
    )
    p_nd, r_nd = select_option_contract_with_reason(
        symbol="SPY", direction="PUT", chain=narrow_delta_chain, config=cfg_narrow, vix_value=28.0
    )
    assert p_nd is None
    assert r_nd == "OPTION_SPREAD_DELTA_BAND_MISSING"

    # 3. ITM $0.08 spread (1.33% of $6.00 mid) admitted under $0.12 cap even when $0.05 empty;
    #    $0.08 spread on $2.50 mid (3.2% > 2%) rejected; fallback still enforces $0.05.
    wide_itm_chain = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=spot,
        contracts=(
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                right="P", strike=604.0, bid=5.96, ask=6.04, iv=0.22, delta=-0.60, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                right="P", strike=597.0, bid=2.46, ask=2.54, iv=0.22, delta=-0.30, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                right="P", strike=596.0, bid=3.07, ask=3.13, iv=0.22, delta=-0.30, oi=5000,
            ),
        ),
    )
    cfg_cap12 = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            allow_high_iv_put_debit_spread=True,
            enforce_debit_spread_delta_band=True,
            debit_spread_max_leg_spread_dollars=0.12,
            debit_spread_fallback_to_long_option=True,
        )
    )
    p_itm, r_itm = select_option_contract_with_reason(
        symbol="SPY", direction="PUT", chain=wide_itm_chain, config=cfg_cap12, vix_value=28.0
    )
    assert p_itm is not None and r_itm == ""
    assert p_itm.position_spec.structure == "debit_spread"
    assert p_itm.position_spec.long_strike == 604.0
    # 597.0 has $0.08 / $2.50 = 3.2% > 2%, so 596.0 ($0.06 / $3.00 = 2.0%) must be chosen
    assert p_itm.position_spec.short_strike == 596.0

    # If only $0.08 / $2.50 short leg exists, spread fails and $0.05 fallback pool is empty
    pct_fail_chain = OptionChainSnapshot(
        as_of_et=as_of,
        underlying="SPY",
        spot_price=spot,
        contracts=wide_itm_chain.contracts[:2],
    )
    p_pf, r_pf = select_option_contract_with_reason(
        symbol="SPY", direction="PUT", chain=pct_fail_chain, config=cfg_cap12, vix_value=28.0
    )
    assert p_pf is None
    assert r_pf == "OPTION_LIQUIDITY_FILTER"

    # 4. min_contract_iv_put blocks low-IV PUT (spread & long_option), allows IV=0.14 & CALL
    def _iv_chain(iv_val: float, right: OptionRight) -> OptionChainSnapshot:
        sgn = -1.0 if right == "P" else 1.0
        k_long = 602.0 if right == "P" else 598.0
        k_short = 595.0 if right == "P" else 605.0
        return OptionChainSnapshot(
            as_of_et=as_of,
            underlying="SPY",
            spot_price=spot,
            contracts=(
                _make_contract(
                    as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                    right=right, strike=k_long, bid=5.98, ask=6.02, iv=iv_val,
                    delta=sgn * 0.60, oi=5000,
                ),
                _make_contract(
                    as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                    right=right, strike=k_short, bid=2.00, ask=2.04, iv=iv_val,
                    delta=sgn * 0.30, oi=5000,
                ),
                _make_contract(
                    as_of_et=as_of, underlying="SPY", spot=spot, expiration=exp,
                    right=right, strike=600.0, bid=3.00, ask=3.04, iv=iv_val,
                    delta=sgn * 0.50, oi=5000,
                ),
            ),
        )

    cfg_min_iv = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            allow_high_iv_put_debit_spread=True,
            enforce_debit_spread_delta_band=True,
            min_contract_iv_put=0.14,
        )
    )
    assert select_option_contract_with_reason(
        symbol="SPY", direction="PUT", chain=_iv_chain(0.11, "P"), config=cfg_min_iv, vix_value=28.0
    ) == (None, "CONTRACT_IV_BELOW_MIN_PUT")
    assert select_option_contract_with_reason(
        symbol="SPY", direction="PUT", chain=_iv_chain(0.11, "P"), config=cfg_min_iv, vix_value=18.0
    ) == (None, "CONTRACT_IV_BELOW_MIN_PUT")
    p_iv_ok, r_iv_ok = select_option_contract_with_reason(
        symbol="SPY", direction="PUT", chain=_iv_chain(0.14, "P"), config=cfg_min_iv, vix_value=28.0
    )
    assert p_iv_ok is not None and r_iv_ok == ""
    p_call_ok, r_call_ok = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=_iv_chain(0.11, "C"),
        config=cfg_min_iv, vix_value=28.0,
    )
    assert p_call_ok is not None and r_call_ok == ""

    # 5. Runner-level apply_chart_stop_geometry_to_spreads
    class _SpreadIvPort:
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
            c_exp = ts.date() + timedelta(days=2)
            k0 = round(spot_price)
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=c_exp,
                        right="P", strike=k0 + 2.0, bid=5.96, ask=6.04, iv=0.28,
                        delta=-0.60, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=c_exp,
                        right="P", strike=k0 - 5.0, bid=2.00, ask=2.04, iv=0.28,
                        delta=-0.30, oi=5000,
                    ),
                ),
            )

    d_day = date(2026, 6, 16)
    spy_5m = _make_rth_bars([d_day], base_price=690.0, step_per_bar=-0.05, volume=150_000.0)
    qqq_5m = _make_rth_bars([d_day], base_price=626.0, step_per_bar=-0.05, volume=150_000.0)
    vix_hi = _make_rth_bars([d_day], base_price=28.0, step_per_bar=0.02, volume=0.0)

    cfg_cs_off = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer3=Layer3Config(
            allow_high_iv_put_debit_spread=True,
            enforce_debit_spread_delta_band=True,
            debit_spread_max_leg_spread_dollars=0.12,
            max_implied_chart_stop_pct=0.01,
            apply_chart_stop_geometry_to_spreads=False,
        ),
    )
    res_cs_off = InstitutionalShortDteRunner(cfg_cs_off, chain_port=_SpreadIvPort()).run(
        {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_hi
    )
    assert not any(
        r.reject_reason == "CHART_STOP_GEOMETRY_TOO_WIDE"
        for r in res_cs_off.portfolio.rejected_trades
    )
    assert any(t.option_structure == "debit_spread" for t in res_cs_off.portfolio.trades)

    cfg_cs_on = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer3=Layer3Config(
            allow_high_iv_put_debit_spread=True,
            enforce_debit_spread_delta_band=True,
            debit_spread_max_leg_spread_dollars=0.12,
            max_implied_chart_stop_pct=0.01,
            apply_chart_stop_geometry_to_spreads=True,
        ),
    )
    res_cs_on = InstitutionalShortDteRunner(cfg_cs_on, chain_port=_SpreadIvPort()).run(
        {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_hi
    )
    assert any(
        r.reject_reason == "CHART_STOP_GEOMETRY_TOO_WIDE"
        for r in res_cs_on.portfolio.rejected_trades
    )


def test_wave5_put_setup_b_bull_trend_retest_rvol_and_opposing_shock() -> None:
    """PUT_SETUP_B retest RVOL preserves pending latch, toggle disables, and shift(1) holds."""
    # 1. SetupStateMachine unit check: low-RVOL retest does not clear pending breakdown
    liq = SessionLiquidityLevels(
        as_of_et=_ts("2026-06-16 09:50:00"),
        session_date="2026-06-16",
        pdh=505.0, pdl=500.0, pdc=502.0, onh=None, onl=None,
        orh_15=503.0, orl_15=500.5, or_mid=501.75, ibh_60=None, ibl_60=None,
        unfilled_gap_zones=(),
    )

    def _ctx(
        ts_str: str, o: float, h: float, lo: float, c: float, prev_c: float, rvol: float
    ) -> ClosedBarContext:
        return ClosedBarContext(
            symbol="SPY",
            bar_timestamp_et=_ts(ts_str),
            is_closed_bar=True,
            open_5m=o, high_5m=h, low_5m=lo, close_5m=c, volume_5m=100_000.0,
            prev_open_5m=prev_c, prev_high_5m=prev_c + 0.1,
            prev_low_5m=prev_c - 0.1, prev_close_5m=prev_c,
            rvol_5m=rvol,
            intraday_vwap=502.0,
            vwap_plus1=504.0, vwap_minus1=497.0,
            vwap_plus2=506.0, vwap_minus2=495.0,
            liquidity=liq,
            paired_spot=400.0, paired_vwap=402.0,
            vix_close=18.0, vix_vwap=17.5, vix_rising_2bars=True,
        )

    sm = SetupStateMachine(Layer2Config(put_setup_b_retest_min_rvol=1.0, rvol_breakout_min=1.25))
    # Phase 1: break below PDL=500.0 on RVOL=1.50
    s0 = sm.evaluate_bar(_ctx("2026-06-16 09:50:00", 500.2, 500.3, 499.1, 499.2, 500.2, 1.50))
    assert not any(s.setup_type == "PUT_SETUP_B" for s in s0)
    # Bar+1 retest at RVOL=0.75 -> blocked, pending NOT deleted
    s1 = sm.evaluate_bar(_ctx("2026-06-16 09:55:00", 499.8, 500.0, 499.3, 499.4, 499.2, 0.75))
    assert not any(s.setup_type == "PUT_SETUP_B" for s in s1)
    # Bar+2 retest at RVOL=1.30 -> emits PUT_SETUP_B
    s2 = sm.evaluate_bar(_ctx("2026-06-16 10:00:00", 499.8, 500.0, 499.2, 499.3, 499.4, 1.30))
    assert any(s.setup_type == "PUT_SETUP_B" for s in s2)

    # enable_put_setup_b=False clears pending breakdowns and emits zero PUT_SETUP_B
    sm_off = SetupStateMachine(Layer2Config(enable_put_setup_b=False))
    sm_off.evaluate_bar(_ctx("2026-06-16 09:50:00", 500.2, 500.3, 499.1, 499.2, 500.2, 1.50))
    s_off = sm_off.evaluate_bar(_ctx("2026-06-16 09:55:00", 499.8, 500.0, 499.3, 499.4, 499.2, 1.5))
    assert not any(s.setup_type == "PUT_SETUP_B" for s in s_off)

    # 2. Multi-session runner replay: craft clean PUT_SETUP_B breakdown + retest on target_d
    base_d = date(2026, 5, 1)
    days: list[date] = []
    cur = base_d
    while len(days) < 25:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    target_d = days[22]

    spy_frames: list[pd.DataFrame] = []
    qqq_frames: list[pd.DataFrame] = []
    for i, d_i in enumerate(days):
        px = 500.0 + float(i) * 1.5
        df_s = _make_rth_bars([d_i], base_price=px, step_per_bar=0.0, volume=150_000.0)
        df_q = _make_rth_bars(
            [d_i], base_price=400.0 + float(i), step_per_bar=-0.02, volume=150_000.0
        )
        if d_i == target_d:
            # days[21] PDL is 531.35; break below on 09:45 bar, retest bearishly on 09:50 bar
            ts_brk = to_et_timestamp(datetime.combine(d_i, time(9, 45, 0)))
            ts_ret = to_et_timestamp(datetime.combine(d_i, time(9, 50, 0)))
            df_s.loc[ts_brk, ["open", "high", "low", "close", "volume"]] = [
                531.6, 531.7, 530.7, 530.8, 250_000.0,
            ]
            df_s.loc[ts_ret, ["open", "high", "low", "close", "volume"]] = [
                531.2, 531.35, 530.6, 530.7, 250_000.0,
            ]
        spy_frames.append(df_s)
        qqq_frames.append(df_q)
    spy_up = pd.concat(spy_frames).sort_index()
    qqq_up = pd.concat(qqq_frames).sort_index()
    vix_low = pd.concat(
        [_make_rth_bars([d_i], base_price=16.0, step_per_bar=0.01, volume=0.0) for d_i in days]
    ).sort_index()
    vix_hi = pd.concat(
        [_make_rth_bars([d_i], base_price=22.0, step_per_bar=0.01, volume=0.0) for d_i in days]
    ).sort_index()

    class _SimplePutPort:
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
            c_exp = ts.date() + timedelta(days=2)
            k0 = round(spot_price)
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=c_exp,
                        right="P", strike=k0, bid=1.99, ask=2.01, iv=0.20, delta=-0.50, oi=5000,
                    ),
                ),
            )

    cfg_b_block = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer1=Layer1Config(
            daily_trend_mode="CAUSAL_SMA",
            daily_sma_fast_sessions=5,
            daily_sma_slow_sessions=10,
            block_put_setup_b_in_bull_trend=True,
            bull_trend_put_min_vix=20.0,
        ),
        layer2=Layer2Config(put_setup_b_retest_min_rvol=1.0),
    )
    res_b_blk = InstitutionalShortDteRunner(cfg_b_block, chain_port=_SimplePutPort()).run(
        {"SPY": spy_up, "QQQ": qqq_up},
        vix_5m=vix_low,
        start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert any(
        r.reject_reason == "BULL_TREND_PUT_SETUP_B_BLOCKED"
        for r in res_b_blk.portfolio.rejected_trades
    )

    # Opposing -25% late-day crash (>= 14:00 ET) on target_d: target_d stays BULLISH, d+1 BEARISH
    spy_crash = spy_up.copy()
    ic_idx = pd.DatetimeIndex(spy_crash.index)
    ic_mask = (ic_idx.date == target_d) & (ic_idx.time >= time(14, 0, 0))
    spy_crash.loc[ic_mask, ["open", "high", "low", "close"]] *= 0.75
    trend_crash = compute_causal_daily_trend_regime(
        spy_crash, fast_sessions=5, slow_sessions=10, fallback_bias="BEARISH"
    )
    assert trend_crash[target_d.isoformat()] == "BULLISH"
    assert trend_crash[days[23].isoformat()] == "BEARISH"
    res_crash = InstitutionalShortDteRunner(cfg_b_block, chain_port=_SimplePutPort()).run(
        {"SPY": spy_crash, "QQQ": qqq_up},
        vix_5m=vix_low,
        start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert any(
        r.reject_reason == "BULL_TREND_PUT_SETUP_B_BLOCKED"
        for r in res_crash.portfolio.rejected_trades
    )

    # VIX=22.0 overrides bull_trend_put_min_vix=20.0
    res_ovr = InstitutionalShortDteRunner(cfg_b_block, chain_port=_SimplePutPort()).run(
        {"SPY": spy_up, "QQQ": qqq_up},
        vix_5m=vix_hi,
        start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert not any(
        r.reject_reason == "BULL_TREND_PUT_SETUP_B_BLOCKED"
        for r in res_ovr.portfolio.rejected_trades
    )

    # enable_put_setup_b=False suppresses PUT_SETUP_B completely
    cfg_b_off = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer1=cfg_b_block.layer1,
        layer2=Layer2Config(enable_put_setup_b=False, put_setup_b_retest_min_rvol=1.0),
    )
    res_b_off = InstitutionalShortDteRunner(cfg_b_off, chain_port=_SimplePutPort()).run(
        {"SPY": spy_up, "QQQ": qqq_up},
        vix_5m=vix_low,
        start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert not any(
        r.reject_reason == "BULL_TREND_PUT_SETUP_B_BLOCKED"
        for r in res_b_off.portfolio.rejected_trades
    )
    assert not any(t.setup_type == "PUT_SETUP_B" for t in res_b_off.telemetry_records)


def test_wave5_wfa_modified_sharpe_quarter_scaled_floor_and_cli_grid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Israelsen modified Sharpe, quarter-scaled IS floor, Wave 5 grid, CLI, and Q3 invariance."""
    from rth_backtest.analytics import PortfolioConfig, compute_portfolio_analytics
    from rth_backtest.strategies.institutional_short_dte.runner import InstitutionalBacktestResult
    from rth_backtest.strategies.institutional_short_dte.walk_forward import QuarterCandidateEval

    # 1. compute_modified_sharpe_from_daily_returns mathematical properties
    assert compute_modified_sharpe_from_daily_returns(np.array([0.01])) == 0.0
    assert compute_modified_sharpe_from_daily_returns(np.array([0.0, 0.0, 0.0])) == 0.0
    pos_rets = np.array([0.002, 0.001, 0.004, -0.001, 0.003])
    expected_pos_sh = math.sqrt(252.0) * float(np.mean(pos_rets)) / float(np.std(pos_rets, ddof=1))
    assert compute_modified_sharpe_from_daily_returns(pos_rets) == expected_pos_sh

    # Negative-mean monotonicity: (-$300, low std) > (-$1,500, high std) even when raw Sharpe flips
    dates_60 = [(date(2026, 1, 2) + timedelta(days=i)).isoformat() for i in range(60)]
    pnls_a = [-4.0 if i % 2 == 0 else -6.0 for i in range(60)]  # sum = -300
    pnls_b = [-200.0 if i % 2 == 0 else 150.0 for i in range(60)]  # sum = -1500
    rets_a = np.array(pnls_a) / 50_000.0
    rets_b = np.array(pnls_b) / 50_000.0
    raw_a = math.sqrt(252.0) * float(np.mean(rets_a)) / float(np.std(rets_a, ddof=1))
    raw_b = math.sqrt(252.0) * float(np.mean(rets_b)) / float(np.std(rets_b, ddof=1))
    assert raw_b > raw_a  # standard Sharpe is inverted
    mod_a = compute_modified_sharpe_from_daily_returns(rets_a)
    mod_b = compute_modified_sharpe_from_daily_returns(rets_b)
    assert mod_a > mod_b  # Israelsen modified Sharpe fixes inversion

    def _mk_trade(d_str: str, net_pnl: float, idx: int) -> TradeRecord:
        ts = _ts(f"{d_str} 10:00:00")
        return TradeRecord(
            symbol="SPY", direction="short", session_date=d_str,
            trigger_time=ts, entry_time=ts, exit_time=ts,
            entry_price=2.0, entry_fill_price=2.0, stop_price=2.5,
            risk_per_share=2.0, atr14=5.0, session_rvol=1.2, bar_rvol=1.2,
            vwap_dist_atr=0.0, disp_atr=0.0, shares=100, risk_shares=100,
            max_vol_shares=100, volume_capped=False, planned_dollar_risk=200.0,
            actual_dollar_risk=200.0, gross_pnl=net_pnl, commission=0.0,
            net_pnl=net_pnl, r_multiple=net_pnl / 200.0, mfe_r=0.5, mae_r=0.5,
            bars_held=1, scale1_hit=False, scale2_hit=False,
            exit_reason="STOP", entry_notional=200.0, contracts=1,
        )

    def _mk_ev(
        cid: str, rank: int, q: QuarterSlice, d_list: list[str], p_list: list[float],
    ) -> QuarterCandidateEval:
        tr = [_mk_trade(d, p, i) for i, (d, p) in enumerate(zip(d_list, p_list, strict=True))]
        port = compute_portfolio_analytics(
            tr, [], d_list, PortfolioConfig(initial_capital=50_000.0)
        )
        one_l = compute_one_lot_metrics(tr, d_list, 50_000.0)
        from rth_backtest.strategies.institutional_short_dte.telemetry import CallEfficiencyAlert

        res = InstitutionalBacktestResult(
            portfolio=port,
            telemetry_records=[],
            ab_comparison=pd.DataFrame(),
            direction_audit=pd.DataFrame(),
            call_efficiency_alert=CallEfficiencyAlert(
                triggered=False,
                rolling_avg_efficiency=None,
                sample_count=0,
                threshold=0.80,
                warning_message=None,
            ),
            vix_vwap_mode="TWAP_FALLBACK",
        )
        return QuarterCandidateEval(
            candidate_id=cid, complexity_rank=rank, quarter=q, result=res, one_lot_metrics=one_l
        )

    q1 = QuarterSlice("Q1", dates_60[0], dates_60[59])
    q2 = QuarterSlice("Q2", "2026-04-01", "2026-04-02")
    base_cfg = InstitutionalOptionsConfig(account_equity=50_000.0, macro_catalysts_et=())
    cands_ab = (
        ShortDteCandidateSpec("B_high_std", 0, "loser", base_cfg),
        ShortDteCandidateSpec("A_low_std", 1, "smaller_loss", base_cfg),
    )
    cache_ab = {
        ("B_high_std", "Q1"): _mk_ev("B_high_std", 0, q1, dates_60, pnls_b),
        ("A_low_std", "Q1"): _mk_ev("A_low_std", 1, q1, dates_60, pnls_a),
        ("B_high_std", "Q2"): _mk_ev("B_high_std", 0, q2, ["2026-04-01", "2026-04-02"], [0.0, 0.0]),
        ("A_low_std", "Q2"): _mk_ev("A_low_std", 1, q2, ["2026-04-01", "2026-04-02"], [0.0, 0.0]),
    }
    wfa_raw = run_short_dte_walk_forward(
        cands_ab, (q1, q2),
        ShortDteWalkForwardConfig(train_quarters=1, anchored=True, min_is_trades=15),
        quarter_cache=cache_ab,
    )
    wfa_mod = run_short_dte_walk_forward(
        cands_ab, (q1, q2),
        ShortDteWalkForwardConfig(
            train_quarters=1, anchored=True, min_is_trades=15, use_modified_sharpe=True
        ),
        quarter_cache=cache_ab,
    )
    assert wfa_raw.folds_df.iloc[0]["selected_candidate_id"] == "B_high_std"
    assert wfa_mod.folds_df.iloc[0]["selected_candidate_id"] == "A_low_std"

    # 2. Quarter-scaled trade floor: 1Q -> 6, 2Q -> 12, 3Q -> 15
    qs_4 = (
        QuarterSlice("Q1", "2026-01-01", "2026-01-10"),
        QuarterSlice("Q2", "2026-02-01", "2026-02-10"),
        QuarterSlice("Q3", "2026-03-01", "2026-03-10"),
        QuarterSlice("Q4", "2026-04-01", "2026-04-10"),
    )
    # Candidate "S" wins on Sharpe per trade, with 6 / 5 / 3 trades in Q1 / Q2 / Q3
    # Cumulatively: 1Q=6 (pass>=6), 2Q=11 (fail<12), 3Q=14 (fail<15)
    # Candidate "L" has worse Sharpe with 10 / 10 / 10 trades (always passes floor)
    cands_fl = (
        ShortDteCandidateSpec("S_sparse", 0, "sparse", base_cfg),
        ShortDteCandidateSpec("L_dense", 1, "dense", base_cfg),
    )

    def _fill_q(
        q: QuarterSlice, n_trades: int, hi: float, lo: float
    ) -> tuple[list[str], list[float]]:
        sd = date.fromisoformat(q.start_date)
        ds = [(sd + timedelta(days=i)).isoformat() for i in range(max(2, n_trades))]
        ps = [
            (hi if i % 2 == 0 else lo) if i < n_trades else 0.0
            for i in range(len(ds))
        ]
        return ds, ps

    q_counts_s = {"Q1": 6, "Q2": 5, "Q3": 3, "Q4": 2}
    cache_fl: dict[tuple[str, str], QuarterCandidateEval] = {}
    for q in qs_4:
        # S_sparse: high Sharpe (mean=50, low swing); L_dense: lower Sharpe (mean=5, wide swing)
        ds_s, ps_s = _fill_q(q, q_counts_s[q.name], 55.0, 45.0)
        ds_l, ps_l = _fill_q(q, 10, 25.0, -15.0)
        cache_fl[("S_sparse", q.name)] = _mk_ev("S_sparse", 0, q, ds_s, ps_s)
        cache_fl[("L_dense", q.name)] = _mk_ev("L_dense", 1, q, ds_l, ps_l)
    wfa_fl = run_short_dte_walk_forward(
        cands_fl, qs_4,
        ShortDteWalkForwardConfig(
            train_quarters=1, anchored=True, min_is_trades=15, min_is_trades_per_quarter=6
        ),
        quarter_cache=cache_fl,
    )
    assert list(wfa_fl.folds_df["selected_candidate_id"]) == ["S_sparse", "L_dense", "L_dense"]
    assert list(wfa_fl.folds_df["selection_mode"]) == [
        "min_is_trades", "min_is_trades", "min_is_trades",
    ]

    # 3. build_wave5_hypothesis_grid invariants
    w4_grid = build_wave4_hypothesis_grid(base_cfg)
    w5_grid = build_wave5_hypothesis_grid(base_cfg)
    assert len(w5_grid) == 12
    assert [s.complexity_rank for s in w5_grid] == list(range(12))
    assert w5_grid[0].candidate_id == "W5_C00_w4_consensus_control"
    assert w5_grid[0].config == w4_grid[1].config
    assert w5_grid[-1].candidate_id == "W5_C11_c07_call_tick_strict"
    assert w5_grid[1].config.layer3.enforce_debit_spread_delta_band is True
    assert w5_grid[1].config.layer3.debit_spread_max_leg_spread_dollars == pytest.approx(0.12)
    assert w5_grid[1].config.layer3.debit_spread_fallback_to_long_option is True
    assert w5_grid[1].config.layer3.apply_chart_stop_geometry_to_spreads is True
    assert w5_grid[1].config.layer2.call_setup_b_min_rvol == pytest.approx(1.0)
    assert w5_grid[2].config.risk.put_alloc_pct == pytest.approx(0.013)
    assert w5_grid[3].config.layer1.block_put_setup_b_in_bull_trend is True
    assert w5_grid[3].config.layer3.min_contract_iv_put == pytest.approx(0.14)
    assert w5_grid[5].config.layer1.bull_trend_put_min_vix is None
    assert w5_grid[6].config.layer2.enable_put_setup_b is False
    assert w5_grid[9].config.layer2.call_breadth_mode == "BREADTH_ETF_VWAP"
    assert w5_grid[11].config.layer2.call_breadth_mode == "TICK_STRICT"

    # 4. Compact 2x3 CLI smoke with --grid wave5 --min-is-trades-per-quarter 6 --modified-sharpe
    q_syn = (
        QuarterSlice("Q1", "2026-06-15", "2026-06-16"),
        QuarterSlice("Q2", "2026-06-17", "2026-06-18"),
        QuarterSlice("Q3", "2026-06-19", "2026-06-22"),
    )
    all_d = [
        date(2026, 6, 15), date(2026, 6, 16),
        date(2026, 6, 17), date(2026, 6, 18),
        date(2026, 6, 19), date(2026, 6, 22),
    ]
    spy_5m = _make_rth_bars(all_d, base_price=690.0, step_per_bar=-0.02, volume=150_000.0)
    qqq_5m = _make_rth_bars(all_d, base_price=626.0, step_per_bar=-0.02, volume=150_000.0)
    vix_5m = _make_rth_bars(all_d, base_price=21.0, step_per_bar=0.01, volume=0.0)
    two_cands = (w5_grid[0], w5_grid[1])
    monkeypatch.setattr(wfa_cli_mod, "DEFAULT_WAVE4_QUARTERS", q_syn)
    monkeypatch.setattr(wfa_cli_mod, "build_wave5_hypothesis_grid", lambda _cfg: two_cands)

    d_5m = tmp_path / "ohlcv_5m"
    store_5m = RthBarStore(d_5m, timeframe="5m", rth_only=False)
    store_5m.save_symbol("SPY", spy_5m)
    store_5m.save_symbol("QQQ", qqq_5m)
    store_5m.save_symbol("$VIX", vix_5m)
    out_wfa = tmp_path / "w5_out"
    rc = wfa_cli_main(
        [
            "--data-dir", str(d_5m),
            "--out-dir", str(out_wfa),
            "--vix-symbol", "$VIX",
            "--grid", "wave5",
            "--train-quarters-rolling", "1",
            "--min-is-trades", "15",
            "--min-is-trades-per-quarter", "6",
            "--modified-sharpe",
        ]
    )
    assert rc == 0
    assert (out_wfa / "candidate_quarter_matrix.csv").exists()
    assert not pd.read_csv(out_wfa / "wfa_anchored_5fold.csv").empty
    assert not pd.read_csv(out_wfa / "wfa_rolling_4fold.csv").empty
    import json as _json

    anch_sum = _json.loads((out_wfa / "oos_anchored_summary.json").read_text(encoding="utf-8"))
    assert "one_lot_mod_sharpe" in anch_sum

    # 5. Hide-the-Future Q3 10x price corruption invariance with use_modified_sharpe=True
    spy_corrupt = spy_5m.copy()
    q3_mask = pd.DatetimeIndex(spy_corrupt.index).date >= date(2026, 6, 19)
    spy_corrupt.loc[q3_mask, ["open", "high", "low", "close"]] *= 10.0
    wf_cfg_mod = ShortDteWalkForwardConfig(
        train_quarters=1, anchored=True, min_is_trades=15,
        min_is_trades_per_quarter=6, use_modified_sharpe=True,
    )
    res_clean = run_short_dte_walk_forward(
        two_cands, q_syn, wf_cfg_mod, {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m
    )
    res_dirty = run_short_dte_walk_forward(
        two_cands, q_syn, wf_cfg_mod, {"SPY": spy_corrupt, "QQQ": qqq_5m}, vix_5m=vix_5m
    )
    pd.testing.assert_series_equal(res_clean.folds_df.iloc[0], res_dirty.folds_df.iloc[0])
def test_wave6a_config_validation_and_json_roundtrip() -> None:
    """Validate Wave 6A defaults, JSON round-trip, and strict bool/NaN/Inf/bounds checks."""
    base = InstitutionalOptionsConfig()
    assert base.layer1.exempt_bull_trend_calls_from_positive_gex is False
    assert base.layer2.enable_call_setup_a is True
    assert base.layer2.call_breadth_allow_vwap_trend_pullback is False
    assert base.layer2.call_setup_b_buffered_stop is False
    assert base.layer3.allow_high_iv_call_debit_spread is True
    assert base.layer3.call_wall_front_run_positive_gex_only is False
    assert base.risk.call_single_contract_ratchet_arm_pct is None
    assert base.risk.call_single_contract_ratchet_floor_pct is None
    assert ShortDteWalkForwardConfig().defensive_fallback_when_eligible_negative is False

    cfg = InstitutionalOptionsConfig(
        layer1=Layer1Config(exempt_bull_trend_calls_from_positive_gex=True),
        layer2=Layer2Config(
            enable_call_setup_a=False,
            call_breadth_allow_vwap_trend_pullback=True,
            call_setup_b_buffered_stop=True,
        ),
        layer3=Layer3Config(
            allow_high_iv_call_debit_spread=False,
            call_wall_front_run_positive_gex_only=True,
        ),
        risk=RiskLimitsConfig(
            single_contract_ratchet_arm_pct=0.40,
            single_contract_ratchet_floor_pct=0.20,
            call_single_contract_ratchet_arm_pct=0.25,
            call_single_contract_ratchet_floor_pct=0.12,
        ),
    )
    assert InstitutionalOptionsConfig.from_json(cfg.to_json()) == cfg

    # Valid floor=0.0 edge case
    assert RiskLimitsConfig(
        call_single_contract_ratchet_arm_pct=0.25,
        call_single_contract_ratchet_floor_pct=0.0,
    ).call_single_contract_ratchet_floor_pct == 0.0

    # Strict bool rejection for all 6 new boolean config flags + WFA flag
    for bad_bool_like in (1, 0, "true"):
        bad_v = cast(Any, bad_bool_like)
        with pytest.raises(ValueError):
            Layer1Config(exempt_bull_trend_calls_from_positive_gex=bad_v)
        with pytest.raises(ValueError):
            Layer1Config.from_dict({"exempt_bull_trend_calls_from_positive_gex": bad_v})
        with pytest.raises(ValueError):
            Layer2Config(enable_call_setup_a=bad_v)
        with pytest.raises(ValueError):
            Layer2Config.from_dict({"enable_call_setup_a": bad_v})
        with pytest.raises(ValueError):
            Layer2Config(call_breadth_allow_vwap_trend_pullback=bad_v)
        with pytest.raises(ValueError):
            Layer2Config.from_dict({"call_breadth_allow_vwap_trend_pullback": bad_v})
        with pytest.raises(ValueError):
            Layer2Config(call_setup_b_buffered_stop=bad_v)
        with pytest.raises(ValueError):
            Layer2Config.from_dict({"call_setup_b_buffered_stop": bad_v})
        with pytest.raises(ValueError):
            Layer3Config(allow_high_iv_call_debit_spread=bad_v)
        with pytest.raises(ValueError):
            Layer3Config.from_dict({"allow_high_iv_call_debit_spread": bad_v})
        with pytest.raises(ValueError):
            Layer3Config(call_wall_front_run_positive_gex_only=bad_v)
        with pytest.raises(ValueError):
            Layer3Config.from_dict({"call_wall_front_run_positive_gex_only": bad_v})
        with pytest.raises(ValueError):
            ShortDteWalkForwardConfig(defensive_fallback_when_eligible_negative=bad_v)

    # Reject bool for optional float ratchet fields in __post_init__ & from_dict
    for b_val in (True, False):
        with pytest.raises(ValueError):
            RiskLimitsConfig(call_single_contract_ratchet_arm_pct=cast(Any, b_val))
        with pytest.raises(ValueError):
            RiskLimitsConfig.from_dict({"call_single_contract_ratchet_arm_pct": b_val})
        with pytest.raises(ValueError):
            RiskLimitsConfig(call_single_contract_ratchet_floor_pct=cast(Any, b_val))
        with pytest.raises(ValueError):
            RiskLimitsConfig.from_dict({"call_single_contract_ratchet_floor_pct": b_val})
        with pytest.raises(ValueError):
            RiskLimitsConfig.from_dict({"single_contract_ratchet_arm_pct": b_val})
        with pytest.raises(ValueError):
            RiskLimitsConfig.from_dict({"debit_spread_hard_stop_pct": b_val})

    # Reject NaN/Inf/sign violations
    for bad_arm in (0.0, -0.10, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            RiskLimitsConfig(call_single_contract_ratchet_arm_pct=bad_arm)
        with pytest.raises(ValueError):
            RiskLimitsConfig.from_dict({"call_single_contract_ratchet_arm_pct": bad_arm})
    for bad_floor in (-0.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            RiskLimitsConfig(
                call_single_contract_ratchet_arm_pct=0.25,
                call_single_contract_ratchet_floor_pct=bad_floor,
            )
        with pytest.raises(ValueError):
            RiskLimitsConfig.from_dict(
                {
                    "call_single_contract_ratchet_arm_pct": 0.25,
                    "call_single_contract_ratchet_floor_pct": bad_floor,
                }
            )

    # Enforce eff_call_floor < eff_call_arm (direct and cross-fallback)
    for base_arm, base_floor, call_arm, call_floor in (
        (None, 0.20, 0.25, 0.25),
        (None, 0.20, 0.25, 0.30),
        (None, 0.20, 0.20, None),
        (None, 0.20, 0.15, None),
        (0.30, 0.20, None, 0.30),
        (0.30, 0.20, None, 0.35),
    ):
        with pytest.raises(ValueError):
            RiskLimitsConfig(
                single_contract_ratchet_arm_pct=base_arm,
                single_contract_ratchet_floor_pct=base_floor,
                call_single_contract_ratchet_arm_pct=call_arm,
                call_single_contract_ratchet_floor_pct=call_floor,
            )
        with pytest.raises(ValueError):
            RiskLimitsConfig.from_dict(
                {
                    "single_contract_ratchet_arm_pct": base_arm,
                    "single_contract_ratchet_floor_pct": base_floor,
                    "call_single_contract_ratchet_arm_pct": call_arm,
                    "call_single_contract_ratchet_floor_pct": call_floor,
                }
            )


def test_wave6a_call_vwap_trend_pullback_buffered_stop_and_setup_a_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Isolate M1 session_trend_ok, M2 enable_call_setup_a, M3 buffered stops & d0..d4 replay."""
    # 1. M1 unit isolation on evaluate_call_alignment_gate (BREADTH_ETF_VWAP, neg N-bar returns)
    base_gate_kw: dict[str, Any] = {
        "primary_spot": 601.0,
        "primary_vwap": 600.5,
        "primary_reclaim_pivot": None,
        "paired_spot": 501.0,
        "paired_vwap": 500.5,
        "paired_reclaim_pivot": None,
        "vix_close": 16.0,
        "vix_vwap": 17.0,
        "tick_close": None,
        "tick_3bar_avg": None,
        "vix_rising_2bars": False,
        "call_breadth_mode": "BREADTH_ETF_VWAP",
        "primary_ret_nbar": -0.002,
        "paired_ret_nbar": -0.002,
        "breadth_close": 201.0,
        "breadth_vwap": 200.5,
        "breadth_ret_nbar": -0.001,
        "call_breadth_allow_vwap_trend_pullback": True,
        "primary_session_open": 600.0,
        "paired_session_open": 500.0,
        "breadth_session_open": 200.0,
    }
    assert evaluate_call_alignment_gate(**base_gate_kw).passed is True
    assert evaluate_call_alignment_gate(
        **{**base_gate_kw, "call_breadth_allow_vwap_trend_pullback": False}
    ).passed is False
    # Break each individual session_open / breadth VWAP condition independently
    assert evaluate_call_alignment_gate(
        **{**base_gate_kw, "primary_session_open": 601.0}
    ).passed is False
    assert evaluate_call_alignment_gate(
        **{**base_gate_kw, "paired_session_open": 501.0}
    ).passed is False
    assert evaluate_call_alignment_gate(
        **{**base_gate_kw, "breadth_session_open": 201.0}
    ).passed is False
    assert evaluate_call_alignment_gate(
        **{**base_gate_kw, "breadth_vwap": 201.5}
    ).passed is False

    # 2. M2 unit isolation: enable_call_setup_a=True emits, False clears & suppresses
    liq_a = SessionLiquidityLevels(
        as_of_et=_ts("2026-06-18 09:50:00"),
        session_date="2026-06-18",
        pdh=506.0, pdl=500.0, pdc=501.0, onh=None, onl=None,
        orh_15=503.0, orl_15=499.0, or_mid=501.0, ibh_60=None, ibl_60=None,
        unfilled_gap_zones=(),
    )

    def _call_ctx(
        ts_str: str,
        *,
        o: float,
        h: float,
        lo: float,
        c: float,
        prev_lo: float,
        prev_c: float,
        vwap: float,
        rvol: float = 1.5,
        liq_obj: SessionLiquidityLevels = liq_a,
    ) -> ClosedBarContext:
        return ClosedBarContext(
            symbol="SPY",
            bar_timestamp_et=_ts(ts_str),
            is_closed_bar=True,
            open_5m=o, high_5m=h, low_5m=lo, close_5m=c, volume_5m=100_000.0,
            prev_open_5m=prev_c, prev_high_5m=prev_c + 0.1,
            prev_low_5m=prev_lo, prev_close_5m=prev_c,
            rvol_5m=rvol,
            intraday_vwap=vwap,
            vwap_plus1=vwap + 3.0, vwap_minus1=vwap - 3.0,
            vwap_plus2=vwap + 6.0, vwap_minus2=vwap - 6.0,
            liquidity=liq_obj,
            paired_spot=405.0, paired_vwap=400.0,
            vix_close=15.0, vix_vwap=16.0, vix_rising_2bars=False,
            tick_close=600.0, tick_3bar_avg=500.0,
        )

    sm_a_on = SetupStateMachine(Layer2Config(enable_call_setup_a=True, rvol_reclaim_min=1.2))
    sm_a_on.evaluate_bar(
        _call_ctx(
            "2026-06-18 09:50:00",
            o=500.2, h=500.3, lo=499.5, c=499.8, prev_lo=500.0, prev_c=500.2, vwap=500.5,
        )
    )
    sigs_a_on = sm_a_on.evaluate_bar(
        _call_ctx(
            "2026-06-18 09:55:00",
            o=500.0, h=501.6, lo=499.9, c=501.5, prev_lo=499.5, prev_c=499.8, vwap=500.8,
        )
    )
    assert any(s.setup_type == "CALL_SETUP_A" for s in sigs_a_on)

    sm_a_off = SetupStateMachine(Layer2Config(enable_call_setup_a=False, rvol_reclaim_min=1.2))
    sm_a_off.evaluate_bar(
        _call_ctx(
            "2026-06-18 09:50:00",
            o=500.2, h=500.3, lo=499.5, c=499.8, prev_lo=500.0, prev_c=500.2, vwap=500.5,
        )
    )
    sigs_a_off = sm_a_off.evaluate_bar(
        _call_ctx(
            "2026-06-18 09:55:00",
            o=500.0, h=501.6, lo=499.9, c=501.5, prev_lo=499.5, prev_c=499.8, vwap=500.8,
        )
    )
    assert not any(s.setup_type == "CALL_SETUP_A" for s in sigs_a_off)

    # 3. M3 unit isolation: exact buffered stops for BOTH Path 1 (VWAP) and Path 2 (ORH_15)
    buf_pct = 0.0005
    sm_b_buf = SetupStateMachine(
        Layer2Config(
            enable_call_setup_a=False,
            call_setup_b_buffered_stop=True,
            chart_stop_buffer_pct=buf_pct,
        )
    )
    p1_sigs = sm_b_buf.evaluate_bar(
        _call_ctx(
            "2026-06-18 10:00:00",
            o=500.3, h=501.2, lo=500.0, c=501.0, prev_lo=499.8, prev_c=500.4, vwap=500.1,
        )
    )
    p1_sig = next(s for s in p1_sigs if s.setup_type == "CALL_SETUP_B")
    assert p1_sig.reference_level_name == "Intraday_VWAP"
    assert p1_sig.chart_invalidation_level == pytest.approx(
        min(500.0, 499.8, 500.1) - 501.0 * buf_pct
    )

    sm_b_p2 = SetupStateMachine(
        Layer2Config(
            enable_call_setup_a=False,
            call_setup_b_buffered_stop=True,
            chart_stop_buffer_pct=buf_pct,
        )
    )
    liq_p2 = replace(liq_a, orh_15=502.0, or_mid=500.5)
    p2_sigs = sm_b_p2.evaluate_bar(
        _call_ctx(
            "2026-06-18 10:05:00",
            o=501.9, h=502.7, lo=501.7, c=502.5, prev_lo=501.5, prev_c=501.8, vwap=500.0,
            rvol=1.5, liq_obj=liq_p2,
        )
    )
    p2_sig = next(s for s in p2_sigs if s.setup_type == "CALL_SETUP_B")
    assert p2_sig.reference_level_name == "ORH_15"
    assert p2_sig.chart_invalidation_level == pytest.approx(
        min(501.7, 502.0) - 502.5 * buf_pct
    )

    # 4. Multi-session runner replay (d0..d4) with Hide-the-Future bit-identity
    d0, d1, d2, d3, d4 = (
        date(2026, 6, 15),
        date(2026, 6, 16),
        date(2026, 6, 17),
        date(2026, 6, 18),
        date(2026, 6, 19),
    )
    spy_d3 = _make_rth_bars([d3], base_price=600.0, step_per_bar=0.25, volume=200_000.0)
    # Craft a 2-bar pullback on d3 after 09:30..10:00 rally that stays > VWAP & > session_open
    # but produces primary_ret_nbar < 0.0 and touches VWAP on bullish hold bar 10:10.
    # Bar 2 high=607.5 sets ORH_15 well above bars 3..7 so Path 2 never triggers prematurely.
    d3_t0 = to_et_timestamp(datetime.combine(d3, time(9, 30, 0)))
    d3_shape = [
        (600.0, 601.5, 599.9, 601.4, 150_000.0),  # 09:30 (open=600.0)
        (601.4, 602.8, 601.3, 602.6, 150_000.0),  # 09:35
        (603.8, 607.5, 603.5, 603.6, 150_000.0),  # 09:40 (red candle, ORH_15=607.5)
        (603.8, 605.4, 604.9, 605.3, 150_000.0),  # 09:45 (above VWAP*1.001)
        (605.3, 606.6, 605.2, 606.4, 150_000.0),  # 09:50 (above VWAP*1.001)
        (606.4, 606.8, 605.3, 605.5, 150_000.0),  # 09:55 (above VWAP*1.001)
        (605.5, 605.6, 604.0, 604.2, 150_000.0),  # 10:00 (red pullback)
        (604.2, 605.0, 604.1, 604.9, 250_000.0),  # 10:05 (closes 10:10 ET, ret_3bar < 0)
    ]
    for b_idx, vals in enumerate(d3_shape):
        ts_b = cast(pd.Timestamp, d3_t0 + pd.Timedelta(minutes=b_idx * 5))
        spy_d3.loc[ts_b, ["open", "high", "low", "close", "volume"]] = list(vals)
    for b_idx in range(8, 78):
        ts_b = cast(pd.Timestamp, d3_t0 + pd.Timedelta(minutes=b_idx * 5))
        spy_d3.loc[ts_b, ["open", "high", "low", "close", "volume"]] = [
            605.5, 605.8, 605.3, 605.6, 150_000.0,
        ]

    spy_all = pd.concat(
        [
            _make_rth_bars([d0], base_price=300.0, step_per_bar=0.0, volume=100_000.0),
            _make_rth_bars([d1], base_price=600.0, step_per_bar=-1.0, volume=100_000.0),
            _make_rth_bars([d2], base_price=580.0, step_per_bar=0.25, volume=100_000.0),
            spy_d3,
            _make_rth_bars([d4], base_price=620.0, step_per_bar=0.0, volume=100_000.0),
        ]
    ).sort_index()
    qqq_all = pd.concat(
        [
            _make_rth_bars([d0], base_price=260.0, step_per_bar=0.0, volume=100_000.0),
            _make_rth_bars([d1], base_price=520.0, step_per_bar=-0.8, volume=100_000.0),
            _make_rth_bars([d2], base_price=500.0, step_per_bar=0.25, volume=100_000.0),
            _make_rth_bars([d3], base_price=520.0, step_per_bar=0.25, volume=200_000.0),
            _make_rth_bars([d4], base_price=540.0, step_per_bar=0.0, volume=100_000.0),
        ]
    ).sort_index()
    rsp_all = pd.concat(
        [
            _make_rth_bars([d0], base_price=100.0, step_per_bar=0.0, volume=50_000.0),
            _make_rth_bars([d1], base_price=200.0, step_per_bar=-0.3, volume=50_000.0),
            # d2 intentionally omitted from RSP
            _make_rth_bars([d3], base_price=200.0, step_per_bar=0.10, volume=50_000.0),
            _make_rth_bars([d4], base_price=210.0, step_per_bar=0.0, volume=50_000.0),
        ]
    ).sort_index()
    vix_all = pd.concat(
        [
            _make_rth_bars([d_i], base_price=19.0, step_per_bar=-0.05, volume=0.0)
            for d_i in (d0, d1, d2, d3, d4)
        ]
    ).sort_index()

    captured_ctxs: list[ClosedBarContext] = []
    captured_sigs: list[SetupSignal] = []
    orig_eval = SetupStateMachine.evaluate_bar

    def _spy_eval(self: SetupStateMachine, ctx: ClosedBarContext) -> tuple[SetupSignal, ...]:
        out = orig_eval(self, ctx)
        if ctx.symbol == "SPY":
            captured_ctxs.append(ctx)
            captured_sigs.extend(out)
        return out

    cfg_pb_off = InstitutionalOptionsConfig(
        account_equity=500_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer2=Layer2Config(
            rvol_min_periods=1,
            call_breadth_mode="BREADTH_ETF_VWAP",
            call_impulse_lookback_bars=3,
            enable_call_setup_a=False,
            defer_vwap_pullback_latch_until_accepted=True,
            call_breadth_allow_vwap_trend_pullback=False,
            call_setup_b_buffered_stop=True,
            chart_stop_buffer_pct=buf_pct,
        ),
        risk=RiskLimitsConfig(eod_unlocked_flatten_mode="ALL", runner_lock_call_gain_pct=10.0),
    )
    cfg_pb_on = replace(
        cfg_pb_off,
        layer2=replace(cfg_pb_off.layer2, call_breadth_allow_vwap_trend_pullback=True),
    )

    monkeypatch.setattr(SetupStateMachine, "evaluate_bar", _spy_eval)
    res_off = InstitutionalShortDteRunner(cfg_pb_off).run(
        {"SPY": spy_all, "QQQ": qqq_all}, vix_5m=vix_all, tick_1m=None, breadth_5m=rsp_all
    )
    sigs_off_d3 = [s for s in captured_sigs if s.timestamp_et.date() == d3]
    ctxs_off_d2 = [c for c in captured_ctxs if c.bar_timestamp_et.date() == d2]
    captured_ctxs.clear()
    captured_sigs.clear()
    res_on = InstitutionalShortDteRunner(cfg_pb_on).run(
        {"SPY": spy_all, "QQQ": qqq_all}, vix_5m=vix_all, tick_1m=None, breadth_5m=rsp_all
    )
    ctxs_on_d3 = [c for c in captured_ctxs if c.bar_timestamp_et.date() == d3]
    sigs_on_d3 = [s for s in captured_sigs if s.timestamp_et.date() == d3]
    monkeypatch.setattr(SetupStateMachine, "evaluate_bar", orig_eval)

    # d1 overnight +100% gap & red fade -> 0 CALLs
    assert not any(
        t.entry_time.date() == d1 and t.direction == "long" for t in res_on.portfolio.trades
    )
    # d2 missing RSP -> breadth_session_open is None & 0 CALLs
    assert ctxs_off_d2
    assert all(c.breadth_session_open is None for c in ctxs_off_d2)
    assert not any(
        t.entry_time.date() == d2 and t.direction == "long" for t in res_on.portfolio.trades
    )
    # d3 10:10 ET close bar: negative N-bar return blocked when False, admitted when True
    pb_ts = to_et_timestamp(datetime.combine(d3, time(10, 10, 0)))
    pb_ctx = next(c for c in ctxs_on_d3 if c.bar_timestamp_et == pb_ts)
    assert pb_ctx.primary_ret_nbar is not None and pb_ctx.primary_ret_nbar < 0.0
    assert pb_ctx.primary_session_open == pytest.approx(600.0)
    assert pb_ctx.paired_session_open == pytest.approx(520.0)
    assert pb_ctx.breadth_session_open == pytest.approx(200.0)
    assert not any(s.timestamp_et == pb_ts and s.direction == "CALL" for s in sigs_off_d3)
    pb_sig = next(
        s for s in sigs_on_d3 if s.timestamp_et == pb_ts and s.setup_type == "CALL_SETUP_B"
    )
    assert pb_sig.chart_invalidation_level == pytest.approx(
        min(pb_ctx.low_5m, pb_ctx.prev_low_5m, pb_ctx.intraday_vwap)
        - pb_ctx.close_5m * buf_pct
    )
    assert not any(
        t.entry_time.date() == d3 and t.direction == "long" for t in res_off.portfolio.trades
    )
    assert any(
        t.entry_time.date() == d3 and t.direction == "long" for t in res_on.portfolio.trades
    )

    # d4 violent future corruption -> d0..d3 trades & rejections bit-identical
    spy_corrupt = spy_all.copy()
    qqq_corrupt = qqq_all.copy()
    rsp_corrupt = rsp_all.copy()
    ohlc = ["open", "high", "low", "close"]
    spy_corrupt.loc[pd.DatetimeIndex(spy_corrupt.index).date == d4, ohlc] *= 10.0
    spy_corrupt.loc[pd.DatetimeIndex(spy_corrupt.index).date == d4, "volume"] *= 100.0
    qqq_corrupt.loc[pd.DatetimeIndex(qqq_corrupt.index).date == d4, ohlc] *= 10.0
    qqq_corrupt.loc[pd.DatetimeIndex(qqq_corrupt.index).date == d4, "volume"] *= 100.0
    rsp_corrupt.loc[pd.DatetimeIndex(rsp_corrupt.index).date == d4, ohlc] *= 0.01
    res_corrupt = InstitutionalShortDteRunner(cfg_pb_on).run(
        {"SPY": spy_corrupt, "QQQ": qqq_corrupt},
        vix_5m=vix_all,
        tick_1m=None,
        breadth_5m=rsp_corrupt,
    )
    assert [t for t in res_corrupt.portfolio.trades if t.entry_time.date() <= d3] == [
        t for t in res_on.portfolio.trades if t.entry_time.date() <= d3
    ]
    assert [r for r in res_corrupt.portfolio.rejected_trades if r.entry_time.date() <= d3] == [
        r for r in res_on.portfolio.rejected_trades if r.entry_time.date() <= d3
    ]


def test_wave6a_bull_positive_gex_call_exemption_wall_symmetry_and_ratchet() -> None:
    """Isolate M4 pin exemption, M5 sizing haircut, M6 wall symmetry, M7 spread, M8 ratchet."""
    # 1. M4: POSITIVE_GEX_AGAINST_PIN bull-call exemption at $200k with -25% crash invariance
    days: list[date] = []
    cur = date(2026, 5, 1)
    while len(days) < 24:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    target_d = days[22]
    spy_up = pd.concat(
        [
            _make_rth_bars([d_i], base_price=500.0 + i * 1.5, step_per_bar=0.05, volume=150_000.0)
            for i, d_i in enumerate(days)
        ]
    ).sort_index()
    qqq_up = pd.concat(
        [
            _make_rth_bars([d_i], base_price=400.0 + i * 1.2, step_per_bar=0.05, volume=150_000.0)
            for i, d_i in enumerate(days)
        ]
    ).sort_index()
    vix_dn = pd.concat(
        [_make_rth_bars([d_i], base_price=15.0, step_per_bar=-0.02, volume=0.0) for d_i in days]
    ).sort_index()

    class _PosGexPinPort:
        def __init__(self, pin_offset: float) -> None:
            self._pin_offset = pin_offset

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
            c_exp = ts.date() + timedelta(days=2)
            k0 = round(spot_price)
            contracts: list[OptionContract] = [
                # 3 strikes so compute_gex_profile populates intraday_max_pain = k0 + pin_offset
                _make_contract(
                    as_of_et=ts, underlying=underlying, spot=spot_price, expiration=c_exp,
                    right="C", strike=k0 + self._pin_offset, bid=3.00, ask=3.04, iv=0.18,
                    delta=0.60 if self._pin_offset < 0 else 0.30, gamma=0.08, oi=250_000,
                ),
                _make_contract(
                    as_of_et=ts, underlying=underlying, spot=spot_price, expiration=c_exp,
                    right="C", strike=k0 + self._pin_offset * 2.0, bid=1.50, ask=1.52, iv=0.18,
                    delta=0.65 if self._pin_offset < 0 else 0.20, gamma=0.02, oi=1_000,
                ),
                _make_contract(
                    as_of_et=ts, underlying=underlying, spot=spot_price, expiration=c_exp,
                    right="P", strike=k0, bid=2.00, ask=2.02, iv=0.18,
                    delta=-0.50, gamma=0.02, oi=1_000,
                ),
            ]
            if self._pin_offset > 0:
                contracts.append(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=c_exp,
                        right="P", strike=k0 + self._pin_offset, bid=2.00, ask=2.02, iv=0.18,
                        delta=-0.50, gamma=0.08, oi=100_000,
                    )
                )
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=tuple(contracts),
            )

    cfg_m4_off = InstitutionalOptionsConfig(
        account_equity=200_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer1=Layer1Config(
            daily_trend_mode="CAUSAL_SMA",
            daily_sma_fast_sessions=5,
            daily_sma_slow_sessions=10,
            require_positive_gex_pin_alignment=True,
            exempt_bull_trend_calls_from_positive_gex=False,
        ),
        layer2=Layer2Config(
            defer_vwap_pullback_latch_until_accepted=True,
            call_breadth_mode="CROSS_INDEX_IMPULSE",
            call_impulse_lookback_bars=3,
            call_impulse_min_ret_pct=0.0001,
        ),
    )
    cfg_m4_on = replace(
        cfg_m4_off,
        layer1=replace(cfg_m4_off.layer1, exempt_bull_trend_calls_from_positive_gex=True),
    )
    res_m4_off = InstitutionalShortDteRunner(cfg_m4_off, chain_port=_PosGexPinPort(-5.0)).run(
        {"SPY": spy_up, "QQQ": qqq_up},
        vix_5m=vix_dn,
        start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert any(
        r.reject_reason == "POSITIVE_GEX_AGAINST_PIN"
        for r in res_m4_off.portfolio.rejected_trades
    )

    res_m4_on = InstitutionalShortDteRunner(cfg_m4_on, chain_port=_PosGexPinPort(-5.0)).run(
        {"SPY": spy_up, "QQQ": qqq_up},
        vix_5m=vix_dn,
        start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert not any(
        r.reject_reason == "POSITIVE_GEX_AGAINST_PIN"
        for r in res_m4_on.portfolio.rejected_trades
    )
    assert any(t.direction == "long" for t in res_m4_on.portfolio.trades)

    # Opposing -25% intraday crash (>= 14:00 ET) on target_d: target_d stays BULLISH, d+1 BEARISH
    spy_crash = spy_up.copy()
    ic_mask = (
        (pd.DatetimeIndex(spy_crash.index).date == target_d)
        & (pd.DatetimeIndex(spy_crash.index).time >= time(14, 0, 0))
    )
    spy_crash.loc[ic_mask, ["open", "high", "low", "close"]] *= 0.75
    t_crash = compute_causal_daily_trend_regime(
        spy_crash, fast_sessions=5, slow_sessions=10, fallback_bias="BEARISH"
    )
    assert t_crash[target_d.isoformat()] == "BULLISH"
    assert t_crash[days[23].isoformat()] == "BEARISH"
    res_m4_crash = InstitutionalShortDteRunner(cfg_m4_on, chain_port=_PosGexPinPort(-5.0)).run(
        {"SPY": spy_crash, "QQQ": qqq_up},
        vix_5m=vix_dn,
        start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert not any(
        r.reject_reason == "POSITIVE_GEX_AGAINST_PIN"
        for r in res_m4_crash.portfolio.rejected_trades
    )

    # NEUTRAL CALL must STILL be blocked by POSITIVE_GEX_AGAINST_PIN
    cfg_m4_neutral = replace(
        cfg_m4_on,
        daily_trend_bias="NEUTRAL",
        layer1=replace(cfg_m4_on.layer1, daily_trend_mode="STATIC"),
    )
    res_m4_neu = InstitutionalShortDteRunner(cfg_m4_neutral, chain_port=_PosGexPinPort(-5.0)).run(
        {"SPY": spy_up, "QQQ": qqq_up},
        vix_5m=vix_dn,
        start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert any(
        r.reject_reason == "POSITIVE_GEX_AGAINST_PIN"
        for r in res_m4_neu.portfolio.rejected_trades
    )

    # BULLISH PUT must STILL be blocked by POSITIVE_GEX_AGAINST_PIN (pin above spot)
    spy_dn_day = pd.concat(
        [
            _make_rth_bars(
                [d_i],
                base_price=500.0 + i * 1.5,
                step_per_bar=(-0.05 if d_i == target_d else 0.05),
                volume=150_000.0,
            )
            for i, d_i in enumerate(days)
        ]
    ).sort_index()
    qqq_dn_day = pd.concat(
        [
            _make_rth_bars(
                [d_i],
                base_price=400.0 + i * 1.2,
                step_per_bar=(-0.05 if d_i == target_d else 0.05),
                volume=150_000.0,
            )
            for i, d_i in enumerate(days)
        ]
    ).sort_index()
    vix_up_day = pd.concat(
        [_make_rth_bars([d_i], base_price=16.0, step_per_bar=0.02, volume=0.0) for d_i in days]
    ).sort_index()
    res_m4_put = InstitutionalShortDteRunner(cfg_m4_on, chain_port=_PosGexPinPort(5.0)).run(
        {"SPY": spy_dn_day, "QQQ": qqq_dn_day},
        vix_5m=vix_up_day,
        start_date=target_d.isoformat(),
        end_date=target_d.isoformat(),
    )
    assert any(
        r.reject_reason == "POSITIVE_GEX_AGAINST_PIN" and r.direction == "short"
        for r in res_m4_put.portfolio.rejected_trades
    )

    # 2. M5: 0.65x POSITIVE_GEX sizing haircut exemption at $50k equity on $5.00 call
    cfg_m5_base = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        layer1=Layer1Config(
            require_positive_gex_pin_alignment=False,
            positive_gex_sizing_mult=0.65,
            exempt_bull_trend_calls_from_positive_gex=False,
        ),
        risk=RiskLimitsConfig(put_alloc_pct=0.010, call_alloc_pct=0.010),
    )
    cfg_m5_ex = replace(
        cfg_m5_base,
        layer1=replace(cfg_m5_base.layer1, exempt_bull_trend_calls_from_positive_gex=True),
    )
    sz_off = compute_asymmetric_position_size(
        account_equity=50_000.0, direction="CALL", gex_regime="POSITIVE_GEX",
        entry_limit_price=5.0, config=cfg_m5_base, effective_daily_bias="BULLISH",
    )
    sz_on = compute_asymmetric_position_size(
        account_equity=50_000.0, direction="CALL", gex_regime="POSITIVE_GEX",
        entry_limit_price=5.0, config=cfg_m5_ex, effective_daily_bias="BULLISH",
    )
    sz_neu = compute_asymmetric_position_size(
        account_equity=50_000.0, direction="CALL", gex_regime="POSITIVE_GEX",
        entry_limit_price=5.0, config=cfg_m5_ex, effective_daily_bias="NEUTRAL",
    )
    sz_bear = compute_asymmetric_position_size(
        account_equity=50_000.0, direction="CALL", gex_regime="POSITIVE_GEX",
        entry_limit_price=5.0, config=cfg_m5_ex, effective_daily_bias="BEARISH",
    )
    sz_put = compute_asymmetric_position_size(
        account_equity=50_000.0, direction="PUT", gex_regime="POSITIVE_GEX",
        entry_limit_price=5.0, config=cfg_m5_ex, effective_daily_bias="BULLISH",
    )
    assert sz_off.accepted is False and sz_off.contracts == 0
    assert sz_on.accepted is True and sz_on.contracts == 1
    assert sz_neu.accepted is False and sz_neu.contracts == 0
    assert sz_bear.accepted is False and sz_bear.contracts == 0
    assert sz_put.accepted is False and sz_put.contracts == 0

    # 3. M6: call_wall_front_run_positive_gex_only symmetry in build_target_ladder
    empty_vp = VolumeProfile(
        buckets=(),
        volumes=(),
        poc=0.0,
        vah=0.0,
        val=0.0,
        hvns=(),
        lvns=(),
        total_volume=0.0,
        mean_volume=0.0,
        std_volume=0.0,
    )
    as_of_w = _ts("2026-06-18 10:00:00")

    def _gex(regime: str, call_wall: float) -> GexRegimeState:
        return GexRegimeState(
            as_of_et=as_of_w, underlying="SPY", spot_price=600.0, per_strike=(),
            total_gex=1.0 if "POSITIVE" in regime else -1.0,
            intraday_total_gex=1.0 if "POSITIVE" in regime else -1.0,
            put_wall=590.0, call_wall=call_wall, gamma_flip=595.0,
            regime=cast(Any, regime), sizing_multiplier=1.0, used_vix_proxy=False,
            intraday_call_wall=call_wall,
        )

    l3_w_off = Layer3Config(
        front_run_intraday_walls_t1=True,
        call_wall_front_run_positive_gex_only=False,
        min_wall_t1_room_em_mult=0.15,
        vp_front_run_dollars=0.35,
    )
    l3_w_on = replace(l3_w_off, call_wall_front_run_positive_gex_only=True)
    # NEGATIVE_GEX tight wall
    assert build_target_ladder(
        "CALL", 600.0, 10.0, empty_vp, empty_vp, _gex("NEGATIVE_GEX", 601.0), None, config=l3_w_off
    ) is None
    assert build_target_ladder(
        "CALL", 600.0, 10.0, empty_vp, empty_vp, _gex("NEGATIVE_GEX", 601.0), None, config=l3_w_on
    ) is not None
    # POSITIVE_GEX above-wall (spot >= intraday_call_wall)
    assert build_target_ladder(
        "CALL", 600.0, 10.0, empty_vp, empty_vp, _gex("POSITIVE_GEX", 599.0), None, config=l3_w_off
    ) is None
    assert build_target_ladder(
        "CALL", 600.0, 10.0, empty_vp, empty_vp, _gex("POSITIVE_GEX", 599.0), None, config=l3_w_on
    ) is not None
    # POSITIVE_GEX tight below-wall -> blocked in both modes
    assert build_target_ladder(
        "CALL", 600.0, 10.0, empty_vp, empty_vp, _gex("POSITIVE_GEX", 601.0), None, config=l3_w_off
    ) is None
    assert build_target_ladder(
        "CALL", 600.0, 10.0, empty_vp, empty_vp, _gex("POSITIVE_GEX", 601.0), None, config=l3_w_on
    ) is None
    # POSITIVE_GEX below-wall with room -> front-runs wall - 0.35
    lad_room = build_target_ladder(
        "CALL", 600.0, 10.0, empty_vp, empty_vp, _gex("POSITIVE_GEX", 603.0), None, config=l3_w_on
    )
    assert isinstance(lad_room, TargetLadder) and lad_room.t1 == pytest.approx(602.65)

    # 4. M7: allow_high_iv_call_debit_spread=False vs PUT spread preservation
    c_exp = date(2026, 6, 20)
    chain_m7 = OptionChainSnapshot(
        as_of_et=as_of_w,
        underlying="SPY",
        spot_price=600.0,
        contracts=(
            _make_contract(
                as_of_et=as_of_w, underlying="SPY", spot=600.0, expiration=c_exp,
                right="C", strike=598.0, bid=4.98, ask=5.02, iv=0.25, delta=0.62, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of_w, underlying="SPY", spot=600.0, expiration=c_exp,
                right="C", strike=605.0, bid=1.99, ask=2.01, iv=0.25, delta=0.30, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of_w, underlying="SPY", spot=600.0, expiration=c_exp,
                right="P", strike=602.0, bid=4.98, ask=5.02, iv=0.25, delta=-0.60, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of_w, underlying="SPY", spot=600.0, expiration=c_exp,
                right="P", strike=595.0, bid=1.99, ask=2.01, iv=0.25, delta=-0.30, oi=5000,
            ),
        ),
    )
    cfg_m7_both = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            allow_high_iv_call_debit_spread=True, allow_high_iv_put_debit_spread=True
        )
    )
    cfg_m7_no_call = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            allow_high_iv_call_debit_spread=False, allow_high_iv_put_debit_spread=True
        )
    )
    p_c_on, _ = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=chain_m7, config=cfg_m7_both, vix_value=30.0
    )
    p_c_off, _ = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=chain_m7, config=cfg_m7_no_call, vix_value=30.0
    )
    p_p_on, _ = select_option_contract_with_reason(
        symbol="SPY", direction="PUT", chain=chain_m7, config=cfg_m7_no_call, vix_value=30.0
    )
    assert p_c_on is not None and p_c_on.position_spec.structure == "debit_spread"
    assert p_c_off is not None and p_c_off.position_spec.structure == "long_option"
    assert p_p_on is not None and p_p_on.position_spec.structure == "debit_spread"

    # 5. M8: Direction-aware 1-lot profit ratchet (CALL 0.25/0.12 vs PUT 0.40/0.20)
    risk_m8 = RiskLimitsConfig(
        single_contract_ratchet_arm_pct=0.40,
        single_contract_ratchet_floor_pct=0.20,
        call_single_contract_ratchet_arm_pct=0.25,
        call_single_contract_ratchet_floor_pct=0.12,
    )
    t_entry = _ts("2026-06-18 10:00:00")
    pos_c = OpenOptionPosition(
        trade_id="W6A_C1",
        symbol="SPY",
        vehicle="ETF",
        direction="CALL",
        entry_timestamp_et=t_entry,
        dte_at_entry=2,
        right="C",
        long_strike=600.0,
        expiration=c_exp,
        entry_fill_price=2.00,
        initial_contracts=1,
        remaining_contracts=1,
        chart_invalidation_level=595.0,
        t1_price=603.0,
        t2_price=606.0,
        short_strike=None,
        mfe_pct=0.28,
        profit_ratchet_active=True,
    )
    pos_p = replace(
        pos_c,
        trade_id="W6A_P1",
        direction="PUT",
        right="P",
        chart_invalidation_level=605.0,
        t1_price=597.0,
        t2_price=594.0,
    )
    # Armed CALL at +15% stays open (> 0.12); at +11% exits PROFIT_RATCHET_STOP
    t_check = _ts("2026-06-18 10:10:00")
    assert not evaluate_three_layer_stops(
        pos_c, as_of_et=t_check,
        current_mark_mid=2.30, current_bid=2.28, spot_5m_close=None,
        is_5m_bar_close=False, config=risk_m8,
    ).triggered
    dec_c_hit = evaluate_three_layer_stops(
        pos_c, as_of_et=t_check,
        current_mark_mid=2.22, current_bid=2.20, spot_5m_close=None,
        is_5m_bar_close=False, config=risk_m8,
    )
    assert dec_c_hit.triggered and dec_c_hit.layer == "PROFIT_RATCHET_STOP"
    # Armed PUT at +15% fires PROFIT_RATCHET_STOP (<= 0.20)
    dec_p_hit = evaluate_three_layer_stops(
        pos_p, as_of_et=t_check,
        current_mark_mid=2.30, current_bid=2.28, spot_5m_close=None,
        is_5m_bar_close=False, config=risk_m8,
    )
    assert dec_p_hit.triggered and dec_p_hit.layer == "PROFIT_RATCHET_STOP"

    # End-to-end runner arming: +28% MFE arms 1-lot CALL (>=0.25) but NOT 1-lot PUT (<0.40)
    class _RatchetPort:
        def __init__(self, right: OptionRight) -> None:
            self._right: OptionRight = right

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
            exp_r = ts.date() + timedelta(days=2)
            px = 2.00
            if ts.time() >= time(10, 0, 0) and ts.time() < time(10, 10, 0):
                px = 2.56  # +28% MFE
            elif ts.time() >= time(10, 10, 0):
                px = 2.22  # +11% pullback
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp_r,
                        right=self._right, strike=600.0, bid=px - 0.01, ask=px + 0.01, iv=0.22,
                        delta=0.60 if self._right == "C" else -0.50, oi=5000,
                    ),
                ),
            )

    r_day = date(2026, 6, 18)
    spy_c_r = _make_rth_bars([r_day], base_price=600.0, step_per_bar=0.05, volume=150_000.0)
    ts_r0 = to_et_timestamp(datetime.combine(r_day, time(9, 45, 0)))
    qqq_c_r = _make_rth_bars([r_day], base_price=500.0, step_per_bar=0.05, volume=150_000.0)
    vix_c_r = _make_rth_bars([r_day], base_price=16.0, step_per_bar=-0.02, volume=0.0)
    cfg_r_c = InstitutionalOptionsConfig(
        account_equity=30_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer2=Layer2Config(
            defer_vwap_pullback_latch_until_accepted=True,
            call_breadth_mode="CROSS_INDEX_IMPULSE",
            call_impulse_lookback_bars=3,
            call_impulse_min_ret_pct=0.0001,
        ),
        risk=RiskLimitsConfig(
            call_alloc_pct=0.012,  # $30k * 0.012 * 0.65 = $234 -> exactly 1 contract at ~$2.01
            put_alloc_pct=0.010,  # $300 -> exactly 1 contract at ~$2.01
            single_contract_ratchet_arm_pct=0.40,
            single_contract_ratchet_floor_pct=0.20,
            call_single_contract_ratchet_arm_pct=0.25,
            call_single_contract_ratchet_floor_pct=0.12,
            call_t1_gain_pct=0.90,
            put_t1_gain_pct=0.90,
            historical_intrabar_bs_reprice=False,
        ),
    )
    res_r_c = InstitutionalShortDteRunner(cfg_r_c, chain_port=_RatchetPort("C")).run(
        {"SPY": spy_c_r, "QQQ": qqq_c_r}, vix_5m=vix_c_r
    )
    assert any(
        t.contracts == 1 and t.exit_reason == "PROFIT_RATCHET_STOP"
        for t in res_r_c.portfolio.trades
    )

    spy_p_r = _make_rth_bars([r_day], base_price=600.0, step_per_bar=-0.05, volume=150_000.0)
    px_rp = float(spy_p_r.loc[ts_r0, "open"])
    spy_p_r.loc[ts_r0, ["open", "high", "low", "close", "volume"]] = [
        px_rp + 0.15, px_rp + 0.25, px_rp - 0.5, px_rp - 0.4, 250_000.0,
    ]
    qqq_p_r = _make_rth_bars([r_day], base_price=500.0, step_per_bar=-0.05, volume=150_000.0)
    vix_p_r = _make_rth_bars([r_day], base_price=19.0, step_per_bar=0.02, volume=0.0)
    res_r_p = InstitutionalShortDteRunner(cfg_r_c, chain_port=_RatchetPort("P")).run(
        {"SPY": spy_p_r, "QQQ": qqq_p_r}, vix_5m=vix_p_r
    )
    assert res_r_p.portfolio.trades
    assert not any(t.exit_reason == "PROFIT_RATCHET_STOP" for t in res_r_p.portfolio.trades)


def test_wave6a_wfa_defensive_negative_pool_fallback_csv_columns_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Isolate M9 defensive WFA fallback, CSV columns, Wave 6A grid, CLI, and Q3 invariance."""
    from rth_backtest.analytics import PortfolioConfig, compute_portfolio_analytics
    from rth_backtest.strategies.institutional_short_dte.runner import InstitutionalBacktestResult
    from rth_backtest.strategies.institutional_short_dte.telemetry import CallEfficiencyAlert
    from rth_backtest.strategies.institutional_short_dte.walk_forward import QuarterCandidateEval

    def _mk_trade(d_str: str, net_pnl: float) -> TradeRecord:
        ts = _ts(f"{d_str} 10:00:00")
        return TradeRecord(
            symbol="SPY", direction="short", session_date=d_str,
            trigger_time=ts, entry_time=ts, exit_time=ts,
            entry_price=2.0, entry_fill_price=2.0, stop_price=2.5,
            risk_per_share=2.0, atr14=5.0, session_rvol=1.2, bar_rvol=1.2,
            vwap_dist_atr=0.0, disp_atr=0.0, shares=100, risk_shares=100,
            max_vol_shares=100, volume_capped=False, planned_dollar_risk=200.0,
            actual_dollar_risk=200.0, gross_pnl=net_pnl, commission=0.0,
            net_pnl=net_pnl, r_multiple=net_pnl / 200.0, mfe_r=0.5, mae_r=0.5,
            bars_held=1, scale1_hit=False, scale2_hit=False,
            exit_reason="STOP", entry_notional=200.0, contracts=1,
        )

    def _mk_ev(
        cid: str, rank: int, q: QuarterSlice, pnls: list[float]
    ) -> QuarterCandidateEval:
        sd = date.fromisoformat(q.start_date)
        ds = [(sd + timedelta(days=i)).isoformat() for i in range(max(2, len(pnls)))]
        tr = [_mk_trade(ds[i], p) for i, p in enumerate(pnls)]
        port = compute_portfolio_analytics(
            tr, [], ds, PortfolioConfig(initial_capital=50_000.0)
        )
        one_l = compute_one_lot_metrics(tr, ds, 50_000.0)
        res = InstitutionalBacktestResult(
            portfolio=port,
            telemetry_records=[],
            ab_comparison=pd.DataFrame(),
            direction_audit=pd.DataFrame(),
            call_efficiency_alert=CallEfficiencyAlert(
                triggered=False, rolling_avg_efficiency=None, sample_count=0,
                threshold=0.80, warning_message=None,
            ),
            vix_vwap_mode="TWAP_FALLBACK",
        )
        return QuarterCandidateEval(
            candidate_id=cid, complexity_rank=rank, quarter=q, result=res, one_lot_metrics=one_l
        )

    q1 = QuarterSlice("Q1", "2026-01-01", "2026-01-25")
    q2 = QuarterSlice("Q2", "2026-02-01", "2026-02-05")
    base_cfg = InstitutionalOptionsConfig(account_equity=50_000.0, macro_catalysts_et=())

    # Pool A: all >= eff_min_trades (10) candidates negative; sparse candidate positive
    c_a = (
        ShortDteCandidateSpec("A_neg_dense", 0, "neg", base_cfg),
        ShortDteCandidateSpec("B_pos_sparse", 1, "pos", base_cfg),
    )
    cache_a = {
        ("A_neg_dense", "Q1"): _mk_ev("A_neg_dense", 0, q1, [-20.0, -10.0] * 6),
        ("B_pos_sparse", "Q1"): _mk_ev("B_pos_sparse", 1, q1, [30.0, 20.0, 25.0]),
        ("A_neg_dense", "Q2"): _mk_ev("A_neg_dense", 0, q2, [0.0, 0.0]),
        ("B_pos_sparse", "Q2"): _mk_ev("B_pos_sparse", 1, q2, [0.0, 0.0]),
    }
    wfa_a_off = run_short_dte_walk_forward(
        c_a, (q1, q2),
        ShortDteWalkForwardConfig(
            train_quarters=1, anchored=True, min_is_trades=10, use_modified_sharpe=True,
            defensive_fallback_when_eligible_negative=False,
        ),
        quarter_cache=cache_a,
    )
    wfa_a_on = run_short_dte_walk_forward(
        c_a, (q1, q2),
        ShortDteWalkForwardConfig(
            train_quarters=1, anchored=True, min_is_trades=10, use_modified_sharpe=True,
            defensive_fallback_when_eligible_negative=True,
        ),
        quarter_cache=cache_a,
    )
    assert wfa_a_off.folds_df.iloc[0]["selected_candidate_id"] == "A_neg_dense"
    assert wfa_a_off.folds_df.iloc[0]["selection_mode"] == "min_is_trades"
    assert wfa_a_on.folds_df.iloc[0]["selected_candidate_id"] == "B_pos_sparse"
    assert wfa_a_on.folds_df.iloc[0]["selection_mode"] == "defensive_negative_is_fallback"

    # Verify new CSV/DataFrame columns
    assert "one_lot_mod_sharpe" in wfa_a_on.candidate_quarter_matrix.columns
    assert {"eff_min_trades", "is_1lot_mod_sharpe", "oos_1lot_mod_sharpe"}.issubset(
        wfa_a_on.folds_df.columns
    )
    assert int(wfa_a_on.folds_df.iloc[0]["eff_min_trades"]) == 10

    # Pool B: all trades > 0 negative -> falls back to 0-trade $0.00 candidate under modified Sharpe
    c_b = (
        ShortDteCandidateSpec("A_neg_dense", 0, "neg", base_cfg),
        ShortDteCandidateSpec("Z_zero", 1, "zero", base_cfg),
    )
    cache_b = {
        ("A_neg_dense", "Q1"): _mk_ev("A_neg_dense", 0, q1, [-20.0, -10.0] * 6),
        ("Z_zero", "Q1"): _mk_ev("Z_zero", 1, q1, []),
        ("A_neg_dense", "Q2"): _mk_ev("A_neg_dense", 0, q2, [0.0, 0.0]),
        ("Z_zero", "Q2"): _mk_ev("Z_zero", 1, q2, []),
    }
    wfa_b = run_short_dte_walk_forward(
        c_b, (q1, q2),
        ShortDteWalkForwardConfig(
            train_quarters=1, anchored=True, min_is_trades=10, use_modified_sharpe=True,
            defensive_fallback_when_eligible_negative=True,
        ),
        quarter_cache=cache_b,
    )
    assert wfa_b.folds_df.iloc[0]["selected_candidate_id"] == "Z_zero"
    assert wfa_b.folds_df.iloc[0]["selection_mode"] == "defensive_negative_is_fallback"

    # Pool C (M9 guard): mixed pool with >=1 positive active candidate excludes 2-trade fluke
    c_c = (
        ShortDteCandidateSpec("A_neg_dense", 0, "neg", base_cfg),
        ShortDteCandidateSpec("B_pos_dense", 1, "pos_active", base_cfg),
        ShortDteCandidateSpec("F_fluke_2t", 2, "fluke", base_cfg),
    )
    cache_c = {
        ("A_neg_dense", "Q1"): _mk_ev("A_neg_dense", 0, q1, [-20.0, -10.0] * 6),
        ("B_pos_dense", "Q1"): _mk_ev("B_pos_dense", 1, q1, [15.0, -5.0] * 6),
        ("F_fluke_2t", "Q1"): _mk_ev("F_fluke_2t", 2, q1, [200.0, 210.0]),
        ("A_neg_dense", "Q2"): _mk_ev("A_neg_dense", 0, q2, [0.0, 0.0]),
        ("B_pos_dense", "Q2"): _mk_ev("B_pos_dense", 1, q2, [0.0, 0.0]),
        ("F_fluke_2t", "Q2"): _mk_ev("F_fluke_2t", 2, q2, [0.0, 0.0]),
    }
    wfa_c = run_short_dte_walk_forward(
        c_c, (q1, q2),
        ShortDteWalkForwardConfig(
            train_quarters=1, anchored=True, min_is_trades=10, use_modified_sharpe=True,
            defensive_fallback_when_eligible_negative=True,
        ),
        quarter_cache=cache_c,
    )
    assert wfa_c.folds_df.iloc[0]["selected_candidate_id"] == "B_pos_dense"
    assert wfa_c.folds_df.iloc[0]["selection_mode"] == "min_is_trades"

    # build_wave6a_hypothesis_grid invariants
    base_w6 = replace(base_cfg, risk=replace(base_cfg.risk, allow_selective_trend_window=False))
    w5_grid = build_wave5_hypothesis_grid(base_w6)
    w6_grid = build_wave6a_hypothesis_grid(base_w6)
    assert len(w6_grid) == 12
    assert [s.complexity_rank for s in w6_grid] == list(range(12))
    assert len({s.candidate_id for s in w6_grid}) == 12
    assert w6_grid[0].candidate_id == "W6_C00_w5_c01_ungated_control"
    assert w6_grid[0].config == w5_grid[1].config
    assert w6_grid[1].candidate_id == "W6_C01_w5_c10_consensus_control"
    assert w6_grid[1].config == w5_grid[10].config
    assert w6_grid[2].candidate_id == "W6_C02_w5_c09_rsp_breadth_control"
    assert w6_grid[2].config == w5_grid[9].config
    assert w6_grid[3].config.layer2.enable_call_setup_a is False
    assert w6_grid[3].config.layer2.call_setup_b_buffered_stop is True
    assert w6_grid[3].config.layer3.call_wall_front_run_positive_gex_only is True
    assert w6_grid[4].config.layer1.exempt_bull_trend_calls_from_positive_gex is True
    assert w6_grid[4].config.layer1.min_vix_entry_call == pytest.approx(11.5)
    assert w6_grid[5].config.layer2.call_breadth_allow_vwap_trend_pullback is True
    assert w6_grid[6].config.layer2.call_breadth_mode == "BREADTH_ETF_VWAP"
    assert w6_grid[7].config.layer3.allow_high_iv_call_debit_spread is False
    assert w6_grid[7].config.risk.call_single_contract_ratchet_arm_pct == pytest.approx(0.25)
    assert w6_grid[7].config.risk.call_single_contract_ratchet_floor_pct == pytest.approx(0.12)
    assert w6_grid[7].config.risk.allow_selective_trend_window is False
    assert w6_grid[8].config.layer2.call_breadth_mode == "BREADTH_ETF_VWAP"
    assert w6_grid[9].config.risk.allow_selective_trend_window is True
    assert w6_grid[10].config.risk.allow_selective_trend_window is True
    assert w6_grid[10].config.layer2.call_breadth_mode == "BREADTH_ETF_VWAP"
    assert w6_grid[11].candidate_id == "W6_C11_c09_vix20_bull_put_override"
    assert w6_grid[11].config.layer1.bull_trend_put_min_vix == pytest.approx(20.0)

    # Compact 2x3 --grid wave6a --defensive-is-fallback CLI smoke + Q3 invariance
    q_syn = (
        QuarterSlice("Q1", "2026-06-15", "2026-06-16"),
        QuarterSlice("Q2", "2026-06-17", "2026-06-18"),
        QuarterSlice("Q3", "2026-06-19", "2026-06-22"),
    )
    all_d = [
        date(2026, 6, 15), date(2026, 6, 16),
        date(2026, 6, 17), date(2026, 6, 18),
        date(2026, 6, 19), date(2026, 6, 22),
    ]
    spy_5m = _make_rth_bars(all_d, base_price=690.0, step_per_bar=-0.02, volume=150_000.0)
    qqq_5m = _make_rth_bars(all_d, base_price=626.0, step_per_bar=-0.02, volume=150_000.0)
    vix_5m = _make_rth_bars(all_d, base_price=21.0, step_per_bar=0.01, volume=0.0)
    two_cands = (w6_grid[0], w6_grid[4])
    monkeypatch.setattr(wfa_cli_mod, "DEFAULT_WAVE4_QUARTERS", q_syn)
    monkeypatch.setattr(wfa_cli_mod, "build_wave6a_hypothesis_grid", lambda _cfg: two_cands)

    d_5m = tmp_path / "ohlcv_5m"
    store_5m = RthBarStore(d_5m, timeframe="5m", rth_only=False)
    store_5m.save_symbol("SPY", spy_5m)
    store_5m.save_symbol("QQQ", qqq_5m)
    store_5m.save_symbol("$VIX", vix_5m)
    out_wfa = tmp_path / "w6_out"
    rc = wfa_cli_main(
        [
            "--data-dir", str(d_5m),
            "--out-dir", str(out_wfa),
            "--vix-symbol", "$VIX",
            "--grid", "wave6a",
            "--train-quarters-rolling", "1",
            "--min-is-trades", "15",
            "--min-is-trades-per-quarter", "6",
            "--modified-sharpe",
            "--defensive-is-fallback",
        ]
    )
    assert rc == 0
    mat_df = pd.read_csv(out_wfa / "candidate_quarter_matrix.csv")
    anch_df = pd.read_csv(out_wfa / "wfa_anchored_5fold.csv")
    assert "one_lot_mod_sharpe" in mat_df.columns
    assert {"eff_min_trades", "is_1lot_mod_sharpe", "oos_1lot_mod_sharpe"}.issubset(
        anch_df.columns
    )

    spy_corrupt = spy_5m.copy()
    q3_mask = pd.DatetimeIndex(spy_corrupt.index).date >= date(2026, 6, 19)
    spy_corrupt.loc[q3_mask, ["open", "high", "low", "close"]] *= 10.0
    wf_cfg_w6 = ShortDteWalkForwardConfig(
        train_quarters=1, anchored=True, min_is_trades=15,
        min_is_trades_per_quarter=6, use_modified_sharpe=True,
        defensive_fallback_when_eligible_negative=True,
    )
    res_clean = run_short_dte_walk_forward(
        two_cands, q_syn, wf_cfg_w6, {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m
    )
    res_dirty = run_short_dte_walk_forward(
        two_cands, q_syn, wf_cfg_w6, {"SPY": spy_corrupt, "QQQ": qqq_5m}, vix_5m=vix_5m
    )
    pd.testing.assert_series_equal(res_clean.folds_df.iloc[0], res_dirty.folds_df.iloc[0])


# ---------------------------------------------------------------------------
# Wave 7A Orthogonal Unit Tests (M1..M10)
# ---------------------------------------------------------------------------


def test_wave7a_m1_config_legacy_merge_and_validation() -> None:
    """M1: Legacy 3-tier dict merges 5_10_DTE and preserves overrides; strict validation."""
    legacy_payload: dict[str, Any] = {
        "layer3": {
            "contract_tiers": {
                "0_DTE": {
                    "name": "0_DTE",
                    "dte_min": 0,
                    "dte_max": 0,
                    "put_delta_min": 0.40,
                    "put_delta_max": 0.55,
                    "call_delta_min": 0.50,
                    "call_delta_max": 0.65,
                    "max_hold_minutes_put": 60,
                    "max_hold_minutes_call": 45,
                },
                "1_2_DTE": {
                    "name": "1_2_DTE",
                    "dte_min": 1,
                    "dte_max": 2,
                    "put_delta_min": 0.45,
                    "put_delta_max": 0.60,
                    "call_delta_min": 0.55,
                    "call_delta_max": 0.68,
                    "max_hold_minutes_put": 360,
                    "max_hold_minutes_call": 240,
                },
                "3_5_DTE": {
                    "name": "3_5_DTE",
                    "dte_min": 3,
                    "dte_max": 5,
                    "put_delta_min": 0.50,
                    "put_delta_max": 0.65,
                    "call_delta_min": 0.60,
                    "call_delta_max": 0.70,
                    "max_hold_minutes_put": 1170,
                    "max_hold_minutes_call": 780,
                },
            }
        }
    }
    cfg = InstitutionalOptionsConfig.from_dict(legacy_payload)
    assert "5_10_DTE" in cfg.layer3.contract_tiers
    t510 = cfg.layer3.contract_tiers["5_10_DTE"]
    assert (t510.dte_min, t510.dte_max) == (5, 10)
    assert (t510.max_hold_minutes_put, t510.max_hold_minutes_call) == (1950, 2340)
    assert cfg.layer3.contract_tiers["1_2_DTE"].call_delta_max == pytest.approx(0.68)

    # Round-trip JSON retains 5_10_DTE
    rehydrated = InstitutionalOptionsConfig.from_json(cfg.to_json())
    assert "5_10_DTE" in rehydrated.layer3.contract_tiers

    # Layer1 validation
    with pytest.raises(ValueError, match="require_bull_trend_for_calls"):
        Layer1Config.from_dict({"require_bull_trend_for_calls": 1})
    with pytest.raises(ValueError, match="require_bull_trend_for_calls"):
        Layer1Config(require_bull_trend_for_calls=cast(bool, "true"))

    # Layer2 validation
    with pytest.raises(ValueError, match="enable_put_setup_a"):
        Layer2Config.from_dict({"enable_put_setup_a": "false"})
    with pytest.raises(ValueError, match="call_max_vix_vwap_ratio"):
        Layer2Config.from_dict({"call_max_vix_vwap_ratio": True})
    for bad_ratio in (0.99, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="call_max_vix_vwap_ratio"):
            Layer2Config(call_max_vix_vwap_ratio=bad_ratio)

    # Layer3 validation
    with pytest.raises(ValueError, match="call_structure_mode"):
        Layer3Config(call_structure_mode=cast(Any, "UNKNOWN"))
    with pytest.raises(ValueError, match="call_dte_tier_override"):
        Layer3Config(call_dte_tier_override=cast(Any, "99_DTE"))
    with pytest.raises(ValueError, match="credit_dte_tier_override"):
        Layer3Config(credit_dte_tier_override=cast(Any, "99_DTE"))
    with pytest.raises(ValueError, match="credit_spread_put_short_delta"):
        Layer3Config(credit_spread_put_short_delta=(0.40, 0.20))
    with pytest.raises(ValueError, match="credit_spread_put_short_delta"):
        Layer3Config.from_dict({"credit_spread_put_short_delta": [True, 0.3]})
    with pytest.raises(ValueError, match="credit_spread_max_leg_spread_dollars"):
        Layer3Config(credit_spread_max_leg_spread_dollars=0.0)
    with pytest.raises(ValueError, match="credit_spread_max_leg_spread_pct_of_mid"):
        Layer3Config.from_dict({"credit_spread_max_leg_spread_pct_of_mid": True})
    with pytest.raises(ValueError, match="min_credit_dollars"):
        Layer3Config(min_credit_dollars=float("nan"))
    with pytest.raises(ValueError, match="min_credit_to_width_ratio"):
        Layer3Config(min_credit_to_width_ratio=1.0)
    with pytest.raises(ValueError, match="bull_credit_min_vix"):
        Layer3Config(bull_credit_min_vix=-1.0)
    with pytest.raises(ValueError, match="bull_credit_min_iv_rank"):
        Layer3Config(bull_credit_min_iv_rank=101.0)
    with pytest.raises(ValueError, match="bull_credit_min_iv_rank"):
        Layer3Config.from_dict({"bull_credit_min_iv_rank": False})

    # RiskLimitsConfig validation (including bool rejection in from_dict)
    with pytest.raises(ValueError, match="credit_spread_profit_target_pct"):
        RiskLimitsConfig(credit_spread_profit_target_pct=1.0)
    with pytest.raises(ValueError, match="credit_spread_profit_target_pct"):
        RiskLimitsConfig.from_dict({"credit_spread_profit_target_pct": True})
    with pytest.raises(ValueError, match="credit_spread_stop_loss_mult"):
        RiskLimitsConfig(credit_spread_stop_loss_mult=0.0)
    with pytest.raises(ValueError, match="credit_spread_stop_loss_mult"):
        RiskLimitsConfig.from_dict({"credit_spread_stop_loss_mult": False})


def test_wave7a_m2_put_a_toggle_and_bull_only_call_gate() -> None:
    """M2: enable_put_setup_a blocks PUT_SETUP_A; require_bull_trend_for_calls is causal."""
    ts_bar = _ts("2026-06-16 10:05:00")
    put_ctx = ClosedBarContext(
        symbol="SPY",
        bar_timestamp_et=ts_bar,
        is_closed_bar=True,
        open_5m=600.0,
        high_5m=600.1,
        low_5m=599.2,
        close_5m=599.3,
        volume_5m=120_000.0,
        prev_open_5m=599.5,
        prev_high_5m=600.3,
        prev_low_5m=599.4,
        prev_close_5m=600.0,
        rvol_5m=1.5,
        intraday_vwap=600.0,
        vwap_plus1=601.0,
        vwap_minus1=599.0,
        vwap_plus2=602.5,
        vwap_minus2=597.5,
        liquidity=SessionLiquidityLevels(
            as_of_et=ts_bar,
            session_date="2026-06-16",
            pdh=605.0,
            pdl=595.0,
            pdc=599.0,
            onh=None,
            onl=None,
            orh_15=601.0,
            orl_15=598.0,
            or_mid=599.5,
            ibh_60=None,
            ibl_60=None,
            unfilled_gap_zones=(),
        ),
        paired_spot=499.0,
        paired_vwap=500.0,
        vix_close=21.0,
        vix_vwap=20.0,
    )
    sigs_on = SetupStateMachine(config=Layer2Config(enable_put_setup_a=True)).evaluate_bar(put_ctx)
    sigs_off = SetupStateMachine(config=Layer2Config(enable_put_setup_a=False)).evaluate_bar(
        put_ctx
    )
    assert any(s.setup_type == "PUT_SETUP_A" for s in sigs_on)
    assert not any(s.setup_type == "PUT_SETUP_A" for s in sigs_off)

    # Causal SMA invariance under -25% afternoon crash on session d -> d+1 rejected
    days: list[date] = []
    cur = date(2026, 6, 1)
    while len(days) < 13:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    spy_up = _make_rth_bars(days, base_price=500.0, step_per_bar=0.05, volume=150_000.0)
    qqq_up = _make_rth_bars(days, base_price=420.0, step_per_bar=0.05, volume=150_000.0)
    vix_dn = _make_rth_bars(days, base_price=16.0, step_per_bar=-0.002, volume=0.0)

    d_idx = pd.DatetimeIndex(spy_up.index)
    session_d = days[11]
    session_d1 = days[12]
    spy_crash = spy_up.copy()
    crash_mask = (d_idx.date == session_d) & (d_idx.time >= time(14, 0, 0))
    spy_crash.loc[crash_mask, ["open", "high", "low", "close"]] *= 0.75
    d1_mask = d_idx.date == session_d1
    spy_crash.loc[d1_mask, ["open", "high", "low", "close"]] *= 0.75

    cfg_bull_only = InstitutionalOptionsConfig(
        account_equity=500_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer1=Layer1Config(
            daily_trend_mode="CAUSAL_SMA",
            daily_sma_fast_sessions=5,
            daily_sma_slow_sessions=10,
            require_bull_trend_for_calls=True,
        ),
        layer2=Layer2Config(
            enable_put_setup_a=False,
            enable_put_setup_b=False,
            call_breadth_mode="CROSS_INDEX_IMPULSE",
            call_impulse_min_ret_pct=0.0001,
            defer_vwap_pullback_latch_until_accepted=True,
        ),
    )
    from rth_backtest.options.chain_store import CausalSyntheticChainAdapter

    synth_m2 = CausalSyntheticChainAdapter(
        default_rv=0.22, min_iv=0.22, min_half_spread=0.01, spread_pct_of_mid=0.002
    )
    res_d_clean = InstitutionalShortDteRunner(cfg_bull_only, chain_port=synth_m2).run(
        {"SPY": spy_up, "QQQ": qqq_up},
        vix_5m=vix_dn,
        start_date=session_d.isoformat(),
        end_date=session_d.isoformat(),
    )
    res_d_crash = InstitutionalShortDteRunner(cfg_bull_only, chain_port=synth_m2).run(
        {"SPY": spy_crash, "QQQ": qqq_up},
        vix_5m=vix_dn,
        start_date=session_d.isoformat(),
        end_date=session_d.isoformat(),
    )
    # Session d morning CALL is accepted and unaffected by >= 14:00 ET crash
    assert any(
        t.direction == "CALL" and to_et_timestamp(t.entry_timestamp_et).time() < time(14, 0, 0)
        for t in res_d_clean.telemetry_records
    )
    d_clean_morning = [
        t
        for t in res_d_clean.telemetry_records
        if to_et_timestamp(t.entry_timestamp_et).time() < time(14, 0, 0)
    ]
    d_crash_morning = [
        t
        for t in res_d_crash.telemetry_records
        if to_et_timestamp(t.entry_timestamp_et).time() < time(14, 0, 0)
    ]
    assert d_clean_morning == d_crash_morning

    # Session d+1 sees post-crash BEARISH/NEUTRAL SMA and rejects CALLs
    res_d1 = InstitutionalShortDteRunner(cfg_bull_only, chain_port=synth_m2).run(
        {"SPY": spy_crash, "QQQ": qqq_up},
        vix_5m=vix_dn,
        start_date=session_d1.isoformat(),
        end_date=session_d1.isoformat(),
    )
    assert res_d1.portfolio.summary.trades == 0
    assert "NON_BULL_TREND_CALL_BLOCKED" in {
        r.reject_reason for r in res_d1.portfolio.rejected_trades
    }

    # Static NEUTRAL & BEARISH both emit NON_BULL_TREND_CALL_BLOCKED
    for static_bias in ("NEUTRAL", "BEARISH"):
        cfg_static = replace(
            cfg_bull_only,
            daily_trend_bias=cast(Any, static_bias),
            layer1=Layer1Config(daily_trend_mode="STATIC", require_bull_trend_for_calls=True),
        )
        res_st = InstitutionalShortDteRunner(cfg_static).run(
            {"SPY": spy_up, "QQQ": qqq_up},
            vix_5m=vix_dn,
            start_date=session_d.isoformat(),
            end_date=session_d.isoformat(),
        )
        assert "NON_BULL_TREND_CALL_BLOCKED" in {
            r.reject_reason for r in res_st.portfolio.rejected_trades
        }


def test_wave7a_m3_vix_pullback_ratio_guard() -> None:
    """M3: call_max_vix_vwap_ratio enforces mild pullback cap and 2-bar rising block."""
    for mode in ("BREADTH_ETF_VWAP", "TICK_STRICT"):
        kwargs: dict[str, Any] = {
            "primary_spot": 601.0,
            "primary_vwap": 600.0,
            "primary_reclaim_pivot": None,
            "paired_spot": 501.0,
            "paired_vwap": 500.0,
            "paired_reclaim_pivot": None,
            "vix_vwap": 16.00,
            "tick_close": 500.0,
            "tick_3bar_avg": 500.0,
            "call_breadth_mode": mode,
            "primary_ret_nbar": 0.002,
            "paired_ret_nbar": 0.002,
            "breadth_close": 181.0,
            "breadth_vwap": 180.0,
            "breadth_ret_nbar": 0.002,
        }
        assert (
            evaluate_call_alignment_gate(
                vix_close=16.10,
                vix_rising_2bars=False,
                call_max_vix_vwap_ratio=1.015,
                **kwargs,
            ).passed
            is True
        )
        assert (
            evaluate_call_alignment_gate(
                vix_close=16.10,
                vix_rising_2bars=False,
                call_max_vix_vwap_ratio=1.0,
                **kwargs,
            ).passed
            is False
        )
        assert (
            evaluate_call_alignment_gate(
                vix_close=16.30,
                vix_rising_2bars=False,
                call_max_vix_vwap_ratio=1.015,
                **kwargs,
            ).passed
            is False
        )
        v_rise = evaluate_call_alignment_gate(
            vix_close=16.10,
            vix_rising_2bars=True,
            call_max_vix_vwap_ratio=1.015,
            **kwargs,
        )
        assert v_rise.passed is False
        assert "VIX rising over prior 2 bars" in v_rise.reason


def test_wave7a_m4_credit_pricing_and_selection_filters() -> None:
    """M4: Credit limit price flooring and orthogonal delta/credit/ratio rejection."""
    assert compute_credit_entry_limit_price(0.95, 1.05, 1.00) == pytest.approx(0.99)
    assert compute_credit_entry_limit_price(0.995, 1.05, 1.00) == pytest.approx(0.995)

    ts_now = _ts("2026-06-16 10:00:00")
    exp_3d = date(2026, 6, 19)  # 3 trading DTE (Tue -> Fri)
    cfg_cr = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            call_structure_mode="BULL_PUT_CREDIT_SPREAD",
            call_dte_tier_override="3_5_DTE",
            credit_spread_put_short_delta=(0.22, 0.32),
            min_credit_dollars=0.35,
            min_credit_to_width_ratio=0.10,
            spread_width_min_dollars=5.0,
            spread_width_max_dollars=10.0,
        )
    )

    # Positive control: 595P (-0.27) / 590P (-0.17), width=5.0, credit_mid=1.00 -> 0.99
    chain_ok = OptionChainSnapshot(
        as_of_et=ts_now,
        underlying="SPY",
        spot_price=600.0,
        contracts=(
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3d,
                right="P", strike=595.0, bid=1.96, ask=2.04, iv=0.22, delta=-0.27, oi=2000,
            ),
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3d,
                right="P", strike=590.0, bid=0.98, ask=1.02, iv=0.23, delta=-0.17, oi=2000,
            ),
        ),
    )
    plan_ok, r_ok = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=chain_ok, config=cfg_cr
    )
    assert plan_ok is not None and r_ok == ""
    assert plan_ok.position_spec.structure == "credit_spread"
    assert plan_ok.dte_tier == "3_5_DTE"
    assert plan_ok.entry_limit_price == pytest.approx(0.99)
    assert plan_ok.position_spec.entry_delta == pytest.approx(0.10)
    assert plan_ok.max_risk_per_contract_usd == pytest.approx(401.0)

    # (a) Out-of-band short delta (-0.42) with credit & width passing
    chain_bad_delta = OptionChainSnapshot(
        as_of_et=ts_now,
        underlying="SPY",
        spot_price=600.0,
        contracts=(
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3d,
                right="P", strike=595.0, bid=1.96, ask=2.04, iv=0.22, delta=-0.42, oi=2000,
            ),
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3d,
                right="P", strike=590.0, bid=0.98, ask=1.02, iv=0.23, delta=-0.20, oi=2000,
            ),
        ),
    )
    p_a, r_a = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=chain_bad_delta, config=cfg_cr
    )
    assert p_a is None and r_a == "OPTION_CREDIT_SPREAD_FILTER"

    # (b) Credit below min_credit_dollars ($0.25 < $0.35), delta & ratio passing
    cfg_low_ratio = replace(
        cfg_cr, layer3=replace(cfg_cr.layer3, min_credit_to_width_ratio=0.04)
    )
    chain_low_cr = OptionChainSnapshot(
        as_of_et=ts_now,
        underlying="SPY",
        spot_price=600.0,
        contracts=(
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3d,
                right="P", strike=595.0, bid=0.99, ask=1.01, iv=0.22, delta=-0.27, oi=2000,
            ),
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3d,
                right="P", strike=590.0, bid=0.73, ask=0.75, iv=0.23, delta=-0.17, oi=2000,
            ),
        ),
    )
    p_b, r_b = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=chain_low_cr, config=cfg_low_ratio
    )
    assert p_b is None and r_b == "OPTION_CREDIT_SPREAD_FILTER"

    # (c) Ratio below min_credit_to_width_ratio ($0.40/$10.00=0.04 < 0.10), credit & delta passing
    chain_low_ratio = OptionChainSnapshot(
        as_of_et=ts_now,
        underlying="SPY",
        spot_price=600.0,
        contracts=(
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3d,
                right="P", strike=595.0, bid=1.99, ask=2.01, iv=0.22, delta=-0.27, oi=2000,
            ),
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3d,
                right="P", strike=585.0, bid=1.58, ask=1.60, iv=0.23, delta=-0.10, oi=2000,
            ),
        ),
    )
    p_c, r_c = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=chain_low_ratio, config=cfg_cr
    )
    assert p_c is None and r_c == "OPTION_CREDIT_SPREAD_FILTER"


def test_wave7a_m5_collateral_sizing_and_chart_stop_geometry() -> None:
    """M5: Credit spread collateral sizing and unit-risk chart-stop geometry denominator."""
    cfg_sz = InstitutionalOptionsConfig(
        daily_trend_bias="BULLISH",
        layer1=Layer1Config(exempt_bull_trend_calls_from_positive_gex=True),
        risk=RiskLimitsConfig(call_alloc_pct=0.015, call_alloc_max_pct=0.020),
    )
    sz_collat = compute_asymmetric_position_size(
        account_equity=50_000.0,
        direction="CALL",
        gex_regime="POSITIVE_GEX",
        entry_limit_price=1.00,
        config=cfg_sz,
        max_risk_per_contract_usd=400.0,
    )
    sz_no_collat = compute_asymmetric_position_size(
        account_equity=50_000.0,
        direction="CALL",
        gex_regime="POSITIVE_GEX",
        entry_limit_price=1.00,
        config=cfg_sz,
    )
    assert sz_collat.accepted is True and sz_collat.contracts == 1
    assert sz_no_collat.accepted is True and sz_no_collat.contracts == 7

    # End-to-end chart-stop geometry uses unit_risk=$4.20 (not credit=$0.80)
    r_day = date(2026, 6, 16)  # Tuesday
    exp_d = date(2026, 6, 19)  # Friday (3 trading DTE)
    spy_5m = _make_rth_bars([r_day], base_price=600.0, step_per_bar=0.05, volume=150_000.0)
    qqq_5m = _make_rth_bars([r_day], base_price=500.0, step_per_bar=0.05, volume=150_000.0)
    vix_5m = _make_rth_bars([r_day], base_price=16.5, step_per_bar=-0.01, volume=0.0)
    # Give CALL_SETUP_B ORH breakout ~1.60 chart distance by placing bar 0..2 low at 599.2
    idx_5m = pd.DatetimeIndex(spy_5m.index)
    bar_sig = to_et_timestamp(datetime.combine(r_day, time(9, 45, 0)))
    spy_5m.loc[idx_5m[0], ["open", "high", "low", "close"]] = [600.0, 600.8, 599.0, 600.0]
    spy_5m.loc[idx_5m[1], ["open", "high", "low", "close"]] = [600.0, 600.7, 599.0, 600.0]
    spy_5m.loc[idx_5m[2], ["open", "high", "low", "close"]] = [600.0, 600.6, 599.0, 600.1]
    spy_5m.loc[bar_sig, ["open", "high", "low", "close", "volume"]] = [
        600.2, 601.5, 600.2, 601.3, 250_000.0,
    ]
    # Note: orh_15 = 600.8, or_mid = 599.9 -> spot 601.3 - 599.9 = 1.40;
    # set bar 0 low to 598.6 -> or_mid = 599.7 -> chart_dist = 1.60 exact!
    spy_5m.loc[idx_5m[0], "low"] = 598.6

    class _GeomCreditPort:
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
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp_d,
                        right="P", strike=595.0, bid=1.59, ask=1.63, iv=0.22, delta=-0.27, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp_d,
                        right="P", strike=590.0, bid=0.78, ask=0.82, iv=0.23, delta=-0.11, oi=5000,
                    ),
                ),
            )

    cfg_geom = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        daily_trend_bias="BULLISH",
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer1=Layer1Config(exempt_bull_trend_calls_from_positive_gex=True),
        layer2=Layer2Config(
            enable_put_setup_a=False,
            enable_put_setup_b=False,
            call_breadth_mode="CROSS_INDEX_IMPULSE",
            call_impulse_min_ret_pct=0.0001,
            defer_vwap_pullback_latch_until_accepted=True,
        ),
        layer3=Layer3Config(
            call_structure_mode="BULL_PUT_CREDIT_SPREAD",
            call_dte_tier_override="3_5_DTE",
            max_implied_chart_stop_pct=0.15,
            apply_chart_stop_geometry_to_spreads=True,
            min_credit_dollars=0.35,
            min_credit_to_width_ratio=0.10,
        ),
        risk=RiskLimitsConfig(
            call_alloc_pct=0.015,
            call_alloc_max_pct=0.020,
            credit_spread_profit_target_pct=0.50,
            credit_spread_stop_loss_mult=1.25,
        ),
    )
    res_geom = InstitutionalShortDteRunner(cfg_geom, chain_port=_GeomCreditPort()).run(
        {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m
    )
    assert res_geom.portfolio.summary.trades >= 1
    assert "CHART_STOP_GEOMETRY_TOO_WIDE" not in {
        r.reject_reason for r in res_geom.portfolio.rejected_trades
    }
    assert res_geom.portfolio.trades[0].option_structure == "credit_spread"

    cfg_geom_tight = replace(
        cfg_geom,
        layer3=replace(cfg_geom.layer3, max_implied_chart_stop_pct=0.02),
    )
    res_geom_tight = InstitutionalShortDteRunner(
        cfg_geom_tight, chain_port=_GeomCreditPort()
    ).run({"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m)
    assert any(
        r.reject_reason == "CHART_STOP_GEOMETRY_TOO_WIDE"
        and to_et_timestamp(r.entry_time) == _ts("2026-06-16 09:50:00")
        for r in res_geom_tight.portfolio.rejected_trades
    )

    cfg_geom_zero = replace(
        cfg_geom,
        layer3=replace(cfg_geom.layer3, max_implied_chart_stop_pct=0.001),
    )
    res_geom_zero = InstitutionalShortDteRunner(
        cfg_geom_zero, chain_port=_GeomCreditPort()
    ).run({"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m)
    assert res_geom_zero.portfolio.summary.trades == 0
    assert "CHART_STOP_GEOMETRY_TOO_WIDE" in {
        r.reject_reason for r in res_geom_zero.portfolio.rejected_trades
    }


def test_wave7a_m6_m7_m8_credit_spread_end_to_end_and_invariance() -> None:
    """M6/M7/M8: Credit spread winner, 5m/1m stop loss, settlement, and hide-the-future."""
    assert len(fields(TradeTelemetryRecord)) == 34

    d1 = date(2026, 6, 16)  # Tuesday
    d2 = date(2026, 6, 17)  # Wednesday
    d3 = date(2026, 6, 18)  # Thursday
    exp_d1 = date(2026, 6, 17)  # 1 trading DTE (for winner/stop/expiration tests)
    exp_d2 = date(2026, 6, 19)  # 3 trading DTE

    class _CreditScenarioPort:
        def __init__(
            self, scenario: str, exp: date, *, corrupt_iv_date: date | None = None
        ) -> None:
            self._scenario = scenario
            self._exp = exp
            self._corrupt_iv_date = corrupt_iv_date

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
            # Default entry quotes: short 595P 1.49/1.53 (mid=1.51), long 590P 0.49/0.51 (mid=0.50)
            # credit_mid=1.01, credit_bid=0.98, credit_ask=1.04 -> entry_credit=1.00
            sb, sa, lb, la = 1.49, 1.53, 0.49, 0.51
            if self._scenario == "winner" and ts.time() >= time(10, 35, 0):
                # 45m after 09:50 entry: close_mid=0.40, close_ask=0.44
                sb, sa, lb, la = 0.59, 0.61, 0.17, 0.23
            elif self._scenario == "stop_5m" and ts.time() >= time(10, 5, 0):
                # close_mid=2.30, close_ask=2.34 -> btc_mkt_limit=2.36
                sb, sa, lb, la = 3.29, 3.31, 0.97, 1.03
            elif self._scenario == "stop_1m" and ts == _ts("2026-06-16 10:03:00"):
                sb, sa, lb, la = 3.29, 3.31, 0.97, 1.03
            is_bad_iv = self._corrupt_iv_date is not None and ts.date() >= self._corrupt_iv_date
            s_iv = 0.99 if is_bad_iv else 0.22
            l_iv = 0.99 if is_bad_iv else 0.24
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=self._exp,
                        right="P", strike=595.0, bid=sb, ask=sa, iv=s_iv, delta=-0.27, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=self._exp,
                        right="P", strike=590.0, bid=lb, ask=la, iv=l_iv, delta=-0.16, oi=5000,
                    ),
                ),
            )

    def _mk_cfg(
        dte_tier: Any = "1_2_DTE", profit_target: float = 0.55
    ) -> InstitutionalOptionsConfig:
        return InstitutionalOptionsConfig(
            account_equity=55_000.0,  # $55k * 0.015 = $825 -> 2 cts at $400 max risk/ct
            daily_trend_bias="BULLISH",
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer1=Layer1Config(exempt_bull_trend_calls_from_positive_gex=True),
            layer2=Layer2Config(
                enable_put_setup_a=False,
                enable_put_setup_b=False,
                call_breadth_mode="CROSS_INDEX_IMPULSE",
                call_impulse_min_ret_pct=0.0001,
                defer_vwap_pullback_latch_until_accepted=True,
            ),
            layer3=Layer3Config(
                call_structure_mode="BULL_PUT_CREDIT_SPREAD",
                credit_dte_tier_override=dte_tier,
                min_credit_dollars=0.35,
                min_credit_to_width_ratio=0.10,
            ),
            risk=RiskLimitsConfig(
                call_alloc_pct=0.015,
                call_alloc_max_pct=0.020,
                credit_spread_profit_target_pct=profit_target,
                credit_spread_stop_loss_mult=1.25,
                call_time_stop_minutes=25.0,
                time_stop_max_dte=5,
                stop_marketable_limit_offset=0.02,
                commission_per_contract=0.65,
                historical_intrabar_bs_reprice=False,
            ),
        )

    spy_d1 = _make_rth_bars([d1], base_price=600.0, step_per_bar=0.05, volume=150_000.0)
    qqq_d1 = _make_rth_bars([d1], base_price=500.0, step_per_bar=0.05, volume=150_000.0)
    vix_d1 = _make_rth_bars([d1], base_price=16.5, step_per_bar=-0.01, volume=0.0)

    # 1. Winner (55% target at 45m RTH; +Theta never time-stops at 25m)
    res_win = InstitutionalShortDteRunner(
        _mk_cfg("1_2_DTE", profit_target=0.55),
        chain_port=_CreditScenarioPort("winner", exp_d1),
    ).run({"SPY": spy_d1, "QQQ": qqq_d1}, vix_5m=vix_d1)
    assert len(res_win.portfolio.trades) == 1
    tw = res_win.portfolio.trades[0]
    assert tw.direction == "long"
    assert tw.instrument == "credit_spread"
    assert tw.option_structure == "credit_spread"
    assert tw.contracts == 2
    assert tw.entry_credit_debit == pytest.approx(-1.00)
    assert tw.max_risk == pytest.approx(800.0)
    assert "TIME_STOP" not in tw.exit_reason
    assert "TARGET_COMPLETE" in tw.exit_reason
    assert tw.commission == pytest.approx(5.20)
    assert tw.net_pnl == pytest.approx(106.80)

    # 2. 5m Stop Loss (1.25x credit)
    res_sl5 = InstitutionalShortDteRunner(
        _mk_cfg("1_2_DTE", profit_target=0.55),
        chain_port=_CreditScenarioPort("stop_5m", exp_d1),
    ).run({"SPY": spy_d1, "QQQ": qqq_d1}, vix_5m=vix_d1)
    assert len(res_sl5.portfolio.trades) == 1
    ts5 = res_sl5.portfolio.trades[0]
    assert ts5.exit_reason == "HARD_PREMIUM_STOP"
    assert ts5.commission == pytest.approx(5.20)
    assert ts5.net_pnl == pytest.approx(-277.20)

    # 3. 1m Intrabar Stop Loss
    m1_idx = pd.date_range(
        pd.Timestamp(f"{d1.isoformat()} 09:30:00", tz=ET_TZ),
        periods=390,
        freq="1min",
    )
    spy_1m = spy_d1.reindex(m1_idx, method="ffill").copy()
    spy_1m["volume"] = 30_000.0
    res_sl1 = InstitutionalShortDteRunner(
        _mk_cfg("1_2_DTE", profit_target=0.55),
        chain_port=_CreditScenarioPort("stop_1m", exp_d1),
    ).run({"SPY": spy_d1, "QQQ": qqq_d1}, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=vix_d1)
    assert len(res_sl1.portfolio.trades) == 1
    ts1 = res_sl1.portfolio.trades[0]
    assert ts1.exit_reason == "HARD_PREMIUM_STOP"
    assert to_et_timestamp(ts1.exit_time) == _ts("2026-06-16 10:03:00")
    assert ts1.net_pnl == pytest.approx(-277.20)

    # 4. Expiration Settlement: Crash ($550 -> clamped $5 width = -$802.60) & OTM ($605 = +$197.40)
    spy_exp_crash = _make_rth_bars([d1, d2], base_price=600.0, step_per_bar=0.05, volume=150_000.0)
    idx_e = pd.DatetimeIndex(spy_exp_crash.index)
    spy_exp_crash.loc[
        (idx_e.date == d2) & (idx_e.time >= time(15, 55, 0)),
        ["open", "high", "low", "close"],
    ] = 550.0
    qqq_d12 = _make_rth_bars([d1, d2], base_price=500.0, step_per_bar=0.05, volume=150_000.0)
    vix_d12 = _make_rth_bars([d1, d2], base_price=16.5, step_per_bar=-0.01, volume=0.0)
    cfg_exp = _mk_cfg("1_2_DTE", profit_target=0.99)
    exp_tiers = {
        **cfg_exp.layer3.contract_tiers,
        "1_2_DTE": replace(
            cfg_exp.layer3.contract_tiers["1_2_DTE"],
            max_hold_minutes_call=2000,
        ),
    }
    cfg_exp = replace(
        cfg_exp,
        execution_vehicle="INDEX_CASH_SETTLED",
        layer3=replace(cfg_exp.layer3, contract_tiers=exp_tiers),
        risk=replace(cfg_exp.risk, credit_spread_stop_loss_mult=10.0),
    )
    res_crash = InstitutionalShortDteRunner(
        cfg_exp, chain_port=_CreditScenarioPort("hold", exp_d1)
    ).run({"SPY": spy_exp_crash, "QQQ": qqq_d12}, vix_5m=vix_d12)
    t_crash = res_crash.portfolio.trades[0]
    assert t_crash.exit_reason == "EXPIRATION_SETTLEMENT"
    assert t_crash.commission == pytest.approx(2.60)
    assert t_crash.net_pnl == pytest.approx(-802.60)

    spy_exp_otm = _make_rth_bars([d1, d2], base_price=600.0, step_per_bar=0.05, volume=150_000.0)
    spy_exp_otm.loc[
        (idx_e.date == d2) & (idx_e.time >= time(15, 55, 0)),
        ["open", "high", "low", "close"],
    ] = 605.0
    res_otm = InstitutionalShortDteRunner(
        cfg_exp, chain_port=_CreditScenarioPort("hold", exp_d1)
    ).run({"SPY": spy_exp_otm, "QQQ": qqq_d12}, vix_5m=vix_d12)
    t_otm = res_otm.portfolio.trades[0]
    assert t_otm.exit_reason == "EXPIRATION_SETTLEMENT"
    assert t_otm.commission == pytest.approx(2.60)
    assert t_otm.net_pnl == pytest.approx(197.40)

    # 5. Hide-the-Future: corrupt Session 3 -> Sessions 1-2 trades & telemetry bit-identical
    spy_3d = _make_rth_bars([d1, d2, d3], base_price=600.0, step_per_bar=0.05, volume=150_000.0)
    qqq_3d = _make_rth_bars([d1, d2, d3], base_price=500.0, step_per_bar=0.05, volume=150_000.0)
    vix_3d = _make_rth_bars([d1, d2, d3], base_price=16.5, step_per_bar=-0.01, volume=0.0)
    spy_3d_dirty = spy_3d.copy()
    d3_mask = pd.DatetimeIndex(spy_3d_dirty.index).date == d3
    spy_3d_dirty.loc[d3_mask, ["open", "high", "low", "close"]] *= 10.0
    spy_3d_dirty.loc[d3_mask, "volume"] *= 100.0

    port_clean = _CreditScenarioPort("winner", exp_d2)
    port_dirty = _CreditScenarioPort("winner", exp_d2, corrupt_iv_date=d3)
    res_htf_clean = InstitutionalShortDteRunner(
        _mk_cfg("3_5_DTE", profit_target=0.55), chain_port=port_clean
    ).run({"SPY": spy_3d, "QQQ": qqq_3d}, vix_5m=vix_3d)
    res_htf_dirty = InstitutionalShortDteRunner(
        _mk_cfg("3_5_DTE", profit_target=0.55), chain_port=port_dirty
    ).run({"SPY": spy_3d_dirty, "QQQ": qqq_3d}, vix_5m=vix_3d)
    tr_clean_12 = [t for t in res_htf_clean.portfolio.trades if t.session_date < d3.isoformat()]
    tr_dirty_12 = [t for t in res_htf_dirty.portfolio.trades if t.session_date < d3.isoformat()]
    assert tr_clean_12 and tr_clean_12 == tr_dirty_12
    tel_clean_12 = [
        t
        for t in res_htf_clean.telemetry_records
        if to_et_timestamp(t.exit_timestamp_et).date() < d3
    ]
    tel_dirty_12 = [
        t
        for t in res_htf_dirty.telemetry_records
        if to_et_timestamp(t.exit_timestamp_et).date() < d3
    ]
    assert tel_clean_12 == tel_dirty_12


def test_wave7a_m9_always_debit_and_iv_adaptive_router() -> None:
    """M9: ALWAYS_DEBIT_SPREAD forces 5_10_DTE in low IV; hybrid router switches on VIX/IVR."""
    ts_now = _ts("2026-06-16 10:00:00")  # Tuesday
    exp_3_5 = date(2026, 6, 19)  # Friday: 3 trad DTE
    exp_5_10 = date(2026, 6, 24)  # Wed next wk: 8 cal / 6 trad DTE

    chain = OptionChainSnapshot(
        as_of_et=ts_now,
        underlying="SPY",
        spot_price=600.0,
        contracts=(
            # 5_10_DTE call vertical
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_5_10,
                right="C", strike=595.0, bid=9.98, ask=10.02, iv=0.14, delta=0.62, oi=2000,
            ),
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_5_10,
                right="C", strike=605.0, bid=4.98, ask=5.02, iv=0.14, delta=0.30, oi=2000,
            ),
            # 3_5_DTE bull put credit spread
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3_5,
                right="P", strike=595.0, bid=1.96, ask=2.04, iv=0.20, delta=-0.27, oi=2000,
            ),
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3_5,
                right="P", strike=590.0, bid=0.98, ask=1.02, iv=0.21, delta=-0.16, oi=2000,
            ),
        ),
    )

    cfg_always = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            call_structure_mode="ALWAYS_DEBIT_SPREAD",
            call_dte_tier_override="5_10_DTE",
            debit_spread_fallback_to_long_option=False,
        )
    )
    p_always, _ = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=chain, config=cfg_always,
        vix_value=13.0, entry_iv_rank=10.0,
    )
    assert p_always is not None
    assert p_always.position_spec.structure == "debit_spread"
    assert p_always.dte_tier == "5_10_DTE"
    assert p_always.dte_calendar == 8
    assert p_always.dte_trading_sessions == 6

    cfg_hybrid = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            call_structure_mode="CREDIT_HIGH_IV_DEBIT_LOW_IV",
            bull_credit_min_vix=15.0,
            bull_credit_min_iv_rank=25.0,
            credit_dte_tier_override="3_5_DTE",
            call_dte_tier_override="5_10_DTE",
            debit_spread_fallback_to_long_option=False,
        )
    )
    p_low, _ = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=chain, config=cfg_hybrid,
        vix_value=13.5, entry_iv_rank=15.0,
    )
    assert p_low is not None
    assert p_low.position_spec.structure == "debit_spread"
    assert p_low.dte_tier == "5_10_DTE"

    p_hi_vix, _ = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=chain, config=cfg_hybrid,
        vix_value=16.5, entry_iv_rank=15.0,
    )
    assert p_hi_vix is not None
    assert p_hi_vix.position_spec.structure == "credit_spread"
    assert p_hi_vix.dte_tier == "3_5_DTE"

    p_hi_ivr, _ = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=chain, config=cfg_hybrid,
        vix_value=13.5, entry_iv_rank=30.0,
    )
    assert p_hi_ivr is not None
    assert p_hi_ivr.position_spec.structure == "credit_spread"
    assert p_hi_ivr.dte_tier == "3_5_DTE"


def test_wave7a_m10_grid_modal_consensus_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M10: wave7a 12-candidate grid, modal consensus tie-break, and CLI consensus artifacts."""
    import json

    base_cfg = InstitutionalOptionsConfig()
    assert base_cfg.risk.allow_selective_trend_window is True
    w7_grid = build_wave7a_hypothesis_grid(base_cfg)
    assert len(w7_grid) == 12
    assert [c.complexity_rank for c in w7_grid] == list(range(12))
    assert len({c.candidate_id for c in w7_grid}) == 12
    assert w7_grid[0].candidate_id == "W7_C00_w6c02_call_only_control"
    assert w7_grid[0].config.risk.allow_selective_trend_window is False
    assert w7_grid[1].config.risk.allow_selective_trend_window is True
    assert w7_grid[1].config.layer1.require_bull_trend_for_calls is True
    assert w7_grid[1].config.risk.call_alloc_pct == pytest.approx(0.015)
    assert w7_grid[1].config.risk.call_alloc_max_pct == pytest.approx(0.020)
    assert w7_grid[3].config.layer3.call_dte_tier_override == "5_10_DTE"
    assert w7_grid[4].config.layer2.call_max_vix_vwap_ratio == pytest.approx(1.015)
    assert w7_grid[5].config.layer3.call_structure_mode == "BULL_PUT_CREDIT_SPREAD"
    assert w7_grid[7].config.risk.credit_spread_profit_target_pct == pytest.approx(0.55)
    assert w7_grid[8].config.risk.credit_spread_stop_loss_mult == pytest.approx(1.50)
    assert w7_grid[9].config.layer2.call_breadth_mode == "TICK_OR_NON_TICK_FALLBACK"
    assert w7_grid[10].config.layer3.call_structure_mode == "CREDIT_HIGH_IV_DEBIT_LOW_IV"
    assert w7_grid[11].config.layer1.pre_catalyst_max_dte == 5
    assert w7_grid[11].config.risk.pre_catalyst_max_dte == 5
    assert w7_grid[11].config.layer3.credit_dte_tier_override == "3_5_DTE"
    assert w7_grid[11].config.layer3.call_dte_tier_override == "5_10_DTE"

    # Tie-breaking: (win_count, -complexity_rank, latest_fold_won)
    folds_tie_rank = pd.DataFrame(
        [
            {"fold_index": 1, "selected_candidate_id": w7_grid[3].candidate_id},
            {"fold_index": 2, "selected_candidate_id": w7_grid[5].candidate_id},
            {"fold_index": 3, "selected_candidate_id": w7_grid[3].candidate_id},
            {"fold_index": 4, "selected_candidate_id": w7_grid[5].candidate_id},
        ]
    )
    winner, wins = select_modal_consensus_candidate(folds_tie_rank, w7_grid)
    assert winner.candidate_id == w7_grid[3].candidate_id and wins == 2

    folds_clear_mode = pd.DataFrame(
        [
            {"fold_index": 1, "selected_candidate_id": w7_grid[0].candidate_id},
            {"fold_index": 2, "selected_candidate_id": w7_grid[7].candidate_id},
            {"fold_index": 3, "selected_candidate_id": w7_grid[7].candidate_id},
        ]
    )
    winner2, wins2 = select_modal_consensus_candidate(folds_clear_mode, w7_grid)
    assert winner2.candidate_id == w7_grid[7].candidate_id and wins2 == 2

    same_rank_pair = (
        ShortDteCandidateSpec("EQ_EARLY", 2, "early", base_cfg),
        ShortDteCandidateSpec("EQ_LATE", 2, "late", base_cfg),
    )
    folds_tie_recency = pd.DataFrame(
        [
            {"fold_index": 1, "selected_candidate_id": "EQ_EARLY"},
            {"fold_index": 3, "selected_candidate_id": "EQ_LATE"},
        ]
    )
    winner3, wins3 = select_modal_consensus_candidate(folds_tie_recency, same_rank_pair)
    assert winner3.candidate_id == "EQ_LATE" and wins3 == 1

    # Monkeypatched 2x3 CLI smoke test writes selected_consensus_config/meta.json
    q_syn = (
        QuarterSlice("Q1", "2026-06-15", "2026-06-16"),
        QuarterSlice("Q2", "2026-06-17", "2026-06-18"),
        QuarterSlice("Q3", "2026-06-19", "2026-06-22"),
    )
    all_d = [
        date(2026, 6, 15), date(2026, 6, 16),
        date(2026, 6, 17), date(2026, 6, 18),
        date(2026, 6, 19), date(2026, 6, 22),
    ]
    spy_5m = _make_rth_bars(all_d, base_price=600.0, step_per_bar=0.02, volume=150_000.0)
    qqq_5m = _make_rth_bars(all_d, base_price=500.0, step_per_bar=0.02, volume=150_000.0)
    vix_5m = _make_rth_bars(all_d, base_price=16.5, step_per_bar=-0.01, volume=0.0)
    two_cands = (w7_grid[0], w7_grid[7])
    monkeypatch.setattr(wfa_cli_mod, "DEFAULT_WAVE4_QUARTERS", q_syn)
    monkeypatch.setattr(wfa_cli_mod, "build_wave7a_hypothesis_grid", lambda _cfg: two_cands)

    d_5m = tmp_path / "ohlcv_5m"
    store_5m = RthBarStore(d_5m, timeframe="5m", rth_only=False)
    store_5m.save_symbol("SPY", spy_5m)
    store_5m.save_symbol("QQQ", qqq_5m)
    store_5m.save_symbol("$VIX", vix_5m)
    out_wfa = tmp_path / "w7_out"
    rc = wfa_cli_main(
        [
            "--data-dir", str(d_5m),
            "--out-dir", str(out_wfa),
            "--vix-symbol", "$VIX",
            "--grid", "wave7a",
            "--train-quarters-rolling", "1",
            "--min-is-trades", "15",
            "--modified-sharpe",
        ]
    )
    assert rc == 0
    cfg_path = out_wfa / "selected_consensus_config.json"
    meta_path = out_wfa / "selected_consensus_meta.json"
    assert cfg_path.is_file()
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["candidate_id"] in {c.candidate_id for c in two_cands}
    assert meta["total_anchored_folds"] == 2
    assert meta["anchored_fold_wins"] >= 1
    reloaded = InstitutionalOptionsConfig.from_json_file(cfg_path)
    assert "5_10_DTE" in reloaded.layer3.contract_tiers


def test_wave7a_low_backlog_closures_m11_m12_m13_m14(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M11-M14: Close W7A-LOW-2, W7A-LOW-3, W6A-LOW-1, and W5-LOW-2."""
    # M11 (W7A-LOW-2): DEFAULT mode honors call_dte_tier_override for CALL, PUT stays default
    exp_2d = date(2026, 6, 17)  # 2 trading DTE -> 1_2_DTE
    exp_6d = date(2026, 6, 23)  # 6 trading DTE -> 5_10_DTE
    as_of_m11 = _ts("2026-06-15 09:45:00")
    chain_m11 = OptionChainSnapshot(
        as_of_et=as_of_m11,
        underlying="SPY",
        spot_price=600.0,
        contracts=(
            _make_contract(
                as_of_et=as_of_m11, underlying="SPY", spot=600.0, expiration=exp_2d,
                right="C", strike=600.0, bid=2.98, ask=3.02, iv=0.20, delta=0.58, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of_m11, underlying="SPY", spot=600.0, expiration=exp_2d,
                right="P", strike=600.0, bid=2.98, ask=3.02, iv=0.20, delta=-0.52, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of_m11, underlying="SPY", spot=600.0, expiration=exp_6d,
                right="C", strike=600.0, bid=4.00, ask=4.04, iv=0.20, delta=0.58, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of_m11, underlying="SPY", spot=600.0, expiration=exp_6d,
                right="P", strike=600.0, bid=4.00, ask=4.04, iv=0.20, delta=-0.52, oi=5000,
            ),
        ),
    )
    cfg_m11 = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            default_dte_tier="1_2_DTE",
            call_structure_mode="DEFAULT",
            call_dte_tier_override="5_10_DTE",
        )
    )
    plan_c, reason_c = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=chain_m11, config=cfg_m11
    )
    assert plan_c is not None and reason_c == ""
    assert plan_c.dte_tier == "5_10_DTE"
    assert plan_c.position_spec.structure == "long_option"
    assert plan_c.position_spec.expiration == exp_6d
    plan_p, reason_p = select_option_contract_with_reason(
        symbol="SPY", direction="PUT", chain=chain_m11, config=cfg_m11
    )
    assert plan_p is not None and reason_p == ""
    assert plan_p.dte_tier == "1_2_DTE"
    assert plan_p.position_spec.structure == "long_option"
    assert plan_p.position_spec.expiration == exp_2d

    # M12 (W7A-LOW-3): d2 09:35 5m chain omits 590P (long_q=None) while 595P (short_q) is valid;
    # last_valid_iv_date must refresh to d2 so 1m BS-repriced HARD_PREMIUM_STOP fires < 09:40 ET.
    d1 = date(2026, 6, 16)
    d2 = date(2026, 6, 17)
    exp_m12 = date(2026, 6, 19)  # 3 trading DTE from d1
    spy_m12 = _make_rth_bars([d1, d2], base_price=600.0, step_per_bar=0.05, volume=150_000.0)
    qqq_m12 = _make_rth_bars([d1, d2], base_price=500.0, step_per_bar=0.05, volume=150_000.0)
    vix_m12 = _make_rth_bars([d1, d2], base_price=16.5, step_per_bar=-0.01, volume=0.0)
    # Keep d2 09:35..09:40 5m bar open/close safely above chart stop while dropping 1m low at 09:37
    d2_bar2 = _ts("2026-06-17 09:35:00")
    spy_m12.loc[d2_bar2, ["open", "high", "low", "close"]] = [604.0, 604.1, 591.0, 604.0]
    m1_idx_d1 = pd.date_range(
        pd.Timestamp(f"{d1.isoformat()} 09:30:00", tz=ET_TZ),
        periods=390,
        freq="1min",
    )
    spy_1m_d1 = (
        spy_m12.loc[pd.DatetimeIndex(spy_m12.index).date == d1]
        .reindex(m1_idx_d1, method="ffill")
        .copy()
    )
    spy_1m_d1["volume"] = 30_000.0
    m1_idx_d2 = pd.date_range(
        pd.Timestamp(f"{d2.isoformat()} 09:30:00", tz=ET_TZ),
        periods=390,
        freq="1min",
    )
    spy_1m_d2 = pd.DataFrame(
        {
            "open": 604.0,
            "high": 604.1,
            "low": 603.9,
            "close": 604.0,
            "volume": 30_000.0,
        },
        index=m1_idx_d2,
    )
    spy_1m_d2.loc[_ts("2026-06-17 09:37:00"), ["low", "close"]] = [591.0, 591.5]
    spy_1m_d12 = pd.concat([spy_1m_d1, spy_1m_d2])

    class _MissingLongWingPort:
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
            if ts.date() == d2 and ts.minute % 5 != 0:
                return OptionChainSnapshot(
                    as_of_et=ts, underlying=underlying, spot_price=spot_price, contracts=()
                )
            if ts.date() == d2 and ts == _ts("2026-06-17 09:35:00"):
                # Omit 590P (long_strike); keep 595P (short_strike) valid with iv=0.45
                return OptionChainSnapshot(
                    as_of_et=ts,
                    underlying=underlying,
                    spot_price=spot_price,
                    contracts=(
                        _make_contract(
                            as_of_et=ts, underlying=underlying, spot=spot_price,
                            expiration=exp_m12, right="P", strike=595.0,
                            bid=0.99, ask=1.01, iv=0.45, delta=-0.18, oi=5000,
                        ),
                    ),
                )
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price,
                        expiration=exp_m12, right="P", strike=595.0,
                        bid=1.49, ask=1.53, iv=0.22, delta=-0.27, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price,
                        expiration=exp_m12, right="P", strike=590.0,
                        bid=0.49, ask=0.51, iv=0.24, delta=-0.16, oi=5000,
                    ),
                ),
            )

    cfg_m12 = InstitutionalOptionsConfig(
        account_equity=55_000.0,
        daily_trend_bias="BULLISH",
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer1=Layer1Config(exempt_bull_trend_calls_from_positive_gex=True),
        layer2=Layer2Config(
            enable_put_setup_a=False,
            enable_put_setup_b=False,
            call_breadth_mode="CROSS_INDEX_IMPULSE",
            call_impulse_min_ret_pct=0.0001,
            defer_vwap_pullback_latch_until_accepted=True,
        ),
        layer3=Layer3Config(
            call_structure_mode="BULL_PUT_CREDIT_SPREAD",
            credit_dte_tier_override="3_5_DTE",
            min_credit_dollars=0.35,
            min_credit_to_width_ratio=0.10,
        ),
        risk=RiskLimitsConfig(
            call_alloc_pct=0.015,
            call_alloc_max_pct=0.020,
            credit_spread_profit_target_pct=0.99,
            credit_spread_stop_loss_mult=1.25,
            call_time_stop_minutes=9999.0,
            time_stop_max_dte=5,
            historical_intrabar_bs_reprice=True,
        ),
    )
    res_m12 = InstitutionalShortDteRunner(cfg_m12, chain_port=_MissingLongWingPort()).run(
        {"SPY": spy_m12, "QQQ": qqq_m12},
        bars_1m_by_symbol={"SPY": spy_1m_d12},
        vix_5m=vix_m12,
    )
    assert len(res_m12.portfolio.trades) >= 1
    t_m12 = res_m12.portfolio.trades[0]
    assert t_m12.exit_reason == "HARD_PREMIUM_STOP"
    assert to_et_timestamp(t_m12.exit_time) < _ts("2026-06-17 09:40:00")

    # M13 (W6A-LOW-1): QQQ pre-market 08:00 bar must not leak 12:00 ET RTH session_open
    d_m13 = date(2026, 6, 15)
    spy_m13 = _make_rth_bars([d_m13], base_price=600.0, step_per_bar=0.02, volume=150_000.0)
    qqq_m13 = pd.DataFrame(
        [
            {
                "open": 505.0,
                "high": 505.2,
                "low": 504.8,
                "close": 505.0,
                "volume": 50_000.0,
            },
            {
                "open": 510.0,
                "high": 510.2,
                "low": 509.8,
                "close": 510.0,
                "volume": 150_000.0,
            },
        ],
        index=pd.DatetimeIndex([_ts("2026-06-15 08:00:00"), _ts("2026-06-15 12:00:00")]),
    )
    vix_m13 = _make_rth_bars([d_m13], base_price=16.5, step_per_bar=0.0, volume=0.0)
    recorded_pso: list[tuple[pd.Timestamp, float | None]] = []
    orig_eval = SetupStateMachine.evaluate_bar

    def _spy_eval_wrapper(
        self_sm: SetupStateMachine, ctx: ClosedBarContext
    ) -> tuple[SetupSignal, ...]:
        if ctx.symbol == "SPY":
            recorded_pso.append((ctx.bar_timestamp_et, ctx.paired_session_open))
        return orig_eval(self_sm, ctx)

    monkeypatch.setattr(SetupStateMachine, "evaluate_bar", _spy_eval_wrapper)
    InstitutionalShortDteRunner(
        InstitutionalOptionsConfig(
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
        )
    ).run({"SPY": spy_m13, "QQQ": qqq_m13}, vix_5m=vix_m13)
    pre_noon = [
        pso for ts, pso in recorded_pso if time(9, 35, 0) <= ts.time() <= time(11, 55, 0)
    ]
    post_noon = [pso for ts, pso in recorded_pso if ts.time() >= time(12, 5, 0)]
    assert len(pre_noon) > 0 and all(pso is None for pso in pre_noon)
    assert len(post_noon) > 0 and all(pso == pytest.approx(510.0) for pso in post_noon)

    # M14 (W5-LOW-2): Non-greedy debit-spread search skips 600C without valid wing -> 598C/603C
    exp_m14 = date(2026, 6, 17)  # 2 trading DTE -> 1_2_DTE
    chain_m14 = OptionChainSnapshot(
        as_of_et=as_of_m11,
        underlying="SPY",
        spot_price=600.0,
        contracts=(
            _make_contract(
                as_of_et=as_of_m11, underlying="SPY", spot=600.0, expiration=exp_m14,
                right="C", strike=600.0, bid=4.98, ask=5.02, iv=0.25, delta=0.625, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of_m11, underlying="SPY", spot=600.0, expiration=exp_m14,
                right="C", strike=598.0, bid=6.18, ask=6.22, iv=0.25, delta=0.64, oi=5000,
            ),
            _make_contract(
                as_of_et=as_of_m11, underlying="SPY", spot=600.0, expiration=exp_m14,
                right="C", strike=603.0, bid=2.48, ask=2.52, iv=0.25, delta=0.30, oi=5000,
            ),
        ),
    )
    cfg_m14 = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            allow_high_iv_call_debit_spread=True,
            enforce_debit_spread_delta_band=True,
            debit_spread_fallback_to_long_option=False,
        )
    )
    plan_m14, reason_m14 = select_option_contract_with_reason(
        symbol="SPY", direction="CALL", chain=chain_m14, config=cfg_m14, vix_value=30.0
    )
    assert plan_m14 is not None and reason_m14 == ""
    assert plan_m14.position_spec.structure == "debit_spread"
    assert plan_m14.position_spec.long_strike == pytest.approx(598.0)
    assert plan_m14.position_spec.short_strike == pytest.approx(603.0)


def _make_wave7b_pos(
    *,
    entry_structure: Any = "credit_spread",
    direction: Any = "CALL",
    right: OptionRight = "P",
    long_strike: float = 590.0,
    short_strike: float | None = 595.0,
    expiration: date = date(2026, 6, 19),
    entry_ts: str = "2026-06-16 09:50:00",
    dte_trading_at_entry: int = 3,
    entry_fill_price: float = 1.00,
    initial_contracts: int = 2,
    remaining_contracts: int = 2,
    chart_invalidation_level: float = 599.0,
    t1_price: float = 602.0,
    t2_price: float = 605.0,
    t1_done: bool = False,
    t2_done: bool = False,
    runner_lock_active: bool = False,
    profit_ratchet_active: bool = False,
    max_hold_minutes: int | None = 60,
) -> OpenOptionPosition:
    entry_dt = _ts(entry_ts)
    return OpenOptionPosition(
        trade_id="W7B_T1",
        symbol="SPY",
        vehicle="ETF",
        direction=direction,
        entry_timestamp_et=entry_dt,
        dte_at_entry=(expiration - entry_dt.date()).days,
        right=right,
        long_strike=long_strike,
        expiration=expiration,
        entry_fill_price=entry_fill_price,
        initial_contracts=initial_contracts,
        remaining_contracts=remaining_contracts,
        chart_invalidation_level=chart_invalidation_level,
        t1_price=t1_price,
        t2_price=t2_price,
        short_strike=short_strike,
        t1_done=t1_done,
        t2_done=t2_done,
        runner_lock_active=runner_lock_active,
        max_hold_minutes=max_hold_minutes,
        dte_trading_at_entry=dte_trading_at_entry,
        profit_ratchet_active=profit_ratchet_active,
        entry_structure=entry_structure,
    )


def test_wave7b_m1_config_validation_and_roundtrip() -> None:
    """M1: Wave 7B config round-trip, float normalization, and strict ValueError checks."""
    l2_custom = Layer2Config(enable_call_setup_b=False)
    assert Layer2Config.from_dict(
        {"enable_call_setup_b": False}
    ).enable_call_setup_b is False

    l3_custom = Layer3Config(call_structure_mode="CREDIT_HIGH_IV_ONLY")
    assert Layer3Config.from_dict(
        {"call_structure_mode": "CREDIT_HIGH_IV_ONLY"}
    ).call_structure_mode == "CREDIT_HIGH_IV_ONLY"

    for mode in ("INTRADAY_5M", "SHORT_STRIKE_TOUCH", "NONE"):
        risk_rt = RiskLimitsConfig(
            credit_spread_chart_stop_mode=cast(Any, mode),
            credit_short_strike_stop_buffer_pct=cast(Any, 0),
            disable_max_hold_on_credit_spreads=True,
            multiday_spread_min_trading_dte=4,
            disable_spot_t1_on_multiday_spreads=True,
            disable_5m_chart_stop_on_multiday_debit_spreads=True,
            disable_ratchet_on_multiday_spreads=True,
            exit_spreads_on_bull_trend_loss=True,
        )
        assert isinstance(risk_rt.credit_short_strike_stop_buffer_pct, float)
        assert risk_rt.credit_short_strike_stop_buffer_pct == 0.0
        cfg = InstitutionalOptionsConfig(layer2=l2_custom, layer3=l3_custom, risk=risk_rt)
        reloaded = InstitutionalOptionsConfig.from_dict(cfg.to_dict())
        assert reloaded == cfg
        assert isinstance(reloaded.risk.credit_short_strike_stop_buffer_pct, float)
        assert reloaded.risk.credit_short_strike_stop_buffer_pct == 0.0
        assert reloaded.layer2.enable_call_setup_b is False
        assert reloaded.layer3.call_structure_mode == "CREDIT_HIGH_IV_ONLY"
        assert reloaded.risk.credit_spread_chart_stop_mode == mode
        assert reloaded.risk.disable_max_hold_on_credit_spreads is True
        assert reloaded.risk.multiday_spread_min_trading_dte == 4
        assert reloaded.risk.disable_spot_t1_on_multiday_spreads is True
        assert reloaded.risk.disable_5m_chart_stop_on_multiday_debit_spreads is True
        assert reloaded.risk.disable_ratchet_on_multiday_spreads is True
        assert reloaded.risk.exit_spreads_on_bull_trend_loss is True

    # Boundary acceptances
    r_zero = RiskLimitsConfig.from_dict({"credit_short_strike_stop_buffer_pct": 0})
    assert isinstance(r_zero.credit_short_strike_stop_buffer_pct, float)
    assert r_zero.credit_short_strike_stop_buffer_pct == 0.0
    assert (
        RiskLimitsConfig(
            credit_short_strike_stop_buffer_pct=0.0
        ).credit_short_strike_stop_buffer_pct
        == 0.0
    )
    assert (
        RiskLimitsConfig(
            credit_short_strike_stop_buffer_pct=0.10
        ).credit_short_strike_stop_buffer_pct
        == 0.10
    )
    assert RiskLimitsConfig.from_dict(
        {"credit_short_strike_stop_buffer_pct": 0.10}
    ).credit_short_strike_stop_buffer_pct == 0.10
    assert RiskLimitsConfig(multiday_spread_min_trading_dte=1).multiday_spread_min_trading_dte == 1
    assert RiskLimitsConfig(multiday_spread_min_trading_dte=3).multiday_spread_min_trading_dte == 3
    assert RiskLimitsConfig.from_dict(
        {"multiday_spread_min_trading_dte": 1}
    ).multiday_spread_min_trading_dte == 1
    assert RiskLimitsConfig.from_dict(
        {"multiday_spread_min_trading_dte": 3}
    ).multiday_spread_min_trading_dte == 3

    # Invalid call_structure_mode
    for bad_mode in ("BOGUS", 123):
        with pytest.raises(ValueError):
            Layer3Config(call_structure_mode=cast(Any, bad_mode))
        with pytest.raises(ValueError):
            Layer3Config.from_dict({"call_structure_mode": bad_mode})

    # Invalid credit_spread_chart_stop_mode
    for bad_cs_mode in ("DAILY", 123, False):
        with pytest.raises(ValueError):
            RiskLimitsConfig(credit_spread_chart_stop_mode=cast(Any, bad_cs_mode))
        with pytest.raises(ValueError):
            RiskLimitsConfig.from_dict({"credit_spread_chart_stop_mode": bad_cs_mode})

    # Non-bool rejections on enable_call_setup_b and all 5 new RiskLimitsConfig bool fields
    for bad_bool in ("false", "true", 1, 0, None):
        with pytest.raises(ValueError):
            Layer2Config(enable_call_setup_b=cast(Any, bad_bool))
        with pytest.raises(ValueError):
            Layer2Config.from_dict({"enable_call_setup_b": bad_bool})
        for field_name in (
            "disable_max_hold_on_credit_spreads",
            "disable_spot_t1_on_multiday_spreads",
            "disable_5m_chart_stop_on_multiday_debit_spreads",
            "disable_ratchet_on_multiday_spreads",
            "exit_spreads_on_bull_trend_loss",
        ):
            with pytest.raises(ValueError):
                RiskLimitsConfig(**{field_name: cast(Any, bad_bool)})
            with pytest.raises(ValueError):
                RiskLimitsConfig.from_dict({field_name: bad_bool})

    # Invalid credit_short_strike_stop_buffer_pct
    for bad_buf in (True, False, -0.001, 0.1001, float("nan"), float("inf"), "0.02"):
        with pytest.raises(ValueError):
            RiskLimitsConfig(credit_short_strike_stop_buffer_pct=cast(Any, bad_buf))
        with pytest.raises(ValueError):
            RiskLimitsConfig.from_dict({"credit_short_strike_stop_buffer_pct": bad_buf})

    # Invalid multiday_spread_min_trading_dte
    for bad_dte in (True, False, 0, -1, 3.5, "3"):
        with pytest.raises(ValueError):
            RiskLimitsConfig(multiday_spread_min_trading_dte=cast(Any, bad_dte))
        with pytest.raises(ValueError):
            RiskLimitsConfig.from_dict({"multiday_spread_min_trading_dte": bad_dte})


def test_wave7b_m2_enable_call_setup_b_toggle() -> None:
    """M2: enable_call_setup_b=False suppresses CALL_SETUP_B and pops session latch."""
    liq = SessionLiquidityLevels(
        as_of_et=_ts("2026-12-16 10:05:00"),
        session_date="2026-12-16",
        pdh=692.0,
        pdl=686.0,
        pdc=688.0,
        onh=None,
        onl=None,
        orh_15=690.0,
        orl_15=685.5,
        or_mid=687.5,
        ibh_60=None,
        ibl_60=None,
        unfilled_gap_zones=(),
    )
    # Bar 1 sweeps below PDL (686.0); Bar 2 reclaims PDL & VWAP while also forming VWAP pullback
    b1 = ClosedBarContext(
        symbol="SPY",
        bar_timestamp_et=_ts("2026-12-16 10:05:00"),
        is_closed_bar=True,
        open_5m=686.5,
        high_5m=686.6,
        low_5m=685.6,
        close_5m=685.9,
        volume_5m=150_000.0,
        prev_open_5m=687.0,
        prev_high_5m=687.1,
        prev_low_5m=686.4,
        prev_close_5m=686.5,
        rvol_5m=1.4,
        intraday_vwap=686.4,
        vwap_plus1=687.5,
        vwap_minus1=685.3,
        vwap_plus2=688.6,
        vwap_minus2=684.2,
        liquidity=liq,
        paired_spot=625.0,
        paired_vwap=626.0,
        vix_close=21.5,
        vix_vwap=22.1,
        tick_close=480.0,
        tick_3bar_avg=480.0,
    )
    b2 = ClosedBarContext(
        symbol="SPY",
        bar_timestamp_et=_ts("2026-12-16 10:10:00"),
        is_closed_bar=True,
        open_5m=686.1,
        high_5m=687.2,
        low_5m=686.0,
        close_5m=687.1,
        volume_5m=160_000.0,
        prev_open_5m=686.5,
        prev_high_5m=686.6,
        prev_low_5m=685.6,
        prev_close_5m=685.9,
        rvol_5m=1.35,
        intraday_vwap=686.4,
        vwap_plus1=687.5,
        vwap_minus1=685.3,
        vwap_plus2=688.6,
        vwap_minus2=684.2,
        liquidity=liq,
        paired_spot=627.5,
        paired_vwap=626.0,
        vix_close=21.5,
        vix_vwap=22.1,
        tick_close=480.0,
        tick_3bar_avg=480.0,
    )

    sm_off = SetupStateMachine(config=Layer2Config(enable_call_setup_b=False))
    sm_off._vwap_pullback_fired_session["SPY"] = "2026-12-16"
    assert sm_off.evaluate_bar(b1) == ()
    assert "SPY" not in sm_off._vwap_pullback_fired_session
    sigs_off = sm_off.evaluate_bar(b2)
    types_off = {s.setup_type for s in sigs_off}
    assert "CALL_SETUP_A" in types_off
    assert "CALL_SETUP_B" not in types_off
    assert "SPY" not in sm_off._vwap_pullback_fired_session

    sm_on = SetupStateMachine(config=Layer2Config(enable_call_setup_b=True))
    sm_on.evaluate_bar(b1)
    sigs_on = sm_on.evaluate_bar(b2)
    types_on = {s.setup_type for s in sigs_on}
    assert "CALL_SETUP_A" in types_on
    assert "CALL_SETUP_B" in types_on

    # W7B-LOW-1: Path 2 (ORH_15 breakout) is also gated by enable_call_setup_b
    b3 = ClosedBarContext(
        symbol="SPY",
        bar_timestamp_et=_ts("2026-12-16 10:15:00"),
        is_closed_bar=True,
        open_5m=689.9,
        high_5m=690.7,
        low_5m=689.7,
        close_5m=690.6,
        volume_5m=160_000.0,
        prev_open_5m=686.1,
        prev_high_5m=687.2,
        prev_low_5m=686.0,
        prev_close_5m=689.8,
        rvol_5m=1.40,
        intraday_vwap=686.4,
        vwap_plus1=691.5,
        vwap_minus1=685.3,
        vwap_plus2=693.0,
        vwap_minus2=684.2,
        liquidity=liq,
        paired_spot=627.5,
        paired_vwap=626.0,
        vix_close=21.5,
        vix_vwap=22.1,
        tick_close=480.0,
        tick_3bar_avg=480.0,
    )
    assert sm_off.evaluate_bar(b3) == ()
    sigs_b3_on = sm_on.evaluate_bar(b3)
    assert any(
        s.setup_type == "CALL_SETUP_B" and s.reference_level_name == "ORH_15"
        for s in sigs_b3_on
    )


def test_wave7b_m3_credit_high_iv_only_selector() -> None:
    """M3: CREDIT_HIGH_IV_ONLY admits credit on VIX/IVR else rejects with CREDIT_IV_BELOW_MIN."""
    ts_now = _ts("2026-06-16 10:00:00")
    exp_3_5 = date(2026, 6, 19)  # 3 trading DTE
    chain = OptionChainSnapshot(
        as_of_et=ts_now,
        underlying="SPY",
        spot_price=600.0,
        contracts=(
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3_5,
                right="P", strike=595.0, bid=1.96, ask=2.04, iv=0.22, delta=-0.27, oi=5000,
            ),
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3_5,
                right="P", strike=590.0, bid=0.98, ask=1.02, iv=0.23, delta=-0.16, oi=5000,
            ),
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3_5,
                right="C", strike=595.0, bid=9.98, ask=10.02, iv=0.18, delta=0.62, oi=5000,
            ),
            _make_contract(
                as_of_et=ts_now, underlying="SPY", spot=600.0, expiration=exp_3_5,
                right="C", strike=605.0, bid=4.98, ask=5.02, iv=0.18, delta=0.30, oi=5000,
            ),
        ),
    )
    cfg = InstitutionalOptionsConfig(
        layer3=Layer3Config(
            call_structure_mode="CREDIT_HIGH_IV_ONLY",
            bull_credit_min_vix=14.5,
            bull_credit_min_iv_rank=20.0,
            credit_dte_tier_override="3_5_DTE",
            min_credit_dollars=0.35,
            min_credit_to_width_ratio=0.10,
        )
    )

    for vix_val, ivr_val in ((14.5, 10.0), (12.0, 20.0), (14.5, None), (None, 20.0)):
        plan, reason = select_option_contract_with_reason(
            symbol="SPY",
            direction="CALL",
            chain=chain,
            config=cfg,
            vix_value=vix_val,
            entry_iv_rank=ivr_val,
        )
        assert plan is not None and reason == ""
        assert plan.position_spec.structure == "credit_spread"
        assert plan.dte_tier == "3_5_DTE"

    for vix_val, ivr_val in ((14.49, 19.99), (None, None), (14.49, None), (None, 19.99)):
        plan, reason = select_option_contract_with_reason(
            symbol="SPY",
            direction="CALL",
            chain=chain,
            config=cfg,
            vix_value=vix_val,
            entry_iv_rank=ivr_val,
        )
        assert plan is None
        assert reason == "CREDIT_IV_BELOW_MIN"


def test_wave7b_m4_credit_spread_chart_stop_modes_and_geometry() -> None:
    """M4: Credit spread INTRADAY_5M, SHORT_STRIKE_TOUCH (P/C + buffer), NONE & geometry."""
    pos_p = _make_wave7b_pos(
        entry_structure="credit_spread",
        direction="CALL",
        right="P",
        long_strike=590.0,
        short_strike=595.0,
        chart_invalidation_level=599.0,
        t1_done=False,
    )
    ts_bar = _ts("2026-06-16 10:05:00")

    # 1. INTRADAY_5M mode breaches chart_invalidation_level on closed 5m bar only
    cfg_5m = RiskLimitsConfig(credit_spread_chart_stop_mode="INTRADAY_5M")
    d_5m_hit = evaluate_three_layer_stops(
        pos_p, as_of_et=ts_bar, current_mark_mid=1.00, current_bid=1.02,
        spot_5m_close=598.9, is_5m_bar_close=True, config=cfg_5m,
    )
    assert d_5m_hit.triggered is True and d_5m_hit.layer == "CHART_STOP"
    assert d_5m_hit.is_full_stop is True
    d_5m_open = evaluate_three_layer_stops(
        pos_p, as_of_et=ts_bar, current_mark_mid=1.00, current_bid=1.02,
        spot_5m_close=598.9, is_5m_bar_close=False, config=cfg_5m,
    )
    assert d_5m_open.triggered is False

    # 2. SHORT_STRIKE_TOUCH mode (right="P", buffer=0.0 and 0.01)
    cfg_sst0 = RiskLimitsConfig(
        credit_spread_chart_stop_mode="SHORT_STRIKE_TOUCH",
        credit_short_strike_stop_buffer_pct=0.0,
    )
    assert not evaluate_three_layer_stops(
        pos_p, as_of_et=ts_bar, current_mark_mid=1.00, current_bid=1.02,
        spot_5m_close=596.0, is_5m_bar_close=True, config=cfg_sst0,
    ).triggered
    assert not evaluate_three_layer_stops(
        pos_p, as_of_et=ts_bar, current_mark_mid=1.00, current_bid=1.02,
        spot_5m_close=595.01, is_5m_bar_close=True, config=cfg_sst0,
    ).triggered
    d_sst0 = evaluate_three_layer_stops(
        pos_p, as_of_et=ts_bar, current_mark_mid=1.00, current_bid=1.02,
        spot_5m_close=595.0, is_5m_bar_close=True, config=cfg_sst0,
    )
    assert d_sst0.triggered is True and d_sst0.layer == "CHART_STOP"
    assert d_sst0.is_full_stop is True
    assert not evaluate_three_layer_stops(
        pos_p, as_of_et=ts_bar, current_mark_mid=1.00, current_bid=1.02,
        spot_5m_close=594.0, is_5m_bar_close=False, config=cfg_sst0,
    ).triggered

    cfg_sst1 = RiskLimitsConfig(
        credit_spread_chart_stop_mode="SHORT_STRIKE_TOUCH",
        credit_short_strike_stop_buffer_pct=0.01,
    )
    assert not evaluate_three_layer_stops(
        pos_p, as_of_et=ts_bar, current_mark_mid=1.00, current_bid=1.02,
        spot_5m_close=601.0, is_5m_bar_close=True, config=cfg_sst1,
    ).triggered
    d_sst1 = evaluate_three_layer_stops(
        pos_p, as_of_et=ts_bar, current_mark_mid=1.00, current_bid=1.02,
        spot_5m_close=600.95, is_5m_bar_close=True, config=cfg_sst1,
    )
    assert d_sst1.triggered is True and d_sst1.layer == "CHART_STOP"

    # right="C" bear call credit spread + is_full_stop=not position.t1_done
    pos_c = _make_wave7b_pos(
        entry_structure="credit_spread",
        direction="PUT",
        right="C",
        long_strike=610.0,
        short_strike=605.0,
        chart_invalidation_level=601.0,
        t1_done=True,
    )
    assert not evaluate_three_layer_stops(
        pos_c, as_of_et=ts_bar, current_mark_mid=1.00, current_bid=1.02,
        spot_5m_close=598.90, is_5m_bar_close=True, config=cfg_sst1,
    ).triggered
    d_sst_c = evaluate_three_layer_stops(
        pos_c, as_of_et=ts_bar, current_mark_mid=1.00, current_bid=1.02,
        spot_5m_close=598.95, is_5m_bar_close=True, config=cfg_sst1,
    )
    assert d_sst_c.triggered is True and d_sst_c.layer == "CHART_STOP"
    assert d_sst_c.is_full_stop is False

    # 3. NONE mode skips CHART_STOP even far below short_strike
    cfg_none = RiskLimitsConfig(credit_spread_chart_stop_mode="NONE")
    assert not evaluate_three_layer_stops(
        pos_p, as_of_et=ts_bar, current_mark_mid=1.00, current_bid=1.02,
        spot_5m_close=580.0, is_5m_bar_close=True, config=cfg_none,
    ).triggered

    # 4. End-to-end runner geometry check: rejected under INTRADAY_5M, accepted under SST/NONE
    r_day = date(2026, 6, 16)
    exp_d = date(2026, 6, 19)
    spy_5m = _make_rth_bars([r_day], base_price=600.0, step_per_bar=0.05, volume=150_000.0)
    qqq_5m = _make_rth_bars([r_day], base_price=500.0, step_per_bar=0.05, volume=150_000.0)
    vix_5m = _make_rth_bars([r_day], base_price=16.5, step_per_bar=-0.01, volume=0.0)
    idx_5m = pd.DatetimeIndex(spy_5m.index)
    bar_sig = to_et_timestamp(datetime.combine(r_day, time(9, 45, 0)))
    spy_5m.loc[idx_5m[0], ["open", "high", "low", "close"]] = [600.0, 600.8, 598.6, 600.0]
    spy_5m.loc[idx_5m[1], ["open", "high", "low", "close"]] = [600.0, 600.7, 599.0, 600.0]
    spy_5m.loc[idx_5m[2], ["open", "high", "low", "close"]] = [600.0, 600.6, 599.0, 600.1]
    spy_5m.loc[bar_sig, ["open", "high", "low", "close", "volume"]] = [
        600.2, 601.5, 600.2, 601.3, 250_000.0,
    ]

    class _CreditGeomPort:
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
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp_d,
                        right="P", strike=595.0, bid=1.59, ask=1.63, iv=0.22, delta=-0.27, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp_d,
                        right="P", strike=590.0, bid=0.78, ask=0.82, iv=0.23, delta=-0.11, oi=5000,
                    ),
                ),
            )

    def _run_geom(cs_mode: Any) -> Any:
        cfg_g = InstitutionalOptionsConfig(
            account_equity=50_000.0,
            daily_trend_bias="BULLISH",
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer1=Layer1Config(exempt_bull_trend_calls_from_positive_gex=True),
            layer2=Layer2Config(
                enable_put_setup_a=False,
                enable_put_setup_b=False,
                call_breadth_mode="CROSS_INDEX_IMPULSE",
                call_impulse_min_ret_pct=0.0001,
                defer_vwap_pullback_latch_until_accepted=True,
            ),
            layer3=Layer3Config(
                call_structure_mode="BULL_PUT_CREDIT_SPREAD",
                call_dte_tier_override="3_5_DTE",
                max_implied_chart_stop_pct=0.02,
                apply_chart_stop_geometry_to_spreads=True,
                min_credit_dollars=0.35,
                min_credit_to_width_ratio=0.10,
            ),
            risk=RiskLimitsConfig(
                call_alloc_pct=0.015,
                call_alloc_max_pct=0.020,
                credit_spread_chart_stop_mode=cs_mode,
            ),
        )
        return InstitutionalShortDteRunner(cfg_g, chain_port=_CreditGeomPort()).run(
            {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m
        )

    res_5m = _run_geom("INTRADAY_5M")
    assert any(
        r.reject_reason == "CHART_STOP_GEOMETRY_TOO_WIDE"
        and to_et_timestamp(r.entry_time) == _ts("2026-06-16 09:50:00")
        for r in res_5m.portfolio.rejected_trades
    )
    for bypass_mode in ("SHORT_STRIKE_TOUCH", "NONE"):
        res_bp = _run_geom(bypass_mode)
        assert res_bp.portfolio.summary.trades >= 1
        assert "CHART_STOP_GEOMETRY_TOO_WIDE" not in {
            r.reject_reason for r in res_bp.portfolio.rejected_trades
        }


def test_wave7b_m5_disable_max_hold_on_credit_spreads() -> None:
    """M5: disable_max_hold_on_credit_spreads skips MAX_HOLD only on credit, keeps 0DTE EOD."""
    pos_credit = _make_wave7b_pos(
        entry_structure="credit_spread",
        direction="CALL",
        right="P",
        long_strike=590.0,
        short_strike=595.0,
        expiration=date(2026, 6, 19),
        entry_ts="2026-06-16 09:50:00",
        max_hold_minutes=60,
    )
    ts_past = _ts("2026-06-16 11:30:00")  # 100m RTH elapsed >= 60m

    assert not evaluate_three_layer_stops(
        pos_credit, as_of_et=ts_past, current_mark_mid=1.00, current_bid=1.02,
        config=RiskLimitsConfig(disable_max_hold_on_credit_spreads=True),
    ).triggered

    d_mh_off = evaluate_three_layer_stops(
        pos_credit, as_of_et=ts_past, current_mark_mid=1.00, current_bid=1.02,
        config=RiskLimitsConfig(disable_max_hold_on_credit_spreads=False),
    )
    assert d_mh_off.triggered is True and d_mh_off.layer == "MAX_HOLD_FLATTEN"

    pos_debit = _make_wave7b_pos(
        entry_structure="debit_spread",
        direction="CALL",
        right="C",
        long_strike=595.0,
        short_strike=605.0,
        expiration=date(2026, 6, 19),
        entry_ts="2026-06-16 09:50:00",
        entry_fill_price=5.00,
        max_hold_minutes=60,
    )
    d_mh_debit = evaluate_three_layer_stops(
        pos_debit, as_of_et=ts_past, current_mark_mid=5.00, current_bid=4.95,
        config=RiskLimitsConfig(disable_max_hold_on_credit_spreads=True),
    )
    assert d_mh_debit.triggered is True and d_mh_debit.layer == "MAX_HOLD_FLATTEN"

    pos_0dte = _make_wave7b_pos(
        entry_structure="credit_spread",
        direction="CALL",
        right="P",
        long_strike=590.0,
        short_strike=595.0,
        expiration=date(2026, 6, 16),
        entry_ts="2026-06-16 09:50:00",
        dte_trading_at_entry=0,
        max_hold_minutes=60,
    )
    d_eod = evaluate_three_layer_stops(
        pos_0dte,
        as_of_et=_ts("2026-06-16 15:30:00"),
        current_mark_mid=1.00,
        current_bid=1.02,
        execution_vehicle="ETF",
        config=RiskLimitsConfig(disable_max_hold_on_credit_spreads=True),
    )
    assert d_eod.triggered is True and d_eod.layer == "EOD_0DTE_FLATTEN"


def test_wave7b_m6_disable_spot_t1_on_multiday_spreads() -> None:
    """M6: disable_spot_t1_on_multiday_spreads blocks T1/T2 spot hits only on multiday debit."""
    cfg_on = RiskLimitsConfig(
        multiday_spread_min_trading_dte=3,
        disable_spot_t1_on_multiday_spreads=True,
        call_t1_gain_pct=0.35,
        call_t2_gain_pct=0.70,
        t1_scale_pct=0.50,
        t2_scale_pct=0.25,
    )
    cfg_off = replace(cfg_on, disable_spot_t1_on_multiday_spreads=False)

    # Multi-day debit spread (3 trad DTE >= 3): spot T1/T2 blocked until gain% hit
    pos_md = _make_wave7b_pos(
        entry_structure="debit_spread",
        direction="CALL",
        right="C",
        long_strike=595.0,
        short_strike=605.0,
        expiration=date(2026, 6, 19),
        dte_trading_at_entry=3,
        entry_fill_price=4.00,
        initial_contracts=4,
        remaining_contracts=4,
        t1_price=602.0,
        t2_price=606.0,
    )
    assert evaluate_profit_scaling(
        pos_md, current_mark_mid=4.40, spot_price=603.0, config=cfg_on
    ) is None
    act_t1_spot_off = evaluate_profit_scaling(
        pos_md, current_mark_mid=4.40, spot_price=603.0, config=cfg_off
    )
    assert act_t1_spot_off is not None and act_t1_spot_off.tranche == "T1"
    act_t1_gain = evaluate_profit_scaling(
        pos_md, current_mark_mid=5.40, spot_price=600.0, config=cfg_on
    )
    assert act_t1_gain is not None and act_t1_gain.tranche == "T1"

    pos_md_t2 = replace(pos_md, t1_done=True, remaining_contracts=2)
    assert evaluate_profit_scaling(
        pos_md_t2, current_mark_mid=5.60, spot_price=607.0, config=cfg_on
    ) is None
    act_t2_gain = evaluate_profit_scaling(
        pos_md_t2, current_mark_mid=6.80, spot_price=600.0, config=cfg_on
    )
    assert act_t2_gain is not None and act_t2_gain.tranche == "T2"

    # Short-DTE debit spread (2 trad DTE < 3): spot T1/T2 preserved
    pos_sd = replace(pos_md, expiration=date(2026, 6, 18), dte_trading_at_entry=2)
    act_sd_t1 = evaluate_profit_scaling(
        pos_sd, current_mark_mid=4.10, spot_price=603.0, config=cfg_on
    )
    assert act_sd_t1 is not None and act_sd_t1.tranche == "T1"
    act_sd_t2 = evaluate_profit_scaling(
        replace(pos_sd, t1_done=True, remaining_contracts=2),
        current_mark_mid=4.20, spot_price=607.0, config=cfg_on,
    )
    assert act_sd_t2 is not None and act_sd_t2.tranche == "T2"

    # Multi-day long_option and runner-locked long_option: spot T1/T2 preserved
    for locked, ss in ((False, None), (True, 610.0)):
        pos_lo = replace(
            pos_md,
            entry_structure="long_option",
            short_strike=ss,
            runner_lock_active=locked,
        )
        act_lo_t1 = evaluate_profit_scaling(
            pos_lo, current_mark_mid=4.10, spot_price=603.0, config=cfg_on
        )
        assert act_lo_t1 is not None and act_lo_t1.tranche == "T1"
        act_lo_t2 = evaluate_profit_scaling(
            replace(pos_lo, t1_done=True, remaining_contracts=2),
            current_mark_mid=4.20, spot_price=607.0, config=cfg_on,
        )
        assert act_lo_t2 is not None and act_lo_t2.tranche == "T2"


def test_wave7b_m7_disable_5m_chart_stop_on_multiday_debit_spreads() -> None:
    """M7: disable_5m_chart_stop_on_multiday_debit_spreads skips stop & geom only on multiday."""
    cfg_on = RiskLimitsConfig(
        multiday_spread_min_trading_dte=3,
        disable_5m_chart_stop_on_multiday_debit_spreads=True,
    )
    cfg_off = replace(cfg_on, disable_5m_chart_stop_on_multiday_debit_spreads=False)
    ts_bar = _ts("2026-06-16 10:05:00")

    pos_md = _make_wave7b_pos(
        entry_structure="debit_spread",
        direction="CALL",
        right="C",
        long_strike=595.0,
        short_strike=605.0,
        expiration=date(2026, 6, 19),
        dte_trading_at_entry=3,
        entry_fill_price=4.00,
        chart_invalidation_level=599.0,
    )
    assert not evaluate_three_layer_stops(
        pos_md, as_of_et=ts_bar, current_mark_mid=4.00, current_bid=3.95,
        spot_5m_close=598.0, is_5m_bar_close=True, config=cfg_on,
    ).triggered
    d_off = evaluate_three_layer_stops(
        pos_md, as_of_et=ts_bar, current_mark_mid=4.00, current_bid=3.95,
        spot_5m_close=598.0, is_5m_bar_close=True, config=cfg_off,
    )
    assert d_off.triggered is True and d_off.layer == "CHART_STOP"

    # Short-DTE debit spread, multi-day long_option, and runner-locked long_option keep CHART_STOP
    for pos_keep in (
        replace(pos_md, expiration=date(2026, 6, 18), dte_trading_at_entry=2),
        replace(pos_md, entry_structure="long_option", short_strike=None),
        replace(
            pos_md, entry_structure="long_option", short_strike=610.0, runner_lock_active=True
        ),
    ):
        d_keep = evaluate_three_layer_stops(
            pos_keep, as_of_et=ts_bar, current_mark_mid=4.00, current_bid=3.95,
            spot_5m_close=598.0, is_5m_bar_close=True, config=cfg_on,
        )
        assert d_keep.triggered is True and d_keep.layer == "CHART_STOP"

    # End-to-end runner pre-entry CHART_STOP_GEOMETRY_TOO_WIDE bypass on 5_10_DTE debit spread
    r_day = date(2026, 6, 16)
    exp_5_10 = date(2026, 6, 24)  # 6 trading DTE >= 3
    spy_5m = _make_rth_bars([r_day], base_price=600.0, step_per_bar=0.05, volume=150_000.0)
    qqq_5m = _make_rth_bars([r_day], base_price=500.0, step_per_bar=0.05, volume=150_000.0)
    vix_5m = _make_rth_bars([r_day], base_price=14.0, step_per_bar=-0.01, volume=0.0)
    idx_5m = pd.DatetimeIndex(spy_5m.index)
    bar_sig = to_et_timestamp(datetime.combine(r_day, time(9, 45, 0)))
    spy_5m.loc[idx_5m[0], ["open", "high", "low", "close"]] = [600.0, 600.8, 598.6, 600.0]
    spy_5m.loc[idx_5m[1], ["open", "high", "low", "close"]] = [600.0, 600.7, 599.0, 600.0]
    spy_5m.loc[idx_5m[2], ["open", "high", "low", "close"]] = [600.0, 600.6, 599.0, 600.1]
    spy_5m.loc[bar_sig, ["open", "high", "low", "close", "volume"]] = [
        600.2, 601.5, 600.2, 601.3, 250_000.0,
    ]

    class _DebitGeomPort:
        def __init__(self, exp: date) -> None:
            self._exp = exp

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
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=self._exp,
                        right="C", strike=595.0, bid=9.98, ask=10.02, iv=0.14, delta=0.62, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=self._exp,
                        right="C", strike=605.0, bid=4.98, ask=5.02, iv=0.14, delta=0.30, oi=5000,
                    ),
                ),
            )

    def _run_debit_geom(
        disable_5m: bool,
        *,
        struct_mode: str = "ALWAYS_DEBIT_SPREAD",
        dte_tier: str = "5_10_DTE",
        exp: date = exp_5_10,
        account_equity: float = 75_000.0,
    ) -> Any:
        cfg_dg = InstitutionalOptionsConfig(
            account_equity=account_equity,
            daily_trend_bias="BULLISH",
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer1=Layer1Config(exempt_bull_trend_calls_from_positive_gex=True),
            layer2=Layer2Config(
                enable_put_setup_a=False,
                enable_put_setup_b=False,
                call_breadth_mode="CROSS_INDEX_IMPULSE",
                call_impulse_min_ret_pct=0.0001,
                defer_vwap_pullback_latch_until_accepted=True,
            ),
            layer3=Layer3Config(
                call_structure_mode=cast(Any, struct_mode),
                call_dte_tier_override=cast(Any, dte_tier),
                debit_spread_fallback_to_long_option=False,
                max_implied_chart_stop_pct=0.02,
                apply_chart_stop_geometry_to_spreads=True,
            ),
            risk=RiskLimitsConfig(
                call_alloc_pct=0.015,
                call_alloc_max_pct=0.020,
                multiday_spread_min_trading_dte=3,
                disable_5m_chart_stop_on_multiday_debit_spreads=disable_5m,
            ),
        )
        return InstitutionalShortDteRunner(cfg_dg, chain_port=_DebitGeomPort(exp)).run(
            {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m
        )

    res_dg_off = _run_debit_geom(False)
    assert any(
        r.reject_reason == "CHART_STOP_GEOMETRY_TOO_WIDE"
        for r in res_dg_off.portfolio.rejected_trades
    )
    res_dg_on = _run_debit_geom(True)
    assert res_dg_on.portfolio.summary.trades >= 1
    assert "CHART_STOP_GEOMETRY_TOO_WIDE" not in {
        r.reject_reason for r in res_dg_on.portfolio.rejected_trades
    }

    # W7B-MED-3: 1_2_DTE debit spread (M7e) and 5_10_DTE long_option (M7f) keep geometry guard
    res_dg_1_2 = _run_debit_geom(
        True,
        struct_mode="ALWAYS_DEBIT_SPREAD",
        dte_tier="1_2_DTE",
        exp=date(2026, 6, 18),
    )
    assert any(
        r.reject_reason == "CHART_STOP_GEOMETRY_TOO_WIDE"
        and to_et_timestamp(r.entry_time) == _ts("2026-06-16 09:50:00")
        for r in res_dg_1_2.portfolio.rejected_trades
    )
    assert all(
        to_et_timestamp(t.entry_time) != _ts("2026-06-16 09:50:00")
        for t in res_dg_1_2.portfolio.trades
    )

    res_dg_long = _run_debit_geom(
        True,
        struct_mode="DEFAULT",
        dte_tier="5_10_DTE",
        exp=exp_5_10,
    )
    assert any(
        r.reject_reason == "CHART_STOP_GEOMETRY_TOO_WIDE"
        and to_et_timestamp(r.entry_time) == _ts("2026-06-16 09:50:00")
        for r in res_dg_long.portfolio.rejected_trades
    )
    assert all(
        to_et_timestamp(t.entry_time) != _ts("2026-06-16 09:50:00")
        for t in res_dg_long.portfolio.trades
    )
    assert all(
        t.option_structure == "long_option" for t in res_dg_long.portfolio.trades
    )


def test_wave7b_m8_disable_ratchet_on_multiday_spreads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M8: disable_ratchet_on_multiday_spreads blocks arming & firing only on multiday debit."""
    cfg_on = RiskLimitsConfig(
        multiday_spread_min_trading_dte=3,
        disable_ratchet_on_multiday_spreads=True,
        call_single_contract_ratchet_arm_pct=0.25,
        call_single_contract_ratchet_floor_pct=0.12,
    )
    cfg_off = replace(cfg_on, disable_ratchet_on_multiday_spreads=False)
    ts_bar = _ts("2026-06-16 10:15:00")

    pos_md = _make_wave7b_pos(
        entry_structure="debit_spread",
        direction="CALL",
        right="C",
        long_strike=595.0,
        short_strike=605.0,
        expiration=date(2026, 6, 19),
        dte_trading_at_entry=3,
        entry_fill_price=4.00,
        initial_contracts=1,
        remaining_contracts=1,
        profit_ratchet_active=True,
    )
    assert not evaluate_three_layer_stops(
        pos_md, as_of_et=ts_bar, current_mark_mid=4.20, current_bid=4.18, config=cfg_on
    ).triggered
    d_fire_off = evaluate_three_layer_stops(
        pos_md, as_of_et=ts_bar, current_mark_mid=4.20, current_bid=4.18, config=cfg_off
    )
    assert d_fire_off.triggered is True and d_fire_off.layer == "PROFIT_RATCHET_STOP"

    for pos_keep in (
        replace(pos_md, expiration=date(2026, 6, 18), dte_trading_at_entry=2),
        replace(pos_md, entry_structure="long_option", short_strike=None),
    ):
        d_keep = evaluate_three_layer_stops(
            pos_keep, as_of_et=ts_bar, current_mark_mid=4.20, current_bid=4.18, config=cfg_on
        )
        assert d_keep.triggered is True and d_keep.layer == "PROFIT_RATCHET_STOP"

    # End-to-end runner arming & firing check
    r_day = date(2026, 6, 16)
    spy_5m = _make_rth_bars([r_day], base_price=600.0, step_per_bar=0.05, volume=150_000.0)
    qqq_5m = _make_rth_bars([r_day], base_price=500.0, step_per_bar=0.05, volume=150_000.0)
    vix_5m = _make_rth_bars([r_day], base_price=14.0, step_per_bar=-0.01, volume=0.0)

    class _RatchetPort:
        def __init__(self, exp: date, *, long_peak_mid: float = 11.50) -> None:
            self._exp = exp
            self._long_peak_mid = long_peak_mid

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
            # Entry at 09:50: debit_mid=5.00 (long=10.00); after 10:00 +30% arms, 10:10 +5%/+2.5%
            lb, la, sb, sa = 9.98, 10.02, 4.98, 5.02
            if time(10, 0, 0) <= ts.time() < time(10, 10, 0):
                lb, la, sb, sa = self._long_peak_mid - 0.02, self._long_peak_mid + 0.02, 4.98, 5.02
            elif ts.time() >= time(10, 10, 0):
                lb, la, sb, sa = 10.23, 10.27, 4.98, 5.02
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=self._exp,
                        right="C", strike=595.0, bid=lb, ask=la, iv=0.14, delta=0.62, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=self._exp,
                        right="C", strike=605.0, bid=sb, ask=sa, iv=0.14, delta=0.30, oi=5000,
                    ),
                ),
            )

    orig_eval_stops = evaluate_three_layer_stops

    def _run_ratchet(
        dte_tier: Any,
        exp: date,
        disable_ratchet: bool,
        *,
        struct_mode: str = "ALWAYS_DEBIT_SPREAD",
        account_equity: float = 40_000.0,
        long_peak_mid: float = 11.50,
    ) -> tuple[Any, list[bool]]:
        armed_states: list[bool] = []

        def _spy_eval(position: OpenOptionPosition, *args: Any, **kwargs: Any) -> Any:
            armed_states.append(bool(position.profit_ratchet_active))
            return orig_eval_stops(position, *args, **kwargs)

        monkeypatch.setattr(
            "rth_backtest.strategies.institutional_short_dte.runner.evaluate_three_layer_stops",
            _spy_eval,
        )
        cfg_r = InstitutionalOptionsConfig(
            account_equity=account_equity,  # $40k * 0.015 = $600 -> 1 lot at $500 debit
            daily_trend_bias="BULLISH",
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer1=Layer1Config(exempt_bull_trend_calls_from_positive_gex=True),
            layer2=Layer2Config(
                enable_put_setup_a=False,
                enable_put_setup_b=False,
                call_breadth_mode="CROSS_INDEX_IMPULSE",
                call_impulse_min_ret_pct=0.0001,
                defer_vwap_pullback_latch_until_accepted=True,
            ),
            layer3=Layer3Config(
                call_structure_mode=cast(Any, struct_mode),
                call_dte_tier_override=dte_tier,
                debit_spread_fallback_to_long_option=False,
            ),
            risk=RiskLimitsConfig(
                call_alloc_pct=0.015,
                call_alloc_max_pct=0.020,
                call_t1_gain_pct=0.90,
                call_time_stop_minutes=9999.0,
                single_contract_t1_trail_be=True,
                call_single_contract_ratchet_arm_pct=0.25,
                call_single_contract_ratchet_floor_pct=0.12,
                multiday_spread_min_trading_dte=3,
                disable_ratchet_on_multiday_spreads=disable_ratchet,
                disable_spot_t1_on_multiday_spreads=True,
                disable_5m_chart_stop_on_multiday_debit_spreads=True,
                historical_intrabar_bs_reprice=False,
            ),
        )
        res = InstitutionalShortDteRunner(
            cfg_r, chain_port=_RatchetPort(exp, long_peak_mid=long_peak_mid)
        ).run({"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m)
        return res, armed_states

    exp_5_10 = date(2026, 6, 24)
    exp_1_2 = date(2026, 6, 18)
    # W7B-MED-2: verify runner arming guard directly (kills M8b)
    res_md_blocked, armed_md_blocked = _run_ratchet("5_10_DTE", exp_5_10, True)
    assert len(res_md_blocked.portfolio.trades) == 1
    assert armed_md_blocked and all(not a for a in armed_md_blocked)
    assert res_md_blocked.portfolio.trades[0].exit_reason != "PROFIT_RATCHET_STOP"

    res_md_armed, armed_md_on = _run_ratchet("5_10_DTE", exp_5_10, False)
    assert len(res_md_armed.portfolio.trades) == 1
    assert any(armed_md_on)
    assert res_md_armed.portfolio.trades[0].exit_reason == "PROFIT_RATCHET_STOP"

    res_sd_armed, armed_sd_on = _run_ratchet("1_2_DTE", exp_1_2, True)
    assert len(res_sd_armed.portfolio.trades) == 1
    assert any(armed_sd_on)
    assert res_sd_armed.portfolio.trades[0].exit_reason == "PROFIT_RATCHET_STOP"

    res_lo_armed, armed_lo_on = _run_ratchet(
        "5_10_DTE",
        exp_5_10,
        True,
        struct_mode="DEFAULT",
        account_equity=80_000.0,
        long_peak_mid=13.00,
    )
    assert len(res_lo_armed.portfolio.trades) == 1
    assert res_lo_armed.portfolio.trades[0].option_structure == "long_option"
    assert any(armed_lo_on)
    assert res_lo_armed.portfolio.trades[0].exit_reason == "PROFIT_RATCHET_STOP"


def test_wave7b_m9_causal_sma_daily_trend_stop_and_future_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M9: CAUSAL_SMA DAILY_TREND_STOP obeys shift(1), is_full_stop=False, and future invariance."""
    warmup_days = [
        date(2026, 6, 8),
        date(2026, 6, 9),
        date(2026, 6, 10),
        date(2026, 6, 11),
        date(2026, 6, 12),
        date(2026, 6, 15),
    ]
    d0 = date(2026, 6, 16)
    d1 = date(2026, 6, 17)
    d2 = date(2026, 6, 18)
    exp_5_10 = date(2026, 6, 24)

    # Build rising warmup sessions (588..598) with flat intraday bars so no warmup entries fire
    frames_spy: list[pd.DataFrame] = []
    for wd, px in zip(warmup_days, (588.0, 590.0, 592.0, 594.0, 596.0, 598.0), strict=True):
        frames_spy.append(_make_rth_bars([wd], base_price=px, step_per_bar=0.0, volume=100_000.0))
    frames_spy.append(_make_rth_bars([d0], base_price=600.0, step_per_bar=0.05, volume=150_000.0))
    frames_spy.append(
        _make_rth_bars([d1, d2], base_price=450.0, step_per_bar=0.0, volume=150_000.0)
    )
    spy_all = pd.concat(frames_spy)

    # Crash d0 afternoon -25% to 450.0 after entry at 09:50 ET
    spy_idx = pd.DatetimeIndex(spy_all.index)
    d0_pm_mask = (spy_idx.date == d0) & (spy_idx.time >= time(12, 0, 0))
    spy_all.loc[d0_pm_mask, ["open", "high", "low", "close"]] = 450.0

    # Verify causal shift(1) daily regime: d0 BULLISH despite d0 -25% crash, d1 BEARISH
    regimes = compute_causal_daily_trend_regime(
        spy_all, fast_sessions=5, slow_sessions=6, fallback_bias="BEARISH"
    )
    assert regimes[d0.isoformat()] == "BULLISH"
    assert regimes[d1.isoformat()] == "BEARISH"

    qqq_all = _make_rth_bars(
        [*warmup_days, d0, d1, d2], base_price=500.0, step_per_bar=0.05, volume=150_000.0
    )
    vix_all = _make_rth_bars(
        [*warmup_days, d0, d1, d2], base_price=14.0, step_per_bar=-0.01, volume=0.0
    )

    class _StableTrendStopPort:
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
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp_5_10,
                        right="P", strike=595.0, bid=1.49, ask=1.53, iv=0.22, delta=-0.27, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp_5_10,
                        right="P", strike=590.0, bid=0.49, ask=0.51, iv=0.23, delta=-0.16, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp_5_10,
                        right="C", strike=595.0, bid=9.98, ask=10.02, iv=0.14, delta=0.62, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp_5_10,
                        right="C", strike=605.0, bid=4.98, ask=5.02, iv=0.14, delta=0.30, oi=5000,
                    ),
                ),
            )

    recorded_closes: list[tuple[bool, int, int]] = []
    orig_close = SessionRiskTracker.record_trade_close

    def _spy_close(
        self_rt: SessionRiskTracker,
        *,
        direction: Any,
        realized_pnl_usd: float,
        is_full_stop: bool,
    ) -> None:
        orig_close(
            self_rt,
            direction=direction,
            realized_pnl_usd=realized_pnl_usd,
            is_full_stop=is_full_stop,
        )
        recorded_closes.append(
            (is_full_stop, self_rt.consecutive_full_stops, self_rt.call_full_stops_today)
        )

    monkeypatch.setattr(SessionRiskTracker, "record_trade_close", _spy_close)

    # Corrupt d2 with 10x OHLC and 100x volume for Hide-the-Future invariance
    spy_dirty = spy_all.copy()
    d2_mask = pd.DatetimeIndex(spy_dirty.index).date == d2
    spy_dirty.loc[d2_mask, ["open", "high", "low", "close"]] *= 10.0
    spy_dirty.loc[d2_mask, "volume"] *= 100.0

    for struct_mode in ("BULL_PUT_CREDIT_SPREAD", "ALWAYS_DEBIT_SPREAD"):
        recorded_closes.clear()
        cfg_m9 = InstitutionalOptionsConfig(
            account_equity=55_000.0,
            daily_trend_bias="BEARISH",
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer1=Layer1Config(
                daily_trend_mode="CAUSAL_SMA",
                daily_sma_fast_sessions=5,
                daily_sma_slow_sessions=6,
                exempt_bull_trend_calls_from_positive_gex=True,
                require_bull_trend_for_calls=True,
            ),
            layer2=Layer2Config(
                enable_put_setup_a=False,
                enable_put_setup_b=False,
                call_breadth_mode="CROSS_INDEX_IMPULSE",
                call_impulse_min_ret_pct=0.0001,
                defer_vwap_pullback_latch_until_accepted=True,
            ),
            layer3=Layer3Config(
                call_structure_mode=cast(Any, struct_mode),
                call_dte_tier_override="5_10_DTE",
                debit_spread_fallback_to_long_option=False,
                min_credit_dollars=0.35,
                min_credit_to_width_ratio=0.10,
            ),
            risk=RiskLimitsConfig(
                call_alloc_pct=0.015,
                call_alloc_max_pct=0.020,
                credit_spread_chart_stop_mode="NONE",
                credit_spread_profit_target_pct=0.99,
                credit_spread_stop_loss_mult=10.0,
                disable_max_hold_on_credit_spreads=True,
                disable_5m_chart_stop_on_multiday_debit_spreads=True,
                disable_spot_t1_on_multiday_spreads=True,
                disable_ratchet_on_multiday_spreads=True,
                exit_spreads_on_bull_trend_loss=True,
                call_t1_gain_pct=0.99,
                call_time_stop_minutes=9999.0,
                historical_intrabar_bs_reprice=False,
            ),
        )
        res_clean = InstitutionalShortDteRunner(cfg_m9, chain_port=_StableTrendStopPort()).run(
            {"SPY": spy_all, "QQQ": qqq_all}, vix_5m=vix_all
        )
        trades_clean = [t for t in res_clean.portfolio.trades if t.session_date <= d1.isoformat()]
        assert len(trades_clean) == 1
        t0 = trades_clean[0]
        assert to_et_timestamp(t0.entry_time).date() == d0
        assert to_et_timestamp(t0.exit_time).date() == d1
        assert t0.exit_reason == "DAILY_TREND_STOP"
        assert recorded_closes == [(False, 0, 0)]

        res_dirty = InstitutionalShortDteRunner(cfg_m9, chain_port=_StableTrendStopPort()).run(
            {"SPY": spy_dirty, "QQQ": qqq_all}, vix_5m=vix_all
        )
        trades_dirty = [t for t in res_dirty.portfolio.trades if t.session_date <= d1.isoformat()]
        assert trades_dirty == trades_clean

    # W7B-MED-1: direct unit guards on DAILY_TREND_STOP (kills M9f, M9g, M9h, M9i)
    cfg_dts = RiskLimitsConfig(
        exit_spreads_on_bull_trend_loss=True,
        credit_spread_chart_stop_mode="NONE",
        credit_spread_stop_loss_mult=10.0,
        disable_max_hold_on_credit_spreads=True,
        disable_5m_chart_stop_on_multiday_debit_spreads=True,
        multiday_spread_min_trading_dte=3,
        call_hard_premium_stop_pct=-0.95,
        debit_spread_hard_stop_pct=-0.95,
    )
    pos_dts_cs = _make_wave7b_pos(
        entry_structure="credit_spread",
        direction="CALL",
        right="P",
        long_strike=590.0,
        short_strike=595.0,
        expiration=exp_5_10,
        entry_ts="2026-06-16 09:50:00",
        dte_trading_at_entry=6,
        entry_fill_price=1.00,
        max_hold_minutes=None,
    )
    pos_dts_ds = _make_wave7b_pos(
        entry_structure="debit_spread",
        direction="CALL",
        right="C",
        long_strike=595.0,
        short_strike=605.0,
        expiration=exp_5_10,
        entry_ts="2026-06-16 09:50:00",
        dte_trading_at_entry=6,
        entry_fill_price=5.00,
        max_hold_minutes=None,
    )
    for pos_dts, mid, bid in ((pos_dts_cs, 1.00, 0.98), (pos_dts_ds, 5.00, 4.98)):
        for bias in ("NEUTRAL", "BEARISH"):
            # Same-day bar must never trigger (kills M9f, M9g)
            assert not evaluate_three_layer_stops(
                pos_dts,
                as_of_et=_ts("2026-06-16 10:05:00"),
                current_mark_mid=mid,
                current_bid=bid,
                spot_5m_close=596.0,
                is_5m_bar_close=True,
                effective_daily_bias=cast(Any, bias),
                config=cfg_dts,
            ).triggered
            # Next-day closed 5m bar must trigger DAILY_TREND_STOP with is_full_stop=False
            d_next = evaluate_three_layer_stops(
                pos_dts,
                as_of_et=_ts("2026-06-17 09:35:00"),
                current_mark_mid=mid,
                current_bid=bid,
                spot_5m_close=596.0,
                is_5m_bar_close=True,
                effective_daily_bias=cast(Any, bias),
                config=cfg_dts,
            )
            assert (
                d_next.triggered is True
                and d_next.layer == "DAILY_TREND_STOP"
                and d_next.is_full_stop is False
            )
        # Next-day unclosed bar must not trigger (kills M9i)
        assert not evaluate_three_layer_stops(
            pos_dts,
            as_of_et=_ts("2026-06-17 09:36:00"),
            current_mark_mid=mid,
            current_bid=bid,
            spot_5m_close=596.0,
            is_5m_bar_close=False,
            effective_daily_bias="BEARISH",
            config=cfg_dts,
        ).triggered

    # Non-qualifying structures must not trigger DAILY_TREND_STOP (kills M9h)
    for pos_skip in (
        replace(
            pos_dts_ds,
            expiration=date(2026, 6, 18),
            dte_trading_at_entry=2,
            chart_invalidation_level=590.0,
        ),
        replace(
            pos_dts_ds,
            entry_structure="long_option",
            short_strike=None,
            chart_invalidation_level=590.0,
        ),
        replace(
            pos_dts_ds,
            entry_structure="long_option",
            short_strike=600.0,
            runner_lock_active=True,
            locked_short_credit_per_share=5.00,
            chart_invalidation_level=590.0,
        ),
    ):
        assert not evaluate_three_layer_stops(
            pos_skip,
            as_of_et=_ts("2026-06-17 09:35:00"),
            current_mark_mid=5.00,
            current_bid=4.98,
            spot_5m_close=596.0,
            is_5m_bar_close=True,
            effective_daily_bias="BEARISH",
            config=cfg_dts,
        ).triggered


def test_wave7b_m10_hypothesis_grid_and_cli_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M10: wave7b 12-candidate lineage invariants and compact 2x3 --grid wave7b CLI smoke."""
    import json

    base_cfg = InstitutionalOptionsConfig()
    w7b = build_wave7b_hypothesis_grid(base_cfg)
    assert len(w7b) == 12
    assert [c.complexity_rank for c in w7b] == list(range(12))
    assert len({c.candidate_id for c in w7b}) == 12
    assert all(c.candidate_id.startswith(f"W7B_C{i:02d}_") for i, c in enumerate(w7b))
    assert all(
        c.config.layer2.enable_put_setup_a is False
        and c.config.layer2.enable_put_setup_b is False
        for c in w7b
    )

    # C00 W6_C02-style call-only control
    assert w7b[0].config.layer1.require_bull_trend_for_calls is False
    assert w7b[0].config.layer2.enable_call_setup_a is True
    assert w7b[0].config.layer2.enable_call_setup_b is True
    assert w7b[0].config.layer2.call_max_vix_vwap_ratio == pytest.approx(1.0)
    assert w7b[0].config.layer3.call_structure_mode == "DEFAULT"
    assert w7b[0].config.layer3.call_dte_tier_override is None
    assert w7b[0].config.risk.allow_selective_trend_window is False

    # C01..C03 lineage (C03 inherits NONE from C01, NOT SHORT_STRIKE_TOUCH from C02)
    assert w7b[1].config.layer3.call_structure_mode == "BULL_PUT_CREDIT_SPREAD"
    assert w7b[1].config.layer3.call_dte_tier_override == "3_5_DTE"
    assert w7b[1].config.risk.credit_spread_chart_stop_mode == "NONE"
    assert w7b[1].config.risk.disable_max_hold_on_credit_spreads is True
    assert w7b[2].config.risk.credit_spread_chart_stop_mode == "SHORT_STRIKE_TOUCH"
    assert w7b[2].config.risk.credit_short_strike_stop_buffer_pct == pytest.approx(0.0)
    assert w7b[3].config.risk.credit_spread_chart_stop_mode == "NONE"
    assert w7b[3].config.layer2.call_max_vix_vwap_ratio == pytest.approx(1.015)
    assert w7b[3].config.risk.exit_spreads_on_bull_trend_loss is True

    # C04..C08 credit variants
    assert w7b[4].config.layer3.call_dte_tier_override == "5_10_DTE"
    assert w7b[4].config.layer3.credit_spread_put_short_delta == (0.18, 0.28)
    assert w7b[5].config.risk.allow_selective_trend_window is True
    assert w7b[6].config.layer3.call_dte_tier_override == "3_5_DTE"
    assert w7b[6].config.risk.allow_selective_trend_window is True
    assert w7b[7].config.layer3.call_structure_mode == "CREDIT_HIGH_IV_ONLY"
    assert w7b[7].config.layer3.bull_credit_min_vix == pytest.approx(14.5)
    assert w7b[7].config.layer3.bull_credit_min_iv_rank == pytest.approx(20.0)
    assert w7b[8].config.layer2.enable_call_setup_b is False

    # C09..C11 decoupled debit & hybrid variants
    assert w7b[9].config.layer3.call_structure_mode == "ALWAYS_DEBIT_SPREAD"
    assert w7b[9].config.layer3.call_dte_tier_override == "5_10_DTE"
    assert w7b[9].config.risk.disable_spot_t1_on_multiday_spreads is True
    assert w7b[9].config.risk.disable_5m_chart_stop_on_multiday_debit_spreads is True
    assert w7b[9].config.risk.disable_ratchet_on_multiday_spreads is True
    assert w7b[10].config.layer3.call_structure_mode == "CREDIT_HIGH_IV_DEBIT_LOW_IV"
    assert w7b[10].config.layer3.credit_dte_tier_override == "3_5_DTE"
    assert w7b[10].config.layer3.call_dte_tier_override == "5_10_DTE"
    assert w7b[11].config.layer2.call_breadth_mode == "TICK_OR_NON_TICK_FALLBACK"
    assert w7b[11].config.risk.credit_spread_chart_stop_mode == "SHORT_STRIKE_TOUCH"

    # Compact 2x3 monkeypatched --grid wave7b CLI smoke test
    q_syn = (
        QuarterSlice("Q1", "2026-06-15", "2026-06-16"),
        QuarterSlice("Q2", "2026-06-17", "2026-06-18"),
        QuarterSlice("Q3", "2026-06-19", "2026-06-22"),
    )
    all_d = [
        date(2026, 6, 15), date(2026, 6, 16),
        date(2026, 6, 17), date(2026, 6, 18),
        date(2026, 6, 19), date(2026, 6, 22),
    ]
    spy_5m = _make_rth_bars(all_d, base_price=600.0, step_per_bar=0.02, volume=150_000.0)
    qqq_5m = _make_rth_bars(all_d, base_price=500.0, step_per_bar=0.02, volume=150_000.0)
    vix_5m = _make_rth_bars(all_d, base_price=16.5, step_per_bar=-0.01, volume=0.0)
    two_cands = (w7b[0], w7b[9])
    monkeypatch.setattr(wfa_cli_mod, "DEFAULT_WAVE4_QUARTERS", q_syn)
    monkeypatch.setattr(wfa_cli_mod, "build_wave7b_hypothesis_grid", lambda _cfg: two_cands)

    d_5m = tmp_path / "ohlcv_5m"
    store_5m = RthBarStore(d_5m, timeframe="5m", rth_only=False)
    store_5m.save_symbol("SPY", spy_5m)
    store_5m.save_symbol("QQQ", qqq_5m)
    store_5m.save_symbol("$VIX", vix_5m)
    out_wfa = tmp_path / "w7b_out"
    rc = wfa_cli_main(
        [
            "--data-dir", str(d_5m),
            "--out-dir", str(out_wfa),
            "--vix-symbol", "$VIX",
            "--grid", "wave7b",
            "--train-quarters-rolling", "1",
            "--min-is-trades", "15",
            "--modified-sharpe",
        ]
    )
    assert rc == 0
    cfg_path = out_wfa / "selected_consensus_config.json"
    meta_path = out_wfa / "selected_consensus_meta.json"
    assert cfg_path.is_file()
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["candidate_id"] in {c.candidate_id for c in two_cands}
    assert meta["total_anchored_folds"] == 2
    assert meta["anchored_fold_wins"] >= 1
    reloaded = InstitutionalOptionsConfig.from_json_file(cfg_path)
    assert reloaded.layer2.enable_put_setup_a is False
    assert reloaded.layer2.enable_put_setup_b is False


def test_hygiene_cli_vix_symbol_default_parity_and_override(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both short-DTE CLIs default --vix-symbol to $VIX_BC and honor explicit overrides."""
    import backtest_short_dte_options as bt_cli_mod

    assert bt_cli_mod.parse_args([]).vix_symbol == "$VIX_BC"
    assert wfa_cli_mod.parse_args([]).vix_symbol == "$VIX_BC"

    dates = [date(2026, 12, 14)]
    data_dir = tmp_path / "data_5m"
    out_dir = tmp_path / "out_override"
    store = RthBarStore(data_dir, timeframe="5m", rth_only=False)
    store.save_symbol("SPY", _make_rth_bars(dates, base_price=690.0, step_per_bar=-0.02))
    store.save_symbol("QQQ", _make_rth_bars(dates, base_price=626.0, step_per_bar=-0.02))
    store.save_symbol(
        "$VIX.X",
        _make_rth_bars(dates, base_price=20.0, step_per_bar=0.0, volume=0.0),
    )

    rc = cli_main(
        [
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(out_dir),
            "--vix-symbol",
            "$VIX.X",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "WARNING: VIX bars missing" not in captured


def test_wave8a_m1_sizing_mode_config_validation(tmp_path: Path) -> None:
    """M1: RiskLimitsConfig strictly validates sizing_mode, stop-risk pcts, caps, and round-trip."""
    # Legacy defaults
    assert RiskLimitsConfig().sizing_mode == "NOTIONAL_ALLOC"
    assert RiskLimitsConfig.from_dict({}).sizing_mode == "NOTIONAL_ALLOC"

    # Invalid sizing_mode string and non-str in __post_init__ and from_dict
    for bad_mode in ("INVALID", 123, True):
        with pytest.raises(ValueError):
            RiskLimitsConfig(sizing_mode=cast(Any, bad_mode))
        with pytest.raises(ValueError):
            RiskLimitsConfig.from_dict({"sizing_mode": bad_mode})

    # Invalid stop-risk / cap values in __post_init__
    for field_name in ("put_stop_risk_pct", "call_stop_risk_pct", "max_position_notional_pct"):
        for bad_val in (True, False, 0.0, -0.01, 1.0, 1.5, math.nan, math.inf):
            with pytest.raises(ValueError):
                RiskLimitsConfig(**cast(Any, {field_name: bad_val}))
        for bad_dict_val in (True, False, "0.05"):
            with pytest.raises(ValueError):
                RiskLimitsConfig.from_dict({field_name: bad_dict_val})

    # Non-negative hard premium stops rejected in STOP_RISK_PCT mode
    for bad_stop in (0.0, 0.10):
        with pytest.raises(ValueError):
            RiskLimitsConfig(
                sizing_mode="STOP_RISK_PCT",
                put_hard_premium_stop_pct=bad_stop,
            )
        with pytest.raises(ValueError):
            RiskLimitsConfig(
                sizing_mode="STOP_RISK_PCT",
                call_hard_premium_stop_pct=bad_stop,
            )

    # Boundary equality accepted; exceeding cap rejected
    eq_cfg = RiskLimitsConfig(
        sizing_mode="STOP_RISK_PCT",
        put_stop_risk_pct=0.05,
        call_stop_risk_pct=0.05,
        max_position_notional_pct=0.05,
    )
    assert eq_cfg.put_stop_risk_pct == pytest.approx(0.05)
    assert eq_cfg.call_stop_risk_pct == pytest.approx(0.05)
    with pytest.raises(ValueError):
        RiskLimitsConfig(
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.0501,
            max_position_notional_pct=0.05,
        )
    with pytest.raises(ValueError):
        RiskLimitsConfig(
            sizing_mode="STOP_RISK_PCT",
            call_stop_risk_pct=0.0501,
            max_position_notional_pct=0.05,
        )

    # JSON round-trip preserves STOP_RISK_PCT fields
    cfg_rt = InstitutionalOptionsConfig(
        account_equity=10_000.0,
        risk=RiskLimitsConfig(
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.0125,
            call_stop_risk_pct=0.0110,
            max_position_notional_pct=0.070,
            global_daily_drawdown_pct=0.030,
        ),
    )
    rt_path = tmp_path / "wave8a_risk_rt.json"
    cfg_rt.to_json_file(rt_path)
    loaded = InstitutionalOptionsConfig.from_json_file(rt_path)
    assert loaded.risk.sizing_mode == "STOP_RISK_PCT"
    assert loaded.risk.put_stop_risk_pct == pytest.approx(0.0125)
    assert loaded.risk.call_stop_risk_pct == pytest.approx(0.0110)
    assert loaded.risk.max_position_notional_pct == pytest.approx(0.070)


def test_wave8a_m2_stop_risk_sizing_math_and_mults() -> None:
    """M2: STOP_RISK_PCT floor rounding, GEX/counter-trend mults, debit stop, and guardrails."""
    # PUT fractional quotient: $125 risk / $80 stop = 1.5625 -> floor 1
    cfg_put = InstitutionalOptionsConfig(
        account_equity=10_000.0,
        risk=RiskLimitsConfig(
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.0125,
            put_hard_premium_stop_pct=-0.25,
        ),
    )
    d_put = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=3.20,
        config=cfg_put,
    )
    assert d_put.accepted is True
    assert d_put.contracts == 1
    assert d_put.max_debit_usd == pytest.approx(500.0)
    assert d_put.alloc_pct == pytest.approx(0.05)

    # CALL fractional quotient: $110 risk / $60 stop = 1.8333... -> floor 1
    cfg_call = InstitutionalOptionsConfig(
        account_equity=10_000.0,
        risk=RiskLimitsConfig(
            sizing_mode="STOP_RISK_PCT",
            call_stop_risk_pct=0.0110,
            call_hard_premium_stop_pct=-0.20,
        ),
    )
    d_call = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="CALL",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=3.00,
        config=cfg_call,
    )
    assert d_call.accepted is True
    assert d_call.contracts == 1
    assert d_call.max_debit_usd == pytest.approx(550.0)
    assert d_call.alloc_pct == pytest.approx(0.055)

    # POSITIVE_GEX haircut (0.90 accepts $4.09 PUT on $9,463; 0.70 reduces to 0)
    cfg_pos90 = InstitutionalOptionsConfig(
        account_equity=9_463.0,
        layer1=Layer1Config(positive_gex_sizing_mult=0.90),
        risk=RiskLimitsConfig(
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.0125,
            put_hard_premium_stop_pct=-0.25,
            max_position_notional_pct=0.070,
        ),
    )
    d_pos90 = compute_asymmetric_position_size(
        account_equity=9_463.0,
        direction="PUT",
        gex_regime="POSITIVE_GEX",
        entry_limit_price=4.09,
        config=cfg_pos90,
    )
    assert d_pos90.accepted is True
    assert d_pos90.contracts == 1

    cfg_pos70 = replace(cfg_pos90, layer1=replace(cfg_pos90.layer1, positive_gex_sizing_mult=0.70))
    d_pos70 = compute_asymmetric_position_size(
        account_equity=9_463.0,
        direction="PUT",
        gex_regime="POSITIVE_GEX",
        entry_limit_price=4.09,
        config=cfg_pos70,
    )
    assert d_pos70.accepted is False
    assert d_pos70.contracts == 0

    # counter_trend_sizing_mult scales eff_stop_risk_pct
    cfg_ct = InstitutionalOptionsConfig(
        account_equity=10_000.0,
        layer1=Layer1Config(counter_trend_sizing_mult=0.50),
        risk=RiskLimitsConfig(
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.020,
            put_hard_premium_stop_pct=-0.25,
        ),
    )
    d_aligned = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=3.20,
        config=cfg_ct,
        effective_daily_bias="BEARISH",
    )
    d_counter = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=3.20,
        config=cfg_ct,
        effective_daily_bias="BULLISH",
    )
    assert d_aligned.contracts == 2
    assert d_counter.contracts == 1

    # debit_spread uses debit_spread_hard_stop_pct (-0.40 -> 1 ct) vs long_option (-0.25 -> 2 cts)
    cfg_ds = InstitutionalOptionsConfig(
        account_equity=10_000.0,
        risk=RiskLimitsConfig(
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.016,
            put_hard_premium_stop_pct=-0.25,
            debit_spread_hard_stop_pct=-0.40,
        ),
    )
    d_ds = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=3.00,
        config=cfg_ds,
        entry_structure="debit_spread",
    )
    d_long = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=3.00,
        config=cfg_ds,
        entry_structure="long_option",
    )
    assert d_ds.contracts == 1
    assert d_long.contracts == 2

    # None put_stop_risk_pct falls back to base_alloc * eff_stop_frac
    cfg_fb = InstitutionalOptionsConfig(
        account_equity=10_000.0,
        risk=RiskLimitsConfig(
            sizing_mode="STOP_RISK_PCT",
            put_alloc_pct=0.05,
            put_alloc_max_pct=0.06,
            put_stop_risk_pct=None,
            put_hard_premium_stop_pct=-0.25,
        ),
    )
    d_fb = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=3.20,
        config=cfg_fb,
    )
    assert d_fb.contracts == d_put.contracts
    assert d_fb.max_debit_usd == pytest.approx(d_put.max_debit_usd)
    assert d_fb.alloc_pct == pytest.approx(d_put.alloc_pct)

    # Non-positive / non-finite equity and contract cost rejected
    for bad_eq in (0.0, -100.0, math.nan):
        d_bad_eq = compute_asymmetric_position_size(
            account_equity=bad_eq,
            direction="PUT",
            gex_regime="NEGATIVE_GEX",
            entry_limit_price=3.20,
            config=cfg_put,
        )
        assert d_bad_eq.accepted is False
        assert d_bad_eq.contracts == 0
    for bad_px in (0.0, -1.0, math.nan):
        d_bad_px = compute_asymmetric_position_size(
            account_equity=10_000.0,
            direction="PUT",
            gex_regime="NEGATIVE_GEX",
            entry_limit_price=bad_px,
            config=cfg_put,
        )
        assert d_bad_px.accepted is False
        assert d_bad_px.contracts == 0

    # 0.9375 quotient -> contracts == 0 rejection with "stop_risk=" in reason
    cfg_zero = replace(cfg_put, risk=replace(cfg_put.risk, put_stop_risk_pct=0.0075))
    d_zero = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=3.20,
        config=cfg_zero,
    )
    assert d_zero.accepted is False
    assert d_zero.contracts == 0
    assert "stop_risk=" in d_zero.reason


def test_wave8a_m3_max_position_notional_cap_orthogonal() -> None:
    """M3: max_position_notional_pct caps contracts orthogonally without mult scaling."""
    cfg = InstitutionalOptionsConfig(
        account_equity=10_000.0,
        layer1=Layer1Config(positive_gex_sizing_mult=0.80),
        risk=RiskLimitsConfig(
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.030,
            put_hard_premium_stop_pct=-0.25,
            max_position_notional_pct=0.070,
        ),
    )
    # 3-way separator: risk budget -> 4 cts, un-multiplied $700 cap -> 3 cts, mult*$700 -> 2 cts
    d_cap = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="PUT",
        gex_regime="POSITIVE_GEX",
        entry_limit_price=2.30,
        config=cfg,
    )
    assert d_cap.accepted is True
    assert d_cap.contracts == 3
    assert d_cap.max_debit_usd == pytest.approx(700.0)
    assert d_cap.alloc_pct == pytest.approx(0.07)

    # contracts_by_cap == 0 when $700 cap < $750 contract (even though risk allows >= 1 ct)
    d_zero = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="PUT",
        gex_regime="POSITIVE_GEX",
        entry_limit_price=7.50,
        config=cfg,
    )
    assert d_zero.accepted is False
    assert d_zero.contracts == 0
    assert "cap=" in d_zero.reason


def test_wave8a_m4_credit_spread_stop_cap_and_runner_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M4: Credit spread min(collateral, stop_mult*credit) & runner debit_spread passthrough."""
    cfg_cs1 = InstitutionalOptionsConfig(
        account_equity=10_000.0,
        risk=RiskLimitsConfig(
            sizing_mode="STOP_RISK_PCT",
            call_stop_risk_pct=0.035,
            credit_spread_stop_loss_mult=1.5,
        ),
    )
    # Branch 1: $5 width @ $1.00 credit -> stop=$150 < $400 collateral -> floor(350/150)=2
    d_cs1 = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="CALL",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=1.00,
        config=cfg_cs1,
        max_risk_per_contract_usd=400.0,
        entry_structure="credit_spread",
    )
    assert d_cs1.accepted is True
    assert d_cs1.contracts == 2

    # Branch 2: $5 width @ $2.50 credit -> stop=$375 > $250 clamped to $250 -> floor(300/250)=1
    cfg_cs2 = replace(cfg_cs1, risk=replace(cfg_cs1.risk, call_stop_risk_pct=0.030))
    d_cs2 = compute_asymmetric_position_size(
        account_equity=10_000.0,
        direction="CALL",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=2.50,
        config=cfg_cs2,
        max_risk_per_contract_usd=250.0,
        entry_structure="credit_spread",
    )
    assert d_cs2.accepted is True
    assert d_cs2.contracts == 1

    # M4c / W8A-LOW-01: Reject non-finite or non-positive credit spread stop risk
    for bad_credit in (float("nan"), float("inf"), float("-inf"), 0.0, -0.50):
        d_bad_cs = compute_asymmetric_position_size(
            account_equity=50_000.0,
            direction="CALL",
            gex_regime="NEGATIVE_GEX",
            entry_limit_price=bad_credit,
            config=cfg_cs1,
            max_risk_per_contract_usd=400.0,
            entry_structure="credit_spread",
        )
        assert d_bad_cs.accepted is False
        assert d_bad_cs.contracts == 0
        assert d_bad_cs.alloc_pct == pytest.approx(0.0)
        assert d_bad_cs.max_debit_usd == pytest.approx(0.0)
        assert d_bad_cs.reason == "Invalid non-positive credit spread stop risk"

    # Runner passthrough replay: debit_spread_hard_stop_pct=-0.50 -> 1 ct (vs -0.20 -> 2 cts)
    r_day = date(2026, 6, 16)
    exp_5_10 = date(2026, 6, 24)
    spy_5m = _make_rth_bars([r_day], base_price=600.0, step_per_bar=0.05, volume=150_000.0)
    qqq_5m = _make_rth_bars([r_day], base_price=500.0, step_per_bar=0.05, volume=150_000.0)
    vix_5m = _make_rth_bars([r_day], base_price=14.0, step_per_bar=-0.01, volume=0.0)
    idx_5m = pd.DatetimeIndex(spy_5m.index)
    bar_sig = to_et_timestamp(datetime.combine(r_day, time(9, 45, 0)))
    spy_5m.loc[idx_5m[0], ["open", "high", "low", "close"]] = [600.0, 600.8, 598.6, 600.0]
    spy_5m.loc[idx_5m[1], ["open", "high", "low", "close"]] = [600.0, 600.7, 599.0, 600.0]
    spy_5m.loc[idx_5m[2], ["open", "high", "low", "close"]] = [600.0, 600.6, 599.0, 600.1]
    spy_5m.loc[bar_sig, ["open", "high", "low", "close", "volume"]] = [
        600.2, 601.5, 600.2, 601.3, 250_000.0,
    ]

    class _DebitSizePort:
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
            return OptionChainSnapshot(
                as_of_et=ts,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp_5_10,
                        right="C", strike=595.0, bid=9.98, ask=10.02, iv=0.14, delta=0.62, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts, underlying=underlying, spot=spot_price, expiration=exp_5_10,
                        right="C", strike=605.0, bid=4.98, ask=5.02, iv=0.14, delta=0.30, oi=5000,
                    ),
                ),
            )

    captured_entry_structures: list[str] = []
    orig_fn = runner_mod.compute_asymmetric_position_size

    def _spy_sizing(*args: Any, **kwargs: Any) -> Any:
        captured_entry_structures.append(str(kwargs.get("entry_structure", "long_option")))
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "compute_asymmetric_position_size", _spy_sizing)

    cfg_replay = InstitutionalOptionsConfig(
        account_equity=10_000.0,
        daily_trend_bias="BULLISH",
        primary_symbols=("SPY",),
        macro_catalysts_et=(),
        layer1=Layer1Config(
            positive_gex_sizing_mult=1.0,
            exempt_bull_trend_calls_from_positive_gex=True,
        ),
        layer2=Layer2Config(
            enable_put_setup_a=False,
            enable_put_setup_b=False,
            call_breadth_mode="CROSS_INDEX_IMPULSE",
            call_impulse_min_ret_pct=0.0001,
            defer_vwap_pullback_latch_until_accepted=True,
        ),
        layer3=Layer3Config(
            call_structure_mode="ALWAYS_DEBIT_SPREAD",
            call_dte_tier_override="5_10_DTE",
            debit_spread_fallback_to_long_option=False,
        ),
        risk=RiskLimitsConfig(
            sizing_mode="STOP_RISK_PCT",
            call_stop_risk_pct=0.030,
            put_hard_premium_stop_pct=-0.20,
            call_hard_premium_stop_pct=-0.20,
            debit_spread_hard_stop_pct=-0.50,
            max_position_notional_pct=0.20,
            multiday_spread_min_trading_dte=3,
            disable_5m_chart_stop_on_multiday_debit_spreads=True,
        ),
    )
    res_replay = InstitutionalShortDteRunner(cfg_replay, chain_port=_DebitSizePort()).run(
        {"SPY": spy_5m, "QQQ": qqq_5m}, vix_5m=vix_5m
    )
    assert "debit_spread" in captured_entry_structures
    assert res_replay.portfolio.summary.trades >= 1
    assert res_replay.portfolio.trades[0].contracts == 1


def test_wave8a_m5_notional_alloc_backward_compat() -> None:
    """M5: Canonical config defaults to NOTIONAL_ALLOC with oracle-verified SizingDecision."""
    legacy_cfg = InstitutionalOptionsConfig.from_json_file(
        Path("outputs/canonical_tier13_short_dte.json")
    )
    assert legacy_cfg.risk.sizing_mode == "NOTIONAL_ALLOC"
    assert legacy_cfg.account_equity == pytest.approx(50_000.0)
    assert legacy_cfg.daily_trend_bias == "BEARISH"
    explicit_cfg = replace(
        legacy_cfg,
        risk=replace(legacy_cfg.risk, sizing_mode="NOTIONAL_ALLOC"),
    )
    oracle_cases: tuple[
        tuple[str | None, str, str, float, float, int, bool, int, bool], ...
    ] = (
        (None, "NEGATIVE_GEX", "PUT", 0.013, 650.0, 2, True, 1, True),
        (None, "POSITIVE_GEX", "PUT", 0.00845, 422.5, 1, True, 1, True),
        (None, "NEGATIVE_GEX", "CALL", 0.008125, 406.25, 1, True, 1, True),
        (None, "POSITIVE_GEX", "CALL", 0.00528125, 264.0625, 0, False, 0, False),
        ("BULLISH", "NEGATIVE_GEX", "CALL", 0.0125, 625.0, 2, True, 1, True),
        ("BULLISH", "POSITIVE_GEX", "CALL", 0.008125, 406.25, 1, True, 1, True),
        ("BULLISH", "NEGATIVE_GEX", "PUT", 0.00845, 422.5, 1, True, 1, True),
        ("BULLISH", "POSITIVE_GEX", "PUT", 0.0054925, 274.625, 0, False, 0, False),
    )
    for (
        eff_bias,
        gex,
        direction,
        exp_alloc,
        exp_debit,
        exp_ld_cts,
        exp_ld_acc,
        exp_cs_cts,
        exp_cs_acc,
    ) in oracle_cases:
        for entry_struct in ("long_option", "debit_spread", "credit_spread"):
            max_risk = 400.0 if entry_struct == "credit_spread" else None
            d_legacy = compute_asymmetric_position_size(
                account_equity=legacy_cfg.account_equity,
                direction=cast(Any, direction),
                gex_regime=cast(Any, gex),
                entry_limit_price=2.75,
                config=legacy_cfg,
                effective_daily_bias=cast(Any, eff_bias),
                max_risk_per_contract_usd=max_risk,
                entry_structure=cast(Any, entry_struct),
            )
            d_explicit = compute_asymmetric_position_size(
                account_equity=explicit_cfg.account_equity,
                direction=cast(Any, direction),
                gex_regime=cast(Any, gex),
                entry_limit_price=2.75,
                config=explicit_cfg,
                effective_daily_bias=cast(Any, eff_bias),
                max_risk_per_contract_usd=max_risk,
                entry_structure=cast(Any, entry_struct),
            )
            exp_cts, exp_acc = (
                (exp_cs_cts, exp_cs_acc)
                if entry_struct == "credit_spread"
                else (exp_ld_cts, exp_ld_acc)
            )
            assert d_legacy == d_explicit
            assert d_legacy.accepted is exp_acc
            assert d_legacy.contracts == exp_cts
            assert d_legacy.alloc_pct == pytest.approx(exp_alloc)
            assert d_legacy.max_debit_usd == pytest.approx(exp_debit)
            if exp_acc:
                assert d_legacy.reason == "SIZING_OK"
            else:
                assert "contracts == 0" in d_legacy.reason

    d_invalid = compute_asymmetric_position_size(
        account_equity=legacy_cfg.account_equity,
        direction="PUT",
        gex_regime="NEGATIVE_GEX",
        entry_limit_price=0.0,
        config=legacy_cfg,
        max_risk_per_contract_usd=None,
        entry_structure="long_option",
    )
    assert d_invalid.accepted is False
    assert d_invalid.contracts == 0
    assert d_invalid.reason == "Invalid non-positive contract risk cost"


def test_wave8a_m6_wave8a_grid_and_cli_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M6: Wave 8A 12-candidate grid invariants, canonical parity, and --grid wave8a CLI smoke."""
    import json

    from walk_forward_short_dte import main as wfa_cli_main

    w8a = build_wave8a_hypothesis_grid(InstitutionalOptionsConfig())
    assert len(w8a) == 12
    assert [c.complexity_rank for c in w8a] == list(range(12))
    assert [c.candidate_id for c in w8a] == [
        "W8A_C00_w6c02_10k_tier1_control",
        "W8A_C01_w6c02_10k_tier2_parity",
        "W8A_C02_tier1_no_call_b",
        "W8A_C03_tier2_no_call_b",
        "W8A_C04_tier1_eod_all",
        "W8A_C05_tier2_eod_all",
        "W8A_C06_tier1_no_put_ds",
        "W8A_C07_tier2_no_put_ds",
        "W8A_C08_tier2_long_only_all",
        "W8A_C09_tier2_ivr85_ds",
        "W8A_C10_stoprisk_125_cap70",
        "W8A_C11_stoprisk_160_cap80",
    ]
    assert all(c.config.account_equity == pytest.approx(10_000.0) for c in w8a)
    for idx, c in enumerate(w8a):
        expected_eod = "ALL" if idx in (4, 5) else "SELECTIVE"
        assert c.config.risk.eod_unlocked_flatten_mode == expected_eod
    assert w8a[0].config.layer1.positive_gex_sizing_mult == pytest.approx(0.90)
    assert w8a[10].config.layer1.positive_gex_sizing_mult == pytest.approx(0.90)
    assert w8a[1].config.layer1.positive_gex_sizing_mult == pytest.approx(0.70)
    assert w8a[11].config.layer1.positive_gex_sizing_mult == pytest.approx(0.70)

    for idx in range(10):
        assert w8a[idx].config.risk.sizing_mode == "NOTIONAL_ALLOC"
    assert w8a[10].config.risk.sizing_mode == "STOP_RISK_PCT"
    assert w8a[10].config.risk.put_stop_risk_pct == pytest.approx(0.0125)
    assert w8a[10].config.risk.call_stop_risk_pct == pytest.approx(0.0110)
    assert w8a[10].config.risk.max_position_notional_pct == pytest.approx(0.070)
    assert w8a[10].config.risk.global_daily_drawdown_pct == pytest.approx(0.030)
    assert w8a[11].config.risk.sizing_mode == "STOP_RISK_PCT"
    assert w8a[11].config.risk.put_stop_risk_pct == pytest.approx(0.0160)
    assert w8a[11].config.risk.call_stop_risk_pct == pytest.approx(0.0125)
    assert w8a[11].config.risk.max_position_notional_pct == pytest.approx(0.080)
    assert w8a[11].config.risk.global_daily_drawdown_pct == pytest.approx(0.035)

    expected_grid: tuple[
        tuple[float, float, float, float, float, float, bool, str, bool, bool, float, str],
        ...,
    ] = (
        (
            0.90, 0.050, 0.060, 0.0520, 0.060, 0.030,
            True, "SELECTIVE", True, True, 60.0, "NOTIONAL_ALLOC",
        ),
        (
            0.70, 0.065, 0.080, 0.0625, 0.075, 0.035,
            True, "SELECTIVE", True, True, 60.0, "NOTIONAL_ALLOC",
        ),
        (
            0.90, 0.050, 0.060, 0.0520, 0.060, 0.030,
            False, "SELECTIVE", True, True, 60.0, "NOTIONAL_ALLOC",
        ),
        (
            0.70, 0.065, 0.080, 0.0625, 0.075, 0.035,
            False, "SELECTIVE", True, True, 60.0, "NOTIONAL_ALLOC",
        ),
        (
            0.90, 0.050, 0.060, 0.0520, 0.060, 0.030,
            False, "ALL", True, True, 60.0, "NOTIONAL_ALLOC",
        ),
        (
            0.70, 0.065, 0.080, 0.0625, 0.075, 0.035,
            False, "ALL", True, True, 60.0, "NOTIONAL_ALLOC",
        ),
        (
            0.90, 0.050, 0.060, 0.0520, 0.060, 0.030,
            False, "SELECTIVE", False, True, 60.0, "NOTIONAL_ALLOC",
        ),
        (
            0.70, 0.065, 0.080, 0.0625, 0.075, 0.035,
            False, "SELECTIVE", False, True, 60.0, "NOTIONAL_ALLOC",
        ),
        (
            0.70, 0.065, 0.080, 0.0625, 0.075, 0.035,
            False, "SELECTIVE", False, False, 60.0, "NOTIONAL_ALLOC",
        ),
        (
            0.70, 0.065, 0.080, 0.0625, 0.075, 0.035,
            False, "SELECTIVE", True, True, 85.0, "NOTIONAL_ALLOC",
        ),
        (
            0.90, 0.050, 0.060, 0.0520, 0.060, 0.030,
            False, "SELECTIVE", False, True, 60.0, "STOP_RISK_PCT",
        ),
        (
            0.70, 0.065, 0.080, 0.0625, 0.075, 0.035,
            False, "SELECTIVE", False, True, 60.0, "STOP_RISK_PCT",
        ),
    )

    # Parity check with canonical_tier13_short_dte.json on all Wave 8A overrides
    canon_cfg = InstitutionalOptionsConfig.from_json_file(
        Path("outputs/canonical_tier13_short_dte.json")
    )
    w8a_canon = build_wave8a_hypothesis_grid(canon_cfg)
    assert len(w8a_canon) == 12
    assert [c.candidate_id for c in w8a_canon] == [c.candidate_id for c in w8a]
    assert [c.complexity_rank for c in w8a_canon] == [c.complexity_rank for c in w8a]

    for grid in (w8a, w8a_canon):
        for cand, (
            pos_gex, put_pct, put_max, call_pct, call_max, dd_pct,
            call_b, eod, put_ds, call_ds, ivr, mode,
        ) in zip(grid, expected_grid, strict=True):
            assert cand.config.layer1.positive_gex_sizing_mult == pytest.approx(pos_gex)
            assert cand.config.risk.put_alloc_pct == pytest.approx(put_pct)
            assert cand.config.risk.put_alloc_max_pct == pytest.approx(put_max)
            assert cand.config.risk.call_alloc_pct == pytest.approx(call_pct)
            assert cand.config.risk.call_alloc_max_pct == pytest.approx(call_max)
            assert cand.config.risk.global_daily_drawdown_pct == pytest.approx(dd_pct)
            assert cand.config.layer2.enable_call_setup_b is call_b
            assert cand.config.risk.eod_unlocked_flatten_mode == eod
            assert cand.config.layer3.allow_high_iv_put_debit_spread is put_ds
            assert cand.config.layer3.allow_high_iv_call_debit_spread is call_ds
            assert cand.config.layer3.high_iv_rank_threshold == pytest.approx(ivr)
            assert cand.config.risk.sizing_mode == mode
    for c_canon, c_def in zip(w8a_canon, w8a, strict=True):
        assert c_canon.config.account_equity == pytest.approx(c_def.config.account_equity)
        assert c_canon.config.layer1.positive_gex_sizing_mult == pytest.approx(
            c_def.config.layer1.positive_gex_sizing_mult
        )
        assert c_canon.config.layer2.enable_put_setup_a == c_def.config.layer2.enable_put_setup_a
        assert c_canon.config.layer2.enable_put_setup_b == c_def.config.layer2.enable_put_setup_b
        assert c_canon.config.layer2.enable_call_setup_a == c_def.config.layer2.enable_call_setup_a
        assert c_canon.config.layer2.enable_call_setup_b == c_def.config.layer2.enable_call_setup_b
        assert (
            c_canon.config.layer3.call_structure_mode == c_def.config.layer3.call_structure_mode
        )
        assert (
            c_canon.config.layer3.call_dte_tier_override
            == c_def.config.layer3.call_dte_tier_override
        )
        assert (
            c_canon.config.layer3.credit_dte_tier_override
            == c_def.config.layer3.credit_dte_tier_override
        )
        assert (
            c_canon.config.layer3.allow_high_iv_put_debit_spread
            == c_def.config.layer3.allow_high_iv_put_debit_spread
        )
        assert (
            c_canon.config.layer3.allow_high_iv_call_debit_spread
            == c_def.config.layer3.allow_high_iv_call_debit_spread
        )
        assert c_canon.config.layer3.high_iv_rank_threshold == pytest.approx(
            c_def.config.layer3.high_iv_rank_threshold
        )
        assert c_canon.config.risk.sizing_mode == c_def.config.risk.sizing_mode
        assert c_canon.config.risk.put_stop_risk_pct == c_def.config.risk.put_stop_risk_pct
        assert c_canon.config.risk.call_stop_risk_pct == c_def.config.risk.call_stop_risk_pct
        assert (
            c_canon.config.risk.max_position_notional_pct
            == c_def.config.risk.max_position_notional_pct
        )
        assert c_canon.config.risk.global_daily_drawdown_pct == pytest.approx(
            c_def.config.risk.global_daily_drawdown_pct
        )
        assert (
            c_canon.config.risk.eod_unlocked_flatten_mode
            == c_def.config.risk.eod_unlocked_flatten_mode
        )
        assert (
            c_canon.config.risk.allow_selective_trend_window
            == c_def.config.risk.allow_selective_trend_window
        )
        assert c_canon.config.layer1.min_vix_entry == canon_cfg.layer1.min_vix_entry
        assert c_canon.config.anchor_pivots == canon_cfg.anchor_pivots

    # Compact 2x3 monkeypatched --grid wave8a CLI smoke test
    q_syn = (
        QuarterSlice("Q1", "2026-06-15", "2026-06-16"),
        QuarterSlice("Q2", "2026-06-17", "2026-06-18"),
        QuarterSlice("Q3", "2026-06-19", "2026-06-22"),
    )
    all_d = [
        date(2026, 6, 15), date(2026, 6, 16),
        date(2026, 6, 17), date(2026, 6, 18),
        date(2026, 6, 19), date(2026, 6, 22),
    ]
    spy_5m = _make_rth_bars(all_d, base_price=600.0, step_per_bar=0.02, volume=150_000.0)
    qqq_5m = _make_rth_bars(all_d, base_price=500.0, step_per_bar=0.02, volume=150_000.0)
    vix_5m = _make_rth_bars(all_d, base_price=16.5, step_per_bar=-0.01, volume=0.0)
    two_cands = (w8a[0], w8a[10])
    monkeypatch.setattr(wfa_cli_mod, "DEFAULT_WAVE4_QUARTERS", q_syn)
    monkeypatch.setattr(wfa_cli_mod, "build_wave8a_hypothesis_grid", lambda _cfg: two_cands)

    d_5m = tmp_path / "ohlcv_5m"
    store_5m = RthBarStore(d_5m, timeframe="5m", rth_only=False)
    store_5m.save_symbol("SPY", spy_5m)
    store_5m.save_symbol("QQQ", qqq_5m)
    store_5m.save_symbol("$VIX", vix_5m)
    out_wfa = tmp_path / "w8a_out"
    rc = wfa_cli_main(
        [
            "--data-dir", str(d_5m),
            "--out-dir", str(out_wfa),
            "--vix-symbol", "$VIX",
            "--grid", "wave8a",
            "--train-quarters-rolling", "1",
            "--min-is-trades", "15",
            "--modified-sharpe",
        ]
    )
    assert rc == 0
    cfg_path = out_wfa / "selected_consensus_config.json"
    meta_path = out_wfa / "selected_consensus_meta.json"
    assert cfg_path.is_file()
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["candidate_id"] in {c.candidate_id for c in two_cands}
    reloaded = InstitutionalOptionsConfig.from_json_file(cfg_path)
    assert reloaded.account_equity == pytest.approx(10_000.0)


# ---------------------------------------------------------------------------
# Wave 8B Orthogonal Mutation-Killing Tests (M1-M7)
# ---------------------------------------------------------------------------


def _w8b_closed_bar_ctx(
    *,
    symbol: str = "SPY",
    ts: str = "2026-06-16 10:00:00",
    open_5m: float = 99.80,
    high_5m: float = 100.10,
    low_5m: float = 99.70,
    close_5m: float = 99.85,
    volume_5m: float = 100_000.0,
    prev_open_5m: float = 99.90,
    prev_high_5m: float = 99.95,
    prev_low_5m: float = 99.70,
    prev_close_5m: float = 99.80,
    rvol_5m: float = 1.25,
    intraday_vwap: float = 100.0,
    vwap_plus1: float = 100.5,
    vwap_minus1: float = 99.5,
    vwap_plus2: float = 101.0,
    vwap_minus2: float = 99.0,
    pdh: float | None = None,
    pdl: float | None = None,
    onh: float | None = None,
    onl: float | None = None,
    orh_15: float | None = None,
    orl_15: float | None = None,
    or_mid: float | None = None,
    paired_spot: float | None = 499.0,
    paired_vwap: float | None = 500.0,
    vix_close: float | None = 20.0,
    vix_vwap: float | None = 19.0,
    tick_close: float | None = 500.0,
    tick_3bar_avg: float | None = 500.0,
    spread_ratio_5m: float | None = 1.0,
    clv_5m: float | None = 0.35,
    upper_wick_ratio_5m: float | None = 0.50,
    lower_wick_ratio_5m: float | None = 0.10,
    prev_rvol_5m: float | None = 1.10,
    prev2_rvol_5m: float | None = 1.00,
    bar_timeframe_minutes: int = 5,
) -> ClosedBarContext:
    ts_et = _ts(ts)
    liq = SessionLiquidityLevels(
        as_of_et=ts_et,
        session_date=ts_et.date().isoformat(),
        pdh=pdh,
        pdl=pdl,
        pdc=None,
        onh=onh,
        onl=onl,
        orh_15=orh_15,
        orl_15=orl_15,
        or_mid=or_mid,
        ibh_60=None,
        ibl_60=None,
        unfilled_gap_zones=(),
    )
    return ClosedBarContext(
        symbol=symbol,
        bar_timestamp_et=ts_et,
        is_closed_bar=True,
        open_5m=open_5m,
        high_5m=high_5m,
        low_5m=low_5m,
        close_5m=close_5m,
        volume_5m=volume_5m,
        prev_open_5m=prev_open_5m,
        prev_high_5m=prev_high_5m,
        prev_low_5m=prev_low_5m,
        prev_close_5m=prev_close_5m,
        rvol_5m=rvol_5m,
        intraday_vwap=intraday_vwap,
        vwap_plus1=vwap_plus1,
        vwap_minus1=vwap_minus1,
        vwap_plus2=vwap_plus2,
        vwap_minus2=vwap_minus2,
        liquidity=liq,
        paired_spot=paired_spot,
        paired_vwap=paired_vwap,
        vix_close=vix_close,
        vix_vwap=vix_vwap,
        tick_close=tick_close,
        tick_3bar_avg=tick_3bar_avg,
        bar_timeframe_minutes=bar_timeframe_minutes,
        spread_ratio_5m=spread_ratio_5m,
        clv_5m=clv_5m,
        upper_wick_ratio_5m=upper_wick_ratio_5m,
        lower_wick_ratio_5m=lower_wick_ratio_5m,
        prev_rvol_5m=prev_rvol_5m,
        prev2_rvol_5m=prev2_rvol_5m,
    )


def test_wave8b_m1_causal_vpa_features_doji_and_session_epoch_boundaries() -> None:
    """M1: VPA feature validation, geometry/doji/NaN guards, shift(1), RTH & epoch resets."""
    expected_cols = [
        "spread_ratio_5m",
        "clv_5m",
        "upper_wick_ratio_5m",
        "lower_wick_ratio_5m",
        "prev_rvol_5m",
        "prev2_rvol_5m",
    ]
    base_bars = _make_rth_bars([date(2026, 6, 16)], base_price=100.0, volume=10_000.0).iloc[:5]
    base_rvol = pd.Series(1.0, index=base_bars.index, dtype=float)

    for bad_lb in (True, False, 0, -1, 1.5):
        with pytest.raises(ValueError, match="spread_lookback_bars"):
            compute_causal_vpa_5m_features(
                base_bars,
                rvol_5m=base_rvol,
                spread_lookback_bars=cast(Any, bad_lb),
            )
    for bad_mp in (True, False, 0, -1, 4, 1.5):
        with pytest.raises(ValueError, match="spread_min_periods"):
            compute_causal_vpa_5m_features(
                base_bars,
                rvol_5m=base_rvol,
                spread_lookback_bars=3,
                spread_min_periods=cast(Any, bad_mp),
            )

    empty_df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    empty_out = compute_causal_vpa_5m_features(
        empty_df,
        rvol_5m=pd.Series(dtype=float),
    )
    assert empty_out.empty
    assert list(empty_out.columns) == expected_cols

    # Exact geometry, doji, non-finite open/close with finite high > low, inverted high < low
    geom_idx = pd.DatetimeIndex(
        [
            _ts("2026-06-16 09:30:00"),
            _ts("2026-06-16 09:35:00"),
            _ts("2026-06-16 09:40:00"),
            _ts("2026-06-16 09:45:00"),
            _ts("2026-06-16 09:50:00"),
            _ts("2026-06-16 09:55:00"),
        ]
    )
    geom_df = pd.DataFrame(
        {
            "open": [100.0, 104.0, 100.0, float("nan"), 100.0, 100.0],
            "high": [105.0, 105.0, 100.0, 105.0, 105.0, 99.0],
            "low": [99.0, 99.0, 100.0, 99.0, 99.0, 101.0],
            "close": [103.0, 100.0, 100.0, 103.0, float("inf"), 100.0],
            "volume": [1000.0] * 6,
        },
        index=geom_idx,
    )
    geom_out = compute_causal_vpa_5m_features(
        geom_df,
        rvol_5m=pd.Series(1.0, index=geom_idx, dtype=float),
        spread_lookback_bars=3,
        spread_min_periods=3,
    )
    assert float(geom_out["clv_5m"].iloc[0]) == pytest.approx(4.0 / 6.0)
    assert float(geom_out["upper_wick_ratio_5m"].iloc[0]) == pytest.approx(2.0 / 6.0)
    assert float(geom_out["lower_wick_ratio_5m"].iloc[0]) == pytest.approx(1.0 / 6.0)
    assert float(geom_out["clv_5m"].iloc[1]) == pytest.approx(1.0 / 6.0)
    assert float(geom_out["upper_wick_ratio_5m"].iloc[1]) == pytest.approx(1.0 / 6.0)
    assert float(geom_out["lower_wick_ratio_5m"].iloc[1]) == pytest.approx(1.0 / 6.0)
    # Zero-range doji
    assert float(geom_out["clv_5m"].iloc[2]) == pytest.approx(0.5)
    assert float(geom_out["upper_wick_ratio_5m"].iloc[2]) == pytest.approx(0.0)
    assert float(geom_out["lower_wick_ratio_5m"].iloc[2]) == pytest.approx(0.0)
    # Non-finite open / close with finite high > low must emit NaN
    for col in ("clv_5m", "upper_wick_ratio_5m", "lower_wick_ratio_5m"):
        assert math.isnan(float(geom_out[col].iloc[3]))
        assert math.isnan(float(geom_out[col].iloc[4]))
        assert math.isnan(float(geom_out[col].iloc[5]))
    assert math.isnan(float(geom_out["spread_ratio_5m"].iloc[5]))

    # Strict shift(1) causality on spread_ratio_5m + Hide-the-Future prefix bit-identity
    sp_idx = pd.DatetimeIndex(
        [
            _ts("2026-06-16 09:30:00"),
            _ts("2026-06-16 09:35:00"),
            _ts("2026-06-16 09:40:00"),
            _ts("2026-06-16 09:45:00"),
            _ts("2026-06-16 09:50:00"),
        ]
    )
    spreads = [1.0, 2.0, 3.0, 20.0, 3.0]
    sp_df = pd.DataFrame(
        {
            "open": [100.0] * 5,
            "high": [100.0 + s for s in spreads],
            "low": [100.0] * 5,
            "close": [100.0 + 0.5 * s for s in spreads],
            "volume": [10_000.0] * 5,
        },
        index=sp_idx,
    )
    sp_rvol = pd.Series([1.0, 1.1, 1.2, 1.3, 1.4], index=sp_idx, dtype=float)
    sp_out = compute_causal_vpa_5m_features(
        sp_df, rvol_5m=sp_rvol, spread_lookback_bars=3, spread_min_periods=3
    )
    assert bool(sp_out["spread_ratio_5m"].iloc[:3].isna().all())
    assert float(sp_out["spread_ratio_5m"].iloc[3]) == pytest.approx(10.0)
    assert float(sp_out["spread_ratio_5m"].iloc[4]) == pytest.approx(1.0)

    # Hide-the-Future prefix bit-identity
    corrupt_df = sp_df.copy()
    corrupt_df.iloc[4, corrupt_df.columns.get_loc("high")] = 5000.0
    corrupt_df.iloc[4, corrupt_df.columns.get_loc("close")] = float("nan")
    corrupt_rvol = sp_rvol.copy()
    corrupt_rvol.iloc[4] = 999.0
    corrupt_out = compute_causal_vpa_5m_features(
        corrupt_df, rvol_5m=corrupt_rvol, spread_lookback_bars=3, spread_min_periods=3
    )
    pd.testing.assert_frame_equal(sp_out.iloc[:4], corrupt_out.iloc[:4], check_exact=True)

    # Non-RTH premarket/afterhours bars emit NaN across all 6 cols & never enter RTH median
    ext_idx = pd.DatetimeIndex(
        [
            _ts("2026-06-16 08:30:00"),
            _ts("2026-06-16 09:25:00"),
            _ts("2026-06-16 16:00:00"),
            _ts("2026-06-16 16:05:00"),
        ]
    )
    ext_df = pd.DataFrame(
        {
            "open": [100.0] * 4,
            "high": [200.0] * 4,
            "low": [100.0] * 4,
            "close": [150.0] * 4,
            "volume": [999_999.0] * 4,
        },
        index=ext_idx,
    )
    mixed_df = pd.concat([sp_df, ext_df]).sort_index()
    mixed_rvol = pd.concat([sp_rvol, pd.Series(99.0, index=ext_idx, dtype=float)]).sort_index()
    mixed_out = compute_causal_vpa_5m_features(
        mixed_df, rvol_5m=mixed_rvol, spread_lookback_bars=3, spread_min_periods=3
    )
    assert bool(mixed_out.loc[ext_idx].isna().all().all())
    pd.testing.assert_frame_equal(mixed_out.loc[sp_idx], sp_out, check_exact=True)

    # Overnight gap & 2026-06-01 epoch reset for prev_rvol_5m / prev2_rvol_5m
    may_june_dates = [
        date(2026, 5, 22),
        date(2026, 5, 26),
        date(2026, 5, 27),
        date(2026, 5, 28),
        date(2026, 5, 29),
        date(2026, 6, 1),
    ]
    rows: list[dict[str, float | pd.Timestamp]] = []
    for d in may_june_dates:
        for hh, mm, vol in ((9, 30, 1000.0), (9, 35, 2000.0), (9, 40, 3000.0)):
            rows.append(
                {
                    "timestamp": to_et_timestamp(datetime.combine(d, time(hh, mm, 0))),
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.5,
                    "volume": vol,
                }
            )
    mj_df = pd.DataFrame(rows).set_index("timestamp")
    mj_rvol = compute_rvol_5m(
        mj_df,
        lookback_sessions=20,
        min_periods=3,
        epoch_reset_dates=("2026-06-01",),
    )
    mj_vpa = compute_causal_vpa_5m_features(mj_df, rvol_5m=mj_rvol)

    d_may29_0930 = _ts("2026-05-29 09:30:00")
    d_may29_0935 = _ts("2026-05-29 09:35:00")
    d_may29_0940 = _ts("2026-05-29 09:40:00")
    assert math.isfinite(float(mj_rvol.loc[d_may29_0930]))
    assert math.isnan(float(mj_vpa.loc[d_may29_0930, "prev_rvol_5m"]))
    assert math.isnan(float(mj_vpa.loc[d_may29_0930, "prev2_rvol_5m"]))
    assert float(mj_vpa.loc[d_may29_0935, "prev_rvol_5m"]) == pytest.approx(
        float(mj_rvol.loc[d_may29_0930])
    )
    assert math.isnan(float(mj_vpa.loc[d_may29_0935, "prev2_rvol_5m"]))
    assert float(mj_vpa.loc[d_may29_0940, "prev_rvol_5m"]) == pytest.approx(
        float(mj_rvol.loc[d_may29_0935])
    )
    assert float(mj_vpa.loc[d_may29_0940, "prev2_rvol_5m"]) == pytest.approx(
        float(mj_rvol.loc[d_may29_0930])
    )
    for hh, mm in ((9, 30), (9, 35), (9, 40)):
        ts_jun = to_et_timestamp(datetime.combine(date(2026, 6, 1), time(hh, mm, 0)))
        assert math.isnan(float(mj_rvol.loc[ts_jun]))
        assert math.isnan(float(mj_vpa.loc[ts_jun, "prev_rvol_5m"]))
        assert math.isnan(float(mj_vpa.loc[ts_jun, "prev2_rvol_5m"]))


def test_wave8b_m2_put_setup_a_vpa_upthrust_orthogonal_guards() -> None:
    """M2: PUT_SETUP_A VPA upthrust isolates all 5 orthogonal guards with exact boundaries."""
    cfg_off = Layer2Config(
        enable_put_setup_a=True,
        enable_put_setup_a_vpa_upthrust=False,
        enable_put_setup_b=False,
        enable_call_setup_a=False,
        enable_call_setup_b=False,
    )
    cfg_on = replace(cfg_off, enable_put_setup_a_vpa_upthrust=True)

    # close_5m (99.85) > open_5m (99.80) keeps bearish_engulfing & lower_high_rejection False
    base_ctx = _w8b_closed_bar_ctx(
        open_5m=99.80,
        high_5m=100.10,
        low_5m=99.70,
        close_5m=99.85,
        prev_high_5m=99.95,
        intraday_vwap=100.0,
        prev_rvol_5m=1.10,
        upper_wick_ratio_5m=0.50,
        clv_5m=0.35,
        rvol_5m=1.25,
    )
    assert SetupStateMachine(cfg_off).evaluate_bar(base_ctx) == ()
    sigs = SetupStateMachine(cfg_on).evaluate_bar(base_ctx)
    assert len(sigs) == 1
    assert sigs[0].setup_type == "PUT_SETUP_A"

    # 1. prev_rvol_5m=None
    assert SetupStateMachine(cfg_on).evaluate_bar(replace(base_ctx, prev_rvol_5m=None)) == ()

    # 2. high_5m == prev_high_5m and high_5m < prev_high_5m (still tagging VWAP)
    assert SetupStateMachine(cfg_on).evaluate_bar(replace(base_ctx, high_5m=99.95)) == ()
    assert (
        SetupStateMachine(cfg_on).evaluate_bar(
            replace(base_ctx, prev_high_5m=100.10, high_5m=100.05)
        )
        == ()
    )

    # 3. upper_wick_ratio_5m boundaries
    for bad_uw in (0.49, None, float("nan")):
        assert (
            SetupStateMachine(cfg_on).evaluate_bar(replace(base_ctx, upper_wick_ratio_5m=bad_uw))
            == ()
        )
    assert len(
        SetupStateMachine(cfg_on).evaluate_bar(replace(base_ctx, upper_wick_ratio_5m=0.50))
    ) == 1

    # 4. clv_5m boundaries
    for bad_clv in (0.36, None, float("nan")):
        assert SetupStateMachine(cfg_on).evaluate_bar(replace(base_ctx, clv_5m=bad_clv)) == ()
    assert len(SetupStateMachine(cfg_on).evaluate_bar(replace(base_ctx, clv_5m=0.35))) == 1

    # 5. rvol_5m boundaries
    for bad_rvol in (1.24, float("nan")):
        assert SetupStateMachine(cfg_on).evaluate_bar(replace(base_ctx, rvol_5m=bad_rvol)) == ()
    assert len(SetupStateMachine(cfg_on).evaluate_bar(replace(base_ctx, rvol_5m=1.25))) == 1


def test_wave8b_m3_call_setup_b_orb_effort_pullback_dryup_and_cooldown() -> None:
    """M3: CALL_SETUP_B ORB effort guards, pullback dry-up conjuncts, and 4-site cooldown."""
    # Part A: ORH_15 effort filters (touched_vwap=False so path1_ready=False)
    cfg_orb = Layer2Config(
        enable_put_setup_a=False,
        enable_put_setup_b=False,
        enable_call_setup_a=False,
        enable_call_setup_b=True,
        call_setup_b_orb_min_clv=0.65,
        call_setup_b_orb_min_spread_ratio=0.90,
        call_setup_b_orb_max_upper_wick=0.35,
    )
    orb_ctx = _w8b_closed_bar_ctx(
        open_5m=100.80,
        high_5m=101.30,
        low_5m=100.80,
        close_5m=101.20,
        prev_open_5m=100.70,
        prev_high_5m=100.95,
        prev_low_5m=100.65,
        prev_close_5m=100.90,
        rvol_5m=1.30,
        intraday_vwap=100.0,
        vwap_plus2=102.0,
        vwap_minus2=98.0,
        orh_15=101.0,
        paired_spot=501.0,
        paired_vwap=500.0,
        vix_close=15.0,
        vix_vwap=16.0,
        tick_close=500.0,
        clv_5m=0.65,
        spread_ratio_5m=0.90,
        upper_wick_ratio_5m=0.35,
    )
    sigs_orb = SetupStateMachine(cfg_orb).evaluate_bar(orb_ctx)
    assert len(sigs_orb) == 1
    assert sigs_orb[0].setup_type == "CALL_SETUP_B"
    assert sigs_orb[0].reference_level_name == "ORH_15"

    for bad_clv in (0.64, None, float("nan")):
        assert SetupStateMachine(cfg_orb).evaluate_bar(replace(orb_ctx, clv_5m=bad_clv)) == ()
    for bad_sp in (0.89, None, float("nan")):
        assert (
            SetupStateMachine(cfg_orb).evaluate_bar(replace(orb_ctx, spread_ratio_5m=bad_sp))
            == ()
        )
    for bad_uw in (0.36, None, float("nan")):
        assert (
            SetupStateMachine(cfg_orb).evaluate_bar(replace(orb_ctx, upper_wick_ratio_5m=bad_uw))
            == ()
        )

    # Part B: Intraday_VWAP pullback volume dry-up (orh_15=None so path2_ready=False)
    cfg_pb = Layer2Config(
        enable_put_setup_a=False,
        enable_put_setup_b=False,
        enable_call_setup_a=False,
        enable_call_setup_b=True,
        call_setup_b_pullback_require_volume_dryup=True,
    )
    pb_ctx = _w8b_closed_bar_ctx(
        open_5m=100.02,
        high_5m=100.25,
        low_5m=99.98,
        close_5m=100.20,
        prev_open_5m=100.00,
        prev_high_5m=100.15,
        prev_low_5m=99.95,
        prev_close_5m=100.05,
        intraday_vwap=100.0,
        vwap_plus2=102.0,
        vwap_minus2=98.0,
        orh_15=None,
        paired_spot=501.0,
        paired_vwap=500.0,
        vix_close=15.0,
        vix_vwap=16.0,
        tick_close=500.0,
        prev_rvol_5m=0.80,
        rvol_5m=1.10,
    )
    for pr, cr in ((0.80, 1.10), (1.0, 1.05)):
        s_ok = SetupStateMachine(cfg_pb).evaluate_bar(
            replace(pb_ctx, prev_rvol_5m=pr, rvol_5m=cr)
        )
        assert len(s_ok) == 1
        assert s_ok[0].reference_level_name == "Intraday_VWAP"
    # Conjunct 1 failures (prev_rvol > 1.0 or missing/NaN)
    for pr, cr in ((1.25, 1.50), (None, 1.50), (float("nan"), 1.50)):
        assert (
            SetupStateMachine(cfg_pb).evaluate_bar(replace(pb_ctx, prev_rvol_5m=pr, rvol_5m=cr))
            == ()
        )
    # Conjunct 2 failures (rvol <= prev_rvol or NaN)
    for pr, cr in ((0.80, 0.75), (0.80, 0.80), (0.80, float("nan"))):
        assert (
            SetupStateMachine(cfg_pb).evaluate_bar(replace(pb_ctx, prev_rvol_5m=pr, rvol_5m=cr))
            == ()
        )

    # Part C: 4-site vwap_pullback_cooldown_bars=6 (30m on 5m bars) lifecycle
    cfg_cd_defer = replace(
        cfg_pb,
        call_setup_b_pullback_require_volume_dryup=False,
        vwap_pullback_cooldown_bars=6,
        defer_vwap_pullback_latch_until_accepted=True,
    )
    sm_def = SetupStateMachine(cfg_cd_defer)
    s_1000 = sm_def.evaluate_bar(replace(pb_ctx, bar_timestamp_et=_ts("2026-06-16 10:00:00")))
    assert len(s_1000) == 1
    # Unaccepted emission does NOT latch
    s_1005 = sm_def.evaluate_bar(replace(pb_ctx, bar_timestamp_et=_ts("2026-06-16 10:05:00")))
    assert len(s_1005) == 1
    sm_def.mark_signal_accepted(s_1005[0], "2026-06-16")
    assert (
        sm_def.evaluate_bar(replace(pb_ctx, bar_timestamp_et=_ts("2026-06-16 10:30:00"))) == ()
    )
    assert (
        len(sm_def.evaluate_bar(replace(pb_ctx, bar_timestamp_et=_ts("2026-06-16 10:35:00"))))
        == 1
    )

    cfg_cd_imm = replace(cfg_cd_defer, defer_vwap_pullback_latch_until_accepted=False)
    sm_imm = SetupStateMachine(cfg_cd_imm)
    assert (
        len(sm_imm.evaluate_bar(replace(pb_ctx, bar_timestamp_et=_ts("2026-06-16 10:00:00"))))
        == 1
    )
    assert (
        sm_imm.evaluate_bar(replace(pb_ctx, bar_timestamp_et=_ts("2026-06-16 10:25:00"))) == ()
    )
    assert (
        len(sm_imm.evaluate_bar(replace(pb_ctx, bar_timestamp_et=_ts("2026-06-16 10:30:00"))))
        == 1
    )

    # reset_session("SPY") clears SPY only; reset_session(None) clears all
    sm_rs = SetupStateMachine(cfg_cd_imm)
    assert (
        len(
            sm_rs.evaluate_bar(
                replace(pb_ctx, symbol="SPY", bar_timestamp_et=_ts("2026-06-16 10:00:00"))
            )
        )
        == 1
    )
    assert (
        len(
            sm_rs.evaluate_bar(
                replace(pb_ctx, symbol="QQQ", bar_timestamp_et=_ts("2026-06-16 10:00:00"))
            )
        )
        == 1
    )
    sm_rs.reset_session("SPY")
    assert (
        len(
            sm_rs.evaluate_bar(
                replace(pb_ctx, symbol="SPY", bar_timestamp_et=_ts("2026-06-16 10:10:00"))
            )
        )
        == 1
    )
    assert (
        sm_rs.evaluate_bar(
            replace(pb_ctx, symbol="QQQ", bar_timestamp_et=_ts("2026-06-16 10:10:00"))
        )
        == ()
    )
    sm_rs.reset_session(None)
    assert (
        len(
            sm_rs.evaluate_bar(
                replace(pb_ctx, symbol="QQQ", bar_timestamp_et=_ts("2026-06-16 10:10:00"))
            )
        )
        == 1
    )

    # Evaluating with enable_call_setup_b=False pops sym from both cooldown dicts
    assert (
        len(
            sm_rs.evaluate_bar(
                replace(pb_ctx, symbol="SPY", bar_timestamp_et=_ts("2026-06-16 10:10:00"))
            )
        )
        == 1
    )
    sm_rs.config = replace(cfg_cd_imm, enable_call_setup_b=False)
    assert "SPY" in sm_rs._vwap_pullback_last_ts
    assert "SPY" in sm_rs._vwap_pullback_fired_session
    assert "QQQ" in sm_rs._vwap_pullback_last_ts
    sm_rs.evaluate_bar(replace(pb_ctx, symbol="SPY", bar_timestamp_et=_ts("2026-06-16 10:15:00")))
    assert "SPY" not in sm_rs._vwap_pullback_last_ts
    assert "SPY" not in sm_rs._vwap_pullback_fired_session
    assert "QQQ" in sm_rs._vwap_pullback_last_ts
    assert "QQQ" in sm_rs._vwap_pullback_fired_session


def test_wave8b_m4_put_setup_b_retest_dryup_and_call_setup_a_hammer() -> None:
    """M4: PUT_SETUP_B retest dry-up disjuncts + CALL_SETUP_A sweep RVOL & stopping hammer."""
    # Part A: PUT_SETUP_B retest volume dry-up (Phase 1 break_rvol=1.80)
    cfg_pb = Layer2Config(
        enable_put_setup_a=False,
        enable_put_setup_b=True,
        enable_call_setup_a=False,
        enable_call_setup_b=False,
        put_setup_b_require_retest_volume_dryup=True,
    )
    break_ctx = _w8b_closed_bar_ctx(
        ts="2026-06-16 10:00:00",
        open_5m=100.10,
        high_5m=100.15,
        low_5m=99.60,
        close_5m=99.70,
        prev_close_5m=100.20,
        rvol_5m=1.80,
        intraday_vwap=100.50,
        vwap_plus2=102.0,
        vwap_minus2=98.0,
        pdl=100.0,
    )
    retest_ctx = _w8b_closed_bar_ctx(
        ts="2026-06-16 10:05:00",
        open_5m=99.90,
        high_5m=99.95,
        low_5m=99.65,
        close_5m=99.75,
        prev_close_5m=99.70,
        intraday_vwap=100.50,
        vwap_plus2=102.0,
        vwap_minus2=98.0,
        pdl=100.0,
    )
    approach_ctx = _w8b_closed_bar_ctx(
        ts="2026-06-16 10:05:00",
        open_5m=99.72,
        high_5m=99.75,
        low_5m=99.60,
        close_5m=99.68,
        prev_close_5m=99.70,
        intraday_vwap=100.50,
        vwap_plus2=102.0,
        vwap_minus2=98.0,
        pdl=100.0,
    )
    retest_bar2_ctx = replace(retest_ctx, bar_timestamp_et=_ts("2026-06-16 10:10:00"))

    # bars_elapsed == 1 fires even when prev_rvol_5m == break_rvol and rvol > break_rvol
    sm_imm = SetupStateMachine(cfg_pb)
    assert sm_imm.evaluate_bar(break_ctx) == ()
    assert sm_imm._pending_breakdowns[("SPY", "PDL")].break_rvol == pytest.approx(1.80)
    sigs_imm = sm_imm.evaluate_bar(replace(retest_ctx, prev_rvol_5m=1.80, rvol_5m=2.00))
    assert len(sigs_imm) == 1
    assert sigs_imm[0].setup_type == "PUT_SETUP_B"

    # bars_elapsed >= 2 checks min_approach_rvol < break_rvol
    for approach_rvol, retest_rvol, should_fire in (
        (1.20, 2.00, True),  # dry approach lets high-vol bar-2 rejection fire
        (1.80, 1.20, False),  # exact equality fails
        (2.00, 1.20, False),  # elevated approach rejects dry bar-2 rejection
    ):
        sm = SetupStateMachine(cfg_pb)
        assert sm.evaluate_bar(break_ctx) == ()
        assert sm.evaluate_bar(replace(approach_ctx, rvol_5m=approach_rvol)) == ()
        assert sm._pending_breakdowns[("SPY", "PDL")].min_approach_rvol == pytest.approx(
            approach_rvol
        )
        sigs = sm.evaluate_bar(
            replace(retest_bar2_ctx, prev_rvol_5m=approach_rvol, rvol_5m=retest_rvol)
        )
        if should_fire:
            assert len(sigs) == 1
            assert sigs[0].setup_type == "PUT_SETUP_B"
        else:
            assert sigs == ()

    # NaN break_rvol still rejects on bars_elapsed == 1
    sm_nan = SetupStateMachine(cfg_pb)
    sm_nan._pending_breakdowns[("SPY", "PDL")] = _PendingBreakdown(
        level_name="PDL", level_price=100.0, bars_elapsed=0, break_rvol=float("nan")
    )
    assert sm_nan.evaluate_bar(replace(retest_ctx, prev_rvol_5m=1.0, rvol_5m=1.0)) == ()

    # Part B: CALL_SETUP_A sweep_min_rvol=1.30
    cfg_sw = Layer2Config(
        enable_put_setup_a=False,
        enable_put_setup_b=False,
        enable_call_setup_a=True,
        enable_call_setup_b=False,
        call_setup_a_sweep_min_rvol=1.30,
    )
    sweep_ctx = _w8b_closed_bar_ctx(
        ts="2026-06-16 10:00:00",
        open_5m=100.05,
        high_5m=100.10,
        low_5m=99.80,
        close_5m=99.90,
        intraday_vwap=100.20,
        vwap_plus2=102.0,
        vwap_minus2=98.0,
        pdl=100.0,
        paired_spot=501.0,
        paired_vwap=500.0,
        vix_close=15.0,
        vix_vwap=16.0,
        tick_close=500.0,
    )
    reclaim_ctx = replace(
        sweep_ctx,
        bar_timestamp_et=_ts("2026-06-16 10:05:00"),
        open_5m=99.95,
        high_5m=100.50,
        low_5m=99.90,
        close_5m=100.40,
        rvol_5m=1.25,
    )
    for bad_sw_rvol in (1.29, float("nan")):
        sm_sw = SetupStateMachine(cfg_sw)
        assert sm_sw.evaluate_bar(replace(sweep_ctx, rvol_5m=bad_sw_rvol)) == ()
        assert ("SPY", "PDL") not in sm_sw._recent_sweeps
    sm_sw_ok = SetupStateMachine(cfg_sw)
    assert sm_sw_ok.evaluate_bar(replace(sweep_ctx, rvol_5m=1.30)) == ()
    assert ("SPY", "PDL") in sm_sw_ok._recent_sweeps
    rec_sigs = sm_sw_ok.evaluate_bar(reclaim_ctx)
    assert len(rec_sigs) == 1
    assert rec_sigs[0].setup_type == "CALL_SETUP_A"

    # Stopping hammer (6 orthogonal guards + invalidation formula + sweep pop)
    cfg_hm = replace(
        cfg_sw,
        enable_call_setup_a_stopping_hammer=True,
        call_setup_a_hammer_min_lower_wick=0.55,
        call_setup_a_hammer_min_clv=0.65,
        call_setup_a_hammer_min_rvol=1.50,
        rvol_reclaim_min=5.0,
    )
    hm_ctx = _w8b_closed_bar_ctx(
        ts="2026-06-16 10:10:00",
        open_5m=100.15,
        high_5m=100.30,
        low_5m=99.80,
        close_5m=100.25,
        intraday_vwap=100.10,
        vwap_plus2=102.0,
        vwap_minus2=98.0,
        pdl=100.0,
        paired_spot=501.0,
        paired_vwap=500.0,
        vix_close=15.0,
        vix_vwap=16.0,
        tick_close=500.0,
        lower_wick_ratio_5m=0.55,
        clv_5m=0.65,
        rvol_5m=1.50,
    )
    sm_hm = SetupStateMachine(cfg_hm)
    sm_hm._recent_sweeps[("SPY", "PDL")] = _RecentSweep(
        level_name="PDL", level_price=100.0, bars_elapsed=0
    )
    hm_sigs = sm_hm.evaluate_bar(hm_ctx)
    assert len(hm_sigs) == 1
    assert hm_sigs[0].setup_type == "CALL_SETUP_A"
    assert hm_sigs[0].chart_invalidation_level == pytest.approx(
        max(100.0 - sm_hm._stop_buffer("PDL", 100.25), 100.10)
    )
    assert ("SPY", "PDL") not in sm_hm._recent_sweeps

    # Also verify invalidation when pdl - stop_buffer > intraday_vwap
    hm_sigs_lvl = SetupStateMachine(cfg_hm).evaluate_bar(replace(hm_ctx, intraday_vwap=98.50))
    assert len(hm_sigs_lvl) == 1
    assert hm_sigs_lvl[0].chart_invalidation_level == pytest.approx(
        100.0 - sm_hm._stop_buffer("PDL", 100.25)
    )

    # Flip all 6 hammer guards one by one
    bad_hm_overrides: list[dict[str, Any]] = [
        {"low_5m": 100.00},
        {"close_5m": 100.00, "intraday_vwap": 99.90},
        {"close_5m": 100.10, "primary_reclaim_pivot": 99.0},
        {"intraday_vwap": float("nan"), "primary_reclaim_pivot": 99.0},
        {"lower_wick_ratio_5m": 0.54},
        {"lower_wick_ratio_5m": None},
        {"lower_wick_ratio_5m": float("nan")},
        {"clv_5m": 0.64},
        {"clv_5m": None},
        {"clv_5m": float("nan")},
        {"rvol_5m": 1.49},
        {"rvol_5m": float("nan")},
    ]
    for ov in bad_hm_overrides:
        assert SetupStateMachine(cfg_hm).evaluate_bar(replace(hm_ctx, **ov)) == ()


def test_wave8b_m5_vpa_climax_lock_anomaly_scratch_runner_lock_ceiling_and_precedence() -> None:
    """M5: Climax lock, anomaly scratch, RUNNER_LOCK ceiling, precedence & runner replay."""
    entry_ts = _ts("2026-06-16 10:00:00")
    eval_ts = _ts("2026-06-16 10:15:00")
    exp_d = date(2026, 6, 17)

    def _mk_pos(
        *,
        direction: str = "PUT",
        short_strike: float | None = None,
        entry_structure: str | None = "long_option",
        initial_contracts: int = 2,
        remaining_contracts: int = 1,
        t1_done: bool = True,
        breakeven_stop_active: bool = False,
        profit_ratchet_active: bool = False,
        runner_lock_active: bool = False,
        locked_short_credit_per_share: float = 0.0,
        chart_invalidation_level: float = 110.0,
        max_hold_minutes: int | None = 360,
        dte_trading_at_entry: int = 1,
    ) -> OpenOptionPosition:
        right: OptionRight = "P" if direction == "PUT" else "C"
        return OpenOptionPosition(
            trade_id="T_W8B",
            symbol="SPY",
            vehicle="SPY",
            direction=cast(Any, direction),
            entry_timestamp_et=entry_ts,
            dte_at_entry=1,
            right=right,
            long_strike=100.0,
            short_strike=short_strike,
            expiration=exp_d,
            entry_fill_price=1.00,
            initial_contracts=initial_contracts,
            remaining_contracts=remaining_contracts,
            chart_invalidation_level=chart_invalidation_level,
            t1_price=98.0 if direction == "PUT" else 102.0,
            t2_price=96.0 if direction == "PUT" else 104.0,
            t1_done=t1_done,
            breakeven_stop_active=breakeven_stop_active,
            profit_ratchet_active=profit_ratchet_active,
            runner_lock_active=runner_lock_active,
            locked_short_credit_per_share=locked_short_credit_per_share,
            max_hold_minutes=max_hold_minutes,
            dte_trading_at_entry=dte_trading_at_entry,
            entry_structure=cast(Any, entry_structure),
        )

    cfg_vpa = RiskLimitsConfig(
        enable_vpa_climax_profit_lock=True,
        vpa_climax_min_gain_pct=0.28,
        vpa_climax_min_rvol=1.60,
        vpa_climax_reversal_wick_min=0.50,
        vpa_climax_stall_max_spread_ratio=0.65,
        enable_vpa_anomaly_scratch=True,
        vpa_scratch_max_elapsed_minutes=20.0,
        vpa_scratch_min_loss_pct=-0.06,
        vpa_scratch_min_rvol=1.50,
        stop_marketable_limit_offset=0.02,
    )

    # 4 VPA_CLIMAX_PROFIT_LOCK direction x branch paths
    climax_cases: list[tuple[str, dict[str, Any]]] = [
        (
            "PUT",
            {
                "bar_5m_lower_wick_ratio": 0.50,
                "bar_5m_clv": 0.60,
                "bar_5m_spread_ratio": 0.90,
                "bar_5m_open": 100.0,
                "spot_5m_close": 99.9,
            },
        ),
        (
            "PUT",
            {
                "bar_5m_lower_wick_ratio": 0.20,
                "bar_5m_clv": 0.50,
                "bar_5m_spread_ratio": 0.65,
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.1,
            },
        ),
        (
            "CALL",
            {
                "bar_5m_upper_wick_ratio": 0.50,
                "bar_5m_clv": 0.40,
                "bar_5m_spread_ratio": 0.90,
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.1,
            },
        ),
        (
            "CALL",
            {
                "bar_5m_upper_wick_ratio": 0.20,
                "bar_5m_clv": 0.50,
                "bar_5m_spread_ratio": 0.65,
                "bar_5m_open": 100.0,
                "spot_5m_close": 99.9,
            },
        ),
    ]
    for direction, kw in climax_cases:
        inv = 110.0 if direction == "PUT" else 90.0
        dec = evaluate_three_layer_stops(
            _mk_pos(direction=direction, chart_invalidation_level=inv),
            as_of_et=eval_ts,
            current_mark_mid=1.35,
            current_bid=1.33,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_rvol=1.60,
            **kw,
        )
        assert dec.triggered is True
        assert dec.layer == "VPA_CLIMAX_PROFIT_LOCK"
        assert dec.is_full_stop is False
        assert dec.exit_limit_price == pytest.approx(1.31)

    # Climax sub-guard failures (including spot == open NOT triggering stall)
    climax_fail_cases: list[tuple[str, dict[str, Any]]] = [
        ("PUT", {"bar_5m_lower_wick_ratio": 0.49, "bar_5m_clv": 0.60, "bar_5m_spread_ratio": 0.9}),
        ("PUT", {"bar_5m_lower_wick_ratio": 0.55, "bar_5m_clv": 0.59, "bar_5m_spread_ratio": 0.9}),
        (
            "PUT",
            {
                "bar_5m_lower_wick_ratio": 0.2,
                "bar_5m_clv": 0.5,
                "bar_5m_spread_ratio": 0.66,
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.1,
            },
        ),
        (
            "PUT",
            {
                "bar_5m_lower_wick_ratio": 0.2,
                "bar_5m_clv": 0.5,
                "bar_5m_spread_ratio": 0.5,
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.0,
            },
        ),
        ("CALL", {"bar_5m_upper_wick_ratio": 0.49, "bar_5m_clv": 0.40, "bar_5m_spread_ratio": 0.9}),
        ("CALL", {"bar_5m_upper_wick_ratio": 0.55, "bar_5m_clv": 0.41, "bar_5m_spread_ratio": 0.9}),
        (
            "CALL",
            {
                "bar_5m_upper_wick_ratio": 0.2,
                "bar_5m_clv": 0.5,
                "bar_5m_spread_ratio": 0.66,
                "bar_5m_open": 100.0,
                "spot_5m_close": 99.9,
            },
        ),
        (
            "CALL",
            {
                "bar_5m_upper_wick_ratio": 0.2,
                "bar_5m_clv": 0.5,
                "bar_5m_spread_ratio": 0.5,
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.0,
            },
        ),
    ]
    for direction, kw in climax_fail_cases:
        inv = 110.0 if direction == "PUT" else 90.0
        dec = evaluate_three_layer_stops(
            _mk_pos(direction=direction, chart_invalidation_level=inv),
            as_of_et=eval_ts,
            current_mark_mid=1.35,
            current_bid=1.33,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_rvol=1.60,
            **kw,
        )
        assert dec.layer == "NONE"

    # Sub-threshold / missing RVOL & exact gain-boundary checks on VPA_CLIMAX_PROFIT_LOCK
    for direction in ("PUT", "CALL"):
        inv = 110.0 if direction == "PUT" else 90.0
        valid_climax_wick_kw: dict[str, Any] = (
            {
                "bar_5m_lower_wick_ratio": 0.50,
                "bar_5m_clv": 0.60,
                "bar_5m_spread_ratio": 0.90,
                "bar_5m_open": 100.0,
                "spot_5m_close": 99.9,
            }
            if direction == "PUT"
            else {
                "bar_5m_upper_wick_ratio": 0.50,
                "bar_5m_clv": 0.40,
                "bar_5m_spread_ratio": 0.90,
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.1,
            }
        )
        for bad_rvol in (1.59, None, float("nan")):
            assert (
                evaluate_three_layer_stops(
                    _mk_pos(direction=direction, chart_invalidation_level=inv),
                    as_of_et=eval_ts,
                    current_mark_mid=1.35,
                    current_bid=1.33,
                    is_5m_bar_close=True,
                    config=cfg_vpa,
                    bar_5m_rvol=bad_rvol,
                    **valid_climax_wick_kw,
                ).layer
                == "NONE"
            )
        assert (
            evaluate_three_layer_stops(
                _mk_pos(direction=direction, chart_invalidation_level=inv),
                as_of_et=eval_ts,
                current_mark_mid=1.28,
                current_bid=1.26,
                is_5m_bar_close=True,
                config=cfg_vpa,
                bar_5m_rvol=1.60,
                **valid_climax_wick_kw,
            ).layer
            == "VPA_CLIMAX_PROFIT_LOCK"
        )
        assert (
            evaluate_three_layer_stops(
                _mk_pos(direction=direction, chart_invalidation_level=inv),
                as_of_et=eval_ts,
                current_mark_mid=1.27,
                current_bid=1.25,
                is_5m_bar_close=True,
                config=cfg_vpa,
                bar_5m_rvol=1.60,
                **valid_climax_wick_kw,
            ).layer
            == "NONE"
        )

    # RUNNER_LOCK ceiling guard (single-leg PUT 0.60, CALL 0.45; debit spread still fires)
    for direction, below_m, at_m in (("PUT", 1.59, 1.60), ("CALL", 1.44, 1.45)):
        inv = 110.0 if direction == "PUT" else 90.0
        kw_rl: dict[str, Any] = (
            {"bar_5m_lower_wick_ratio": 0.55, "bar_5m_clv": 0.65}
            if direction == "PUT"
            else {"bar_5m_upper_wick_ratio": 0.55, "bar_5m_clv": 0.35}
        )
        d_below = evaluate_three_layer_stops(
            _mk_pos(direction=direction, chart_invalidation_level=inv),
            as_of_et=eval_ts,
            current_mark_mid=below_m,
            current_bid=below_m - 0.02,
            spot_5m_close=100.0,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_rvol=1.80,
            **kw_rl,
        )
        d_at = evaluate_three_layer_stops(
            _mk_pos(direction=direction, chart_invalidation_level=inv),
            as_of_et=eval_ts,
            current_mark_mid=at_m,
            current_bid=at_m - 0.02,
            spot_5m_close=100.0,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_rvol=1.80,
            **kw_rl,
        )
        assert d_below.layer == "VPA_CLIMAX_PROFIT_LOCK"
        assert d_at.layer == "NONE"

    for direction in ("PUT", "CALL"):
        inv = 110.0 if direction == "PUT" else 90.0
        kw_ds: dict[str, Any] = (
            {"bar_5m_lower_wick_ratio": 0.55, "bar_5m_clv": 0.65}
            if direction == "PUT"
            else {"bar_5m_upper_wick_ratio": 0.55, "bar_5m_clv": 0.35}
        )
        d_ds = evaluate_three_layer_stops(
            _mk_pos(
                direction=direction,
                short_strike=95.0 if direction == "PUT" else 105.0,
                entry_structure="debit_spread",
                runner_lock_active=False,
                chart_invalidation_level=inv,
            ),
            as_of_et=eval_ts,
            current_mark_mid=1.65,
            current_bid=1.63,
            spot_5m_close=100.0,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_rvol=1.80,
            **kw_ds,
        )
        assert d_ds.layer == "VPA_CLIMAX_PROFIT_LOCK"

    # 4 VPA_ANOMALY_SCRATCH direction x branch paths
    scratch_cases: list[tuple[str, dict[str, Any]]] = [
        (
            "PUT",
            {
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.2,
                "bar_5m_clv": 0.70,
                "bar_5m_lower_wick_ratio": 0.45,
                "bar_5m_rvol": 1.50,
                "prev_5m_rvol": 1.50,
            },
        ),
        (
            "PUT",
            {
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.2,
                "bar_5m_clv": 0.70,
                "bar_5m_lower_wick_ratio": 0.20,
                "bar_5m_rvol": 1.51,
                "prev_5m_rvol": 1.50,
            },
        ),
        (
            "CALL",
            {
                "bar_5m_open": 100.0,
                "spot_5m_close": 99.8,
                "bar_5m_clv": 0.30,
                "bar_5m_upper_wick_ratio": 0.45,
                "bar_5m_rvol": 1.50,
                "prev_5m_rvol": 1.50,
            },
        ),
        (
            "CALL",
            {
                "bar_5m_open": 100.0,
                "spot_5m_close": 99.8,
                "bar_5m_clv": 0.30,
                "bar_5m_upper_wick_ratio": 0.20,
                "bar_5m_rvol": 1.51,
                "prev_5m_rvol": 1.50,
            },
        ),
    ]
    for direction, kw in scratch_cases:
        inv = 110.0 if direction == "PUT" else 90.0
        dec = evaluate_three_layer_stops(
            _mk_pos(direction=direction, t1_done=False, chart_invalidation_level=inv),
            as_of_et=eval_ts,
            current_mark_mid=0.92,
            current_bid=0.90,
            is_5m_bar_close=True,
            config=cfg_vpa,
            **kw,
        )
        assert dec.triggered is True
        assert dec.layer == "VPA_ANOMALY_SCRATCH"
        assert dec.is_full_stop is False
        assert dec.exit_limit_price == pytest.approx(0.88)

    # Anomaly scratch sub-guard failures
    scratch_fails: list[tuple[str, dict[str, Any]]] = [
        (
            "PUT",
            {
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.0,
                "bar_5m_clv": 0.75,
                "bar_5m_lower_wick_ratio": 0.50,
                "bar_5m_rvol": 1.8,
                "prev_5m_rvol": 1.0,
            },
        ),
        (
            "PUT",
            {
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.2,
                "bar_5m_clv": 0.69,
                "bar_5m_lower_wick_ratio": 0.50,
                "bar_5m_rvol": 1.8,
                "prev_5m_rvol": 1.0,
            },
        ),
        (
            "PUT",
            {
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.2,
                "bar_5m_clv": 0.75,
                "bar_5m_lower_wick_ratio": 0.44,
                "bar_5m_rvol": 1.50,
                "prev_5m_rvol": 1.50,
            },
        ),
        (
            "PUT",
            {
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.2,
                "bar_5m_clv": 0.75,
                "bar_5m_lower_wick_ratio": 0.44,
                "bar_5m_rvol": 1.50,
                "prev_5m_rvol": None,
            },
        ),
        (
            "CALL",
            {
                "bar_5m_open": 100.0,
                "spot_5m_close": 99.8,
                "bar_5m_clv": 0.31,
                "bar_5m_upper_wick_ratio": 0.50,
                "bar_5m_rvol": 1.8,
                "prev_5m_rvol": 1.0,
            },
        ),
        (
            "CALL",
            {
                "bar_5m_open": 100.0,
                "spot_5m_close": 99.8,
                "bar_5m_clv": 0.25,
                "bar_5m_upper_wick_ratio": 0.44,
                "bar_5m_rvol": 1.50,
                "prev_5m_rvol": 1.50,
            },
        ),
        (
            "CALL",
            {
                "bar_5m_open": 100.0,
                "spot_5m_close": 99.8,
                "bar_5m_clv": 0.25,
                "bar_5m_upper_wick_ratio": 0.44,
                "bar_5m_rvol": 1.50,
                "prev_5m_rvol": None,
            },
        ),
    ]
    for direction, kw in scratch_fails:
        inv = 110.0 if direction == "PUT" else 90.0
        dec = evaluate_three_layer_stops(
            _mk_pos(direction=direction, t1_done=False, chart_invalidation_level=inv),
            as_of_et=eval_ts,
            current_mark_mid=0.92,
            current_bid=0.90,
            is_5m_bar_close=True,
            config=cfg_vpa,
            **kw,
        )
        assert dec.layer == "NONE"

    # Sub-threshold / missing RVOL & exact time/loss-boundary checks on VPA_ANOMALY_SCRATCH
    for direction in ("PUT", "CALL"):
        inv = 110.0 if direction == "PUT" else 90.0
        valid_scratch_wick_kw: dict[str, Any] = (
            {
                "bar_5m_open": 100.0,
                "spot_5m_close": 100.2,
                "bar_5m_clv": 0.70,
                "bar_5m_lower_wick_ratio": 0.45,
                "prev_5m_rvol": 1.50,
            }
            if direction == "PUT"
            else {
                "bar_5m_open": 100.0,
                "spot_5m_close": 99.8,
                "bar_5m_clv": 0.30,
                "bar_5m_upper_wick_ratio": 0.45,
                "prev_5m_rvol": 1.50,
            }
        )
        for bad_rvol in (1.49, None, float("nan")):
            assert (
                evaluate_three_layer_stops(
                    _mk_pos(direction=direction, t1_done=False, chart_invalidation_level=inv),
                    as_of_et=eval_ts,
                    current_mark_mid=0.92,
                    current_bid=0.90,
                    is_5m_bar_close=True,
                    config=cfg_vpa,
                    bar_5m_rvol=bad_rvol,
                    **valid_scratch_wick_kw,
                ).layer
                == "NONE"
            )
        assert (
            evaluate_three_layer_stops(
                _mk_pos(direction=direction, t1_done=False, chart_invalidation_level=inv),
                as_of_et=_ts("2026-06-16 10:20:00"),
                current_mark_mid=0.94,
                current_bid=0.92,
                is_5m_bar_close=True,
                config=cfg_vpa,
                bar_5m_rvol=1.50,
                **valid_scratch_wick_kw,
            ).layer
            == "VPA_ANOMALY_SCRATCH"
        )
        assert (
            evaluate_three_layer_stops(
                _mk_pos(direction=direction, t1_done=False, chart_invalidation_level=inv),
                as_of_et=_ts("2026-06-16 10:21:00"),
                current_mark_mid=0.94,
                current_bid=0.92,
                is_5m_bar_close=True,
                config=cfg_vpa,
                bar_5m_rvol=1.50,
                **valid_scratch_wick_kw,
            ).layer
            == "NONE"
        )

    # Precedence: hard/BE/ratchet/chart/daily_trend win over VPA; VPA wins over EOD/time/max_hold
    assert (
        evaluate_three_layer_stops(
            _mk_pos(t1_done=False),
            as_of_et=eval_ts,
            current_mark_mid=0.70,
            current_bid=0.68,
            spot_5m_close=100.2,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_open=100.0,
            bar_5m_clv=0.80,
            bar_5m_lower_wick_ratio=0.55,
            bar_5m_rvol=2.0,
        ).layer
        == "HARD_PREMIUM_STOP"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(t1_done=False, breakeven_stop_active=True),
            as_of_et=eval_ts,
            current_mark_mid=0.92,
            current_bid=0.90,
            spot_5m_close=100.2,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_open=100.0,
            bar_5m_clv=0.80,
            bar_5m_lower_wick_ratio=0.55,
            bar_5m_rvol=2.0,
        ).layer
        == "BREAKEVEN_STOP"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(initial_contracts=1, t1_done=True, profit_ratchet_active=True),
            as_of_et=eval_ts,
            current_mark_mid=1.28,
            current_bid=1.26,
            spot_5m_close=100.2,
            is_5m_bar_close=True,
            config=replace(
                cfg_vpa,
                single_contract_ratchet_arm_pct=0.40,
                single_contract_ratchet_floor_pct=0.30,
            ),
            bar_5m_open=100.0,
            bar_5m_clv=0.80,
            bar_5m_lower_wick_ratio=0.55,
            bar_5m_rvol=2.0,
        ).layer
        == "PROFIT_RATCHET_STOP"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(t1_done=True, chart_invalidation_level=99.0),
            as_of_et=eval_ts,
            current_mark_mid=1.35,
            current_bid=1.33,
            spot_5m_close=100.0,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_lower_wick_ratio=0.55,
            bar_5m_clv=0.65,
            bar_5m_rvol=2.0,
        ).layer
        == "CHART_STOP"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(
                direction="CALL",
                short_strike=105.0,
                entry_structure="debit_spread",
                dte_trading_at_entry=5,
                chart_invalidation_level=90.0,
                t1_done=True,
            ),
            as_of_et=_ts("2026-06-17 10:00:00"),
            current_mark_mid=1.35,
            current_bid=1.33,
            spot_5m_close=100.0,
            is_5m_bar_close=True,
            config=replace(cfg_vpa, exit_spreads_on_bull_trend_loss=True),
            effective_daily_bias="BEARISH",
            bar_5m_upper_wick_ratio=0.55,
            bar_5m_clv=0.35,
            bar_5m_rvol=2.0,
        ).layer
        == "DAILY_TREND_STOP"
    )
    # VPA wins over EOD_UNLOCKED_FLATTEN, TIME_STOP, and MAX_HOLD_FLATTEN
    assert (
        evaluate_three_layer_stops(
            _mk_pos(t1_done=True, max_hold_minutes=5),
            as_of_et=_ts("2026-06-16 15:50:00"),
            current_mark_mid=1.35,
            current_bid=1.33,
            spot_5m_close=100.0,
            is_5m_bar_close=True,
            config=replace(cfg_vpa, eod_unlocked_flatten_mode="ALL"),
            bar_5m_lower_wick_ratio=0.55,
            bar_5m_clv=0.65,
            bar_5m_rvol=2.0,
        ).layer
        == "VPA_CLIMAX_PROFIT_LOCK"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(t1_done=False, max_hold_minutes=5),
            as_of_et=eval_ts,
            current_mark_mid=0.92,
            current_bid=0.90,
            spot_5m_close=100.2,
            is_5m_bar_close=True,
            config=replace(cfg_vpa, put_time_stop_minutes=5.0, put_time_stop_mfe_min_pct=0.50),
            bar_5m_open=100.0,
            bar_5m_clv=0.80,
            bar_5m_lower_wick_ratio=0.55,
            bar_5m_rvol=2.0,
        ).layer
        == "VPA_ANOMALY_SCRATCH"
    )

    # Negative scope guards
    assert (
        evaluate_three_layer_stops(
            _mk_pos(t1_done=True),
            as_of_et=eval_ts,
            current_mark_mid=1.35,
            current_bid=1.33,
            spot_5m_close=100.0,
            is_5m_bar_close=False,
            config=cfg_vpa,
            bar_5m_lower_wick_ratio=0.60,
            bar_5m_clv=0.70,
            bar_5m_rvol=2.0,
        ).layer
        == "NONE"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(t1_done=True),
            as_of_et=entry_ts,
            current_mark_mid=1.35,
            current_bid=1.33,
            spot_5m_close=100.0,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_lower_wick_ratio=0.60,
            bar_5m_clv=0.70,
            bar_5m_rvol=2.0,
        ).layer
        == "NONE"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(entry_structure="credit_spread", short_strike=95.0, t1_done=True),
            as_of_et=eval_ts,
            current_mark_mid=0.50,
            current_bid=0.48,
            spot_5m_close=100.0,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_lower_wick_ratio=0.60,
            bar_5m_clv=0.70,
            bar_5m_rvol=2.0,
        ).layer
        == "NONE"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(
                t1_done=True,
                short_strike=95.0,
                runner_lock_active=True,
                locked_short_credit_per_share=1.00,
            ),
            as_of_et=eval_ts,
            current_mark_mid=0.35,
            current_bid=0.33,
            spot_5m_close=100.0,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_lower_wick_ratio=0.60,
            bar_5m_clv=0.70,
            bar_5m_rvol=2.0,
        ).layer
        == "NONE"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(remaining_contracts=2, t1_done=True),
            as_of_et=eval_ts,
            current_mark_mid=1.35,
            current_bid=1.33,
            spot_5m_close=100.0,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_lower_wick_ratio=0.60,
            bar_5m_clv=0.70,
            bar_5m_rvol=2.0,
        ).layer
        == "NONE"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(remaining_contracts=1, t1_done=False),
            as_of_et=eval_ts,
            current_mark_mid=1.35,
            current_bid=1.33,
            spot_5m_close=100.0,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_lower_wick_ratio=0.60,
            bar_5m_clv=0.70,
            bar_5m_rvol=2.0,
        ).layer
        == "NONE"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(t1_done=True),
            as_of_et=eval_ts,
            current_mark_mid=0.92,
            current_bid=0.90,
            spot_5m_close=100.2,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_open=100.0,
            bar_5m_clv=0.80,
            bar_5m_lower_wick_ratio=0.55,
            bar_5m_rvol=2.0,
        ).layer
        == "NONE"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(t1_done=False),
            as_of_et=_ts("2026-06-16 10:25:00"),
            current_mark_mid=0.92,
            current_bid=0.90,
            spot_5m_close=100.2,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_open=100.0,
            bar_5m_clv=0.80,
            bar_5m_lower_wick_ratio=0.55,
            bar_5m_rvol=2.0,
        ).layer
        == "NONE"
    )
    assert (
        evaluate_three_layer_stops(
            _mk_pos(t1_done=False),
            as_of_et=eval_ts,
            current_mark_mid=0.95,
            current_bid=0.93,
            spot_5m_close=100.2,
            is_5m_bar_close=True,
            config=cfg_vpa,
            bar_5m_open=100.0,
            bar_5m_clv=0.80,
            bar_5m_lower_wick_ratio=0.55,
            bar_5m_rvol=2.0,
        ).layer
        == "NONE"
    )

    # End-to-end InstitutionalShortDteRunner replay for all 3 exits + 34-col schema check
    assert len(fields(TradeTelemetryRecord)) == 34
    r_days = [date(2026, 6, 15), date(2026, 6, 16), date(2026, 6, 17)]
    exp_r = date(2026, 6, 19)

    def _run_vpa_scenario(scenario: str) -> list[TradeTelemetryRecord]:
        spy = _make_rth_bars(r_days, base_price=600.0, step_per_bar=0.0, volume=100_000.0)
        qqq = _make_rth_bars(r_days, base_price=500.0, step_per_bar=0.0, volume=100_000.0)
        vix = _make_rth_bars(r_days, base_price=18.0, step_per_bar=0.0, volume=0.0)
        is_put = scenario == "put_climax_wick"
        d3 = r_days[2]
        ts_orb1 = _ts("2026-06-17 09:30:00")
        ts_orb2 = _ts("2026-06-17 09:35:00")
        ts_orb3 = _ts("2026-06-17 09:40:00")
        ts_sig = _ts("2026-06-17 09:45:00")
        ts_m1 = _ts("2026-06-17 09:50:00")
        ts_m2 = _ts("2026-06-17 09:55:00")

        if is_put:
            # Ensure put alignment gate passes on 2026-06-17: VIX > VIX VWAP, QQQ < QQQ VWAP
            vix.loc[ts_orb1, ["open", "high", "low", "close"]] = [17.0, 17.2, 16.8, 17.0]
            qqq.loc[ts_orb1, ["open", "high", "low", "close"]] = [500.0, 500.2, 499.8, 500.0]
            for hh, mm in ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0), (10, 5), (10, 10)):
                ts_k = to_et_timestamp(datetime.combine(d3, time(hh, mm, 0)))
                vix.loc[ts_k, ["open", "high", "low", "close"]] = [19.0, 19.1, 18.9, 19.0]
                qqq.loc[ts_k, ["open", "high", "low", "close"]] = [499.0, 499.2, 498.5, 498.6]
            # Signal bar 09:45 (closes 09:50): PUT_SETUP_A lower-high rejection at VWAP
            spy.loc[ts_orb1, ["open", "high", "low", "close"]] = [600.0, 600.5, 599.5, 600.1]
            spy.loc[ts_orb2, ["open", "high", "low", "close"]] = [600.0, 600.5, 599.5, 600.1]
            spy.loc[ts_orb3, ["open", "high", "low", "close"]] = [600.0, 600.4, 599.5, 600.1]
            spy.loc[ts_sig, ["open", "high", "low", "close", "volume"]] = [
                599.9, 600.0, 598.6, 598.8, 200_000.0
            ]
            # 09:50 (close 09:55) arms T1_BE (+0.30); 09:55 triggers lower-wick climax lock
            spy.loc[ts_m1, ["open", "high", "low", "close", "volume"]] = [
                598.8, 599.0, 598.3, 598.5, 100_000.0
            ]
            spy.loc[ts_m2, ["open", "high", "low", "close", "volume"]] = [
                599.10, 599.30, 597.80, 599.00, 220_000.0
            ]
        else:
            # Ensure call alignment gate passes on 2026-06-17: VIX < VIX VWAP, QQQ > VWAP
            vix.loc[ts_orb1, ["open", "high", "low", "close"]] = [19.0, 19.2, 18.8, 19.0]
            for hh, mm in ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0), (10, 5), (10, 10)):
                ts_k = to_et_timestamp(datetime.combine(d3, time(hh, mm, 0)))
                vix.loc[ts_k, ["open", "high", "low", "close"]] = [17.0, 17.1, 16.9, 17.0]
                qqq.loc[ts_k, ["open", "high", "low", "close"]] = [501.0, 501.5, 500.8, 501.4]
            # Signal bar 09:45 (closes 09:50): CALL_SETUP_B VWAP pullback
            spy.loc[ts_orb1, ["open", "high", "low", "close"]] = [600.0, 600.5, 599.2, 600.0]
            spy.loc[ts_orb2, ["open", "high", "low", "close"]] = [600.0, 600.5, 599.5, 600.0]
            spy.loc[ts_orb3, ["open", "high", "low", "close"]] = [600.0, 600.4, 599.5, 600.0]
            spy.loc[ts_sig, ["open", "high", "low", "close", "volume"]] = [
                600.1, 601.5, 600.0, 601.2, 200_000.0
            ]
            if scenario == "climax":
                # 09:50 (close 09:55) arms T1_BE (+0.30); 09:55 (close 10:00) triggers climax lock
                spy.loc[ts_m1, ["open", "high", "low", "close", "volume"]] = [
                    601.2, 601.8, 601.1, 601.6, 100_000.0
                ]
                spy.loc[ts_m2, ["open", "high", "low", "close", "volume"]] = [
                    601.5, 602.5, 601.0, 601.2, 220_000.0
                ]
            elif scenario == "climax_stall":
                # 09:50 arms T1_BE; 09:55 narrow opposing stall (spread<=0.65, upper_wick<0.50)
                spy.loc[ts_m1, ["open", "high", "low", "close", "volume"]] = [
                    601.2, 601.8, 601.1, 601.6, 100_000.0
                ]
                spy.loc[ts_m2, ["open", "high", "low", "close", "volume"]] = [
                    601.50, 601.52, 601.38, 601.40, 220_000.0
                ]
            elif scenario == "runner_lock":
                # 09:50 arms T1_BE (+0.30); 09:55 jumps to +0.65 -> RUNNER_LOCK beats climax lock
                spy.loc[ts_m1, ["open", "high", "low", "close", "volume"]] = [
                    601.2, 601.8, 601.1, 601.6, 100_000.0
                ]
                spy.loc[ts_m2, ["open", "high", "low", "close", "volume"]] = [
                    601.5, 602.5, 601.0, 601.2, 220_000.0
                ]
            else:
                # 09:50 (close 09:55, 5m elapsed): adverse opposing bar at -0.10 -> anomaly scratch
                spy.loc[ts_m1, ["open", "high", "low", "close", "volume"]] = [
                    601.3, 601.5, 600.5, 600.6, 220_000.0
                ]

        class _VpaReplayPort:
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
                ts_q = to_et_timestamp(as_of_et)
                # Entry 09:50 -> 2.00; 09:55 -> 2.60 (climax/stall/put/rl) or 1.80 (scratch);
                # 10:00 -> 2.70 (climax/stall/put) or 3.30 (runner_lock)
                if ts_q <= _ts("2026-06-17 09:50:00"):
                    long_mid = 2.00
                    short_mid = 0.80
                elif ts_q <= _ts("2026-06-17 09:55:00"):
                    long_mid = (
                        2.60
                        if scenario in ("climax", "climax_stall", "put_climax_wick", "runner_lock")
                        else 1.80
                    )
                    short_mid = 1.10
                elif ts_q <= _ts("2026-06-17 10:00:00"):
                    long_mid = 3.30 if scenario == "runner_lock" else 2.70
                    short_mid = 2.20 if scenario == "runner_lock" else 1.20
                else:
                    long_mid = 2.00
                    short_mid = 0.80
                right_ch: OptionRight = "P" if is_put else "C"
                long_delta = -0.60 if is_put else 0.60
                short_strike_ch = 595.0 if is_put else 605.0
                short_delta = -0.30 if is_put else 0.30
                return OptionChainSnapshot(
                    as_of_et=ts_q,
                    underlying=underlying,
                    spot_price=spot_price,
                    contracts=(
                        _make_contract(
                            as_of_et=ts_q,
                            underlying=underlying,
                            spot=spot_price,
                            expiration=exp_r,
                            right=right_ch,
                            strike=600.0,
                            bid=round(long_mid - 0.01, 2),
                            ask=round(long_mid + 0.01, 2),
                            iv=0.20,
                            delta=long_delta,
                            oi=5000,
                        ),
                        _make_contract(
                            as_of_et=ts_q,
                            underlying=underlying,
                            spot=spot_price,
                            expiration=exp_r,
                            right=right_ch,
                            strike=short_strike_ch,
                            bid=round(short_mid - 0.01, 2),
                            ask=round(short_mid + 0.01, 2),
                            iv=0.20,
                            delta=short_delta,
                            oi=5000,
                        ),
                    ),
                )

        cfg_rep = InstitutionalOptionsConfig(
            account_equity=10_000.0,
            daily_trend_bias="BEARISH" if is_put else "BULLISH",
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer1=Layer1Config(
                positive_gex_sizing_mult=1.0,
                exempt_bull_trend_calls_from_positive_gex=not is_put,
            ),
            layer2=Layer2Config(
                rvol_min_periods=2,
                enable_put_setup_a=is_put,
                enable_put_setup_b=False,
                enable_call_setup_a=not is_put,
                enable_call_setup_b=not is_put,
                call_breadth_mode="CROSS_INDEX_IMPULSE",
                call_impulse_min_ret_pct=0.0001,
            ),
            layer3=Layer3Config(
                allow_high_iv_call_debit_spread=False,
                allow_high_iv_put_debit_spread=False,
            ),
            risk=RiskLimitsConfig(
                put_alloc_pct=0.025,
                put_alloc_max_pct=0.030,
                put_t1_gain_pct=0.20,
                call_alloc_pct=0.025,
                call_alloc_max_pct=0.030,
                call_t1_gain_pct=0.20,
                single_contract_t1_trail_be=True,
                enable_vpa_climax_profit_lock=True,
                vpa_climax_min_gain_pct=0.28,
                vpa_climax_min_rvol=1.60,
                vpa_climax_reversal_wick_min=0.50,
                vpa_climax_stall_max_spread_ratio=0.65,
                enable_vpa_anomaly_scratch=True,
                vpa_scratch_max_elapsed_minutes=20.0,
                vpa_scratch_min_loss_pct=-0.06,
                vpa_scratch_min_rvol=1.50,
            ),
        )
        res = InstitutionalShortDteRunner(cfg_rep, chain_port=_VpaReplayPort()).run(
            {"SPY": spy, "QQQ": qqq}, vix_5m=vix, start_date="2026-06-17"
        )
        return res.telemetry_records

    tel_climax = _run_vpa_scenario("climax")
    assert len(tel_climax) >= 1
    assert "VPA_CLIMAX_PROFIT_LOCK" in tel_climax[0].exit_reason
    assert len(tel_climax[0].to_dict()) == 34

    tel_climax_stall = _run_vpa_scenario("climax_stall")
    assert len(tel_climax_stall) >= 1
    assert "VPA_CLIMAX_PROFIT_LOCK" in tel_climax_stall[0].exit_reason
    assert len(tel_climax_stall[0].to_dict()) == 34

    tel_put_climax_wick = _run_vpa_scenario("put_climax_wick")
    assert len(tel_put_climax_wick) >= 1
    assert "VPA_CLIMAX_PROFIT_LOCK" in tel_put_climax_wick[0].exit_reason
    assert len(tel_put_climax_wick[0].to_dict()) == 34

    tel_scratch = _run_vpa_scenario("scratch")
    assert len(tel_scratch) >= 1
    assert "VPA_ANOMALY_SCRATCH" in tel_scratch[0].exit_reason
    assert len(tel_scratch[0].to_dict()) == 34

    tel_rl = _run_vpa_scenario("runner_lock")
    assert len(tel_rl) >= 1
    assert "RUNNER_LOCK" in tel_rl[0].exit_reason
    assert "VPA_CLIMAX_PROFIT_LOCK" not in tel_rl[0].exit_reason


def test_wave8b_m6_config_validation_and_legacy_backward_compat_oracle() -> None:
    """M6: Validate all 26 Wave 8B fields + canonical W8A/W8B bit-identical replay oracle."""
    bad_l2_fields: dict[str, tuple[Any, ...]] = {
        "vpa_spread_lookback_bars": (True, False, 0, -1, 1.5, "20"),
        "vpa_spread_min_periods": (True, False, 0, -1, 21, 1.5, "5"),
        "enable_put_setup_a_vpa_upthrust": (1, 0, "true", None),
        "put_setup_a_upthrust_min_upper_wick": (
            True, 0.0, -0.1, 1.01, float("nan"), float("inf"), float("-inf"), "0.5",
        ),
        "put_setup_a_upthrust_max_clv": (
            True, -0.01, 1.0, 1.5, float("nan"), float("inf"), float("-inf"), "0.35",
        ),
        "put_setup_a_upthrust_min_rvol": (
            True, -0.01, float("nan"), float("inf"), float("-inf"), "1.25",
        ),
        "call_setup_b_orb_min_clv": (
            True, 0.0, -0.1, 1.01, float("nan"), float("inf"), float("-inf"), "0.65",
        ),
        "call_setup_b_orb_min_spread_ratio": (
            True, 0.0, -0.5, float("nan"), float("inf"), float("-inf"), "0.9",
        ),
        "call_setup_b_orb_max_upper_wick": (
            True, -0.01, 1.0, 1.2, float("nan"), float("inf"), float("-inf"), "0.35",
        ),
        "call_setup_b_pullback_require_volume_dryup": (1, 0, "false", None),
        "vwap_pullback_cooldown_bars": (True, False, 0, -1, 1.5, "6"),
        "put_setup_b_require_retest_volume_dryup": (1, 0, "true", None),
        "call_setup_a_sweep_min_rvol": (
            True, -0.01, float("nan"), float("inf"), float("-inf"), "1.3",
        ),
        "enable_call_setup_a_stopping_hammer": (1, 0, "true", None),
        "call_setup_a_hammer_min_lower_wick": (
            True, 0.0, -0.1, 1.01, float("nan"), float("inf"), float("-inf"), "0.55",
        ),
        "call_setup_a_hammer_min_clv": (
            True, 0.0, -0.1, 1.01, float("nan"), float("inf"), float("-inf"), "0.65",
        ),
        "call_setup_a_hammer_min_rvol": (
            True, 0.0, -0.1, float("nan"), float("inf"), float("-inf"), "1.5",
        ),
    }
    assert len(bad_l2_fields) == 17
    for field_name, bad_vals in bad_l2_fields.items():
        for bv in bad_vals:
            payload: dict[str, Any] = (
                {"vpa_spread_lookback_bars": bv, "vpa_spread_min_periods": 1}
                if field_name == "vpa_spread_lookback_bars"
                else {field_name: bv}
            )
            with pytest.raises(ValueError, match=rf"^{field_name}\b"):
                Layer2Config(**cast(Any, payload))
            with pytest.raises(ValueError, match=rf"^{field_name}\b"):
                Layer2Config.from_dict(payload)

    bad_risk_fields: dict[str, tuple[Any, ...]] = {
        "enable_vpa_climax_profit_lock": (1, 0, "true", None),
        "vpa_climax_min_gain_pct": (
            True, 0.0, -0.1, 5.0, float("nan"), float("inf"), float("-inf"), "0.28",
        ),
        "vpa_climax_min_rvol": (
            True, 0.0, -0.5, float("nan"), float("inf"), float("-inf"), "1.6",
        ),
        "vpa_climax_reversal_wick_min": (
            True, 0.0, -0.1, 1.01, float("nan"), float("inf"), float("-inf"), "0.5",
        ),
        "vpa_climax_stall_max_spread_ratio": (
            True, 0.0, -0.1, float("nan"), float("inf"), float("-inf"), "0.65",
        ),
        "enable_vpa_anomaly_scratch": (1, 0, "false", None),
        "vpa_scratch_max_elapsed_minutes": (
            True, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), "20",
        ),
        "vpa_scratch_min_loss_pct": (
            True, -1.0, -1.5, 0.01, float("nan"), float("inf"), float("-inf"), "-0.06",
        ),
        "vpa_scratch_min_rvol": (
            True, 0.0, -0.5, float("nan"), float("inf"), float("-inf"), "1.5",
        ),
    }
    assert len(bad_risk_fields) == 9
    for field_name, bad_vals in bad_risk_fields.items():
        for bv in bad_vals:
            with pytest.raises(ValueError, match=rf"^{field_name}\b"):
                RiskLimitsConfig(**cast(Any, {field_name: bv}))
            with pytest.raises(ValueError, match=rf"^{field_name}\b"):
                RiskLimitsConfig.from_dict({field_name: bv})

    # Round-trip to_dict() / from_dict() with non-default values across all 26 fields
    non_def_cfg = InstitutionalOptionsConfig(
        layer2=Layer2Config(
            vpa_spread_lookback_bars=15,
            vpa_spread_min_periods=4,
            enable_put_setup_a_vpa_upthrust=True,
            put_setup_a_upthrust_min_upper_wick=0.55,
            put_setup_a_upthrust_max_clv=0.30,
            put_setup_a_upthrust_min_rvol=1.40,
            call_setup_b_orb_min_clv=0.68,
            call_setup_b_orb_min_spread_ratio=0.95,
            call_setup_b_orb_max_upper_wick=0.30,
            call_setup_b_pullback_require_volume_dryup=True,
            vwap_pullback_cooldown_bars=6,
            put_setup_b_require_retest_volume_dryup=True,
            call_setup_a_sweep_min_rvol=1.35,
            enable_call_setup_a_stopping_hammer=True,
            call_setup_a_hammer_min_lower_wick=0.60,
            call_setup_a_hammer_min_clv=0.70,
            call_setup_a_hammer_min_rvol=1.60,
        ),
        risk=RiskLimitsConfig(
            enable_vpa_climax_profit_lock=True,
            vpa_climax_min_gain_pct=0.32,
            vpa_climax_min_rvol=1.75,
            vpa_climax_reversal_wick_min=0.52,
            vpa_climax_stall_max_spread_ratio=0.60,
            enable_vpa_anomaly_scratch=True,
            vpa_scratch_max_elapsed_minutes=15.0,
            vpa_scratch_min_loss_pct=-0.08,
            vpa_scratch_min_rvol=1.65,
        ),
    )
    assert InstitutionalOptionsConfig.from_dict(non_def_cfg.to_dict()) == non_def_cfg

    # Canonical read-only parity: W8A_C00 == W8B_C00 and W8A_C02 == W8B_C01
    canon_cfg = InstitutionalOptionsConfig.from_json_file(
        Path("outputs/canonical_tier13_short_dte.json")
    )
    w8a_canon = build_wave8a_hypothesis_grid(canon_cfg)
    w8b_canon = build_wave8b_hypothesis_grid(canon_cfg)
    assert w8a_canon[0].config == w8b_canon[0].config
    assert w8a_canon[2].config == w8b_canon[1].config

    # Deterministic multi-trade replay where W8A_C00 emits CALL_SETUP_B that W8A_C02 suppresses
    days_m6 = [
        date(2026, 6, 15),
        date(2026, 6, 16),
        date(2026, 6, 17),
        date(2026, 6, 18),
        date(2026, 6, 19),
        date(2026, 6, 22),
    ]
    spy_m6 = _make_rth_bars(days_m6, base_price=600.0, step_per_bar=0.0, volume=100_000.0)
    qqq_m6 = _make_rth_bars(days_m6, base_price=500.0, step_per_bar=0.0, volume=100_000.0)
    vix_m6 = _make_rth_bars(days_m6, base_price=22.0, step_per_bar=0.0, volume=0.0)
    tick_m6 = _make_rth_bars(days_m6, base_price=500.0, step_per_bar=0.0, volume=0.0)
    breadth_m6 = _make_rth_bars(days_m6, base_price=200.0, step_per_bar=0.0, volume=100_000.0)

    # Day 6 (2026-06-22): 09:45 CALL_SETUP_B ORB/VWAP pullback + 14:00 PUT_SETUP_A rejection
    d6 = days_m6[-1]
    vix_m6.loc[_ts("2026-06-22 09:30:00"), ["open", "high", "low", "close"]] = [
        23.5, 23.6, 23.4, 23.5
    ]
    for hh, mm in ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0), (10, 5)):
        ts_k = to_et_timestamp(datetime.combine(d6, time(hh, mm, 0)))
        vix_m6.loc[ts_k, ["open", "high", "low", "close"]] = [21.5, 21.6, 21.4, 21.5]
        qqq_m6.loc[ts_k, ["open", "high", "low", "close"]] = [501.0, 501.4, 500.8, 501.3]
        breadth_m6.loc[ts_k, ["open", "high", "low", "close"]] = [201.0, 201.5, 200.9, 201.4]
    spy_m6.loc[_ts("2026-06-22 09:30:00"), ["open", "high", "low", "close"]] = [
        600.0, 600.5, 599.2, 600.0
    ]
    spy_m6.loc[_ts("2026-06-22 09:35:00"), ["open", "high", "low", "close"]] = [
        600.0, 600.5, 599.5, 600.0
    ]
    spy_m6.loc[_ts("2026-06-22 09:40:00"), ["open", "high", "low", "close"]] = [
        600.0, 600.4, 599.5, 600.0
    ]
    spy_m6.loc[_ts("2026-06-22 09:45:00"), ["open", "high", "low", "close", "volume"]] = [
        600.1, 601.5, 600.0, 601.2, 220_000.0
    ]
    # Afternoon PUT_SETUP_A setup at 14:00
    for hh, mm in ((13, 55), (14, 0)):
        ts_k = to_et_timestamp(datetime.combine(d6, time(hh, mm, 0)))
        vix_m6.loc[ts_k, ["open", "high", "low", "close"]] = [24.0, 24.5, 23.8, 24.3]
        qqq_m6.loc[ts_k, ["open", "high", "low", "close"]] = [498.5, 498.8, 498.0, 498.2]
        tick_m6.loc[ts_k, ["open", "high", "low", "close"]] = [-500.0, -400.0, -600.0, -500.0]
    spy_m6.loc[_ts("2026-06-22 13:55:00"), ["open", "high", "low", "close"]] = [
        599.5, 600.2, 599.4, 600.1
    ]
    spy_m6.loc[_ts("2026-06-22 14:00:00"), ["open", "high", "low", "close", "volume"]] = [
        600.1, 600.15, 599.1, 599.2, 200_000.0
    ]

    w8a_def = build_wave8a_hypothesis_grid(InstitutionalOptionsConfig())
    w8b_def = build_wave8b_hypothesis_grid(InstitutionalOptionsConfig())

    exp_m6 = date(2026, 6, 24)

    class _CompatChainPort:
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
            ts_q = to_et_timestamp(as_of_et)
            c_strike = round(spot_price)
            p_strike = round(spot_price)
            return OptionChainSnapshot(
                as_of_et=ts_q,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q,
                        underlying=underlying,
                        spot=spot_price,
                        expiration=exp_m6,
                        right="C",
                        strike=c_strike,
                        bid=1.79,
                        ask=1.81,
                        iv=0.22,
                        delta=0.60,
                        oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts_q,
                        underlying=underlying,
                        spot=spot_price,
                        expiration=exp_m6,
                        right="P",
                        strike=p_strike,
                        bid=1.79,
                        ask=1.81,
                        iv=0.22,
                        delta=-0.52,
                        oi=5000,
                    ),
                ),
            )

    def _run_compat(cfg: InstitutionalOptionsConfig) -> InstitutionalBacktestResult:
        eff_cfg = replace(
            cfg,
            layer1=replace(
                cfg.layer1,
                block_calls_in_bear_trend=False,
                exempt_bull_trend_calls_from_positive_gex=True,
            ),
        )
        return InstitutionalShortDteRunner(eff_cfg, chain_port=_CompatChainPort()).run(
            {"SPY": spy_m6, "QQQ": qqq_m6},
            vix_5m=vix_m6,
            tick_1m=tick_m6,
            breadth_5m=breadth_m6,
            start_date="2026-06-22",
        )

    res_a0 = _run_compat(w8a_def[0].config)
    res_b0 = _run_compat(w8b_def[0].config)
    res_a2 = _run_compat(w8a_def[2].config)
    res_b1 = _run_compat(w8b_def[1].config)

    assert len(res_a0.portfolio.trades) >= 1
    assert any(r.setup_type == "CALL_SETUP_B" for r in res_a0.telemetry_records)
    assert all(r.setup_type != "CALL_SETUP_B" for r in res_a2.telemetry_records)

    assert res_a0.portfolio.trades == res_b0.portfolio.trades
    assert res_a0.telemetry_records == res_b0.telemetry_records
    pd.testing.assert_frame_equal(
        res_a0.portfolio.equity_curve, res_b0.portfolio.equity_curve, check_exact=True
    )
    assert res_a2.portfolio.trades == res_b1.portfolio.trades
    assert res_a2.telemetry_records == res_b1.telemetry_records
    pd.testing.assert_frame_equal(
        res_a2.portfolio.equity_curve, res_b1.portfolio.equity_curve, check_exact=True
    )


def test_wave8b_m7_wave8b_grid_12row_oracle_and_cli_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M7: Exact 12-row Wave 8B grid oracle on default & canonical cfg + --grid wave8b CLI."""
    import json

    from walk_forward_short_dte import main as wfa_cli_main

    w8b_def = build_wave8b_hypothesis_grid(InstitutionalOptionsConfig())
    canon_cfg = InstitutionalOptionsConfig.from_json_file(
        Path("outputs/canonical_tier13_short_dte.json")
    )
    w8b_canon = build_wave8b_hypothesis_grid(canon_cfg)

    expected_ids = [
        "W8B_C00_w8ac00_10k_tier1_control",
        "W8B_C01_w8ac02_no_call_b_control",
        "W8B_C02_call_b_vpa_effort_filter",
        "W8B_C03_put_a_vpa_upthrust",
        "W8B_C04_retest_dryup_stopping_hammer",
        "W8B_C05_vpa_entry_suite_full",
        "W8B_C06_climax_profit_lock_only",
        "W8B_C07_anomaly_scratch_only",
        "W8B_C08_climax_lock_plus_scratch",
        "W8B_C09_vpa_entries_plus_climax_lock",
        "W8B_C10_vpa_full_post_pdt_reentry",
        "W8B_C11_vpa_full_eod_all_stoprisk",
    ]

    # (call_b, upthrust, orb_clv, orb_sp, orb_uw, pb_dry, cd, put_b_dry, sw_rvol, hammer,
    #  climax, scratch, eod_mode, sizing_mode, put_sr, call_sr, cap_pct)
    expected_rows: tuple[
        tuple[
            bool, bool, float | None, float | None, float | None, bool, int | None,
            bool, float, bool, bool, bool, str, str, float | None, float | None, float | None,
        ],
        ...,
    ] = (
        (
            True, False, None, None, None, False, None, False, 0.0, False,
            False, False, "SELECTIVE", "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            False, False, None, None, None, False, None, False, 0.0, False,
            False, False, "SELECTIVE", "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            True, False, 0.65, 0.90, 0.35, True, None, False, 0.0, False,
            False, False, "SELECTIVE", "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            False, True, None, None, None, False, None, False, 0.0, False,
            False, False, "SELECTIVE", "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            False, False, None, None, None, False, None, True, 1.30, True,
            False, False, "SELECTIVE", "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            True, True, 0.65, 0.90, 0.35, True, None, True, 1.30, True,
            False, False, "SELECTIVE", "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            False, False, None, None, None, False, None, False, 0.0, False,
            True, False, "SELECTIVE", "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            False, False, None, None, None, False, None, False, 0.0, False,
            False, True, "SELECTIVE", "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            False, False, None, None, None, False, None, False, 0.0, False,
            True, True, "SELECTIVE", "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            True, True, 0.65, 0.90, 0.35, True, None, True, 1.30, True,
            True, False, "SELECTIVE", "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            True, True, 0.65, 0.90, 0.35, True, 6, True, 1.30, True,
            True, True, "SELECTIVE", "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            True, True, 0.65, 0.90, 0.35, True, 6, True, 1.30, True,
            True, True, "ALL", "STOP_RISK_PCT", 0.0125, 0.0110, 0.070,
        ),
    )

    for grid in (w8b_def, w8b_canon):
        assert len(grid) == 12
        assert [c.candidate_id for c in grid] == expected_ids
        assert [c.complexity_rank for c in grid] == list(range(12))
        assert all(c.config.account_equity == pytest.approx(10_000.0) for c in grid)
        assert all(c.config.layer3.allow_high_iv_put_debit_spread is True for c in grid)
        for cand, exp_row in zip(grid, expected_rows, strict=True):
            l2 = cand.config.layer2
            rk = cand.config.risk
            actual_row = (
                l2.enable_call_setup_b,
                l2.enable_put_setup_a_vpa_upthrust,
                l2.call_setup_b_orb_min_clv,
                l2.call_setup_b_orb_min_spread_ratio,
                l2.call_setup_b_orb_max_upper_wick,
                l2.call_setup_b_pullback_require_volume_dryup,
                l2.vwap_pullback_cooldown_bars,
                l2.put_setup_b_require_retest_volume_dryup,
                l2.call_setup_a_sweep_min_rvol,
                l2.enable_call_setup_a_stopping_hammer,
                rk.enable_vpa_climax_profit_lock,
                rk.enable_vpa_anomaly_scratch,
                rk.eod_unlocked_flatten_mode,
                rk.sizing_mode,
                rk.put_stop_risk_pct,
                rk.call_stop_risk_pct,
                rk.max_position_notional_pct,
            )
            assert actual_row == exp_row

    # Compact 2x3 monkeypatched --grid wave8b CLI smoke test
    q_syn = (
        QuarterSlice("Q1", "2026-06-15", "2026-06-16"),
        QuarterSlice("Q2", "2026-06-17", "2026-06-18"),
        QuarterSlice("Q3", "2026-06-19", "2026-06-22"),
    )
    all_d = [
        date(2026, 6, 15), date(2026, 6, 16),
        date(2026, 6, 17), date(2026, 6, 18),
        date(2026, 6, 19), date(2026, 6, 22),
    ]
    spy_5m = _make_rth_bars(all_d, base_price=600.0, step_per_bar=0.02, volume=150_000.0)
    qqq_5m = _make_rth_bars(all_d, base_price=500.0, step_per_bar=0.02, volume=150_000.0)
    vix_5m = _make_rth_bars(all_d, base_price=16.5, step_per_bar=-0.01, volume=0.0)
    two_cands = (w8b_def[0], w8b_def[11])
    monkeypatch.setattr(wfa_cli_mod, "DEFAULT_WAVE4_QUARTERS", q_syn)
    monkeypatch.setattr(wfa_cli_mod, "build_wave8b_hypothesis_grid", lambda _cfg: two_cands)

    d_5m = tmp_path / "ohlcv_5m"
    store_5m = RthBarStore(d_5m, timeframe="5m", rth_only=False)
    store_5m.save_symbol("SPY", spy_5m)
    store_5m.save_symbol("QQQ", qqq_5m)
    store_5m.save_symbol("$VIX", vix_5m)
    out_wfa = tmp_path / "w8b_out"
    rc = wfa_cli_main(
        [
            "--data-dir", str(d_5m),
            "--out-dir", str(out_wfa),
            "--vix-symbol", "$VIX",
            "--grid", "wave8b",
            "--train-quarters-rolling", "1",
            "--min-is-trades", "15",
            "--modified-sharpe",
        ]
    )
    assert rc == 0
    cfg_path = out_wfa / "selected_consensus_config.json"
    meta_path = out_wfa / "selected_consensus_meta.json"
    assert cfg_path.is_file()
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["candidate_id"] in {c.candidate_id for c in two_cands}
    reloaded = InstitutionalOptionsConfig.from_json_file(cfg_path)
    assert reloaded.account_equity == pytest.approx(10_000.0)


# ---------------------------------------------------------------------------
# Wave 9 Tests (M1-M5)
# ---------------------------------------------------------------------------


def test_wave9_m1_put_setup_b_min_approach_rvol_exhaustive_and_runner_replay() -> None:
    """Wave 9 M1: Exhaustive _PendingBreakdown.min_approach_rvol branches & runner replay."""
    cfg_pb = Layer2Config(
        enable_put_setup_a=False,
        enable_put_setup_b=True,
        enable_call_setup_a=False,
        enable_call_setup_b=False,
        put_setup_b_require_retest_volume_dryup=True,
    )
    break_ctx = _w8b_closed_bar_ctx(
        ts="2026-06-16 10:00:00",
        open_5m=100.10,
        high_5m=100.15,
        low_5m=99.60,
        close_5m=99.70,
        prev_close_5m=100.20,
        rvol_5m=1.80,
        intraday_vwap=100.50,
        vwap_plus2=102.0,
        vwap_minus2=98.0,
        pdl=100.0,
    )
    approach_1 = _w8b_closed_bar_ctx(
        ts="2026-06-16 10:05:00",
        open_5m=99.72,
        high_5m=99.75,
        low_5m=99.60,
        close_5m=99.68,
        prev_close_5m=99.70,
        intraday_vwap=100.50,
        vwap_plus2=102.0,
        vwap_minus2=98.0,
        pdl=100.0,
    )
    approach_2 = replace(approach_1, bar_timestamp_et=_ts("2026-06-16 10:10:00"))
    retest_1 = _w8b_closed_bar_ctx(
        ts="2026-06-16 10:05:00",
        open_5m=99.90,
        high_5m=99.95,
        low_5m=99.65,
        close_5m=99.75,
        prev_close_5m=99.70,
        intraday_vwap=100.50,
        vwap_plus2=102.0,
        vwap_minus2=98.0,
        pdl=100.0,
    )
    retest_2 = replace(retest_1, bar_timestamp_et=_ts("2026-06-16 10:10:00"))
    retest_3 = replace(retest_1, bar_timestamp_et=_ts("2026-06-16 10:15:00"))

    # (a) bars_elapsed == 1 fires with rvol_5m=2.20 > break_rvol=1.80 and prev_rvol_5m=1.80
    sm_a = SetupStateMachine(cfg_pb)
    assert sm_a.evaluate_bar(break_ctx) == ()
    sigs_a = sm_a.evaluate_bar(replace(retest_1, prev_rvol_5m=1.80, rvol_5m=2.20))
    assert len(sigs_a) == 1
    assert sigs_a[0].setup_type == "PUT_SETUP_B"

    # (b) bars_elapsed == 1 with NaN break_rvol rejects even when rvol_5m=1.0, prev_rvol_5m=1.0
    sm_b = SetupStateMachine(cfg_pb)
    sm_b._pending_breakdowns[("SPY", "PDL")] = _PendingBreakdown(
        level_name="PDL", level_price=100.0, bars_elapsed=0, break_rvol=float("nan")
    )
    assert sm_b.evaluate_bar(replace(retest_1, prev_rvol_5m=1.0, rvol_5m=1.0)) == ()

    # (c) bars_elapsed == 2: bar 1 approach rvol=1.79 -> bar 2 rejection rvol=2.20 fires
    sm_c = SetupStateMachine(cfg_pb)
    assert sm_c.evaluate_bar(break_ctx) == ()
    assert sm_c.evaluate_bar(replace(approach_1, rvol_5m=1.79)) == ()
    assert sm_c._pending_breakdowns[("SPY", "PDL")].min_approach_rvol == pytest.approx(1.79)
    sigs_c = sm_c.evaluate_bar(replace(retest_2, prev_rvol_5m=1.79, rvol_5m=2.20))
    assert len(sigs_c) == 1
    assert sigs_c[0].setup_type == "PUT_SETUP_B"

    # (d) bars_elapsed == 2: bar 1 approach rvol=1.80 (exact equality) -> bar 2 rvol=1.20 rejects
    sm_d = SetupStateMachine(cfg_pb)
    assert sm_d.evaluate_bar(break_ctx) == ()
    assert sm_d.evaluate_bar(replace(approach_1, rvol_5m=1.80)) == ()
    assert sm_d._pending_breakdowns[("SPY", "PDL")].min_approach_rvol == pytest.approx(1.80)
    assert sm_d.evaluate_bar(replace(retest_2, prev_rvol_5m=1.80, rvol_5m=1.20)) == ()

    # (e) bars_elapsed == 2: bar 1 approach rvol=NaN -> min stays inf -> bar 2 rvol=1.20 rejects
    sm_e = SetupStateMachine(cfg_pb)
    assert sm_e.evaluate_bar(break_ctx) == ()
    assert sm_e.evaluate_bar(replace(approach_1, rvol_5m=float("nan"))) == ()
    assert math.isinf(sm_e._pending_breakdowns[("SPY", "PDL")].min_approach_rvol)
    assert sm_e.evaluate_bar(replace(retest_2, prev_rvol_5m=float("nan"), rvol_5m=1.20)) == ()

    # (f1) bars_elapsed == 3: approach 1=1.95, approach 2=1.75 -> bar 3 rvol=2.10 fires
    sm_f1 = SetupStateMachine(cfg_pb)
    assert sm_f1.evaluate_bar(break_ctx) == ()
    assert sm_f1.evaluate_bar(replace(approach_1, rvol_5m=1.95)) == ()
    assert sm_f1._pending_breakdowns[("SPY", "PDL")].min_approach_rvol == pytest.approx(1.95)
    assert sm_f1.evaluate_bar(replace(approach_2, rvol_5m=1.75)) == ()
    assert sm_f1._pending_breakdowns[("SPY", "PDL")].min_approach_rvol == pytest.approx(1.75)
    sigs_f1 = sm_f1.evaluate_bar(replace(retest_3, prev_rvol_5m=1.75, rvol_5m=2.10))
    assert len(sigs_f1) == 1
    assert sigs_f1[0].setup_type == "PUT_SETUP_B"

    # (f2) bars_elapsed == 3: approach 1=1.75, approach 2=NaN -> 1.75 preserved -> bar 3 fires
    sm_f2 = SetupStateMachine(cfg_pb)
    assert sm_f2.evaluate_bar(break_ctx) == ()
    assert sm_f2.evaluate_bar(replace(approach_1, rvol_5m=1.75)) == ()
    assert sm_f2._pending_breakdowns[("SPY", "PDL")].min_approach_rvol == pytest.approx(1.75)
    assert sm_f2.evaluate_bar(replace(approach_2, rvol_5m=float("nan"))) == ()
    assert sm_f2._pending_breakdowns[("SPY", "PDL")].min_approach_rvol == pytest.approx(1.75)
    sigs_f2 = sm_f2.evaluate_bar(replace(retest_3, prev_rvol_5m=float("nan"), rvol_5m=2.10))
    assert len(sigs_f2) == 1
    assert sigs_f2[0].setup_type == "PUT_SETUP_B"

    # (g) put_setup_b_require_retest_volume_dryup=False fires with NaN break_rvol & high approach
    sm_g = SetupStateMachine(replace(cfg_pb, put_setup_b_require_retest_volume_dryup=False))
    sm_g._pending_breakdowns[("SPY", "PDL")] = _PendingBreakdown(
        level_name="PDL", level_price=100.0, bars_elapsed=0, break_rvol=float("nan")
    )
    assert sm_g.evaluate_bar(replace(approach_1, rvol_5m=2.50)) == ()
    sigs_g = sm_g.evaluate_bar(replace(retest_2, prev_rvol_5m=2.50, rvol_5m=2.50))
    assert len(sigs_g) == 1
    assert sigs_g[0].setup_type == "PUT_SETUP_B"

    # (g1) W9-LOW-03 / M1f: synthetic -inf min_approach_rvol must not satisfy dry-up check
    sm_neginf_eval = SetupStateMachine(cfg_pb)
    sm_neginf_eval._pending_breakdowns[("SPY", "PDL")] = _PendingBreakdown(
        level_name="PDL",
        level_price=100.0,
        bars_elapsed=1,
        break_rvol=1.80,
        min_approach_rvol=float("-inf"),
    )
    assert sm_neginf_eval.evaluate_bar(replace(retest_2, prev_rvol_5m=1.20, rvol_5m=2.00)) == ()

    # (g2) W9-LOW-03 / M1g: synthetic -inf approach rvol_5m must not poison +inf min_approach_rvol
    sm_neginf_upd = SetupStateMachine(cfg_pb)
    assert sm_neginf_upd.evaluate_bar(break_ctx) == ()
    assert sm_neginf_upd.evaluate_bar(replace(approach_1, rvol_5m=float("-inf"))) == ()
    assert sm_neginf_upd._pending_breakdowns[("SPY", "PDL")].min_approach_rvol == float("inf")
    assert sm_neginf_upd.evaluate_bar(retest_2) == ()

    # (h) End-to-end InstitutionalShortDteRunner replay of 3-bar PUT_SETUP_B
    r_days = [date(2026, 6, 15), date(2026, 6, 16), date(2026, 6, 17)]
    exp_r = date(2026, 6, 19)

    def _run_put_b_replay(approach_vol: float) -> InstitutionalBacktestResult:
        spy = _make_rth_bars(r_days, base_price=600.0, step_per_bar=0.0, volume=100_000.0)
        qqq = _make_rth_bars(r_days, base_price=500.0, step_per_bar=0.0, volume=100_000.0)
        vix = _make_rth_bars(r_days, base_price=18.0, step_per_bar=0.0, volume=0.0)
        d3 = r_days[2]
        # Warmup day 2 PDL is 599.85; make day 3 morning hold above PDL then break at 09:50
        spy.loc[_ts("2026-06-17 09:30:00"), ["open", "high", "low", "close"]] = [
            600.3, 600.5, 600.1, 600.2
        ]
        spy.loc[_ts("2026-06-17 09:35:00"), ["open", "high", "low", "close"]] = [
            600.2, 600.4, 600.0, 600.1
        ]
        spy.loc[_ts("2026-06-17 09:40:00"), ["open", "high", "low", "close"]] = [
            600.1, 600.3, 599.95, 600.05
        ]
        spy.loc[_ts("2026-06-17 09:45:00"), ["open", "high", "low", "close"]] = [
            600.05, 600.2, 599.90, 599.95
        ]
        # Phase 1 break bar 09:50 (closes 09:55) below PDL=599.85 with RVOL=2.0
        spy.loc[_ts("2026-06-17 09:50:00"), ["open", "high", "low", "close", "volume"]] = [
            599.95, 600.0, 598.80, 598.90, 200_000.0
        ]
        # Bar 1 intermediate approach 09:55 (below retest_floor = 599.85 * 0.9985 = 598.95)
        spy.loc[_ts("2026-06-17 09:55:00"), ["open", "high", "low", "close", "volume"]] = [
            598.80, 598.85, 598.50, 598.70, approach_vol
        ]
        # Bar 2 retest rejection 10:00 (closes 10:05): high >= 598.95, bearish close < 599.85
        spy.loc[_ts("2026-06-17 10:00:00"), ["open", "high", "low", "close", "volume"]] = [
            599.50, 599.60, 598.60, 598.75, 220_000.0
        ]
        # Keep VIX > VIX VWAP and QQQ < QQQ VWAP during 09:50..10:15
        vix.loc[_ts("2026-06-17 09:30:00"), ["open", "high", "low", "close"]] = [
            17.0, 17.2, 16.8, 17.0
        ]
        qqq.loc[_ts("2026-06-17 09:30:00"), ["open", "high", "low", "close"]] = [
            500.5, 500.7, 500.3, 500.5
        ]
        for hh, mm in ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0), (10, 5), (10, 10)):
            ts_k = to_et_timestamp(datetime.combine(d3, time(hh, mm, 0)))
            vix.loc[ts_k, ["open", "high", "low", "close"]] = [19.0, 19.1, 18.9, 19.0]
            qqq.loc[ts_k, ["open", "high", "low", "close"]] = [499.0, 499.2, 498.5, 498.6]

        class _PutBPort:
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
                ts_q = to_et_timestamp(as_of_et)
                return OptionChainSnapshot(
                    as_of_et=ts_q,
                    underlying=underlying,
                    spot_price=spot_price,
                    contracts=(
                        _make_contract(
                            as_of_et=ts_q,
                            underlying=underlying,
                            spot=spot_price,
                            expiration=exp_r,
                            right="P",
                            strike=round(spot_price),
                            bid=1.79,
                            ask=1.81,
                            iv=0.20,
                            delta=-0.52,
                            oi=5000,
                        ),
                    ),
                )

        cfg_rep = InstitutionalOptionsConfig(
            account_equity=10_000.0,
            daily_trend_bias="BEARISH",
            primary_symbols=("SPY",),
            macro_catalysts_et=(),
            layer1=Layer1Config(positive_gex_sizing_mult=1.0),
            layer2=Layer2Config(
                rvol_min_periods=2,
                enable_put_setup_a=False,
                enable_put_setup_b=True,
                enable_call_setup_a=False,
                enable_call_setup_b=False,
                put_setup_b_require_retest_volume_dryup=True,
            ),
            layer3=Layer3Config(allow_high_iv_put_debit_spread=False),
            risk=RiskLimitsConfig(put_alloc_pct=0.05, put_alloc_max_pct=0.06),
        )
        return InstitutionalShortDteRunner(cfg_rep, chain_port=_PutBPort()).run(
            {"SPY": spy, "QQQ": qqq}, vix_5m=vix, start_date="2026-06-17"
        )

    res_pass = _run_put_b_replay(120_000.0)  # approach_rvol=1.20 < break_rvol=2.00
    assert any(r.setup_type == "PUT_SETUP_B" for r in res_pass.telemetry_records)
    res_block = _run_put_b_replay(200_000.0)  # approach_rvol=2.00 >= break_rvol=2.00
    assert all(r.setup_type != "PUT_SETUP_B" for r in res_block.telemetry_records)


def test_wave9_m2_multiyear_12q_opex_good_friday_and_dst_catalysts() -> None:
    """Wave 9 M2: 12Q slices, 17 pre-2025-06 OpEx dates (Good Friday shift), 45 DST catalysts."""
    expected_12q = (
        ("Q01", "2024-01-02", "2024-03-31"),
        ("Q02", "2024-04-01", "2024-06-30"),
        ("Q03", "2024-07-01", "2024-09-30"),
        ("Q04", "2024-10-01", "2024-12-31"),
        ("Q05", "2025-01-02", "2025-03-31"),
        ("Q06", "2025-04-01", "2025-05-30"),
        ("Q07", "2025-06-02", "2025-09-30"),
        ("Q08", "2025-10-01", "2025-12-31"),
        ("Q09", "2026-01-02", "2026-03-31"),
        ("Q10", "2026-04-01", "2026-06-12"),
        ("Q11", "2026-06-15", "2026-09-30"),
        ("Q12", "2026-10-01", "2026-12-16"),
    )
    assert (
        tuple((q.name, q.start_date, q.end_date) for q in DEFAULT_WAVE9_MULTIYEAR_QUARTERS)
        == expected_12q
    )
    assert (
        validate_disjoint_quarters(DEFAULT_WAVE9_MULTIYEAR_QUARTERS)
        == DEFAULT_WAVE9_MULTIYEAR_QUARTERS
    )
    assert [(q.start_date, q.end_date) for q in DEFAULT_WAVE9_MULTIYEAR_QUARTERS[6:]] == [
        (q.start_date, q.end_date) for q in DEFAULT_WAVE4_QUARTERS
    ]

    expected_opex = (
        "2024-01-19",
        "2024-02-16",
        "2024-03-15",
        "2024-04-19",
        "2024-05-17",
        "2024-06-21",
        "2024-07-19",
        "2024-08-16",
        "2024-09-20",
        "2024-10-18",
        "2024-11-15",
        "2024-12-20",
        "2025-01-17",
        "2025-02-21",
        "2025-03-21",
        "2025-04-17",
        "2025-05-16",
    )
    assert expected_opex == WAVE9_PRE2025_06_OPEX_DATES
    assert "2025-04-17" in WAVE9_PRE2025_06_OPEX_DATES

    cfg_cal = InstitutionalOptionsConfig(
        opex_dates=WAVE9_PRE2025_06_OPEX_DATES,
        macro_catalysts_et=WAVE9_PRE2025_06_MACRO_CATALYSTS_ET,
    )
    # Good Friday Thursday shift: 2025-04-17 OpEx => Wed 2025-04-16 >=12:00 & Thu 2025-04-17 active
    assert evaluate_calendar_gates("2025-04-16 12:00:00", cfg_cal).opex_pin_gate_active is True
    assert evaluate_calendar_gates("2025-04-17 10:00:00", cfg_cal).opex_pin_gate_active is True
    assert evaluate_calendar_gates("2025-04-15 12:00:00", cfg_cal).opex_pin_gate_active is False
    assert evaluate_calendar_gates("2025-04-18 10:00:00", cfg_cal).opex_pin_gate_active is False

    assert len(WAVE9_PRE2025_06_MACRO_CATALYSTS_ET) == 45
    allowed_names = {"BLS Employment Situation (NFP)", "BLS CPI", "FOMC Rate Decision"}
    assert all(c.block_overnight_holds is True for c in WAVE9_PRE2025_06_MACRO_CATALYSTS_ET)
    assert all(c.name in allowed_names for c in WAVE9_PRE2025_06_MACRO_CATALYSTS_ET)

    by_key = {
        (c.timestamp_et[:10], c.name): c for c in WAVE9_PRE2025_06_MACRO_CATALYSTS_ET
    }
    dst_checks: tuple[tuple[str, str, str, int, int, int, str], ...] = (
        ("2024-03-08", "BLS Employment Situation (NFP)", "-05:00", -5, 8, 30, "2024-03-07"),
        ("2024-03-12", "BLS CPI", "-04:00", -4, 8, 30, "2024-03-11"),
        ("2024-11-01", "BLS Employment Situation (NFP)", "-04:00", -4, 8, 30, "2024-10-31"),
        ("2024-11-07", "FOMC Rate Decision", "-05:00", -5, 14, 0, "2024-11-06"),
        ("2025-03-07", "BLS Employment Situation (NFP)", "-05:00", -5, 8, 30, "2025-03-06"),
        ("2025-03-12", "BLS CPI", "-04:00", -4, 8, 30, "2025-03-11"),
        ("2024-06-12", "BLS CPI", "-04:00", -4, 8, 30, "2024-06-11"),
        ("2024-06-12", "FOMC Rate Decision", "-04:00", -4, 14, 0, "2024-06-11"),
    )
    for d_str, name, suffix, offset_h, exp_h, exp_m, prev_d in dst_checks:
        cat = by_key[(d_str, name)]
        assert cat.timestamp_et.endswith(suffix)
        ts_cat = to_et_timestamp(cat.timestamp_et)
        assert ts_cat.utcoffset() == timedelta(hours=offset_h)
        assert ts_cat.hour == exp_h
        assert ts_cat.minute == exp_m
        # Exact UTC instant matches local ET offset (1h DST error fails this assertion)
        expected_utc = pd.Timestamp(
            f"{d_str}T{exp_h:02d}:{exp_m:02d}:00{suffix}"
        ).tz_convert("UTC")
        assert ts_cat.tz_convert("UTC") == expected_utc
        if exp_h == 8:
            assert (
                evaluate_calendar_gates(
                    f"{d_str} 09:44:59{suffix}", cfg_cal
                ).post_catalyst_observe_only
                is True
            )
            assert (
                evaluate_calendar_gates(
                    f"{d_str} 09:45:00{suffix}", cfg_cal
                ).post_catalyst_observe_only
                is False
            )
            assert (
                evaluate_calendar_gates(
                    f"{prev_d} 15:45:00{suffix}", cfg_cal
                ).prohibit_overnight_0_2_dte
                is True
            )
            assert (
                evaluate_calendar_gates(
                    f"{prev_d} 15:44:59{suffix}", cfg_cal
                ).prohibit_overnight_0_2_dte
                is False
            )

    # Deduplicated chronological merge with whitespace OpEx + duplicate/unsorted catalysts
    custom_cat = MacroCatalyst(
        timestamp_et="2023-12-13T14:00:00-05:00",
        name="Custom Earlier Catalyst",
        block_overnight_holds=True,
    )
    dup_cat = MacroCatalyst(
        timestamp_et="2024-01-05T08:30:00-05:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    )
    dirty_base = InstitutionalOptionsConfig(
        opex_dates=("2025-12-19", " 2024-01-19 ", "2024-01-19", "2023-12-15"),
        macro_catalysts_et=(dup_cat, custom_cat),
    )
    merged_cfg = build_wave9_hypothesis_grid(dirty_base)[0].config
    assert len(merged_cfg.opex_dates) == len(WAVE9_PRE2025_06_OPEX_DATES) + 2
    assert list(merged_cfg.opex_dates) == sorted(merged_cfg.opex_dates)
    assert merged_cfg.opex_dates[0] == "2023-12-15"
    assert merged_cfg.opex_dates.count("2024-01-19") == 1
    assert len(merged_cfg.macro_catalysts_et) == len(WAVE9_PRE2025_06_MACRO_CATALYSTS_ET) + 1
    cat_keys = [
        (to_et_timestamp(c.timestamp_et), c.name) for c in merged_cfg.macro_catalysts_et
    ]
    assert cat_keys == sorted(cat_keys)
    assert len(cat_keys) == len(set(cat_keys))
    assert merged_cfg.macro_catalysts_et[0] == custom_cat


def test_wave9_m3_wave9_grid_12row_oracle_and_iwm_microstructure_parity() -> None:
    """Wave 9 M3: 12-row Wave 9 grid oracle, W8B_C00 parity oracle, and IWM microstructure."""
    w9_def = build_wave9_hypothesis_grid(InstitutionalOptionsConfig())
    canon_cfg = InstitutionalOptionsConfig.from_json_file(
        Path("outputs/canonical_tier13_short_dte.json")
    )
    w9_canon = build_wave9_hypothesis_grid(canon_cfg)

    expected_ids = [
        "W9_C00_trio_10k_tier1_control",
        "W9_C01_trio_10k_no_call_b_control",
        "W9_C02_trio_call_b_vpa_effort",
        "W9_C03_trio_put_b_fixed_retest_dryup",
        "W9_C04_trio_retest_dryup_plus_call_a_vpa",
        "W9_C05_trio_vpa_anomaly_scratch",
        "W9_C06_trio_iwm_spread_pct_03",
        "W9_C07_trio_iwm_microstructure_full",
        "W9_C08_trio_vpa_clean_suite",
        "W9_C09_trio_iwm_micro_plus_vpa_clean",
        "W9_C10_trio_stoprisk_125_cap70",
        "W9_C11_trio_stoprisk_2slot_conc",
    ]
    # 18 ablated fields per candidate:
    # (call_b, orb_clv, orb_sp, orb_uw, pb_dry, put_b_dry, sw_rvol, hammer,
    #  macro_buf, cd_bars, max_sp_pct, sp_w_min, scratch, sizing_mode,
    #  put_sr, call_sr, cap_pct, max_conc)
    expected_rows: tuple[
        tuple[
            bool, float | None, float | None, float | None, bool, bool, float, bool,
            float, int | None, float, float, bool, str,
            float | None, float | None, float | None, int,
        ],
        ...,
    ] = (
        (
            True, None, None, None, False, False, 0.0, False,
            1.0, None, 0.02, 5.0, False, "NOTIONAL_ALLOC", None, None, None, 1,
        ),
        (
            False, None, None, None, False, False, 0.0, False,
            1.0, None, 0.02, 5.0, False, "NOTIONAL_ALLOC", None, None, None, 1,
        ),
        (
            True, 0.65, 0.90, 0.35, True, False, 0.0, False,
            1.0, None, 0.02, 5.0, False, "NOTIONAL_ALLOC", None, None, None, 1,
        ),
        (
            False, None, None, None, False, True, 0.0, False,
            1.0, None, 0.02, 5.0, False, "NOTIONAL_ALLOC", None, None, None, 1,
        ),
        (
            False, None, None, None, False, True, 1.30, True,
            1.0, None, 0.02, 5.0, False, "NOTIONAL_ALLOC", None, None, None, 1,
        ),
        (
            False, None, None, None, False, False, 0.0, False,
            1.0, None, 0.02, 5.0, True, "NOTIONAL_ALLOC", None, None, None, 1,
        ),
        (
            False, None, None, None, False, False, 0.0, False,
            1.0, None, 0.03, 5.0, False, "NOTIONAL_ALLOC", None, None, None, 1,
        ),
        (
            False, None, None, None, False, False, 0.0, False,
            0.50, None, 0.03, 2.0, False, "NOTIONAL_ALLOC", None, None, None, 1,
        ),
        (
            True, 0.65, 0.90, 0.35, True, True, 0.0, False,
            1.0, None, 0.02, 5.0, True, "NOTIONAL_ALLOC", None, None, None, 1,
        ),
        (
            False, None, None, None, False, True, 0.0, False,
            0.50, None, 0.03, 2.0, True, "NOTIONAL_ALLOC", None, None, None, 1,
        ),
        (
            False, None, None, None, False, True, 0.0, False,
            0.50, None, 0.03, 2.0, True, "STOP_RISK_PCT", 0.0125, 0.0110, 0.070, 1,
        ),
        (
            True, 0.65, 0.90, 0.35, True, True, 0.0, False,
            0.50, 6, 0.03, 2.0, True, "STOP_RISK_PCT", 0.0125, 0.0110, 0.060, 2,
        ),
    )

    for grid, exp_opex_len, exp_cat_len in ((w9_def, 18, 47), (w9_canon, 36, 98)):
        assert len(grid) == 12
        assert [c.candidate_id for c in grid] == expected_ids
        assert [c.complexity_rank for c in grid] == list(range(12))
        for cand, exp_row in zip(grid, expected_rows, strict=True):
            cfg = cand.config
            l2 = cfg.layer2
            l3 = cfg.layer3
            rk = cfg.risk
            assert cfg.account_equity == pytest.approx(10_000.0)
            assert cfg.primary_symbols == ("SPY", "QQQ", "IWM")
            assert l2.rvol_epoch_reset_dates == ()
            assert len(cfg.opex_dates) == exp_opex_len
            assert len(cfg.macro_catalysts_et) == exp_cat_len
            assert l2.enable_put_setup_a_vpa_upthrust is False
            assert rk.enable_vpa_climax_profit_lock is False
            assert l3.allow_high_iv_put_debit_spread is True
            assert l3.spread_width_max_dollars == pytest.approx(10.0)
            assert rk.runner_lock_min_width == pytest.approx(3.0)
            assert rk.runner_lock_max_width == pytest.approx(5.0)
            assert rk.eod_unlocked_flatten_mode == "SELECTIVE"
            assert rk.same_bar_symbol_priority == "PRIMARY_ORDER"
            actual_row = (
                l2.enable_call_setup_b,
                l2.call_setup_b_orb_min_clv,
                l2.call_setup_b_orb_min_spread_ratio,
                l2.call_setup_b_orb_max_upper_wick,
                l2.call_setup_b_pullback_require_volume_dryup,
                l2.put_setup_b_require_retest_volume_dryup,
                l2.call_setup_a_sweep_min_rvol,
                l2.enable_call_setup_a_stopping_hammer,
                l2.macro_pivot_stop_buffer_dollars,
                l2.vwap_pullback_cooldown_bars,
                l3.max_option_spread_pct_of_mid,
                l3.spread_width_min_dollars,
                rk.enable_vpa_anomaly_scratch,
                rk.sizing_mode,
                rk.put_stop_risk_pct,
                rk.call_stop_risk_pct,
                rk.max_position_notional_pct,
                rk.max_concurrent_same_direction,
            )
            assert actual_row == exp_row

    # Independent precomputed numerical oracle + W8B_C00 vs parity-adjusted W9_C00 bit-identity
    w8b_c00 = build_wave8b_hypothesis_grid(InstitutionalOptionsConfig())[0].config
    w9_c00_parity = replace(
        w9_def[0].config,
        primary_symbols=("SPY", "QQQ"),
        layer2=replace(
            w9_def[0].config.layer2,
            rvol_epoch_reset_dates=w8b_c00.layer2.rvol_epoch_reset_dates,
        ),
    )
    days_p = [
        date(2026, 6, 15),
        date(2026, 6, 16),
        date(2026, 6, 17),
        date(2026, 6, 18),
        date(2026, 6, 19),
        date(2026, 6, 22),
    ]
    spy_p = _make_rth_bars(days_p, base_price=600.0, step_per_bar=0.0, volume=100_000.0)
    qqq_p = _make_rth_bars(days_p, base_price=500.0, step_per_bar=0.0, volume=100_000.0)
    vix_p = _make_rth_bars(days_p, base_price=22.0, step_per_bar=0.0, volume=0.0)
    rsp_p = _make_rth_bars(days_p, base_price=200.0, step_per_bar=0.0, volume=100_000.0)
    d6_p = days_p[-1]
    vix_p.loc[_ts("2026-06-22 09:30:00"), ["open", "high", "low", "close"]] = [
        23.5, 23.6, 23.4, 23.5
    ]
    for hh, mm in ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0), (10, 5)):
        ts_k = to_et_timestamp(datetime.combine(d6_p, time(hh, mm, 0)))
        vix_p.loc[ts_k, ["open", "high", "low", "close"]] = [21.5, 21.6, 21.4, 21.5]
        qqq_p.loc[ts_k, ["open", "high", "low", "close"]] = [501.0, 501.4, 500.8, 501.3]
        rsp_p.loc[ts_k, ["open", "high", "low", "close"]] = [201.0, 201.5, 200.9, 201.4]
    spy_p.loc[_ts("2026-06-22 09:30:00"), ["open", "high", "low", "close"]] = [
        600.0, 600.5, 599.2, 600.0
    ]
    spy_p.loc[_ts("2026-06-22 09:35:00"), ["open", "high", "low", "close"]] = [
        600.0, 600.5, 599.5, 600.0
    ]
    spy_p.loc[_ts("2026-06-22 09:40:00"), ["open", "high", "low", "close"]] = [
        600.0, 600.4, 599.5, 600.0
    ]
    spy_p.loc[_ts("2026-06-22 09:45:00"), ["open", "high", "low", "close", "volume"]] = [
        600.1, 601.5, 600.0, 601.2, 220_000.0
    ]
    exp_p = date(2026, 6, 24)

    class _ParityPort:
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
            ts_q = to_et_timestamp(as_of_et)
            return OptionChainSnapshot(
                as_of_et=ts_q,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q,
                        underlying=underlying,
                        spot=spot_price,
                        expiration=exp_p,
                        right="C",
                        strike=round(spot_price),
                        bid=1.79,
                        ask=1.81,
                        iv=0.22,
                        delta=0.60,
                        oi=5000,
                    ),
                ),
            )

    def _run_p(cfg: InstitutionalOptionsConfig) -> InstitutionalBacktestResult:
        eff = replace(
            cfg,
            layer1=replace(
                cfg.layer1,
                block_calls_in_bear_trend=False,
                exempt_bull_trend_calls_from_positive_gex=True,
            ),
        )
        return InstitutionalShortDteRunner(eff, chain_port=_ParityPort()).run(
            {"SPY": spy_p, "QQQ": qqq_p},
            vix_5m=vix_p,
            breadth_5m=rsp_p,
            start_date="2026-06-22",
        )

    res_w8b0 = _run_p(w8b_c00)
    res_w90 = _run_p(w9_c00_parity)
    assert len(res_w8b0.portfolio.trades) == 1
    tr0 = res_w8b0.portfolio.trades[0]
    tel0 = res_w8b0.telemetry_records[0]
    assert tr0.symbol == "SPY"
    assert tel0.setup_type == "CALL_SETUP_B"
    assert tr0.contracts == 1
    assert tr0.entry_price == pytest.approx(1.81, abs=1e-6)
    assert tel0.weighted_exit_mid == pytest.approx(3.6847, abs=1e-6)
    assert tr0.gross_pnl == pytest.approx(187.47, abs=1e-6)
    assert tr0.commission == pytest.approx(1.30, abs=1e-6)
    assert tr0.net_pnl == pytest.approx(186.17, abs=1e-6)
    assert tr0.exit_reason == "CHART_STOP"
    assert res_w8b0.portfolio.trades == res_w90.portfolio.trades
    assert res_w8b0.telemetry_records == res_w90.telemetry_records
    pd.testing.assert_frame_equal(
        res_w8b0.portfolio.equity_curve, res_w90.portfolio.equity_curve, check_exact=True
    )

    # IWM microstructure checks via select_option_contract_with_reason
    iwm_ts = _ts("2026-06-16 10:00:00")
    iwm_exp = date(2026, 6, 18)
    iwm_spread_chain = OptionChainSnapshot(
        as_of_et=iwm_ts,
        underlying="IWM",
        spot_price=210.0,
        contracts=(
            _make_contract(
                as_of_et=iwm_ts,
                underlying="IWM",
                spot=210.0,
                expiration=iwm_exp,
                right="P",
                strike=210.0,
                bid=1.34,
                ask=1.37,
                iv=0.22,
                delta=-0.52,
                oi=5000,
            ),
        ),
    )
    plan_c01, reason_c01 = select_option_contract_with_reason(
        symbol="IWM",
        direction="PUT",
        chain=iwm_spread_chain,
        config=w9_def[1].config,
    )
    assert plan_c01 is None
    assert reason_c01 == "OPTION_LIQUIDITY_FILTER"
    plan_c06, reason_c06 = select_option_contract_with_reason(
        symbol="IWM",
        direction="PUT",
        chain=iwm_spread_chain,
        config=w9_def[6].config,
    )
    assert plan_c06 is not None
    assert reason_c06 == ""
    assert plan_c06.position_spec.structure == "long_option"

    iwm_ds_chain = OptionChainSnapshot(
        as_of_et=iwm_ts,
        underlying="IWM",
        spot_price=210.0,
        contracts=(
            _make_contract(
                as_of_et=iwm_ts,
                underlying="IWM",
                spot=210.0,
                expiration=iwm_exp,
                right="P",
                strike=210.0,
                bid=2.98,
                ask=3.02,
                iv=0.35,
                delta=-0.60,
                oi=5000,
            ),
            _make_contract(
                as_of_et=iwm_ts,
                underlying="IWM",
                spot=210.0,
                expiration=iwm_exp,
                right="P",
                strike=207.0,
                bid=1.48,
                ask=1.52,
                iv=0.35,
                delta=-0.30,
                oi=5000,
            ),
        ),
    )
    plan_ds_c07, _ = select_option_contract_with_reason(
        symbol="IWM",
        direction="PUT",
        chain=iwm_ds_chain,
        config=w9_def[7].config,
        vix_value=28.0,
        entry_iv_rank=75.0,
    )
    assert plan_ds_c07 is not None
    assert plan_ds_c07.position_spec.structure == "debit_spread"
    plan_ds_c06, _ = select_option_contract_with_reason(
        symbol="IWM",
        direction="PUT",
        chain=iwm_ds_chain,
        config=w9_def[6].config,
        vix_value=28.0,
        entry_iv_rank=75.0,
    )
    assert plan_ds_c06 is not None
    assert plan_ds_c06.position_spec.structure == "long_option"


def test_wave9_m4_cli_universe_union_multiyear_12q_and_primary_symbols(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 9 M4: CLI universe union loads IWM, multiyear_12q labels, and --primary-symbols."""
    q_syn = (
        QuarterSlice("Q1", "2026-06-15", "2026-06-16"),
        QuarterSlice("Q2", "2026-06-17", "2026-06-18"),
        QuarterSlice("Q3", "2026-06-19", "2026-06-22"),
    )
    all_d = [
        date(2026, 6, 15), date(2026, 6, 16),
        date(2026, 6, 17), date(2026, 6, 18),
        date(2026, 6, 19), date(2026, 6, 22),
    ]
    # Keep SPY strictly below VWAP with green/doji bars (so SPY never triggers PUT_SETUP_A
    # while acting as paired_sym for IWM's put gate) and QQQ flat green (zero QQQ trades).
    spy_5m = _make_rth_bars(all_d, base_price=600.0, step_per_bar=0.0, volume=100_000.0)
    qqq_5m = _make_rth_bars(all_d, base_price=500.0, step_per_bar=0.0, volume=100_000.0)
    iwm_5m = _make_rth_bars(all_d, base_price=210.0, step_per_bar=0.0, volume=100_000.0)
    vix_5m = _make_rth_bars(all_d, base_price=18.0, step_per_bar=0.0, volume=0.0)

    for d_i in all_d:
        # 09:30 SPY/QQQ high anchor so subsequent bars sit below VWAP without tagging it
        ts_0 = to_et_timestamp(datetime.combine(d_i, time(9, 30, 0)))
        spy_5m.loc[ts_0, ["open", "high", "low", "close"]] = [605.0, 605.2, 604.8, 605.0]
        qqq_5m.loc[ts_0, ["open", "high", "low", "close"]] = [505.0, 505.2, 504.8, 505.0]
        vix_5m.loc[ts_0, ["open", "high", "low", "close"]] = [17.0, 17.2, 16.8, 17.0]
        # Give IWM a clean PUT_SETUP_A lower-high rejection at VWAP with room inside VWAP_Minus2
        iwm_5m.loc[ts_0, ["open", "high", "low", "close"]] = [210.0, 211.0, 209.0, 210.0]
        iwm_5m.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 35, 0))),
            ["open", "high", "low", "close"],
        ] = [210.5, 211.5, 209.5, 210.5]
        for hh, mm in ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0)):
            ts_k = to_et_timestamp(datetime.combine(d_i, time(hh, mm, 0)))
            vix_5m.loc[ts_k, ["open", "high", "low", "close"]] = [19.5, 19.6, 19.4, 19.5]
        spy_5m.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 45, 0))),
            ["open", "high", "low", "close"],
        ] = [599.9, 600.1, 599.8, 600.0]
        iwm_5m.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 40, 0))),
            ["open", "high", "low", "close"],
        ] = [210.0, 210.35, 209.75, 210.05]
        iwm_5m.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 45, 0))),
            ["open", "high", "low", "close", "volume"],
        ] = [210.0, 210.25, 209.70, 209.85, 220_000.0]

    d_5m = tmp_path / "ohlcv_5m"
    store_5m = RthBarStore(d_5m, timeframe="5m", rth_only=False)
    for sym, df in (("SPY", spy_5m), ("QQQ", qqq_5m), ("IWM", iwm_5m), ("$VIX_BC", vix_5m)):
        store_5m.save_symbol(sym, df)

    d_1m = tmp_path / "ohlcv_1m"
    store_1m = RthBarStore(d_1m, timeframe="1m", rth_only=False)
    for sym, df5 in (("SPY", spy_5m), ("QQQ", qqq_5m), ("IWM", iwm_5m)):
        # Expand each 5m bar into 5 consistent 1m bars so Volume Profile matches 5m ranges
        parts = []
        for offset_m in range(5):
            sub = df5.copy()
            sub.index = pd.DatetimeIndex(df5.index) + pd.Timedelta(minutes=offset_m)
            sub["volume"] = df5["volume"] / 5.0
            parts.append(sub)
        store_1m.save_symbol(sym, pd.concat(parts).sort_index())

    # 2-symbol base config JSON (["SPY", "QQQ"]) to prove CLI loads union with wave9 grid's IWM
    base_2sym_cfg = replace(
        InstitutionalOptionsConfig(),
        primary_symbols=("SPY", "QQQ"),
        daily_trend_bias="BEARISH",
        macro_catalysts_et=(),
        layer1=Layer1Config(positive_gex_sizing_mult=1.0),
        layer2=Layer2Config(
            rvol_min_periods=1,
            enable_put_setup_a=True,
            enable_put_setup_b=False,
            enable_call_setup_a=False,
            enable_call_setup_b=False,
        ),
    )
    cfg_json_path = tmp_path / "base_2sym.json"
    cfg_json_path.write_text(base_2sym_cfg.to_json(), encoding="utf-8")

    w9_two_cands = tuple(
        ShortDteCandidateSpec(
            candidate_id=c.candidate_id,
            complexity_rank=idx,
            description=c.description,
            config=replace(
                c.config,
                account_equity=50_000.0,
                primary_symbols=("SPY", "QQQ", "IWM"),
                daily_trend_bias="BEARISH",
                macro_catalysts_et=(),
                layer1=Layer1Config(positive_gex_sizing_mult=1.0),
                layer2=Layer2Config(
                    rvol_min_periods=1,
                    enable_put_setup_a=True,
                    enable_put_setup_b=False,
                    enable_call_setup_a=False,
                    enable_call_setup_b=False,
                ),
                layer3=replace(
                    c.config.layer3,
                    max_option_spread_pct_of_mid=0.05,
                    max_option_spread_dollars=0.25,
                    allow_high_iv_put_debit_spread=False,
                ),
                risk=RiskLimitsConfig(put_alloc_pct=0.04, put_alloc_max_pct=0.05),
            ),
        )
        for idx, c in enumerate(build_wave9_hypothesis_grid(base_2sym_cfg)[:2])
    )
    q_w4_syn = (
        QuarterSlice("W4_Q1", "2026-06-15", "2026-06-17"),
        QuarterSlice("W4_Q2", "2026-06-18", "2026-06-22"),
    )
    monkeypatch.setattr(wfa_cli_mod, "DEFAULT_WAVE9_MULTIYEAR_QUARTERS", q_syn)
    monkeypatch.setattr(wfa_cli_mod, "DEFAULT_WAVE4_QUARTERS", q_w4_syn)
    monkeypatch.setattr(wfa_cli_mod, "build_wave9_hypothesis_grid", lambda _cfg: w9_two_cands)

    captured_1m_symbols: set[str] = set()
    orig_eval_by_q = wfa_cli_mod.evaluate_candidates_by_quarter

    def _spy_eval_by_q(*args: Any, **kwargs: Any) -> Any:
        b1m = kwargs.get("bars_1m_by_symbol")
        if isinstance(b1m, dict):
            captured_1m_symbols.update(b1m.keys())
        return orig_eval_by_q(*args, **kwargs)

    monkeypatch.setattr(wfa_cli_mod, "evaluate_candidates_by_quarter", _spy_eval_by_q)

    out_12q = tmp_path / "w9_12q_out"
    rc_12q = wfa_cli_main(
        [
            "--config-json", str(cfg_json_path),
            "--data-dir", str(d_5m),
            "--data-1m-dir", str(d_1m),
            "--out-dir", str(out_12q),
            "--grid", "wave9",
            "--quarters", "multiyear_12q",
            "--train-quarters-rolling", "1",
            "--min-is-trades", "1",
        ]
    )
    assert rc_12q == 0
    stdout_12q = capsys.readouterr().out
    assert "WARNING: 1m data" not in stdout_12q
    assert captured_1m_symbols == {"SPY", "QQQ", "IWM"}
    assert "anchored_2fold" in stdout_12q
    assert "rolling_2fold" in stdout_12q
    assert (out_12q / "wfa_anchored_2fold.csv").is_file()
    assert (out_12q / "wfa_rolling_2fold.csv").is_file()
    mat_12q = pd.read_csv(out_12q / "candidate_quarter_matrix.csv")
    assert len(mat_12q) == 6
    assert set(mat_12q["quarter"]) == {"Q1", "Q2", "Q3"}
    oos_df = pd.read_csv(out_12q / "oos_anchored_trade_log.csv")
    assert len(oos_df) > 0
    oos_symbols = [str(sym) for sym in oos_df["symbol"].tolist()]
    assert oos_symbols.count("IWM") > 0
    assert set(oos_symbols) == {"IWM"}

    monkeypatch.setattr(wfa_cli_mod, "evaluate_candidates_by_quarter", orig_eval_by_q)

    # Default --quarters wave4_6q keeps legacy anchored_5fold / rolling_4fold filenames & labels
    # and reports missing 1m coverage for union-added IWM (M4c / M4d).
    d_1m_no_iwm = tmp_path / "ohlcv_1m_no_iwm"
    d_1m_no_iwm.mkdir()
    for sym in ("SPY", "QQQ"):
        (d_1m_no_iwm / f"{sym}_1m.csv").write_bytes((d_1m / f"{sym}_1m.csv").read_bytes())

    out_6q = tmp_path / "w9_6q_out"
    rc_6q = wfa_cli_main(
        [
            "--config-json", str(cfg_json_path),
            "--data-dir", str(d_5m),
            "--data-1m-dir", str(d_1m_no_iwm),
            "--out-dir", str(out_6q),
            "--grid", "wave9",
            "--train-quarters-rolling", "1",
            "--min-is-trades", "1",
        ]
    )
    assert rc_6q == 0
    stdout_6q = capsys.readouterr().out
    assert "WARNING: 1m data for 'IWM' is missing" in stdout_6q
    assert "anchored_5fold" in stdout_6q
    assert "rolling_4fold" in stdout_6q
    assert (out_6q / "wfa_anchored_5fold.csv").is_file()
    assert (out_6q / "wfa_rolling_4fold.csv").is_file()
    mat_6q = pd.read_csv(out_6q / "candidate_quarter_matrix.csv")
    assert len(mat_6q) == 4
    assert set(mat_6q["quarter"]) == {"W4_Q1", "W4_Q2"}

    # backtest_short_dte_options.main --primary-symbols normalization & blank validation
    captured_cfgs: list[InstitutionalOptionsConfig] = []
    orig_runner_cls = bt_cli_mod.InstitutionalShortDteRunner

    class _CapturingRunner(orig_runner_cls):
        def __init__(
            self,
            config: InstitutionalOptionsConfig,
            *,
            chain_port: Any = None,
        ) -> None:
            captured_cfgs.append(config)
            super().__init__(config, chain_port=chain_port)

    monkeypatch.setattr(bt_cli_mod, "InstitutionalShortDteRunner", _CapturingRunner)
    bt_out = tmp_path / "bt_primary_out"
    rc_bt = cli_main(
        [
            "--data-dir", str(d_5m),
            "--out-dir", str(bt_out),
            "--primary-symbols", " spy ", "iwm\t", " SPY",
            "--start-date", "2026-06-22",
            "--end-date", "2026-06-22",
        ]
    )
    assert rc_bt == 0
    assert len(captured_cfgs) == 1
    assert captured_cfgs[0].primary_symbols == ("SPY", "IWM")

    with pytest.raises(
        ValueError, match="--primary-symbols must contain at least one non-empty symbol"
    ):
        cli_main(
            [
                "--data-dir", str(d_5m),
                "--out-dir", str(tmp_path / "bt_bad_out"),
                "--primary-symbols", "   ",
            ]
        )


def test_wave9_m5_three_symbol_hide_the_future_bit_identity() -> None:
    """Wave 9 M5: 10-session SPY/QQQ/IWM + RSP + $VIX_BC Hide-the-Future under W9_C11."""
    w9_c11 = build_wave9_hypothesis_grid(InstitutionalOptionsConfig())[11].config
    w9_c11 = replace(
        w9_c11,
        daily_trend_bias="BULLISH",
        macro_catalysts_et=(),
        layer1=replace(
            w9_c11.layer1,
            block_calls_in_bear_trend=False,
            exempt_bull_trend_calls_from_positive_gex=True,
        ),
    )
    days_10 = [
        date(2026, 6, 8),
        date(2026, 6, 9),
        date(2026, 6, 10),
        date(2026, 6, 11),
        date(2026, 6, 12),
        date(2026, 6, 15),
        date(2026, 6, 16),
        date(2026, 6, 17),
        date(2026, 6, 18),
        date(2026, 6, 19),
    ]
    cutoff_date = days_10[6].isoformat()  # sessions 1..7 prefix, sessions 8..10 shocked

    def _build_10s_data(*, shock_tail: bool) -> tuple[
        dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame
    ]:
        spy = _make_rth_bars(days_10, base_price=600.0, step_per_bar=0.0, volume=100_000.0)
        qqq = _make_rth_bars(days_10, base_price=500.0, step_per_bar=0.0, volume=100_000.0)
        iwm = _make_rth_bars(days_10, base_price=210.0, step_per_bar=0.0, volume=100_000.0)
        rsp = _make_rth_bars(days_10, base_price=200.0, step_per_bar=0.0, volume=100_000.0)
        vix = _make_rth_bars(days_10, base_price=18.0, step_per_bar=0.0, volume=0.0)

        # Trigger CALL_SETUP_B ORB breakout on BOTH SPY and IWM on sessions 6 and 7 (2026-06-15, 16)
        for d_trig in (days_10[5], days_10[6]):
            ts_0 = to_et_timestamp(datetime.combine(d_trig, time(9, 30, 0)))
            vix.loc[ts_0, ["open", "high", "low", "close"]] = [19.5, 19.6, 19.4, 19.5]
            for hh, mm in ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0), (10, 5)):
                ts_k = to_et_timestamp(datetime.combine(d_trig, time(hh, mm, 0)))
                vix.loc[ts_k, ["open", "high", "low", "close"]] = [17.0, 17.1, 16.9, 17.0]
                qqq.loc[ts_k, ["open", "high", "low", "close"]] = [501.0, 501.4, 500.8, 501.3]
                rsp.loc[ts_k, ["open", "high", "low", "close"]] = [201.0, 201.4, 200.9, 201.3]
            for df_sym, base_px in ((spy, 600.0), (iwm, 210.0)):
                df_sym.loc[ts_0, ["open", "high", "low", "close"]] = [
                    base_px, base_px + 0.5, base_px - 0.8, base_px
                ]
                df_sym.loc[
                    to_et_timestamp(datetime.combine(d_trig, time(9, 35, 0))),
                    ["open", "high", "low", "close"],
                ] = [base_px, base_px + 0.5, base_px - 0.5, base_px]
                df_sym.loc[
                    to_et_timestamp(datetime.combine(d_trig, time(9, 40, 0))),
                    ["open", "high", "low", "close"],
                ] = [base_px, base_px + 0.4, base_px - 0.5, base_px]
                df_sym.loc[
                    to_et_timestamp(datetime.combine(d_trig, time(9, 45, 0))),
                    ["open", "high", "low", "close", "volume"],
                ] = [base_px + 0.1, base_px + 1.5, base_px, base_px + 1.35, 220_000.0]

        if shock_tail:
            tail_dates = set(days_10[7:])
            for df_sym in (spy, qqq, iwm, rsp):
                m_tail = pd.DatetimeIndex(df_sym.index).date
                mask = [d in tail_dates for d in m_tail]
                df_sym.loc[mask, ["open", "high", "low", "close"]] *= 0.70
            m_vix = [d in tail_dates for d in pd.DatetimeIndex(vix.index).date]
            vix.loc[m_vix, ["open", "high", "low", "close"]] = 65.0

        return {"SPY": spy, "QQQ": qqq, "IWM": iwm}, rsp, vix

    class _ThreeSymPort:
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
            ts_q = to_et_timestamp(as_of_et)
            exp_d = ts_q.date() + timedelta(days=2)
            if exp_d.weekday() >= 5:
                exp_d += timedelta(days=7 - exp_d.weekday())
            return OptionChainSnapshot(
                as_of_et=ts_q,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q,
                        underlying=underlying,
                        spot=spot_price,
                        expiration=exp_d,
                        right="C",
                        strike=round(spot_price),
                        bid=1.49,
                        ask=1.51,
                        iv=0.22,
                        delta=0.60,
                        oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts_q,
                        underlying=underlying,
                        spot=spot_price,
                        expiration=exp_d,
                        right="P",
                        strike=round(spot_price),
                        bid=1.49,
                        ask=1.51,
                        iv=0.22,
                        delta=-0.52,
                        oi=5000,
                    ),
                ),
            )

    bars_base, rsp_base, vix_base = _build_10s_data(shock_tail=False)
    bars_shock, rsp_shock, vix_shock = _build_10s_data(shock_tail=True)

    res_base = InstitutionalShortDteRunner(w9_c11, chain_port=_ThreeSymPort()).run(
        bars_base,
        vix_5m=vix_base,
        breadth_5m=rsp_base,
        start_date=days_10[0].isoformat(),
        end_date=days_10[-1].isoformat(),
    )
    res_shock = InstitutionalShortDteRunner(w9_c11, chain_port=_ThreeSymPort()).run(
        bars_shock,
        vix_5m=vix_shock,
        breadth_5m=rsp_shock,
        start_date=days_10[0].isoformat(),
        end_date=days_10[-1].isoformat(),
    )

    pref_trades_base = [t for t in res_base.portfolio.trades if t.session_date <= cutoff_date]
    pref_trades_shock = [t for t in res_shock.portfolio.trades if t.session_date <= cutoff_date]
    assert {"SPY", "IWM"}.issubset({t.symbol for t in pref_trades_base})
    assert pref_trades_base == pref_trades_shock

    pref_tel_base = [
        r for r in res_base.telemetry_records if r.entry_timestamp_et[:10] <= cutoff_date
    ]
    pref_tel_shock = [
        r for r in res_shock.telemetry_records if r.entry_timestamp_et[:10] <= cutoff_date
    ]
    assert pref_tel_base == pref_tel_shock

    eq_base = res_base.portfolio.equity_curve.loc[
        res_base.portfolio.equity_curve["session_date"] <= cutoff_date
    ].reset_index(drop=True)
    eq_shock = res_shock.portfolio.equity_curve.loc[
        res_shock.portfolio.equity_curve["session_date"] <= cutoff_date
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(eq_base, eq_shock, check_exact=True)



def _make_wave10_call_a_bars(
    days: list[date],
    *,
    spy_base: float = 600.0,
    qqq_base: float = 500.0,
    rsp_base: float = 200.0,
    vix_base: float = 12.2,
    trigger_days: tuple[date, ...],
    trigger_put_on_days: tuple[date, ...] = (),
    shock_tail_from: int | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Build deterministic RTH 5m bars triggering CALL_SETUP_A (and optional PUT_SETUP_A)."""
    spy = _make_rth_bars(days, base_price=spy_base, step_per_bar=0.0, volume=100_000.0)
    qqq = _make_rth_bars(days, base_price=qqq_base, step_per_bar=0.0, volume=100_000.0)
    rsp = _make_rth_bars(days, base_price=rsp_base, step_per_bar=0.0, volume=100_000.0)
    vix = _make_rth_bars(days, base_price=vix_base, step_per_bar=0.0, volume=0.0)

    # Give prior day a gentle uptrend for CAUSAL_SMA & distinct PDL/PDH
    for idx_d, d_i in enumerate(days):
        drift = float(idx_d) * 0.25
        m_d = pd.DatetimeIndex(spy.index).date == d_i
        for df_s, base_p in ((spy, spy_base), (qqq, qqq_base), (rsp, rsp_base)):
            df_s.loc[m_d, ["open", "high", "low", "close"]] = [
                base_p + drift,
                base_p + drift + 0.30,
                base_p + drift - 0.30,
                base_p + drift,
            ]

    for d_trig in trigger_days:
        idx_t = days.index(d_trig)
        prev_d = days[idx_t - 1]
        prev_mask = pd.DatetimeIndex(spy.index).date == prev_d
        spy_pdl = float(spy.loc[prev_mask, "low"].min())
        drift_t = float(idx_t) * 0.25
        mid_p = spy_base + drift_t
        q_mid = qqq_base + drift_t
        r_mid = rsp_base + drift_t
        # Lift prior-session PDH cleanly above the reclaim spot so target ladder has T1/T2 room
        ts_prev_hi = to_et_timestamp(datetime.combine(prev_d, time(15, 0, 0)))
        spy.loc[ts_prev_hi, ["open", "high", "low", "close"]] = [
            mid_p + 1.0, mid_p + 4.5, mid_p + 0.5, mid_p + 2.0
        ]
        # Shift earlier warmup sessions lower so composite VP HVN does not trap spot
        for prev_i in range(max(0, idx_t - 1)):
            m_prev = pd.DatetimeIndex(spy.index).date == days[prev_i]
            spy.loc[m_prev, ["open", "high", "low", "close"]] = [
                spy_base - 8.0, spy_base - 7.0, spy_base - 9.0, spy_base - 8.0
            ]

        ts_0 = to_et_timestamp(datetime.combine(d_trig, time(9, 30, 0)))
        vix.loc[ts_0, ["open", "high", "low", "close"]] = [
            vix_base + 0.8, vix_base + 0.9, vix_base + 0.7, vix_base + 0.8
        ]
        # Keep SPY above/around VWAP early, then sweep PDL on 09:45 and reclaim on 09:50
        for step_k, (hh, mm) in enumerate(
            ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0), (10, 5), (10, 10))
        ):
            ts_k = to_et_timestamp(datetime.combine(d_trig, time(hh, mm, 0)))
            vix.loc[ts_k, ["open", "high", "low", "close"]] = [
                vix_base, vix_base + 0.1, vix_base - 0.1, vix_base
            ]
            # Ramp paired (QQQ) and breadth (RSP) smoothly so both > VWAP and 3-bar impulse >= 0.08%
            ramp = 0.15 + min(step_k, 4) * 0.25
            qqq.loc[ts_k, ["open", "high", "low", "close"]] = [
                q_mid + ramp - 0.10, q_mid + ramp + 0.10, q_mid + ramp - 0.20, q_mid + ramp
            ]
            rsp.loc[ts_k, ["open", "high", "low", "close"]] = [
                r_mid + ramp - 0.10, r_mid + ramp + 0.10, r_mid + ramp - 0.20, r_mid + ramp
            ]
        # 09:30-09:40 keep SPY slightly above spy_pdl with wide range so 09:50 reclaim
        # clears BOTH VWAP and primary_ret_nbar >= 0.0008 while staying inside vwap_plus2.
        spy.loc[ts_0, ["open", "high", "low", "close"]] = [
            mid_p, mid_p + 0.90, spy_pdl + 0.10, mid_p - 0.25
        ]
        spy.loc[
            to_et_timestamp(datetime.combine(d_trig, time(9, 35, 0))),
            ["open", "high", "low", "close"],
        ] = [mid_p - 0.25, mid_p + 0.10, mid_p - 0.45, mid_p - 0.30]
        spy.loc[
            to_et_timestamp(datetime.combine(d_trig, time(9, 40, 0))),
            ["open", "high", "low", "close"],
        ] = [mid_p - 0.30, mid_p + 0.05, mid_p - 0.40, mid_p - 0.20]
        spy.loc[
            to_et_timestamp(datetime.combine(d_trig, time(9, 45, 0))),
            ["open", "high", "low", "close", "volume"],
        ] = [mid_p - 0.10, mid_p, spy_pdl - 0.45, spy_pdl - 0.15, 160_000.0]
        spy.loc[
            to_et_timestamp(datetime.combine(d_trig, time(9, 50, 0))),
            ["open", "high", "low", "close", "volume"],
        ] = [spy_pdl - 0.05, mid_p + 0.65, spy_pdl - 0.10, mid_p + 0.40, 240_000.0]
        # Keep later bars flat at reclaim level so chart stop stays untouched
        for hh, mm in ((9, 55), (10, 0), (10, 5), (10, 10), (10, 15), (10, 20)):
            ts_k = to_et_timestamp(datetime.combine(d_trig, time(hh, mm, 0)))
            spy.loc[ts_k, ["open", "high", "low", "close"]] = [
                mid_p + 0.40, mid_p + 0.60, mid_p + 0.25, mid_p + 0.45
            ]

    for d_put in trigger_put_on_days:
        idx_p = days.index(d_put)
        drift_p = float(idx_p) * 0.25
        mid_p = spy_base + drift_p
        q_mid = qqq_base + drift_p
        r_mid = rsp_base + drift_p
        # Shift earlier warmup sessions higher so composite VP HVN does not trap spot
        for prev_i in range(max(0, idx_p - 1)):
            m_prev_s = pd.DatetimeIndex(spy.index).date == days[prev_i]
            spy.loc[m_prev_s, ["open", "high", "low", "close"]] = [
                spy_base + 8.0, spy_base + 9.0, spy_base + 7.0, spy_base + 8.0
            ]
            qqq.loc[m_prev_s, ["open", "high", "low", "close"]] = [
                qqq_base + 8.0, qqq_base + 9.0, qqq_base + 7.0, qqq_base + 8.0
            ]
        # Move prior day's entire volume profile above spot so HVN does not trap spot
        m_prev_day = pd.DatetimeIndex(spy.index).date == days[idx_p - 1]
        spy.loc[m_prev_day, ["open", "high", "low", "close"]] = [
            mid_p + 4.0, mid_p + 5.0, mid_p + 3.0, mid_p + 4.0
        ]
        qqq.loc[m_prev_day, ["open", "high", "low", "close"]] = [
            q_mid + 4.0, q_mid + 5.0, q_mid + 3.0, q_mid + 4.0
        ]
        ts_0 = to_et_timestamp(datetime.combine(d_put, time(9, 30, 0)))
        vix.loc[ts_0, ["open", "high", "low", "close"]] = [
            vix_base - 0.8, vix_base - 0.7, vix_base - 0.9, vix_base - 0.8
        ]
        spy.loc[ts_0, ["open", "high", "low", "close"]] = [
            mid_p + 1.0, mid_p + 1.5, mid_p + 0.5, mid_p + 1.0
        ]
        qqq.loc[ts_0, ["open", "high", "low", "close"]] = [
            q_mid + 3.0, q_mid + 3.2, q_mid + 2.8, q_mid + 3.0
        ]
        rsp.loc[ts_0, ["open", "high", "low", "close"]] = [
            r_mid + 3.0, r_mid + 3.2, r_mid + 2.8, r_mid + 3.0
        ]
        for hh, mm in ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0), (10, 5), (10, 10)):
            ts_k = to_et_timestamp(datetime.combine(d_put, time(hh, mm, 0)))
            vix.loc[ts_k, ["open", "high", "low", "close"]] = [
                vix_base, vix_base + 0.1, vix_base - 0.1, vix_base
            ]
            qqq.loc[ts_k, ["open", "high", "low", "close"]] = [
                q_mid - 0.5, q_mid - 0.3, q_mid - 0.7, q_mid - 0.6
            ]
            rsp.loc[ts_k, ["open", "high", "low", "close"]] = [
                r_mid - 0.5, r_mid - 0.3, r_mid - 0.7, r_mid - 0.6
            ]
        spy.loc[
            to_et_timestamp(datetime.combine(d_put, time(9, 40, 0))),
            ["open", "high", "low", "close", "volume"],
        ] = [mid_p + 0.4, mid_p + 1.1, mid_p + 0.2, mid_p + 0.6, 150_000.0]
        spy.loc[
            to_et_timestamp(datetime.combine(d_put, time(9, 45, 0))),
            ["open", "high", "low", "close", "volume"],
        ] = [mid_p + 0.6, mid_p + 0.85, mid_p - 0.2, mid_p - 0.1, 240_000.0]
        for hh, mm in ((9, 50), (9, 55), (10, 0), (10, 5), (10, 10), (10, 15), (10, 20)):
            ts_k = to_et_timestamp(datetime.combine(d_put, time(hh, mm, 0)))
            spy.loc[ts_k, ["open", "high", "low", "close"]] = [
                mid_p - 0.1, mid_p + 0.05, mid_p - 0.4, mid_p - 0.2
            ]

    if shock_tail_from is not None:
        tail_dates = set(days[shock_tail_from:])
        for df_s in (spy, qqq, rsp, vix):
            mask_t = [d_x in tail_dates for d_x in pd.DatetimeIndex(df_s.index).date]
            df_s.loc[mask_t, ["open", "high", "low", "close"]] *= 10.0
            df_s.loc[mask_t, "volume"] *= 100.0

    return {"SPY": spy, "QQQ": qqq}, rsp, vix


def _wave10_far_walls(
    ts_q: pd.Timestamp,
    underlying: str,
    spot_price: float,
    exp_d: date,
) -> tuple[OptionContract, OptionContract]:
    """Place OTM call/put GEX walls +-8 dollars away so ATM entries clear wall-room checks."""
    k0 = round(spot_price)
    return (
        _make_contract(
            as_of_et=ts_q, underlying=underlying, spot=spot_price,
            expiration=exp_d, right="C", strike=k0 + 8.0,
            bid=0.10, ask=0.11, iv=0.18, delta=0.10, gamma=0.05, oi=50_000,
        ),
        _make_contract(
            as_of_et=ts_q, underlying=underlying, spot=spot_price,
            expiration=exp_d, right="P", strike=k0 - 8.0,
            bid=0.10, ask=0.11, iv=0.18, delta=-0.10, gamma=0.05, oi=50_000,
        ),
    )


def test_wave10_m2_grid_ablation_and_control_oracle_parity() -> None:
    """Wave 10 M2: exact 12-row grid ablation, orthogonal branches, and W9_C01 control parity."""
    canon_cfg = InstitutionalOptionsConfig.from_json_file(
        Path("outputs/canonical_tier13_short_dte.json")
    )
    w10_def = build_wave10_hypothesis_grid(InstitutionalOptionsConfig())
    w10_canon = build_wave10_hypothesis_grid(canon_cfg)
    w9_canon = build_wave9_hypothesis_grid(canon_cfg)

    expected_ids = (
        "W10_C00_2sym_no_call_b_control",
        "W10_C01_2sym_call_a_vix115",
        "W10_C02_2sym_call_a_vix115_posgex",
        "W10_C03_2sym_call_a_unlock_ratchet25",
        "W10_C04_2sym_call_a_hammer_put_b_dryup",
        "W10_C05_2sym_call_a_unlock_stoprisk150",
        "W10_C06_spy_no_call_b_control",
        "W10_C07_spy_call_a_vix115",
        "W10_C08_spy_call_a_vix115_posgex",
        "W10_C09_spy_call_a_unlock_ratchet25",
        "W10_C10_spy_call_a_hammer_put_b_dryup",
        "W10_C11_spy_call_a_unlock_stoprisk150",
    )
    assert tuple(c.candidate_id for c in w10_def) == expected_ids
    assert tuple(c.candidate_id for c in w10_canon) == expected_ids
    assert tuple(c.complexity_rank for c in w10_def) == tuple(range(12))
    assert tuple(c.complexity_rank for c in w10_canon) == tuple(range(12))

    assert len(w10_def[0].config.opex_dates) == 18
    assert len(w10_def[0].config.macro_catalysts_et) == 47
    assert len(w10_canon[0].config.opex_dates) == 36
    assert len(w10_canon[0].config.macro_catalysts_et) == 98

    def _ablation_row(cfg: InstitutionalOptionsConfig) -> tuple[Any, ...]:
        return (
            cfg.primary_symbols,
            cfg.layer1.min_vix_entry_call,
            cfg.layer1.exempt_bull_trend_calls_from_positive_gex,
            cfg.risk.call_single_contract_ratchet_arm_pct,
            cfg.risk.call_single_contract_ratchet_floor_pct,
            cfg.layer2.call_setup_a_sweep_min_rvol,
            cfg.layer2.enable_call_setup_a_stopping_hammer,
            cfg.layer2.call_setup_a_hammer_min_lower_wick,
            cfg.layer2.call_setup_a_hammer_min_clv,
            cfg.layer2.call_setup_a_hammer_min_rvol,
            cfg.layer2.put_setup_b_require_retest_volume_dryup,
            cfg.risk.sizing_mode,
            cfg.risk.put_stop_risk_pct,
            cfg.risk.call_stop_risk_pct,
            cfg.risk.max_position_notional_pct,
        )

    def _base_guardrails(cfg: InstitutionalOptionsConfig) -> None:
        assert cfg.account_equity == 10_000.0
        assert cfg.layer2.rvol_epoch_reset_dates == ()
        assert cfg.layer3.max_option_spread_pct_of_mid == 0.02
        assert cfg.layer3.spread_width_min_dollars == 5.0
        assert cfg.layer2.macro_pivot_stop_buffer_dollars == 1.0
        assert cfg.layer2.enable_call_setup_a is True
        assert cfg.layer2.enable_call_setup_b is False
        assert cfg.layer1.min_vix_entry == 16.0
        assert cfg.layer1.max_vix_entry == 25.0
        assert cfg.layer2.call_max_vix_vwap_ratio == 1.0

    expected_2sym_rows: tuple[tuple[Any, ...], ...] = (
        (
            ("SPY", "QQQ"), 13.5, False, None, None, 0.0, False,
            0.55, 0.65, 1.50, False, "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            ("SPY", "QQQ"), 11.5, False, None, None, 0.0, False,
            0.55, 0.65, 1.50, False, "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            ("SPY", "QQQ"), 11.5, True, None, None, 0.0, False,
            0.55, 0.65, 1.50, False, "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            ("SPY", "QQQ"), 11.5, True, 0.25, 0.12, 0.0, False,
            0.55, 0.65, 1.50, False, "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            ("SPY", "QQQ"), 11.5, True, 0.25, 0.12, 0.0, True,
            0.55, 0.65, 1.50, True, "NOTIONAL_ALLOC", None, None, None,
        ),
        (
            ("SPY", "QQQ"), 11.5, True, 0.25, 0.12, 0.0, False,
            0.55, 0.65, 1.50, False, "STOP_RISK_PCT", 0.0150, 0.0120, 0.065,
        ),
    )
    expected_all_rows = expected_2sym_rows + tuple(
        ((("SPY",),) + row[1:]) for row in expected_2sym_rows
    )

    for grid in (w10_def, w10_canon):
        for spec, exp_row in zip(grid, expected_all_rows, strict=True):
            _base_guardrails(spec.config)
            assert _ablation_row(spec.config) == exp_row
        for i in range(6):
            assert grid[i + 6].config == replace(grid[i].config, primary_symbols=("SPY",))
        # W10_C05 branches orthogonally from W10_C03; W10_C11 from W10_C09
        for b_idx, p_idx in ((5, 3), (11, 9)):
            branch = grid[b_idx].config
            parent = grid[p_idx].config
            assert branch.layer2.enable_call_setup_a_stopping_hammer is False
            assert branch.layer2.put_setup_b_require_retest_volume_dryup is False
            assert branch.layer1.min_vix_entry_call == parent.layer1.min_vix_entry_call == 11.5
            assert (
                branch.layer1.exempt_bull_trend_calls_from_positive_gex
                == parent.layer1.exempt_bull_trend_calls_from_positive_gex
                is True
            )
            assert (
                branch.risk.call_single_contract_ratchet_arm_pct
                == parent.risk.call_single_contract_ratchet_arm_pct
                == 0.25
            )
            assert (
                branch.risk.call_single_contract_ratchet_floor_pct
                == parent.risk.call_single_contract_ratchet_floor_pct
                == 0.12
            )
            assert branch.risk.sizing_mode == "STOP_RISK_PCT"
            assert branch.risk.put_stop_risk_pct == 0.0150
            assert branch.risk.call_stop_risk_pct == 0.0120
            assert branch.risk.max_position_notional_pct == 0.065

    w9_c01_2sym = replace(w9_canon[1].config, primary_symbols=("SPY", "QQQ"))
    assert w10_canon[0].config == w9_c01_2sym

    # Deterministic end-to-end trade parity between W10_C00 and W9_C01(SPY, QQQ)
    days = [date(2026, 6, 8) + timedelta(days=i) for i in range(12)]
    b_days = [d for d in days if d.weekday() < 5][:7]
    bars_5m, rsp_5m, vix_5m = _make_wave10_call_a_bars(
        b_days, vix_base=18.0, trigger_days=(), trigger_put_on_days=(b_days[6],)
    )

    class _W10OraclePort:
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
            ts_q = to_et_timestamp(as_of_et)
            exp_d = ts_q.date() + timedelta(days=2)
            if exp_d.weekday() >= 5:
                exp_d += timedelta(days=7 - exp_d.weekday())
            return OptionChainSnapshot(
                as_of_et=ts_q,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="C", strike=round(spot_price),
                        bid=2.48, ask=2.52, iv=0.18, delta=0.60, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="P", strike=round(spot_price),
                        bid=2.48, ask=2.52, iv=0.18, delta=-0.52, oi=5000,
                    ),
                    *_wave10_far_walls(ts_q, underlying, spot_price, exp_d),
                ),
            )

    res_w10 = InstitutionalShortDteRunner(w10_canon[0].config, chain_port=_W10OraclePort()).run(
        bars_5m,
        vix_5m=vix_5m,
        breadth_5m=rsp_5m,
        start_date=b_days[6].isoformat(),
        end_date=b_days[6].isoformat(),
    )
    res_w9 = InstitutionalShortDteRunner(w9_c01_2sym, chain_port=_W10OraclePort()).run(
        bars_5m,
        vix_5m=vix_5m,
        breadth_5m=rsp_5m,
        start_date=b_days[6].isoformat(),
        end_date=b_days[6].isoformat(),
    )
    assert res_w10.portfolio.trades == res_w9.portfolio.trades
    assert res_w10.telemetry_records == res_w9.telemetry_records
    pd.testing.assert_frame_equal(
        res_w10.portfolio.equity_curve, res_w9.portfolio.equity_curve, check_exact=True
    )
    assert len(res_w10.portfolio.trades) == 1
    assert len(res_w10.telemetry_records) == 1
    tr = res_w10.portfolio.trades[0]
    tel = res_w10.telemetry_records[0]
    assert tr.symbol == "QQQ"
    assert tel.setup_type == "PUT_SETUP_A"
    assert tel.contracts == 1
    assert tr.entry_price == pytest.approx(2.51)
    assert tel.weighted_exit_mid == pytest.approx(2.4978)
    assert tr.gross_pnl == pytest.approx(-1.22)
    assert tr.commission == pytest.approx(1.30)
    assert tr.net_pnl == pytest.approx(-2.52)
    assert tel.exit_reason == "CHART_STOP"


def test_wave10_m3_call_a_rungs_vix_posgex_and_ratchet_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 10 M3: orthogonal VIX floor, POSITIVE_GEX exemption/haircut & 1-lot CALL ratchet."""
    canon_cfg = InstitutionalOptionsConfig.from_json_file(
        Path("outputs/canonical_tier13_short_dte.json")
    )
    w10 = build_wave10_hypothesis_grid(canon_cfg)
    c00, c01, c02, c03 = (w10[i].config for i in range(4))

    days_cal = [date(2026, 6, 8) + timedelta(days=i) for i in range(14)]
    b_days = [d for d in days_cal if d.weekday() < 5][:8]
    target_d = b_days[6]

    def _simple_port(bid: float, ask: float) -> Any:
        class _Port:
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
                ts_q = to_et_timestamp(as_of_et)
                exp_d = ts_q.date() + timedelta(days=2)
                if exp_d.weekday() >= 5:
                    exp_d += timedelta(days=7 - exp_d.weekday())
                return OptionChainSnapshot(
                    as_of_et=ts_q,
                    underlying=underlying,
                    spot_price=spot_price,
                    contracts=(
                        _make_contract(
                            as_of_et=ts_q, underlying=underlying, spot=spot_price,
                            expiration=exp_d, right="C", strike=round(spot_price),
                            bid=bid, ask=ask, iv=0.18, delta=0.60, oi=5000,
                        ),
                        _make_contract(
                            as_of_et=ts_q, underlying=underlying, spot=spot_price,
                            expiration=exp_d, right="P", strike=round(spot_price),
                            bid=bid, ask=ask, iv=0.18, delta=-0.52, oi=5000,
                        ),
                        *_wave10_far_walls(ts_q, underlying, spot_price, exp_d),
                    ),
                )

        return _Port()

    # 1. Rung 1 (W10_C00 vs W10_C01): VIX = 12.2
    c00_bull = replace(
        c00, daily_trend_bias="BULLISH", layer1=replace(c00.layer1, daily_trend_mode="STATIC")
    )
    c01_bull_r1 = replace(
        c01, daily_trend_bias="BULLISH", layer1=replace(c01.layer1, daily_trend_mode="STATIC")
    )
    bars_call, rsp_call, vix_122 = _make_wave10_call_a_bars(
        b_days, vix_base=12.2, trigger_days=(target_d,)
    )
    res_c00_vix = InstitutionalShortDteRunner(c00_bull, chain_port=_simple_port(2.48, 2.52)).run(
        bars_call, vix_5m=vix_122, breadth_5m=rsp_call,
        start_date=target_d.isoformat(), end_date=target_d.isoformat(),
    )
    assert len(res_c00_vix.portfolio.trades) == 0
    assert any(r.reject_reason == "VIX_BELOW_MIN" for r in res_c00_vix.portfolio.rejected_trades)

    res_c01_vix = InstitutionalShortDteRunner(c01_bull_r1, chain_port=_simple_port(2.48, 2.52)).run(
        bars_call, vix_5m=vix_122, breadth_5m=rsp_call,
        start_date=target_d.isoformat(), end_date=target_d.isoformat(),
    )
    assert len(res_c01_vix.portfolio.trades) == 1
    assert res_c01_vix.telemetry_records[0].setup_type == "CALL_SETUP_A"

    # PUT at VIX = 12.2 still rejects with VIX_BELOW_MIN under both W10_C00 and W10_C01
    bars_put, rsp_put, vix_put_122 = _make_wave10_call_a_bars(
        b_days, vix_base=12.2, trigger_days=(), trigger_put_on_days=(target_d,)
    )
    for cfg_p in (c00, c01):
        res_p = InstitutionalShortDteRunner(cfg_p, chain_port=_simple_port(2.48, 2.52)).run(
            bars_put, vix_5m=vix_put_122, breadth_5m=rsp_put,
            start_date=target_d.isoformat(), end_date=target_d.isoformat(),
        )
        assert len(res_p.portfolio.trades) == 0
        assert any(
            r.reject_reason == "VIX_BELOW_MIN" and r.direction == "short"
            for r in res_p.portfolio.rejected_trades
        )

    # 2. Rung 2 (W10_C01 vs W10_C02): POSITIVE_GEX exemption & $4.95 ($495) haircut control
    class _PosGex495Port:
        def __init__(self, pin_offset: float) -> None:
            self._pin_offset = pin_offset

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
            ts_q = to_et_timestamp(as_of_et)
            exp_d = ts_q.date() + timedelta(days=2)
            if exp_d.weekday() >= 5:
                exp_d += timedelta(days=7 - exp_d.weekday())
            k0 = round(spot_price)
            contracts: list[OptionContract] = [
                _make_contract(
                    as_of_et=ts_q, underlying=underlying, spot=spot_price,
                    expiration=exp_d, right="C", strike=k0,
                    bid=4.93, ask=4.95, iv=0.18, delta=0.60, gamma=0.02, oi=1_000,
                ),
                _make_contract(
                    as_of_et=ts_q, underlying=underlying, spot=spot_price,
                    expiration=exp_d, right="C", strike=k0 + self._pin_offset,
                    bid=3.00, ask=3.04, iv=0.18,
                    delta=0.60 if self._pin_offset < 0 else 0.30, gamma=0.08, oi=250_000,
                ),
                _make_contract(
                    as_of_et=ts_q, underlying=underlying, spot=spot_price,
                    expiration=exp_d, right="C", strike=k0 + self._pin_offset * 2.0,
                    bid=1.50, ask=1.52, iv=0.18,
                    delta=0.65 if self._pin_offset < 0 else 0.20, gamma=0.02, oi=1_000,
                ),
                _make_contract(
                    as_of_et=ts_q, underlying=underlying, spot=spot_price,
                    expiration=exp_d, right="P", strike=k0,
                    bid=4.93, ask=4.95, iv=0.18, delta=-0.52, gamma=0.02, oi=1_000,
                ),
                _make_contract(
                    as_of_et=ts_q, underlying=underlying, spot=spot_price,
                    expiration=exp_d, right="C", strike=k0 + 8.0,
                    bid=0.10, ask=0.11, iv=0.18, delta=0.10, gamma=0.05, oi=50_000,
                ),
                _make_contract(
                    as_of_et=ts_q, underlying=underlying, spot=spot_price,
                    expiration=exp_d, right="P", strike=k0 - 8.0,
                    bid=0.10, ask=0.11, iv=0.18, delta=-0.10, gamma=0.05, oi=50_000,
                ),
            ]
            if self._pin_offset > 0:
                contracts.append(
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="P", strike=k0 + self._pin_offset,
                        bid=2.00, ask=2.02, iv=0.18, delta=-0.50, gamma=0.08, oi=100_000,
                    )
                )
            return OptionChainSnapshot(
                as_of_et=ts_q, underlying=underlying, spot_price=spot_price,
                contracts=tuple(contracts),
            )

    c01_bull = replace(
        c01, daily_trend_bias="BULLISH", layer1=replace(c01.layer1, daily_trend_mode="STATIC")
    )
    c02_bull = replace(
        c02, daily_trend_bias="BULLISH", layer1=replace(c02.layer1, daily_trend_mode="STATIC")
    )
    res_c01_pg = InstitutionalShortDteRunner(c01_bull, chain_port=_PosGex495Port(-5.0)).run(
        bars_call, vix_5m=vix_122, breadth_5m=rsp_call,
        start_date=target_d.isoformat(), end_date=target_d.isoformat(),
    )
    assert len(res_c01_pg.portfolio.trades) == 0
    assert any(
        r.reject_reason == "POSITIVE_GEX_AGAINST_PIN"
        for r in res_c01_pg.portfolio.rejected_trades
    )

    res_c02_pg = InstitutionalShortDteRunner(c02_bull, chain_port=_PosGex495Port(-5.0)).run(
        bars_call, vix_5m=vix_122, breadth_5m=rsp_call,
        start_date=target_d.isoformat(), end_date=target_d.isoformat(),
    )
    assert len(res_c02_pg.portfolio.trades) == 1
    assert res_c02_pg.telemetry_records[0].contracts == 1
    assert not any(
        r.reject_reason == "POSITIVE_GEX_AGAINST_PIN"
        for r in res_c02_pg.portfolio.rejected_trades
    )

    # Negative controls: BEARISH / NEUTRAL CALL with spot > pin + 0.25 -> POSITIVE_GEX_AGAINST_PIN
    for bad_bias in ("BEARISH", "NEUTRAL"):
        cfg_bad = replace(
            c02,
            daily_trend_bias=bad_bias,
            layer1=replace(
                c02.layer1,
                daily_trend_mode="STATIC",
                block_calls_in_bear_trend=False,
            ),
        )
        res_bad = InstitutionalShortDteRunner(cfg_bad, chain_port=_PosGex495Port(-5.0)).run(
            bars_call, vix_5m=vix_122, breadth_5m=rsp_call,
            start_date=target_d.isoformat(), end_date=target_d.isoformat(),
        )
        assert len(res_bad.portfolio.trades) == 0
        assert any(
            r.reject_reason == "POSITIVE_GEX_AGAINST_PIN"
            for r in res_bad.portfolio.rejected_trades
        )

    # Negative control: PUT with spot < pin - 0.25 -> POSITIVE_GEX_AGAINST_PIN (at VIX=18)
    bars_put18, rsp_put18, vix_put18 = _make_wave10_call_a_bars(
        b_days, vix_base=18.0, trigger_days=(), trigger_put_on_days=(target_d,)
    )
    res_put_pg = InstitutionalShortDteRunner(c02_bull, chain_port=_PosGex495Port(5.0)).run(
        bars_put18, vix_5m=vix_put18, breadth_5m=rsp_put18,
        start_date=target_d.isoformat(), end_date=target_d.isoformat(),
    )
    assert any(
        r.reject_reason == "POSITIVE_GEX_AGAINST_PIN" and r.direction == "short"
        for r in res_put_pg.portfolio.rejected_trades
    )

    # Pin-aligned (spot <= pin + 0.25) NEUTRAL CALL on $4.95 ($495) contract under W10_C02:
    # passes Layer 1, hits 0.90x haircut ($468 budget < $495 cost) -> rejected at sizing.
    c02_neu = replace(
        c02,
        daily_trend_bias="NEUTRAL",
        layer1=replace(
            c02.layer1,
            daily_trend_mode="STATIC",
        ),
    )
    res_neu_haircut = InstitutionalShortDteRunner(c02_neu, chain_port=_PosGex495Port(5.0)).run(
        bars_call, vix_5m=vix_122, breadth_5m=rsp_call,
        start_date=target_d.isoformat(), end_date=target_d.isoformat(),
    )
    assert len(res_neu_haircut.portfolio.trades) == 0
    assert not any(
        r.reject_reason == "POSITIVE_GEX_AGAINST_PIN"
        for r in res_neu_haircut.portfolio.rejected_trades
    )
    assert any(
        "contracts == 0" in r.reject_reason
        for r in res_neu_haircut.portfolio.rejected_trades
    )

    # 3. Rung 3 (W10_C02 vs W10_C03): 1-lot CALL (0.25, 0.12) ratchet vs BREAKEVEN_STOP
    class _RatchetSeqPort:
        def __init__(self, right: OptionRight) -> None:
            self._right: OptionRight = right
            self.entry_ts: pd.Timestamp | None = None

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
            ts_q = to_et_timestamp(as_of_et)
            exp_d = ts_q.date() + timedelta(days=2)
            if exp_d.weekday() >= 5:
                exp_d += timedelta(days=7 - exp_d.weekday())
            bid, ask = 2.98, 3.02  # mid = 3.00 -> 1 lot on $520 budget
            if self.entry_ts is not None and ts_q > self.entry_ts:
                mins = (ts_q - self.entry_ts).total_seconds() / 60.0
                if mins <= 5.5:
                    # +28% closed-5m MFE (arms CALL 0.25 & T1_BE 0.20, NOT PUT 0.40)
                    bid, ask = 3.82, 3.86
                elif mins <= 10.5:
                    # +10% pullback (<= 0.12 floor -> PROFIT_RATCHET_STOP if armed)
                    bid, ask = 3.28, 3.32
                else:
                    # -2% drop (triggers BREAKEVEN_STOP if T1_BE armed but ratchet not armed)
                    bid, ask = 2.92, 2.96
            delta_v = 0.60 if self._right == "C" else -0.52
            return OptionChainSnapshot(
                as_of_et=ts_q,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right=self._right, strike=round(spot_price),
                        bid=bid, ask=ask, iv=0.18, delta=delta_v, oi=5000,
                    ),
                    *_wave10_far_walls(ts_q, underlying, spot_price, exp_d),
                ),
            )

    def _run_with_ratchet_spy(
        cfg_r: InstitutionalOptionsConfig,
        bars_r: dict[str, pd.DataFrame],
        rsp_r: pd.DataFrame,
        vix_r: pd.DataFrame,
        right: OptionRight,
    ) -> tuple[InstitutionalBacktestResult, list[bool]]:
        # Probe entry timestamp first
        probe = InstitutionalShortDteRunner(cfg_r, chain_port=_RatchetSeqPort(right)).run(
            bars_r, vix_5m=vix_r, breadth_5m=rsp_r,
            start_date=target_d.isoformat(), end_date=target_d.isoformat(),
        )
        assert len(probe.telemetry_records) >= 1
        port = _RatchetSeqPort(right)
        port.entry_ts = to_et_timestamp(probe.telemetry_records[0].entry_timestamp_et)

        seen_ratchet: list[bool] = []
        orig_eval = runner_mod.evaluate_three_layer_stops

        def _spy_eval(position: OpenOptionPosition, *args: Any, **kwargs: Any) -> Any:
            seen_ratchet.append(bool(position.profit_ratchet_active))
            return orig_eval(position, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(runner_mod, "evaluate_three_layer_stops", _spy_eval)
            res = InstitutionalShortDteRunner(cfg_r, chain_port=port).run(
                bars_r, vix_5m=vix_r, breadth_5m=rsp_r,
                start_date=target_d.isoformat(), end_date=target_d.isoformat(),
            )
        return res, seen_ratchet

    res_c02_rat, seen_c02 = _run_with_ratchet_spy(c02_bull, bars_call, rsp_call, vix_122, "C")
    assert len(res_c02_rat.telemetry_records) == 1
    assert res_c02_rat.telemetry_records[0].contracts == 1
    assert any(seen_c02) is False
    assert "BREAKEVEN_STOP" in res_c02_rat.telemetry_records[0].exit_reason

    c03_bull = replace(
        c03, daily_trend_bias="BULLISH", layer1=replace(c03.layer1, daily_trend_mode="STATIC")
    )
    res_c03_rat, seen_c03 = _run_with_ratchet_spy(c03_bull, bars_call, rsp_call, vix_122, "C")
    assert len(res_c03_rat.telemetry_records) == 1
    assert res_c03_rat.telemetry_records[0].contracts == 1
    assert any(seen_c03) is True
    assert "PROFIT_RATCHET_STOP" in res_c03_rat.telemetry_records[0].exit_reason

    # Symmetric 1-lot PUT under W10_C03 stays unarmed (< 0.40) and exits via BREAKEVEN_STOP
    c03_bear = replace(
        c03,
        primary_symbols=("SPY",),
        daily_trend_bias="BEARISH",
        layer1=replace(c03.layer1, daily_trend_mode="STATIC"),
    )
    res_put_rat, seen_put = _run_with_ratchet_spy(c03_bear, bars_put18, rsp_put18, vix_put18, "P")
    assert len(res_put_rat.telemetry_records) >= 1
    assert res_put_rat.telemetry_records[0].contracts == 1
    assert any(seen_put) is False
    assert "BREAKEVEN_STOP" in res_put_rat.telemetry_records[0].exit_reason


def test_wave10_m4_paired_sidecar_and_parallel_wfa_determinism(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 10 M4: paired sidecar loading, workers=1 vs workers=2 parity & invalid workers."""
    # 1. resolve_required_bar_symbols
    assert resolve_required_bar_symbols(("SPY",)) == ("SPY", "QQQ")
    assert resolve_required_bar_symbols(("QQQ",)) == ("QQQ", "SPY")
    assert resolve_required_bar_symbols(("IWM",)) == ("IWM", "SPY")
    assert resolve_required_bar_symbols(("SPY", "QQQ")) == ("SPY", "QQQ")

    # 2. backtest_short_dte_options.main --primary-symbols SPY loads QQQ_5m sidecar without 1m QQQ
    all_d = [
        date(2026, 6, 15), date(2026, 6, 16),
        date(2026, 6, 17), date(2026, 6, 18),
        date(2026, 6, 19), date(2026, 6, 22),
    ]
    spy_5m = _make_rth_bars(all_d, base_price=600.0, step_per_bar=0.0, volume=100_000.0)
    qqq_5m = _make_rth_bars(all_d, base_price=500.0, step_per_bar=0.0, volume=100_000.0)
    rsp_5m = _make_rth_bars(all_d, base_price=200.0, step_per_bar=0.0, volume=100_000.0)
    vix_5m = _make_rth_bars(all_d, base_price=19.0, step_per_bar=0.0, volume=0.0)
    for d_i in all_d:
        ts_0 = to_et_timestamp(datetime.combine(d_i, time(9, 30, 0)))
        spy_5m.loc[ts_0, ["open", "high", "low", "close"]] = [600.0, 601.0, 599.0, 600.0]
        spy_5m.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 35, 0))),
            ["open", "high", "low", "close"],
        ] = [600.5, 601.5, 599.5, 600.5]
        spy_5m.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 40, 0))),
            ["open", "high", "low", "close"],
        ] = [600.0, 600.35, 599.75, 600.05]
        spy_5m.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 45, 0))),
            ["open", "high", "low", "close", "volume"],
        ] = [600.0, 600.25, 599.70, 599.85, 220_000.0]
        qqq_5m.loc[ts_0, ["open", "high", "low", "close"]] = [505.0, 505.2, 504.8, 505.0]
        rsp_5m.loc[ts_0, ["open", "high", "low", "close"]] = [205.0, 205.2, 204.8, 205.0]
        vix_5m.loc[ts_0, ["open", "high", "low", "close"]] = [17.0, 17.2, 16.8, 17.0]
        for hh, mm in ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0)):
            ts_k = to_et_timestamp(datetime.combine(d_i, time(hh, mm, 0)))
            vix_5m.loc[ts_k, ["open", "high", "low", "close"]] = [19.5, 19.6, 19.4, 19.5]

    d_5m = tmp_path / "m4_ohlcv_5m"
    store_5m = RthBarStore(d_5m, timeframe="5m", rth_only=False)
    for sym, df_s in (("SPY", spy_5m), ("QQQ", qqq_5m), ("RSP", rsp_5m), ("$VIX_BC", vix_5m)):
        store_5m.save_symbol(sym, df_s)

    d_1m = tmp_path / "m4_ohlcv_1m"
    store_1m = RthBarStore(d_1m, timeframe="1m", rth_only=False)
    spy_parts = []
    for offset_m in range(5):
        sub = spy_5m.copy()
        sub.index = pd.DatetimeIndex(spy_5m.index) + pd.Timedelta(minutes=offset_m)
        sub["volume"] = spy_5m["volume"] / 5.0
        spy_parts.append(sub)
    store_1m.save_symbol("SPY", pd.concat(spy_parts).sort_index())

    # Write compact Parquet chains for SPY & QQQ so workers=2 spawn processes read real disk chains
    chain_dir = tmp_path / "m4_chains"
    chain_dir.mkdir()
    chain_rows_spy: list[dict[str, Any]] = []
    chain_rows_qqq: list[dict[str, Any]] = []
    for d_i in all_d:
        exp_d = d_i + timedelta(days=2)
        if exp_d.weekday() >= 5:
            exp_d += timedelta(days=7 - exp_d.weekday())
        for ts_bar in pd.date_range(
            pd.Timestamp(f"{d_i.isoformat()} 09:30:00", tz=ET_TZ), periods=78, freq="5min"
        ):
            ts_close_s = (ts_bar + pd.Timedelta(minutes=5)).isoformat()
            for rows_lst, sym, sp in (
                (chain_rows_spy, "SPY", 600.0),
                (chain_rows_qqq, "QQQ", 500.0),
            ):
                for right, delta_v in (("P", -0.52), ("C", 0.58)):
                    rows_lst.append(
                        {
                            "as_of_et": ts_close_s,
                            "underlying": sym,
                            "spot_price": sp,
                            "expiration": exp_d.isoformat(),
                            "right": right,
                            "strike": sp,
                            "bid": 1.98,
                            "ask": 2.02,
                            "mid": 2.00,
                            "iv": 0.18,
                            "delta": delta_v,
                            "gamma": 0.05,
                            "theta": -0.10,
                            "vega": 0.12,
                            "open_interest": 5000,
                            "volume": 250,
                        }
                    )
    pd.DataFrame(chain_rows_spy).to_parquet(chain_dir / "SPY_chains.parquet", index=False)
    pd.DataFrame(chain_rows_qqq).to_parquet(chain_dir / "QQQ_chains.parquet", index=False)

    bt_cfg = replace(
        InstitutionalOptionsConfig(),
        account_equity=50_000.0,
        primary_symbols=("SPY", "QQQ"),
        daily_trend_bias="BEARISH",
        macro_catalysts_et=(),
        layer1=Layer1Config(positive_gex_sizing_mult=1.0),
        layer2=Layer2Config(
            rvol_min_periods=1,
            enable_put_setup_a=True,
            enable_put_setup_b=False,
            enable_call_setup_a=False,
            enable_call_setup_b=False,
        ),
        layer3=Layer3Config(
            max_option_spread_pct_of_mid=0.05,
            max_option_spread_dollars=0.25,
            allow_high_iv_put_debit_spread=False,
        ),
        risk=RiskLimitsConfig(put_alloc_pct=0.04, put_alloc_max_pct=0.05),
    )
    cfg_path = tmp_path / "m4_cfg.json"
    cfg_path.write_text(bt_cfg.to_json(), encoding="utf-8")

    bt_out = tmp_path / "m4_bt_out"
    rc_bt = cli_main(
        [
            "--config-json", str(cfg_path),
            "--data-dir", str(d_5m),
            "--data-1m-dir", str(d_1m),
            "--chain-dir", str(chain_dir),
            "--out-dir", str(bt_out),
            "--primary-symbols", "SPY",
            "--start-date", "2026-06-15",
            "--end-date", "2026-06-22",
        ]
    )
    assert rc_bt == 0
    bt_stdout = capsys.readouterr().out
    assert "WARNING: 1m data" not in bt_stdout
    bt_tel = pd.read_csv(bt_out / "telemetry_records.csv")
    assert len(bt_tel) >= 1
    assert set(str(s) for s in bt_tel["symbol"].tolist()) == {"SPY"}

    # 3. workers=1 vs workers=2 bit-identical outputs on compact 3Q wave10 Parquet fixture
    q_syn = (
        QuarterSlice("Q1", "2026-06-15", "2026-06-16"),
        QuarterSlice("Q2", "2026-06-17", "2026-06-18"),
        QuarterSlice("Q3", "2026-06-19", "2026-06-22"),
    )
    w10_two_cands = tuple(
        ShortDteCandidateSpec(
            candidate_id=c.candidate_id,
            complexity_rank=idx,
            description=c.description,
            config=replace(
                bt_cfg,
                primary_symbols=("SPY",) if idx == 1 else ("SPY", "QQQ"),
            ),
        )
        for idx, c in enumerate(build_wave10_hypothesis_grid(bt_cfg)[:2])
    )
    monkeypatch.setattr(wfa_cli_mod, "DEFAULT_WAVE9_MULTIYEAR_QUARTERS", q_syn)
    monkeypatch.setattr(wfa_cli_mod, "build_wave10_hypothesis_grid", lambda _cfg: w10_two_cands)

    out_w1 = tmp_path / "m4_wfa_w1"
    out_w2 = tmp_path / "m4_wfa_w2"
    for w_val, out_dir in ((1, out_w1), (2, out_w2)):
        rc_w = wfa_cli_main(
            [
                "--config-json", str(cfg_path),
                "--data-dir", str(d_5m),
                "--chain-dir", str(chain_dir),
                "--breadth-symbol", "RSP",
                "--out-dir", str(out_dir),
                "--grid", "wave10",
                "--quarters", "multiyear_12q",
                "--workers", str(w_val),
                "--train-quarters-rolling", "1",
                "--min-is-trades", "1",
            ]
        )
        assert rc_w == 0

    oos_w1 = pd.read_csv(out_w1 / "oos_anchored_trade_log.csv")
    assert len(oos_w1) > 0
    for fname in (
        "candidate_quarter_matrix.csv",
        "wfa_anchored_2fold.csv",
        "oos_anchored_trade_log.csv",
        "selected_consensus_config.json",
    ):
        assert (out_w1 / fname).read_text(encoding="utf-8") == (out_w2 / fname).read_text(
            encoding="utf-8"
        )

    # 4. ValueError on invalid workers values (0 and bool True)
    with pytest.raises(ValueError, match="workers"):
        wfa_cli_main(["--workers", "0", "--data-dir", str(d_5m), "--out-dir", str(tmp_path / "w0")])

    m4_port = HistoricalChainFileAdapter(chain_dir)
    dummy_cache = evaluate_candidates_by_quarter(
        w10_two_cands[:1],
        q_syn[:1],
        {"SPY": spy_5m, "QQQ": qqq_5m},
        vix_5m=vix_5m,
        breadth_5m=rsp_5m,
        chain_port=m4_port,
    )
    assert len(m4_port._store_cache) >= 1
    assert all(
        len(s.materialized) == 0 and len(s.ts_et_cache) == 0
        for s in m4_port._store_cache.values()
    )
    with pytest.raises(ValueError, match="workers"):
        run_short_dte_walk_forward(
            w10_two_cands[:1],
            q_syn,
            ShortDteWalkForwardConfig(),
            {"SPY": spy_5m, "QQQ": qqq_5m},
            vix_5m=vix_5m,
            breadth_5m=rsp_5m,
            quarter_cache=dummy_cache,
            workers=0,
        )
    with pytest.raises(ValueError, match="workers"):
        evaluate_candidates_by_quarter(
            w10_two_cands[:1],
            q_syn[:1],
            {"SPY": spy_5m, "QQQ": qqq_5m},
            vix_5m=vix_5m,
            breadth_5m=rsp_5m,
            workers=cast(Any, True),
        )
    with pytest.raises(ValueError, match="workers"):
        run_short_dte_walk_forward(
            w10_two_cands[:1],
            q_syn,
            ShortDteWalkForwardConfig(),
            {"SPY": spy_5m, "QQQ": qqq_5m},
            vix_5m=vix_5m,
            breadth_5m=rsp_5m,
            quarter_cache=dummy_cache,
            workers=cast(Any, True),
        )


def test_wave10_m5_hide_the_future_bit_identity() -> None:
    """Wave 10 M5: 10-session Hide-the-Future bit identity on W10_C04 and W10_C11."""
    canon_cfg = InstitutionalOptionsConfig.from_json_file(
        Path("outputs/canonical_tier13_short_dte.json")
    )
    w10 = build_wave10_hypothesis_grid(canon_cfg)
    w10_c04 = replace(
        w10[4].config,
        daily_trend_bias="BULLISH",
        macro_catalysts_et=(),
        layer1=replace(w10[4].config.layer1, daily_trend_mode="STATIC"),
    )
    w10_c11 = replace(
        w10[11].config,
        daily_trend_bias="BULLISH",
        macro_catalysts_et=(),
        layer1=replace(w10[11].config.layer1, daily_trend_mode="STATIC"),
    )

    days_cal = [date(2026, 6, 8) + timedelta(days=i) for i in range(18)]
    days_10 = [d for d in days_cal if d.weekday() < 5][:10]
    cutoff_date = days_10[6].isoformat()

    bars_base, rsp_base, vix_base = _make_wave10_call_a_bars(
        days_10, vix_base=12.2, trigger_days=(days_10[6],)
    )
    bars_shock, rsp_shock, vix_shock = _make_wave10_call_a_bars(
        days_10, vix_base=12.2, trigger_days=(days_10[6],), shock_tail_from=7
    )

    class _M5Port:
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
            ts_q = to_et_timestamp(as_of_et)
            exp_d = ts_q.date() + timedelta(days=2)
            if exp_d.weekday() >= 5:
                exp_d += timedelta(days=7 - exp_d.weekday())
            return OptionChainSnapshot(
                as_of_et=ts_q,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="C", strike=round(spot_price),
                        bid=2.48, ask=2.52, iv=0.18, delta=0.60, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="P", strike=round(spot_price),
                        bid=2.48, ask=2.52, iv=0.18, delta=-0.52, oi=5000,
                    ),
                    *_wave10_far_walls(ts_q, underlying, spot_price, exp_d),
                ),
            )

    for label, cfg_htf in (("W10_C04", w10_c04), ("W10_C11", w10_c11)):
        res_base = InstitutionalShortDteRunner(cfg_htf, chain_port=_M5Port()).run(
            bars_base,
            vix_5m=vix_base,
            breadth_5m=rsp_base,
            start_date=days_10[0].isoformat(),
            end_date=days_10[-1].isoformat(),
        )
        res_shock = InstitutionalShortDteRunner(cfg_htf, chain_port=_M5Port()).run(
            bars_shock,
            vix_5m=vix_shock,
            breadth_5m=rsp_shock,
            start_date=days_10[0].isoformat(),
            end_date=days_10[-1].isoformat(),
        )
        pref_trades_base = [t for t in res_base.portfolio.trades if t.session_date <= cutoff_date]
        pref_trades_shock = [t for t in res_shock.portfolio.trades if t.session_date <= cutoff_date]
        assert len(pref_trades_base) >= 1, f"{label} produced 0 prefix trades"
        if label == "W10_C11":
            assert {t.symbol for t in pref_trades_base} == {"SPY"}
        assert pref_trades_base == pref_trades_shock

        pref_tel_base = [
            r for r in res_base.telemetry_records if r.entry_timestamp_et[:10] <= cutoff_date
        ]
        pref_tel_shock = [
            r for r in res_shock.telemetry_records if r.entry_timestamp_et[:10] <= cutoff_date
        ]
        assert pref_tel_base == pref_tel_shock

        eq_base = res_base.portfolio.equity_curve.loc[
            res_base.portfolio.equity_curve["session_date"] <= cutoff_date
        ].reset_index(drop=True)
        eq_shock = res_shock.portfolio.equity_curve.loc[
            res_shock.portfolio.equity_curve["session_date"] <= cutoff_date
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(eq_base, eq_shock, check_exact=True)



def _write_uniform_parquet_chains(
    chain_dir: Path,
    days: list[date],
    symbols_and_spots: tuple[tuple[str, float], ...],
    *,
    put_oi: int = 5000,
    call_oi: int = 5000,
    bid: float = 1.98,
    ask: float = 2.02,
    iv: float = 0.18,
) -> None:
    """Write compact Parquet chains for synthetic disk-backed parallel WFA tests."""
    chain_dir.mkdir(parents=True, exist_ok=True)
    for sym, sp in symbols_and_spots:
        rows: list[dict[str, Any]] = []
        for d_i in days:
            exp_d = d_i + timedelta(days=2)
            if exp_d.weekday() >= 5:
                exp_d += timedelta(days=7 - exp_d.weekday())
            for ts_bar in pd.date_range(
                pd.Timestamp(f"{d_i.isoformat()} 09:30:00", tz=ET_TZ),
                periods=78,
                freq="5min",
            ):
                ts_close_s = (ts_bar + pd.Timedelta(minutes=5)).isoformat()
                for right, delta_v, oi_v in (
                    ("P", -0.52, put_oi),
                    ("C", 0.58, call_oi),
                ):
                    rows.append(
                        {
                            "as_of_et": ts_close_s,
                            "underlying": sym,
                            "spot_price": sp,
                            "expiration": exp_d.isoformat(),
                            "right": right,
                            "strike": sp,
                            "bid": bid,
                            "ask": ask,
                            "mid": 0.5 * (bid + ask),
                            "iv": iv,
                            "delta": delta_v,
                            "gamma": 0.05,
                            "theta": -0.10,
                            "vega": 0.12,
                            "open_interest": oi_v,
                            "volume": 250,
                        }
                    )
        pd.DataFrame(rows).to_parquet(chain_dir / f"{sym}_chains.parquet", index=False)


def _make_put_a_bars_multi(
    days: list[date],
    *,
    spy_base: float = 600.0,
    qqq_base: float = 500.0,
    xlk_base: float = 240.0,
    rsp_base: float = 200.0,
    vix_base: float = 19.0,
    trigger_days: tuple[date, ...],
    qqq_above_vwap_days: tuple[date, ...] = (),
    xlk_above_vwap_days: tuple[date, ...] = (),
    rsp_above_vwap_days: tuple[date, ...] = (),
    spy_slope: float = 0.0,
    qqq_slope: float = 0.0,
    xlk_slope: float = 0.0,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Build deterministic RTH 5m bars for PUT_SETUP_A with independent QQQ/XLK/RSP controls."""
    spy = _make_rth_bars(days, base_price=spy_base, step_per_bar=0.0, volume=100_000.0)
    qqq = _make_rth_bars(days, base_price=qqq_base, step_per_bar=0.0, volume=100_000.0)
    xlk = _make_rth_bars(days, base_price=xlk_base, step_per_bar=0.0, volume=100_000.0)
    rsp = _make_rth_bars(days, base_price=rsp_base, step_per_bar=0.0, volume=100_000.0)
    vix = _make_rth_bars(days, base_price=vix_base, step_per_bar=0.0, volume=0.0)

    spy_dates = pd.DatetimeIndex(spy.index).date
    for idx_d, d_i in enumerate(days):
        m_d = spy_dates == d_i
        for df_s, base_p, slope_p in (
            (spy, spy_base, spy_slope),
            (qqq, qqq_base, qqq_slope),
            (xlk, xlk_base, xlk_slope),
            (rsp, rsp_base, 0.0),
        ):
            lv = base_p + float(idx_d) * slope_p
            df_s.loc[m_d, ["open", "high", "low", "close"]] = [
                lv,
                lv + 0.30,
                lv - 0.30,
                lv,
            ]

    qqq_above_set = set(qqq_above_vwap_days)
    xlk_above_set = set(xlk_above_vwap_days)
    rsp_above_set = set(rsp_above_vwap_days)
    for d_i in trigger_days:
        idx_d = days.index(d_i)
        s_lv = spy_base + float(idx_d) * spy_slope
        q_lv = qqq_base + float(idx_d) * qqq_slope
        x_lv = xlk_base + float(idx_d) * xlk_slope
        r_lv = rsp_base

        # Keep SPY trigger day opening high, pushing up at 09:40, breaking VWAP down at 09:45
        ts_0 = to_et_timestamp(datetime.combine(d_i, time(9, 30, 0)))
        spy.loc[ts_0, ["open", "high", "low", "close"]] = [
            s_lv, s_lv + 1.0, s_lv - 1.0, s_lv
        ]
        spy.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 35, 0))),
            ["open", "high", "low", "close"],
        ] = [s_lv + 0.5, s_lv + 1.5, s_lv - 0.5, s_lv + 0.5]
        spy.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 40, 0))),
            ["open", "high", "low", "close"],
        ] = [s_lv, s_lv + 0.35, s_lv - 0.25, s_lv + 0.05]
        spy.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 45, 0))),
            ["open", "high", "low", "close", "volume"],
        ] = [s_lv, s_lv + 0.25, s_lv - 0.30, s_lv - 0.15, 220_000.0]

        for df_p, base_p, above_vwap in (
            (qqq, q_lv, d_i in qqq_above_set),
            (xlk, x_lv, d_i in xlk_above_set),
            (rsp, r_lv, d_i in rsp_above_set),
        ):
            if above_vwap:
                df_p.loc[ts_0, ["open", "high", "low", "close"]] = [
                    base_p - 5.0, base_p - 4.8, base_p - 5.2, base_p - 5.0
                ]
                for hh, mm in ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0)):
                    ts_k = to_et_timestamp(datetime.combine(d_i, time(hh, mm, 0)))
                    df_p.loc[ts_k, ["open", "high", "low", "close"]] = [
                        base_p + 1.0, base_p + 1.2, base_p + 0.8, base_p + 1.0
                    ]
            else:
                df_p.loc[ts_0, ["open", "high", "low", "close"]] = [
                    base_p + 5.0, base_p + 5.2, base_p + 4.8, base_p + 5.0
                ]

        vix.loc[ts_0, ["open", "high", "low", "close"]] = [
            vix_base - 2.0, vix_base - 1.8, vix_base - 2.2, vix_base - 2.0
        ]
        for hh, mm in ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0)):
            ts_k = to_et_timestamp(datetime.combine(d_i, time(hh, mm, 0)))
            vix.loc[ts_k, ["open", "high", "low", "close"]] = [
                vix_base + 0.5, vix_base + 0.6, vix_base + 0.4, vix_base + 0.5
            ]

    return {"SPY": spy, "QQQ": qqq, "XLK": xlk}, rsp, vix


def _make_fixed_iv_term_chain(
    *,
    as_of_et: pd.Timestamp,
    underlying: str,
    spot_price: float,
    front_iv: float,
    back_iv: float | None,
    regime_bias: str,
    front_dte_days: int = 2,
    back_dte_days: int = 9,
) -> OptionChainSnapshot:
    """Build a synthetic chain with exact GEX regime and controlled IV term ratio."""
    ts_q = to_et_timestamp(as_of_et)
    as_of_d = ts_q.date()

    def _add_bdays(start_d: date, n: int) -> date:
        cur = start_d
        added = 0
        while added < n:
            cur += timedelta(days=1)
            if cur.weekday() < 5:
                added += 1
        return cur

    exp_front = _add_bdays(as_of_d, front_dte_days)
    if regime_bias == "POSITIVE_GEX":
        c_oi, p_oi, c_gamma, p_gamma = 20_000, 1_000, 0.08, 0.02
    elif regime_bias == "NEGATIVE_GEX":
        c_oi, p_oi, c_gamma, p_gamma = 1_000, 20_000, 0.02, 0.08
    else:
        c_oi, p_oi, c_gamma, p_gamma = 0, 0, 0.0, 0.0

    k0 = round(spot_price)
    contracts: list[OptionContract] = [
        _make_contract(
            as_of_et=ts_q, underlying=underlying, spot=spot_price,
            expiration=exp_front, right="C", strike=k0,
            bid=2.48, ask=2.52, iv=front_iv, delta=0.58, gamma=c_gamma, oi=c_oi,
        ),
        _make_contract(
            as_of_et=ts_q, underlying=underlying, spot=spot_price,
            expiration=exp_front, right="P", strike=k0,
            bid=2.48, ask=2.52, iv=front_iv, delta=-0.52, gamma=p_gamma, oi=p_oi,
        ),
    ]
    if back_iv is not None:
        exp_back = _add_bdays(as_of_d, back_dte_days)
        contracts.extend(
            (
                _make_contract(
                    as_of_et=ts_q, underlying=underlying, spot=spot_price,
                    expiration=exp_back, right="C", strike=k0,
                    bid=4.48, ask=4.52, iv=back_iv, delta=0.58, gamma=0.01, oi=500,
                ),
                _make_contract(
                    as_of_et=ts_q, underlying=underlying, spot=spot_price,
                    expiration=exp_back, right="P", strike=k0,
                    bid=4.48, ask=4.52, iv=back_iv, delta=-0.52, gamma=0.01, oi=500,
                ),
            )
        )
    return OptionChainSnapshot(
        as_of_et=ts_q,
        underlying=underlying,
        spot_price=spot_price,
        contracts=tuple(contracts),
    )


def test_wave11_w10_low_01_tz_naive_and_timestamp_col_parallel_parity(
    tmp_path: Path,
) -> None:
    """W10-LOW-01: tz-naive index and RangeIndex 'timestamp' column WFA parallel parity."""
    all_d = [
        date(2026, 6, 15),
        date(2026, 6, 16),
        date(2026, 6, 17),
        date(2026, 6, 18),
    ]
    bars_5m, rsp_5m, vix_5m = _make_put_a_bars_multi(all_d, trigger_days=tuple(all_d))
    spy_5m = bars_5m["SPY"]
    qqq_5m = bars_5m["QQQ"]

    spy_1m_parts: list[pd.DataFrame] = []
    for offset_m in range(5):
        sub = spy_5m.copy()
        sub.index = pd.DatetimeIndex(spy_5m.index) + pd.Timedelta(minutes=offset_m)
        sub["volume"] = spy_5m["volume"] / 5.0
        spy_1m_parts.append(sub)
    spy_1m = pd.concat(spy_1m_parts).sort_index()
    tick_1m = spy_1m.copy()
    tick_1m[["open", "high", "low", "close"]] = -250.0
    tick_1m["volume"] = 0.0

    chain_dir = tmp_path / "w10_low01_chains"
    _write_uniform_parquet_chains(chain_dir, all_d, (("SPY", 600.0), ("QQQ", 500.0)))

    cfg = replace(
        InstitutionalOptionsConfig(),
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        daily_trend_bias="BEARISH",
        macro_catalysts_et=(),
        layer1=Layer1Config(positive_gex_sizing_mult=1.0),
        layer2=Layer2Config(
            rvol_min_periods=1,
            enable_put_setup_a=True,
            enable_put_setup_b=False,
            enable_call_setup_a=False,
            enable_call_setup_b=False,
        ),
        layer3=Layer3Config(
            max_option_spread_pct_of_mid=0.05,
            max_option_spread_dollars=0.25,
            allow_high_iv_put_debit_spread=False,
        ),
        risk=RiskLimitsConfig(put_alloc_pct=0.04, put_alloc_max_pct=0.05),
    )
    cand = ShortDteCandidateSpec(
        candidate_id="W10_LOW01_cand",
        complexity_rank=0,
        description="W10-LOW-01 parity check",
        config=cfg,
    )
    quarters = (
        QuarterSlice("Q1", "2026-06-15", "2026-06-16"),
        QuarterSlice("Q2", "2026-06-17", "2026-06-18"),
    )

    def _to_tz_naive(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out.index = pd.DatetimeIndex(out.index).tz_convert(ET_TZ).tz_localize(None)
        return out

    def _to_ts_col(df: pd.DataFrame) -> pd.DataFrame:
        return df.copy().reset_index(names="timestamp")

    res_aware_w1 = evaluate_candidates_by_quarter(
        (cand,),
        quarters,
        {"SPY": spy_5m, "QQQ": qqq_5m},
        bars_1m_by_symbol={"SPY": spy_1m},
        vix_5m=vix_5m,
        tick_1m=tick_1m,
        breadth_5m=rsp_5m,
        chain_port=HistoricalChainFileAdapter(chain_dir),
        workers=1,
    )
    for q in quarters:
        assert len(res_aware_w1[(cand.candidate_id, q.name)].result.portfolio.trades) >= 1

    naive_res_w1 = evaluate_candidates_by_quarter(
        (cand,),
        quarters,
        {"SPY": _to_tz_naive(spy_5m), "QQQ": _to_tz_naive(qqq_5m)},
        bars_1m_by_symbol={"SPY": _to_tz_naive(spy_1m)},
        vix_5m=_to_tz_naive(vix_5m),
        tick_1m=_to_tz_naive(tick_1m),
        breadth_5m=_to_tz_naive(rsp_5m),
        chain_port=HistoricalChainFileAdapter(chain_dir),
        workers=1,
    )
    naive_res_w2 = evaluate_candidates_by_quarter(
        (cand,),
        quarters,
        {"SPY": _to_tz_naive(spy_5m), "QQQ": _to_tz_naive(qqq_5m)},
        bars_1m_by_symbol={"SPY": _to_tz_naive(spy_1m)},
        vix_5m=_to_tz_naive(vix_5m),
        tick_1m=_to_tz_naive(tick_1m),
        breadth_5m=_to_tz_naive(rsp_5m),
        chain_port=HistoricalChainFileAdapter(chain_dir),
        workers=2,
    )
    tscol_res_w1 = evaluate_candidates_by_quarter(
        (cand,),
        quarters,
        {"SPY": _to_ts_col(spy_5m), "QQQ": _to_ts_col(qqq_5m)},
        bars_1m_by_symbol={"SPY": _to_ts_col(spy_1m)},
        vix_5m=_to_ts_col(vix_5m),
        tick_1m=_to_ts_col(tick_1m),
        breadth_5m=_to_ts_col(rsp_5m),
        chain_port=HistoricalChainFileAdapter(chain_dir),
        workers=1,
    )
    tscol_res_w2 = evaluate_candidates_by_quarter(
        (cand,),
        quarters,
        {"SPY": _to_ts_col(spy_5m), "QQQ": _to_ts_col(qqq_5m)},
        bars_1m_by_symbol={"SPY": _to_ts_col(spy_1m)},
        vix_5m=_to_ts_col(vix_5m),
        tick_1m=_to_ts_col(tick_1m),
        breadth_5m=_to_ts_col(rsp_5m),
        chain_port=HistoricalChainFileAdapter(chain_dir),
        workers=2,
    )

    for q in quarters:
        key = (cand.candidate_id, q.name)
        base_ev = res_aware_w1[key].result
        for other_map in (naive_res_w1, naive_res_w2, tscol_res_w1, tscol_res_w2):
            other_ev = other_map[key].result
            assert len(other_ev.portfolio.trades) >= 1
            assert other_ev.portfolio.trades == base_ev.portfolio.trades
            assert other_ev.telemetry_records == base_ev.telemetry_records
            pd.testing.assert_frame_equal(
                other_ev.portfolio.equity_curve,
                base_ev.portfolio.equity_curve,
                check_exact=True,
            )


def test_wave11_m1_config_validation_grid_and_control_oracle_parity() -> None:
    """Wave 11 M1: strict validation, JSON round-trip, 12-row grid ablation & W10_C06 parity."""
    # 1. Layer1 bool field validation
    for bad_bool in (1, "true", None):
        with pytest.raises(ValueError, match="use_paired_daily_trend_on_single_primary"):
            Layer1Config(use_paired_daily_trend_on_single_primary=cast(Any, bad_bool))
        with pytest.raises(ValueError, match="use_paired_daily_trend_on_single_primary"):
            Layer1Config.from_dict({"use_paired_daily_trend_on_single_primary": bad_bool})
    cfg_paired_t = Layer1Config(use_paired_daily_trend_on_single_primary=True)
    cfg_paired_f = Layer1Config(use_paired_daily_trend_on_single_primary=False)
    assert cfg_paired_t.use_paired_daily_trend_on_single_primary is True
    assert cfg_paired_f.use_paired_daily_trend_on_single_primary is False

    # 2. Layer1 IV term ratio fields validation + int->float normalization
    for ratio_field in ("positive_gex_min_iv_term_ratio", "min_put_iv_term_ratio"):
        for bad_ratio in (True, False, "1.0", 0.0, -0.5, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=ratio_field):
                if ratio_field == "positive_gex_min_iv_term_ratio":
                    Layer1Config(positive_gex_min_iv_term_ratio=cast(Any, bad_ratio))
                else:
                    Layer1Config(min_put_iv_term_ratio=cast(Any, bad_ratio))
            with pytest.raises(ValueError, match=ratio_field):
                Layer1Config.from_dict({ratio_field: bad_ratio})
        cfg_int = (
            Layer1Config(positive_gex_min_iv_term_ratio=cast(Any, 1))
            if ratio_field == "positive_gex_min_iv_term_ratio"
            else Layer1Config(min_put_iv_term_ratio=cast(Any, 1))
        )
        assert getattr(cfg_int, ratio_field) == 1.0
        assert type(getattr(cfg_int, ratio_field)) is float
        cfg_int_d = Layer1Config.from_dict({ratio_field: 1})
        assert getattr(cfg_int_d, ratio_field) == 1.0
        assert type(getattr(cfg_int_d, ratio_field)) is float
        cfg_095 = (
            Layer1Config(positive_gex_min_iv_term_ratio=0.95)
            if ratio_field == "positive_gex_min_iv_term_ratio"
            else Layer1Config(min_put_iv_term_ratio=0.95)
        )
        cfg_none = (
            Layer1Config(positive_gex_min_iv_term_ratio=None)
            if ratio_field == "positive_gex_min_iv_term_ratio"
            else Layer1Config(min_put_iv_term_ratio=None)
        )
        assert getattr(cfg_095, ratio_field) == 0.95
        assert getattr(cfg_none, ratio_field) is None

    # 3. Layer2 confirmation_symbol validation & normalization
    for bad_sym in (True, 123, "", "   "):
        with pytest.raises(ValueError, match="confirmation_symbol"):
            Layer2Config(confirmation_symbol=cast(Any, bad_sym))
        with pytest.raises(ValueError, match="confirmation_symbol"):
            Layer2Config.from_dict({"confirmation_symbol": bad_sym})
    assert Layer2Config(confirmation_symbol="  xlk ").confirmation_symbol == "XLK"
    assert Layer2Config.from_dict({"confirmation_symbol": "  xlk "}).confirmation_symbol == "XLK"
    assert Layer2Config(confirmation_symbol=None).confirmation_symbol is None

    # 4. Layer2 & Layer3 bool fields validation
    for bad_bool in (1, "true", None):
        for l2_field in ("put_require_breadth_below_vwap", "include_orl15_in_call_setup_a"):
            with pytest.raises(ValueError, match=l2_field):
                if l2_field == "put_require_breadth_below_vwap":
                    Layer2Config(put_require_breadth_below_vwap=cast(Any, bad_bool))
                else:
                    Layer2Config(include_orl15_in_call_setup_a=cast(Any, bad_bool))
            with pytest.raises(ValueError, match=l2_field):
                Layer2Config.from_dict({l2_field: bad_bool})
        with pytest.raises(ValueError, match="enforce_min_t1_room_on_profile_nodes"):
            Layer3Config(enforce_min_t1_room_on_profile_nodes=cast(Any, bad_bool))
        with pytest.raises(ValueError, match="enforce_min_t1_room_on_profile_nodes"):
            Layer3Config.from_dict({"enforce_min_t1_room_on_profile_nodes": bad_bool})

    # 5. Full JSON round-trip + legacy JSON omitting all 7 fields
    non_def_cfg = replace(
        InstitutionalOptionsConfig(),
        layer1=Layer1Config(
            use_paired_daily_trend_on_single_primary=True,
            positive_gex_min_iv_term_ratio=1.02,
            min_put_iv_term_ratio=0.95,
        ),
        layer2=Layer2Config(
            confirmation_symbol=" xlk ",
            put_require_breadth_below_vwap=True,
            include_orl15_in_call_setup_a=True,
        ),
        layer3=Layer3Config(enforce_min_t1_room_on_profile_nodes=True),
    )
    rt_cfg = InstitutionalOptionsConfig.from_json(non_def_cfg.to_json())
    assert rt_cfg.layer1.use_paired_daily_trend_on_single_primary is True
    assert rt_cfg.layer1.positive_gex_min_iv_term_ratio == 1.02
    assert rt_cfg.layer1.min_put_iv_term_ratio == 0.95
    assert rt_cfg.layer2.confirmation_symbol == "XLK"
    assert rt_cfg.layer2.put_require_breadth_below_vwap is True
    assert rt_cfg.layer2.include_orl15_in_call_setup_a is True
    assert rt_cfg.layer3.enforce_min_t1_room_on_profile_nodes is True

    legacy_cfg = InstitutionalOptionsConfig.from_dict({})
    assert legacy_cfg.layer1.use_paired_daily_trend_on_single_primary is False
    assert legacy_cfg.layer1.positive_gex_min_iv_term_ratio is None
    assert legacy_cfg.layer1.min_put_iv_term_ratio is None
    assert legacy_cfg.layer2.confirmation_symbol is None
    assert legacy_cfg.layer2.put_require_breadth_below_vwap is False
    assert legacy_cfg.layer2.include_orl15_in_call_setup_a is False
    assert legacy_cfg.layer3.enforce_min_t1_room_on_profile_nodes is False

    # 6. 12-row Wave 11 hypothesis grid ablation + polluted base_cfg check
    canon_cfg = InstitutionalOptionsConfig.from_json_file(
        Path("outputs/canonical_tier13_short_dte.json")
    )
    w11_def = build_wave11_hypothesis_grid(InstitutionalOptionsConfig())
    w11_canon = build_wave11_hypothesis_grid(canon_cfg)
    w11_polluted = build_wave11_hypothesis_grid(non_def_cfg)
    w10_canon = build_wave10_hypothesis_grid(canon_cfg)

    expected_ids = (
        "W11_C00_spy_legacy_sma_control",
        "W11_C01_spy_paired_sma_control",
        "W11_C02_spy_block_pos_gex",
        "W11_C03_spy_pos_gex_iv_backwardation",
        "W11_C04_spy_put_rsp_breadth",
        "W11_C05_spy_chain_term_ratio_095",
        "W11_C06_spy_floored_profile_t1",
        "W11_C07_spy_orl15_call_a_reclaim",
        "W11_C08_spy_neg_gex_put_breadth_t1",
        "W11_C09_spy_xlk_confirmation_stack",
        "W11_C10_spy_clean_stoprisk_cap55",
        "W11_C11_spy_full_orthogonal_xlk_stoprisk",
    )
    assert len(w11_def) == 12
    assert len(w11_canon) == 12
    assert len(w11_polluted) == 12
    assert tuple(c.candidate_id for c in w11_def) == expected_ids
    assert tuple(c.candidate_id for c in w11_canon) == expected_ids
    assert tuple(c.complexity_rank for c in w11_def) == tuple(range(12))
    assert tuple(c.complexity_rank for c in w11_canon) == tuple(range(12))
    assert len(w11_def[0].config.opex_dates) == 18
    assert len(w11_def[0].config.macro_catalysts_et) == 47
    assert len(w11_canon[0].config.opex_dates) == 36
    assert len(w11_canon[0].config.macro_catalysts_et) == 98

    def _w11_row(cfg: InstitutionalOptionsConfig) -> tuple[Any, ...]:
        return (
            cfg.layer1.use_paired_daily_trend_on_single_primary,
            cfg.layer1.block_positive_gex_entries,
            cfg.layer1.positive_gex_min_iv_term_ratio,
            cfg.layer1.min_put_iv_term_ratio,
            cfg.layer2.put_require_breadth_below_vwap,
            cfg.layer2.confirmation_symbol,
            cfg.layer2.include_orl15_in_call_setup_a,
            cfg.layer3.enforce_min_t1_room_on_profile_nodes,
            cfg.risk.sizing_mode,
            cfg.risk.put_stop_risk_pct,
            cfg.risk.call_stop_risk_pct,
            cfg.risk.max_position_notional_pct,
        )

    expected_rows: tuple[tuple[Any, ...], ...] = (
        (False, False, None, None, False, None, False, False, "NOTIONAL_ALLOC", None, None, None),
        (True, False, None, None, False, None, False, False, "NOTIONAL_ALLOC", None, None, None),
        (True, True, None, None, False, None, False, False, "NOTIONAL_ALLOC", None, None, None),
        (True, False, 1.00, None, False, None, False, False, "NOTIONAL_ALLOC", None, None, None),
        (True, False, None, None, True, None, False, False, "NOTIONAL_ALLOC", None, None, None),
        (True, False, 1.00, 0.95, False, None, False, False, "NOTIONAL_ALLOC", None, None, None),
        (True, True, None, None, False, None, False, True, "NOTIONAL_ALLOC", None, None, None),
        (True, True, None, None, False, None, True, True, "NOTIONAL_ALLOC", None, None, None),
        (True, True, None, None, True, None, False, True, "NOTIONAL_ALLOC", None, None, None),
        (True, True, None, None, True, "XLK", False, True, "NOTIONAL_ALLOC", None, None, None),
        (True, True, None, None, False, None, False, True, "STOP_RISK_PCT", 0.0135, 0.0120, 0.055),
        (True, True, None, None, True, "XLK", True, True, "STOP_RISK_PCT", 0.0135, 0.0120, 0.055),
    )

    for grid in (w11_def, w11_canon, w11_polluted):
        assert _w11_row(grid[0].config) == expected_rows[0]
        for spec, exp_row in zip(grid, expected_rows, strict=True):
            cfg = spec.config
            assert cfg.account_equity == 10_000.0
            assert cfg.primary_symbols == ("SPY",)
            assert cfg.layer2.enable_call_setup_b is False
            assert cfg.layer1.min_vix_entry == 16.0
            assert cfg.layer1.max_vix_entry == 25.0
            assert cfg.layer1.min_vix_entry_call == 13.5
            assert cfg.layer1.exempt_bull_trend_calls_from_positive_gex is False
            assert cfg.layer2.call_max_vix_vwap_ratio == 1.0
            assert _w11_row(cfg) == exp_row
        # Explicit parent-branch sanity checks
        assert grid[2].config == replace(
            grid[1].config, layer1=replace(grid[1].config.layer1, block_positive_gex_entries=True)
        )
        assert grid[3].config == replace(
            grid[1].config,
            layer1=replace(grid[1].config.layer1, positive_gex_min_iv_term_ratio=1.00),
        )
        assert grid[4].config == replace(
            grid[1].config,
            layer2=replace(grid[1].config.layer2, put_require_breadth_below_vwap=True),
        )
        assert grid[5].config == replace(
            grid[1].config,
            layer1=replace(
                grid[1].config.layer1,
                min_put_iv_term_ratio=0.95,
                positive_gex_min_iv_term_ratio=1.00,
            ),
        )
        assert grid[6].config == replace(
            grid[2].config,
            layer3=replace(grid[2].config.layer3, enforce_min_t1_room_on_profile_nodes=True),
        )
        assert grid[7].config == replace(
            grid[6].config,
            layer2=replace(grid[6].config.layer2, include_orl15_in_call_setup_a=True),
        )
        assert grid[8].config == replace(
            grid[6].config,
            layer2=replace(grid[6].config.layer2, put_require_breadth_below_vwap=True),
        )
        assert grid[9].config == replace(
            grid[8].config,
            layer2=replace(grid[8].config.layer2, confirmation_symbol="XLK"),
        )
        assert grid[10].config == replace(
            grid[6].config,
            risk=replace(
                grid[6].config.risk,
                sizing_mode="STOP_RISK_PCT",
                put_stop_risk_pct=0.0135,
                call_stop_risk_pct=0.0120,
                max_position_notional_pct=0.055,
            ),
        )
        assert grid[11].config == replace(
            grid[9].config,
            layer2=replace(grid[9].config.layer2, include_orl15_in_call_setup_a=True),
            risk=replace(
                grid[9].config.risk,
                sizing_mode="STOP_RISK_PCT",
                put_stop_risk_pct=0.0135,
                call_stop_risk_pct=0.0120,
                max_position_notional_pct=0.055,
            ),
        )

    # 7. W11_C00 == W10_C06 exact config & end-to-end trade/telemetry/equity parity
    w10_c06_cfg = w10_canon[6].config
    assert w11_canon[0].config == w10_c06_cfg

    days_cal = [date(2026, 6, 8) + timedelta(days=i) for i in range(12)]
    b_days = [d for d in days_cal if d.weekday() < 5][:7]
    bars_p, rsp_p, vix_p = _make_put_a_bars_multi(b_days, vix_base=18.5, trigger_days=(b_days[6],))
    # Lift prior day above spot so HVN does not block SPY PUT_SETUP_A
    m_prev = pd.DatetimeIndex(bars_p["SPY"].index).date == b_days[5]
    bars_p["SPY"].loc[m_prev, ["open", "high", "low", "close"]] = [604.0, 605.0, 603.0, 604.0]
    for prev_i in range(5):
        m_e = pd.DatetimeIndex(bars_p["SPY"].index).date == b_days[prev_i]
        bars_p["SPY"].loc[m_e, ["open", "high", "low", "close"]] = [608.0, 609.0, 607.0, 608.0]

    class _W11OraclePort:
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
            ts_q = to_et_timestamp(as_of_et)
            exp_d = ts_q.date() + timedelta(days=2)
            if exp_d.weekday() >= 5:
                exp_d += timedelta(days=7 - exp_d.weekday())
            return OptionChainSnapshot(
                as_of_et=ts_q,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="P", strike=round(spot_price),
                        bid=2.48, ask=2.52, iv=0.18, delta=-0.52, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="C", strike=round(spot_price),
                        bid=2.48, ask=2.52, iv=0.18, delta=0.58, oi=5000,
                    ),
                    *_wave10_far_walls(ts_q, underlying, spot_price, exp_d),
                ),
            )

    res_w11 = InstitutionalShortDteRunner(w11_canon[0].config, chain_port=_W11OraclePort()).run(
        bars_p, vix_5m=vix_p, breadth_5m=rsp_p,
        start_date=b_days[6].isoformat(), end_date=b_days[6].isoformat(),
    )
    res_w10 = InstitutionalShortDteRunner(w10_c06_cfg, chain_port=_W11OraclePort()).run(
        bars_p, vix_5m=vix_p, breadth_5m=rsp_p,
        start_date=b_days[6].isoformat(), end_date=b_days[6].isoformat(),
    )
    assert len(res_w11.portfolio.trades) >= 1
    assert res_w11.portfolio.trades == res_w10.portfolio.trades
    assert res_w11.telemetry_records == res_w10.telemetry_records
    pd.testing.assert_frame_equal(
        res_w11.portfolio.equity_curve, res_w10.portfolio.equity_curve, check_exact=True
    )


def test_wave11_m2_paired_sma_and_xlk_confirmation_symbol(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 11 M2: paired CAUSAL_SMA, shift(1) crash invariance, XLK confirmation & CLI."""
    # 25 weekday sessions
    days_25: list[date] = []
    cur_d = date(2026, 5, 1)
    while len(days_25) < 25:
        if cur_d.weekday() < 5:
            days_25.append(cur_d)
        cur_d += timedelta(days=1)
    trig_d = days_25[-1]

    class _SimplePutPort:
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
            ts_q = to_et_timestamp(as_of_et)
            exp_d = ts_q.date() + timedelta(days=2)
            if exp_d.weekday() >= 5:
                exp_d += timedelta(days=7 - exp_d.weekday())
            return OptionChainSnapshot(
                as_of_et=ts_q,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="P", strike=round(spot_price),
                        bid=1.98, ask=2.02, iv=0.18, delta=-0.52, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="C", strike=round(spot_price),
                        bid=1.98, ask=2.02, iv=0.18, delta=0.58, oi=5000,
                    ),
                    *_wave10_far_walls(ts_q, underlying, spot_price, exp_d),
                ),
            )

    def _base_m2_cfg(
        *,
        use_paired: bool,
        conf_sym: str | None = None,
    ) -> InstitutionalOptionsConfig:
        return replace(
            InstitutionalOptionsConfig(),
            account_equity=50_000.0,
            primary_symbols=("SPY",),
            daily_trend_bias="NEUTRAL",
            macro_catalysts_et=(),
            layer1=Layer1Config(
                positive_gex_sizing_mult=1.0,
                daily_trend_mode="CAUSAL_SMA",
                daily_sma_fast_sessions=5,
                daily_sma_slow_sessions=15,
                block_put_setup_a_in_bull_trend=True,
                use_paired_daily_trend_on_single_primary=use_paired,
            ),
            layer2=Layer2Config(
                rvol_min_periods=1,
                enable_put_setup_a=True,
                enable_put_setup_b=False,
                enable_call_setup_a=False,
                enable_call_setup_b=False,
                confirmation_symbol=conf_sym,
            ),
            layer3=Layer3Config(
                max_option_spread_pct_of_mid=0.05,
                max_option_spread_dollars=0.25,
                allow_high_iv_put_debit_spread=False,
            ),
            risk=RiskLimitsConfig(put_alloc_pct=0.04, put_alloc_max_pct=0.05),
        )

    # 1. SPY BULLISH, QQQ BEARISH: False short-circuits to BULLISH & blocks PUT; True executes PUT
    bars_div, rsp_div, vix_div = _make_put_a_bars_multi(
        days_25,
        spy_slope=0.5,
        qqq_slope=-0.5,
        xlk_slope=-0.5,
        trigger_days=(trig_d,),
    )
    res_single = InstitutionalShortDteRunner(
        _base_m2_cfg(use_paired=False), chain_port=_SimplePutPort()
    ).run(
        bars_div, vix_5m=vix_div, breadth_5m=rsp_div,
        start_date=trig_d.isoformat(), end_date=trig_d.isoformat(),
    )
    assert len(res_single.portfolio.trades) == 0
    assert any(
        r.reject_reason == "BULL_TREND_PUT_SETUP_A_BLOCKED"
        for r in res_single.portfolio.rejected_trades
    )

    res_paired = InstitutionalShortDteRunner(
        _base_m2_cfg(use_paired=True), chain_port=_SimplePutPort()
    ).run(
        bars_div, vix_5m=vix_div, breadth_5m=rsp_div,
        start_date=trig_d.isoformat(), end_date=trig_d.isoformat(),
    )
    assert len(res_paired.portfolio.trades) == 1
    assert res_paired.portfolio.trades[0].symbol == "SPY"

    # 2. shift(1) opposing-shock invariance: SPY, QQQ, XLK all BULLISH prior close;
    # massive intraday crash on QQQ and XLK on trig_d keeps eff_daily_bias == "BULLISH"
    bars_bull, rsp_bull, vix_bull = _make_put_a_bars_multi(
        days_25,
        spy_slope=0.5,
        qqq_slope=0.5,
        xlk_slope=0.5,
        trigger_days=(trig_d,),
    )
    for sym_c in ("QQQ", "XLK"):
        m_trig = pd.DatetimeIndex(bars_bull[sym_c].index).date == trig_d
        ts_0 = to_et_timestamp(datetime.combine(trig_d, time(9, 30, 0)))
        bars_bull[sym_c].loc[m_trig, ["open", "high", "low", "close"]] *= 0.85
        bars_bull[sym_c].loc[ts_0, ["open", "high", "low", "close"]] *= 1.15
    for conf_s in (None, "XLK"):
        res_shock = InstitutionalShortDteRunner(
            _base_m2_cfg(use_paired=True, conf_sym=conf_s), chain_port=_SimplePutPort()
        ).run(
            bars_bull, vix_5m=vix_bull, breadth_5m=rsp_bull,
            start_date=trig_d.isoformat(), end_date=trig_d.isoformat(),
        )
        assert len(res_shock.portfolio.trades) == 0
        assert any(
            r.reject_reason == "BULL_TREND_PUT_SETUP_A_BLOCKED"
            for r in res_shock.portfolio.rejected_trades
        )

    # 3. confirmation_symbol="XLK": SPY bullish, XLK bearish + below VWAP, QQQ bullish + above VWAP
    bars_xlk_ok, rsp_x, vix_x = _make_put_a_bars_multi(
        days_25,
        spy_slope=0.5,
        qqq_slope=0.5,
        xlk_slope=-0.5,
        trigger_days=(trig_d,),
        qqq_above_vwap_days=(trig_d,),
    )
    res_xlk_ok = InstitutionalShortDteRunner(
        _base_m2_cfg(use_paired=True, conf_sym="XLK"), chain_port=_SimplePutPort()
    ).run(
        bars_xlk_ok, vix_5m=vix_x, breadth_5m=rsp_x,
        start_date=trig_d.isoformat(), end_date=trig_d.isoformat(),
    )
    assert len(res_xlk_ok.portfolio.trades) == 1

    # Flip XLK above VWAP while QQQ stays below VWAP -> PUT rejected (0 trades)
    bars_xlk_rej, rsp_xr, vix_xr = _make_put_a_bars_multi(
        days_25,
        spy_slope=0.5,
        qqq_slope=0.5,
        xlk_slope=-0.5,
        trigger_days=(trig_d,),
        xlk_above_vwap_days=(trig_d,),
    )
    res_xlk_rej = InstitutionalShortDteRunner(
        _base_m2_cfg(use_paired=True, conf_sym="XLK"), chain_port=_SimplePutPort()
    ).run(
        bars_xlk_rej, vix_5m=vix_xr, breadth_5m=rsp_xr,
        start_date=trig_d.isoformat(), end_date=trig_d.isoformat(),
    )
    assert len(res_xlk_rej.portfolio.trades) == 0

    # Self-pair guard: confirmation_symbol="SPY" falls back to "QQQ"
    bars_self, rsp_sf, vix_sf = _make_put_a_bars_multi(
        days_25,
        spy_slope=0.5,
        qqq_slope=-0.5,
        xlk_slope=0.5,
        trigger_days=(trig_d,),
        xlk_above_vwap_days=(trig_d,),
    )
    res_self = InstitutionalShortDteRunner(
        _base_m2_cfg(use_paired=True, conf_sym="SPY"), chain_port=_SimplePutPort()
    ).run(
        bars_self, vix_5m=vix_sf, breadth_5m=rsp_sf,
        start_date=trig_d.isoformat(), end_date=trig_d.isoformat(),
    )
    assert len(res_self.portfolio.trades) == 1

    # 4. resolve_required_bar_symbols + CLI smoke test with XLK 5m sidecar & SPY-only 1m store
    assert resolve_required_bar_symbols(
        ("SPY",), confirmation_symbols=(" xlk ", None, "", "QQQ")
    ) == ("SPY", "QQQ", "XLK")

    d_5m = tmp_path / "m2_ohlcv_5m"
    store_5m = RthBarStore(d_5m, timeframe="5m", rth_only=False)
    for sym_s, df_s in (
        ("SPY", bars_xlk_ok["SPY"]),
        ("QQQ", bars_xlk_ok["QQQ"]),
        ("XLK", bars_xlk_ok["XLK"]),
        ("RSP", rsp_x),
        ("$VIX_BC", vix_x),
    ):
        store_5m.save_symbol(sym_s, df_s)

    d_1m = tmp_path / "m2_ohlcv_1m"
    store_1m = RthBarStore(d_1m, timeframe="1m", rth_only=False)
    spy_5m_src = bars_xlk_ok["SPY"]
    spy_1m_parts: list[pd.DataFrame] = []
    for offset_m in range(5):
        sub = spy_5m_src.copy()
        sub.index = pd.DatetimeIndex(spy_5m_src.index) + pd.Timedelta(minutes=offset_m)
        sub["volume"] = spy_5m_src["volume"] / 5.0
        spy_1m_parts.append(sub)
    store_1m.save_symbol("SPY", pd.concat(spy_1m_parts).sort_index())

    chain_dir = tmp_path / "m2_chains"
    _write_uniform_parquet_chains(
        chain_dir, [trig_d], (("SPY", 600.0 + 24.0 * 0.5),)
    )
    cli_cfg = _base_m2_cfg(use_paired=True, conf_sym="XLK")
    cfg_path = tmp_path / "m2_cfg.json"
    cfg_path.write_text(cli_cfg.to_json(), encoding="utf-8")
    bt_out = tmp_path / "m2_bt_out"
    rc = cli_main(
        [
            "--config-json", str(cfg_path),
            "--data-dir", str(d_5m),
            "--data-1m-dir", str(d_1m),
            "--chain-dir", str(chain_dir),
            "--out-dir", str(bt_out),
            "--primary-symbols", "SPY",
            "--start-date", trig_d.isoformat(),
            "--end-date", trig_d.isoformat(),
        ]
    )
    assert rc == 0
    stdout_txt = capsys.readouterr().out
    assert "WARNING: 1m data" not in stdout_txt
    tel_df = pd.read_csv(bt_out / "telemetry_records.csv")
    assert len(tel_df) == 1
    assert str(tel_df.loc[0, "symbol"]) == "SPY"


def test_wave11_m3_symmetric_put_breadth_gate() -> None:
    """Wave 11 M3: symmetric PUT RSP breadth gate unit checks, RTH causality & CALL invariance."""
    # 1. Unit checks on evaluate_put_alignment_gate
    assert evaluate_put_alignment_gate(
        paired_spot=499.0, paired_vwap=500.0, vix_close=20.0, vix_vwap=19.0,
        vix_rising_2bars=False, put_require_breadth_below_vwap=False,
        breadth_close=None, breadth_vwap=None,
    ).passed is True
    assert evaluate_put_alignment_gate(
        paired_spot=499.0, paired_vwap=500.0, vix_close=20.0, vix_vwap=19.0,
        vix_rising_2bars=False, put_require_breadth_below_vwap=False,
        breadth_close=201.0, breadth_vwap=200.0,
    ).passed is True

    for b_close, b_vwap in (
        (None, 200.0),
        (199.0, None),
        (float("nan"), 200.0),
        (199.0, float("nan")),
    ):
        verdict = evaluate_put_alignment_gate(
            paired_spot=499.0, paired_vwap=500.0, vix_close=20.0, vix_vwap=19.0,
            vix_rising_2bars=False, put_require_breadth_below_vwap=True,
            breadth_close=b_close, breadth_vwap=b_vwap,
        )
        assert verdict.passed is False
        assert verdict.reason == "Put rejected: missing breadth ETF VWAP context"

    for b_close in (200.0, 200.5):
        verdict = evaluate_put_alignment_gate(
            paired_spot=499.0, paired_vwap=500.0, vix_close=20.0, vix_vwap=19.0,
            vix_rising_2bars=False, put_require_breadth_below_vwap=True,
            breadth_close=b_close, breadth_vwap=200.0,
        )
        assert verdict.passed is False
        assert verdict.reason == "Put rejected: breadth ETF not strictly below VWAP"

    assert evaluate_put_alignment_gate(
        paired_spot=499.0, paired_vwap=500.0, vix_close=20.0, vix_vwap=19.0,
        vix_rising_2bars=False, put_require_breadth_below_vwap=True,
        breadth_close=199.99, breadth_vwap=200.0,
    ).passed is True

    # 2. End-to-end same-session RTH overnight-gap causality + above/below VWAP
    d_prev, d_trig = date(2026, 6, 15), date(2026, 6, 16)
    bars_p, rsp_below, vix_p = _make_put_a_bars_multi([d_prev, d_trig], trigger_days=(d_trig,))
    _, rsp_above, _ = _make_put_a_bars_multi(
        [d_prev, d_trig], trigger_days=(d_trig,), rsp_above_vwap_days=(d_trig,)
    )
    rsp_prior_only = cast(
        pd.DataFrame, rsp_below.loc[pd.DatetimeIndex(rsp_below.index).date == d_prev].copy()
    )

    class _M3Port:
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
            ts_q = to_et_timestamp(as_of_et)
            exp_d = ts_q.date() + timedelta(days=2)
            if exp_d.weekday() >= 5:
                exp_d += timedelta(days=7 - exp_d.weekday())
            return OptionChainSnapshot(
                as_of_et=ts_q,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="P", strike=round(spot_price),
                        bid=1.98, ask=2.02, iv=0.18, delta=-0.52, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="C", strike=round(spot_price),
                        bid=1.98, ask=2.02, iv=0.18, delta=0.60, oi=5000,
                    ),
                    *_wave10_far_walls(ts_q, underlying, spot_price, exp_d),
                ),
            )

    def _m3_cfg(req_breadth: bool, *, call_only: bool = False) -> InstitutionalOptionsConfig:
        return replace(
            InstitutionalOptionsConfig(),
            account_equity=50_000.0,
            primary_symbols=("SPY",),
            daily_trend_bias="BULLISH" if call_only else "BEARISH",
            macro_catalysts_et=(),
            layer1=Layer1Config(positive_gex_sizing_mult=1.0),
            layer2=Layer2Config(
                rvol_min_periods=1,
                enable_put_setup_a=not call_only,
                enable_put_setup_b=False,
                enable_call_setup_a=call_only,
                enable_call_setup_b=False,
                call_breadth_mode="BREADTH_ETF_VWAP",
                put_require_breadth_below_vwap=req_breadth,
            ),
            layer3=Layer3Config(
                max_option_spread_pct_of_mid=0.05,
                max_option_spread_dollars=0.25,
                allow_high_iv_put_debit_spread=False,
            ),
            risk=RiskLimitsConfig(put_alloc_pct=0.04, put_alloc_max_pct=0.05),
        )

    assert len(
        InstitutionalShortDteRunner(_m3_cfg(True), chain_port=_M3Port()).run(
            bars_p, vix_5m=vix_p, breadth_5m=rsp_prior_only,
            start_date=d_trig.isoformat(), end_date=d_trig.isoformat(),
        ).portfolio.trades
    ) == 0
    assert len(
        InstitutionalShortDteRunner(_m3_cfg(False), chain_port=_M3Port()).run(
            bars_p, vix_5m=vix_p, breadth_5m=rsp_prior_only,
            start_date=d_trig.isoformat(), end_date=d_trig.isoformat(),
        ).portfolio.trades
    ) == 1
    assert len(
        InstitutionalShortDteRunner(_m3_cfg(True), chain_port=_M3Port()).run(
            bars_p, vix_5m=vix_p, breadth_5m=rsp_above,
            start_date=d_trig.isoformat(), end_date=d_trig.isoformat(),
        ).portfolio.trades
    ) == 0
    assert len(
        InstitutionalShortDteRunner(_m3_cfg(True), chain_port=_M3Port()).run(
            bars_p, vix_5m=vix_p, breadth_5m=rsp_below,
            start_date=d_trig.isoformat(), end_date=d_trig.isoformat(),
        ).portfolio.trades
    ) == 1

    # 3. CALL invariance
    days_c = [
        d for d in (date(2026, 6, 8) + timedelta(days=i) for i in range(12)) if d.weekday() < 5
    ][:7]
    bars_c, rsp_c, vix_c = _make_wave10_call_a_bars(
        days_c, vix_base=12.2, trigger_days=(days_c[6],)
    )
    res_c_off = InstitutionalShortDteRunner(
        _m3_cfg(False, call_only=True), chain_port=_M3Port()
    ).run(
        bars_c, vix_5m=vix_c, breadth_5m=rsp_c,
        start_date=days_c[6].isoformat(), end_date=days_c[6].isoformat(),
    )
    res_c_on = InstitutionalShortDteRunner(_m3_cfg(True, call_only=True), chain_port=_M3Port()).run(
        bars_c, vix_5m=vix_c, breadth_5m=rsp_c,
        start_date=days_c[6].isoformat(), end_date=days_c[6].isoformat(),
    )
    assert len(res_c_off.portfolio.trades) >= 1
    assert res_c_on.portfolio.trades == res_c_off.portfolio.trades
    pd.testing.assert_frame_equal(
        res_c_on.portfolio.equity_curve, res_c_off.portfolio.equity_curve, check_exact=True
    )


def test_wave11_m4_chain_iv_term_ratio_and_l1_gates() -> None:
    """Wave 11 M4: compute_chain_iv_term_ratio edge cases and L1 term-ratio gates."""
    # Monday 2026-06-01 avoids US holidays for exact trading DTE mapping:
    # 0=Jun1, 1=Jun2, 2=Jun3, 4=Jun5, 5=Jun8, 6=Jun9, 7=Jun10, 8=Jun11, 10=Jun15, 11=Jun16
    ts_asof = to_et_timestamp(datetime(2026, 6, 1, 10, 0, 0))

    def _c(
        exp: date,
        right: OptionRight,
        strike: float,
        iv: float,
        bid: float = 2.0,
        ask: float = 2.2,
    ) -> OptionContract:
        return _make_contract(
            as_of_et=ts_asof, underlying="SPY", spot=600.0,
            expiration=exp, right=right, strike=strike, bid=bid, ask=ask, iv=iv,
        )

    # Empty & invalid spot
    assert compute_chain_iv_term_ratio(OptionChainSnapshot(ts_asof, "SPY", 600.0, ())) is None
    assert (
        compute_chain_iv_term_ratio(
            OptionChainSnapshot(ts_asof, "SPY", 0.0, (_c(date(2026, 6, 2), "C", 600.0, 0.2),))
        )
        is None
    )
    assert (
        compute_chain_iv_term_ratio(
            OptionChainSnapshot(
                ts_asof, "SPY", float("nan"), (_c(date(2026, 6, 2), "C", 600.0, 0.2),)
            )
        )
        is None
    )

    # Invalid quotes filtered out
    good_f = _c(date(2026, 6, 2), "C", 600.0, 0.22)
    bad_quotes = (
        replace(good_f, bid=2.5, ask=2.0),
        replace(good_f, mid=0.0),
        replace(good_f, iv=0.0),
        replace(good_f, iv=float("nan")),
        replace(good_f, bid=float("nan")),
    )
    back_ok = (_c(date(2026, 6, 10), "C", 600.0, 0.20),)
    assert (
        compute_chain_iv_term_ratio(
            OptionChainSnapshot(ts_asof, "SPY", 600.0, bad_quotes + back_ok)
        )
        is None
    )

    # Front 1..2 DTE preferred over 0 DTE; earliest 1 DTE beats 2 DTE
    snap_front = OptionChainSnapshot(
        ts_asof, "SPY", 600.0,
        (
            _c(date(2026, 6, 1), "C", 600.0, 0.50),   # 0 DTE (ignored when 1-2 exists)
            _c(date(2026, 6, 2), "C", 600.0, 0.24),   # 1 DTE (selected)
            _c(date(2026, 6, 3), "C", 600.0, 0.30),   # 2 DTE
            _c(date(2026, 6, 10), "C", 600.0, 0.20),  # 7 DTE
        ),
    )
    assert compute_chain_iv_term_ratio(snap_front) == pytest.approx(0.24 / 0.20)

    # 0 DTE fallback used ONLY when no 1..2 DTE exists
    snap_0dte = OptionChainSnapshot(
        ts_asof, "SPY", 600.0,
        (_c(date(2026, 6, 1), "C", 600.0, 0.30), _c(date(2026, 6, 10), "C", 600.0, 0.20)),
    )
    assert compute_chain_iv_term_ratio(snap_0dte) == pytest.approx(0.30 / 0.20)

    # Back 5..10 DTE selects min((abs(dte - 7), exp)); tie 6 vs 8 picks earlier 6; <5 / >10 ignored
    snap_back_7 = OptionChainSnapshot(
        ts_asof, "SPY", 600.0,
        (
            _c(date(2026, 6, 2), "C", 600.0, 0.20),
            _c(date(2026, 6, 9), "C", 600.0, 0.40),   # 6 DTE
            _c(date(2026, 6, 10), "C", 600.0, 0.25),  # 7 DTE (wins)
            _c(date(2026, 6, 11), "C", 600.0, 0.50),  # 8 DTE
            _c(date(2026, 6, 15), "C", 600.0, 0.60),  # 10 DTE
        ),
    )
    assert compute_chain_iv_term_ratio(snap_back_7) == pytest.approx(0.20 / 0.25)

    snap_back_tie = OptionChainSnapshot(
        ts_asof, "SPY", 600.0,
        (
            _c(date(2026, 6, 2), "C", 600.0, 0.20),
            _c(date(2026, 6, 9), "C", 600.0, 0.16),   # 6 DTE (wins tie over 8)
            _c(date(2026, 6, 11), "C", 600.0, 0.40),  # 8 DTE
        ),
    )
    assert compute_chain_iv_term_ratio(snap_back_tie) == pytest.approx(0.20 / 0.16)

    snap_back_oob = OptionChainSnapshot(
        ts_asof, "SPY", 600.0,
        (
            _c(date(2026, 6, 2), "C", 600.0, 0.20),
            _c(date(2026, 6, 5), "C", 600.0, 0.25),   # 4 DTE (<5)
            _c(date(2026, 6, 16), "C", 600.0, 0.25),  # 11 DTE (>10)
        ),
    )
    assert compute_chain_iv_term_ratio(snap_back_oob) is None

    # ATM strike tiebreak (abs(strike - spot), strike) averaging Call + Put IV
    snap_tie_k = OptionChainSnapshot(
        ts_asof, "SPY", 600.0,
        (
            _c(date(2026, 6, 2), "C", 599.0, 0.22),
            _c(date(2026, 6, 2), "P", 599.0, 0.26),   # avg 0.24 (beats 601.0 tie)
            _c(date(2026, 6, 2), "C", 601.0, 0.90),
            _c(date(2026, 6, 10), "C", 600.0, 0.18),
            _c(date(2026, 6, 10), "P", 600.0, 0.22),  # avg 0.20
        ),
    )
    assert compute_chain_iv_term_ratio(snap_tie_k) == pytest.approx(0.24 / 0.20)

    # 2. End-to-end Runner L1 gates
    d_prev, d_trig = date(2026, 6, 1), date(2026, 6, 2)
    bars_p, rsp_p, vix_p = _make_put_a_bars_multi(
        [d_prev, d_trig], vix_base=14.0, trigger_days=(d_trig,)
    )

    class _TermPort:
        def __init__(self, regime_bias: str, front_iv: float, back_iv: float | None) -> None:
            self._regime_bias = regime_bias
            self._front_iv = front_iv
            self._back_iv = back_iv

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
            return _make_fixed_iv_term_chain(
                as_of_et=as_of_et,
                underlying=underlying,
                spot_price=spot_price,
                front_iv=self._front_iv,
                back_iv=self._back_iv,
                regime_bias=self._regime_bias,
            )

    def _m4_cfg(
        *,
        pos_min: float | None = None,
        put_min: float | None = None,
        call_only: bool = False,
    ) -> InstitutionalOptionsConfig:
        return replace(
            InstitutionalOptionsConfig(),
            account_equity=50_000.0,
            primary_symbols=("SPY",),
            daily_trend_bias="BULLISH" if call_only else "BEARISH",
            macro_catalysts_et=(),
            layer1=Layer1Config(
                positive_gex_sizing_mult=1.0,
                positive_gex_min_iv_term_ratio=pos_min,
                min_put_iv_term_ratio=put_min,
            ),
            layer2=Layer2Config(
                rvol_min_periods=1,
                enable_put_setup_a=not call_only,
                enable_put_setup_b=False,
                enable_call_setup_a=call_only,
                enable_call_setup_b=False,
                call_breadth_mode="BREADTH_ETF_VWAP",
            ),
            layer3=Layer3Config(
                max_option_spread_pct_of_mid=0.05,
                max_option_spread_dollars=0.25,
                allow_high_iv_put_debit_spread=False,
                front_run_intraday_walls_t1=False,
            ),
            risk=RiskLimitsConfig(put_alloc_pct=0.04, put_alloc_max_pct=0.05),
        )

    # POSITIVE_GEX + positive_gex_min_iv_term_ratio=1.00
    for f_iv, b_iv in ((0.184, 0.20), (0.20, None)):
        res_r = InstitutionalShortDteRunner(
            _m4_cfg(pos_min=1.00), chain_port=_TermPort("POSITIVE_GEX", f_iv, b_iv)
        ).run(
            bars_p, vix_5m=vix_p, breadth_5m=rsp_p,
            start_date=d_trig.isoformat(), end_date=d_trig.isoformat(),
        )
        assert len(res_r.portfolio.trades) == 0
        assert any(
            r.reject_reason == "POSITIVE_GEX_IV_TERM_BELOW_MIN"
            for r in res_r.portfolio.rejected_trades
        )

    for f_iv, b_iv in ((0.20, 0.20), (0.216, 0.20)):
        res_ok = InstitutionalShortDteRunner(
            _m4_cfg(pos_min=1.00), chain_port=_TermPort("POSITIVE_GEX", f_iv, b_iv)
        ).run(
            bars_p, vix_5m=vix_p, breadth_5m=rsp_p,
            start_date=d_trig.isoformat(), end_date=d_trig.isoformat(),
        )
        assert len(res_ok.portfolio.trades) == 1

    # POSITIVE_GEX_PROXY (no OI/gamma + low VIX, ratio=None) -> fail closed
    res_proxy = InstitutionalShortDteRunner(
        _m4_cfg(pos_min=1.00), chain_port=_TermPort("PROXY", 0.20, None)
    ).run(
        bars_p, vix_5m=vix_p, breadth_5m=rsp_p,
        start_date=d_trig.isoformat(), end_date=d_trig.isoformat(),
    )
    assert len(res_proxy.portfolio.trades) == 0
    assert any(
        r.reject_reason == "POSITIVE_GEX_IV_TERM_BELOW_MIN"
        for r in res_proxy.portfolio.rejected_trades
    )

    # NEGATIVE_GEX passthrough when only positive_gex_min_iv_term_ratio=1.00
    res_neg_pass = InstitutionalShortDteRunner(
        _m4_cfg(pos_min=1.00), chain_port=_TermPort("NEGATIVE_GEX", 0.184, 0.20)
    ).run(
        bars_p, vix_5m=vix_p, breadth_5m=rsp_p,
        start_date=d_trig.isoformat(), end_date=d_trig.isoformat(),
    )
    assert len(res_neg_pass.portfolio.trades) == 1

    # min_put_iv_term_ratio=0.95 on NEGATIVE_GEX
    for f_iv, b_iv in ((0.18, 0.20), (0.20, None)):
        res_p_rej = InstitutionalShortDteRunner(
            _m4_cfg(put_min=0.95), chain_port=_TermPort("NEGATIVE_GEX", f_iv, b_iv)
        ).run(
            bars_p, vix_5m=vix_p, breadth_5m=rsp_p,
            start_date=d_trig.isoformat(), end_date=d_trig.isoformat(),
        )
        assert len(res_p_rej.portfolio.trades) == 0
        assert any(
            r.reject_reason == "PUT_IV_TERM_BELOW_MIN"
            for r in res_p_rej.portfolio.rejected_trades
        )

    res_p_eq = InstitutionalShortDteRunner(
        _m4_cfg(put_min=0.95), chain_port=_TermPort("NEGATIVE_GEX", 0.19, 0.20)
    ).run(
        bars_p, vix_5m=vix_p, breadth_5m=rsp_p,
        start_date=d_trig.isoformat(), end_date=d_trig.isoformat(),
    )
    assert len(res_p_eq.portfolio.trades) == 1

    # CALL invariance under min_put_iv_term_ratio=0.95 with ratio=0.80
    days_c = [
        d for d in (date(2026, 6, 8) + timedelta(days=i) for i in range(12)) if d.weekday() < 5
    ][:7]
    bars_c, rsp_c, vix_c = _make_wave10_call_a_bars(
        days_c, vix_base=12.2, trigger_days=(days_c[6],)
    )
    res_c_pass = InstitutionalShortDteRunner(
        _m4_cfg(put_min=0.95, call_only=True), chain_port=_TermPort("NEGATIVE_GEX", 0.16, 0.20)
    ).run(
        bars_c, vix_5m=vix_c, breadth_5m=rsp_c,
        start_date=days_c[6].isoformat(), end_date=days_c[6].isoformat(),
    )
    assert len(res_c_pass.portfolio.trades) == 1


def test_wave11_m5_floored_profile_t1_and_orl15_call_setup_a() -> None:
    """Wave 11 M5: floored profile T1 ladder (PUT/CALL) and causal ORL_15 CALL_SETUP_A."""
    empty_vp = VolumeProfile(
        buckets=(), volumes=(), poc=0.0, vah=0.0, val=0.0,
        hvns=(), lvns=(), total_volume=0.0, mean_volume=0.0, std_volume=0.0,
    )
    cfg_off = Layer3Config(
        enforce_min_t1_room_on_profile_nodes=False,
        min_wall_t1_room_em_mult=0.25,
        vp_front_run_dollars=0.10,
        front_run_intraday_walls_t1=False,
    )
    cfg_on = replace(cfg_off, enforce_min_t1_room_on_profile_nodes=True)
    # em_1sigma=4.0 => min_wall_room=1.0, fallback PUT=598.0 / CALL=602.0

    # PUT: tight POC=599.50 (+0.10=599.60, room 0.40 < 1.0), boundary HVN=598.90 (room=1.0)
    put_prior = replace(empty_vp, poc=599.50, hvns=(598.90, 598.40))
    l_put_off = build_target_ladder(
        "PUT", 600.0, 4.0, put_prior, empty_vp, None, None, config=cfg_off
    )
    l_put_on = build_target_ladder(
        "PUT", 600.0, 4.0, put_prior, empty_vp, None, None, config=cfg_on
    )
    assert l_put_off is not None and l_put_off.t1 == pytest.approx(599.60)
    assert l_put_on is not None and l_put_on.t1 == pytest.approx(599.00)
    put_wider = replace(empty_vp, poc=599.50, hvns=(598.40,))
    l_put_w = build_target_ladder(
        "PUT", 600.0, 4.0, put_wider, empty_vp, None, None, config=cfg_on
    )
    assert l_put_w is not None and l_put_w.t1 == pytest.approx(598.50)
    put_only_tight = replace(empty_vp, poc=599.50, hvns=(599.20,))
    l_put_fb = build_target_ladder(
        "PUT", 600.0, 4.0, put_only_tight, empty_vp, None, None, config=cfg_on
    )
    assert l_put_fb is not None and l_put_fb.t1 == pytest.approx(598.0)

    # CALL: tight POC=600.50 (-0.10=600.40, room 0.40 < 1.0), boundary HVN=601.10 (room=1.0)
    call_prior = replace(empty_vp, poc=600.50, hvns=(601.10, 601.60))
    l_call_off = build_target_ladder(
        "CALL", 600.0, 4.0, call_prior, empty_vp, None, None, config=cfg_off
    )
    l_call_on = build_target_ladder(
        "CALL", 600.0, 4.0, call_prior, empty_vp, None, None, config=cfg_on
    )
    assert l_call_off is not None and l_call_off.t1 == pytest.approx(600.40)
    assert l_call_on is not None and l_call_on.t1 == pytest.approx(601.00)
    call_wider = replace(empty_vp, poc=600.50, hvns=(601.60,))
    l_call_w = build_target_ladder(
        "CALL", 600.0, 4.0, call_wider, empty_vp, None, None, config=cfg_on
    )
    assert l_call_w is not None and l_call_w.t1 == pytest.approx(601.50)
    call_only_tight = replace(empty_vp, poc=600.50, hvns=(600.80,))
    l_call_fb = build_target_ladder(
        "CALL", 600.0, 4.0, call_only_tight, empty_vp, None, None, config=cfg_on
    )
    assert l_call_fb is not None and l_call_fb.t1 == pytest.approx(602.0)

    # 2. Causal ORL_15 unlock in _build_causal_liquidity
    d_prev, d_trig = date(2026, 6, 15), date(2026, 6, 16)
    spy_orl = _make_rth_bars([d_prev, d_trig], base_price=600.0, step_per_bar=0.0, volume=100_000.0)
    # Place PDL far away (580.0) so ONLY ORL_15 is in sweep range
    m_prev = pd.DatetimeIndex(spy_orl.index).date == d_prev
    spy_orl.loc[m_prev, ["open", "high", "low", "close"]] = [585.0, 610.0, 580.0, 585.0]
    invs = runner_mod._preindex_session_liquidity(spy_orl, gap_min_pct=0.002)
    inv_t = invs[d_trig]
    for hh, mm in ((9, 35), (9, 40)):
        liq_pre = runner_mod._build_causal_liquidity(
            inv_t, to_et_timestamp(datetime.combine(d_trig, time(hh, mm, 0))),
            today_min_low=599.0, today_max_high=601.0,
        )
        assert liq_pre.orl_15 is None
    liq_post = runner_mod._build_causal_liquidity(
        inv_t, to_et_timestamp(datetime.combine(d_trig, time(9, 45, 0))),
        today_min_low=599.0, today_max_high=601.0,
    )
    assert liq_post.orl_15 is not None

    # 3. SetupStateMachine unit check on post-09:45 ORL_15 sweep & reclaim
    orl_val = 599.20
    liq_sweep = SessionLiquidityLevels(
        as_of_et=to_et_timestamp(datetime.combine(d_trig, time(9, 50, 0))),
        session_date=d_trig.isoformat(),
        pdh=610.0, pdl=580.0, pdc=585.0, onh=None, onl=None,
        orh_15=601.0, orl_15=orl_val, or_mid=600.10, ibh_60=None, ibl_60=None,
        unfilled_gap_zones=(),
    )
    ctx_sw = ClosedBarContext(
        symbol="SPY",
        bar_timestamp_et=to_et_timestamp(datetime.combine(d_trig, time(9, 50, 0))),
        is_closed_bar=True,
        open_5m=599.50, high_5m=599.60, low_5m=598.80, close_5m=599.05, volume_5m=160_000.0,
        prev_open_5m=599.80, prev_high_5m=599.90, prev_low_5m=599.20, prev_close_5m=599.50,
        rvol_5m=1.6, intraday_vwap=599.60, vwap_plus1=600.5, vwap_minus1=598.7,
        vwap_plus2=601.5, vwap_minus2=597.7, liquidity=liq_sweep,
        climax_low_B_price=500.0, paired_spot=501.0, paired_vwap=500.0,
        vix_close=13.0, vix_vwap=14.0, tick_close=500.0, tick_3bar_avg=450.0,
        primary_ret_nbar=0.002, paired_ret_nbar=0.002,
        breadth_close=201.0, breadth_vwap=200.0, breadth_ret_nbar=0.002,
    )
    ctx_rec = replace(
        ctx_sw,
        bar_timestamp_et=to_et_timestamp(datetime.combine(d_trig, time(9, 55, 0))),
        open_5m=599.10, high_5m=600.60, low_5m=599.05, close_5m=600.40, volume_5m=240_000.0,
        prev_open_5m=599.50, prev_high_5m=599.60, prev_low_5m=598.80, prev_close_5m=599.05,
        rvol_5m=2.0,
    )
    for inc_orl in (False, True):
        sm = SetupStateMachine(
            Layer2Config(
                enable_put_setup_a=False, enable_put_setup_b=False,
                enable_call_setup_a=True, enable_call_setup_b=False,
                rvol_min_periods=1,
                include_orl15_in_call_setup_a=inc_orl,
            )
        )
        assert sm.evaluate_bar(ctx_sw) == ()
        emitted = sm.evaluate_bar(ctx_rec)
        if not inc_orl:
            assert emitted == ()
        else:
            assert len(emitted) == 1
            assert emitted[0].setup_type == "CALL_SETUP_A"
            assert emitted[0].reference_level_name == "ORL_15"
            assert emitted[0].reference_level_price == pytest.approx(orl_val)

    # 4. End-to-end InstitutionalShortDteRunner ORL_15 CALL_SETUP_A test
    days_e = [
        d for d in (date(2026, 6, 8) + timedelta(days=i) for i in range(12)) if d.weekday() < 5
    ][:7]
    d_t = days_e[6]
    bars_o, rsp_o, vix_o = _make_wave10_call_a_bars(days_e, vix_base=12.2, trigger_days=())
    spy_o, qqq_o = bars_o["SPY"], bars_o["QQQ"]
    # Keep all prior sessions far below (580-590) so PDL=580.0 and no HVN blocks spot
    for p_d in days_e[:6]:
        mp = pd.DatetimeIndex(spy_o.index).date == p_d
        spy_o.loc[mp, ["open", "high", "low", "close"]] = [585.0, 586.0, 580.0, 585.0]
    ts_0 = to_et_timestamp(datetime.combine(d_t, time(9, 30, 0)))
    spy_o.loc[ts_0, ["open", "high", "low", "close"]] = [600.0, 600.9, 599.2, 599.8]
    spy_o.loc[
        to_et_timestamp(datetime.combine(d_t, time(9, 35, 0))),
        ["open", "high", "low", "close"],
    ] = [599.8, 600.2, 599.4, 599.7]
    spy_o.loc[
        to_et_timestamp(datetime.combine(d_t, time(9, 40, 0))),
        ["open", "high", "low", "close"],
    ] = [599.7, 600.0, 599.5, 599.8]
    # Post-09:45 sweep below ORL_15=599.2 at 09:45 (close 09:50), reclaim at 09:50 (close 09:55)
    spy_o.loc[
        to_et_timestamp(datetime.combine(d_t, time(9, 45, 0))),
        ["open", "high", "low", "close", "volume"],
    ] = [599.7, 599.8, 598.8, 599.0, 180_000.0]
    spy_o.loc[
        to_et_timestamp(datetime.combine(d_t, time(9, 50, 0))),
        ["open", "high", "low", "close", "volume"],
    ] = [599.1, 600.7, 599.0, 600.4, 240_000.0]
    for hh, mm in ((9, 55), (10, 0), (10, 5), (10, 10), (10, 15), (10, 20)):
        spy_o.loc[
            to_et_timestamp(datetime.combine(d_t, time(hh, mm, 0))),
            ["open", "high", "low", "close"],
        ] = [600.4, 600.6, 600.2, 600.45]
    vix_o.loc[ts_0, ["open", "high", "low", "close"]] = [13.2, 13.3, 13.1, 13.2]
    for step_k, (hh, mm) in enumerate(
        ((9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0), (10, 5), (10, 10))
    ):
        ts_k = to_et_timestamp(datetime.combine(d_t, time(hh, mm, 0)))
        vix_o.loc[ts_k, ["open", "high", "low", "close"]] = [12.2, 12.3, 12.1, 12.2]
        ramp = 0.20 + min(step_k, 4) * 0.30
        qqq_o.loc[ts_k, ["open", "high", "low", "close"]] = [
            501.5 + ramp - 0.1, 501.5 + ramp + 0.1, 501.5 + ramp - 0.2, 501.5 + ramp
        ]
        rsp_o.loc[ts_k, ["open", "high", "low", "close"]] = [
            201.5 + ramp - 0.1, 201.5 + ramp + 0.1, 201.5 + ramp - 0.2, 201.5 + ramp
        ]

    class _M5OrlPort:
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
            ts_q = to_et_timestamp(as_of_et)
            exp_d = ts_q.date() + timedelta(days=2)
            if exp_d.weekday() >= 5:
                exp_d += timedelta(days=7 - exp_d.weekday())
            return OptionChainSnapshot(
                as_of_et=ts_q, underlying=underlying, spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="C", strike=round(spot_price),
                        bid=2.48, ask=2.52, iv=0.18, delta=0.60, oi=5000,
                    ),
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="P", strike=round(spot_price),
                        bid=2.48, ask=2.52, iv=0.18, delta=-0.52, oi=5000,
                    ),
                    *_wave10_far_walls(ts_q, underlying, spot_price, exp_d),
                ),
            )

    for inc_orl in (False, True):
        cfg_o = replace(
            InstitutionalOptionsConfig(),
            account_equity=50_000.0,
            primary_symbols=("SPY",),
            daily_trend_bias="BULLISH",
            macro_catalysts_et=(),
            layer1=Layer1Config(positive_gex_sizing_mult=1.0),
            layer2=Layer2Config(
                rvol_min_periods=1,
                enable_put_setup_a=False, enable_put_setup_b=False,
                enable_call_setup_a=True, enable_call_setup_b=False,
                call_breadth_mode="BREADTH_ETF_VWAP",
                include_orl15_in_call_setup_a=inc_orl,
            ),
            layer3=Layer3Config(
                max_option_spread_pct_of_mid=0.05,
                max_option_spread_dollars=0.25,
                front_run_intraday_walls_t1=False,
            ),
        )
        res_o = InstitutionalShortDteRunner(cfg_o, chain_port=_M5OrlPort()).run(
            {"SPY": spy_o, "QQQ": qqq_o}, vix_5m=vix_o, breadth_5m=rsp_o,
            start_date=d_t.isoformat(), end_date=d_t.isoformat(),
        )
        if not inc_orl:
            assert len(res_o.portfolio.trades) == 0
        else:
            assert len(res_o.portfolio.trades) == 1
            assert res_o.telemetry_records[0].setup_type == "CALL_SETUP_A"


def test_wave11_m6_cli_parallel_parity_and_hide_the_future(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 11 M6: --grid wave11 workers=1 vs workers=2 CLI parity & W11_C11 Hide-the-Future."""
    # 1. --grid wave11 CLI smoke parity (workers=1 vs workers=2) with XLK confirmation sidecar
    all_d = [
        date(2026, 6, 15), date(2026, 6, 16),
        date(2026, 6, 17), date(2026, 6, 18),
        date(2026, 6, 19), date(2026, 6, 22),
    ]
    bars_cli, rsp_cli, vix_cli = _make_put_a_bars_multi(
        all_d, trigger_days=tuple(all_d), qqq_above_vwap_days=tuple(all_d),
    )
    d_5m = tmp_path / "m6_ohlcv_5m"
    store_5m = RthBarStore(d_5m, timeframe="5m", rth_only=False)
    for sym_s, df_s in (
        ("SPY", bars_cli["SPY"]),
        ("QQQ", bars_cli["QQQ"]),
        ("XLK", bars_cli["XLK"]),
        ("RSP", rsp_cli),
        ("$VIX_BC", vix_cli),
    ):
        store_5m.save_symbol(sym_s, df_s)

    d_1m = tmp_path / "m6_ohlcv_1m"
    store_1m = RthBarStore(d_1m, timeframe="1m", rth_only=False)
    spy_parts: list[pd.DataFrame] = []
    for offset_m in range(5):
        sub = bars_cli["SPY"].copy()
        sub.index = pd.DatetimeIndex(bars_cli["SPY"].index) + pd.Timedelta(minutes=offset_m)
        sub["volume"] = bars_cli["SPY"]["volume"] / 5.0
        spy_parts.append(sub)
    store_1m.save_symbol("SPY", pd.concat(spy_parts).sort_index())

    chain_dir = tmp_path / "m6_chains"
    _write_uniform_parquet_chains(
        chain_dir, all_d, (("SPY", 600.0),), put_oi=20_000, call_oi=1_000,
    )

    base_cli_cfg = replace(
        InstitutionalOptionsConfig(),
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        daily_trend_bias="BEARISH",
        macro_catalysts_et=(),
        layer1=Layer1Config(positive_gex_sizing_mult=1.0, block_positive_gex_entries=True),
        layer2=Layer2Config(
            rvol_min_periods=1,
            enable_put_setup_a=True, enable_put_setup_b=False,
            enable_call_setup_a=False, enable_call_setup_b=False,
            confirmation_symbol="XLK",
            put_require_breadth_below_vwap=True,
        ),
        layer3=Layer3Config(
            max_option_spread_pct_of_mid=0.05,
            max_option_spread_dollars=0.25,
            allow_high_iv_put_debit_spread=False,
            enforce_min_t1_room_on_profile_nodes=True,
        ),
        risk=RiskLimitsConfig(put_alloc_pct=0.04, put_alloc_max_pct=0.05),
    )
    cfg_path = tmp_path / "m6_cfg.json"
    cfg_path.write_text(base_cli_cfg.to_json(), encoding="utf-8")

    q_syn = (
        QuarterSlice("Q1", "2026-06-15", "2026-06-16"),
        QuarterSlice("Q2", "2026-06-17", "2026-06-18"),
        QuarterSlice("Q3", "2026-06-19", "2026-06-22"),
    )
    full_w11 = build_wave11_hypothesis_grid(base_cli_cfg)
    w11_slice = (
        ShortDteCandidateSpec(
            candidate_id=full_w11[9].candidate_id,
            complexity_rank=0,
            description=full_w11[9].description,
            config=base_cli_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id=full_w11[11].candidate_id,
            complexity_rank=1,
            description=full_w11[11].description,
            config=replace(
                base_cli_cfg,
                layer2=replace(base_cli_cfg.layer2, include_orl15_in_call_setup_a=True),
            ),
        ),
    )
    monkeypatch.setattr(wfa_cli_mod, "DEFAULT_WAVE9_MULTIYEAR_QUARTERS", q_syn)
    monkeypatch.setattr(wfa_cli_mod, "build_wave11_hypothesis_grid", lambda _cfg: w11_slice)

    out_w1 = tmp_path / "m6_wfa_w1"
    out_w2 = tmp_path / "m6_wfa_w2"
    for w_val, out_dir in ((1, out_w1), (2, out_w2)):
        rc = wfa_cli_main(
            [
                "--config-json", str(cfg_path),
                "--data-dir", str(d_5m),
                "--data-1m-dir", str(d_1m),
                "--chain-dir", str(chain_dir),
                "--breadth-symbol", "RSP",
                "--out-dir", str(out_dir),
                "--grid", "wave11",
                "--quarters", "multiyear_12q",
                "--workers", str(w_val),
                "--train-quarters-rolling", "1",
                "--min-is-trades", "1",
            ]
        )
        assert rc == 0
        out_txt = capsys.readouterr().out
        assert "WARNING: 1m data" not in out_txt

    oos_w1 = pd.read_csv(out_w1 / "oos_anchored_trade_log.csv")
    assert len(oos_w1) > 0
    for fname in (
        "candidate_quarter_matrix.csv",
        "wfa_anchored_2fold.csv",
        "oos_anchored_trade_log.csv",
        "selected_consensus_config.json",
    ):
        assert (out_w1 / fname).read_text(encoding="utf-8") == (out_w2 / fname).read_text(
            encoding="utf-8"
        )

    # 2. 10-session Hide-the-Future bit identity on W11_C11 with OHLC*10, vol*100, and NaNs
    canon_cfg = InstitutionalOptionsConfig.from_json_file(
        Path("outputs/canonical_tier13_short_dte.json")
    )
    w11_c11_cfg = replace(
        build_wave11_hypothesis_grid(canon_cfg)[11].config,
        daily_trend_bias="BEARISH",
        macro_catalysts_et=(),
    )
    days_10: list[date] = []
    cur_d = date(2026, 6, 8)
    while len(days_10) < 10:
        if cur_d.weekday() < 5:
            days_10.append(cur_d)
        cur_d += timedelta(days=1)
    cutoff_date = days_10[6].isoformat()

    bars_b, rsp_b, vix_b = _make_put_a_bars_multi(
        days_10, vix_base=18.5, trigger_days=(days_10[6],)
    )
    for prev_i in range(6):
        m_e = pd.DatetimeIndex(bars_b["SPY"].index).date == days_10[prev_i]
        bars_b["SPY"].loc[m_e, ["open", "high", "low", "close"]] = [608.0, 609.0, 607.0, 608.0]
    bars_s = {sym_k: df_k.copy() for sym_k, df_k in bars_b.items()}
    rsp_s = rsp_b.copy()
    vix_s = vix_b.copy()
    tail_dates = set(days_10[7:])
    for df_k in (*bars_s.values(), rsp_s, vix_s):
        idx_dates = pd.DatetimeIndex(df_k.index).date
        mask_t = np.array([dx in tail_dates for dx in idx_dates], dtype=bool)
        df_k.loc[mask_t, ["open", "high", "low", "close"]] *= 10.0
        df_k.loc[mask_t, "volume"] *= 100.0
        tail_pos = np.flatnonzero(mask_t)
        df_k.iloc[tail_pos[:3], df_k.columns.get_loc("close")] = float("nan")
        df_k.iloc[tail_pos[3:6], df_k.columns.get_loc("volume")] = float("nan")

    class _M6HtfPort:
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
            ts_q = to_et_timestamp(as_of_et)
            exp_d = ts_q.date() + timedelta(days=2)
            if exp_d.weekday() >= 5:
                exp_d += timedelta(days=7 - exp_d.weekday())
            return OptionChainSnapshot(
                as_of_et=ts_q, underlying=underlying, spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="P", strike=round(spot_price),
                        bid=2.48, ask=2.52, iv=0.18, delta=-0.52, gamma=0.08, oi=20_000,
                    ),
                    _make_contract(
                        as_of_et=ts_q, underlying=underlying, spot=spot_price,
                        expiration=exp_d, right="C", strike=round(spot_price),
                        bid=2.48, ask=2.52, iv=0.18, delta=0.58, gamma=0.02, oi=1_000,
                    ),
                    *_wave10_far_walls(ts_q, underlying, spot_price, exp_d),
                ),
            )

    res_base = InstitutionalShortDteRunner(w11_c11_cfg, chain_port=_M6HtfPort()).run(
        bars_b, vix_5m=vix_b, breadth_5m=rsp_b,
        start_date=days_10[0].isoformat(), end_date=days_10[-1].isoformat(),
    )
    res_shock = InstitutionalShortDteRunner(w11_c11_cfg, chain_port=_M6HtfPort()).run(
        bars_s, vix_5m=vix_s, breadth_5m=rsp_s,
        start_date=days_10[0].isoformat(), end_date=days_10[-1].isoformat(),
    )
    pref_trades_base = [t for t in res_base.portfolio.trades if t.session_date <= cutoff_date]
    pref_trades_shock = [t for t in res_shock.portfolio.trades if t.session_date <= cutoff_date]
    assert len(pref_trades_base) >= 1
    assert {t.symbol for t in pref_trades_base} == {"SPY"}
    assert pref_trades_base == pref_trades_shock
    pref_tel_base = [
        r for r in res_base.telemetry_records if r.entry_timestamp_et[:10] <= cutoff_date
    ]
    pref_tel_shock = [
        r for r in res_shock.telemetry_records if r.entry_timestamp_et[:10] <= cutoff_date
    ]
    assert pref_tel_base == pref_tel_shock
    eq_base = res_base.portfolio.equity_curve.loc[
        res_base.portfolio.equity_curve["session_date"] <= cutoff_date
    ].reset_index(drop=True)
    eq_shock = res_shock.portfolio.equity_curve.loc[
        res_shock.portfolio.equity_curve["session_date"] <= cutoff_date
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(eq_base, eq_shock, check_exact=True)


# ---------------------------------------------------------------------------
# W11-LOW-01 & W11-LOW-02: Paired Context Boundary & Orthogonal Regressions
# ---------------------------------------------------------------------------


def test_w11_low01_paired_spot_vwap_no_prior_day_or_premarket_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d1 = date(2026, 6, 15)
    d2 = date(2026, 6, 16)
    days = [d1, d2]

    class _SimplePort:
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
            ts_q = to_et_timestamp(as_of_et)
            exp_d = ts_q.date() + timedelta(days=2)
            return OptionChainSnapshot(
                as_of_et=ts_q,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q,
                        underlying=underlying,
                        spot=spot_price,
                        expiration=exp_d,
                        right="P",
                        strike=round(spot_price),
                        bid=2.48,
                        ask=2.52,
                        iv=0.20,
                        delta=-0.50,
                        gamma=0.08,
                        oi=20_000,
                    ),
                    _make_contract(
                        as_of_et=ts_q,
                        underlying=underlying,
                        spot=spot_price,
                        expiration=exp_d,
                        right="C",
                        strike=round(spot_price),
                        bid=2.48,
                        ask=2.52,
                        iv=0.20,
                        delta=0.50,
                        gamma=0.02,
                        oi=1_000,
                    ),
                    *_wave10_far_walls(ts_q, underlying, spot_price, exp_d),
                ),
            )

    orig_eval = runner_mod.SetupStateMachine.evaluate_bar
    for conf_sym, paired_sym in ((None, "QQQ"), ("XLK", "XLK")):
        for add_premarket_bar in (False, True):
            bars, _rsp_5m, vix_5m = _make_put_a_bars_multi(days, trigger_days=(d2,))
            # Give paired_sym only day-1 RTH bars (close < vwap on d1 so a leak passes PUT gate).
            paired_full = bars[paired_sym]
            paired_d1 = paired_full.loc[pd.DatetimeIndex(paired_full.index).date == d1].copy()
            d1_last_ts = cast(pd.Timestamp, paired_d1.index[-1])
            paired_d1.loc[d1_last_ts, ["open", "high", "low", "close"]] = [
                100.0,
                101.0,
                99.0,
                99.5,
            ]
            if add_premarket_bar:
                pm_ts = to_et_timestamp(datetime.combine(d2, time(9, 25, 0)))
                pm_row = pd.DataFrame(
                    {
                        "open": [95.0],
                        "high": [96.0],
                        "low": [94.0],
                        "close": [94.5],
                        "volume": [10_000.0],
                    },
                    index=pd.DatetimeIndex([pm_ts], name="timestamp"),
                )
                paired_d1 = pd.concat([paired_d1, pm_row]).sort_index()
            bars[paired_sym] = paired_d1

            captured_d2: list[ClosedBarContext] = []

            def _spy_eval(
                self: SetupStateMachine,
                ctx: ClosedBarContext,
                _bucket: list[ClosedBarContext] = captured_d2,
            ) -> tuple[SetupSignal, ...]:
                if ctx.symbol == "SPY" and ctx.bar_timestamp_et.date() == d2:
                    _bucket.append(ctx)
                return orig_eval(self, ctx)

            monkeypatch.setattr(runner_mod.SetupStateMachine, "evaluate_bar", _spy_eval)
            cfg = replace(
                InstitutionalOptionsConfig(),
                account_equity=50_000.0,
                primary_symbols=("SPY",),
                daily_trend_bias="BEARISH",
                macro_catalysts_et=(),
                layer2=Layer2Config(
                    rvol_min_periods=1,
                    enable_put_setup_a=True,
                    enable_put_setup_b=False,
                    enable_call_setup_a=False,
                    enable_call_setup_b=False,
                    confirmation_symbol=conf_sym,
                ),
            )
            res = InstitutionalShortDteRunner(cfg, chain_port=_SimplePort()).run(
                bars,
                vix_5m=vix_5m,
                start_date=d1.isoformat(),
                end_date=d2.isoformat(),
            )
            monkeypatch.setattr(runner_mod.SetupStateMachine, "evaluate_bar", orig_eval)

            assert len(captured_d2) > 0
            assert all(c.paired_spot is None for c in captured_d2)
            assert all(c.paired_vwap is None for c in captured_d2)
            assert len(res.portfolio.trades) == 0


def test_w11_low02_paired_sma_breadth_iv_term_profile_and_orl15(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # M2: resolve_required_bar_symbols deduplication/order + paired SMA symmetry.
    assert resolve_required_bar_symbols(
        ["spy", "SPY", "qqq"], confirmation_symbols=["xlk", None, "XLK", " "]
    ) == ("SPY", "QQQ", "XLK")
    assert resolve_required_bar_symbols(["IWM"], confirmation_symbols=("XLK",)) == (
        "IWM",
        "SPY",
        "XLK",
    )

    d1 = date(2026, 6, 15)
    d2 = date(2026, 6, 16)
    days = [d1, d2]

    class _W11Port:
        def __init__(
            self,
            *,
            front_iv: float = 0.18,
            back_iv: float = 0.22,
            put_oi: int = 20_000,
            call_oi: int = 1_000,
        ) -> None:
            self._front_iv = front_iv
            self._back_iv = back_iv
            self._put_oi = put_oi
            self._call_oi = call_oi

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
            ts_q = to_et_timestamp(as_of_et)
            exp_f = ts_q.date() + timedelta(days=2)
            if exp_f.weekday() >= 5:
                exp_f += timedelta(days=7 - exp_f.weekday())
            exp_b = exp_f + timedelta(days=7)
            if exp_b.weekday() >= 5:
                exp_b += timedelta(days=7 - exp_b.weekday())
            return OptionChainSnapshot(
                as_of_et=ts_q,
                underlying=underlying,
                spot_price=spot_price,
                contracts=(
                    _make_contract(
                        as_of_et=ts_q,
                        underlying=underlying,
                        spot=spot_price,
                        expiration=exp_f,
                        right="P",
                        strike=round(spot_price),
                        bid=2.48,
                        ask=2.52,
                        iv=self._front_iv,
                        delta=-0.50,
                        gamma=0.05,
                        oi=self._put_oi,
                    ),
                    _make_contract(
                        as_of_et=ts_q,
                        underlying=underlying,
                        spot=spot_price,
                        expiration=exp_f,
                        right="C",
                        strike=round(spot_price),
                        bid=2.48,
                        ask=2.52,
                        iv=self._front_iv,
                        delta=0.50,
                        gamma=0.05,
                        oi=self._call_oi,
                    ),
                    _make_contract(
                        as_of_et=ts_q,
                        underlying=underlying,
                        spot=spot_price,
                        expiration=exp_b,
                        right="C",
                        strike=round(spot_price),
                        bid=4.48,
                        ask=4.52,
                        iv=self._back_iv,
                        delta=0.50,
                        gamma=0.03,
                        oi=1_000,
                    ),
                ),
            )

    def _run_sma_pair(
        spy_bias: Literal["BULLISH", "BEARISH"],
        paired_bias: Literal["BULLISH", "BEARISH"],
        conf_sym: str | None,
    ) -> list[str]:
        bars_m, _rsp_m, vix_m = _make_put_a_bars_multi(days, trigger_days=(d2,))
        target_pair = conf_sym if conf_sym is not None else "QQQ"
        orig_regime = runner_mod.compute_causal_daily_trend_regime

        def _fake_regime(
            df: pd.DataFrame, *args: Any, **kwargs: Any
        ) -> dict[str, Literal["BULLISH", "BEARISH", "NEUTRAL"]]:
            del args, kwargs
            lvl = float(df["close"].iloc[0])
            b_val = paired_bias if (target_pair == "XLK" and lvl < 300.0) else (
                paired_bias if (target_pair == "QQQ" and 450.0 <= lvl <= 550.0) else spy_bias
            )
            return {d1.isoformat(): b_val, d2.isoformat(): b_val}

        monkeypatch.setattr(runner_mod, "compute_causal_daily_trend_regime", _fake_regime)
        cfg_sma = replace(
            InstitutionalOptionsConfig(),
            account_equity=50_000.0,
            primary_symbols=("SPY",),
            daily_trend_bias="BEARISH",
            macro_catalysts_et=(),
            layer1=Layer1Config(
                daily_trend_mode="CAUSAL_SMA",
                use_paired_daily_trend_on_single_primary=True,
                block_put_setup_a_in_bull_trend=True,
            ),
            layer2=Layer2Config(
                rvol_min_periods=1,
                enable_put_setup_a=True,
                enable_put_setup_b=False,
                enable_call_setup_a=False,
                enable_call_setup_b=False,
                confirmation_symbol=conf_sym,
            ),
        )
        res = InstitutionalShortDteRunner(cfg_sma, chain_port=_W11Port()).run(
            bars_m, vix_5m=vix_m, start_date=d1.isoformat(), end_date=d2.isoformat()
        )
        monkeypatch.setattr(runner_mod, "compute_causal_daily_trend_regime", orig_regime)
        return [r.reject_reason for r in res.portfolio.rejected_trades]

    # SPY BEARISH + QQQ BULLISH -> NEUTRAL (NOT blocked by BULL_TREND_PUT_SETUP_A_BLOCKED).
    rej_neutral = _run_sma_pair("BEARISH", "BULLISH", None)
    assert "BULL_TREND_PUT_SETUP_A_BLOCKED" not in rej_neutral
    # confirmation_symbol="XLK": SPY BULLISH + XLK BULLISH -> BULLISH blocks PUT.
    rej_bull = _run_sma_pair("BULLISH", "BULLISH", "XLK")
    assert "BULL_TREND_PUT_SETUP_A_BLOCKED" in rej_bull

    # M3: put_require_breadth_below_vwap=True ignores 09:25 ET premarket RSP bar on d_trig.
    bars_b, rsp_b, vix_b = _make_put_a_bars_multi(days, trigger_days=(d2,))
    rsp_d1 = rsp_b.loc[pd.DatetimeIndex(rsp_b.index).date == d1].copy()
    pm_rsp_ts = to_et_timestamp(datetime.combine(d2, time(9, 25, 0)))
    pm_rsp = pd.DataFrame(
        {
            "open": [199.0],
            "high": [199.5],
            "low": [198.0],
            "close": [198.2],
            "volume": [50_000.0],
        },
        index=pd.DatetimeIndex([pm_rsp_ts], name="timestamp"),
    )
    rsp_pm_only_d2 = pd.concat([rsp_d1, pm_rsp]).sort_index()
    seen_breadth: list[tuple[float | None, float | None]] = []
    orig_eval = runner_mod.SetupStateMachine.evaluate_bar

    def _spy_breadth(
        self: SetupStateMachine, ctx: ClosedBarContext
    ) -> tuple[SetupSignal, ...]:
        if ctx.symbol == "SPY" and ctx.bar_timestamp_et.date() == d2:
            seen_breadth.append((ctx.breadth_close, ctx.breadth_vwap))
        return orig_eval(self, ctx)

    monkeypatch.setattr(runner_mod.SetupStateMachine, "evaluate_bar", _spy_breadth)
    cfg_br = replace(
        InstitutionalOptionsConfig(),
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        daily_trend_bias="BEARISH",
        macro_catalysts_et=(),
        layer2=Layer2Config(
            rvol_min_periods=1,
            enable_put_setup_a=True,
            enable_put_setup_b=False,
            enable_call_setup_a=False,
            enable_call_setup_b=False,
            put_require_breadth_below_vwap=True,
        ),
    )
    res_br = InstitutionalShortDteRunner(cfg_br, chain_port=_W11Port()).run(
        bars_b,
        vix_5m=vix_b,
        breadth_5m=rsp_pm_only_d2,
        start_date=d1.isoformat(),
        end_date=d2.isoformat(),
    )
    monkeypatch.setattr(runner_mod.SetupStateMachine, "evaluate_bar", orig_eval)
    assert len(seen_breadth) > 0
    assert all(bc is None and bv is None for bc, bv in seen_breadth)
    assert len(res_br.portfolio.trades) == 0

    # M4: compute_chain_iv_term_ratio edge cases all return None.
    ts_m4 = _ts("2026-06-16 10:00:00")
    exp_f = date(2026, 6, 17)
    exp_b = date(2026, 6, 25)
    valid_back = _make_contract(
        as_of_et=ts_m4, underlying="SPY", spot=600.0, expiration=exp_b,
        right="C", strike=600.0, bid=4.0, ask=4.2, iv=0.22,
    )
    valid_front = _make_contract(
        as_of_et=ts_m4, underlying="SPY", spot=600.0, expiration=exp_f,
        right="C", strike=600.0, bid=2.0, ask=2.2, iv=0.20,
    )
    for bad_snap in (
        OptionChainSnapshot(
            as_of_et=ts_m4, underlying="SPY", spot_price=float("inf"),
            contracts=(valid_front, valid_back),
        ),
        OptionChainSnapshot(
            as_of_et=ts_m4, underlying="SPY", spot_price=-100.0,
            contracts=(valid_front, valid_back),
        ),
        OptionChainSnapshot(
            as_of_et=ts_m4, underlying="SPY", spot_price=600.0,
            contracts=(replace(valid_front, iv=float("inf")), valid_back),
        ),
        OptionChainSnapshot(
            as_of_et=ts_m4, underlying="SPY", spot_price=600.0,
            contracts=(replace(valid_front, strike=float("nan")), valid_back),
        ),
        OptionChainSnapshot(
            as_of_et=ts_m4, underlying="SPY", spot_price=600.0,
            contracts=(replace(valid_front, ask=0.0, bid=0.0, mid=0.0), valid_back),
        ),
    ):
        assert compute_chain_iv_term_ratio(bad_snap) is None

    # M4: positive_gex_min_iv_term_ratio passes through NEUTRAL_GEX and rejects CALL on
    # POSITIVE_GEX when exempt_bull_trend_calls_from_positive_gex=False and ratio < min.
    orig_gex = runner_mod.compute_gex_profile
    call_sig_bars, _rsp_c, vix_c = _make_put_a_bars_multi(days, trigger_days=(d2,))

    def _run_m4_gex(regime_name: Literal["NEUTRAL_GEX_PROXY", "POSITIVE_GEX"]) -> list[str]:
        def _fake_gex(
            chain: OptionChainSnapshot, *args: Any, **kwargs: Any
        ) -> GexRegimeState:
            del args, kwargs
            return GexRegimeState(
                as_of_et=chain.as_of_et,
                underlying=chain.underlying,
                spot_price=chain.spot_price,
                per_strike=(),
                total_gex=1.0 if regime_name == "POSITIVE_GEX" else 0.0,
                intraday_total_gex=1.0 if regime_name == "POSITIVE_GEX" else 0.0,
                put_wall=None,
                call_wall=None,
                gamma_flip=None,
                regime=regime_name,
                sizing_multiplier=1.0,
                used_vix_proxy=False,
            )

        def _force_call_sig(
            self: SetupStateMachine, ctx: ClosedBarContext
        ) -> tuple[SetupSignal, ...]:
            del self
            if (
                ctx.symbol == "SPY"
                and ctx.bar_timestamp_et.date() == d2
                and ctx.bar_timestamp_et.time() == time(9, 50, 0)
            ):
                return (
                    SetupSignal(
                        symbol="SPY",
                        timestamp_et=ctx.bar_timestamp_et,
                        direction="CALL",
                        setup_type="CALL_SETUP_A",
                        reference_level_name="PDL",
                        reference_level_price=599.0,
                        chart_invalidation_level=598.0,
                        signal_close=ctx.close_5m,
                        rvol_5m=2.0,
                        reason="FORCED_CALL",
                    ),
                )
            return ()

        monkeypatch.setattr(runner_mod, "compute_gex_profile", _fake_gex)
        monkeypatch.setattr(runner_mod.SetupStateMachine, "evaluate_bar", _force_call_sig)
        cfg_m4 = replace(
            InstitutionalOptionsConfig(),
            account_equity=50_000.0,
            primary_symbols=("SPY",),
            daily_trend_bias="BULLISH",
            macro_catalysts_et=(),
            layer1=Layer1Config(
                positive_gex_min_iv_term_ratio=1.05,
                exempt_bull_trend_calls_from_positive_gex=False,
            ),
            layer2=Layer2Config(rvol_min_periods=1),
        )
        res_m4 = InstitutionalShortDteRunner(
            cfg_m4, chain_port=_W11Port(front_iv=0.18, back_iv=0.22)
        ).run(call_sig_bars, vix_5m=vix_c, start_date=d1.isoformat(), end_date=d2.isoformat())
        monkeypatch.setattr(runner_mod, "compute_gex_profile", orig_gex)
        monkeypatch.setattr(runner_mod.SetupStateMachine, "evaluate_bar", orig_eval)
        return [r.reject_reason for r in res_m4.portfolio.rejected_trades]

    assert "POSITIVE_GEX_IV_TERM_BELOW_MIN" not in _run_m4_gex("NEUTRAL_GEX_PROXY")
    assert "POSITIVE_GEX_IV_TERM_BELOW_MIN" in _run_m4_gex("POSITIVE_GEX")

    # M5: enforce_min_t1_room_on_profile_nodes + front_run_intraday_walls_t1 interaction.
    prior_vp = VolumeProfile(
        buckets=(),
        volumes=(),
        poc=600.0,
        vah=605.0,
        val=595.0,
        hvns=(),
        lvns=(),
        total_volume=1_000.0,
        mean_volume=100.0,
        std_volume=10.0,
    )
    comp_vp_close_hvn = VolumeProfile(
        buckets=(),
        volumes=(),
        poc=600.0,
        vah=605.0,
        val=595.0,
        hvns=(599.0, 594.0),
        lvns=(),
        total_volume=1_000.0,
        mean_volume=100.0,
        std_volume=10.0,
    )
    pos_gex_wide_wall = GexRegimeState(
        as_of_et=ts_m4,
        underlying="SPY",
        spot_price=600.0,
        per_strike=(),
        total_gex=1e6,
        intraday_total_gex=1e6,
        put_wall=590.0,
        call_wall=610.0,
        gamma_flip=599.0,
        regime="POSITIVE_GEX",
        sizing_multiplier=1.0,
        used_vix_proxy=False,
        intraday_put_wall=592.0,
        intraday_call_wall=608.0,
    )
    cfg_m5 = Layer3Config(
        vp_front_run_dollars=0.25,
        min_wall_t1_room_em_mult=0.25,
        enforce_min_t1_room_on_profile_nodes=True,
        front_run_intraday_walls_t1=True,
    )
    # em_1sigma=10.0 -> min_wall_room=2.5. HVN 599.0 -> cand=599.25 (room=0.75 < 2.5 filtered).
    # HVN 594.0 -> cand=594.25 (room=5.75 >= 2.5 kept). Base 0.5*em=595.0 -> max=595.0.
    ladder_ok = build_target_ladder(
        "PUT",
        600.0,
        10.0,
        prior_vp,
        comp_vp_close_hvn,
        pos_gex_wide_wall,
        None,
        config=cfg_m5,
    )
    assert ladder_ok is not None
    assert ladder_ok.t1 == pytest.approx(595.0, abs=1e-9)

    pos_gex_close_wall = replace(pos_gex_wide_wall, intraday_put_wall=599.0)
    assert (
        build_target_ladder(
            "PUT",
            600.0,
            10.0,
            prior_vp,
            comp_vp_close_hvn,
            pos_gex_close_wall,
            None,
            config=cfg_m5,
        )
        is None
    )

    # M5: include_orl15_in_call_setup_a=True pre-09:45 ET bar (orl_15=None) never emits ORL_15.
    sm_orl = SetupStateMachine(
        config=Layer2Config(
            rvol_min_periods=1,
            enable_put_setup_a=False,
            enable_put_setup_b=False,
            enable_call_setup_a=True,
            enable_call_setup_b=False,
            include_orl15_in_call_setup_a=True,
        )
    )
    for hh, mm, low_px, close_px in ((9, 35, 598.0, 599.5), (9, 40, 599.0, 601.0)):
        ts_bar = to_et_timestamp(datetime.combine(d2, time(hh, mm, 0)))
        liq_pre = SessionLiquidityLevels(
            as_of_et=ts_bar,
            session_date=d2.isoformat(),
            pdh=None,
            pdl=None,
            pdc=None,
            onh=None,
            onl=None,
            orh_15=None,
            orl_15=None,
            or_mid=None,
            ibh_60=None,
            ibl_60=None,
            unfilled_gap_zones=(),
        )
        ctx_pre = ClosedBarContext(
            symbol="SPY",
            bar_timestamp_et=ts_bar,
            is_closed_bar=True,
            open_5m=599.5,
            high_5m=601.5,
            low_5m=low_px,
            close_5m=close_px,
            volume_5m=200_000.0,
            prev_open_5m=600.0,
            prev_high_5m=600.5,
            prev_low_5m=599.0,
            prev_close_5m=599.5,
            rvol_5m=2.5,
            intraday_vwap=600.0,
            vwap_plus1=601.5,
            vwap_minus1=598.5,
            vwap_plus2=603.0,
            vwap_minus2=597.0,
            liquidity=liq_pre,
            paired_spot=501.0,
            paired_vwap=500.0,
            vix_close=18.0,
            vix_vwap=19.0,
            tick_close=600.0,
            tick_3bar_avg=550.0,
        )
        sigs_pre = sm_orl.evaluate_bar(ctx_pre)
        assert not any(s.reference_level_name == "ORL_15" for s in sigs_pre)










