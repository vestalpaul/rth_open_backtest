"""Acceptance & integration test suite for Phase 2B (Section 8.2, Tests 1-12)."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

from backtest_short_dte_options import main as cli_main
from rth_backtest.bar_store import ET_TZ, RthBarStore
from rth_backtest.options.chain_store import (
    OptionChainSnapshot,
    OptionContract,
)
from rth_backtest.options.pricing import OptionRight, bs_greeks, to_et_timestamp
from rth_backtest.strategies.institutional_short_dte import (
    CALL_EFFICIENCY_WARNING_MSG,
    ClosedBarContext,
    InstitutionalOptionsConfig,
    InstitutionalShortDteRunner,
    Layer1Config,
    Layer2Config,
    Layer3Config,
    OpenOptionPosition,
    RiskLimitsConfig,
    SessionLiquidityLevels,
    SessionRiskTracker,
    SetupSignal,
    SetupStateMachine,
    TargetLadder,
    TelemetryStore,
    TradeTelemetryRecord,
    VolumeProfile,
    build_ab_comparison_table,
    check_anti_chase_cancel,
    check_overextension_guard,
    compute_anchored_vwap,
    compute_asymmetric_position_size,
    compute_entry_limit_price,
    compute_expectancy,
    compute_expected_move_envelopes,
    compute_fib_confluence,
    compute_gex_profile,
    compute_intraday_vwap_bands,
    compute_session_liquidity,
    compute_straddle_expected_move,
    compute_vega_theta_efficiency,
    compute_vix_intraday_vwap,
    compute_volume_profile,
    evaluate_80_percent_rule,
    evaluate_calendar_gates,
    evaluate_call_efficiency_alert,
    evaluate_free_spread_runner_lock,
    evaluate_target_reachability,
    evaluate_three_layer_stops,
    evaluate_time_gate,
    resolve_execution_symbol,
    select_option_contract,
)
from rth_backtest.strategies.institutional_short_dte import (
    runner as runner_mod,
)
from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
    IncrementalVolumeProfile,
    evaluate_profit_scaling,
)
from rth_backtest.strategies.institutional_short_dte.regime import GexRegimeState
from rth_backtest.strategies.institutional_short_dte.runner import (
    _ActiveExecutionState,
    _build_causal_liquidity,
    _default_anchors_for,
    _mark_position_quotes,
    _preindex_session_liquidity,
)
from rth_backtest.visualize import generate_tearsheets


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
    rows: list[dict[str, float | pd.Timestamp]] = []
    bars_per_day = 390 // timeframe_minutes
    price = base_price
    for d in dates:
        start_dt = to_et_timestamp(datetime.combine(d, time(9, 30, 0)))
        for b in range(bars_per_day):
            ts = cast(pd.Timestamp, start_dt + pd.Timedelta(minutes=b * timeframe_minutes))
            o = price
            c = price + step_per_bar
            hi = max(o, c) + 0.15
            lo = min(o, c) - 0.15
            rows.append(
                {
                    "timestamp": ts,
                    "open": o,
                    "high": hi,
                    "low": lo,
                    "close": c,
                    "volume": volume,
                }
            )
            price = c
    df = pd.DataFrame(rows)
    df = df.set_index("timestamp")
    return df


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
    store.save_symbol("$VIX.X", vix_5m)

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

    cfg = InstitutionalOptionsConfig(
        execution_vehicle="INDEX_CASH_SETTLED",
        macro_catalysts_et=(),
        layer3=Layer3Config(default_dte_tier="0_DTE"),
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
    assert "WARNING: VIX bars missing for --vix-symbol '$VIX.X'" in captured
    assert "--vix-symbol '$VIX'" in captured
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
    store.save_symbol("$VIX.X", vix)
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


