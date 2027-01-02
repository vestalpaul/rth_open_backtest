"""Orthogonal parity, causality, and file-lock tests M1-M6 for rth_rust_core."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import pytest

from rth_backtest._rust_bridge import (
    bs_greeks as bridge_bs_greeks,
)
from rth_backtest._rust_bridge import (
    bs_price as bridge_bs_price,
)
from rth_backtest._rust_bridge import (
    calendar_years_to_expiry as bridge_calendar_years_to_expiry,
)
from rth_backtest._rust_bridge import (
    get_rust_core,
    is_rust_available,
    is_rust_enabled,
)
from rth_backtest._rust_bridge import (
    norm_cdf as bridge_norm_cdf,
)
from rth_backtest._rust_bridge import (
    norm_ppf as bridge_norm_ppf,
)
from rth_backtest._rust_bridge import (
    trading_days_to_expiry as bridge_trading_days_to_expiry,
)
from rth_backtest._rust_bridge import (
    trading_session_dte as bridge_trading_session_dte,
)
from rth_backtest._rust_bridge import (
    years_to_expiry as bridge_years_to_expiry,
)
from rth_backtest.bar_store import ET_TZ
from rth_backtest.options.chain_store import (
    CausalSyntheticChainAdapter,
    HistoricalChainFileAdapter,
    OptionChainSnapshot,
    OptionContract,
    _timestamp_to_utc_ns,
)
from rth_backtest.options.pricing import (
    OptionRight,
    add_trading_days,
    bs_greeks,
    bs_price,
    calendar_years_to_expiry,
    norm_cdf,
    norm_ppf,
    round_strike,
    strike_increment,
    to_et_timestamp,
    trading_days_to_expiry,
    trading_session_dte,
    years_to_expiry,
)
from rth_backtest.strategies.institutional_short_dte import (
    InstitutionalOptionsConfig,
    InstitutionalShortDteRunner,
    Layer1Config,
    Layer2Config,
    Layer3Config,
    OpenOptionPosition,
    QuarterSlice,
    RiskLimitsConfig,
    ShortDteCandidateSpec,
    compute_chain_iv_term_ratio,
    compute_gex_profile,
    evaluate_candidates_by_quarter,
)
from rth_backtest.strategies.institutional_short_dte import (
    runner as runner_mod,
)
from rth_backtest.strategies.institutional_short_dte.config import MacroCatalyst
from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
    IncrementalVolumeProfile,
    compute_volume_profile,
    compute_volume_profile_from_arrays,
    evaluate_free_spread_runner_lock,
    merge_incremental_volume_profiles,
    select_option_contract_with_reason,
)
from rth_backtest.strategies.institutional_short_dte.regime import (
    CalendarGateState,
    build_rust_calendar_gate_index,
    evaluate_calendar_gates,
)
from rth_backtest.strategies.institutional_short_dte.runner import (
    _extract_chain_em_inputs,
    _mark_position_quotes,
    _preindex_session_liquidity,
)
from rth_backtest.strategies.institutional_short_dte.signals import (
    compute_anchored_vwap,
    compute_causal_vpa_5m_features,
    compute_intraday_vwap_bands,
    compute_rolling_multi_anchor_avwaps,
    compute_rvol_5m,
    compute_vix_intraday_vwap,
)


def _ts(raw: str) -> pd.Timestamp:
    return to_et_timestamp(raw)


def _nth_sunday(year: int, month: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (6 - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _make_contract_row(
    *,
    as_of_et: pd.Timestamp,
    spot: float,
    expiration: date,
    right: OptionRight,
    strike: float,
    bid: float,
    ask: float,
    mid: float | None = None,
    iv: float = 0.22,
    delta: float = 0.4,
    gamma: float = 0.03,
    theta: float = -0.05,
    vega: float = 0.10,
    oi: int = 500,
    volume: int = 100,
    dte_calendar: int | None = None,
    dte_trading: float | None = None,
) -> dict[str, object]:
    m = 0.5 * (bid + ask) if mid is None else float(mid)
    row: dict[str, object] = {
        "as_of_et": as_of_et,
        "spot_price": float(spot),
        "expiration": expiration.isoformat(),
        "right": right,
        "strike": float(strike),
        "bid": float(bid),
        "ask": float(ask),
        "mid": m,
        "iv": float(iv),
        "delta": float(delta),
        "gamma": float(gamma),
        "theta": float(theta),
        "vega": float(vega),
        "open_interest": int(oi),
        "volume": int(volume),
    }
    if dte_calendar is not None:
        row["dte_calendar"] = int(dte_calendar)
    if dte_trading is not None:
        row["dte_trading"] = float(dte_trading)
    return row


def _write_chain_parquet(chain_dir: Path, symbol: str, rows: list[dict[str, object]]) -> Path:
    chain_dir.mkdir(parents=True, exist_ok=True)
    path = chain_dir / f"{symbol.upper()}.parquet"
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return path


def _make_contract_obj(
    *,
    as_of_et: pd.Timestamp,
    underlying: str,
    spot: float,
    expiration: date,
    right: OptionRight,
    strike: float,
    bid: float,
    ask: float,
    mid: float | None = None,
    iv: float = 0.22,
    gamma: float = 0.03,
    oi: int = 500,
    dte_calendar: int | None = None,
    dte_trading: float | None = None,
) -> OptionContract:
    m = 0.5 * (bid + ask) if mid is None else float(mid)
    cal = (expiration - as_of_et.date()).days if dte_calendar is None else int(dte_calendar)
    trad = float(max(0, trading_session_dte(as_of_et.date(), expiration)))
    if dte_trading is not None:
        trad = float(dte_trading)
    return OptionContract(
        as_of_et=as_of_et,
        underlying=underlying,
        spot_price=float(spot),
        option_symbol=f"{underlying}_{expiration:%y%m%d}{right}{strike:.4f}",
        expiration=expiration,
        dte_calendar=cal,
        dte_trading=trad,
        right=right,
        strike=float(strike),
        bid=float(bid),
        ask=float(ask),
        mid=m,
        iv=float(iv),
        delta=0.4 if right == "C" else -0.4,
        gamma=float(gamma),
        theta=-0.05,
        vega=0.10,
        open_interest=int(oi),
        volume=100,
    )


def _make_rth_bars(
    dates: list[date],
    *,
    base_price: float = 600.0,
    step_per_bar: float = 0.0,
    volume: float = 100_000.0,
    timeframe_minutes: int = 5,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    idx: list[pd.Timestamp] = []
    bars_per_day = 390 // timeframe_minutes
    for d in dates:
        start_dt = datetime.combine(d, time(9, 30, 0))
        for i in range(bars_per_day):
            ts = to_et_timestamp(start_dt + timedelta(minutes=i * timeframe_minutes))
            px = base_price + step_per_bar * float(i)
            idx.append(ts)
            rows.append(
                {
                    "open": px,
                    "high": px + 0.25,
                    "low": px - 0.25,
                    "close": px,
                    "volume": float(volume),
                }
            )
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx, name="timestamp"))


def _expand_5m_to_1m(df_5m: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    idx: list[pd.Timestamp] = []
    for ts, row in df_5m.iterrows():
        base_ts = cast(pd.Timestamp, ts)
        o = float(cast(Any, row["open"]))
        h = float(cast(Any, row["high"]))
        lo = float(cast(Any, row["low"]))
        c = float(cast(Any, row["close"]))
        v = float(cast(Any, row["volume"])) / 5.0
        for m in range(5):
            idx.append(cast(pd.Timestamp, base_ts + pd.Timedelta(minutes=m)))
            rows.append({"open": o, "high": h, "low": lo, "close": c, "volume": v})
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx, name="timestamp"))


def _weekday_dates(start: date, count: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _make_put_a_bars_multi(
    days: list[date],
    *,
    spy_base: float = 600.0,
    qqq_base: float = 500.0,
    rsp_base: float = 200.0,
    vix_base: float = 19.0,
    trigger_days: tuple[date, ...],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    spy = _make_rth_bars(days, base_price=spy_base, volume=100_000.0)
    qqq = _make_rth_bars(days, base_price=qqq_base, volume=100_000.0)
    rsp = _make_rth_bars(days, base_price=rsp_base, volume=100_000.0)
    vix = _make_rth_bars(days, base_price=vix_base, volume=0.0)

    spy_dates = pd.DatetimeIndex(spy.index).date
    for d_i in days:
        m_d = spy_dates == d_i
        for df_s, base_p in ((spy, spy_base), (qqq, qqq_base), (rsp, rsp_base)):
            df_s.loc[m_d, ["open", "high", "low", "close"]] = [
                base_p,
                base_p + 0.30,
                base_p - 0.30,
                base_p,
            ]

    for d_i in trigger_days:
        ts_0 = to_et_timestamp(datetime.combine(d_i, time(9, 30, 0)))
        spy.loc[ts_0, ["open", "high", "low", "close"]] = [
            spy_base,
            spy_base + 1.0,
            spy_base - 1.0,
            spy_base,
        ]
        spy.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 35, 0))),
            ["open", "high", "low", "close"],
        ] = [spy_base + 0.5, spy_base + 1.5, spy_base - 0.5, spy_base + 0.5]
        spy.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 40, 0))),
            ["open", "high", "low", "close"],
        ] = [spy_base, spy_base + 0.35, spy_base - 0.25, spy_base + 0.05]
        spy.loc[
            to_et_timestamp(datetime.combine(d_i, time(9, 45, 0))),
            ["open", "high", "low", "close", "volume"],
        ] = [spy_base, spy_base + 0.25, spy_base - 0.30, spy_base - 0.15, 220_000.0]
        # Give bearish follow-through on 09:50..10:15 so entries fill & reach target/profit
        for k, (hh, mm) in enumerate(
            ((9, 50), (9, 55), (10, 0), (10, 5), (10, 10), (10, 15))
        ):
            ts_k = to_et_timestamp(datetime.combine(d_i, time(hh, mm, 0)))
            drop = 0.25 + 0.45 * float(k)
            spy.loc[ts_k, ["open", "high", "low", "close"]] = [
                spy_base - drop + 0.15,
                spy_base - drop + 0.20,
                spy_base - drop - 0.25,
                spy_base - drop,
            ]
        for df_p, base_p in ((qqq, qqq_base), (rsp, rsp_base)):
            df_p.loc[ts_0, ["open", "high", "low", "close"]] = [
                base_p + 5.0,
                base_p + 5.2,
                base_p + 4.8,
                base_p + 5.0,
            ]
        vix.loc[ts_0, ["open", "high", "low", "close"]] = [
            vix_base - 2.0,
            vix_base - 1.8,
            vix_base - 2.2,
            vix_base - 2.0,
        ]
        # Lower prior-day low far enough to give clean T1 room
        idx_d = days.index(d_i)
        if idx_d > 0:
            prev_d = days[idx_d - 1]
            ts_pdl = to_et_timestamp(datetime.combine(prev_d, time(14, 0, 0)))
            spy.loc[ts_pdl, ["open", "high", "low", "close"]] = [
                spy_base - 2.0,
                spy_base - 1.5,
                spy_base - 6.0,
                spy_base - 3.0,
            ]

    tick_1m = _make_rth_bars(days, base_price=-250.0, volume=0.0, timeframe_minutes=1)
    return {"SPY": spy, "QQQ": qqq, "RSP": rsp}, vix, tick_1m


def _build_synthetic_chain_rows_for_days(
    days: list[date],
    spy_5m: pd.DataFrame,
    *,
    iv: float = 0.22,
    shock_from_idx: int | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    spy_dates = pd.DatetimeIndex(spy_5m.index).date
    for d_idx, d_i in enumerate(days):
        mask = spy_dates == d_i
        day_bars = spy_5m.loc[mask]
        exps = [d_i + timedelta(days=1)]
        if exps[0].weekday() >= 5:
            exps[0] = exps[0] + timedelta(days=(7 - exps[0].weekday()))
        exp_back = exps[0] + timedelta(days=7)
        if exp_back.weekday() >= 5:
            exp_back = exp_back + timedelta(days=(7 - exp_back.weekday()))
        sample_times = [
            time(9, 45, 0),
            time(9, 50, 0),
            time(9, 55, 0),
            time(10, 0, 0),
            time(10, 15, 0),
            time(11, 0, 0),
            time(15, 45, 0),
        ]
        shocked = shock_from_idx is not None and d_idx >= shock_from_idx
        use_iv = 1.45 if shocked else iv
        for t_s in sample_times:
            ts = to_et_timestamp(datetime.combine(d_i, t_s))
            if ts not in day_bars.index:
                continue
            spot = float(cast(Any, day_bars.loc[ts, "close"]))
            if shocked:
                spot = spot * 2.5
            atm = round(spot)
            strikes = [float(atm + k) for k in range(-6, 7)]
            for exp in (exps[0], exp_back):
                t_y = max(years_to_expiry(ts, exp), 1e-4)
                for strike in strikes:
                    for right_val in ("C", "P"):
                        right: OptionRight = right_val
                        px = bs_price(spot, strike, t_y, 0.045, use_iv, right)
                        g = bs_greeks(spot, strike, t_y, 0.045, use_iv, right)
                        hs = max(0.01, 0.005 * px)
                        bid = max(0.01, px - hs)
                        ask = bid + 2.0 * hs
                        rows.append(
                            _make_contract_row(
                                as_of_et=ts,
                                spot=spot,
                                expiration=exp,
                                right=right,
                                strike=strike,
                                bid=bid,
                                ask=ask,
                                mid=0.5 * (bid + ask),
                                iv=use_iv,
                                delta=g.delta,
                                gamma=g.gamma,
                                theta=g.theta,
                                vega=g.vega,
                                oi=2000,
                                volume=500,
                            )
                        )
    return rows


# ---------------------------------------------------------------------------
# M1: Stateless BS Math, Greeks, Acklam PPF & US DST/DTE Parity
# ---------------------------------------------------------------------------


def test_m1_stateless_bs_greeks_ppf_and_dst_dte_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert is_rust_available() is True
    assert is_rust_enabled() is True
    core = get_rust_core()
    assert core is not None

    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    assert is_rust_enabled() is False
    assert get_rust_core() is None
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert is_rust_enabled() is True

    # 1,200 deterministic grid points: 5*5*4*2*2*3*2 = 2,400 calls.
    spots = (25.0, 100.0, 250.0, 500.0, 620.0)
    strikes = (25.0, 95.0, 100.0, 260.0, 600.0)
    times = (1e-4, 1.0 / 252.0, 7.0 / 252.0, 45.0 / 365.0)
    rates = (0.0, 0.045)
    divs = (0.0, 0.015)
    vols = (0.08, 0.25, 0.80)
    rights: tuple[OptionRight, ...] = ("C", "P")

    max_price_diff = 0.0
    max_greek_diff = 0.0
    count = 0
    for spot in spots:
        for strike in strikes:
            for t_val in times:
                for rate in rates:
                    for div in divs:
                        for vol in vols:
                            for right in rights:
                                py_p = bs_price(
                                    spot, strike, t_val, rate, vol, right, dividend_yield=div
                                )
                                rs_p = core.bs_price(
                                    spot, strike, t_val, rate, vol, right, div
                                )
                                max_price_diff = max(max_price_diff, abs(py_p - rs_p))
                                py_g = bs_greeks(
                                    spot, strike, t_val, rate, vol, right, dividend_yield=div
                                )
                                rs_g = core.bs_greeks(
                                    spot, strike, t_val, rate, vol, right, div
                                )
                                for a, b in zip(
                                    (py_g.delta, py_g.gamma, py_g.theta, py_g.vega),
                                    rs_g,
                                    strict=True,
                                ):
                                    max_greek_diff = max(max_greek_diff, abs(a - b))
                                count += 1
    assert count >= 1000
    assert max_price_diff <= 1e-11
    assert max_greek_diff <= 1e-11

    # norm_cdf and norm_ppf parity (tails + central).
    for x in (-8.0, -5.0, -2.5, -1.0, 0.0, 0.5, 1.96, 4.2, 8.0):
        assert abs(core.norm_cdf(x) - norm_cdf(x)) <= 1e-11
    probs = (
        1e-9,
        1e-6,
        0.001,
        0.01,
        0.02424,
        0.02425,
        0.1,
        0.25,
        0.5,
        0.75,
        0.9,
        0.97575,
        0.97576,
        0.99,
        0.999,
        1.0 - 1e-6,
        1.0 - 1e-9,
    )
    for p in probs:
        py_x = norm_ppf(p)
        rs_x = core.norm_ppf(p)
        # Central & moderate tails match <= 1e-11 abs; extreme tails (<= 1e-6) match <= 1e-11 rel.
        assert math.isclose(rs_x, py_x, rel_tol=1e-11, abs_tol=1e-11)

    # Boundary guards: T <= 0, T = 1e-13, sigma = 0, sigma = 1e-13, exact discounted ATM forward.
    for right in rights:
        for t_edge in (0.0, -0.05, 1e-13):
            for vol_edge in (0.0, 1e-13, 0.25):
                py_p = bs_price(105.0, 100.0, t_edge, 0.04, vol_edge, right, dividend_yield=0.01)
                rs_p = core.bs_price(105.0, 100.0, t_edge, 0.04, vol_edge, right, 0.01)
                assert abs(py_p - rs_p) <= 1e-11
                py_g = bs_greeks(105.0, 100.0, t_edge, 0.04, vol_edge, right, dividend_yield=0.01)
                rs_g = core.bs_greeks(105.0, 100.0, t_edge, 0.04, vol_edge, right, 0.01)
                for a, b in zip(
                    (py_g.delta, py_g.gamma, py_g.theta, py_g.vega), rs_g, strict=True
                ):
                    assert abs(a - b) <= 1e-11

    t_fwd = 0.25
    r_fwd = 0.05
    q_fwd = 0.02
    spot_fwd = 100.0
    strike_atm_fwd = spot_fwd * math.exp((r_fwd - q_fwd) * t_fwd)
    df_q = math.exp(-q_fwd * t_fwd)
    gc = core.bs_greeks(spot_fwd, strike_atm_fwd, t_fwd, r_fwd, 0.0, "C", q_fwd)
    gp = core.bs_greeks(spot_fwd, strike_atm_fwd, t_fwd, r_fwd, 0.0, "P", q_fwd)
    assert abs(gc[0] - 0.5 * df_q) <= 1e-11
    assert abs(gp[0] - (-0.5 * df_q)) <= 1e-11
    assert gc[1:] == (0.0, 0.0, 0.0)
    assert gp[1:] == (0.0, 0.0, 0.0)

    # Invalid inputs raise ValueError.
    for bad_call in (
        lambda: core.bs_price(math.nan, 100.0, 0.1, 0.04, 0.2, "C", 0.0),
        lambda: core.bs_price(math.inf, 100.0, 0.1, 0.04, 0.2, "C", 0.0),
        lambda: core.bs_price(-1.0, 100.0, 0.1, 0.04, 0.2, "C", 0.0),
        lambda: core.bs_price(100.0, 0.0, 0.1, 0.04, 0.2, "C", 0.0),
        lambda: core.bs_price(100.0, 100.0, 0.1, 0.04, -0.01, "C", 0.0),
        lambda: core.bs_price(100.0, 100.0, 0.1, 0.04, 0.2, "X", 0.0),
        lambda: core.bs_greeks(100.0, 100.0, math.nan, 0.04, 0.2, "P", 0.0),
        lambda: core.bs_greeks(100.0, 100.0, 0.1, -math.inf, 0.2, "P", 0.0),
        lambda: core.bs_greeks(100.0, 100.0, 0.1, 0.04, 0.2, "Z", 0.0),
        lambda: core.norm_ppf(0.0),
        lambda: core.norm_ppf(1.0),
        lambda: core.norm_ppf(-0.1),
        lambda: core.norm_ppf(1.1),
        lambda: core.norm_ppf(math.nan),
        lambda: core.years_to_expiry(
            _timestamp_to_utc_ns(_ts("2025-06-02 10:00:00")), date(2025, 6, 3).toordinal(), 0.0
        ),
        lambda: core.years_to_expiry(
            _timestamp_to_utc_ns(_ts("2025-06-02 10:00:00")), date(2025, 6, 3).toordinal(), -252.0
        ),
    ):
        with pytest.raises(ValueError):
            bad_call()

    # US DST spring-forward (2nd Sun Mar) & fall-back (1st Sun Nov) across 2020..2035.
    for year in range(2020, 2036):
        spring = _nth_sunday(year, 3, 2)
        fall = _nth_sunday(year, 11, 1)
        for dst_day in (spring, fall):
            exp_next = dst_day + timedelta(days=5)
            exp_prev = dst_day - timedelta(days=3)
            for hh, mm, ss in ((0, 30, 0), (1, 59, 30), (3, 0, 15), (9, 30, 0), (12, 15, 42)):
                ts_utc = pd.Timestamp(
                    datetime.combine(dst_day, time(hh, mm, ss)), tz="UTC"
                )
                ts_et = cast(pd.Timestamp, ts_utc.tz_convert(ET_TZ))
                ns = _timestamp_to_utc_ns(ts_et)
                for exp in (exp_prev, dst_day, exp_next):
                    assert core.trading_session_dte(
                        ts_et.date().toordinal(), exp.toordinal()
                    ) == trading_session_dte(ts_et.date(), exp)
                    assert abs(
                        core.trading_days_to_expiry(ns, exp.toordinal())
                        - trading_days_to_expiry(ts_et, exp)
                    ) <= 1e-11
                    assert abs(
                        core.calendar_years_to_expiry(ns, exp.toordinal())
                        - calendar_years_to_expiry(ts_et, exp)
                    ) <= 1e-11

    # Weekday pre-open, intraday (with non-zero seconds), post-close, weekend.
    for raw_ts, exp_d in (
        ("2025-06-02 09:00:00", date(2025, 6, 2)),
        ("2025-06-02 09:30:00", date(2025, 6, 2)),
        ("2025-06-02 09:31:17", date(2025, 6, 2)),
        ("2025-06-02 15:59:30", date(2025, 6, 2)),
        ("2025-06-02 16:00:00", date(2025, 6, 2)),
        ("2025-06-02 18:15:00", date(2025, 6, 16)),
        ("2025-06-07 11:00:00", date(2025, 6, 9)),
        ("2025-06-08 11:00:00", date(2025, 6, 9)),
        ("2025-06-10 10:00:00", date(2025, 6, 9)),
    ):
        ts = _ts(raw_ts)
        ns = _timestamp_to_utc_ns(ts)
        assert abs(
            core.trading_days_to_expiry(ns, exp_d.toordinal()) - trading_days_to_expiry(ts, exp_d)
        ) <= 1e-11
        assert abs(
            core.calendar_years_to_expiry(ns, exp_d.toordinal())
            - calendar_years_to_expiry(ts, exp_d)
        ) <= 1e-11


# ---------------------------------------------------------------------------
# M2: Zero-Lookahead CSR Snapshot & Unsorted/Duplicate Tie-Break Parity
# ---------------------------------------------------------------------------


def test_m2_zero_lookahead_csr_and_unsorted_duplicate_tiebreaks(tmp_path: Path) -> None:
    core = get_rust_core()
    assert core is not None

    d1 = date(2025, 6, 2)
    d2 = date(2025, 6, 3)
    exp1 = date(2025, 6, 4)
    exp2 = date(2025, 6, 6)
    ts1 = _ts("2025-06-02 10:00:00")
    ts2 = _ts("2025-06-02 10:05:00")
    ts3 = _ts("2025-06-03 09:40:00")

    # Unsorted snapshot (exp2 before exp1, strikes out of order) + Stage-1/Stage-2/halfway dupes.
    rows = [
        _make_contract_row(
            as_of_et=ts1,
            spot=100.0,
            expiration=exp2,
            right="C",
            strike=105.0,
            bid=1.10,
            ask=1.20,
            dte_calendar=4,
            dte_trading=4.0,
        ),
        _make_contract_row(
            as_of_et=ts1,
            spot=100.0,
            expiration=exp1,
            right="C",
            strike=100.00001,
            bid=2.10,
            ask=2.30,
            dte_calendar=2,
            dte_trading=2.0,
        ),
        _make_contract_row(
            as_of_et=ts1,
            spot=100.0,
            expiration=exp1,
            right="C",
            strike=100.00004,
            bid=3.10,
            ask=3.30,
            dte_calendar=2,
            dte_trading=2.0,
        ),
        _make_contract_row(
            as_of_et=ts1,
            spot=100.0,
            expiration=exp1,
            right="P",
            strike=100.00004,
            bid=1.50,
            ask=1.70,
            dte_calendar=2,
            dte_trading=2.0,
        ),
        _make_contract_row(
            as_of_et=ts1,
            spot=100.0,
            expiration=exp1,
            right="P",
            strike=100.000045,
            bid=4.50,
            ask=4.70,
            dte_calendar=2,
            dte_trading=2.0,
        ),
        # IEEE-754 halfway decimal rounding boundary.
        _make_contract_row(
            as_of_et=ts1,
            spot=100.0,
            expiration=exp1,
            right="C",
            strike=100.00005,
            bid=5.10,
            ask=5.30,
            dte_calendar=2,
            dte_trading=2.0,
        ),
        _make_contract_row(
            as_of_et=ts2,
            spot=101.0,
            expiration=exp1,
            right="C",
            strike=100.00001,
            bid=9.00,
            ask=9.20,
            dte_calendar=2,
            dte_trading=2.0,
        ),
        _make_contract_row(
            as_of_et=ts3,
            spot=102.0,
            expiration=exp2,
            right="C",
            strike=100.0,
            bid=6.00,
            ask=6.20,
            dte_calendar=3,
            dte_trading=3.0,
        ),
    ]
    chain_dir = tmp_path / "chains"
    _write_chain_parquet(chain_dir, "SPY", rows)

    adapter_mmap = HistoricalChainFileAdapter(
        chain_dir, enable_mmap_cache=True, same_session_only=True, max_staleness_minutes=5.0
    )
    adapter_mem = HistoricalChainFileAdapter(
        chain_dir, enable_mmap_cache=False, same_session_only=True, max_staleness_minutes=5.0
    )

    # Verify Stage-1 round(strike, 4) first-row-wins, Stage-2 fallback, and halfway rounding.
    m2_queries: tuple[tuple[OptionRight, float], ...] = (
        ("C", 100.00002),
        ("P", 100.00006),
        ("C", 100.00005),
    )
    for adapter in (adapter_mmap, adapter_mem):
        snap_py = adapter.get_chain("SPY", ts1, 100.0, min_dte=0, max_dte=14)
        for right, query_k in m2_queries:
            c_py = snap_py.find_contract(right, query_k, exp1)
            assert c_py is not None
            rs_mark = adapter.mark_position_fast(
                "SPY",
                ts1,
                right=right,
                expiration=exp1,
                long_strike=query_k,
                short_strike=None,
                is_credit_spread=False,
                spot_price=100.0,
                entry_iv=0.22,
            )
            assert rs_mark is not None
            assert abs(rs_mark[0] - c_py.mid) <= 1e-11
            assert abs(rs_mark[1] - c_py.bid) <= 1e-11

        # Exact stage-1 assertion: row 1 (mid=2.20) beats closer row 2 (mid=3.20).
        s1_mark = adapter.mark_position_fast(
            "SPY",
            ts1,
            right="C",
            expiration=exp1,
            long_strike=100.00002,
            short_strike=None,
            is_credit_spread=False,
            spot_price=100.0,
            entry_iv=0.22,
        )
        assert s1_mark is not None and abs(s1_mark[0] - 2.20) <= 1e-11

        # Exact stage-2 assertion: neither 100.00004 nor 100.000045 rounds to 100.0001;
        # first row (mid=1.60) wins over second row (mid=4.60).
        s2_mark = adapter.mark_position_fast(
            "SPY",
            ts1,
            right="P",
            expiration=exp1,
            long_strike=100.00006,
            short_strike=None,
            is_credit_spread=False,
            spot_price=100.0,
            entry_iv=0.22,
        )
        assert s2_mark is not None and abs(s2_mark[0] - 1.60) <= 1e-11

    # Strict <= query_ns causality: 1ns before ts2 must NOT see ts2 (mid=9.10).
    ts2_minus_1ns = cast(pd.Timestamp, ts2 - pd.Timedelta(nanoseconds=1))
    mark_before = adapter_mmap.mark_position_fast(
        "SPY",
        ts2_minus_1ns,
        right="C",
        expiration=exp1,
        long_strike=100.00001,
        short_strike=None,
        is_credit_spread=False,
        spot_price=100.0,
        entry_iv=0.22,
    )
    assert mark_before is not None and abs(mark_before[0] - 2.20) <= 1e-11

    # Staleness exact boundary: age == 5.0 min allowed, age > 5.0 min rejected.
    at_limit = adapter_mmap.mark_position_fast(
        "SPY",
        cast(pd.Timestamp, ts2 + pd.Timedelta(minutes=5)),
        right="C",
        expiration=exp1,
        long_strike=100.00001,
        short_strike=None,
        is_credit_spread=False,
        spot_price=101.0,
        entry_iv=0.22,
    )
    assert at_limit is not None and at_limit[3] is True
    past_limit = adapter_mmap.mark_position_fast(
        "SPY",
        cast(pd.Timestamp, ts2 + pd.Timedelta(minutes=5, nanoseconds=1)),
        right="C",
        expiration=exp1,
        long_strike=100.00001,
        short_strike=None,
        is_credit_spread=False,
        spot_price=101.0,
        entry_iv=0.22,
    )
    assert past_limit is not None and past_limit[3] is False

    # same_session_only=True rejects prior-day snapshot across overnight boundary.
    d2_early = _ts("2025-06-03 09:35:00")
    same_sess = adapter_mmap.mark_position_fast(
        "SPY",
        d2_early,
        right="C",
        expiration=exp1,
        long_strike=100.00001,
        short_strike=None,
        is_credit_spread=False,
        spot_price=101.0,
        entry_iv=0.22,
    )
    assert same_sess is not None and same_sess[3] is False

    adapter_cross = HistoricalChainFileAdapter(
        chain_dir, enable_mmap_cache=True, same_session_only=False, max_staleness_minutes=None
    )
    cross_sess = adapter_cross.mark_position_fast(
        "SPY",
        d2_early,
        right="C",
        expiration=exp1,
        long_strike=100.00001,
        short_strike=None,
        is_credit_spread=False,
        spot_price=101.0,
        entry_iv=0.22,
    )
    assert cross_sess is not None and cross_sess[3] is True
    assert abs(cross_sess[0] - 9.10) <= 1e-11
    assert d1 < d2

    # Direct from_buffers with bytes & memoryview + corrupt-length ValueError checks.
    ts_arr = np.array([_timestamp_to_utc_ns(ts1)], dtype=np.int64)
    indptr_arr = np.array([0, 1], dtype=np.int64)
    spot_arr = np.array([100.0], dtype=np.float64)
    exp_arr = np.array([exp1.toordinal()], dtype=np.int32)
    is_call_arr = np.array([1], dtype=np.uint8)
    strike_arr = np.array([100.0], dtype=np.float64)
    bid_arr = np.array([2.0], dtype=np.float64)
    ask_arr = np.array([2.2], dtype=np.float64)
    mid_arr = np.array([2.1], dtype=np.float64)
    iv_arr = np.array([0.22], dtype=np.float64)
    gamma_arr = np.array([0.04], dtype=np.float64)
    oi_arr = np.array([1000], dtype=np.int32)

    s_bytes = core.RustCsrChainStore.from_buffers(
        ts_arr.tobytes(),
        indptr_arr.tobytes(),
        spot_arr.tobytes(),
        exp_arr.tobytes(),
        is_call_arr.tobytes(),
        strike_arr.tobytes(),
        bid_arr.tobytes(),
        ask_arr.tobytes(),
        mid_arr.tobytes(),
        iv_arr.tobytes(),
        gamma_arr.tobytes(),
        oi_arr.tobytes(),
    )
    s_mv = core.RustCsrChainStore.from_buffers(
        memoryview(ts_arr),
        memoryview(indptr_arr),
        memoryview(spot_arr),
        memoryview(exp_arr),
        memoryview(is_call_arr),
        memoryview(strike_arr),
        memoryview(bid_arr),
        memoryview(ask_arr),
        memoryview(mid_arr),
        memoryview(iv_arr),
        memoryview(gamma_arr),
        memoryview(oi_arr),
    )
    assert s_bytes.snapshot_count() == 1
    assert s_mv.snapshot_count() == 1
    with pytest.raises(ValueError):
        core.RustCsrChainStore.from_buffers(
            ts_arr.tobytes(),
            np.array([0, 2], dtype=np.int64).tobytes(),  # corrupt indptr
            spot_arr.tobytes(),
            exp_arr.tobytes(),
            is_call_arr.tobytes(),
            strike_arr.tobytes(),
            bid_arr.tobytes(),
            ask_arr.tobytes(),
            mid_arr.tobytes(),
            iv_arr.tobytes(),
            gamma_arr.tobytes(),
            oi_arr.tobytes(),
        )


# ---------------------------------------------------------------------------
# M3: mark_position_fast & Intrabar HARD_PREMIUM_STOP Parity
# ---------------------------------------------------------------------------


def test_m3_mark_position_fast_and_intrabar_hard_stop_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ts = _ts("2025-06-02 10:00:00")
    exp = date(2025, 6, 4)
    rows = [
        # Valid Call long & short (inverted spread test: short ask > width edge).
        _make_contract_row(
            as_of_et=ts, spot=100.0, expiration=exp, right="C", strike=100.0, bid=3.0, ask=3.2
        ),
        _make_contract_row(
            as_of_et=ts, spot=100.0, expiration=exp, right="C", strike=102.0, bid=8.0, ask=9.0
        ),
        # Invalid quotes for BS fallback (ask == 0, ask < bid, mid <= 0).
        _make_contract_row(
            as_of_et=ts, spot=100.0, expiration=exp, right="P", strike=98.0, bid=0.0, ask=0.0
        ),
        _make_contract_row(
            as_of_et=ts, spot=100.0, expiration=exp, right="P", strike=96.0, bid=1.5, ask=1.2
        ),
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp,
            right="P",
            strike=94.0,
            bid=0.5,
            ask=0.7,
            mid=0.0,
        ),
    ]
    chain_dir = tmp_path / "m3_chains"
    _write_chain_parquet(chain_dir, "SPY", rows)
    adapter = HistoricalChainFileAdapter(chain_dir, enable_mmap_cache=True)
    snap = adapter.get_chain("SPY", ts, 100.0, min_dte=0, max_dte=14)

    # Compare mark_position_fast vs _mark_position_quotes across structures and fallbacks.
    cases: list[
        tuple[
            OptionRight,
            float,
            float | None,
            Literal["long_option", "debit_spread", "credit_spread"],
            bool,
            bool,
        ]
    ] = [
        ("C", 100.0, None, "long_option", False, False),
        ("C", 100.0, 102.0, "debit_spread", False, False),
        ("C", 100.0, 102.0, "long_option", False, False),  # RUNNER_LOCK
        ("C", 100.0, 102.0, "credit_spread", True, False),
        ("C", 100.0, 102.0, "credit_spread", True, True),
        ("P", 98.0, None, "long_option", False, False),
        ("P", 96.0, 94.0, "debit_spread", False, True),
        ("P", 98.0, 110.0, "credit_spread", True, False),
        ("C", 150.0, None, "long_option", False, True),
    ]
    for idx_c, (right, l_k, s_k, entry_struct, is_credit, use_cal) in enumerate(cases):
        rs = adapter.mark_position_fast(
            "SPY",
            ts,
            right=right,
            expiration=exp,
            long_strike=l_k,
            short_strike=s_k,
            is_credit_spread=is_credit,
            spot_price=100.0,
            entry_iv=0.25,
            short_entry_iv=0.23,
            use_calendar_time=use_cal,
        )
        assert rs is not None
        pos = OpenOptionPosition(
            trade_id=f"T{idx_c}",
            symbol="SPY",
            vehicle="SPY",
            direction="CALL" if right == "C" else "PUT",
            entry_timestamp_et=ts,
            dte_at_entry=2,
            right=right,
            long_strike=l_k,
            short_strike=s_k,
            expiration=exp,
            entry_fill_price=1.0,
            initial_contracts=1,
            remaining_contracts=1,
            chart_invalidation_level=95.0,
            t1_price=105.0,
            t2_price=110.0,
            runner_lock_active=(entry_struct == "long_option" and s_k is not None),
            entry_structure=entry_struct,
        )
        py_mid, py_close, py_iv = _mark_position_quotes(
            pos,
            snap,
            as_of_et=ts,
            spot_price=100.0,
            entry_iv=0.25,
            short_entry_iv=0.23,
            use_calendar_time=use_cal,
        )
        assert abs(rs[0] - py_mid) <= 1e-11
        assert abs(rs[1] - py_close) <= 1e-11
        assert abs(rs[2] - py_iv) <= 1e-11
        if is_credit and s_k is not None:
            width = abs(s_k - l_k)
            assert 0.0 <= rs[0] <= width + 1e-12
            assert rs[0] <= rs[1] <= width + 1e-12

    # require_exact_snapshot_ts=True returns None when matched ts < query ts.
    assert (
        adapter.mark_position_fast(
            "SPY",
            cast(pd.Timestamp, ts + pd.Timedelta(seconds=1)),
            right="C",
            expiration=exp,
            long_strike=100.0,
            short_strike=None,
            is_credit_spread=False,
            spot_price=100.0,
            entry_iv=0.25,
            require_exact_snapshot_ts=True,
        )
        is None
    )
    exact = adapter.mark_position_fast(
        "SPY",
        ts,
        right="C",
        expiration=exp,
        long_strike=100.0,
        short_strike=None,
        is_credit_spread=False,
        spot_price=100.0,
        entry_iv=0.25,
        require_exact_snapshot_ts=True,
    )
    assert exact is not None

    # End-to-end 1m intrabar HARD_PREMIUM_STOP vs mild wick parity.
    days = _weekday_dates(date(2025, 5, 5), 14)
    trig = days[-2]
    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(days, trigger_days=(trig,))
    spy_1m = _expand_5m_to_1m(bars_5m["SPY"])
    chain_rows = _build_synthetic_chain_rows_for_days(days, bars_5m["SPY"])

    def _run_case(spike_high: float, add_exact_1m_snap: bool) -> tuple[Any, Any]:
        sub = tmp_path / f"m3_{int(spike_high)}_{int(add_exact_1m_snap)}"
        s1m = spy_1m.copy()
        spike_ts = to_et_timestamp(datetime.combine(trig, time(9, 52, 0)))
        if spike_ts in s1m.index:
            s1m.loc[spike_ts, ["open", "high", "low", "close"]] = [
                600.0,
                spike_high,
                599.5,
                600.0,
            ]
        c_rows = list(chain_rows)
        if add_exact_1m_snap:
            exp_t = trig + timedelta(days=1)
            if exp_t.weekday() >= 5:
                exp_t = exp_t + timedelta(days=(7 - exp_t.weekday()))
            for k in range(590, 615):
                c_rows.append(
                    _make_contract_row(
                        as_of_et=spike_ts,
                        spot=spike_high,
                        expiration=exp_t,
                        right="P",
                        strike=float(k),
                        bid=0.05,
                        ask=0.08,
                        iv=0.22,
                    )
                )
        c_dir = sub / "chains"
        _write_chain_parquet(c_dir, "SPY", c_rows)
        cfg = InstitutionalOptionsConfig(
            account_equity=50_000.0,
            primary_symbols=("SPY",),
            layer1=Layer1Config(),
            layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
            layer3=Layer3Config(),
            risk=RiskLimitsConfig(put_hard_premium_stop_pct=-0.25),
        )
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        res_rs = InstitutionalShortDteRunner(
            cfg, chain_port=HistoricalChainFileAdapter(c_dir, enable_mmap_cache=True)
        ).run(bars_5m, bars_1m_by_symbol={"SPY": s1m}, vix_5m=vix_5m, tick_1m=tick_1m)
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        res_py = InstitutionalShortDteRunner(
            cfg, chain_port=HistoricalChainFileAdapter(c_dir, enable_mmap_cache=True)
        ).run(bars_5m, bars_1m_by_symbol={"SPY": s1m}, vix_5m=vix_5m, tick_1m=tick_1m)
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        return res_rs, res_py

    for spike_h, exact_snap in ((618.0, True), (618.0, False), (600.4, False)):
        r_rs, r_py = _run_case(spike_h, exact_snap)
        assert r_rs.portfolio.trades == r_py.portfolio.trades
        assert r_rs.telemetry_records == r_py.telemetry_records
        assert len(r_rs.portfolio.trades) >= 1


# ---------------------------------------------------------------------------
# M4: compute_gex_fast, extract_em_inputs_fast & compute_iv_term_ratio_fast
# ---------------------------------------------------------------------------


def test_m4_gex_em_and_iv_term_ratio_parity(tmp_path: Path) -> None:
    ts = _ts("2025-06-02 10:00:00")
    exp0 = date(2025, 6, 2)
    exp1 = date(2025, 6, 3)
    exp7 = date(2025, 6, 11)
    cfg = Layer1Config()

    # Case 1: Rich multi-DTE snapshot (0DTE gamma>0 clamp, >=3 strikes, max-pain tie-break).
    rows = [
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp0,
            right="C",
            strike=99.0,
            bid=1.5,
            ask=1.7,
            iv=0.28,
            gamma=0.08,
            oi=500,
        ),
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp0,
            right="P",
            strike=99.0,
            bid=0.5,
            ask=0.7,
            iv=0.29,
            gamma=0.07,
            oi=0,
        ),
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp0,
            right="C",
            strike=100.0,
            bid=1.0,
            ask=1.2,
            iv=0.25,
            gamma=0.10,
            oi=1000,
        ),
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp0,
            right="P",
            strike=100.0,
            bid=1.0,
            ask=1.2,
            iv=0.25,
            gamma=0.10,
            oi=1000,
        ),
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp0,
            right="C",
            strike=101.0,
            bid=0.5,
            ask=0.7,
            iv=0.24,
            gamma=0.07,
            oi=0,
        ),
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp0,
            right="P",
            strike=101.0,
            bid=1.5,
            ask=1.7,
            iv=0.26,
            gamma=0.08,
            oi=500,
        ),
        # 1-trading-DTE straddle + IV term front.
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp1,
            right="C",
            strike=100.0,
            bid=1.4,
            ask=1.6,
            iv=0.24,
            gamma=0.06,
            oi=1200,
        ),
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp1,
            right="P",
            strike=100.0,
            bid=1.3,
            ask=1.5,
            iv=0.26,
            gamma=0.06,
            oi=1300,
        ),
        # 7-trading-DTE back term.
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp7,
            right="C",
            strike=100.0,
            bid=2.8,
            ask=3.0,
            iv=0.20,
            gamma=0.03,
            oi=800,
        ),
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp7,
            right="P",
            strike=100.0,
            bid=2.7,
            ask=2.9,
            iv=0.21,
            gamma=0.03,
            oi=900,
        ),
    ]
    c_dir = tmp_path / "m4_chains"
    _write_chain_parquet(c_dir, "SPY", rows)
    adapter = HistoricalChainFileAdapter(c_dir, enable_mmap_cache=True)
    snap = adapter.get_chain("SPY", ts, 100.0, min_dte=0, max_dte=14)

    gex_rs = adapter.compute_gex_fast("SPY", ts, 100.0, config=cfg, vix_value=18.0)
    gex_py = compute_gex_profile(snap, config=cfg, vix_value=18.0)
    assert gex_rs.as_of_et == gex_py.as_of_et
    assert abs(gex_rs.spot_price - gex_py.spot_price) <= 1e-11
    assert gex_rs.per_strike == gex_py.per_strike
    assert abs(gex_rs.total_gex - gex_py.total_gex) <= 1e-9
    assert abs(gex_rs.intraday_total_gex - gex_py.intraday_total_gex) <= 1e-9
    assert gex_rs.put_wall == gex_py.put_wall
    assert gex_rs.call_wall == gex_py.call_wall
    assert gex_rs.intraday_put_wall == gex_py.intraday_put_wall
    assert gex_rs.intraday_call_wall == gex_py.intraday_call_wall
    assert gex_rs.intraday_max_pain == gex_py.intraday_max_pain
    assert gex_rs.regime == gex_py.regime
    assert gex_rs.sizing_multiplier == gex_py.sizing_multiplier
    assert gex_rs.used_vix_proxy == gex_py.used_vix_proxy
    assert (gex_rs.gamma_flip is None) == (gex_py.gamma_flip is None)
    if gex_rs.gamma_flip is not None and gex_py.gamma_flip is not None:
        assert abs(gex_rs.gamma_flip - gex_py.gamma_flip) <= 1e-9

    # EM inputs parity (1-trading-DTE straddle + IV).
    em_rs = adapter.extract_em_inputs_fast("SPY", ts, 100.0, 0.30)
    py_iv, py_straddle_map = _extract_chain_em_inputs(snap, 100.0, 0.30)
    assert em_rs[0] is True
    assert abs(em_rs[1] - py_iv) <= 1e-11
    assert em_rs[2] is not None and py_straddle_map is not None
    assert abs(em_rs[2] - py_straddle_map[1.0]) <= 1e-11

    # IV term ratio parity.
    tr_rs = adapter.compute_iv_term_ratio_fast("SPY", ts, 100.0)
    tr_py = compute_chain_iv_term_ratio(snap)
    assert tr_rs is not None and tr_py is not None
    assert abs(tr_rs - tr_py) <= 1e-11

    # VIX proxy fallback across all 3 regimes + <3 strikes max_pain=None.
    proxy_rows = [
        _make_contract_row(
            as_of_et=ts,
            spot=0.0,
            expiration=exp0,
            right="C",
            strike=100.0,
            bid=1.0,
            ask=1.2,
            iv=0.0,
            gamma=0.0,
            oi=0,
        ),
    ]
    p_dir = tmp_path / "m4_proxy"
    _write_chain_parquet(p_dir, "SPY", proxy_rows)
    p_adapter = HistoricalChainFileAdapter(p_dir, enable_mmap_cache=True)
    p_snap = p_adapter.get_chain("SPY", ts, 105.0, min_dte=0, max_dte=14)
    for vix_v in (25.0, 18.0, 12.0, None):
        gr = p_adapter.compute_gex_fast("SPY", ts, 105.0, config=cfg, vix_value=vix_v)
        gp = compute_gex_profile(p_snap, config=cfg, vix_value=vix_v)
        assert gr.regime == gp.regime
        assert gr.used_vix_proxy is True
        assert gr.intraday_max_pain is None
        assert abs(gr.spot_price - 105.0) <= 1e-11

    # IV pool fallback tier 3 (0-DTE only) and fallback_iv (no valid IV).
    em_fb = p_adapter.extract_em_inputs_fast("SPY", ts, 105.0, 0.33)
    assert em_fb == (True, 0.33, None)

    zero_dte_rows = [
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp0,
            right="C",
            strike=100.0,
            bid=1.0,
            ask=1.2,
            iv=0.27,
            gamma=0.05,
            oi=100,
        ),
        _make_contract_row(
            as_of_et=ts,
            spot=100.0,
            expiration=exp7,
            right="C",
            strike=100.0,
            bid=2.5,
            ask=2.7,
            iv=0.21,
            gamma=0.03,
            oi=100,
        ),
    ]
    z_dir = tmp_path / "m4_zero_dte_term"
    _write_chain_parquet(z_dir, "SPY", zero_dte_rows)
    z_adapter = HistoricalChainFileAdapter(z_dir, enable_mmap_cache=True)
    z_snap = z_adapter.get_chain("SPY", ts, 100.0, min_dte=0, max_dte=14)
    z_tr_rs = z_adapter.compute_iv_term_ratio_fast("SPY", ts, 100.0)
    z_tr_py = compute_chain_iv_term_ratio(z_snap)
    assert z_tr_rs is not None and z_tr_py is not None
    assert abs(z_tr_rs - z_tr_py) <= 1e-11


# ---------------------------------------------------------------------------
# M5: End-to-End Runner, workers=2 WFA, Lazy get_chain & Hide-the-Future
# ---------------------------------------------------------------------------


def test_m5_end_to_end_wfa_lazy_get_chain_and_hide_the_future(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    days = _weekday_dates(date(2025, 5, 1), 16)
    trig_1 = days[9]
    trig_2 = days[11]
    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(days, trigger_days=(trig_1, trig_2))
    bars_1m = {"SPY": _expand_5m_to_1m(bars_5m["SPY"])}
    chain_rows = _build_synthetic_chain_rows_for_days(days, bars_5m["SPY"])
    c_dir = tmp_path / "m5_chains"
    _write_chain_parquet(c_dir, "SPY", chain_rows)

    cfg = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(),
        risk=RiskLimitsConfig(),
    )

    # Spy on get_chain calls in Rust vs Python fallback runs.
    call_counts: dict[str, int] = {"rust": 0, "python": 0}
    orig_get_chain = HistoricalChainFileAdapter.get_chain

    def _run_with_spy(mode: Literal["rust", "python"]) -> Any:
        def _wrapped(
            self: HistoricalChainFileAdapter,
            underlying: str,
            as_of_et: pd.Timestamp,
            spot_price: float,
            *,
            causal_iv: float | None = None,
            min_dte: int = 0,
            max_dte: int = 60,
        ) -> OptionChainSnapshot:
            call_counts[mode] += 1
            return orig_get_chain(
                self,
                underlying,
                as_of_et,
                spot_price,
                causal_iv=causal_iv,
                min_dte=min_dte,
                max_dte=max_dte,
            )

        monkeypatch.setattr(HistoricalChainFileAdapter, "get_chain", _wrapped)
        if mode == "python":
            monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        else:
            monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        adapter = HistoricalChainFileAdapter(c_dir, enable_mmap_cache=True)
        res = InstitutionalShortDteRunner(cfg, chain_port=adapter).run(
            bars_5m, bars_1m_by_symbol=bars_1m, vix_5m=vix_5m, tick_1m=tick_1m
        )
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        return res

    res_rs = _run_with_spy("rust")
    res_py = _run_with_spy("python")
    monkeypatch.setattr(HistoricalChainFileAdapter, "get_chain", orig_get_chain)

    # Independent oracle assertions: non-vacuous trades with finite non-zero net_pnl.
    assert len(res_rs.portfolio.trades) >= 1
    assert any(
        math.isfinite(t.net_pnl) and abs(t.net_pnl) > 0.0 for t in res_rs.portfolio.trades
    )
    assert res_rs.portfolio.trades == res_py.portfolio.trades
    assert res_rs.portfolio.rejected_trades == res_py.portfolio.rejected_trades
    assert res_rs.telemetry_records == res_py.telemetry_records
    pd.testing.assert_frame_equal(res_rs.portfolio.equity_curve, res_py.portfolio.equity_curve)

    # Lazy get_chain proof: Rust makes strictly fewer full OptionChainSnapshot materializations.
    assert call_counts["rust"] < call_counts["python"]

    # Multiprocess WFA parity (workers=2 vs workers=1 vs RTH_DISABLE_RUST=1).
    cand = ShortDteCandidateSpec(
        candidate_id="C0", complexity_rank=0, description="base", config=cfg
    )
    quarters = (
        QuarterSlice(name="Q1", start_date=days[0].isoformat(), end_date=days[7].isoformat()),
        QuarterSlice(name="Q2", start_date=days[8].isoformat(), end_date=days[15].isoformat()),
    )
    ev_w1 = evaluate_candidates_by_quarter(
        (cand,),
        quarters,
        bars_5m,
        bars_1m_by_symbol=bars_1m,
        vix_5m=vix_5m,
        tick_1m=tick_1m,
        chain_dir=c_dir,
        workers=1,
    )
    ev_w2 = evaluate_candidates_by_quarter(
        (cand,),
        quarters,
        bars_5m,
        bars_1m_by_symbol=bars_1m,
        vix_5m=vix_5m,
        tick_1m=tick_1m,
        chain_dir=c_dir,
        workers=2,
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    ev_py = evaluate_candidates_by_quarter(
        (cand,),
        quarters,
        bars_5m,
        bars_1m_by_symbol=bars_1m,
        vix_5m=vix_5m,
        tick_1m=tick_1m,
        chain_dir=c_dir,
        workers=1,
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    for key in ev_w1:
        assert ev_w1[key].result.portfolio.trades == ev_w2[key].result.portfolio.trades
        assert ev_w1[key].result.portfolio.trades == ev_py[key].result.portfolio.trades

    # 10-session hide-the-future prefix invariance: violently corrupt sessions 13..16.
    cutoff = days[11]
    corrupt_5m = {k: v.copy() for k, v in bars_5m.items()}
    corrupt_vix = vix_5m.copy()
    corrupt_tick = tick_1m.copy()
    for sym, df in corrupt_5m.items():
        tail_mask = pd.DatetimeIndex(df.index).date > cutoff
        df.loc[tail_mask, ["open", "high", "low", "close"]] *= 10.0
        df.loc[tail_mask, "volume"] *= 100.0
        corrupt_5m[sym] = df
    corrupt_vix.loc[pd.DatetimeIndex(corrupt_vix.index).date > cutoff, "close"] *= 5.0
    corrupt_tick.loc[pd.DatetimeIndex(corrupt_tick.index).date > cutoff, "close"] = -1200.0
    corrupt_1m = {"SPY": _expand_5m_to_1m(corrupt_5m["SPY"])}
    corrupt_c_dir = tmp_path / "m5_chains_corrupt"
    _write_chain_parquet(
        corrupt_c_dir,
        "SPY",
        _build_synthetic_chain_rows_for_days(days, bars_5m["SPY"], shock_from_idx=12),
    )
    res_corrupt = InstitutionalShortDteRunner(
        cfg, chain_port=HistoricalChainFileAdapter(corrupt_c_dir, enable_mmap_cache=True)
    ).run(corrupt_5m, bars_1m_by_symbol=corrupt_1m, vix_5m=corrupt_vix, tick_1m=corrupt_tick)

    def _prefix_trades(res: Any) -> list[dict[str, object]]:
        return [
            asdict(t)
            for t in res.portfolio.trades
            if to_et_timestamp(t.exit_time).date() <= cutoff
        ]

    assert _prefix_trades(res_rs) == _prefix_trades(res_corrupt)
    assert len(_prefix_trades(res_rs)) >= 1
    assert runner_mod is not None


# ---------------------------------------------------------------------------
# M6: Windows clear_materialized_cache() & _save_mmap_cache() File-Lock Safety
# ---------------------------------------------------------------------------


def test_m6_windows_clear_materialized_and_rev_subdir_lock_safety(tmp_path: Path) -> None:
    core = get_rust_core()
    assert core is not None

    ts = _ts("2025-06-02 10:00:00")
    exp = date(2025, 6, 4)
    rows = [
        _make_contract_row(
            as_of_et=ts, spot=100.0, expiration=exp, right="C", strike=100.0, bid=2.0, ask=2.2
        ),
        _make_contract_row(
            as_of_et=ts, spot=100.0, expiration=exp, right="P", strike=100.0, bid=1.9, ask=2.1
        ),
    ]
    chain_dir = tmp_path / "m6_chains"
    parquet_path = _write_chain_parquet(chain_dir, "SPY", rows)

    adapter1 = HistoricalChainFileAdapter(chain_dir, enable_mmap_cache=True)
    _ = adapter1.get_chain("SPY", ts, 100.0, min_dte=0, max_dte=14)
    _ = adapter1.mark_position_fast(
        "SPY",
        ts,
        right="C",
        expiration=exp,
        long_strike=100.0,
        short_strike=None,
        is_credit_spread=False,
        spot_price=100.0,
        entry_iv=0.22,
    )
    _ = adapter1.compute_gex_fast("SPY", ts, 100.0)
    _ = adapter1.extract_em_inputs_fast("SPY", ts, 100.0, 0.22)

    store1 = adapter1._get_store("SPY")
    assert store1._rust_store is not None
    assert len(store1.materialized) > 0

    adapter1.clear_materialized_cache()
    assert len(store1.materialized) == 0
    assert len(store1.ts_et_cache) == 0
    assert store1._rust_store is not None
    post_clear = adapter1.mark_position_fast(
        "SPY",
        ts,
        right="C",
        expiration=exp,
        long_strike=100.0,
        short_strike=None,
        is_credit_spread=False,
        spot_price=100.0,
        entry_iv=0.22,
    )
    assert post_clear is not None and abs(post_clear[0] - 2.1) <= 1e-11

    # Same-adapter overwrite rebuild safety: drops _rust_store cleanly, lazily rebinds.
    adapter1._save_mmap_cache("SPY", parquet_path, store1)
    assert store1._rust_store is None
    rebound = adapter1.mark_position_fast(
        "SPY",
        ts,
        right="C",
        expiration=exp,
        long_strike=100.0,
        short_strike=None,
        is_credit_spread=False,
        spot_price=100.0,
        entry_iv=0.22,
    )
    assert rebound is not None and store1._rust_store is not None

    # External reader holds a second RustCsrChainStore open on cache_dir while adapter2 saves.
    cache_dir = adapter1._mmap_cache_dir("SPY")
    external_reader = core.RustCsrChainStore.from_mmap_dir(str(cache_dir))
    assert external_reader.snapshot_count() == 1

    adapter2 = HistoricalChainFileAdapter(chain_dir, enable_mmap_cache=True)
    store2 = adapter2._get_store("SPY")
    adapter2._save_mmap_cache("SPY", parquet_path, store2)
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    arrays_subdir = str(meta.get("arrays_subdir", ""))
    # On Windows, locked mmap forces rev_* fallback subdir (POSIX allows unlink/replace).
    if arrays_subdir:
        assert arrays_subdir.startswith("rev_")
    reloaded = core.RustCsrChainStore.from_mmap_dir(str(cache_dir))
    assert reloaded.snapshot_count() == 1
    assert reloaded.extract_em_inputs_at_ns(
        _timestamp_to_utc_ns(ts), True, None, 0, 14, 100.0, 0.25
    )[0] is True


# ---------------------------------------------------------------------------
# RUST-LOW-02 & RUST-LOW-01: Orthogonal Coverage & Boundary Guards
# ---------------------------------------------------------------------------


def test_rust_low02_bridge_wrappers_and_nonfinite_tdpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ts = _ts("2025-06-06 10:00:00")
    exp = date(2025, 6, 10)
    ns = _timestamp_to_utc_ns(ts)
    as_of_ord = ts.date().toordinal()
    exp_ord = exp.toordinal()

    def _eval_all() -> tuple[
        float,
        float,
        float,
        tuple[float, float, float, float],
        int,
        float,
        float,
        float,
    ]:
        return (
            bridge_norm_cdf(0.75),
            bridge_norm_ppf(0.85),
            bridge_bs_price(100.0, 101.0, 0.05, 0.045, 0.25, "C", dividend_yield=0.01),
            bridge_bs_greeks(100.0, 101.0, 0.05, 0.045, 0.25, "P", dividend_yield=0.01),
            bridge_trading_session_dte(as_of_ord, exp_ord),
            bridge_trading_days_to_expiry(ns, exp_ord),
            bridge_years_to_expiry(ns, exp_ord, trading_days_per_year=252.0),
            bridge_calendar_years_to_expiry(ns, exp_ord),
        )

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_vals = _eval_all()
    for bad_tdpy in (float("inf"), float("nan")):
        with pytest.raises(ValueError):
            bridge_years_to_expiry(ns, exp_ord, trading_days_per_year=bad_tdpy)

    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_vals = _eval_all()
    for bad_tdpy in (float("inf"), float("nan")):
        with pytest.raises(ValueError):
            bridge_years_to_expiry(ns, exp_ord, trading_days_per_year=bad_tdpy)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

    assert math.isclose(rs_vals[0], py_vals[0], rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(rs_vals[1], py_vals[1], rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(rs_vals[2], py_vals[2], rel_tol=1e-11, abs_tol=1e-11)
    for g_rs, g_py in zip(rs_vals[3], py_vals[3], strict=True):
        assert math.isclose(g_rs, g_py, rel_tol=1e-11, abs_tol=1e-11)
    assert rs_vals[4] == py_vals[4]
    assert math.isclose(rs_vals[5], py_vals[5], rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(rs_vals[6], py_vals[6], rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(rs_vals[7], py_vals[7], rel_tol=1e-11, abs_tol=1e-11)


def test_rust_low02_m2_same_session_only_without_staleness_cap(tmp_path: Path) -> None:
    ts1 = _ts("2025-06-02 15:55:00")
    ts2_next = _ts("2025-06-03 09:35:00")
    exp = date(2025, 6, 6)
    c_dir = tmp_path / "m2_no_cap"
    _write_chain_parquet(
        c_dir,
        "SPY",
        [
            _make_contract_row(
                as_of_et=ts1,
                spot=100.0,
                expiration=exp,
                right="C",
                strike=100.0,
                bid=2.0,
                ask=2.2,
                iv=0.22,
            )
        ],
    )
    adapter_same = HistoricalChainFileAdapter(
        c_dir, enable_mmap_cache=True, same_session_only=True, max_staleness_minutes=None
    )
    mark_same = adapter_same.mark_position_fast(
        "SPY",
        ts2_next,
        right="C",
        expiration=exp,
        long_strike=100.0,
        short_strike=None,
        is_credit_spread=False,
        spot_price=100.0,
        entry_iv=0.22,
    )
    assert mark_same is not None and mark_same[3] is False
    em_same = adapter_same.extract_em_inputs_fast("SPY", ts2_next, 100.0, 0.31)
    assert em_same == (False, 0.31, None)

    adapter_cross = HistoricalChainFileAdapter(
        c_dir, enable_mmap_cache=True, same_session_only=False, max_staleness_minutes=None
    )
    mark_cross = adapter_cross.mark_position_fast(
        "SPY",
        ts2_next,
        right="C",
        expiration=exp,
        long_strike=100.0,
        short_strike=None,
        is_credit_spread=False,
        spot_price=100.0,
        entry_iv=0.22,
    )
    assert mark_cross is not None and mark_cross[3] is True
    assert abs(mark_cross[0] - 2.1) <= 1e-11


def test_rust_low02_m3_calendar_time_bs_fallback_gap(tmp_path: Path) -> None:
    # Mon -> Wed (2-DTE, no weekend): 2.92/252 vs 2.25/365 differs > $0.20.
    ts_mon = _ts("2025-06-02 10:00:00")
    exp_wed = date(2025, 6, 4)
    c_dir = tmp_path / "m3_cal_gap"
    _write_chain_parquet(
        c_dir,
        "SPY",
        [
            _make_contract_row(
                as_of_et=ts_mon,
                spot=100.0,
                expiration=exp_wed,
                right="P",
                strike=95.0,
                bid=1.0,
                ask=1.2,
                iv=0.25,
            )
        ],
    )
    adapter = HistoricalChainFileAdapter(c_dir, enable_mmap_cache=True)
    snap = adapter.get_chain("SPY", ts_mon, 100.0, min_dte=0, max_dte=14)
    pos = OpenOptionPosition(
        trade_id="CAL1",
        symbol="SPY",
        vehicle="SPY",
        direction="CALL",
        entry_timestamp_et=ts_mon,
        dte_at_entry=2,
        right="C",
        long_strike=101.0,
        short_strike=None,
        expiration=exp_wed,
        entry_fill_price=1.0,
        initial_contracts=1,
        remaining_contracts=1,
        chart_invalidation_level=95.0,
        t1_price=105.0,
        t2_price=108.0,
        entry_structure="long_option",
    )
    rs_cal = adapter.mark_position_fast(
        "SPY",
        ts_mon,
        right="C",
        expiration=exp_wed,
        long_strike=101.0,
        short_strike=None,
        is_credit_spread=False,
        spot_price=100.0,
        entry_iv=0.25,
        use_calendar_time=True,
    )
    rs_trd = adapter.mark_position_fast(
        "SPY",
        ts_mon,
        right="C",
        expiration=exp_wed,
        long_strike=101.0,
        short_strike=None,
        is_credit_spread=False,
        spot_price=100.0,
        entry_iv=0.25,
        use_calendar_time=False,
    )
    py_cal = _mark_position_quotes(
        pos, snap, as_of_et=ts_mon, spot_price=100.0, entry_iv=0.25, use_calendar_time=True
    )
    py_trd = _mark_position_quotes(
        pos, snap, as_of_et=ts_mon, spot_price=100.0, entry_iv=0.25, use_calendar_time=False
    )
    assert rs_cal is not None and rs_trd is not None
    assert rs_cal[3] is False and rs_trd[3] is False
    assert abs(rs_cal[0] - py_cal[0]) <= 1e-11
    assert abs(rs_trd[0] - py_trd[0]) <= 1e-11
    assert abs(rs_cal[0] - rs_trd[0]) > 0.20


def test_rust_low02_m3_intrabar_bs_reprice_refresh_and_end_of_backtest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Part A (M3_MUT_05): entry fills at 09:50; keep 09:50/09:55 bars inside range and shift
    # 09:55 snapshot IV to 0.18 (from 0.22) and half-spread to 0.35 (from ~0.02) so the position
    # stays open past 09:55 (refreshing last_valid_iv=0.18 / last_valid_half_spread=0.35) and
    # exercises 1m historical_intrabar_bs_reprice=True + stale 10:00 closed-5m fallback.
    days = _weekday_dates(date(2025, 5, 5), 14)
    trig = days[-2]
    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(days, trigger_days=(trig,))
    for hh_f, mm_f in ((9, 50), (9, 55)):
        ts_f = to_et_timestamp(datetime.combine(trig, time(hh_f, mm_f, 0)))
        bars_5m["SPY"].loc[ts_f, ["open", "high", "low", "close"]] = [
            600.05,
            600.15,
            599.95,
            600.05,
        ]
    base_rows = _build_synthetic_chain_rows_for_days(days, bars_5m["SPY"])
    ts_0955 = to_et_timestamp(datetime.combine(trig, time(9, 55, 0)))
    ts_1000 = to_et_timestamp(datetime.combine(trig, time(10, 0, 0)))
    shifted_rows: list[dict[str, object]] = []
    for row in base_rows:
        r_ts = cast(pd.Timestamp, row["as_of_et"])
        if r_ts == ts_1000:
            continue
        if r_ts == ts_0955:
            spot_r = float(cast(Any, row["spot_price"]))
            exp_r = date.fromisoformat(str(row["expiration"]))
            strike_r = float(cast(Any, row["strike"]))
            right_r = cast(OptionRight, row["right"])
            t_y = max(years_to_expiry(r_ts, exp_r), 1e-4)
            px = bs_price(spot_r, strike_r, t_y, 0.045, 0.18, right_r)
            g = bs_greeks(spot_r, strike_r, t_y, 0.045, 0.18, right_r)
            bid = max(0.01, px - 0.35)
            ask = bid + 0.70
            row = dict(row)
            row.update(
                {
                    "bid": bid,
                    "ask": ask,
                    "mid": 0.5 * (bid + ask),
                    "iv": 0.18,
                    "delta": g.delta,
                    "gamma": g.gamma,
                    "theta": g.theta,
                    "vega": g.vega,
                }
            )
        shifted_rows.append(row)
    c_dir_a = tmp_path / "m3_mut05"
    _write_chain_parquet(c_dir_a, "SPY", shifted_rows)
    bars_1m_a = {"SPY": _expand_5m_to_1m(bars_5m["SPY"])}
    cfg_a = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(
            enforce_min_t1_room_on_profile_nodes=True,
            front_run_intraday_walls_t1=False,
        ),
        risk=RiskLimitsConfig(
            historical_intrabar_bs_reprice=True, put_hard_premium_stop_pct=-0.75
        ),
    )
    seen_marks: list[tuple[bool, float, float]] = []
    seen_refreshed_1m_reprice = False
    seen_refreshed_5m_fallback = False
    orig_mark = HistoricalChainFileAdapter.mark_position_fast
    orig_win = HistoricalChainFileAdapter.mark_position_1m_window_fast

    def _spy_mark(
        self: HistoricalChainFileAdapter, *args: Any, **kwargs: Any
    ) -> tuple[float, float, float, bool, float, float, bool, float, float] | None:
        nonlocal seen_refreshed_1m_reprice, seen_refreshed_5m_fallback
        out = orig_mark(self, *args, **kwargs)
        if out is not None and args[1] == ts_0955:
            seen_marks.append((out[3], out[4], out[5]))
        if (
            out is None
            and kwargs.get("require_exact_snapshot_ts") is True
            and ts_0955 < args[1] <= ts_1000
            and math.isclose(float(kwargs.get("entry_iv", 0.0)), 0.18, abs_tol=1e-9)
            and float(kwargs.get("min_half_spread", 0.0)) >= 0.34
        ):
            seen_refreshed_1m_reprice = True
        if (
            out is not None
            and args[1] == ts_1000
            and out[3] is False
            and math.isclose(float(kwargs.get("entry_iv", 0.0)), 0.18, abs_tol=1e-9)
        ):
            seen_refreshed_5m_fallback = True
        return out

    def _spy_win(
        self: HistoricalChainFileAdapter, *args: Any, **kwargs: Any
    ) -> list[tuple[int, float, float, float]]:
        nonlocal seen_refreshed_1m_reprice
        close_ts_seq = cast(list[pd.Timestamp], args[1])
        if (
            kwargs.get("allow_bs_reprice_fallback") is True
            and any(ts_0955 < t <= ts_1000 for t in close_ts_seq)
            and math.isclose(float(kwargs.get("entry_iv", 0.0)), 0.18, abs_tol=1e-9)
            and float(kwargs.get("min_half_spread", 0.0)) >= 0.34
        ):
            seen_refreshed_1m_reprice = True
        return orig_win(self, *args, **kwargs)

    monkeypatch.setattr(HistoricalChainFileAdapter, "mark_position_fast", _spy_mark)
    monkeypatch.setattr(HistoricalChainFileAdapter, "mark_position_1m_window_fast", _spy_win)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    res_rs_a = InstitutionalShortDteRunner(
        cfg_a,
        chain_port=HistoricalChainFileAdapter(
            c_dir_a, enable_mmap_cache=True, max_staleness_minutes=2.0
        ),
    ).run(bars_5m, bars_1m_by_symbol=bars_1m_a, vix_5m=vix_5m, tick_1m=tick_1m)
    monkeypatch.setattr(HistoricalChainFileAdapter, "mark_position_fast", orig_mark)
    monkeypatch.setattr(HistoricalChainFileAdapter, "mark_position_1m_window_fast", orig_win)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    res_py_a = InstitutionalShortDteRunner(
        cfg_a,
        chain_port=HistoricalChainFileAdapter(
            c_dir_a, enable_mmap_cache=True, max_staleness_minutes=2.0
        ),
    ).run(bars_5m, bars_1m_by_symbol=bars_1m_a, vix_5m=vix_5m, tick_1m=tick_1m)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

    assert any(
        lv and math.isclose(iv, 0.18, abs_tol=1e-9) and hs >= 0.34
        for lv, iv, hs in seen_marks
    )
    assert seen_refreshed_1m_reprice is True
    assert seen_refreshed_5m_fallback is True
    assert res_rs_a.portfolio.trades == res_py_a.portfolio.trades
    assert res_rs_a.telemetry_records == res_py_a.telemetry_records
    assert len(res_rs_a.portfolio.trades) >= 1

    # Part B (M3_MUT_06): open position survives to END_OF_BACKTEST on final session.
    trig_last = days[-1]
    bars_5m_b, vix_5m_b, tick_1m_b = _make_put_a_bars_multi(days, trigger_days=(trig_last,))
    cutoff_bar = to_et_timestamp(datetime.combine(trig_last, time(10, 5, 0)))
    for sym_b in list(bars_5m_b.keys()):
        bars_5m_b[sym_b] = bars_5m_b[sym_b].loc[bars_5m_b[sym_b].index <= cutoff_bar].copy()
    vix_5m_b = vix_5m_b.loc[vix_5m_b.index <= cutoff_bar].copy()
    tick_1m_b = tick_1m_b.loc[tick_1m_b.index <= cutoff_bar].copy()
    for hh_b, mm_b in ((9, 50), (9, 55), (10, 0), (10, 5)):
        ts_b = to_et_timestamp(datetime.combine(trig_last, time(hh_b, mm_b, 0)))
        bars_5m_b["SPY"].loc[ts_b, ["open", "high", "low", "close"]] = [
            600.05,
            600.15,
            599.95,
            600.05,
        ]
    c_rows_b = _build_synthetic_chain_rows_for_days(days, bars_5m_b["SPY"])
    c_dir_b = tmp_path / "m3_mut06"
    _write_chain_parquet(c_dir_b, "SPY", c_rows_b)
    cfg_b = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(
            enforce_min_t1_room_on_profile_nodes=True,
            front_run_intraday_walls_t1=False,
        ),
        risk=RiskLimitsConfig(put_hard_premium_stop_pct=-0.95),
    )
    end_calls = 0
    end_ts_b = to_et_timestamp(datetime.combine(trig_last, time(10, 10, 0)))

    def _spy_end_mark(
        self: HistoricalChainFileAdapter, *args: Any, **kwargs: Any
    ) -> tuple[float, float, float, bool, float, float, bool, float, float] | None:
        nonlocal end_calls
        if args[1] == end_ts_b:
            end_calls += 1
        return orig_mark(self, *args, **kwargs)

    monkeypatch.setattr(HistoricalChainFileAdapter, "mark_position_fast", _spy_end_mark)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    res_rs_b = InstitutionalShortDteRunner(
        cfg_b, chain_port=HistoricalChainFileAdapter(c_dir_b, enable_mmap_cache=True)
    ).run(bars_5m_b, vix_5m=vix_5m_b, tick_1m=tick_1m_b)
    monkeypatch.setattr(HistoricalChainFileAdapter, "mark_position_fast", orig_mark)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    res_py_b = InstitutionalShortDteRunner(
        cfg_b, chain_port=HistoricalChainFileAdapter(c_dir_b, enable_mmap_cache=True)
    ).run(bars_5m_b, vix_5m=vix_5m_b, tick_1m=tick_1m_b)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

    assert end_calls >= 1
    assert any(t.exit_reason == "END_OF_BACKTEST" for t in res_rs_b.portfolio.trades)
    assert res_rs_b.portfolio.trades == res_py_b.portfolio.trades
    assert res_rs_b.telemetry_records == res_py_b.telemetry_records


def test_rust_low02_m4_m5_iv_term_lazy_zero_stale_close_and_iv_rank_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M4_MUT_05 & M5_MUT_01: need_iv_term=True dispatches compute_iv_term_ratio_fast,
    # and Layer-1 rejection triggers 0 full get_chain() calls under Rust.
    days = _weekday_dates(date(2025, 5, 1), 14)
    trig = days[-2]
    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(days, trigger_days=(trig,))
    c_dir = tmp_path / "m4_m5_term"
    _write_chain_parquet(c_dir, "SPY", _build_synthetic_chain_rows_for_days(days, bars_5m["SPY"]))

    term_calls = 0
    get_chain_calls = 0
    orig_term = HistoricalChainFileAdapter.compute_iv_term_ratio_fast
    orig_get_chain = HistoricalChainFileAdapter.get_chain

    def _spy_term(self: HistoricalChainFileAdapter, *args: Any, **kwargs: Any) -> float | None:
        nonlocal term_calls
        term_calls += 1
        return orig_term(self, *args, **kwargs)

    def _spy_get_chain(
        self: HistoricalChainFileAdapter, *args: Any, **kwargs: Any
    ) -> OptionChainSnapshot:
        nonlocal get_chain_calls
        get_chain_calls += 1
        return orig_get_chain(self, *args, **kwargs)

    cfg_rej = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(positive_gex_min_iv_term_ratio=1.00, min_put_iv_term_ratio=99.0),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(),
        risk=RiskLimitsConfig(),
    )
    monkeypatch.setattr(HistoricalChainFileAdapter, "compute_iv_term_ratio_fast", _spy_term)
    monkeypatch.setattr(HistoricalChainFileAdapter, "get_chain", _spy_get_chain)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    res_rej_rs = InstitutionalShortDteRunner(
        cfg_rej, chain_port=HistoricalChainFileAdapter(c_dir, enable_mmap_cache=True)
    ).run(bars_5m, vix_5m=vix_5m, tick_1m=tick_1m)
    assert term_calls >= 1
    assert get_chain_calls == 0
    assert len(res_rej_rs.portfolio.rejected_trades) >= 1
    monkeypatch.setattr(HistoricalChainFileAdapter, "compute_iv_term_ratio_fast", orig_term)
    monkeypatch.setattr(HistoricalChainFileAdapter, "get_chain", orig_get_chain)

    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    res_rej_py = InstitutionalShortDteRunner(
        cfg_rej, chain_port=HistoricalChainFileAdapter(c_dir, enable_mmap_cache=True)
    ).run(bars_5m, vix_5m=vix_5m, tick_1m=tick_1m)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert res_rej_rs.portfolio.trades == res_rej_py.portfolio.trades
    assert res_rej_rs.portfolio.rejected_trades == res_rej_py.portfolio.rejected_trades

    # M5_MUT_02: stale 16:00 ET snapshot returns has_contracts=False and preserves intraday IV.
    d1, d2 = days[-2], days[-1]
    bars_2d, vix_2d, tick_2d = _make_put_a_bars_multi([d1, d2], trigger_days=(d1, d2))
    rows_2d: list[dict[str, object]] = []
    for d_i, iv_d in ((d1, 0.22), (d2, 0.28)):
        ts_0945 = to_et_timestamp(datetime.combine(d_i, time(9, 45, 0)))
        exp_i = d_i + timedelta(days=1)
        if exp_i.weekday() >= 5:
            exp_i += timedelta(days=7 - exp_i.weekday())
        spot_i = float(cast(Any, bars_2d["SPY"].loc[ts_0945, "close"]))
        for k in range(-4, 5):
            strike_k = round(spot_i) + float(k)
            for right_v in ("C", "P"):
                right_r: OptionRight = right_v
                t_y = max(years_to_expiry(ts_0945, exp_i), 1e-4)
                px = bs_price(spot_i, strike_k, t_y, 0.045, iv_d, right_r)
                g = bs_greeks(spot_i, strike_k, t_y, 0.045, iv_d, right_r)
                hs = max(0.01, 0.005 * px)
                rows_2d.append(
                    _make_contract_row(
                        as_of_et=ts_0945,
                        spot=spot_i,
                        expiration=exp_i,
                        right=right_r,
                        strike=strike_k,
                        bid=max(0.01, px - hs),
                        ask=max(0.01, px - hs) + 2.0 * hs,
                        iv=iv_d,
                        delta=g.delta,
                        gamma=g.gamma,
                        theta=g.theta,
                        vega=g.vega,
                    )
                )
    c_dir_stale = tmp_path / "m5_stale_close"
    _write_chain_parquet(c_dir_stale, "SPY", rows_2d)
    stale_adapter = HistoricalChainFileAdapter(
        c_dir_stale, enable_mmap_cache=True, same_session_only=True, max_staleness_minutes=5.0
    )
    ts_d1_close = to_et_timestamp(datetime.combine(d1, time(16, 0, 0)))
    assert stale_adapter.extract_em_inputs_fast("SPY", ts_d1_close, 600.0, 0.99) == (
        False,
        0.99,
        None,
    )
    cfg_iv_rank = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False, rvol_min_periods=1),
        layer3=Layer3Config(iv_rank_min_periods=1, iv_rank_lookback_sessions=5),
        risk=RiskLimitsConfig(),
    )
    captured_ranks_st: dict[str, list[float | None]] = {"rust": [], "python": []}
    orig_select = runner_mod.select_option_contract_with_reason
    orig_select_fast = HistoricalChainFileAdapter.select_option_contract_fast

    def _make_select_spy(
        bucket: list[float | None],
    ) -> Any:
        def _spy(*args: Any, **kwargs: Any) -> Any:
            bucket.append(cast(float | None, kwargs.get("entry_iv_rank")))
            return orig_select(*args, **kwargs)

        return _spy

    def _make_select_fast_spy(
        bucket: list[float | None],
    ) -> Any:
        def _spy(self: HistoricalChainFileAdapter, *args: Any, **kwargs: Any) -> Any:
            bucket.append(cast(float | None, kwargs.get("entry_iv_rank")))
            return orig_select_fast(self, *args, **kwargs)

        return _spy

    monkeypatch.setattr(
        HistoricalChainFileAdapter,
        "select_option_contract_fast",
        _make_select_fast_spy(captured_ranks_st["rust"]),
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    res_st_rs = InstitutionalShortDteRunner(cfg_iv_rank, chain_port=stale_adapter).run(
        bars_2d, vix_5m=vix_2d, tick_1m=tick_2d
    )
    monkeypatch.setattr(HistoricalChainFileAdapter, "select_option_contract_fast", orig_select_fast)
    monkeypatch.setattr(
        runner_mod,
        "select_option_contract_with_reason",
        _make_select_spy(captured_ranks_st["python"]),
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    res_st_py = InstitutionalShortDteRunner(
        cfg_iv_rank,
        chain_port=HistoricalChainFileAdapter(
            c_dir_stale, enable_mmap_cache=True, same_session_only=True, max_staleness_minutes=5.0
        ),
    ).run(bars_2d, vix_5m=vix_2d, tick_1m=tick_2d)
    monkeypatch.setattr(runner_mod, "select_option_contract_with_reason", orig_select)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert res_st_rs.telemetry_records == res_st_py.telemetry_records
    assert captured_ranks_st["rust"] == captured_ranks_st["python"]
    assert len(captured_ranks_st["rust"]) >= 2
    assert captured_ranks_st["rust"][-1] == pytest.approx(100.0, abs=1e-9)

    # M5_MUT_03: >=22 sessions with sliced start_date seeds prior_session_atm_ivs via Rust.
    days_24 = _weekday_dates(date(2025, 4, 1), 24)
    trig_24 = days_24[22]
    bars_24, vix_24, tick_24 = _make_put_a_bars_multi(days_24, trigger_days=(trig_24,))
    rows_24: list[dict[str, object]] = []
    for idx_d, d_i in enumerate(days_24):
        iv_i = 0.15 + 0.01 * float(idx_d % 20) if idx_d < 21 else 0.25
        rows_24.extend(_build_synthetic_chain_rows_for_days([d_i], bars_24["SPY"], iv=iv_i))
    c_dir_24 = tmp_path / "m5_seed_24"
    _write_chain_parquet(c_dir_24, "SPY", rows_24)
    cfg_24 = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(iv_rank_min_periods=20, iv_rank_lookback_sessions=20),
        risk=RiskLimitsConfig(),
    )
    em_seed_calls = 0
    orig_em = HistoricalChainFileAdapter.extract_em_inputs_fast

    def _spy_em(
        self: HistoricalChainFileAdapter, *args: Any, **kwargs: Any
    ) -> tuple[bool, float, float | None]:
        nonlocal em_seed_calls
        if to_et_timestamp(args[1]).date() < days_24[21]:
            em_seed_calls += 1
        return orig_em(self, *args, **kwargs)

    captured_ranks_24: dict[str, list[float | None]] = {"rust": [], "python": []}
    monkeypatch.setattr(
        HistoricalChainFileAdapter,
        "select_option_contract_fast",
        _make_select_fast_spy(captured_ranks_24["rust"]),
    )
    monkeypatch.setattr(HistoricalChainFileAdapter, "extract_em_inputs_fast", _spy_em)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    res_24_rs = InstitutionalShortDteRunner(
        cfg_24, chain_port=HistoricalChainFileAdapter(c_dir_24, enable_mmap_cache=True)
    ).run(
        bars_24,
        vix_5m=vix_24,
        tick_1m=tick_24,
        start_date=days_24[21].isoformat(),
        end_date=days_24[23].isoformat(),
    )
    monkeypatch.setattr(HistoricalChainFileAdapter, "extract_em_inputs_fast", orig_em)
    monkeypatch.setattr(HistoricalChainFileAdapter, "select_option_contract_fast", orig_select_fast)
    monkeypatch.setattr(
        runner_mod,
        "select_option_contract_with_reason",
        _make_select_spy(captured_ranks_24["python"]),
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    res_24_py = InstitutionalShortDteRunner(
        cfg_24, chain_port=HistoricalChainFileAdapter(c_dir_24, enable_mmap_cache=True)
    ).run(
        bars_24,
        vix_5m=vix_24,
        tick_1m=tick_24,
        start_date=days_24[21].isoformat(),
        end_date=days_24[23].isoformat(),
    )
    monkeypatch.setattr(runner_mod, "select_option_contract_with_reason", orig_select)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert em_seed_calls >= 20
    assert res_24_rs.portfolio.trades == res_24_py.portfolio.trades
    assert res_24_rs.telemetry_records == res_24_py.telemetry_records
    assert captured_ranks_24["rust"] == captured_ranks_24["python"]
    assert len(captured_ranks_24["rust"]) >= 1
    assert captured_ranks_24["rust"][0] is not None


def test_rust_low01_gex_nonfinite_ulp_and_unsorted_ts_ns() -> None:
    core = get_rust_core()
    assert core is not None
    ts1 = _timestamp_to_utc_ns(_ts("2025-06-02 10:00:00"))
    ts2 = _timestamp_to_utc_ns(_ts("2025-06-02 10:05:00"))
    exp_ord = date(2025, 6, 4).toordinal()

    def _make_store(ts_vals: list[int], snap_spot_val: float) -> Any:
        n = len(ts_vals)
        return core.RustCsrChainStore.from_buffers(
            np.array(ts_vals, dtype=np.int64).tobytes(),
            np.arange(n + 1, dtype=np.int64).tobytes(),
            np.full(n, snap_spot_val, dtype=np.float64).tobytes(),
            np.full(n, exp_ord, dtype=np.int32).tobytes(),
            np.full(n, 1, dtype=np.uint8).tobytes(),
            np.full(n, 100.0, dtype=np.float64).tobytes(),
            np.full(n, 2.0, dtype=np.float64).tobytes(),
            np.full(n, 2.2, dtype=np.float64).tobytes(),
            np.full(n, 2.1, dtype=np.float64).tobytes(),
            np.full(n, 0.25, dtype=np.float64).tobytes(),
            np.full(n, 0.05, dtype=np.float64).tobytes(),
            np.full(n, 1000, dtype=np.int32).tobytes(),
        )

    # Unsorted ts_ns must raise ValueError.
    with pytest.raises(ValueError):
        _make_store([ts2, ts1], 100.0)

    # Non-finite spots return VIX proxy cleanly without panicking.
    for bad_spot in (float("inf"), float("nan")):
        s_bad = _make_store([ts1], bad_spot)
        gex_bad = s_bad.compute_gex_at_ns(
            ts1,
            True,
            None,
            0,
            14,
            bad_spot,
            0,
            7,
            1,
            1.0,
            0.05,
            0.5,
            0.045,
            0.0,
            0.5,
            25.0,
            20.0,
            16.0,
        )
        assert gex_bad.used_vix_proxy is True
        assert gex_bad.regime == "NEGATIVE_GEX_PROXY"
        assert gex_bad.gamma_flip is None

    # Non-finite / non-positive gamma_flip_grid_step returns VIX proxy cleanly.
    s_ok = _make_store([ts1], 100.0)
    for bad_step in (float("inf"), float("nan"), 0.0, -0.5):
        gex_step = s_ok.compute_gex_at_ns(
            ts1,
            True,
            None,
            0,
            14,
            100.0,
            0,
            7,
            1,
            1.0,
            0.05,
            bad_step,
            0.045,
            0.0,
            0.5,
            14.0,
            20.0,
            16.0,
        )
        assert gex_step.used_vix_proxy is True
        assert gex_step.gamma_flip is None

    # ULP-stalled spot = 1e18 with grid_step = 0.5 terminates cleanly with gamma_flip=None.
    s_huge = _make_store([ts1], 1e18)
    gex_huge = s_huge.compute_gex_at_ns(
        ts1,
        True,
        None,
        0,
        14,
        1e18,
        0,
        7,
        1,
        1.0,
        0.05,
        0.5,
        0.045,
        0.0,
        0.5,
        None,
        20.0,
        16.0,
    )
    assert gex_huge.gamma_flip is None


# ---------------------------------------------------------------------------
# M7: Selection, Reject Reasons, Runner-Lock, Delta Compat & Zero get_chain()
# ---------------------------------------------------------------------------


def _assert_contract_equal(a: OptionContract, b: OptionContract, *, tol: float = 1e-12) -> None:
    assert a.as_of_et == b.as_of_et
    assert a.underlying == b.underlying
    assert math.isclose(a.spot_price, b.spot_price, rel_tol=0.0, abs_tol=tol)
    assert a.option_symbol == b.option_symbol
    assert a.expiration == b.expiration
    assert a.dte_calendar == b.dte_calendar
    assert math.isclose(a.dte_trading, b.dte_trading, rel_tol=0.0, abs_tol=tol)
    assert a.right == b.right
    assert math.isclose(a.strike, b.strike, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.bid, b.bid, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.ask, b.ask, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.mid, b.mid, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.iv, b.iv, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.delta, b.delta, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.gamma, b.gamma, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.theta, b.theta, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.vega, b.vega, rel_tol=0.0, abs_tol=tol)
    assert a.open_interest == b.open_interest
    assert a.volume == b.volume


def _assert_plan_equal(plan_rs: Any, plan_py: Any) -> None:
    if plan_py is None:
        assert plan_rs is None
        return
    assert plan_rs is not None
    assert plan_rs.execution_symbol == plan_py.execution_symbol
    assert plan_rs.dte_tier == plan_py.dte_tier
    assert plan_rs.dte_calendar == plan_py.dte_calendar
    assert plan_rs.dte_trading_sessions == plan_py.dte_trading_sessions
    assert plan_rs.intended_max_hold_minutes == plan_py.intended_max_hold_minutes
    assert math.isclose(
        plan_rs.entry_limit_price, plan_py.entry_limit_price, rel_tol=0.0, abs_tol=1e-12
    )
    assert math.isclose(
        plan_rs.max_risk_per_contract_usd,
        plan_py.max_risk_per_contract_usd,
        rel_tol=0.0,
        abs_tol=1e-12,
    )
    assert plan_rs.is_spread_substitution == plan_py.is_spread_substitution
    assert plan_rs.selection_reason == plan_py.selection_reason

    sr = plan_rs.position_spec
    sp = plan_py.position_spec
    assert sr.structure == sp.structure
    assert sr.direction == sp.direction
    assert sr.expiration == sp.expiration
    assert sr.long_strike == sp.long_strike
    assert sr.short_strike == sp.short_strike
    assert math.isclose(sr.entry_iv, sp.entry_iv, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(sr.entry_delta, sp.entry_delta, rel_tol=0.0, abs_tol=1e-12)
    assert len(sr.legs) == len(sp.legs)
    for lr, lp in zip(sr.legs, sp.legs, strict=True):
        assert lr.side == lp.side
        assert lr.ratio == lp.ratio
        _assert_contract_equal(lr.contract, lp.contract)


def test_m7_select_contract_and_reject_reasons_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ts = _ts("2025-06-02 10:00:00")
    exp1 = date(2025, 6, 3)  # 1 trading DTE
    exp2 = date(2025, 6, 4)  # 2 trading DTE
    exp5 = date(2025, 6, 9)  # 5 trading DTE
    exp10 = date(2025, 6, 16)  # 10 trading DTE (post-OPEX fallback)

    rows: list[dict[str, object]] = []
    spot = 500.0
    for exp in (exp1, exp2, exp5, exp10):
        t_y = max(years_to_expiry(ts, exp), 1e-4)
        for strike in [float(k) for k in range(485, 516)]:
            for right_val in ("C", "P"):
                right: OptionRight = right_val
                px = bs_price(spot, strike, t_y, 0.045, 0.25, right)
                g = bs_greeks(spot, strike, t_y, 0.045, 0.25, right)
                hs = max(0.02, 0.005 * px)
                bid = max(0.01, px - hs)
                ask = bid + 2.0 * hs
                rows.append(
                    _make_contract_row(
                        as_of_et=ts,
                        spot=spot,
                        expiration=exp,
                        right=right,
                        strike=strike,
                        bid=bid,
                        ask=ask,
                        mid=0.5 * (bid + ask),
                        iv=0.25,
                        delta=g.delta,
                        gamma=g.gamma,
                        theta=g.theta,
                        vega=g.vega,
                        oi=2000,
                        volume=400,
                    )
                )

    c_dir = tmp_path / "m7_chains"
    _write_chain_parquet(c_dir, "SPY", rows)
    hist_adapter = HistoricalChainFileAdapter(c_dir, enable_mmap_cache=True)
    synth_adapter = CausalSyntheticChainAdapter(
        risk_free_rate=0.045,
        dividend_yield=0.0,
        min_half_spread=0.01,
        spread_pct_of_mid=0.002,
    )

    opex_gate = CalendarGateState(
        as_of_et=ts,
        post_catalyst_observe_only=False,
        prohibit_overnight_0_2_dte=False,
        opex_pin_gate_active=True,
        min_allowed_expiration=exp5,
        active_reasons=("OPEX",),
    )
    opex_fallback_gate = CalendarGateState(
        as_of_et=ts,
        post_catalyst_observe_only=False,
        prohibit_overnight_0_2_dte=False,
        opex_pin_gate_active=True,
        min_allowed_expiration=exp10,
        active_reasons=("OPEX_FALLBACK",),
    )

    scenarios: list[
        tuple[
            str,
            Literal["CALL", "PUT"],
            InstitutionalOptionsConfig,
            CalendarGateState | None,
            float | None,
            float | None,
            float | None,
            float | None,
        ]
    ] = [
        (
            "long_put",
            "PUT",
            InstitutionalOptionsConfig(layer3=Layer3Config(default_dte_tier="1_2_DTE")),
            None,
            18.0,
            30.0,
            0.22,
            None,
        ),
        (
            "long_call",
            "CALL",
            InstitutionalOptionsConfig(layer3=Layer3Config(default_dte_tier="1_2_DTE")),
            None,
            18.0,
            30.0,
            0.22,
            None,
        ),
        (
            "high_iv_debit_t2",
            "CALL",
            InstitutionalOptionsConfig(
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    allow_high_iv_call_debit_spread=True,
                    high_vix_spread_threshold=20.0,
                    debit_spread_max_leg_spread_dollars=2.0,
                )
            ),
            None,
            26.0,
            80.0,
            0.30,
            504.2,
        ),
        (
            "debit_spread_fallback_true",
            "PUT",
            InstitutionalOptionsConfig(
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    allow_high_iv_put_debit_spread=True,
                    high_vix_spread_threshold=20.0,
                    debit_spread_max_leg_spread_dollars=0.01,
                    enforce_debit_spread_delta_band=True,
                    debit_spread_fallback_to_long_option=True,
                )
            ),
            None,
            28.0,
            85.0,
            0.30,
            None,
        ),
        (
            "debit_spread_fallback_false_liq_reject",
            "PUT",
            InstitutionalOptionsConfig(
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    allow_high_iv_put_debit_spread=True,
                    high_vix_spread_threshold=20.0,
                    debit_spread_max_leg_spread_dollars=0.01,
                    enforce_debit_spread_delta_band=True,
                    debit_spread_fallback_to_long_option=False,
                )
            ),
            None,
            28.0,
            85.0,
            0.30,
            None,
        ),
        (
            "credit_bull_put",
            "CALL",
            InstitutionalOptionsConfig(
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    call_structure_mode="BULL_PUT_CREDIT_SPREAD",
                    credit_dte_tier_override="3_5_DTE",
                    min_credit_dollars=0.05,
                    min_credit_to_width_ratio=0.01,
                    spread_width_min_dollars=1.0,
                    spread_width_max_dollars=5.0,
                )
            ),
            None,
            22.0,
            55.0,
            0.25,
            None,
        ),
        (
            "credit_high_iv_debit_low_iv",
            "CALL",
            InstitutionalOptionsConfig(
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    call_structure_mode="CREDIT_HIGH_IV_DEBIT_LOW_IV",
                    bull_credit_min_vix=25.0,
                    spread_width_min_dollars=1.0,
                    spread_width_max_dollars=5.0,
                )
            ),
            None,
            18.0,
            20.0,
            0.20,
            None,
        ),
        (
            "credit_high_iv_only_reject",
            "CALL",
            InstitutionalOptionsConfig(
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    call_structure_mode="CREDIT_HIGH_IV_ONLY",
                    bull_credit_min_vix=25.0,
                )
            ),
            None,
            18.0,
            20.0,
            0.20,
            None,
        ),
        (
            "opex_pin_roll",
            "PUT",
            InstitutionalOptionsConfig(layer3=Layer3Config(default_dte_tier="1_2_DTE")),
            opex_gate,
            18.0,
            30.0,
            0.25,
            None,
        ),
        (
            "opex_earliest_post_opex_fallback",
            "PUT",
            InstitutionalOptionsConfig(layer3=Layer3Config(default_dte_tier="1_2_DTE")),
            opex_fallback_gate,
            18.0,
            30.0,
            0.25,
            None,
        ),
        (
            "min_contract_iv_put_reject",
            "PUT",
            InstitutionalOptionsConfig(
                layer3=Layer3Config(default_dte_tier="1_2_DTE", min_contract_iv_put=0.40)
            ),
            None,
            18.0,
            30.0,
            0.25,
            None,
        ),
        (
            "credit_filter_reject",
            "CALL",
            InstitutionalOptionsConfig(
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    call_structure_mode="BULL_PUT_CREDIT_SPREAD",
                    credit_dte_tier_override="3_5_DTE",
                    min_credit_dollars=99.0,
                )
            ),
            None,
            22.0,
            55.0,
            0.25,
            None,
        ),
        (
            "spread_delta_band_missing_reject",
            "PUT",
            InstitutionalOptionsConfig(
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    allow_high_iv_put_debit_spread=True,
                    high_vix_spread_threshold=20.0,
                    debit_spread_put_long_delta=(0.95, 0.99),
                    enforce_debit_spread_delta_band=True,
                    debit_spread_fallback_to_long_option=False,
                )
            ),
            None,
            28.0,
            85.0,
            0.30,
            None,
        ),
        (
            "long_delta_band_missing_reject",
            "PUT",
            InstitutionalOptionsConfig(
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    contract_tiers={
                        **Layer3Config().contract_tiers,
                        "1_2_DTE": Layer3Config().contract_tiers["1_2_DTE"].__class__(
                            name="1_2_DTE",
                            dte_min=1,
                            dte_max=2,
                            put_delta_min=0.98,
                            put_delta_max=0.99,
                            call_delta_min=0.40,
                            call_delta_max=0.55,
                            max_hold_minutes_put=120,
                            max_hold_minutes_call=120,
                        ),
                    },
                )
            ),
            None,
            18.0,
            30.0,
            0.25,
            None,
        ),
        (
            "dte_tier_missing_reject",
            "PUT",
            InstitutionalOptionsConfig(
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    contract_tiers={
                        **Layer3Config().contract_tiers,
                        "1_2_DTE": Layer3Config().contract_tiers["1_2_DTE"].__class__(
                            name="1_2_DTE",
                            dte_min=12,
                            dte_max=13,
                            put_delta_min=0.35,
                            put_delta_max=0.55,
                            call_delta_min=0.40,
                            call_delta_max=0.55,
                            max_hold_minutes_put=120,
                            max_hold_minutes_call=120,
                        ),
                    },
                )
            ),
            None,
            18.0,
            30.0,
            0.25,
            None,
        ),
        (
            "liquidity_filter_reject",
            "PUT",
            InstitutionalOptionsConfig(
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    min_option_open_interest=999_999,
                )
            ),
            None,
            18.0,
            30.0,
            0.25,
            None,
        ),
    ]

    seen_rejects: set[str] = set()
    for name, direction, cfg, gate, vix_v, iv_r, atm_v, t2_v in scenarios:
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        h_rs, h_rs_reason = hist_adapter.select_option_contract_fast(
            "SPY",
            ts,
            spot,
            direction=direction,
            config=cfg,
            calendar_gate=gate,
            vix_value=vix_v,
            entry_iv_rank=iv_r,
            atm_iv=atm_v,
            target_t2=t2_v,
        )
        s_rs, s_rs_reason = synth_adapter.select_option_contract_fast(
            "SPY",
            ts,
            spot,
            direction=direction,
            config=cfg,
            causal_iv=0.22,
            calendar_gate=gate,
            vix_value=vix_v,
            entry_iv_rank=iv_r,
            atm_iv=atm_v,
            target_t2=t2_v,
        )

        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        h_py, h_py_reason = hist_adapter.select_option_contract_fast(
            "SPY",
            ts,
            spot,
            direction=direction,
            config=cfg,
            calendar_gate=gate,
            vix_value=vix_v,
            entry_iv_rank=iv_r,
            atm_iv=atm_v,
            target_t2=t2_v,
        )
        s_py, s_py_reason = synth_adapter.select_option_contract_fast(
            "SPY",
            ts,
            spot,
            direction=direction,
            config=cfg,
            causal_iv=0.22,
            calendar_gate=gate,
            vix_value=vix_v,
            entry_iv_rank=iv_r,
            atm_iv=atm_v,
            target_t2=t2_v,
        )
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

        assert h_rs_reason == h_py_reason, f"hist reason mismatch on {name}"
        assert s_rs_reason == s_py_reason, f"synth reason mismatch on {name}"
        _assert_plan_equal(h_rs, h_py)
        _assert_plan_equal(s_rs, s_py)
        if h_rs_reason:
            seen_rejects.add(h_rs_reason)

    # OPTION_CHAIN_EMPTY via empty historical adapter and min_dte > max_dte synthetic.
    empty_dir = tmp_path / "m7_empty"
    empty_dir.mkdir(parents=True, exist_ok=True)
    empty_hist = HistoricalChainFileAdapter(empty_dir, enable_mmap_cache=False)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    eh_rs, eh_rs_r = empty_hist.select_option_contract_fast(
        "SPY", ts, spot, direction="PUT", config=InstitutionalOptionsConfig()
    )
    es_rs, es_rs_r = synth_adapter.select_option_contract_fast(
        "SPY",
        ts,
        spot,
        direction="PUT",
        config=InstitutionalOptionsConfig(),
        min_dte=-5,
        max_dte=-1,
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    eh_py, eh_py_r = empty_hist.select_option_contract_fast(
        "SPY", ts, spot, direction="PUT", config=InstitutionalOptionsConfig()
    )
    es_py, es_py_r = synth_adapter.select_option_contract_fast(
        "SPY",
        ts,
        spot,
        direction="PUT",
        config=InstitutionalOptionsConfig(),
        min_dte=-5,
        max_dte=-1,
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert eh_rs is None and eh_py is None and eh_rs_r == eh_py_r == "OPTION_CHAIN_EMPTY"
    assert es_rs is None and es_py is None and es_rs_r == es_py_r == "OPTION_CHAIN_EMPTY"
    seen_rejects.add(eh_rs_r)

    expected_8_rejects = {
        "CREDIT_IV_BELOW_MIN",
        "OPTION_CHAIN_EMPTY",
        "OPTION_LIQUIDITY_FILTER",
        "OPTION_DTE_TIER_MISSING",
        "OPTION_CREDIT_SPREAD_FILTER",
        "OPTION_SPREAD_DELTA_BAND_MISSING",
        "OPTION_DELTA_BAND_MISSING",
        "CONTRACT_IV_BELOW_MIN_PUT",
    }
    assert expected_8_rejects.issubset(seen_rejects)


def test_m7_find_runner_lock_short_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ts = _ts("2025-06-02 10:30:00")
    exp = date(2025, 6, 4)
    spot = 500.0
    rows = [
        _make_contract_row(
            as_of_et=ts,
            spot=spot,
            expiration=exp,
            right="P",
            strike=500.0,
            bid=5.0,
            ask=5.2,
            iv=0.26,
            oi=3000,
        ),
        _make_contract_row(
            as_of_et=ts,
            spot=spot,
            expiration=exp,
            right="P",
            strike=495.0,
            bid=2.40,
            ask=2.55,
            iv=0.27,
            oi=3000,
        ),
        _make_contract_row(
            as_of_et=ts,
            spot=spot,
            expiration=exp,
            right="P",
            strike=490.0,
            bid=2.40,
            ask=2.55,
            iv=0.28,
            oi=3000,
        ),
    ]
    c_dir = tmp_path / "m7_rl"
    _write_chain_parquet(c_dir, "SPY", rows)
    hist_adapter = HistoricalChainFileAdapter(c_dir, enable_mmap_cache=True)
    synth_adapter = CausalSyntheticChainAdapter(
        risk_free_rate=0.045,
        dividend_yield=0.0,
        min_half_spread=0.01,
        spread_pct_of_mid=0.002,
    )
    risk_cfg = RiskLimitsConfig(
        runner_lock_put_gain_pct=0.50,
        runner_lock_min_width=2.0,
        runner_lock_max_width=15.0,
        runner_lock_min_open_interest=100,
        runner_lock_max_spread_dollars=1.0,
        runner_lock_max_spread_pct_of_mid=0.30,
    )
    pos_hit = OpenOptionPosition(
        trade_id="RL1",
        symbol="SPY",
        vehicle="SPY",
        direction="PUT",
        entry_timestamp_et=ts,
        dte_at_entry=2,
        right="P",
        long_strike=500.0,
        short_strike=None,
        expiration=exp,
        entry_fill_price=2.0,
        initial_contracts=2,
        remaining_contracts=1,
        chart_invalidation_level=505.0,
        t1_price=492.0,
        t2_price=488.0,
        entry_structure="long_option",
    )
    pos_low_gain = OpenOptionPosition(**{**asdict(pos_hit), "entry_fill_price": 4.0})
    pos_locked = OpenOptionPosition(**{**asdict(pos_hit), "runner_lock_active": True})
    pos_spread = OpenOptionPosition(**{**asdict(pos_hit), "short_strike": 495.0})

    for pos, mark_mid in (
        (pos_hit, 5.0),
        (pos_low_gain, 5.0),
        (pos_locked, 5.0),
        (pos_spread, 5.0),
    ):
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        h_rs, h_rs_iv = hist_adapter.find_runner_lock_short_fast(
            pos, current_long_mark=mark_mid, as_of_et=ts, spot_price=spot, config=risk_cfg
        )
        s_rs, s_rs_iv = synth_adapter.find_runner_lock_short_fast(
            pos,
            current_long_mark=mark_mid,
            as_of_et=ts,
            spot_price=spot,
            causal_iv=0.25,
            config=risk_cfg,
        )
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        h_py, h_py_iv = hist_adapter.find_runner_lock_short_fast(
            pos, current_long_mark=mark_mid, as_of_et=ts, spot_price=spot, config=risk_cfg
        )
        s_py, s_py_iv = synth_adapter.find_runner_lock_short_fast(
            pos,
            current_long_mark=mark_mid,
            as_of_et=ts,
            spot_price=spot,
            causal_iv=0.25,
            config=risk_cfg,
        )
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        assert h_rs == h_py and h_rs_iv == h_py_iv
        assert s_rs == s_py and s_rs_iv == s_py_iv

    # Verify tie-break matches Python evaluate_free_spread_runner_lock (495 wins over 490).
    snap_h = hist_adapter.get_chain("SPY", ts, spot, min_dte=0, max_dte=14)
    ref_order = evaluate_free_spread_runner_lock(
        pos_hit, current_long_mark=5.0, chain=snap_h, config=risk_cfg
    )
    rs_order, rs_iv = hist_adapter.find_runner_lock_short_fast(
        pos_hit, current_long_mark=5.0, as_of_et=ts, spot_price=spot, config=risk_cfg
    )
    assert rs_order == ref_order and rs_order is not None and rs_order.short_strike == 495.0
    assert rs_iv == 0.27


def test_m7_from_buffers_14_and_15_arg_compat(tmp_path: Path) -> None:
    core = get_rust_core()
    assert core is not None
    ts = _ts("2025-06-02 10:00:00")
    exp = date(2025, 6, 4)

    ts_arr = np.array([_timestamp_to_utc_ns(ts)], dtype=np.int64)
    indptr_arr = np.array([0, 1], dtype=np.int64)
    spot_arr = np.array([100.0], dtype=np.float64)
    exp_arr = np.array([exp.toordinal()], dtype=np.int32)
    is_call_arr = np.array([1], dtype=np.uint8)
    strike_arr = np.array([100.0], dtype=np.float64)
    bid_arr = np.array([2.0], dtype=np.float64)
    ask_arr = np.array([2.2], dtype=np.float64)
    mid_arr = np.array([2.1], dtype=np.float64)
    iv_arr = np.array([0.22], dtype=np.float64)
    gamma_arr = np.array([0.04], dtype=np.float64)
    oi_arr = np.array([1000], dtype=np.int32)
    delta_arr = np.array([0.48], dtype=np.float64)

    store_14 = core.RustCsrChainStore.from_buffers(
        ts_arr.tobytes(),
        indptr_arr.tobytes(),
        spot_arr.tobytes(),
        exp_arr.tobytes(),
        is_call_arr.tobytes(),
        strike_arr.tobytes(),
        bid_arr.tobytes(),
        ask_arr.tobytes(),
        mid_arr.tobytes(),
        iv_arr.tobytes(),
        gamma_arr.tobytes(),
        oi_arr.tobytes(),
        None,
        None,
    )
    assert store_14.has_delta() is False
    with pytest.raises(ValueError):
        store_14.select_contract_at_ns(
            int(ts_arr[0]),
            True,
            None,
            0,
            14,
            100.0,
            True,
            False,
            False,
            False,
            None,
            1,
            5,
            0.35,
            0.55,
            100,
            1.0,
            0.25,
            1.0,
            0.25,
            0.20,
            0.35,
            1.0,
            5.0,
            0.20,
            0.10,
            0.01,
            0.01,
            100,
            70.0,
            25.0,
            None,
            True,
            True,
            None,
            True,
            False,
            0.45,
            0.65,
            0.20,
            0.40,
            None,
            None,
            None,
            None,
            None,
        )

    store_15 = core.RustCsrChainStore.from_buffers(
        ts_arr.tobytes(),
        indptr_arr.tobytes(),
        spot_arr.tobytes(),
        exp_arr.tobytes(),
        is_call_arr.tobytes(),
        strike_arr.tobytes(),
        bid_arr.tobytes(),
        ask_arr.tobytes(),
        mid_arr.tobytes(),
        iv_arr.tobytes(),
        gamma_arr.tobytes(),
        oi_arr.tobytes(),
        None,
        None,
        delta_arr.tobytes(),
    )
    assert store_15.has_delta() is True

    # Verify adapter gracefully falls back to get_chain() when store lacks delta.
    c_dir = tmp_path / "m7_compat"
    _write_chain_parquet(
        c_dir,
        "SPY",
        [
            _make_contract_row(
                as_of_et=ts,
                spot=100.0,
                expiration=exp,
                right="C",
                strike=100.0,
                bid=2.0,
                ask=2.04,
                delta=0.60,
                oi=1000,
            )
        ],
    )
    class _SpyAdapterNoDelta(HistoricalChainFileAdapter):
        def __init__(self, data_dir: Path) -> None:
            super().__init__(data_dir, enable_mmap_cache=False)
            self.calls = 0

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
            self.calls += 1
            return super().get_chain(
                underlying,
                as_of_et,
                spot_price,
                causal_iv=causal_iv,
                min_dte=min_dte,
                max_dte=max_dte,
            )

    adapter = _SpyAdapterNoDelta(c_dir)
    col_store = adapter._get_store("SPY")
    col_store._rust_store = store_14
    plan, reason = adapter.select_option_contract_fast(
        "SPY",
        ts,
        100.0,
        direction="CALL",
        config=InstitutionalOptionsConfig(layer3=Layer3Config(default_dte_tier="1_2_DTE")),
    )
    assert adapter.calls == 1
    assert plan is not None and reason == ""


def _assert_records_close(rs_list: list[Any], py_list: list[Any], *, tol: float = 1e-9) -> None:
    assert len(rs_list) == len(py_list)
    for r_rec, p_rec in zip(rs_list, py_list, strict=True):
        rd = asdict(r_rec)
        pd_map = asdict(p_rec)
        assert rd.keys() == pd_map.keys()
        for k, rv in rd.items():
            pv = pd_map[k]
            if isinstance(rv, float) and isinstance(pv, float):
                if math.isfinite(rv) and math.isfinite(pv):
                    assert math.isclose(rv, pv, rel_tol=0.0, abs_tol=tol), (
                        f"field {k}: rs={rv!r} vs py={pv!r}"
                    )
                else:
                    assert (math.isnan(rv) and math.isnan(pv)) or rv == pv
            else:
                assert rv == pv, f"field {k}: rs={rv!r} vs py={pv!r}"


def _assert_equity_curve_close(
    rs_df: pd.DataFrame, py_df: pd.DataFrame, *, tol: float = 1e-9
) -> None:
    assert list(rs_df.columns) == list(py_df.columns)
    assert list(rs_df.index) == list(py_df.index)
    for col in rs_df.columns:
        rs_s = rs_df[col]
        py_s = py_df[col]
        if pd.api.types.is_numeric_dtype(rs_s.dtype):
            np.testing.assert_allclose(
                rs_s.to_numpy(dtype=float),
                py_s.to_numpy(dtype=float),
                rtol=0.0,
                atol=tol,
                equal_nan=True,
            )
        else:
            assert rs_s.equals(py_s)


def test_m7_zero_get_chain_calls_and_custom_port_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    days = _weekday_dates(date(2025, 5, 5), 14)
    trig = days[-2]
    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(days, trigger_days=(trig,))
    # Extend last-day drop sharply so RUNNER_LOCK activates and position flattens cleanly.
    for d_i in (trig, days[-1]):
        for hh, mm, drop in (
            (10, 20, 6.0),
            (10, 25, 10.0),
            (10, 30, 14.0),
            (10, 35, 16.0),
            (10, 40, 16.5),
        ):
            ts_k = to_et_timestamp(datetime.combine(d_i, time(hh, mm, 0)))
            if ts_k in bars_5m["SPY"].index:
                px = 600.0 - drop
                bars_5m["SPY"].loc[ts_k, ["open", "high", "low", "close"]] = [
                    px + 0.1,
                    px + 0.2,
                    px - 0.2,
                    px,
                ]
    spy_1m = _expand_5m_to_1m(bars_5m["SPY"])
    chain_rows = _build_synthetic_chain_rows_for_days(days, bars_5m["SPY"])
    # Add outer put strikes on trigger day close bars to make RUNNER_LOCK feasible.
    exp_t = trig + timedelta(days=1)
    if exp_t.weekday() >= 5:
        exp_t = exp_t + timedelta(days=(7 - exp_t.weekday()))
    for hh, mm in ((10, 25), (10, 30), (10, 35), (10, 40)):
        ts_rl = to_et_timestamp(datetime.combine(trig, time(hh, mm, 0)))
        if ts_rl not in bars_5m["SPY"].index:
            continue
        spot_rl = float(cast(Any, bars_5m["SPY"].loc[ts_rl, "close"]))
        for k in range(580, 608):
            chain_rows.append(
                _make_contract_row(
                    as_of_et=ts_rl,
                    spot=spot_rl,
                    expiration=exp_t,
                    right="P",
                    strike=float(k),
                    bid=max(0.05, float(k) - spot_rl),
                    ask=max(0.10, float(k) - spot_rl + 0.10),
                    iv=0.22,
                    delta=-0.50,
                    oi=3000,
                )
            )
    c_dir = tmp_path / "m7_replay_chains"
    _write_chain_parquet(c_dir, "SPY", chain_rows)

    cfg = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="1_2_DTE"),
        risk=RiskLimitsConfig(
            put_hard_premium_stop_pct=-0.45,
            runner_lock_put_gain_pct=0.25,
            runner_lock_min_width=2.0,
            runner_lock_max_width=15.0,
            runner_lock_min_open_interest=50,
            runner_lock_max_spread_dollars=2.0,
            runner_lock_max_spread_pct_of_mid=0.50,
        ),
    )

    class _SpyHistAdapter(HistoricalChainFileAdapter):
        def __init__(self, data_dir: Path) -> None:
            super().__init__(data_dir, enable_mmap_cache=True)
            self.get_chain_calls = 0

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
            self.get_chain_calls += 1
            return super().get_chain(
                underlying,
                as_of_et,
                spot_price,
                causal_iv=causal_iv,
                min_dte=min_dte,
                max_dte=max_dte,
            )

    class _SpySynthAdapter(CausalSyntheticChainAdapter):
        def __init__(self) -> None:
            super().__init__(
                risk_free_rate=cfg.layer1.risk_free_rate,
                dividend_yield=cfg.layer1.dividend_yield,
                min_half_spread=0.01,
                spread_pct_of_mid=0.002,
            )
            self.get_chain_calls = 0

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
            self.get_chain_calls += 1
            return super().get_chain(
                underlying,
                as_of_et,
                spot_price,
                causal_iv=causal_iv,
                min_dte=min_dte,
                max_dte=max_dte,
            )

    class _CustomPortMock:
        def __init__(self, inner: CausalSyntheticChainAdapter) -> None:
            self._inner = inner
            self.get_chain_calls = 0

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
            self.get_chain_calls += 1
            return self._inner.get_chain(
                underlying,
                as_of_et,
                spot_price,
                causal_iv=causal_iv,
                min_dte=min_dte,
                max_dte=max_dte,
            )

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    spy_h_rs = _SpyHistAdapter(c_dir)
    res_h_rs = InstitutionalShortDteRunner(cfg, chain_port=spy_h_rs).run(
        bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=vix_5m, tick_1m=tick_1m
    )
    assert spy_h_rs.get_chain_calls == 0
    assert len(res_h_rs.portfolio.trades) >= 1

    spy_s_rs = _SpySynthAdapter()
    res_s_rs = InstitutionalShortDteRunner(cfg, chain_port=spy_s_rs).run(
        bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=vix_5m, tick_1m=tick_1m
    )
    assert spy_s_rs.get_chain_calls == 0
    assert len(res_s_rs.portfolio.trades) >= 1

    custom_port = _CustomPortMock(
        CausalSyntheticChainAdapter(
            risk_free_rate=cfg.layer1.risk_free_rate,
            dividend_yield=cfg.layer1.dividend_yield,
            min_half_spread=0.01,
            spread_pct_of_mid=0.002,
        )
    )
    res_custom = InstitutionalShortDteRunner(cfg, chain_port=custom_port).run(
        bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=vix_5m, tick_1m=tick_1m
    )
    assert custom_port.get_chain_calls > 0
    assert res_custom.portfolio.trades == res_s_rs.portfolio.trades

    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    res_h_py = InstitutionalShortDteRunner(
        cfg, chain_port=HistoricalChainFileAdapter(c_dir, enable_mmap_cache=True)
    ).run(bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=vix_5m, tick_1m=tick_1m)
    res_s_py = InstitutionalShortDteRunner(
        cfg,
        chain_port=CausalSyntheticChainAdapter(
            risk_free_rate=cfg.layer1.risk_free_rate,
            dividend_yield=cfg.layer1.dividend_yield,
            min_half_spread=0.01,
            spread_pct_of_mid=0.002,
        ),
    ).run(bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=vix_5m, tick_1m=tick_1m)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

    assert res_h_rs.portfolio.trades == res_h_py.portfolio.trades
    assert res_h_rs.telemetry_records == res_h_py.telemetry_records
    assert res_h_rs.portfolio.equity_curve.equals(res_h_py.portfolio.equity_curve)

    _assert_records_close(res_s_rs.portfolio.trades, res_s_py.portfolio.trades)
    _assert_records_close(res_s_rs.telemetry_records, res_s_py.telemetry_records)
    _assert_equity_curve_close(res_s_rs.portfolio.equity_curve, res_s_py.portfolio.equity_curve)


# ---------------------------------------------------------------------------
# M8: CausalSyntheticChainAdapter Parity, Rounding, 1m Window & Hide-the-Future
# ---------------------------------------------------------------------------


def test_m8_synthetic_get_chain_and_ties_to_even_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = get_rust_core()
    assert core is not None
    ts = _ts("2025-06-02 10:15:00")
    adapter = CausalSyntheticChainAdapter(
        risk_free_rate=0.045,
        dividend_yield=0.012,
        min_half_spread=0.01,
        spread_pct_of_mid=0.003,
        dte_grid=(0, 1, 2, 3, 5, 7),
        num_strikes_each_side=8,
    )

    for spot in (15.25, 25.25, 100.5, 200.5, 498.75, 502.5, 507.5):
        py_step = strike_increment(spot)
        assert core.strike_increment(spot) == py_step
        assert core.round_strike_default(spot, py_step) == round_strike(
            spot, spot, increment=py_step
        )
        exp_d = date(2025, 6, 6)
        assert core.add_trading_days(date(2025, 6, 2).toordinal(), 4) == add_trading_days(
            date(2025, 6, 2), 4
        ).toordinal()
        assert (
            core.format_occ_symbol("spy", exp_d.toordinal(), True, spot)
            == f"SPY   {exp_d:%y%m%d}C{int(round(spot * 1000.0)):08d}"
        )

        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        assert adapter._get_rust_gen() is not None
        snap_rs = adapter.get_chain("SPY", ts, spot, causal_iv=0.23, min_dte=0, max_dte=14)
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        assert adapter._get_rust_gen() is None
        snap_py = adapter.get_chain("SPY", ts, spot, causal_iv=0.23, min_dte=0, max_dte=14)
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

        assert snap_rs.as_of_et == snap_py.as_of_et
        assert snap_rs.underlying == snap_py.underlying
        assert snap_rs.spot_price == snap_py.spot_price
        assert len(snap_rs.contracts) == len(snap_py.contracts)
        for cr, cp in zip(snap_rs.contracts, snap_py.contracts, strict=True):
            _assert_contract_equal(cr, cp, tol=1e-12)


def test_m8_synthetic_1m_window_and_aged_4dte_miss_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = CausalSyntheticChainAdapter(
        risk_free_rate=0.045,
        dividend_yield=0.0,
        min_half_spread=0.01,
        spread_pct_of_mid=0.002,
        dte_grid=(0, 1, 2, 3, 5, 7),
    )
    base_ts = _ts("2025-06-02 10:00:00")
    ts_list = [cast(pd.Timestamp, base_ts + pd.Timedelta(minutes=i)) for i in range(6)]
    ns_list = [_timestamp_to_utc_ns(t) for t in ts_list]
    spots = [500.0, 499.2, 498.5, 501.1, 502.4, 500.0]

    # 4 trading DTE is absent from dte_grid=(0, 1, 2, 3, 5, 7).
    exp_4dte = date(2025, 6, 6)
    exp_2dte = date(2025, 6, 4)

    m8_cases: tuple[tuple[OptionRight, float, float | None, bool], ...] = (
        ("P", 500.0, None, False),
        ("C", 500.0, 505.0, False),
        ("P", 495.0, 500.0, True),
    )
    for exp in (exp_2dte, exp_4dte):
        for opt_r, l_k, s_k, is_cr in m8_cases:
            monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
            win_rs = adapter.mark_position_1m_window_fast(
                "SPY",
                ts_list,
                ns_list,
                spots,
                right=opt_r,
                expiration=exp,
                long_strike=l_k,
                short_strike=s_k,
                is_credit_spread=is_cr,
                causal_iv=0.22,
            )
            dir_rs = adapter.mark_position_direct_fast(
                "SPY",
                base_ts,
                right=opt_r,
                expiration=exp,
                long_strike=l_k,
                short_strike=s_k,
                is_credit_spread=is_cr,
                spot_price=500.0,
                causal_iv=0.22,
            )
            mc_rs = adapter.mark_position_fast(
                "SPY",
                base_ts,
                right=opt_r,
                expiration=exp,
                long_strike=l_k,
                short_strike=s_k,
                is_credit_spread=is_cr,
                spot_price=500.0,
                causal_iv=0.22,
                entry_iv=0.26,
                short_entry_iv=0.24,
                use_calendar_time=False,
                min_dte=0,
                max_dte=14,
            )

            monkeypatch.setenv("RTH_DISABLE_RUST", "1")
            win_py = adapter.mark_position_1m_window_fast(
                "SPY",
                ts_list,
                ns_list,
                spots,
                right=opt_r,
                expiration=exp,
                long_strike=l_k,
                short_strike=s_k,
                is_credit_spread=is_cr,
                causal_iv=0.22,
            )
            dir_py = adapter.mark_position_direct_fast(
                "SPY",
                base_ts,
                right=opt_r,
                expiration=exp,
                long_strike=l_k,
                short_strike=s_k,
                is_credit_spread=is_cr,
                spot_price=500.0,
                causal_iv=0.22,
            )
            mc_py = adapter.mark_position_fast(
                "SPY",
                base_ts,
                right=opt_r,
                expiration=exp,
                long_strike=l_k,
                short_strike=s_k,
                is_credit_spread=is_cr,
                spot_price=500.0,
                causal_iv=0.22,
                entry_iv=0.26,
                short_entry_iv=0.24,
                use_calendar_time=False,
                min_dte=0,
                max_dte=14,
            )
            monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

            assert len(win_rs) == len(win_py)
            for wr, wp in zip(win_rs, win_py, strict=True):
                assert wr[0] == wp[0]
                for idx_v in (1, 2, 3):
                    assert math.isclose(wr[idx_v], wp[idx_v], rel_tol=0.0, abs_tol=1e-12)
            for idx_v in (0, 1, 2):
                assert math.isclose(dir_rs[idx_v], dir_py[idx_v], rel_tol=0.0, abs_tol=1e-12)
            assert mc_rs[3] == mc_py[3]
            assert mc_rs[6] == mc_py[6]
            if exp == exp_4dte:
                assert mc_rs[3] is False
                assert mc_rs[6] is False
            for idx_v in (0, 1, 2, 4, 5, 7, 8):
                assert math.isclose(mc_rs[idx_v], mc_py[idx_v], rel_tol=0.0, abs_tol=1e-12)


def test_m8_synthetic_20session_multisymbol_and_hide_future(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    days = _weekday_dates(date(2025, 4, 7), 20)
    trig1, trig2 = days[12], days[15]
    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(days, trigger_days=(trig1, trig2))
    bars_1m = {
        "SPY": _expand_5m_to_1m(bars_5m["SPY"]),
        "QQQ": _expand_5m_to_1m(bars_5m["QQQ"]),
    }

    cfg = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY", "QQQ"),
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="1_2_DTE"),
        risk=RiskLimitsConfig(put_hard_premium_stop_pct=-0.35),
    )

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    res_rs = InstitutionalShortDteRunner(
        cfg,
        chain_port=CausalSyntheticChainAdapter(
            risk_free_rate=cfg.layer1.risk_free_rate,
            dividend_yield=cfg.layer1.dividend_yield,
            min_half_spread=0.01,
            spread_pct_of_mid=0.002,
        ),
    ).run(bars_5m, bars_1m_by_symbol=bars_1m, vix_5m=vix_5m, tick_1m=tick_1m)

    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    res_py = InstitutionalShortDteRunner(
        cfg,
        chain_port=CausalSyntheticChainAdapter(
            risk_free_rate=cfg.layer1.risk_free_rate,
            dividend_yield=cfg.layer1.dividend_yield,
            min_half_spread=0.01,
            spread_pct_of_mid=0.002,
        ),
    ).run(bars_5m, bars_1m_by_symbol=bars_1m, vix_5m=vix_5m, tick_1m=tick_1m)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

    assert len(res_rs.portfolio.trades) >= 1
    _assert_records_close(res_rs.portfolio.trades, res_py.portfolio.trades)
    assert res_rs.portfolio.rejected_trades == res_py.portfolio.rejected_trades
    _assert_records_close(res_rs.telemetry_records, res_py.telemetry_records)
    _assert_equity_curve_close(res_rs.portfolio.equity_curve, res_py.portfolio.equity_curve)

    # Hide-the-Future 0-ULP invariance: mutate bars strictly after cutoff date.
    cutoff_date = days[14]
    mut_5m = {k: v.copy() for k, v in bars_5m.items()}
    mut_1m = {k: v.copy() for k, v in bars_1m.items()}
    mut_vix = vix_5m.copy()
    mut_tick = tick_1m.copy()
    for df_m in (*mut_5m.values(), *mut_1m.values()):
        fut = pd.DatetimeIndex(df_m.index).date > cutoff_date
        df_m.loc[fut, ["open", "high", "low", "close"]] = df_m.loc[
            fut, ["open", "high", "low", "close"]
        ] * 1.9
    fut_v = pd.DatetimeIndex(mut_vix.index).date > cutoff_date
    mut_vix.loc[fut_v, ["open", "high", "low", "close"]] = 55.0
    fut_t = pd.DatetimeIndex(mut_tick.index).date > cutoff_date
    mut_tick.loc[fut_t, ["open", "high", "low", "close"]] = -950.0

    cfg_cut = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY", "QQQ"),
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="1_2_DTE"),
        risk=RiskLimitsConfig(put_hard_premium_stop_pct=-0.35),
    )
    res_orig_cut = InstitutionalShortDteRunner(
        cfg_cut,
        chain_port=CausalSyntheticChainAdapter(
            risk_free_rate=cfg_cut.layer1.risk_free_rate,
            dividend_yield=cfg_cut.layer1.dividend_yield,
            min_half_spread=0.01,
            spread_pct_of_mid=0.002,
        ),
    ).run(
        bars_5m,
        bars_1m_by_symbol=bars_1m,
        vix_5m=vix_5m,
        tick_1m=tick_1m,
        end_date=cutoff_date.isoformat(),
    )
    res_mut_cut = InstitutionalShortDteRunner(
        cfg_cut,
        chain_port=CausalSyntheticChainAdapter(
            risk_free_rate=cfg_cut.layer1.risk_free_rate,
            dividend_yield=cfg_cut.layer1.dividend_yield,
            min_half_spread=0.01,
            spread_pct_of_mid=0.002,
        ),
    ).run(
        mut_5m,
        bars_1m_by_symbol=mut_1m,
        vix_5m=mut_vix,
        tick_1m=mut_tick,
        end_date=cutoff_date.isoformat(),
    )
    assert res_orig_cut.portfolio.trades == res_mut_cut.portfolio.trades
    assert res_orig_cut.telemetry_records == res_mut_cut.telemetry_records
    assert res_orig_cut.portfolio.equity_curve.equals(res_mut_cut.portfolio.equity_curve)


# ---------------------------------------------------------------------------
# Phase 2A Closure: P2A-LOW-01, P2A-LOW-02, P2A-LOW-03
# ---------------------------------------------------------------------------


def test_p2a_low_01_invalid_spot_raises_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    core = get_rust_core()
    assert core is not None
    gen = core.RustSyntheticChainGenerator(
        1.15, 0.045, 0.012, 0.01, 0.002, 0.25, 0.05, 1.50, [0, 1, 2, 3, 5, 7], 8
    )
    adapter = CausalSyntheticChainAdapter(
        risk_free_rate=0.045,
        dividend_yield=0.012,
        min_half_spread=0.01,
        spread_pct_of_mid=0.002,
    )
    ts = _ts("2025-06-02 10:00:00")
    ns = _timestamp_to_utc_ns(ts)
    exp = date(2025, 6, 4)

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    for bad_spot in (0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            gen.mark_position_at_ns(
                ns, True, exp.toordinal(), 500.0, None, False, bad_spot, 0.22
            )
        with pytest.raises(ValueError):
            adapter.mark_position_fast(
                "SPY",
                ts,
                right="C",
                expiration=exp,
                long_strike=500.0,
                short_strike=None,
                is_credit_spread=False,
                spot_price=bad_spot,
                causal_iv=0.22,
                entry_iv=0.22,
                short_entry_iv=None,
                use_calendar_time=False,
                min_dte=0,
                max_dte=14,
            )
        with pytest.raises(ValueError):
            adapter.mark_position_1m_window_fast(
                "SPY",
                [ts],
                [ns],
                [bad_spot],
                right="C",
                expiration=exp,
                long_strike=500.0,
                short_strike=None,
                is_credit_spread=False,
                causal_iv=0.22,
            )


def test_p2a_low_02_overnight_missing_quote_gates_bs_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    days = _weekday_dates(date(2025, 5, 5), 14)
    day1 = days[-2]
    day2 = days[-1]
    exp_d = day2 + timedelta(days=3)
    if exp_d.weekday() >= 5:
        exp_d = exp_d + timedelta(days=(7 - exp_d.weekday()))

    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(days, trigger_days=(day1,))
    # Keep Day 1 close mild so the trade enters on Day 1 and holds overnight into Day 2.
    spy_5m = bars_5m["SPY"]
    d1_late = to_et_timestamp(datetime.combine(day1, time(9, 50, 0)))
    for hh, mm in ((9, 50), (9, 55), (10, 0), (10, 5), (10, 10), (10, 15)):
        ts_k = to_et_timestamp(datetime.combine(day1, time(hh, mm, 0)))
        spy_5m.loc[ts_k, ["open", "high", "low", "close"]] = [599.9, 600.1, 599.7, 599.9]
    assert d1_late in spy_5m.index

    spy_1m = _expand_5m_to_1m(spy_5m)
    # Inject a violent Day-2 09:32 ET adverse spike up that would trigger PUT hard stop
    # if BS fallback ran without a same-session Day-2 historical chain quote.
    wick_ts = to_et_timestamp(datetime.combine(day2, time(9, 32, 0)))
    spy_1m.loc[wick_ts, ["open", "high", "low", "close"]] = [600.0, 640.0, 599.8, 600.0]

    # Build chain rows for all days, but on Day 2 omit quotes before 09:35 ET.
    raw_rows = _build_synthetic_chain_rows_for_days(days, spy_5m, iv=0.22)
    filtered_rows: list[dict[str, object]] = []
    for row in raw_rows:
        r_ts = cast(pd.Timestamp, row["as_of_et"])
        if r_ts.date() == day2 and r_ts.time() < time(9, 35, 0):
            continue
        filtered_rows.append(row)
    # Ensure Day 1 has an explicit 3-5 DTE contract so it can stay open overnight.
    for t_s in (time(9, 45, 0), time(9, 50, 0), time(9, 55, 0), time(10, 0, 0), time(15, 45, 0)):
        ts_d1 = to_et_timestamp(datetime.combine(day1, t_s))
        t_y = max(years_to_expiry(ts_d1, exp_d), 1e-4)
        for strike in range(594, 607):
            for right_v in ("C", "P"):
                right_t: OptionRight = right_v
                px = bs_price(600.0, float(strike), t_y, 0.045, 0.22, right_t)
                g = bs_greeks(600.0, float(strike), t_y, 0.045, 0.22, right_t)
                hs = 0.02
                bid = max(0.01, px - hs)
                ask = bid + 2.0 * hs
                filtered_rows.append(
                    _make_contract_row(
                        as_of_et=ts_d1,
                        spot=600.0,
                        expiration=exp_d,
                        right=right_t,
                        strike=float(strike),
                        bid=bid,
                        ask=ask,
                        mid=0.5 * (bid + ask),
                        iv=0.22,
                        delta=g.delta,
                        gamma=g.gamma,
                        theta=g.theta,
                        vega=g.vega,
                        oi=2000,
                        volume=500,
                    )
                )
    # Add Day 2 09:35 ET quote so position gets marked once Day 2 quotes arrive.
    ts_d2_0935 = to_et_timestamp(datetime.combine(day2, time(9, 35, 0)))
    t_y2 = max(years_to_expiry(ts_d2_0935, exp_d), 1e-4)
    for strike in range(594, 607):
        for right_v in ("C", "P"):
            right_t = right_v
            px = bs_price(600.0, float(strike), t_y2, 0.045, 0.22, right_t)
            g = bs_greeks(600.0, float(strike), t_y2, 0.045, 0.22, right_t)
            hs = max(0.01, 0.005 * px)
            bid = max(0.01, px - hs)
            ask = bid + 2.0 * hs
            filtered_rows.append(
                _make_contract_row(
                    as_of_et=ts_d2_0935,
                    spot=600.0,
                    expiration=exp_d,
                    right=right_t,
                    strike=float(strike),
                    bid=bid,
                    ask=ask,
                    mid=0.5 * (bid + ask),
                    iv=0.22,
                    delta=g.delta,
                    gamma=g.gamma,
                    theta=g.theta,
                    vega=g.vega,
                    oi=2000,
                    volume=500,
                )
            )

    c_dir = tmp_path / "p2a_low_02_chains"
    _write_chain_parquet(c_dir, "SPY", filtered_rows)

    cfg = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="3_5_DTE"),
        risk=RiskLimitsConfig(
            put_hard_premium_stop_pct=-0.35,
            eod_unlocked_flatten_mode="OFF",
        ),
    )

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    res_rs = InstitutionalShortDteRunner(
        cfg,
        chain_port=HistoricalChainFileAdapter(
            c_dir, enable_mmap_cache=True, same_session_only=True
        ),
    ).run(bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=vix_5m, tick_1m=tick_1m)

    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    res_py = InstitutionalShortDteRunner(
        cfg,
        chain_port=HistoricalChainFileAdapter(
            c_dir, enable_mmap_cache=True, same_session_only=True
        ),
    ).run(bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=vix_5m, tick_1m=tick_1m)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

    assert len(res_rs.portfolio.trades) >= 1
    assert res_rs.portfolio.trades == res_py.portfolio.trades
    assert res_rs.telemetry_records == res_py.telemetry_records
    # None of the trades should be stopped out at Day-2 09:32 ET / 09:33 ET wick.
    wick_close = cast(pd.Timestamp, wick_ts + pd.Timedelta(minutes=1))
    for tr in res_rs.portfolio.trades:
        assert to_et_timestamp(tr.exit_time) != wick_close
        assert to_et_timestamp(tr.exit_time) != wick_ts


def test_p2a_low_03_non_finite_and_crossed_quotes_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = get_rust_core()
    assert core is not None
    ts = _ts("2025-06-02 10:00:00")
    exp = date(2025, 6, 4)
    cfg = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(),
        layer2=Layer2Config(),
        layer3=Layer3Config(default_dte_tier="1_2_DTE"),
        risk=RiskLimitsConfig(),
    )

    bad_quotes = (
        (float("inf"), float("inf"), 1.0),
        (float("nan"), 1.2, 1.0),
        (-0.10, 1.0, 0.45),
        (1.50, 1.20, 1.35),
    )
    for bid_v, ask_v, mid_v in bad_quotes:
        store = core.RustCsrChainStore.from_buffers(
            np.array([_timestamp_to_utc_ns(ts)], dtype=np.int64).tobytes(),
            np.array([0, 1], dtype=np.int64).tobytes(),
            np.array([100.0], dtype=np.float64).tobytes(),
            np.array([exp.toordinal()], dtype=np.int32).tobytes(),
            np.array([1], dtype=np.uint8).tobytes(),
            np.array([100.0], dtype=np.float64).tobytes(),
            np.array([bid_v], dtype=np.float64).tobytes(),
            np.array([ask_v], dtype=np.float64).tobytes(),
            np.array([mid_v], dtype=np.float64).tobytes(),
            np.array([0.22], dtype=np.float64).tobytes(),
            np.array([0.04], dtype=np.float64).tobytes(),
            np.array([2000], dtype=np.int32).tobytes(),
            delta=np.array([0.45], dtype=np.float64).tobytes(),
        )
        tier_cfg = cfg.layer3.contract_tiers["1_2_DTE"]
        sel_rs = store.select_contract_at_ns(
            _timestamp_to_utc_ns(ts),
            True,
            None,
            0,
            14,
            100.0,
            True,
            False,
            False,
            False,
            None,
            tier_cfg.dte_min,
            tier_cfg.dte_max,
            tier_cfg.call_delta_min,
            tier_cfg.call_delta_max,
            cfg.layer3.min_option_open_interest,
            cfg.layer3.max_option_spread_dollars,
            cfg.layer3.max_option_spread_pct_of_mid,
            cfg.layer3.credit_spread_max_leg_spread_dollars,
            cfg.layer3.credit_spread_max_leg_spread_pct_of_mid,
            cfg.layer3.credit_spread_put_short_delta[0],
            cfg.layer3.credit_spread_put_short_delta[1],
            cfg.layer3.spread_width_min_dollars,
            cfg.layer3.spread_width_max_dollars,
            cfg.layer3.min_credit_dollars,
            cfg.layer3.min_credit_to_width_ratio,
            cfg.risk.option_tick_size,
            cfg.risk.entry_limit_mid_offset,
            cfg.risk.contract_multiplier,
            cfg.layer3.high_iv_rank_threshold,
            cfg.layer3.high_vix_spread_threshold,
            cfg.layer3.high_atm_iv_spread_threshold,
            cfg.layer3.allow_high_iv_call_debit_spread,
            cfg.layer3.allow_high_iv_put_debit_spread,
            cfg.layer3.debit_spread_max_leg_spread_dollars,
            cfg.layer3.enforce_debit_spread_delta_band,
            cfg.layer3.debit_spread_fallback_to_long_option,
            cfg.layer3.debit_spread_call_long_delta[0],
            cfg.layer3.debit_spread_call_long_delta[1],
            cfg.layer3.debit_spread_call_short_delta[0],
            cfg.layer3.debit_spread_call_short_delta[1],
            cfg.layer3.min_contract_iv_put,
            None,
            None,
            None,
            None,
        )
        assert sel_rs.accepted is False
        assert sel_rs.reject_reason == "OPTION_LIQUIDITY_FILTER"

        snap = OptionChainSnapshot(
            as_of_et=ts,
            underlying="SPY",
            spot_price=100.0,
            contracts=(
                _make_contract_obj(
                    as_of_et=ts,
                    underlying="SPY",
                    spot=100.0,
                    expiration=exp,
                    right="C",
                    strike=100.0,
                    bid=bid_v,
                    ask=ask_v,
                    mid=mid_v,
                    oi=2000,
                ),
            ),
        )
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        plan_py, reason_py = select_option_contract_with_reason(
            symbol="SPY",
            direction="CALL",
            chain=snap,
            config=cfg,
        )
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        assert plan_py is None
        assert reason_py == "OPTION_LIQUIDITY_FILTER"


# ---------------------------------------------------------------------------
# M9: RustCalendarGateIndex Parity (DST, NFP/CPI, FOMC, Weekend, OpEx)
# ---------------------------------------------------------------------------


def test_m9_calendar_gate_index_dst_catalyst_and_opex_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalysts = (
        MacroCatalyst(
            timestamp_et="2024-03-11 08:30:00", name="CPI_SPRING", block_overnight_holds=True
        ),
        MacroCatalyst(
            timestamp_et="2024-11-04 08:30:00", name="NFP_FALL", block_overnight_holds=True
        ),
        MacroCatalyst(
            timestamp_et="2025-03-10 08:30:00", name="CPI_25S", block_overnight_holds=True
        ),
        MacroCatalyst(
            timestamp_et="2025-11-03 08:30:00", name="NFP_25F", block_overnight_holds=True
        ),
        MacroCatalyst(
            timestamp_et="2026-03-09 08:30:00", name="CPI_26S", block_overnight_holds=True
        ),
        MacroCatalyst(
            timestamp_et="2026-11-02 08:30:00", name="NFP_26F", block_overnight_holds=True
        ),
        MacroCatalyst(
            timestamp_et="2025-06-18 14:00:00", name="FOMC_1400", block_overnight_holds=False
        ),
        MacroCatalyst(
            timestamp_et="2025-06-16 08:30:00", name="MON_NFP", block_overnight_holds=True
        ),
    )
    cfg = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        macro_catalysts_et=catalysts,
        opex_dates=("2025-06-20", "2024-03-15", "2026-11-20"),
    )

    probes: tuple[pd.Timestamp, ...] = (
        # DST spring-forward / fall-back Sundays (via UTC to avoid ambiguous naive local times)
        _ts("2024-03-10 01:59:59"),
        _ts("2024-03-10 03:00:00"),
        _ts("2024-03-11 09:44:59"),
        _ts("2024-03-11 09:45:00"),
        cast(pd.Timestamp, pd.Timestamp("2024-11-03 05:30:00", tz="UTC").tz_convert(ET_TZ)),
        cast(pd.Timestamp, pd.Timestamp("2024-11-03 06:30:00", tz="UTC").tz_convert(ET_TZ)),
        _ts("2024-11-04 09:44:59"),
        _ts("2024-11-04 09:45:00"),
        _ts("2025-03-09 03:05:00"),
        _ts("2025-03-10 09:44:59"),
        _ts("2025-03-10 09:45:00"),
        cast(pd.Timestamp, pd.Timestamp("2025-11-02 05:45:00", tz="UTC").tz_convert(ET_TZ)),
        cast(pd.Timestamp, pd.Timestamp("2025-11-02 06:45:00", tz="UTC").tz_convert(ET_TZ)),
        _ts("2025-11-03 09:44:59"),
        _ts("2025-11-03 09:45:00"),
        _ts("2026-03-08 03:15:00"),
        _ts("2026-03-09 09:44:59"),
        _ts("2026-03-09 09:45:00"),
        cast(pd.Timestamp, pd.Timestamp("2026-11-01 05:15:00", tz="UTC").tz_convert(ET_TZ)),
        cast(pd.Timestamp, pd.Timestamp("2026-11-01 06:15:00", tz="UTC").tz_convert(ET_TZ)),
        _ts("2026-11-02 09:44:59"),
        _ts("2026-11-02 09:45:00"),
        # Friday -> Monday weekend overnight block boundary
        _ts("2025-06-13 15:44:59"),
        _ts("2025-06-13 15:45:00"),
        _ts("2025-06-13 15:59:59"),
        # 14:00 ET FOMC (block_overnight_holds=False, not <= 09:30)
        _ts("2025-06-18 09:35:00"),
        _ts("2025-06-18 13:55:00"),
        _ts("2025-06-18 15:50:00"),
        # OpEx Thursday cutoff and Friday pin gate rolls
        _ts("2025-06-19 15:44:59"),
        _ts("2025-06-19 15:45:00"),
        _ts("2025-06-20 09:35:00"),
        _ts("2025-06-20 15:55:00"),
        _ts("2024-03-14 15:45:00"),
        _ts("2024-03-15 10:00:00"),
        _ts("2026-11-19 15:45:00"),
        _ts("2026-11-20 10:00:00"),
    )

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    idx_rs = build_rust_calendar_gate_index(cfg)
    assert idx_rs is not None

    saw_post = False
    saw_ov = False
    saw_opex = False
    for ts in probes:
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        st_rs = evaluate_calendar_gates(ts, cfg)
        post_d, ov_d, opex_d, min_ord_d, reasons_d = idx_rs.evaluate_at_ns(_timestamp_to_utc_ns(ts))
        st_direct = CalendarGateState(
            as_of_et=ts,
            post_catalyst_observe_only=post_d,
            prohibit_overnight_0_2_dte=ov_d,
            opex_pin_gate_active=opex_d,
            min_allowed_expiration=(
                date.fromordinal(min_ord_d) if min_ord_d is not None else None
            ),
            active_reasons=tuple(reasons_d),
        )
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        st_py = evaluate_calendar_gates(ts, cfg)
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        assert st_rs == st_py
        assert st_direct == st_py
        saw_post = saw_post or st_rs.post_catalyst_observe_only
        saw_ov = saw_ov or st_rs.prohibit_overnight_0_2_dte
        saw_opex = saw_opex or st_rs.opex_pin_gate_active

    assert saw_post and saw_ov and saw_opex

    # P2B-LOW-02 (M9_MUT_03): verify default 12:00:00 OpEx Thursday boundary.
    assert Layer1Config().opex_thursday_cutoff_et == "12:00:00"
    opex_default_cfg = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(),
        opex_dates=("2025-06-20",),
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    idx_default_rs = build_rust_calendar_gate_index(opex_default_cfg)
    assert idx_default_rs is not None
    for ts_raw, expected_opex in (
        ("2025-06-19 11:59:59", False),
        ("2025-06-19 12:00:00", True),
        ("2025-06-19 12:00:30", True),
    ):
        ts_chk = _ts(ts_raw)
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        st_chk_rs = evaluate_calendar_gates(ts_chk, opex_default_cfg)
        _p, _o, opex_chk_d, _m, _r = idx_default_rs.evaluate_at_ns(_timestamp_to_utc_ns(ts_chk))
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        st_chk_py = evaluate_calendar_gates(ts_chk, opex_default_cfg)
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        assert st_chk_rs.opex_pin_gate_active is expected_opex
        assert opex_chk_d is expected_opex
        assert st_chk_py.opex_pin_gate_active is expected_opex

    # P2B-LOW-02 (M9_MUT_04): build_rust_calendar_gate_index returns None when Rust disabled.
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    assert build_rust_calendar_gate_index(cfg) is None
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)


# ---------------------------------------------------------------------------
# M10: RustIncrementalVolumeProfile & compute_volume_profile Parity
# ---------------------------------------------------------------------------


def _assert_vp_close(vp_a: Any, vp_b: Any, *, tol: float = 1e-12) -> None:
    assert len(vp_a.buckets) == len(vp_b.buckets)
    assert len(vp_a.volumes) == len(vp_b.volumes)
    for ba, bb in zip(vp_a.buckets, vp_b.buckets, strict=True):
        assert math.isclose(ba, bb, rel_tol=0.0, abs_tol=tol)
    for va, vb in zip(vp_a.volumes, vp_b.volumes, strict=True):
        assert math.isclose(va, vb, rel_tol=1e-12, abs_tol=tol)
    assert math.isclose(vp_a.poc, vp_b.poc, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(vp_a.vah, vp_b.vah, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(vp_a.val, vp_b.val, rel_tol=0.0, abs_tol=tol)
    assert len(vp_a.hvns) == len(vp_b.hvns)
    for ha, hb in zip(vp_a.hvns, vp_b.hvns, strict=True):
        assert math.isclose(ha, hb, rel_tol=0.0, abs_tol=tol)
    assert len(vp_a.lvns) == len(vp_b.lvns)
    for la, lb in zip(vp_a.lvns, vp_b.lvns, strict=True):
        assert math.isclose(la, lb, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(vp_a.total_volume, vp_b.total_volume, rel_tol=1e-12, abs_tol=tol)
    assert math.isclose(vp_a.mean_volume, vp_b.mean_volume, rel_tol=1e-12, abs_tol=tol)
    assert math.isclose(vp_a.std_volume, vp_b.std_volume, rel_tol=1e-12, abs_tol=tol)


def test_m10_volume_profile_and_incremental_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    core = get_rust_core()
    assert core is not None
    days = _weekday_dates(date(2025, 6, 2), 3)
    bars = _make_rth_bars(days, base_price=500.0, step_per_bar=0.05, volume=1000.0)
    # Include doji bar, zero volume bar, NaN volume bar, ties-to-even boundary prices.
    highs = bars["high"].to_numpy(dtype=np.float64).copy()
    lows = bars["low"].to_numpy(dtype=np.float64).copy()
    closes = bars["close"].to_numpy(dtype=np.float64).copy()
    vols = bars["volume"].to_numpy(dtype=np.float64).copy()
    highs[5] = lows[5] = closes[5] = 500.375  # doji ties-to-even at 0.25 bucket
    highs[6] = lows[6] = closes[6] = 500.625  # doji ties-to-even at 0.25 bucket
    vols[7] = 0.0
    vols[8] = float("nan")
    vols[9] = 5000.0
    bars["high"] = highs
    bars["low"] = lows
    bars["close"] = closes
    bars["volume"] = vols

    for bs in (0.25, 0.50, 0.10, 0.30):
        for prop in (True, False):
            monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
            vp_arr_rs = compute_volume_profile_from_arrays(
                highs, lows, closes, vols, bucket_size=bs, proportional=prop
            )
            vp_df_rs = compute_volume_profile(bars, bucket_size=bs, proportional=prop)
            inc_bar = IncrementalVolumeProfile(bucket_size=bs, proportional=prop)
            for h_v, l_v, c_v, v_v in zip(highs, lows, closes, vols, strict=True):
                inc_bar.add_bar(float(h_v), float(l_v), float(c_v), float(v_v))
            inc_slice = IncrementalVolumeProfile(bucket_size=bs, proportional=prop)
            inc_slice.add_bars_slice(highs, lows, closes, vols)
            # Split & merge_from + clone_profile
            mid = len(highs) // 2
            p1 = IncrementalVolumeProfile(bucket_size=bs, proportional=prop)
            p2 = IncrementalVolumeProfile(bucket_size=bs, proportional=prop)
            p1.add_bars_slice(highs[:mid], lows[:mid], closes[:mid], vols[:mid])
            p2.add_bars_slice(highs[mid:], lows[mid:], closes[mid:], vols[mid:])
            assert p1._rust_vp is not None and p2._rust_vp is not None
            cloned = p1._rust_vp.clone_profile()
            cloned.merge_from(p2._rust_vp)
            p1.merge_from(p2)

            monkeypatch.setenv("RTH_DISABLE_RUST", "1")
            vp_arr_py = compute_volume_profile_from_arrays(
                highs, lows, closes, vols, bucket_size=bs, proportional=prop
            )
            vp_df_py = compute_volume_profile(bars, bucket_size=bs, proportional=prop)
            inc_py = IncrementalVolumeProfile(bucket_size=bs, proportional=prop)
            # P2B-LOW-02 (M10_MUT_03): Python fallback must not allocate Rust profile.
            assert inc_py._rust_vp is None
            inc_py.add_bars_slice(highs, lows, closes, vols)
            monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

            _assert_vp_close(vp_arr_rs, vp_arr_py)
            _assert_vp_close(vp_df_rs, vp_df_py)
            _assert_vp_close(inc_bar.snapshot(), vp_arr_py)
            _assert_vp_close(inc_slice.snapshot(), inc_py.snapshot())
            _assert_vp_close(p1.snapshot(), vp_arr_py)
            assert math.isclose(cloned.snapshot()[7], vp_arr_py.total_volume, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# M11: features.rs 5m Indicators, Session Liquidity & 25-Session E2E Parity
# ---------------------------------------------------------------------------


def _assert_series_nan_close(s_a: pd.Series, s_b: pd.Series, *, tol: float = 1e-12) -> None:
    assert s_a.name == s_b.name
    assert s_a.index.equals(s_b.index)
    a = s_a.to_numpy(dtype=np.float64)
    b = s_b.to_numpy(dtype=np.float64)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    valid = ~np.isnan(a)
    if valid.any():
        assert np.allclose(a[valid], b[valid], rtol=1e-12, atol=tol)


def _assert_frame_nan_close(df_a: pd.DataFrame, df_b: pd.DataFrame, *, tol: float = 1e-12) -> None:
    assert list(df_a.columns) == list(df_b.columns)
    assert df_a.index.equals(df_b.index)
    for col in df_a.columns:
        _assert_series_nan_close(
            cast(pd.Series, df_a[col]), cast(pd.Series, df_b[col]), tol=tol
        )


def test_m11_features_liquidity_and_25session_e2e_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Build multi-day 5m DataFrame with Globex overnight bars (18:00..09:25 ET) and gaps.
    days_pre = _weekday_dates(date(2026, 5, 25), 5)
    days_post = _weekday_dates(date(2026, 6, 1), 6)
    all_days = days_pre + days_post

    rows: list[dict[str, object]] = []
    idx: list[pd.Timestamp] = []
    base = 550.0
    for d_idx, d_i in enumerate(all_days):
        # Gap on selected days
        day_base = base + (3.5 if d_idx % 2 == 1 else -2.0) * (d_idx % 3)
        # Overnight Globex bar from prior evening (18:00 ET) + premarket (09:15, 09:25 ET)
        if d_idx > 0:
            prev_d = all_days[d_idx - 1]
            for ts_glob in (
                to_et_timestamp(datetime.combine(prev_d, time(18, 0, 0))),
                to_et_timestamp(datetime.combine(d_i, time(9, 15, 0))),
                to_et_timestamp(datetime.combine(d_i, time(9, 25, 0))),
            ):
                idx.append(ts_glob)
                rows.append(
                    {
                        "open": day_base - 0.5,
                        "high": day_base + 1.2,
                        "low": day_base - 1.3,
                        "close": day_base,
                        "volume": 5000.0,
                    }
                )
        for b_i in range(78):
            ts_rth = to_et_timestamp(
                datetime.combine(d_i, time(9, 30, 0)) + timedelta(minutes=5 * b_i)
            )
            px = day_base + 0.08 * float(b_i) * (1.0 if d_idx % 2 == 0 else -1.0)
            hi = px + 0.15 + 0.02 * float(b_i % 5)
            lo = px - 0.10 - 0.03 * float(b_i % 4)
            vol = 0.0 if (d_idx == 2 and b_i == 3) else 10_000.0 + 500.0 * float(b_i % 7)
            if d_idx == 3 and b_i == 4:
                vol = float("nan")
            idx.append(ts_rth)
            rows.append({"open": px, "high": hi, "low": lo, "close": px + 0.02, "volume": vol})
    df5 = pd.DataFrame(rows, index=pd.DatetimeIndex(idx, name="timestamp")).sort_index()
    vix_zero = df5.copy()
    vix_zero["volume"] = 0.0

    # Compare all 6 signals.py functions + _preindex_session_liquidity (Rust ON vs OFF).
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    vw_rs = compute_intraday_vwap_bands(df5)
    vix_vw_rs, vix_vw_mode_rs = compute_vix_intraday_vwap(df5)
    vix_tw_rs, vix_tw_mode_rs = compute_vix_intraday_vwap(vix_zero)
    rvol_rs = compute_rvol_5m(
        df5, lookback_sessions=4, min_periods=2, epoch_reset_dates=("2026-06-01",)
    )
    vpa_even_rs = compute_causal_vpa_5m_features(
        df5, rvol_5m=rvol_rs, spread_lookback_bars=6, spread_min_periods=2
    )
    vpa_odd_rs = compute_causal_vpa_5m_features(
        df5, rvol_5m=rvol_rs, spread_lookback_bars=5, spread_min_periods=2
    )
    av_rs = compute_anchored_vwap(df5, all_days[3])
    rav_rs = compute_rolling_multi_anchor_avwaps(df5, 4)
    liq_rs = _preindex_session_liquidity(df5, gap_min_pct=0.0025)

    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    vw_py = compute_intraday_vwap_bands(df5)
    vix_vw_py, vix_vw_mode_py = compute_vix_intraday_vwap(df5)
    vix_tw_py, vix_tw_mode_py = compute_vix_intraday_vwap(vix_zero)
    rvol_py = compute_rvol_5m(
        df5, lookback_sessions=4, min_periods=2, epoch_reset_dates=("2026-06-01",)
    )
    vpa_even_py = compute_causal_vpa_5m_features(
        df5, rvol_5m=rvol_py, spread_lookback_bars=6, spread_min_periods=2
    )
    vpa_odd_py = compute_causal_vpa_5m_features(
        df5, rvol_5m=rvol_py, spread_lookback_bars=5, spread_min_periods=2
    )
    av_py = compute_anchored_vwap(df5, all_days[3])
    rav_py = compute_rolling_multi_anchor_avwaps(df5, 4)
    liq_py = _preindex_session_liquidity(df5, gap_min_pct=0.0025)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

    _assert_frame_nan_close(vw_rs, vw_py)
    assert vix_vw_mode_rs == vix_vw_mode_py == "VWAP"
    assert vix_tw_mode_rs == vix_tw_mode_py == "TWAP_FALLBACK"
    _assert_series_nan_close(vix_vw_rs, vix_vw_py)
    _assert_series_nan_close(vix_tw_rs, vix_tw_py)
    _assert_series_nan_close(rvol_rs, rvol_py)
    _assert_frame_nan_close(vpa_even_rs, vpa_even_py)
    _assert_frame_nan_close(vpa_odd_rs, vpa_odd_py)
    _assert_series_nan_close(av_rs, av_py)
    _assert_frame_nan_close(rav_rs, rav_py)
    assert list(liq_rs.keys()) == list(liq_py.keys())
    for d_k in liq_rs:
        lr = liq_rs[d_k]
        lp = liq_py[d_k]
        assert lr.session_date == lp.session_date
        assert lr.gap_direction == lp.gap_direction
        for fld in (
            "pdh",
            "pdl",
            "pdc",
            "onh",
            "onl",
            "orh_15",
            "orl_15",
            "or_mid",
            "ibh_60",
            "ibl_60",
            "session_open",
            "gap_low",
            "gap_high",
            "gap_pct",
        ):
            vr = getattr(lr, fld)
            vp = getattr(lp, fld)
            assert (vr is None) == (vp is None)
            if vr is not None and vp is not None:
                assert math.isclose(vr, vp, rel_tol=1e-12, abs_tol=1e-12)

    # Full 25-session runner.run parity (Rust ON vs RTH_DISABLE_RUST=1) + 10-session Hide-the-Future
    run_days = _weekday_dates(date(2025, 4, 7), 25)
    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(
        run_days, trigger_days=(run_days[10], run_days[16], run_days[21])
    )
    bars_1m = {
        "SPY": _expand_5m_to_1m(bars_5m["SPY"]),
        "QQQ": _expand_5m_to_1m(bars_5m["QQQ"]),
    }
    cfg = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY", "QQQ"),
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="1_2_DTE"),
        risk=RiskLimitsConfig(put_hard_premium_stop_pct=-0.35),
    )

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    res_rs = InstitutionalShortDteRunner(
        cfg,
        chain_port=CausalSyntheticChainAdapter(
            risk_free_rate=cfg.layer1.risk_free_rate,
            dividend_yield=cfg.layer1.dividend_yield,
            min_half_spread=0.01,
            spread_pct_of_mid=0.002,
        ),
    ).run(bars_5m, bars_1m_by_symbol=bars_1m, vix_5m=vix_5m, tick_1m=tick_1m)

    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    res_py = InstitutionalShortDteRunner(
        cfg,
        chain_port=CausalSyntheticChainAdapter(
            risk_free_rate=cfg.layer1.risk_free_rate,
            dividend_yield=cfg.layer1.dividend_yield,
            min_half_spread=0.01,
            spread_pct_of_mid=0.002,
        ),
    ).run(bars_5m, bars_1m_by_symbol=bars_1m, vix_5m=vix_5m, tick_1m=tick_1m)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

    assert len(res_rs.portfolio.trades) >= 1
    _assert_records_close(res_rs.portfolio.trades, res_py.portfolio.trades)
    assert res_rs.portfolio.rejected_trades == res_py.portfolio.rejected_trades
    _assert_records_close(res_rs.telemetry_records, res_py.telemetry_records)
    _assert_equity_curve_close(res_rs.portfolio.equity_curve, res_py.portfolio.equity_curve)

    # 10-session Hide-the-Future 0-ULP bit-identity
    cutoff_d = run_days[14]
    mut_5m = {k: v.copy() for k, v in bars_5m.items()}
    mut_1m = {k: v.copy() for k, v in bars_1m.items()}
    mut_vix = vix_5m.copy()
    mut_tick = tick_1m.copy()
    for df_m in (*mut_5m.values(), *mut_1m.values()):
        fut = pd.DatetimeIndex(df_m.index).date > cutoff_d
        df_m.loc[fut, ["open", "high", "low", "close"]] *= 2.5
    mut_vix.loc[
        pd.DatetimeIndex(mut_vix.index).date > cutoff_d, ["open", "high", "low", "close"]
    ] = 60.0
    mut_tick.loc[
        pd.DatetimeIndex(mut_tick.index).date > cutoff_d, ["open", "high", "low", "close"]
    ] = -950.0

    res_cut_orig = InstitutionalShortDteRunner(
        cfg,
        chain_port=CausalSyntheticChainAdapter(
            risk_free_rate=cfg.layer1.risk_free_rate,
            dividend_yield=cfg.layer1.dividend_yield,
            min_half_spread=0.01,
            spread_pct_of_mid=0.002,
        ),
    ).run(
        bars_5m,
        bars_1m_by_symbol=bars_1m,
        vix_5m=vix_5m,
        tick_1m=tick_1m,
        end_date=cutoff_d.isoformat(),
    )
    res_cut_mut = InstitutionalShortDteRunner(
        cfg,
        chain_port=CausalSyntheticChainAdapter(
            risk_free_rate=cfg.layer1.risk_free_rate,
            dividend_yield=cfg.layer1.dividend_yield,
            min_half_spread=0.01,
            spread_pct_of_mid=0.002,
        ),
    ).run(
        mut_5m,
        bars_1m_by_symbol=mut_1m,
        vix_5m=mut_vix,
        tick_1m=mut_tick,
        end_date=cutoff_d.isoformat(),
    )
    assert res_cut_orig.portfolio.trades == res_cut_mut.portfolio.trades
    assert res_cut_orig.telemetry_records == res_cut_mut.telemetry_records
    assert res_cut_orig.portfolio.equity_curve.equals(res_cut_mut.portfolio.equity_curve)

    # P2B-LOW-02 (M11_MUT_04): RTH-only adjacent session transition (zero premarket/overnight bars).
    adj_days = [date(2025, 6, 2), date(2025, 6, 3)]
    adj_idx = pd.DatetimeIndex(
        [
            _ts("2025-06-02 15:50:00"),
            _ts("2025-06-02 15:55:00"),
            _ts("2025-06-03 09:30:00"),
            _ts("2025-06-03 09:35:00"),
            _ts("2025-06-03 09:40:00"),
        ],
        name="timestamp",
    )
    adj_df = pd.DataFrame(
        {
            "open": [100.0, 100.2, 101.0, 101.2, 101.4],
            "high": [100.3, 100.5, 101.3, 101.5, 101.7],
            "low": [99.9, 100.1, 100.9, 101.1, 101.3],
            "close": [100.2, 100.4, 101.2, 101.4, 101.6],
            "volume": [1000.0, 1200.0, 1500.0, 1600.0, 1700.0],
        },
        index=adj_idx,
    )
    adj_rvol = pd.Series([1.1, 1.2, 1.3, 1.4, 1.5], index=adj_idx, name="rvol_5m")
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    adj_vpa_rs = compute_causal_vpa_5m_features(
        adj_df, rvol_5m=adj_rvol, spread_lookback_bars=3, spread_min_periods=1
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    adj_vpa_py = compute_causal_vpa_5m_features(
        adj_df, rvol_5m=adj_rvol, spread_lookback_bars=3, spread_min_periods=1
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert len(adj_days) == 2
    _assert_frame_nan_close(adj_vpa_rs, adj_vpa_py)
    for adj_vpa in (adj_vpa_rs, adj_vpa_py):
        assert math.isnan(float(adj_vpa.loc[_ts("2025-06-03 09:30:00"), "prev_rvol_5m"]))
        assert math.isnan(float(adj_vpa.loc[_ts("2025-06-03 09:35:00"), "prev2_rvol_5m"]))
        assert math.isclose(
            float(adj_vpa.loc[_ts("2025-06-03 09:35:00"), "prev_rvol_5m"]), 1.3, abs_tol=1e-12
        )
        assert math.isclose(
            float(adj_vpa.loc[_ts("2025-06-03 09:40:00"), "prev2_rvol_5m"]), 1.3, abs_tol=1e-12
        )

    # P2B-LOW-02 (M11_MUT_01): 10x spike on session d must not pollute its own shift(1) denominator.
    spike_days = _weekday_dates(date(2025, 6, 9), 4)
    spike_idx = pd.DatetimeIndex(
        [to_et_timestamp(datetime.combine(d_i, time(9, 30, 0))) for d_i in spike_days],
        name="timestamp",
    )
    spike_df = pd.DataFrame(
        {
            "open": [100.0] * 4,
            "high": [101.0] * 4,
            "low": [99.0] * 4,
            "close": [100.5] * 4,
            "volume": [100.0, 100.0, 100.0, 1000.0],
        },
        index=spike_idx,
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    spike_rvol_rs = compute_rvol_5m(spike_df, lookback_sessions=3, min_periods=3)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    spike_rvol_py = compute_rvol_5m(spike_df, lookback_sessions=3, min_periods=3)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    for sr in (spike_rvol_rs, spike_rvol_py):
        assert math.isnan(float(sr.iloc[0]))
        assert math.isnan(float(sr.iloc[1]))
        assert math.isnan(float(sr.iloc[2]))
        assert math.isclose(float(sr.iloc[3]), 10.0, rel_tol=0.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Phase 2B Gate B Remediation: P2B-HIGH-01, P2B-MED-01, P2B-LOW-01 Regressions
# ---------------------------------------------------------------------------


def test_p2b_high_01_volume_profile_input_and_bucket_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_f64 = np.empty(0, dtype=np.float64)
    empty_df = pd.DataFrame(
        {
            "high": empty_f64,
            "low": empty_f64,
            "close": empty_f64,
            "volume": empty_f64,
        },
        index=pd.DatetimeIndex([], tz=ET_TZ, name="timestamp"),
    )
    bad_params: tuple[tuple[float, float, float, float, float], ...] = (
        (0.0, 0.70, 1.0, 0.5, 25.0),
        (-0.25, 0.70, 1.0, 0.5, 25.0),
        (float("nan"), 0.70, 1.0, 0.5, 25.0),
        (float("inf"), 0.70, 1.0, 0.5, 25.0),
        (0.25, 0.0, 1.0, 0.5, 25.0),
        (0.25, -0.1, 1.0, 0.5, 25.0),
        (0.25, 1.01, 1.0, 0.5, 25.0),
        (0.25, float("nan"), 1.0, 0.5, 25.0),
        (0.25, float("inf"), 1.0, 0.5, 25.0),
        (0.25, 0.70, float("nan"), 0.5, 25.0),
        (0.25, 0.70, float("inf"), 0.5, 25.0),
        (0.25, 0.70, float("-inf"), 0.5, 25.0),
        (0.25, 0.70, 1.0, float("nan"), 25.0),
        (0.25, 0.70, 1.0, float("inf"), 25.0),
        (0.25, 0.70, 1.0, float("-inf"), 25.0),
        (0.25, 0.70, 1.0, 0.5, -0.01),
        (0.25, 0.70, 1.0, 0.5, 100.01),
        (0.25, 0.70, 1.0, 0.5, float("nan")),
        (0.25, 0.70, 1.0, 0.5, float("inf")),
    )

    for rust_on in (True, False):
        if rust_on:
            monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        else:
            monkeypatch.setenv("RTH_DISABLE_RUST", "1")

        # Parameter bounds & finiteness checked even on empty inputs.
        for bs_p, va_p, hvn_p, lvn_p, lpct_p in bad_params:
            with pytest.raises(ValueError):
                compute_volume_profile_from_arrays(
                    empty_f64,
                    empty_f64,
                    empty_f64,
                    empty_f64,
                    bucket_size=bs_p,
                    value_area_pct=va_p,
                    hvn_std_mult=hvn_p,
                    lvn_std_mult=lvn_p,
                    lvn_percentile=lpct_p,
                )
            with pytest.raises(ValueError):
                compute_volume_profile(
                    empty_df,
                    bucket_size=bs_p,
                    value_area_pct=va_p,
                    hvn_std_mult=hvn_p,
                    lvn_std_mult=lvn_p,
                    lvn_percentile=lpct_p,
                )
            with pytest.raises(ValueError):
                IncrementalVolumeProfile(
                    bucket_size=bs_p,
                    value_area_pct=va_p,
                    hvn_std_mult=hvn_p,
                    lvn_std_mult=lvn_p,
                    lvn_percentile=lpct_p,
                )
            with pytest.raises(ValueError):
                merge_incremental_volume_profiles(
                    (),
                    bucket_size=bs_p,
                    value_area_pct=va_p,
                    hvn_std_mult=hvn_p,
                    lvn_std_mult=lvn_p,
                    lvn_percentile=lpct_p,
                )

        # Invalid OHLC on fresh profile.
        for hi, lo, cl, vol in (
            (float("inf"), 100.0, 100.0, 100.0),
            (100.0, float("-inf"), 100.0, 100.0),
            (105.0, 105.0, float("nan"), 900.0),
            (99.0, 100.0, 100.0, 100.0),
        ):
            vp = IncrementalVolumeProfile(bucket_size=0.25)
            with pytest.raises(ValueError):
                vp.add_bar(hi, lo, cl, vol)

        # Valid $100.0 bar must remain uncorrupted after rejected NaN-close doji bar.
        vp_seed = IncrementalVolumeProfile(bucket_size=0.25)
        vp_seed.add_bar(100.0, 100.0, 100.0, 500.0)
        snap_before = vp_seed.snapshot()
        with pytest.raises(ValueError):
            vp_seed.add_bar(105.0, 105.0, float("nan"), 900.0)
        _assert_vp_close(vp_seed.snapshot(), snap_before)
        assert vp_seed.snapshot().poc == snap_before.poc

        # Atomic add_bars_slice rollback when element k > 0 is invalid.
        for bad_idx in (1, 2):
            for bad_bar in (
                (105.0, 105.0, float("nan"), 900.0),
                (float("inf"), 100.0, 100.0, 100.0),
                (99.0, 100.0, 100.0, 100.0),
                (1e9, 1.0, 100.0, 100.0),
            ):
                vp_atomic = IncrementalVolumeProfile(bucket_size=0.01)
                vp_atomic.add_bar(100.25, 100.0, 100.1, 500.0)
                pre_snap = vp_atomic.snapshot()
                hs = np.array([100.5, 100.6, 100.7], dtype=np.float64)
                ls = np.array([100.2, 100.3, 100.4], dtype=np.float64)
                cs = np.array([100.3, 100.4, 100.5], dtype=np.float64)
                vs = np.array([200.0, 200.0, 200.0], dtype=np.float64)
                hs[bad_idx], ls[bad_idx], cs[bad_idx], vs[bad_idx] = bad_bar
                with pytest.raises(ValueError):
                    vp_atomic.add_bars_slice(hs, ls, cs, vs)
                _assert_vp_close(vp_atomic.snapshot(), pre_snap)

        # MAX_VP_BUCKETS guard across add_bar, add_bars_slice, batch, and merge_from.
        vp_span = IncrementalVolumeProfile(bucket_size=0.01)
        with pytest.raises(ValueError):
            vp_span.add_bar(1e9, 1.0, 100.0, 100.0)
        with pytest.raises(ValueError):
            vp_span.add_bars_slice(
                np.array([1e9], dtype=np.float64),
                np.array([1.0], dtype=np.float64),
                np.array([100.0], dtype=np.float64),
                np.array([100.0], dtype=np.float64),
            )
        with pytest.raises(ValueError):
            compute_volume_profile_from_arrays(
                np.array([1e9], dtype=np.float64),
                np.array([1.0], dtype=np.float64),
                np.array([100.0], dtype=np.float64),
                np.array([100.0], dtype=np.float64),
                bucket_size=0.01,
            )
        p_a = IncrementalVolumeProfile(bucket_size=0.01)
        p_a.add_bar(1.25, 1.0, 1.1, 100.0)
        p_a_snap = p_a.snapshot()
        p_b = IncrementalVolumeProfile(bucket_size=0.01)
        p_b.add_bar(1e9 + 0.25, 1e9, 1e9 + 0.1, 100.0)
        with pytest.raises(ValueError):
            p_a.merge_from(p_b)
        _assert_vp_close(p_a.snapshot(), p_a_snap)

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)


def test_p2b_med_01_buffer_dtype_ndim_and_strided_view_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = get_rust_core()
    assert core is not None

    ok_f64 = np.array([100.5, 101.0, 101.5], dtype=np.float64)
    ok_lo = np.array([100.0, 100.5, 101.0], dtype=np.float64)
    ok_cl = np.array([100.25, 100.75, 101.25], dtype=np.float64)
    ok_vol = np.array([100.0, 200.0, 300.0], dtype=np.float64)
    ok_ts = np.array(
        [
            _timestamp_to_utc_ns(_ts("2025-06-02 09:30:00")),
            _timestamp_to_utc_ns(_ts("2025-06-02 09:35:00")),
            _timestamp_to_utc_ns(_ts("2025-06-02 09:40:00")),
        ],
        dtype=np.int64,
    )

    bad_f64_arrays: tuple[np.ndarray, ...] = (
        np.array([100.5, 101.0, 101.5], dtype=np.float32),
        np.array([100, 101, 102], dtype=np.int64),
        np.array([True, False, True], dtype=np.bool_),
        np.array([100.5, 101.0, 101.5], dtype=np.dtype(">f8")),
        np.array(100.5, dtype=np.float64),
        np.ones((2, 3), dtype=np.float64, order="C"),
        np.asfortranarray(np.ones((2, 3), dtype=np.float64)),
        np.empty(0, dtype=np.float32),
        np.empty((0, 2), dtype=np.float64),
    )

    bad_i64_arrays: tuple[np.ndarray, ...] = (
        np.array([1.0, 2.0, 3.0], dtype=np.float64),
        np.array([1, 2, 3], dtype=np.dtype(">i8")),
        np.array(0, dtype=np.int64),
        np.ones((2, 3), dtype=np.int64, order="C"),
        np.asfortranarray(np.ones((2, 3), dtype=np.int64)),
    )

    # Direct Rust load_py_buffer checks on compute_volume_profile_arrays (f64)
    for bad in bad_f64_arrays:
        with pytest.raises(ValueError):
            core.compute_volume_profile_arrays(
                bad, ok_lo, ok_cl, ok_vol, 0.25, 0.70, 1.0, 0.5, 25.0, True
            )

    # Direct Rust load_py_buffer checks on compute_intraday_vwap_bands_fast (i64)
    for bad_ts in bad_i64_arrays:
        with pytest.raises(ValueError):
            core.compute_intraday_vwap_bands_fast(bad_ts, ok_f64, ok_lo, ok_cl, ok_vol)

    # Direct Rust load_py_buffer check for bool passed as uint8 (from_buffers is_call)
    empty_i64 = np.empty(0, dtype=np.int64)
    empty_f64 = np.empty(0, dtype=np.float64)
    empty_i32 = np.empty(0, dtype=np.int32)
    with pytest.raises(ValueError):
        core.RustCsrChainStore.from_buffers(
            empty_i64,
            np.array([0], dtype=np.int64),
            empty_f64,
            empty_i32,
            np.array([True, False], dtype=np.bool_),
            empty_f64,
            empty_f64,
            empty_f64,
            empty_f64,
            empty_f64,
            empty_f64,
            empty_i32,
        )

    # Python wrappers (Rust ON and RTH_DISABLE_RUST=1) must enforce the same dtype/ndim contract.
    for rust_on in (True, False):
        if rust_on:
            monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        else:
            monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        for bad in bad_f64_arrays:
            with pytest.raises(ValueError):
                compute_volume_profile_from_arrays(bad, ok_lo, ok_cl, ok_vol, bucket_size=0.25)
            vp_inc = IncrementalVolumeProfile(bucket_size=0.25)
            with pytest.raises(ValueError):
                vp_inc.add_bars_slice(bad, ok_lo, ok_cl, ok_vol)

    # Length mismatch rejected before len == 0 early return.
    for rust_on in (True, False):
        if rust_on:
            monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        else:
            monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        with pytest.raises(ValueError):
            compute_volume_profile_from_arrays(
                empty_f64,
                np.array([100.0], dtype=np.float64),
                empty_f64,
                empty_f64,
            )
        vp_len = IncrementalVolumeProfile(bucket_size=0.25)
        with pytest.raises(ValueError):
            vp_len.add_bars_slice(
                empty_f64,
                np.array([100.0], dtype=np.float64),
                empty_f64,
                empty_f64,
            )

    # 1-D non-contiguous strided float64 views (arr[::2]) must succeed and match contiguous.
    base_hi = np.array([100.5, 999.0, 101.0, 999.0, 101.5, 999.0], dtype=np.float64)
    base_lo = np.array([100.0, 1.0, 100.5, 1.0, 101.0, 1.0], dtype=np.float64)
    base_cl = np.array([100.25, 500.0, 100.75, 500.0, 101.25, 500.0], dtype=np.float64)
    base_vol = np.array([100.0, 10.0, 200.0, 10.0, 300.0, 10.0], dtype=np.float64)
    s_hi, s_lo, s_cl, s_vol = base_hi[::2], base_lo[::2], base_cl[::2], base_vol[::2]
    assert not s_hi.flags.c_contiguous

    direct_contig = core.compute_volume_profile_arrays(
        ok_f64, ok_lo, ok_cl, ok_vol, 0.25, 0.70, 1.0, 0.5, 25.0, True
    )
    direct_strided = core.compute_volume_profile_arrays(
        s_hi, s_lo, s_cl, s_vol, 0.25, 0.70, 1.0, 0.5, 25.0, True
    )
    assert direct_strided == direct_contig

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    vp_contig_rs = compute_volume_profile_from_arrays(
        ok_f64, ok_lo, ok_cl, ok_vol, bucket_size=0.25
    )
    vp_strided_rs = compute_volume_profile_from_arrays(s_hi, s_lo, s_cl, s_vol, bucket_size=0.25)
    inc_strided_rs = IncrementalVolumeProfile(bucket_size=0.25)
    inc_strided_rs.add_bars_slice(s_hi, s_lo, s_cl, s_vol)

    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    vp_strided_py = compute_volume_profile_from_arrays(s_hi, s_lo, s_cl, s_vol, bucket_size=0.25)
    inc_strided_py = IncrementalVolumeProfile(bucket_size=0.25)
    inc_strided_py.add_bars_slice(s_hi, s_lo, s_cl, s_vol)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

    _assert_vp_close(vp_strided_rs, vp_contig_rs)
    _assert_vp_close(inc_strided_rs.snapshot(), vp_contig_rs)
    _assert_vp_close(vp_strided_py, vp_contig_rs)
    _assert_vp_close(inc_strided_py.snapshot(), vp_contig_rs)

    # Strided 1-D i64 check on compute_intraday_vwap_bands_fast
    base_ts = np.array(
        [
            int(ok_ts[0]),
            0,
            int(ok_ts[1]),
            0,
            int(ok_ts[2]),
            0,
        ],
        dtype=np.int64,
    )
    vw_c = core.compute_intraday_vwap_bands_fast(ok_ts, ok_f64, ok_lo, ok_cl, ok_vol)
    vw_s = core.compute_intraday_vwap_bands_fast(base_ts[::2], s_hi, s_lo, s_cl, s_vol)
    for arr_c, arr_s in zip(vw_c, vw_s, strict=True):
        assert np.allclose(
            np.asarray(arr_c, dtype=np.float64),
            np.asarray(arr_s, dtype=np.float64),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )


def test_p2b_low_01_session_liquidity_nan_propagation_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d1 = date(2025, 6, 2)
    d2 = date(2025, 6, 3)

    def _build_df(
        *,
        nan_bar_idx: int | None,
        nan_overnight_ts: str | None = None,
    ) -> pd.DataFrame:
        idx_list: list[pd.Timestamp] = []
        rows: list[dict[str, float]] = []
        if nan_overnight_ts is not None:
            idx_list.append(_ts("2025-06-02 18:00:00"))
            rows.append(
                {
                    "open": 100.0,
                    "high": float("nan") if nan_overnight_ts == "18:00" else 102.0,
                    "low": float("nan") if nan_overnight_ts == "18:00" else 99.0,
                    "close": 101.0,
                    "volume": 500.0,
                }
            )
            idx_list.append(_ts("2025-06-03 09:15:00"))
            rows.append(
                {
                    "open": 101.0,
                    "high": float("nan") if nan_overnight_ts == "09:15" else 103.0,
                    "low": float("nan") if nan_overnight_ts == "09:15" else 100.0,
                    "close": 101.5,
                    "volume": 500.0,
                }
            )
        for d_i in (d1, d2):
            for b_i in range(14):  # 09:30..10:35 ET (covers ORB 15m and IB 60m)
                ts_b = to_et_timestamp(
                    datetime.combine(d_i, time(9, 30, 0)) + timedelta(minutes=5 * b_i)
                )
                is_nan = d_i == d1 and nan_bar_idx == b_i
                idx_list.append(ts_b)
                rows.append(
                    {
                        "open": 100.0,
                        "high": float("nan") if is_nan else 101.0 + 0.1 * b_i,
                        "low": float("nan") if is_nan else 99.0 - 0.1 * b_i,
                        "close": 100.5,
                        "volume": 1000.0,
                    }
                )
        return pd.DataFrame(rows, index=pd.DatetimeIndex(idx_list, name="timestamp")).sort_index()

    # Case A (bar 0 = 09:30 ET) and Case B (bar 1 = 09:35 ET): uniform NaN propagation.
    for bar_idx in (0, 1):
        df_nan = _build_df(nan_bar_idx=bar_idx)
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        liq_rs = _preindex_session_liquidity(df_nan, gap_min_pct=0.0025)
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        liq_py = _preindex_session_liquidity(df_nan, gap_min_pct=0.0025)
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        for liq in (liq_rs, liq_py):
            for fld in ("orh_15", "orl_15", "or_mid", "ibh_60", "ibl_60"):
                val = getattr(liq[d1], fld)
                assert val is not None and math.isnan(val)
            for fld in ("pdh", "pdl"):
                val = getattr(liq[d2], fld)
                assert val is not None and math.isnan(val)

    # Case C: Globex overnight / premarket NaN propagates into ONH/ONL.
    for ov_tag in ("18:00", "09:15"):
        df_ov = _build_df(nan_bar_idx=None, nan_overnight_ts=ov_tag)
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        liq_rs = _preindex_session_liquidity(df_ov, gap_min_pct=0.0025)
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        liq_py = _preindex_session_liquidity(df_ov, gap_min_pct=0.0025)
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        for liq in (liq_rs, liq_py):
            onh_v = liq[d2].onh
            onl_v = liq[d2].onl
            orh_v = liq[d1].orh_15
            orl_v = liq[d1].orl_15
            assert onh_v is not None and math.isnan(onh_v)
            assert onl_v is not None and math.isnan(onl_v)
            assert orh_v is not None and not math.isnan(orh_v)
            assert orl_v is not None and not math.isnan(orl_v)


# =============================================================================
# M12: ohlcv_io.rs & .ohlcv_mmap_cache parity, lock-safety & guardrails
# =============================================================================


def _make_sample_ohlcv_df(
    timestamps_utc: list[str],
    closes: list[float],
    *,
    spread: float = 0.5,
    volume: float = 1000.0,
) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(timestamps_utc, utc=True), name="timestamp")
    c_arr = np.asarray(closes, dtype=np.float64)
    return pd.DataFrame(
        {
            "open": c_arr - 0.1,
            "high": c_arr + spread,
            "low": c_arr - spread,
            "close": c_arr,
            "volume": np.full(len(c_arr), volume, dtype=np.float64),
        },
        index=idx,
    )


def test_m12_ohlcv_cache_roundtrip_invalidation_and_self_heal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    from rth_backtest.bar_store import RthBarStore

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    store_rs = RthBarStore(tmp_path, timeframe="5m", rth_only=True, enable_mmap_cache=True)
    store_py = RthBarStore(tmp_path, timeframe="5m", rth_only=True, enable_mmap_cache=False)

    ts_list = [
        "2025-05-01T13:30:00Z",
        "2025-05-01T13:35:00Z",
        "2025-05-01T13:40:00Z",
    ]
    df_init = _make_sample_ohlcv_df(ts_list, [100.0, 100.5, 101.0])
    csv_path = store_rs.save_symbol("SPY", df_init)
    meta_path = tmp_path / ".ohlcv_mmap_cache" / "SPY_5m" / "meta.json"
    assert meta_path.is_file()

    # Cold/warm Rust vs pure-Python exact equality (UTC and ET).
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_df = store_py.load_symbol("SPY")
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    warm_rs = store_rs.load_symbol("SPY")
    pd.testing.assert_frame_equal(warm_rs, py_df, check_exact=True)

    # Clear meta.json -> force cold CSV parse via Rust.
    meta_path.unlink()
    cold_rs = store_rs.load_symbol("SPY")
    pd.testing.assert_frame_equal(cold_rs, py_df, check_exact=True)
    assert meta_path.is_file()

    # Corrupt .npy sidecar -> self-healing rebuild from CSV.
    open_npy = tmp_path / ".ohlcv_mmap_cache" / "SPY_5m" / "open.npy"
    open_npy.write_bytes(b"CORRUPT_NPY_DATA")
    healed_rs = store_rs.load_symbol("SPY")
    pd.testing.assert_frame_equal(healed_rs, py_df, check_exact=True)

    # Mutate CSV content + mtime_ns -> cache invalidates automatically.
    import os

    old_stat = csv_path.stat()
    df_new = _make_sample_ohlcv_df(ts_list, [200.0, 201.0, 202.0])
    out_csv = df_new.copy()
    out_csv.insert(
        0,
        "timestamp",
        pd.DatetimeIndex(out_csv.index).strftime("%Y-%m-%dT%H:%M:%S+00:00"),
    )
    out_csv[["timestamp", "open", "high", "low", "close", "volume"]].to_csv(csv_path, index=False)
    os.utime(csv_path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 5_000_000))
    updated_rs = store_rs.load_symbol("SPY")
    assert np.allclose(updated_rs["close"].to_numpy(), [200.0, 201.0, 202.0])


def test_m12_windows_rev_rotation_and_clear_under_active_mmap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    import mmap

    from rth_backtest.bar_store import RthBarStore

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    store = RthBarStore(tmp_path, timeframe="5m", rth_only=True, enable_mmap_cache=True)
    ts_list = ["2025-05-01T13:30:00Z", "2025-05-01T13:35:00Z"]
    store.save_symbol("QQQ", _make_sample_ohlcv_df(ts_list, [400.0, 401.0]))

    cache_dir = tmp_path / ".ohlcv_mmap_cache" / "QQQ_5m"
    open_npy = cache_dir / "open.npy"
    assert open_npy.is_file()

    # Hold an active OS mmap handle on open.npy during save_symbol + load_symbol + clear_mmap_cache.
    with open_npy.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        assert len(mm) > 0
        store.save_symbol("QQQ", _make_sample_ohlcv_df(ts_list, [410.0, 412.0]))
        meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
        if mm is not None:
            loaded = store.load_symbol("QQQ")
            assert np.allclose(loaded["close"].to_numpy(), [410.0, 412.0])
            assert meta["arrays_subdir"] == "" or meta["arrays_subdir"].startswith("rev_")
            # On Windows the locked open.npy forces rev_* rotation.
            import sys

            if sys.platform == "win32":
                assert meta["arrays_subdir"].startswith("rev_")
                assert (cache_dir / meta["arrays_subdir"] / "open.npy").is_file()

            # clear_mmap_cache invalidates meta.json immediately even while mapped.
            store.clear_mmap_cache()
            assert not (cache_dir / "meta.json").exists()

    # After releasing the mmap handle, cleanup completes cleanly.
    store.clear_mmap_cache()
    assert not (tmp_path / ".ohlcv_mmap_cache").exists()


def test_m12_path_traversal_csv_edge_cases_and_rust_disable_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    from rth_backtest.bar_store import RthBarStore

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    store = RthBarStore(tmp_path, timeframe="5m", rth_only=True, enable_mmap_cache=True)

    for bad_sym in ("../evil", "..\\evil", "sub/sym", "..", ".", "a..b", ""):
        with pytest.raises(ValueError):
            store.symbol_path(bad_sym)
        with pytest.raises(ValueError):
            store.load_symbol(bad_sym)

    for good_sym in ("$VIX.X", "$TICK_BC", "BRK.B", "BF-B", "NYSE_TICK"):
        p = store.symbol_path(good_sym)
        assert p.name == f"{good_sym}_5m.csv"

    # Invalid timeframe raises BEFORE file existence check.
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        store.load_symbol("NONEXISTENT", timeframe=cast(Any, "2m"))

    # UTF-8 BOM, corrupt/NaN/Inf/inverted-HL/negative-vol rows, duplicate keep="last",
    # DST spring-forward (2025-03-09 -> EDT -04:00) & fall-back (2025-11-02 -> EST -05:00),
    # 1h 15:30 stub bar, and 1d unfiltered handling.
    raw_csv = (
        "\ufefftimestamp,open,high,low,close,volume\r\n"
        "2025-03-07T14:30:00Z,100,102,99,101,100\r\n"   # EST 09:30 ET (kept)
        "2025-03-07T14:30:00Z,100,103,99,102,250\r\n"   # duplicate keep="last"
        "2025-03-07T14:30:00Z,100,98,99,100,50\r\n"     # inverted HL (dropped)
        "2025-03-07T14:35:00Z,nan,102,99,101,100\r\n"   # NaN (dropped)
        "2025-03-07T14:35:00Z,inf,102,99,101,100\r\n"   # Inf (dropped)
        "2025-03-07T14:35:00Z,100,102,99,101,-5\r\n"    # neg vol (dropped)
        "2025-03-07T14:35:00Z,0,102,0,101,10\r\n"       # non-pos equity price (dropped)
        "2025-03-10T13:30:00Z,102,104,101,103,300\r\n"  # EDT 09:30 ET (kept)
        "2025-03-10T19:30:00Z,103,105,102,104,400\r\n"  # EDT 15:30 ET (1h stub kept)
        "2025-03-10T19:55:00Z,104,106,103,105,500\r\n"  # EDT 15:55 ET (5m kept, 1h dropped)
        "2025-10-31T13:30:00Z,105,107,104,106,600\r\n"  # EDT 09:30 ET (kept)
        "2025-11-03T14:30:00Z,106,108,105,107,700\r\n"  # EST 09:30 ET (kept)
        "2025-11-03T13:30:00Z,106,108,105,107,700\r\n"  # EST 08:30 premarket (dropped if rth)
    )
    (tmp_path / "EDGE_5m.csv").write_bytes(raw_csv.encode("utf-8"))
    (tmp_path / "EDGE_1h.csv").write_bytes(raw_csv.encode("utf-8"))
    (tmp_path / "EDGE_1m.csv").write_bytes(raw_csv.encode("utf-8"))
    (tmp_path / "EDGE_1d.csv").write_text(raw_csv, encoding="utf-8")

    for tf_val in ("1m", "5m", "1h", "1d"):
        for rth in (True, False):
            s_rs = RthBarStore(tmp_path, timeframe=tf_val, rth_only=rth, enable_mmap_cache=True)
            s_py = RthBarStore(tmp_path, timeframe=tf_val, rth_only=rth, enable_mmap_cache=False)
            monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
            df_rs = s_rs.load_symbol("EDGE")
            monkeypatch.setenv("RTH_DISABLE_RUST", "1")
            df_py = s_py.load_symbol("EDGE")
            monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
            pd.testing.assert_frame_equal(df_rs, df_py, check_exact=True)
            if tf_val == "1h" and rth:
                et_times = pd.DatetimeIndex(df_rs.index).tz_convert(ET_TZ).strftime("%H:%M")
                assert "15:30" in set(et_times)
                assert "15:55" not in set(et_times)
            if tf_val == "5m" and rth:
                assert float(df_rs["close"].iloc[0]) == 102.0

    # Signed internal $TICK preserves negative/zero prices; equity drops them.
    tick_csv = (
        "timestamp,open,high,low,close,volume\n"
        "2025-05-01T13:30:00Z,-500,0,-800,-200,0\n"
        "2025-05-01T13:35:00Z,0,200,-100,150,0\n"
    )
    (tmp_path / "$TICK_5m.csv").write_text(tick_csv, encoding="utf-8")
    (tmp_path / "EQZERO_5m.csv").write_text(tick_csv, encoding="utf-8")
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    df_tick_rs = store.load_symbol("$TICK")
    df_eqz_rs = store.load_symbol("EQZERO")
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    df_tick_py = store.load_symbol("$TICK")
    df_eqz_py = store.load_symbol("EQZERO")
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    pd.testing.assert_frame_equal(df_tick_rs, df_tick_py, check_exact=True)
    pd.testing.assert_frame_equal(df_eqz_rs, df_eqz_py, check_exact=True)
    assert len(df_tick_rs) == 2
    assert df_eqz_rs.empty

    # Exotic quoted non-ISO timestamps trigger pandas fallback and cache the cleaned bundle.
    exotic_csv = (
        'timestamp,open,high,low,close,volume\n'
        '"May 1, 2025 13:30:00Z",100,101,99,100.5,1000\n'
        '"May 1, 2025 13:35:00Z",100.5,102,100,101.5,1200\n'
    )
    (tmp_path / "EXOTIC_5m.csv").write_text(exotic_csv, encoding="utf-8")
    df_ex_rs = store.load_symbol("EXOTIC")
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    df_ex_py = store.load_symbol("EXOTIC")
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    pd.testing.assert_frame_equal(df_ex_rs, df_ex_py, check_exact=True)
    assert (tmp_path / ".ohlcv_mmap_cache" / "EXOTIC_5m" / "meta.json").is_file()

    # RTH_DISABLE_RUST=1 bypasses .ohlcv_mmap_cache completely (zero dir created).
    bypass_dir = tmp_path / "bypass"
    bypass_dir.mkdir()
    store_b = RthBarStore(bypass_dir, timeframe="5m", rth_only=True, enable_mmap_cache=True)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    store_b.save_symbol("AAA", _make_sample_ohlcv_df(["2025-05-01T13:30:00Z"], [50.0]))
    df_b = store_b.load_symbol("AAA")
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert len(df_b) == 1
    assert not (bypass_dir / ".ohlcv_mmap_cache").exists()


def test_m12_push_to_github_blocks_ohlcv_mmap_cache(tmp_path: Path) -> None:
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    src_script = repo_root / "push_to_github.ps1"
    if not src_script.is_file():
        pytest.skip("push_to_github.ps1 not found")

    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copy2(src_script, repo / "push_to_github.ps1")
    cache_dir = repo / ".ohlcv_mmap_cache"
    cache_dir.mkdir()
    leak_file = cache_dir / "leak.npy"
    leak_file.write_bytes(b"\x93NUMPY")
    (repo / "README.md").write_text("init\n", encoding="utf-8")

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "README.md", "push_to_github.ps1"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    # 1. Blocked via -IncludePaths
    res_inc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(repo / "push_to_github.ps1"),
            "-Message",
            "should fail",
            "-IncludePaths",
            ".ohlcv_mmap_cache/leak.npy",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert res_inc.returncode != 0
    assert "Refusing to stage blocked IncludePath" in (res_inc.stdout + res_inc.stderr)

    # 2. Blocked when force-staged with git add -f
    subprocess.run(["git", "add", "-f", ".ohlcv_mmap_cache/leak.npy"], cwd=repo, check=True)
    res_staged = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(repo / "push_to_github.ps1"),
            "-Message",
            "should fail staged",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert res_staged.returncode != 0
    assert "Refusing to commit blocked staged path" in (res_staged.stdout + res_staged.stderr)


# =============================================================================
# M13: compute_causal_daily_hv_fast & compute_causal_daily_trend_fast
# =============================================================================


def _make_multiday_bars(
    n_sessions: int = 35,
    bars_per_day: int = 4,
    *,
    flat_intraday: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts_list: list[pd.Timestamp] = []
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    vols: list[float] = []

    d = date(2025, 1, 2)
    px = 100.0
    sessions_added = 0
    while sessions_added < n_sessions:
        if d.weekday() >= 5:
            d += timedelta(days=1)
            continue
        px *= float(np.exp(rng.normal(0.001, 0.015)))
        for b in range(bars_per_day):
            t_et = to_et_timestamp(datetime.combine(d, time(9, 30, 0)) + timedelta(minutes=5 * b))
            ts_list.append(t_et)
            if flat_intraday:
                opens.append(px)
                highs.append(px)
                lows.append(px)
                closes.append(px)
            else:
                o_b = px * (1.0 + float(rng.normal(0.0, 0.003)))
                c_b = o_b * (1.0 + float(rng.normal(0.0, 0.004)))
                h_b = max(o_b, c_b) * (1.0 + abs(float(rng.normal(0.0, 0.003))))
                l_b = min(o_b, c_b) * (1.0 - abs(float(rng.normal(0.0, 0.003))))
                opens.append(o_b)
                highs.append(h_b)
                lows.append(l_b)
                closes.append(c_b)
                px = c_b
            vols.append(float(rng.integers(10_000, 50_000)))
        sessions_added += 1
        d += timedelta(days=1)

    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        },
        index=pd.DatetimeIndex(ts_list, name="timestamp"),
    )


def test_m13_compute_causal_daily_hv_parity_bounds_and_causality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    from rth_backtest.options.pricing import compute_causal_daily_hv

    empty_df = pd.DataFrame(
        columns=["open", "high", "low", "close"],
        index=pd.DatetimeIndex([], tz=ET_TZ, name="timestamp"),
    )
    bad_kwargs: list[dict[str, Any]] = [
        {"window": 1},
        {"window": -5},
        {"window": True},
        {"min_periods": 0},
        {"min_periods": -1},
        {"annualization_days": 0},
        {"annualization_days": -252},
        {"min_vol": float("nan")},
        {"max_vol": float("inf")},
        {"min_vol": 0.5, "max_vol": 0.1},
    ]
    for kw in bad_kwargs:
        with pytest.raises(ValueError):
            compute_causal_daily_hv(empty_df, **kw)

    # Normal + unsorted timestamp parity + clipping at both bounds.
    df = _make_multiday_bars(30, 4, seed=11)
    df_shuffled = df.sample(frac=1.0, random_state=7)
    for sample in (df, df_shuffled):
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        hv_rs = compute_causal_daily_hv(sample, window=10, min_periods=4, min_vol=0.05, max_vol=3.0)
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        hv_py = compute_causal_daily_hv(sample, window=10, min_periods=4, min_vol=0.05, max_vol=3.0)
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        pd.testing.assert_series_equal(hv_rs, hv_py, check_exact=False, rtol=1e-13, atol=1e-13)

    # Clipping at both min_vol and max_vol.
    df_flat = _make_multiday_bars(20, 4, flat_intraday=True, seed=3)
    hv_flat_rs = compute_causal_daily_hv(
        df_flat, window=8, min_periods=4, min_vol=0.18, max_vol=0.20
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    hv_flat_py = compute_causal_daily_hv(
        df_flat, window=8, min_periods=4, min_vol=0.18, max_vol=0.20
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    pd.testing.assert_series_equal(
        hv_flat_rs, hv_flat_py, check_exact=False, rtol=1e-13, atol=1e-13
    )
    finite_vals = hv_flat_rs.dropna()
    assert not finite_vals.empty
    assert float(finite_vals.min()) >= 0.18
    assert float(finite_vals.max()) <= 0.20

    # Zero-lookahead shift(1) 0-ULP invariance under +50% same-day shock on cutoff session T.
    dates_all = sorted({ts.date().isoformat() for ts in pd.DatetimeIndex(df.index)})
    cutoff_d = dates_all[20]
    shocked = df.copy()
    mask_shock = pd.DatetimeIndex(shocked.index).strftime("%Y-%m-%d") >= cutoff_d
    shocked.loc[mask_shock, ["open", "high", "low", "close"]] *= 1.5
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    hv_base = compute_causal_daily_hv(df, window=10, min_periods=4)
    hv_shock = compute_causal_daily_hv(shocked, window=10, min_periods=4)
    keep_idx = hv_base.index <= cutoff_d
    assert np.array_equal(
        hv_base.loc[keep_idx].to_numpy(dtype=np.float64),
        hv_shock.loc[keep_idx].to_numpy(dtype=np.float64),
        equal_nan=True,
    )


def test_m13_compute_causal_daily_trend_regime_parity_and_causality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    from rth_backtest.strategies.institutional_short_dte.regime import (
        compute_causal_daily_trend_regime,
    )

    empty_df = pd.DataFrame(
        columns=["close"],
        index=pd.DatetimeIndex([], tz=ET_TZ, name="timestamp"),
    )
    bad_trend_kwargs: list[dict[str, Any]] = [
        {"fast_sessions": 4},
        {"fast_sessions": True},
        {"fast_sessions": 10, "slow_sessions": 5},
        {"fallback_bias": "INVALID"},
    ]
    for bad_kw in bad_trend_kwargs:
        with pytest.raises(ValueError):
            compute_causal_daily_trend_regime(empty_df, **bad_kw)

    # Construct 60 sessions: rising -> flat/chop -> sharp drop, plus pre/post-market noise.
    ts_list: list[pd.Timestamp] = []
    closes: list[float] = []
    d = date(2025, 1, 2)
    sess_i = 0
    while sess_i < 60:
        if d.weekday() >= 5:
            d += timedelta(days=1)
            continue
        if sess_i < 25:
            c_val = 100.0 + sess_i * 1.5
        elif sess_i < 35:
            c_val = 136.0 + ((-1) ** sess_i) * 4.0
        else:
            c_val = 135.0 - (sess_i - 35) * 3.0
        # Premarket/afterhours spikes that MUST be excluded.
        ts_list.append(to_et_timestamp(datetime.combine(d, time(8, 30, 0))))
        closes.append(999.0)
        ts_list.append(to_et_timestamp(datetime.combine(d, time(9, 30, 0))))
        closes.append(c_val - 0.5)
        ts_list.append(to_et_timestamp(datetime.combine(d, time(15, 55, 0))))
        closes.append(c_val)
        ts_list.append(to_et_timestamp(datetime.combine(d, time(16, 0, 0))))
        closes.append(1.0)
        sess_i += 1
        d += timedelta(days=1)

    df = pd.DataFrame({"close": closes}, index=pd.DatetimeIndex(ts_list, name="timestamp"))
    for fb in ("BEARISH", "BULLISH", "NEUTRAL"):
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        res_rs = compute_causal_daily_trend_regime(
            df, fast_sessions=10, slow_sessions=20, fallback_bias=fb
        )
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        res_py = compute_causal_daily_trend_regime(
            df, fast_sessions=10, slow_sessions=20, fallback_bias=fb
        )
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        assert res_rs == res_py
        assert next(iter(res_rs.values())) == fb
    seen_vals = set(res_rs.values())
    assert "BULLISH" in seen_vals
    assert "BEARISH" in seen_vals

    # shift(1) invariance under -25% afternoon crash on session T.
    all_dates = sorted(res_rs.keys())
    cutoff_d = all_dates[30]
    shocked = df.copy()
    et_idx = pd.DatetimeIndex(shocked.index)
    mask_t = (et_idx.strftime("%Y-%m-%d") == cutoff_d) & (et_idx.time >= time(12, 0))
    shocked.loc[mask_t, "close"] *= 0.75
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    res_shock = compute_causal_daily_trend_regime(
        shocked, fast_sessions=10, slow_sessions=20, fallback_bias="BEARISH"
    )
    assert res_shock[cutoff_d] == res_rs[cutoff_d]


# =============================================================================
# M14: equities.rs prepare_features & run_ticker_backtest / portfolio parity
# =============================================================================


def _make_reversal_session(
    sess_date: date,
    *,
    bar_minutes: int = 5,
    base_price: float = 100.0,
    is_long: bool = True,
    vol: float = 500_000.0,
) -> pd.DataFrame:
    """Build a synthetic RTH session with warmup-like bars and an engineered reversal."""
    n_bars = 390 // bar_minutes
    ts_list = [
        to_et_timestamp(
            datetime.combine(sess_date, time(9, 30, 0)) + timedelta(minutes=bar_minutes * k)
        )
        for k in range(n_bars)
    ]
    opens = np.full(n_bars, base_price, dtype=np.float64)
    highs = np.full(n_bars, base_price + 0.3, dtype=np.float64)
    lows = np.full(n_bars, base_price - 0.3, dtype=np.float64)
    closes = np.full(n_bars, base_price, dtype=np.float64)
    vols = np.full(n_bars, vol, dtype=np.float64)

    if is_long:
        # Bar 0 dips below rth_open; bar 1 reclaims above rth_open.
        lows[0] = base_price - 1.0
        highs[0] = base_price + 0.1
        closes[0] = base_price - 0.6
        opens[1] = base_price - 0.5
        lows[1] = base_price - 0.55
        highs[1] = base_price + 0.5
        closes[1] = base_price + 0.4
        vols[1] = vol * 2.5
        for k in range(2, n_bars):
            drift = 0.08 * (k - 1)
            opens[k] = base_price + 0.3 + drift
            lows[k] = opens[k] - 0.1
            highs[k] = opens[k] + 0.4
            closes[k] = opens[k] + 0.2
    else:
        highs[0] = base_price + 1.0
        lows[0] = base_price - 0.1
        closes[0] = base_price + 0.6
        opens[1] = base_price + 0.5
        highs[1] = base_price + 0.55
        lows[1] = base_price - 0.5
        closes[1] = base_price - 0.4
        vols[1] = vol * 2.5
        for k in range(2, n_bars):
            drift = 0.08 * (k - 1)
            opens[k] = base_price - 0.3 - drift
            highs[k] = opens[k] + 0.1
            lows[k] = opens[k] - 0.4
            closes[k] = opens[k] - 0.2

    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=pd.DatetimeIndex(ts_list, name="timestamp"),
    )


def _build_synthetic_equity_universe(
    n_sessions: int = 140,
    *,
    bar_minutes: int = 5,
    symbols: tuple[str, ...] = ("AAA", "BBB"),
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(12345)
    out: dict[str, pd.DataFrame] = {}
    for s_idx, sym in enumerate(symbols):
        frames: list[pd.DataFrame] = []
        d = date(2024, 6, 3)
        px = 100.0 + s_idx * 40.0
        count = 0
        while count < n_sessions:
            if d.weekday() >= 5:
                d += timedelta(days=1)
                continue
            is_long = (count + s_idx) % 2 == 0
            vol = float(rng.integers(200_000, 600_000))
            sess = _make_reversal_session(
                d, bar_minutes=bar_minutes, base_price=px, is_long=is_long, vol=vol
            )
            # Inject realistic intraday whipsaw on some sessions.
            if count % 5 == 0 and len(sess) > 12:
                sess.iloc[5, sess.columns.get_loc("low")] -= 2.0
                sess.iloc[5, sess.columns.get_loc("high")] += 2.0
            frames.append(sess)
            px = max(20.0, px + float(rng.normal(0.0, 1.5)))
            count += 1
            d += timedelta(days=1)
        out[sym] = pd.concat(frames).sort_index()
    return out


def test_m14_multiticker_140_session_parity_across_vwap_and_timeframes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    from rth_backtest.engine import (
        EngineTimeframe,
        StrategyConfig,
        prepare_features,
        run_portfolio_backtest,
    )

    tf_cases: tuple[tuple[EngineTimeframe, int], ...] = (("5m", 5), ("15m", 15))
    for tf_val, bar_m in tf_cases:
        universe = _build_synthetic_equity_universe(140, bar_minutes=bar_m, symbols=("AAA", "BBB"))
        for vwap_mode in ("off", "avoid_opposing", "strict_confluence"):
            cfg = StrategyConfig(
                timeframe=tf_val,
                vwap_mode=vwap_mode,
                min_disp_atr=0.05,
                max_disp_atr=5.0,
                min_session_rvol=0.5,
                min_bar_rvol=0.5,
                max_stop_atr=5.0,
            )
            monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
            feat_rs = prepare_features(universe["AAA"], cfg)
            res_rs = run_portfolio_backtest(universe, cfg)

            monkeypatch.setenv("RTH_DISABLE_RUST", "1")
            feat_py = prepare_features(universe["AAA"], cfg)
            res_py = run_portfolio_backtest(universe, cfg)
            monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

            pd.testing.assert_frame_equal(
                feat_rs, feat_py, check_exact=False, rtol=1e-13, atol=1e-13
            )
            assert len(res_rs.trades) > 0
            assert len(res_rs.trades) == len(res_py.trades)
            for t_rs, t_py in zip(res_rs.trades, res_py.trades, strict=True):
                assert t_rs.symbol == t_py.symbol
                assert t_rs.direction == t_py.direction
                assert t_rs.session_date == t_py.session_date
                assert t_rs.exit_reason == t_py.exit_reason
                assert t_rs.shares == t_py.shares
                assert t_rs.bars_held == t_py.bars_held
                assert math.isclose(t_rs.net_pnl, t_py.net_pnl, rel_tol=1e-12, abs_tol=1e-11)
            assert math.isclose(
                res_rs.summary.net_pnl,
                res_py.summary.net_pnl,
                rel_tol=1e-12,
                abs_tol=1e-11,
            )

    # Also test 1m timeframe parity on a shorter 40-session universe (390 bars/session).
    u_1m = _build_synthetic_equity_universe(40, bar_minutes=1, symbols=("AAA",))
    cfg_1m = StrategyConfig(
        timeframe="1m",
        trigger_start_time="09:30",
        vwap_mode="off",
        min_disp_atr=0.01,
        max_disp_atr=5.0,
        min_session_rvol=0.5,
        min_bar_rvol=0.5,
        max_stop_atr=5.0,
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    res_1m_rs = run_portfolio_backtest(u_1m, cfg_1m)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    res_1m_py = run_portfolio_backtest(u_1m, cfg_1m)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert len(res_1m_rs.trades) == len(res_1m_py.trades)
    assert len(res_1m_rs.trades) > 0
    assert math.isclose(
        res_1m_rs.summary.net_pnl,
        res_1m_py.summary.net_pnl,
        rel_tol=1e-12,
        abs_tol=1e-11,
    )


def _make_single_session_feat(
    *,
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    vols: list[float] | None = None,
    atr14: float = 2.0,
    rth_open: float = 100.0,
    ema_vals: list[float] | None = None,
) -> pd.DataFrame:
    n = len(opens)
    ts_list = [
        to_et_timestamp(datetime(2025, 5, 1, 9, 30, 0) + timedelta(minutes=5 * k))
        for k in range(n)
    ]
    v_arr = vols if vols is not None else [500_000.0] * n
    e_arr = ema_vals if ema_vals is not None else [100.0] * n
    return pd.DataFrame(
        {
            "open": np.asarray(opens, dtype=np.float64),
            "high": np.asarray(highs, dtype=np.float64),
            "low": np.asarray(lows, dtype=np.float64),
            "close": np.asarray(closes, dtype=np.float64),
            "volume": np.asarray(v_arr, dtype=np.float64),
            "session_date": ["2025-05-01"] * n,
            "bar_time": [ts.strftime("%H:%M") for ts in ts_list],
            "atr14": np.full(n, atr14, dtype=np.float64),
            "rth_open": np.full(n, rth_open, dtype=np.float64),
            "cum_vol": np.cumsum(v_arr),
            "vwap": np.full(n, rth_open, dtype=np.float64),
            "avg_cum_vol_tod": np.full(n, 200_000.0, dtype=np.float64),
            "session_rvol": np.full(n, 2.0, dtype=np.float64),
            "avg_bar_vol_tod": np.full(n, 500_000.0, dtype=np.float64),
            "bar_rvol": np.full(n, 2.0, dtype=np.float64),
            "ema_runner": np.asarray(e_arr, dtype=np.float64),
            "causal_hv": np.full(n, 0.25, dtype=np.float64),
            "valid_session": np.ones(n, dtype=bool),
        },
        index=pd.DatetimeIndex(ts_list, name="timestamp"),
    )


def _assert_trades_identical(
    feat: pd.DataFrame,
    cfg: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> list[Any]:
    from rth_backtest.engine import run_ticker_backtest

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    t_rs = run_ticker_backtest("TST", pd.DataFrame(), cfg, precomputed_df=feat)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    t_py = run_ticker_backtest("TST", pd.DataFrame(), cfg, precomputed_df=feat)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert len(t_rs) == len(t_py)
    assert len(t_rs) >= 1
    for a, b in zip(t_rs, t_py, strict=True):
        assert a.direction == b.direction
        assert a.shares == b.shares
        assert a.risk_shares == b.risk_shares
        assert a.exit_reason == b.exit_reason
        assert a.scale1_hit == b.scale1_hit
        assert a.scale2_hit == b.scale2_hit
        assert a.bars_held == b.bars_held
        assert a.trigger_time == b.trigger_time
        assert a.entry_time == b.entry_time
        assert a.exit_time == b.exit_time
        assert math.isclose(a.entry_fill_price, b.entry_fill_price, rel_tol=1e-13, abs_tol=1e-13)
        assert math.isclose(a.gross_pnl, b.gross_pnl, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(a.net_pnl, b.net_pnl, rel_tol=1e-12, abs_tol=1e-12)
    return t_rs


def test_m14_execution_edge_cases_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    from rth_backtest.engine import StrategyConfig

    base_kw: dict[str, Any] = {
        "timeframe": "5m",
        "trigger_start_time": "09:30",
        "trigger_end_time": "11:00",
        "eod_flatten_time": "15:50",
        "vwap_mode": "off",
        "min_disp_atr": 0.1,
        "max_disp_atr": 5.0,
        "min_session_rvol": 1.0,
        "min_bar_rvol": 1.0,
        "stop_buffer_atr": 0.0,
        "max_stop_atr": 5.0,
        "scale1_r": 1.5,
        "scale1_pct": 0.5,
        "scale2_r": 2.5,
        "scale2_pct": 0.25,
        "time_stop_bars": 3,
        "time_stop_min_mfe_r": 0.5,
        "max_bar_vol_pct": 0.01,
        "slippage_bps": 3.0,
        "slippage_atr_mult": 0.005,
        "stop_slippage_mult": 1.5,
        "commission_per_share": 0.005,
        "limit_trade_through": 0.01,
        "conservative_same_bar_be": True,
    }

    # 1. round_ties_even scaling across shares in {1,2,3,4,5,7} + scale1_full & scale2_full.
    for target_shares in (1, 2, 3, 4, 5, 7):
        feat_s = _make_single_session_feat(
            opens=[100.0, 99.5, 100.0, 101.6, 102.6],
            highs=[100.2, 100.6, 101.7, 102.8, 102.7],
            lows=[99.0, 99.5, 100.0, 101.5, 102.4],
            closes=[99.5, 100.5, 101.6, 102.6, 102.5],
        )
        cfg_s = StrategyConfig(**{**base_kw, "dollar_risk": float(target_shares)})
        ts = _assert_trades_identical(feat_s, cfg_s, monkeypatch)
        assert ts[0].shares == target_shares
        if target_shares == 1:
            assert ts[0].exit_reason == "scale1_full"
        elif target_shares == 2:
            assert ts[0].exit_reason == "scale2_full"

    # 2. IEEE-754 boundary: 100.0 // 0.20 == 499 shares.
    feat_ieee = _make_single_session_feat(
        opens=[100.0, 99.9, 100.0, 100.0],
        highs=[100.05, 100.1, 100.1, 100.05],
        lows=[99.8, 99.9, 99.95, 99.95],
        closes=[99.9, 100.05, 100.05, 100.0],
        vols=[100_000.0] * 4,
    )
    cfg_ieee = StrategyConfig(**{**base_kw, "dollar_risk": 100.0})
    ts_ieee = _assert_trades_identical(feat_ieee, cfg_ieee, monkeypatch)
    assert ts_ieee[0].risk_shares == 499

    # 3. Gap-through initial_stop & be_stop with 1.5x stop slippage.
    feat_gap_init = _make_single_session_feat(
        opens=[100.0, 99.5, 100.0, 98.0],
        highs=[100.2, 100.6, 100.2, 98.5],
        lows=[99.0, 99.5, 99.8, 97.5],
        closes=[99.5, 100.5, 100.1, 98.0],
    )
    ts_gi = _assert_trades_identical(feat_gap_init, StrategyConfig(**base_kw), monkeypatch)
    assert ts_gi[0].exit_reason == "initial_stop"

    feat_gap_be = _make_single_session_feat(
        opens=[100.0, 99.5, 100.0, 99.2],
        highs=[100.2, 100.6, 101.8, 99.5],
        lows=[99.0, 99.5, 100.0, 99.0],
        closes=[99.5, 100.5, 101.6, 99.3],
    )
    ts_gbe = _assert_trades_identical(feat_gap_be, StrategyConfig(**base_kw), monkeypatch)
    assert ts_gbe[0].exit_reason == "be_stop"

    # 4. limit_trade_through: exact touch rejected vs +$0.01 fill.
    feat_touch = _make_single_session_feat(
        opens=[100.0, 99.5, 100.0, 101.0],
        highs=[100.2, 100.6, 101.50, 101.2],
        lows=[99.0, 99.5, 100.0, 100.5],
        closes=[99.5, 100.5, 101.1, 101.0],
    )
    ts_touch = _assert_trades_identical(feat_touch, StrategyConfig(**base_kw), monkeypatch)
    assert not ts_touch[0].scale1_hit

    feat_through = _make_single_session_feat(
        opens=[100.0, 99.5, 100.0, 101.0],
        highs=[100.2, 100.6, 101.51, 101.2],
        lows=[99.0, 99.5, 100.0, 100.5],
        closes=[99.5, 100.5, 101.1, 101.0],
    )
    ts_through = _assert_trades_identical(feat_through, StrategyConfig(**base_kw), monkeypatch)
    assert ts_through[0].scale1_hit

    # 5. conservative_same_bar_be: marubozu survives vs k==entry wick vs k>entry touch.
    feat_maru = _make_single_session_feat(
        opens=[100.0, 99.5, 100.0, 101.0],
        highs=[100.2, 100.6, 102.0, 101.5],
        lows=[99.0, 99.5, 100.0, 100.5],
        closes=[99.5, 100.5, 101.6, 101.0],
    )
    ts_m = _assert_trades_identical(feat_maru, StrategyConfig(**base_kw), monkeypatch)
    assert ts_m[0].exit_reason == "eod_flatten"

    feat_wick = _make_single_session_feat(
        opens=[100.0, 99.5, 100.0, 101.0],
        highs=[100.2, 100.6, 102.0, 101.5],
        lows=[99.0, 99.5, 99.9, 100.5],
        closes=[99.5, 100.5, 101.6, 101.0],
    )
    ts_w = _assert_trades_identical(feat_wick, StrategyConfig(**base_kw), monkeypatch)
    assert ts_w[0].exit_reason == "same_bar_be_stop"

    feat_later_touch = _make_single_session_feat(
        opens=[100.0, 99.5, 100.0, 100.5],
        highs=[100.2, 100.6, 100.4, 102.0],
        lows=[99.0, 99.5, 99.8, 100.0],
        closes=[99.5, 100.5, 100.3, 101.6],
    )
    ts_lt = _assert_trades_identical(feat_later_touch, StrategyConfig(**base_kw), monkeypatch)
    assert ts_lt[0].exit_reason == "same_bar_be_stop"

    # 6. time_stop and ema_trail.
    feat_tstop = _make_single_session_feat(
        opens=[100.0, 99.5, 100.0, 100.1, 100.2, 100.1],
        highs=[100.2, 100.6, 100.3, 100.3, 100.3, 100.3],
        lows=[99.0, 99.5, 99.9, 99.9, 99.9, 99.9],
        closes=[99.5, 100.5, 100.1, 100.2, 100.1, 100.1],
    )
    ts_t = _assert_trades_identical(feat_tstop, StrategyConfig(**base_kw), monkeypatch)
    assert ts_t[0].exit_reason == "time_stop"

    feat_ema = _make_single_session_feat(
        opens=[100.0, 99.5, 100.0, 102.0, 102.2],
        highs=[100.2, 100.6, 102.8, 102.5, 102.4],
        lows=[99.0, 99.5, 100.0, 101.5, 101.0],
        closes=[99.5, 100.5, 102.6, 101.8, 101.2],
        ema_vals=[100.0, 100.0, 101.0, 102.0, 102.0],
    )
    ts_e = _assert_trades_identical(feat_ema, StrategyConfig(**base_kw), monkeypatch)
    assert ts_e[0].exit_reason == "ema_trail"

    # 7. volume_capped=True (causal bar i volume != bar i + 1 volume).
    feat_vol_cap = _make_single_session_feat(
        opens=[100.0, 99.5, 100.0, 101.0],
        highs=[100.2, 100.6, 101.2, 101.2],
        lows=[99.0, 99.5, 99.9, 100.5],
        closes=[99.5, 100.5, 101.0, 101.0],
        vols=[100_000.0, 5_000.0, 50_000.0, 100_000.0],
    )
    cfg_vc = StrategyConfig(**{**base_kw, "dollar_risk": 100.0, "max_bar_vol_pct": 0.01})
    ts_vc = _assert_trades_identical(feat_vol_cap, cfg_vc, monkeypatch)
    assert ts_vc[0].volume_capped is True
    assert ts_vc[0].risk_shares == 100
    assert ts_vc[0].max_vol_shares == 50
    assert ts_vc[0].shares == 50

    # 8. CARR-ratio float_divmod regression (100.0 // 0.8528734319041646 == 117 shares).
    carr_risk = 0.8528734319041646
    feat_carr = _make_single_session_feat(
        opens=[carr_risk, carr_risk * 0.5, carr_risk, carr_risk * 1.1],
        highs=[carr_risk * 1.2, carr_risk * 1.4, carr_risk * 1.5, carr_risk * 1.3],
        lows=[0.0, carr_risk * 0.5, carr_risk * 0.9, carr_risk * 1.05],
        closes=[carr_risk * 0.5, carr_risk * 1.2, carr_risk * 1.3, carr_risk * 1.2],
        vols=[100_000.0] * 4,
        atr14=2.0,
        rth_open=carr_risk,
    )
    cfg_carr = StrategyConfig(
        **{**base_kw, "dollar_risk": 100.0, "min_disp_atr": 0.0, "max_stop_atr": 5.0}
    )
    ts_carr = _assert_trades_identical(feat_carr, cfg_carr, monkeypatch)
    assert ts_carr[0].risk_per_share == carr_risk
    assert ts_carr[0].risk_shares == 117
    assert ts_carr[0].shares == 117

    # 9. Brute-force 5,000-pair (v, w) float // float fuzz parity against CPython.
    import random as _random

    core = get_rust_core()
    assert core is not None
    rng = _random.Random(20260101)
    pairs: list[tuple[float, float]] = [
        (100.0, 0.8528734319041646),
        (100.0, 0.2),
        (100.0, 0.25),
    ]
    for _ in range(4997):
        pairs.append((rng.uniform(0.01, 10_000.0), rng.uniform(0.01, 100.0)))

    # Reuse pre-allocated 4-bar buffers so all 5,000 pairs run in milliseconds.
    idx_fz = pd.DatetimeIndex(
        [
            "2025-06-02T13:30:00Z",
            "2025-06-02T13:35:00Z",
            "2025-06-02T13:40:00Z",
            "2025-06-02T13:45:00Z",
        ]
    )
    ts_ns_fz = np.asarray(idx_fz.as_unit("ns").asi8, dtype=np.int64)
    vols_fz = np.full(4, 1e12, dtype=np.float64)
    atr_fz = np.full(4, 200.0, dtype=np.float64)
    vwap_fz = np.full(4, 1.0, dtype=np.float64)
    rvol_fz = np.full(4, 2.0, dtype=np.float64)
    ema_fz = np.full(4, 1.0, dtype=np.float64)
    valid_fz = np.full(4, 1, dtype=np.uint8)
    for v_val, w_val in pairs:
        expected = int(v_val // w_val)
        opens_fz = np.array([w_val, w_val * 0.5, w_val, w_val * 1.1], dtype=np.float64)
        highs_fz = np.array([w_val * 1.2, w_val * 1.4, w_val * 1.5, w_val * 1.3], dtype=np.float64)
        lows_fz = np.array([0.0, w_val * 0.5, w_val * 0.9, w_val * 1.05], dtype=np.float64)
        closes_fz = np.array([w_val * 0.5, w_val * 1.2, w_val * 1.3, w_val * 1.2], dtype=np.float64)
        rth_open_fz = np.full(4, w_val, dtype=np.float64)
        res_fz = core.simulate_equities_ticker_fast(
            ts_ns_fz,
            opens_fz,
            highs_fz,
            lows_fz,
            closes_fz,
            vols_fz,
            atr_fz,
            rth_open_fz,
            vwap_fz,
            vols_fz,
            rvol_fz,
            rvol_fz,
            ema_fz,
            valid_fz,
            5,
            "09:30",
            "11:00",
            "15:50",
            0.0,
            5.0,
            1.0,
            1.0,
            "off",
            0.0,
            0.0,
            5.0,
            1.5,
            0.5,
            2.5,
            0.25,
            3,
            0.5,
            v_val,
            0.01,
            0.0,
            0.0,
            1.5,
            0.0,
            0.01,
            True,
        )
        if expected > 0:
            assert len(res_fz) == 1, f"Missing trade for ({v_val!r}, {w_val!r})"
            assert res_fz[0][15] == expected, (
                f"Mismatch for ({v_val!r}, {w_val!r}): {res_fz[0][15]} != {expected}"
            )
        else:
            assert len(res_fz) == 0, f"Unexpected trade for ({v_val!r}, {w_val!r})"

    # 10. P2C-LOW-01: StrategyConfig.__post_init__ rejects invalid/bool/non-finite fields.
    with pytest.raises(ValueError, match="vwap_mode"):
        StrategyConfig(**{**base_kw, "vwap_mode": "invalid"})
    with pytest.raises(ValueError, match="rvol_min_periods"):
        StrategyConfig(**{**base_kw, "rvol_lookback_days": 5, "rvol_min_periods": 6})
    with pytest.raises(ValueError, match="positive integer"):
        StrategyConfig(**{**base_kw, "atr_period": True})
    with pytest.raises(ValueError, match="finite"):
        StrategyConfig(**{**base_kw, "dollar_risk": float("nan")})
    with pytest.raises(ValueError, match=">= 0"):
        StrategyConfig(**{**base_kw, "slippage_bps": -1.0})
    with pytest.raises(ValueError, match="> 0"):
        StrategyConfig(**{**base_kw, "scale1_r": 0.0})
    with pytest.raises(ValueError, match="min_disp_atr"):
        StrategyConfig(**{**base_kw, "min_disp_atr": 1.0, "max_disp_atr": 0.5})


def test_m14_prepared_universe_slice_and_hide_the_future_corruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    from rth_backtest.engine import PreparedBacktestUniverse, StrategyConfig

    base_u = _build_synthetic_equity_universe(60, bar_minutes=5, symbols=("AAA", "BBB"))
    all_dates = sorted(
        {ts.date().isoformat() for df in base_u.values() for ts in pd.DatetimeIndex(df.index)}
    )
    start_d = all_dates[25]
    cutoff_d = all_dates[45]

    corrupted_u: dict[str, pd.DataFrame] = {}
    for sym, df in base_u.items():
        c = df.copy()
        after_mask = pd.DatetimeIndex(c.index).strftime("%Y-%m-%d") > cutoff_d
        c.loc[after_mask, ["open", "high", "low", "close"]] *= 10.0
        c.loc[after_mask, "volume"] *= 100.0
        corrupted_u[sym] = c

    cfg = StrategyConfig(
        timeframe="5m",
        vwap_mode="strict_confluence",
        min_disp_atr=0.05,
        max_disp_atr=5.0,
        min_session_rvol=0.5,
        min_bar_rvol=0.5,
        max_stop_atr=5.0,
    )

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    prep_base_rs = PreparedBacktestUniverse(base_u, timeframe="5m")
    prep_corr_rs = PreparedBacktestUniverse(corrupted_u, timeframe="5m")
    res_base_rs = prep_base_rs.run(cfg, start_date=start_d, end_date=cutoff_d)
    res_corr_rs = prep_corr_rs.run(cfg, start_date=start_d, end_date=cutoff_d)

    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    prep_base_py = PreparedBacktestUniverse(base_u, timeframe="5m")
    res_base_py = prep_base_py.run(cfg, start_date=start_d, end_date=cutoff_d)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

    # 0-ULP feature bit-identity for all bars <= cutoff_d.
    for sym in ("AAA", "BBB"):
        f_base = prep_base_rs.get_features(cfg)[sym]
        f_corr = prep_corr_rs.get_features(cfg)[sym]
        m = f_base["session_date"] <= cutoff_d
        for col in (
            "atr14",
            "rth_open",
            "cum_vol",
            "vwap",
            "avg_cum_vol_tod",
            "session_rvol",
            "avg_bar_vol_tod",
            "bar_rvol",
            "ema_runner",
            "causal_hv",
        ):
            assert np.array_equal(
                f_base.loc[m, col].to_numpy(dtype=np.float64),
                f_corr.loc[m, col].to_numpy(dtype=np.float64),
                equal_nan=True,
            )

    assert len(res_base_rs.trades) > 0
    assert len(res_base_rs.trades) == len(res_corr_rs.trades) == len(res_base_py.trades)
    for t_b, t_c, t_p in zip(
        res_base_rs.trades, res_corr_rs.trades, res_base_py.trades, strict=True
    ):
        assert t_b.net_pnl == t_c.net_pnl
        assert t_b.exit_reason == t_c.exit_reason == t_p.exit_reason
        assert math.isclose(t_b.net_pnl, t_p.net_pnl, rel_tol=1e-12, abs_tol=1e-11)


# =============================================================================
# M15: RustSetupStateMachine & alignment/overextension gates end-to-end parity
# =============================================================================


def _assert_short_dte_results_equal(
    rs_res: Any,
    py_res: Any,
    *,
    tol: float = 1e-10,
) -> None:
    _assert_records_close(rs_res.portfolio.trades, py_res.portfolio.trades, tol=tol)
    _assert_records_close(
        rs_res.portfolio.rejected_trades, py_res.portfolio.rejected_trades, tol=tol
    )
    _assert_records_close(rs_res.telemetry_records, py_res.telemetry_records, tol=tol)
    _assert_equity_curve_close(
        rs_res.portfolio.equity_curve, py_res.portfolio.equity_curve, tol=tol
    )
    assert rs_res.vix_vwap_mode == py_res.vix_vwap_mode


def _make_call_setup_universe(
    days: list[date],
    *,
    spy_base: float = 600.0,
    qqq_base: float = 500.0,
    vix_base: float = 16.0,
    trigger_days: tuple[date, ...],
    tick_level: float = 450.0,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    spy = _make_rth_bars(days, base_price=spy_base, volume=100_000.0)
    qqq = _make_rth_bars(days, base_price=qqq_base, volume=100_000.0)
    rsp = _make_rth_bars(days, base_price=200.0, volume=100_000.0)
    vix = _make_rth_bars(days, base_price=vix_base, volume=0.0)
    tick_1m = _make_rth_bars(days, base_price=tick_level, volume=0.0, timeframe_minutes=1)

    spy_dates = pd.DatetimeIndex(spy.index).date
    for d_i in days:
        m_d = spy_dates == d_i
        spy.loc[m_d, ["open", "high", "low", "close"]] = [
            spy_base,
            spy_base + 0.30,
            spy_base - 0.30,
            spy_base,
        ]
        qqq.loc[m_d, ["open", "high", "low", "close"]] = [
            qqq_base,
            qqq_base + 0.25,
            qqq_base - 0.25,
            qqq_base,
        ]
        rsp.loc[m_d, ["open", "high", "low", "close"]] = [200.0, 200.15, 199.85, 200.0]

    for d_i in trigger_days:
        idx_d = days.index(d_i)
        if idx_d > 0:
            prev_d = days[idx_d - 1]
            ts_prev_hi = to_et_timestamp(datetime.combine(prev_d, time(14, 0, 0)))
            spy.loc[ts_prev_hi, ["open", "high", "low", "close"]] = [
                spy_base + 2.0,
                spy_base + 7.0,
                spy_base + 1.5,
                spy_base + 3.0,
            ]
        # Sweep below PDL / ONL and reclaim with stopping hammer / pullback
        ts_930 = to_et_timestamp(datetime.combine(d_i, time(9, 30, 0)))
        spy.loc[ts_930, ["open", "high", "low", "close", "volume"]] = [
            spy_base,
            spy_base + 0.8,
            spy_base - 1.2,
            spy_base + 0.1,
            240_000.0,
        ]
        ts_935 = to_et_timestamp(datetime.combine(d_i, time(9, 35, 0)))
        spy.loc[ts_935, ["open", "high", "low", "close", "volume"]] = [
            spy_base - 0.2,
            spy_base + 0.3,
            spy_base - 1.1,
            spy_base + 0.2,
            260_000.0,
        ]
        ts_940 = to_et_timestamp(datetime.combine(d_i, time(9, 40, 0)))
        spy.loc[ts_940, ["open", "high", "low", "close", "volume"]] = [
            spy_base - 0.1,
            spy_base + 0.4,
            spy_base - 0.9,
            spy_base + 0.3,
            190_000.0,
        ]
        ts_945 = to_et_timestamp(datetime.combine(d_i, time(9, 45, 0)))
        spy.loc[ts_945, ["open", "high", "low", "close", "volume"]] = [
            spy_base + 0.25,
            spy_base + 0.55,
            spy_base - 0.35,
            spy_base + 0.45,
            150_000.0,
        ]
        # Follow-through rally + pullback near VWAP for CALL_SETUP_B
        for k, (hh, mm) in enumerate(
            ((9, 50), (9, 55), (10, 0), (10, 5), (10, 10), (10, 15), (10, 20), (10, 25))
        ):
            ts_k = to_et_timestamp(datetime.combine(d_i, time(hh, mm, 0)))
            lift = 0.5 + 0.4 * float(k) if k not in (3, 4) else 0.15
            vol_k = 80_000.0 if k in (3, 4) else 170_000.0
            spy.loc[ts_k, ["open", "high", "low", "close", "volume"]] = [
                spy_base + lift - 0.15,
                spy_base + lift + 0.30,
                spy_base + lift - 0.25,
                spy_base + lift + 0.15,
                vol_k,
            ]
        # QQQ / RSP bullish above VWAP
        for hh, mm in ((9, 30), (9, 35), (9, 40), (9, 45), (9, 50), (9, 55), (10, 0), (10, 5)):
            ts_k = to_et_timestamp(datetime.combine(d_i, time(hh, mm, 0)))
            qqq.loc[ts_k, ["open", "high", "low", "close"]] = [
                qqq_base + 1.0,
                qqq_base + 2.0,
                qqq_base + 0.8,
                qqq_base + 1.8,
            ]
            rsp.loc[ts_k, ["open", "high", "low", "close"]] = [201.0, 202.0, 200.8, 201.8]
            vix.loc[ts_k, ["open", "high", "low", "close"]] = [
                vix_base - 1.5,
                vix_base - 1.3,
                vix_base - 1.8,
                vix_base - 1.6,
            ]
    return {"SPY": spy, "QQQ": qqq}, vix, tick_1m, rsp


def test_m15_setup_state_machine_put_b_and_call_modes_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    days = _weekday_dates(date(2025, 5, 5), 16)
    trig = days[12]
    prev_d = days[11]
    # Use min_iv=0.22 so synthetic chains have rich strikes in the delta band on flat test bars.
    def _m15_port() -> CausalSyntheticChainAdapter:
        return CausalSyntheticChainAdapter(
            risk_free_rate=0.045,
            dividend_yield=0.0,
            min_half_spread=0.01,
            spread_pct_of_mid=0.002,
            min_iv=0.22,
        )

    assert runner_mod.can_use_rust_short_dte_kernel(_m15_port(), ("SPY", "QQQ")) is True

    # 1) PUT_SETUP_B: simultaneous PDL (599.40) & ONL (599.10) insertion-order tie-break
    #    + pre-update min_approach_rvol dryup ordering (bars_elapsed==2 must NOT fire early).
    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(days, trigger_days=(trig,))
    breadth_5m = bars_5m.pop("RSP")
    spy_5m = bars_5m["SPY"].copy()
    qqq_5m = bars_5m["QQQ"]

    # Ensure prior day low is exactly PDL = 599.40 (all other prev bars >= 599.70)
    prev_mask = pd.DatetimeIndex(spy_5m.index).date == prev_d
    spy_5m.loc[prev_mask, ["open", "high", "low", "close"]] = [600.0, 600.3, 599.7, 600.0]
    ts_pdl = to_et_timestamp(datetime.combine(prev_d, time(14, 0, 0)))
    spy_5m.loc[ts_pdl, ["open", "high", "low", "close"]] = [599.8, 600.0, 599.40, 599.7]
    # Add overnight pre-market bar on trigger day -> ONL = 599.10 (distinct from PDL = 599.40)
    ts_onl = to_et_timestamp(datetime.combine(trig, time(9, 0, 0)))
    spy_5m.loc[ts_onl] = [599.50, 599.90, 599.10, 599.50, 50_000.0]
    spy_5m = spy_5m.sort_index()

    # Keep 09:30..09:40 above PDL so both PDL & ONL break simultaneously at 09:45 (09:50 close)
    for hh, mm in ((9, 30), (9, 35), (9, 40)):
        ts_k = to_et_timestamp(datetime.combine(trig, time(hh, mm, 0)))
        spy_5m.loc[ts_k, ["open", "high", "low", "close", "volume"]] = [
            599.8,
            600.2,
            599.55,
            599.75,
            100_000.0,
        ]
    # Break bar (09:45 -> close 09:50): breaks BOTH PDL(599.40) and ONL(599.10) with high RVOL
    ts_brk = to_et_timestamp(datetime.combine(trig, time(9, 45, 0)))
    spy_5m.loc[ts_brk, ["open", "high", "low", "close", "volume"]] = [
        599.60,
        599.70,
        598.80,
        598.90,
        300_000.0,
    ]
    # bars_elapsed==1 (09:50 -> close 09:55): neutral high-RVOL bar (min_approach_rvol >= break)
    ts_e1 = to_et_timestamp(datetime.combine(trig, time(9, 50, 0)))
    spy_5m.loc[ts_e1, ["open", "high", "low", "close", "volume"]] = [
        598.85,
        598.95,
        598.70,
        598.90,
        350_000.0,
    ]
    # bars_elapsed==2 (09:55 -> close 10:00): simultaneous retest + bearish close + LOW volume.
    # Pre-update dryup check sees min_approach_rvol >= break_rvol -> MUST NOT fire here!
    ts_e2 = to_et_timestamp(datetime.combine(trig, time(9, 55, 0)))
    spy_5m.loc[ts_e2, ["open", "high", "low", "close", "volume"]] = [
        599.00,
        599.42,
        598.70,
        598.85,
        50_000.0,
    ]
    # bars_elapsed==3 (10:00 -> close 10:05): simultaneous retest + bearish close.
    # NOW min_approach_rvol (from 09:55) < break_rvol -> FIRES PUT_SETUP_B on PDL (insertion order)!
    ts_e3 = to_et_timestamp(datetime.combine(trig, time(10, 0, 0)))
    spy_5m.loc[ts_e3, ["open", "high", "low", "close", "volume"]] = [
        599.00,
        599.42,
        598.70,
        598.80,
        180_000.0,
    ]
    # Keep follow-through bars bearish so trade fills and runs cleanly
    for k, (hh, mm) in enumerate(((10, 5), (10, 10), (10, 15), (10, 20))):
        ts_k = to_et_timestamp(datetime.combine(trig, time(hh, mm, 0)))
        drop = 598.5 - 0.5 * float(k)
        spy_5m.loc[ts_k, ["open", "high", "low", "close", "volume"]] = [
            drop + 0.1,
            drop + 0.2,
            drop - 0.4,
            drop - 0.2,
            150_000.0,
        ]
    # Align QQQ, VIX, and breadth bearish throughout the trigger morning
    for hh, mm in ((9, 45), (9, 50), (9, 55), (10, 0), (10, 5)):
        ts_k = to_et_timestamp(datetime.combine(trig, time(hh, mm, 0)))
        qqq_5m.loc[ts_k, ["open", "high", "low", "close"]] = [498.0, 498.3, 497.5, 497.6]
        breadth_5m.loc[ts_k, ["open", "high", "low", "close"]] = [197.5, 197.8, 197.0, 197.1]
        vix_5m.loc[ts_k, ["open", "high", "low", "close"]] = [21.5, 22.0, 21.3, 21.8]
    bars_5m["SPY"] = spy_5m

    put_cfg = InstitutionalOptionsConfig(
        account_equity=75_000.0,
        primary_symbols=("SPY",),
        shadow_mode_log_inside_hvn=True,
        layer1=Layer1Config(),
        layer2=Layer2Config(
            enable_put_setup_a=False,
            enable_put_setup_b=True,
            enable_call_setup_a=False,
            put_require_breadth_below_vwap=True,
            put_setup_b_require_retest_volume_dryup=True,
            retest_max_bars=5,
            macro_pivot_stop_buffer_dollars=2.0,
            chart_stop_buffer_pct=0.0005,
        ),
        layer3=Layer3Config(default_dte_tier="1_2_DTE"),
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_put = InstitutionalShortDteRunner(put_cfg, chain_port=_m15_port()).run(
        bars_5m, vix_5m=vix_5m, tick_1m=tick_1m, breadth_5m=breadth_5m
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_put = InstitutionalShortDteRunner(put_cfg, chain_port=_m15_port()).run(
        bars_5m, vix_5m=vix_5m, tick_1m=tick_1m, breadth_5m=breadth_5m
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert len(rs_put.portfolio.trades) >= 1
    assert any(t.setup_type == "PUT_SETUP_B" for t in rs_put.telemetry_records)
    put_b_tel = next(t for t in rs_put.telemetry_records if t.setup_type == "PUT_SETUP_B")
    put_b_tr = next(
        tr
        for tr in rs_put.portfolio.trades
        if tr.entry_time == to_et_timestamp(put_b_tel.entry_timestamp_et)
    )
    # Kills pre-update dryup mutant (would fire at 10:00 ET close instead of 10:05 ET close)
    assert to_et_timestamp(put_b_tel.entry_timestamp_et) == to_et_timestamp(
        datetime.combine(trig, time(10, 5, 0))
    )
    # Kills insertion-order mutant (PDL=599.40 + 2.0 = 601.40 vs ONL=599.10 + ~0.30)
    assert math.isclose(put_b_tr.stop_price, 601.40, abs_tol=1e-9)
    _assert_short_dte_results_equal(rs_put, py_put)

    # 2) CALL_SETUP_A: simultaneous PDL (600.20) & ONL (599.90) insertion-order tie-break
    c_bars, c_vix, c_tick, c_rsp = _make_call_setup_universe(days, trigger_days=(trig,))
    c_spy = c_bars["SPY"].copy()
    c_prev_mask = pd.DatetimeIndex(c_spy.index).date == prev_d
    c_spy.loc[c_prev_mask, ["open", "high", "low", "close"]] = [600.5, 600.9, 600.4, 600.6]
    c_spy.loc[ts_pdl, ["open", "high", "low", "close"]] = [600.5, 600.7, 600.20, 600.5]
    c_spy.loc[ts_onl] = [600.20, 600.60, 599.90, 600.30, 50_000.0]
    c_spy = c_spy.sort_index()
    for hh, mm in ((9, 30), (9, 35)):
        ts_k = to_et_timestamp(datetime.combine(trig, time(hh, mm, 0)))
        c_spy.loc[ts_k, ["open", "high", "low", "close", "volume"]] = [
            600.40,
            600.60,
            600.30,
            600.45,
            50_000.0,
        ]
    # Bar 09:40 sweeps below BOTH PDL(600.20) and ONL(599.90) and pulls VWAP below PDL stop
    ts_sw = to_et_timestamp(datetime.combine(trig, time(9, 40, 0)))
    c_spy.loc[ts_sw, ["open", "high", "low", "close", "volume"]] = [
        600.35,
        600.40,
        598.80,
        599.20,
        350_000.0,
    ]
    # Bar 09:45 (close 09:50) reclaims above BOTH PDL and ONL
    ts_rec = to_et_timestamp(datetime.combine(trig, time(9, 45, 0)))
    c_spy.loc[ts_rec, ["open", "high", "low", "close", "volume"]] = [
        599.25,
        600.50,
        599.20,
        600.40,
        200_000.0,
    ]
    for k, (hh, mm) in enumerate(((9, 50), (9, 55), (10, 0), (10, 5))):
        ts_k = to_et_timestamp(datetime.combine(trig, time(hh, mm, 0)))
        lift = 600.6 + 0.5 * float(k)
        c_spy.loc[ts_k, ["open", "high", "low", "close", "volume"]] = [
            lift - 0.1,
            lift + 0.35,
            lift - 0.2,
            lift + 0.25,
            160_000.0,
        ]
    c_bars["SPY"] = c_spy
    call_a_cfg = InstitutionalOptionsConfig(
        account_equity=200_000.0,
        daily_trend_bias="BULLISH",
        primary_symbols=("SPY",),
        shadow_mode_log_inside_hvn=True,
        layer1=Layer1Config(min_vix_entry=10.0, max_vix_entry=40.0),
        layer2=Layer2Config(
            enable_put_setup_a=False,
            enable_put_setup_b=False,
            enable_call_setup_a=True,
            enable_call_setup_b=False,
            macro_pivot_stop_buffer_dollars=0.0,
            chart_stop_buffer_pct=0.0005,
            call_breadth_mode="TICK_STRICT",
        ),
        layer3=Layer3Config(
            default_dte_tier="1_2_DTE",
            max_option_spread_dollars=0.20,
            max_option_spread_pct_of_mid=0.10,
        ),
    )
    # Use a wider delta band so spot=600.40 always finds an ITM CALL on synthetic 1_2_DTE grid
    ca_tiers = {
        k: replace_tier
        for k, replace_tier in call_a_cfg.layer3.contract_tiers.items()
    }
    from dataclasses import replace as dc_replace

    ca_tiers["1_2_DTE"] = dc_replace(
        ca_tiers["1_2_DTE"], call_delta_min=0.45, call_delta_max=0.70
    )
    call_a_cfg = dc_replace(
        call_a_cfg, layer3=dc_replace(call_a_cfg.layer3, contract_tiers=ca_tiers)
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_ca = InstitutionalShortDteRunner(call_a_cfg, chain_port=_m15_port()).run(
        c_bars, vix_5m=c_vix, tick_1m=c_tick, breadth_5m=c_rsp
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_ca = InstitutionalShortDteRunner(call_a_cfg, chain_port=_m15_port()).run(
        c_bars, vix_5m=c_vix, tick_1m=c_tick, breadth_5m=c_rsp
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert len(rs_ca.portfolio.trades) >= 1
    assert any(t.setup_type == "CALL_SETUP_A" for t in rs_ca.telemetry_records)
    ca_tel = next(t for t in rs_ca.telemetry_records if t.setup_type == "CALL_SETUP_A")
    ca_tr = next(
        tr
        for tr in rs_ca.portfolio.trades
        if tr.entry_time == to_et_timestamp(ca_tel.entry_timestamp_et)
    )
    # Kills insertion-order mutant: PDL (600.20 - 600.40*0.0005 = 599.8998) beats ONL (~599.5998)
    assert math.isclose(ca_tr.stop_price, 600.20 - 600.40 * 0.0005, abs_tol=1e-9)
    _assert_short_dte_results_equal(rs_ca, py_ca)

    # 3) CALL_SETUP_A single-bar stopping hammer
    h_bars, h_vix, h_tick, h_rsp = _make_call_setup_universe(days, trigger_days=(trig,))
    h_spy = h_bars["SPY"].copy()
    h_prev_mask = pd.DatetimeIndex(h_spy.index).date == prev_d
    h_spy.loc[h_prev_mask, ["open", "high", "low", "close"]] = [600.0, 600.3, 599.7, 600.0]
    h_spy.loc[ts_pdl, ["open", "high", "low", "close"]] = [599.8, 600.0, 599.50, 599.7]
    ts_ham = to_et_timestamp(datetime.combine(trig, time(9, 45, 0)))
    # Single-bar stopping hammer sweeping PDL(599.50) and closing back above with huge lower wick
    h_spy.loc[ts_ham, ["open", "high", "low", "close", "volume"]] = [
        599.65,
        599.80,
        598.60,
        599.75,
        280_000.0,
    ]
    h_bars["SPY"] = h_spy
    ham_cfg = InstitutionalOptionsConfig(
        account_equity=200_000.0,
        daily_trend_bias="BULLISH",
        primary_symbols=("SPY",),
        shadow_mode_log_inside_hvn=True,
        layer1=Layer1Config(min_vix_entry=10.0, max_vix_entry=40.0),
        layer2=Layer2Config(
            enable_put_setup_a=False,
            enable_put_setup_b=False,
            enable_call_setup_a=True,
            enable_call_setup_a_stopping_hammer=True,
            call_setup_a_hammer_min_rvol=1.50,
            enable_call_setup_b=False,
            call_breadth_mode="TICK_STRICT",
        ),
        layer3=Layer3Config(default_dte_tier="1_2_DTE"),
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_ham = InstitutionalShortDteRunner(ham_cfg, chain_port=_m15_port()).run(
        h_bars, vix_5m=h_vix, tick_1m=h_tick, breadth_5m=h_rsp
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_ham = InstitutionalShortDteRunner(ham_cfg, chain_port=_m15_port()).run(
        h_bars, vix_5m=h_vix, tick_1m=h_tick, breadth_5m=h_rsp
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert len(rs_ham.portfolio.trades) >= 1
    assert any(t.setup_type == "CALL_SETUP_A" for t in rs_ham.telemetry_records)
    ham_tel = next(t for t in rs_ham.telemetry_records if t.setup_type == "CALL_SETUP_A")
    # Single-bar hammer fires immediately on 09:45 bar (09:50 ET close)
    assert to_et_timestamp(ham_tel.entry_timestamp_et) == to_et_timestamp(
        datetime.combine(trig, time(9, 50, 0))
    )
    _assert_short_dte_results_equal(rs_ham, py_ham)

    # 4) CALL_SETUP_B deferred VWAP pullback latch:
    #    13:35 ET (13:40 close, PRE_AFTERNOON_WAIT) rejected by time gate, then
    #    14:00 ET (14:05 close, PRIME_WINDOW_2) fires and is ACCEPTED!
    b_bars, b_vix, b_tick, b_rsp = _make_call_setup_universe(days, trigger_days=(trig,))
    b_spy = b_bars["SPY"].copy()
    for hh, mm in ((13, 30), (13, 35), (13, 55), (14, 0), (14, 5), (14, 10)):
        ts_k = to_et_timestamp(datetime.combine(trig, time(hh, mm, 0)))
        b_bars["QQQ"].loc[ts_k, ["open", "high", "low", "close"]] = [501.0, 502.0, 500.8, 501.8]
        b_rsp.loc[ts_k, ["open", "high", "low", "close"]] = [201.0, 202.0, 200.8, 201.8]
        b_vix.loc[ts_k, ["open", "high", "low", "close"]] = [14.5, 14.8, 14.2, 14.4]
    # Build pullback #1 at 13:35 (rejected by PRE_AFTERNOON_WAIT)
    b_spy.loc[
        to_et_timestamp(datetime.combine(trig, time(13, 30, 0))),
        ["open", "high", "low", "close", "volume"],
    ] = [600.2, 600.5, 600.0, 600.3, 80_000.0]
    b_spy.loc[
        to_et_timestamp(datetime.combine(trig, time(13, 35, 0))),
        ["open", "high", "low", "close", "volume"],
    ] = [600.1, 600.6, 600.0, 600.5, 160_000.0]
    # Build pullback #2 at 14:00 (inside PRIME_WINDOW_2, ACCEPTED only if latch was deferred!)
    b_spy.loc[
        to_et_timestamp(datetime.combine(trig, time(13, 55, 0))),
        ["open", "high", "low", "close", "volume"],
    ] = [600.2, 600.5, 600.0, 600.3, 80_000.0]
    b_spy.loc[
        to_et_timestamp(datetime.combine(trig, time(14, 0, 0))),
        ["open", "high", "low", "close", "volume"],
    ] = [600.1, 600.6, 600.0, 600.5, 160_000.0]
    b_spy.loc[
        to_et_timestamp(datetime.combine(trig, time(14, 5, 0))),
        ["open", "high", "low", "close", "volume"],
    ] = [600.5, 601.5, 600.4, 601.3, 180_000.0]
    b_bars["SPY"] = b_spy

    call_b_cfg = InstitutionalOptionsConfig(
        account_equity=200_000.0,
        daily_trend_bias="BULLISH",
        primary_symbols=("SPY",),
        shadow_mode_log_inside_hvn=True,
        layer1=Layer1Config(min_vix_entry=10.0, max_vix_entry=40.0),
        layer2=Layer2Config(
            enable_put_setup_a=False,
            enable_put_setup_b=False,
            enable_call_setup_a=False,
            enable_call_setup_b=True,
            defer_vwap_pullback_latch_until_accepted=True,
            vwap_pullback_cooldown_bars=None,
            call_setup_b_pullback_require_volume_dryup=True,
            call_breadth_mode="TICK_STRICT",
        ),
        layer3=Layer3Config(default_dte_tier="1_2_DTE"),
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_cb = InstitutionalShortDteRunner(call_b_cfg, chain_port=_m15_port()).run(
        b_bars, vix_5m=b_vix, tick_1m=b_tick, breadth_5m=b_rsp
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_cb = InstitutionalShortDteRunner(call_b_cfg, chain_port=_m15_port()).run(
        b_bars, vix_5m=b_vix, tick_1m=b_tick, breadth_5m=b_rsp
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert len(rs_cb.portfolio.rejected_trades) >= 1
    assert len(rs_cb.portfolio.trades) >= 1
    assert any(t.setup_type == "CALL_SETUP_B" for t in rs_cb.telemetry_records)
    _assert_short_dte_results_equal(rs_cb, py_cb)

    # 5) Breadth mode parity across all 4 modes
    for mode in (
        "TICK_STRICT",
        "BREADTH_ETF_VWAP",
        "CROSS_INDEX_IMPULSE",
        "TICK_OR_NON_TICK_FALLBACK",
    ):
        m_cfg = InstitutionalOptionsConfig(
            account_equity=75_000.0,
            daily_trend_bias="BULLISH",
            primary_symbols=("SPY",),
            layer1=Layer1Config(min_vix_entry=10.0, max_vix_entry=40.0),
            layer2=Layer2Config(
                enable_put_setup_a=False,
                enable_put_setup_b=False,
                enable_call_setup_a=True,
                enable_call_setup_b=True,
                call_breadth_mode=mode,
            ),
            layer3=Layer3Config(default_dte_tier="1_2_DTE"),
        )
        tick_in = None if mode == "TICK_OR_NON_TICK_FALLBACK" else c_tick
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        rs_m = InstitutionalShortDteRunner(m_cfg).run(
            c_bars, vix_5m=c_vix, tick_1m=tick_in, breadth_5m=c_rsp
        )
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        py_m = InstitutionalShortDteRunner(m_cfg).run(
            c_bars, vix_5m=c_vix, tick_1m=tick_in, breadth_5m=c_rsp
        )
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        _assert_short_dte_results_equal(rs_m, py_m)


# =============================================================================
# M16: short_dte_exec ladder, stops, scaling, ties-to-even, sizing, overnight & RUNNER_LOCK
# =============================================================================


def _close_hist_port(port: HistoricalChainFileAdapter) -> None:
    port.clear_materialized_cache()
    for _st in port._store_cache.values():
        _st.close_rust_store()


def test_m16_exec_hist_and_synth_zero_get_chain_and_structures_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    days = _weekday_dates(date(2025, 5, 5), 16)
    trig = (days[12], days[14])
    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(days, trigger_days=trig)
    bars_5m.pop("RSP", None)
    spy_5m = bars_5m["SPY"]
    spy_1m = _expand_5m_to_1m(spy_5m)
    chain_rows = _build_synthetic_chain_rows_for_days(days, spy_5m, iv=0.22)
    c_dir = tmp_path / "m16_hist_chains"
    _write_chain_parquet(c_dir, "SPY", chain_rows)

    # Separate call-setup universe with explicit CALL_SETUP_A sweep/reclaim for credit_spread
    c_bars, c_vix, c_tick, c_rsp = _make_call_setup_universe(days, trigger_days=trig)
    c_spy_edit = c_bars["SPY"].copy()
    for d_tr in trig:
        p_tr = days[days.index(d_tr) - 1]
        c_spy_edit.loc[
            pd.DatetimeIndex(c_spy_edit.index).date == p_tr, ["open", "high", "low", "close"]
        ] = [600.0, 600.3, 599.7, 600.0]
        c_spy_edit.loc[
            to_et_timestamp(datetime.combine(p_tr, time(14, 0, 0))),
            ["open", "high", "low", "close"],
        ] = [599.8, 600.0, 599.50, 599.7]
        c_spy_edit.loc[
            to_et_timestamp(datetime.combine(d_tr, time(9, 40, 0))),
            ["open", "high", "low", "close", "volume"],
        ] = [599.60, 599.70, 598.60, 598.90, 260_000.0]
        c_spy_edit.loc[
            to_et_timestamp(datetime.combine(d_tr, time(9, 45, 0))),
            ["open", "high", "low", "close", "volume"],
        ] = [598.95, 599.90, 598.85, 599.80, 260_000.0]
    c_bars["SPY"] = c_spy_edit
    c_bars_1m = {s: _expand_5m_to_1m(df) for s, df in c_bars.items()}
    c_credit_rows: list[dict[str, object]] = []
    c_spy_5m = c_bars["SPY"]
    c_dates = pd.DatetimeIndex(c_spy_5m.index).date
    for d_i in days:
        exp_c = d_i + timedelta(days=1)
        if exp_c.weekday() >= 5:
            exp_c = exp_c + timedelta(days=(7 - exp_c.weekday()))
        day_b = c_spy_5m.loc[c_dates == d_i]
        for t_s in (
            time(9, 45, 0),
            time(9, 50, 0),
            time(9, 55, 0),
            time(10, 0, 0),
            time(10, 15, 0),
            time(15, 45, 0),
        ):
            ts_c = to_et_timestamp(datetime.combine(d_i, t_s))
            if ts_c not in day_b.index:
                continue
            spot_c = float(cast(float, day_b.loc[ts_c, "close"]))
            t_y_c = max(years_to_expiry(ts_c, exp_c), 1e-4)
            atm_c = round(spot_c)
            for k_off in range(-18, 19):
                stk = float(atm_c + k_off)
                for right_v in ("C", "P"):
                    right_t: OptionRight = right_v
                    px = bs_price(spot_c, stk, t_y_c, 0.045, 0.25, right_t)
                    g = bs_greeks(spot_c, stk, t_y_c, 0.045, 0.25, right_t)
                    hs = max(0.01, 0.004 * px)
                    bid_c = max(0.01, px - hs)
                    ask_c = bid_c + 2.0 * hs
                    c_credit_rows.append(
                        _make_contract_row(
                            as_of_et=ts_c,
                            spot=spot_c,
                            expiration=exp_c,
                            right=right_t,
                            strike=stk,
                            bid=bid_c,
                            ask=ask_c,
                            mid=0.5 * (bid_c + ask_c),
                            iv=0.25,
                            delta=g.delta,
                            gamma=g.gamma,
                            theta=g.theta,
                            vega=g.vega,
                            oi=3000,
                            volume=600,
                        )
                    )
    c_credit_dir = tmp_path / "m16_credit_chains"
    _write_chain_parquet(c_credit_dir, "SPY", c_credit_rows)

    class _SpyHist(HistoricalChainFileAdapter):
        def __init__(self, data_dir: Path) -> None:
            super().__init__(data_dir, enable_mmap_cache=True)
            self.get_chain_calls = 0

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
            self.get_chain_calls += 1
            return super().get_chain(
                underlying,
                as_of_et,
                spot_price,
                causal_iv=causal_iv,
                min_dte=min_dte,
                max_dte=max_dte,
            )

    class _SpySynth(CausalSyntheticChainAdapter):
        def __init__(self, rfr: float, div_y: float) -> None:
            super().__init__(
                risk_free_rate=rfr,
                dividend_yield=div_y,
                min_half_spread=0.01,
                spread_pct_of_mid=0.002,
            )
            self.get_chain_calls = 0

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
            self.get_chain_calls += 1
            return super().get_chain(
                underlying,
                as_of_et,
                spot_price,
                causal_iv=causal_iv,
                min_dte=min_dte,
                max_dte=max_dte,
            )

    cases: list[tuple[str, InstitutionalOptionsConfig]] = [
        (
            "long_option",
            InstitutionalOptionsConfig(
                account_equity=50_000.0,
                primary_symbols=("SPY",),
                shadow_mode_log_inside_hvn=True,
                layer1=Layer1Config(),
                layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
                layer3=Layer3Config(default_dte_tier="1_2_DTE"),
                risk=RiskLimitsConfig(
                    sizing_mode="STOP_RISK_PCT",
                    put_hard_premium_stop_pct=-0.45,
                    runner_lock_put_gain_pct=0.20,
                    runner_lock_min_width=2.0,
                    runner_lock_max_width=15.0,
                    runner_lock_min_open_interest=50,
                    runner_lock_max_spread_dollars=2.0,
                    runner_lock_max_spread_pct_of_mid=0.50,
                    single_contract_ratchet_arm_pct=0.25,
                    single_contract_ratchet_floor_pct=0.10,
                ),
            ),
        ),
        (
            "debit_spread",
            InstitutionalOptionsConfig(
                account_equity=100_000.0,
                primary_symbols=("SPY",),
                layer1=Layer1Config(),
                layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    allow_high_iv_put_debit_spread=True,
                    high_vix_spread_threshold=10.0,
                ),
                risk=RiskLimitsConfig(
                    sizing_mode="NOTIONAL_ALLOC",
                    put_alloc_pct=0.02,
                    put_hard_premium_stop_pct=-0.45,
                ),
            ),
        ),
        (
            "credit_spread",
            InstitutionalOptionsConfig(
                account_equity=100_000.0,
                daily_trend_bias="BULLISH",
                primary_symbols=("SPY",),
                layer1=Layer1Config(min_vix_entry=10.0, max_vix_entry=40.0),
                layer2=Layer2Config(enable_put_setup_a=False, enable_call_setup_a=True),
                layer3=Layer3Config(
                    default_dte_tier="1_2_DTE",
                    call_structure_mode="BULL_PUT_CREDIT_SPREAD",
                    bull_credit_min_vix=10.0,
                    bull_credit_min_iv_rank=None,
                    min_credit_dollars=0.01,
                    min_credit_to_width_ratio=0.005,
                    spread_width_min_dollars=1.0,
                    spread_width_max_dollars=10.0,
                    credit_spread_put_short_delta=(0.15, 0.45),
                    credit_spread_max_leg_spread_dollars=0.50,
                    credit_spread_max_leg_spread_pct_of_mid=0.50,
                ),
                risk=RiskLimitsConfig(
                    sizing_mode="STOP_RISK_PCT",
                    put_hard_premium_stop_pct=-0.45,
                ),
            ),
        ),
    ]

    for expected_struct, cfg in cases:
        if expected_struct == "credit_spread":
            run_bars_5m = c_bars
            run_bars_1m = c_bars_1m
            run_vix = c_vix
            run_tick = c_tick
            run_breadth: pd.DataFrame | None = c_rsp
            run_dir = c_credit_dir
        else:
            run_bars_5m = bars_5m
            run_bars_1m = {"SPY": spy_1m}
            run_vix = vix_5m
            run_tick = tick_1m
            run_breadth = None
            run_dir = c_dir

        # Historical CSR mmap path (get_chain_calls must be 0)
        hist_rs = _SpyHist(run_dir)
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        res_h_rs = InstitutionalShortDteRunner(cfg, chain_port=hist_rs).run(
            run_bars_5m,
            bars_1m_by_symbol=run_bars_1m,
            vix_5m=run_vix,
            tick_1m=run_tick,
            breadth_5m=run_breadth,
        )
        assert hist_rs.get_chain_calls == 0
        _close_hist_port(hist_rs)

        hist_py = _SpyHist(run_dir)
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        res_h_py = InstitutionalShortDteRunner(cfg, chain_port=hist_py).run(
            run_bars_5m,
            bars_1m_by_symbol=run_bars_1m,
            vix_5m=run_vix,
            tick_1m=run_tick,
            breadth_5m=run_breadth,
        )
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        _close_hist_port(hist_py)
        assert len(res_h_rs.portfolio.trades) >= 1, expected_struct
        assert any(t.option_structure == expected_struct for t in res_h_rs.portfolio.trades)
        _assert_short_dte_results_equal(res_h_rs, res_h_py)

        # Synthetic path (get_chain_calls must be 0)
        synth_rs = _SpySynth(cfg.layer1.risk_free_rate, cfg.layer1.dividend_yield)
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        res_s_rs = InstitutionalShortDteRunner(cfg, chain_port=synth_rs).run(
            run_bars_5m,
            bars_1m_by_symbol=run_bars_1m,
            vix_5m=run_vix,
            tick_1m=run_tick,
            breadth_5m=run_breadth,
        )
        assert synth_rs.get_chain_calls == 0

        synth_py = _SpySynth(cfg.layer1.risk_free_rate, cfg.layer1.dividend_yield)
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        res_s_py = InstitutionalShortDteRunner(cfg, chain_port=synth_py).run(
            run_bars_5m,
            bars_1m_by_symbol=run_bars_1m,
            vix_5m=run_vix,
            tick_1m=run_tick,
            breadth_5m=run_breadth,
        )
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        assert len(res_s_rs.portfolio.trades) >= 1, expected_struct
        assert any(t.option_structure == expected_struct for t in res_s_rs.portfolio.trades)
        _assert_short_dte_results_equal(res_s_rs, res_s_py)


def test_m16_ladder_hvn_wall_magnet_rounding_sizing_scaling_and_climax_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    days = _weekday_dates(date(2025, 5, 5), 14)
    trig = days[12]
    prev_d = days[11]
    exp_d = trig + timedelta(days=1)
    if exp_d.weekday() >= 5:
        exp_d = exp_d + timedelta(days=(7 - exp_d.weekday()))

    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(days, trigger_days=(trig,))
    bars_5m.pop("RSP", None)
    spy_5m = bars_5m["SPY"]
    spy_1m = _expand_5m_to_1m(spy_5m)

    # 1) INSIDE_HVN suppression vs shadow_mode_log_inside_hvn=True
    hvn_bars = {k: v.copy() for k, v in bars_5m.items()}
    hvn_spy = hvn_bars["SPY"]
    # Concentrate ALL prior sessions tightly at 600.0 (so both prior_vp & comp_vp have HVN=600.0)
    prior_all_m = pd.DatetimeIndex(hvn_spy.index).date < trig
    hvn_spy.loc[prior_all_m, ["open", "high", "low", "close", "volume"]] = [
        600.0,
        600.05,
        599.95,
        600.0,
        500_000.0,
    ]
    # Restore PDL low slightly below entry trigger on prev_d? No, keep trigger bar sweeping 599.95!
    # Add isolated low-volume bar ONLY above spot (no LVN between spot=599.85 and downward T1)
    ts_far_hi = to_et_timestamp(datetime.combine(prev_d, time(13, 5, 0)))
    hvn_spy.loc[ts_far_hi, ["open", "high", "low", "close", "volume"]] = [
        605.0,
        605.1,
        604.9,
        605.0,
        1_000.0,
    ]
    hvn_cfg_off = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        shadow_mode_log_inside_hvn=False,
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="1_2_DTE", vp_inside_hvn_tolerance_pct=0.005),
    )
    hvn_cfg_on = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        shadow_mode_log_inside_hvn=True,
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="1_2_DTE", vp_inside_hvn_tolerance_pct=0.005),
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_hvn_off = InstitutionalShortDteRunner(hvn_cfg_off).run(
        hvn_bars, vix_5m=vix_5m, tick_1m=tick_1m
    )
    rs_hvn_on = InstitutionalShortDteRunner(hvn_cfg_on).run(
        hvn_bars, vix_5m=vix_5m, tick_1m=tick_1m
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_hvn_off = InstitutionalShortDteRunner(hvn_cfg_off).run(
        hvn_bars, vix_5m=vix_5m, tick_1m=tick_1m
    )
    py_hvn_on = InstitutionalShortDteRunner(hvn_cfg_on).run(
        hvn_bars, vix_5m=vix_5m, tick_1m=tick_1m
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert len(rs_hvn_off.portfolio.trades) == 0
    assert len(rs_hvn_on.portfolio.trades) >= 1
    assert any(t.driver_tag == "INSIDE_HVN" for t in rs_hvn_on.telemetry_records)
    _assert_short_dte_results_equal(rs_hvn_off, py_hvn_off)
    _assert_short_dte_results_equal(rs_hvn_on, py_hvn_on)

    # 2) NEGATIVE_GEX wall magnet: accepted with AVWAP_LIQ_LVN_WALL_MAGNET vs NO_GEX_WALL_MAGNET
    wm_vix = vix_5m.copy()
    wm_vix[["open", "high", "low", "close"]] = 26.0
    wm_vix.loc[
        to_et_timestamp(datetime.combine(trig, time(9, 30, 0))),
        ["open", "high", "low", "close"],
    ] = [24.0, 24.2, 23.8, 24.0]
    wm_rows = _build_synthetic_chain_rows_for_days(days, spy_5m, iv=0.22)
    for r in wm_rows:
        if r["right"] == "P" and math.isclose(float(cast(float, r["strike"])), 598.0):
            r["open_interest"] = 50_000
    wm_dir = tmp_path / "m16_wm_chains"
    _write_chain_parquet(wm_dir, "SPY", wm_rows)
    wm_cfg_ok = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(max_vix_entry=40.0),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(
            default_dte_tier="1_2_DTE",
            tag_wall_magnet_driver=True,
            require_put_gex_wall_magnet=True,
            wall_break_proximity_dollars=5.0,
        ),
    )
    wm_cfg_rej = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(max_vix_entry=40.0),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(
            default_dte_tier="1_2_DTE",
            tag_wall_magnet_driver=True,
            require_put_gex_wall_magnet=True,
            wall_break_proximity_dollars=0.05,
        ),
    )
    p_wm1 = HistoricalChainFileAdapter(wm_dir, enable_mmap_cache=True)
    p_wm2 = HistoricalChainFileAdapter(wm_dir, enable_mmap_cache=True)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_wm_ok = InstitutionalShortDteRunner(wm_cfg_ok, chain_port=p_wm1).run(
        bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=wm_vix, tick_1m=tick_1m
    )
    rs_wm_rej = InstitutionalShortDteRunner(wm_cfg_rej, chain_port=p_wm2).run(
        bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=wm_vix, tick_1m=tick_1m
    )
    _close_hist_port(p_wm1)
    _close_hist_port(p_wm2)
    p_wm3 = HistoricalChainFileAdapter(wm_dir, enable_mmap_cache=True)
    p_wm4 = HistoricalChainFileAdapter(wm_dir, enable_mmap_cache=True)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_wm_ok = InstitutionalShortDteRunner(wm_cfg_ok, chain_port=p_wm3).run(
        bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=wm_vix, tick_1m=tick_1m
    )
    py_wm_rej = InstitutionalShortDteRunner(wm_cfg_rej, chain_port=p_wm4).run(
        bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=wm_vix, tick_1m=tick_1m
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    _close_hist_port(p_wm3)
    _close_hist_port(p_wm4)
    assert any(t.driver_tag == "AVWAP_LIQ_LVN_WALL_MAGNET" for t in rs_wm_ok.telemetry_records)
    assert any(r.reject_reason == "NO_GEX_WALL_MAGNET" for r in rs_wm_rej.portfolio.rejected_trades)
    _assert_short_dte_results_equal(rs_wm_ok, py_wm_ok)
    _assert_short_dte_results_equal(rs_wm_rej, py_wm_rej)

    # 3) Custom historical chain for:
    #    (a) floor(100.0 / 0.20) == 500 contracts (vs 100.0 // 0.20 == 499)
    #    (b) round4_even on stop mkt_limit (bid=2.00025 -> 2.0002) and TIME_STOP (2.00005 -> 2.0)
    #    (c) T1 floor(5*0.5)==2 and T2 round_ties_even(5*0.5)==2 leaving 1 runner
    #    (d) 1-lot RUNNER_LOCK suppressing VPA_CLIMAX_PROFIT_LOCK + immutable entry_structure
    def _make_fixed_quote_chain(
        quote_schedule: dict[time, tuple[float, float, float]],
        *,
        short_put_bid: float = 0.0,
        short_put_strike: float = 595.0,
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        # Populate base days lightly so IV/GEX stay valid (NEGATIVE_GEX via put OI)
        for d_i in days[:-1]:
            ts_b = to_et_timestamp(datetime.combine(d_i, time(9, 45, 0)))
            rows.append(
                _make_contract_row(
                    as_of_et=ts_b,
                    spot=600.0,
                    expiration=exp_d,
                    right="P",
                    strike=599.0,
                    bid=2.0,
                    ask=2.02,
                    mid=2.01,
                    iv=0.22,
                    delta=-0.45,
                    gamma=0.05,
                    theta=-0.05,
                    vega=0.1,
                    oi=5000,
                    volume=500,
                )
            )
        for t_s, (bid_v, ask_v, mid_v) in quote_schedule.items():
            ts_q = to_et_timestamp(datetime.combine(trig, t_s))
            # Negative GEX anchor put strike at 599.0
            rows.append(
                _make_contract_row(
                    as_of_et=ts_q,
                    spot=599.85,
                    expiration=exp_d,
                    right="P",
                    strike=599.0,
                    bid=bid_v,
                    ask=ask_v,
                    mid=mid_v,
                    iv=0.22,
                    delta=-0.45,
                    gamma=0.05,
                    theta=-0.05,
                    vega=0.1,
                    oi=50_000,
                    volume=500,
                )
            )
            if short_put_bid > 0.0:
                rows.append(
                    _make_contract_row(
                        as_of_et=ts_q,
                        spot=599.85,
                        expiration=exp_d,
                        right="P",
                        strike=short_put_strike,
                        bid=short_put_bid,
                        ask=short_put_bid + 0.02,
                        mid=short_put_bid + 0.01,
                        iv=0.22,
                        delta=-0.20,
                        gamma=0.02,
                        theta=-0.03,
                        vega=0.05,
                        oi=5000,
                        volume=500,
                    )
                )
        return rows

    # (3a) Exact floor(100.0 / 0.20) == 500 contracts (kills // mutant -> 499)
    sz_sched = {
        time(9, 50): (0.195, 0.205, 0.20),
        time(9, 55): (0.195, 0.205, 0.20),
        time(10, 0): (0.10, 0.12, 0.11),
    }
    sz_dir = tmp_path / "m16_floor500_chains"
    _write_chain_parquet(sz_dir, "SPY", _make_fixed_quote_chain(sz_sched))
    sz_cfg = InstitutionalOptionsConfig(
        account_equity=10_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(max_vix_entry=40.0),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(
            default_dte_tier="1_2_DTE",
            max_option_spread_dollars=0.05,
            max_option_spread_pct_of_mid=0.10,
            wall_break_proximity_dollars=5.0,
        ),
        risk=RiskLimitsConfig(
            sizing_mode="NOTIONAL_ALLOC",
            put_alloc_min_pct=0.005,
            put_alloc_pct=0.01,
            put_alloc_max_pct=0.02,
            contract_multiplier=1,
            entry_limit_mid_offset=0.0,
            put_hard_premium_stop_pct=-0.35,
            commission_per_contract=0.0,
        ),
    )
    p_sz_rs = HistoricalChainFileAdapter(sz_dir, enable_mmap_cache=True)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_sz = InstitutionalShortDteRunner(sz_cfg, chain_port=p_sz_rs).run(
        bars_5m, vix_5m=wm_vix, tick_1m=tick_1m
    )
    _close_hist_port(p_sz_rs)
    p_sz_py = HistoricalChainFileAdapter(sz_dir, enable_mmap_cache=True)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_sz = InstitutionalShortDteRunner(sz_cfg, chain_port=p_sz_py).run(
        bars_5m, vix_5m=wm_vix, tick_1m=tick_1m
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    _close_hist_port(p_sz_py)
    assert len(rs_sz.portfolio.trades) >= 1
    assert rs_sz.portfolio.trades[0].contracts == 500
    _assert_short_dte_results_equal(rs_sz, py_sz, tol=0.0)

    # (3b-stop) round4_even halfway tie-down on stop mkt_limit: bid=2.00025 -> 2.0002
    stop_sched = {
        time(9, 50): (4.00, 4.02, 4.01),
        time(9, 55): (4.00, 4.02, 4.01),
        time(10, 0): (2.00025, 2.04025, 2.02025),
    }
    st_dir = tmp_path / "m16_round_stop_chains"
    _write_chain_parquet(st_dir, "SPY", _make_fixed_quote_chain(stop_sched))
    st_cfg = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(max_vix_entry=40.0),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="1_2_DTE", max_option_spread_dollars=0.10),
        risk=RiskLimitsConfig(
            sizing_mode="NOTIONAL_ALLOC",
            put_alloc_pct=0.015,
            entry_limit_mid_offset=0.0,
            stop_marketable_limit_offset=0.0,
            put_hard_premium_stop_pct=-0.30,
            commission_per_contract=0.0,
            historical_intrabar_bs_reprice=False,
        ),
    )
    p_st_rs = HistoricalChainFileAdapter(st_dir, enable_mmap_cache=True)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_st = InstitutionalShortDteRunner(st_cfg, chain_port=p_st_rs).run(
        bars_5m, vix_5m=wm_vix, tick_1m=tick_1m
    )
    _close_hist_port(p_st_rs)
    p_st_py = HistoricalChainFileAdapter(st_dir, enable_mmap_cache=True)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_st = InstitutionalShortDteRunner(st_cfg, chain_port=p_st_py).run(
        bars_5m, vix_5m=wm_vix, tick_1m=tick_1m
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    _close_hist_port(p_st_py)
    assert len(rs_st.telemetry_records) >= 1
    assert rs_st.telemetry_records[0].exit_reason == "HARD_PREMIUM_STOP"
    assert rs_st.telemetry_records[0].weighted_exit_mid == 2.0002
    _assert_short_dte_results_equal(rs_st, py_st, tol=0.0)

    # (3b-timestop) round4_even halfway tie-down on TIME_STOP: 0.5*(2.0 + 2.0001)=2.00005 -> 2.0
    ts_sched = {
        time(9, 50): (2.00, 2.02, 2.01),
        time(9, 55): (2.00, 2.02, 2.01),
        time(10, 0): (2.00, 2.0002, 2.0001),
        time(10, 5): (2.00, 2.0002, 2.0001),
    }
    ts_dir = tmp_path / "m16_round_ts_chains"
    _write_chain_parquet(ts_dir, "SPY", _make_fixed_quote_chain(ts_sched))
    ts_cfg = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(max_vix_entry=40.0),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="1_2_DTE", max_option_spread_dollars=0.10),
        risk=RiskLimitsConfig(
            sizing_mode="NOTIONAL_ALLOC",
            put_alloc_pct=0.015,
            entry_limit_mid_offset=0.0,
            put_time_stop_minutes=10.0,
            put_time_stop_mfe_min_pct=0.50,
            time_stop_max_dte=5,
            put_hard_premium_stop_pct=-0.50,
            commission_per_contract=0.0,
            historical_intrabar_bs_reprice=False,
        ),
    )
    p_ts_rs = HistoricalChainFileAdapter(ts_dir, enable_mmap_cache=True)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_ts = InstitutionalShortDteRunner(ts_cfg, chain_port=p_ts_rs).run(
        bars_5m, vix_5m=wm_vix, tick_1m=tick_1m
    )
    _close_hist_port(p_ts_rs)
    p_ts_py = HistoricalChainFileAdapter(ts_dir, enable_mmap_cache=True)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_ts = InstitutionalShortDteRunner(ts_cfg, chain_port=p_ts_py).run(
        bars_5m, vix_5m=wm_vix, tick_1m=tick_1m
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    _close_hist_port(p_ts_py)
    assert len(rs_ts.telemetry_records) >= 1
    assert "TIME_STOP" in rs_ts.telemetry_records[0].exit_reason
    assert rs_ts.telemetry_records[0].weighted_exit_mid == 2.0
    _assert_short_dte_results_equal(rs_ts, py_ts, tol=0.0)

    # (3c) Multi-contract scaling: initial=5, T1 floor(5*0.5)==2, T2 round_ties_even(5*0.5)==2
    sc_sched = {
        time(9, 50): (1.99, 2.01, 2.00),
        time(9, 55): (1.99, 2.01, 2.00),
        time(10, 0): (2.70, 2.72, 2.71),  # +35% -> T1 (closes 2, rem 3)
        time(10, 5): (3.50, 3.52, 3.51),  # +75% -> T2 (closes 2, rem 1)
        time(10, 10): (3.60, 3.62, 3.61),
    }
    sc_dir = tmp_path / "m16_scale_5ct_chains"
    _write_chain_parquet(sc_dir, "SPY", _make_fixed_quote_chain(sc_sched))
    sc_cfg = InstitutionalOptionsConfig(
        account_equity=50_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(max_vix_entry=40.0),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="1_2_DTE", max_option_spread_dollars=0.10),
        risk=RiskLimitsConfig(
            sizing_mode="NOTIONAL_ALLOC",
            put_alloc_min_pct=0.01,
            put_alloc_pct=0.02,
            put_alloc_max_pct=0.025,
            entry_limit_mid_offset=0.0,
            t1_scale_pct=0.50,
            t2_scale_pct=0.50,
            put_t1_gain_pct=0.25,
            put_t2_gain_pct=0.60,
            runner_lock_put_gain_pct=5.0,
            commission_per_contract=0.0,
            historical_intrabar_bs_reprice=False,
        ),
    )
    p_sc_rs = HistoricalChainFileAdapter(sc_dir, enable_mmap_cache=True)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_sc = InstitutionalShortDteRunner(sc_cfg, chain_port=p_sc_rs).run(
        bars_5m, vix_5m=wm_vix, tick_1m=tick_1m
    )
    _close_hist_port(p_sc_rs)
    p_sc_py = HistoricalChainFileAdapter(sc_dir, enable_mmap_cache=True)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_sc = InstitutionalShortDteRunner(sc_cfg, chain_port=p_sc_py).run(
        bars_5m, vix_5m=wm_vix, tick_1m=tick_1m
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    _close_hist_port(p_sc_py)
    assert len(rs_sc.portfolio.trades) == 1
    assert rs_sc.portfolio.trades[0].contracts == 5
    assert rs_sc.portfolio.trades[0].scale1_hit is True
    assert rs_sc.portfolio.trades[0].scale2_hit is True
    _assert_short_dte_results_equal(rs_sc, py_sc, tol=0.0)

    # (3d) Single-leg 1-lot RUNNER_LOCK suppressing VPA_CLIMAX_PROFIT_LOCK + immutable entry_struct
    clx_bars = {k: v.copy() for k, v in bars_5m.items()}
    clx_spy = clx_bars["SPY"]
    # Make 10:00 ET bar (10:05 close) an opposing climax bar (high RVOL, lower wick, CLV>=0.6)
    clx_spy.loc[
        to_et_timestamp(datetime.combine(trig, time(10, 0, 0))),
        ["open", "high", "low", "close", "volume"],
    ] = [598.5, 598.8, 596.0, 598.7, 350_000.0]
    clx_sched = {
        time(9, 50): (2.99, 3.01, 3.00),
        time(9, 55): (2.99, 3.01, 3.00),
        time(10, 0): (4.00, 4.02, 4.01),  # +33% -> T1 done (1-lot stays open via trail BE)
        time(10, 5): (5.20, 5.22, 5.21),  # +73% >= runner_lock_put_gain_pct (60%) on climax bar
        time(10, 10): (5.30, 5.32, 5.31),
    }
    clx_dir = tmp_path / "m16_climax_lock_chains"
    _write_chain_parquet(
        clx_dir,
        "SPY",
        _make_fixed_quote_chain(clx_sched, short_put_bid=3.20, short_put_strike=595.0),
    )
    clx_cfg = InstitutionalOptionsConfig(
        account_equity=20_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(max_vix_entry=40.0),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="1_2_DTE", max_option_spread_dollars=0.10),
        risk=RiskLimitsConfig(
            sizing_mode="NOTIONAL_ALLOC",
            put_alloc_pct=0.015,  # 300 USD / 300 USD per ct => 1 contract!
            entry_limit_mid_offset=0.0,
            single_contract_t1_trail_be=True,
            put_t1_gain_pct=0.25,
            runner_lock_put_gain_pct=0.60,
            runner_lock_min_width=2.0,
            runner_lock_max_width=10.0,
            runner_lock_min_open_interest=100,
            runner_lock_max_spread_dollars=0.50,
            runner_lock_max_spread_pct_of_mid=0.20,
            enable_vpa_climax_profit_lock=True,
            vpa_climax_min_gain_pct=0.28,
            vpa_climax_min_rvol=1.40,
            vpa_climax_reversal_wick_min=0.50,
            historical_intrabar_bs_reprice=False,
        ),
    )
    p_clx_rs = HistoricalChainFileAdapter(clx_dir, enable_mmap_cache=True)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_clx = InstitutionalShortDteRunner(clx_cfg, chain_port=p_clx_rs).run(
        clx_bars, vix_5m=wm_vix, tick_1m=tick_1m
    )
    _close_hist_port(p_clx_rs)
    p_clx_py = HistoricalChainFileAdapter(clx_dir, enable_mmap_cache=True)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_clx = InstitutionalShortDteRunner(clx_cfg, chain_port=p_clx_py).run(
        clx_bars, vix_5m=wm_vix, tick_1m=tick_1m
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    _close_hist_port(p_clx_py)
    assert len(rs_clx.portfolio.trades) == 1
    assert rs_clx.portfolio.trades[0].contracts == 1
    assert "RUNNER_LOCK" in rs_clx.portfolio.trades[0].exit_reason
    assert "VPA_CLIMAX_PROFIT_LOCK" not in rs_clx.portfolio.trades[0].exit_reason
    assert rs_clx.portfolio.trades[0].option_structure == "long_option"
    _assert_short_dte_results_equal(rs_clx, py_clx, tol=1e-10)


def test_m16_sizing_floor_boundary_and_overnight_bs_gate_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    days = _weekday_dates(date(2025, 5, 5), 14)
    day1, day2 = days[-2], days[-1]
    exp_d = day2 + timedelta(days=3)
    if exp_d.weekday() >= 5:
        exp_d = exp_d + timedelta(days=(7 - exp_d.weekday()))

    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(days, trigger_days=(day1,))
    bars_5m.pop("RSP", None)
    spy_5m = bars_5m["SPY"]
    for hh, mm in ((9, 50), (9, 55), (10, 0), (10, 5), (10, 10), (10, 15)):
        ts_k = to_et_timestamp(datetime.combine(day1, time(hh, mm, 0)))
        spy_5m.loc[ts_k, ["open", "high", "low", "close"]] = [599.9, 600.1, 599.7, 599.9]
    spy_1m = _expand_5m_to_1m(spy_5m)
    wick_ts = to_et_timestamp(datetime.combine(day2, time(9, 32, 0)))
    spy_1m.loc[wick_ts, ["open", "high", "low", "close"]] = [600.0, 640.0, 599.8, 600.0]
    wick_post_ts = to_et_timestamp(datetime.combine(day2, time(9, 37, 0)))
    spy_1m.loc[wick_post_ts, ["open", "high", "low", "close"]] = [600.0, 640.0, 599.8, 600.0]

    raw_rows = _build_synthetic_chain_rows_for_days(days, spy_5m, iv=0.22)
    filtered_rows = [
        r
        for r in raw_rows
        if not (
            cast(pd.Timestamp, r["as_of_et"]).date() == day2
            and cast(pd.Timestamp, r["as_of_et"]).time() < time(9, 35, 0)
        )
    ]
    for t_s in (time(9, 45, 0), time(9, 50, 0), time(9, 55, 0), time(10, 0, 0), time(15, 45, 0)):
        ts_d1 = to_et_timestamp(datetime.combine(day1, t_s))
        t_y = max(years_to_expiry(ts_d1, exp_d), 1e-4)
        for strike in range(594, 607):
            for right_v in ("C", "P"):
                right_t: OptionRight = right_v
                px = bs_price(600.0, float(strike), t_y, 0.045, 0.22, right_t)
                g = bs_greeks(600.0, float(strike), t_y, 0.045, 0.22, right_t)
                bid = max(0.01, px - 0.02)
                ask = bid + 0.04
                filtered_rows.append(
                    _make_contract_row(
                        as_of_et=ts_d1,
                        spot=600.0,
                        expiration=exp_d,
                        right=right_t,
                        strike=float(strike),
                        bid=bid,
                        ask=ask,
                        mid=0.5 * (bid + ask),
                        iv=0.22,
                        delta=g.delta,
                        gamma=g.gamma,
                        theta=g.theta,
                        vega=g.vega,
                        oi=2000,
                        volume=500,
                    )
                )
    ts_d2_0935 = to_et_timestamp(datetime.combine(day2, time(9, 35, 0)))
    t_y2 = max(years_to_expiry(ts_d2_0935, exp_d), 1e-4)
    for strike in range(594, 607):
        for right_v in ("C", "P"):
            right_t = right_v
            px = bs_price(600.0, float(strike), t_y2, 0.045, 0.22, right_t)
            g = bs_greeks(600.0, float(strike), t_y2, 0.045, 0.22, right_t)
            hs = max(0.01, 0.005 * px)
            bid = max(0.01, px - hs)
            ask = bid + 2.0 * hs
            filtered_rows.append(
                _make_contract_row(
                    as_of_et=ts_d2_0935,
                    spot=600.0,
                    expiration=exp_d,
                    right=right_t,
                    strike=float(strike),
                    bid=bid,
                    ask=ask,
                    mid=0.5 * (bid + ask),
                    iv=0.22,
                    delta=g.delta,
                    gamma=g.gamma,
                    theta=g.theta,
                    vega=g.vega,
                    oi=2000,
                    volume=500,
                )
            )
    c_dir = tmp_path / "m16_overnight_chains"
    _write_chain_parquet(c_dir, "SPY", filtered_rows)

    cfg_ov = InstitutionalOptionsConfig(
        account_equity=150_000.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="3_5_DTE"),
        risk=RiskLimitsConfig(
            put_hard_premium_stop_pct=-0.35,
            eod_unlocked_flatten_mode="OFF",
        ),
    )
    port_rs = HistoricalChainFileAdapter(c_dir, enable_mmap_cache=True, same_session_only=True)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    res_rs = InstitutionalShortDteRunner(cfg_ov, chain_port=port_rs).run(
        bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=vix_5m, tick_1m=tick_1m
    )
    _close_hist_port(port_rs)

    port_py = HistoricalChainFileAdapter(c_dir, enable_mmap_cache=True, same_session_only=True)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    res_py = InstitutionalShortDteRunner(cfg_ov, chain_port=port_py).run(
        bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=vix_5m, tick_1m=tick_1m
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    _close_hist_port(port_py)

    assert len(res_rs.portfolio.trades) >= 1
    _assert_short_dte_results_equal(res_rs, res_py)
    wick_close = cast(pd.Timestamp, wick_ts + pd.Timedelta(minutes=1))
    wick_post_close = to_et_timestamp(datetime.combine(day2, time(9, 38, 0)))
    for tr in res_rs.portfolio.trades:
        assert to_et_timestamp(tr.exit_time) != wick_close
        assert to_et_timestamp(tr.exit_time) != wick_ts
    assert any(
        to_et_timestamp(tr.exit_time) == wick_post_close
        and tr.exit_reason == "HARD_PREMIUM_STOP"
        for tr in res_rs.portfolio.trades
    )
    assert any(
        to_et_timestamp(tr.exit_time) == wick_post_close
        and tr.exit_reason == "HARD_PREMIUM_STOP"
        for tr in res_py.portfolio.trades
    )

    # Verify sub-1-contract rejection parity with tiny account equity
    tiny_cfg = InstitutionalOptionsConfig(
        account_equity=50.0,
        primary_symbols=("SPY",),
        layer1=Layer1Config(),
        layer2=Layer2Config(enable_put_setup_a=True, enable_call_setup_a=False),
        layer3=Layer3Config(default_dte_tier="1_2_DTE"),
        risk=RiskLimitsConfig(sizing_mode="NOTIONAL_ALLOC", put_alloc_pct=0.02),
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    tiny_rs = InstitutionalShortDteRunner(tiny_cfg).run(
        bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=vix_5m, tick_1m=tick_1m
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    tiny_py = InstitutionalShortDteRunner(tiny_cfg).run(
        bars_5m, bars_1m_by_symbol={"SPY": spy_1m}, vix_5m=vix_5m, tick_1m=tick_1m
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert len(tiny_rs.portfolio.trades) == 0
    assert len(tiny_rs.portfolio.rejected_trades) >= 1
    _assert_short_dte_results_equal(tiny_rs, tiny_py)


# =============================================================================
# M17: GIL-free Rayon WFA grid parity, thread determinism, hide-the-future & validation
# =============================================================================


def test_m17_rayon_wfa_grid_determinism_and_hide_the_future(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    from rth_backtest.strategies.institutional_short_dte import walk_forward as wf_mod
    from rth_backtest.strategies.institutional_short_dte.walk_forward import (
        build_candidate_quarter_matrix,
    )

    days = _weekday_dates(date(2025, 5, 5), 24)
    q1 = QuarterSlice(name="Q1", start_date=days[0].isoformat(), end_date=days[11].isoformat())
    q2 = QuarterSlice(name="Q2", start_date=days[12].isoformat(), end_date=days[17].isoformat())
    q3 = QuarterSlice(name="Q3", start_date=days[18].isoformat(), end_date=days[23].isoformat())
    quarters = (q1, q2, q3)

    # Trigger inside Q1 (days[9]), Q2 (days[14]), and Q3 (days[20]) after RVOL warmup
    trig = (days[9], days[14], days[20])
    bars_5m, vix_5m, tick_1m = _make_put_a_bars_multi(days, trigger_days=trig)
    breadth_5m = bars_5m.pop("RSP")
    bars_1m = {sym: _expand_5m_to_1m(df) for sym, df in bars_5m.items()}

    chain_rows = _build_synthetic_chain_rows_for_days(days, bars_5m["SPY"], iv=0.22)
    c_dir = tmp_path / "m17_wfa_chains"
    _write_chain_parquet(c_dir, "SPY", chain_rows)

    base_l1 = Layer1Config()
    base_l2_a = Layer2Config(
        enable_put_setup_a=True,
        enable_call_setup_a=False,
        rvol_min_periods=2,
    )
    base_l2_b = Layer2Config(
        enable_put_setup_a=True,
        enable_put_setup_b=True,
        enable_call_setup_a=False,
        rvol_min_periods=2,
        rvol_breakout_min=1.0,
    )
    candidates = (
        ShortDteCandidateSpec(
            candidate_id="C_FEAT_A_R1",
            complexity_rank=1,
            description="feature A risk 1",
            config=InstitutionalOptionsConfig(
                account_equity=50_000.0,
                primary_symbols=("SPY",),
                layer1=base_l1,
                layer2=base_l2_a,
                layer3=Layer3Config(default_dte_tier="1_2_DTE"),
                risk=RiskLimitsConfig(put_hard_premium_stop_pct=-0.35),
            ),
        ),
        # Shares feature_key with C_FEAT_A_R1 (tests (quarter_idx, feature_key) dedup)
        ShortDteCandidateSpec(
            candidate_id="C_FEAT_A_R2",
            complexity_rank=2,
            description="feature A risk 2",
            config=InstitutionalOptionsConfig(
                account_equity=50_000.0,
                primary_symbols=("SPY",),
                layer1=base_l1,
                layer2=base_l2_a,
                layer3=Layer3Config(default_dte_tier="1_2_DTE"),
                risk=RiskLimitsConfig(put_hard_premium_stop_pct=-0.50),
            ),
        ),
        # Distinct feature bundle
        ShortDteCandidateSpec(
            candidate_id="C_FEAT_B",
            complexity_rank=3,
            description="feature B",
            config=InstitutionalOptionsConfig(
                account_equity=50_000.0,
                primary_symbols=("SPY",),
                layer1=base_l1,
                layer2=base_l2_b,
                layer3=Layer3Config(default_dte_tier="1_2_DTE"),
                risk=RiskLimitsConfig(put_hard_premium_stop_pct=-0.45),
            ),
        ),
    )

    def _forbid_pool(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("ProcessPoolExecutor must not be used when Rust Rayon WFA is enabled")

    for use_hist in (True, False):
        kw_chain: dict[str, Any] = {"chain_dir": c_dir} if use_hist else {"chain_port": None}

        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        monkeypatch.setattr(wf_mod, "ProcessPoolExecutor", _forbid_pool)
        res_w4 = evaluate_candidates_by_quarter(
            candidates,
            quarters,
            bars_5m,
            bars_1m_by_symbol=bars_1m,
            vix_5m=vix_5m,
            tick_1m=tick_1m,
            breadth_5m=breadth_5m,
            workers=4,
            **kw_chain,
        )
        res_w1 = evaluate_candidates_by_quarter(
            candidates,
            quarters,
            bars_5m,
            bars_1m_by_symbol=bars_1m,
            vix_5m=vix_5m,
            tick_1m=tick_1m,
            breadth_5m=breadth_5m,
            workers=1,
            **kw_chain,
        )
        monkeypatch.undo()
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        res_py = evaluate_candidates_by_quarter(
            candidates,
            quarters,
            bars_5m,
            bars_1m_by_symbol=bars_1m,
            vix_5m=vix_5m,
            tick_1m=tick_1m,
            breadth_5m=breadth_5m,
            workers=1,
            **kw_chain,
        )
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

        assert list(res_w4.keys()) == list(res_w1.keys()) == list(res_py.keys())
        # Non-vacuous: Q1, Q2, and Q3 must EACH execute >= 1 accepted trade
        for q in quarters:
            assert len(res_w4[("C_FEAT_A_R1", q.name)].result.portfolio.trades) >= 1, (
                use_hist,
                q.name,
            )
        for key in res_w4:
            _assert_short_dte_results_equal(res_w4[key].result, res_w1[key].result, tol=0.0)
            _assert_short_dte_results_equal(res_w4[key].result, res_py[key].result, tol=1e-10)
            assert res_w4[key].one_lot_metrics == res_w1[key].one_lot_metrics
            for mk, mv in res_w4[key].one_lot_metrics.items():
                pv = res_py[key].one_lot_metrics[mk]
                assert math.isclose(mv, pv, rel_tol=0.0, abs_tol=1e-10)

        mat_w4 = build_candidate_quarter_matrix(res_w4, candidates, quarters)
        mat_w1 = build_candidate_quarter_matrix(res_w1, candidates, quarters)
        mat_py = build_candidate_quarter_matrix(res_py, candidates, quarters)
        _assert_equity_curve_close(mat_w4, mat_w1, tol=0.0)
        _assert_equity_curve_close(mat_w4, mat_py, tol=1e-10)

    # Quarter Hide-the-Future fold isolation: shock Q2 & Q3 prices/volumes + VIX/TICK
    q1_end_str = q1.end_date
    shock_5m: dict[str, pd.DataFrame] = {}
    for sym, df in bars_5m.items():
        c = df.copy()
        mask = pd.DatetimeIndex(c.index).strftime("%Y-%m-%d") > q1_end_str
        c.loc[mask, ["open", "high", "low", "close"]] *= 10.0
        c.loc[mask, "volume"] *= 100.0
        shock_5m[sym] = c
    shock_1m: dict[str, pd.DataFrame] = {}
    for sym, df in bars_1m.items():
        c = df.copy()
        mask = pd.DatetimeIndex(c.index).strftime("%Y-%m-%d") > q1_end_str
        c.loc[mask, ["open", "high", "low", "close"]] *= 10.0
        c.loc[mask, "volume"] *= 100.0
        shock_1m[sym] = c
    shock_vix = vix_5m.copy()
    mask_v = pd.DatetimeIndex(shock_vix.index).strftime("%Y-%m-%d") > q1_end_str
    shock_vix.loc[mask_v, ["open", "high", "low", "close"]] *= 5.0
    shock_tick = tick_1m.copy()
    mask_t = pd.DatetimeIndex(shock_tick.index).strftime("%Y-%m-%d") > q1_end_str
    shock_tick.loc[mask_t, ["open", "high", "low", "close"]] *= -10.0

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    res_base = evaluate_candidates_by_quarter(
        candidates,
        quarters,
        bars_5m,
        bars_1m_by_symbol=bars_1m,
        vix_5m=vix_5m,
        tick_1m=tick_1m,
        breadth_5m=breadth_5m,
        workers=4,
    )
    res_shock = evaluate_candidates_by_quarter(
        candidates,
        quarters,
        shock_5m,
        bars_1m_by_symbol=shock_1m,
        vix_5m=shock_vix,
        tick_1m=shock_tick,
        breadth_5m=breadth_5m,
        workers=4,
    )
    for cand in candidates:
        ev_b = res_base[(cand.candidate_id, "Q1")]
        ev_s = res_shock[(cand.candidate_id, "Q1")]
        assert len(ev_b.result.portfolio.trades) >= 1
        _assert_short_dte_results_equal(ev_b.result, ev_s.result, tol=0.0)
        assert ev_b.one_lot_metrics == ev_s.one_lot_metrics
        eq_b = ev_b.result.portfolio.equity_curve
        eq_s = ev_s.result.portfolio.equity_curve
        for col in eq_b.columns:
            if pd.api.types.is_numeric_dtype(eq_b[col].dtype):
                assert np.array_equal(
                    eq_b[col].to_numpy(dtype=float),
                    eq_s[col].to_numpy(dtype=float),
                    equal_nan=True,
                )

    # P3-HIGH-01: daily_trend_bias must be part of ShortDteFeatureKey so candidate order
    # cannot cross-contaminate cached FeatureBundles during <50-session CAUSAL_SMA warmup.
    from dataclasses import replace as dc_replace

    bias_days = _weekday_dates(date(2025, 5, 5), 14)
    bias_prev, bias_trig = bias_days[-3], bias_days[-2]
    bias_quarters = (
        QuarterSlice(
            name="Q1",
            start_date=bias_days[0].isoformat(),
            end_date=bias_days[-1].isoformat(),
        ),
    )
    c_bars, c_vix, c_tick, c_rsp = _make_call_setup_universe(bias_days, trigger_days=(bias_trig,))
    c_spy = c_bars["SPY"].copy()
    c_prev_mask = pd.DatetimeIndex(c_spy.index).date == bias_prev
    c_spy.loc[c_prev_mask, ["open", "high", "low", "close"]] = [600.5, 600.9, 600.4, 600.6]
    c_ts_pdl = to_et_timestamp(datetime.combine(bias_prev, time(14, 0, 0)))
    c_spy.loc[c_ts_pdl, ["open", "high", "low", "close"]] = [
        600.5,
        600.7,
        600.20,
        600.5,
    ]
    c_ts_onl = to_et_timestamp(datetime.combine(bias_trig, time(9, 0, 0)))
    c_spy.loc[c_ts_onl] = [
        600.20,
        600.60,
        599.90,
        600.30,
        50_000.0,
    ]
    c_spy = c_spy.sort_index()
    for hh, mm in ((9, 30), (9, 35)):
        ts_k = to_et_timestamp(datetime.combine(bias_trig, time(hh, mm, 0)))
        c_spy.loc[ts_k, ["open", "high", "low", "close", "volume"]] = [
            600.40,
            600.60,
            600.30,
            600.45,
            50_000.0,
        ]
    c_ts_sw = to_et_timestamp(datetime.combine(bias_trig, time(9, 40, 0)))
    c_spy.loc[c_ts_sw, ["open", "high", "low", "close", "volume"]] = [
        600.35,
        600.40,
        598.80,
        599.20,
        350_000.0,
    ]
    c_ts_rec = to_et_timestamp(datetime.combine(bias_trig, time(9, 45, 0)))
    c_spy.loc[c_ts_rec, ["open", "high", "low", "close", "volume"]] = [
        599.25,
        600.50,
        599.20,
        600.40,
        200_000.0,
    ]
    for k, (hh, mm) in enumerate(((9, 50), (9, 55), (10, 0), (10, 5))):
        ts_k = to_et_timestamp(datetime.combine(bias_trig, time(hh, mm, 0)))
        lift = 600.6 + 0.5 * float(k)
        c_spy.loc[ts_k, ["open", "high", "low", "close", "volume"]] = [
            lift - 0.1,
            lift + 0.35,
            lift - 0.2,
            lift + 0.25,
            160_000.0,
        ]
    c_bars["SPY"] = c_spy
    c_bars_1m = {sym: _expand_5m_to_1m(df) for sym, df in c_bars.items()}
    bias_base_l3 = Layer3Config(
        default_dte_tier="1_2_DTE",
        max_option_spread_dollars=0.20,
        max_option_spread_pct_of_mid=0.10,
    )
    bias_tiers = dict(bias_base_l3.contract_tiers)
    bias_tiers["1_2_DTE"] = dc_replace(
        bias_tiers["1_2_DTE"], call_delta_min=0.45, call_delta_max=0.70
    )
    bias_l3 = dc_replace(bias_base_l3, contract_tiers=bias_tiers)
    bias_l1 = Layer1Config(
        min_vix_entry=10.0,
        max_vix_entry=40.0,
        daily_trend_mode="CAUSAL_SMA",
        require_bull_trend_for_calls=True,
    )
    bias_l2 = Layer2Config(
        enable_put_setup_a=False,
        enable_put_setup_b=False,
        enable_call_setup_a=True,
        enable_call_setup_b=False,
        macro_pivot_stop_buffer_dollars=0.0,
        chart_stop_buffer_pct=0.0005,
        call_breadth_mode="TICK_STRICT",
    )
    c_bear = ShortDteCandidateSpec(
        candidate_id="C_BEAR",
        complexity_rank=1,
        description="bearish fallback bias",
        config=InstitutionalOptionsConfig(
            account_equity=200_000.0,
            daily_trend_bias="BEARISH",
            primary_symbols=("SPY",),
            shadow_mode_log_inside_hvn=True,
            layer1=bias_l1,
            layer2=bias_l2,
            layer3=bias_l3,
        ),
    )
    c_bull = ShortDteCandidateSpec(
        candidate_id="C_BULL",
        complexity_rank=2,
        description="bullish fallback bias",
        config=InstitutionalOptionsConfig(
            account_equity=200_000.0,
            daily_trend_bias="BULLISH",
            primary_symbols=("SPY",),
            shadow_mode_log_inside_hvn=True,
            layer1=bias_l1,
            layer2=bias_l2,
            layer3=bias_l3,
        ),
    )

    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    rs_bear_first = evaluate_candidates_by_quarter(
        (c_bear, c_bull),
        bias_quarters,
        c_bars,
        bars_1m_by_symbol=c_bars_1m,
        vix_5m=c_vix,
        tick_1m=c_tick,
        breadth_5m=c_rsp,
        workers=2,
    )
    rs_bull_first = evaluate_candidates_by_quarter(
        (c_bull, c_bear),
        bias_quarters,
        c_bars,
        bars_1m_by_symbol=c_bars_1m,
        vix_5m=c_vix,
        tick_1m=c_tick,
        breadth_5m=c_rsp,
        workers=2,
    )
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    py_bear_first = evaluate_candidates_by_quarter(
        (c_bear, c_bull),
        bias_quarters,
        c_bars,
        bars_1m_by_symbol=c_bars_1m,
        vix_5m=c_vix,
        tick_1m=c_tick,
        breadth_5m=c_rsp,
        workers=1,
    )
    py_bull_first = evaluate_candidates_by_quarter(
        (c_bull, c_bear),
        bias_quarters,
        c_bars,
        bars_1m_by_symbol=c_bars_1m,
        vix_5m=c_vix,
        tick_1m=c_tick,
        breadth_5m=c_rsp,
        workers=1,
    )
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

    for cid in ("C_BEAR", "C_BULL"):
        key = (cid, "Q1")
        _assert_short_dte_results_equal(
            rs_bear_first[key].result, rs_bull_first[key].result, tol=0.0
        )
        _assert_short_dte_results_equal(
            rs_bear_first[key].result, py_bear_first[key].result, tol=1e-10
        )
        _assert_short_dte_results_equal(
            rs_bull_first[key].result, py_bull_first[key].result, tol=1e-10
        )
        assert rs_bear_first[key].one_lot_metrics == rs_bull_first[key].one_lot_metrics

    assert len(rs_bear_first[("C_BEAR", "Q1")].result.portfolio.trades) == 0
    assert len(rs_bull_first[("C_BEAR", "Q1")].result.portfolio.trades) == 0
    assert any(
        r.reject_reason == "NON_BULL_TREND_CALL_BLOCKED"
        for r in rs_bear_first[("C_BEAR", "Q1")].result.portfolio.rejected_trades
    )
    assert any(
        r.reject_reason == "NON_BULL_TREND_CALL_BLOCKED"
        for r in rs_bull_first[("C_BEAR", "Q1")].result.portfolio.rejected_trades
    )
    assert len(rs_bear_first[("C_BULL", "Q1")].result.portfolio.trades) >= 1
    assert len(rs_bull_first[("C_BULL", "Q1")].result.portfolio.trades) >= 1


def test_m17_wfa_and_runner_strict_validation_symmetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not is_rust_available():
        pytest.skip("rth_rust_core not installed")

    from rth_backtest._rust_bridge import (
        build_short_dte_universe_fast,
    )
    from rth_backtest._rust_bridge import (
        run_short_dte_wfa_grid_fast as bridge_wfa_grid,
    )

    core = get_rust_core()
    assert core is not None

    empty_u = build_short_dte_universe_fast([], [])
    assert empty_u is not None

    # workers validation on empty inputs across all 3 layers
    days = _weekday_dates(date(2025, 5, 5), 2)
    q1 = (QuarterSlice(name="Q1", start_date=days[0].isoformat(), end_date=days[1].isoformat()),)
    cand = (
        ShortDteCandidateSpec(
            candidate_id="C1",
            complexity_rank=1,
            description="c1",
            config=InstitutionalOptionsConfig(),
        ),
    )
    for bad_w in (0, -1, True, False):
        with pytest.raises(ValueError):
            evaluate_candidates_by_quarter(cand, q1, {}, workers=cast(int, bad_w))
        with pytest.raises(ValueError):
            bridge_wfa_grid(empty_u, [], [], workers=cast(int, bad_w))
        with pytest.raises(ValueError):
            core.run_short_dte_wfa_grid_fast(empty_u, [], [], cast(int, bad_w))

    # Invalid quarter bounds / calendar date / malformed JSON / bad enums / bad floats
    with pytest.raises(ValueError):
        bridge_wfa_grid(empty_u, [("Q1", 20250510, 20250501)], [], workers=1)
    with pytest.raises(ValueError):
        bridge_wfa_grid(empty_u, [("Q1", 20250229, 20250301)], [], workers=1)
    with pytest.raises(ValueError):
        core.run_short_dte_wfa_grid_fast(empty_u, [], ["{not json"], 1)
    with pytest.raises(ValueError):
        core.run_short_dte_simulation_fast(empty_u, start_date_ymd=0)
    with pytest.raises(ValueError):
        core.run_short_dte_simulation_fast(empty_u, end_date_ymd=-5)

    # Symmetric ValueError on post-mutated invalid configs (including empty bars_5m)
    def _mut_equity() -> InstitutionalOptionsConfig:
        c = InstitutionalOptionsConfig()
        object.__setattr__(c, "account_equity", 0.0)
        return c

    def _mut_comm() -> InstitutionalOptionsConfig:
        c = InstitutionalOptionsConfig()
        object.__setattr__(c.risk, "commission_per_contract", -0.5)
        return c

    def _mut_mode() -> InstitutionalOptionsConfig:
        c = InstitutionalOptionsConfig()
        object.__setattr__(c.layer2, "call_breadth_mode", "BOGUS")
        return c

    def _mut_nan() -> InstitutionalOptionsConfig:
        c = InstitutionalOptionsConfig()
        object.__setattr__(c.risk, "put_hard_premium_stop_pct", float("nan"))
        return c

    def _mut_inf() -> InstitutionalOptionsConfig:
        c = InstitutionalOptionsConfig()
        object.__setattr__(c.risk, "put_hard_premium_stop_pct", float("inf"))
        return c

    for factory in (_mut_equity, _mut_comm, _mut_mode, _mut_nan, _mut_inf):
        bad_cfg = factory()
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
        with pytest.raises(ValueError):
            InstitutionalShortDteRunner(bad_cfg).run({})
        monkeypatch.setenv("RTH_DISABLE_RUST", "1")
        with pytest.raises(ValueError):
            InstitutionalShortDteRunner(bad_cfg).run({})
        monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)

    # Empty universe simulation returns TWAP_FALLBACK symmetrically even with vix_5m
    vix_only = _make_rth_bars(days, base_price=18.0, volume=100.0)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    empty_rs = InstitutionalShortDteRunner().run({}, vix_5m=vix_only)
    monkeypatch.setenv("RTH_DISABLE_RUST", "1")
    empty_py = InstitutionalShortDteRunner().run({}, vix_5m=vix_only)
    monkeypatch.delenv("RTH_DISABLE_RUST", raising=False)
    assert empty_rs.vix_vwap_mode == "TWAP_FALLBACK" == empty_py.vix_vwap_mode
