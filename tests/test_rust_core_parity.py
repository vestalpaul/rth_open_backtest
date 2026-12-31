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
    get_rust_core,
    is_rust_available,
    is_rust_enabled,
)
from rth_backtest.bar_store import ET_TZ
from rth_backtest.options.chain_store import (
    HistoricalChainFileAdapter,
    OptionChainSnapshot,
    OptionContract,
    _timestamp_to_utc_ns,
)
from rth_backtest.options.pricing import (
    OptionRight,
    bs_greeks,
    bs_price,
    calendar_years_to_expiry,
    norm_cdf,
    norm_ppf,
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
from rth_backtest.strategies.institutional_short_dte.runner import (
    _extract_chain_em_inputs,
    _mark_position_quotes,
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
