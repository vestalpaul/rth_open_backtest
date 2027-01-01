"""Layer 2 Structural Levels, Market Internals, and Closed-Bar Entry State Machine."""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Literal, cast

import numpy as np
import pandas as pd

from rth_backtest._rust_bridge import get_rust_core
from rth_backtest.bar_store import ET_TZ
from rth_backtest.options.pricing import to_et_timestamp
from rth_backtest.strategies.institutional_short_dte.config import (
    CallBreadthMode,
    Layer2Config,
    SymbolAnchors,
)

TradeDirection = Literal["PUT", "CALL"]
SetupType = Literal["PUT_SETUP_A", "PUT_SETUP_B", "CALL_SETUP_A", "CALL_SETUP_B"]


@dataclass(frozen=True)
class UnfilledGapZone:
    """RTH opening gap zone relative to prior regular session close (PDC)."""

    session_date: str
    prior_close: float
    session_open: float
    gap_low: float
    gap_high: float
    gap_pct: float
    direction: Literal["UP", "DOWN"]
    filled: bool


@dataclass(frozen=True)
class SessionLiquidityLevels:
    """Causal objective session liquidity levels as of ``as_of_et``."""

    as_of_et: pd.Timestamp
    session_date: str
    pdh: float | None
    pdl: float | None
    pdc: float | None
    onh: float | None
    onl: float | None
    orh_15: float | None
    orl_15: float | None
    or_mid: float | None
    ibh_60: float | None
    ibl_60: float | None
    unfilled_gap_zones: tuple[UnfilledGapZone, ...]


@dataclass(frozen=True)
class GateVerdict:
    """Result of evaluating an internals / alignment / overextension gate."""

    passed: bool
    reason: str


@dataclass(frozen=True)
class ClosedBarContext:
    """All causal inputs evaluated on a closed 5-minute (or 15-minute) candle."""

    symbol: str
    bar_timestamp_et: pd.Timestamp
    is_closed_bar: bool
    open_5m: float
    high_5m: float
    low_5m: float
    close_5m: float
    volume_5m: float
    prev_open_5m: float
    prev_high_5m: float
    prev_low_5m: float
    prev_close_5m: float
    rvol_5m: float
    intraday_vwap: float
    vwap_plus1: float
    vwap_minus1: float
    vwap_plus2: float
    vwap_minus2: float
    liquidity: SessionLiquidityLevels
    avwap_macro_high_A: float | None = None
    avwap_climax_low_B: float | None = None
    avwap_lower_high_C: float | None = None
    climax_low_B_price: float | None = None
    upper_hvn_edge: float | None = None
    paired_spot: float | None = None
    paired_vwap: float | None = None
    paired_reclaim_pivot: float | None = None
    primary_reclaim_pivot: float | None = None
    vix_close: float | None = None
    vix_vwap: float | None = None
    vix_rising_2bars: bool = False
    tick_close: float | None = None
    tick_3bar_avg: float | None = None
    bar_timeframe_minutes: int = 5
    primary_ret_nbar: float | None = None
    paired_ret_nbar: float | None = None
    breadth_close: float | None = None
    breadth_vwap: float | None = None
    breadth_ret_nbar: float | None = None
    primary_session_open: float | None = None
    paired_session_open: float | None = None
    breadth_session_open: float | None = None
    spread_ratio_5m: float | None = None
    clv_5m: float | None = None
    upper_wick_ratio_5m: float | None = None
    lower_wick_ratio_5m: float | None = None
    prev_rvol_5m: float | None = None
    prev2_rvol_5m: float | None = None


@dataclass(frozen=True)
class SetupSignal:
    """Candidate trade setup emitted by a closed 5m/15m candle."""

    symbol: str
    timestamp_et: pd.Timestamp
    direction: TradeDirection
    setup_type: SetupType
    reference_level_name: str
    reference_level_price: float
    chart_invalidation_level: float
    signal_close: float
    rvol_5m: float
    reason: str


def _to_et_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    if isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
    elif "timestamp" in df.columns:
        idx = pd.DatetimeIndex(pd.to_datetime(df["timestamp"], utc=True, errors="coerce"))
    else:
        raise ValueError("DataFrame must have a DatetimeIndex or 'timestamp' column")

    if idx.tz is None:
        return idx.tz_localize(ET_TZ)
    return idx.tz_convert(ET_TZ)


def _extract_ts_ns(et_idx: pd.DatetimeIndex) -> np.ndarray:
    """Extract contiguous UTC int64 epoch nanoseconds without calling .date/.time."""
    return np.ascontiguousarray(et_idx.as_unit("ns").asi8, dtype=np.int64)


def compute_anchored_vwap(
    bars_df: pd.DataFrame,
    anchor_date: date | str,
) -> pd.Series:
    """Compute strictly causal AVWAP accumulating from ``anchor_date`` open with zero pre-bleed."""
    if bars_df.empty:
        return pd.Series(dtype=float, name="avwap")

    anchor_d = (
        anchor_date
        if isinstance(anchor_date, date) and not isinstance(anchor_date, datetime)
        else date.fromisoformat(str(anchor_date)[:10])
    )
    et_idx = _to_et_index(bars_df)
    high = bars_df["high"].to_numpy(dtype=float)
    low = bars_df["low"].to_numpy(dtype=float)
    close = bars_df["close"].to_numpy(dtype=float)
    vol = (
        bars_df["volume"].to_numpy(dtype=float)
        if "volume" in bars_df.columns
        else np.zeros(len(bars_df), dtype=float)
    )
    core = get_rust_core()
    if core is not None:
        ts_ns = _extract_ts_ns(et_idx)
        out = np.asarray(
            core.compute_anchored_vwap_fast(
                ts_ns,
                np.ascontiguousarray(high, dtype=np.float64),
                np.ascontiguousarray(low, dtype=np.float64),
                np.ascontiguousarray(close, dtype=np.float64),
                np.ascontiguousarray(vol, dtype=np.float64),
                anchor_d.toordinal(),
            ),
            dtype=np.float64,
        )
        return pd.Series(
            out, index=bars_df.index, name=f"avwap_{anchor_d.isoformat()}", dtype=float
        )

    tp = (high + low + close) / 3.0

    dates = et_idx.date
    out = np.full(len(bars_df), np.nan, dtype=float)
    cum_pv = 0.0
    cum_v = 0.0

    for i in range(len(bars_df)):
        if dates[i] < anchor_d:
            continue
        v_i = max(0.0, float(vol[i])) if math.isfinite(vol[i]) else 0.0
        tp_i = float(tp[i])
        cum_pv += tp_i * v_i
        cum_v += v_i
        if cum_v > 0.0:
            out[i] = cum_pv / cum_v
        else:
            out[i] = tp_i

    return pd.Series(out, index=bars_df.index, name=f"avwap_{anchor_d.isoformat()}", dtype=float)


def compute_multi_anchor_avwaps(
    bars_df: pd.DataFrame,
    anchors: SymbolAnchors,
) -> pd.DataFrame:
    """Compute AVWAP series for ``macro_high_A``, ``climax_low_B``, and ``lower_high_C``."""
    return pd.DataFrame(
        {
            "avwap_macro_high_A": compute_anchored_vwap(bars_df, anchors.macro_high_A.date),
            "avwap_climax_low_B": compute_anchored_vwap(bars_df, anchors.climax_low_B.date),
            "avwap_lower_high_C": compute_anchored_vwap(bars_df, anchors.lower_high_C.date),
        },
        index=bars_df.index,
    )


def compute_rolling_multi_anchor_avwaps(
    bars_df: pd.DataFrame,
    lookback_sessions: int,
) -> pd.DataFrame:
    """Compute strictly causal O(N) prefix-sum rolling A/B/C AVWAPs using prior sessions."""
    if lookback_sessions < 1:
        raise ValueError(f"lookback_sessions must be >= 1, got {lookback_sessions}")
    cols = [
        "avwap_macro_high_A",
        "avwap_climax_low_B",
        "avwap_lower_high_C",
        "climax_low_B_price",
    ]
    if bars_df.empty:
        return pd.DataFrame(columns=cols, index=bars_df.index, dtype=float)

    et_idx = _to_et_index(bars_df)
    opens = bars_df["open"].to_numpy(dtype=float)
    highs = bars_df["high"].to_numpy(dtype=float)
    lows = bars_df["low"].to_numpy(dtype=float)
    closes = bars_df["close"].to_numpy(dtype=float)
    n = len(bars_df)
    vol = (
        bars_df["volume"].to_numpy(dtype=float)
        if "volume" in bars_df.columns
        else np.zeros(n, dtype=float)
    )
    core = get_rust_core()
    if core is not None:
        ts_ns = _extract_ts_ns(et_idx)
        av_a, av_b, av_c, cb_px = core.compute_rolling_multi_anchor_avwaps_fast(
            ts_ns,
            np.ascontiguousarray(opens, dtype=np.float64),
            np.ascontiguousarray(highs, dtype=np.float64),
            np.ascontiguousarray(lows, dtype=np.float64),
            np.ascontiguousarray(closes, dtype=np.float64),
            np.ascontiguousarray(vol, dtype=np.float64),
            int(lookback_sessions),
        )
        return pd.DataFrame(
            {
                "avwap_macro_high_A": np.asarray(av_a, dtype=np.float64),
                "avwap_climax_low_B": np.asarray(av_b, dtype=np.float64),
                "avwap_lower_high_C": np.asarray(av_c, dtype=np.float64),
                "climax_low_B_price": np.asarray(cb_px, dtype=np.float64),
            },
            index=bars_df.index,
        )

    tp = (highs + lows + closes) / 3.0
    clean_vol = np.where(np.isfinite(vol) & (vol > 0.0), vol, 0.0)

    prefix_pv = np.zeros(n + 1, dtype=float)
    prefix_pv[1:] = np.cumsum(tp * clean_vol)
    prefix_v = np.zeros(n + 1, dtype=float)
    prefix_v[1:] = np.cumsum(clean_vol)

    dates = et_idx.date
    sess_starts: list[int] = []
    sess_ends: list[int] = []
    daily_highs: list[float] = []
    daily_lows: list[float] = []

    run_start = 0
    for i in range(1, n + 1):
        if i == n or dates[i] != dates[run_start]:
            sess_starts.append(run_start)
            sess_ends.append(i)
            daily_highs.append(float(np.max(highs[run_start:i])))
            daily_lows.append(float(np.min(lows[run_start:i])))
            run_start = i

    avwap_a = np.full(n, np.nan, dtype=float)
    avwap_b = np.full(n, np.nan, dtype=float)
    avwap_c = np.full(n, np.nan, dtype=float)
    climax_b_px = np.full(n, np.nan, dtype=float)

    for k in range(len(sess_starts)):
        s_k = sess_starts[k]
        e_k = sess_ends[k]
        if k == 0:
            idx_a = 0
            idx_b = 0
            idx_c = 0
            climax_px = float(opens[s_k])
        else:
            w_start = max(0, k - lookback_sessions)
            idx_a = w_start
            best_high = daily_highs[w_start]
            for j in range(w_start + 1, k):
                if daily_highs[j] > best_high:
                    best_high = daily_highs[j]
                    idx_a = j

            idx_b = w_start
            best_low = daily_lows[w_start]
            for j in range(w_start + 1, k):
                if daily_lows[j] <= best_low:
                    best_low = daily_lows[j]
                    idx_b = j
            climax_px = daily_lows[idx_b]

            if idx_b + 1 < k:
                idx_c = idx_b + 1
                best_c = daily_highs[idx_c]
                for j in range(idx_b + 2, k):
                    if daily_highs[j] > best_c:
                        best_c = daily_highs[j]
                        idx_c = j
            else:
                idx_c = idx_a

        sl = slice(s_k, e_k)
        for out_arr, anc_s in (
            (avwap_a, sess_starts[idx_a]),
            (avwap_b, sess_starts[idx_b]),
            (avwap_c, sess_starts[idx_c]),
        ):
            pv = prefix_pv[s_k + 1 : e_k + 1] - prefix_pv[anc_s]
            vv = prefix_v[s_k + 1 : e_k + 1] - prefix_v[anc_s]
            out_arr[sl] = np.where(vv > 0.0, pv / np.where(vv > 0.0, vv, 1.0), tp[sl])
        climax_b_px[sl] = climax_px

    return pd.DataFrame(
        {
            "avwap_macro_high_A": avwap_a,
            "avwap_climax_low_B": avwap_b,
            "avwap_lower_high_C": avwap_c,
            "climax_low_B_price": climax_b_px,
        },
        index=bars_df.index,
    )


def compute_intraday_vwap_bands(bars_df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily 09:30 ET-resetting Intraday RTH VWAP and ±1σ / ±2σ bands."""
    cols = [
        "intraday_vwap",
        "vwap_sigma",
        "vwap_plus1",
        "vwap_minus1",
        "vwap_plus2",
        "vwap_minus2",
    ]
    if bars_df.empty:
        return pd.DataFrame(columns=cols, index=bars_df.index, dtype=float)

    et_idx = _to_et_index(bars_df)
    high = bars_df["high"].to_numpy(dtype=float)
    low = bars_df["low"].to_numpy(dtype=float)
    close = bars_df["close"].to_numpy(dtype=float)
    vol = bars_df["volume"].to_numpy(dtype=float)
    core = get_rust_core()
    if core is not None:
        ts_ns = _extract_ts_ns(et_idx)
        vw, sg, p1, m1, p2, m2 = core.compute_intraday_vwap_bands_fast(
            ts_ns,
            np.ascontiguousarray(high, dtype=np.float64),
            np.ascontiguousarray(low, dtype=np.float64),
            np.ascontiguousarray(close, dtype=np.float64),
            np.ascontiguousarray(vol, dtype=np.float64),
        )
        return pd.DataFrame(
            {
                "intraday_vwap": np.asarray(vw, dtype=np.float64),
                "vwap_sigma": np.asarray(sg, dtype=np.float64),
                "vwap_plus1": np.asarray(p1, dtype=np.float64),
                "vwap_minus1": np.asarray(m1, dtype=np.float64),
                "vwap_plus2": np.asarray(p2, dtype=np.float64),
                "vwap_minus2": np.asarray(m2, dtype=np.float64),
            },
            index=bars_df.index,
        )

    tp = (high + low + close) / 3.0

    n = len(bars_df)
    vwap_arr = np.full(n, np.nan, dtype=float)
    sig_arr = np.full(n, np.nan, dtype=float)

    cur_date: date | None = None
    cum_pv = 0.0
    cum_p2v = 0.0
    cum_v = 0.0

    rth_start = time(9, 30, 0)
    rth_end = time(16, 0, 0)
    et_dates = et_idx.date
    et_times = et_idx.time

    for i in range(n):
        d_i = et_dates[i]
        t_i = et_times[i]
        if d_i != cur_date:
            cur_date = d_i
            cum_pv = 0.0
            cum_p2v = 0.0
            cum_v = 0.0

        if not (rth_start <= t_i < rth_end):
            continue

        v_i = max(0.0, float(vol[i])) if math.isfinite(vol[i]) else 0.0
        tp_i = float(tp[i])
        cum_pv += tp_i * v_i
        cum_p2v += (tp_i * tp_i) * v_i
        cum_v += v_i

        if cum_v > 0.0:
            v_val = cum_pv / cum_v
            var_val = max(0.0, (cum_p2v / cum_v) - (v_val * v_val))
            s_val = math.sqrt(var_val)
            vwap_arr[i] = v_val
            sig_arr[i] = s_val

    return pd.DataFrame(
        {
            "intraday_vwap": vwap_arr,
            "vwap_sigma": sig_arr,
            "vwap_plus1": vwap_arr + sig_arr,
            "vwap_minus1": vwap_arr - sig_arr,
            "vwap_plus2": vwap_arr + 2.0 * sig_arr,
            "vwap_minus2": vwap_arr - 2.0 * sig_arr,
        },
        index=bars_df.index,
    )


def check_overextension_guard(
    direction: TradeDirection,
    close_5m: float,
    vwap_plus2: float,
    vwap_minus2: float,
) -> GateVerdict:
    """Enforce Section 3.1 VWAP ±2σ overextension blocks."""
    if direction == "PUT" and math.isfinite(vwap_minus2) and close_5m < vwap_minus2:
        return GateVerdict(
            passed=False,
            reason=f"PUT blocked: close {close_5m:.2f} < VWAP_Minus2 {vwap_minus2:.2f}",
        )
    if direction == "CALL" and math.isfinite(vwap_plus2) and close_5m > vwap_plus2:
        return GateVerdict(
            passed=False,
            reason=f"CALL blocked: close {close_5m:.2f} > VWAP_Plus2 {vwap_plus2:.2f}",
        )
    return GateVerdict(passed=True, reason="OK")


def compute_session_liquidity(
    bars_df: pd.DataFrame,
    as_of_et: pd.Timestamp | datetime | str,
    *,
    bar_minutes: int = 5,
    gap_min_pct: float = 0.0025,
) -> SessionLiquidityLevels:
    """Compute causal PDH/PDL/PDC, ONH/ONL, 15m ORB, 60m IB, and unfilled gap zones <= as_of_et."""
    ts_et = to_et_timestamp(as_of_et)
    cur_date = ts_et.date()
    sess_str = cur_date.isoformat()

    if bars_df.empty:
        return SessionLiquidityLevels(
            as_of_et=ts_et,
            session_date=sess_str,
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

    et_idx = _to_et_index(bars_df)
    bar_end_idx = et_idx + pd.Timedelta(minutes=bar_minutes)
    causal_mask = bar_end_idx <= ts_et
    causal_df = cast(pd.DataFrame, bars_df.loc[causal_mask])
    if causal_df.empty:
        return SessionLiquidityLevels(
            as_of_et=ts_et,
            session_date=sess_str,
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

    c_idx = _to_et_index(causal_df)
    c_dates = c_idx.date
    c_times = c_idx.time

    rth_mask = (c_times >= time(9, 30, 0)) & (c_times < time(16, 0, 0))
    prior_rth_dates = sorted(
        {d for d, is_rth in zip(c_dates, rth_mask, strict=True) if is_rth and d < cur_date}
    )

    pdh: float | None = None
    pdl: float | None = None
    pdc: float | None = None
    prior_date: date | None = prior_rth_dates[-1] if prior_rth_dates else None

    if prior_date is not None:
        p_mask = rth_mask & (c_dates == prior_date)
        p_df = cast(pd.DataFrame, causal_df.loc[p_mask])
        if not p_df.empty:
            pdh = float(np.max(p_df["high"].to_numpy(dtype=float)))
            pdl = float(np.min(p_df["low"].to_numpy(dtype=float)))
            pdc = float(p_df["close"].to_numpy(dtype=float)[-1])

    # Overnight Globex: 18:00 prior calendar/trading evening through 09:29:59 ET today.
    overnight_start_date = (
        prior_date if prior_date is not None else (cur_date - timedelta(days=1))
    )
    on_start_ts = to_et_timestamp(datetime.combine(overnight_start_date, time(18, 0, 0)))
    on_end_ts = to_et_timestamp(datetime.combine(cur_date, time(9, 29, 59)))
    on_mask = (c_idx >= on_start_ts) & (c_idx <= on_end_ts)
    on_df = cast(pd.DataFrame, causal_df.loc[on_mask])
    onh = float(np.max(on_df["high"].to_numpy(dtype=float))) if not on_df.empty else None
    onl = float(np.min(on_df["low"].to_numpy(dtype=float))) if not on_df.empty else None

    today_rth_mask = rth_mask & (c_dates == cur_date)
    today_rth_df = cast(pd.DataFrame, causal_df.loc[today_rth_mask])
    today_rth_times = _to_et_index(today_rth_df).time if not today_rth_df.empty else np.array([])

    orh_15: float | None = None
    orl_15: float | None = None
    or_mid: float | None = None
    if ts_et.time() >= time(9, 45, 0) and not today_rth_df.empty:
        orb_mask = (today_rth_times >= time(9, 30, 0)) & (today_rth_times < time(9, 45, 0))
        orb_df = cast(pd.DataFrame, today_rth_df.loc[orb_mask])
        if not orb_df.empty:
            orh_15 = float(np.max(orb_df["high"].to_numpy(dtype=float)))
            orl_15 = float(np.min(orb_df["low"].to_numpy(dtype=float)))
            or_mid = 0.5 * (orh_15 + orl_15)

    ibh_60: float | None = None
    ibl_60: float | None = None
    if ts_et.time() >= time(10, 30, 0) and not today_rth_df.empty:
        ib_mask = (today_rth_times >= time(9, 30, 0)) & (today_rth_times < time(10, 30, 0))
        ib_df = cast(pd.DataFrame, today_rth_df.loc[ib_mask])
        if not ib_df.empty:
            ibh_60 = float(np.max(ib_df["high"].to_numpy(dtype=float)))
            ibl_60 = float(np.min(ib_df["low"].to_numpy(dtype=float)))

    gap_zones: list[UnfilledGapZone] = []
    if pdc is not None and pdc > 0.0 and not today_rth_df.empty:
        sess_open = float(today_rth_df["open"].iloc[0])
        gap_pct = (sess_open - pdc) / pdc
        if abs(gap_pct) >= gap_min_pct:
            direction: Literal["UP", "DOWN"] = "UP" if gap_pct > 0.0 else "DOWN"
            filled = (
                bool(today_rth_df["low"].min() <= pdc)
                if direction == "UP"
                else bool(today_rth_df["high"].max() >= pdc)
            )
            gap_zones.append(
                UnfilledGapZone(
                    session_date=sess_str,
                    prior_close=pdc,
                    session_open=sess_open,
                    gap_low=min(pdc, sess_open),
                    gap_high=max(pdc, sess_open),
                    gap_pct=gap_pct,
                    direction=direction,
                    filled=filled,
                )
            )

    return SessionLiquidityLevels(
        as_of_et=ts_et,
        session_date=sess_str,
        pdh=pdh,
        pdl=pdl,
        pdc=pdc,
        onh=onh,
        onl=onl,
        orh_15=orh_15,
        orl_15=orl_15,
        or_mid=or_mid,
        ibh_60=ibh_60,
        ibl_60=ibl_60,
        unfilled_gap_zones=tuple(gap_zones),
    )


def compute_rvol_5m(
    bars_5m: pd.DataFrame,
    *,
    lookback_sessions: int = 20,
    min_periods: int = 5,
    epoch_reset_dates: Sequence[date | str] = (),
) -> pd.Series:
    """Compute strictly causal ``shift(1)`` 20-session same-time-slot RVOL on 5m bars."""
    if bars_5m.empty:
        return pd.Series(dtype=float, name="rvol_5m")

    et_idx = _to_et_index(bars_5m)
    core = get_rust_core()
    if core is not None:
        ts_ns = _extract_ts_ns(et_idx)
        vol_arr = np.ascontiguousarray(bars_5m["volume"].to_numpy(dtype=float), dtype=np.float64)
        reset_ords = (
            sorted(
                {
                    (
                        d
                        if isinstance(d, date) and not isinstance(d, datetime)
                        else date.fromisoformat(str(d).strip()[:10])
                    ).toordinal()
                    for d in epoch_reset_dates
                }
            )
            if epoch_reset_dates
            else []
        )
        rvol_list = core.compute_rvol_5m_fast(
            ts_ns,
            vol_arr,
            int(lookback_sessions),
            int(min_periods),
            reset_ords,
        )
        return pd.Series(
            np.asarray(rvol_list, dtype=np.float64),
            index=bars_5m.index,
            name="rvol_5m",
            dtype=float,
        )

    hhmm_arr = et_idx.strftime("%H:%M")
    if epoch_reset_dates:
        reset_d = sorted(
            {
                d
                if isinstance(d, date) and not isinstance(d, datetime)
                else date.fromisoformat(str(d).strip()[:10])
                for d in epoch_reset_dates
            }
        )
        bar_dates = et_idx.date
        group_keys = [
            f"{bisect.bisect_right(reset_d, d_i)}:{hhmm}"
            for d_i, hhmm in zip(bar_dates, hhmm_arr, strict=True)
        ]
        slots = pd.Series(group_keys, index=bars_5m.index)
    else:
        slots = pd.Series(hhmm_arr, index=bars_5m.index)
    vols = bars_5m["volume"].astype(float)
    baseline = vols.groupby(slots).transform(
        lambda s: s.shift(1).rolling(lookback_sessions, min_periods=min_periods).mean()
    )
    base_arr = np.asarray(baseline, dtype=float)
    vol_arr = vols.to_numpy(dtype=float)
    rvol = np.where((base_arr > 0.0) & np.isfinite(base_arr), vol_arr / base_arr, np.nan)
    return pd.Series(rvol, index=bars_5m.index, name="rvol_5m", dtype=float)


def compute_causal_vpa_5m_features(
    bars_5m: pd.DataFrame,
    *,
    rvol_5m: pd.Series,
    spread_lookback_bars: int = 20,
    spread_min_periods: int = 5,
) -> pd.DataFrame:
    """Compute strictly causal RTH-only 5m VPA bar-geometry and lagged RVOL features."""
    if (
        isinstance(spread_lookback_bars, bool)
        or not isinstance(spread_lookback_bars, int)
        or spread_lookback_bars < 1
    ):
        raise ValueError(
            f"spread_lookback_bars must be int >= 1, got {spread_lookback_bars!r}"
        )
    if (
        isinstance(spread_min_periods, bool)
        or not isinstance(spread_min_periods, int)
        or not (1 <= spread_min_periods <= spread_lookback_bars)
    ):
        raise ValueError(
            "spread_min_periods must be int in [1, spread_lookback_bars], "
            f"got {spread_min_periods!r}"
        )

    cols = (
        "spread_ratio_5m",
        "clv_5m",
        "upper_wick_ratio_5m",
        "lower_wick_ratio_5m",
        "prev_rvol_5m",
        "prev2_rvol_5m",
    )
    if bars_5m.empty:
        return pd.DataFrame(columns=list(cols), index=bars_5m.index, dtype=float)

    n = len(bars_5m)
    et_idx = _to_et_index(bars_5m)
    opens = bars_5m["open"].to_numpy(dtype=float)
    highs = bars_5m["high"].to_numpy(dtype=float)
    lows = bars_5m["low"].to_numpy(dtype=float)
    closes = bars_5m["close"].to_numpy(dtype=float)
    core = get_rust_core()
    if core is not None:
        ts_ns = _extract_ts_ns(et_idx)
        rvol_arr = np.ascontiguousarray(
            rvol_5m.reindex(bars_5m.index).to_numpy(dtype=float), dtype=np.float64
        )
        sr, clv, up, lo_w, pr1, pr2 = core.compute_causal_vpa_5m_fast(
            ts_ns,
            np.ascontiguousarray(opens, dtype=np.float64),
            np.ascontiguousarray(highs, dtype=np.float64),
            np.ascontiguousarray(lows, dtype=np.float64),
            np.ascontiguousarray(closes, dtype=np.float64),
            rvol_arr,
            int(spread_lookback_bars),
            int(spread_min_periods),
        )
        return pd.DataFrame(
            {
                "spread_ratio_5m": np.asarray(sr, dtype=np.float64),
                "clv_5m": np.asarray(clv, dtype=np.float64),
                "upper_wick_ratio_5m": np.asarray(up, dtype=np.float64),
                "lower_wick_ratio_5m": np.asarray(lo_w, dtype=np.float64),
                "prev_rvol_5m": np.asarray(pr1, dtype=np.float64),
                "prev2_rvol_5m": np.asarray(pr2, dtype=np.float64),
            },
            index=bars_5m.index,
            dtype=float,
        )

    et_times = et_idx.time
    is_rth = np.asarray(
        (et_times >= time(9, 30, 0)) & (et_times < time(16, 0, 0)),
        dtype=bool,
    )
    dates = et_idx.date

    clv_arr = np.full(n, np.nan, dtype=float)
    upper_arr = np.full(n, np.nan, dtype=float)
    lower_arr = np.full(n, np.nan, dtype=float)
    spread_arr = np.full(n, np.nan, dtype=float)

    for i in range(n):
        if not bool(is_rth[i]):
            continue
        op = float(opens[i])
        hi = float(highs[i])
        lo = float(lows[i])
        cl = float(closes[i])
        if math.isfinite(hi) and math.isfinite(lo) and hi >= lo:
            spread_arr[i] = max(0.0, hi - lo)
        if not (
            math.isfinite(op) and math.isfinite(hi) and math.isfinite(lo) and math.isfinite(cl)
        ):
            continue
        rng = hi - lo
        if rng < 0.0:
            continue
        if rng > 1e-9:
            clv_arr[i] = min(1.0, max(0.0, (cl - lo) / rng))
            upper_arr[i] = min(1.0, max(0.0, (hi - max(op, cl)) / rng))
            lower_arr[i] = min(1.0, max(0.0, (min(op, cl) - lo) / rng))
        else:
            clv_arr[i] = 0.5
            upper_arr[i] = 0.0
            lower_arr[i] = 0.0

    spread_ratio_arr = np.full(n, np.nan, dtype=float)
    if bool(is_rth.any()):
        rth_positions = np.flatnonzero(is_rth)
        rth_spreads = pd.Series(
            spread_arr[rth_positions],
            index=bars_5m.index[rth_positions],
            dtype=float,
        )
        rth_baselines = (
            rth_spreads.shift(1)
            .rolling(spread_lookback_bars, min_periods=spread_min_periods)
            .median()
            .to_numpy(dtype=float)
        )
        for pos_idx, bar_i in enumerate(rth_positions.tolist()):
            base_v = float(rth_baselines[pos_idx])
            sp_v = float(spread_arr[bar_i])
            if math.isfinite(base_v) and base_v > 1e-9 and math.isfinite(sp_v):
                spread_ratio_arr[bar_i] = sp_v / base_v

    rvol_arr = rvol_5m.reindex(bars_5m.index).to_numpy(dtype=float)
    prev_rvol_arr = np.full(n, np.nan, dtype=float)
    prev2_rvol_arr = np.full(n, np.nan, dtype=float)
    for i in range(n):
        if not bool(is_rth[i]):
            continue
        if (
            i >= 1
            and bool(is_rth[i - 1])
            and dates[i - 1] == dates[i]
            and math.isfinite(float(rvol_arr[i - 1]))
        ):
            prev_rvol_arr[i] = float(rvol_arr[i - 1])
        if (
            i >= 2
            and bool(is_rth[i - 2])
            and dates[i - 2] == dates[i]
            and math.isfinite(float(rvol_arr[i - 2]))
        ):
            prev2_rvol_arr[i] = float(rvol_arr[i - 2])

    return pd.DataFrame(
        {
            "spread_ratio_5m": spread_ratio_arr,
            "clv_5m": clv_arr,
            "upper_wick_ratio_5m": upper_arr,
            "lower_wick_ratio_5m": lower_arr,
            "prev_rvol_5m": prev_rvol_arr,
            "prev2_rvol_5m": prev2_rvol_arr,
        },
        index=bars_5m.index,
        dtype=float,
    )


def compute_vix_intraday_vwap(
    vix_bars: pd.DataFrame,
) -> tuple[pd.Series, Literal["VWAP", "TWAP_FALLBACK"]]:
    """Compute VIX Intraday VWAP with documented TWAP fallback when volume is zero/missing."""
    if vix_bars.empty:
        return pd.Series(dtype=float, name="vix_intraday_vwap"), "TWAP_FALLBACK"

    et_idx = _to_et_index(vix_bars)
    has_vol_col = "volume" in vix_bars.columns
    vol_clean = (
        vix_bars["volume"].fillna(0.0).to_numpy(dtype=float)
        if has_vol_col
        else np.zeros(len(vix_bars), dtype=float)
    )
    has_volume = has_vol_col and bool((vol_clean > 0.0).any())
    high = vix_bars["high"].to_numpy(dtype=float)
    low = vix_bars["low"].to_numpy(dtype=float)
    close = vix_bars["close"].to_numpy(dtype=float)
    core = get_rust_core()
    if core is not None:
        ts_ns = _extract_ts_ns(et_idx)
        out_list, used_vwap = core.compute_vix_intraday_vwap_fast(
            ts_ns,
            np.ascontiguousarray(high, dtype=np.float64),
            np.ascontiguousarray(low, dtype=np.float64),
            np.ascontiguousarray(close, dtype=np.float64),
            np.ascontiguousarray(vol_clean, dtype=np.float64),
            has_volume,
        )
        mode: Literal["VWAP", "TWAP_FALLBACK"] = "VWAP" if used_vwap else "TWAP_FALLBACK"
        return pd.Series(
            np.asarray(out_list, dtype=np.float64),
            index=vix_bars.index,
            name="vix_intraday_vwap",
        ), mode

    tp = (high + low + close) / 3.0

    et_dates = et_idx.date
    et_times = et_idx.time
    n = len(vix_bars)
    out = np.full(n, np.nan, dtype=float)

    if has_volume:
        vol = vix_bars["volume"].fillna(0.0).to_numpy(dtype=float)
        cur_date: date | None = None
        cum_pv = 0.0
        cum_v = 0.0
        for i in range(n):
            if et_dates[i] != cur_date:
                cur_date = et_dates[i]
                cum_pv = 0.0
                cum_v = 0.0
            if not (time(9, 30, 0) <= et_times[i] < time(16, 0, 0)):
                continue
            v_i = max(0.0, float(vol[i]))
            cum_pv += float(tp[i]) * v_i
            cum_v += v_i
            if cum_v > 0.0:
                out[i] = cum_pv / cum_v
        return pd.Series(out, index=vix_bars.index, name="vix_intraday_vwap"), "VWAP"

    cur_date = None
    cum_p = 0.0
    count = 0
    for i in range(n):
        if et_dates[i] != cur_date:
            cur_date = et_dates[i]
            cum_p = 0.0
            count = 0
        if not (time(9, 30, 0) <= et_times[i] < time(16, 0, 0)):
            continue
        cum_p += float(tp[i])
        count += 1
        out[i] = cum_p / float(count)
    return pd.Series(out, index=vix_bars.index, name="vix_intraday_vwap"), "TWAP_FALLBACK"


def evaluate_put_alignment_gate(
    *,
    paired_spot: float | None,
    paired_vwap: float | None,
    vix_close: float | None,
    vix_vwap: float | None,
    vix_rising_2bars: bool,
    put_require_breadth_below_vwap: bool = False,
    breadth_close: float | None = None,
    breadth_vwap: float | None = None,
) -> GateVerdict:
    """Enforce Section 3.3 Put Alignment Gate: paired index below VWAP + VIX confirming."""
    if paired_spot is None or paired_vwap is None or not math.isfinite(paired_vwap):
        return GateVerdict(passed=False, reason="Missing paired index VWAP context")
    if paired_spot >= paired_vwap:
        return GateVerdict(
            passed=False,
            reason=(
                f"Cross-asset divergence: paired spot {paired_spot:.2f} >= "
                f"VWAP {paired_vwap:.2f}"
            ),
        )

    vix_above = (
        vix_close is not None
        and vix_vwap is not None
        and math.isfinite(vix_close)
        and math.isfinite(vix_vwap)
        and vix_close > vix_vwap
    )
    if not (vix_above or vix_rising_2bars):
        return GateVerdict(
            passed=False,
            reason="VIX neither above VIX_Intraday_VWAP nor rising over prior 2 bars",
        )
    if put_require_breadth_below_vwap:
        if (
            breadth_close is None
            or breadth_vwap is None
            or not math.isfinite(breadth_close)
            or not math.isfinite(breadth_vwap)
        ):
            return GateVerdict(
                passed=False,
                reason="Put rejected: missing breadth ETF VWAP context",
            )
        if breadth_close >= breadth_vwap:
            return GateVerdict(
                passed=False,
                reason="Put rejected: breadth ETF not strictly below VWAP",
            )
    return GateVerdict(passed=True, reason="PUT_ALIGNMENT_PASS")


def evaluate_call_alignment_gate(
    *,
    primary_spot: float,
    primary_vwap: float,
    primary_reclaim_pivot: float | None,
    paired_spot: float | None,
    paired_vwap: float | None,
    paired_reclaim_pivot: float | None,
    vix_close: float | None,
    vix_vwap: float | None,
    tick_close: float | None,
    tick_3bar_avg: float | None,
    tick_min: float = 400.0,
    vix_rising_2bars: bool = False,
    call_breadth_mode: CallBreadthMode = "TICK_STRICT",
    call_impulse_min_ret_pct: float = 0.0008,
    primary_ret_nbar: float | None = None,
    paired_ret_nbar: float | None = None,
    breadth_close: float | None = None,
    breadth_vwap: float | None = None,
    breadth_ret_nbar: float | None = None,
    call_breadth_allow_vwap_trend_pullback: bool = False,
    primary_session_open: float | None = None,
    paired_session_open: float | None = None,
    breadth_session_open: float | None = None,
    call_max_vix_vwap_ratio: float = 1.0,
) -> GateVerdict:
    """Enforce Section 3.3 Strict Counter-Trend Call Alignment Gate."""
    if (
        vix_close is None
        or vix_vwap is None
        or not math.isfinite(vix_close)
        or not math.isfinite(vix_vwap)
    ):
        return GateVerdict(passed=False, reason="Missing VIX or VIX_Intraday_VWAP for Call gate")
    if call_max_vix_vwap_ratio <= 1.0:
        if vix_close >= vix_vwap:
            return GateVerdict(
                passed=False,
                reason=f"Call rejected: VIX {vix_close:.2f} >= VIX_Intraday_VWAP {vix_vwap:.2f}",
            )
    else:
        vix_cap = vix_vwap * call_max_vix_vwap_ratio
        if vix_close >= vix_cap:
            return GateVerdict(
                passed=False,
                reason=(
                    f"Call rejected: VIX {vix_close:.2f} >= "
                    f"VIX_Intraday_VWAP*{call_max_vix_vwap_ratio:.4f} ({vix_cap:.2f})"
                ),
            )
        if vix_close >= vix_vwap and vix_rising_2bars:
            return GateVerdict(
                passed=False,
                reason="Call rejected: VIX rising over prior 2 bars during mild VIX pullback",
            )

    eff_mode: CallBreadthMode = call_breadth_mode
    if call_breadth_mode == "TICK_OR_NON_TICK_FALLBACK":
        has_tick = (tick_close is not None and math.isfinite(tick_close)) or (
            tick_3bar_avg is not None and math.isfinite(tick_3bar_avg)
        )
        if has_tick:
            eff_mode = "TICK_STRICT"
        elif breadth_close is not None:
            eff_mode = "BREADTH_ETF_VWAP"
        else:
            eff_mode = "CROSS_INDEX_IMPULSE"

    if eff_mode == "TICK_STRICT":
        tick_ok = (
            tick_close is not None and math.isfinite(tick_close) and tick_close >= tick_min
        ) or (
            tick_3bar_avg is not None
            and math.isfinite(tick_3bar_avg)
            and tick_3bar_avg >= tick_min
        )
        if not tick_ok:
            return GateVerdict(
                passed=False,
                reason=f"Call rejected: NYSE_TICK ({tick_close}) below +{tick_min:.0f}",
            )
    else:
        if vix_rising_2bars:
            return GateVerdict(
                passed=False,
                reason="Call rejected: VIX rising over prior 2 bars",
            )
        if not (math.isfinite(primary_vwap) and primary_spot > primary_vwap):
            return GateVerdict(
                passed=False,
                reason="Call rejected: primary symbol not strictly above VWAP",
            )
        if not (
            paired_spot is not None
            and paired_vwap is not None
            and math.isfinite(paired_vwap)
            and paired_spot > paired_vwap
        ):
            return GateVerdict(
                passed=False,
                reason="Call rejected: paired index not strictly above VWAP",
            )
        if eff_mode == "BREADTH_ETF_VWAP" and not (
            breadth_close is not None
            and breadth_vwap is not None
            and math.isfinite(breadth_close)
            and math.isfinite(breadth_vwap)
            and breadth_close > breadth_vwap
        ):
            return GateVerdict(
                passed=False,
                reason="Call rejected: breadth ETF not strictly above VWAP",
            )
        session_trend_ok = (
            call_breadth_allow_vwap_trend_pullback
            and math.isfinite(primary_spot)
            and primary_session_open is not None
            and math.isfinite(primary_session_open)
            and primary_spot > primary_session_open
            and paired_spot is not None
            and math.isfinite(paired_spot)
            and paired_session_open is not None
            and math.isfinite(paired_session_open)
            and paired_spot > paired_session_open
            and (
                eff_mode != "BREADTH_ETF_VWAP"
                or (
                    breadth_close is not None
                    and math.isfinite(breadth_close)
                    and breadth_session_open is not None
                    and math.isfinite(breadth_session_open)
                    and breadth_close > breadth_session_open
                )
            )
        )
        if not session_trend_ok:
            if (
                primary_ret_nbar is None
                or not math.isfinite(primary_ret_nbar)
                or primary_ret_nbar < call_impulse_min_ret_pct
            ):
                return GateVerdict(
                    passed=False,
                    reason=(
                        f"Call rejected: primary impulse ({primary_ret_nbar}) < "
                        f"{call_impulse_min_ret_pct:.6f}"
                    ),
                )
            if (
                paired_ret_nbar is None
                or not math.isfinite(paired_ret_nbar)
                or paired_ret_nbar < call_impulse_min_ret_pct
            ):
                return GateVerdict(
                    passed=False,
                    reason=(
                        f"Call rejected: paired impulse ({paired_ret_nbar}) < "
                        f"{call_impulse_min_ret_pct:.6f}"
                    ),
                )
            if eff_mode == "BREADTH_ETF_VWAP" and (
                breadth_ret_nbar is None
                or not math.isfinite(breadth_ret_nbar)
                or breadth_ret_nbar <= 0.0
            ):
                return GateVerdict(
                    passed=False,
                    reason=f"Call rejected: breadth ETF impulse ({breadth_ret_nbar}) <= 0",
                )

    primary_ok = (math.isfinite(primary_vwap) and primary_spot > primary_vwap) or (
        primary_reclaim_pivot is not None and primary_spot > primary_reclaim_pivot
    )
    if not primary_ok:
        return GateVerdict(passed=False, reason="Call rejected: primary symbol below VWAP/pivot")

    if paired_spot is None or paired_vwap is None:
        return GateVerdict(passed=False, reason="Missing paired symbol context for Call gate")
    paired_ok = (math.isfinite(paired_vwap) and paired_spot > paired_vwap) or (
        paired_reclaim_pivot is not None and paired_spot > paired_reclaim_pivot
    )
    if not paired_ok:
        return GateVerdict(
            passed=False,
            reason="Call rejected: paired index below VWAP/reclaim pivot",
        )
    return GateVerdict(passed=True, reason="CALL_ALIGNMENT_PASS")


@dataclass
class _PendingBreakdown:
    level_name: str
    level_price: float
    bars_elapsed: int = 0
    break_rvol: float = float("nan")
    min_approach_rvol: float = float("inf")


@dataclass
class _RecentSweep:
    level_name: str
    level_price: float
    bars_elapsed: int = 0


@dataclass
class SetupStateMachine:
    """Deterministic closed-5m/15m setup evaluator for PUT_A/B and CALL_A/B."""

    config: Layer2Config = field(default_factory=Layer2Config)
    _pending_breakdowns: dict[tuple[str, str], _PendingBreakdown] = field(
        default_factory=dict, init=False
    )
    _recent_sweeps: dict[tuple[str, str], _RecentSweep] = field(default_factory=dict, init=False)
    _vwap_pullback_fired_session: dict[str, str] = field(default_factory=dict, init=False)
    _vwap_pullback_last_ts: dict[str, tuple[str, pd.Timestamp]] = field(
        default_factory=dict, init=False
    )

    def reset_session(self, symbol: str | None = None) -> None:
        """Clear intraday state between trading sessions."""
        if symbol is None:
            self._pending_breakdowns.clear()
            self._recent_sweeps.clear()
            self._vwap_pullback_fired_session.clear()
            self._vwap_pullback_last_ts.clear()
            return
        sym = symbol.upper()
        self._pending_breakdowns = {
            k: v for k, v in self._pending_breakdowns.items() if k[0] != sym
        }
        self._recent_sweeps = {k: v for k, v in self._recent_sweeps.items() if k[0] != sym}
        self._vwap_pullback_fired_session.pop(sym, None)
        self._vwap_pullback_last_ts.pop(sym, None)

    def mark_signal_accepted(self, signal: SetupSignal, session_date: str) -> None:
        """Commit the per-session VWAP pullback latch once a signal is accepted."""
        if (
            signal.setup_type == "CALL_SETUP_B"
            and signal.reference_level_name == "Intraday_VWAP"
        ):
            sym_u = signal.symbol.upper()
            self._vwap_pullback_fired_session[sym_u] = session_date
            self._vwap_pullback_last_ts[sym_u] = (session_date, signal.timestamp_et)

    def _stop_buffer(self, level_name: str, spot: float) -> float:
        pct_buf = spot * self.config.chart_stop_buffer_pct
        if level_name in {"PDL", "PDH", "climax_low_B", "AVWAP_climax_low_B"}:
            return max(pct_buf, self.config.macro_pivot_stop_buffer_dollars)
        return pct_buf

    def evaluate_bar(self, ctx: ClosedBarContext) -> tuple[SetupSignal, ...]:
        """Evaluate all four canonical setups strictly on a closed 5m/15m candle."""
        if not ctx.is_closed_bar:
            return ()

        sym = ctx.symbol.upper()
        signals: list[SetupSignal] = []

        put_ext = check_overextension_guard("PUT", ctx.close_5m, ctx.vwap_plus2, ctx.vwap_minus2)
        call_ext = check_overextension_guard("CALL", ctx.close_5m, ctx.vwap_plus2, ctx.vwap_minus2)
        put_gate = evaluate_put_alignment_gate(
            paired_spot=ctx.paired_spot,
            paired_vwap=ctx.paired_vwap,
            vix_close=ctx.vix_close,
            vix_vwap=ctx.vix_vwap,
            vix_rising_2bars=ctx.vix_rising_2bars,
            put_require_breadth_below_vwap=self.config.put_require_breadth_below_vwap,
            breadth_close=ctx.breadth_close,
            breadth_vwap=ctx.breadth_vwap,
        )
        call_gate = evaluate_call_alignment_gate(
            primary_spot=ctx.close_5m,
            primary_vwap=ctx.intraday_vwap,
            primary_reclaim_pivot=ctx.primary_reclaim_pivot,
            paired_spot=ctx.paired_spot,
            paired_vwap=ctx.paired_vwap,
            paired_reclaim_pivot=ctx.paired_reclaim_pivot,
            vix_close=ctx.vix_close,
            vix_vwap=ctx.vix_vwap,
            tick_close=ctx.tick_close,
            tick_3bar_avg=ctx.tick_3bar_avg,
            tick_min=self.config.call_tick_min,
            vix_rising_2bars=ctx.vix_rising_2bars,
            call_breadth_mode=self.config.call_breadth_mode,
            call_impulse_min_ret_pct=self.config.call_impulse_min_ret_pct,
            primary_ret_nbar=ctx.primary_ret_nbar,
            paired_ret_nbar=ctx.paired_ret_nbar,
            breadth_close=ctx.breadth_close,
            breadth_vwap=ctx.breadth_vwap,
            breadth_ret_nbar=ctx.breadth_ret_nbar,
            call_breadth_allow_vwap_trend_pullback=self.config.call_breadth_allow_vwap_trend_pullback,
            primary_session_open=ctx.primary_session_open,
            paired_session_open=ctx.paired_session_open,
            breadth_session_open=ctx.breadth_session_open,
            call_max_vix_vwap_ratio=self.config.call_max_vix_vwap_ratio,
        )

        # 1. PUT_SETUP_A — Failed Relief Bounce into Resistance
        if self.config.enable_put_setup_a:
            res_levels: list[tuple[str, float]] = []
            if math.isfinite(ctx.intraday_vwap):
                res_levels.append(("Intraday_VWAP", ctx.intraday_vwap))
            if ctx.avwap_lower_high_C is not None and math.isfinite(ctx.avwap_lower_high_C):
                res_levels.append(("AVWAP_lower_high_C", ctx.avwap_lower_high_C))
            if ctx.liquidity.pdh is not None:
                res_levels.append(("PDH", ctx.liquidity.pdh))
            if ctx.liquidity.onh is not None:
                res_levels.append(("ONH", ctx.liquidity.onh))
            if ctx.upper_hvn_edge is not None:
                res_levels.append(("Upper_HVN", ctx.upper_hvn_edge))

            bearish_engulfing = (
                ctx.close_5m < ctx.open_5m
                and ctx.prev_close_5m > ctx.prev_open_5m
                and ctx.open_5m >= ctx.prev_close_5m
                and ctx.close_5m <= ctx.prev_open_5m
            )
            lower_high_rejection = (
                ctx.close_5m < ctx.open_5m
                and ctx.high_5m <= ctx.prev_high_5m
            )
            vpa_upthrust_rejection = (
                self.config.enable_put_setup_a_vpa_upthrust
                and ctx.prev_rvol_5m is not None
                and ctx.high_5m > ctx.prev_high_5m
                and ctx.upper_wick_ratio_5m is not None
                and math.isfinite(ctx.upper_wick_ratio_5m)
                and ctx.upper_wick_ratio_5m >= self.config.put_setup_a_upthrust_min_upper_wick
                and ctx.clv_5m is not None
                and math.isfinite(ctx.clv_5m)
                and ctx.clv_5m <= self.config.put_setup_a_upthrust_max_clv
                and math.isfinite(ctx.rvol_5m)
                and ctx.rvol_5m >= self.config.put_setup_a_upthrust_min_rvol
            )
            put_a_rvol_ok = self.config.put_setup_a_min_rvol <= 0.0 or (
                math.isfinite(ctx.rvol_5m) and ctx.rvol_5m >= self.config.put_setup_a_min_rvol
            )
            if (
                (bearish_engulfing or lower_high_rejection or vpa_upthrust_rejection)
                and put_ext.passed
                and put_gate.passed
                and put_a_rvol_ok
            ):
                tol = self.config.resistance_tolerance_pct
                for name, lvl in res_levels:
                    tagged = (
                        ctx.high_5m >= lvl * (1.0 - tol)
                        and ctx.high_5m <= lvl * (1.0 + tol) * 1.002
                    )
                    if tagged and ctx.close_5m < lvl:
                        swing_high = max(ctx.high_5m, ctx.prev_high_5m)
                        stop_lvl = swing_high + ctx.close_5m * self.config.chart_stop_buffer_pct
                        signals.append(
                            SetupSignal(
                                symbol=sym,
                                timestamp_et=ctx.bar_timestamp_et,
                                direction="PUT",
                                setup_type="PUT_SETUP_A",
                                reference_level_name=name,
                                reference_level_price=lvl,
                                chart_invalidation_level=stop_lvl,
                                signal_close=ctx.close_5m,
                                rvol_5m=ctx.rvol_5m,
                                reason=f"Failed relief bounce at {name} ({lvl:.2f})",
                            )
                        )
                        break

        # 2. PUT_SETUP_B — Confirmed Support Breakdown & Two-Phase Retest State Machine
        rvol_ok = math.isfinite(ctx.rvol_5m) and ctx.rvol_5m >= self.config.rvol_breakout_min
        if not self.config.enable_put_setup_b:
            for key in [k for k in list(self._pending_breakdowns) if k[0] == sym]:
                del self._pending_breakdowns[key]
        else:
            support_levels: list[tuple[str, float]] = []
            if ctx.liquidity.pdl is not None:
                support_levels.append(("PDL", ctx.liquidity.pdl))
            if ctx.liquidity.onl is not None:
                support_levels.append(("ONL", ctx.liquidity.onl))
            if ctx.liquidity.orl_15 is not None:
                support_levels.append(("ORL_15", ctx.liquidity.orl_15))
            if ctx.climax_low_B_price is not None:
                support_levels.append(("climax_low_B", ctx.climax_low_B_price))
            if ctx.avwap_climax_low_B is not None and math.isfinite(ctx.avwap_climax_low_B):
                support_levels.append(("AVWAP_climax_low_B", ctx.avwap_climax_low_B))

            put_b_emitted = False
            active_keys = [k for k in list(self._pending_breakdowns) if k[0] == sym]
            for key in active_keys:
                pending = self._pending_breakdowns[key]
                pending.bars_elapsed += 1
                if pending.bars_elapsed > self.config.retest_max_bars:
                    del self._pending_breakdowns[key]
                    continue
                if ctx.close_5m > pending.level_price:
                    # Reclaim invalidates pending breakdown.
                    del self._pending_breakdowns[key]
                    continue

                retest_floor = pending.level_price * (1.0 - self.config.retest_tolerance_pct)
                touched_from_below = ctx.high_5m >= retest_floor
                bearish_close = ctx.close_5m < ctx.open_5m and ctx.close_5m < pending.level_price
                put_b_retest_rvol_ok = self.config.put_setup_b_retest_min_rvol <= 0.0 or (
                    math.isfinite(ctx.rvol_5m)
                    and ctx.rvol_5m >= self.config.put_setup_b_retest_min_rvol
                )
                put_b_retest_dryup_ok = (
                    not self.config.put_setup_b_require_retest_volume_dryup
                    or (
                        math.isfinite(pending.break_rvol)
                        and (
                            pending.bars_elapsed == 1
                            or (
                                math.isfinite(pending.min_approach_rvol)
                                and pending.min_approach_rvol < pending.break_rvol
                            )
                        )
                    )
                )
                if (
                    not put_b_emitted
                    and touched_from_below
                    and bearish_close
                    and put_b_retest_rvol_ok
                    and put_b_retest_dryup_ok
                    and put_ext.passed
                    and put_gate.passed
                ):
                    stop_lvl = pending.level_price + self._stop_buffer(
                        pending.level_name, ctx.close_5m
                    )
                    signals.append(
                        SetupSignal(
                            symbol=sym,
                            timestamp_et=ctx.bar_timestamp_et,
                            direction="PUT",
                            setup_type="PUT_SETUP_B",
                            reference_level_name=pending.level_name,
                            reference_level_price=pending.level_price,
                            chart_invalidation_level=stop_lvl,
                            signal_close=ctx.close_5m,
                            rvol_5m=ctx.rvol_5m,
                            reason=(
                                f"2-phase breakdown retest rejection at "
                                f"{pending.level_name} ({pending.level_price:.2f})"
                            ),
                        )
                    )
                    del self._pending_breakdowns[key]
                    put_b_emitted = True

                if key in self._pending_breakdowns and math.isfinite(ctx.rvol_5m):
                    pending.min_approach_rvol = min(pending.min_approach_rvol, ctx.rvol_5m)

            # Phase 1 breakdown detection (never fires PUT_SETUP_B on the break bar itself).
            if rvol_ok:
                for name, lvl in support_levels:
                    key = (sym, name)
                    if key in self._pending_breakdowns:
                        continue
                    broke_below = ctx.close_5m < lvl and (
                        ctx.prev_close_5m >= lvl or ctx.open_5m >= lvl or ctx.high_5m >= lvl
                    )
                    if broke_below:
                        self._pending_breakdowns[key] = _PendingBreakdown(
                            level_name=name,
                            level_price=lvl,
                            bars_elapsed=0,
                            break_rvol=ctx.rvol_5m,
                        )

        # 3. CALL_SETUP_A — Liquidity-Sweep Double-Bottom Reclaim
        if not self.config.enable_call_setup_a:
            for key in [k for k in list(self._recent_sweeps) if k[0] == sym]:
                del self._recent_sweeps[key]
        else:
            sweep_levels: list[tuple[str, float]] = []
            if ctx.liquidity.pdl is not None:
                sweep_levels.append(("PDL", ctx.liquidity.pdl))
            if ctx.liquidity.onl is not None:
                sweep_levels.append(("ONL", ctx.liquidity.onl))
            if self.config.include_orl15_in_call_setup_a and ctx.liquidity.orl_15 is not None:
                sweep_levels.append(("ORL_15", ctx.liquidity.orl_15))
            if ctx.climax_low_B_price is not None:
                sweep_levels.append(("climax_low_B", ctx.climax_low_B_price))

            sweep_keys = [k for k in list(self._recent_sweeps) if k[0] == sym]
            call_a_emitted = False
            reclaim_rvol_ok = (
                math.isfinite(ctx.rvol_5m) and ctx.rvol_5m >= self.config.rvol_reclaim_min
            )
            for key in sweep_keys:
                sweep = self._recent_sweeps[key]
                sweep.bars_elapsed += 1
                if sweep.bars_elapsed > self.config.sweep_reclaim_max_bars:
                    del self._recent_sweeps[key]
                    continue
                reclaimed_both = (
                    ctx.close_5m > sweep.level_price
                    and math.isfinite(ctx.intraday_vwap)
                    and ctx.close_5m > ctx.intraday_vwap
                )
                if (
                    not call_a_emitted
                    and reclaimed_both
                    and reclaim_rvol_ok
                    and call_ext.passed
                    and call_gate.passed
                ):
                    lvl_stop = sweep.level_price - self._stop_buffer(
                        sweep.level_name, ctx.close_5m
                    )
                    stop_lvl = max(lvl_stop, ctx.intraday_vwap)
                    signals.append(
                        SetupSignal(
                            symbol=sym,
                            timestamp_et=ctx.bar_timestamp_et,
                            direction="CALL",
                            setup_type="CALL_SETUP_A",
                            reference_level_name=sweep.level_name,
                            reference_level_price=sweep.level_price,
                            chart_invalidation_level=stop_lvl,
                            signal_close=ctx.close_5m,
                            rvol_5m=ctx.rvol_5m,
                            reason=f"Liquidity sweep reclaim of {sweep.level_name} + VWAP",
                        )
                    )
                    del self._recent_sweeps[key]
                    call_a_emitted = True

            if (
                self.config.enable_call_setup_a_stopping_hammer
                and not call_a_emitted
                and call_ext.passed
                and call_gate.passed
            ):
                for name, lvl in sweep_levels:
                    if (
                        ctx.low_5m < lvl
                        and ctx.close_5m > lvl
                        and math.isfinite(ctx.intraday_vwap)
                        and ctx.close_5m > ctx.intraday_vwap
                        and ctx.lower_wick_ratio_5m is not None
                        and math.isfinite(ctx.lower_wick_ratio_5m)
                        and ctx.lower_wick_ratio_5m
                        >= self.config.call_setup_a_hammer_min_lower_wick
                        and ctx.clv_5m is not None
                        and math.isfinite(ctx.clv_5m)
                        and ctx.clv_5m >= self.config.call_setup_a_hammer_min_clv
                        and math.isfinite(ctx.rvol_5m)
                        and ctx.rvol_5m >= self.config.call_setup_a_hammer_min_rvol
                    ):
                        stop_lvl = max(
                            lvl - self._stop_buffer(name, ctx.close_5m),
                            ctx.intraday_vwap,
                        )
                        signals.append(
                            SetupSignal(
                                symbol=sym,
                                timestamp_et=ctx.bar_timestamp_et,
                                direction="CALL",
                                setup_type="CALL_SETUP_A",
                                reference_level_name=name,
                                reference_level_price=lvl,
                                chart_invalidation_level=stop_lvl,
                                signal_close=ctx.close_5m,
                                rvol_5m=ctx.rvol_5m,
                                reason=f"Stopping-volume hammer reclaim of {name} + VWAP",
                            )
                        )
                        self._recent_sweeps.pop((sym, name), None)
                        call_a_emitted = True
                        break

            # Detect new sweep (either prior bar swept and same bar can't trigger without >=1 bar,
            # or bar itself flushes beneath support and closes below -> subsequent 1..6 bars
            # reclaim).
            sweep_rvol_ok = self.config.call_setup_a_sweep_min_rvol <= 0.0 or (
                math.isfinite(ctx.rvol_5m)
                and ctx.rvol_5m >= self.config.call_setup_a_sweep_min_rvol
            )
            for name, lvl in sweep_levels:
                key = (sym, name)
                if (
                    sweep_rvol_ok
                    and ctx.low_5m < lvl
                    and ctx.close_5m <= lvl
                    and key not in self._recent_sweeps
                ):
                    self._recent_sweeps[key] = _RecentSweep(
                        level_name=name,
                        level_price=lvl,
                        bars_elapsed=0,
                    )

        # 4. CALL_SETUP_B — Post-Catalyst ORB / VWAP Pullback Hold
        if not self.config.enable_call_setup_b:
            self._vwap_pullback_fired_session.pop(sym, None)
            self._vwap_pullback_last_ts.pop(sym, None)
        elif call_ext.passed and call_gate.passed and math.isfinite(ctx.intraday_vwap):
            sess_key = ctx.liquidity.session_date
            pb_tol = self.config.vwap_pullback_tolerance_pct
            touched_vwap = (
                ctx.low_5m <= ctx.intraday_vwap * (1.0 + pb_tol)
                and ctx.low_5m >= ctx.intraday_vwap * (1.0 - pb_tol * 3.0)
            )
            bullish_hold = (
                ctx.close_5m > ctx.open_5m
                and ctx.close_5m > ctx.intraday_vwap
                and ctx.low_5m >= ctx.prev_low_5m * (1.0 - 0.0005)
            )
            call_b_rvol_ok = self.config.call_setup_b_min_rvol <= 0.0 or (
                math.isfinite(ctx.rvol_5m) and ctx.rvol_5m >= self.config.call_setup_b_min_rvol
            )
            if self.config.vwap_pullback_cooldown_bars is None:
                pullback_not_latched = self._vwap_pullback_fired_session.get(sym) != sess_key
            else:
                last_entry = self._vwap_pullback_last_ts.get(sym)
                pullback_not_latched = (
                    last_entry is None
                    or last_entry[0] != sess_key
                    or (ctx.bar_timestamp_et - last_entry[1])
                    >= pd.Timedelta(
                        minutes=ctx.bar_timeframe_minutes
                        * self.config.vwap_pullback_cooldown_bars
                    )
                )
            pullback_dryup_ok = (
                not self.config.call_setup_b_pullback_require_volume_dryup
                or (
                    ctx.prev_rvol_5m is not None
                    and math.isfinite(ctx.prev_rvol_5m)
                    and ctx.prev_rvol_5m <= 1.0
                    and math.isfinite(ctx.rvol_5m)
                    and ctx.rvol_5m > ctx.prev_rvol_5m
                )
            )
            path1_ready = (
                pullback_not_latched
                and touched_vwap
                and bullish_hold
                and call_b_rvol_ok
                and pullback_dryup_ok
            )
            orh = ctx.liquidity.orh_15
            orb_clv_ok = self.config.call_setup_b_orb_min_clv is None or (
                ctx.clv_5m is not None
                and math.isfinite(ctx.clv_5m)
                and ctx.clv_5m >= self.config.call_setup_b_orb_min_clv
            )
            orb_spread_ok = self.config.call_setup_b_orb_min_spread_ratio is None or (
                ctx.spread_ratio_5m is not None
                and math.isfinite(ctx.spread_ratio_5m)
                and ctx.spread_ratio_5m >= self.config.call_setup_b_orb_min_spread_ratio
            )
            orb_wick_ok = self.config.call_setup_b_orb_max_upper_wick is None or (
                ctx.upper_wick_ratio_5m is not None
                and math.isfinite(ctx.upper_wick_ratio_5m)
                and ctx.upper_wick_ratio_5m <= self.config.call_setup_b_orb_max_upper_wick
            )
            path2_ready = (
                orh is not None
                and ctx.close_5m > orh
                and ctx.prev_close_5m <= orh
                and rvol_ok
                and orb_clv_ok
                and orb_spread_ok
                and orb_wick_ok
            )
            if path1_ready or path2_ready:
                if path1_ready and not self.config.defer_vwap_pullback_latch_until_accepted:
                    self._vwap_pullback_fired_session[sym] = sess_key
                    self._vwap_pullback_last_ts[sym] = (sess_key, ctx.bar_timestamp_et)
                if self.config.call_setup_b_buffered_stop:
                    stop_buf = ctx.close_5m * self.config.chart_stop_buffer_pct
                    if path1_ready:
                        stop_lvl = (
                            min(ctx.low_5m, ctx.prev_low_5m, ctx.intraday_vwap) - stop_buf
                        )
                    else:
                        stop_lvl = min(ctx.low_5m, cast(float, orh)) - stop_buf
                else:
                    stop_candidates = [ctx.intraday_vwap]
                    if ctx.liquidity.or_mid is not None and ctx.liquidity.or_mid < ctx.close_5m:
                        stop_candidates.append(ctx.liquidity.or_mid)
                    stop_lvl = max(stop_candidates)
                ref_name = "Intraday_VWAP" if path1_ready else "ORH_15"
                ref_price = ctx.intraday_vwap if path1_ready else cast(float, orh)
                signals.append(
                    SetupSignal(
                        symbol=sym,
                        timestamp_et=ctx.bar_timestamp_et,
                        direction="CALL",
                        setup_type="CALL_SETUP_B",
                        reference_level_name=ref_name,
                        reference_level_price=ref_price,
                        chart_invalidation_level=stop_lvl,
                        signal_close=ctx.close_5m,
                        rvol_5m=ctx.rvol_5m,
                        reason=f"CALL_SETUP_B triggered via {ref_name} ({ref_price:.2f})",
                    )
                )

        return tuple(signals)
