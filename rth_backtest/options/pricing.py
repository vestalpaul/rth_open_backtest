"""Pure stateless Black-Scholes pricing, analytical Greeks, strike rounding, and causal HV."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal, cast

import numpy as np
import pandas as pd

from rth_backtest._rust_bridge import get_rust_core
from rth_backtest.bar_store import ET_TZ

OptionRight = Literal["C", "P"]
TRADING_DAYS_PER_YEAR: float = 252.0

_SQRT_2: float = math.sqrt(2.0)
_SQRT_2PI: float = math.sqrt(2.0 * math.pi)
_INV_SQRT_2PI: float = 1.0 / _SQRT_2PI

# Acklam rational approximation coefficients for inverse standard normal CDF.
_PPF_A: tuple[float, ...] = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_PPF_B: tuple[float, ...] = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_PPF_C: tuple[float, ...] = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_PPF_D: tuple[float, ...] = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)


@dataclass(frozen=True, slots=True)
class Greeks:
    """Analytical European option Greeks container.

    Units:
        - ``delta``: dV/dS (calls in [0, 1], puts in [-1, 0])
        - ``gamma``: d^2V/dS^2 (>= 0)
        - ``theta``: per calendar day (-1/365 * dV/dT)
        - ``vega``: per +1% (+0.01) implied volatility move (0.01 * dV/dsigma)
    """

    delta: float
    gamma: float
    theta: float
    vega: float


def norm_pdf(x: float) -> float:
    """Standard normal probability density function."""
    return math.exp(-0.5 * x * x) * _INV_SQRT_2PI


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * math.erfc(-x / _SQRT_2)


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF via Acklam approximation + Halley refinement."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must be strictly in (0, 1), got {p}")

    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = (
            ((((_PPF_C[0] * q + _PPF_C[1]) * q + _PPF_C[2]) * q + _PPF_C[3]) * q + _PPF_C[4]) * q
            + _PPF_C[5]
        )
        den = (((_PPF_D[0] * q + _PPF_D[1]) * q + _PPF_D[2]) * q + _PPF_D[3]) * q + 1.0
        x = num / den
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        num = (
            (((((_PPF_A[0] * r + _PPF_A[1]) * r + _PPF_A[2]) * r + _PPF_A[3]) * r + _PPF_A[4]) * r)
            + _PPF_A[5]
        ) * q
        den = (
            ((((_PPF_B[0] * r + _PPF_B[1]) * r + _PPF_B[2]) * r + _PPF_B[3]) * r + _PPF_B[4]) * r
            + 1.0
        )
        x = num / den
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        num = (
            ((((_PPF_C[0] * q + _PPF_C[1]) * q + _PPF_C[2]) * q + _PPF_C[3]) * q + _PPF_C[4]) * q
            + _PPF_C[5]
        )
        den = (((_PPF_D[0] * q + _PPF_D[1]) * q + _PPF_D[2]) * q + _PPF_D[3]) * q + 1.0
        x = -(num / den)

    # Two Halley refinement steps achieve full float64 precision.
    for _ in range(2):
        err = norm_cdf(x) - p
        u = err * _SQRT_2PI * math.exp(0.5 * x * x)
        denom = 1.0 + 0.5 * x * u
        if denom != 0.0:
            x -= u / denom
    return x


def _validate_bs_inputs(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    right: OptionRight,
    dividend_yield: float = 0.0,
) -> None:
    if spot <= 0.0 or not math.isfinite(spot):
        raise ValueError(f"spot must be finite and > 0, got {spot}")
    if strike <= 0.0 or not math.isfinite(strike):
        raise ValueError(f"strike must be finite and > 0, got {strike}")
    if not math.isfinite(time_to_expiry):
        raise ValueError(f"time_to_expiry must be finite, got {time_to_expiry}")
    if not math.isfinite(rate):
        raise ValueError(f"rate must be finite, got {rate}")
    if not math.isfinite(dividend_yield):
        raise ValueError(f"dividend_yield must be finite, got {dividend_yield}")
    if volatility < 0.0 or not math.isfinite(volatility):
        raise ValueError(f"volatility must be finite and >= 0, got {volatility}")
    if right not in ("C", "P"):
        raise ValueError(f"right must be 'C' or 'P', got '{right}'")


def bs_price(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    right: OptionRight,
    *,
    dividend_yield: float = 0.0,
) -> float:
    """Compute European Black-Scholes option price with safe T->0 and sigma->0 guards."""
    _validate_bs_inputs(
        spot, strike, time_to_expiry, rate, volatility, right, dividend_yield
    )

    if time_to_expiry <= 0.0:
        intrinsic = (spot - strike) if right == "C" else (strike - spot)
        return max(0.0, float(intrinsic))

    df_q = math.exp(-dividend_yield * time_to_expiry)
    df_r = math.exp(-rate * time_to_expiry)
    if volatility <= 1e-12:
        fwd = spot * df_q - strike * df_r
        val = fwd if right == "C" else -fwd
        return max(0.0, float(val))

    sqrt_t = math.sqrt(time_to_expiry)
    vol_sqrt_t = volatility * sqrt_t
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * volatility * volatility) * time_to_expiry
    ) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    if right == "C":
        price = spot * df_q * norm_cdf(d1) - strike * df_r * norm_cdf(d2)
    else:
        price = strike * df_r * norm_cdf(-d2) - spot * df_q * norm_cdf(-d1)
    return max(0.0, float(price))


def bs_greeks(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    right: OptionRight,
    *,
    dividend_yield: float = 0.0,
) -> Greeks:
    """Compute analytical European Black-Scholes Greeks with safe boundary guards."""
    _validate_bs_inputs(
        spot, strike, time_to_expiry, rate, volatility, right, dividend_yield
    )

    if time_to_expiry <= 1e-12 or volatility <= 1e-12:
        t_pos = max(time_to_expiry, 0.0)
        df_q = math.exp(-dividend_yield * t_pos)
        df_r = math.exp(-rate * t_pos)
        fwd_spot = spot * df_q
        disc_strike = strike * df_r
        is_atm = math.isclose(fwd_spot, disc_strike, rel_tol=1e-12, abs_tol=1e-12)
        if right == "C":
            delta = 0.5 * df_q if is_atm else (df_q if fwd_spot > disc_strike else 0.0)
        else:
            delta = -0.5 * df_q if is_atm else (-df_q if fwd_spot < disc_strike else 0.0)
        return Greeks(delta=delta, gamma=0.0, theta=0.0, vega=0.0)

    sqrt_t = math.sqrt(time_to_expiry)
    vol_sqrt_t = volatility * sqrt_t
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * volatility * volatility) * time_to_expiry
    ) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    df_q = math.exp(-dividend_yield * time_to_expiry)
    df_r = math.exp(-rate * time_to_expiry)
    pdf_d1 = norm_pdf(d1)

    if right == "C":
        cdf_d1 = norm_cdf(d1)
        cdf_d2 = norm_cdf(d2)
        delta = df_q * cdf_d1
        d_price_d_t = (
            (spot * df_q * pdf_d1 * volatility) / (2.0 * sqrt_t)
            + rate * strike * df_r * cdf_d2
            - dividend_yield * spot * df_q * cdf_d1
        )
    else:
        cdf_neg_d1 = norm_cdf(-d1)
        cdf_neg_d2 = norm_cdf(-d2)
        delta = -df_q * cdf_neg_d1
        d_price_d_t = (
            (spot * df_q * pdf_d1 * volatility) / (2.0 * sqrt_t)
            - rate * strike * df_r * cdf_neg_d2
            + dividend_yield * spot * df_q * cdf_neg_d1
        )

    gamma = (df_q * pdf_d1) / (spot * vol_sqrt_t)
    theta = -d_price_d_t / 365.0
    vega = 0.01 * spot * df_q * pdf_d1 * sqrt_t
    return Greeks(delta=delta, gamma=gamma, theta=theta, vega=vega)


def strike_increment(spot: float) -> float:
    """Return standard US equity option strike increment ($0.50/$1/$2.50/$5)."""
    if spot <= 0.0 or not math.isfinite(spot):
        raise ValueError(f"spot must be finite and > 0, got {spot}")
    if spot < 25.0:
        return 0.50
    if spot < 200.0:
        return 1.00
    if spot < 500.0:
        return 2.50
    return 5.00


def round_strike(
    raw_strike: float,
    spot: float | None = None,
    *,
    increment: float | None = None,
) -> float:
    """Round a raw strike to the nearest US equity option strike increment."""
    if increment is not None:
        if increment <= 0.0 or not math.isfinite(increment):
            raise ValueError(f"increment must be finite and > 0, got {increment}")
        step = float(increment)
    elif spot is not None:
        step = strike_increment(spot)
    else:
        step = strike_increment(max(raw_strike, 1e-6))

    rounded = round(raw_strike / step) * step
    return round(max(step, rounded), 6)


def solve_strike_for_delta(
    spot: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    right: OptionRight,
    target_delta: float,
    *,
    dividend_yield: float = 0.0,
    round_to_increment: bool = True,
    increment: float | None = None,
) -> float:
    """Invert Black-Scholes delta analytically to find the strike matching ``target_delta``."""
    _validate_bs_inputs(
        spot, spot, time_to_expiry, rate, volatility, right, dividend_yield
    )

    t_pos = max(time_to_expiry, 0.0)
    df_q_inv = math.exp(dividend_yield * t_pos)
    if right == "C":
        if not (0.0 < target_delta < 1.0):
            raise ValueError(f"Call target_delta must be in (0, 1), got {target_delta}")
        n_d1 = target_delta * df_q_inv
    else:
        abs_delta = abs(target_delta)
        if not (0.0 < abs_delta < 1.0):
            raise ValueError(
                f"Put target_delta magnitude must be in (0, 1), got {target_delta}"
            )
        n_d1 = 1.0 - abs_delta * df_q_inv

    if time_to_expiry <= 1e-12 or volatility <= 1e-12:
        raw_k = spot
    else:
        n_d1_clamped = min(max(n_d1, 1e-9), 1.0 - 1e-9)
        d1 = norm_ppf(n_d1_clamped)
        raw_k = spot * math.exp(
            (rate - dividend_yield + 0.5 * volatility * volatility) * time_to_expiry
            - d1 * volatility * math.sqrt(time_to_expiry)
        )

    if round_to_increment:
        return round_strike(raw_k, spot, increment=increment)
    return float(raw_k)


def to_et_timestamp(ts: pd.Timestamp | datetime | str) -> pd.Timestamp:
    """Normalize a timestamp to an ``America/New_York`` timezone-aware ``pd.Timestamp``."""
    stamp = cast(pd.Timestamp, pd.Timestamp(ts))
    if stamp.tzinfo is None:
        return cast(pd.Timestamp, stamp.tz_localize(ET_TZ))
    return cast(pd.Timestamp, stamp.tz_convert(ET_TZ))


def add_trading_days(start_date: date | str, trading_days: int) -> date:
    """Advance ``start_date`` forward by ``trading_days`` weekday sessions (Mon-Fri)."""
    if trading_days < 0:
        raise ValueError(f"trading_days must be >= 0, got {trading_days}")
    cur = (
        start_date
        if isinstance(start_date, date) and not isinstance(start_date, datetime)
        else cast(pd.Timestamp, pd.Timestamp(start_date)).date()
    )
    remaining = int(trading_days)
    while remaining > 0:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            remaining -= 1
    return cur


def trading_session_dte(as_of_date: date, expiration: date) -> int:
    """Count integer weekday trading sessions from ``as_of_date`` to ``expiration``."""
    if expiration < as_of_date:
        return -1
    if expiration == as_of_date:
        return 0
    return int(np.busday_count(as_of_date.isoformat(), expiration.isoformat()))


def trading_days_to_expiry(
    as_of_et: pd.Timestamp | datetime | str,
    expiration: date | str,
) -> float:
    """Compute continuous remaining RTH trading days to ``expiration`` (16:00 ET close)."""
    ts = to_et_timestamp(as_of_et)
    exp_date = (
        expiration
        if isinstance(expiration, date) and not isinstance(expiration, datetime)
        else cast(pd.Timestamp, pd.Timestamp(expiration)).date()
    )
    cur_date = ts.date()
    if cur_date > exp_date:
        return 0.0

    minute_of_day = ts.hour * 60.0 + ts.minute + ts.second / 60.0
    if cur_date.weekday() < 5:
        if minute_of_day <= 9.5 * 60.0:
            today_rem = 1.0
        elif minute_of_day >= 16.0 * 60.0:
            today_rem = 0.0
        else:
            today_rem = (16.0 * 60.0 - minute_of_day) / 390.0
    else:
        today_rem = 0.0

    if cur_date == exp_date:
        return float(today_rem)

    future_bdays = 0
    probe = cur_date + timedelta(days=1)
    while probe <= exp_date:
        if probe.weekday() < 5:
            future_bdays += 1
        probe += timedelta(days=1)

    return float(today_rem + future_bdays)


def years_to_expiry(
    as_of_et: pd.Timestamp | datetime | str,
    expiration: date | str,
    *,
    trading_days_per_year: float = TRADING_DAYS_PER_YEAR,
) -> float:
    """Convert remaining RTH trading days to annualized ``T`` using 252 trading days/year."""
    if not math.isfinite(trading_days_per_year) or trading_days_per_year <= 0.0:
        raise ValueError("trading_days_per_year must be positive")
    return trading_days_to_expiry(as_of_et, expiration) / float(trading_days_per_year)


def calendar_years_to_expiry(
    as_of_et: pd.Timestamp | datetime | str,
    expiration: date | str,
) -> float:
    """Convert remaining calendar time to ``expiration`` 16:00 ET close using 365 days/year."""
    ts = to_et_timestamp(as_of_et)
    exp_date = (
        expiration
        if isinstance(expiration, date) and not isinstance(expiration, datetime)
        else cast(pd.Timestamp, pd.Timestamp(expiration)).date()
    )
    exp_close = to_et_timestamp(datetime.combine(exp_date, time(16, 0, 0)))
    return max(0.0, (exp_close - ts).total_seconds() / (365.0 * 86400.0))


def compute_causal_daily_hv(
    bars_df: pd.DataFrame,
    *,
    window: int = 20,
    min_periods: int = 5,
    annualization_days: int = 252,
    min_vol: float = 0.05,
    max_vol: float = 3.00,
) -> pd.Series:
    """Compute strictly causal ``shift(1)`` Yang-Zhang annualized HV (C2C fallback).

    Session ``d`` receives volatility estimated exclusively from completed sessions
    strictly prior to ``d``, guaranteeing zero intra-session or future-session leakage.
    """
    if isinstance(window, bool) or window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if isinstance(min_periods, bool) or min_periods < 1:
        raise ValueError(f"min_periods must be >= 1, got {min_periods}")
    if isinstance(annualization_days, bool) or annualization_days <= 0:
        raise ValueError(f"annualization_days must be > 0, got {annualization_days}")
    if (
        isinstance(min_vol, bool)
        or isinstance(max_vol, bool)
        or not math.isfinite(min_vol)
        or not math.isfinite(max_vol)
        or min_vol > max_vol
    ):
        raise ValueError(
            f"min_vol/max_vol must be finite with min_vol <= max_vol, got ({min_vol}, {max_vol})"
        )

    if bars_df.empty:
        return pd.Series(dtype=float, name="causal_hv")

    core = get_rust_core()
    if core is not None and (
        isinstance(bars_df.index, pd.DatetimeIndex) or "timestamp" in bars_df.columns
    ):
        if isinstance(bars_df.index, pd.DatetimeIndex):
            idx = bars_df.index
            et_idx = idx.tz_localize(ET_TZ) if idx.tz is None else idx.tz_convert(ET_TZ)
        else:
            ts = pd.to_datetime(bars_df["timestamp"], utc=True, errors="coerce")
            et_idx = pd.DatetimeIndex(ts).tz_convert(ET_TZ)

        valid_ts = np.asarray(et_idx.notna(), dtype=bool)
        if not bool(np.any(valid_ts)):
            return pd.Series(dtype=float, name="causal_hv")
        if not bool(np.all(valid_ts)):
            et_idx = pd.DatetimeIndex(et_idx[valid_ts])
            opens = np.ascontiguousarray(bars_df["open"].to_numpy(dtype=np.float64)[valid_ts])
            highs = np.ascontiguousarray(bars_df["high"].to_numpy(dtype=np.float64)[valid_ts])
            lows = np.ascontiguousarray(bars_df["low"].to_numpy(dtype=np.float64)[valid_ts])
            closes = np.ascontiguousarray(bars_df["close"].to_numpy(dtype=np.float64)[valid_ts])
        else:
            opens = np.ascontiguousarray(bars_df["open"].to_numpy(dtype=np.float64))
            highs = np.ascontiguousarray(bars_df["high"].to_numpy(dtype=np.float64))
            lows = np.ascontiguousarray(bars_df["low"].to_numpy(dtype=np.float64))
            closes = np.ascontiguousarray(bars_df["close"].to_numpy(dtype=np.float64))

        ts_ns = np.ascontiguousarray(et_idx.tz_convert(UTC).as_unit("ns").asi8, dtype=np.int64)
        ords, vals = core.compute_causal_daily_hv_fast(
            ts_ns,
            opens,
            highs,
            lows,
            closes,
            int(window),
            int(min_periods),
            int(annualization_days),
            float(min_vol),
            float(max_vol),
        )
        if not ords:
            return pd.Series(dtype=float, name="causal_hv")
        return pd.Series(
            np.asarray(vals, dtype=float),
            index=pd.Index([date.fromordinal(d).isoformat() for d in ords], name="session_date"),
            name="causal_hv",
            dtype=float,
        )

    work = cast(pd.DataFrame, bars_df[["open", "high", "low", "close"]].copy())
    if isinstance(bars_df.index, pd.DatetimeIndex):
        idx = bars_df.index
        et_idx = (
            idx.tz_localize(ET_TZ)
            if idx.tz is None
            else idx.tz_convert(ET_TZ)
        )
        work["_ts"] = et_idx
        work = work.sort_values(by="_ts")
        work["session_date"] = pd.DatetimeIndex(work["_ts"]).strftime("%Y-%m-%d")
    elif "timestamp" in bars_df.columns:
        ts = pd.to_datetime(bars_df["timestamp"], utc=True, errors="coerce")
        et_idx = pd.DatetimeIndex(ts).tz_convert(ET_TZ)
        work["_ts"] = et_idx
        work = work.dropna(subset=["_ts"]).sort_values(by="_ts")
        work["session_date"] = pd.DatetimeIndex(work["_ts"]).strftime("%Y-%m-%d")
    elif "session_date" in bars_df.columns:
        work["session_date"] = bars_df["session_date"].astype(str)
    else:
        raise ValueError("bars_df must have a DatetimeIndex, 'timestamp', or 'session_date' column")

    daily = work.groupby("session_date", sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    valid_mask = (
        np.isfinite(daily["open"])
        & np.isfinite(daily["high"])
        & np.isfinite(daily["low"])
        & np.isfinite(daily["close"])
        & (daily["open"] > 0.0)
        & (daily["high"] > 0.0)
        & (daily["low"] > 0.0)
        & (daily["close"] > 0.0)
    )
    daily = daily.loc[valid_mask]
    if daily.empty:
        return pd.Series(dtype=float, name="causal_hv")

    eff_min = max(2, min(window, min_periods))
    prev_close = daily["close"].shift(1)
    log_o = pd.Series(np.log(daily["open"] / prev_close), index=daily.index, dtype=float)
    log_c = pd.Series(np.log(daily["close"] / daily["open"]), index=daily.index, dtype=float)
    rs_term = (
        np.log(daily["high"] / daily["close"]) * np.log(daily["high"] / daily["open"])
        + np.log(daily["low"] / daily["close"]) * np.log(daily["low"] / daily["open"])
    )
    rs = pd.Series(
        np.maximum(np.asarray(rs_term, dtype=float), 0.0),
        index=daily.index,
        dtype=float,
    )

    n_obs = log_o.rolling(window, min_periods=eff_min).count()
    var_o = log_o.rolling(window, min_periods=eff_min).var(ddof=1)
    var_c = log_c.rolling(window, min_periods=eff_min).var(ddof=1)
    mean_rs = rs.rolling(window, min_periods=eff_min).mean()

    k = pd.Series(
        np.where(n_obs >= 2.0, 0.34 / (1.34 + (n_obs + 1.0) / (n_obs - 1.0)), np.nan),
        index=daily.index,
        dtype=float,
    )
    yz_var_raw = np.asarray(var_o + k * var_c + (1.0 - k) * mean_rs, dtype=float)
    yz_var = pd.Series(np.maximum(yz_var_raw, 0.0), index=daily.index, dtype=float)
    yz_vol = pd.Series(np.sqrt(yz_var * float(annualization_days)), index=daily.index, dtype=float)

    cc_ret = pd.Series(np.log(daily["close"] / prev_close), index=daily.index, dtype=float)
    cc_vol = cc_ret.rolling(window, min_periods=eff_min).std(ddof=1) * math.sqrt(
        float(annualization_days)
    )

    combined = yz_vol.where(yz_vol.notna() & (yz_vol > 1e-12), cc_vol)
    causal_arr = np.clip(combined.shift(1).to_numpy(dtype=float), min_vol, max_vol)
    causal = pd.Series(
        causal_arr,
        index=pd.Index([str(d) for d in daily.index], name="session_date"),
        name="causal_hv",
        dtype=float,
    )
    return causal
