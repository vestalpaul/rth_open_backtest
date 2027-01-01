"""Layer 3 Volume Profile (AMT), Contract Selection, Time Gates, Risk & Runner Lock."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Literal, cast

import numpy as np
import pandas as pd

from rth_backtest._rust_bridge import (
    RustIncrementalVolumeProfileProtocol,
    VolumeProfileTuple,
    get_rust_core,
)
from rth_backtest.bar_store import ET_TZ
from rth_backtest.options.chain_store import (
    OptionChainSnapshot,
    OptionContract,
    OptionLeg,
    OptionPositionSpec,
)
from rth_backtest.options.pricing import OptionRight, to_et_timestamp, trading_session_dte
from rth_backtest.strategies.institutional_short_dte.config import (
    DailyTrendBias,
    DteTierName,
    ExecutionVehicle,
    InstitutionalOptionsConfig,
    Layer3Config,
    RiskLimitsConfig,
    SymbolAnchors,
)
from rth_backtest.strategies.institutional_short_dte.regime import (
    CalendarGateState,
    GexRegimeLabel,
    GexRegimeState,
    evaluate_target_reachability,
)
from rth_backtest.strategies.institutional_short_dte.signals import TradeDirection

DriverTag = Literal["AVWAP_LIQ_LVN", "AVWAP_LIQ_LVN_WALL_MAGNET", "FIB_ONLY", "INSIDE_HVN"]
TimeGateWindow = Literal[
    "OBSERVE_ONLY",
    "PRIME_WINDOW_1",
    "SELECTIVE_TREND",
    "MIDDAY_CHOP_BAN",
    "PRE_AFTERNOON_WAIT",
    "PRIME_WINDOW_2",
    "EXITS_ONLY",
    "HARD_0DTE_FLATTEN",
]


@dataclass(frozen=True)
class VolumeProfile:
    """Fixed-bucket Volume Profile with POC, 70% Value Area, HVNs, and LVNs."""

    buckets: tuple[float, ...]
    volumes: tuple[float, ...]
    poc: float
    vah: float
    val: float
    hvns: tuple[float, ...]
    lvns: tuple[float, ...]
    total_volume: float
    mean_volume: float
    std_volume: float


@dataclass(frozen=True)
class EightyPercentRuleSignal:
    """Auction Market Theory 30-minute two-bar 80% Value Area Rule output."""

    active: bool
    direction: TradeDirection | None
    target_boundary: float | None
    reason: str


@dataclass(frozen=True)
class TargetLadder:
    """Dynamic T1 / T2 / Runner target ladder vetted by Layer 1 EM reachability."""

    t1: float
    t2: float
    runner: float
    t1_z_score: float
    traverses_lvn: bool
    inside_hvn: bool
    driver_tag: DriverTag
    fib_confluence_flag: bool
    has_gex_wall_magnet: bool = False


@dataclass(frozen=True)
class SelectedOptionPlan:
    """Resolved contract or debit spread specification from Asymmetric Contract Selector."""

    execution_symbol: str
    position_spec: OptionPositionSpec
    dte_tier: DteTierName
    dte_calendar: int
    intended_max_hold_minutes: int
    entry_limit_price: float
    max_risk_per_contract_usd: float
    is_spread_substitution: bool
    selection_reason: str
    dte_trading_sessions: int = 1


@dataclass(frozen=True)
class TimeGateDecision:
    """Intraday ET clock gate state."""

    as_of_et: pd.Timestamp
    window: TimeGateWindow
    entries_allowed: bool
    selective_only: bool
    stops_active: bool
    force_flatten_0dte_etf: bool
    reason: str


@dataclass(frozen=True)
class SizingDecision:
    """Asymmetric position sizing output."""

    accepted: bool
    contracts: int
    alloc_pct: float
    max_debit_usd: float
    reason: str


@dataclass
class OpenOptionPosition:
    """Mutable live position state for stop, scale, and runner-lock evaluation."""

    trade_id: str
    symbol: str
    vehicle: str
    direction: TradeDirection
    entry_timestamp_et: pd.Timestamp
    dte_at_entry: int
    right: OptionRight
    long_strike: float
    expiration: date
    entry_fill_price: float
    initial_contracts: int
    remaining_contracts: int
    chart_invalidation_level: float
    t1_price: float
    t2_price: float
    short_strike: float | None = None
    t1_done: bool = False
    t2_done: bool = False
    breakeven_stop_active: bool = False
    runner_lock_active: bool = False
    locked_short_credit_per_share: float = 0.0
    mfe_pct: float = 0.0
    mae_pct: float = 0.0
    max_hold_minutes: int | None = None
    dte_trading_at_entry: int | None = None
    profit_ratchet_active: bool = False
    entry_structure: Literal["long_option", "debit_spread", "credit_spread"] | None = None


@dataclass(frozen=True)
class StopDecision:
    """First-trigger-wins stop verdict from the Three-Layer Stop Protocol."""

    triggered: bool
    layer: Literal[
        "NONE",
        "CHART_STOP",
        "DAILY_TREND_STOP",
        "HARD_PREMIUM_STOP",
        "TIME_STOP",
        "MAX_HOLD_FLATTEN",
        "PROFIT_RATCHET_STOP",
        "BREAKEVEN_STOP",
        "VPA_CLIMAX_PROFIT_LOCK",
        "VPA_ANOMALY_SCRATCH",
        "EOD_0DTE_FLATTEN",
        "EOD_UNLOCKED_FLATTEN",
        "PRE_CATALYST_FLATTEN",
    ]
    exit_limit_price: float
    is_full_stop: bool
    reason: str


@dataclass(frozen=True)
class ScaleAction:
    """Tranche 1 or Tranche 2 profit scale-out action."""

    tranche: Literal["T1", "T2"]
    contracts_to_close: int
    move_stop_to_breakeven: bool
    reason: str


@dataclass(frozen=True)
class RunnerLockOrder:
    """Zero-risk Free-Spread Runner Lock STO specification."""

    action: Literal["SELL_TO_OPEN"]
    underlying: str
    expiration: date
    right: OptionRight
    long_strike: float
    short_strike: float
    contracts: int
    short_leg_bid: float
    original_entry_fill_price: float
    net_locked_cost_basis: float


def _to_et_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    if isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
    elif "timestamp" in df.columns:
        idx = pd.DatetimeIndex(pd.to_datetime(df["timestamp"], utc=True, errors="coerce"))
    else:
        raise ValueError("bars_df must have a DatetimeIndex or 'timestamp' column")
    if idx.tz is None:
        return idx.tz_localize(ET_TZ)
    return idx.tz_convert(ET_TZ)


MAX_VP_BUCKETS = 10_000_000
_Q_LO_LIM = -(2**63) // 4
_Q_HI_LIM = (2**63 - 1) // 4


def _validate_vp_params(
    bucket_size: float,
    value_area_pct: float,
    hvn_std_mult: float,
    lvn_std_mult: float,
    lvn_percentile: float,
) -> None:
    """Validate volume profile configuration parameters consistently with Rust."""
    if not (math.isfinite(bucket_size) and bucket_size > 0.0):
        raise ValueError(f"bucket_size must be positive and finite, got {bucket_size}")
    if not (math.isfinite(value_area_pct) and 0.0 < value_area_pct <= 1.0):
        raise ValueError(f"value_area_pct must be finite and in (0, 1], got {value_area_pct}")
    if not math.isfinite(hvn_std_mult):
        raise ValueError(f"hvn_std_mult must be finite, got {hvn_std_mult}")
    if not math.isfinite(lvn_std_mult):
        raise ValueError(f"lvn_std_mult must be finite, got {lvn_std_mult}")
    if not (math.isfinite(lvn_percentile) and 0.0 <= lvn_percentile <= 100.0):
        raise ValueError(f"lvn_percentile must be finite and in [0, 100], got {lvn_percentile}")


def _validate_vp_arrays(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    vols: np.ndarray,
) -> int:
    """Validate 1-D native-endian float64 OHLCV arrays with matching lengths."""
    expected_dtype = np.dtype(np.float64)
    for name, arr in (("highs", highs), ("lows", lows), ("closes", closes), ("vols", vols)):
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"{name} must be a numpy.ndarray, got {type(arr).__name__}")
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got ndim={arr.ndim}")
        if arr.dtype != expected_dtype or arr.dtype.byteorder == ">":
            raise ValueError(f"{name} must have native float64 dtype, got {arr.dtype}")
    n = int(highs.shape[0])
    if int(lows.shape[0]) != n or int(closes.shape[0]) != n or int(vols.shape[0]) != n:
        raise ValueError(
            f"Buffer length mismatch: highs={n}, lows={lows.shape[0]}, "
            f"closes={closes.shape[0]}, vols={vols.shape[0]}"
        )
    return n


def _validate_vp_bar_ohlc(hi: float, lo: float, cl: float) -> None:
    """Validate finite OHLC values, high >= low, and finite typical price."""
    if not (math.isfinite(hi) and math.isfinite(lo) and math.isfinite(cl)) or hi < lo:
        raise ValueError(f"Invalid bar OHLC: high={hi}, low={lo}, close={cl}")
    if not math.isfinite((hi + lo + cl) / 3.0):
        raise ValueError(f"Bar typical price overflow: high={hi}, low={lo}, close={cl}")


def _checked_vp_bucket_grid(
    min_price: float,
    max_price: float,
    bucket_size: float,
) -> tuple[float, float, int]:
    """Compute checked ``(start_bucket, end_bucket, n_buckets)`` matching Rust."""
    if not (math.isfinite(min_price) and math.isfinite(max_price)) or max_price < min_price:
        raise ValueError(
            f"Invalid volume profile price range: min_price={min_price}, max_price={max_price}"
        )
    div_min = min_price / bucket_size
    div_max = max_price / bucket_size
    if not (math.isfinite(div_min) and math.isfinite(div_max)):
        raise ValueError(
            f"Volume profile bucket division overflow for "
            f"[{min_price}, {max_price}] / {bucket_size}"
        )
    q_min = math.floor(div_min)
    q_max = math.ceil(div_max)
    if not (_Q_LO_LIM <= q_min <= _Q_HI_LIM and _Q_LO_LIM <= q_max <= _Q_HI_LIM):
        raise ValueError(
            f"Volume profile bucket index out of range for "
            f"[{min_price}, {max_price}] / {bucket_size}"
        )
    start_bucket = q_min * bucket_size
    end_bucket = q_max * bucket_size
    if not (math.isfinite(start_bucket) and math.isfinite(end_bucket)):
        raise ValueError(
            f"Volume profile bucket bounds overflow for [{min_price}, {max_price}] / {bucket_size}"
        )
    raw_steps_f = (end_bucket - start_bucket) / bucket_size
    if not math.isfinite(raw_steps_f):
        raise ValueError(
            f"Volume profile bucket count overflow for [{min_price}, {max_price}] / {bucket_size}"
        )
    raw_steps = round(raw_steps_f)
    if raw_steps < 0 or raw_steps >= MAX_VP_BUCKETS:
        raise ValueError(
            f"Volume profile bucket count exceeds MAX_VP_BUCKETS ({MAX_VP_BUCKETS}) "
            f"for [{min_price}, {max_price}] / {bucket_size}"
        )
    return (start_bucket, end_bucket, int(raw_steps) + 1)


def _volume_profile_from_tuple(snap: VolumeProfileTuple) -> VolumeProfile:
    """Convert a Rust ``VolumeProfileTuple`` into a ``VolumeProfile`` dataclass."""
    return VolumeProfile(
        buckets=tuple(snap[0]),
        volumes=tuple(snap[1]),
        poc=snap[2],
        vah=snap[3],
        val=snap[4],
        hvns=tuple(snap[5]),
        lvns=tuple(snap[6]),
        total_volume=snap[7],
        mean_volume=snap[8],
        std_volume=snap[9],
    )


def compute_volume_profile_from_arrays(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    vols: np.ndarray,
    *,
    bucket_size: float = 0.25,
    value_area_pct: float = 0.70,
    hvn_std_mult: float = 1.0,
    lvn_std_mult: float = 0.5,
    lvn_percentile: float = 25.0,
    proportional: bool = True,
) -> VolumeProfile:
    """Compute fixed-bucket ``VolumeProfile`` directly from OHLCV NumPy arrays."""
    _validate_vp_params(bucket_size, value_area_pct, hvn_std_mult, lvn_std_mult, lvn_percentile)
    n = _validate_vp_arrays(highs, lows, closes, vols)
    if n == 0:
        return VolumeProfile(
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

    h_arr = np.ascontiguousarray(highs, dtype=np.float64)
    l_arr = np.ascontiguousarray(lows, dtype=np.float64)
    c_arr = np.ascontiguousarray(closes, dtype=np.float64)
    v_arr = np.ascontiguousarray(vols, dtype=np.float64)

    core = get_rust_core()
    if core is not None:
        return _volume_profile_from_tuple(
            core.compute_volume_profile_arrays(
                h_arr,
                l_arr,
                c_arr,
                v_arr,
                bucket_size,
                value_area_pct,
                hvn_std_mult,
                lvn_std_mult,
                lvn_percentile,
                proportional,
            )
        )

    min_price = math.inf
    max_price = -math.inf
    for i in range(n):
        hi = float(h_arr[i])
        lo = float(l_arr[i])
        cl = float(c_arr[i])
        _validate_vp_bar_ohlc(hi, lo, cl)
        if lo < min_price:
            min_price = lo
        if hi > max_price:
            max_price = hi
    start_bucket, _end_bucket, n_buckets = _checked_vp_bucket_grid(
        min_price, max_price, bucket_size
    )
    bucket_prices = np.array(
        [round(start_bucket + i * bucket_size, 6) for i in range(n_buckets)],
        dtype=float,
    )
    bucket_vols = np.zeros(n_buckets, dtype=float)
    _fill_volume_buckets(
        bucket_vols,
        h_arr,
        l_arr,
        c_arr,
        v_arr,
        start_bucket=start_bucket,
        bucket_size=bucket_size,
        n_buckets=n_buckets,
        proportional=proportional,
    )
    return _build_volume_profile_from_buckets(
        bucket_prices,
        bucket_vols,
        value_area_pct=value_area_pct,
        hvn_std_mult=hvn_std_mult,
        lvn_std_mult=lvn_std_mult,
        lvn_percentile=lvn_percentile,
    )


def compute_volume_profile(
    bars_df: pd.DataFrame,
    *,
    bucket_size: float = 0.25,
    value_area_pct: float = 0.70,
    hvn_std_mult: float = 1.0,
    lvn_std_mult: float = 0.5,
    lvn_percentile: float = 25.0,
    proportional: bool = True,
    as_of_et: pd.Timestamp | datetime | str | None = None,
    start_date: date | str | None = None,
    bar_minutes: int = 5,
) -> VolumeProfile:
    """Compute strictly causal fixed-bucket Volume Profile (POC, 70% VAH/VAL, HVNs, LVNs)."""
    _validate_vp_params(bucket_size, value_area_pct, hvn_std_mult, lvn_std_mult, lvn_percentile)
    if bars_df.empty:
        return VolumeProfile(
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

    et_idx = _to_et_index(bars_df)
    core = get_rust_core()
    if core is not None:
        ts_ns = np.ascontiguousarray(et_idx.as_unit("ns").asi8, dtype=np.int64)
        date_ords_l, _sec_l, is_rth_buf = core.extract_et_bar_fields(ts_ns)
        mask_arr = np.frombuffer(is_rth_buf, dtype=np.bool_).copy()
        if start_date is not None:
            sd = (
                start_date
                if isinstance(start_date, date) and not isinstance(start_date, datetime)
                else date.fromisoformat(str(start_date)[:10])
            )
            sd_ord = sd.toordinal()
            mask_arr &= np.asarray(date_ords_l, dtype=np.int32) >= sd_ord
        if as_of_et is not None:
            cutoff_ns = int(to_et_timestamp(as_of_et).as_unit("ns").value)
            bar_end_ns = ts_ns + int(bar_minutes) * 60_000_000_000
            mask_arr &= bar_end_ns <= cutoff_ns
        if not bool(mask_arr.any()):
            return VolumeProfile(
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
        sub = cast(pd.DataFrame, bars_df.loc[mask_arr])
    else:
        mask = pd.Series(True, index=bars_df.index)
        et_times = et_idx.time
        mask &= (et_times >= time(9, 30, 0)) & (et_times < time(16, 0, 0))

        if start_date is not None:
            sd = (
                start_date
                if isinstance(start_date, date) and not isinstance(start_date, datetime)
                else date.fromisoformat(str(start_date)[:10])
            )
            mask &= et_idx.date >= sd

        if as_of_et is not None:
            cutoff_et = to_et_timestamp(as_of_et)
            bar_ends = et_idx + pd.Timedelta(minutes=bar_minutes)
            mask &= bar_ends <= cutoff_et

        sub = cast(pd.DataFrame, bars_df.loc[mask])
        if sub.empty:
            return VolumeProfile(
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

    highs = sub["high"].to_numpy(dtype=np.float64)
    lows = sub["low"].to_numpy(dtype=np.float64)
    closes = sub["close"].to_numpy(dtype=np.float64)
    vols = sub["volume"].to_numpy(dtype=np.float64)
    return compute_volume_profile_from_arrays(
        highs,
        lows,
        closes,
        vols,
        bucket_size=bucket_size,
        value_area_pct=value_area_pct,
        hvn_std_mult=hvn_std_mult,
        lvn_std_mult=lvn_std_mult,
        lvn_percentile=lvn_percentile,
        proportional=proportional,
    )


def _fill_volume_buckets(
    bucket_vols: np.ndarray,
    highs: Iterable[float],
    lows: Iterable[float],
    closes: Iterable[float],
    vols: Iterable[float],
    *,
    start_bucket: float,
    bucket_size: float,
    n_buckets: int,
    proportional: bool,
) -> None:
    """Distribute bar volumes across fixed price buckets."""
    for hi, lo, cl, v in zip(highs, lows, closes, vols, strict=True):
        hi_f = float(hi)
        lo_f = float(lo)
        cl_f = float(cl)
        v_f = float(v)
        _validate_vp_bar_ohlc(hi_f, lo_f, cl_f)
        if not math.isfinite(v_f) or v_f <= 0.0:
            continue
        if proportional and hi_f > lo_f:
            raw_lo = math.floor((lo_f - start_bucket) / bucket_size)
            raw_hi = math.floor((hi_f - start_bucket) / bucket_size)
            if not (math.isfinite(raw_lo) and math.isfinite(raw_hi)):
                raise ValueError(
                    f"Volume profile proportional bucket index overflow for [{lo_f}, {hi_f}]"
                )
            idx_lo = max(0, int(raw_lo))
            idx_hi = min(n_buckets - 1, int(raw_hi))
            span = idx_hi - idx_lo + 1
            share = v_f / float(span)
            bucket_vols[idx_lo : idx_hi + 1] += share
        else:
            tp = (hi_f + lo_f + cl_f) / 3.0
            raw_idx_f = (tp - start_bucket) / bucket_size
            if not math.isfinite(raw_idx_f):
                raise ValueError(f"Volume profile bucket index overflow for typical price {tp}")
            idx = min(n_buckets - 1, max(0, int(round(raw_idx_f))))
            bucket_vols[idx] += v_f


def _build_volume_profile_from_buckets(
    bucket_prices: np.ndarray,
    bucket_vols: np.ndarray,
    *,
    value_area_pct: float,
    hvn_std_mult: float,
    lvn_std_mult: float,
    lvn_percentile: float,
) -> VolumeProfile:
    """Compute POC, 70% Value Area, HVNs, and LVNs from populated bucket arrays."""
    n_buckets = len(bucket_prices)
    total_vol = float(np.sum(bucket_vols))
    if total_vol <= 0.0:
        mid_b = float(bucket_prices[len(bucket_prices) // 2])
        return VolumeProfile(
            buckets=tuple(float(b) for b in bucket_prices),
            volumes=tuple(float(x) for x in bucket_vols),
            poc=mid_b,
            vah=mid_b,
            val=mid_b,
            hvns=(),
            lvns=(),
            total_volume=0.0,
            mean_volume=0.0,
            std_volume=0.0,
        )

    poc_idx = int(np.argmax(bucket_vols))
    poc_price = float(bucket_prices[poc_idx])

    # 70% Value Area expansion comparing 2-bucket sums above vs below.
    va_lo = poc_idx
    va_hi = poc_idx
    va_vol = float(bucket_vols[poc_idx])
    target_vol = value_area_pct * total_vol

    while va_vol < target_vol and (va_lo > 0 or va_hi < n_buckets - 1):
        up_sum = 0.0
        up_step = 0
        if va_hi < n_buckets - 1:
            up_end = min(n_buckets, va_hi + 3)
            up_sum = float(np.sum(bucket_vols[va_hi + 1 : up_end]))
            up_step = up_end - 1 - va_hi

        dn_sum = 0.0
        dn_step = 0
        if va_lo > 0:
            dn_start = max(0, va_lo - 2)
            dn_sum = float(np.sum(bucket_vols[dn_start:va_lo]))
            dn_step = va_lo - dn_start

        if up_step == 0 and dn_step == 0:
            break
        if up_sum >= dn_sum and up_step > 0:
            va_hi += up_step
            va_vol += up_sum
        elif dn_step > 0:
            va_lo -= dn_step
            va_vol += dn_sum
        else:
            va_hi += up_step
            va_vol += up_sum

    vah_price = float(bucket_prices[va_hi])
    val_price = float(bucket_prices[va_lo])

    mean_vol = float(np.mean(bucket_vols))
    std_vol = float(np.std(bucket_vols, ddof=0))
    hvn_thresh = mean_vol + hvn_std_mult * std_vol
    lvn_thresh = mean_vol - lvn_std_mult * std_vol
    p25 = float(np.percentile(bucket_vols, lvn_percentile))
    lvn_cutoff = max(lvn_thresh, p25) if lvn_thresh > 0.0 else p25

    hvns: list[float] = []
    for i in range(n_buckets):
        if bucket_vols[i] >= hvn_thresh and bucket_vols[i] > 0.0:
            left_ok = i == 0 or bucket_vols[i] >= bucket_vols[i - 1]
            right_ok = i == n_buckets - 1 or bucket_vols[i] >= bucket_vols[i + 1]
            if left_ok and right_ok:
                hvns.append(float(bucket_prices[i]))
    if not hvns:
        hvns = [poc_price]

    lvns = [
        float(bucket_prices[i])
        for i in range(1, n_buckets - 1)
        if bucket_vols[i] <= lvn_cutoff
    ]

    return VolumeProfile(
        buckets=tuple(float(b) for b in bucket_prices),
        volumes=tuple(float(x) for x in bucket_vols),
        poc=poc_price,
        vah=vah_price,
        val=val_price,
        hvns=tuple(hvns),
        lvns=tuple(lvns),
        total_volume=total_vol,
        mean_volume=mean_vol,
        std_volume=std_vol,
    )


class IncrementalVolumeProfile:
    """Causal incremental Volume Profile tracker matching ``compute_volume_profile``."""

    def __init__(
        self,
        *,
        bucket_size: float = 0.25,
        value_area_pct: float = 0.70,
        hvn_std_mult: float = 1.0,
        lvn_std_mult: float = 0.5,
        lvn_percentile: float = 25.0,
        proportional: bool = True,
    ) -> None:
        _validate_vp_params(
            bucket_size, value_area_pct, hvn_std_mult, lvn_std_mult, lvn_percentile
        )
        self.bucket_size = float(bucket_size)
        self.value_area_pct = float(value_area_pct)
        self.hvn_std_mult = float(hvn_std_mult)
        self.lvn_std_mult = float(lvn_std_mult)
        self.lvn_percentile = float(lvn_percentile)
        self.proportional = bool(proportional)
        # Power-of-2 bucket sizes give exact integer-shift invariance for floor(p / bucket_size).
        self._fast_pow2 = self.proportional and (math.frexp(self.bucket_size)[0] == 0.5)
        self._has_bars = False
        self._min_price = math.inf
        self._max_price = -math.inf
        self._bucket_vols: dict[int, float] = {}
        self._doji_bars: list[tuple[float, float]] = []
        self._raw_highs: list[float] = []
        self._raw_lows: list[float] = []
        self._raw_closes: list[float] = []
        self._raw_vols: list[float] = []
        core = get_rust_core()
        self._rust_vp: RustIncrementalVolumeProfileProtocol | None = (
            core.RustIncrementalVolumeProfile(
                self.bucket_size,
                self.value_area_pct,
                self.hvn_std_mult,
                self.lvn_std_mult,
                self.lvn_percentile,
                self.proportional,
            )
            if core is not None
            else None
        )

    def _push_validated_bar(self, hi: float, lo: float, cl: float, vol: float) -> None:
        if not self._fast_pow2:
            self._raw_highs.append(hi)
            self._raw_lows.append(lo)
            self._raw_closes.append(cl)
            self._raw_vols.append(vol)
            return

        if not math.isfinite(vol) or vol <= 0.0:
            return

        bs = self.bucket_size
        bvols = self._bucket_vols
        if hi > lo:
            k_lo = int(math.floor(lo / bs))
            k_hi = int(math.floor(hi / bs))
            span = k_hi - k_lo + 1
            share = vol / float(span)
            for k in range(k_lo, k_hi + 1):
                bvols[k] = bvols.get(k, 0.0) + share
        else:
            tp = (hi + lo + cl) / 3.0
            self._doji_bars.append((tp, vol))

    def add_bar(self, high: float, low: float, close: float, volume: float) -> None:
        """Accumulate one closed RTH bar in chronological order."""
        if self._rust_vp is not None:
            self._rust_vp.add_bar(float(high), float(low), float(close), float(volume))
            return
        hi = float(high)
        lo = float(low)
        cl = float(close)
        vol = float(volume)
        _validate_vp_bar_ohlc(hi, lo, cl)
        if not self._has_bars:
            cand_min = lo
            cand_max = hi
        else:
            cand_min = lo if lo < self._min_price else self._min_price
            cand_max = hi if hi > self._max_price else self._max_price
        _checked_vp_bucket_grid(cand_min, cand_max, self.bucket_size)

        self._has_bars = True
        self._min_price = cand_min
        self._max_price = cand_max
        self._push_validated_bar(hi, lo, cl, vol)

    def add_bars_slice(
        self,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        volumes: np.ndarray,
    ) -> None:
        """Accumulate a batch of closed RTH bars from OHLCV arrays atomically."""
        n = _validate_vp_arrays(highs, lows, closes, volumes)
        if n == 0:
            return
        h_arr = np.ascontiguousarray(highs, dtype=np.float64)
        l_arr = np.ascontiguousarray(lows, dtype=np.float64)
        c_arr = np.ascontiguousarray(closes, dtype=np.float64)
        v_arr = np.ascontiguousarray(volumes, dtype=np.float64)
        if self._rust_vp is not None:
            self._rust_vp.add_bars_slice(h_arr, l_arr, c_arr, v_arr)
            return
        cand_min = self._min_price if self._has_bars else math.inf
        cand_max = self._max_price if self._has_bars else -math.inf
        for i in range(n):
            hi = float(h_arr[i])
            lo = float(l_arr[i])
            cl = float(c_arr[i])
            _validate_vp_bar_ohlc(hi, lo, cl)
            if lo < cand_min:
                cand_min = lo
            if hi > cand_max:
                cand_max = hi
        _checked_vp_bucket_grid(cand_min, cand_max, self.bucket_size)

        self._has_bars = True
        self._min_price = cand_min
        self._max_price = cand_max
        for i in range(n):
            self._push_validated_bar(
                float(h_arr[i]), float(l_arr[i]), float(c_arr[i]), float(v_arr[i])
            )

    def snapshot(self) -> VolumeProfile:
        """Return the ``VolumeProfile`` for all bars accumulated so far."""
        if self._rust_vp is not None:
            return _volume_profile_from_tuple(self._rust_vp.snapshot())
        if not self._has_bars:
            return VolumeProfile(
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

        bs = self.bucket_size
        start_bucket, _end_bucket, n_buckets = _checked_vp_bucket_grid(
            self._min_price, self._max_price, bs
        )
        bucket_prices = np.array(
            [round(start_bucket + i * bs, 6) for i in range(n_buckets)],
            dtype=float,
        )
        if self._fast_pow2:
            k_min = int(math.floor(self._min_price / bs))
            bvols = self._bucket_vols
            bucket_vols = np.array(
                [bvols.get(k_min + i, 0.0) for i in range(n_buckets)],
                dtype=float,
            )
            for tp, vol in self._doji_bars:
                if not math.isfinite(tp):
                    raise ValueError(f"Doji typical price is not finite: {tp}")
                raw_idx_f = (tp - start_bucket) / bs
                if not math.isfinite(raw_idx_f):
                    raise ValueError(f"Doji bucket index overflow for typical price {tp}")
                idx = min(n_buckets - 1, max(0, int(round(raw_idx_f))))
                bucket_vols[idx] += vol
        else:
            bucket_vols = np.zeros(n_buckets, dtype=float)
            _fill_volume_buckets(
                bucket_vols,
                self._raw_highs,
                self._raw_lows,
                self._raw_closes,
                self._raw_vols,
                start_bucket=start_bucket,
                bucket_size=bs,
                n_buckets=n_buckets,
                proportional=self.proportional,
            )

        return _build_volume_profile_from_buckets(
            bucket_prices,
            bucket_vols,
            value_area_pct=self.value_area_pct,
            hvn_std_mult=self.hvn_std_mult,
            lvn_std_mult=self.lvn_std_mult,
            lvn_percentile=self.lvn_percentile,
        )

    def merge_from(self, other: IncrementalVolumeProfile) -> None:
        """Merge accumulated bars/buckets from ``other`` into ``self``."""
        if self._rust_vp is not None and other._rust_vp is not None:
            self._rust_vp.merge_from(other._rust_vp)
            return
        if self._rust_vp is not None or other._rust_vp is not None:
            raise RuntimeError(
                "Cannot merge Rust-backed and Python-backed IncrementalVolumeProfile instances"
            )
        if not other._has_bars:
            return
        if not self._has_bars:
            cand_min = other._min_price
            cand_max = other._max_price
        else:
            cand_min = other._min_price if other._min_price < self._min_price else self._min_price
            cand_max = other._max_price if other._max_price > self._max_price else self._max_price
        _checked_vp_bucket_grid(cand_min, cand_max, self.bucket_size)

        self._has_bars = True
        self._min_price = cand_min
        self._max_price = cand_max
        if self._fast_pow2 and other._fast_pow2 and self.bucket_size == other.bucket_size:
            dst = self._bucket_vols
            for k, v in other._bucket_vols.items():
                dst[k] = dst.get(k, 0.0) + v
            self._doji_bars.extend(other._doji_bars)
        else:
            self._raw_highs.extend(other._raw_highs)
            self._raw_lows.extend(other._raw_lows)
            self._raw_closes.extend(other._raw_closes)
            self._raw_vols.extend(other._raw_vols)


def merge_incremental_volume_profiles(
    profiles: Sequence[IncrementalVolumeProfile],
    *,
    bucket_size: float = 0.25,
    value_area_pct: float = 0.70,
    hvn_std_mult: float = 1.0,
    lvn_std_mult: float = 0.5,
    lvn_percentile: float = 25.0,
    proportional: bool = True,
) -> VolumeProfile:
    """Combine multiple ``IncrementalVolumeProfile`` instances into one ``VolumeProfile``."""
    _validate_vp_params(bucket_size, value_area_pct, hvn_std_mult, lvn_std_mult, lvn_percentile)
    merged = IncrementalVolumeProfile(
        bucket_size=bucket_size,
        value_area_pct=value_area_pct,
        hvn_std_mult=hvn_std_mult,
        lvn_std_mult=lvn_std_mult,
        lvn_percentile=lvn_percentile,
        proportional=proportional,
    )
    for prof in profiles:
        merged.merge_from(prof)
    return merged.snapshot()


def check_inside_hvn(
    spot: float,
    hvns: tuple[float, ...],
    *,
    tolerance_pct: float = 0.0015,
) -> tuple[bool, float | None]:
    """Return ``(True, hvn_center)`` if ``spot`` sits directly inside a major HVN."""
    for h in hvns:
        if h > 0.0 and abs(spot - h) / h <= tolerance_pct:
            return True, h
    return False, None


def evaluate_80_percent_rule(
    prior_val: float,
    prior_vah: float,
    today_rth_open: float,
    closed_30m_closes: tuple[float, ...] | list[float],
) -> EightyPercentRuleSignal:
    """Evaluate AMT 30-minute two-bar 80% Value Area Rule."""
    if prior_vah <= prior_val or len(closed_30m_closes) < 2:
        return EightyPercentRuleSignal(
            active=False,
            direction=None,
            target_boundary=None,
            reason="Insufficient 30m bars or invalid VA bounds",
        )

    last_two = closed_30m_closes[-2:]
    both_inside = all(prior_val <= c <= prior_vah for c in last_two)
    if not both_inside:
        return EightyPercentRuleSignal(
            active=False,
            direction=None,
            target_boundary=None,
            reason="Last two closed 30m bars not both inside prior VA",
        )

    if today_rth_open > prior_vah:
        return EightyPercentRuleSignal(
            active=True,
            direction="PUT",
            target_boundary=prior_val,
            reason=(
                f"80% Rule bearish re-entry: open {today_rth_open:.2f} > "
                f"VAH {prior_vah:.2f} -> VAL {prior_val:.2f}"
            ),
        )
    if today_rth_open < prior_val:
        return EightyPercentRuleSignal(
            active=True,
            direction="CALL",
            target_boundary=prior_vah,
            reason=(
                f"80% Rule bullish re-entry: open {today_rth_open:.2f} < "
                f"VAL {prior_val:.2f} -> VAH {prior_vah:.2f}"
            ),
        )
    return EightyPercentRuleSignal(
        active=False,
        direction=None,
        target_boundary=None,
        reason="RTH open already inside prior Value Area",
    )


def compute_fib_confluence(
    candidate_levels: tuple[float, ...],
    anchors: SymbolAnchors,
    active_structural_levels: tuple[float, ...],
    *,
    enabled: bool = False,
    ratios: tuple[float, ...] = (0.382, 0.50, 0.618, 0.786, 1.00),
    tolerance_pct: float = 0.0015,
) -> bool:
    """Compute optional dimmed Fib confluence flag; NEVER emits standalone entries."""
    if not enabled:
        return False
    a = anchors.macro_high_A.price
    b = anchors.climax_low_B.price
    c = anchors.lower_high_C.price
    swing = a - b
    if swing <= 0.0:
        return False

    fib_levels = [c - r * swing for r in ratios]
    for fib in fib_levels:
        if fib <= 0.0:
            continue
        near_structure = any(
            lvl > 0.0 and abs(fib - lvl) / lvl <= tolerance_pct
            for lvl in active_structural_levels
        )
        near_candidate = any(
            lvl > 0.0 and abs(fib - lvl) / lvl <= tolerance_pct
            for lvl in candidate_levels
        )
        if near_structure and (not candidate_levels or near_candidate):
            return True
    return False


def build_target_ladder(
    direction: TradeDirection,
    spot: float,
    em_1sigma: float,
    prior_profile: VolumeProfile,
    composite_profile: VolumeProfile,
    gex_state: GexRegimeState | None,
    eighty_pct_signal: EightyPercentRuleSignal | None,
    macro_levels: tuple[float, ...] = (),
    *,
    fib_confluence_flag: bool = False,
    config: Layer3Config | None = None,
) -> TargetLadder | None:
    """Map dynamic T1 / T2 / Runner ladder and reject if T1 fails EM z_score <= 1.0."""
    cfg = config or Layer3Config()
    front_run = cfg.vp_front_run_dollars
    min_wall_room = cfg.min_wall_t1_room_em_mult * em_1sigma

    combined_hvns = tuple(sorted(set(prior_profile.hvns + composite_profile.hvns)))
    inside_hvn, _ = check_inside_hvn(
        spot,
        combined_hvns,
        tolerance_pct=cfg.vp_inside_hvn_tolerance_pct,
    )

    if direction == "PUT":
        t1_cands: list[float] = [spot - 0.5 * em_1sigma]
        if 0.0 < prior_profile.poc < spot - front_run:
            cand = prior_profile.poc + front_run
            if not cfg.enforce_min_t1_room_on_profile_nodes or (spot - cand) >= min_wall_room:
                t1_cands.append(cand)
        for h in combined_hvns:
            if 0.0 < h < spot - front_run:
                cand = h + front_run
                if not cfg.enforce_min_t1_room_on_profile_nodes or (spot - cand) >= min_wall_room:
                    t1_cands.append(cand)
        if (
            cfg.front_run_intraday_walls_t1
            and gex_state is not None
            and gex_state.regime in ("POSITIVE_GEX", "POSITIVE_GEX_PROXY")
            and gex_state.intraday_put_wall is not None
        ):
            wall_t1 = gex_state.intraday_put_wall + front_run
            if (spot - wall_t1) <= 0.0 or (spot - wall_t1) < min_wall_room:
                return None
            t1_cands.append(wall_t1)
        valid_t1 = [c for c in t1_cands if c < spot]
        t1 = max(valid_t1) if valid_t1 else (spot - 0.5 * em_1sigma)

        t2_cands: list[float] = [spot - em_1sigma]
        if gex_state is not None and gex_state.put_wall is not None and gex_state.put_wall < t1:
            t2_cands.append(gex_state.put_wall)
        if (
            eighty_pct_signal is not None
            and eighty_pct_signal.active
            and eighty_pct_signal.direction == "PUT"
            and eighty_pct_signal.target_boundary is not None
            and eighty_pct_signal.target_boundary < t1
        ):
            t2_cands.append(eighty_pct_signal.target_boundary)
        for m in macro_levels:
            if 0.0 < m < t1:
                t2_cands.append(m)
        t2_below = [c for c in t2_cands if c < t1]
        t2 = max(t2_below) if t2_below else (spot - em_1sigma)
        runner = min(t2 - 0.25 * em_1sigma, spot - 1.5 * em_1sigma)

        all_lvns = prior_profile.lvns + composite_profile.lvns
        traverses_lvn = any(t1 <= lvn <= spot for lvn in all_lvns)
    else:
        t1_cands = [spot + 0.5 * em_1sigma]
        if prior_profile.poc > spot + front_run:
            cand = prior_profile.poc - front_run
            if not cfg.enforce_min_t1_room_on_profile_nodes or (cand - spot) >= min_wall_room:
                t1_cands.append(cand)
        for h in combined_hvns:
            if h > spot + front_run:
                cand = h - front_run
                if not cfg.enforce_min_t1_room_on_profile_nodes or (cand - spot) >= min_wall_room:
                    t1_cands.append(cand)
        if (
            cfg.front_run_intraday_walls_t1
            and gex_state is not None
            and gex_state.intraday_call_wall is not None
        ):
            if cfg.call_wall_front_run_positive_gex_only:
                if (
                    gex_state.regime in ("POSITIVE_GEX", "POSITIVE_GEX_PROXY")
                    and gex_state.intraday_call_wall > spot
                ):
                    wall_t1 = gex_state.intraday_call_wall - front_run
                    if (wall_t1 - spot) <= 0.0 or (wall_t1 - spot) < min_wall_room:
                        return None
                    t1_cands.append(wall_t1)
            else:
                wall_t1 = gex_state.intraday_call_wall - front_run
                if (wall_t1 - spot) <= 0.0 or (wall_t1 - spot) < min_wall_room:
                    return None
                t1_cands.append(wall_t1)
        valid_t1 = [c for c in t1_cands if c > spot]
        t1 = min(valid_t1) if valid_t1 else (spot + 0.5 * em_1sigma)

        t2_cands = [spot + em_1sigma]
        if gex_state is not None and gex_state.call_wall is not None and gex_state.call_wall > t1:
            t2_cands.append(gex_state.call_wall)
        if (
            eighty_pct_signal is not None
            and eighty_pct_signal.active
            and eighty_pct_signal.direction == "CALL"
            and eighty_pct_signal.target_boundary is not None
            and eighty_pct_signal.target_boundary > t1
        ):
            t2_cands.append(eighty_pct_signal.target_boundary)
        for m in macro_levels:
            if m > t1:
                t2_cands.append(m)
        t2_above = [c for c in t2_cands if c > t1]
        t2 = min(t2_above) if t2_above else (spot + em_1sigma)
        runner = max(t2 + 0.25 * em_1sigma, spot + 1.5 * em_1sigma)

        all_lvns = prior_profile.lvns + composite_profile.lvns
        traverses_lvn = any(spot <= lvn <= t1 for lvn in all_lvns)

    verdict = evaluate_target_reachability(spot, t1, em_1sigma, is_t1=True)
    if not verdict.passed:
        return None

    magnet_wall: float | None = None
    if gex_state is not None and gex_state.regime in ("NEGATIVE_GEX", "NEGATIVE_GEX_PROXY"):
        if direction == "PUT":
            magnet_wall = (
                gex_state.intraday_put_wall
                if gex_state.intraday_put_wall is not None
                else gex_state.put_wall
            )
        else:
            magnet_wall = (
                gex_state.intraday_call_wall
                if gex_state.intraday_call_wall is not None
                else gex_state.call_wall
            )
    has_gex_wall_magnet = magnet_wall is not None and (
        abs(spot - magnet_wall) <= cfg.wall_break_proximity_dollars
        or abs(t1 - magnet_wall) <= cfg.wall_break_proximity_dollars
    )

    if inside_hvn and not traverses_lvn:
        driver_tag: DriverTag = "INSIDE_HVN"
    elif cfg.tag_wall_magnet_driver and has_gex_wall_magnet:
        driver_tag = "AVWAP_LIQ_LVN_WALL_MAGNET"
    else:
        driver_tag = "AVWAP_LIQ_LVN"
    return TargetLadder(
        t1=t1,
        t2=t2,
        runner=runner,
        t1_z_score=verdict.z_score,
        traverses_lvn=traverses_lvn,
        inside_hvn=inside_hvn,
        driver_tag=driver_tag,
        fib_confluence_flag=fib_confluence_flag,
        has_gex_wall_magnet=has_gex_wall_magnet,
    )


def resolve_execution_symbol(
    symbol: str,
    vehicle: ExecutionVehicle,
    *,
    account_equity: float,
    large_account_spx_threshold: float,
) -> str:
    """Map SPY/QQQ to cash-settled XSP/SPX/XND when ``INDEX_CASH_SETTLED`` is selected."""
    sym = symbol.strip().upper()
    if vehicle == "ETF":
        return sym
    if sym == "SPY":
        return "SPX" if account_equity >= large_account_spx_threshold else "XSP"
    if sym == "QQQ":
        return "XND"
    return sym


def compute_entry_limit_price(
    bid: float,
    ask: float,
    mid: float,
    *,
    config: RiskLimitsConfig | None = None,
) -> float:
    """Compute Section 6.2 limit price: ``min(ask, round_tick(mid + 0.01))``."""
    cfg = config or RiskLimitsConfig()
    tick = cfg.option_tick_size if cfg.option_tick_size > 0.0 else 0.01
    target = round((mid + cfg.entry_limit_mid_offset) / tick) * tick
    capped = min(ask, target)
    return round(max(bid, capped), 4)


def compute_credit_entry_limit_price(
    bid: float,
    ask: float,
    mid: float,
    *,
    config: RiskLimitsConfig | None = None,
) -> float:
    """Compute conservative credit entry limit price: ``max(bid, round_tick(mid - 0.01))``."""
    cfg = config or RiskLimitsConfig()
    tick = cfg.option_tick_size if cfg.option_tick_size > 0.0 else 0.01
    target = round((mid - cfg.entry_limit_mid_offset) / tick) * tick
    floored = max(bid, target)
    return round(min(ask, floored), 4)


def select_option_contract_with_reason(
    *,
    symbol: str,
    direction: TradeDirection,
    chain: OptionChainSnapshot,
    config: InstitutionalOptionsConfig,
    dte_tier: DteTierName | None = None,
    calendar_gate: CalendarGateState | None = None,
    vix_value: float | None = None,
    entry_iv_rank: float | None = None,
    atm_iv: float | None = None,
    target_t2: float | None = None,
) -> tuple[SelectedOptionPlan | None, str]:
    """Select an asymmetric single-leg contract or High-IV debit spread with reject reason."""
    l3 = config.layer3
    risk = config.risk
    right: OptionRight = "P" if direction == "PUT" else "C"
    use_credit_spread = False
    force_debit_spread = False
    tier_name: DteTierName = dte_tier or l3.default_dte_tier

    if direction == "CALL":
        tier_name = dte_tier or l3.call_dte_tier_override or l3.default_dte_tier
        mode = l3.call_structure_mode
        if mode == "ALWAYS_DEBIT_SPREAD":
            force_debit_spread = True
        elif mode == "BULL_PUT_CREDIT_SPREAD":
            tier_name = (
                dte_tier
                or l3.credit_dte_tier_override
                or l3.call_dte_tier_override
                or l3.default_dte_tier
            )
            use_credit_spread = True
        elif mode in ("CREDIT_HIGH_IV_DEBIT_LOW_IV", "CREDIT_HIGH_IV_ONLY"):
            use_credit = (
                vix_value is not None
                and math.isfinite(vix_value)
                and vix_value >= l3.bull_credit_min_vix
            ) or (
                l3.bull_credit_min_iv_rank is not None
                and entry_iv_rank is not None
                and math.isfinite(entry_iv_rank)
                and entry_iv_rank >= l3.bull_credit_min_iv_rank
            )
            if use_credit:
                tier_name = (
                    dte_tier
                    or l3.credit_dte_tier_override
                    or l3.call_dte_tier_override
                    or l3.default_dte_tier
                )
                use_credit_spread = True
            elif mode == "CREDIT_HIGH_IV_ONLY":
                return None, "CREDIT_IV_BELOW_MIN"
            else:
                force_debit_spread = True

    min_allowed_exp: date | None = None
    if (
        calendar_gate is not None
        and calendar_gate.opex_pin_gate_active
        and calendar_gate.min_allowed_expiration is not None
    ):
        min_allowed_exp = calendar_gate.min_allowed_expiration
        if tier_name in ("0_DTE", "1_2_DTE"):
            tier_name = "3_5_DTE"

    tier_cfg = l3.contract_tiers[tier_name]
    as_of_d = to_et_timestamp(chain.as_of_et).date()
    exec_sym = resolve_execution_symbol(
        symbol,
        config.execution_vehicle,
        account_equity=config.account_equity,
        large_account_spx_threshold=l3.large_account_spx_threshold,
    )

    if use_credit_spread:
        put_pool = [c for c in chain.contracts if c.right == "P"]
        if not put_pool:
            return None, "OPTION_CHAIN_EMPTY"
        liq_puts: list[OptionContract] = []
        for c in put_pool:
            if min_allowed_exp is not None and c.expiration < min_allowed_exp:
                continue
            if c.open_interest < l3.min_option_open_interest:
                continue
            if not (math.isfinite(c.bid) and math.isfinite(c.ask) and math.isfinite(c.mid)):
                continue
            if c.mid <= 0.0 or c.bid < 0.0 or c.ask < c.bid:
                continue
            if c.spread > l3.credit_spread_max_leg_spread_dollars:
                continue
            if (c.spread / c.mid) > l3.credit_spread_max_leg_spread_pct_of_mid:
                continue
            liq_puts.append(c)
        if not liq_puts:
            return None, "OPTION_LIQUIDITY_FILTER"

        unexpired_puts = [c for c in liq_puts if c.expiration >= as_of_d]
        in_tier_puts = [
            c
            for c in unexpired_puts
            if tier_cfg.dte_min <= trading_session_dte(as_of_d, c.expiration) <= tier_cfg.dte_max
        ]
        if not in_tier_puts and min_allowed_exp is not None and unexpired_puts:
            earliest_post_opex = min(c.expiration for c in unexpired_puts)
            in_tier_puts = [c for c in unexpired_puts if c.expiration == earliest_post_opex]
        if not in_tier_puts:
            return None, "OPTION_DTE_TIER_MISSING"

        by_exp_put: dict[date, list[OptionContract]] = {}
        for c in in_tier_puts:
            by_exp_put.setdefault(c.expiration, []).append(c)

        short_rng = l3.credit_spread_put_short_delta
        short_target = 0.5 * (short_rng[0] + short_rng[1])
        for exp in sorted(by_exp_put):
            exp_pool = by_exp_put[exp]
            short_cands = sorted(
                [
                    c
                    for c in exp_pool
                    if short_rng[0] <= abs(c.delta) <= short_rng[1] and c.bid > 0.0
                ],
                key=lambda c: (abs(abs(c.delta) - short_target), c.spread, -c.strike),
            )
            for short_leg_c in short_cands:
                long_cands = sorted(
                    [
                        c
                        for c in exp_pool
                        if c.strike < short_leg_c.strike
                        and l3.spread_width_min_dollars
                        <= (short_leg_c.strike - c.strike)
                        <= l3.spread_width_max_dollars
                        and abs(short_leg_c.delta - c.delta) >= 0.08
                    ],
                    key=lambda c: (
                        abs((short_leg_c.strike - c.strike) - l3.spread_width_min_dollars),
                        c.spread,
                    ),
                )
                for long_leg_c in long_cands:
                    width = round(short_leg_c.strike - long_leg_c.strike, 4)
                    credit_mid = short_leg_c.mid - long_leg_c.mid
                    if credit_mid <= 0.0:
                        continue
                    credit_bid = max(0.0, short_leg_c.bid - long_leg_c.ask)
                    credit_ask = max(credit_mid, short_leg_c.ask - long_leg_c.bid)
                    entry_credit = compute_credit_entry_limit_price(
                        credit_bid, credit_ask, credit_mid, config=risk
                    )
                    if (
                        entry_credit < l3.min_credit_dollars
                        or not (0.0 < entry_credit < width - 0.05)
                        or (entry_credit / width) < l3.min_credit_to_width_ratio
                    ):
                        continue
                    spec = OptionPositionSpec(
                        structure="credit_spread",
                        direction="long",
                        legs=(
                            OptionLeg(contract=short_leg_c, side="sell", ratio=1),
                            OptionLeg(contract=long_leg_c, side="buy", ratio=1),
                        ),
                        expiration=exp,
                        long_strike=long_leg_c.strike,
                        short_strike=short_leg_c.strike,
                        entry_iv=short_leg_c.iv,
                        entry_delta=long_leg_c.delta - short_leg_c.delta,
                    )
                    max_risk_usd = round(
                        (width - entry_credit) * float(risk.contract_multiplier), 4
                    )
                    return (
                        SelectedOptionPlan(
                            execution_symbol=exec_sym,
                            position_spec=spec,
                            dte_tier=tier_name,
                            dte_calendar=short_leg_c.dte_calendar,
                            intended_max_hold_minutes=tier_cfg.max_hold_minutes_call,
                            entry_limit_price=entry_credit,
                            max_risk_per_contract_usd=max_risk_usd,
                            is_spread_substitution=True,
                            selection_reason=(
                                f"{tier_name} Bull Put credit spread "
                                f"{short_leg_c.strike}/{long_leg_c.strike} "
                                f"cr={entry_credit:.2f}"
                            ),
                            dte_trading_sessions=trading_session_dte(
                                as_of_d, short_leg_c.expiration
                            ),
                        ),
                        "",
                    )
        return None, "OPTION_CREDIT_SPREAD_FILTER"

    if direction == "PUT":
        d_min, d_max = tier_cfg.put_delta_min, tier_cfg.put_delta_max
        max_hold = tier_cfg.max_hold_minutes_put
    else:
        d_min, d_max = tier_cfg.call_delta_min, tier_cfg.call_delta_max
        max_hold = tier_cfg.max_hold_minutes_call

    right_pool = [c for c in chain.contracts if c.right == right]
    if not right_pool:
        return None, "OPTION_CHAIN_EMPTY"

    def _filter_liquid_and_tier(
        max_spread_dollars: float,
    ) -> tuple[list[OptionContract], list[OptionContract]]:
        liq: list[OptionContract] = []
        for c in right_pool:
            if min_allowed_exp is not None and c.expiration < min_allowed_exp:
                continue
            if c.open_interest < l3.min_option_open_interest:
                continue
            if (
                not math.isfinite(c.bid)
                or not math.isfinite(c.ask)
                or not math.isfinite(c.mid)
                or c.bid < 0.0
                or c.ask < c.bid
            ):
                continue
            if c.mid <= 0.0:
                continue
            if c.spread > max_spread_dollars:
                continue
            if (c.spread / c.mid) > l3.max_option_spread_pct_of_mid:
                continue
            liq.append(c)

        unexpired = [c for c in liq if c.expiration >= as_of_d]
        in_tier = [
            c
            for c in unexpired
            if tier_cfg.dte_min <= trading_session_dte(as_of_d, c.expiration) <= tier_cfg.dte_max
        ]
        if not in_tier and min_allowed_exp is not None and unexpired:
            earliest_post_opex = min(c.expiration for c in unexpired)
            in_tier = [c for c in unexpired if c.expiration == earliest_post_opex]
        return liq, in_tier

    def _fails_min_put_iv(spec: OptionPositionSpec) -> bool:
        return (
            direction == "PUT"
            and l3.min_contract_iv_put is not None
            and (not math.isfinite(spec.entry_iv) or spec.entry_iv < l3.min_contract_iv_put)
        )

    liquid, in_tier_exp = _filter_liquid_and_tier(l3.max_option_spread_dollars)

    high_iv = (
        (
            entry_iv_rank is not None
            and math.isfinite(entry_iv_rank)
            and entry_iv_rank >= l3.high_iv_rank_threshold
        )
        or (vix_value is not None and vix_value >= l3.high_vix_spread_threshold)
        or (
            l3.high_atm_iv_spread_threshold is not None
            and atm_iv is not None
            and math.isfinite(atm_iv)
            and atm_iv >= l3.high_atm_iv_spread_threshold
        )
    )
    should_use_spread = force_debit_spread or (
        high_iv
        and (
            (direction == "CALL" and l3.allow_high_iv_call_debit_spread)
            or (direction == "PUT" and l3.allow_high_iv_put_debit_spread)
        )
    )

    if should_use_spread:
        if l3.debit_spread_max_leg_spread_dollars is None:
            spread_liquid, spread_in_tier_exp = liquid, in_tier_exp
        else:
            spread_liquid, spread_in_tier_exp = _filter_liquid_and_tier(
                l3.debit_spread_max_leg_spread_dollars
            )
        if l3.enforce_debit_spread_delta_band and not l3.debit_spread_fallback_to_long_option:
            if not spread_liquid:
                return None, "OPTION_LIQUIDITY_FILTER"
            if not spread_in_tier_exp:
                return None, "OPTION_DTE_TIER_MISSING"

        long_rng = (
            l3.debit_spread_call_long_delta
            if direction == "CALL"
            else l3.debit_spread_put_long_delta
        )
        short_rng = (
            l3.debit_spread_call_short_delta
            if direction == "CALL"
            else l3.debit_spread_put_short_delta
        )
        long_target = 0.5 * (long_rng[0] + long_rng[1])
        short_target = 0.5 * (short_rng[0] + short_rng[1])

        by_exp: dict[date, list[OptionContract]] = {}
        for c in spread_in_tier_exp:
            by_exp.setdefault(c.expiration, []).append(c)

        for exp in sorted(by_exp):
            exp_pool = by_exp[exp]
            long_cands = [c for c in exp_pool if long_rng[0] <= abs(c.delta) <= long_rng[1]]
            if not long_cands:
                if l3.enforce_debit_spread_delta_band:
                    continue
                long_cands = exp_pool
            ordered_long_cands = sorted(
                long_cands,
                key=lambda c: abs(abs(c.delta) - long_target),
            )
            for long_leg_c in ordered_long_cands:
                short_cands = [
                    c
                    for c in exp_pool
                    if (
                        l3.spread_width_min_dollars
                        <= abs(c.strike - long_leg_c.strike)
                        <= l3.spread_width_max_dollars
                    )
                    and (
                        (direction == "CALL" and c.strike > long_leg_c.strike)
                        or (direction == "PUT" and c.strike < long_leg_c.strike)
                    )
                    and short_rng[0] <= abs(c.delta) <= short_rng[1]
                    and (
                        not l3.enforce_debit_spread_delta_band
                        or abs(long_leg_c.delta - c.delta) >= 0.15
                    )
                ]
                if not short_cands and not l3.enforce_debit_spread_delta_band:
                    short_cands = [
                        c
                        for c in exp_pool
                        if (
                            l3.spread_width_min_dollars
                            <= abs(c.strike - long_leg_c.strike)
                            <= l3.spread_width_max_dollars
                        )
                        and (
                            (direction == "CALL" and c.strike > long_leg_c.strike)
                            or (direction == "PUT" and c.strike < long_leg_c.strike)
                        )
                    ]
                if not short_cands:
                    continue

                if target_t2 is not None:
                    short_leg_c = min(
                        short_cands,
                        key=lambda c: (
                            abs(c.strike - target_t2),
                            abs(abs(c.delta) - short_target),
                        ),
                    )
                else:
                    short_leg_c = min(short_cands, key=lambda c: abs(abs(c.delta) - short_target))

                net_mid = max(0.01, long_leg_c.mid - short_leg_c.mid)
                net_bid = max(0.01, long_leg_c.bid - short_leg_c.ask)
                net_ask = max(net_mid, long_leg_c.ask - short_leg_c.bid)
                limit_px = compute_entry_limit_price(net_bid, net_ask, net_mid, config=risk)
                spec = OptionPositionSpec(
                    structure="debit_spread",
                    direction="long" if direction == "CALL" else "short",
                    legs=(
                        OptionLeg(contract=long_leg_c, side="buy", ratio=1),
                        OptionLeg(contract=short_leg_c, side="sell", ratio=1),
                    ),
                    expiration=exp,
                    long_strike=long_leg_c.strike,
                    short_strike=short_leg_c.strike,
                    entry_iv=long_leg_c.iv,
                    entry_delta=long_leg_c.delta - short_leg_c.delta,
                )
                if _fails_min_put_iv(spec):
                    return None, "CONTRACT_IV_BELOW_MIN_PUT"
                return (
                    SelectedOptionPlan(
                        execution_symbol=exec_sym,
                        position_spec=spec,
                        dte_tier=tier_name,
                        dte_calendar=long_leg_c.dte_calendar,
                        intended_max_hold_minutes=max_hold,
                        entry_limit_price=limit_px,
                        max_risk_per_contract_usd=limit_px * float(risk.contract_multiplier),
                        is_spread_substitution=True,
                        selection_reason=(
                            f"High-IV {direction} debit spread "
                            f"{long_leg_c.strike}/{short_leg_c.strike}"
                        ),
                        dte_trading_sessions=trading_session_dte(as_of_d, long_leg_c.expiration),
                    ),
                    "",
                )

        if l3.enforce_debit_spread_delta_band and not l3.debit_spread_fallback_to_long_option:
            return None, "OPTION_SPREAD_DELTA_BAND_MISSING"

    if not liquid:
        return None, "OPTION_LIQUIDITY_FILTER"
    if not in_tier_exp:
        return None, "OPTION_DTE_TIER_MISSING"

    delta_cands = [c for c in in_tier_exp if d_min <= abs(c.delta) <= d_max]
    if not delta_cands:
        return None, "OPTION_DELTA_BAND_MISSING"

    target_d = 0.5 * (d_min + d_max)
    chosen = min(
        delta_cands,
        key=lambda c: (c.dte_calendar, abs(abs(c.delta) - target_d), c.spread),
    )
    limit_px = compute_entry_limit_price(chosen.bid, chosen.ask, chosen.mid, config=risk)
    spec = OptionPositionSpec(
        structure="long_option",
        direction="long" if direction == "CALL" else "short",
        legs=(OptionLeg(contract=chosen, side="buy", ratio=1),),
        expiration=chosen.expiration,
        long_strike=chosen.strike,
        short_strike=None,
        entry_iv=chosen.iv,
        entry_delta=chosen.delta,
    )
    if _fails_min_put_iv(spec):
        return None, "CONTRACT_IV_BELOW_MIN_PUT"
    return (
        SelectedOptionPlan(
            execution_symbol=exec_sym,
            position_spec=spec,
            dte_tier=tier_name,
            dte_calendar=chosen.dte_calendar,
            intended_max_hold_minutes=max_hold,
            entry_limit_price=limit_px,
            max_risk_per_contract_usd=limit_px * float(risk.contract_multiplier),
            is_spread_substitution=False,
            selection_reason=(
                f"{tier_name} {direction} delta={abs(chosen.delta):.2f} "
                f"exp={chosen.expiration.isoformat()}"
            ),
            dte_trading_sessions=trading_session_dte(as_of_d, chosen.expiration),
        ),
        "",
    )


def select_option_contract(
    *,
    symbol: str,
    direction: TradeDirection,
    chain: OptionChainSnapshot,
    config: InstitutionalOptionsConfig,
    dte_tier: DteTierName | None = None,
    calendar_gate: CalendarGateState | None = None,
    vix_value: float | None = None,
    entry_iv_rank: float | None = None,
    atm_iv: float | None = None,
    target_t2: float | None = None,
) -> SelectedOptionPlan | None:
    """Select an asymmetric single-leg contract or High-IV debit spread."""
    plan, _ = select_option_contract_with_reason(
        symbol=symbol,
        direction=direction,
        chain=chain,
        config=config,
        dte_tier=dte_tier,
        calendar_gate=calendar_gate,
        vix_value=vix_value,
        entry_iv_rank=entry_iv_rank,
        atm_iv=atm_iv,
        target_t2=target_t2,
    )
    return plan


def _parse_time_str(raw: str) -> time:
    parts = [int(p) for p in raw.strip().split(":")]
    return time(hour=parts[0], minute=parts[1], second=parts[2] if len(parts) > 2 else 0)


def evaluate_time_gate(
    as_of_et: pd.Timestamp | datetime | str,
    *,
    dte_calendar: int = 1,
    dte_trading_sessions: int | None = None,
    execution_vehicle: ExecutionVehicle = "ETF",
    is_a_plus_lvn_avwap: bool = False,
    has_gex_wall_magnet: bool = False,
    calendar_gate: CalendarGateState | None = None,
    config: RiskLimitsConfig | None = None,
) -> TimeGateDecision:
    """Evaluate Section 6.1 8-window ET Intraday Time-Gate State Machine."""
    cfg = config or RiskLimitsConfig()
    ts_et = to_et_timestamp(as_of_et)
    t_now = ts_et.time()

    t_obs = _parse_time_str(cfg.observe_only_start_et)
    t_pw1 = _parse_time_str(cfg.prime_window_1_start_et)
    t_sel = _parse_time_str(cfg.selective_trend_start_et)
    t_mid = _parse_time_str(cfg.midday_chop_start_et)
    t_pre_aft = _parse_time_str(cfg.pre_afternoon_wait_start_et)
    t_pw2 = _parse_time_str(cfg.prime_window_2_start_et)
    t_exit = _parse_time_str(cfg.exits_only_start_et)
    t_flat = _parse_time_str(cfg.hard_0dte_flatten_et)

    if calendar_gate is not None and calendar_gate.post_catalyst_observe_only:
        return TimeGateDecision(
            as_of_et=ts_et,
            window="OBSERVE_ONLY",
            entries_allowed=False,
            selective_only=False,
            stops_active=True,
            force_flatten_0dte_etf=False,
            reason="Post-08:30 ET catalyst settlement OBSERVE_ONLY",
        )

    if t_now >= t_flat:
        return TimeGateDecision(
            as_of_et=ts_et,
            window="HARD_0DTE_FLATTEN",
            entries_allowed=False,
            selective_only=False,
            stops_active=True,
            force_flatten_0dte_etf=(execution_vehicle == "ETF"),
            reason=">= 15:30 ET HARD_0DTE_FLATTEN",
        )
    if t_now >= t_exit:
        return TimeGateDecision(
            as_of_et=ts_et,
            window="EXITS_ONLY",
            entries_allowed=False,
            selective_only=False,
            stops_active=True,
            force_flatten_0dte_etf=False,
            reason="15:15-15:29:59 ET EXITS_ONLY",
        )
    if t_now >= t_pw2:
        return TimeGateDecision(
            as_of_et=ts_et,
            window="PRIME_WINDOW_2",
            entries_allowed=True,
            selective_only=False,
            stops_active=True,
            force_flatten_0dte_etf=False,
            reason="14:00-15:14:59 ET PRIME_WINDOW_2",
        )
    if t_now >= t_pre_aft:
        return TimeGateDecision(
            as_of_et=ts_et,
            window="PRE_AFTERNOON_WAIT",
            entries_allowed=False,
            selective_only=False,
            stops_active=True,
            force_flatten_0dte_etf=False,
            reason="13:30-13:59:59 ET PRE_AFTERNOON_WAIT",
        )
    if t_now >= t_mid:
        eff_dte = dte_trading_sessions if dte_trading_sessions is not None else dte_calendar
        entries_ok = eff_dte > 2
        return TimeGateDecision(
            as_of_et=ts_et,
            window="MIDDAY_CHOP_BAN",
            entries_allowed=entries_ok,
            selective_only=False,
            stops_active=True,
            force_flatten_0dte_etf=False,
            reason="11:30-13:29:59 ET MIDDAY_CHOP_BAN (0-2 DTE blocked; stops active)",
        )
    if t_now >= t_sel:
        wall_ok = (not cfg.selective_trend_require_wall_magnet) or has_gex_wall_magnet
        entries_ok = cfg.allow_selective_trend_window and is_a_plus_lvn_avwap and wall_ok
        if not cfg.allow_selective_trend_window:
            sel_reason = "10:45-11:29:59 ET SELECTIVE_TREND_BLOCKED (disabled by config)"
        elif not wall_ok:
            sel_reason = "10:45-11:29:59 ET SELECTIVE_TREND_NO_WALL_MAGNET"
        else:
            sel_reason = "10:45-11:29:59 ET SELECTIVE_TREND (A+ LVN + AVWAP only)"
        return TimeGateDecision(
            as_of_et=ts_et,
            window="SELECTIVE_TREND",
            entries_allowed=entries_ok,
            selective_only=True,
            stops_active=True,
            force_flatten_0dte_etf=False,
            reason=sel_reason,
        )
    if t_now >= t_pw1:
        return TimeGateDecision(
            as_of_et=ts_et,
            window="PRIME_WINDOW_1",
            entries_allowed=True,
            selective_only=False,
            stops_active=True,
            force_flatten_0dte_etf=False,
            reason="09:45-10:44:59 ET PRIME_WINDOW_1",
        )
    if t_now >= t_obs:
        return TimeGateDecision(
            as_of_et=ts_et,
            window="OBSERVE_ONLY",
            entries_allowed=False,
            selective_only=False,
            stops_active=True,
            force_flatten_0dte_etf=False,
            reason="09:30-09:44:59 ET OBSERVE_ONLY",
        )
    return TimeGateDecision(
        as_of_et=ts_et,
        window="OBSERVE_ONLY",
        entries_allowed=False,
        selective_only=False,
        stops_active=True,
        force_flatten_0dte_etf=False,
        reason="Pre-09:30 ET market closed",
    )


def check_anti_chase_cancel(
    *,
    signal_close: float,
    bar_1m_high: float,
    bar_1m_low: float,
    elapsed_seconds: float,
    config: RiskLimitsConfig | None = None,
) -> tuple[bool, str]:
    """Enforce Section 6.2 Anti-Chase and 90s timeout cancellation rules."""
    cfg = config or RiskLimitsConfig()
    if elapsed_seconds > float(cfg.anti_chase_timeout_seconds):
        return (
            True,
            f"ANTI_CHASE_TIMEOUT ({elapsed_seconds:.0f}s > {cfg.anti_chase_timeout_seconds}s)",
        )

    if signal_close > 0.0:
        max_move_pct = max(
            abs(bar_1m_high - signal_close),
            abs(bar_1m_low - signal_close),
        ) / signal_close
        if max_move_pct > cfg.anti_chase_max_1m_move_pct:
            return (
                True,
                f"ANTI_CHASE_MOVE ({max_move_pct * 100.0:.3f}% > "
                f"{cfg.anti_chase_max_1m_move_pct * 100.0:.2f}%)",
            )
    return False, "OK"


def compute_asymmetric_position_size(
    *,
    account_equity: float,
    direction: TradeDirection,
    gex_regime: GexRegimeLabel,
    entry_limit_price: float,
    config: InstitutionalOptionsConfig,
    has_gex_wall_magnet: bool = True,
    effective_daily_bias: DailyTrendBias | None = None,
    max_risk_per_contract_usd: float | None = None,
    entry_structure: Literal["long_option", "debit_spread", "credit_spread"] = "long_option",
) -> SizingDecision:
    """Compute asymmetric Put/Call integer contract count with Positive-GEX haircut."""
    risk = config.risk
    bias: DailyTrendBias = (
        effective_daily_bias if effective_daily_bias is not None else config.daily_trend_bias
    )
    eff_wall_magnet = (
        False
        if (
            direction == "PUT"
            and bias == "BULLISH"
            and config.layer1.disable_put_wall_magnet_boost_in_bull_trend
        )
        else has_gex_wall_magnet
    )
    base_alloc = risk.put_alloc_pct if direction == "PUT" else risk.call_alloc_pct
    exempt_pos_gex_call = (
        config.layer1.exempt_bull_trend_calls_from_positive_gex
        and direction == "CALL"
        and bias == "BULLISH"
    )
    mult = (
        config.layer1.positive_gex_sizing_mult
        if (
            gex_regime in ("POSITIVE_GEX", "POSITIVE_GEX_PROXY")
            and not exempt_pos_gex_call
        )
        else 1.0
    )
    if direction == "PUT" and not eff_wall_magnet:
        if gex_regime in ("POSITIVE_GEX", "POSITIVE_GEX_PROXY"):
            mult = min(mult, risk.dead_zone_put_sizing_mult)
        else:
            mult *= risk.dead_zone_put_sizing_mult
    if (bias == "BEARISH" and direction == "CALL") or (
        bias == "BULLISH" and direction == "PUT"
    ):
        mult *= config.layer1.counter_trend_sizing_mult

    if risk.sizing_mode == "STOP_RISK_PCT":
        contract_cost = (
            float(max_risk_per_contract_usd)
            if max_risk_per_contract_usd is not None
            else (float(entry_limit_price) * float(risk.contract_multiplier))
        )
        if not math.isfinite(contract_cost) or contract_cost <= 0.0:
            return SizingDecision(
                accepted=False,
                contracts=0,
                alloc_pct=0.0,
                max_debit_usd=0.0,
                reason="Invalid non-positive contract risk cost",
            )
        if not math.isfinite(account_equity) or account_equity <= 0.0:
            return SizingDecision(
                accepted=False,
                contracts=0,
                alloc_pct=0.0,
                max_debit_usd=0.0,
                reason="Invalid non-positive account equity",
            )
        if entry_structure == "credit_spread":
            credit_stop_usd = (
                float(entry_limit_price)
                * float(risk.contract_multiplier)
                * abs(risk.credit_spread_stop_loss_mult)
            )
            if not math.isfinite(credit_stop_usd) or credit_stop_usd <= 0.0:
                return SizingDecision(
                    accepted=False,
                    contracts=0,
                    alloc_pct=0.0,
                    max_debit_usd=0.0,
                    reason="Invalid non-positive credit spread stop risk",
                )
            stop_loss_per_contract_usd = min(contract_cost, credit_stop_usd)
            eff_stop_frac = stop_loss_per_contract_usd / contract_cost
        else:
            eff_stop_frac = (
                abs(risk.debit_spread_hard_stop_pct)
                if (
                    entry_structure == "debit_spread"
                    and risk.debit_spread_hard_stop_pct is not None
                )
                else abs(
                    risk.put_hard_premium_stop_pct
                    if direction == "PUT"
                    else risk.call_hard_premium_stop_pct
                )
            )
            stop_loss_per_contract_usd = contract_cost * eff_stop_frac
        if (
            not math.isfinite(stop_loss_per_contract_usd)
            or stop_loss_per_contract_usd <= 0.0
            or not math.isfinite(eff_stop_frac)
            or eff_stop_frac <= 0.0
        ):
            return SizingDecision(
                accepted=False,
                contracts=0,
                alloc_pct=0.0,
                max_debit_usd=0.0,
                reason="Invalid non-positive planned stop risk per contract",
            )
        raw_stop_pct = risk.put_stop_risk_pct if direction == "PUT" else risk.call_stop_risk_pct
        base_stop_risk_pct = (
            raw_stop_pct if raw_stop_pct is not None else (base_alloc * eff_stop_frac)
        )
        eff_stop_risk_pct = base_stop_risk_pct * mult
        target_stop_risk_usd = float(account_equity) * eff_stop_risk_pct
        contracts_by_risk = int(math.floor(target_stop_risk_usd / stop_loss_per_contract_usd))
        risk_debit_budget_usd = target_stop_risk_usd / eff_stop_frac
        if risk.max_position_notional_pct is not None:
            hard_notional_cap_usd: float | None = (
                float(account_equity) * risk.max_position_notional_pct
            )
            contracts_by_cap = int(math.floor(hard_notional_cap_usd / contract_cost))
            contracts = min(contracts_by_risk, contracts_by_cap)
            effective_debit_budget_usd = min(risk_debit_budget_usd, hard_notional_cap_usd)
        else:
            hard_notional_cap_usd = None
            contracts = contracts_by_risk
            effective_debit_budget_usd = risk_debit_budget_usd
        eff_alloc_pct = effective_debit_budget_usd / float(account_equity)
        if contracts < 1:
            if hard_notional_cap_usd is None:
                reason = (
                    f"contracts == 0 (stop_risk=${target_stop_risk_usd:.2f} < "
                    f"stop_cost=${stop_loss_per_contract_usd:.2f})"
                )
            else:
                reason = (
                    f"contracts == 0 (stop_risk=${target_stop_risk_usd:.2f} vs "
                    f"stop_cost=${stop_loss_per_contract_usd:.2f}, "
                    f"cap=${hard_notional_cap_usd:.2f} vs cost=${contract_cost:.2f})"
                )
            return SizingDecision(
                accepted=False,
                contracts=0,
                alloc_pct=eff_alloc_pct,
                max_debit_usd=effective_debit_budget_usd,
                reason=reason,
            )
        return SizingDecision(
            accepted=True,
            contracts=contracts,
            alloc_pct=eff_alloc_pct,
            max_debit_usd=effective_debit_budget_usd,
            reason="SIZING_OK",
        )

    eff_alloc = base_alloc * mult
    max_debit_usd = float(account_equity) * eff_alloc
    contract_cost = (
        float(max_risk_per_contract_usd)
        if max_risk_per_contract_usd is not None
        else (float(entry_limit_price) * float(risk.contract_multiplier))
    )
    if not math.isfinite(contract_cost) or contract_cost <= 0.0:
        return SizingDecision(
            accepted=False,
            contracts=0,
            alloc_pct=eff_alloc,
            max_debit_usd=max_debit_usd,
            reason="Invalid non-positive contract risk cost",
        )

    contracts = int(math.floor(max_debit_usd / contract_cost))
    if contracts < 1:
        return SizingDecision(
            accepted=False,
            contracts=0,
            alloc_pct=eff_alloc,
            max_debit_usd=max_debit_usd,
            reason=f"contracts == 0 (max_debit=${max_debit_usd:.2f} < cost=${contract_cost:.2f})",
        )
    return SizingDecision(
        accepted=True,
        contracts=contracts,
        alloc_pct=eff_alloc,
        max_debit_usd=max_debit_usd,
        reason="SIZING_OK",
    )


@dataclass
class SessionRiskTracker:
    """Enforces Section 6.3 Global Lockout, Call Lockout, and Hard No-Add Guard."""

    start_of_day_equity: float
    config: RiskLimitsConfig = field(default_factory=RiskLimitsConfig)
    consecutive_full_stops: int = 0
    call_full_stops_today: int = 0
    daily_realized_pnl_usd: float = 0.0

    def reset_day(self, new_equity: float) -> None:
        """Reset intraday counters at session start."""
        self.start_of_day_equity = float(new_equity)
        self.consecutive_full_stops = 0
        self.call_full_stops_today = 0
        self.daily_realized_pnl_usd = 0.0

    def record_trade_close(
        self,
        *,
        direction: TradeDirection,
        realized_pnl_usd: float,
        is_full_stop: bool,
    ) -> None:
        """Update realized P&L and consecutive/call stop counters upon full close."""
        self.daily_realized_pnl_usd += float(realized_pnl_usd)
        if is_full_stop:
            self.consecutive_full_stops += 1
            if direction == "CALL":
                self.call_full_stops_today += 1
        elif realized_pnl_usd > 0.0:
            self.consecutive_full_stops = 0

    def can_open_trade(self, direction: TradeDirection) -> tuple[bool, str]:
        """Return whether a new entry is permitted under global/call circuit breakers."""
        if self.consecutive_full_stops >= self.config.global_max_consecutive_stops:
            return (
                False,
                f"GLOBAL_LOCKOUT: consecutive_full_stops={self.consecutive_full_stops}",
            )
        dd_limit = -self.config.global_daily_drawdown_pct * self.start_of_day_equity
        if self.daily_realized_pnl_usd <= dd_limit:
            return (
                False,
                f"GLOBAL_LOCKOUT: daily_realized_pnl="
                f"${self.daily_realized_pnl_usd:.2f} <= ${dd_limit:.2f}",
            )
        if direction == "CALL" and self.call_full_stops_today >= self.config.call_max_stops_per_day:
            return (
                False,
                f"CALL_LOCKOUT: call_full_stops_today={self.call_full_stops_today}",
            )
        return True, "OK"

    @staticmethod
    def can_add_to_position(unrealized_pnl_usd: float) -> tuple[bool, str]:
        """Hard No-Add Guard: block adding contracts to a losing open position."""
        if unrealized_pnl_usd < 0.0:
            return (
                False,
                "NO_ADD_GUARD: blocked add to losing position "
                f"(unrealized=${unrealized_pnl_usd:.2f})",
            )
        return True, "OK"


def rth_minutes_between(
    start_et: pd.Timestamp | datetime | str,
    end_et: pd.Timestamp | datetime | str,
) -> float:
    """Count strictly RTH (09:30:00-16:00:00 ET, Mon-Fri) elapsed minutes between two stamps."""
    start_ts = to_et_timestamp(start_et)
    end_ts = to_et_timestamp(end_et)
    if end_ts <= start_ts:
        return 0.0

    rth_open_min = 9.5 * 60.0
    rth_close_min = 16.0 * 60.0
    rth_day_min = 390.0

    def _mod(ts: pd.Timestamp) -> float:
        return ts.hour * 60.0 + ts.minute + ts.second / 60.0 + ts.microsecond / 60_000_000.0

    start_d = start_ts.date()
    end_d = end_ts.date()
    if start_d == end_d:
        if start_d.weekday() >= 5:
            return 0.0
        lo = max(rth_open_min, _mod(start_ts))
        hi = min(rth_close_min, _mod(end_ts))
        return float(max(0.0, hi - lo))

    start_rem = (
        max(0.0, rth_close_min - max(rth_open_min, _mod(start_ts)))
        if start_d.weekday() < 5
        else 0.0
    )
    end_elap = (
        max(0.0, min(rth_close_min, _mod(end_ts)) - rth_open_min)
        if end_d.weekday() < 5
        else 0.0
    )
    next_d = start_d + timedelta(days=1)
    mid_bdays = (
        int(np.busday_count(next_d.isoformat(), end_d.isoformat())) if next_d < end_d else 0
    )
    return float(start_rem + float(mid_bdays) * rth_day_min + end_elap)


def _effective_entry_structure(
    position: OpenOptionPosition,
) -> Literal["long_option", "debit_spread", "credit_spread"]:
    if position.entry_structure == "credit_spread":
        return "credit_spread"
    if position.entry_structure == "debit_spread" or (
        position.entry_structure is None
        and position.short_strike is not None
        and not position.runner_lock_active
    ):
        return "debit_spread"
    return "long_option"


def evaluate_three_layer_stops(
    position: OpenOptionPosition,
    *,
    as_of_et: pd.Timestamp | datetime | str,
    current_mark_mid: float,
    current_bid: float,
    spot_5m_close: float | None = None,
    is_5m_bar_close: bool = False,
    execution_vehicle: ExecutionVehicle = "ETF",
    calendar_gate: CalendarGateState | None = None,
    config: RiskLimitsConfig | None = None,
    update_excursions: bool = True,
    effective_daily_bias: DailyTrendBias | None = None,
    bar_5m_open: float | None = None,
    bar_5m_rvol: float | None = None,
    bar_5m_clv: float | None = None,
    bar_5m_spread_ratio: float | None = None,
    bar_5m_upper_wick_ratio: float | None = None,
    bar_5m_lower_wick_ratio: float | None = None,
    prev_5m_rvol: float | None = None,
) -> StopDecision:
    """Evaluate Section 6.4 Three-Layer Stop Protocol (first trigger wins)."""
    cfg = config or RiskLimitsConfig()
    ts_et = to_et_timestamp(as_of_et)
    remaining_dte = (position.expiration - ts_et.date()).days
    remaining_trading_dte = trading_session_dte(ts_et.date(), position.expiration)
    entry_date = to_et_timestamp(position.entry_timestamp_et).date()
    entry_trading_dte = (
        position.dte_trading_at_entry
        if position.dte_trading_at_entry is not None
        else trading_session_dte(entry_date, position.expiration)
    )
    eff_structure = _effective_entry_structure(position)
    is_multiday_debit_spread = (
        eff_structure == "debit_spread"
        and entry_trading_dte >= cfg.multiday_spread_min_trading_dte
    )

    if eff_structure == "credit_spread":
        spread_width = (
            abs(position.short_strike - position.long_strike)
            if position.short_strike is not None
            else 5.0
        )
        btc_mkt_limit = min(
            spread_width,
            max(0.01, round(current_bid + cfg.stop_marketable_limit_offset, 4)),
        )
        if (
            remaining_dte <= 0
            and execution_vehicle == "ETF"
            and ts_et.time() >= _parse_time_str(cfg.hard_0dte_flatten_et)
        ):
            return StopDecision(
                triggered=True,
                layer="EOD_0DTE_FLATTEN",
                exit_limit_price=btc_mkt_limit,
                is_full_stop=False,
                reason="0DTE ETF hard flatten >= 15:30 ET",
            )
        if (
            calendar_gate is not None
            and calendar_gate.prohibit_overnight_0_2_dte
            and remaining_trading_dte <= cfg.pre_catalyst_max_dte
        ):
            return StopDecision(
                triggered=True,
                layer="PRE_CATALYST_FLATTEN",
                exit_limit_price=btc_mkt_limit,
                is_full_stop=False,
                reason="Pre-catalyst overnight hold block >= 15:45 ET",
            )
        unrealized_pct = (
            (position.entry_fill_price - current_mark_mid) / position.entry_fill_price
            if position.entry_fill_price > 0.0
            else 0.0
        )
        if update_excursions:
            position.mfe_pct = max(position.mfe_pct, unrealized_pct)
            position.mae_pct = min(position.mae_pct, unrealized_pct)
        if (
            position.breakeven_stop_active
            and current_mark_mid
            >= max(0.01, position.entry_fill_price - cfg.breakeven_buffer_dollars) - 1e-9
        ):
            return StopDecision(
                triggered=True,
                layer="BREAKEVEN_STOP",
                exit_limit_price=btc_mkt_limit,
                is_full_stop=False,
                reason="Credit spread breakeven stop triggered",
            )
        hard_pct = -abs(cfg.credit_spread_stop_loss_mult)
        if unrealized_pct <= hard_pct + 1e-9:
            return StopDecision(
                triggered=True,
                layer="HARD_PREMIUM_STOP",
                exit_limit_price=btc_mkt_limit,
                is_full_stop=True,
                reason=(
                    f"Credit spread hard stop {unrealized_pct * 100.0:.1f}% "
                    f"<= {hard_pct * 100.0:.1f}%"
                ),
            )
        if is_5m_bar_close and spot_5m_close is not None:
            if cfg.credit_spread_chart_stop_mode == "INTRADAY_5M":
                chart_breached = (
                    spot_5m_close > position.chart_invalidation_level
                    if position.direction == "PUT"
                    else spot_5m_close < position.chart_invalidation_level
                )
                if chart_breached:
                    return StopDecision(
                        triggered=True,
                        layer="CHART_STOP",
                        exit_limit_price=btc_mkt_limit,
                        is_full_stop=not position.t1_done,
                        reason=(
                            f"Closed 5m chart stop breached ({spot_5m_close:.2f} vs "
                            f"{position.chart_invalidation_level:.2f})"
                        ),
                    )
            elif (
                cfg.credit_spread_chart_stop_mode == "SHORT_STRIKE_TOUCH"
                and position.short_strike is not None
            ):
                if position.right == "P":
                    strike_trigger = position.short_strike * (
                        1.0 + cfg.credit_short_strike_stop_buffer_pct
                    )
                    strike_breached = spot_5m_close <= strike_trigger
                else:
                    strike_trigger = position.short_strike * (
                        1.0 - cfg.credit_short_strike_stop_buffer_pct
                    )
                    strike_breached = spot_5m_close >= strike_trigger
                if strike_breached:
                    return StopDecision(
                        triggered=True,
                        layer="CHART_STOP",
                        exit_limit_price=btc_mkt_limit,
                        is_full_stop=not position.t1_done,
                        reason=(
                            f"Closed 5m short strike touch ({spot_5m_close:.2f} vs "
                            f"{strike_trigger:.2f}, short={position.short_strike:.2f})"
                        ),
                    )
        if (
            cfg.exit_spreads_on_bull_trend_loss
            and is_5m_bar_close
            and position.direction == "CALL"
            and effective_daily_bias is not None
            and effective_daily_bias != "BULLISH"
            and ts_et.date() > entry_date
        ):
            return StopDecision(
                triggered=True,
                layer="DAILY_TREND_STOP",
                exit_limit_price=btc_mkt_limit,
                is_full_stop=False,
                reason=f"Daily trend regime lost BULLISH ({effective_daily_bias})",
            )
        elapsed_rth_min = rth_minutes_between(position.entry_timestamp_et, ts_et)
        if (
            not cfg.disable_max_hold_on_credit_spreads
            and position.max_hold_minutes is not None
            and elapsed_rth_min >= float(position.max_hold_minutes)
        ):
            return StopDecision(
                triggered=True,
                layer="MAX_HOLD_FLATTEN",
                exit_limit_price=btc_mkt_limit,
                is_full_stop=False,
                reason=(
                    f"Max hold flatten ({elapsed_rth_min:.1f}m >= "
                    f"{position.max_hold_minutes}m RTH)"
                ),
            )
        return StopDecision(
            triggered=False,
            layer="NONE",
            exit_limit_price=0.0,
            is_full_stop=False,
            reason="OK",
        )

    mkt_limit = max(0.01, round(current_bid - cfg.stop_marketable_limit_offset, 4))

    # 0DTE ETF hard 15:30 ET flatten (calendar 0DTE).
    if (
        remaining_dte <= 0
        and execution_vehicle == "ETF"
        and ts_et.time() >= _parse_time_str(cfg.hard_0dte_flatten_et)
    ):
        return StopDecision(
            triggered=True,
            layer="EOD_0DTE_FLATTEN",
            exit_limit_price=mkt_limit,
            is_full_stop=False,
            reason="0DTE ETF hard flatten >= 15:30 ET",
        )

    # Pre-catalyst overnight hold block >= 15:45 ET on 0-2 trading-session DTE.
    if (
        calendar_gate is not None
        and calendar_gate.prohibit_overnight_0_2_dte
        and remaining_trading_dte <= cfg.pre_catalyst_max_dte
    ):
        return StopDecision(
            triggered=True,
            layer="PRE_CATALYST_FLATTEN",
            exit_limit_price=mkt_limit,
            is_full_stop=False,
            reason="Pre-catalyst overnight hold block >= 15:45 ET",
        )

    effective_mark = current_mark_mid + position.locked_short_credit_per_share
    unrealized_pct = (
        (effective_mark - position.entry_fill_price) / position.entry_fill_price
        if position.entry_fill_price > 0.0
        else 0.0
    )
    if update_excursions:
        position.mfe_pct = max(position.mfe_pct, unrealized_pct)
        position.mae_pct = min(position.mae_pct, unrealized_pct)
    is_zero_risk_locked = (
        position.runner_lock_active
        and (position.entry_fill_price - position.locked_short_credit_per_share) <= 1e-9
    )

    # 1-contract profit ratchet stop (strictly armed on prior 5m bar close).
    if position.direction == "CALL":
        ratchet_arm_pct = (
            cfg.call_single_contract_ratchet_arm_pct
            if cfg.call_single_contract_ratchet_arm_pct is not None
            else cfg.single_contract_ratchet_arm_pct
        )
        ratchet_floor_pct = (
            cfg.call_single_contract_ratchet_floor_pct
            if cfg.call_single_contract_ratchet_floor_pct is not None
            else cfg.single_contract_ratchet_floor_pct
        )
    else:
        ratchet_arm_pct = cfg.single_contract_ratchet_arm_pct
        ratchet_floor_pct = cfg.single_contract_ratchet_floor_pct
    if (
        not is_zero_risk_locked
        and not (is_multiday_debit_spread and cfg.disable_ratchet_on_multiday_spreads)
        and position.initial_contracts == 1
        and position.profit_ratchet_active
        and ratchet_arm_pct is not None
        and unrealized_pct <= ratchet_floor_pct + 1e-9
    ):
        return StopDecision(
            triggered=True,
            layer="PROFIT_RATCHET_STOP",
            exit_limit_price=mkt_limit,
            is_full_stop=False,
            reason=(
                f"1-contract profit ratchet stop ({unrealized_pct * 100.0:.1f}% "
                f"<= {ratchet_floor_pct * 100.0:.1f}%)"
            ),
        )

    # Post-T1 breakeven stop.
    if (
        not is_zero_risk_locked
        and position.breakeven_stop_active
        and effective_mark <= position.entry_fill_price + cfg.breakeven_buffer_dollars + 1e-9
    ):
        return StopDecision(
            triggered=True,
            layer="BREAKEVEN_STOP",
            exit_limit_price=(
                mkt_limit if cfg.intrabar_breakeven_stop else max(0.01, round(current_bid, 4))
            ),
            is_full_stop=False,
            reason="Post-T1 breakeven stop triggered",
        )

    # Layer 2: Hard Premium Stop (continuous monitoring).
    if (
        position.short_strike is not None
        and not position.runner_lock_active
        and cfg.debit_spread_hard_stop_pct is not None
    ):
        hard_pct = cfg.debit_spread_hard_stop_pct
    else:
        hard_pct = (
            cfg.put_hard_premium_stop_pct
            if position.direction == "PUT"
            else cfg.call_hard_premium_stop_pct
        )
    if not is_zero_risk_locked and unrealized_pct <= hard_pct + 1e-9:
        return StopDecision(
            triggered=True,
            layer="HARD_PREMIUM_STOP",
            exit_limit_price=mkt_limit,
            is_full_stop=True,
            reason=f"Hard premium stop {unrealized_pct * 100.0:.1f}% <= {hard_pct * 100.0:.1f}%",
        )

    # Layer 1: Closed-5m Chart Stop (strictly ignores unclosed intrabar wicks).
    if (
        is_5m_bar_close
        and spot_5m_close is not None
        and not (is_multiday_debit_spread and cfg.disable_5m_chart_stop_on_multiday_debit_spreads)
    ):
        chart_breached = (
            spot_5m_close > position.chart_invalidation_level
            if position.direction == "PUT"
            else spot_5m_close < position.chart_invalidation_level
        )
        if chart_breached:
            return StopDecision(
                triggered=True,
                layer="CHART_STOP",
                exit_limit_price=mkt_limit,
                is_full_stop=not (position.t1_done or is_zero_risk_locked),
                reason=(
                    f"Closed 5m chart stop breached ({spot_5m_close:.2f} vs "
                    f"{position.chart_invalidation_level:.2f})"
                ),
            )

    if (
        cfg.exit_spreads_on_bull_trend_loss
        and is_multiday_debit_spread
        and not is_zero_risk_locked
        and is_5m_bar_close
        and position.direction == "CALL"
        and effective_daily_bias is not None
        and effective_daily_bias != "BULLISH"
        and ts_et.date() > entry_date
    ):
        return StopDecision(
            triggered=True,
            layer="DAILY_TREND_STOP",
            exit_limit_price=mkt_limit,
            is_full_stop=False,
            reason=f"Daily trend regime lost BULLISH ({effective_daily_bias})",
        )

    elapsed_rth_min = rth_minutes_between(position.entry_timestamp_et, ts_et)

    if (
        is_5m_bar_close
        and ts_et > to_et_timestamp(position.entry_timestamp_et)
        and not is_zero_risk_locked
    ):
        if cfg.enable_vpa_climax_profit_lock:
            runner_lock_thresh = (
                cfg.runner_lock_put_gain_pct
                if position.direction == "PUT"
                else cfg.runner_lock_call_gain_pct
            )
            climax_rvol_ok = (
                bar_5m_rvol is not None
                and math.isfinite(bar_5m_rvol)
                and bar_5m_rvol >= cfg.vpa_climax_min_rvol
            )
            if (
                position.remaining_contracts == 1
                and position.t1_done
                and unrealized_pct >= cfg.vpa_climax_min_gain_pct - 1e-9
                and not (
                    position.short_strike is None
                    and unrealized_pct >= runner_lock_thresh - 1e-9
                )
                and climax_rvol_ok
            ):
                if position.direction == "PUT":
                    opp_climax = (
                        bar_5m_lower_wick_ratio is not None
                        and math.isfinite(bar_5m_lower_wick_ratio)
                        and bar_5m_lower_wick_ratio >= cfg.vpa_climax_reversal_wick_min
                        and bar_5m_clv is not None
                        and math.isfinite(bar_5m_clv)
                        and bar_5m_clv >= 0.60
                    ) or (
                        bar_5m_spread_ratio is not None
                        and math.isfinite(bar_5m_spread_ratio)
                        and bar_5m_spread_ratio <= cfg.vpa_climax_stall_max_spread_ratio
                        and bar_5m_open is not None
                        and spot_5m_close is not None
                        and spot_5m_close > bar_5m_open
                    )
                else:
                    opp_climax = (
                        bar_5m_upper_wick_ratio is not None
                        and math.isfinite(bar_5m_upper_wick_ratio)
                        and bar_5m_upper_wick_ratio >= cfg.vpa_climax_reversal_wick_min
                        and bar_5m_clv is not None
                        and math.isfinite(bar_5m_clv)
                        and bar_5m_clv <= 0.40
                    ) or (
                        bar_5m_spread_ratio is not None
                        and math.isfinite(bar_5m_spread_ratio)
                        and bar_5m_spread_ratio <= cfg.vpa_climax_stall_max_spread_ratio
                        and bar_5m_open is not None
                        and spot_5m_close is not None
                        and spot_5m_close < bar_5m_open
                    )
                if opp_climax:
                    return StopDecision(
                        triggered=True,
                        layer="VPA_CLIMAX_PROFIT_LOCK",
                        exit_limit_price=mkt_limit,
                        is_full_stop=False,
                        reason=(
                            f"VPA climax profit lock ({unrealized_pct * 100.0:.1f}%, "
                            f"rvol={bar_5m_rvol:.2f})"
                        ),
                    )

        if cfg.enable_vpa_anomaly_scratch:
            scratch_rvol_ok = (
                bar_5m_rvol is not None
                and math.isfinite(bar_5m_rvol)
                and bar_5m_rvol >= cfg.vpa_scratch_min_rvol
            )
            if (
                not position.t1_done
                and 0.0 < elapsed_rth_min <= cfg.vpa_scratch_max_elapsed_minutes + 1e-9
                and unrealized_pct <= cfg.vpa_scratch_min_loss_pct + 1e-9
                and scratch_rvol_ok
            ):
                if position.direction == "PUT":
                    opp_abs = (
                        bar_5m_open is not None
                        and spot_5m_close is not None
                        and spot_5m_close > bar_5m_open
                        and bar_5m_clv is not None
                        and math.isfinite(bar_5m_clv)
                        and bar_5m_clv >= 0.70
                        and (
                            (
                                bar_5m_lower_wick_ratio is not None
                                and math.isfinite(bar_5m_lower_wick_ratio)
                                and bar_5m_lower_wick_ratio >= 0.45
                            )
                            or (
                                prev_5m_rvol is not None
                                and math.isfinite(prev_5m_rvol)
                                and bar_5m_rvol is not None
                                and bar_5m_rvol > prev_5m_rvol
                            )
                        )
                    )
                else:
                    opp_abs = (
                        bar_5m_open is not None
                        and spot_5m_close is not None
                        and spot_5m_close < bar_5m_open
                        and bar_5m_clv is not None
                        and math.isfinite(bar_5m_clv)
                        and bar_5m_clv <= 0.30
                        and (
                            (
                                bar_5m_upper_wick_ratio is not None
                                and math.isfinite(bar_5m_upper_wick_ratio)
                                and bar_5m_upper_wick_ratio >= 0.45
                            )
                            or (
                                prev_5m_rvol is not None
                                and math.isfinite(prev_5m_rvol)
                                and bar_5m_rvol is not None
                                and bar_5m_rvol > prev_5m_rvol
                            )
                        )
                    )
                if opp_abs:
                    return StopDecision(
                        triggered=True,
                        layer="VPA_ANOMALY_SCRATCH",
                        exit_limit_price=mkt_limit,
                        is_full_stop=False,
                        reason=(
                            f"VPA anomaly scratch ({unrealized_pct * 100.0:.1f}%, "
                            f"elapsed={elapsed_rth_min:.1f}m, rvol={bar_5m_rvol:.2f})"
                        ),
                    )

    # EOD unlocked single-leg flatten (never shadows price stops).
    if (
        cfg.eod_unlocked_flatten_mode != "OFF"
        and ts_et.time() >= _parse_time_str(cfg.eod_unlocked_flatten_et)
        and not is_zero_risk_locked
        and position.short_strike is None
        and 0 <= remaining_trading_dte <= cfg.eod_unlocked_flatten_max_dte
    ):
        should_flatten = cfg.eod_unlocked_flatten_mode == "ALL" or (
            cfg.eod_unlocked_flatten_mode == "SELECTIVE"
            and (
                ts_et.weekday() == 4
                or elapsed_rth_min >= cfg.eod_unlocked_morning_hold_min
                or position.t1_done
            )
        )
        if should_flatten:
            return StopDecision(
                triggered=True,
                layer="EOD_UNLOCKED_FLATTEN",
                exit_limit_price=mkt_limit,
                is_full_stop=False,
                reason=(
                    f"EOD unlocked flatten ({cfg.eod_unlocked_flatten_mode}, "
                    f"DTE={remaining_trading_dte})"
                ),
            )

    # Layer 3: Time Stop (0-1 trading-session DTE, strictly RTH elapsed minutes).
    if 0 <= entry_trading_dte <= cfg.time_stop_max_dte:
        min_hold = (
            cfg.put_time_stop_minutes
            if position.direction == "PUT"
            else cfg.call_time_stop_minutes
        )
        min_mfe = (
            cfg.put_time_stop_mfe_min_pct
            if position.direction == "PUT"
            else cfg.call_time_stop_mfe_min_pct
        )
        if elapsed_rth_min >= min_hold and position.mfe_pct < min_mfe:
            return StopDecision(
                triggered=True,
                layer="TIME_STOP",
                exit_limit_price=max(0.01, round(0.5 * (current_bid + current_mark_mid), 4)),
                is_full_stop=False,
                reason=(
                    f"Time stop ({elapsed_rth_min:.1f}m >= {min_hold:.0f}m, "
                    f"MFE {position.mfe_pct * 100.0:.1f}% < {min_mfe * 100.0:.1f}%)"
                ),
            )

    # Tier intended_max_hold_minutes enforcement for unlocked positions.
    if (
        not is_zero_risk_locked
        and position.max_hold_minutes is not None
        and elapsed_rth_min >= float(position.max_hold_minutes)
    ):
        return StopDecision(
            triggered=True,
            layer="MAX_HOLD_FLATTEN",
            exit_limit_price=mkt_limit,
            is_full_stop=False,
            reason=(
                f"Max hold flatten ({elapsed_rth_min:.1f}m >= "
                f"{position.max_hold_minutes}m RTH)"
            ),
        )

    return StopDecision(
        triggered=False,
        layer="NONE",
        exit_limit_price=0.0,
        is_full_stop=False,
        reason="OK",
    )


def evaluate_profit_scaling(
    position: OpenOptionPosition,
    *,
    current_mark_mid: float,
    spot_price: float,
    config: RiskLimitsConfig | None = None,
) -> ScaleAction | None:
    """Evaluate Section 6.5 Tranche 1 (50% + BE) and Tranche 2 (30-40%) scale-outs."""
    cfg = config or RiskLimitsConfig()
    if position.remaining_contracts <= 0 or position.entry_fill_price <= 0.0:
        return None

    if position.entry_structure == "credit_spread":
        gain_pct = (position.entry_fill_price - current_mark_mid) / position.entry_fill_price
        if not position.t1_done and gain_pct >= cfg.credit_spread_profit_target_pct:
            return ScaleAction(
                tranche="T1",
                contracts_to_close=position.remaining_contracts,
                move_stop_to_breakeven=False,
                reason=(
                    f"Credit spread profit target ({position.remaining_contracts} cts, "
                    f"gain={gain_pct * 100.0:.1f}%)"
                ),
            )
        return None

    effective_mark = current_mark_mid + position.locked_short_credit_per_share
    gain_pct = (effective_mark - position.entry_fill_price) / position.entry_fill_price
    t1_gain = cfg.put_t1_gain_pct if position.direction == "PUT" else cfg.call_t1_gain_pct
    t2_gain = cfg.put_t2_gain_pct if position.direction == "PUT" else cfg.call_t2_gain_pct
    entry_trading_dte = (
        position.dte_trading_at_entry
        if position.dte_trading_at_entry is not None
        else trading_session_dte(
            to_et_timestamp(position.entry_timestamp_et).date(),
            position.expiration,
        )
    )
    is_multiday_debit_spread = (
        _effective_entry_structure(position) == "debit_spread"
        and entry_trading_dte >= cfg.multiday_spread_min_trading_dte
    )
    disable_spot_targets = is_multiday_debit_spread and cfg.disable_spot_t1_on_multiday_spreads

    t1_spot_hit = (
        False
        if disable_spot_targets
        else (
            spot_price <= position.t1_price
            if position.direction == "PUT"
            else spot_price >= position.t1_price
        )
    )
    if not position.t1_done and (gain_pct >= t1_gain or t1_spot_hit):
        if position.initial_contracts == 1 and cfg.single_contract_t1_trail_be:
            return ScaleAction(
                tranche="T1",
                contracts_to_close=0,
                move_stop_to_breakeven=True,
                reason=f"T1 breakeven trail (0 cts closed, gain={gain_pct * 100.0:.1f}%)",
            )
        if position.initial_contracts == 1:
            qty = position.remaining_contracts
        else:
            raw_qty = int(math.floor(position.initial_contracts * cfg.t1_scale_pct))
            qty = max(1, min(position.remaining_contracts, raw_qty))
        return ScaleAction(
            tranche="T1",
            contracts_to_close=qty,
            move_stop_to_breakeven=True,
            reason=f"T1 scale-out ({qty} cts, gain={gain_pct * 100.0:.1f}%)",
        )

    t2_spot_hit = (
        False
        if disable_spot_targets
        else (
            spot_price <= position.t2_price
            if position.direction == "PUT"
            else spot_price >= position.t2_price
        )
    )
    if position.t1_done and not position.t2_done and position.remaining_contracts >= 2 and (
        gain_pct >= t2_gain or t2_spot_hit
    ):
        desired = max(1, int(round(position.initial_contracts * cfg.t2_scale_pct)))
        qty = min(position.remaining_contracts - 1, desired)
        if qty >= 1:
            return ScaleAction(
                tranche="T2",
                contracts_to_close=qty,
                move_stop_to_breakeven=True,
                reason=f"T2 scale-out ({qty} cts, gain={gain_pct * 100.0:.1f}%)",
            )
    return None


def evaluate_free_spread_runner_lock(
    position: OpenOptionPosition,
    *,
    current_long_mark: float,
    chain: OptionChainSnapshot,
    config: RiskLimitsConfig | None = None,
) -> RunnerLockOrder | None:
    """Convert remaining runner into a zero-risk spread when outer short bid >= entry fill."""
    cfg = config or RiskLimitsConfig()
    if (
        position.runner_lock_active
        or position.short_strike is not None
        or position.remaining_contracts < 1
        or position.entry_fill_price <= 0.0
    ):
        return None

    gain_pct = (current_long_mark - position.entry_fill_price) / position.entry_fill_price
    req_gain = (
        cfg.runner_lock_put_gain_pct
        if position.direction == "PUT"
        else cfg.runner_lock_call_gain_pct
    )
    if gain_pct < req_gain:
        return None

    candidates: list[OptionContract] = []
    for c in chain.contracts:
        if c.expiration != position.expiration or c.right != position.right:
            continue
        width = (
            position.long_strike - c.strike
            if position.right == "P"
            else c.strike - position.long_strike
        )
        if not (cfg.runner_lock_min_width <= width <= cfg.runner_lock_max_width):
            continue
        if not (math.isfinite(c.bid) and math.isfinite(c.ask) and math.isfinite(c.mid)):
            continue
        if c.bid <= 0.0 or c.ask < c.bid or c.mid <= 0.0:
            continue
        if c.open_interest < cfg.runner_lock_min_open_interest:
            continue
        if c.spread > cfg.runner_lock_max_spread_dollars:
            continue
        if (c.spread / c.mid) > cfg.runner_lock_max_spread_pct_of_mid:
            continue
        if c.bid >= position.entry_fill_price:
            candidates.append(c)

    if not candidates:
        return None

    best_short = max(candidates, key=lambda c: (c.bid, -abs(c.strike - position.long_strike)))
    net_basis = position.entry_fill_price - best_short.bid
    return RunnerLockOrder(
        action="SELL_TO_OPEN",
        underlying=position.symbol,
        expiration=position.expiration,
        right=position.right,
        long_strike=position.long_strike,
        short_strike=best_short.strike,
        contracts=position.remaining_contracts,
        short_leg_bid=best_short.bid,
        original_entry_fill_price=position.entry_fill_price,
        net_locked_cost_basis=net_basis,
    )
