"""Zero-lookahead RTH Open reversal engine, feature cache, and conservative intrabar simulator."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from rth_backtest._rust_bridge import get_rust_core
from rth_backtest.analytics import (
    VWAP_MODES,
    PortfolioConfig,
    PortfolioResult,
    RejectedTradeRecord,
    TradeRecord,
    VwapMode,
    compute_portfolio_analytics,
)
from rth_backtest.bar_store import (
    ET_TZ,
    INTRADAY_TIMEFRAME_MINUTES,
    clean_ohlcv_bars,
)
from rth_backtest.options.chain_store import OptionChainPort
from rth_backtest.options.execution import (
    OptionsConfig,
    build_default_chain_port,
    simulate_options_position,
)
from rth_backtest.options.pricing import compute_causal_daily_hv

EngineTimeframe = Literal["1m", "5m", "15m"]
ENGINE_TIMEFRAMES: tuple[EngineTimeframe, ...] = ("1m", "5m", "15m")
FeatureKey = tuple[int, int, int, int, EngineTimeframe, int, int]

_HHMM_TABLE: tuple[str, ...] = tuple(f"{m // 60:02d}:{m % 60:02d}" for m in range(1440))
_ORD_ISO_CACHE: dict[int, str] = {}


def _ord_to_iso(ord_val: int) -> str:
    cached = _ORD_ISO_CACHE.get(ord_val)
    if cached is not None:
        return cached
    iso = date.fromordinal(ord_val).isoformat()
    _ORD_ISO_CACHE[ord_val] = iso
    return iso


@dataclass(frozen=True)
class StrategyConfig:
    """JSON-serializable configuration for signal generation, friction, and trade management."""

    atr_period: int = 14
    rvol_lookback_days: int = 20
    rvol_min_periods: int = 5
    ema_period: int = 9
    timeframe: EngineTimeframe = "5m"
    trigger_start_time: str = "09:35"
    trigger_end_time: str = "10:55"
    eod_flatten_time: str = "15:50"
    min_disp_atr: float = 0.25
    max_disp_atr: float = 0.80
    min_session_rvol: float = 1.50
    min_bar_rvol: float = 1.25
    vwap_mode: VwapMode = "strict_confluence"
    min_vwap_clearance_atr: float = 0.15
    stop_buffer_atr: float = 0.05
    max_stop_atr: float = 0.50
    scale1_r: float = 1.5
    scale1_pct: float = 0.50
    scale2_r: float = 2.5
    scale2_pct: float = 0.25
    time_stop_minutes: int = 30
    time_stop_bars: int | None = None
    time_stop_min_mfe_r: float = 0.50
    dollar_risk: float = 100.0
    max_bar_vol_pct: float = 0.01
    slippage_bps: float = 3.0
    slippage_atr_mult: float = 0.005
    stop_slippage_mult: float = 1.5
    commission_per_share: float = 0.005
    limit_trade_through: float = 0.01
    conservative_same_bar_be: bool = True
    options: OptionsConfig = field(default_factory=OptionsConfig)

    def __post_init__(self) -> None:
        if self.timeframe not in ENGINE_TIMEFRAMES:
            raise ValueError(
                f"Engine timeframe must be one of {ENGINE_TIMEFRAMES}, got '{self.timeframe}'"
            )
        if self.vwap_mode not in VWAP_MODES:
            raise ValueError(
                f"vwap_mode must be one of {VWAP_MODES}, got '{self.vwap_mode}'"
            )
        for name, val in (
            ("atr_period", self.atr_period),
            ("rvol_lookback_days", self.rvol_lookback_days),
            ("rvol_min_periods", self.rvol_min_periods),
            ("ema_period", self.ema_period),
            ("time_stop_minutes", self.time_stop_minutes),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
        if self.rvol_min_periods > self.rvol_lookback_days:
            raise ValueError(
                f"rvol_min_periods ({self.rvol_min_periods}) must be <= "
                f"rvol_lookback_days ({self.rvol_lookback_days})"
            )
        if self.time_stop_bars is not None and (
            isinstance(self.time_stop_bars, bool)
            or not isinstance(self.time_stop_bars, int)
            or self.time_stop_bars <= 0
        ):
            raise ValueError("time_stop_bars must be a positive integer when provided")
        for name, fval in (
            ("min_disp_atr", self.min_disp_atr),
            ("max_disp_atr", self.max_disp_atr),
            ("min_session_rvol", self.min_session_rvol),
            ("min_bar_rvol", self.min_bar_rvol),
            ("min_vwap_clearance_atr", self.min_vwap_clearance_atr),
            ("stop_buffer_atr", self.stop_buffer_atr),
            ("max_stop_atr", self.max_stop_atr),
            ("scale1_r", self.scale1_r),
            ("scale1_pct", self.scale1_pct),
            ("scale2_r", self.scale2_r),
            ("scale2_pct", self.scale2_pct),
            ("time_stop_min_mfe_r", self.time_stop_min_mfe_r),
            ("dollar_risk", self.dollar_risk),
            ("max_bar_vol_pct", self.max_bar_vol_pct),
            ("slippage_bps", self.slippage_bps),
            ("slippage_atr_mult", self.slippage_atr_mult),
            ("stop_slippage_mult", self.stop_slippage_mult),
            ("commission_per_share", self.commission_per_share),
            ("limit_trade_through", self.limit_trade_through),
        ):
            if (
                isinstance(fval, bool)
                or not isinstance(fval, (int, float))
                or not math.isfinite(fval)
            ):
                raise ValueError(f"{name} must be finite, got {fval!r}")
        if (
            self.dollar_risk < 0.0
            or self.max_bar_vol_pct < 0.0
            or self.slippage_bps < 0.0
            or self.slippage_atr_mult < 0.0
            or self.stop_slippage_mult < 0.0
            or self.commission_per_share < 0.0
            or self.limit_trade_through < 0.0
            or self.scale1_pct < 0.0
            or self.scale2_pct < 0.0
        ):
            raise ValueError("risk/sizing/cost/scale_pct parameters must be >= 0")
        if self.scale1_r <= 0.0 or self.scale2_r <= 0.0 or self.max_stop_atr <= 0.0:
            raise ValueError("scale1_r, scale2_r, and max_stop_atr must be > 0")
        if self.min_disp_atr > self.max_disp_atr:
            raise ValueError(
                f"min_disp_atr ({self.min_disp_atr}) must be <= max_disp_atr ({self.max_disp_atr})"
            )

    @property
    def bar_minutes(self) -> int:
        """Return bar duration in minutes for ``self.timeframe``."""
        return INTRADAY_TIMEFRAME_MINUTES[self.timeframe]

    @property
    def bar_timedelta(self) -> pd.Timedelta:
        """Return bar duration as a ``pandas.Timedelta``."""
        return cast(pd.Timedelta, pd.Timedelta(minutes=self.bar_minutes))

    @property
    def effective_time_stop_bars(self) -> int:
        """Resolve bar threshold from explicit ``time_stop_bars`` or ``time_stop_minutes``."""
        if self.time_stop_bars is not None:
            return self.time_stop_bars
        return max(1, math.ceil(self.time_stop_minutes / self.bar_minutes))

    @property
    def feature_key(self) -> FeatureKey:
        """Cache key identifying all parameters that affect ``prepare_features()``."""
        return (
            self.atr_period,
            self.rvol_lookback_days,
            self.rvol_min_periods,
            self.ema_period,
            self.timeframe,
            self.options.hv_window_days,
            self.options.hv_min_periods,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StrategyConfig:
        """Construct ``StrategyConfig`` from a dictionary, using defaults for omitted keys."""
        valid_fields = {f.name for f in fields(cls)}
        filtered: dict[str, Any] = {k: v for k, v in data.items() if k in valid_fields}
        raw_opt = filtered.get("options")
        if isinstance(raw_opt, Mapping):
            filtered["options"] = OptionsConfig.from_dict(raw_opt)
        return cls(**filtered)

    def to_json(self) -> str:
        """Serialize configuration to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, payload: str) -> StrategyConfig:
        """Deserialize configuration from a JSON string."""
        return cls.from_dict(json.loads(payload))

    @classmethod
    def from_json_file(cls, path: Path) -> StrategyConfig:
        """Load ``StrategyConfig`` from a JSON file path."""
        return cls.from_json(Path(path).read_text(encoding="utf-8-sig"))


@dataclass(frozen=True)
class _SessionView:
    """Per-session contiguous NumPy view extracted once per trading session."""

    session_date: str
    atr14: float
    rth_open: float
    causal_hv: float
    timestamps: list[pd.Timestamp]
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    volumes: np.ndarray
    avg_bar_vols_tod: np.ndarray
    vwaps: np.ndarray
    sess_rvols: np.ndarray
    bar_rvols: np.ndarray
    emas: np.ndarray
    bar_times: np.ndarray


@dataclass(frozen=True)
class _EntrySetup:
    """Validated candidate entry parameters passed to the intrabar simulator."""

    symbol: str
    direction: Literal["long", "short"]
    trigger_time: pd.Timestamp
    entry_idx: int
    stop_price: float
    risk_per_share: float
    session_rvol: float
    bar_rvol: float
    vwap_dist_atr: float
    disp_atr: float
    shares: int
    risk_shares: int
    max_vol_shares: int


def compute_slippage_per_share(
    price: float,
    atr14: float,
    cfg: StrategyConfig,
    *,
    is_stop: bool = False,
) -> float:
    """Compute volatility-scaled per-share slippage (bps floor + ATR floor)."""
    bps_slip = abs(price) * (cfg.slippage_bps / 10_000.0)
    atr_slip = cfg.slippage_atr_mult * max(atr14, 0.0)
    base = max(bps_slip, atr_slip)
    return base * (cfg.stop_slippage_mult if is_stop else 1.0)


def prepare_features(df: pd.DataFrame, cfg: StrategyConfig | None = None) -> pd.DataFrame:
    """Compute strictly zero-lookahead daily ATR, RTH VWAP, TOD RVOLs, and causal EMA."""
    cfg = cfg or StrategyConfig()
    feat = clean_ohlcv_bars(df, timeframe=cfg.timeframe, rth_only=True, tz=ET_TZ)
    if feat.empty:
        return feat

    et_idx = pd.DatetimeIndex(feat.index)
    core = get_rust_core()
    if core is not None:
        ts_ns = np.ascontiguousarray(et_idx.tz_convert("UTC").as_unit("ns").asi8, dtype=np.int64)
        opens = np.ascontiguousarray(feat["open"].to_numpy(dtype=np.float64))
        highs = np.ascontiguousarray(feat["high"].to_numpy(dtype=np.float64))
        lows = np.ascontiguousarray(feat["low"].to_numpy(dtype=np.float64))
        closes = np.ascontiguousarray(feat["close"].to_numpy(dtype=np.float64))
        vols = np.ascontiguousarray(feat["volume"].to_numpy(dtype=np.float64))
        (
            date_ords,
            bar_mins,
            atr14_l,
            rth_open_l,
            cum_vol_l,
            vwap_l,
            avg_cum_l,
            sess_rvol_l,
            avg_bar_l,
            bar_rvol_l,
            ema_l,
            hv_l,
            valid_u8,
        ) = core.prepare_equities_features_fast(
            ts_ns,
            opens,
            highs,
            lows,
            closes,
            vols,
            cfg.atr_period,
            cfg.rvol_lookback_days,
            cfg.rvol_min_periods,
            cfg.ema_period,
            cfg.options.hv_window_days,
            cfg.options.hv_min_periods,
            252,
            0.05,
            3.00,
        )
        feat["session_date"] = [_ord_to_iso(d) for d in date_ords]
        feat["bar_time"] = [_HHMM_TABLE[m] for m in bar_mins]
        feat["atr14"] = np.asarray(atr14_l, dtype=np.float64)
        feat["rth_open"] = np.asarray(rth_open_l, dtype=np.float64)
        feat["cum_vol"] = np.asarray(cum_vol_l, dtype=np.float64)
        feat["vwap"] = np.asarray(vwap_l, dtype=np.float64)
        feat["avg_cum_vol_tod"] = np.asarray(avg_cum_l, dtype=np.float64)
        feat["session_rvol"] = np.asarray(sess_rvol_l, dtype=np.float64)
        feat["avg_bar_vol_tod"] = np.asarray(avg_bar_l, dtype=np.float64)
        feat["bar_rvol"] = np.asarray(bar_rvol_l, dtype=np.float64)
        feat["ema_runner"] = np.asarray(ema_l, dtype=np.float64)
        feat["causal_hv"] = np.asarray(hv_l, dtype=np.float64)
        feat["valid_session"] = np.frombuffer(valid_u8, dtype=np.uint8).astype(bool)
        return feat

    feat["session_date"] = et_idx.strftime("%Y-%m-%d")
    feat["bar_time"] = et_idx.strftime("%H:%M")

    # Daily RTH High/Low/Close -> True Range (with overnight gap) -> Wilder RMA ATR shifted +1d.
    daily = feat.groupby("session_date", sort=True).agg(
        daily_high=("high", "max"),
        daily_low=("low", "min"),
        daily_close=("close", "last"),
    )
    prev_close = daily["daily_close"].shift(1)
    tr = pd.concat(
        [
            daily["daily_high"] - daily["daily_low"],
            (daily["daily_high"] - prev_close).abs(),
            (daily["daily_low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    daily_atr = tr.ewm(
        alpha=1.0 / cfg.atr_period,
        adjust=False,
        min_periods=cfg.atr_period,
    ).mean()
    prior_atr_vals = daily_atr.shift(1).to_numpy(dtype=float)
    prior_atr_map: dict[str, float] = {
        str(k): float(v) for k, v in zip(daily_atr.index, prior_atr_vals, strict=True)
    }
    feat["atr14"] = feat["session_date"].map(lambda d: prior_atr_map.get(str(d), np.nan))

    # Session 09:30 RTH open mapped to all bars of that session.
    open_bars = feat.loc[feat["bar_time"] == "09:30", ["session_date", "open"]]
    open_dedup = open_bars.drop_duplicates("session_date").set_index("session_date")["open"]
    rth_open_map: dict[str, float] = {str(k): float(v) for k, v in open_dedup.items()}
    feat["rth_open"] = feat["session_date"].map(lambda d: rth_open_map.get(str(d), np.nan))

    # Intraday RTH VWAP reset daily at 09:30 ET.
    typical_price = (feat["high"] + feat["low"] + feat["close"]) / 3.0
    tp_vol = typical_price * feat["volume"]
    feat["cum_vol"] = feat.groupby("session_date", sort=False)["volume"].cumsum()
    cum_tp_vol = tp_vol.groupby(feat["session_date"], sort=False).cumsum()
    feat["vwap"] = cum_tp_vol / feat["cum_vol"].replace(0.0, np.nan)

    # Time-of-day normalized session_rvol and bar_rvol (shifted by 1 session at same bar_time).
    feat["avg_cum_vol_tod"] = feat.groupby("bar_time", sort=False)["cum_vol"].transform(
        lambda s: s.shift(1)
        .rolling(cfg.rvol_lookback_days, min_periods=cfg.rvol_min_periods)
        .mean()
    )
    feat["session_rvol"] = feat["cum_vol"] / feat["avg_cum_vol_tod"].replace(0.0, np.nan)

    feat["avg_bar_vol_tod"] = feat.groupby("bar_time", sort=False)["volume"].transform(
        lambda s: s.shift(1)
        .rolling(cfg.rvol_lookback_days, min_periods=cfg.rvol_min_periods)
        .mean()
    )
    feat["bar_rvol"] = feat["volume"] / feat["avg_bar_vol_tod"].replace(0.0, np.nan)

    # Causal intraday EMA on RTH closes.
    feat["ema_runner"] = feat["close"].ewm(span=cfg.ema_period, adjust=False).mean()

    # Strictly causal shift(1) daily Yang-Zhang realized volatility for options pricing.
    causal_hv_series = compute_causal_daily_hv(
        feat,
        window=cfg.options.hv_window_days,
        min_periods=cfg.options.hv_min_periods,
    )
    causal_hv_map: dict[str, float] = {
        str(k): float(v) for k, v in causal_hv_series.items()
    }
    feat["causal_hv"] = feat["session_date"].map(lambda d: causal_hv_map.get(str(d), np.nan))

    feat["valid_session"] = feat["atr14"].notna() & feat["rth_open"].notna()
    return feat


def validate_session_date_bounds(
    start_date: str | None,
    end_date: str | None,
) -> tuple[str | None, str | None]:
    """Validate optional ISO ``YYYY-MM-DD`` bounds and enforce ``start_date <= end_date``."""

    def _norm(value: str | None, label: str) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError(f"{label} must be a YYYY-MM-DD string or None")
        s = value.strip()
        if len(s) != 10:
            raise ValueError(f"{label} must be formatted as YYYY-MM-DD, got '{value}'")
        norm = date.fromisoformat(s).isoformat()
        if norm != s:
            raise ValueError(f"{label} must be formatted as YYYY-MM-DD, got '{value}'")
        return norm

    s_norm = _norm(start_date, "start_date")
    e_norm = _norm(end_date, "end_date")
    if s_norm is not None and e_norm is not None and s_norm > e_norm:
        raise ValueError(f"start_date must be <= end_date (got {s_norm} > {e_norm})")
    return s_norm, e_norm


def get_valid_session_dates(universe: Mapping[str, pd.DataFrame]) -> list[str]:
    """Return sorted union of all valid post-warmup trading dates across the universe."""
    dates: set[str] = set()
    for feat in universe.values():
        if feat.empty or "valid_session" not in feat.columns:
            continue
        valid_dates = feat.loc[feat["valid_session"], "session_date"].unique()
        dates.update(str(d) for d in valid_dates)
    return sorted(dates)


def _passes_vwap_filter(
    direction: Literal["long", "short"],
    close_px: float,
    vwap_px: float,
    atr14: float,
    cfg: StrategyConfig,
) -> bool:
    """Evaluate VWAP confluence / clearance filter according to ``cfg.vwap_mode``."""
    if cfg.vwap_mode == "off":
        return True
    if not np.isfinite(vwap_px) or atr14 <= 0:
        return False
    if direction == "long":
        if close_px >= vwap_px:
            return True
        if cfg.vwap_mode == "strict_confluence":
            return False
        return ((vwap_px - close_px) / atr14) >= cfg.min_vwap_clearance_atr

    if close_px <= vwap_px:
        return True
    if cfg.vwap_mode == "strict_confluence":
        return False
    return ((close_px - vwap_px) / atr14) >= cfg.min_vwap_clearance_atr


def _build_session_view(session_date: str, session_bars: pd.DataFrame) -> _SessionView | None:
    """Extract contiguous NumPy arrays once per valid session day."""
    if session_bars.empty or not bool(session_bars["valid_session"].iloc[0]):
        return None
    atr14 = float(session_bars["atr14"].iloc[0])
    rth_open = float(session_bars["rth_open"].iloc[0])
    if not np.isfinite(atr14) or atr14 <= 0 or not np.isfinite(rth_open) or rth_open <= 0:
        return None

    causal_hv = (
        float(session_bars["causal_hv"].iloc[0])
        if "causal_hv" in session_bars.columns
        else float("nan")
    )

    return _SessionView(
        session_date=session_date,
        atr14=atr14,
        rth_open=rth_open,
        causal_hv=causal_hv,
        timestamps=[cast(pd.Timestamp, pd.Timestamp(ts)) for ts in session_bars.index],
        opens=session_bars["open"].to_numpy(dtype=float),
        highs=session_bars["high"].to_numpy(dtype=float),
        lows=session_bars["low"].to_numpy(dtype=float),
        closes=session_bars["close"].to_numpy(dtype=float),
        volumes=session_bars["volume"].to_numpy(dtype=float),
        avg_bar_vols_tod=session_bars["avg_bar_vol_tod"].to_numpy(dtype=float),
        vwaps=session_bars["vwap"].to_numpy(dtype=float),
        sess_rvols=session_bars["session_rvol"].to_numpy(dtype=float),
        bar_rvols=session_bars["bar_rvol"].to_numpy(dtype=float),
        emas=session_bars["ema_runner"].to_numpy(dtype=float),
        bar_times=session_bars["bar_time"].to_numpy(),
    )


def _simulate_position(
    session: _SessionView,
    setup: _EntrySetup,
    cfg: StrategyConfig,
) -> TradeRecord:
    """Simulate conservative intrabar execution, scaling, stops, and EOD flatten."""
    is_long = setup.direction == "long"
    bar_delta = cfg.bar_timedelta
    time_stop_bars = cfg.effective_time_stop_bars

    entry_time = session.timestamps[setup.entry_idx]
    entry_price = float(session.opens[setup.entry_idx])
    entry_slip = compute_slippage_per_share(entry_price, session.atr14, cfg, is_stop=False)
    entry_fill = entry_price + entry_slip if is_long else entry_price - entry_slip

    target_1 = (
        entry_price + cfg.scale1_r * setup.risk_per_share
        if is_long
        else entry_price - cfg.scale1_r * setup.risk_per_share
    )
    target_2 = (
        entry_price + cfg.scale2_r * setup.risk_per_share
        if is_long
        else entry_price - cfg.scale2_r * setup.risk_per_share
    )

    remaining = setup.shares
    active_stop = setup.stop_price
    scale1_hit = False
    scale2_hit = False
    gross_pnl = 0.0
    total_commission = setup.shares * cfg.commission_per_share
    mfe_r = 0.0
    mae_r = 0.0
    bars_held = 0
    exit_time = cast(pd.Timestamp, entry_time + bar_delta)
    exit_reason = "eod_flatten"

    def _close_tranche(qty: int, fill_px: float) -> None:
        nonlocal remaining, gross_pnl, total_commission
        if qty <= 0:
            return
        pnl = (fill_px - entry_fill) * qty if is_long else (entry_fill - fill_px) * qty
        gross_pnl += pnl
        total_commission += qty * cfg.commission_per_share
        remaining -= qty

    def _settle_exit(
        reference_px: float,
        bar_end_ts: pd.Timestamp,
        reason: str,
        *,
        is_stop: bool,
    ) -> None:
        nonlocal exit_time, exit_reason
        slip = compute_slippage_per_share(reference_px, session.atr14, cfg, is_stop=is_stop)
        fill_px = reference_px - slip if is_long else reference_px + slip
        _close_tranche(remaining, fill_px)
        exit_time = bar_end_ts
        exit_reason = reason

    last_idx = len(session.timestamps) - 1
    for k in range(setup.entry_idx, len(session.timestamps)):
        bars_held += 1
        b_open = float(session.opens[k])
        b_high = float(session.highs[k])
        b_low = float(session.lows[k])
        b_close = float(session.closes[k])
        b_ema = float(session.emas[k])
        b_time = str(session.bar_times[k])
        bar_end_ts = cast(pd.Timestamp, session.timestamps[k] + bar_delta)

        fav_excursion = (b_high - entry_price) if is_long else (entry_price - b_low)
        adv_excursion = (entry_price - b_low) if is_long else (b_high - entry_price)
        mfe_r = max(mfe_r, fav_excursion / setup.risk_per_share)
        mae_r = max(mae_r, adv_excursion / setup.risk_per_share)

        # 1. Active stop-loss evaluated first on every bar (with gap handling).
        stop_triggered = (b_low <= active_stop) if is_long else (b_high >= active_stop)
        if stop_triggered:
            trigger_px = min(b_open, active_stop) if is_long else max(b_open, active_stop)
            _settle_exit(
                trigger_px,
                bar_end_ts,
                "be_stop" if scale1_hit else "initial_stop",
                is_stop=True,
            )
            break

        # 2. Scale 1 at 1.5R (trade-through required) + move stop to breakeven.
        if not scale1_hit:
            hit_s1 = (
                b_high >= target_1 + cfg.limit_trade_through - 1e-9
                if is_long
                else b_low <= target_1 - cfg.limit_trade_through + 1e-9
            )
            if hit_s1:
                qty1 = min(remaining, max(1, int(round(setup.shares * cfg.scale1_pct))))
                _close_tranche(qty1, target_1)
                scale1_hit = True
                active_stop = entry_price
                if remaining <= 0:
                    exit_time = bar_end_ts
                    exit_reason = "scale1_full"
                    break

                if cfg.conservative_same_bar_be:
                    if k == setup.entry_idx:
                        be_breach = (b_low < active_stop) if is_long else (b_high > active_stop)
                    else:
                        be_breach = (b_low <= active_stop) if is_long else (b_high >= active_stop)
                    if be_breach:
                        _settle_exit(active_stop, bar_end_ts, "same_bar_be_stop", is_stop=True)
                        break

        # 3. Scale 2 at 2.5R (trade-through required) -> activate EMA runner trail.
        if scale1_hit and not scale2_hit and remaining > 0:
            hit_s2 = (
                b_high >= target_2 + cfg.limit_trade_through - 1e-9
                if is_long
                else b_low <= target_2 - cfg.limit_trade_through + 1e-9
            )
            if hit_s2:
                qty2 = min(remaining, max(1, int(round(setup.shares * cfg.scale2_pct))))
                _close_tranche(qty2, target_2)
                scale2_hit = True
                if remaining <= 0:
                    exit_time = bar_end_ts
                    exit_reason = "scale2_full"
                    break

        # 4. Time Stop (30 minutes elapsed, Scale 1 not hit, MFE < 0.50R).
        if (
            bars_held == time_stop_bars
            and not scale1_hit
            and mfe_r < cfg.time_stop_min_mfe_r
            and remaining > 0
        ):
            _settle_exit(b_close, bar_end_ts, "time_stop", is_stop=False)
            break

        # 5. Runner 9-EMA close trail once Scale 2 completes.
        if scale2_hit and remaining > 0 and np.isfinite(b_ema):
            ema_breach = (b_close < b_ema) if is_long else (b_close > b_ema)
            if ema_breach:
                _settle_exit(b_close, bar_end_ts, "ema_trail", is_stop=False)
                break

        # 6. Hard EOD flatten at 15:50 ET (or final session bar).
        if (b_time >= cfg.eod_flatten_time or k == last_idx) and remaining > 0:
            _settle_exit(b_close, bar_end_ts, "eod_flatten", is_stop=False)
            break

    actual_dollar_risk = setup.shares * setup.risk_per_share
    net_pnl = gross_pnl - total_commission
    r_multiple = net_pnl / actual_dollar_risk if actual_dollar_risk > 0 else 0.0

    return TradeRecord(
        symbol=setup.symbol,
        direction=setup.direction,
        session_date=session.session_date,
        trigger_time=setup.trigger_time,
        entry_time=entry_time,
        exit_time=exit_time,
        entry_price=entry_price,
        entry_fill_price=entry_fill,
        stop_price=setup.stop_price,
        risk_per_share=setup.risk_per_share,
        atr14=session.atr14,
        session_rvol=setup.session_rvol,
        bar_rvol=setup.bar_rvol,
        vwap_dist_atr=setup.vwap_dist_atr,
        disp_atr=setup.disp_atr,
        shares=setup.shares,
        risk_shares=setup.risk_shares,
        max_vol_shares=setup.max_vol_shares,
        volume_capped=setup.max_vol_shares < setup.risk_shares,
        planned_dollar_risk=cfg.dollar_risk,
        actual_dollar_risk=actual_dollar_risk,
        gross_pnl=gross_pnl,
        commission=total_commission,
        net_pnl=net_pnl,
        r_multiple=r_multiple,
        mfe_r=mfe_r,
        mae_r=mae_r,
        bars_held=bars_held,
        scale1_hit=scale1_hit,
        scale2_hit=scale2_hit,
        exit_reason=exit_reason,
        entry_notional=setup.shares * entry_price,
    )


def run_ticker_backtest(
    symbol: str,
    df: pd.DataFrame,
    cfg: StrategyConfig | None = None,
    *,
    precomputed_df: pd.DataFrame | None = None,
    chain_port: OptionChainPort | None = None,
    max_notional: float | None = None,
) -> list[TradeRecord]:
    """Generate candidate reversal trades for a single ticker."""
    cfg = cfg or StrategyConfig()
    feat = precomputed_df if precomputed_df is not None else prepare_features(df, cfg)
    if feat.empty:
        return []

    core = get_rust_core() if cfg.options.instrument == "equity" else None
    if core is not None:
        raw_idx = pd.DatetimeIndex(feat.index)
        et_idx = raw_idx.tz_localize(ET_TZ) if raw_idx.tz is None else raw_idx.tz_convert(ET_TZ)
        idx_unit = cast(Literal["s", "ms", "us", "ns"], et_idx.unit)
        ts_ns = np.ascontiguousarray(et_idx.tz_convert("UTC").as_unit("ns").asi8, dtype=np.int64)
        opens = np.ascontiguousarray(feat["open"].to_numpy(dtype=np.float64))
        highs = np.ascontiguousarray(feat["high"].to_numpy(dtype=np.float64))
        lows = np.ascontiguousarray(feat["low"].to_numpy(dtype=np.float64))
        closes = np.ascontiguousarray(feat["close"].to_numpy(dtype=np.float64))
        vols = np.ascontiguousarray(feat["volume"].to_numpy(dtype=np.float64))
        atr14_arr = np.ascontiguousarray(feat["atr14"].to_numpy(dtype=np.float64))
        rth_open_arr = np.ascontiguousarray(feat["rth_open"].to_numpy(dtype=np.float64))
        vwaps = np.ascontiguousarray(feat["vwap"].to_numpy(dtype=np.float64))
        avg_bar_vols_tod = np.ascontiguousarray(feat["avg_bar_vol_tod"].to_numpy(dtype=np.float64))
        sess_rvols = np.ascontiguousarray(feat["session_rvol"].to_numpy(dtype=np.float64))
        bar_rvols = np.ascontiguousarray(feat["bar_rvol"].to_numpy(dtype=np.float64))
        emas = np.ascontiguousarray(feat["ema_runner"].to_numpy(dtype=np.float64))
        valid_u8 = np.ascontiguousarray(
            feat["valid_session"].to_numpy(dtype=np.uint8), dtype=np.uint8
        )
        raw_trades = core.simulate_equities_ticker_fast(
            ts_ns,
            opens,
            highs,
            lows,
            closes,
            vols,
            atr14_arr,
            rth_open_arr,
            vwaps,
            avg_bar_vols_tod,
            sess_rvols,
            bar_rvols,
            emas,
            valid_u8,
            cfg.bar_minutes,
            cfg.trigger_start_time,
            cfg.trigger_end_time,
            cfg.eod_flatten_time,
            cfg.min_disp_atr,
            cfg.max_disp_atr,
            cfg.min_session_rvol,
            cfg.min_bar_rvol,
            cfg.vwap_mode,
            cfg.min_vwap_clearance_atr,
            cfg.stop_buffer_atr,
            cfg.max_stop_atr,
            cfg.scale1_r,
            cfg.scale1_pct,
            cfg.scale2_r,
            cfg.scale2_pct,
            cfg.effective_time_stop_bars,
            cfg.time_stop_min_mfe_r,
            cfg.dollar_risk,
            cfg.max_bar_vol_pct,
            cfg.slippage_bps,
            cfg.slippage_atr_mult,
            cfg.stop_slippage_mult,
            cfg.commission_per_share,
            cfg.limit_trade_through,
            cfg.conservative_same_bar_be,
        )
        return [
            TradeRecord(
                symbol=symbol,
                direction="long" if r[0] else "short",
                session_date=_ord_to_iso(r[1]),
                trigger_time=cast(
                    pd.Timestamp,
                    pd.Timestamp(r[2], unit="ns", tz="UTC").tz_convert(ET_TZ).as_unit(idx_unit),
                ),
                entry_time=cast(
                    pd.Timestamp,
                    pd.Timestamp(r[3], unit="ns", tz="UTC").tz_convert(ET_TZ).as_unit(idx_unit),
                ),
                exit_time=cast(
                    pd.Timestamp,
                    pd.Timestamp(r[4], unit="ns", tz="UTC").tz_convert(ET_TZ).as_unit(idx_unit),
                ),
                entry_price=r[5],
                entry_fill_price=r[6],
                stop_price=r[7],
                risk_per_share=r[8],
                atr14=r[9],
                session_rvol=r[10],
                bar_rvol=r[11],
                vwap_dist_atr=r[12],
                disp_atr=r[13],
                shares=r[14],
                risk_shares=r[15],
                max_vol_shares=r[16],
                volume_capped=r[17],
                planned_dollar_risk=r[18],
                actual_dollar_risk=r[19],
                gross_pnl=r[20],
                commission=r[21],
                net_pnl=r[22],
                r_multiple=r[23],
                mfe_r=r[24],
                mae_r=r[25],
                bars_held=r[26],
                scale1_hit=r[27],
                scale2_hit=r[28],
                exit_reason=r[29],
                entry_notional=r[30],
            )
            for r in raw_trades
        ]

    resolved_chain_port: OptionChainPort | None = (
        chain_port
        if chain_port is not None
        else (
            build_default_chain_port(cfg.options)
            if cfg.options.instrument != "equity"
            else None
        )
    )

    trades: list[TradeRecord] = []
    for session_date_key, session_bars in feat.groupby("session_date", sort=True):
        session = _build_session_view(str(session_date_key), session_bars)
        if session is None:
            continue

        session_high = float(session.highs[0])
        session_low = float(session.lows[0])
        attempted_long = False
        attempted_short = False

        n_bars = len(session.timestamps)
        for i in range(1, n_bars - 1):
            b_high = float(session.highs[i])
            b_low = float(session.lows[i])
            b_close = float(session.closes[i])
            prev_close = float(session.closes[i - 1])
            b_time = str(session.bar_times[i])

            session_high = max(session_high, b_high)
            session_low = min(session_low, b_low)

            if b_time < cfg.trigger_start_time or b_time > cfg.trigger_end_time:
                continue

            next_time = str(session.bar_times[i + 1])
            if next_time >= cfg.eod_flatten_time:
                continue

            b_sess_rvol = float(session.sess_rvols[i])
            b_bar_rvol = float(session.bar_rvols[i])
            b_vwap = float(session.vwaps[i])

            candidates: list[Literal["long", "short"]] = []
            if (
                not attempted_long
                and prev_close <= session.rth_open < b_close
                and session_low < session.rth_open
            ):
                candidates.append("long")
            if (
                not attempted_short
                and prev_close >= session.rth_open > b_close
                and session_high > session.rth_open
            ):
                candidates.append("short")

            for direction in candidates:
                is_long = direction == "long"
                disp_atr = (
                    (session.rth_open - session_low) / session.atr14
                    if is_long
                    else (session_high - session.rth_open) / session.atr14
                )
                if not (cfg.min_disp_atr <= disp_atr <= cfg.max_disp_atr):
                    continue
                if not np.isfinite(b_sess_rvol) or b_sess_rvol < cfg.min_session_rvol:
                    continue
                if not np.isfinite(b_bar_rvol) or b_bar_rvol < cfg.min_bar_rvol:
                    continue
                if not _passes_vwap_filter(direction, b_close, b_vwap, session.atr14, cfg):
                    continue

                if is_long:
                    attempted_long = True
                else:
                    attempted_short = True

                raw_entry = float(session.opens[i + 1])
                trig_vol = float(session.volumes[i])
                next_tod_avg_vol = float(session.avg_bar_vols_tod[i + 1])
                causal_entry_vol = (
                    min(trig_vol, next_tod_avg_vol)
                    if np.isfinite(next_tod_avg_vol)
                    else trig_vol
                )

                stop_price = (
                    session_low - cfg.stop_buffer_atr * session.atr14
                    if is_long
                    else session_high + cfg.stop_buffer_atr * session.atr14
                )
                risk_per_share = (
                    (raw_entry - stop_price) if is_long else (stop_price - raw_entry)
                )
                if risk_per_share > cfg.max_stop_atr * session.atr14:
                    stop_price = (
                        b_low - cfg.stop_buffer_atr * session.atr14
                        if is_long
                        else b_high + cfg.stop_buffer_atr * session.atr14
                    )
                    risk_per_share = (
                        (raw_entry - stop_price) if is_long else (stop_price - raw_entry)
                    )

                if risk_per_share <= 0 or risk_per_share > cfg.max_stop_atr * session.atr14:
                    continue

                vwap_dist_atr = (
                    ((b_close - b_vwap) / session.atr14)
                    if is_long
                    else ((b_vwap - b_close) / session.atr14)
                )
                if not np.isfinite(vwap_dist_atr):
                    vwap_dist_atr = 0.0

                if cfg.options.instrument == "equity":
                    risk_shares = int(cfg.dollar_risk // risk_per_share)
                    max_vol_shares = int(causal_entry_vol * cfg.max_bar_vol_pct)
                    shares = min(risk_shares, max_vol_shares)
                    if shares <= 0:
                        continue

                    setup = _EntrySetup(
                        symbol=symbol,
                        direction=direction,
                        trigger_time=session.timestamps[i],
                        entry_idx=i + 1,
                        stop_price=stop_price,
                        risk_per_share=risk_per_share,
                        session_rvol=b_sess_rvol,
                        bar_rvol=b_bar_rvol,
                        vwap_dist_atr=vwap_dist_atr,
                        disp_atr=disp_atr,
                        shares=shares,
                        risk_shares=risk_shares,
                        max_vol_shares=max_vol_shares,
                    )
                    trades.append(_simulate_position(session, setup, cfg))
                else:
                    assert resolved_chain_port is not None
                    opt_trade = simulate_options_position(
                        symbol=symbol,
                        direction=direction,
                        session_date=session.session_date,
                        trigger_time=session.timestamps[i],
                        entry_idx=i + 1,
                        stop_price=stop_price,
                        risk_per_share=risk_per_share,
                        session_rvol=b_sess_rvol,
                        bar_rvol=b_bar_rvol,
                        vwap_dist_atr=vwap_dist_atr,
                        disp_atr=disp_atr,
                        atr14=session.atr14,
                        causal_hv=session.causal_hv,
                        timestamps=session.timestamps,
                        opens=session.opens,
                        highs=session.highs,
                        lows=session.lows,
                        closes=session.closes,
                        emas=session.emas,
                        bar_times=session.bar_times,
                        dollar_risk=cfg.dollar_risk,
                        scale1_r=cfg.scale1_r,
                        scale1_pct=cfg.scale1_pct,
                        scale2_r=cfg.scale2_r,
                        scale2_pct=cfg.scale2_pct,
                        time_stop_bars=cfg.effective_time_stop_bars,
                        time_stop_min_mfe_r=cfg.time_stop_min_mfe_r,
                        eod_flatten_time=cfg.eod_flatten_time,
                        limit_trade_through=cfg.limit_trade_through,
                        conservative_same_bar_be=cfg.conservative_same_bar_be,
                        bar_timedelta=cfg.bar_timedelta,
                        opt_cfg=cfg.options,
                        chain_port=resolved_chain_port,
                        max_notional=max_notional,
                    )
                    if opt_trade is not None:
                        trades.append(opt_trade)

    return trades


def apply_portfolio_constraints(
    candidates: Sequence[TradeRecord],
    p_cfg: PortfolioConfig | None = None,
) -> tuple[list[TradeRecord], list[RejectedTradeRecord], int]:
    """Rank simultaneous candidates by RVOL and enforce portfolio concurrency/risk caps."""
    p_cfg = p_cfg or PortfolioConfig()
    ordered = sorted(
        candidates,
        key=lambda c: (c.entry_time, -c.session_rvol, -abs(c.vwap_dist_atr), c.symbol),
    )

    accepted: list[TradeRecord] = []
    rejected: list[RejectedTradeRecord] = []
    active_positions: list[TradeRecord] = []
    current_equity = p_cfg.initial_capital
    daily_trades: dict[str, int] = defaultdict(int)
    daily_pnl_r: dict[str, float] = defaultdict(float)
    peak_concurrent = 0

    def _settle_closed(as_of: pd.Timestamp | None) -> None:
        nonlocal current_equity, active_positions
        still_open: list[TradeRecord] = []
        for pos in active_positions:
            if as_of is None or pos.exit_time <= as_of:
                current_equity += pos.net_pnl
                portfolio_r = (
                    pos.net_pnl / pos.planned_dollar_risk
                    if pos.planned_dollar_risk > 0
                    else pos.r_multiple
                )
                daily_pnl_r[pos.session_date] += portfolio_r
            else:
                still_open.append(pos)
        active_positions = still_open

    for cand in ordered:
        _settle_closed(cand.entry_time)

        reject_reason: str | None = None
        active_notional = sum(pos.entry_notional for pos in active_positions)

        if any(pos.symbol == cand.symbol for pos in active_positions):
            reject_reason = "symbol_already_open"
        elif len(active_positions) >= p_cfg.max_concurrent_positions:
            reject_reason = "max_concurrent_positions"
        elif daily_trades[cand.session_date] >= p_cfg.max_daily_trades:
            reject_reason = "max_daily_trades"
        elif daily_pnl_r[cand.session_date] <= -p_cfg.max_daily_loss_r:
            reject_reason = "max_daily_loss_r"
        elif current_equity <= 0 or (
            active_notional + cand.entry_notional > p_cfg.max_gross_leverage * current_equity
        ):
            reject_reason = "max_gross_leverage"

        if reject_reason is not None:
            rejected.append(
                RejectedTradeRecord(
                    symbol=cand.symbol,
                    direction=cand.direction,
                    session_date=cand.session_date,
                    entry_time=cand.entry_time,
                    exit_time=cand.exit_time,
                    session_rvol=cand.session_rvol,
                    vwap_dist_atr=cand.vwap_dist_atr,
                    hypothetical_r=cand.r_multiple,
                    hypothetical_net_pnl=cand.net_pnl,
                    entry_notional=cand.entry_notional,
                    reject_reason=reject_reason,
                )
            )
            continue

        accepted.append(cand)
        active_positions.append(cand)
        daily_trades[cand.session_date] += 1
        peak_concurrent = max(peak_concurrent, len(active_positions))

    _settle_closed(None)
    return accepted, rejected, peak_concurrent


class PreparedBacktestUniverse:
    """Deep universe wrapper with feature-keyed caching and coupled constraint evaluation."""

    def __init__(
        self,
        raw_universe: Mapping[str, pd.DataFrame],
        *,
        timeframe: EngineTimeframe = "5m",
        chain_port: OptionChainPort | None = None,
    ) -> None:
        if timeframe not in ENGINE_TIMEFRAMES:
            raise ValueError(f"Unsupported engine timeframe '{timeframe}'")
        self.timeframe: EngineTimeframe = timeframe
        self.chain_port: OptionChainPort | None = chain_port
        self._raw_universe: dict[str, pd.DataFrame] = {
            sym.strip().upper(): df for sym, df in sorted(raw_universe.items())
        }
        self._feature_cache: dict[FeatureKey, dict[str, pd.DataFrame]] = {}
        self._valid_dates_cache: dict[FeatureKey, list[str]] = {}

    @property
    def symbols(self) -> tuple[str, ...]:
        """Sorted tuple of universe ticker symbols."""
        return tuple(self._raw_universe.keys())

    def _resolve_cfg(self, cfg: StrategyConfig | None) -> StrategyConfig:
        resolved = cfg if cfg is not None else StrategyConfig(timeframe=self.timeframe)
        if resolved.timeframe != self.timeframe:
            raise ValueError(
                f"StrategyConfig timeframe '{resolved.timeframe}' does not match "
                f"PreparedBacktestUniverse timeframe '{self.timeframe}'"
            )
        return resolved

    def get_features(self, cfg: StrategyConfig | None = None) -> dict[str, pd.DataFrame]:
        """Return cached feature DataFrames keyed by ``cfg.feature_key``."""
        resolved = self._resolve_cfg(cfg)
        key = resolved.feature_key
        if key not in self._feature_cache:
            feat_map = {
                sym: prepare_features(df, resolved)
                for sym, df in self._raw_universe.items()
            }
            self._feature_cache[key] = feat_map
            self._valid_dates_cache[key] = get_valid_session_dates(feat_map)
        return self._feature_cache[key]

    def valid_session_dates(
        self,
        cfg: StrategyConfig | None = None,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[str]:
        """Return sorted post-warmup session dates for ``cfg.feature_key``, optionally sliced."""
        s_norm, e_norm = validate_session_date_bounds(start_date, end_date)
        resolved = self._resolve_cfg(cfg)
        self.get_features(resolved)
        dates = self._valid_dates_cache[resolved.feature_key]
        if s_norm is None and e_norm is None:
            return list(dates)
        return [
            d
            for d in dates
            if (s_norm is None or d >= s_norm) and (e_norm is None or d <= e_norm)
        ]

    def generate_candidates(
        self,
        cfg: StrategyConfig | None = None,
        *,
        p_cfg: PortfolioConfig | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[TradeRecord]:
        """Generate candidate trades using full causal warmup, then slice to date bounds."""
        s_norm, e_norm = validate_session_date_bounds(start_date, end_date)
        resolved = self._resolve_cfg(cfg)
        feat_map = self.get_features(resolved)
        max_notional = (
            p_cfg.initial_capital * p_cfg.max_gross_leverage
            if p_cfg is not None
            else None
        )
        all_candidates: list[TradeRecord] = []
        for sym, raw_df in self._raw_universe.items():
            all_candidates.extend(
                run_ticker_backtest(
                    sym,
                    raw_df,
                    resolved,
                    precomputed_df=feat_map[sym],
                    chain_port=self.chain_port,
                    max_notional=max_notional,
                )
            )
        if s_norm is None and e_norm is None:
            return all_candidates
        return [
            c
            for c in all_candidates
            if (s_norm is None or c.session_date >= s_norm)
            and (e_norm is None or c.session_date <= e_norm)
        ]

    def evaluate_candidates(
        self,
        candidates: Sequence[TradeRecord],
        p_cfg: PortfolioConfig | None = None,
        *,
        session_dates: Sequence[str] | None = None,
        cfg: StrategyConfig | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> PortfolioResult:
        """Apply portfolio constraints and couple ``peak_concurrent`` into analytics."""
        s_norm, e_norm = validate_session_date_bounds(start_date, end_date)
        resolved_p = p_cfg or PortfolioConfig()
        if cfg is not None:
            self._resolve_cfg(cfg)
        if session_dates is not None:
            dates = [
                str(d)
                for d in session_dates
                if (s_norm is None or str(d) >= s_norm) and (e_norm is None or str(d) <= e_norm)
            ]
        else:
            dates = self.valid_session_dates(cfg, start_date=s_norm, end_date=e_norm)
        if s_norm is not None or e_norm is not None:
            filtered_candidates = [
                c
                for c in candidates
                if (s_norm is None or c.session_date >= s_norm)
                and (e_norm is None or c.session_date <= e_norm)
            ]
        else:
            filtered_candidates = list(candidates)
        accepted, rejected, peak_concurrent = apply_portfolio_constraints(
            filtered_candidates, resolved_p
        )
        return compute_portfolio_analytics(
            accepted=accepted,
            rejected=rejected,
            session_dates=dates,
            p_cfg=resolved_p,
            peak_concurrent=peak_concurrent,
        )

    def run(
        self,
        cfg: StrategyConfig | None = None,
        p_cfg: PortfolioConfig | None = None,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> PortfolioResult:
        """Run end-to-end candidate generation, portfolio constraints, and analytics."""
        s_norm, e_norm = validate_session_date_bounds(start_date, end_date)
        resolved = self._resolve_cfg(cfg)
        resolved_p = p_cfg or PortfolioConfig()
        candidates = self.generate_candidates(
            resolved, p_cfg=resolved_p, start_date=s_norm, end_date=e_norm
        )
        return self.evaluate_candidates(
            candidates, resolved_p, cfg=resolved, start_date=s_norm, end_date=e_norm
        )


def generate_universe_candidates(
    universe: Mapping[str, pd.DataFrame],
    cfg: StrategyConfig | None = None,
    *,
    precomputed_universe: Mapping[str, pd.DataFrame] | None = None,
    chain_port: OptionChainPort | None = None,
    max_notional: float | None = None,
) -> tuple[list[TradeRecord], list[str]]:
    """Generate all ticker candidate trades and valid post-warmup session dates."""
    cfg = cfg or StrategyConfig()
    if precomputed_universe is not None:
        feat_map: dict[str, pd.DataFrame] = {}
        all_candidates: list[TradeRecord] = []
        for symbol, raw_df in sorted(universe.items()):
            pre = precomputed_universe.get(symbol)
            feat = pre if pre is not None else prepare_features(raw_df, cfg)
            feat_map[symbol] = feat
            all_candidates.extend(
                run_ticker_backtest(
                    symbol,
                    raw_df,
                    cfg,
                    precomputed_df=feat,
                    chain_port=chain_port,
                    max_notional=max_notional,
                )
            )
        return all_candidates, get_valid_session_dates(feat_map)

    prepared = PreparedBacktestUniverse(universe, timeframe=cfg.timeframe, chain_port=chain_port)
    return prepared.generate_candidates(cfg), prepared.valid_session_dates(cfg)


def run_portfolio_backtest(
    universe: Mapping[str, pd.DataFrame],
    cfg: StrategyConfig | None = None,
    p_cfg: PortfolioConfig | None = None,
    *,
    precomputed_universe: Mapping[str, pd.DataFrame] | None = None,
    chain_port: OptionChainPort | None = None,
) -> PortfolioResult:
    """Run the full multi-ticker portfolio backtest with constraints and analytics."""
    cfg = cfg or StrategyConfig()
    p_cfg = p_cfg or PortfolioConfig()
    if precomputed_universe is not None:
        max_notional = p_cfg.initial_capital * p_cfg.max_gross_leverage
        candidates, valid_dates = generate_universe_candidates(
            universe,
            cfg,
            precomputed_universe=precomputed_universe,
            chain_port=chain_port,
            max_notional=max_notional,
        )
        accepted, rejected, peak_concurrent = apply_portfolio_constraints(candidates, p_cfg)
        return compute_portfolio_analytics(
            accepted=accepted,
            rejected=rejected,
            session_dates=valid_dates,
            p_cfg=p_cfg,
            peak_concurrent=peak_concurrent,
        )

    prepared = PreparedBacktestUniverse(universe, timeframe=cfg.timeframe, chain_port=chain_port)
    return prepared.run(cfg, p_cfg)
