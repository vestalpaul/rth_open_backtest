"""Zero-lookahead 9:30 AM US Equities RTH Open reversal backtest engine."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ET_TZ = ZoneInfo("America/New_York")
VwapMode = Literal["off", "avoid_opposing", "strict_confluence"]


@dataclass(frozen=True)
class StrategyConfig:
    """Configuration for signal generation, execution friction, and trade management."""

    atr_period: int = 14
    rvol_lookback_days: int = 20
    rvol_min_periods: int = 5
    ema_period: int = 9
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
    time_stop_bars: int = 6
    time_stop_min_mfe_r: float = 0.50
    dollar_risk: float = 500.0
    max_bar_vol_pct: float = 0.01
    slippage_bps: float = 3.0
    slippage_atr_mult: float = 0.005
    stop_slippage_mult: float = 1.5
    commission_per_share: float = 0.005
    limit_trade_through: float = 0.01
    conservative_same_bar_be: bool = True


@dataclass(frozen=True)
class PortfolioConfig:
    """Portfolio-level capital, risk, and concurrency constraints."""

    initial_capital: float = 100_000.0
    max_concurrent_positions: int = 5
    max_daily_trades: int = 10
    max_daily_loss_r: float = 3.0
    max_gross_leverage: float = 2.0


@dataclass
class TradeRecord:
    """Executed (or candidate) trade record with full attribution and risk telemetry."""

    symbol: str
    direction: Literal["long", "short"]
    session_date: str
    trigger_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    entry_fill_price: float
    stop_price: float
    risk_per_share: float
    atr14: float
    session_rvol: float
    bar_rvol: float
    vwap_dist_atr: float
    disp_atr: float
    shares: int
    risk_shares: int
    max_vol_shares: int
    volume_capped: bool
    planned_dollar_risk: float
    actual_dollar_risk: float
    gross_pnl: float
    commission: float
    net_pnl: float
    r_multiple: float
    mfe_r: float
    mae_r: float
    bars_held: int
    scale1_hit: bool
    scale2_hit: bool
    exit_reason: str
    entry_notional: float


@dataclass
class RejectedTradeRecord:
    """Candidate trade rejected by portfolio-level constraints."""

    symbol: str
    direction: Literal["long", "short"]
    session_date: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    session_rvol: float
    vwap_dist_atr: float
    hypothetical_r: float
    hypothetical_net_pnl: float
    entry_notional: float
    reject_reason: str


@dataclass
class PortfolioResult:
    """Complete portfolio backtest outputs and performance analytics."""

    trades: list[TradeRecord]
    rejected_trades: list[RejectedTradeRecord]
    equity_curve: pd.DataFrame
    summary: dict[str, float | int]
    per_ticker: pd.DataFrame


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


def _normalize_rth_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a deduplicated, sorted America/New_York RTH (09:30-15:55) DataFrame."""
    work = df.copy()
    if "timestamp" in work.columns and not isinstance(work.index, pd.DatetimeIndex):
        ts = pd.to_datetime(work["timestamp"], utc=True)
        work = work.set_index(ts)
    if not isinstance(work.index, pd.DatetimeIndex):
        work.index = pd.to_datetime(work.index, utc=True)

    idx = pd.DatetimeIndex(work.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    et_idx = idx.tz_convert(ET_TZ)
    work.index = et_idx
    work.index.name = "timestamp"

    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["open", "high", "low", "close", "volume"])
    work = work.loc[~work.index.duplicated(keep="last")].sort_index()

    et_idx_clean = pd.DatetimeIndex(work.index)
    et_minutes = et_idx_clean.hour * 60 + et_idx_clean.minute
    rth_mask = (et_minutes >= 9 * 60 + 30) & (et_minutes <= 15 * 60 + 55)
    return cast(pd.DataFrame, work.loc[rth_mask].copy())


def prepare_features(df: pd.DataFrame, cfg: StrategyConfig | None = None) -> pd.DataFrame:
    """Compute strictly zero-lookahead daily ATR(14), RTH VWAP, TOD RVOLs, and 9-EMA."""
    cfg = cfg or StrategyConfig()
    feat = _normalize_rth_index(df)
    if feat.empty:
        return feat

    et_idx = pd.DatetimeIndex(feat.index)
    feat["session_date"] = et_idx.strftime("%Y-%m-%d")
    feat["bar_time"] = et_idx.strftime("%H:%M")

    # Daily RTH High/Low/Close -> True Range (with overnight gap) -> Wilder RMA ATR(14) shifted +1d.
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

    # Intraday RTH VWAP reset daily at 09:30.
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

    # Causal 5-minute 9-EMA on RTH closes.
    feat["ema_runner"] = feat["close"].ewm(span=cfg.ema_period, adjust=False).mean()
    feat["valid_session"] = feat["atr14"].notna() & feat["rth_open"].notna()
    return feat


def get_valid_session_dates(universe: dict[str, pd.DataFrame]) -> list[str]:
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
        # avoid_opposing: VWAP is overhead; require at least min_vwap_clearance_atr room.
        return ((vwap_px - close_px) / atr14) >= cfg.min_vwap_clearance_atr

    if close_px <= vwap_px:
        return True
    if cfg.vwap_mode == "strict_confluence":
        return False
    # avoid_opposing: VWAP is below price; require at least min_vwap_clearance_atr room.
    return ((close_px - vwap_px) / atr14) >= cfg.min_vwap_clearance_atr


def _simulate_position(
    symbol: str,
    direction: Literal["long", "short"],
    session_date: str,
    trigger_time: pd.Timestamp,
    session_bars: pd.DataFrame,
    entry_idx: int,
    stop_price: float,
    risk_per_share: float,
    atr14: float,
    session_rvol: float,
    bar_rvol: float,
    vwap_dist_atr: float,
    disp_atr: float,
    shares: int,
    risk_shares: int,
    max_vol_shares: int,
    cfg: StrategyConfig,
) -> TradeRecord:
    """Simulate conservative intrabar execution, scaling, stops, and EOD flatten."""
    is_long = direction == "long"
    timestamps = list(session_bars.index)
    opens = session_bars["open"].to_numpy(dtype=float)
    highs = session_bars["high"].to_numpy(dtype=float)
    lows = session_bars["low"].to_numpy(dtype=float)
    closes = session_bars["close"].to_numpy(dtype=float)
    emas = session_bars["ema_runner"].to_numpy(dtype=float)
    bar_times = session_bars["bar_time"].to_numpy()

    entry_time = cast(pd.Timestamp, pd.Timestamp(timestamps[entry_idx]))
    entry_price = float(opens[entry_idx])
    entry_slip = compute_slippage_per_share(entry_price, atr14, cfg, is_stop=False)
    entry_fill = entry_price + entry_slip if is_long else entry_price - entry_slip

    target_1 = (
        entry_price + cfg.scale1_r * risk_per_share
        if is_long
        else entry_price - cfg.scale1_r * risk_per_share
    )
    target_2 = (
        entry_price + cfg.scale2_r * risk_per_share
        if is_long
        else entry_price - cfg.scale2_r * risk_per_share
    )

    remaining = shares
    active_stop = stop_price
    scale1_hit = False
    scale2_hit = False
    gross_pnl = 0.0
    total_commission = shares * cfg.commission_per_share  # entry commission
    mfe_r = 0.0
    mae_r = 0.0
    bars_held = 0
    exit_time = cast(pd.Timestamp, entry_time + pd.Timedelta(minutes=5))
    exit_reason = "eod_flatten"

    def _close_tranche(qty: int, fill_px: float) -> None:
        nonlocal remaining, gross_pnl, total_commission
        if qty <= 0:
            return
        pnl = (fill_px - entry_fill) * qty if is_long else (entry_fill - fill_px) * qty
        gross_pnl += pnl
        total_commission += qty * cfg.commission_per_share
        remaining -= qty

    last_idx = len(timestamps) - 1
    for k in range(entry_idx, len(timestamps)):
        bars_held += 1
        b_open = float(opens[k])
        b_high = float(highs[k])
        b_low = float(lows[k])
        b_close = float(closes[k])
        b_ema = float(emas[k])
        b_time = str(bar_times[k])
        b_ts = cast(pd.Timestamp, pd.Timestamp(timestamps[k]))
        bar_end_ts = cast(pd.Timestamp, b_ts + pd.Timedelta(minutes=5))

        fav_excursion = (b_high - entry_price) if is_long else (entry_price - b_low)
        adv_excursion = (entry_price - b_low) if is_long else (b_high - entry_price)
        mfe_r = max(mfe_r, fav_excursion / risk_per_share)
        mae_r = max(mae_r, adv_excursion / risk_per_share)

        # 1. Active stop-loss evaluated first on every bar (with gap handling).
        stop_triggered = (b_low <= active_stop) if is_long else (b_high >= active_stop)
        if stop_triggered:
            trigger_px = min(b_open, active_stop) if is_long else max(b_open, active_stop)
            stop_slip = compute_slippage_per_share(trigger_px, atr14, cfg, is_stop=True)
            fill_px = trigger_px - stop_slip if is_long else trigger_px + stop_slip
            _close_tranche(remaining, fill_px)
            exit_time = bar_end_ts
            exit_reason = "be_stop" if scale1_hit else "initial_stop"
            break

        # 2. Scale 1 at 1.5R (trade-through required) + move stop to breakeven.
        if not scale1_hit:
            hit_s1 = (
                b_high >= target_1 + cfg.limit_trade_through - 1e-9
                if is_long
                else b_low <= target_1 - cfg.limit_trade_through + 1e-9
            )
            if hit_s1:
                qty1 = min(remaining, max(1, int(round(shares * cfg.scale1_pct))))
                _close_tranche(qty1, target_1)
                scale1_hit = True
                active_stop = entry_price
                if remaining <= 0:
                    exit_time = bar_end_ts
                    exit_reason = "scale1_full"
                    break

                # Conservative same-bar breakeven check after Scale 1 fills.
                if cfg.conservative_same_bar_be:
                    if k == entry_idx:
                        # On the entry bar, active_stop == b_open, so require strict excursion
                        # past entry_price to avoid stopping out zero-drawdown marubozu bars.
                        be_breach = (b_low < active_stop) if is_long else (b_high > active_stop)
                    else:
                        be_breach = (b_low <= active_stop) if is_long else (b_high >= active_stop)
                    if be_breach:
                        stop_slip = compute_slippage_per_share(
                            active_stop, atr14, cfg, is_stop=True
                        )
                        fill_px = active_stop - stop_slip if is_long else active_stop + stop_slip
                        _close_tranche(remaining, fill_px)
                        exit_time = bar_end_ts
                        exit_reason = "same_bar_be_stop"
                        break

        # 3. Scale 2 at 2.5R (trade-through required) -> activate 9-EMA runner trail.
        if scale1_hit and not scale2_hit and remaining > 0:
            hit_s2 = (
                b_high >= target_2 + cfg.limit_trade_through - 1e-9
                if is_long
                else b_low <= target_2 - cfg.limit_trade_through + 1e-9
            )
            if hit_s2:
                qty2 = min(remaining, max(1, int(round(shares * cfg.scale2_pct))))
                _close_tranche(qty2, target_2)
                scale2_hit = True
                if remaining <= 0:
                    exit_time = bar_end_ts
                    exit_reason = "scale2_full"
                    break

        # 4. 30-Minute Time Stop (6 bars held, Scale 1 not hit, MFE < 0.50R).
        if (
            bars_held == cfg.time_stop_bars
            and not scale1_hit
            and mfe_r < cfg.time_stop_min_mfe_r
            and remaining > 0
        ):
            mkt_slip = compute_slippage_per_share(b_close, atr14, cfg, is_stop=False)
            fill_px = b_close - mkt_slip if is_long else b_close + mkt_slip
            _close_tranche(remaining, fill_px)
            exit_time = bar_end_ts
            exit_reason = "time_stop"
            break

        # 5. Runner 9-EMA close trail once Scale 2 completes.
        if scale2_hit and remaining > 0 and np.isfinite(b_ema):
            ema_breach = (b_close < b_ema) if is_long else (b_close > b_ema)
            if ema_breach:
                mkt_slip = compute_slippage_per_share(b_close, atr14, cfg, is_stop=False)
                fill_px = b_close - mkt_slip if is_long else b_close + mkt_slip
                _close_tranche(remaining, fill_px)
                exit_time = bar_end_ts
                exit_reason = "ema_trail"
                break

        # 6. Hard EOD flatten at 15:50 ET (or final session bar).
        if (b_time >= cfg.eod_flatten_time or k == last_idx) and remaining > 0:
            mkt_slip = compute_slippage_per_share(b_close, atr14, cfg, is_stop=False)
            fill_px = b_close - mkt_slip if is_long else b_close + mkt_slip
            _close_tranche(remaining, fill_px)
            exit_time = bar_end_ts
            exit_reason = "eod_flatten"
            break

    actual_dollar_risk = shares * risk_per_share
    net_pnl = gross_pnl - total_commission
    r_multiple = net_pnl / actual_dollar_risk if actual_dollar_risk > 0 else 0.0

    return TradeRecord(
        symbol=symbol,
        direction=direction,
        session_date=session_date,
        trigger_time=trigger_time,
        entry_time=entry_time,
        exit_time=exit_time,
        entry_price=entry_price,
        entry_fill_price=entry_fill,
        stop_price=stop_price,
        risk_per_share=risk_per_share,
        atr14=atr14,
        session_rvol=session_rvol,
        bar_rvol=bar_rvol,
        vwap_dist_atr=vwap_dist_atr,
        disp_atr=disp_atr,
        shares=shares,
        risk_shares=risk_shares,
        max_vol_shares=max_vol_shares,
        volume_capped=max_vol_shares < risk_shares,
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
        entry_notional=shares * entry_price,
    )


def run_ticker_backtest(
    symbol: str,
    df: pd.DataFrame,
    cfg: StrategyConfig | None = None,
    *,
    precomputed_df: pd.DataFrame | None = None,
) -> list[TradeRecord]:
    """Generate candidate reversal trades for a single ticker."""
    cfg = cfg or StrategyConfig()
    feat = precomputed_df if precomputed_df is not None else prepare_features(df, cfg)
    if feat.empty:
        return []

    trades: list[TradeRecord] = []
    for session_date_key, session_bars in feat.groupby("session_date", sort=True):
        session_date = str(session_date_key)
        if session_bars.empty or not bool(session_bars["valid_session"].iloc[0]):
            continue

        atr14 = float(session_bars["atr14"].iloc[0])
        rth_open = float(session_bars["rth_open"].iloc[0])
        if not np.isfinite(atr14) or atr14 <= 0 or not np.isfinite(rth_open) or rth_open <= 0:
            continue

        timestamps = list(session_bars.index)
        opens = session_bars["open"].to_numpy(dtype=float)
        highs = session_bars["high"].to_numpy(dtype=float)
        lows = session_bars["low"].to_numpy(dtype=float)
        closes = session_bars["close"].to_numpy(dtype=float)
        volumes = session_bars["volume"].to_numpy(dtype=float)
        avg_bar_vols_tod = session_bars["avg_bar_vol_tod"].to_numpy(dtype=float)
        vwaps = session_bars["vwap"].to_numpy(dtype=float)
        sess_rvols = session_bars["session_rvol"].to_numpy(dtype=float)
        bar_rvols = session_bars["bar_rvol"].to_numpy(dtype=float)
        bar_times = session_bars["bar_time"].to_numpy()

        session_high = float(highs[0])
        session_low = float(lows[0])
        attempted_long = False
        attempted_short = False

        n_bars = len(session_bars)
        for i in range(1, n_bars - 1):
            b_high = float(highs[i])
            b_low = float(lows[i])
            b_close = float(closes[i])
            prev_close = float(closes[i - 1])
            b_time = str(bar_times[i])

            session_high = max(session_high, b_high)
            session_low = min(session_low, b_low)

            if b_time < cfg.trigger_start_time or b_time > cfg.trigger_end_time:
                continue

            next_time = str(bar_times[i + 1])
            if next_time >= cfg.eod_flatten_time:
                continue

            b_sess_rvol = float(sess_rvols[i])
            b_bar_rvol = float(bar_rvols[i])
            b_vwap = float(vwaps[i])

            candidates: list[Literal["long", "short"]] = []
            if not attempted_long and prev_close <= rth_open < b_close and session_low < rth_open:
                candidates.append("long")
            if not attempted_short and prev_close >= rth_open > b_close and session_high > rth_open:
                candidates.append("short")

            for direction in candidates:
                is_long = direction == "long"
                disp_atr = (
                    (rth_open - session_low) / atr14
                    if is_long
                    else (session_high - rth_open) / atr14
                )
                if not (cfg.min_disp_atr <= disp_atr <= cfg.max_disp_atr):
                    continue
                if not np.isfinite(b_sess_rvol) or b_sess_rvol < cfg.min_session_rvol:
                    continue
                if not np.isfinite(b_bar_rvol) or b_bar_rvol < cfg.min_bar_rvol:
                    continue
                if not _passes_vwap_filter(direction, b_close, b_vwap, atr14, cfg):
                    continue

                if is_long:
                    attempted_long = True
                else:
                    attempted_short = True

                raw_entry = float(opens[i + 1])
                trig_vol = float(volumes[i])
                next_tod_avg_vol = float(avg_bar_vols_tod[i + 1])
                causal_entry_vol = (
                    min(trig_vol, next_tod_avg_vol)
                    if np.isfinite(next_tod_avg_vol)
                    else trig_vol
                )

                stop_price = (
                    session_low - cfg.stop_buffer_atr * atr14
                    if is_long
                    else session_high + cfg.stop_buffer_atr * atr14
                )
                risk_per_share = (raw_entry - stop_price) if is_long else (stop_price - raw_entry)
                if risk_per_share > cfg.max_stop_atr * atr14:
                    stop_price = (
                        b_low - cfg.stop_buffer_atr * atr14
                        if is_long
                        else b_high + cfg.stop_buffer_atr * atr14
                    )
                    risk_per_share = (
                        (raw_entry - stop_price) if is_long else (stop_price - raw_entry)
                    )

                if risk_per_share <= 0 or risk_per_share > cfg.max_stop_atr * atr14:
                    continue

                risk_shares = int(cfg.dollar_risk // risk_per_share)
                max_vol_shares = int(causal_entry_vol * cfg.max_bar_vol_pct)
                shares = min(risk_shares, max_vol_shares)
                if shares <= 0:
                    continue

                vwap_dist_atr = (
                    ((b_close - b_vwap) / atr14)
                    if is_long
                    else ((b_vwap - b_close) / atr14)
                )
                if not np.isfinite(vwap_dist_atr):
                    vwap_dist_atr = 0.0

                trades.append(
                    _simulate_position(
                        symbol=symbol,
                        direction=direction,
                        session_date=session_date,
                        trigger_time=cast(pd.Timestamp, pd.Timestamp(timestamps[i])),
                        session_bars=session_bars,
                        entry_idx=i + 1,
                        stop_price=stop_price,
                        risk_per_share=risk_per_share,
                        atr14=atr14,
                        session_rvol=b_sess_rvol,
                        bar_rvol=b_bar_rvol,
                        vwap_dist_atr=vwap_dist_atr,
                        disp_atr=disp_atr,
                        shares=shares,
                        risk_shares=risk_shares,
                        max_vol_shares=max_vol_shares,
                        cfg=cfg,
                    )
                )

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


def build_portfolio_analytics(
    accepted: Sequence[TradeRecord],
    rejected: Sequence[RejectedTradeRecord],
    session_dates: Sequence[str],
    p_cfg: PortfolioConfig | None = None,
    peak_concurrent: int = 0,
) -> PortfolioResult:
    """Build calendar-aligned daily equity curve, KPI summary, and per-ticker attribution."""
    p_cfg = p_cfg or PortfolioConfig()
    sorted_dates = sorted(dict.fromkeys(str(d) for d in session_dates))

    daily_pnl_map: dict[str, float] = defaultdict(float)
    daily_count_map: dict[str, int] = defaultdict(int)
    for trade in accepted:
        daily_pnl_map[trade.session_date] += trade.net_pnl
        daily_count_map[trade.session_date] += 1

    eq_rows: list[dict[str, float | int | str]] = []
    equity = p_cfg.initial_capital
    peak_equity = p_cfg.initial_capital
    cur_dd_days = 0
    max_dd_days = 0

    for d in sorted_dates:
        pnl = daily_pnl_map.get(d, 0.0)
        prev_equity = equity
        equity += pnl
        daily_ret = (pnl / prev_equity) if prev_equity > 0 else 0.0
        peak_equity = max(peak_equity, equity)
        dd_dollars = equity - peak_equity
        dd_pct = (dd_dollars / peak_equity) * 100.0 if peak_equity > 0 else 0.0

        if equity < peak_equity:
            cur_dd_days += 1
            max_dd_days = max(max_dd_days, cur_dd_days)
        else:
            cur_dd_days = 0

        eq_rows.append(
            {
                "session_date": d,
                "daily_pnl": pnl,
                "daily_return": daily_ret,
                "trades_count": daily_count_map.get(d, 0),
                "equity": equity,
                "peak_equity": peak_equity,
                "drawdown_dollars": dd_dollars,
                "drawdown_pct": dd_pct,
            }
        )

    equity_df = pd.DataFrame(eq_rows)
    if equity_df.empty:
        equity_df = pd.DataFrame(
            columns=[
                "session_date",
                "daily_pnl",
                "daily_return",
                "trades_count",
                "equity",
                "peak_equity",
                "drawdown_dollars",
                "drawdown_pct",
            ]
        )

    trading_days = len(sorted_dates)
    active_days = sum(1 for d in sorted_dates if daily_count_map.get(d, 0) > 0)
    active_days_pct = (active_days / trading_days) * 100.0 if trading_days > 0 else 0.0

    n_trades = len(accepted)
    n_rejected = len(rejected)
    vol_capped = sum(1 for t in accepted if t.volume_capped)
    r_vals = np.array([t.r_multiple for t in accepted], dtype=float)
    pnls = np.array([t.net_pnl for t in accepted], dtype=float)

    win_rate_pct = float(np.mean(pnls > 0) * 100.0) if n_trades > 0 else 0.0
    avg_r = float(np.mean(r_vals)) if n_trades > 0 else 0.0
    median_r = float(np.median(r_vals)) if n_trades > 0 else 0.0
    avg_mfe_r = float(np.mean([t.mfe_r for t in accepted])) if n_trades > 0 else 0.0
    avg_mae_r = float(np.mean([t.mae_r for t in accepted])) if n_trades > 0 else 0.0

    gross_wins = float(np.sum(pnls[pnls > 0])) if n_trades > 0 else 0.0
    gross_losses = float(np.abs(np.sum(pnls[pnls < 0]))) if n_trades > 0 else 0.0
    if gross_losses > 0:
        profit_factor = gross_wins / gross_losses
    elif gross_wins > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    net_pnl = float(np.sum(pnls)) if n_trades > 0 else 0.0
    final_equity = p_cfg.initial_capital + net_pnl
    total_return_pct = (
        ((final_equity / p_cfg.initial_capital) - 1.0) * 100.0
        if p_cfg.initial_capital > 0
        else 0.0
    )

    if trading_days > 0 and p_cfg.initial_capital > 0:
        if final_equity > 0:
            cagr_pct = (
                (final_equity / p_cfg.initial_capital) ** (252.0 / trading_days) - 1.0
            ) * 100.0
        else:
            cagr_pct = -100.0
    else:
        cagr_pct = 0.0

    if trading_days >= 2:
        rets = equity_df["daily_return"].to_numpy(dtype=float)
        mean_ret = float(np.mean(rets))
        std_ret = float(np.std(rets, ddof=1))
        sharpe_ratio = math.sqrt(252.0) * mean_ret / std_ret if std_ret > 0 else 0.0
        downside = np.minimum(rets, 0.0)
        tdd = float(np.sqrt(np.mean(downside**2)))
        sortino_ratio = math.sqrt(252.0) * mean_ret / tdd if tdd > 0 else 0.0
    else:
        sharpe_ratio = 0.0
        sortino_ratio = 0.0

    max_dd_dollars = (
        float(np.abs(equity_df["drawdown_dollars"].min())) if not equity_df.empty else 0.0
    )
    max_dd_pct = float(np.abs(equity_df["drawdown_pct"].min())) if not equity_df.empty else 0.0
    calmar_ratio = (cagr_pct / max_dd_pct) if max_dd_pct > 0 else 0.0

    summary: dict[str, float | int] = {
        "trading_days": trading_days,
        "active_days_pct": active_days_pct,
        "trades": n_trades,
        "rejected_trades": n_rejected,
        "volume_capped_trades": vol_capped,
        "peak_concurrent_positions": peak_concurrent,
        "win_rate_pct": win_rate_pct,
        "avg_r": avg_r,
        "median_r": median_r,
        "profit_factor": profit_factor,
        "net_pnl": net_pnl,
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "cagr_pct": cagr_pct,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "max_drawdown_dollars": max_dd_dollars,
        "max_drawdown_pct": max_dd_pct,
        "max_drawdown_days": max_dd_days,
        "avg_mfe_r": avg_mfe_r,
        "avg_mae_r": avg_mae_r,
    }

    ticker_rows: list[dict[str, float | int | str]] = []
    if accepted:
        by_sym: dict[str, list[TradeRecord]] = defaultdict(list)
        for t in accepted:
            by_sym[t.symbol].append(t)
        for sym in sorted(by_sym):
            grp = by_sym[sym]
            g_pnls = np.array([t.net_pnl for t in grp], dtype=float)
            g_r = np.array([t.r_multiple for t in grp], dtype=float)
            g_wins = float(np.sum(g_pnls[g_pnls > 0]))
            g_loss = float(np.abs(np.sum(g_pnls[g_pnls < 0])))
            pf = g_wins / g_loss if g_loss > 0 else (float("inf") if g_wins > 0 else 0.0)
            ticker_rows.append(
                {
                    "symbol": sym,
                    "trades": len(grp),
                    "win_rate_pct": float(np.mean(g_pnls > 0) * 100.0),
                    "avg_r": float(np.mean(g_r)),
                    "profit_factor": pf,
                    "net_pnl": float(np.sum(g_pnls)),
                    "volume_capped_trades": sum(1 for t in grp if t.volume_capped),
                }
            )
    per_ticker_df = pd.DataFrame(
        ticker_rows,
        columns=[
            "symbol",
            "trades",
            "win_rate_pct",
            "avg_r",
            "profit_factor",
            "net_pnl",
            "volume_capped_trades",
        ],
    )

    return PortfolioResult(
        trades=list(accepted),
        rejected_trades=list(rejected),
        equity_curve=equity_df,
        summary=summary,
        per_ticker=per_ticker_df,
    )


def generate_universe_candidates(
    universe: dict[str, pd.DataFrame],
    cfg: StrategyConfig | None = None,
    *,
    precomputed_universe: dict[str, pd.DataFrame] | None = None,
) -> tuple[list[TradeRecord], list[str]]:
    """Generate all ticker candidate trades and valid post-warmup session dates."""
    cfg = cfg or StrategyConfig()
    feat_map: dict[str, pd.DataFrame] = {}
    all_candidates: list[TradeRecord] = []

    for symbol, raw_df in sorted(universe.items()):
        pre = precomputed_universe.get(symbol) if precomputed_universe is not None else None
        feat = pre if pre is not None else prepare_features(raw_df, cfg)
        feat_map[symbol] = feat
        all_candidates.extend(run_ticker_backtest(symbol, raw_df, cfg, precomputed_df=feat))

    valid_dates = get_valid_session_dates(feat_map)
    return all_candidates, valid_dates


def run_portfolio_backtest(
    universe: dict[str, pd.DataFrame],
    cfg: StrategyConfig | None = None,
    p_cfg: PortfolioConfig | None = None,
    *,
    precomputed_universe: dict[str, pd.DataFrame] | None = None,
) -> PortfolioResult:
    """Run the full multi-ticker portfolio backtest with constraints and analytics."""
    cfg = cfg or StrategyConfig()
    p_cfg = p_cfg or PortfolioConfig()
    candidates, valid_dates = generate_universe_candidates(
        universe,
        cfg,
        precomputed_universe=precomputed_universe,
    )
    accepted, rejected, peak_concurrent = apply_portfolio_constraints(candidates, p_cfg)
    return build_portfolio_analytics(
        accepted=accepted,
        rejected=rejected,
        session_dates=valid_dates,
        p_cfg=p_cfg,
        peak_concurrent=peak_concurrent,
    )


def load_universe_csvs(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all ``*_5m.csv`` OHLCV files from ``data_dir`` keyed by uppercase symbol."""
    if not data_dir.exists():
        raise FileNotFoundError(f"OHLCV data directory not found: {data_dir}")
    csv_files = sorted(data_dir.glob("*_5m.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No *_5m.csv files found in: {data_dir}")

    universe: dict[str, pd.DataFrame] = {}
    for path in csv_files:
        symbol = path.stem.removesuffix("_5m").upper()
        universe[symbol] = pd.read_csv(path)
    return universe


def trades_to_dataframe(trades: Sequence[TradeRecord]) -> pd.DataFrame:
    """Convert a sequence of ``TradeRecord`` instances into a flat DataFrame."""
    if not trades:
        return pd.DataFrame(
            columns=[
                "symbol",
                "direction",
                "session_date",
                "trigger_time",
                "entry_time",
                "exit_time",
                "entry_price",
                "entry_fill_price",
                "stop_price",
                "risk_per_share",
                "atr14",
                "session_rvol",
                "bar_rvol",
                "vwap_dist_atr",
                "disp_atr",
                "shares",
                "risk_shares",
                "max_vol_shares",
                "volume_capped",
                "planned_dollar_risk",
                "actual_dollar_risk",
                "gross_pnl",
                "commission",
                "net_pnl",
                "r_multiple",
                "mfe_r",
                "mae_r",
                "bars_held",
                "scale1_hit",
                "scale2_hit",
                "exit_reason",
                "entry_notional",
            ]
        )
    return pd.DataFrame([asdict(t) for t in trades])


def export_portfolio_results(result: PortfolioResult, out_dir: Path) -> None:
    """Write ``portfolio_trade_log.csv`` and ``portfolio_equity_curve.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trades_to_dataframe(result.trades).to_csv(out_dir / "portfolio_trade_log.csv", index=False)
    result.equity_curve.to_csv(out_dir / "portfolio_equity_curve.csv", index=False)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the portfolio backtest engine."""
    parser = argparse.ArgumentParser(description="Run RTH Open reversal portfolio backtest.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data/ohlcv_5m"))
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    parser.add_argument(
        "--vwap-mode",
        choices=["off", "avoid_opposing", "strict_confluence"],
        default="strict_confluence",
    )
    parser.add_argument("--initial-capital", type=float, default=100_000.0)
    parser.add_argument("--dollar-risk", type=float, default=500.0)
    parser.add_argument("--slippage-bps", type=float, default=3.0)
    parser.add_argument("--slippage-atr-mult", type=float, default=0.005)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the RTH Open reversal portfolio backtest."""
    args = parse_args(argv)
    universe = load_universe_csvs(args.data_dir)
    cfg = StrategyConfig(
        vwap_mode=args.vwap_mode,
        dollar_risk=args.dollar_risk,
        slippage_bps=args.slippage_bps,
        slippage_atr_mult=args.slippage_atr_mult,
    )
    p_cfg = PortfolioConfig(initial_capital=args.initial_capital)
    result = run_portfolio_backtest(universe, cfg, p_cfg)
    export_portfolio_results(result, args.out_dir)

    s = result.summary
    print(
        f"Portfolio Backtest Complete | days={s['trading_days']} trades={s['trades']} "
        f"rejected={s['rejected_trades']} win_rate={s['win_rate_pct']:.1f}% "
        f"avg_r={s['avg_r']:.3f} net_pnl=${s['net_pnl']:,.2f} "
        f"sharpe={s['sharpe_ratio']:.2f} max_dd={s['max_drawdown_pct']:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
