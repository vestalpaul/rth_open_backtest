"""Conservative options execution, contract sizing, and dual-trigger trade management."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import date
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from rth_backtest.analytics import TradeRecord
from rth_backtest.options.chain_store import (
    CausalSyntheticChainAdapter,
    OptionChainPort,
    OptionChainSnapshot,
    OptionContract,
    OptionLeg,
    OptionPositionSpec,
)
from rth_backtest.options.pricing import (
    OptionRight,
    bs_price,
    trading_days_to_expiry,
    years_to_expiry,
)

InstrumentType = Literal["equity", "long_option", "debit_spread", "credit_spread"]
INSTRUMENT_TYPES: tuple[InstrumentType, ...] = (
    "equity",
    "long_option",
    "debit_spread",
    "credit_spread",
)


@dataclass(frozen=True)
class OptionsConfig:
    """JSON-serializable configuration for options instrument selection, spreads, and exits."""

    instrument: InstrumentType = "equity"
    dte_days: int = 5
    long_delta: float = 0.50
    debit_long_delta: float = 0.55
    debit_short_delta: float = 0.30
    credit_short_delta: float = 0.30
    credit_long_delta: float = 0.15
    iv_rv_multiplier: float = 1.10
    risk_free_rate: float = 0.045
    min_half_spread: float = 0.03
    spread_pct_of_mid: float = 0.005
    stop_slippage_mult: float = 1.5
    commission_per_contract: float = 0.65
    contract_multiplier: int = 100
    option_profit_target_pct: float | None = 0.50
    option_stop_loss_pct: float | None = None
    max_contracts_per_trade: int = 50
    hv_window_days: int = 20
    hv_min_periods: int = 5

    def __post_init__(self) -> None:
        if self.instrument not in INSTRUMENT_TYPES:
            raise ValueError(
                f"instrument must be one of {INSTRUMENT_TYPES}, got '{self.instrument}'"
            )
        if self.dte_days < 0:
            raise ValueError(f"dte_days must be >= 0, got {self.dte_days}")
        if not (0.0 < self.long_delta < 1.0):
            raise ValueError(f"long_delta must be in (0, 1), got {self.long_delta}")
        if not (0.0 < self.debit_short_delta < self.debit_long_delta < 1.0):
            raise ValueError(
                "debit spread deltas must satisfy 0 < debit_short_delta < debit_long_delta < 1"
            )
        if not (0.0 < self.credit_long_delta < self.credit_short_delta < 1.0):
            raise ValueError(
                "credit spread deltas must satisfy 0 < credit_long_delta < credit_short_delta < 1"
            )
        if self.iv_rv_multiplier <= 0.0:
            raise ValueError("iv_rv_multiplier must be positive")
        if self.min_half_spread < 0.0 or self.spread_pct_of_mid < 0.0:
            raise ValueError("Spread parameters must be non-negative")
        if self.stop_slippage_mult < 1.0:
            raise ValueError("stop_slippage_mult must be >= 1.0")
        if self.commission_per_contract < 0.0:
            raise ValueError("commission_per_contract must be non-negative")
        if self.contract_multiplier <= 0:
            raise ValueError("contract_multiplier must be positive")
        if self.max_contracts_per_trade < 1:
            raise ValueError("max_contracts_per_trade must be >= 1")
        if self.option_profit_target_pct is not None and self.option_profit_target_pct <= 0.0:
            raise ValueError("option_profit_target_pct must be positive when set")
        if self.option_stop_loss_pct is not None and self.option_stop_loss_pct <= 0.0:
            raise ValueError("option_stop_loss_pct must be positive when set")
        if self.hv_window_days < 2 or self.hv_min_periods < 1:
            raise ValueError("hv_window_days must be >= 2 and hv_min_periods >= 1")

    @property
    def primary_target_delta(self) -> float:
        """Return the primary contract delta for the configured option instrument."""
        if self.instrument == "long_option":
            return self.long_delta
        if self.instrument == "debit_spread":
            return self.debit_long_delta
        if self.instrument == "credit_spread":
            return self.credit_short_delta
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize options configuration to a plain JSON-safe dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OptionsConfig:
        """Construct ``OptionsConfig`` from a mapping, using defaults for omitted keys."""
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def to_json(self) -> str:
        """Serialize options configuration to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, payload: str) -> OptionsConfig:
        """Deserialize options configuration from a JSON string."""
        return cls.from_dict(json.loads(payload))


def build_default_chain_port(opt_cfg: OptionsConfig) -> CausalSyntheticChainAdapter:
    """Create the default ``CausalSyntheticChainAdapter`` matching ``opt_cfg`` parameters."""
    return CausalSyntheticChainAdapter(
        iv_rv_multiplier=opt_cfg.iv_rv_multiplier,
        risk_free_rate=opt_cfg.risk_free_rate,
        min_half_spread=opt_cfg.min_half_spread,
        spread_pct_of_mid=opt_cfg.spread_pct_of_mid,
    )


def _select_expiration(
    chain: OptionChainSnapshot,
    as_of_et: pd.Timestamp,
    target_dte_days: int,
) -> date | None:
    """Pick the expiration closest to ``target_dte_days`` trading days (>= preferred on tie)."""
    expirations = chain.expirations()
    if not expirations:
        return None
    return min(
        expirations,
        key=lambda exp: (
            abs(trading_days_to_expiry(as_of_et, exp) - float(target_dte_days)),
            0 if trading_days_to_expiry(as_of_et, exp) >= float(target_dte_days) else 1,
            exp,
        ),
    )


def _pick_wing_contract(
    pool: Sequence[OptionContract],
    target_delta: float,
    right: OptionRight,
    *,
    require_higher_than: float | None = None,
    require_lower_than: float | None = None,
) -> OptionContract | None:
    """Find a distinct spread wing contract on the required side of the anchor strike."""
    filtered = [
        c
        for c in pool
        if (require_higher_than is None or c.strike > require_higher_than + 1e-6)
        and (require_lower_than is None or c.strike < require_lower_than - 1e-6)
    ]
    if not filtered:
        return None
    desired = -abs(target_delta) if right == "P" else abs(target_delta)
    return min(
        filtered,
        key=lambda c: (abs(c.delta - desired), abs(c.strike)),
    )


def _select_position_spec(
    chain: OptionChainSnapshot,
    direction: Literal["long", "short"],
    opt_cfg: OptionsConfig,
    as_of_et: pd.Timestamp,
) -> OptionPositionSpec | None:
    """Select concrete option leg(s) for the configured structure and underlying direction."""
    if opt_cfg.instrument == "equity":
        return None

    exp = _select_expiration(chain, as_of_et, opt_cfg.dte_days)
    if exp is None:
        return None

    if opt_cfg.instrument == "long_option":
        right: OptionRight = "C" if direction == "long" else "P"
        leg_c = chain.find_by_delta(right, opt_cfg.long_delta, expiration=exp)
        if leg_c is None:
            return None
        return OptionPositionSpec(
            structure="long_option",
            direction=direction,
            legs=(OptionLeg(contract=leg_c, side="buy"),),
            expiration=exp,
            long_strike=leg_c.strike,
            short_strike=None,
            entry_iv=leg_c.iv,
            entry_delta=leg_c.delta,
        )

    if opt_cfg.instrument == "debit_spread":
        right = "C" if direction == "long" else "P"
        pool = chain.filter(right=right, expiration=exp)
        long_c = chain.find_by_delta(right, opt_cfg.debit_long_delta, expiration=exp)
        if long_c is None:
            return None
        short_c = _pick_wing_contract(
            pool,
            opt_cfg.debit_short_delta,
            right,
            require_higher_than=long_c.strike if direction == "long" else None,
            require_lower_than=long_c.strike if direction == "short" else None,
        )
        if short_c is None:
            return None
        return OptionPositionSpec(
            structure="debit_spread",
            direction=direction,
            legs=(
                OptionLeg(contract=long_c, side="buy"),
                OptionLeg(contract=short_c, side="sell"),
            ),
            expiration=exp,
            long_strike=long_c.strike,
            short_strike=short_c.strike,
            entry_iv=0.5 * (long_c.iv + short_c.iv),
            entry_delta=long_c.delta - short_c.delta,
        )

    # credit_spread: long -> bull put spread; short -> bear call spread
    right = "P" if direction == "long" else "C"
    pool = chain.filter(right=right, expiration=exp)
    short_c = chain.find_by_delta(right, opt_cfg.credit_short_delta, expiration=exp)
    if short_c is None:
        return None
    long_c = _pick_wing_contract(
        pool,
        opt_cfg.credit_long_delta,
        right,
        require_lower_than=short_c.strike if direction == "long" else None,
        require_higher_than=short_c.strike if direction == "short" else None,
    )
    if long_c is None:
        return None
    return OptionPositionSpec(
        structure="credit_spread",
        direction=direction,
        legs=(
            OptionLeg(contract=short_c, side="sell"),
            OptionLeg(contract=long_c, side="buy"),
        ),
        expiration=exp,
        long_strike=long_c.strike,
        short_strike=short_c.strike,
        entry_iv=0.5 * (short_c.iv + long_c.iv),
        entry_delta=long_c.delta - short_c.delta,
    )


def _signed_entry_value(legs: Sequence[OptionLeg]) -> float:
    """Signed per-share entry cashflow: positive = debit paid, negative = credit received."""
    total = 0.0
    for leg in legs:
        px = leg.contract.ask if leg.side == "buy" else -leg.contract.bid
        total += px * float(leg.ratio)
    return total


def simulate_options_position(
    *,
    symbol: str,
    direction: Literal["long", "short"],
    session_date: str,
    trigger_time: pd.Timestamp,
    entry_idx: int,
    stop_price: float,
    risk_per_share: float,
    session_rvol: float,
    bar_rvol: float,
    vwap_dist_atr: float,
    disp_atr: float,
    atr14: float,
    causal_hv: float | None,
    timestamps: Sequence[pd.Timestamp],
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    emas: np.ndarray,
    bar_times: np.ndarray,
    dollar_risk: float,
    scale1_r: float,
    scale1_pct: float,
    scale2_r: float,
    scale2_pct: float,
    time_stop_bars: int,
    time_stop_min_mfe_r: float,
    eod_flatten_time: str,
    limit_trade_through: float,
    conservative_same_bar_be: bool,
    bar_timedelta: pd.Timedelta,
    opt_cfg: OptionsConfig,
    chain_port: OptionChainPort,
    max_notional: float | None = None,
) -> TradeRecord | None:
    """Simulate conservative options execution for an RTH Open reversal entry signal."""
    if opt_cfg.instrument == "equity":
        raise ValueError("simulate_options_position requires a non-equity OptionsConfig")

    is_long = direction == "long"
    entry_time = timestamps[entry_idx]
    entry_price = float(opens[entry_idx])

    hv_arg = (
        float(causal_hv)
        if causal_hv is not None and math.isfinite(causal_hv) and causal_hv > 0.0
        else None
    )
    chain = chain_port.get_chain(
        symbol,
        entry_time,
        entry_price,
        causal_iv=hv_arg,
        min_dte=0,
        max_dte=max(60, opt_cfg.dte_days * 3 + 10),
    )
    spec = _select_position_spec(chain, direction, opt_cfg, entry_time)
    if spec is None:
        return None

    entry_fill_val = _signed_entry_value(spec.legs)
    mult = float(opt_cfg.contract_multiplier)
    if spec.structure in ("long_option", "debit_spread"):
        if entry_fill_val <= 0.0:
            return None
        max_risk_per_contract = entry_fill_val * mult
        pnl_basis = entry_fill_val
    else:
        if entry_fill_val >= 0.0 or spec.short_strike is None:
            return None
        width = abs(spec.short_strike - spec.long_strike)
        max_risk_per_contract = (width + entry_fill_val) * mult
        if max_risk_per_contract <= 0.0:
            return None
        pnl_basis = -entry_fill_val  # credit received per share

    risk_contracts = int(dollar_risk // max_risk_per_contract)
    bp_contracts = (
        int(max_notional // max_risk_per_contract)
        if max_notional is not None and max_notional >= 0.0
        else opt_cfg.max_contracts_per_trade
    )
    contracts = min(risk_contracts, bp_contracts, opt_cfg.max_contracts_per_trade)
    if contracts < 1:
        return None

    n_legs = sum(leg.ratio for leg in spec.legs)
    total_commission = float(contracts * n_legs) * opt_cfg.commission_per_contract
    dte_cal = (spec.expiration - entry_time.date()).days
    use_synthetic_reprice = isinstance(chain_port, CausalSyntheticChainAdapter)
    entry_iv = spec.entry_iv if spec.entry_iv > 0.0 else 0.30

    def _mark_exit(spot_px: float, ts: pd.Timestamp, *, is_stop: bool) -> float:
        slip_mult = opt_cfg.stop_slippage_mult if is_stop else 1.0
        snap: OptionChainSnapshot | None = None
        if not use_synthetic_reprice:
            snap = chain_port.get_chain(
                symbol,
                ts,
                spot_px,
                causal_iv=hv_arg,
                min_dte=0,
                max_dte=max(60, dte_cal + 5),
            )

        t_rem = years_to_expiry(ts, spec.expiration)
        exit_val = 0.0
        for leg in spec.legs:
            matched = (
                snap.find_contract(leg.contract.right, leg.contract.strike, spec.expiration)
                if snap is not None
                else None
            )
            if matched is not None and matched.mid >= 0.0:
                mid = matched.mid
                half_sp = (
                    matched.half_spread
                    if matched.half_spread > 0.0
                    else max(opt_cfg.min_half_spread, opt_cfg.spread_pct_of_mid * mid)
                )
            else:
                mid = bs_price(
                    spot_px,
                    leg.contract.strike,
                    t_rem,
                    opt_cfg.risk_free_rate,
                    entry_iv,
                    leg.contract.right,
                )
                half_sp = max(opt_cfg.min_half_spread, opt_cfg.spread_pct_of_mid * mid)

            if leg.side == "buy":
                leg_close_px = max(0.0, mid - half_sp * slip_mult)
                exit_val += leg_close_px * float(leg.ratio)
            else:
                leg_close_px = mid + half_sp * slip_mult
                exit_val -= leg_close_px * float(leg.ratio)
        return exit_val

    target_1 = (
        entry_price + scale1_r * risk_per_share
        if is_long
        else entry_price - scale1_r * risk_per_share
    )
    target_2 = (
        entry_price + scale2_r * risk_per_share
        if is_long
        else entry_price - scale2_r * risk_per_share
    )

    remaining = contracts
    active_stop = stop_price
    scale1_hit = False
    scale2_hit = False
    gross_pnl = 0.0
    mfe_r = 0.0
    mae_r = 0.0
    bars_held = 0
    exit_time = cast(pd.Timestamp, entry_time + bar_timedelta)
    exit_reason = "eod_flatten"

    def _close_tranche(qty: int, exit_val: float) -> None:
        nonlocal remaining, gross_pnl, total_commission
        if qty <= 0:
            return
        gross_pnl += (exit_val - entry_fill_val) * float(qty) * mult
        total_commission += float(qty * n_legs) * opt_cfg.commission_per_contract
        remaining -= qty

    def _settle_exit(
        spot_px: float,
        bar_end_ts: pd.Timestamp,
        reason: str,
        *,
        is_stop: bool,
        precomputed_exit_val: float | None = None,
    ) -> None:
        nonlocal exit_time, exit_reason
        ex_val = (
            precomputed_exit_val
            if precomputed_exit_val is not None
            else _mark_exit(spot_px, bar_end_ts, is_stop=is_stop)
        )
        _close_tranche(remaining, ex_val)
        exit_time = bar_end_ts
        exit_reason = reason

    last_idx = len(timestamps) - 1
    for k in range(entry_idx, len(timestamps)):
        bars_held += 1
        b_open = float(opens[k])
        b_high = float(highs[k])
        b_low = float(lows[k])
        b_close = float(closes[k])
        b_ema = float(emas[k])
        b_time = str(bar_times[k])
        bar_end_ts = cast(pd.Timestamp, timestamps[k] + bar_timedelta)

        fav_excursion = (b_high - entry_price) if is_long else (entry_price - b_low)
        adv_excursion = (entry_price - b_low) if is_long else (b_high - entry_price)
        mfe_r = max(mfe_r, fav_excursion / risk_per_share)
        mae_r = max(mae_r, adv_excursion / risk_per_share)

        # 1. Underlying active stop-loss (initial or breakeven) evaluated first.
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

        # 2. Optional option-level stop-loss at adverse intrabar spot extreme.
        if opt_cfg.option_stop_loss_pct is not None and remaining > 0:
            adv_spot = b_low if is_long else b_high
            adv_exit_val = _mark_exit(adv_spot, bar_end_ts, is_stop=True)
            opt_ret_adv = (adv_exit_val - entry_fill_val) / pnl_basis
            if opt_ret_adv <= -opt_cfg.option_stop_loss_pct:
                _settle_exit(
                    adv_spot,
                    bar_end_ts,
                    "option_stop_loss",
                    is_stop=True,
                    precomputed_exit_val=adv_exit_val,
                )
                break

        # 3. Scale 1 at 1.5R (underlying trade-through required) + move stop to BE.
        if not scale1_hit:
            hit_s1 = (
                b_high >= target_1 + limit_trade_through - 1e-9
                if is_long
                else b_low <= target_1 - limit_trade_through + 1e-9
            )
            if hit_s1:
                scale1_hit = True
                active_stop = entry_price
                if contracts >= 2:
                    qty1 = min(remaining, max(1, int(round(contracts * scale1_pct))))
                    _close_tranche(qty1, _mark_exit(target_1, bar_end_ts, is_stop=False))
                    if remaining <= 0:
                        exit_time = bar_end_ts
                        exit_reason = "scale1_full"
                        break

                if conservative_same_bar_be:
                    if k == entry_idx:
                        be_breach = (b_low < active_stop) if is_long else (b_high > active_stop)
                    else:
                        be_breach = (b_low <= active_stop) if is_long else (b_high >= active_stop)
                    if be_breach:
                        _settle_exit(active_stop, bar_end_ts, "same_bar_be_stop", is_stop=True)
                        break

        # 4. Scale 2 at 2.5R (underlying trade-through required) -> activate EMA runner trail.
        if scale1_hit and not scale2_hit and remaining > 0:
            hit_s2 = (
                b_high >= target_2 + limit_trade_through - 1e-9
                if is_long
                else b_low <= target_2 - limit_trade_through + 1e-9
            )
            if hit_s2:
                scale2_hit = True
                if contracts >= 2:
                    qty2 = min(remaining, max(1, int(round(contracts * scale2_pct))))
                    _close_tranche(qty2, _mark_exit(target_2, bar_end_ts, is_stop=False))
                    if remaining <= 0:
                        exit_time = bar_end_ts
                        exit_reason = "scale2_full"
                        break

        # 5. Optional option-level profit target evaluated at bar close.
        if opt_cfg.option_profit_target_pct is not None and remaining > 0:
            close_exit_val = _mark_exit(b_close, bar_end_ts, is_stop=False)
            opt_ret_close = (close_exit_val - entry_fill_val) / pnl_basis
            if opt_ret_close >= opt_cfg.option_profit_target_pct:
                _settle_exit(
                    b_close,
                    bar_end_ts,
                    "option_profit_target",
                    is_stop=False,
                    precomputed_exit_val=close_exit_val,
                )
                break

        # 6. Time Stop (30 minutes elapsed, Scale 1 not hit, MFE < 0.50R).
        if (
            bars_held == time_stop_bars
            and not scale1_hit
            and mfe_r < time_stop_min_mfe_r
            and remaining > 0
        ):
            _settle_exit(b_close, bar_end_ts, "time_stop", is_stop=False)
            break

        # 7. Runner 9-EMA close trail once Scale 2 completes.
        if scale2_hit and remaining > 0 and np.isfinite(b_ema):
            ema_breach = (b_close < b_ema) if is_long else (b_close > b_ema)
            if ema_breach:
                _settle_exit(b_close, bar_end_ts, "ema_trail", is_stop=False)
                break

        # 8. Hard EOD flatten at 15:50 ET (or final session bar).
        if (b_time >= eod_flatten_time or k == last_idx) and remaining > 0:
            _settle_exit(b_close, bar_end_ts, "eod_flatten", is_stop=False)
            break

    actual_dollar_risk = float(contracts) * max_risk_per_contract
    net_pnl = gross_pnl - total_commission
    r_multiple = net_pnl / actual_dollar_risk if actual_dollar_risk > 0.0 else 0.0

    return TradeRecord(
        symbol=symbol,
        direction=direction,
        session_date=session_date,
        trigger_time=trigger_time,
        entry_time=entry_time,
        exit_time=exit_time,
        entry_price=entry_price,
        entry_fill_price=entry_fill_val,
        stop_price=stop_price,
        risk_per_share=risk_per_share,
        atr14=atr14,
        session_rvol=session_rvol,
        bar_rvol=bar_rvol,
        vwap_dist_atr=vwap_dist_atr,
        disp_atr=disp_atr,
        shares=contracts,
        risk_shares=risk_contracts,
        max_vol_shares=bp_contracts,
        volume_capped=bp_contracts < risk_contracts,
        planned_dollar_risk=dollar_risk,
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
        entry_notional=actual_dollar_risk,
        instrument=opt_cfg.instrument,
        option_structure=spec.structure,
        contracts=contracts,
        dte=dte_cal,
        entry_iv=spec.entry_iv,
        entry_delta=spec.entry_delta,
        long_strike=spec.long_strike,
        short_strike=spec.short_strike,
        entry_credit_debit=entry_fill_val,
        max_risk=actual_dollar_risk,
    )
