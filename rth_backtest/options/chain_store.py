"""Unified Option Chain Port seam with causal synthetic and historical file adapters."""

from __future__ import annotations

import gc
import json
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

from rth_backtest._rust_bridge import (
    ExtractEmInputsTuple,
    Mark1mWindowTuple,
    MarkPositionTuple,
    RustContractSelectionResultProtocol,
    RustCsrChainStoreProtocol,
    RustGexResultProtocol,
    RustSyntheticChainGeneratorProtocol,
    SyntheticLegTuple,
    get_rust_core,
    is_rust_enabled,
)
from rth_backtest.bar_store import ET_TZ
from rth_backtest.options.pricing import (
    TRADING_DAYS_PER_YEAR,
    OptionRight,
    add_trading_days,
    bs_greeks,
    bs_price,
    calendar_years_to_expiry,
    round_strike,
    strike_increment,
    to_et_timestamp,
    trading_days_to_expiry,
    trading_session_dte,
    years_to_expiry,
)

if TYPE_CHECKING:
    from rth_backtest.strategies.institutional_short_dte.config import (
        DteTierName,
        InstitutionalOptionsConfig,
        Layer1Config,
        RiskLimitsConfig,
    )
    from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
        OpenOptionPosition,
        RunnerLockOrder,
        SelectedOptionPlan,
    )
    from rth_backtest.strategies.institutional_short_dte.regime import (
        CalendarGateState,
        GexRegimeState,
    )
    from rth_backtest.strategies.institutional_short_dte.signals import TradeDirection


def _format_occ_symbol(underlying: str, expiration: date, right: OptionRight, strike: float) -> str:
    """Build a canonical 21-character OCC option contract identifier."""
    root = underlying.strip().upper()[:6].ljust(6)
    strike_mills = int(round(strike * 1000.0))
    return f"{root}{expiration:%y%m%d}{right}{strike_mills:08d}"


@dataclass(frozen=True, slots=True)
class OptionContract:
    """Immutable point-in-time option contract quote and Greeks (Section 1.2 schema)."""

    as_of_et: pd.Timestamp
    underlying: str
    spot_price: float
    option_symbol: str
    expiration: date
    dte_calendar: int
    dte_trading: float
    right: OptionRight
    strike: float
    bid: float
    ask: float
    mid: float
    iv: float
    delta: float
    gamma: float
    theta: float
    vega: float
    open_interest: int
    volume: int

    @property
    def spread(self) -> float:
        """Return bid-ask spread in dollars."""
        return max(0.0, self.ask - self.bid)

    @property
    def half_spread(self) -> float:
        """Return half of the bid-ask spread in dollars."""
        return 0.5 * self.spread


@dataclass(frozen=True)
class OptionChainSnapshot:
    """Point-in-time option chain snapshot stamped as of ``as_of_et``."""

    as_of_et: pd.Timestamp
    underlying: str
    spot_price: float
    contracts: tuple[OptionContract, ...]
    _contract_lookup: dict[tuple[OptionRight, float, date], OptionContract] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )

    def expirations(self) -> tuple[date, ...]:
        """Return sorted unique expiration dates present in this snapshot."""
        return tuple(sorted({c.expiration for c in self.contracts}))

    def filter(
        self,
        *,
        right: OptionRight | None = None,
        expiration: date | None = None,
        min_dte_calendar: int | None = None,
        max_dte_calendar: int | None = None,
    ) -> tuple[OptionContract, ...]:
        """Filter contracts by right, expiration, and calendar DTE bounds."""
        out: list[OptionContract] = []
        for contract in self.contracts:
            if right is not None and contract.right != right:
                continue
            if expiration is not None and contract.expiration != expiration:
                continue
            if min_dte_calendar is not None and contract.dte_calendar < min_dte_calendar:
                continue
            if max_dte_calendar is not None and contract.dte_calendar > max_dte_calendar:
                continue
            out.append(contract)
        return tuple(out)

    def find_by_delta(
        self,
        right: OptionRight,
        target_delta: float,
        *,
        expiration: date | None = None,
    ) -> OptionContract | None:
        """Return the contract closest to ``target_delta`` (put magnitude or signed)."""
        pool = self.filter(right=right, expiration=expiration)
        if not pool:
            return None
        desired = -abs(target_delta) if right == "P" else abs(target_delta)
        return min(
            pool,
            key=lambda c: (
                abs(c.delta - desired),
                abs(c.strike - self.spot_price),
                c.strike,
            ),
        )

    def find_contract(
        self,
        right: OptionRight,
        strike: float,
        expiration: date,
    ) -> OptionContract | None:
        """Look up an exact ``(right, strike, expiration)`` contract."""
        lookup = self._contract_lookup
        if lookup is None:
            built: dict[tuple[OptionRight, float, date], OptionContract] = {}
            for contract in self.contracts:
                key = (contract.right, round(contract.strike, 4), contract.expiration)
                if key not in built:
                    built[key] = contract
            object.__setattr__(self, "_contract_lookup", built)
            lookup = built

        hit = lookup.get((right, round(strike, 4), expiration))
        if hit is not None and math.isclose(hit.strike, strike, rel_tol=1e-6, abs_tol=1e-4):
            return hit

        for contract in self.contracts:
            if (
                contract.right == right
                and contract.expiration == expiration
                and math.isclose(contract.strike, strike, rel_tol=1e-6, abs_tol=1e-4)
            ):
                return contract
        return None


@dataclass(frozen=True)
class OptionLeg:
    """Single leg of a single-leg or multi-leg option position."""

    contract: OptionContract
    side: Literal["buy", "sell"]
    ratio: int = 1

    def __post_init__(self) -> None:
        if self.side not in ("buy", "sell"):
            raise ValueError(f"OptionLeg side must be 'buy' or 'sell', got '{self.side}'")
        if self.ratio <= 0:
            raise ValueError(f"OptionLeg ratio must be positive, got {self.ratio}")


@dataclass(frozen=True)
class OptionPositionSpec:
    """Resolved option structure specification prior to fill simulation."""

    structure: Literal["long_option", "debit_spread", "credit_spread"]
    direction: Literal["long", "short"]
    legs: tuple[OptionLeg, ...]
    expiration: date
    long_strike: float
    short_strike: float | None
    entry_iv: float
    entry_delta: float


class OptionChainPort(Protocol):
    """Port interface for point-in-time option chain lookup (synthetic or historical)."""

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
        """Return a strictly causal ``OptionChainSnapshot`` as of ``as_of_et``."""
        ...


@dataclass(frozen=True, slots=True)
class _SelectionDispatch:
    tier_name: DteTierName
    exec_sym: str
    max_hold_minutes: int
    params: tuple[
        bool,
        bool,
        bool,
        bool,
        int | None,
        int,
        int,
        float,
        float,
        int,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        int,
        float,
        float,
        float | None,
        bool,
        bool,
        float | None,
        bool,
        bool,
        float,
        float,
        float,
        float,
        float | None,
        float | None,
        float | None,
        float | None,
        float | None,
    ]


def _resolve_selection_dispatch(
    symbol: str,
    direction: TradeDirection,
    config: InstitutionalOptionsConfig,
    *,
    dte_tier: DteTierName | None,
    calendar_gate: CalendarGateState | None,
    vix_value: float | None,
    entry_iv_rank: float | None,
    atm_iv: float | None,
    target_t2: float | None,
) -> _SelectionDispatch:
    from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
        resolve_execution_symbol,
    )

    l3 = config.layer3
    risk = config.risk
    use_credit_spread = False
    force_debit_spread = False
    reject_credit_iv_below_min = False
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
                reject_credit_iv_below_min = True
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
    exec_sym = resolve_execution_symbol(
        symbol,
        config.execution_vehicle,
        account_equity=config.account_equity,
        large_account_spx_threshold=l3.large_account_spx_threshold,
    )

    if direction == "PUT":
        d_min, d_max = tier_cfg.put_delta_min, tier_cfg.put_delta_max
        max_hold = tier_cfg.max_hold_minutes_put
        ds_long = l3.debit_spread_put_long_delta
        ds_short = l3.debit_spread_put_short_delta
    else:
        d_min, d_max = tier_cfg.call_delta_min, tier_cfg.call_delta_max
        max_hold = tier_cfg.max_hold_minutes_call
        ds_long = l3.debit_spread_call_long_delta
        ds_short = l3.debit_spread_call_short_delta

    params = (
        direction == "CALL",
        use_credit_spread,
        force_debit_spread,
        reject_credit_iv_below_min,
        min_allowed_exp.toordinal() if min_allowed_exp is not None else None,
        int(tier_cfg.dte_min),
        int(tier_cfg.dte_max),
        float(d_min),
        float(d_max),
        int(l3.min_option_open_interest),
        float(l3.max_option_spread_dollars),
        float(l3.max_option_spread_pct_of_mid),
        float(l3.credit_spread_max_leg_spread_dollars),
        float(l3.credit_spread_max_leg_spread_pct_of_mid),
        float(l3.credit_spread_put_short_delta[0]),
        float(l3.credit_spread_put_short_delta[1]),
        float(l3.spread_width_min_dollars),
        float(l3.spread_width_max_dollars),
        float(l3.min_credit_dollars),
        float(l3.min_credit_to_width_ratio),
        float(risk.option_tick_size),
        float(risk.entry_limit_mid_offset),
        int(risk.contract_multiplier),
        float(l3.high_iv_rank_threshold),
        float(l3.high_vix_spread_threshold),
        (
            float(l3.high_atm_iv_spread_threshold)
            if l3.high_atm_iv_spread_threshold is not None
            else None
        ),
        bool(l3.allow_high_iv_call_debit_spread),
        bool(l3.allow_high_iv_put_debit_spread),
        (
            float(l3.debit_spread_max_leg_spread_dollars)
            if l3.debit_spread_max_leg_spread_dollars is not None
            else None
        ),
        bool(l3.enforce_debit_spread_delta_band),
        bool(l3.debit_spread_fallback_to_long_option),
        float(ds_long[0]),
        float(ds_long[1]),
        float(ds_short[0]),
        float(ds_short[1]),
        float(l3.min_contract_iv_put) if l3.min_contract_iv_put is not None else None,
        float(vix_value) if vix_value is not None else None,
        float(entry_iv_rank) if entry_iv_rank is not None else None,
        float(atm_iv) if atm_iv is not None else None,
        float(target_t2) if target_t2 is not None else None,
    )
    return _SelectionDispatch(
        tier_name=tier_name,
        exec_sym=exec_sym,
        max_hold_minutes=max_hold,
        params=params,
    )


def _synthetic_leg_to_contract(
    leg: SyntheticLegTuple,
    *,
    as_of_et: pd.Timestamp,
    underlying: str,
    spot_price: float,
) -> OptionContract:
    (
        e_ord,
        d_cal,
        d_trad,
        is_c,
        strike,
        bid,
        ask,
        mid,
        iv_v,
        delta_v,
        gamma_v,
        theta_v,
        vega_v,
        oi,
        vol,
        opt_sym,
    ) = leg
    return OptionContract(
        as_of_et=as_of_et,
        underlying=underlying,
        spot_price=float(spot_price),
        option_symbol=opt_sym,
        expiration=date.fromordinal(e_ord),
        dte_calendar=d_cal,
        dte_trading=d_trad,
        right="C" if is_c else "P",
        strike=strike,
        bid=bid,
        ask=ask,
        mid=mid,
        iv=iv_v,
        delta=delta_v,
        gamma=gamma_v,
        theta=theta_v,
        vega=vega_v,
        open_interest=oi,
        volume=vol,
    )


def _build_selected_option_plan(
    res: RustContractSelectionResultProtocol,
    dispatch: _SelectionDispatch,
    direction: TradeDirection,
    primary_contract: OptionContract,
    secondary_contract: OptionContract | None,
) -> tuple[SelectedOptionPlan | None, str]:
    from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
        SelectedOptionPlan as _SelectedOptionPlan,
    )

    exp_date = date.fromordinal(res.exp_ord)
    structure = res.structure
    if structure == "credit_spread":
        if secondary_contract is None:
            return None, "OPTION_CREDIT_SPREAD_FILTER"
        short_leg_c = primary_contract
        long_leg_c = secondary_contract
        spec = OptionPositionSpec(
            structure="credit_spread",
            direction="long",
            legs=(
                OptionLeg(contract=short_leg_c, side="sell", ratio=1),
                OptionLeg(contract=long_leg_c, side="buy", ratio=1),
            ),
            expiration=exp_date,
            long_strike=res.long_strike,
            short_strike=res.short_strike,
            entry_iv=res.entry_iv,
            entry_delta=res.entry_delta,
        )
        selection_reason = (
            f"{dispatch.tier_name} Bull Put credit spread "
            f"{short_leg_c.strike}/{long_leg_c.strike} "
            f"cr={res.entry_limit_price:.2f}"
        )
    elif structure == "debit_spread":
        if secondary_contract is None:
            return None, "OPTION_SPREAD_DELTA_BAND_MISSING"
        long_leg_c = primary_contract
        short_leg_c = secondary_contract
        spec = OptionPositionSpec(
            structure="debit_spread",
            direction="long" if direction == "CALL" else "short",
            legs=(
                OptionLeg(contract=long_leg_c, side="buy", ratio=1),
                OptionLeg(contract=short_leg_c, side="sell", ratio=1),
            ),
            expiration=exp_date,
            long_strike=res.long_strike,
            short_strike=res.short_strike,
            entry_iv=res.entry_iv,
            entry_delta=res.entry_delta,
        )
        selection_reason = (
            f"High-IV {direction} debit spread "
            f"{long_leg_c.strike}/{short_leg_c.strike}"
        )
    else:
        chosen = primary_contract
        spec = OptionPositionSpec(
            structure="long_option",
            direction="long" if direction == "CALL" else "short",
            legs=(OptionLeg(contract=chosen, side="buy", ratio=1),),
            expiration=exp_date,
            long_strike=res.long_strike,
            short_strike=None,
            entry_iv=res.entry_iv,
            entry_delta=res.entry_delta,
        )
        selection_reason = (
            f"{dispatch.tier_name} {direction} delta={abs(chosen.delta):.2f} "
            f"exp={chosen.expiration.isoformat()}"
        )

    return (
        _SelectedOptionPlan(
            execution_symbol=dispatch.exec_sym,
            position_spec=spec,
            dte_tier=dispatch.tier_name,
            dte_calendar=res.dte_calendar,
            intended_max_hold_minutes=dispatch.max_hold_minutes,
            entry_limit_price=res.entry_limit_price,
            max_risk_per_contract_usd=res.max_risk_per_contract_usd,
            is_spread_substitution=res.is_spread_substitution,
            selection_reason=selection_reason,
            dte_trading_sessions=res.dte_trading_sessions,
        ),
        "",
    )


def _build_gex_regime_state(
    res: RustGexResultProtocol,
    sym: str,
    ts_et: pd.Timestamp,
) -> GexRegimeState:
    from rth_backtest.strategies.institutional_short_dte.regime import (
        GexRegimeLabel,
        StrikeGex,
    )
    from rth_backtest.strategies.institutional_short_dte.regime import (
        GexRegimeState as _GexRegimeState,
    )

    out_ts = _utc_ns_to_et_timestamp(res.matched_ns) if res.matched_ns is not None else ts_et
    per_strike = tuple(
        StrikeGex(
            strike=s[0],
            call_gex=s[1],
            put_gex=s[2],
            net_gex=s[3],
            call_oi=s[4],
            put_oi=s[5],
        )
        for s in res.per_strike
    )
    return _GexRegimeState(
        as_of_et=out_ts,
        underlying=sym,
        spot_price=res.resolved_spot,
        per_strike=per_strike,
        total_gex=res.total_gex,
        intraday_total_gex=res.intraday_total_gex,
        put_wall=res.put_wall,
        call_wall=res.call_wall,
        gamma_flip=res.gamma_flip,
        regime=cast(GexRegimeLabel, res.regime),
        sizing_multiplier=res.sizing_mult,
        used_vix_proxy=res.used_vix_proxy,
        intraday_put_wall=res.intraday_put_wall,
        intraday_call_wall=res.intraday_call_wall,
        intraday_max_pain=res.intraday_max_pain,
    )


class CausalSyntheticChainAdapter:
    """Synthetic Black-Scholes chain generator parameterized by strictly causal HV."""

    def __init__(
        self,
        *,
        iv_rv_multiplier: float = 1.10,
        risk_free_rate: float = 0.045,
        dividend_yield: float = 0.0,
        min_half_spread: float = 0.03,
        spread_pct_of_mid: float = 0.005,
        default_rv: float = 0.30,
        min_iv: float = 0.05,
        max_iv: float = 3.00,
        dte_grid: Sequence[int] = (0, 1, 2, 3, 5, 7, 10, 14, 21, 30, 45),
        num_strikes_each_side: int = 15,
    ) -> None:
        if iv_rv_multiplier <= 0.0:
            raise ValueError("iv_rv_multiplier must be positive")
        if min_half_spread < 0.0 or spread_pct_of_mid < 0.0:
            raise ValueError("Spread parameters must be non-negative")
        if num_strikes_each_side < 1:
            raise ValueError("num_strikes_each_side must be >= 1")

        self.iv_rv_multiplier = float(iv_rv_multiplier)
        self.risk_free_rate = float(risk_free_rate)
        self.dividend_yield = float(dividend_yield)
        self.min_half_spread = float(min_half_spread)
        self.spread_pct_of_mid = float(spread_pct_of_mid)
        self.default_rv = float(default_rv)
        self.min_iv = float(min_iv)
        self.max_iv = float(max_iv)
        self.dte_grid = tuple(sorted({int(d) for d in dte_grid if d >= 0}))
        self.num_strikes_each_side = int(num_strikes_each_side)
        self._rust_gen: RustSyntheticChainGeneratorProtocol | None = None

    def _get_rust_gen(self) -> RustSyntheticChainGeneratorProtocol | None:
        if not is_rust_enabled():
            return None
        if self._rust_gen is not None:
            return self._rust_gen
        core = get_rust_core()
        if core is None:
            return None
        gen = core.RustSyntheticChainGenerator(
            self.iv_rv_multiplier,
            self.risk_free_rate,
            self.dividend_yield,
            self.min_half_spread,
            self.spread_pct_of_mid,
            self.default_rv,
            self.min_iv,
            self.max_iv,
            list(self.dte_grid),
            self.num_strikes_each_side,
        )
        self._rust_gen = gen
        return gen

    def _resolve_iv(self, causal_iv: float | None) -> float:
        rv = (
            float(causal_iv)
            if causal_iv is not None and math.isfinite(causal_iv) and causal_iv > 0.0
            else self.default_rv
        )
        return min(max(rv * self.iv_rv_multiplier, self.min_iv), self.max_iv)

    def _build_expirations(self, as_of: pd.Timestamp, min_dte: int, max_dte: int) -> list[date]:
        base_date = as_of.date()
        expirations: list[date] = []
        seen: set[date] = set()
        for trading_dte in self.dte_grid:
            exp_date = add_trading_days(base_date, trading_dte)
            cal_dte = (exp_date - base_date).days
            if min_dte <= cal_dte <= max_dte and exp_date not in seen:
                expirations.append(exp_date)
                seen.add(exp_date)

        if not expirations and min_dte >= 0:
            fallback_exp = add_trading_days(base_date, min_dte)
            expirations.append(fallback_exp)
        return sorted(expirations)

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
        """Synthesize a multi-expiration, multi-strike option chain snapshot."""
        if spot_price <= 0.0 or not math.isfinite(spot_price):
            raise ValueError(f"spot_price must be finite and > 0, got {spot_price}")

        ts_et = to_et_timestamp(as_of_et)
        sym = underlying.strip().upper()
        rust_gen = self._get_rust_gen()
        if rust_gen is not None:
            cols = rust_gen.synthesize_columns_at_ns(
                sym,
                _timestamp_to_utc_ns(ts_et),
                float(spot_price),
                float(causal_iv) if causal_iv is not None else None,
                int(min_dte),
                int(max_dte),
            )
            sp_f = float(spot_price)
            date_from_ord = date.fromordinal
            contracts_rs = tuple(
                OptionContract(
                    as_of_et=ts_et,
                    underlying=sym,
                    spot_price=sp_f,
                    option_symbol=opt_sym,
                    expiration=date_from_ord(e_ord),
                    dte_calendar=d_cal,
                    dte_trading=d_trad,
                    right="C" if is_c == 1 else "P",
                    strike=k,
                    bid=b,
                    ask=a,
                    mid=m,
                    iv=iv_v,
                    delta=dlt,
                    gamma=gam,
                    theta=th,
                    vega=vg,
                    open_interest=oi,
                    volume=vol,
                )
                for (
                    e_ord,
                    d_cal,
                    d_trad,
                    is_c,
                    k,
                    b,
                    a,
                    m,
                    iv_v,
                    dlt,
                    gam,
                    th,
                    vg,
                    oi,
                    vol,
                    opt_sym,
                ) in zip(
                    cols.exp_ord,
                    cols.dte_calendar,
                    cols.dte_trading,
                    cols.is_call,
                    cols.strike,
                    cols.bid,
                    cols.ask,
                    cols.mid,
                    cols.iv,
                    cols.delta,
                    cols.gamma,
                    cols.theta,
                    cols.vega,
                    cols.open_interest,
                    cols.volume,
                    cols.option_symbol,
                    strict=True,
                )
            )
            return OptionChainSnapshot(
                as_of_et=ts_et,
                underlying=sym,
                spot_price=sp_f,
                contracts=contracts_rs,
            )

        iv = self._resolve_iv(causal_iv)
        expirations = self._build_expirations(ts_et, min_dte, max_dte)
        if not expirations:
            return OptionChainSnapshot(
                as_of_et=ts_et,
                underlying=sym,
                spot_price=spot_price,
                contracts=(),
            )

        step = strike_increment(spot_price)
        atm = round_strike(spot_price, spot_price, increment=step)
        max_t = max(
            trading_days_to_expiry(ts_et, exp) / TRADING_DAYS_PER_YEAR
            for exp in expirations
        )
        sigma_span = 2.5 * iv * math.sqrt(max(max_t, 1.0 / TRADING_DAYS_PER_YEAR)) * spot_price
        n_side = max(self.num_strikes_each_side, int(math.ceil(sigma_span / step)))
        strikes = sorted(
            {
                round(max(step, atm + offset * step), 6)
                for offset in range(-n_side, n_side + 1)
                if atm + offset * step > 0.0
            }
        )

        contracts: list[OptionContract] = []
        base_date = ts_et.date()
        for exp_date in expirations:
            cal_dte = (exp_date - base_date).days
            trad_dte = trading_days_to_expiry(ts_et, exp_date)
            t_years = trad_dte / TRADING_DAYS_PER_YEAR
            for strike in strikes:
                moneyness_dist = abs(strike - spot_price) / spot_price
                oi = max(100, int(round(5000.0 * math.exp(-3.0 * moneyness_dist))))
                vol = max(20, oi // 4)
                for right in ("C", "P"):
                    opt_right = cast(OptionRight, right)
                    mid = bs_price(
                        spot_price,
                        strike,
                        t_years,
                        self.risk_free_rate,
                        iv,
                        opt_right,
                        dividend_yield=self.dividend_yield,
                    )
                    greeks = bs_greeks(
                        spot_price,
                        strike,
                        t_years,
                        self.risk_free_rate,
                        iv,
                        opt_right,
                        dividend_yield=self.dividend_yield,
                    )
                    half_sp = max(self.min_half_spread, self.spread_pct_of_mid * mid)
                    bid = max(0.0, mid - half_sp)
                    ask = mid + half_sp
                    contracts.append(
                        OptionContract(
                            as_of_et=ts_et,
                            underlying=sym,
                            spot_price=float(spot_price),
                            option_symbol=_format_occ_symbol(sym, exp_date, opt_right, strike),
                            expiration=exp_date,
                            dte_calendar=cal_dte,
                            dte_trading=trad_dte,
                            right=opt_right,
                            strike=float(strike),
                            bid=float(bid),
                            ask=float(ask),
                            mid=float(mid),
                            iv=float(iv),
                            delta=float(greeks.delta),
                            gamma=float(greeks.gamma),
                            theta=float(greeks.theta),
                            vega=float(greeks.vega),
                            open_interest=oi,
                            volume=vol,
                        )
                    )

        return OptionChainSnapshot(
            as_of_et=ts_et,
            underlying=sym,
            spot_price=float(spot_price),
            contracts=tuple(contracts),
        )

    def compute_gex_fast(
        self,
        underlying: str,
        as_of_et: pd.Timestamp,
        spot_price: float,
        *,
        causal_iv: float | None = None,
        config: Layer1Config | None = None,
        vix_value: float | None = None,
        min_dte: int = 0,
        max_dte: int = 14,
    ) -> GexRegimeState:
        """Compute ``GexRegimeState`` via Rust synthetic generator with Python fallback."""
        from rth_backtest.strategies.institutional_short_dte.config import Layer1Config as _L1Cfg
        from rth_backtest.strategies.institutional_short_dte.regime import compute_gex_profile

        cfg = config or _L1Cfg()
        ts_et = to_et_timestamp(as_of_et)
        sym = underlying.strip().upper()
        rust_gen = self._get_rust_gen()
        if rust_gen is not None:
            res = rust_gen.compute_gex_at_ns(
                _timestamp_to_utc_ns(ts_et),
                float(spot_price),
                float(causal_iv) if causal_iv is not None else None,
                int(min_dte),
                int(max_dte),
                int(cfg.gex_dte_min),
                int(cfg.gex_dte_max),
                int(cfg.gex_intraday_dte_max),
                float(cfg.dealer_sign_convention),
                float(cfg.gamma_flip_span_pct),
                float(cfg.gamma_flip_grid_step),
                float(cfg.risk_free_rate),
                float(cfg.dividend_yield),
                float(cfg.positive_gex_sizing_mult),
                float(vix_value) if vix_value is not None else None,
                float(cfg.vix_negative_gex_threshold),
                float(cfg.vix_positive_gex_threshold),
            )
            return _build_gex_regime_state(res, sym, ts_et)

        snap = self.get_chain(
            sym, ts_et, spot_price, causal_iv=causal_iv, min_dte=min_dte, max_dte=max_dte
        )
        return compute_gex_profile(snap, config=cfg, vix_value=vix_value)

    def extract_em_inputs_fast(
        self,
        underlying: str,
        as_of_et: pd.Timestamp,
        spot_price: float,
        fallback_iv: float,
        *,
        causal_iv: float | None = None,
        min_dte: int = 0,
        max_dte: int = 14,
    ) -> ExtractEmInputsTuple:
        """Extract ``(has_contracts, atm_iv, straddle_1d_mid)`` via Rust synthetic generator."""
        ts_et = to_et_timestamp(as_of_et)
        sym = underlying.strip().upper()
        eff_causal_iv = fallback_iv if causal_iv is None else causal_iv
        rust_gen = self._get_rust_gen()
        if rust_gen is not None:
            return rust_gen.extract_em_inputs_at_ns(
                _timestamp_to_utc_ns(ts_et),
                float(spot_price),
                float(eff_causal_iv) if eff_causal_iv is not None else None,
                float(fallback_iv),
                int(min_dte),
                int(max_dte),
            )

        from rth_backtest.strategies.institutional_short_dte.runner import (
            _extract_chain_em_inputs,
        )

        snap = self.get_chain(
            sym, ts_et, spot_price, causal_iv=eff_causal_iv, min_dte=min_dte, max_dte=max_dte
        )
        em_iv, straddle_map = _extract_chain_em_inputs(snap, spot_price, fallback_iv)
        straddle_1d = straddle_map.get(1.0) if straddle_map is not None else None
        return (bool(snap.contracts), em_iv, straddle_1d)

    def compute_iv_term_ratio_fast(
        self,
        underlying: str,
        as_of_et: pd.Timestamp,
        spot_price: float,
        *,
        causal_iv: float | None = None,
        min_dte: int = 0,
        max_dte: int = 14,
    ) -> float | None:
        """Compute ATM IV term ratio via Rust synthetic generator with Python fallback."""
        ts_et = to_et_timestamp(as_of_et)
        sym = underlying.strip().upper()
        rust_gen = self._get_rust_gen()
        if rust_gen is not None:
            return rust_gen.compute_iv_term_ratio_at_ns(
                _timestamp_to_utc_ns(ts_et),
                float(spot_price),
                float(causal_iv) if causal_iv is not None else None,
                int(min_dte),
                int(max_dte),
            )

        from rth_backtest.strategies.institutional_short_dte.regime import (
            compute_chain_iv_term_ratio,
        )

        snap = self.get_chain(
            sym, ts_et, spot_price, causal_iv=causal_iv, min_dte=min_dte, max_dte=max_dte
        )
        return compute_chain_iv_term_ratio(snap)

    def mark_position_direct_fast(
        self,
        underlying: str,
        as_of_et: pd.Timestamp,
        *,
        right: OptionRight,
        expiration: date,
        long_strike: float,
        short_strike: float | None,
        is_credit_spread: bool,
        spot_price: float,
        causal_iv: float | None = None,
    ) -> tuple[float, float, float]:
        """Direct O(1) synthetic BS mark matching empty-chain ``_mark_position_quotes``."""
        del underlying
        ts_et = to_et_timestamp(as_of_et)
        rust_gen = self._get_rust_gen()
        if rust_gen is not None:
            return rust_gen.mark_position_at_ns(
                _timestamp_to_utc_ns(ts_et),
                right == "C",
                expiration.toordinal(),
                float(long_strike),
                float(short_strike) if short_strike is not None else None,
                bool(is_credit_spread),
                float(spot_price),
                float(causal_iv) if causal_iv is not None else None,
            )

        t_rem = years_to_expiry(ts_et, expiration)
        iv = self._resolve_iv(causal_iv)

        def _reprice(strike_px: float, iv_fb: float) -> tuple[float, float, float, float]:
            iv_use = iv_fb if (math.isfinite(iv_fb) and iv_fb > 0.0) else 0.25
            m = bs_price(
                spot_price,
                strike_px,
                t_rem,
                self.risk_free_rate,
                iv_use,
                right,
                dividend_yield=self.dividend_yield,
            )
            hs = (
                max(self.min_half_spread, self.spread_pct_of_mid * m)
                if (t_rem > 0.0 and m > 0.0)
                else 0.0
            )
            return m, max(0.0, m - hs), m + hs, iv_use

        long_mid, long_bid, _, long_iv = _reprice(long_strike, iv)
        if short_strike is None:
            return (long_mid, long_bid, long_iv)
        short_mid, _, short_ask, short_iv_cur = _reprice(short_strike, long_iv)
        if is_credit_spread:
            width = abs(short_strike - long_strike)
            close_mid = min(width, max(0.0, short_mid - long_mid))
            close_ask = min(width, max(close_mid, short_ask - long_bid))
            return (close_mid, close_ask, short_iv_cur)
        return (max(0.0, long_mid - short_mid), max(0.0, long_bid - short_ask), long_iv)

    def mark_position_1m_window_fast(
        self,
        underlying: str,
        close_ts_et_seq: Sequence[pd.Timestamp],
        close_ts_ns_seq: Sequence[int],
        adverse_spots: Sequence[float],
        *,
        right: OptionRight,
        expiration: date,
        long_strike: float,
        short_strike: float | None,
        is_credit_spread: bool,
        causal_iv: float | None = None,
    ) -> list[Mark1mWindowTuple]:
        """Batch synthetic BS marks across a 1m window with Python fallback."""
        rust_gen = self._get_rust_gen()
        if rust_gen is not None:
            return rust_gen.mark_position_1m_window_at_ns(
                [int(v) for v in close_ts_ns_seq],
                [float(v) for v in adverse_spots],
                right == "C",
                expiration.toordinal(),
                float(long_strike),
                float(short_strike) if short_strike is not None else None,
                bool(is_credit_spread),
                float(causal_iv) if causal_iv is not None else None,
            )

        out: list[Mark1mWindowTuple] = []
        for k, (ts_item, spot_px) in enumerate(zip(close_ts_et_seq, adverse_spots, strict=True)):
            m, b, iv_v = self.mark_position_direct_fast(
                underlying,
                ts_item,
                right=right,
                expiration=expiration,
                long_strike=long_strike,
                short_strike=short_strike,
                is_credit_spread=is_credit_spread,
                spot_price=float(spot_px),
                causal_iv=causal_iv,
            )
            out.append((k, m, b, iv_v))
        return out

    def mark_position_fast(
        self,
        underlying: str,
        as_of_et: pd.Timestamp,
        *,
        right: OptionRight,
        expiration: date,
        long_strike: float,
        short_strike: float | None,
        is_credit_spread: bool,
        spot_price: float,
        causal_iv: float | None = None,
        entry_iv: float = 0.25,
        short_entry_iv: float | None = None,
        risk_free_rate: float = 0.045,
        dividend_yield: float = 0.0,
        min_half_spread: float = 0.01,
        spread_pct_of_mid: float = 0.002,
        use_calendar_time: bool = False,
        min_dte: int = 0,
        max_dte: int = 14,
    ) -> MarkPositionTuple:
        """Mark an option leg/spread on the synthetic chain grid with BS fallback."""
        ts_et = to_et_timestamp(as_of_et)
        sym = underlying.strip().upper()
        rust_gen = self._get_rust_gen()
        if rust_gen is not None:
            return rust_gen.mark_position_chain_at_ns(
                _timestamp_to_utc_ns(ts_et),
                int(min_dte),
                int(max_dte),
                right == "C",
                expiration.toordinal(),
                float(long_strike),
                float(short_strike) if short_strike is not None else None,
                bool(is_credit_spread),
                float(spot_price),
                float(causal_iv) if causal_iv is not None else None,
                float(entry_iv),
                float(short_entry_iv) if short_entry_iv is not None else None,
                float(risk_free_rate),
                float(dividend_yield),
                float(min_half_spread),
                float(spread_pct_of_mid),
                bool(use_calendar_time),
            )

        snap = self.get_chain(
            sym, ts_et, spot_price, causal_iv=causal_iv, min_dte=min_dte, max_dte=max_dte
        )
        t_rem = (
            calendar_years_to_expiry(ts_et, expiration)
            if use_calendar_time
            else years_to_expiry(ts_et, expiration)
        )

        def _valid_q(c: OptionContract | None) -> bool:
            return (
                c is not None
                and math.isfinite(c.bid)
                and math.isfinite(c.ask)
                and math.isfinite(c.mid)
                and c.bid >= 0.0
                and c.ask > 0.0
                and c.mid > 0.0
                and c.ask >= c.bid
            )

        def _reprice(strike_px: float, iv_fb: float) -> tuple[float, float, float, float]:
            iv_use = iv_fb if (math.isfinite(iv_fb) and iv_fb > 0.0) else 0.25
            m = bs_price(
                spot_price,
                strike_px,
                t_rem,
                risk_free_rate,
                iv_use,
                right,
                dividend_yield=dividend_yield,
            )
            hs = max(min_half_spread, spread_pct_of_mid * m) if (t_rem > 0.0 and m > 0.0) else 0.0
            return m, max(0.0, m - hs), m + hs, iv_use

        long_c = snap.find_contract(right, long_strike, expiration)
        if long_c is not None and _valid_q(long_c):
            long_mid, long_bid = long_c.mid, long_c.bid
            long_iv = long_c.iv if (math.isfinite(long_c.iv) and long_c.iv > 0.0) else entry_iv
            long_valid, long_raw_iv, long_hs = True, long_c.iv, long_c.half_spread
        else:
            long_mid, long_bid, _, long_iv = _reprice(long_strike, entry_iv)
            long_valid, long_raw_iv, long_hs = False, 0.0, 0.0

        if short_strike is None:
            return (long_mid, long_bid, long_iv, long_valid, long_raw_iv, long_hs, False, 0.0, 0.0)

        short_iv_fb = (
            short_entry_iv
            if (
                short_entry_iv is not None
                and math.isfinite(short_entry_iv)
                and short_entry_iv > 0.0
            )
            else long_iv
        )
        short_c = snap.find_contract(right, short_strike, expiration)
        if short_c is not None and _valid_q(short_c):
            short_mid, short_ask = short_c.mid, short_c.ask
            short_iv_cur = (
                short_c.iv
                if (math.isfinite(short_c.iv) and short_c.iv > 0.0)
                else short_iv_fb
            )
            short_valid, short_raw_iv, short_hs = True, short_c.iv, short_c.half_spread
        else:
            short_mid, _, short_ask, short_iv_cur = _reprice(short_strike, short_iv_fb)
            short_valid, short_raw_iv, short_hs = False, 0.0, 0.0

        if is_credit_spread:
            width = abs(short_strike - long_strike)
            close_mid = min(width, max(0.0, short_mid - long_mid))
            close_ask = min(width, max(close_mid, short_ask - long_bid))
            return (
                close_mid,
                close_ask,
                short_iv_cur,
                long_valid,
                long_raw_iv,
                long_hs,
                short_valid,
                short_raw_iv,
                short_hs,
            )
        return (
            max(0.0, long_mid - short_mid),
            max(0.0, long_bid - short_ask),
            long_iv,
            long_valid,
            long_raw_iv,
            long_hs,
            short_valid,
            short_raw_iv,
            short_hs,
        )

    def select_option_contract_fast(
        self,
        underlying: str,
        as_of_et: pd.Timestamp,
        spot_price: float,
        *,
        direction: TradeDirection,
        config: InstitutionalOptionsConfig,
        causal_iv: float | None = None,
        dte_tier: DteTierName | None = None,
        calendar_gate: CalendarGateState | None = None,
        vix_value: float | None = None,
        entry_iv_rank: float | None = None,
        atm_iv: float | None = None,
        target_t2: float | None = None,
        min_dte: int = 0,
        max_dte: int = 14,
    ) -> tuple[SelectedOptionPlan | None, str]:
        """Select option contract via Rust synthetic generator without materializing chain."""
        ts_et = to_et_timestamp(as_of_et)
        sym = underlying.strip().upper()
        rust_gen = self._get_rust_gen()
        if rust_gen is not None:
            dispatch = _resolve_selection_dispatch(
                sym,
                direction,
                config,
                dte_tier=dte_tier,
                calendar_gate=calendar_gate,
                vix_value=vix_value,
                entry_iv_rank=entry_iv_rank,
                atm_iv=atm_iv,
                target_t2=target_t2,
            )
            res = rust_gen.select_contract_at_ns(
                sym,
                _timestamp_to_utc_ns(ts_et),
                float(spot_price),
                float(causal_iv) if causal_iv is not None else None,
                int(min_dte),
                int(max_dte),
                *dispatch.params,
            )
            if not res.accepted or res.primary_leg is None:
                return None, res.reject_reason
            primary_c = _synthetic_leg_to_contract(
                res.primary_leg, as_of_et=ts_et, underlying=sym, spot_price=res.resolved_spot
            )
            secondary_c = (
                _synthetic_leg_to_contract(
                    res.secondary_leg,
                    as_of_et=ts_et,
                    underlying=sym,
                    spot_price=res.resolved_spot,
                )
                if res.secondary_leg is not None
                else None
            )
            return _build_selected_option_plan(res, dispatch, direction, primary_c, secondary_c)

        from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
            select_option_contract_with_reason,
        )

        snap = self.get_chain(
            sym, ts_et, spot_price, causal_iv=causal_iv, min_dte=min_dte, max_dte=max_dte
        )
        return select_option_contract_with_reason(
            symbol=sym,
            direction=direction,
            chain=snap,
            config=config,
            dte_tier=dte_tier,
            calendar_gate=calendar_gate,
            vix_value=vix_value,
            entry_iv_rank=entry_iv_rank,
            atm_iv=atm_iv,
            target_t2=target_t2,
        )

    def find_runner_lock_short_fast(
        self,
        position: OpenOptionPosition,
        *,
        current_long_mark: float,
        as_of_et: pd.Timestamp,
        spot_price: float,
        causal_iv: float | None = None,
        config: RiskLimitsConfig | None = None,
        min_dte: int = 0,
        max_dte: int = 14,
    ) -> tuple[RunnerLockOrder | None, float | None]:
        """Find best outer short leg for ``RUNNER_LOCK`` via Rust synthetic generator."""
        from rth_backtest.strategies.institutional_short_dte.config import (
            RiskLimitsConfig as _RiskLimitsConfig,
        )
        from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
            RunnerLockOrder as _RunnerLockOrder,
        )
        from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
            evaluate_free_spread_runner_lock,
        )

        cfg = config or _RiskLimitsConfig()
        if (
            position.runner_lock_active
            or position.short_strike is not None
            or position.remaining_contracts < 1
            or position.entry_fill_price <= 0.0
        ):
            return None, None
        gain_pct = (current_long_mark - position.entry_fill_price) / position.entry_fill_price
        req_gain = (
            cfg.runner_lock_put_gain_pct
            if position.direction == "PUT"
            else cfg.runner_lock_call_gain_pct
        )
        if gain_pct < req_gain:
            return None, None

        ts_et = to_et_timestamp(as_of_et)
        rust_gen = self._get_rust_gen()
        if rust_gen is not None:
            hit = rust_gen.find_runner_lock_short_at_ns(
                _timestamp_to_utc_ns(ts_et),
                float(spot_price),
                float(causal_iv) if causal_iv is not None else None,
                int(min_dte),
                int(max_dte),
                position.expiration.toordinal(),
                position.right == "C",
                float(position.long_strike),
                float(position.entry_fill_price),
                float(cfg.runner_lock_min_width),
                float(cfg.runner_lock_max_width),
                int(cfg.runner_lock_min_open_interest),
                float(cfg.runner_lock_max_spread_dollars),
                float(cfg.runner_lock_max_spread_pct_of_mid),
            )
            if hit is None:
                return None, None
            short_strike, short_bid, short_iv = hit
            order = _RunnerLockOrder(
                action="SELL_TO_OPEN",
                underlying=position.symbol,
                expiration=position.expiration,
                right=position.right,
                long_strike=position.long_strike,
                short_strike=short_strike,
                contracts=position.remaining_contracts,
                short_leg_bid=short_bid,
                original_entry_fill_price=position.entry_fill_price,
                net_locked_cost_basis=position.entry_fill_price - short_bid,
            )
            return order, short_iv

        snap = self.get_chain(
            position.symbol,
            ts_et,
            spot_price,
            causal_iv=causal_iv,
            min_dte=min_dte,
            max_dte=max_dte,
        )
        order = evaluate_free_spread_runner_lock(
            position,
            current_long_mark=current_long_mark,
            chain=snap,
            config=cfg,
        )
        if order is None:
            return None, None
        short_c = snap.find_contract(position.right, order.short_strike, position.expiration)
        return order, (short_c.iv if short_c is not None else None)


def _coerce_date(val: object) -> date:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    return cast(pd.Timestamp, pd.Timestamp(str(val))).date()


def _parse_as_of_et_value(raw: object) -> pd.Timestamp | None:
    """Parse raw ``as_of_et`` preserving naive ET wall time and converting tz-aware stamps."""
    if raw is None:
        return None
    if isinstance(raw, float) and not math.isfinite(raw):
        return None
    if isinstance(raw, (pd.Timestamp, datetime)):
        if pd.isna(raw):
            return None
        return to_et_timestamp(raw)
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "nat", "none"}:
        return None
    try:
        ts = cast(pd.Timestamp, pd.Timestamp(text))
    except (ValueError, TypeError):
        return None
    if pd.isna(ts):
        return None
    return to_et_timestamp(ts)


def _parse_optional_finite_float(raw: object) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val if math.isfinite(val) else None
    if pd.isna(cast(Any, raw)):
        return None
    try:
        val = float(cast(Any, raw))
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _finite_float_or_zero(raw: object) -> float:
    parsed = _parse_optional_finite_float(raw)
    return parsed if parsed is not None else 0.0


def _finite_int_or_zero(raw: object) -> int:
    parsed = _parse_optional_finite_float(raw)
    return int(parsed) if parsed is not None else 0


_MMAP_CACHE_SCHEMA_VERSION = 2
_ORDINAL_EPOCH_OFFSET = 719163  # date(1970, 1, 1).toordinal()
_CORE_ARRAY_NAMES: tuple[str, ...] = (
    "ts_ns",
    "indptr",
    "snap_spot",
    "exp_ord",
    "is_call",
    "strike",
    "bid",
    "ask",
    "mid",
    "iv",
    "delta",
    "gamma",
    "theta",
    "vega",
    "open_interest",
    "volume",
)


def _timestamp_to_utc_ns(ts: pd.Timestamp) -> int:
    return int(ts.tz_convert("UTC").as_unit("ns").value)


def _utc_ns_to_et_timestamp(ts_ns: int) -> pd.Timestamp:
    return cast(pd.Timestamp, pd.Timestamp(int(ts_ns), unit="ns", tz="UTC").tz_convert(ET_TZ))


def _parse_ts_column_to_utc_ns(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized ET timestamp parsing returning ``(utc_ns: int64, valid: bool)``."""
    n = len(series)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
    dtype = series.dtype
    if isinstance(dtype, pd.DatetimeTZDtype):
        dt_idx = pd.DatetimeIndex(series).tz_convert(ET_TZ).as_unit("ns")
        valid = np.asarray(pd.notna(dt_idx), dtype=bool)
        ts_ns = np.asarray(dt_idx.asi8, dtype=np.int64)
        return ts_ns, valid
    if pd.api.types.is_datetime64_any_dtype(dtype):
        dt_idx = pd.DatetimeIndex(series).tz_localize(ET_TZ).as_unit("ns")
        valid = np.asarray(pd.notna(dt_idx), dtype=bool)
        ts_ns = np.asarray(dt_idx.asi8, dtype=np.int64)
        return ts_ns, valid

    codes_raw, uniques = pd.factorize(series, sort=False)
    codes = np.asarray(codes_raw, dtype=np.int64)
    unique_ns = np.zeros(len(uniques), dtype=np.int64)
    unique_ok = np.zeros(len(uniques), dtype=bool)
    for idx, val in enumerate(uniques):
        parsed = _parse_as_of_et_value(val)
        if parsed is not None:
            unique_ns[idx] = _timestamp_to_utc_ns(parsed)
            unique_ok[idx] = True
    valid = np.zeros(n, dtype=bool)
    ts_ns = np.zeros(n, dtype=np.int64)
    in_range = codes >= 0
    valid[in_range] = unique_ok[codes[in_range]]
    ts_ns[in_range] = unique_ns[codes[in_range]]
    return ts_ns, valid


def _parse_expiration_column_to_ord(series: pd.Series) -> np.ndarray:
    """Vectorized expiration date parsing returning ``int32`` ordinals (``-1`` if invalid)."""
    n = len(series)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    dtype = series.dtype
    if isinstance(dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(dtype):
        dt_idx = pd.DatetimeIndex(series)
        if dt_idx.tz is not None:
            dt_idx = dt_idx.tz_localize(None)
        valid = np.asarray(pd.notna(dt_idx), dtype=bool)
        out = np.full(n, -1, dtype=np.int32)
        if np.any(valid):
            days_since_epoch = dt_idx.values[valid].astype("datetime64[D]").astype(np.int64)
            out[valid] = (days_since_epoch + _ORDINAL_EPOCH_OFFSET).astype(np.int32)
        return out

    codes_raw, uniques = pd.factorize(series, sort=False)
    codes = np.asarray(codes_raw, dtype=np.int64)
    unique_ords = np.full(len(uniques), -1, dtype=np.int32)
    for idx, val in enumerate(uniques):
        try:
            unique_ords[idx] = _coerce_date(val).toordinal()
        except (TypeError, ValueError):
            unique_ords[idx] = -1
    out = np.full(n, -1, dtype=np.int32)
    in_range = codes >= 0
    out[in_range] = unique_ords[codes[in_range]]
    return out


def _parse_right_column(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Parse option right column returning ``(is_call: uint8, valid: bool)``."""
    n = len(series)
    if n == 0:
        return np.empty(0, dtype=np.uint8), np.empty(0, dtype=bool)
    codes_raw, uniques = pd.factorize(series, sort=False)
    codes = np.asarray(codes_raw, dtype=np.int64)
    unique_is_call = np.zeros(len(uniques), dtype=np.uint8)
    unique_ok = np.zeros(len(uniques), dtype=bool)
    for idx, val in enumerate(uniques):
        txt = str(val).strip().upper()
        if txt == "C":
            unique_is_call[idx] = 1
            unique_ok[idx] = True
        elif txt == "P":
            unique_is_call[idx] = 0
            unique_ok[idx] = True
    is_call = np.zeros(n, dtype=np.uint8)
    valid = np.zeros(n, dtype=bool)
    in_range = codes >= 0
    is_call[in_range] = unique_is_call[codes[in_range]]
    valid[in_range] = unique_ok[codes[in_range]]
    return is_call, valid


def _to_float64_column(df: pd.DataFrame, col: str, *, default: float = float("nan")) -> np.ndarray:
    n = len(df)
    if col not in df.columns:
        return np.full(n, default, dtype=np.float64)
    raw = df[col]
    if pd.api.types.is_numeric_dtype(raw.dtype) and not pd.api.types.is_bool_dtype(raw.dtype):
        return np.asarray(raw.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)
    coerced = cast(pd.Series, pd.to_numeric(raw, errors="coerce"))
    return np.asarray(coerced.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)


def _finite_float64_or_zero(arr: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(arr), arr, 0.0).astype(np.float64, copy=False)


def _finite_int32_or_zero(arr: np.ndarray) -> np.ndarray:
    clean = np.where(np.isfinite(arr), arr, 0.0)
    return clean.astype(np.int32)


def _vectorized_trading_days_to_expiry(
    ts_ns: np.ndarray,
    exp_ord: np.ndarray,
) -> np.ndarray:
    """Vectorized ``trading_days_to_expiry()`` matching ``pricing.py`` bit-for-bit."""
    if len(ts_ns) == 0:
        return np.empty(0, dtype=np.float64)
    dt_et = pd.to_datetime(ts_ns, unit="ns", utc=True).tz_convert(ET_TZ)
    cur_dates_d = dt_et.tz_localize(None).values.astype("datetime64[D]")
    cur_ord = cur_dates_d.astype(np.int64) + _ORDINAL_EPOCH_OFFSET
    exp_ord_i64 = exp_ord.astype(np.int64)
    exp_dates_d = (exp_ord_i64 - _ORDINAL_EPOCH_OFFSET).astype("datetime64[D]")

    weekday = np.asarray(dt_et.day_of_week, dtype=np.int64)
    hour = np.asarray(dt_et.hour, dtype=np.float64)
    minute = np.asarray(dt_et.minute, dtype=np.float64)
    second = np.asarray(dt_et.second, dtype=np.float64)
    minute_of_day = hour * 60.0 + minute + second / 60.0

    today_rem = np.where(
        weekday < 5,
        np.where(
            minute_of_day <= 9.5 * 60.0,
            1.0,
            np.where(
                minute_of_day >= 16.0 * 60.0,
                0.0,
                (16.0 * 60.0 - minute_of_day) / 390.0,
            ),
        ),
        0.0,
    )

    out = np.zeros(len(ts_ns), dtype=np.float64)
    eq_mask = cur_ord == exp_ord_i64
    out[eq_mask] = today_rem[eq_mask]

    lt_mask = cur_ord < exp_ord_i64
    if np.any(lt_mask):
        start_plus1 = cur_dates_d[lt_mask] + np.timedelta64(1, "D")
        end_plus1 = exp_dates_d[lt_mask] + np.timedelta64(1, "D")
        future_bdays = np.busday_count(start_plus1, end_plus1).astype(np.float64)
        out[lt_mask] = today_rem[lt_mask] + future_bdays
    return out


@dataclass
class _ColumnarChainStore:
    """Compact CSR columnar representation of historical option chains for lazy materialization."""

    symbol: str
    ts_ns: np.ndarray
    indptr: np.ndarray
    snap_spot: np.ndarray
    exp_ord: np.ndarray
    is_call: np.ndarray
    strike: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    mid: np.ndarray
    iv: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    theta: np.ndarray
    vega: np.ndarray
    open_interest: np.ndarray
    volume: np.ndarray
    option_symbol_codes: np.ndarray | None = None
    option_symbol_table: tuple[str, ...] | None = None
    custom_dte_calendar: np.ndarray | None = None
    custom_dte_trading: np.ndarray | None = None
    _mmap_cache_dir: Path | None = None
    _rust_store: RustCsrChainStoreProtocol | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )
    materialized: dict[int, tuple[pd.Timestamp, float, tuple[OptionContract, ...]]] = field(
        default_factory=dict
    )
    ts_et_cache: dict[int, pd.Timestamp] = field(default_factory=dict)

    @classmethod
    def empty(cls, symbol: str) -> _ColumnarChainStore:
        return cls(
            symbol=symbol,
            ts_ns=np.empty(0, dtype=np.int64),
            indptr=np.zeros(1, dtype=np.int64),
            snap_spot=np.empty(0, dtype=np.float64),
            exp_ord=np.empty(0, dtype=np.int32),
            is_call=np.empty(0, dtype=np.uint8),
            strike=np.empty(0, dtype=np.float64),
            bid=np.empty(0, dtype=np.float64),
            ask=np.empty(0, dtype=np.float64),
            mid=np.empty(0, dtype=np.float64),
            iv=np.empty(0, dtype=np.float64),
            delta=np.empty(0, dtype=np.float64),
            gamma=np.empty(0, dtype=np.float64),
            theta=np.empty(0, dtype=np.float64),
            vega=np.empty(0, dtype=np.float64),
            open_interest=np.empty(0, dtype=np.int32),
            volume=np.empty(0, dtype=np.int32),
        )

    def get_ts_et(self, snap_idx: int) -> pd.Timestamp:
        ts = self.ts_et_cache.get(snap_idx)
        if ts is None:
            ts = _utc_ns_to_et_timestamp(int(self.ts_ns[snap_idx]))
            self.ts_et_cache[snap_idx] = ts
        return ts

    def close_rust_store(self) -> None:
        """Drop any active Rust mmap/buffer store handle (releases Windows file locks)."""
        self._rust_store = None

    def _get_rust_store(self) -> RustCsrChainStoreProtocol | None:
        if not is_rust_enabled():
            return None
        if self._rust_store is not None:
            return self._rust_store
        core = get_rust_core()
        if core is None:
            return None
        if self._mmap_cache_dir is not None and (self._mmap_cache_dir / "meta.json").is_file():
            try:
                store = core.RustCsrChainStore.from_mmap_dir(str(self._mmap_cache_dir))
                self._rust_store = store
                return store
            except (OSError, ValueError):
                pass
        if len(self.ts_ns) == 0:
            return None
        cust_cal = (
            np.ascontiguousarray(self.custom_dte_calendar, dtype=np.int32)
            if self.custom_dte_calendar is not None
            else None
        )
        cust_trad = (
            np.ascontiguousarray(self.custom_dte_trading, dtype=np.float64)
            if self.custom_dte_trading is not None
            else None
        )
        delta_arr = np.ascontiguousarray(self.delta, dtype=np.float64)
        store = core.RustCsrChainStore.from_buffers(
            np.ascontiguousarray(self.ts_ns, dtype=np.int64),
            np.ascontiguousarray(self.indptr, dtype=np.int64),
            np.ascontiguousarray(self.snap_spot, dtype=np.float64),
            np.ascontiguousarray(self.exp_ord, dtype=np.int32),
            np.ascontiguousarray(self.is_call, dtype=np.uint8),
            np.ascontiguousarray(self.strike, dtype=np.float64),
            np.ascontiguousarray(self.bid, dtype=np.float64),
            np.ascontiguousarray(self.ask, dtype=np.float64),
            np.ascontiguousarray(self.mid, dtype=np.float64),
            np.ascontiguousarray(self.iv, dtype=np.float64),
            np.ascontiguousarray(self.gamma, dtype=np.float64),
            np.ascontiguousarray(self.open_interest, dtype=np.int32),
            cust_cal,
            cust_trad,
            delta_arr,
        )
        self._rust_store = store
        return store

    def materialize_row(
        self,
        row_idx: int,
        ts_et: pd.Timestamp,
        spot_price: float,
    ) -> OptionContract:
        """Materialize a single ``OptionContract`` at ``row_idx`` in O(1)."""
        e_ord = int(self.exp_ord[row_idx])
        exp_date = date.fromordinal(e_ord)
        cur_ord = ts_et.date().toordinal()
        cal_dte = (
            int(self.custom_dte_calendar[row_idx])
            if self.custom_dte_calendar is not None
            else (e_ord - cur_ord)
        )
        trad_dte = (
            float(self.custom_dte_trading[row_idx])
            if self.custom_dte_trading is not None
            else trading_days_to_expiry(ts_et, exp_date)
        )
        right: OptionRight = "C" if int(self.is_call[row_idx]) == 1 else "P"
        strike_val = float(self.strike[row_idx])
        sym = self.symbol
        if self.option_symbol_codes is not None and self.option_symbol_table is not None:
            code = int(self.option_symbol_codes[row_idx])
            opt_sym = (
                self.option_symbol_table[code]
                if code >= 0
                else _format_occ_symbol(sym, exp_date, right, strike_val)
            )
        else:
            opt_sym = _format_occ_symbol(sym, exp_date, right, strike_val)
        return OptionContract(
            as_of_et=ts_et,
            underlying=sym,
            spot_price=float(spot_price),
            option_symbol=opt_sym,
            expiration=exp_date,
            dte_calendar=cal_dte,
            dte_trading=trad_dte,
            right=right,
            strike=strike_val,
            bid=float(self.bid[row_idx]),
            ask=float(self.ask[row_idx]),
            mid=float(self.mid[row_idx]),
            iv=float(self.iv[row_idx]),
            delta=float(self.delta[row_idx]),
            gamma=float(self.gamma[row_idx]),
            theta=float(self.theta[row_idx]),
            vega=float(self.vega[row_idx]),
            open_interest=int(self.open_interest[row_idx]),
            volume=int(self.volume[row_idx]),
        )

    def clear_materialized_cache(self) -> None:
        """Release cached Python snapshot objects while preserving underlying arrays/memmaps."""
        self.materialized.clear()
        self.ts_et_cache.clear()

    def materialize_snapshot(
        self, snap_idx: int
    ) -> tuple[pd.Timestamp, float, tuple[OptionContract, ...]]:
        cached = self.materialized.get(snap_idx)
        if cached is not None:
            return cached

        ts_et = self.get_ts_et(snap_idx)
        s_spot = float(self.snap_spot[snap_idx])
        lo = int(self.indptr[snap_idx])
        hi = int(self.indptr[snap_idx + 1])

        cur_ord = ts_et.date().toordinal()
        exp_cache: dict[int, tuple[date, int, float]] = {}

        exp_slice = self.exp_ord[lo:hi]
        is_call_slice = self.is_call[lo:hi]
        strike_slice = self.strike[lo:hi]
        bid_slice = self.bid[lo:hi]
        ask_slice = self.ask[lo:hi]
        mid_slice = self.mid[lo:hi]
        iv_slice = self.iv[lo:hi]
        delta_slice = self.delta[lo:hi]
        gamma_slice = self.gamma[lo:hi]
        theta_slice = self.theta[lo:hi]
        vega_slice = self.vega[lo:hi]
        oi_slice = self.open_interest[lo:hi]
        vol_slice = self.volume[lo:hi]
        sym_codes = (
            self.option_symbol_codes[lo:hi]
            if self.option_symbol_codes is not None and self.option_symbol_table is not None
            else None
        )
        sym_table = self.option_symbol_table
        cust_cal = (
            self.custom_dte_calendar[lo:hi] if self.custom_dte_calendar is not None else None
        )
        cust_trad = (
            self.custom_dte_trading[lo:hi] if self.custom_dte_trading is not None else None
        )

        sym = self.symbol
        contracts: list[OptionContract] = []
        for i in range(hi - lo):
            e_ord = int(exp_slice[i])
            exp_info = exp_cache.get(e_ord)
            if exp_info is None:
                e_date = date.fromordinal(e_ord)
                e_cal = e_ord - cur_ord
                e_trad = trading_days_to_expiry(ts_et, e_date)
                exp_info = (e_date, e_cal, e_trad)
                exp_cache[e_ord] = exp_info
            exp_date, cal_dte, trad_dte = exp_info
            if cust_cal is not None:
                cal_dte = int(cust_cal[i])
            if cust_trad is not None:
                trad_dte = float(cust_trad[i])

            right: OptionRight = "C" if int(is_call_slice[i]) == 1 else "P"
            strike_val = float(strike_slice[i])
            if sym_codes is not None and sym_table is not None:
                code = int(sym_codes[i])
                opt_sym = (
                    sym_table[code]
                    if code >= 0
                    else _format_occ_symbol(sym, exp_date, right, strike_val)
                )
            else:
                opt_sym = _format_occ_symbol(sym, exp_date, right, strike_val)

            contracts.append(
                OptionContract(
                    as_of_et=ts_et,
                    underlying=sym,
                    spot_price=s_spot,
                    option_symbol=opt_sym,
                    expiration=exp_date,
                    dte_calendar=cal_dte,
                    dte_trading=trad_dte,
                    right=right,
                    strike=strike_val,
                    bid=float(bid_slice[i]),
                    ask=float(ask_slice[i]),
                    mid=float(mid_slice[i]),
                    iv=float(iv_slice[i]),
                    delta=float(delta_slice[i]),
                    gamma=float(gamma_slice[i]),
                    theta=float(theta_slice[i]),
                    vega=float(vega_slice[i]),
                    open_interest=int(oi_slice[i]),
                    volume=int(vol_slice[i]),
                )
            )

        result = (ts_et, s_spot, tuple(contracts))
        self.materialized[snap_idx] = result
        return result


_PARQUET_OPTION_SYMBOL_BATCH_SIZE = 262_144
_PARQUET_STREAM_BATCH_SIZE: int = 262_144
_PARQUET_ROW_ARRAY_DTYPES: tuple[tuple[str, Any], ...] = (
    ("exp_ord", np.int32),
    ("is_call", np.uint8),
    ("strike", np.float64),
    ("bid", np.float64),
    ("ask", np.float64),
    ("mid", np.float64),
    ("iv", np.float64),
    ("delta", np.float64),
    ("gamma", np.float64),
    ("theta", np.float64),
    ("vega", np.float64),
    ("open_interest", np.int32),
    ("volume", np.int32),
)


def _close_memmap_dict(arrays: Mapping[str, np.ndarray]) -> None:
    """Flush and deterministically close OS mmap handles on Windows."""
    for arr in arrays.values():
        if isinstance(arr, np.memmap):
            arr.flush()
            mm_obj = getattr(arr, "_mmap", None)
            if mm_obj is not None:
                mm_obj.close()
_PARQUET_CORE_COLUMNS: tuple[str, ...] = (
    "as_of_et",
    "spot_price",
    "expiration",
    "right",
    "strike",
    "bid",
    "ask",
    "mid",
    "iv",
    "delta",
    "gamma",
    "theta",
    "vega",
    "open_interest",
    "volume",
    "dte_calendar",
    "dte_trading",
)


def _encode_option_symbol_strings(
    raw_values: list[Any],
    *,
    sym: str,
    exp_ord: np.ndarray,
    is_call: np.ndarray,
    strike: np.ndarray,
) -> tuple[np.ndarray | None, tuple[str, ...] | None]:
    """Check canonical OCC match and materialize custom symbol table only if needed."""
    occ_cache: dict[tuple[int, int, int], str] = {}
    has_non_canonical = False
    for pos, val in enumerate(raw_values):
        if val is None:
            continue
        u_str = val if isinstance(val, str) else str(val)
        if not u_str:
            continue
        e_val = int(exp_ord[pos])
        c_val = int(is_call[pos])
        s_val = float(strike[pos])
        key = (e_val, c_val, int(round(s_val * 1000.0)))
        expected_occ = occ_cache.get(key)
        if expected_occ is None:
            e_date = date.fromordinal(e_val)
            r_lit: OptionRight = "C" if c_val == 1 else "P"
            expected_occ = _format_occ_symbol(sym, e_date, r_lit, s_val)
            occ_cache[key] = expected_occ
        if u_str != expected_occ:
            has_non_canonical = True
            break

    if not has_non_canonical:
        return None, None

    cleaned_uniques: list[str] = []
    code_by_str: dict[str, int] = {}
    out_codes = np.full(len(raw_values), -1, dtype=np.int32)
    for pos, val in enumerate(raw_values):
        if val is None:
            continue
        u_str = val if isinstance(val, str) else str(val)
        if not u_str:
            continue
        code = code_by_str.get(u_str)
        if code is None:
            code = len(cleaned_uniques)
            code_by_str[u_str] = code
            cleaned_uniques.append(u_str)
        out_codes[pos] = code
    return np.ascontiguousarray(out_codes, dtype=np.int32), tuple(cleaned_uniques)


def _resolve_parquet_option_symbols(
    path: Path,
    *,
    sym: str,
    final_mask: np.ndarray,
    is_monotonic_identity: bool,
    row_idx: np.ndarray | None,
    exp_ord: np.ndarray,
    is_call: np.ndarray,
    strike: np.ndarray,
) -> tuple[np.ndarray | None, tuple[str, ...] | None]:
    """Stream or gather Parquet ``option_symbol`` without holding full DataFrame in RAM."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not is_monotonic_identity:
        if row_idx is None:
            raise ValueError("row_idx must be provided when Parquet timestamps are not monotonic.")
        gathered = (
            pq.read_table(path, columns=["option_symbol"])
            .column(0)
            .take(pa.array(row_idx[final_mask]))
            .to_pylist()
        )
        return _encode_option_symbol_strings(
            gathered,
            sym=sym,
            exp_ord=exp_ord,
            is_call=is_call,
            strike=strike,
        )

    occ_cache: dict[tuple[int, int, int], str] = {}
    has_non_canonical = False
    pf = pq.ParquetFile(path)
    raw_offset = 0
    kept_offset = 0
    total_raw = len(final_mask)
    total_kept = len(exp_ord)

    for batch in pf.iter_batches(
        batch_size=_PARQUET_OPTION_SYMBOL_BATCH_SIZE,
        columns=["option_symbol"],
    ):
        b_len = batch.num_rows
        b_mask = final_mask[raw_offset : raw_offset + b_len]
        if len(b_mask) != b_len:
            raise ValueError(
                f"Parquet batch alignment mismatch for '{path}': "
                f"expected {b_len} mask rows at offset {raw_offset}, got {len(b_mask)}."
            )
        b_kept = int(np.count_nonzero(b_mask))
        raw_offset += b_len
        if b_kept == 0:
            continue
        vals = (
            batch.column(0).to_pylist()
            if b_kept == b_len
            else batch.column(0).filter(pa.array(b_mask, type=pa.bool_())).to_pylist()
        )
        for local_i, val in enumerate(vals):
            if val is None:
                continue
            u_str = val if isinstance(val, str) else str(val)
            if not u_str:
                continue
            pos = kept_offset + local_i
            e_val = int(exp_ord[pos])
            c_val = int(is_call[pos])
            s_val = float(strike[pos])
            key = (e_val, c_val, int(round(s_val * 1000.0)))
            expected_occ = occ_cache.get(key)
            if expected_occ is None:
                e_date = date.fromordinal(e_val)
                r_lit: OptionRight = "C" if c_val == 1 else "P"
                expected_occ = _format_occ_symbol(sym, e_date, r_lit, s_val)
                occ_cache[key] = expected_occ
            if u_str != expected_occ:
                has_non_canonical = True
                break
        kept_offset += b_kept
        if has_non_canonical:
            break

    if not has_non_canonical:
        if raw_offset != total_raw or kept_offset != total_kept:
            raise ValueError(
                f"Parquet option_symbol scan mismatch for '{path}': "
                f"raw={raw_offset}/{total_raw}, kept={kept_offset}/{total_kept}."
            )
        return None, None

    cleaned_uniques: list[str] = []
    code_by_str: dict[str, int] = {}
    out_codes = np.full(total_kept, -1, dtype=np.int32)
    raw_offset = 0
    kept_offset = 0
    for batch in pf.iter_batches(
        batch_size=_PARQUET_OPTION_SYMBOL_BATCH_SIZE,
        columns=["option_symbol"],
    ):
        b_len = batch.num_rows
        b_mask = final_mask[raw_offset : raw_offset + b_len]
        if len(b_mask) != b_len:
            raise ValueError(
                f"Parquet batch alignment mismatch for '{path}': "
                f"expected {b_len} mask rows at offset {raw_offset}, got {len(b_mask)}."
            )
        b_kept = int(np.count_nonzero(b_mask))
        raw_offset += b_len
        if b_kept == 0:
            continue
        vals = (
            batch.column(0).to_pylist()
            if b_kept == b_len
            else batch.column(0).filter(pa.array(b_mask, type=pa.bool_())).to_pylist()
        )
        for local_i, val in enumerate(vals):
            if val is None:
                continue
            u_str = val if isinstance(val, str) else str(val)
            if not u_str:
                continue
            code = code_by_str.get(u_str)
            if code is None:
                code = len(cleaned_uniques)
                code_by_str[u_str] = code
                cleaned_uniques.append(u_str)
            out_codes[kept_offset + local_i] = code
        kept_offset += b_kept

    if raw_offset != total_raw or kept_offset != total_kept:
        raise ValueError(
            f"Parquet option_symbol encode mismatch for '{path}': "
            f"raw={raw_offset}/{total_raw}, kept={kept_offset}/{total_kept}."
        )
    return np.ascontiguousarray(out_codes, dtype=np.int32), tuple(cleaned_uniques)


class HistoricalChainFileAdapter:
    """Historical CSV/Parquet option chain loader enforcing strict ``<= as_of_et`` lookup."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        max_staleness_minutes: float | int | None = None,
        min_valid_quote_ratio: float = 0.5,
        same_session_only: bool = True,
        enable_mmap_cache: bool = True,
    ) -> None:
        if not (0.0 <= float(min_valid_quote_ratio) <= 1.0):
            raise ValueError(
                f"min_valid_quote_ratio must be in [0.0, 1.0], got {min_valid_quote_ratio}"
            )
        if max_staleness_minutes is not None and float(max_staleness_minutes) < 0.0:
            raise ValueError(
                f"max_staleness_minutes must be non-negative, got {max_staleness_minutes}"
            )
        self.data_dir = Path(data_dir)
        self.max_staleness_minutes: float | None = (
            float(max_staleness_minutes) if max_staleness_minutes is not None else None
        )
        self.min_valid_quote_ratio = float(min_valid_quote_ratio)
        self.same_session_only = bool(same_session_only)
        self.enable_mmap_cache = bool(enable_mmap_cache)
        self._store_cache: dict[str, _ColumnarChainStore] = {}
        self._last_cold_build_non_monotonic: bool = False

    def clear_materialized_cache(self) -> None:
        """Release cached Python snapshot objects across all loaded symbol stores."""
        for store in self._store_cache.values():
            store.clear_materialized_cache()

    def _find_symbol_file(self, symbol: str) -> Path | None:
        if not self.data_dir.exists():
            return None
        sym_upper = symbol.strip().upper()
        candidates = (
            f"{sym_upper}_chains.parquet",
            f"{sym_upper}_chains.pq",
            f"{sym_upper}_chains.csv",
            f"{sym_upper}.parquet",
            f"{sym_upper}.pq",
            f"{sym_upper}.csv",
        )
        by_lower = {p.name.lower(): p for p in self.data_dir.iterdir() if p.is_file()}
        for name in candidates:
            hit = by_lower.get(name.lower())
            if hit is not None:
                return hit
        return None

    def _load_raw_frame(self, path: Path) -> pd.DataFrame:
        if path.stat().st_size == 0:
            return pd.DataFrame()
        suffix = path.suffix.lower()
        if suffix in (".parquet", ".pq"):
            try:
                return pd.read_parquet(path)
            except ImportError as exc:
                raise ImportError(
                    f"Cannot read Parquet option chain '{path}': "
                    "install 'pyarrow' or 'fastparquet', or store historical chains as CSV."
                ) from exc
        try:
            return pd.read_csv(path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            return pd.DataFrame()

    def _mmap_cache_dir(self, sym: str) -> Path:
        return self.data_dir / ".chain_mmap_cache" / sym

    def _try_load_mmap_cache(self, sym: str, path: Path) -> _ColumnarChainStore | None:
        cache_dir = self._mmap_cache_dir(sym)
        meta_path = cache_dir / "meta.json"
        if not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

        stat = path.stat()
        if (
            meta.get("schema_version") != _MMAP_CACHE_SCHEMA_VERSION
            or meta.get("source_name") != path.name
            or meta.get("st_size") != int(stat.st_size)
            or meta.get("st_mtime_ns") != int(stat.st_mtime_ns)
            or not math.isclose(
                float(meta.get("min_valid_quote_ratio", -1.0)),
                self.min_valid_quote_ratio,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            return None

        arrays_subdir = str(meta.get("arrays_subdir", ""))
        arrays_dir = cache_dir / arrays_subdir if arrays_subdir else cache_dir
        loaded: dict[str, np.ndarray] = {}
        try:
            for name in _CORE_ARRAY_NAMES:
                arr_path = arrays_dir / f"{name}.npy"
                if not arr_path.is_file():
                    return None
                loaded[name] = cast(np.ndarray, np.load(arr_path, mmap_mode="r"))

            opt_codes: np.ndarray | None = None
            opt_table: tuple[str, ...] | None = None
            if bool(meta.get("has_custom_symbols", False)):
                codes_path = arrays_dir / "option_symbol_codes.npy"
                table_path = arrays_dir / "option_symbol_table.json"
                if not codes_path.is_file() or not table_path.is_file():
                    return None
                opt_codes = cast(np.ndarray, np.load(codes_path, mmap_mode="r"))
                opt_table = tuple(
                    str(x) for x in json.loads(table_path.read_text(encoding="utf-8"))
                )

            cust_cal: np.ndarray | None = None
            if bool(meta.get("has_custom_dte_calendar", False)):
                cal_path = arrays_dir / "custom_dte_calendar.npy"
                if not cal_path.is_file():
                    return None
                cust_cal = cast(np.ndarray, np.load(cal_path, mmap_mode="r"))

            cust_trad: np.ndarray | None = None
            if bool(meta.get("has_custom_dte_trading", False)):
                trad_path = arrays_dir / "custom_dte_trading.npy"
                if not trad_path.is_file():
                    return None
                cust_trad = cast(np.ndarray, np.load(trad_path, mmap_mode="r"))
        except (OSError, ValueError):
            return None

        return _ColumnarChainStore(
            symbol=sym,
            ts_ns=loaded["ts_ns"],
            indptr=loaded["indptr"],
            snap_spot=loaded["snap_spot"],
            exp_ord=loaded["exp_ord"],
            is_call=loaded["is_call"],
            strike=loaded["strike"],
            bid=loaded["bid"],
            ask=loaded["ask"],
            mid=loaded["mid"],
            iv=loaded["iv"],
            delta=loaded["delta"],
            gamma=loaded["gamma"],
            theta=loaded["theta"],
            vega=loaded["vega"],
            open_interest=loaded["open_interest"],
            volume=loaded["volume"],
            option_symbol_codes=opt_codes,
            option_symbol_table=opt_table,
            custom_dte_calendar=cust_cal,
            custom_dte_trading=cust_trad,
            _mmap_cache_dir=cache_dir,
        )

    def _release_rust_store_for_cache(self, sym: str, cache_dir: Path) -> None:
        old = self._store_cache.get(sym)
        if old is not None and old._mmap_cache_dir == cache_dir:
            old.close_rust_store()
            gc.collect()

    def _save_mmap_cache(self, sym: str, path: Path, store: _ColumnarChainStore) -> None:
        cache_dir = self._mmap_cache_dir(sym)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._release_rust_store_for_cache(sym, cache_dir)
        stat = path.stat()
        arrays_map: dict[str, np.ndarray] = {
            "ts_ns": store.ts_ns,
            "indptr": store.indptr,
            "snap_spot": store.snap_spot,
            "exp_ord": store.exp_ord,
            "is_call": store.is_call,
            "strike": store.strike,
            "bid": store.bid,
            "ask": store.ask,
            "mid": store.mid,
            "iv": store.iv,
            "delta": store.delta,
            "gamma": store.gamma,
            "theta": store.theta,
            "vega": store.vega,
            "open_interest": store.open_interest,
            "volume": store.volume,
        }
        has_custom = (
            store.option_symbol_codes is not None and store.option_symbol_table is not None
        )
        has_custom_cal = store.custom_dte_calendar is not None
        has_custom_trad = store.custom_dte_trading is not None

        def _write_arrays(target_dir: Path) -> None:
            target_dir.mkdir(parents=True, exist_ok=True)
            for name, arr in arrays_map.items():
                np.save(target_dir / f"{name}.npy", arr, allow_pickle=False)
            if (
                has_custom
                and store.option_symbol_codes is not None
                and store.option_symbol_table is not None
            ):
                np.save(
                    target_dir / "option_symbol_codes.npy",
                    store.option_symbol_codes,
                    allow_pickle=False,
                )
                (target_dir / "option_symbol_table.json").write_text(
                    json.dumps(list(store.option_symbol_table)),
                    encoding="utf-8",
                )
            if has_custom_cal and store.custom_dte_calendar is not None:
                np.save(
                    target_dir / "custom_dte_calendar.npy",
                    store.custom_dte_calendar,
                    allow_pickle=False,
                )
            if has_custom_trad and store.custom_dte_trading is not None:
                np.save(
                    target_dir / "custom_dte_trading.npy",
                    store.custom_dte_trading,
                    allow_pickle=False,
                )

        arrays_subdir = ""
        try:
            _write_arrays(cache_dir)
        except OSError:
            # Windows raises OSError (Errno 22 / WinError 32) when overwriting an active memmap.
            ratio_tag = f"{self.min_valid_quote_ratio:.6f}".replace(".", "p").replace("-", "m")
            nonce = uuid.uuid4().hex[:8]
            arrays_subdir = f"rev_{int(stat.st_mtime_ns)}_{int(stat.st_size)}_{ratio_tag}_{nonce}"
            try:
                _write_arrays(cache_dir / arrays_subdir)
            except OSError:
                return

        meta = {
            "schema_version": _MMAP_CACHE_SCHEMA_VERSION,
            "source_name": path.name,
            "st_size": int(stat.st_size),
            "st_mtime_ns": int(stat.st_mtime_ns),
            "min_valid_quote_ratio": self.min_valid_quote_ratio,
            "has_custom_symbols": has_custom,
            "has_custom_dte_calendar": has_custom_cal,
            "has_custom_dte_trading": has_custom_trad,
            "arrays_subdir": arrays_subdir,
        }
        try:
            (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except OSError:
            return

    def _cold_build_parquet_store(self, sym: str, path: Path) -> _ColumnarChainStore:
        self._last_cold_build_non_monotonic = False
        if path.stat().st_size == 0:
            return _ColumnarChainStore.empty(sym)
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError(
                f"Cannot read Parquet option chain '{path}': "
                "install 'pyarrow' or 'fastparquet', or store historical chains as CSV."
            ) from exc

        pf = pq.ParquetFile(path)
        schema_names = set(pf.schema_arrow.names)
        if pf.metadata is None or pf.metadata.num_rows == 0 or "as_of_et" not in schema_names:
            return _ColumnarChainStore.empty(sym)

        total_rows = int(pf.metadata.num_rows)
        read_cols = [c for c in _PARQUET_CORE_COLUMNS if c in schema_names]
        opt_sym_path = path if "option_symbol" in schema_names else None

        # Pass 1: validate timestamps, monotonicity, and row quote validity.
        pass1_cols = [
            c
            for c in ("as_of_et", "expiration", "right", "strike", "bid", "ask")
            if c in schema_names
        ]
        ts_ns_all = np.empty(total_rows, dtype=np.int64)
        ts_valid_all = np.zeros(total_rows, dtype=bool)
        row_valid_all = np.zeros(total_rows, dtype=bool)
        offset = 0
        for batch in pf.iter_batches(batch_size=_PARQUET_STREAM_BATCH_SIZE, columns=pass1_cols):
            b_df = batch.to_pandas()
            b_len = len(b_df)
            if b_len == 0:
                continue
            if offset + b_len > total_rows:
                raise ValueError(
                    f"Parquet pass 1 overflow for '{path}': "
                    f"offset={offset} + batch={b_len} > total_rows={total_rows}."
                )
            b_ts, b_ts_valid = _parse_ts_column_to_utc_ns(cast(pd.Series, b_df["as_of_et"]))
            b_exp_ord = (
                _parse_expiration_column_to_ord(cast(pd.Series, b_df["expiration"]))
                if "expiration" in b_df.columns
                else np.full(b_len, -1, dtype=np.int32)
            )
            _, b_right_valid = (
                _parse_right_column(cast(pd.Series, b_df["right"]))
                if "right" in b_df.columns
                else (np.zeros(b_len, dtype=np.uint8), np.zeros(b_len, dtype=bool))
            )
            b_strike = _to_float64_column(b_df, "strike")
            b_bid = _to_float64_column(b_df, "bid")
            b_ask = _to_float64_column(b_df, "ask")
            b_row_valid = (
                (b_exp_ord > 0)
                & b_right_valid
                & np.isfinite(b_strike)
                & (b_strike > 0.0)
                & np.isfinite(b_bid)
                & np.isfinite(b_ask)
                & (b_bid >= 0.0)
                & (b_ask > 0.0)
            )
            ts_ns_all[offset : offset + b_len] = b_ts
            ts_valid_all[offset : offset + b_len] = b_ts_valid
            row_valid_all[offset : offset + b_len] = b_row_valid
            offset += b_len

        if offset != total_rows:
            raise ValueError(
                f"Parquet pass 1 row count mismatch for '{path}': "
                f"read={offset}, expected={total_rows}."
            )
        if not np.any(ts_valid_all):
            return _ColumnarChainStore.empty(sym)

        is_monotonic_identity = bool(np.all(ts_valid_all)) and (
            total_rows <= 1 or bool(np.all(np.diff(ts_ns_all) >= 0))
        )
        if not is_monotonic_identity:
            del ts_ns_all, ts_valid_all, row_valid_all
            self._last_cold_build_non_monotonic = True
            return self._build_columnar_store(
                sym,
                pd.read_parquet(path, columns=read_cols),
                parquet_option_symbol_path=opt_sym_path,
            )

        change = np.flatnonzero(np.diff(ts_ns_all) != 0) + 1
        raw_starts = np.concatenate((np.array([0], dtype=np.int64), change.astype(np.int64)))
        raw_ends = np.concatenate(
            (change.astype(np.int64), np.array([total_rows], dtype=np.int64))
        )
        raw_counts = raw_ends - raw_starts
        valid_counts = np.add.reduceat(row_valid_all.astype(np.int64), raw_starts)
        valid_ratio = valid_counts.astype(np.float64) / raw_counts.astype(np.float64)
        keep_group = (
            (raw_counts > 0)
            & (valid_counts > 0)
            & (valid_ratio >= self.min_valid_quote_ratio)
        )
        if not np.any(keep_group):
            return _ColumnarChainStore.empty(sym)

        final_mask = row_valid_all & np.repeat(keep_group, raw_counts)
        kept_ts_ns = ts_ns_all[raw_starts[keep_group]].astype(np.int64, copy=True)
        kept_counts = valid_counts[keep_group].astype(np.int64, copy=False)
        indptr = np.empty(len(kept_counts) + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(kept_counts, out=indptr[1:])
        total_kept = int(indptr[-1])
        n_snaps = len(kept_ts_ns)
        del (
            ts_ns_all,
            ts_valid_all,
            row_valid_all,
            change,
            raw_starts,
            raw_ends,
            raw_counts,
            valid_counts,
            valid_ratio,
            keep_group,
            kept_counts,
        )

        # Pass 2 destination allocation (direct CSR mmap files when cache is enabled).
        has_dte_cal_col = "dte_calendar" in schema_names
        has_dte_trad_col = "dte_trading" in schema_names
        stat = path.stat()
        cache_dir = self._mmap_cache_dir(sym)
        arrays_subdir = ""
        target_dir = cache_dir
        use_disk_dest = False
        dest: dict[str, np.ndarray] = {}

        def _init_disk_dest(t_dir: Path) -> dict[str, np.ndarray]:
            out: dict[str, np.ndarray] = {}
            try:
                t_dir.mkdir(parents=True, exist_ok=True)
                # MUST write ts_ns.npy first to preserve np.save lock-test parity.
                np.save(t_dir / "ts_ns.npy", kept_ts_ns, allow_pickle=False)
                np.save(t_dir / "indptr.npy", indptr, allow_pickle=False)
                snap_sp = cast(
                    np.ndarray,
                    open_memmap(
                        t_dir / "snap_spot.npy",
                        mode="w+",
                        dtype=np.float64,
                        shape=(n_snaps,),
                    ),
                )
                snap_sp[:] = 0.0
                out["snap_spot"] = snap_sp
                for col_name, col_dtype in _PARQUET_ROW_ARRAY_DTYPES:
                    out[col_name] = cast(
                        np.ndarray,
                        open_memmap(
                            t_dir / f"{col_name}.npy",
                            mode="w+",
                            dtype=col_dtype,
                            shape=(total_kept,),
                        ),
                    )
                if has_dte_cal_col:
                    out["custom_dte_calendar"] = cast(
                        np.ndarray,
                        open_memmap(
                            t_dir / "custom_dte_calendar.npy",
                            mode="w+",
                            dtype=np.int32,
                            shape=(total_kept,),
                        ),
                    )
                if has_dte_trad_col:
                    out["custom_dte_trading"] = cast(
                        np.ndarray,
                        open_memmap(
                            t_dir / "custom_dte_trading.npy",
                            mode="w+",
                            dtype=np.float64,
                            shape=(total_kept,),
                        ),
                    )
                return out
            except OSError:
                _close_memmap_dict(out)
                raise

        if self.enable_mmap_cache:
            self._release_rust_store_for_cache(sym, cache_dir)
            try:
                dest = _init_disk_dest(cache_dir)
                use_disk_dest = True
            except OSError:
                ratio_tag = f"{self.min_valid_quote_ratio:.6f}".replace(".", "p").replace(
                    "-", "m"
                )
                nonce = uuid.uuid4().hex[:8]
                arrays_subdir = (
                    f"rev_{int(stat.st_mtime_ns)}_{int(stat.st_size)}_{ratio_tag}_{nonce}"
                )
                target_dir = cache_dir / arrays_subdir
                try:
                    dest = _init_disk_dest(target_dir)
                    use_disk_dest = True
                except OSError:
                    use_disk_dest = False
                    arrays_subdir = ""

        if not use_disk_dest:
            dest["snap_spot"] = np.zeros(n_snaps, dtype=np.float64)
            for col_name, col_dtype in _PARQUET_ROW_ARRAY_DTYPES:
                dest[col_name] = np.empty(total_kept, dtype=col_dtype)
            if has_dte_cal_col:
                dest["custom_dte_calendar"] = np.empty(total_kept, dtype=np.int32)
            if has_dte_trad_col:
                dest["custom_dte_trading"] = np.empty(total_kept, dtype=np.float64)

        # Pass 2: stream all remaining core columns directly into destination arrays.
        pass2_cols = [c for c in read_cols if c != "as_of_et"]
        snap_spot_set = np.zeros(n_snaps, dtype=bool)
        has_custom_cal = False
        has_custom_trad = False
        raw_offset = 0
        kept_offset = 0
        indptr_ends = indptr[1:]

        for batch in pf.iter_batches(batch_size=_PARQUET_STREAM_BATCH_SIZE, columns=pass2_cols):
            b_len = batch.num_rows
            b_mask = final_mask[raw_offset : raw_offset + b_len]
            if len(b_mask) != b_len:
                if use_disk_dest:
                    _close_memmap_dict(dest)
                raise ValueError(
                    f"Parquet pass 2 alignment mismatch for '{path}': "
                    f"expected {b_len} mask rows at offset {raw_offset}, got {len(b_mask)}."
                )
            raw_offset += b_len
            b_kept = int(np.count_nonzero(b_mask))
            if b_kept == 0:
                continue
            b_df = batch.to_pandas()
            if b_kept < b_len:
                b_df = b_df.iloc[np.flatnonzero(b_mask)]

            k_lo = kept_offset
            k_hi = kept_offset + b_kept
            b_exp = (
                _parse_expiration_column_to_ord(cast(pd.Series, b_df["expiration"]))
                if "expiration" in b_df.columns
                else np.full(b_kept, -1, dtype=np.int32)
            )
            b_is_call, _ = (
                _parse_right_column(cast(pd.Series, b_df["right"]))
                if "right" in b_df.columns
                else (np.zeros(b_kept, dtype=np.uint8), np.zeros(b_kept, dtype=bool))
            )
            b_strike = _to_float64_column(b_df, "strike")
            b_bid = _to_float64_column(b_df, "bid")
            b_ask = np.maximum(b_bid, _to_float64_column(b_df, "ask"))
            b_raw_mid = _to_float64_column(b_df, "mid")
            b_mid = np.where(
                np.isfinite(b_raw_mid) & (b_raw_mid > 0.0),
                b_raw_mid,
                0.5 * (b_bid + b_ask),
            )

            dest["exp_ord"][k_lo:k_hi] = b_exp
            dest["is_call"][k_lo:k_hi] = b_is_call
            dest["strike"][k_lo:k_hi] = b_strike
            dest["bid"][k_lo:k_hi] = b_bid
            dest["ask"][k_lo:k_hi] = b_ask
            dest["mid"][k_lo:k_hi] = b_mid
            dest["iv"][k_lo:k_hi] = _finite_float64_or_zero(
                _to_float64_column(b_df, "iv", default=0.0)
            )
            dest["delta"][k_lo:k_hi] = _finite_float64_or_zero(
                _to_float64_column(b_df, "delta", default=0.0)
            )
            dest["gamma"][k_lo:k_hi] = _finite_float64_or_zero(
                _to_float64_column(b_df, "gamma", default=0.0)
            )
            dest["theta"][k_lo:k_hi] = _finite_float64_or_zero(
                _to_float64_column(b_df, "theta", default=0.0)
            )
            dest["vega"][k_lo:k_hi] = _finite_float64_or_zero(
                _to_float64_column(b_df, "vega", default=0.0)
            )
            dest["open_interest"][k_lo:k_hi] = _finite_int32_or_zero(
                _to_float64_column(b_df, "open_interest", default=0.0)
            )
            dest["volume"][k_lo:k_hi] = _finite_int32_or_zero(
                _to_float64_column(b_df, "volume", default=0.0)
            )

            g_ids = np.searchsorted(
                indptr_ends, np.arange(k_lo, k_hi, dtype=np.int64), side="right"
            )
            b_spot = _finite_float64_or_zero(
                _to_float64_column(b_df, "spot_price", default=0.0)
            )
            pos_idx = np.flatnonzero(b_spot > 0.0)
            if len(pos_idx) > 0:
                pos_g = g_ids[pos_idx]
                _, first_rel = np.unique(pos_g, return_index=True)
                for rel_i in first_rel:
                    g_i = int(pos_g[int(rel_i)])
                    if not snap_spot_set[g_i]:
                        dest["snap_spot"][g_i] = float(b_spot[int(pos_idx[int(rel_i)])])
                        snap_spot_set[g_i] = True

            if has_dte_cal_col or has_dte_trad_col:
                batch_ts_ns = kept_ts_ns[g_ids]
                if has_dte_cal_col:
                    raw_cal = _to_float64_column(b_df, "dte_calendar")
                    dt_et_dates = (
                        pd.to_datetime(batch_ts_ns, unit="ns", utc=True)
                        .tz_convert(ET_TZ)
                        .tz_localize(None)
                        .values.astype("datetime64[D]")
                        .astype(np.int64)
                        + _ORDINAL_EPOCH_OFFSET
                    )
                    default_cal = (b_exp.astype(np.int64) - dt_et_dates).astype(np.int32)
                    resolved_cal = np.where(
                        np.isfinite(raw_cal), raw_cal, default_cal
                    ).astype(np.int32)
                    dest["custom_dte_calendar"][k_lo:k_hi] = resolved_cal
                    if not has_custom_cal and not np.array_equal(resolved_cal, default_cal):
                        has_custom_cal = True
                if has_dte_trad_col:
                    raw_trad = _to_float64_column(b_df, "dte_trading")
                    default_trad = _vectorized_trading_days_to_expiry(batch_ts_ns, b_exp)
                    resolved_trad = np.where(
                        np.isfinite(raw_trad), raw_trad, default_trad
                    ).astype(np.float64)
                    dest["custom_dte_trading"][k_lo:k_hi] = resolved_trad
                    if not has_custom_trad and not np.allclose(
                        resolved_trad, default_trad, rtol=1e-12, atol=1e-12
                    ):
                        has_custom_trad = True

            kept_offset = k_hi

        if raw_offset != total_rows or kept_offset != total_kept:
            if use_disk_dest:
                _close_memmap_dict(dest)
            raise ValueError(
                f"Parquet pass 2 row mismatch for '{path}': "
                f"raw={raw_offset}/{total_rows}, kept={kept_offset}/{total_kept}."
            )

        # Safe post-Pass-2 finalization order:
        # 1) flush memmaps; 2) resolve option symbols while arrays are live; 3) drop mask.
        if use_disk_dest:
            for arr in dest.values():
                if isinstance(arr, np.memmap):
                    arr.flush()

        if opt_sym_path is not None:
            opt_sym_codes, opt_sym_table = _resolve_parquet_option_symbols(
                opt_sym_path,
                sym=sym,
                final_mask=final_mask,
                is_monotonic_identity=True,
                row_idx=None,
                exp_ord=dest["exp_ord"],
                is_call=dest["is_call"],
                strike=dest["strike"],
            )
        else:
            opt_sym_codes, opt_sym_table = None, None

        del final_mask

        if not use_disk_dest:
            return _ColumnarChainStore(
                symbol=sym,
                ts_ns=kept_ts_ns,
                indptr=indptr,
                snap_spot=dest["snap_spot"],
                exp_ord=dest["exp_ord"],
                is_call=dest["is_call"],
                strike=dest["strike"],
                bid=dest["bid"],
                ask=dest["ask"],
                mid=dest["mid"],
                iv=dest["iv"],
                delta=dest["delta"],
                gamma=dest["gamma"],
                theta=dest["theta"],
                vega=dest["vega"],
                open_interest=dest["open_interest"],
                volume=dest["volume"],
                option_symbol_codes=opt_sym_codes,
                option_symbol_table=opt_sym_table,
                custom_dte_calendar=dest["custom_dte_calendar"] if has_custom_cal else None,
                custom_dte_trading=dest["custom_dte_trading"] if has_custom_trad else None,
            )

        _close_memmap_dict(dest)
        dest.clear()
        gc.collect()

        if has_dte_cal_col and not has_custom_cal:
            (target_dir / "custom_dte_calendar.npy").unlink(missing_ok=True)
        if has_dte_trad_col and not has_custom_trad:
            (target_dir / "custom_dte_trading.npy").unlink(missing_ok=True)

        has_custom = opt_sym_codes is not None and opt_sym_table is not None
        try:
            if has_custom and opt_sym_codes is not None and opt_sym_table is not None:
                np.save(
                    target_dir / "option_symbol_codes.npy",
                    opt_sym_codes,
                    allow_pickle=False,
                )
                (target_dir / "option_symbol_table.json").write_text(
                    json.dumps(list(opt_sym_table)),
                    encoding="utf-8",
                )
            meta = {
                "schema_version": _MMAP_CACHE_SCHEMA_VERSION,
                "source_name": path.name,
                "st_size": int(stat.st_size),
                "st_mtime_ns": int(stat.st_mtime_ns),
                "min_valid_quote_ratio": self.min_valid_quote_ratio,
                "has_custom_symbols": has_custom,
                "has_custom_dte_calendar": has_custom_cal,
                "has_custom_dte_trading": has_custom_trad,
                "arrays_subdir": arrays_subdir,
            }
            (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except OSError:
            pass

        rebound = self._try_load_mmap_cache(sym, path)
        if rebound is not None:
            return rebound

        # Fallback if meta.json or option symbol sidecar write raised OSError.
        ro_loaded: dict[str, np.ndarray] = {}
        for name in _CORE_ARRAY_NAMES:
            ro_loaded[name] = cast(np.ndarray, np.load(target_dir / f"{name}.npy", mmap_mode="r"))
        ro_cal: np.ndarray | None = None
        if has_custom_cal and (target_dir / "custom_dte_calendar.npy").is_file():
            ro_cal = cast(
                np.ndarray,
                np.load(target_dir / "custom_dte_calendar.npy", mmap_mode="r"),
            )
        ro_trad: np.ndarray | None = None
        if has_custom_trad and (target_dir / "custom_dte_trading.npy").is_file():
            ro_trad = cast(
                np.ndarray,
                np.load(target_dir / "custom_dte_trading.npy", mmap_mode="r"),
            )
        ro_opt_codes = opt_sym_codes if has_custom else None
        ro_opt_table = opt_sym_table if has_custom else None
        return _ColumnarChainStore(
            symbol=sym,
            ts_ns=ro_loaded["ts_ns"],
            indptr=ro_loaded["indptr"],
            snap_spot=ro_loaded["snap_spot"],
            exp_ord=ro_loaded["exp_ord"],
            is_call=ro_loaded["is_call"],
            strike=ro_loaded["strike"],
            bid=ro_loaded["bid"],
            ask=ro_loaded["ask"],
            mid=ro_loaded["mid"],
            iv=ro_loaded["iv"],
            delta=ro_loaded["delta"],
            gamma=ro_loaded["gamma"],
            theta=ro_loaded["theta"],
            vega=ro_loaded["vega"],
            open_interest=ro_loaded["open_interest"],
            volume=ro_loaded["volume"],
            option_symbol_codes=ro_opt_codes,
            option_symbol_table=ro_opt_table,
            custom_dte_calendar=ro_cal,
            custom_dte_trading=ro_trad,
        )

    def _build_columnar_store(
        self,
        sym: str,
        df: pd.DataFrame,
        *,
        parquet_option_symbol_path: Path | None = None,
    ) -> _ColumnarChainStore:
        if df.empty or "as_of_et" not in df.columns:
            return _ColumnarChainStore.empty(sym)

        ts_ns_all, ts_valid = _parse_ts_column_to_utc_ns(cast(pd.Series, df["as_of_et"]))
        if not np.any(ts_valid):
            return _ColumnarChainStore.empty(sym)

        valid_idx = np.flatnonzero(ts_valid)
        ts_ns_sub = ts_ns_all if len(valid_idx) == len(df) else ts_ns_all[valid_idx]
        is_monotonic_identity = len(valid_idx) == len(df) and (
            len(ts_ns_sub) <= 1 or bool(np.all(np.diff(ts_ns_sub) >= 0))
        )
        row_idx: np.ndarray | None
        if is_monotonic_identity:
            row_idx = None
            ts_sorted = ts_ns_sub
            df_sorted = df
        else:
            order = np.argsort(ts_ns_sub, kind="mergesort")
            row_idx = valid_idx[order]
            ts_sorted = ts_ns_sub[order]
            df_sorted = df.iloc[row_idx]

        change = np.flatnonzero(np.diff(ts_sorted) != 0) + 1
        raw_starts = np.concatenate((np.array([0], dtype=np.int64), change.astype(np.int64)))
        raw_ends = np.concatenate(
            (change.astype(np.int64), np.array([len(ts_sorted)], dtype=np.int64))
        )
        raw_counts = raw_ends - raw_starts

        exp_ord_all = (
            _parse_expiration_column_to_ord(cast(pd.Series, df_sorted["expiration"]))
            if "expiration" in df_sorted.columns
            else np.full(len(df_sorted), -1, dtype=np.int32)
        )
        is_call_all, right_valid = (
            _parse_right_column(cast(pd.Series, df_sorted["right"]))
            if "right" in df_sorted.columns
            else (np.zeros(len(df_sorted), dtype=np.uint8), np.zeros(len(df_sorted), dtype=bool))
        )
        strike_all = _to_float64_column(df_sorted, "strike")
        bid_all = _to_float64_column(df_sorted, "bid")
        ask_all = _to_float64_column(df_sorted, "ask")

        row_valid = (
            (exp_ord_all > 0)
            & right_valid
            & np.isfinite(strike_all)
            & (strike_all > 0.0)
            & np.isfinite(bid_all)
            & np.isfinite(ask_all)
            & (bid_all >= 0.0)
            & (ask_all > 0.0)
        )

        valid_counts = np.add.reduceat(row_valid.astype(np.int64), raw_starts)
        valid_ratio = valid_counts.astype(np.float64) / raw_counts.astype(np.float64)
        keep_group = (
            (raw_counts > 0)
            & (valid_counts > 0)
            & (valid_ratio >= self.min_valid_quote_ratio)
        )
        if not np.any(keep_group):
            return _ColumnarChainStore.empty(sym)

        group_ids = np.repeat(np.arange(len(raw_starts), dtype=np.int64), raw_counts)
        final_mask = row_valid & keep_group[group_ids]

        kept_ts_ns = ts_sorted[raw_starts[keep_group]].astype(np.int64, copy=True)
        kept_counts = valid_counts[keep_group].astype(np.int64, copy=False)
        indptr = np.empty(len(kept_counts) + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(kept_counts, out=indptr[1:])

        exp_ord = np.ascontiguousarray(exp_ord_all[final_mask], dtype=np.int32)
        is_call = np.ascontiguousarray(is_call_all[final_mask], dtype=np.uint8)
        strike = np.ascontiguousarray(strike_all[final_mask], dtype=np.float64)
        bid = np.ascontiguousarray(bid_all[final_mask], dtype=np.float64)
        ask = np.ascontiguousarray(np.maximum(bid, ask_all[final_mask]), dtype=np.float64)

        raw_mid = _to_float64_column(df_sorted, "mid")[final_mask]
        mid = np.ascontiguousarray(
            np.where(np.isfinite(raw_mid) & (raw_mid > 0.0), raw_mid, 0.5 * (bid + ask)),
            dtype=np.float64,
        )

        raw_spot_col = _to_float64_column(df_sorted, "spot_price", default=0.0)
        spot_rows = _finite_float64_or_zero(raw_spot_col)[final_mask]
        snap_spot = np.zeros(len(kept_ts_ns), dtype=np.float64)
        pos_spot = spot_rows > 0.0
        for g_idx in range(len(kept_ts_ns)):
            lo = int(indptr[g_idx])
            hi = int(indptr[g_idx + 1])
            sub_pos = np.flatnonzero(pos_spot[lo:hi])
            if len(sub_pos) > 0:
                snap_spot[g_idx] = float(spot_rows[lo + int(sub_pos[0])])

        iv = np.ascontiguousarray(
            _finite_float64_or_zero(_to_float64_column(df_sorted, "iv", default=0.0))[final_mask],
            dtype=np.float64,
        )
        delta = np.ascontiguousarray(
            _finite_float64_or_zero(_to_float64_column(df_sorted, "delta", default=0.0))[
                final_mask
            ],
            dtype=np.float64,
        )
        gamma = np.ascontiguousarray(
            _finite_float64_or_zero(_to_float64_column(df_sorted, "gamma", default=0.0))[
                final_mask
            ],
            dtype=np.float64,
        )
        theta = np.ascontiguousarray(
            _finite_float64_or_zero(_to_float64_column(df_sorted, "theta", default=0.0))[
                final_mask
            ],
            dtype=np.float64,
        )
        vega = np.ascontiguousarray(
            _finite_float64_or_zero(_to_float64_column(df_sorted, "vega", default=0.0))[
                final_mask
            ],
            dtype=np.float64,
        )
        open_interest = np.ascontiguousarray(
            _finite_int32_or_zero(_to_float64_column(df_sorted, "open_interest", default=0.0))[
                final_mask
            ],
            dtype=np.int32,
        )
        volume = np.ascontiguousarray(
            _finite_int32_or_zero(_to_float64_column(df_sorted, "volume", default=0.0))[final_mask],
            dtype=np.int32,
        )

        # Preserve custom dte_calendar / dte_trading if explicitly provided and non-standard.
        cust_cal: np.ndarray | None = None
        cust_trad: np.ndarray | None = None
        row_ts_ns = ts_sorted[final_mask]
        if "dte_calendar" in df_sorted.columns:
            raw_cal = _to_float64_column(df_sorted, "dte_calendar")[final_mask]
            dt_et_dates = (
                pd.to_datetime(row_ts_ns, unit="ns", utc=True)
                .tz_convert(ET_TZ)
                .tz_localize(None)
                .values.astype("datetime64[D]")
                .astype(np.int64)
                + _ORDINAL_EPOCH_OFFSET
            )
            default_cal = (exp_ord.astype(np.int64) - dt_et_dates).astype(np.int32)
            resolved_cal = np.where(np.isfinite(raw_cal), raw_cal, default_cal).astype(np.int32)
            if not np.array_equal(resolved_cal, default_cal):
                cust_cal = resolved_cal
        if "dte_trading" in df_sorted.columns:
            raw_trad = _to_float64_column(df_sorted, "dte_trading")[final_mask]
            default_trad = _vectorized_trading_days_to_expiry(row_ts_ns, exp_ord)
            resolved_trad = np.where(np.isfinite(raw_trad), raw_trad, default_trad).astype(
                np.float64
            )
            if not np.allclose(resolved_trad, default_trad, rtol=1e-12, atol=1e-12):
                cust_trad = resolved_trad

        # Preserve custom option symbols only when non-canonical OCC values exist.
        opt_sym_codes: np.ndarray | None = None
        opt_sym_table: tuple[str, ...] | None = None
        if "option_symbol" in df_sorted.columns:
            opt_col = df_sorted["option_symbol"].iloc[np.flatnonzero(final_mask)]
            codes_raw, uniques = pd.factorize(opt_col, sort=False)
            codes_i32 = np.asarray(codes_raw, dtype=np.int32)
            first_pos = np.full(len(uniques), -1, dtype=np.int64)
            valid_c = codes_i32 >= 0
            if np.any(valid_c):
                # Record first occurrence of each unique code to test canonical OCC match.
                vc_idx = np.flatnonzero(valid_c)
                # Reverse order so earliest index overwrites later ones.
                first_pos[codes_i32[vc_idx[::-1]]] = vc_idx[::-1]
                has_non_canonical = False
                cleaned_uniques: list[str] = []
                for u_idx, u_val in enumerate(uniques):
                    u_str = "" if u_val is None or pd.isna(cast(Any, u_val)) else str(u_val)
                    cleaned_uniques.append(u_str)
                    if not u_str:
                        continue
                    pos = int(first_pos[u_idx])
                    if pos < 0:
                        continue
                    e_date = date.fromordinal(int(exp_ord[pos]))
                    r_lit: OptionRight = "C" if int(is_call[pos]) == 1 else "P"
                    expected_occ = _format_occ_symbol(sym, e_date, r_lit, float(strike[pos]))
                    if u_str != expected_occ:
                        has_non_canonical = True
                if has_non_canonical:
                    # Map empty strings to -1 so materialization formats canonical OCC.
                    remap = np.array(
                        [i if s else -1 for i, s in enumerate(cleaned_uniques)],
                        dtype=np.int32,
                    )
                    out_codes = np.full(len(codes_i32), -1, dtype=np.int32)
                    out_codes[valid_c] = remap[codes_i32[valid_c]]
                    opt_sym_codes = np.ascontiguousarray(out_codes, dtype=np.int32)
                    opt_sym_table = tuple(cleaned_uniques)
            df_sorted = pd.DataFrame()
            df = pd.DataFrame()
        else:
            df_sorted = pd.DataFrame()
            df = pd.DataFrame()
            ts_ns_all = np.empty(0, dtype=np.int64)
            ts_ns_sub = ts_ns_all
            ts_sorted = ts_ns_all
            if parquet_option_symbol_path is not None:
                opt_sym_codes, opt_sym_table = _resolve_parquet_option_symbols(
                    parquet_option_symbol_path,
                    sym=sym,
                    final_mask=final_mask,
                    is_monotonic_identity=is_monotonic_identity,
                    row_idx=row_idx,
                    exp_ord=exp_ord,
                    is_call=is_call,
                    strike=strike,
                )

        return _ColumnarChainStore(
            symbol=sym,
            ts_ns=kept_ts_ns,
            indptr=indptr,
            snap_spot=snap_spot,
            exp_ord=exp_ord,
            is_call=is_call,
            strike=strike,
            bid=bid,
            ask=ask,
            mid=mid,
            iv=iv,
            delta=delta,
            gamma=gamma,
            theta=theta,
            vega=vega,
            open_interest=open_interest,
            volume=volume,
            option_symbol_codes=opt_sym_codes,
            option_symbol_table=opt_sym_table,
            custom_dte_calendar=cust_cal,
            custom_dte_trading=cust_trad,
        )

    def _get_store(self, symbol: str) -> _ColumnarChainStore:
        sym = symbol.strip().upper()
        cached = self._store_cache.get(sym)
        if cached is not None:
            return cached

        path = self._find_symbol_file(sym)
        if path is None:
            empty_store = _ColumnarChainStore.empty(sym)
            self._store_cache[sym] = empty_store
            return empty_store

        is_parquet = path.suffix.lower() in (".parquet", ".pq")
        if is_parquet and self.enable_mmap_cache:
            loaded = self._try_load_mmap_cache(sym, path)
            if loaded is not None:
                self._store_cache[sym] = loaded
                return loaded

        if is_parquet:
            store = self._cold_build_parquet_store(sym, path)
            if (
                self.enable_mmap_cache
                and store.ts_ns.size > 0
                and not isinstance(store.strike, np.memmap)
                and self._last_cold_build_non_monotonic
            ):
                self._save_mmap_cache(sym, path, store)
                rebound = self._try_load_mmap_cache(sym, path)
                if rebound is not None:
                    store = rebound
                    gc.collect()
        else:
            df = self._load_raw_frame(path)
            store = self._build_columnar_store(sym, df)

        self._store_cache[sym] = store
        return store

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
        """Look up the latest historical chain snapshot at or strictly before ``as_of_et``."""
        del causal_iv  # Historical file adapter uses recorded quotes/IVs only.
        ts_et = to_et_timestamp(as_of_et)
        sym = underlying.strip().upper()
        store = self._get_store(sym)
        if len(store.ts_ns) == 0:
            return OptionChainSnapshot(
                as_of_et=ts_et, underlying=sym, spot_price=float(spot_price), contracts=()
            )

        query_ns = _timestamp_to_utc_ns(ts_et)
        idx = int(np.searchsorted(store.ts_ns, query_ns, side="right")) - 1
        if idx < 0:
            return OptionChainSnapshot(
                as_of_et=ts_et, underlying=sym, spot_price=float(spot_price), contracts=()
            )

        matched_ts = store.get_ts_et(idx)
        if self.same_session_only and matched_ts.date() != ts_et.date():
            return OptionChainSnapshot(
                as_of_et=ts_et, underlying=sym, spot_price=float(spot_price), contracts=()
            )
        if self.max_staleness_minutes is not None:
            age_minutes = (ts_et - matched_ts).total_seconds() / 60.0
            if age_minutes > float(self.max_staleness_minutes):
                return OptionChainSnapshot(
                    as_of_et=ts_et, underlying=sym, spot_price=float(spot_price), contracts=()
                )

        _, snap_spot, all_contracts = store.materialize_snapshot(idx)
        filtered = tuple(
            c for c in all_contracts if min_dte <= c.dte_calendar <= max_dte
        )
        resolved_spot = snap_spot if snap_spot > 0.0 else float(spot_price)
        return OptionChainSnapshot(
            as_of_et=matched_ts,
            underlying=sym,
            spot_price=resolved_spot,
            contracts=filtered,
        )

    def mark_position_fast(
        self,
        underlying: str,
        as_of_et: pd.Timestamp,
        *,
        right: OptionRight,
        expiration: date,
        long_strike: float,
        short_strike: float | None,
        is_credit_spread: bool,
        spot_price: float,
        entry_iv: float,
        short_entry_iv: float | None = None,
        risk_free_rate: float = 0.045,
        dividend_yield: float = 0.0,
        min_half_spread: float = 0.01,
        spread_pct_of_mid: float = 0.002,
        use_calendar_time: bool = False,
        min_dte: int = 0,
        max_dte: int = 14,
        require_exact_snapshot_ts: bool = False,
    ) -> MarkPositionTuple | None:
        """Mark an option leg/spread via Rust CSR store with Python fallback."""
        ts_et = to_et_timestamp(as_of_et)
        sym = underlying.strip().upper()
        store = self._get_store(sym)
        rust_store = store._get_rust_store()
        if rust_store is not None:
            return rust_store.mark_position_at_ns(
                _timestamp_to_utc_ns(ts_et),
                self.same_session_only,
                self.max_staleness_minutes,
                int(min_dte),
                int(max_dte),
                right == "C",
                expiration.toordinal(),
                float(long_strike),
                float(short_strike) if short_strike is not None else None,
                bool(is_credit_spread),
                float(spot_price),
                float(entry_iv),
                float(short_entry_iv) if short_entry_iv is not None else None,
                float(risk_free_rate),
                float(dividend_yield),
                float(min_half_spread),
                float(spread_pct_of_mid),
                bool(use_calendar_time),
                bool(require_exact_snapshot_ts),
            )

        snap = self.get_chain(
            sym, ts_et, spot_price, min_dte=min_dte, max_dte=max_dte
        )
        if require_exact_snapshot_ts and not (snap.contracts and snap.as_of_et == ts_et):
            return None

        t_rem = (
            calendar_years_to_expiry(ts_et, expiration)
            if use_calendar_time
            else years_to_expiry(ts_et, expiration)
        )

        def _valid_q(c: OptionContract | None) -> bool:
            return (
                c is not None
                and math.isfinite(c.bid)
                and math.isfinite(c.ask)
                and math.isfinite(c.mid)
                and c.bid >= 0.0
                and c.ask > 0.0
                and c.mid > 0.0
                and c.ask >= c.bid
            )

        def _reprice(strike_px: float, iv_fb: float) -> tuple[float, float, float, float]:
            iv_use = iv_fb if (math.isfinite(iv_fb) and iv_fb > 0.0) else 0.25
            m = bs_price(
                spot_price,
                strike_px,
                t_rem,
                risk_free_rate,
                iv_use,
                right,
                dividend_yield=dividend_yield,
            )
            hs = max(min_half_spread, spread_pct_of_mid * m) if (t_rem > 0.0 and m > 0.0) else 0.0
            return m, max(0.0, m - hs), m + hs, iv_use

        long_c = snap.find_contract(right, long_strike, expiration)
        if long_c is not None and _valid_q(long_c):
            long_mid, long_bid = long_c.mid, long_c.bid
            long_iv = long_c.iv if (math.isfinite(long_c.iv) and long_c.iv > 0.0) else entry_iv
            long_valid, long_raw_iv, long_hs = True, long_c.iv, long_c.half_spread
        else:
            long_mid, long_bid, _, long_iv = _reprice(long_strike, entry_iv)
            long_valid, long_raw_iv, long_hs = False, 0.0, 0.0

        if short_strike is None:
            return (long_mid, long_bid, long_iv, long_valid, long_raw_iv, long_hs, False, 0.0, 0.0)

        short_iv_fb = (
            short_entry_iv
            if (
                short_entry_iv is not None
                and math.isfinite(short_entry_iv)
                and short_entry_iv > 0.0
            )
            else long_iv
        )
        short_c = snap.find_contract(right, short_strike, expiration)
        if short_c is not None and _valid_q(short_c):
            short_mid, short_ask = short_c.mid, short_c.ask
            short_iv_cur = (
                short_c.iv
                if (math.isfinite(short_c.iv) and short_c.iv > 0.0)
                else short_iv_fb
            )
            short_valid, short_raw_iv, short_hs = True, short_c.iv, short_c.half_spread
        else:
            short_mid, _, short_ask, short_iv_cur = _reprice(short_strike, short_iv_fb)
            short_valid, short_raw_iv, short_hs = False, 0.0, 0.0

        if is_credit_spread:
            width = abs(short_strike - long_strike)
            close_mid = min(width, max(0.0, short_mid - long_mid))
            close_ask = min(width, max(close_mid, short_ask - long_bid))
            return (
                close_mid,
                close_ask,
                short_iv_cur,
                long_valid,
                long_raw_iv,
                long_hs,
                short_valid,
                short_raw_iv,
                short_hs,
            )
        return (
            max(0.0, long_mid - short_mid),
            max(0.0, long_bid - short_ask),
            long_iv,
            long_valid,
            long_raw_iv,
            long_hs,
            short_valid,
            short_raw_iv,
            short_hs,
        )

    def extract_em_inputs_fast(
        self,
        underlying: str,
        as_of_et: pd.Timestamp,
        spot_price: float,
        fallback_iv: float,
        *,
        min_dte: int = 0,
        max_dte: int = 14,
    ) -> ExtractEmInputsTuple:
        """Extract ``(has_contracts, atm_iv, straddle_1d_mid)`` via Rust CSR store."""
        ts_et = to_et_timestamp(as_of_et)
        sym = underlying.strip().upper()
        store = self._get_store(sym)
        rust_store = store._get_rust_store()
        if rust_store is not None:
            return rust_store.extract_em_inputs_at_ns(
                _timestamp_to_utc_ns(ts_et),
                self.same_session_only,
                self.max_staleness_minutes,
                int(min_dte),
                int(max_dte),
                float(spot_price),
                float(fallback_iv),
            )

        snap = self.get_chain(
            sym, ts_et, spot_price, causal_iv=fallback_iv, min_dte=min_dte, max_dte=max_dte
        )
        if not snap.contracts or spot_price <= 0.0:
            return (bool(snap.contracts), fallback_iv, None)
        as_of_d = to_et_timestamp(snap.as_of_et).date()
        valid = [
            c
            for c in snap.contracts
            if (
                math.isfinite(c.bid)
                and math.isfinite(c.ask)
                and math.isfinite(c.mid)
                and c.bid >= 0.0
                and c.ask > 0.0
                and c.mid > 0.0
                and c.ask >= c.bid
            )
        ]
        if not valid:
            return (True, fallback_iv, None)
        dte_cache: dict[date, int] = {}

        def _td(exp: date) -> int:
            cached = dte_cache.get(exp)
            if cached is None:
                cached = 0 if exp <= as_of_d else max(0, trading_session_dte(as_of_d, exp))
                dte_cache[exp] = cached
            return cached

        one_dte = [c for c in valid if _td(c.expiration) == 1]
        straddle_mid: float | None = None
        if one_dte:
            t_exp = min(c.expiration for c in one_dte)
            calls_k: dict[float, OptionContract] = {}
            puts_k: dict[float, OptionContract] = {}
            for c in one_dte:
                if c.expiration != t_exp:
                    continue
                k = round(c.strike, 4)
                if c.right == "C" and k not in calls_k:
                    calls_k[k] = c
                elif c.right == "P" and k not in puts_k:
                    puts_k[k] = c
            common = [k for k in calls_k if k in puts_k]
            if common:
                atm_k = min(common, key=lambda k: (abs(k - spot_price), k))
                s_mid = calls_k[atm_k].mid + puts_k[atm_k].mid
                if math.isfinite(s_mid) and s_mid > 0.0:
                    straddle_mid = float(s_mid)

        iv_pool = [c for c in one_dte if math.isfinite(c.iv) and c.iv > 0.0]
        if not iv_pool:
            iv_pool = [
                c for c in valid if _td(c.expiration) >= 1 and math.isfinite(c.iv) and c.iv > 0.0
            ]
        if not iv_pool:
            iv_pool = [c for c in valid if math.isfinite(c.iv) and c.iv > 0.0]
        resolved_iv = fallback_iv
        if iv_pool:
            best_k = min(iv_pool, key=lambda c: (abs(c.strike - spot_price), c.strike)).strike
            ivs = [c.iv for c in iv_pool if math.isclose(c.strike, best_k, abs_tol=1e-4)]
            if ivs:
                mean_iv = sum(ivs) / float(len(ivs))
                if math.isfinite(mean_iv) and mean_iv > 0.0:
                    resolved_iv = float(mean_iv)
        return (True, resolved_iv, straddle_mid)

    def compute_gex_fast(
        self,
        underlying: str,
        as_of_et: pd.Timestamp,
        spot_price: float,
        *,
        config: Layer1Config | None = None,
        vix_value: float | None = None,
        min_dte: int = 0,
        max_dte: int = 14,
    ) -> GexRegimeState:
        """Compute ``GexRegimeState`` via Rust CSR store with Python fallback."""
        from rth_backtest.strategies.institutional_short_dte.config import Layer1Config as _L1Cfg
        from rth_backtest.strategies.institutional_short_dte.regime import compute_gex_profile

        cfg = config or _L1Cfg()
        ts_et = to_et_timestamp(as_of_et)
        sym = underlying.strip().upper()
        store = self._get_store(sym)
        rust_store = store._get_rust_store()
        if rust_store is not None:
            res = rust_store.compute_gex_at_ns(
                _timestamp_to_utc_ns(ts_et),
                self.same_session_only,
                self.max_staleness_minutes,
                int(min_dte),
                int(max_dte),
                float(spot_price),
                int(cfg.gex_dte_min),
                int(cfg.gex_dte_max),
                int(cfg.gex_intraday_dte_max),
                float(cfg.dealer_sign_convention),
                float(cfg.gamma_flip_span_pct),
                float(cfg.gamma_flip_grid_step),
                float(cfg.risk_free_rate),
                float(cfg.dividend_yield),
                float(cfg.positive_gex_sizing_mult),
                float(vix_value) if vix_value is not None else None,
                float(cfg.vix_negative_gex_threshold),
                float(cfg.vix_positive_gex_threshold),
            )
            return _build_gex_regime_state(res, sym, ts_et)

        snap = self.get_chain(
            sym, ts_et, spot_price, min_dte=min_dte, max_dte=max_dte
        )
        return compute_gex_profile(snap, config=cfg, vix_value=vix_value)

    def mark_position_1m_window_fast(
        self,
        underlying: str,
        close_ts_et_seq: Sequence[pd.Timestamp],
        close_ts_ns_seq: Sequence[int],
        adverse_spots: Sequence[float],
        *,
        right: OptionRight,
        expiration: date,
        long_strike: float,
        short_strike: float | None,
        is_credit_spread: bool,
        entry_iv: float,
        short_entry_iv: float | None = None,
        risk_free_rate: float = 0.045,
        dividend_yield: float = 0.0,
        min_half_spread: float = 0.01,
        spread_pct_of_mid: float = 0.002,
        use_calendar_time: bool = True,
        min_dte: int = 0,
        max_dte: int = 14,
        allow_bs_reprice_fallback: bool = False,
    ) -> list[Mark1mWindowTuple]:
        """Batch exact-timestamp marks across a 1m window via Rust CSR store."""
        sym = underlying.strip().upper()
        store = self._get_store(sym)
        rust_store = store._get_rust_store()
        if rust_store is not None:
            return rust_store.mark_position_1m_window_at_ns(
                [int(v) for v in close_ts_ns_seq],
                [float(v) for v in adverse_spots],
                self.same_session_only,
                self.max_staleness_minutes,
                int(min_dte),
                int(max_dte),
                right == "C",
                expiration.toordinal(),
                float(long_strike),
                float(short_strike) if short_strike is not None else None,
                bool(is_credit_spread),
                float(entry_iv),
                float(short_entry_iv) if short_entry_iv is not None else None,
                float(risk_free_rate),
                float(dividend_yield),
                float(min_half_spread),
                float(spread_pct_of_mid),
                bool(use_calendar_time),
                bool(allow_bs_reprice_fallback),
            )

        out: list[Mark1mWindowTuple] = []
        for k, (ts_item, spot_raw) in enumerate(zip(close_ts_et_seq, adverse_spots, strict=True)):
            spot_px = float(spot_raw)
            hit = self.mark_position_fast(
                sym,
                ts_item,
                right=right,
                expiration=expiration,
                long_strike=long_strike,
                short_strike=short_strike,
                is_credit_spread=is_credit_spread,
                spot_price=spot_px,
                entry_iv=entry_iv,
                short_entry_iv=short_entry_iv,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                min_half_spread=min_half_spread,
                spread_pct_of_mid=spread_pct_of_mid,
                use_calendar_time=use_calendar_time,
                min_dte=min_dte,
                max_dte=max_dte,
                require_exact_snapshot_ts=True,
            )
            if hit is not None:
                out.append((k, hit[0], hit[1], hit[2]))
            elif allow_bs_reprice_fallback:
                ts_et = to_et_timestamp(ts_item)
                t_rem = (
                    calendar_years_to_expiry(ts_et, expiration)
                    if use_calendar_time
                    else years_to_expiry(ts_et, expiration)
                )

                def _reprice(
                    strike_px: float,
                    iv_fb: float,
                    _spot: float = spot_px,
                    _t_rem: float = t_rem,
                ) -> tuple[float, float, float, float]:
                    iv_use = iv_fb if (math.isfinite(iv_fb) and iv_fb > 0.0) else 0.25
                    m = bs_price(
                        _spot,
                        strike_px,
                        _t_rem,
                        risk_free_rate,
                        iv_use,
                        right,
                        dividend_yield=dividend_yield,
                    )
                    hs = (
                        max(min_half_spread, spread_pct_of_mid * m)
                        if (_t_rem > 0.0 and m > 0.0)
                        else 0.0
                    )
                    return m, max(0.0, m - hs), m + hs, iv_use

                long_mid, long_bid, _, long_iv = _reprice(long_strike, entry_iv)
                if short_strike is None:
                    out.append((k, long_mid, long_bid, long_iv))
                else:
                    short_iv_fb = (
                        short_entry_iv
                        if (
                            short_entry_iv is not None
                            and math.isfinite(short_entry_iv)
                            and short_entry_iv > 0.0
                        )
                        else long_iv
                    )
                    short_mid, _, short_ask, short_iv_cur = _reprice(short_strike, short_iv_fb)
                    if is_credit_spread:
                        width = abs(short_strike - long_strike)
                        close_mid = min(width, max(0.0, short_mid - long_mid))
                        close_ask = min(width, max(close_mid, short_ask - long_bid))
                        out.append((k, close_mid, close_ask, short_iv_cur))
                    else:
                        out.append(
                            (
                                k,
                                max(0.0, long_mid - short_mid),
                                max(0.0, long_bid - short_ask),
                                long_iv,
                            )
                        )
        return out

    def select_option_contract_fast(
        self,
        underlying: str,
        as_of_et: pd.Timestamp,
        spot_price: float,
        *,
        direction: TradeDirection,
        config: InstitutionalOptionsConfig,
        dte_tier: DteTierName | None = None,
        calendar_gate: CalendarGateState | None = None,
        vix_value: float | None = None,
        entry_iv_rank: float | None = None,
        atm_iv: float | None = None,
        target_t2: float | None = None,
        min_dte: int = 0,
        max_dte: int = 14,
    ) -> tuple[SelectedOptionPlan | None, str]:
        """Select option contract via Rust CSR store without materializing snapshot."""
        ts_et = to_et_timestamp(as_of_et)
        sym = underlying.strip().upper()
        store = self._get_store(sym)
        rust_store = store._get_rust_store()
        if rust_store is not None and rust_store.has_delta():
            dispatch = _resolve_selection_dispatch(
                sym,
                direction,
                config,
                dte_tier=dte_tier,
                calendar_gate=calendar_gate,
                vix_value=vix_value,
                entry_iv_rank=entry_iv_rank,
                atm_iv=atm_iv,
                target_t2=target_t2,
            )
            res = rust_store.select_contract_at_ns(
                _timestamp_to_utc_ns(ts_et),
                self.same_session_only,
                self.max_staleness_minutes,
                int(min_dte),
                int(max_dte),
                float(spot_price),
                *dispatch.params,
            )
            if not res.accepted:
                return None, res.reject_reason
            matched_ts = (
                _utc_ns_to_et_timestamp(res.matched_ns) if res.matched_ns is not None else ts_et
            )
            snap_idx = int(np.searchsorted(store.indptr[1:], res.primary_row_idx, side="right"))
            contract_spot = float(store.snap_spot[snap_idx])
            primary_c = store.materialize_row(res.primary_row_idx, matched_ts, contract_spot)
            secondary_c = (
                store.materialize_row(res.secondary_row_idx, matched_ts, contract_spot)
                if res.secondary_row_idx is not None
                else None
            )
            return _build_selected_option_plan(res, dispatch, direction, primary_c, secondary_c)

        from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
            select_option_contract_with_reason,
        )

        snap = self.get_chain(
            sym, ts_et, spot_price, min_dte=min_dte, max_dte=max_dte
        )
        return select_option_contract_with_reason(
            symbol=sym,
            direction=direction,
            chain=snap,
            config=config,
            dte_tier=dte_tier,
            calendar_gate=calendar_gate,
            vix_value=vix_value,
            entry_iv_rank=entry_iv_rank,
            atm_iv=atm_iv,
            target_t2=target_t2,
        )

    def find_runner_lock_short_fast(
        self,
        position: OpenOptionPosition,
        *,
        current_long_mark: float,
        as_of_et: pd.Timestamp,
        spot_price: float,
        config: RiskLimitsConfig | None = None,
        min_dte: int = 0,
        max_dte: int = 14,
    ) -> tuple[RunnerLockOrder | None, float | None]:
        """Find best outer short leg for ``RUNNER_LOCK`` via Rust CSR store."""
        from rth_backtest.strategies.institutional_short_dte.config import (
            RiskLimitsConfig as _RiskLimitsConfig,
        )
        from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
            RunnerLockOrder as _RunnerLockOrder,
        )
        from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
            evaluate_free_spread_runner_lock,
        )

        cfg = config or _RiskLimitsConfig()
        if (
            position.runner_lock_active
            or position.short_strike is not None
            or position.remaining_contracts < 1
            or position.entry_fill_price <= 0.0
        ):
            return None, None
        gain_pct = (current_long_mark - position.entry_fill_price) / position.entry_fill_price
        req_gain = (
            cfg.runner_lock_put_gain_pct
            if position.direction == "PUT"
            else cfg.runner_lock_call_gain_pct
        )
        if gain_pct < req_gain:
            return None, None

        ts_et = to_et_timestamp(as_of_et)
        sym = position.symbol.strip().upper()
        store = self._get_store(sym)
        rust_store = store._get_rust_store()
        if rust_store is not None:
            hit = rust_store.find_runner_lock_short_at_ns(
                _timestamp_to_utc_ns(ts_et),
                self.same_session_only,
                self.max_staleness_minutes,
                int(min_dte),
                int(max_dte),
                position.expiration.toordinal(),
                position.right == "C",
                float(position.long_strike),
                float(position.entry_fill_price),
                float(cfg.runner_lock_min_width),
                float(cfg.runner_lock_max_width),
                int(cfg.runner_lock_min_open_interest),
                float(cfg.runner_lock_max_spread_dollars),
                float(cfg.runner_lock_max_spread_pct_of_mid),
            )
            if hit is None:
                return None, None
            short_strike, short_bid, short_iv = hit
            order = _RunnerLockOrder(
                action="SELL_TO_OPEN",
                underlying=position.symbol,
                expiration=position.expiration,
                right=position.right,
                long_strike=position.long_strike,
                short_strike=short_strike,
                contracts=position.remaining_contracts,
                short_leg_bid=short_bid,
                original_entry_fill_price=position.entry_fill_price,
                net_locked_cost_basis=position.entry_fill_price - short_bid,
            )
            return order, short_iv

        snap = self.get_chain(
            sym, ts_et, spot_price, min_dte=min_dte, max_dte=max_dte
        )
        order = evaluate_free_spread_runner_lock(
            position,
            current_long_mark=current_long_mark,
            chain=snap,
            config=cfg,
        )
        if order is None:
            return None, None
        short_c = snap.find_contract(position.right, order.short_strike, position.expiration)
        return order, (short_c.iv if short_c is not None else None)

    def compute_iv_term_ratio_fast(
        self,
        underlying: str,
        as_of_et: pd.Timestamp,
        spot_price: float,
        *,
        min_dte: int = 0,
        max_dte: int = 14,
    ) -> float | None:
        """Compute ATM IV term ratio via Rust CSR store with Python fallback."""
        ts_et = to_et_timestamp(as_of_et)
        sym = underlying.strip().upper()
        store = self._get_store(sym)
        rust_store = store._get_rust_store()
        if rust_store is not None:
            return rust_store.compute_iv_term_ratio_at_ns(
                _timestamp_to_utc_ns(ts_et),
                self.same_session_only,
                self.max_staleness_minutes,
                int(min_dte),
                int(max_dte),
                float(spot_price),
            )

        from rth_backtest.strategies.institutional_short_dte.regime import (
            compute_chain_iv_term_ratio,
        )

        snap = self.get_chain(
            sym, ts_et, spot_price, min_dte=min_dte, max_dte=max_dte
        )
        return compute_chain_iv_term_ratio(snap)
