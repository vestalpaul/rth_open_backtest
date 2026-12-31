"""JSON-configurable schema for the 3-Layer Institutional Short-DTE Options Engine."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal, cast

DailyTrendBias = Literal["BEARISH", "BULLISH", "NEUTRAL"]
DailyTrendMode = Literal["STATIC", "CAUSAL_SMA"]
CallBreadthMode = Literal[
    "TICK_STRICT",
    "CROSS_INDEX_IMPULSE",
    "BREADTH_ETF_VWAP",
    "TICK_OR_NON_TICK_FALLBACK",
]
SameBarSymbolPriority = Literal["ALPHABETICAL", "PRIMARY_ORDER"]
ExecutionVehicle = Literal["ETF", "INDEX_CASH_SETTLED"]
DteTierName = Literal["0_DTE", "1_2_DTE", "3_5_DTE", "5_10_DTE"]
CallStructureMode = Literal[
    "DEFAULT",
    "ALWAYS_DEBIT_SPREAD",
    "BULL_PUT_CREDIT_SPREAD",
    "CREDIT_HIGH_IV_DEBIT_LOW_IV",
    "CREDIT_HIGH_IV_ONLY",
]
CreditChartStopMode = Literal["INTRADAY_5M", "SHORT_STRIKE_TOUCH", "NONE"]
EodUnlockedFlattenMode = Literal["OFF", "SELECTIVE", "ALL"]
SizingMode = Literal["NOTIONAL_ALLOC", "STOP_RISK_PCT"]


@dataclass(frozen=True)
class AnchorPivot:
    """Single historical price/date anchor used for AVWAP and optional Fib extensions."""

    date: str
    price: float

    def __post_init__(self) -> None:
        if not self.date.strip():
            raise ValueError("AnchorPivot.date must be non-empty")
        if self.price <= 0.0:
            raise ValueError(f"AnchorPivot.price must be positive, got {self.price}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnchorPivot:
        """Build an ``AnchorPivot`` from a dictionary."""
        return cls(date=str(data["date"]), price=float(data["price"]))


@dataclass(frozen=True)
class SymbolAnchors:
    """Three canonical structural anchor pivots per ticker (Section 1.3)."""

    macro_high_A: AnchorPivot
    climax_low_B: AnchorPivot
    lower_high_C: AnchorPivot

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SymbolAnchors:
        """Build ``SymbolAnchors`` from a nested mapping."""
        return cls(
            macro_high_A=AnchorPivot.from_dict(cast(Mapping[str, Any], data["macro_high_A"])),
            climax_low_B=AnchorPivot.from_dict(cast(Mapping[str, Any], data["climax_low_B"])),
            lower_high_C=AnchorPivot.from_dict(cast(Mapping[str, Any], data["lower_high_C"])),
        )


@dataclass(frozen=True)
class MacroCatalyst:
    """Scheduled macro event timestamp in ET and overnight hold restriction."""

    timestamp_et: str
    name: str
    block_overnight_holds: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MacroCatalyst:
        """Build ``MacroCatalyst`` from a dictionary."""
        return cls(
            timestamp_et=str(data["timestamp_et"]),
            name=str(data["name"]),
            block_overnight_holds=bool(data.get("block_overnight_holds", True)),
        )


@dataclass(frozen=True)
class DeltaTierConfig:
    """Asymmetric Put/Call delta bounds and intended hold limits for one DTE tier."""

    name: DteTierName
    dte_min: int
    dte_max: int
    put_delta_min: float
    put_delta_max: float
    call_delta_min: float
    call_delta_max: float
    max_hold_minutes_put: int
    max_hold_minutes_call: int

    def __post_init__(self) -> None:
        if self.dte_min < 0 or self.dte_max < self.dte_min:
            raise ValueError(f"Invalid DTE bounds: [{self.dte_min}, {self.dte_max}]")
        if not (0.0 < self.put_delta_min <= self.put_delta_max < 1.0):
            raise ValueError("Invalid put delta range")
        if not (0.0 < self.call_delta_min <= self.call_delta_max < 1.0):
            raise ValueError("Invalid call delta range")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DeltaTierConfig:
        """Build ``DeltaTierConfig`` from a dictionary."""
        return cls(
            name=cast(DteTierName, str(data["name"])),
            dte_min=int(data["dte_min"]),
            dte_max=int(data["dte_max"]),
            put_delta_min=float(data["put_delta_min"]),
            put_delta_max=float(data["put_delta_max"]),
            call_delta_min=float(data["call_delta_min"]),
            call_delta_max=float(data["call_delta_max"]),
            max_hold_minutes_put=int(data["max_hold_minutes_put"]),
            max_hold_minutes_call=int(data["max_hold_minutes_call"]),
        )


def default_contract_tiers() -> dict[str, DeltaTierConfig]:
    """Return the canonical Section 5.1 asymmetric contract delta tier lookup table."""
    return {
        "0_DTE": DeltaTierConfig(
            name="0_DTE",
            dte_min=0,
            dte_max=0,
            put_delta_min=0.40,
            put_delta_max=0.55,
            call_delta_min=0.50,
            call_delta_max=0.65,
            max_hold_minutes_put=60,
            max_hold_minutes_call=45,
        ),
        "1_2_DTE": DeltaTierConfig(
            name="1_2_DTE",
            dte_min=1,
            dte_max=2,
            put_delta_min=0.45,
            put_delta_max=0.60,
            call_delta_min=0.55,
            call_delta_max=0.65,
            max_hold_minutes_put=360,
            max_hold_minutes_call=240,
        ),
        "3_5_DTE": DeltaTierConfig(
            name="3_5_DTE",
            dte_min=3,
            dte_max=5,
            put_delta_min=0.50,
            put_delta_max=0.65,
            call_delta_min=0.60,
            call_delta_max=0.70,
            max_hold_minutes_put=1170,
            max_hold_minutes_call=780,
        ),
        "5_10_DTE": DeltaTierConfig(
            name="5_10_DTE",
            dte_min=5,
            dte_max=10,
            put_delta_min=0.50,
            put_delta_max=0.65,
            call_delta_min=0.55,
            call_delta_max=0.70,
            max_hold_minutes_put=1950,
            max_hold_minutes_call=2340,
        ),
    }


def default_anchor_pivots() -> dict[str, SymbolAnchors]:
    """Return Section 1.3 default structural anchors for SPY and QQQ."""
    return {
        "SPY": SymbolAnchors(
            macro_high_A=AnchorPivot(date="2026-10-06", price=781.62),
            climax_low_B=AnchorPivot(date="2026-11-20", price=686.75),
            lower_high_C=AnchorPivot(date="2026-12-02", price=741.32),
        ),
        "QQQ": SymbolAnchors(
            macro_high_A=AnchorPivot(date="2026-10-06", price=762.86),
            climax_low_B=AnchorPivot(date="2026-11-20", price=606.23),
            lower_high_C=AnchorPivot(date="2026-12-03", price=675.47),
        ),
    }


def default_macro_catalysts() -> tuple[MacroCatalyst, ...]:
    """Return Section 1.3 default scheduled ET macro catalysts."""
    return (
        MacroCatalyst(
            timestamp_et="2026-12-16T08:30:00-05:00",
            name="Advance Retail Sales",
            block_overnight_holds=True,
        ),
        MacroCatalyst(
            timestamp_et="2026-12-17T08:30:00-05:00",
            name="Jobless Claims / Housing Starts / Philly Fed",
            block_overnight_holds=True,
        ),
    )


@dataclass(frozen=True)
class Layer1Config:
    """Layer 1 parameters: GEX, Expected Move Cones, and Calendar/OpEx Gates."""

    gex_dte_min: int = 0
    gex_dte_max: int = 7
    gex_intraday_dte_max: int = 2
    dealer_sign_convention: float = 1.0
    gamma_flip_span_pct: float = 0.05
    gamma_flip_grid_step: float = 0.50
    risk_free_rate: float = 0.045
    dividend_yield: float = 0.0
    historical_dividend_yield: float = 0.013
    positive_gex_sizing_mult: float = 0.65
    vix_negative_gex_threshold: float = 20.0
    vix_positive_gex_threshold: float = 16.0
    straddle_em_factor: float = 0.85
    em_horizons_days: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0)
    em_sigma_multipliers: tuple[float, ...] = (0.5, 1.0, 1.5)
    z_high_prob_max: float = 0.50
    z_standard_max: float = 1.00
    z_stretch_max: float = 1.50
    pre_catalyst_cutoff_et: str = "15:45:00"
    pre_catalyst_max_dte: int = 2
    post_catalyst_observe_end_et: str = "09:44:59"
    opex_thursday_cutoff_et: str = "12:00:00"
    block_positive_gex_entries: bool = False
    min_vix_entry: float | None = None
    max_vix_entry: float | None = None
    require_positive_gex_pin_alignment: bool = False
    pin_alignment_deadband_dollars: float = 0.25
    min_vix_entry_call: float | None = None
    counter_trend_sizing_mult: float = 1.0
    daily_trend_mode: DailyTrendMode = "STATIC"
    daily_sma_fast_sessions: int = 20
    daily_sma_slow_sessions: int = 50
    min_atm_iv_entry_put: float | None = None
    block_put_setup_a_in_bull_trend: bool = False
    block_put_setup_b_in_bull_trend: bool = False
    bull_trend_put_min_vix: float | None = None
    block_calls_in_bear_trend: bool = False
    disable_put_wall_magnet_boost_in_bull_trend: bool = False
    exempt_bull_trend_calls_from_positive_gex: bool = False
    require_bull_trend_for_calls: bool = False
    use_paired_daily_trend_on_single_primary: bool = False
    positive_gex_min_iv_term_ratio: float | None = None
    min_put_iv_term_ratio: float | None = None

    def __post_init__(self) -> None:
        if self.min_vix_entry is not None and (
            not math.isfinite(self.min_vix_entry) or self.min_vix_entry < 0.0
        ):
            raise ValueError(f"min_vix_entry must be finite and >= 0, got {self.min_vix_entry}")
        if self.max_vix_entry is not None and (
            not math.isfinite(self.max_vix_entry) or self.max_vix_entry < 0.0
        ):
            raise ValueError(f"max_vix_entry must be finite and >= 0, got {self.max_vix_entry}")
        if (
            self.min_vix_entry is not None
            and self.max_vix_entry is not None
            and self.min_vix_entry > self.max_vix_entry
        ):
            raise ValueError(
                f"min_vix_entry ({self.min_vix_entry}) must be <= "
                f"max_vix_entry ({self.max_vix_entry})"
            )
        if (
            not math.isfinite(self.pin_alignment_deadband_dollars)
            or self.pin_alignment_deadband_dollars < 0.0
        ):
            raise ValueError(
                "pin_alignment_deadband_dollars must be finite and >= 0, "
                f"got {self.pin_alignment_deadband_dollars}"
            )
        if self.min_vix_entry_call is not None and (
            not math.isfinite(self.min_vix_entry_call) or self.min_vix_entry_call < 0.0
        ):
            raise ValueError(
                f"min_vix_entry_call must be finite and >= 0, got {self.min_vix_entry_call}"
            )
        if (
            not math.isfinite(self.counter_trend_sizing_mult)
            or self.counter_trend_sizing_mult <= 0.0
        ):
            raise ValueError(
                "counter_trend_sizing_mult must be finite and > 0, "
                f"got {self.counter_trend_sizing_mult}"
            )
        if self.daily_trend_mode not in ("STATIC", "CAUSAL_SMA"):
            raise ValueError(f"Invalid daily_trend_mode: {self.daily_trend_mode}")
        if (
            isinstance(self.daily_sma_fast_sessions, bool)
            or self.daily_sma_fast_sessions < 5
        ):
            raise ValueError(
                f"daily_sma_fast_sessions must be int >= 5, got {self.daily_sma_fast_sessions}"
            )
        if (
            isinstance(self.daily_sma_slow_sessions, bool)
            or self.daily_sma_slow_sessions < self.daily_sma_fast_sessions
        ):
            raise ValueError(
                f"daily_sma_slow_sessions ({self.daily_sma_slow_sessions}) must be int >= "
                f"daily_sma_fast_sessions ({self.daily_sma_fast_sessions})"
            )
        if self.min_atm_iv_entry_put is not None and (
            not math.isfinite(self.min_atm_iv_entry_put) or self.min_atm_iv_entry_put <= 0.0
        ):
            raise ValueError(
                f"min_atm_iv_entry_put must be finite and > 0, got {self.min_atm_iv_entry_put}"
            )
        if self.bull_trend_put_min_vix is not None and (
            not math.isfinite(self.bull_trend_put_min_vix) or self.bull_trend_put_min_vix < 0.0
        ):
            raise ValueError(
                "bull_trend_put_min_vix must be finite and >= 0, "
                f"got {self.bull_trend_put_min_vix}"
            )
        if not isinstance(self.exempt_bull_trend_calls_from_positive_gex, bool):
            raise ValueError(
                "exempt_bull_trend_calls_from_positive_gex must be a bool, "
                f"got {self.exempt_bull_trend_calls_from_positive_gex!r}"
            )
        if not isinstance(self.require_bull_trend_for_calls, bool):
            raise ValueError(
                "require_bull_trend_for_calls must be a bool, "
                f"got {self.require_bull_trend_for_calls!r}"
            )
        if not isinstance(self.use_paired_daily_trend_on_single_primary, bool):
            raise ValueError(
                "use_paired_daily_trend_on_single_primary must be a bool, "
                f"got {self.use_paired_daily_trend_on_single_primary!r}"
            )
        for ratio_field in ("positive_gex_min_iv_term_ratio", "min_put_iv_term_ratio"):
            raw_ratio = getattr(self, ratio_field)
            if raw_ratio is not None:
                if isinstance(raw_ratio, bool) or not isinstance(raw_ratio, (int, float)):
                    raise ValueError(
                        f"{ratio_field} must be a finite float > 0 or None, got {raw_ratio!r}"
                    )
                fv = float(raw_ratio)
                if not math.isfinite(fv) or fv <= 0.0:
                    raise ValueError(
                        f"{ratio_field} must be finite and > 0, got {raw_ratio!r}"
                    )
                object.__setattr__(self, ratio_field, fv)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Layer1Config:
        """Build ``Layer1Config`` from a partial mapping."""
        base = cls()
        raw_min_vix = data.get("min_vix_entry", base.min_vix_entry)
        raw_max_vix = data.get("max_vix_entry", base.max_vix_entry)
        raw_min_vix_call = data.get("min_vix_entry_call", base.min_vix_entry_call)
        raw_min_atm_iv_put = data.get("min_atm_iv_entry_put", base.min_atm_iv_entry_put)
        raw_bull_put_min_vix = data.get("bull_trend_put_min_vix", base.bull_trend_put_min_vix)
        raw_sma_fast = data.get("daily_sma_fast_sessions", base.daily_sma_fast_sessions)
        raw_sma_slow = data.get("daily_sma_slow_sessions", base.daily_sma_slow_sessions)
        if isinstance(raw_sma_fast, bool):
            raise ValueError(f"daily_sma_fast_sessions must be an int, got bool {raw_sma_fast}")
        if isinstance(raw_sma_slow, bool):
            raise ValueError(f"daily_sma_slow_sessions must be an int, got bool {raw_sma_slow}")
        raw_exempt_bull_pos_gex = data.get(
            "exempt_bull_trend_calls_from_positive_gex",
            base.exempt_bull_trend_calls_from_positive_gex,
        )
        if not isinstance(raw_exempt_bull_pos_gex, bool):
            raise ValueError(
                "exempt_bull_trend_calls_from_positive_gex must be a bool, "
                f"got {raw_exempt_bull_pos_gex!r}"
            )
        raw_req_bull_calls = data.get(
            "require_bull_trend_for_calls",
            base.require_bull_trend_for_calls,
        )
        if not isinstance(raw_req_bull_calls, bool):
            raise ValueError(
                "require_bull_trend_for_calls must be a bool, "
                f"got {raw_req_bull_calls!r}"
            )
        raw_use_paired_dt = data.get(
            "use_paired_daily_trend_on_single_primary",
            base.use_paired_daily_trend_on_single_primary,
        )
        if not isinstance(raw_use_paired_dt, bool):
            raise ValueError(
                "use_paired_daily_trend_on_single_primary must be a bool, "
                f"got {raw_use_paired_dt!r}"
            )
        raw_pos_gex_ratio = data.get(
            "positive_gex_min_iv_term_ratio",
            base.positive_gex_min_iv_term_ratio,
        )
        if raw_pos_gex_ratio is not None and (
            isinstance(raw_pos_gex_ratio, bool)
            or not isinstance(raw_pos_gex_ratio, (int, float))
        ):
            raise ValueError(
                "positive_gex_min_iv_term_ratio must be a float or None, "
                f"got {raw_pos_gex_ratio!r}"
            )
        raw_min_put_ratio = data.get(
            "min_put_iv_term_ratio",
            base.min_put_iv_term_ratio,
        )
        if raw_min_put_ratio is not None and (
            isinstance(raw_min_put_ratio, bool)
            or not isinstance(raw_min_put_ratio, (int, float))
        ):
            raise ValueError(
                "min_put_iv_term_ratio must be a float or None, "
                f"got {raw_min_put_ratio!r}"
            )
        return cls(
            gex_dte_min=int(data.get("gex_dte_min", base.gex_dte_min)),
            gex_dte_max=int(data.get("gex_dte_max", base.gex_dte_max)),
            gex_intraday_dte_max=int(data.get("gex_intraday_dte_max", base.gex_intraday_dte_max)),
            dealer_sign_convention=float(
                data.get("dealer_sign_convention", base.dealer_sign_convention)
            ),
            gamma_flip_span_pct=float(data.get("gamma_flip_span_pct", base.gamma_flip_span_pct)),
            gamma_flip_grid_step=float(data.get("gamma_flip_grid_step", base.gamma_flip_grid_step)),
            risk_free_rate=float(data.get("risk_free_rate", base.risk_free_rate)),
            dividend_yield=float(data.get("dividend_yield", base.dividend_yield)),
            historical_dividend_yield=float(
                data.get("historical_dividend_yield", base.historical_dividend_yield)
            ),
            positive_gex_sizing_mult=float(
                data.get("positive_gex_sizing_mult", base.positive_gex_sizing_mult)
            ),
            vix_negative_gex_threshold=float(
                data.get("vix_negative_gex_threshold", base.vix_negative_gex_threshold)
            ),
            vix_positive_gex_threshold=float(
                data.get("vix_positive_gex_threshold", base.vix_positive_gex_threshold)
            ),
            straddle_em_factor=float(data.get("straddle_em_factor", base.straddle_em_factor)),
            em_horizons_days=tuple(
                float(x) for x in data.get("em_horizons_days", base.em_horizons_days)
            ),
            em_sigma_multipliers=tuple(
                float(x) for x in data.get("em_sigma_multipliers", base.em_sigma_multipliers)
            ),
            z_high_prob_max=float(data.get("z_high_prob_max", base.z_high_prob_max)),
            z_standard_max=float(data.get("z_standard_max", base.z_standard_max)),
            z_stretch_max=float(data.get("z_stretch_max", base.z_stretch_max)),
            pre_catalyst_cutoff_et=str(
                data.get("pre_catalyst_cutoff_et", base.pre_catalyst_cutoff_et)
            ),
            pre_catalyst_max_dte=int(
                data.get("pre_catalyst_max_dte", base.pre_catalyst_max_dte)
            ),
            post_catalyst_observe_end_et=str(
                data.get("post_catalyst_observe_end_et", base.post_catalyst_observe_end_et)
            ),
            opex_thursday_cutoff_et=str(
                data.get("opex_thursday_cutoff_et", base.opex_thursday_cutoff_et)
            ),
            block_positive_gex_entries=bool(
                data.get("block_positive_gex_entries", base.block_positive_gex_entries)
            ),
            min_vix_entry=float(raw_min_vix) if raw_min_vix is not None else None,
            max_vix_entry=float(raw_max_vix) if raw_max_vix is not None else None,
            require_positive_gex_pin_alignment=bool(
                data.get(
                    "require_positive_gex_pin_alignment",
                    base.require_positive_gex_pin_alignment,
                )
            ),
            pin_alignment_deadband_dollars=float(
                data.get(
                    "pin_alignment_deadband_dollars",
                    base.pin_alignment_deadband_dollars,
                )
            ),
            min_vix_entry_call=(
                float(raw_min_vix_call) if raw_min_vix_call is not None else None
            ),
            counter_trend_sizing_mult=float(
                data.get("counter_trend_sizing_mult", base.counter_trend_sizing_mult)
            ),
            daily_trend_mode=cast(
                DailyTrendMode, str(data.get("daily_trend_mode", base.daily_trend_mode))
            ),
            daily_sma_fast_sessions=int(raw_sma_fast),
            daily_sma_slow_sessions=int(raw_sma_slow),
            min_atm_iv_entry_put=(
                float(raw_min_atm_iv_put) if raw_min_atm_iv_put is not None else None
            ),
            block_put_setup_a_in_bull_trend=bool(
                data.get(
                    "block_put_setup_a_in_bull_trend",
                    base.block_put_setup_a_in_bull_trend,
                )
            ),
            block_put_setup_b_in_bull_trend=bool(
                data.get(
                    "block_put_setup_b_in_bull_trend",
                    base.block_put_setup_b_in_bull_trend,
                )
            ),
            bull_trend_put_min_vix=(
                float(raw_bull_put_min_vix) if raw_bull_put_min_vix is not None else None
            ),
            block_calls_in_bear_trend=bool(
                data.get("block_calls_in_bear_trend", base.block_calls_in_bear_trend)
            ),
            disable_put_wall_magnet_boost_in_bull_trend=bool(
                data.get(
                    "disable_put_wall_magnet_boost_in_bull_trend",
                    base.disable_put_wall_magnet_boost_in_bull_trend,
                )
            ),
            exempt_bull_trend_calls_from_positive_gex=raw_exempt_bull_pos_gex,
            require_bull_trend_for_calls=raw_req_bull_calls,
            use_paired_daily_trend_on_single_primary=raw_use_paired_dt,
            positive_gex_min_iv_term_ratio=(
                float(raw_pos_gex_ratio) if raw_pos_gex_ratio is not None else None
            ),
            min_put_iv_term_ratio=(
                float(raw_min_put_ratio) if raw_min_put_ratio is not None else None
            ),
        )


@dataclass(frozen=True)
class Layer2Config:
    """Layer 2 parameters: AVWAP, Liquidity Levels, Internals, and 4 Setups."""

    rvol_lookback_sessions: int = 20
    rvol_min_periods: int = 5
    rvol_breakout_min: float = 1.25
    rvol_reclaim_min: float = 1.20
    call_tick_min: float = 400.0
    call_tick_window_bars: int = 3
    gap_min_pct: float = 0.0025
    resistance_tolerance_pct: float = 0.0015
    retest_tolerance_pct: float = 0.0015
    retest_max_bars: int = 6
    sweep_reclaim_max_bars: int = 6
    vwap_pullback_tolerance_pct: float = 0.0010
    chart_stop_buffer_pct: float = 0.0005
    macro_pivot_stop_buffer_dollars: float = 1.00
    vix_rising_lookback_bars: int = 2
    put_setup_a_min_rvol: float = 0.0
    enable_put_setup_b: bool = True
    put_setup_b_retest_min_rvol: float = 0.0
    defer_vwap_pullback_latch_until_accepted: bool = False
    rolling_anchor_lookback_sessions: int | None = None
    wire_profile_and_reclaim_context: bool = False
    rvol_epoch_reset_dates: tuple[str, ...] = ()
    strict_rvol_warmup: bool = False
    call_breadth_mode: CallBreadthMode = "TICK_STRICT"
    call_setup_b_min_rvol: float = 0.0
    call_impulse_lookback_bars: int = 3
    call_impulse_min_ret_pct: float = 0.0008
    enable_call_setup_a: bool = True
    enable_call_setup_b: bool = True
    call_breadth_allow_vwap_trend_pullback: bool = False
    call_setup_b_buffered_stop: bool = False
    enable_put_setup_a: bool = True
    call_max_vix_vwap_ratio: float = 1.0
    vpa_spread_lookback_bars: int = 20
    vpa_spread_min_periods: int = 5
    enable_put_setup_a_vpa_upthrust: bool = False
    put_setup_a_upthrust_min_upper_wick: float = 0.50
    put_setup_a_upthrust_max_clv: float = 0.35
    put_setup_a_upthrust_min_rvol: float = 1.25
    call_setup_b_orb_min_clv: float | None = None
    call_setup_b_orb_min_spread_ratio: float | None = None
    call_setup_b_orb_max_upper_wick: float | None = None
    call_setup_b_pullback_require_volume_dryup: bool = False
    vwap_pullback_cooldown_bars: int | None = None
    put_setup_b_require_retest_volume_dryup: bool = False
    call_setup_a_sweep_min_rvol: float = 0.0
    enable_call_setup_a_stopping_hammer: bool = False
    call_setup_a_hammer_min_lower_wick: float = 0.55
    call_setup_a_hammer_min_clv: float = 0.65
    call_setup_a_hammer_min_rvol: float = 1.50
    confirmation_symbol: str | None = None
    put_require_breadth_below_vwap: bool = False
    include_orl15_in_call_setup_a: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.put_setup_a_min_rvol) or self.put_setup_a_min_rvol < 0.0:
            raise ValueError(
                f"put_setup_a_min_rvol must be finite and >= 0, got {self.put_setup_a_min_rvol}"
            )
        if (
            isinstance(self.put_setup_b_retest_min_rvol, bool)
            or not math.isfinite(self.put_setup_b_retest_min_rvol)
            or self.put_setup_b_retest_min_rvol < 0.0
        ):
            raise ValueError(
                "put_setup_b_retest_min_rvol must be finite and >= 0, "
                f"got {self.put_setup_b_retest_min_rvol}"
            )
        if self.rolling_anchor_lookback_sessions is not None and (
            isinstance(self.rolling_anchor_lookback_sessions, bool)
            or self.rolling_anchor_lookback_sessions < 5
        ):
            raise ValueError(
                "rolling_anchor_lookback_sessions must be >= 5 when set, "
                f"got {self.rolling_anchor_lookback_sessions}"
            )
        if isinstance(self.rvol_epoch_reset_dates, (str, bytes)):
            raise ValueError("rvol_epoch_reset_dates must be a sequence of ISO date strings")
        norm_resets = tuple(
            sorted(
                {
                    date.fromisoformat(str(s).strip()).isoformat()
                    for s in self.rvol_epoch_reset_dates
                }
            )
        )
        object.__setattr__(self, "rvol_epoch_reset_dates", norm_resets)
        if self.call_breadth_mode not in (
            "TICK_STRICT",
            "CROSS_INDEX_IMPULSE",
            "BREADTH_ETF_VWAP",
            "TICK_OR_NON_TICK_FALLBACK",
        ):
            raise ValueError(f"Invalid call_breadth_mode: {self.call_breadth_mode}")
        if not math.isfinite(self.call_setup_b_min_rvol) or self.call_setup_b_min_rvol < 0.0:
            raise ValueError(
                f"call_setup_b_min_rvol must be finite and >= 0, got {self.call_setup_b_min_rvol}"
            )
        if (
            isinstance(self.call_impulse_lookback_bars, bool)
            or self.call_impulse_lookback_bars < 1
        ):
            raise ValueError(
                "call_impulse_lookback_bars must be int >= 1, "
                f"got {self.call_impulse_lookback_bars}"
            )
        if (
            not math.isfinite(self.call_impulse_min_ret_pct)
            or self.call_impulse_min_ret_pct < 0.0
        ):
            raise ValueError(
                "call_impulse_min_ret_pct must be finite and >= 0, "
                f"got {self.call_impulse_min_ret_pct}"
            )
        if not isinstance(self.enable_call_setup_a, bool):
            raise ValueError(
                f"enable_call_setup_a must be a bool, got {self.enable_call_setup_a!r}"
            )
        if not isinstance(self.enable_call_setup_b, bool):
            raise ValueError(
                f"enable_call_setup_b must be a bool, got {self.enable_call_setup_b!r}"
            )
        if not isinstance(self.call_breadth_allow_vwap_trend_pullback, bool):
            raise ValueError(
                "call_breadth_allow_vwap_trend_pullback must be a bool, "
                f"got {self.call_breadth_allow_vwap_trend_pullback!r}"
            )
        if not isinstance(self.call_setup_b_buffered_stop, bool):
            raise ValueError(
                "call_setup_b_buffered_stop must be a bool, "
                f"got {self.call_setup_b_buffered_stop!r}"
            )
        if not isinstance(self.enable_put_setup_a, bool):
            raise ValueError(
                f"enable_put_setup_a must be a bool, got {self.enable_put_setup_a!r}"
            )
        if (
            isinstance(self.call_max_vix_vwap_ratio, bool)
            or not isinstance(self.call_max_vix_vwap_ratio, (int, float))
            or not math.isfinite(self.call_max_vix_vwap_ratio)
            or self.call_max_vix_vwap_ratio < 1.0
        ):
            raise ValueError(
                "call_max_vix_vwap_ratio must be finite and >= 1.0, "
                f"got {self.call_max_vix_vwap_ratio!r}"
            )
        if (
            isinstance(self.vpa_spread_lookback_bars, bool)
            or not isinstance(self.vpa_spread_lookback_bars, int)
            or self.vpa_spread_lookback_bars < 1
        ):
            raise ValueError(
                "vpa_spread_lookback_bars must be int >= 1, "
                f"got {self.vpa_spread_lookback_bars!r}"
            )
        if (
            isinstance(self.vpa_spread_min_periods, bool)
            or not isinstance(self.vpa_spread_min_periods, int)
            or not (1 <= self.vpa_spread_min_periods <= self.vpa_spread_lookback_bars)
        ):
            raise ValueError(
                "vpa_spread_min_periods must be int in [1, vpa_spread_lookback_bars], "
                f"got {self.vpa_spread_min_periods!r}"
            )
        for bool_field in (
            "enable_put_setup_a_vpa_upthrust",
            "call_setup_b_pullback_require_volume_dryup",
            "put_setup_b_require_retest_volume_dryup",
            "enable_call_setup_a_stopping_hammer",
            "put_require_breadth_below_vwap",
            "include_orl15_in_call_setup_a",
        ):
            val = getattr(self, bool_field)
            if not isinstance(val, bool):
                raise ValueError(f"{bool_field} must be a bool, got {val!r}")
        if self.confirmation_symbol is not None:
            if isinstance(self.confirmation_symbol, bool) or not isinstance(
                self.confirmation_symbol, str
            ):
                raise ValueError(
                    "confirmation_symbol must be a non-empty str or None, "
                    f"got {self.confirmation_symbol!r}"
                )
            norm_conf = self.confirmation_symbol.strip().upper()
            if not norm_conf:
                raise ValueError("confirmation_symbol must be non-empty when set")
            object.__setattr__(self, "confirmation_symbol", norm_conf)
        if self.vwap_pullback_cooldown_bars is not None and (
            isinstance(self.vwap_pullback_cooldown_bars, bool)
            or not isinstance(self.vwap_pullback_cooldown_bars, int)
            or self.vwap_pullback_cooldown_bars < 1
        ):
            raise ValueError(
                "vwap_pullback_cooldown_bars must be int >= 1 or None, "
                f"got {self.vwap_pullback_cooldown_bars!r}"
            )
        for field_name, lo, hi, lo_inc, hi_inc in (
            ("put_setup_a_upthrust_min_upper_wick", 0.0, 1.0, False, True),
            ("put_setup_a_upthrust_max_clv", 0.0, 1.0, True, False),
            ("put_setup_a_upthrust_min_rvol", 0.0, None, True, False),
            ("call_setup_a_sweep_min_rvol", 0.0, None, True, False),
            ("call_setup_a_hammer_min_lower_wick", 0.0, 1.0, False, True),
            ("call_setup_a_hammer_min_clv", 0.0, 1.0, False, True),
            ("call_setup_a_hammer_min_rvol", 0.0, None, False, False),
        ):
            raw_v = getattr(self, field_name)
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
                raise ValueError(f"{field_name} must be a finite float, got {raw_v!r}")
            fv = float(raw_v)
            if not math.isfinite(fv):
                raise ValueError(f"{field_name} must be finite, got {raw_v!r}")
            if (fv < lo) if lo_inc else (fv <= lo):
                op = ">=" if lo_inc else ">"
                raise ValueError(f"{field_name} must be {op} {lo}, got {raw_v!r}")
            if hi is not None and ((fv > hi) if hi_inc else (fv >= hi)):
                op = "<=" if hi_inc else "<"
                raise ValueError(f"{field_name} must be {op} {hi}, got {raw_v!r}")
            object.__setattr__(self, field_name, fv)
        for field_name, lo, hi, lo_inc, hi_inc in (
            ("call_setup_b_orb_min_clv", 0.0, 1.0, False, True),
            ("call_setup_b_orb_min_spread_ratio", 0.0, None, False, False),
            ("call_setup_b_orb_max_upper_wick", 0.0, 1.0, True, False),
        ):
            raw_v = getattr(self, field_name)
            if raw_v is not None:
                if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
                    raise ValueError(
                        f"{field_name} must be a finite float or None, got {raw_v!r}"
                    )
                fv = float(raw_v)
                if not math.isfinite(fv):
                    raise ValueError(f"{field_name} must be finite, got {raw_v!r}")
                if (fv < lo) if lo_inc else (fv <= lo):
                    op = ">=" if lo_inc else ">"
                    raise ValueError(f"{field_name} must be {op} {lo}, got {raw_v!r}")
                if hi is not None and ((fv > hi) if hi_inc else (fv >= hi)):
                    op = "<=" if hi_inc else "<"
                    raise ValueError(f"{field_name} must be {op} {hi}, got {raw_v!r}")
                object.__setattr__(self, field_name, fv)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Layer2Config:
        """Build ``Layer2Config`` from a partial mapping."""
        base = cls()
        raw_rolling_lb = data.get(
            "rolling_anchor_lookback_sessions",
            base.rolling_anchor_lookback_sessions,
        )
        if isinstance(raw_rolling_lb, bool):
            raise ValueError(
                "rolling_anchor_lookback_sessions must be an int or None, "
                f"got bool {raw_rolling_lb}"
            )
        raw_resets = data.get("rvol_epoch_reset_dates", base.rvol_epoch_reset_dates)
        if isinstance(raw_resets, (str, bytes)) or not isinstance(raw_resets, (list, tuple)):
            raise ValueError("rvol_epoch_reset_dates must be a list or tuple of ISO date strings")
        raw_put_b_rvol = data.get("put_setup_b_retest_min_rvol", base.put_setup_b_retest_min_rvol)
        if isinstance(raw_put_b_rvol, bool):
            raise ValueError(
                f"put_setup_b_retest_min_rvol must be a float, got bool {raw_put_b_rvol}"
            )
        raw_imp_lb = data.get("call_impulse_lookback_bars", base.call_impulse_lookback_bars)
        if isinstance(raw_imp_lb, bool):
            raise ValueError(
                f"call_impulse_lookback_bars must be an int, got bool {raw_imp_lb}"
            )
        raw_enable_call_a = data.get("enable_call_setup_a", base.enable_call_setup_a)
        if not isinstance(raw_enable_call_a, bool):
            raise ValueError(
                f"enable_call_setup_a must be a bool, got {raw_enable_call_a!r}"
            )
        raw_enable_call_b = data.get("enable_call_setup_b", base.enable_call_setup_b)
        if not isinstance(raw_enable_call_b, bool):
            raise ValueError(
                f"enable_call_setup_b must be a bool, got {raw_enable_call_b!r}"
            )
        raw_call_vwap_pb = data.get(
            "call_breadth_allow_vwap_trend_pullback",
            base.call_breadth_allow_vwap_trend_pullback,
        )
        if not isinstance(raw_call_vwap_pb, bool):
            raise ValueError(
                "call_breadth_allow_vwap_trend_pullback must be a bool, "
                f"got {raw_call_vwap_pb!r}"
            )
        raw_call_b_buf = data.get(
            "call_setup_b_buffered_stop", base.call_setup_b_buffered_stop
        )
        if not isinstance(raw_call_b_buf, bool):
            raise ValueError(
                f"call_setup_b_buffered_stop must be a bool, got {raw_call_b_buf!r}"
            )
        raw_enable_put_a = data.get("enable_put_setup_a", base.enable_put_setup_a)
        if not isinstance(raw_enable_put_a, bool):
            raise ValueError(
                f"enable_put_setup_a must be a bool, got {raw_enable_put_a!r}"
            )
        raw_call_vix_ratio = data.get("call_max_vix_vwap_ratio", base.call_max_vix_vwap_ratio)
        if isinstance(raw_call_vix_ratio, bool) or not isinstance(
            raw_call_vix_ratio, (int, float)
        ):
            raise ValueError(
                f"call_max_vix_vwap_ratio must be a float, got {raw_call_vix_ratio!r}"
            )
        raw_vpa_lb = data.get("vpa_spread_lookback_bars", base.vpa_spread_lookback_bars)
        if isinstance(raw_vpa_lb, bool) or not isinstance(raw_vpa_lb, int):
            raise ValueError(
                f"vpa_spread_lookback_bars must be an int, got {raw_vpa_lb!r}"
            )
        raw_vpa_mp = data.get("vpa_spread_min_periods", base.vpa_spread_min_periods)
        if isinstance(raw_vpa_mp, bool) or not isinstance(raw_vpa_mp, int):
            raise ValueError(
                f"vpa_spread_min_periods must be an int, got {raw_vpa_mp!r}"
            )
        raw_cd_bars = data.get("vwap_pullback_cooldown_bars", base.vwap_pullback_cooldown_bars)
        if raw_cd_bars is not None and (
            isinstance(raw_cd_bars, bool) or not isinstance(raw_cd_bars, int)
        ):
            raise ValueError(
                f"vwap_pullback_cooldown_bars must be an int or None, got {raw_cd_bars!r}"
            )
        raw_conf_sym = data.get("confirmation_symbol", base.confirmation_symbol)
        if raw_conf_sym is not None and (
            isinstance(raw_conf_sym, bool) or not isinstance(raw_conf_sym, str)
        ):
            raise ValueError(
                f"confirmation_symbol must be a str or None, got {raw_conf_sym!r}"
            )
        w8b_bools: dict[str, bool] = {}
        for bool_field in (
            "enable_put_setup_a_vpa_upthrust",
            "call_setup_b_pullback_require_volume_dryup",
            "put_setup_b_require_retest_volume_dryup",
            "enable_call_setup_a_stopping_hammer",
            "put_require_breadth_below_vwap",
            "include_orl15_in_call_setup_a",
        ):
            raw_b = data.get(bool_field, getattr(base, bool_field))
            if not isinstance(raw_b, bool):
                raise ValueError(f"{bool_field} must be a bool, got {raw_b!r}")
            w8b_bools[bool_field] = raw_b
        w8b_floats: dict[str, float] = {}
        for float_field in (
            "put_setup_a_upthrust_min_upper_wick",
            "put_setup_a_upthrust_max_clv",
            "put_setup_a_upthrust_min_rvol",
            "call_setup_a_sweep_min_rvol",
            "call_setup_a_hammer_min_lower_wick",
            "call_setup_a_hammer_min_clv",
            "call_setup_a_hammer_min_rvol",
        ):
            raw_f = data.get(float_field, getattr(base, float_field))
            if isinstance(raw_f, bool) or not isinstance(raw_f, (int, float)):
                raise ValueError(f"{float_field} must be a float, got {raw_f!r}")
            w8b_floats[float_field] = float(raw_f)
        w8b_opt_floats: dict[str, float | None] = {}
        for opt_float_field in (
            "call_setup_b_orb_min_clv",
            "call_setup_b_orb_min_spread_ratio",
            "call_setup_b_orb_max_upper_wick",
        ):
            raw_of = data.get(opt_float_field, getattr(base, opt_float_field))
            if raw_of is not None and (
                isinstance(raw_of, bool) or not isinstance(raw_of, (int, float))
            ):
                raise ValueError(f"{opt_float_field} must be a float or None, got {raw_of!r}")
            w8b_opt_floats[opt_float_field] = float(raw_of) if raw_of is not None else None
        return cls(
            rvol_lookback_sessions=int(
                data.get("rvol_lookback_sessions", base.rvol_lookback_sessions)
            ),
            rvol_min_periods=int(data.get("rvol_min_periods", base.rvol_min_periods)),
            rvol_breakout_min=float(data.get("rvol_breakout_min", base.rvol_breakout_min)),
            rvol_reclaim_min=float(data.get("rvol_reclaim_min", base.rvol_reclaim_min)),
            call_tick_min=float(data.get("call_tick_min", base.call_tick_min)),
            call_tick_window_bars=int(
                data.get("call_tick_window_bars", base.call_tick_window_bars)
            ),
            gap_min_pct=float(data.get("gap_min_pct", base.gap_min_pct)),
            resistance_tolerance_pct=float(
                data.get("resistance_tolerance_pct", base.resistance_tolerance_pct)
            ),
            retest_tolerance_pct=float(
                data.get("retest_tolerance_pct", base.retest_tolerance_pct)
            ),
            retest_max_bars=int(data.get("retest_max_bars", base.retest_max_bars)),
            sweep_reclaim_max_bars=int(
                data.get("sweep_reclaim_max_bars", base.sweep_reclaim_max_bars)
            ),
            vwap_pullback_tolerance_pct=float(
                data.get("vwap_pullback_tolerance_pct", base.vwap_pullback_tolerance_pct)
            ),
            chart_stop_buffer_pct=float(
                data.get("chart_stop_buffer_pct", base.chart_stop_buffer_pct)
            ),
            macro_pivot_stop_buffer_dollars=float(
                data.get(
                    "macro_pivot_stop_buffer_dollars",
                    base.macro_pivot_stop_buffer_dollars,
                )
            ),
            vix_rising_lookback_bars=int(
                data.get("vix_rising_lookback_bars", base.vix_rising_lookback_bars)
            ),
            put_setup_a_min_rvol=float(
                data.get("put_setup_a_min_rvol", base.put_setup_a_min_rvol)
            ),
            enable_put_setup_b=bool(
                data.get("enable_put_setup_b", base.enable_put_setup_b)
            ),
            put_setup_b_retest_min_rvol=float(raw_put_b_rvol),
            defer_vwap_pullback_latch_until_accepted=bool(
                data.get(
                    "defer_vwap_pullback_latch_until_accepted",
                    base.defer_vwap_pullback_latch_until_accepted,
                )
            ),
            rolling_anchor_lookback_sessions=(
                int(raw_rolling_lb) if raw_rolling_lb is not None else None
            ),
            wire_profile_and_reclaim_context=bool(
                data.get(
                    "wire_profile_and_reclaim_context",
                    base.wire_profile_and_reclaim_context,
                )
            ),
            rvol_epoch_reset_dates=tuple(str(d) for d in raw_resets),
            strict_rvol_warmup=bool(
                data.get("strict_rvol_warmup", base.strict_rvol_warmup)
            ),
            call_breadth_mode=cast(
                CallBreadthMode, str(data.get("call_breadth_mode", base.call_breadth_mode))
            ),
            call_setup_b_min_rvol=float(
                data.get("call_setup_b_min_rvol", base.call_setup_b_min_rvol)
            ),
            call_impulse_lookback_bars=int(raw_imp_lb),
            call_impulse_min_ret_pct=float(
                data.get("call_impulse_min_ret_pct", base.call_impulse_min_ret_pct)
            ),
            enable_call_setup_a=raw_enable_call_a,
            enable_call_setup_b=raw_enable_call_b,
            call_breadth_allow_vwap_trend_pullback=raw_call_vwap_pb,
            call_setup_b_buffered_stop=raw_call_b_buf,
            enable_put_setup_a=raw_enable_put_a,
            call_max_vix_vwap_ratio=float(raw_call_vix_ratio),
            vpa_spread_lookback_bars=raw_vpa_lb,
            vpa_spread_min_periods=raw_vpa_mp,
            enable_put_setup_a_vpa_upthrust=w8b_bools["enable_put_setup_a_vpa_upthrust"],
            put_setup_a_upthrust_min_upper_wick=w8b_floats[
                "put_setup_a_upthrust_min_upper_wick"
            ],
            put_setup_a_upthrust_max_clv=w8b_floats["put_setup_a_upthrust_max_clv"],
            put_setup_a_upthrust_min_rvol=w8b_floats["put_setup_a_upthrust_min_rvol"],
            call_setup_b_orb_min_clv=w8b_opt_floats["call_setup_b_orb_min_clv"],
            call_setup_b_orb_min_spread_ratio=w8b_opt_floats[
                "call_setup_b_orb_min_spread_ratio"
            ],
            call_setup_b_orb_max_upper_wick=w8b_opt_floats["call_setup_b_orb_max_upper_wick"],
            call_setup_b_pullback_require_volume_dryup=w8b_bools[
                "call_setup_b_pullback_require_volume_dryup"
            ],
            vwap_pullback_cooldown_bars=raw_cd_bars,
            put_setup_b_require_retest_volume_dryup=w8b_bools[
                "put_setup_b_require_retest_volume_dryup"
            ],
            call_setup_a_sweep_min_rvol=w8b_floats["call_setup_a_sweep_min_rvol"],
            enable_call_setup_a_stopping_hammer=w8b_bools[
                "enable_call_setup_a_stopping_hammer"
            ],
            call_setup_a_hammer_min_lower_wick=w8b_floats[
                "call_setup_a_hammer_min_lower_wick"
            ],
            call_setup_a_hammer_min_clv=w8b_floats["call_setup_a_hammer_min_clv"],
            call_setup_a_hammer_min_rvol=w8b_floats["call_setup_a_hammer_min_rvol"],
            confirmation_symbol=raw_conf_sym,
            put_require_breadth_below_vwap=w8b_bools["put_require_breadth_below_vwap"],
            include_orl15_in_call_setup_a=w8b_bools["include_orl15_in_call_setup_a"],
        )


@dataclass(frozen=True)
class Layer3Config:
    """Layer 3 parameters: Volume Profile, Optional Fib Flag, Liquidity & Contract Selection."""

    vp_bucket_size: float = 0.25
    vp_value_area_pct: float = 0.70
    vp_hvn_std_mult: float = 1.0
    vp_lvn_std_mult: float = 0.5
    vp_lvn_percentile: float = 25.0
    vp_inside_hvn_tolerance_pct: float = 0.0015
    vp_front_run_dollars: float = 0.35
    vp_use_proportional_distribution: bool = True
    fib_ratios: tuple[float, ...] = (0.382, 0.50, 0.618, 0.786, 1.00)
    fib_confluence_tolerance_pct: float = 0.0015
    max_option_spread_dollars: float = 0.05
    max_option_spread_pct_of_mid: float = 0.02
    min_option_open_interest: int = 500
    high_iv_rank_threshold: float = 60.0
    high_vix_spread_threshold: float = 25.0
    spread_width_min_dollars: float = 5.0
    spread_width_max_dollars: float = 10.0
    debit_spread_call_long_delta: tuple[float, float] = (0.60, 0.65)
    debit_spread_call_short_delta: tuple[float, float] = (0.25, 0.35)
    debit_spread_put_long_delta: tuple[float, float] = (0.55, 0.65)
    debit_spread_put_short_delta: tuple[float, float] = (0.25, 0.35)
    allow_high_iv_put_debit_spread: bool = False
    large_account_spx_threshold: float = 250_000.0
    contract_tiers: dict[str, DeltaTierConfig] = field(default_factory=default_contract_tiers)
    default_dte_tier: DteTierName = "1_2_DTE"
    front_run_intraday_walls_t1: bool = False
    min_wall_t1_room_em_mult: float = 0.15
    wall_break_proximity_dollars: float = 1.50
    tag_wall_magnet_driver: bool = False
    require_put_gex_wall_magnet: bool = False
    high_atm_iv_spread_threshold: float | None = None
    iv_rank_lookback_sessions: int = 60
    iv_rank_min_periods: int = 20
    max_implied_chart_stop_pct: float | None = None
    vp_composite_lookback_sessions: int | None = None
    enforce_debit_spread_delta_band: bool = False
    debit_spread_max_leg_spread_dollars: float | None = None
    debit_spread_fallback_to_long_option: bool = False
    min_contract_iv_put: float | None = None
    apply_chart_stop_geometry_to_spreads: bool = False
    allow_high_iv_call_debit_spread: bool = True
    call_wall_front_run_positive_gex_only: bool = False
    call_structure_mode: CallStructureMode = "DEFAULT"
    call_dte_tier_override: DteTierName | None = None
    credit_dte_tier_override: DteTierName | None = None
    credit_spread_put_short_delta: tuple[float, float] = (0.22, 0.32)
    credit_spread_max_leg_spread_dollars: float = 0.12
    credit_spread_max_leg_spread_pct_of_mid: float = 0.05
    min_credit_dollars: float = 0.35
    min_credit_to_width_ratio: float = 0.10
    bull_credit_min_vix: float = 15.0
    bull_credit_min_iv_rank: float | None = 25.0
    enforce_min_t1_room_on_profile_nodes: bool = False

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.min_wall_t1_room_em_mult)
            or self.min_wall_t1_room_em_mult < 0.0
        ):
            raise ValueError(
                "min_wall_t1_room_em_mult must be finite and >= 0, "
                f"got {self.min_wall_t1_room_em_mult}"
            )
        if (
            not math.isfinite(self.wall_break_proximity_dollars)
            or self.wall_break_proximity_dollars < 0.0
        ):
            raise ValueError(
                "wall_break_proximity_dollars must be finite and >= 0, "
                f"got {self.wall_break_proximity_dollars}"
            )
        if self.high_atm_iv_spread_threshold is not None and (
            not math.isfinite(self.high_atm_iv_spread_threshold)
            or self.high_atm_iv_spread_threshold <= 0.0
        ):
            raise ValueError(
                "high_atm_iv_spread_threshold must be finite and > 0, "
                f"got {self.high_atm_iv_spread_threshold}"
            )
        if (
            isinstance(self.iv_rank_lookback_sessions, bool)
            or self.iv_rank_lookback_sessions < 5
        ):
            raise ValueError(
                f"iv_rank_lookback_sessions must be >= 5, got {self.iv_rank_lookback_sessions}"
            )
        if isinstance(self.iv_rank_min_periods, bool) or not (
            1 <= self.iv_rank_min_periods <= self.iv_rank_lookback_sessions
        ):
            raise ValueError(
                f"iv_rank_min_periods ({self.iv_rank_min_periods}) must be in "
                f"[1, {self.iv_rank_lookback_sessions}]"
            )
        if self.max_implied_chart_stop_pct is not None and (
            not math.isfinite(self.max_implied_chart_stop_pct)
            or self.max_implied_chart_stop_pct <= 0.0
        ):
            raise ValueError(
                "max_implied_chart_stop_pct must be finite and > 0, "
                f"got {self.max_implied_chart_stop_pct}"
            )
        if self.vp_composite_lookback_sessions is not None and (
            isinstance(self.vp_composite_lookback_sessions, bool)
            or self.vp_composite_lookback_sessions < 5
        ):
            raise ValueError(
                "vp_composite_lookback_sessions must be int >= 5 when set, "
                f"got {self.vp_composite_lookback_sessions}"
            )
        if self.debit_spread_max_leg_spread_dollars is not None and (
            isinstance(self.debit_spread_max_leg_spread_dollars, bool)
            or not math.isfinite(self.debit_spread_max_leg_spread_dollars)
            or self.debit_spread_max_leg_spread_dollars <= 0.0
        ):
            raise ValueError(
                "debit_spread_max_leg_spread_dollars must be finite and > 0, "
                f"got {self.debit_spread_max_leg_spread_dollars}"
            )
        if self.min_contract_iv_put is not None and (
            isinstance(self.min_contract_iv_put, bool)
            or not math.isfinite(self.min_contract_iv_put)
            or self.min_contract_iv_put <= 0.0
        ):
            raise ValueError(
                "min_contract_iv_put must be finite and > 0, "
                f"got {self.min_contract_iv_put}"
            )
        if not isinstance(self.allow_high_iv_call_debit_spread, bool):
            raise ValueError(
                "allow_high_iv_call_debit_spread must be a bool, "
                f"got {self.allow_high_iv_call_debit_spread!r}"
            )
        if not isinstance(self.call_wall_front_run_positive_gex_only, bool):
            raise ValueError(
                "call_wall_front_run_positive_gex_only must be a bool, "
                f"got {self.call_wall_front_run_positive_gex_only!r}"
            )
        if not isinstance(self.enforce_min_t1_room_on_profile_nodes, bool):
            raise ValueError(
                "enforce_min_t1_room_on_profile_nodes must be a bool, "
                f"got {self.enforce_min_t1_room_on_profile_nodes!r}"
            )
        merged_tiers = {**default_contract_tiers(), **dict(self.contract_tiers)}
        object.__setattr__(self, "contract_tiers", merged_tiers)
        if not isinstance(self.default_dte_tier, str) or self.default_dte_tier not in merged_tiers:
            raise ValueError(
                f"default_dte_tier ({self.default_dte_tier!r}) must be in contract_tiers"
            )
        if self.call_dte_tier_override is not None and (
            not isinstance(self.call_dte_tier_override, str)
            or self.call_dte_tier_override not in merged_tiers
        ):
            raise ValueError(
                f"call_dte_tier_override ({self.call_dte_tier_override!r}) "
                "must be in contract_tiers"
            )
        if self.credit_dte_tier_override is not None and (
            not isinstance(self.credit_dte_tier_override, str)
            or self.credit_dte_tier_override not in merged_tiers
        ):
            raise ValueError(
                f"credit_dte_tier_override ({self.credit_dte_tier_override!r}) "
                "must be in contract_tiers"
            )
        if self.call_structure_mode not in (
            "DEFAULT",
            "ALWAYS_DEBIT_SPREAD",
            "BULL_PUT_CREDIT_SPREAD",
            "CREDIT_HIGH_IV_DEBIT_LOW_IV",
            "CREDIT_HIGH_IV_ONLY",
        ):
            raise ValueError(f"Invalid call_structure_mode: {self.call_structure_mode!r}")
        if (
            isinstance(self.credit_spread_put_short_delta, (str, bytes))
            or len(self.credit_spread_put_short_delta) != 2
        ):
            raise ValueError(
                "credit_spread_put_short_delta must be a 2-tuple of floats, "
                f"got {self.credit_spread_put_short_delta!r}"
            )
        sd_lo, sd_hi = self.credit_spread_put_short_delta
        if (
            isinstance(sd_lo, bool)
            or isinstance(sd_hi, bool)
            or not isinstance(sd_lo, (int, float))
            or not isinstance(sd_hi, (int, float))
            or not math.isfinite(sd_lo)
            or not math.isfinite(sd_hi)
            or not (0.0 < sd_lo <= sd_hi < 1.0)
        ):
            raise ValueError(
                "credit_spread_put_short_delta must satisfy 0.0 < lo <= hi < 1.0, "
                f"got {self.credit_spread_put_short_delta!r}"
            )
        object.__setattr__(
            self, "credit_spread_put_short_delta", (float(sd_lo), float(sd_hi))
        )
        if (
            isinstance(self.credit_spread_max_leg_spread_dollars, bool)
            or not isinstance(self.credit_spread_max_leg_spread_dollars, (int, float))
            or not math.isfinite(self.credit_spread_max_leg_spread_dollars)
            or self.credit_spread_max_leg_spread_dollars <= 0.0
        ):
            raise ValueError(
                "credit_spread_max_leg_spread_dollars must be finite and > 0, "
                f"got {self.credit_spread_max_leg_spread_dollars!r}"
            )
        if (
            isinstance(self.credit_spread_max_leg_spread_pct_of_mid, bool)
            or not isinstance(self.credit_spread_max_leg_spread_pct_of_mid, (int, float))
            or not math.isfinite(self.credit_spread_max_leg_spread_pct_of_mid)
            or self.credit_spread_max_leg_spread_pct_of_mid <= 0.0
        ):
            raise ValueError(
                "credit_spread_max_leg_spread_pct_of_mid must be finite and > 0, "
                f"got {self.credit_spread_max_leg_spread_pct_of_mid!r}"
            )
        if (
            isinstance(self.min_credit_dollars, bool)
            or not isinstance(self.min_credit_dollars, (int, float))
            or not math.isfinite(self.min_credit_dollars)
            or self.min_credit_dollars <= 0.0
        ):
            raise ValueError(
                f"min_credit_dollars must be finite and > 0, got {self.min_credit_dollars!r}"
            )
        if (
            isinstance(self.min_credit_to_width_ratio, bool)
            or not isinstance(self.min_credit_to_width_ratio, (int, float))
            or not math.isfinite(self.min_credit_to_width_ratio)
            or not (0.0 < self.min_credit_to_width_ratio < 1.0)
        ):
            raise ValueError(
                "min_credit_to_width_ratio must be finite and in (0, 1), "
                f"got {self.min_credit_to_width_ratio!r}"
            )
        if (
            isinstance(self.bull_credit_min_vix, bool)
            or not isinstance(self.bull_credit_min_vix, (int, float))
            or not math.isfinite(self.bull_credit_min_vix)
            or self.bull_credit_min_vix < 0.0
        ):
            raise ValueError(
                f"bull_credit_min_vix must be finite and >= 0, got {self.bull_credit_min_vix!r}"
            )
        if self.bull_credit_min_iv_rank is not None and (
            isinstance(self.bull_credit_min_iv_rank, bool)
            or not isinstance(self.bull_credit_min_iv_rank, (int, float))
            or not math.isfinite(self.bull_credit_min_iv_rank)
            or not (0.0 <= self.bull_credit_min_iv_rank <= 100.0)
        ):
            raise ValueError(
                "bull_credit_min_iv_rank must be finite and in [0, 100] when set, "
                f"got {self.bull_credit_min_iv_rank!r}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Layer3Config:
        """Build ``Layer3Config`` from a partial mapping."""
        base = cls()
        raw_high_atm_iv = data.get(
            "high_atm_iv_spread_threshold", base.high_atm_iv_spread_threshold
        )
        raw_max_chart_stop = data.get(
            "max_implied_chart_stop_pct", base.max_implied_chart_stop_pct
        )
        raw_vp_comp_lb = data.get(
            "vp_composite_lookback_sessions", base.vp_composite_lookback_sessions
        )
        if isinstance(raw_vp_comp_lb, bool):
            raise ValueError(
                f"vp_composite_lookback_sessions must be an int or None, got bool {raw_vp_comp_lb}"
            )
        raw_ds_max_spread = data.get(
            "debit_spread_max_leg_spread_dollars",
            base.debit_spread_max_leg_spread_dollars,
        )
        if isinstance(raw_ds_max_spread, bool):
            raise ValueError(
                "debit_spread_max_leg_spread_dollars must be a float or None, "
                f"got bool {raw_ds_max_spread}"
            )
        raw_min_contract_iv_put = data.get("min_contract_iv_put", base.min_contract_iv_put)
        if isinstance(raw_min_contract_iv_put, bool):
            raise ValueError(
                f"min_contract_iv_put must be a float or None, got bool {raw_min_contract_iv_put}"
            )
        raw_min_oi = data.get("min_option_open_interest", base.min_option_open_interest)
        if isinstance(raw_min_oi, bool):
            raise ValueError(f"min_option_open_interest must be an int, got bool {raw_min_oi}")
        raw_iv_lb = data.get("iv_rank_lookback_sessions", base.iv_rank_lookback_sessions)
        if isinstance(raw_iv_lb, bool):
            raise ValueError(f"iv_rank_lookback_sessions must be an int, got bool {raw_iv_lb}")
        raw_iv_min_p = data.get("iv_rank_min_periods", base.iv_rank_min_periods)
        if isinstance(raw_iv_min_p, bool):
            raise ValueError(f"iv_rank_min_periods must be an int, got bool {raw_iv_min_p}")
        raw_allow_call_ds = data.get(
            "allow_high_iv_call_debit_spread",
            base.allow_high_iv_call_debit_spread,
        )
        if not isinstance(raw_allow_call_ds, bool):
            raise ValueError(
                "allow_high_iv_call_debit_spread must be a bool, "
                f"got {raw_allow_call_ds!r}"
            )
        raw_call_wall_pos = data.get(
            "call_wall_front_run_positive_gex_only",
            base.call_wall_front_run_positive_gex_only,
        )
        if not isinstance(raw_call_wall_pos, bool):
            raise ValueError(
                "call_wall_front_run_positive_gex_only must be a bool, "
                f"got {raw_call_wall_pos!r}"
            )
        raw_enforce_prof_t1_room = data.get(
            "enforce_min_t1_room_on_profile_nodes",
            base.enforce_min_t1_room_on_profile_nodes,
        )
        if not isinstance(raw_enforce_prof_t1_room, bool):
            raise ValueError(
                "enforce_min_t1_room_on_profile_nodes must be a bool, "
                f"got {raw_enforce_prof_t1_room!r}"
            )
        raw_tiers = data.get("contract_tiers")
        provided_tiers = (
            {
                str(k): DeltaTierConfig.from_dict(cast(Mapping[str, Any], v))
                for k, v in raw_tiers.items()
            }
            if isinstance(raw_tiers, Mapping)
            else {}
        )
        tiers = {**default_contract_tiers(), **provided_tiers}
        raw_call_struct_mode = data.get("call_structure_mode", base.call_structure_mode)
        if not isinstance(raw_call_struct_mode, str):
            raise ValueError(
                f"call_structure_mode must be a string, got {raw_call_struct_mode!r}"
            )
        raw_call_dte_ov = data.get("call_dte_tier_override", base.call_dte_tier_override)
        if raw_call_dte_ov is not None and not isinstance(raw_call_dte_ov, str):
            raise ValueError(
                f"call_dte_tier_override must be a string or None, got {raw_call_dte_ov!r}"
            )
        raw_credit_dte_ov = data.get("credit_dte_tier_override", base.credit_dte_tier_override)
        if raw_credit_dte_ov is not None and not isinstance(raw_credit_dte_ov, str):
            raise ValueError(
                f"credit_dte_tier_override must be a string or None, got {raw_credit_dte_ov!r}"
            )
        raw_credit_sd = data.get(
            "credit_spread_put_short_delta", base.credit_spread_put_short_delta
        )
        if (
            isinstance(raw_credit_sd, (str, bytes))
            or not isinstance(raw_credit_sd, (list, tuple))
            or len(raw_credit_sd) != 2
        ):
            raise ValueError(
                "credit_spread_put_short_delta must be a 2-element list/tuple, "
                f"got {raw_credit_sd!r}"
            )
        for sd_el in raw_credit_sd:
            if isinstance(sd_el, bool) or not isinstance(sd_el, (int, float)):
                raise ValueError(
                    "credit_spread_put_short_delta elements must be numeric, "
                    f"got {raw_credit_sd!r}"
                )
        raw_cs_max_leg_d = data.get(
            "credit_spread_max_leg_spread_dollars",
            base.credit_spread_max_leg_spread_dollars,
        )
        if isinstance(raw_cs_max_leg_d, bool) or not isinstance(
            raw_cs_max_leg_d, (int, float)
        ):
            raise ValueError(
                "credit_spread_max_leg_spread_dollars must be a float, "
                f"got {raw_cs_max_leg_d!r}"
            )
        raw_cs_max_leg_p = data.get(
            "credit_spread_max_leg_spread_pct_of_mid",
            base.credit_spread_max_leg_spread_pct_of_mid,
        )
        if isinstance(raw_cs_max_leg_p, bool) or not isinstance(
            raw_cs_max_leg_p, (int, float)
        ):
            raise ValueError(
                "credit_spread_max_leg_spread_pct_of_mid must be a float, "
                f"got {raw_cs_max_leg_p!r}"
            )
        raw_min_credit_d = data.get("min_credit_dollars", base.min_credit_dollars)
        if isinstance(raw_min_credit_d, bool) or not isinstance(
            raw_min_credit_d, (int, float)
        ):
            raise ValueError(
                f"min_credit_dollars must be a float, got {raw_min_credit_d!r}"
            )
        raw_min_ctw = data.get("min_credit_to_width_ratio", base.min_credit_to_width_ratio)
        if isinstance(raw_min_ctw, bool) or not isinstance(raw_min_ctw, (int, float)):
            raise ValueError(
                f"min_credit_to_width_ratio must be a float, got {raw_min_ctw!r}"
            )
        raw_bull_c_vix = data.get("bull_credit_min_vix", base.bull_credit_min_vix)
        if isinstance(raw_bull_c_vix, bool) or not isinstance(raw_bull_c_vix, (int, float)):
            raise ValueError(
                f"bull_credit_min_vix must be a float, got {raw_bull_c_vix!r}"
            )
        raw_bull_c_ivr = data.get("bull_credit_min_iv_rank", base.bull_credit_min_iv_rank)
        if raw_bull_c_ivr is not None and (
            isinstance(raw_bull_c_ivr, bool) or not isinstance(raw_bull_c_ivr, (int, float))
        ):
            raise ValueError(
                f"bull_credit_min_iv_rank must be a float or None, got {raw_bull_c_ivr!r}"
            )
        return cls(
            vp_bucket_size=float(data.get("vp_bucket_size", base.vp_bucket_size)),
            vp_value_area_pct=float(data.get("vp_value_area_pct", base.vp_value_area_pct)),
            vp_hvn_std_mult=float(data.get("vp_hvn_std_mult", base.vp_hvn_std_mult)),
            vp_lvn_std_mult=float(data.get("vp_lvn_std_mult", base.vp_lvn_std_mult)),
            vp_lvn_percentile=float(data.get("vp_lvn_percentile", base.vp_lvn_percentile)),
            vp_inside_hvn_tolerance_pct=float(
                data.get("vp_inside_hvn_tolerance_pct", base.vp_inside_hvn_tolerance_pct)
            ),
            vp_front_run_dollars=float(data.get("vp_front_run_dollars", base.vp_front_run_dollars)),
            vp_use_proportional_distribution=bool(
                data.get("vp_use_proportional_distribution", base.vp_use_proportional_distribution)
            ),
            fib_ratios=tuple(float(x) for x in data.get("fib_ratios", base.fib_ratios)),
            fib_confluence_tolerance_pct=float(
                data.get("fib_confluence_tolerance_pct", base.fib_confluence_tolerance_pct)
            ),
            max_option_spread_dollars=float(
                data.get("max_option_spread_dollars", base.max_option_spread_dollars)
            ),
            max_option_spread_pct_of_mid=float(
                data.get("max_option_spread_pct_of_mid", base.max_option_spread_pct_of_mid)
            ),
            min_option_open_interest=int(raw_min_oi),
            high_iv_rank_threshold=float(
                data.get("high_iv_rank_threshold", base.high_iv_rank_threshold)
            ),
            high_vix_spread_threshold=float(
                data.get("high_vix_spread_threshold", base.high_vix_spread_threshold)
            ),
            spread_width_min_dollars=float(
                data.get("spread_width_min_dollars", base.spread_width_min_dollars)
            ),
            spread_width_max_dollars=float(
                data.get("spread_width_max_dollars", base.spread_width_max_dollars)
            ),
            debit_spread_call_long_delta=cast(
                tuple[float, float],
                tuple(
                    float(x)
                    for x in data.get(
                        "debit_spread_call_long_delta",
                        base.debit_spread_call_long_delta,
                    )
                ),
            ),
            debit_spread_call_short_delta=cast(
                tuple[float, float],
                tuple(
                    float(x)
                    for x in data.get(
                        "debit_spread_call_short_delta",
                        base.debit_spread_call_short_delta,
                    )
                ),
            ),
            debit_spread_put_long_delta=cast(
                tuple[float, float],
                tuple(
                    float(x)
                    for x in data.get(
                        "debit_spread_put_long_delta",
                        base.debit_spread_put_long_delta,
                    )
                ),
            ),
            debit_spread_put_short_delta=cast(
                tuple[float, float],
                tuple(
                    float(x)
                    for x in data.get(
                        "debit_spread_put_short_delta",
                        base.debit_spread_put_short_delta,
                    )
                ),
            ),
            allow_high_iv_put_debit_spread=bool(
                data.get("allow_high_iv_put_debit_spread", base.allow_high_iv_put_debit_spread)
            ),
            large_account_spx_threshold=float(
                data.get("large_account_spx_threshold", base.large_account_spx_threshold)
            ),
            contract_tiers=tiers,
            default_dte_tier=cast(
                DteTierName, str(data.get("default_dte_tier", base.default_dte_tier))
            ),
            front_run_intraday_walls_t1=bool(
                data.get("front_run_intraday_walls_t1", base.front_run_intraday_walls_t1)
            ),
            min_wall_t1_room_em_mult=float(
                data.get("min_wall_t1_room_em_mult", base.min_wall_t1_room_em_mult)
            ),
            wall_break_proximity_dollars=float(
                data.get("wall_break_proximity_dollars", base.wall_break_proximity_dollars)
            ),
            tag_wall_magnet_driver=bool(
                data.get("tag_wall_magnet_driver", base.tag_wall_magnet_driver)
            ),
            require_put_gex_wall_magnet=bool(
                data.get("require_put_gex_wall_magnet", base.require_put_gex_wall_magnet)
            ),
            high_atm_iv_spread_threshold=(
                float(raw_high_atm_iv) if raw_high_atm_iv is not None else None
            ),
            iv_rank_lookback_sessions=int(raw_iv_lb),
            iv_rank_min_periods=int(raw_iv_min_p),
            max_implied_chart_stop_pct=(
                float(raw_max_chart_stop) if raw_max_chart_stop is not None else None
            ),
            vp_composite_lookback_sessions=(
                int(raw_vp_comp_lb) if raw_vp_comp_lb is not None else None
            ),
            enforce_debit_spread_delta_band=bool(
                data.get(
                    "enforce_debit_spread_delta_band",
                    base.enforce_debit_spread_delta_band,
                )
            ),
            debit_spread_max_leg_spread_dollars=(
                float(raw_ds_max_spread) if raw_ds_max_spread is not None else None
            ),
            debit_spread_fallback_to_long_option=bool(
                data.get(
                    "debit_spread_fallback_to_long_option",
                    base.debit_spread_fallback_to_long_option,
                )
            ),
            min_contract_iv_put=(
                float(raw_min_contract_iv_put)
                if raw_min_contract_iv_put is not None
                else None
            ),
            apply_chart_stop_geometry_to_spreads=bool(
                data.get(
                    "apply_chart_stop_geometry_to_spreads",
                    base.apply_chart_stop_geometry_to_spreads,
                )
            ),
            allow_high_iv_call_debit_spread=raw_allow_call_ds,
            call_wall_front_run_positive_gex_only=raw_call_wall_pos,
            call_structure_mode=cast(CallStructureMode, raw_call_struct_mode),
            call_dte_tier_override=(
                cast(DteTierName, raw_call_dte_ov) if raw_call_dte_ov is not None else None
            ),
            credit_dte_tier_override=(
                cast(DteTierName, raw_credit_dte_ov) if raw_credit_dte_ov is not None else None
            ),
            credit_spread_put_short_delta=(float(raw_credit_sd[0]), float(raw_credit_sd[1])),
            credit_spread_max_leg_spread_dollars=float(raw_cs_max_leg_d),
            credit_spread_max_leg_spread_pct_of_mid=float(raw_cs_max_leg_p),
            min_credit_dollars=float(raw_min_credit_d),
            min_credit_to_width_ratio=float(raw_min_ctw),
            bull_credit_min_vix=float(raw_bull_c_vix),
            bull_credit_min_iv_rank=(
                float(raw_bull_c_ivr) if raw_bull_c_ivr is not None else None
            ),
            enforce_min_t1_room_on_profile_nodes=raw_enforce_prof_t1_room,
        )


@dataclass(frozen=True)
class RiskLimitsConfig:
    """Section 6 parameters: Time Gates, Order Entry, Sizing, Circuit Breakers, Stops, Scaling."""

    put_alloc_pct: float = 0.015
    put_alloc_min_pct: float = 0.010
    put_alloc_max_pct: float = 0.020
    call_alloc_pct: float = 0.0075
    call_alloc_min_pct: float = 0.005
    call_alloc_max_pct: float = 0.0125
    entry_limit_mid_offset: float = 0.01
    entry_limit_max_inside_ask: float = 0.02
    option_tick_size: float = 0.01
    anti_chase_max_1m_move_pct: float = 0.0015
    anti_chase_timeout_seconds: int = 90
    global_max_consecutive_stops: int = 2
    global_daily_drawdown_pct: float = 0.015
    call_max_stops_per_day: int = 2
    put_hard_premium_stop_pct: float = -0.25
    put_hard_premium_ceiling_pct: float = -0.30
    call_hard_premium_stop_pct: float = -0.20
    call_hard_premium_ceiling_pct: float = -0.25
    put_time_stop_minutes: float = 35.0
    put_time_stop_mfe_min_pct: float = 0.12
    call_time_stop_minutes: float = 25.0
    call_time_stop_mfe_min_pct: float = 0.10
    time_stop_max_dte: int = 1
    pre_catalyst_max_dte: int = 2
    stop_marketable_limit_offset: float = 0.02
    t1_scale_pct: float = 0.50
    t2_scale_pct: float = 0.35
    put_t1_gain_pct: float = 0.25
    put_t2_gain_pct: float = 0.60
    call_t1_gain_pct: float = 0.20
    call_t2_gain_pct: float = 0.45
    runner_lock_put_gain_pct: float = 0.60
    runner_lock_call_gain_pct: float = 0.45
    runner_lock_min_width: float = 3.0
    runner_lock_max_width: float = 5.0
    commission_per_contract: float = 0.65
    contract_multiplier: int = 100
    observe_only_start_et: str = "09:30:00"
    prime_window_1_start_et: str = "09:45:00"
    selective_trend_start_et: str = "10:45:00"
    midday_chop_start_et: str = "11:30:00"
    pre_afternoon_wait_start_et: str = "13:30:00"
    prime_window_2_start_et: str = "14:00:00"
    exits_only_start_et: str = "15:15:00"
    hard_0dte_flatten_et: str = "15:30:00"
    allow_selective_trend_window: bool = True
    single_contract_t1_trail_be: bool = False
    historical_intrabar_bs_reprice: bool = True
    runner_lock_min_open_interest: int = 500
    runner_lock_max_spread_dollars: float = 0.15
    runner_lock_max_spread_pct_of_mid: float = 0.02
    dead_zone_put_sizing_mult: float = 1.0
    debit_spread_hard_stop_pct: float | None = None
    intrabar_breakeven_stop: bool = False
    breakeven_buffer_dollars: float = 0.0
    single_contract_ratchet_arm_pct: float | None = None
    single_contract_ratchet_floor_pct: float = 0.20
    eod_unlocked_flatten_mode: EodUnlockedFlattenMode = "OFF"
    eod_unlocked_flatten_et: str = "15:45:00"
    eod_unlocked_flatten_max_dte: int = 2
    eod_unlocked_morning_hold_min: float = 180.0
    selective_trend_require_wall_magnet: bool = False
    max_concurrent_same_direction: int | None = None
    same_bar_symbol_priority: SameBarSymbolPriority = "ALPHABETICAL"
    call_single_contract_ratchet_arm_pct: float | None = None
    call_single_contract_ratchet_floor_pct: float | None = None
    credit_spread_profit_target_pct: float = 0.50
    credit_spread_stop_loss_mult: float = 1.25
    credit_spread_chart_stop_mode: CreditChartStopMode = "INTRADAY_5M"
    credit_short_strike_stop_buffer_pct: float = 0.0
    disable_max_hold_on_credit_spreads: bool = False
    multiday_spread_min_trading_dte: int = 3
    disable_spot_t1_on_multiday_spreads: bool = False
    disable_5m_chart_stop_on_multiday_debit_spreads: bool = False
    disable_ratchet_on_multiday_spreads: bool = False
    exit_spreads_on_bull_trend_loss: bool = False
    sizing_mode: SizingMode = "NOTIONAL_ALLOC"
    put_stop_risk_pct: float | None = None
    call_stop_risk_pct: float | None = None
    max_position_notional_pct: float | None = None
    enable_vpa_climax_profit_lock: bool = False
    vpa_climax_min_gain_pct: float = 0.28
    vpa_climax_min_rvol: float = 1.60
    vpa_climax_reversal_wick_min: float = 0.50
    vpa_climax_stall_max_spread_ratio: float = 0.65
    enable_vpa_anomaly_scratch: bool = False
    vpa_scratch_max_elapsed_minutes: float = 20.0
    vpa_scratch_min_loss_pct: float = -0.06
    vpa_scratch_min_rvol: float = 1.50

    def __post_init__(self) -> None:
        if not (self.put_alloc_min_pct <= self.put_alloc_pct <= self.put_alloc_max_pct):
            raise ValueError(
                f"put_alloc_pct={self.put_alloc_pct} outside "
                f"[{self.put_alloc_min_pct}, {self.put_alloc_max_pct}]"
            )
        if not (self.call_alloc_min_pct <= self.call_alloc_pct <= self.call_alloc_max_pct):
            raise ValueError(
                f"call_alloc_pct={self.call_alloc_pct} outside "
                f"[{self.call_alloc_min_pct}, {self.call_alloc_max_pct}]"
            )
        if self.contract_multiplier <= 0:
            raise ValueError("contract_multiplier must be positive")
        if self.commission_per_contract < 0.0:
            raise ValueError("commission_per_contract must be non-negative")
        if self.runner_lock_min_open_interest < 0:
            raise ValueError("runner_lock_min_open_interest must be non-negative")
        if (
            not math.isfinite(self.runner_lock_max_spread_dollars)
            or self.runner_lock_max_spread_dollars < 0.0
        ):
            raise ValueError("runner_lock_max_spread_dollars must be non-negative")
        if (
            not math.isfinite(self.runner_lock_max_spread_pct_of_mid)
            or self.runner_lock_max_spread_pct_of_mid < 0.0
        ):
            raise ValueError("runner_lock_max_spread_pct_of_mid must be non-negative")
        if (
            not math.isfinite(self.dead_zone_put_sizing_mult)
            or self.dead_zone_put_sizing_mult <= 0.0
        ):
            raise ValueError(
                "dead_zone_put_sizing_mult must be finite and > 0, "
                f"got {self.dead_zone_put_sizing_mult}"
            )
        if self.debit_spread_hard_stop_pct is not None and (
            not math.isfinite(self.debit_spread_hard_stop_pct)
            or self.debit_spread_hard_stop_pct >= 0.0
        ):
            raise ValueError(
                "debit_spread_hard_stop_pct must be finite and < 0, "
                f"got {self.debit_spread_hard_stop_pct}"
            )
        if (
            not math.isfinite(self.breakeven_buffer_dollars)
            or self.breakeven_buffer_dollars < 0.0
        ):
            raise ValueError(
                "breakeven_buffer_dollars must be finite and >= 0, "
                f"got {self.breakeven_buffer_dollars}"
            )
        if self.single_contract_ratchet_arm_pct is not None and (
            not math.isfinite(self.single_contract_ratchet_arm_pct)
            or self.single_contract_ratchet_arm_pct <= 0.0
        ):
            raise ValueError(
                "single_contract_ratchet_arm_pct must be finite and > 0, "
                f"got {self.single_contract_ratchet_arm_pct}"
            )
        if (
            not math.isfinite(self.single_contract_ratchet_floor_pct)
            or self.single_contract_ratchet_floor_pct < 0.0
        ):
            raise ValueError(
                "single_contract_ratchet_floor_pct must be finite and >= 0, "
                f"got {self.single_contract_ratchet_floor_pct}"
            )
        if (
            self.single_contract_ratchet_arm_pct is not None
            and self.single_contract_ratchet_floor_pct >= self.single_contract_ratchet_arm_pct
        ):
            raise ValueError(
                f"single_contract_ratchet_floor_pct ({self.single_contract_ratchet_floor_pct}) "
                f"must be < single_contract_ratchet_arm_pct "
                f"({self.single_contract_ratchet_arm_pct})"
            )
        if self.eod_unlocked_flatten_mode not in ("OFF", "SELECTIVE", "ALL"):
            raise ValueError(
                f"Invalid eod_unlocked_flatten_mode: {self.eod_unlocked_flatten_mode}"
            )
        if (
            isinstance(self.eod_unlocked_flatten_max_dte, bool)
            or self.eod_unlocked_flatten_max_dte < 0
        ):
            raise ValueError(
                "eod_unlocked_flatten_max_dte must be >= 0, "
                f"got {self.eod_unlocked_flatten_max_dte}"
            )
        if (
            not math.isfinite(self.eod_unlocked_morning_hold_min)
            or self.eod_unlocked_morning_hold_min < 0.0
        ):
            raise ValueError(
                "eod_unlocked_morning_hold_min must be finite and >= 0, "
                f"got {self.eod_unlocked_morning_hold_min}"
            )
        if self.max_concurrent_same_direction is not None and (
            isinstance(self.max_concurrent_same_direction, bool)
            or self.max_concurrent_same_direction < 1
        ):
            raise ValueError(
                "max_concurrent_same_direction must be int >= 1 when set, "
                f"got {self.max_concurrent_same_direction}"
            )
        if self.same_bar_symbol_priority not in ("ALPHABETICAL", "PRIMARY_ORDER"):
            raise ValueError(
                f"Invalid same_bar_symbol_priority: {self.same_bar_symbol_priority}"
            )
        if self.call_single_contract_ratchet_arm_pct is not None and (
            isinstance(self.call_single_contract_ratchet_arm_pct, bool)
            or not math.isfinite(self.call_single_contract_ratchet_arm_pct)
            or self.call_single_contract_ratchet_arm_pct <= 0.0
        ):
            raise ValueError(
                "call_single_contract_ratchet_arm_pct must be finite and > 0, "
                f"got {self.call_single_contract_ratchet_arm_pct}"
            )
        if self.call_single_contract_ratchet_floor_pct is not None and (
            isinstance(self.call_single_contract_ratchet_floor_pct, bool)
            or not math.isfinite(self.call_single_contract_ratchet_floor_pct)
            or self.call_single_contract_ratchet_floor_pct < 0.0
        ):
            raise ValueError(
                "call_single_contract_ratchet_floor_pct must be finite and >= 0, "
                f"got {self.call_single_contract_ratchet_floor_pct}"
            )
        eff_call_arm = (
            self.call_single_contract_ratchet_arm_pct
            if self.call_single_contract_ratchet_arm_pct is not None
            else self.single_contract_ratchet_arm_pct
        )
        eff_call_floor = (
            self.call_single_contract_ratchet_floor_pct
            if self.call_single_contract_ratchet_floor_pct is not None
            else self.single_contract_ratchet_floor_pct
        )
        if eff_call_arm is not None and eff_call_floor >= eff_call_arm:
            raise ValueError(
                f"effective call ratchet floor ({eff_call_floor}) must be < "
                f"effective call ratchet arm ({eff_call_arm})"
            )
        if (
            isinstance(self.credit_spread_profit_target_pct, bool)
            or not isinstance(self.credit_spread_profit_target_pct, (int, float))
            or not math.isfinite(self.credit_spread_profit_target_pct)
            or not (0.0 < self.credit_spread_profit_target_pct < 1.0)
        ):
            raise ValueError(
                "credit_spread_profit_target_pct must be finite and in (0, 1), "
                f"got {self.credit_spread_profit_target_pct!r}"
            )
        if (
            isinstance(self.credit_spread_stop_loss_mult, bool)
            or not isinstance(self.credit_spread_stop_loss_mult, (int, float))
            or not math.isfinite(self.credit_spread_stop_loss_mult)
            or self.credit_spread_stop_loss_mult <= 0.0
        ):
            raise ValueError(
                "credit_spread_stop_loss_mult must be finite and > 0, "
                f"got {self.credit_spread_stop_loss_mult!r}"
            )
        if not isinstance(self.credit_spread_chart_stop_mode, str) or (
            self.credit_spread_chart_stop_mode not in ("INTRADAY_5M", "SHORT_STRIKE_TOUCH", "NONE")
        ):
            raise ValueError(
                "Invalid credit_spread_chart_stop_mode: "
                f"{self.credit_spread_chart_stop_mode!r}"
            )
        if (
            isinstance(self.credit_short_strike_stop_buffer_pct, bool)
            or not isinstance(self.credit_short_strike_stop_buffer_pct, (int, float))
            or not math.isfinite(self.credit_short_strike_stop_buffer_pct)
            or not (0.0 <= self.credit_short_strike_stop_buffer_pct <= 0.10)
        ):
            raise ValueError(
                "credit_short_strike_stop_buffer_pct must be finite and in [0.0, 0.10], "
                f"got {self.credit_short_strike_stop_buffer_pct!r}"
            )
        object.__setattr__(
            self,
            "credit_short_strike_stop_buffer_pct",
            float(self.credit_short_strike_stop_buffer_pct),
        )
        if (
            isinstance(self.multiday_spread_min_trading_dte, bool)
            or not isinstance(self.multiday_spread_min_trading_dte, int)
            or self.multiday_spread_min_trading_dte < 1
        ):
            raise ValueError(
                "multiday_spread_min_trading_dte must be int >= 1, "
                f"got {self.multiday_spread_min_trading_dte!r}"
            )
        for bool_field in (
            "disable_max_hold_on_credit_spreads",
            "disable_spot_t1_on_multiday_spreads",
            "disable_5m_chart_stop_on_multiday_debit_spreads",
            "disable_ratchet_on_multiday_spreads",
            "exit_spreads_on_bull_trend_loss",
        ):
            val = getattr(self, bool_field)
            if not isinstance(val, bool):
                raise ValueError(f"{bool_field} must be a bool, got {val!r}")
        if not isinstance(self.sizing_mode, str) or self.sizing_mode not in (
            "NOTIONAL_ALLOC",
            "STOP_RISK_PCT",
        ):
            raise ValueError(f"Invalid sizing_mode: {self.sizing_mode!r}")
        for field_name in (
            "put_stop_risk_pct",
            "call_stop_risk_pct",
            "max_position_notional_pct",
        ):
            val = getattr(self, field_name)
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(
                        f"{field_name} must be a finite float in (0, 1) or None, got {val!r}"
                    )
                fval = float(val)
                if not math.isfinite(fval) or not (0.0 < fval < 1.0):
                    raise ValueError(
                        f"{field_name} must be finite and in (0, 1), got {val!r}"
                    )
                object.__setattr__(self, field_name, fval)
        if self.sizing_mode == "STOP_RISK_PCT":
            if (
                isinstance(self.put_hard_premium_stop_pct, bool)
                or not isinstance(self.put_hard_premium_stop_pct, (int, float))
                or not math.isfinite(self.put_hard_premium_stop_pct)
                or self.put_hard_premium_stop_pct >= 0.0
            ):
                raise ValueError(
                    "put_hard_premium_stop_pct must be finite and < 0 in STOP_RISK_PCT mode, "
                    f"got {self.put_hard_premium_stop_pct!r}"
                )
            if (
                isinstance(self.call_hard_premium_stop_pct, bool)
                or not isinstance(self.call_hard_premium_stop_pct, (int, float))
                or not math.isfinite(self.call_hard_premium_stop_pct)
                or self.call_hard_premium_stop_pct >= 0.0
            ):
                raise ValueError(
                    "call_hard_premium_stop_pct must be finite and < 0 in STOP_RISK_PCT mode, "
                    f"got {self.call_hard_premium_stop_pct!r}"
                )
            if self.max_position_notional_pct is not None:
                if (
                    self.put_stop_risk_pct is not None
                    and self.put_stop_risk_pct > self.max_position_notional_pct
                ):
                    raise ValueError(
                        f"put_stop_risk_pct ({self.put_stop_risk_pct}) must be <= "
                        f"max_position_notional_pct ({self.max_position_notional_pct})"
                    )
                if (
                    self.call_stop_risk_pct is not None
                    and self.call_stop_risk_pct > self.max_position_notional_pct
                ):
                    raise ValueError(
                        f"call_stop_risk_pct ({self.call_stop_risk_pct}) must be <= "
                        f"max_position_notional_pct ({self.max_position_notional_pct})"
                    )
        for bool_field in (
            "enable_vpa_climax_profit_lock",
            "enable_vpa_anomaly_scratch",
        ):
            val = getattr(self, bool_field)
            if not isinstance(val, bool):
                raise ValueError(f"{bool_field} must be a bool, got {val!r}")
        for field_name, lo, hi, lo_inc, hi_inc in (
            ("vpa_climax_min_gain_pct", 0.0, 5.0, False, False),
            ("vpa_climax_min_rvol", 0.0, None, False, False),
            ("vpa_climax_reversal_wick_min", 0.0, 1.0, False, True),
            ("vpa_climax_stall_max_spread_ratio", 0.0, None, False, False),
            ("vpa_scratch_max_elapsed_minutes", 0.0, None, False, False),
            ("vpa_scratch_min_loss_pct", -1.0, 0.0, False, True),
            ("vpa_scratch_min_rvol", 0.0, None, False, False),
        ):
            raw_v = getattr(self, field_name)
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
                raise ValueError(f"{field_name} must be a finite float, got {raw_v!r}")
            fv = float(raw_v)
            if not math.isfinite(fv):
                raise ValueError(f"{field_name} must be finite, got {raw_v!r}")
            if (fv < lo) if lo_inc else (fv <= lo):
                op = ">=" if lo_inc else ">"
                raise ValueError(f"{field_name} must be {op} {lo}, got {raw_v!r}")
            if hi is not None and ((fv > hi) if hi_inc else (fv >= hi)):
                op = "<=" if hi_inc else "<"
                raise ValueError(f"{field_name} must be {op} {hi}, got {raw_v!r}")
            object.__setattr__(self, field_name, fv)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RiskLimitsConfig:
        """Build ``RiskLimitsConfig`` from a partial mapping."""
        base = cls()
        optional_float_fields = frozenset(
            {
                "debit_spread_hard_stop_pct",
                "single_contract_ratchet_arm_pct",
                "call_single_contract_ratchet_arm_pct",
                "call_single_contract_ratchet_floor_pct",
                "put_stop_risk_pct",
                "call_stop_risk_pct",
                "max_position_notional_pct",
            }
        )
        optional_int_fields = frozenset({"max_concurrent_same_direction"})
        strict_bool_fields = frozenset(
            {
                "disable_max_hold_on_credit_spreads",
                "disable_spot_t1_on_multiday_spreads",
                "disable_5m_chart_stop_on_multiday_debit_spreads",
                "disable_ratchet_on_multiday_spreads",
                "exit_spreads_on_bull_trend_loss",
                "enable_vpa_climax_profit_lock",
                "enable_vpa_anomaly_scratch",
            }
        )
        strict_float_fields = frozenset(
            {
                "credit_short_strike_stop_buffer_pct",
                "vpa_climax_min_gain_pct",
                "vpa_climax_min_rvol",
                "vpa_climax_reversal_wick_min",
                "vpa_climax_stall_max_spread_ratio",
                "vpa_scratch_max_elapsed_minutes",
                "vpa_scratch_min_loss_pct",
                "vpa_scratch_min_rvol",
            }
        )
        kwargs: dict[str, Any] = {}
        for k, default_val in asdict(base).items():
            if k not in data:
                kwargs[k] = default_val
            elif k in optional_float_fields:
                val = data[k]
                if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
                    raise ValueError(f"{k} must be a float or None, got {val!r}")
                kwargs[k] = float(val) if val is not None else None
            elif k == "sizing_mode":
                val = data[k]
                if not isinstance(val, str):
                    raise ValueError(f"{k} must be a string, got {val!r}")
                kwargs[k] = cast(SizingMode, val)
            elif k in optional_int_fields:
                val = data[k]
                if val is not None and isinstance(val, bool):
                    raise ValueError(f"{k} must be an int or None, got bool {val}")
                kwargs[k] = int(val) if val is not None else None
            elif k in strict_bool_fields:
                val = data[k]
                if not isinstance(val, bool):
                    raise ValueError(f"{k} must be a bool, got {val!r}")
                kwargs[k] = val
            elif k == "credit_spread_chart_stop_mode":
                val = data[k]
                if not isinstance(val, str):
                    raise ValueError(f"{k} must be a string, got {val!r}")
                kwargs[k] = cast(CreditChartStopMode, val)
            elif k == "multiday_spread_min_trading_dte":
                val = data[k]
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ValueError(f"{k} must be an int, got {val!r}")
                kwargs[k] = val
            elif k in strict_float_fields:
                val = data[k]
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"{k} must be a float, got {val!r}")
                kwargs[k] = float(val)
            elif k == "eod_unlocked_flatten_mode":
                kwargs[k] = cast(EodUnlockedFlattenMode, str(data[k]))
            elif k == "same_bar_symbol_priority":
                kwargs[k] = cast(SameBarSymbolPriority, str(data[k]))
            elif isinstance(default_val, bool):
                kwargs[k] = bool(data[k])
            elif isinstance(default_val, int):
                if isinstance(data[k], bool):
                    raise ValueError(f"{k} must be an int, got bool {data[k]}")
                kwargs[k] = int(data[k])
            elif isinstance(default_val, float):
                if isinstance(data[k], bool):
                    raise ValueError(f"{k} must be a float, got bool {data[k]}")
                kwargs[k] = float(data[k])
            else:
                kwargs[k] = str(data[k])
        return cls(**kwargs)


@dataclass(frozen=True)
class TelemetryConfig:
    """Section 7 A/B telemetry & Vega/Theta audit thresholds."""

    vega_theta_efficiency_alert_threshold: float = 0.80
    vega_theta_rolling_window: int = 10
    min_ab_sample_trades: int = 25

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TelemetryConfig:
        """Build ``TelemetryConfig`` from a partial mapping."""
        base = cls()
        return cls(
            vega_theta_efficiency_alert_threshold=float(
                data.get(
                    "vega_theta_efficiency_alert_threshold",
                    base.vega_theta_efficiency_alert_threshold,
                )
            ),
            vega_theta_rolling_window=int(
                data.get("vega_theta_rolling_window", base.vega_theta_rolling_window)
            ),
            min_ab_sample_trades=int(data.get("min_ab_sample_trades", base.min_ab_sample_trades)),
        )


@dataclass(frozen=True)
class InstitutionalOptionsConfig:
    """Root JSON-serializable configuration for the 3-Layer Institutional Short-DTE Engine."""

    account_equity: float = 50_000.0
    daily_trend_bias: DailyTrendBias = "BEARISH"
    execution_vehicle: ExecutionVehicle = "ETF"
    primary_symbols: tuple[str, ...] = ("SPY", "QQQ")
    anchor_pivots: dict[str, SymbolAnchors] = field(default_factory=default_anchor_pivots)
    macro_catalysts_et: tuple[MacroCatalyst, ...] = field(default_factory=default_macro_catalysts)
    opex_dates: tuple[str, ...] = ("2026-12-18",)
    optional_fib_tiebreaker_enabled: bool = False
    shadow_mode_log_inside_hvn: bool = False
    layer1: Layer1Config = field(default_factory=Layer1Config)
    layer2: Layer2Config = field(default_factory=Layer2Config)
    layer3: Layer3Config = field(default_factory=Layer3Config)
    risk: RiskLimitsConfig = field(default_factory=RiskLimitsConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)

    def __post_init__(self) -> None:
        if self.account_equity <= 0.0:
            raise ValueError(f"account_equity must be positive, got {self.account_equity}")
        if self.daily_trend_bias not in ("BEARISH", "BULLISH", "NEUTRAL"):
            raise ValueError(f"Invalid daily_trend_bias: {self.daily_trend_bias}")
        if self.execution_vehicle not in ("ETF", "INDEX_CASH_SETTLED"):
            raise ValueError(f"Invalid execution_vehicle: {self.execution_vehicle}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize full configuration to a plain JSON-safe dictionary."""
        return {
            "account_equity": self.account_equity,
            "daily_trend_bias": self.daily_trend_bias,
            "execution_vehicle": self.execution_vehicle,
            "primary_symbols": list(self.primary_symbols),
            "anchor_pivots": {sym: asdict(anc) for sym, anc in self.anchor_pivots.items()},
            "macro_catalysts_et": [asdict(cat) for cat in self.macro_catalysts_et],
            "opex_dates": list(self.opex_dates),
            "optional_fib_tiebreaker_enabled": self.optional_fib_tiebreaker_enabled,
            "shadow_mode_log_inside_hvn": self.shadow_mode_log_inside_hvn,
            "layer1": asdict(self.layer1),
            "layer2": {
                **asdict(self.layer2),
                "rvol_epoch_reset_dates": list(self.layer2.rvol_epoch_reset_dates),
            },
            "layer3": {
                **{k: v for k, v in asdict(self.layer3).items() if k != "contract_tiers"},
                "contract_tiers": {k: asdict(v) for k, v in self.layer3.contract_tiers.items()},
            },
            "risk": asdict(self.risk),
            "telemetry": asdict(self.telemetry),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InstitutionalOptionsConfig:
        """Construct ``InstitutionalOptionsConfig`` from a mapping with defaults."""
        base = cls()
        raw_anchors = data.get("anchor_pivots")
        anchors = (
            {
                str(sym).upper(): SymbolAnchors.from_dict(cast(Mapping[str, Any], val))
                for sym, val in raw_anchors.items()
            }
            if isinstance(raw_anchors, Mapping)
            else default_anchor_pivots()
        )
        raw_cats = data.get("macro_catalysts_et")
        catalysts = (
            tuple(MacroCatalyst.from_dict(cast(Mapping[str, Any], c)) for c in raw_cats)
            if isinstance(raw_cats, list)
            else default_macro_catalysts()
        )
        raw_opex = data.get("opex_dates")
        opex = (
            tuple(str(d) for d in raw_opex)
            if isinstance(raw_opex, list)
            else base.opex_dates
        )
        raw_syms = data.get("primary_symbols")
        symbols = (
            tuple(str(s).strip().upper() for s in raw_syms if str(s).strip())
            if isinstance(raw_syms, list)
            else base.primary_symbols
        )
        return cls(
            account_equity=float(data.get("account_equity", base.account_equity)),
            daily_trend_bias=cast(
                DailyTrendBias, str(data.get("daily_trend_bias", base.daily_trend_bias))
            ),
            execution_vehicle=cast(
                ExecutionVehicle,
                str(data.get("execution_vehicle", base.execution_vehicle)),
            ),
            primary_symbols=symbols,
            anchor_pivots=anchors,
            macro_catalysts_et=catalysts,
            opex_dates=opex,
            optional_fib_tiebreaker_enabled=bool(
                data.get("optional_fib_tiebreaker_enabled", base.optional_fib_tiebreaker_enabled)
            ),
            shadow_mode_log_inside_hvn=bool(
                data.get("shadow_mode_log_inside_hvn", base.shadow_mode_log_inside_hvn)
            ),
            layer1=(
                Layer1Config.from_dict(cast(Mapping[str, Any], data["layer1"]))
                if isinstance(data.get("layer1"), Mapping)
                else base.layer1
            ),
            layer2=(
                Layer2Config.from_dict(cast(Mapping[str, Any], data["layer2"]))
                if isinstance(data.get("layer2"), Mapping)
                else base.layer2
            ),
            layer3=(
                Layer3Config.from_dict(cast(Mapping[str, Any], data["layer3"]))
                if isinstance(data.get("layer3"), Mapping)
                else base.layer3
            ),
            risk=(
                RiskLimitsConfig.from_dict(cast(Mapping[str, Any], data["risk"]))
                if isinstance(data.get("risk"), Mapping)
                else base.risk
            ),
            telemetry=(
                TelemetryConfig.from_dict(cast(Mapping[str, Any], data["telemetry"]))
                if isinstance(data.get("telemetry"), Mapping)
                else base.telemetry
            ),
        )

    def to_json(self) -> str:
        """Serialize configuration to formatted JSON."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, payload: str) -> InstitutionalOptionsConfig:
        """Deserialize configuration from JSON text."""
        return cls.from_dict(cast(Mapping[str, Any], json.loads(payload)))

    def to_json_file(self, path: Path | str) -> Path:
        """Write configuration to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(), encoding="utf-8")
        return target

    @classmethod
    def from_json_file(cls, path: Path | str) -> InstitutionalOptionsConfig:
        """Load configuration from a JSON file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8-sig"))
