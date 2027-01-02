"""Typed dynamic bridge to the optional ``rth_rust_core`` PyO3 ABI3 extension."""

from __future__ import annotations

import importlib
import os
from typing import Literal, Protocol, cast

OptionRight = Literal["C", "P"]

MarkPositionTuple = tuple[float, float, float, bool, float, float, bool, float, float]
ExtractEmInputsTuple = tuple[bool, float, float | None]
StrikeGexTuple = tuple[float, float, float, float, int, int]
Mark1mWindowTuple = tuple[int, float, float, float]
RunnerLockShortTuple = tuple[float, float, float]
SyntheticLegTuple = tuple[
    int,
    int,
    float,
    bool,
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
    int,
    str,
]
CalendarGateTuple = tuple[bool, bool, bool, int | None, list[str]]
VolumeProfileTuple = tuple[
    list[float],
    list[float],
    float,
    float,
    float,
    list[float],
    list[float],
    float,
    float,
    float,
]
EtBarFieldsTuple = tuple[list[int], list[int], bytes]
VwapBandsTuple = tuple[
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]
VpaFeaturesTuple = tuple[
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]
RollingAvwapsTuple = tuple[list[float], list[float], list[float], list[float]]
SessionLiquidityTuple = tuple[
    int,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float,
    float | None,
    float | None,
    float | None,
    int,
]
OhlcvColumnsTuple = tuple[
    list[int],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]
OhlcvNpyBundleTuple = tuple[bytes, bytes, bytes, bytes, bytes, bytes]
EquitiesFeaturesTuple = tuple[
    list[int],
    list[int],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    bytes,
]
EquitiesSimTradeTuple = tuple[
    bool,
    int,
    int,
    int,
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
    int,
    int,
    int,
    bool,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    int,
    bool,
    bool,
    str,
    float,
]
ShortDteTradeTuple = tuple[
    str,
    str,
    str,
    int,
    int,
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
    int,
    int,
    int,
    bool,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    int,
    bool,
    bool,
    str,
    float,
    str,
    str,
    int,
    int,
    float,
    float,
    float,
    float | None,
    float,
    float,
    int,
]
ShortDteRejectedTuple = tuple[
    str,
    str,
    str,
    int,
    int,
    float,
    float,
    float,
    float,
    float,
    str,
]
ShortDteTelemetryTuple = tuple[
    str,
    str,
    str,
    str,
    str,
    str,
    bool,
    str,
    int,
    str,
    str,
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
    float,
    int,
    float,
    float,
    float,
    float,
    float | None,
    float,
    float,
    str,
    float | None,
]
ShortDteSimOutputTuple = tuple[
    list[ShortDteTradeTuple],
    list[ShortDteRejectedTuple],
    list[ShortDteTelemetryTuple],
    list[tuple[int, float]],
    list[int],
    int,
    str,
]
ShortDteWfaCellTuple = tuple[str, int, ShortDteSimOutputTuple]
ShortDteOhlcvInputTuple = tuple[str, object, object, object, object, object, object, object]
ShortDteVixInputTuple = tuple[object, object, object, object, object, object, object, bool]
ShortDteTickInputTuple = tuple[object, object, object]
ShortDteBreadthInputTuple = tuple[object, object, object, object, object, object, object]


class RustShortDteUniverseProtocol(Protocol):
    """Opaque typed handle for an immutable ``rth_rust_core.RustShortDteUniverse``."""


class RustShortDteUniverseClassProtocol(Protocol):
    """Typed constructor surface for ``rth_rust_core.RustShortDteUniverse``."""

    def __call__(
        self,
        symbols_5m: list[ShortDteOhlcvInputTuple],
        symbols_1m: list[ShortDteOhlcvInputTuple],
        vix_5m: ShortDteVixInputTuple | None = None,
        tick_1m: ShortDteTickInputTuple | None = None,
        breadth_5m: ShortDteBreadthInputTuple | None = None,
        chain_mode: str = "config_synthetic",
        historical_chains: list[tuple[str, RustCsrChainStoreProtocol | None]] | None = None,
        hist_max_staleness_minutes: float | None = None,
        hist_min_valid_quote_ratio: float = 0.0,
        hist_same_session_only: bool = True,
        synthetic_chain: RustSyntheticChainGeneratorProtocol | None = None,
    ) -> RustShortDteUniverseProtocol: ...


class RustCalendarGateIndexProtocol(Protocol):
    """Typed interface for an instance of ``rth_rust_core.RustCalendarGateIndex``."""

    def evaluate_at_ns(self, as_of_utc_ns: int) -> CalendarGateTuple: ...


class RustCalendarGateIndexClassProtocol(Protocol):
    """Typed constructor surface for ``rth_rust_core.RustCalendarGateIndex``."""

    def __call__(
        self,
        catalysts: list[tuple[int, bool, str]],
        opex_ords: list[int],
        pre_cutoff_sec: int,
        post_observe_end_sec: int,
        opex_thu_cutoff_sec: int,
    ) -> RustCalendarGateIndexProtocol: ...


class RustIncrementalVolumeProfileProtocol(Protocol):
    """Typed interface for an instance of ``rth_rust_core.RustIncrementalVolumeProfile``."""

    def add_bar(self, high: float, low: float, close: float, volume: float) -> None: ...

    def add_bars_slice(
        self,
        highs_buf: object,
        lows_buf: object,
        closes_buf: object,
        vols_buf: object,
    ) -> None: ...

    def merge_from(self, other: RustIncrementalVolumeProfileProtocol) -> None: ...

    def clone_profile(self) -> RustIncrementalVolumeProfileProtocol: ...

    def snapshot(self) -> VolumeProfileTuple: ...


class RustIncrementalVolumeProfileClassProtocol(Protocol):
    """Typed constructor surface for ``rth_rust_core.RustIncrementalVolumeProfile``."""

    def __call__(
        self,
        bucket_size: float = 0.25,
        value_area_pct: float = 0.70,
        hvn_std_mult: float = 1.0,
        lvn_std_mult: float = 0.5,
        lvn_percentile: float = 25.0,
        proportional: bool = True,
    ) -> RustIncrementalVolumeProfileProtocol: ...


class RustGexResultProtocol(Protocol):
    """Typed view of ``rth_rust_core.RustGexResult``."""

    @property
    def matched_ns(self) -> int | None: ...

    @property
    def resolved_spot(self) -> float: ...

    @property
    def per_strike(self) -> list[StrikeGexTuple]: ...

    @property
    def total_gex(self) -> float: ...

    @property
    def intraday_total_gex(self) -> float: ...

    @property
    def put_wall(self) -> float | None: ...

    @property
    def call_wall(self) -> float | None: ...

    @property
    def gamma_flip(self) -> float | None: ...

    @property
    def regime(self) -> str: ...

    @property
    def sizing_mult(self) -> float: ...

    @property
    def used_vix_proxy(self) -> bool: ...

    @property
    def intraday_put_wall(self) -> float | None: ...

    @property
    def intraday_call_wall(self) -> float | None: ...

    @property
    def intraday_max_pain(self) -> float | None: ...


class RustContractSelectionResultProtocol(Protocol):
    """Typed view of ``rth_rust_core.RustContractSelectionResult``."""

    @property
    def matched_ns(self) -> int | None: ...

    @property
    def resolved_spot(self) -> float: ...

    @property
    def accepted(self) -> bool: ...

    @property
    def reject_reason(self) -> str: ...

    @property
    def structure(self) -> str: ...

    @property
    def exp_ord(self) -> int: ...

    @property
    def dte_calendar(self) -> int: ...

    @property
    def dte_trading_sessions(self) -> int: ...

    @property
    def long_strike(self) -> float: ...

    @property
    def short_strike(self) -> float | None: ...

    @property
    def entry_limit_price(self) -> float: ...

    @property
    def max_risk_per_contract_usd(self) -> float: ...

    @property
    def is_spread_substitution(self) -> bool: ...

    @property
    def entry_iv(self) -> float: ...

    @property
    def entry_delta(self) -> float: ...

    @property
    def primary_row_idx(self) -> int: ...

    @property
    def secondary_row_idx(self) -> int | None: ...

    @property
    def primary_leg(self) -> SyntheticLegTuple | None: ...

    @property
    def secondary_leg(self) -> SyntheticLegTuple | None: ...


class RustSyntheticChainColumnsProtocol(Protocol):
    """Typed view of ``rth_rust_core.RustSyntheticChainColumns``."""

    @property
    def exp_ord(self) -> list[int]: ...

    @property
    def dte_calendar(self) -> list[int]: ...

    @property
    def dte_trading(self) -> list[float]: ...

    @property
    def is_call(self) -> list[int]: ...

    @property
    def strike(self) -> list[float]: ...

    @property
    def bid(self) -> list[float]: ...

    @property
    def ask(self) -> list[float]: ...

    @property
    def mid(self) -> list[float]: ...

    @property
    def iv(self) -> list[float]: ...

    @property
    def delta(self) -> list[float]: ...

    @property
    def gamma(self) -> list[float]: ...

    @property
    def theta(self) -> list[float]: ...

    @property
    def vega(self) -> list[float]: ...

    @property
    def open_interest(self) -> list[int]: ...

    @property
    def volume(self) -> list[int]: ...

    @property
    def option_symbol(self) -> list[str]: ...


class RustSyntheticChainGeneratorProtocol(Protocol):
    """Typed interface for an instance of ``rth_rust_core.RustSyntheticChainGenerator``."""

    def compute_gex_at_ns(
        self,
        as_of_utc_ns: int,
        spot_price: float,
        causal_iv: float | None,
        min_dte: int,
        max_dte: int,
        gex_dte_min: int,
        gex_dte_max: int,
        gex_intraday_dte_max: int,
        dealer_sign_convention: float,
        gamma_flip_span_pct: float,
        gamma_flip_grid_step: float,
        risk_free_rate: float,
        dividend_yield: float,
        positive_gex_sizing_mult: float,
        vix_value: float | None,
        vix_negative_gex_threshold: float,
        vix_positive_gex_threshold: float,
    ) -> RustGexResultProtocol: ...

    def extract_em_inputs_at_ns(
        self,
        as_of_utc_ns: int,
        spot_price: float,
        causal_iv: float | None,
        fallback_iv: float,
        min_dte: int,
        max_dte: int,
    ) -> ExtractEmInputsTuple: ...

    def compute_iv_term_ratio_at_ns(
        self,
        as_of_utc_ns: int,
        spot_price: float,
        causal_iv: float | None,
        min_dte: int,
        max_dte: int,
    ) -> float | None: ...

    def mark_position_at_ns(
        self,
        as_of_utc_ns: int,
        is_call: bool,
        exp_ord: int,
        long_strike: float,
        short_strike: float | None,
        is_credit_spread: bool,
        spot_price: float,
        causal_iv: float | None,
    ) -> tuple[float, float, float]: ...

    def mark_position_1m_window_at_ns(
        self,
        close_ns_vec: list[int],
        adverse_spots: list[float],
        is_call: bool,
        exp_ord: int,
        long_strike: float,
        short_strike: float | None,
        is_credit_spread: bool,
        causal_iv: float | None,
    ) -> list[Mark1mWindowTuple]: ...

    def mark_position_chain_at_ns(
        self,
        as_of_utc_ns: int,
        min_dte: int,
        max_dte: int,
        is_call: bool,
        exp_ord: int,
        long_strike: float,
        short_strike: float | None,
        is_credit_spread: bool,
        spot_price: float,
        causal_iv: float | None,
        entry_iv: float,
        short_entry_iv: float | None,
        fallback_risk_free_rate: float,
        fallback_dividend_yield: float,
        fallback_min_half_spread: float,
        fallback_spread_pct_of_mid: float,
        use_calendar_time: bool,
    ) -> MarkPositionTuple: ...

    def select_contract_at_ns(
        self,
        underlying: str,
        as_of_utc_ns: int,
        spot_price: float,
        causal_iv: float | None,
        min_dte: int,
        max_dte: int,
        is_call_direction: bool,
        use_credit_spread: bool,
        force_debit_spread: bool,
        reject_credit_iv_below_min: bool,
        min_allowed_exp_ord: int | None,
        dte_min: int,
        dte_max: int,
        delta_min: float,
        delta_max: float,
        min_option_open_interest: int,
        max_option_spread_dollars: float,
        max_option_spread_pct_of_mid: float,
        credit_spread_max_leg_spread_dollars: float,
        credit_spread_max_leg_spread_pct_of_mid: float,
        credit_spread_put_short_delta_min: float,
        credit_spread_put_short_delta_max: float,
        spread_width_min_dollars: float,
        spread_width_max_dollars: float,
        min_credit_dollars: float,
        min_credit_to_width_ratio: float,
        option_tick_size: float,
        entry_limit_mid_offset: float,
        contract_multiplier: int,
        high_iv_rank_threshold: float,
        high_vix_spread_threshold: float,
        high_atm_iv_spread_threshold: float | None,
        allow_high_iv_call_debit_spread: bool,
        allow_high_iv_put_debit_spread: bool,
        debit_spread_max_leg_spread_dollars: float | None,
        enforce_debit_spread_delta_band: bool,
        debit_spread_fallback_to_long_option: bool,
        debit_spread_long_delta_min: float,
        debit_spread_long_delta_max: float,
        debit_spread_short_delta_min: float,
        debit_spread_short_delta_max: float,
        min_contract_iv_put: float | None,
        vix_value: float | None,
        entry_iv_rank: float | None,
        atm_iv: float | None,
        target_t2: float | None,
    ) -> RustContractSelectionResultProtocol: ...

    def find_runner_lock_short_at_ns(
        self,
        as_of_utc_ns: int,
        spot_price: float,
        causal_iv: float | None,
        min_dte: int,
        max_dte: int,
        target_exp_ord: int,
        target_is_call: bool,
        long_strike: float,
        entry_fill_price: float,
        min_width: float,
        max_width: float,
        min_open_interest: int,
        max_spread_dollars: float,
        max_spread_pct_of_mid: float,
    ) -> RunnerLockShortTuple | None: ...

    def synthesize_columns_at_ns(
        self,
        underlying: str,
        as_of_utc_ns: int,
        spot_price: float,
        causal_iv: float | None,
        min_dte: int,
        max_dte: int,
    ) -> RustSyntheticChainColumnsProtocol: ...


class RustSyntheticChainGeneratorClassProtocol(Protocol):
    """Typed constructor surface for ``rth_rust_core.RustSyntheticChainGenerator``."""

    def __call__(
        self,
        iv_rv_multiplier: float,
        risk_free_rate: float,
        dividend_yield: float,
        min_half_spread: float,
        spread_pct_of_mid: float,
        default_rv: float,
        min_iv: float,
        max_iv: float,
        dte_grid: list[int],
        num_strikes_each_side: int,
    ) -> RustSyntheticChainGeneratorProtocol: ...


class RustCsrChainStoreProtocol(Protocol):
    """Typed interface for an instance of ``rth_rust_core.RustCsrChainStore``."""

    def snapshot_count(self) -> int: ...

    def has_delta(self) -> bool: ...

    def mark_position_at_ns(
        self,
        query_ns: int,
        same_session_only: bool,
        max_staleness_minutes: float | None,
        min_dte: int,
        max_dte: int,
        is_call: bool,
        exp_ord: int,
        long_strike: float,
        short_strike: float | None,
        is_credit_spread: bool,
        spot_price: float,
        entry_iv: float,
        short_entry_iv: float | None,
        risk_free_rate: float,
        dividend_yield: float,
        min_half_spread: float,
        spread_pct_of_mid: float,
        use_calendar_time: bool,
        require_exact_snapshot_ts: bool,
    ) -> MarkPositionTuple | None: ...

    def mark_position_1m_window_at_ns(
        self,
        close_ns_vec: list[int],
        adverse_spots: list[float],
        same_session_only: bool,
        max_staleness_minutes: float | None,
        min_dte: int,
        max_dte: int,
        is_call: bool,
        expiration_ord: int,
        long_strike: float,
        short_strike: float | None,
        is_credit_spread: bool,
        entry_iv: float,
        short_entry_iv: float | None,
        risk_free_rate: float,
        dividend_yield: float,
        min_half_spread: float,
        spread_pct_of_mid: float,
        use_calendar_time: bool,
        allow_bs_reprice_fallback: bool,
    ) -> list[Mark1mWindowTuple]: ...

    def extract_em_inputs_at_ns(
        self,
        query_ns: int,
        same_session_only: bool,
        max_staleness_minutes: float | None,
        min_dte: int,
        max_dte: int,
        spot: float,
        fallback_iv: float,
    ) -> ExtractEmInputsTuple: ...

    def compute_gex_at_ns(
        self,
        query_ns: int,
        same_session_only: bool,
        max_staleness_minutes: float | None,
        min_dte: int,
        max_dte: int,
        query_spot: float,
        gex_dte_min: int,
        gex_dte_max: int,
        gex_intraday_dte_max: int,
        dealer_sign_convention: float,
        gamma_flip_span_pct: float,
        gamma_flip_grid_step: float,
        risk_free_rate: float,
        dividend_yield: float,
        positive_gex_sizing_mult: float,
        vix_value: float | None,
        vix_negative_gex_threshold: float,
        vix_positive_gex_threshold: float,
    ) -> RustGexResultProtocol: ...

    def compute_iv_term_ratio_at_ns(
        self,
        query_ns: int,
        same_session_only: bool,
        max_staleness_minutes: float | None,
        min_dte: int,
        max_dte: int,
        query_spot: float,
    ) -> float | None: ...

    def select_contract_at_ns(
        self,
        query_ns: int,
        same_session_only: bool,
        max_staleness_minutes: float | None,
        min_dte: int,
        max_dte: int,
        query_spot: float,
        is_call_direction: bool,
        use_credit_spread: bool,
        force_debit_spread: bool,
        reject_credit_iv_below_min: bool,
        min_allowed_exp_ord: int | None,
        dte_min: int,
        dte_max: int,
        delta_min: float,
        delta_max: float,
        min_option_open_interest: int,
        max_option_spread_dollars: float,
        max_option_spread_pct_of_mid: float,
        credit_spread_max_leg_spread_dollars: float,
        credit_spread_max_leg_spread_pct_of_mid: float,
        credit_spread_put_short_delta_min: float,
        credit_spread_put_short_delta_max: float,
        spread_width_min_dollars: float,
        spread_width_max_dollars: float,
        min_credit_dollars: float,
        min_credit_to_width_ratio: float,
        option_tick_size: float,
        entry_limit_mid_offset: float,
        contract_multiplier: int,
        high_iv_rank_threshold: float,
        high_vix_spread_threshold: float,
        high_atm_iv_spread_threshold: float | None,
        allow_high_iv_call_debit_spread: bool,
        allow_high_iv_put_debit_spread: bool,
        debit_spread_max_leg_spread_dollars: float | None,
        enforce_debit_spread_delta_band: bool,
        debit_spread_fallback_to_long_option: bool,
        debit_spread_long_delta_min: float,
        debit_spread_long_delta_max: float,
        debit_spread_short_delta_min: float,
        debit_spread_short_delta_max: float,
        min_contract_iv_put: float | None,
        vix_value: float | None,
        entry_iv_rank: float | None,
        atm_iv: float | None,
        target_t2: float | None,
    ) -> RustContractSelectionResultProtocol: ...

    def find_runner_lock_short_at_ns(
        self,
        query_ns: int,
        same_session_only: bool,
        max_staleness_minutes: float | None,
        min_dte: int,
        max_dte: int,
        target_exp_ord: int,
        target_is_call: bool,
        long_strike: float,
        entry_fill_price: float,
        min_width: float,
        max_width: float,
        min_open_interest: int,
        max_spread_dollars: float,
        max_spread_pct_of_mid: float,
    ) -> RunnerLockShortTuple | None: ...


class RustCsrChainStoreClassProtocol(Protocol):
    """Typed constructor surface for ``rth_rust_core.RustCsrChainStore``."""

    def from_mmap_dir(self, cache_dir: str) -> RustCsrChainStoreProtocol: ...

    def from_buffers(
        self,
        ts_ns: object,
        indptr: object,
        snap_spot: object,
        exp_ord: object,
        is_call: object,
        strike: object,
        bid: object,
        ask: object,
        mid: object,
        iv: object,
        gamma: object,
        open_interest: object,
        custom_dte_calendar: object | None = None,
        custom_dte_trading: object | None = None,
        delta: object | None = None,
    ) -> RustCsrChainStoreProtocol: ...


class RustCoreModuleProtocol(Protocol):
    """Typed surface of the compiled ``rth_rust_core`` extension module."""

    @property
    def RustCsrChainStore(self) -> RustCsrChainStoreClassProtocol: ...

    @property
    def RustSyntheticChainGenerator(self) -> RustSyntheticChainGeneratorClassProtocol: ...

    @property
    def RustCalendarGateIndex(self) -> RustCalendarGateIndexClassProtocol: ...

    @property
    def RustIncrementalVolumeProfile(self) -> RustIncrementalVolumeProfileClassProtocol: ...

    @property
    def RustShortDteUniverse(self) -> RustShortDteUniverseClassProtocol: ...

    def run_short_dte_simulation_fast(
        self,
        universe: RustShortDteUniverseProtocol,
        start_date_ymd: int | None = None,
        end_date_ymd: int | None = None,
        config_json: str = "{}",
    ) -> ShortDteSimOutputTuple: ...

    def run_short_dte_wfa_grid_fast(
        self,
        universe: RustShortDteUniverseProtocol,
        quarters: list[tuple[str, int, int]],
        candidate_configs_json: list[str],
        workers: int | None = None,
    ) -> list[ShortDteWfaCellTuple]: ...

    def compute_volume_profile_arrays(
        self,
        highs_buf: object,
        lows_buf: object,
        closes_buf: object,
        vols_buf: object,
        bucket_size: float = 0.25,
        value_area_pct: float = 0.70,
        hvn_std_mult: float = 1.0,
        lvn_std_mult: float = 0.5,
        lvn_percentile: float = 25.0,
        proportional: bool = True,
    ) -> VolumeProfileTuple: ...

    def extract_et_bar_fields(self, ts_ns_buf: object) -> EtBarFieldsTuple: ...

    def compute_intraday_vwap_bands_fast(
        self,
        ts_ns_buf: object,
        highs_buf: object,
        lows_buf: object,
        closes_buf: object,
        vols_buf: object,
    ) -> VwapBandsTuple: ...

    def compute_vix_intraday_vwap_fast(
        self,
        ts_ns_buf: object,
        highs_buf: object,
        lows_buf: object,
        closes_buf: object,
        vols_buf: object,
        has_positive_volume: bool,
    ) -> tuple[list[float], bool]: ...

    def compute_rvol_5m_fast(
        self,
        ts_ns_buf: object,
        vols_buf: object,
        lookback_sessions: int,
        min_periods: int,
        epoch_reset_ords: list[int],
    ) -> list[float]: ...

    def compute_causal_vpa_5m_fast(
        self,
        ts_ns_buf: object,
        opens_buf: object,
        highs_buf: object,
        lows_buf: object,
        closes_buf: object,
        rvol_buf: object,
        spread_lookback_bars: int,
        spread_min_periods: int,
    ) -> VpaFeaturesTuple: ...

    def compute_anchored_vwap_fast(
        self,
        ts_ns_buf: object,
        highs_buf: object,
        lows_buf: object,
        closes_buf: object,
        vols_buf: object,
        anchor_ord: int,
    ) -> list[float]: ...

    def compute_rolling_multi_anchor_avwaps_fast(
        self,
        ts_ns_buf: object,
        opens_buf: object,
        highs_buf: object,
        lows_buf: object,
        closes_buf: object,
        vols_buf: object,
        lookback_sessions: int,
    ) -> RollingAvwapsTuple: ...

    def preindex_session_liquidity_fast(
        self,
        ts_ns_buf: object,
        opens_buf: object,
        highs_buf: object,
        lows_buf: object,
        closes_buf: object,
        gap_min_pct: float,
    ) -> list[SessionLiquidityTuple]: ...

    def parse_and_clean_ohlcv_csv(
        self,
        csv_path: str,
        timeframe: str,
        rth_only: bool,
        allow_non_positive_prices: bool,
    ) -> OhlcvColumnsTuple | None: ...

    def write_ohlcv_npy_bundle(
        self,
        dir_path: str,
        ts_ns_buf: object,
        opens_buf: object,
        highs_buf: object,
        lows_buf: object,
        closes_buf: object,
        vols_buf: object,
    ) -> None: ...

    def read_ohlcv_npy_bundle(self, dir_path: str) -> OhlcvNpyBundleTuple: ...

    def compute_causal_daily_hv_fast(
        self,
        ts_ns_buf: object,
        opens_buf: object,
        highs_buf: object,
        lows_buf: object,
        closes_buf: object,
        window: int,
        min_periods: int,
        annualization_days: int,
        min_vol: float,
        max_vol: float,
    ) -> tuple[list[int], list[float]]: ...

    def compute_causal_daily_trend_fast(
        self,
        ts_ns_buf: object,
        closes_buf: object,
        fast_sessions: int,
        slow_sessions: int,
        fallback_code: int,
    ) -> tuple[list[int], bytes]: ...

    def prepare_equities_features_fast(
        self,
        ts_ns_buf: object,
        opens_buf: object,
        highs_buf: object,
        lows_buf: object,
        closes_buf: object,
        vols_buf: object,
        atr_period: int,
        rvol_lookback_days: int,
        rvol_min_periods: int,
        ema_period: int,
        hv_window_days: int,
        hv_min_periods: int,
        hv_annualization_days: int,
        hv_min_vol: float,
        hv_max_vol: float,
    ) -> EquitiesFeaturesTuple: ...

    def simulate_equities_ticker_fast(
        self,
        ts_ns_buf: object,
        opens_buf: object,
        highs_buf: object,
        lows_buf: object,
        closes_buf: object,
        vols_buf: object,
        atr14_buf: object,
        rth_open_buf: object,
        vwaps_buf: object,
        avg_bar_vols_tod_buf: object,
        sess_rvols_buf: object,
        bar_rvols_buf: object,
        emas_buf: object,
        valid_session_buf: object,
        bar_minutes: int,
        trigger_start_time: str,
        trigger_end_time: str,
        eod_flatten_time: str,
        min_disp_atr: float,
        max_disp_atr: float,
        min_session_rvol: float,
        min_bar_rvol: float,
        vwap_mode: str,
        min_vwap_clearance_atr: float,
        stop_buffer_atr: float,
        max_stop_atr: float,
        scale1_r: float,
        scale1_pct: float,
        scale2_r: float,
        scale2_pct: float,
        time_stop_bars: int,
        time_stop_min_mfe_r: float,
        dollar_risk: float,
        max_bar_vol_pct: float,
        slippage_bps: float,
        slippage_atr_mult: float,
        stop_slippage_mult: float,
        commission_per_share: float,
        limit_trade_through: float,
        conservative_same_bar_be: bool,
    ) -> list[EquitiesSimTradeTuple]: ...

    def norm_cdf(self, x: float) -> float: ...

    def norm_ppf(self, p: float) -> float: ...

    def bs_price(
        self,
        spot: float,
        strike: float,
        time_to_expiry: float,
        rate: float,
        volatility: float,
        right: str,
        dividend_yield: float = 0.0,
    ) -> float: ...

    def bs_greeks(
        self,
        spot: float,
        strike: float,
        time_to_expiry: float,
        rate: float,
        volatility: float,
        right: str,
        dividend_yield: float = 0.0,
    ) -> tuple[float, float, float, float]: ...

    def trading_session_dte(self, as_of_ord: int, exp_ord: int) -> int: ...

    def trading_days_to_expiry(self, as_of_utc_ns: int, exp_ord: int) -> float: ...

    def years_to_expiry(
        self,
        as_of_utc_ns: int,
        exp_ord: int,
        trading_days_per_year: float = 252.0,
    ) -> float: ...

    def calendar_years_to_expiry(self, as_of_utc_ns: int, exp_ord: int) -> float: ...

    def add_trading_days(self, start_ord: int, trading_days: int) -> int: ...

    def strike_increment(self, spot: float) -> float: ...

    def round_strike_default(self, raw_strike: float, step: float) -> float: ...

    def format_occ_symbol(self, sym: str, exp_ord: int, is_call: bool, strike: float) -> str: ...


def _load_rust_core() -> RustCoreModuleProtocol | None:
    try:
        mod = importlib.import_module("rth_rust_core")
    except ImportError:
        return None
    return cast(RustCoreModuleProtocol, cast(object, mod))


_RUST_CORE: RustCoreModuleProtocol | None = _load_rust_core()


def is_rust_available() -> bool:
    """Return True iff ``rth_rust_core`` was successfully imported."""
    return _RUST_CORE is not None


def is_rust_enabled() -> bool:
    """Return True iff ``rth_rust_core`` is available and not disabled by env var."""
    if _RUST_CORE is None:
        return False
    flag = os.environ.get("RTH_DISABLE_RUST", "").strip().lower()
    return flag not in {"1", "true", "yes"}


def get_rust_core() -> RustCoreModuleProtocol | None:
    """Return the loaded ``rth_rust_core`` module when enabled, else ``None``."""
    return _RUST_CORE if is_rust_enabled() else None


def norm_cdf(x: float) -> float:
    """Evaluate standard normal CDF via Rust when enabled, else Python."""
    core = get_rust_core()
    if core is not None:
        return core.norm_cdf(x)
    from rth_backtest.options.pricing import norm_cdf as py_norm_cdf

    return py_norm_cdf(x)


def norm_ppf(p: float) -> float:
    """Evaluate inverse standard normal CDF via Rust when enabled, else Python."""
    core = get_rust_core()
    if core is not None:
        return core.norm_ppf(p)
    from rth_backtest.options.pricing import norm_ppf as py_norm_ppf

    return py_norm_ppf(p)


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
    """Compute Black-Scholes option price via Rust when enabled, else Python."""
    core = get_rust_core()
    if core is not None:
        return core.bs_price(
            spot, strike, time_to_expiry, rate, volatility, right, dividend_yield
        )
    from rth_backtest.options.pricing import bs_price as py_bs_price

    return py_bs_price(
        spot, strike, time_to_expiry, rate, volatility, right, dividend_yield=dividend_yield
    )


def bs_greeks(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    right: OptionRight,
    *,
    dividend_yield: float = 0.0,
) -> tuple[float, float, float, float]:
    """Compute analytical Black-Scholes Greeks via Rust when enabled, else Python."""
    core = get_rust_core()
    if core is not None:
        return core.bs_greeks(
            spot, strike, time_to_expiry, rate, volatility, right, dividend_yield
        )
    from rth_backtest.options.pricing import bs_greeks as py_bs_greeks

    g = py_bs_greeks(
        spot, strike, time_to_expiry, rate, volatility, right, dividend_yield=dividend_yield
    )
    return (g.delta, g.gamma, g.theta, g.vega)


def trading_session_dte(as_of_ord: int, exp_ord: int) -> int:
    """Count integer weekday sessions from ``as_of_ord`` to ``exp_ord``."""
    core = get_rust_core()
    if core is not None:
        return core.trading_session_dte(as_of_ord, exp_ord)
    from datetime import date

    from rth_backtest.options.pricing import trading_session_dte as py_trading_session_dte

    return py_trading_session_dte(date.fromordinal(as_of_ord), date.fromordinal(exp_ord))


def trading_days_to_expiry(as_of_utc_ns: int, exp_ord: int) -> float:
    """Compute continuous remaining RTH trading days to ``exp_ord``."""
    core = get_rust_core()
    if core is not None:
        return core.trading_days_to_expiry(as_of_utc_ns, exp_ord)
    from datetime import date

    import pandas as pd

    from rth_backtest.bar_store import ET_TZ
    from rth_backtest.options.pricing import (
        trading_days_to_expiry as py_trading_days_to_expiry,
    )

    ts = cast(pd.Timestamp, pd.Timestamp(int(as_of_utc_ns), unit="ns", tz="UTC").tz_convert(ET_TZ))
    return py_trading_days_to_expiry(ts, date.fromordinal(exp_ord))


def years_to_expiry(
    as_of_utc_ns: int,
    exp_ord: int,
    *,
    trading_days_per_year: float = 252.0,
) -> float:
    """Convert remaining RTH trading days to annualized ``T``."""
    core = get_rust_core()
    if core is not None:
        return core.years_to_expiry(as_of_utc_ns, exp_ord, trading_days_per_year)
    from datetime import date

    import pandas as pd

    from rth_backtest.bar_store import ET_TZ
    from rth_backtest.options.pricing import years_to_expiry as py_years_to_expiry

    ts = cast(pd.Timestamp, pd.Timestamp(int(as_of_utc_ns), unit="ns", tz="UTC").tz_convert(ET_TZ))
    return py_years_to_expiry(
        ts, date.fromordinal(exp_ord), trading_days_per_year=trading_days_per_year
    )


def calendar_years_to_expiry(as_of_utc_ns: int, exp_ord: int) -> float:
    """Convert remaining calendar time to ``exp_ord`` 16:00 ET close (365-day basis)."""
    core = get_rust_core()
    if core is not None:
        return core.calendar_years_to_expiry(as_of_utc_ns, exp_ord)
    from datetime import date

    import pandas as pd

    from rth_backtest.bar_store import ET_TZ
    from rth_backtest.options.pricing import (
        calendar_years_to_expiry as py_calendar_years_to_expiry,
    )

    ts = cast(pd.Timestamp, pd.Timestamp(int(as_of_utc_ns), unit="ns", tz="UTC").tz_convert(ET_TZ))
    return py_calendar_years_to_expiry(ts, date.fromordinal(exp_ord))


def build_short_dte_universe_fast(
    symbols_5m: list[ShortDteOhlcvInputTuple],
    symbols_1m: list[ShortDteOhlcvInputTuple],
    *,
    vix_5m: ShortDteVixInputTuple | None = None,
    tick_1m: ShortDteTickInputTuple | None = None,
    breadth_5m: ShortDteBreadthInputTuple | None = None,
    chain_mode: Literal["historical", "synthetic", "config_synthetic"] = "config_synthetic",
    historical_chains: list[tuple[str, RustCsrChainStoreProtocol | None]] | None = None,
    hist_max_staleness_minutes: float | None = None,
    hist_min_valid_quote_ratio: float = 0.0,
    hist_same_session_only: bool = True,
    synthetic_chain: RustSyntheticChainGeneratorProtocol | None = None,
) -> RustShortDteUniverseProtocol | None:
    """Construct an immutable Rust short-DTE universe when enabled, else return ``None``."""
    core = get_rust_core()
    if core is None:
        return None
    return core.RustShortDteUniverse(
        symbols_5m,
        symbols_1m,
        vix_5m=vix_5m,
        tick_1m=tick_1m,
        breadth_5m=breadth_5m,
        chain_mode=chain_mode,
        historical_chains=historical_chains,
        hist_max_staleness_minutes=hist_max_staleness_minutes,
        hist_min_valid_quote_ratio=hist_min_valid_quote_ratio,
        hist_same_session_only=hist_same_session_only,
        synthetic_chain=synthetic_chain,
    )


def run_short_dte_simulation_fast(
    universe: RustShortDteUniverseProtocol,
    *,
    start_date_ymd: int | None = None,
    end_date_ymd: int | None = None,
    config_json: str = "{}",
) -> ShortDteSimOutputTuple:
    """Execute the full Rust short-DTE simulation kernel against ``universe``."""
    if start_date_ymd is not None and (
        isinstance(start_date_ymd, bool) or not isinstance(start_date_ymd, int)
    ):
        raise ValueError(f"start_date_ymd must be an int or None, got {start_date_ymd!r}")
    if end_date_ymd is not None and (
        isinstance(end_date_ymd, bool) or not isinstance(end_date_ymd, int)
    ):
        raise ValueError(f"end_date_ymd must be an int or None, got {end_date_ymd!r}")
    core = get_rust_core()
    if core is None:
        raise RuntimeError("rth_rust_core is disabled or unavailable")
    return core.run_short_dte_simulation_fast(
        universe,
        start_date_ymd=start_date_ymd,
        end_date_ymd=end_date_ymd,
        config_json=config_json,
    )


def run_short_dte_wfa_grid_fast(
    universe: RustShortDteUniverseProtocol,
    quarters: list[tuple[str, int, int]],
    candidate_configs_json: list[str],
    *,
    workers: int = 1,
) -> list[ShortDteWfaCellTuple]:
    """Execute a GIL-free Rayon WFA grid over ``(quarter, candidate)`` pairs."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be an int >= 1, got {workers!r}")
    validated_quarters: list[tuple[str, int, int]] = []
    for idx, item in enumerate(quarters):
        if len(item) != 3:
            raise ValueError(f"quarters[{idx}] must be a 3-tuple (name, start_ymd, end_ymd)")
        q_name, s_ymd, e_ymd = item
        if not isinstance(q_name, str):
            raise ValueError(f"quarters[{idx}][0] must be a str, got {q_name!r}")
        if isinstance(s_ymd, bool) or not isinstance(s_ymd, int):
            raise ValueError(f"quarters[{idx}][1] must be an int, got {s_ymd!r}")
        if isinstance(e_ymd, bool) or not isinstance(e_ymd, int):
            raise ValueError(f"quarters[{idx}][2] must be an int, got {e_ymd!r}")
        validated_quarters.append((q_name, s_ymd, e_ymd))
    core = get_rust_core()
    if core is None:
        raise RuntimeError("rth_rust_core is disabled or unavailable")
    return core.run_short_dte_wfa_grid_fast(
        universe,
        validated_quarters,
        candidate_configs_json,
        workers,
    )
