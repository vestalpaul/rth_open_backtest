"""Typed dynamic bridge to the optional ``rth_rust_core`` PyO3 ABI3 extension."""

from __future__ import annotations

import importlib
import os
from typing import Literal, Protocol, cast

OptionRight = Literal["C", "P"]

MarkPositionTuple = tuple[float, float, float, bool, float, float, bool, float, float]
ExtractEmInputsTuple = tuple[bool, float, float | None]
StrikeGexTuple = tuple[float, float, float, float, int, int]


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


class RustCsrChainStoreProtocol(Protocol):
    """Typed interface for an instance of ``rth_rust_core.RustCsrChainStore``."""

    def snapshot_count(self) -> int: ...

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
    ) -> RustCsrChainStoreProtocol: ...


class RustCoreModuleProtocol(Protocol):
    """Typed surface of the compiled ``rth_rust_core`` extension module."""

    @property
    def RustCsrChainStore(self) -> RustCsrChainStoreClassProtocol: ...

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
