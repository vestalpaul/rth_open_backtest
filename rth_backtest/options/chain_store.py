"""Unified Option Chain Port seam with causal synthetic and historical file adapters."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal, Protocol, cast

import pandas as pd

from rth_backtest.options.pricing import (
    TRADING_DAYS_PER_YEAR,
    OptionRight,
    add_trading_days,
    bs_greeks,
    bs_price,
    round_strike,
    strike_increment,
    to_et_timestamp,
    trading_days_to_expiry,
)


def _format_occ_symbol(underlying: str, expiration: date, right: OptionRight, strike: float) -> str:
    """Build a canonical 21-character OCC option contract identifier."""
    root = underlying.strip().upper()[:6].ljust(6)
    strike_mills = int(round(strike * 1000.0))
    return f"{root}{expiration:%y%m%d}{right}{strike_mills:08d}"


@dataclass(frozen=True)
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


class HistoricalChainFileAdapter:
    """Historical CSV/Parquet option chain loader enforcing strict ``<= as_of_et`` lookup."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        max_staleness_minutes: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.max_staleness_minutes = max_staleness_minutes
        self._index_cache: dict[
            str,
            tuple[
                list[pd.Timestamp],
                dict[pd.Timestamp, tuple[float, tuple[OptionContract, ...]]],
            ],
        ] = {}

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

    def _get_indexed_snapshots(
        self,
        symbol: str,
    ) -> tuple[list[pd.Timestamp], dict[pd.Timestamp, tuple[float, tuple[OptionContract, ...]]]]:
        sym = symbol.strip().upper()
        if sym in self._index_cache:
            return self._index_cache[sym]

        path = self._find_symbol_file(sym)
        if path is None:
            empty_entry: tuple[
                list[pd.Timestamp],
                dict[pd.Timestamp, tuple[float, tuple[OptionContract, ...]]],
            ] = ([], {})
            self._index_cache[sym] = empty_entry
            return empty_entry

        df = self._load_raw_frame(path)
        if df.empty or "as_of_et" not in df.columns:
            empty_entry = ([], {})
            self._index_cache[sym] = empty_entry
            return empty_entry

        work = df.copy()
        parsed_et = [_parse_as_of_et_value(val) for val in work["as_of_et"].tolist()]
        work["_as_of_et"] = pd.Series(
            [ts if ts is not None else pd.NaT for ts in parsed_et],
            index=work.index,
        )
        work = work.dropna(subset=["_as_of_et"]).sort_values("_as_of_et")

        snapshots: dict[pd.Timestamp, tuple[float, tuple[OptionContract, ...]]] = {}
        for ts_val, grp in work.groupby("_as_of_et", sort=True):
            ts_et = cast(pd.Timestamp, ts_val)
            contracts: list[OptionContract] = []
            snap_spot = 0.0
            for row in grp.to_dict(orient="records"):
                exp_date = _coerce_date(row["expiration"])
                right = cast(OptionRight, str(row["right"]).strip().upper())
                if right not in ("C", "P"):
                    continue
                strike = float(row["strike"])
                bid = max(0.0, float(row.get("bid", 0.0)))
                ask = max(bid, float(row.get("ask", bid)))
                raw_mid = row.get("mid")
                mid = (
                    float(raw_mid)
                    if raw_mid is not None and pd.notna(raw_mid)
                    else 0.5 * (bid + ask)
                )
                spot = float(row.get("spot_price", 0.0))
                if spot > 0.0 and snap_spot <= 0.0:
                    snap_spot = spot
                cal_dte = (
                    int(row["dte_calendar"])
                    if "dte_calendar" in row and pd.notna(row["dte_calendar"])
                    else (exp_date - ts_et.date()).days
                )
                trad_dte = (
                    float(row["dte_trading"])
                    if "dte_trading" in row and pd.notna(row["dte_trading"])
                    else trading_days_to_expiry(ts_et, exp_date)
                )
                opt_sym_raw = row.get("option_symbol")
                opt_sym = (
                    str(opt_sym_raw)
                    if opt_sym_raw is not None and pd.notna(opt_sym_raw) and str(opt_sym_raw)
                    else _format_occ_symbol(sym, exp_date, right, strike)
                )
                contracts.append(
                    OptionContract(
                        as_of_et=ts_et,
                        underlying=str(row.get("underlying", sym)).strip().upper(),
                        spot_price=spot,
                        option_symbol=opt_sym,
                        expiration=exp_date,
                        dte_calendar=cal_dte,
                        dte_trading=trad_dte,
                        right=right,
                        strike=strike,
                        bid=bid,
                        ask=ask,
                        mid=mid,
                        iv=float(row.get("iv", 0.0)),
                        delta=float(row.get("delta", 0.0)),
                        gamma=float(row.get("gamma", 0.0)),
                        theta=float(row.get("theta", 0.0)),
                        vega=float(row.get("vega", 0.0)),
                        open_interest=int(row.get("open_interest", 0)),
                        volume=int(row.get("volume", 0)),
                    )
                )
            snapshots[ts_et] = (snap_spot, tuple(contracts))

        sorted_keys = sorted(snapshots.keys())
        entry = (sorted_keys, snapshots)
        self._index_cache[sym] = entry
        return entry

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
        sorted_keys, snapshots = self._get_indexed_snapshots(sym)
        if not sorted_keys:
            return OptionChainSnapshot(
                as_of_et=ts_et, underlying=sym, spot_price=float(spot_price), contracts=()
            )

        idx = bisect_right(sorted_keys, ts_et) - 1
        if idx < 0:
            return OptionChainSnapshot(
                as_of_et=ts_et, underlying=sym, spot_price=float(spot_price), contracts=()
            )

        matched_ts = sorted_keys[idx]
        if self.max_staleness_minutes is not None:
            age_minutes = (ts_et - matched_ts).total_seconds() / 60.0
            if age_minutes > float(self.max_staleness_minutes):
                return OptionChainSnapshot(
                    as_of_et=ts_et, underlying=sym, spot_price=float(spot_price), contracts=()
                )

        snap_spot, all_contracts = snapshots[matched_ts]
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
