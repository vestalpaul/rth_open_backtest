"""Charles Schwab multi-timeframe OHLCV sync engine behind a two-adapter port seam."""

from __future__ import annotations

import os
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import httpx
import numpy as np
import pandas as pd
from dotenv import find_dotenv, load_dotenv
from schwab.auth import easy_client

from rth_backtest.bar_store import (
    ET_TZ,
    RthBarStore,
    Timeframe,
    bar_timedelta,
    clean_ohlcv_bars,
    empty_ohlcv_df,
    format_validation_summary,
    is_signed_internal_symbol,
    validate_timeframe,
)

DEFAULT_CALLBACK_URL = "https://127.0.0.1:8182/callback"
NATIVE_SCHWAB_TIMEFRAMES: tuple[Timeframe, ...] = ("1m", "5m", "15m", "30m", "1d")

_DEFAULT_CHUNK_DAYS: dict[str, int] = {
    "1m": 10,
    "5m": 30,
    "15m": 30,
    "30m": 30,
    "1d": 365,
}

_SCHWAB_METHOD_BY_TIMEFRAME: dict[str, str] = {
    "1m": "get_price_history_every_minute",
    "5m": "get_price_history_every_five_minutes",
    "15m": "get_price_history_every_fifteen_minutes",
    "30m": "get_price_history_every_thirty_minutes",
    "1d": "get_price_history_every_day",
}


class Clock(Protocol):
    """Injectable clock interface for deterministic rate-limiting and retry testing."""

    def now_utc(self) -> datetime: ...

    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    """Default wall-clock and monotonic timer backed by ``datetime`` and ``time``."""

    def now_utc(self) -> datetime:
        """Return the current timezone-aware UTC datetime."""
        return datetime.now(UTC)

    def monotonic(self) -> float:
        """Return monotonic seconds."""
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        """Sleep for ``seconds``."""
        time.sleep(seconds)


class PriceHistoryError(RuntimeError):
    """Sanitized broker API error carrying optional HTTP status and retry metadata."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.retryable = retryable


@dataclass(frozen=True)
class FetchCall:
    """Recorded call parameters for ``PriceHistoryPort.fetch_candles``."""

    symbol: str
    start_dt: datetime
    end_dt: datetime
    timeframe: Timeframe
    include_extended_hours: bool


class PriceHistoryPort(Protocol):
    """Minimal market-data port for fetching historical OHLCV candles."""

    def fetch_candles(
        self,
        symbol: str,
        start_dt: datetime,
        end_dt: datetime,
        *,
        timeframe: Timeframe = "5m",
        include_extended_hours: bool = False,
    ) -> list[dict[str, Any]]: ...


class MonotonicRateLimiter:
    """Sliding-window rate limiter anchored on an injectable ``Clock``."""

    def __init__(
        self,
        max_requests: int = 100,
        period_seconds: float = 60.0,
        *,
        clock: Clock | None = None,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if period_seconds <= 0:
            raise ValueError("period_seconds must be positive")
        self.max_requests = max_requests
        self.period_seconds = period_seconds
        self._clock: Clock = clock or SystemClock()
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        """Block until a request slot is available within the sliding window."""
        while True:
            now = self._clock.monotonic()
            cutoff = now - self.period_seconds
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
            if len(self._timestamps) < self.max_requests:
                self._timestamps.append(now)
                return
            sleep_for = self._timestamps[0] + self.period_seconds - now
            if sleep_for > 0:
                self._clock.sleep(sleep_for)


def load_schwab_credentials(
    *,
    env: Mapping[str, str] | None = None,
    load_env_file: bool = True,
) -> tuple[str, str, str]:
    """Load Schwab API credentials from ``env`` or process environment / ``.env``."""
    if env is None:
        if load_env_file:
            dotenv_path = find_dotenv(usecwd=True)
            if dotenv_path:
                load_dotenv(dotenv_path)
        source_env: Mapping[str, str] = os.environ
    else:
        source_env = env

    api_key = source_env.get("SCHWAB_API_KEY", "").strip()
    app_secret = source_env.get("SCHWAB_APP_SECRET", "").strip()
    callback_url = source_env.get("SCHWAB_CALLBACK_URL", DEFAULT_CALLBACK_URL).strip()
    if not callback_url:
        callback_url = DEFAULT_CALLBACK_URL

    missing: list[str] = []
    if not api_key:
        missing.append("SCHWAB_API_KEY")
    if not app_secret:
        missing.append("SCHWAB_APP_SECRET")
    if missing:
        raise OSError(
            f"Missing required Schwab environment variable(s): {', '.join(missing)}. "
            "Set them in .env or the shell environment."
        )
    return api_key, app_secret, callback_url


def create_schwab_client(
    token_path: Path,
    *,
    env: Mapping[str, str] | None = None,
    load_env_file: bool = True,
    client_builder: Callable[..., Any] | None = None,
) -> Any:
    """Instantiate an authenticated Schwab client, warning before initial OAuth."""
    api_key, app_secret, callback_url = load_schwab_credentials(
        env=env,
        load_env_file=load_env_file,
    )
    if not token_path.exists():
        print(
            "WARNING: Token file not found at "
            f"'{token_path}'. Completing browser OAuth rotates the Schwab refresh token "
            "for this App Key and will require re-authenticating any other app (such as a "
            "mobile client) sharing the same App Key."
        )
    token_path.parent.mkdir(parents=True, exist_ok=True)
    builder = client_builder or easy_client
    return builder(
        api_key=api_key,
        app_secret=app_secret,
        callback_url=callback_url,
        token_path=str(token_path),
    )


class SchwabMarketDataAdapter:
    """Live Schwab price-history adapter with lazy token reuse and error sanitization."""

    def __init__(
        self,
        token_path: Path = Path("./schwab_token.json"),
        *,
        client_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.token_path = Path(token_path)
        self._client_factory = client_factory or (lambda p: create_schwab_client(p))
        self._client: Any | None = None

    @property
    def client_initialized(self) -> bool:
        """Return True once the underlying Schwab client has been lazily constructed."""
        return self._client is not None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                self._client = self._client_factory(self.token_path)
            except PriceHistoryError:
                raise
            except Exception as exc:
                msg = (
                    str(exc)
                    if isinstance(exc, OSError)
                    and str(exc).startswith("Missing required Schwab environment variable")
                    else f"Schwab client initialization failed ({type(exc).__name__})"
                )
                raise PriceHistoryError(msg, retryable=False) from (
                    exc if isinstance(exc, OSError) else None
                )
        return self._client

    def fetch_candles(
        self,
        symbol: str,
        start_dt: datetime,
        end_dt: datetime,
        *,
        timeframe: Timeframe = "5m",
        include_extended_hours: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch raw Schwab candles for a single window, lazily initializing the client."""
        tf = validate_timeframe(timeframe)
        if tf not in NATIVE_SCHWAB_TIMEFRAMES:
            raise ValueError(
                f"Timeframe '{tf}' is not natively fetched by Schwab; "
                "download '5m' or '30m' and resample via RthBarStore."
            )

        client = self._get_client()
        method_name = _SCHWAB_METHOD_BY_TIMEFRAME[tf]
        method = getattr(client, method_name)
        kwargs: dict[str, Any] = {
            "start_datetime": start_dt,
            "end_datetime": end_dt,
            "need_extended_hours_data": include_extended_hours,
            "need_previous_close": False,
        }
        response = method(symbol, **kwargs)

        status_code = int(getattr(response, "status_code", 200))
        if status_code == 429 or 500 <= status_code < 600:
            headers = getattr(response, "headers", {}) or {}
            retry_after = headers.get("Retry-After") or headers.get("retry-after")
            raise PriceHistoryError(
                f"Schwab API temporary failure HTTP {status_code}",
                status_code=status_code,
                retry_after=str(retry_after) if retry_after is not None else None,
                retryable=True,
            )
        if status_code >= 400:
            raise PriceHistoryError(
                f"Schwab API error HTTP {status_code} (response body omitted for safety)",
                status_code=status_code,
                retryable=False,
            )

        payload = response.json() if hasattr(response, "json") else {}
        candles = payload.get("candles") or []
        return list(candles)


class FakeMarketDataAdapter:
    """In-memory ``PriceHistoryPort`` test double with scripted responses and call log."""

    def __init__(
        self,
        candles_by_symbol: Mapping[str, Sequence[dict[str, Any]]] | None = None,
        *,
        scripted_outcomes: Sequence[Sequence[dict[str, Any]] | Exception] | None = None,
        handler: Callable[[FetchCall], Sequence[dict[str, Any]]] | None = None,
    ) -> None:
        self._candles_by_symbol = {
            sym.upper(): list(rows) for sym, rows in (candles_by_symbol or {}).items()
        }
        self._scripted: deque[Sequence[dict[str, Any]] | Exception] = deque(
            scripted_outcomes or ()
        )
        self._handler = handler
        self.calls: list[FetchCall] = []

    def fetch_candles(
        self,
        symbol: str,
        start_dt: datetime,
        end_dt: datetime,
        *,
        timeframe: Timeframe = "5m",
        include_extended_hours: bool = False,
    ) -> list[dict[str, Any]]:
        """Record call parameters and return scripted or filtered in-memory candles."""
        call = FetchCall(
            symbol=symbol.upper(),
            start_dt=start_dt,
            end_dt=end_dt,
            timeframe=timeframe,
            include_extended_hours=include_extended_hours,
        )
        self.calls.append(call)

        if self._scripted:
            outcome = self._scripted.popleft()
            if isinstance(outcome, Exception):
                raise outcome
            return list(outcome)

        if self._handler is not None:
            return list(self._handler(call))

        start_ms = int(start_dt.timestamp() * 1000)
        end_ms = int(end_dt.timestamp() * 1000)
        rows = self._candles_by_symbol.get(call.symbol, [])
        return [c for c in rows if start_ms <= int(c["datetime"]) <= end_ms]


def load_tickers(tickers: Sequence[str] | None, tickers_file: Path) -> list[str]:
    """Resolve uppercased unique tickers from CLI flags or ``tickers_file``."""
    raw: list[str]
    if tickers:
        raw = [
            t.lstrip("\ufeff").strip().upper()
            for t in tickers
            if t.lstrip("\ufeff").strip()
        ]
    else:
        if not tickers_file.exists():
            raise FileNotFoundError(f"Tickers file not found: {tickers_file}")
        raw = []
        for line in tickers_file.read_text(encoding="utf-8-sig").splitlines():
            cleaned = line.split("#", 1)[0].lstrip("\ufeff").strip().upper()
            if cleaned:
                raw.append(cleaned)
    ordered = list(dict.fromkeys(raw))
    if not ordered:
        raise ValueError("No valid ticker symbols provided.")
    return ordered


def parse_candles_to_df(
    candles: Sequence[dict[str, Any]],
    *,
    timeframe: Timeframe = "5m",
    rth_only: bool = True,
    allow_non_positive_prices: bool = False,
) -> pd.DataFrame:
    """Convert raw Schwab candle dicts into a left-labeled UTC cleaned DataFrame."""
    tf = validate_timeframe(timeframe)
    if not candles:
        return empty_ohlcv_df(tz=UTC)

    raw_df = pd.DataFrame.from_records(candles)
    required = {"datetime", "open", "high", "low", "close", "volume"}
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(f"Candle payload missing required fields: {sorted(missing)}")

    ts = pd.to_datetime(raw_df["datetime"], unit="ms", utc=True, errors="coerce")
    df = pd.DataFrame(
        {
            "open": np.asarray(pd.to_numeric(raw_df["open"], errors="coerce"), dtype=float),
            "high": np.asarray(pd.to_numeric(raw_df["high"], errors="coerce"), dtype=float),
            "low": np.asarray(pd.to_numeric(raw_df["low"], errors="coerce"), dtype=float),
            "close": np.asarray(pd.to_numeric(raw_df["close"], errors="coerce"), dtype=float),
            "volume": np.asarray(pd.to_numeric(raw_df["volume"], errors="coerce"), dtype=float),
        },
        index=pd.DatetimeIndex(ts, name="timestamp"),
    )
    return clean_ohlcv_bars(
        df,
        timeframe=tf,
        rth_only=rth_only,
        tz=UTC,
        allow_non_positive_prices=allow_non_positive_prices,
    )


@dataclass(frozen=True)
class SyncConfig:
    """Configuration for incremental multi-timeframe Schwab OHLCV synchronization."""

    timeframe: Timeframe = "5m"
    lookback_days: int = 270
    include_extended_hours: bool = False
    no_merge: bool = False
    skip_existing: bool = False
    backfill: bool = False
    max_requests_per_minute: int = 100
    max_retries: int = 4
    chunk_days: int | None = None
    empty_chunk_cutoff: int = 2

    def __post_init__(self) -> None:
        tf = validate_timeframe(self.timeframe)
        if tf not in NATIVE_SCHWAB_TIMEFRAMES:
            raise ValueError(
                f"SyncConfig timeframe '{tf}' is not directly downloadable; "
                f"choose one of {NATIVE_SCHWAB_TIMEFRAMES}."
            )
        if self.lookback_days <= 0:
            raise ValueError("lookback_days must be positive")
        if self.max_requests_per_minute <= 0:
            raise ValueError("max_requests_per_minute must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if self.chunk_days is not None and self.chunk_days <= 0:
            raise ValueError("chunk_days must be positive")
        if self.empty_chunk_cutoff <= 0:
            raise ValueError("empty_chunk_cutoff must be positive")

    @property
    def resolved_chunk_days(self) -> int:
        """Return explicit ``chunk_days`` or the timeframe-appropriate default."""
        if self.chunk_days is not None:
            return self.chunk_days
        return _DEFAULT_CHUNK_DAYS[self.timeframe]


@dataclass(frozen=True)
class SymbolSyncResult:
    """Outcome summary for a single symbol synchronization."""

    symbol: str
    status: Literal["skipped_existing", "up_to_date", "synced"]
    bars: int
    windows_fetched: int
    summary: str


def _retry_delay_seconds(attempt: int, retry_after: str | None = None) -> float:
    """Compute exponential backoff delay, honoring Retry-After when valid."""
    if retry_after is not None:
        try:
            parsed = float(retry_after)
            if parsed > 0:
                return min(parsed, 60.0)
        except ValueError:
            pass
    return min(2.0**attempt, 32.0)


def _last_closed_rth_session_et(now_utc: datetime) -> tuple[datetime, datetime] | None:
    """Return ``(final_bar_et, session_close_et)`` when RTH is closed, or ``None`` if open."""
    now_et = now_utc.astimezone(ET_TZ)
    weekday = now_et.weekday()
    cur_t = now_et.time()

    if weekday < 5 and dt_time(9, 30) <= cur_t < dt_time(16, 0):
        return None

    if weekday < 5 and cur_t >= dt_time(16, 0):
        session_date = now_et.date()
    else:
        if weekday == 0:
            days_back = 3
        elif weekday == 6:
            days_back = 2
        else:
            days_back = 1
        session_date = now_et.date() - timedelta(days=days_back)

    final_bar_et = datetime(
        session_date.year, session_date.month, session_date.day, 15, 55, tzinfo=ET_TZ
    )
    session_close_et = datetime(
        session_date.year, session_date.month, session_date.day, 16, 0, tzinfo=ET_TZ
    )
    return final_bar_et, session_close_et


class OhlcvSync:
    """Deep OHLCV sync coordinator managing rate limiting, retries, planning, and storage."""

    def __init__(
        self,
        port: PriceHistoryPort,
        store: RthBarStore,
        config: SyncConfig | None = None,
        *,
        clock: Clock | None = None,
    ) -> None:
        self.port = port
        self.store = store
        self.config = config or SyncConfig(
            timeframe=store.timeframe,
            include_extended_hours=not store.rth_only,
        )
        if self.config.timeframe != self.store.timeframe:
            raise ValueError(
                f"SyncConfig timeframe '{self.config.timeframe}' does not match "
                f"store timeframe '{self.store.timeframe}'"
            )
        if self.config.include_extended_hours != (not self.store.rth_only):
            raise ValueError(
                "SyncConfig include_extended_hours must match (not store.rth_only)"
            )
        self.clock: Clock = clock or SystemClock()
        self.rate_limiter = MonotonicRateLimiter(
            max_requests=self.config.max_requests_per_minute,
            period_seconds=60.0,
            clock=self.clock,
        )

    def is_up_to_date(self, symbol: str, existing_df: pd.DataFrame) -> bool:
        """Return True when ``existing_df`` already covers the latest completed market bars."""
        if existing_df.empty:
            return False
        mtime_utc = self.store.file_mtime_utc(symbol)
        if mtime_utc is None:
            return False

        now = self.clock.now_utc()
        if not self.store.rth_only:
            step = bar_timedelta(self.config.timeframe).to_pytimedelta()
            latest_utc = cast(pd.Timestamp, pd.DatetimeIndex(existing_df.index).max()).tz_convert(
                UTC
            )
            latest_dt = latest_utc.to_pydatetime()
            return mtime_utc >= now - step and latest_dt >= now - step

        last_closed = _last_closed_rth_session_et(now)
        if last_closed is None:
            return False

        final_bar_et, session_close_et = last_closed
        if mtime_utc < session_close_et.astimezone(UTC):
            return False

        latest_ts_et = cast(pd.Timestamp, pd.DatetimeIndex(existing_df.index).max()).tz_convert(
            ET_TZ
        )
        latest_dt_et = latest_ts_et.to_pydatetime()
        return latest_dt_et >= final_bar_et or latest_dt_et.date() == final_bar_et.date()

    def plan_windows(
        self,
        symbol: str,
        existing_df: pd.DataFrame,
    ) -> list[tuple[datetime, datetime]]:
        """Compute minimal ``(start_dt, end_dt)`` UTC fetch windows for ``symbol``."""
        now = self.clock.now_utc()
        target_earliest = now - timedelta(days=self.config.lookback_days)

        if self.config.no_merge or existing_df.empty:
            return [(target_earliest, now)]
        if self.config.skip_existing:
            return []

        windows: list[tuple[datetime, datetime]] = []
        idx_utc = pd.DatetimeIndex(existing_df.index).tz_convert(UTC)
        latest_dt = cast(pd.Timestamp, idx_utc.max()).to_pydatetime()
        earliest_dt = cast(pd.Timestamp, idx_utc.min()).to_pydatetime()

        if not self.is_up_to_date(symbol, existing_df) and latest_dt < now:
            windows.append((latest_dt, now))

        if self.config.backfill:
            backfill_end = earliest_dt - timedelta(milliseconds=1)
            if target_earliest < backfill_end - timedelta(days=1):
                windows.append((target_earliest, backfill_end))

        return windows

    def _fetch_chunk_with_retry(
        self,
        symbol: str,
        start_dt: datetime,
        end_dt: datetime,
    ) -> list[dict[str, Any]]:
        """Fetch one chunk under sliding-window rate limiting and exponential backoff."""
        last_exc: Exception | None = None
        max_retries = self.config.max_retries
        for attempt in range(max_retries + 1):
            self.rate_limiter.acquire()
            try:
                return self.port.fetch_candles(
                    symbol,
                    start_dt,
                    end_dt,
                    timeframe=self.config.timeframe,
                    include_extended_hours=self.config.include_extended_hours,
                )
            except PriceHistoryError as exc:
                if not exc.retryable:
                    raise
                last_exc = exc
                if attempt >= max_retries:
                    raise RuntimeError(
                        f"Schwab API failed after {max_retries + 1} attempts "
                        f"with HTTP {exc.status_code}"
                    ) from exc
                self.clock.sleep(_retry_delay_seconds(attempt, exc.retry_after))
            except (httpx.HTTPError, TimeoutError, ConnectionError) as exc:
                last_exc = exc
                if attempt >= max_retries:
                    raise
                self.clock.sleep(_retry_delay_seconds(attempt))

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Unexpected retry loop termination")

    def _fetch_window(
        self,
        symbol: str,
        start_dt: datetime,
        end_dt: datetime,
    ) -> pd.DataFrame:
        """Fetch backward chunks across ``[start_dt, end_dt]`` stopping on consecutive empties."""
        if start_dt >= end_dt:
            return empty_ohlcv_df(tz=UTC)

        chunk_delta = timedelta(days=self.config.resolved_chunk_days)
        all_candles: list[dict[str, Any]] = []
        consecutive_empty = 0
        chunk_end = end_dt

        while chunk_end > start_dt:
            chunk_start = max(start_dt, chunk_end - chunk_delta)
            candles = self._fetch_chunk_with_retry(symbol, chunk_start, chunk_end)
            if not candles:
                consecutive_empty += 1
                if consecutive_empty >= self.config.empty_chunk_cutoff:
                    break
            else:
                consecutive_empty = 0
                all_candles.extend(candles)
            chunk_end = chunk_start - timedelta(milliseconds=1)

        return parse_candles_to_df(
            all_candles,
            timeframe=self.config.timeframe,
            rth_only=self.store.rth_only,
            allow_non_positive_prices=is_signed_internal_symbol(symbol),
        )

    def sync_symbol(self, symbol: str) -> SymbolSyncResult:
        """Incrementally sync ``symbol`` into ``self.store`` with zero unnecessary API calls."""
        sym = symbol.strip().upper()
        existing_df = (
            empty_ohlcv_df(tz=UTC)
            if self.config.no_merge
            else self.store.load_symbol(sym, timeframe=self.config.timeframe, tz=UTC)
        )
        windows = self.plan_windows(sym, existing_df)
        if not windows:
            status: Literal["skipped_existing", "up_to_date"] = (
                "skipped_existing" if self.config.skip_existing else "up_to_date"
            )
            return SymbolSyncResult(
                symbol=sym,
                status=status,
                bars=len(existing_df),
                windows_fetched=0,
                summary=format_validation_summary(sym, existing_df),
            )

        fetched_frames: list[pd.DataFrame] = []
        for win_start, win_end in windows:
            part_df = self._fetch_window(sym, win_start, win_end)
            if not part_df.empty:
                fetched_frames.append(part_df)

        allow_signed = is_signed_internal_symbol(sym)
        fresh_df = (
            clean_ohlcv_bars(
                pd.concat(fetched_frames),
                timeframe=self.config.timeframe,
                rth_only=self.store.rth_only,
                tz=UTC,
                allow_non_positive_prices=allow_signed,
            )
            if fetched_frames
            else empty_ohlcv_df(tz=UTC)
        )

        if self.config.no_merge or existing_df.empty:
            final_df = fresh_df
            self.store.save_symbol(sym, final_df)
        elif fresh_df.empty:
            final_df = existing_df
        else:
            final_df = clean_ohlcv_bars(
                pd.concat([existing_df, fresh_df]),
                timeframe=self.config.timeframe,
                rth_only=self.store.rth_only,
                tz=UTC,
                allow_non_positive_prices=allow_signed,
            )
            self.store.save_symbol(sym, final_df)

        return SymbolSyncResult(
            symbol=sym,
            status="synced",
            bars=len(final_df),
            windows_fetched=len(windows),
            summary=format_validation_summary(sym, final_df),
        )

    def sync_symbols(self, symbols: Sequence[str]) -> list[SymbolSyncResult]:
        """Synchronize an ordered sequence of ticker symbols."""
        return [self.sync_symbol(sym) for sym in symbols]
