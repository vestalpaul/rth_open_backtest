"""Charles Schwab 5-minute RTH US Equities OHLCV downloader."""

from __future__ import annotations

import argparse
import os
import time
from collections import deque
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
from dotenv import find_dotenv, load_dotenv
from schwab.auth import easy_client

ET_TZ = ZoneInfo("America/New_York")
DEFAULT_CALLBACK_URL = "https://127.0.0.1:8182/callback"
CSV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


class MonotonicRateLimiter:
    """Sliding-window rate limiter anchored on ``time.monotonic()``."""

    def __init__(self, max_requests: int = 100, period_seconds: float = 60.0) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if period_seconds <= 0:
            raise ValueError("period_seconds must be positive")
        self.max_requests = max_requests
        self.period_seconds = period_seconds
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        """Block until a request slot is available within the sliding window."""
        while True:
            now = time.monotonic()
            cutoff = now - self.period_seconds
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
            if len(self._timestamps) < self.max_requests:
                self._timestamps.append(now)
                return
            sleep_for = self._timestamps[0] + self.period_seconds - now
            if sleep_for > 0:
                time.sleep(sleep_for)


def load_schwab_credentials() -> tuple[str, str, str]:
    """Load Schwab API credentials from environment / ``.env``."""
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(dotenv_path)
    api_key = os.getenv("SCHWAB_API_KEY", "").strip()
    app_secret = os.getenv("SCHWAB_APP_SECRET", "").strip()
    callback_url = os.getenv("SCHWAB_CALLBACK_URL", DEFAULT_CALLBACK_URL).strip()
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


def create_schwab_client(token_path: Path) -> Any:
    """Instantiate an authenticated Schwab client, warning before initial OAuth."""
    api_key, app_secret, callback_url = load_schwab_credentials()
    if not token_path.exists():
        print(
            "WARNING: Token file not found at "
            f"'{token_path}'. Completing browser OAuth rotates the Schwab refresh token "
            "for this App Key and will require re-authenticating any other app (such as a "
            "mobile client) sharing the same App Key."
        )
    token_path.parent.mkdir(parents=True, exist_ok=True)
    return easy_client(
        api_key=api_key,
        app_secret=app_secret,
        callback_url=callback_url,
        token_path=str(token_path),
    )


def load_tickers(tickers: Sequence[str] | None, tickers_file: Path) -> list[str]:
    """Resolve uppercased unique tickers from CLI flags or ``tickers_file``."""
    raw: list[str]
    if tickers:
        raw = [t.strip().upper() for t in tickers if t.strip()]
    else:
        if not tickers_file.exists():
            raise FileNotFoundError(f"Tickers file not found: {tickers_file}")
        raw = [
            line.strip().upper()
            for line in tickers_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    seen: set[str] = set()
    ordered: list[str] = []
    for sym in raw:
        if sym not in seen:
            seen.add(sym)
            ordered.append(sym)
    if not ordered:
        raise ValueError("No valid ticker symbols provided.")
    return ordered


def _retry_delay_seconds(attempt: int, retry_after: str | None = None) -> float:
    """Compute exponential backoff delay, honoring Retry-After when present."""
    if retry_after is not None:
        try:
            parsed = float(retry_after)
            if parsed > 0:
                return min(parsed, 60.0)
        except ValueError:
            pass
    return min(2.0**attempt, 32.0)


def fetch_with_retry(
    request_fn: Callable[[], Any],
    rate_limiter: MonotonicRateLimiter,
    max_retries: int = 4,
) -> Any:
    """Execute an API call with rate limiting and exponential backoff on 429/5xx/network errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        rate_limiter.acquire()
        try:
            response = request_fn()
        except (httpx.HTTPError, OSError, TimeoutError, ConnectionError) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(_retry_delay_seconds(attempt))
            continue

        status_code = getattr(response, "status_code", 200)
        if status_code == 429 or 500 <= status_code < 600:
            headers = getattr(response, "headers", {}) or {}
            retry_after = headers.get("Retry-After") or headers.get("retry-after")
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Schwab API failed after {max_retries + 1} attempts with HTTP {status_code}"
                )
            time.sleep(_retry_delay_seconds(attempt, retry_after))
            continue

        if status_code >= 400:
            raise RuntimeError(
                f"Schwab API error HTTP {status_code} (response body omitted for safety)"
            )

        return response

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Unexpected retry loop termination")


def _clean_ohlcv_rth(df: pd.DataFrame) -> pd.DataFrame:
    """Drop invalid/NaT/corrupt OHLCV rows, deduplicate, sort, and filter to RTH."""
    cleaned = df.loc[df.index.notna()].dropna(
        subset=["open", "high", "low", "close", "volume"]
    )
    valid_mask = (
        (cleaned["open"] > 0)
        & (cleaned["high"] > 0)
        & (cleaned["low"] > 0)
        & (cleaned["close"] > 0)
        & (cleaned["volume"] >= 0)
        & (cleaned["high"] >= cleaned["low"])
        & (cleaned["high"] >= cleaned["open"])
        & (cleaned["high"] >= cleaned["close"])
        & (cleaned["low"] <= cleaned["open"])
        & (cleaned["low"] <= cleaned["close"])
    )
    cleaned = cleaned.loc[valid_mask].copy()
    cleaned = cleaned.loc[~cleaned.index.duplicated(keep="last")].sort_index()

    if cleaned.empty:
        return cleaned

    et_index = pd.DatetimeIndex(cleaned.index).tz_convert(ET_TZ)
    et_minutes = et_index.hour * 60 + et_index.minute
    rth_mask = (et_minutes >= 9 * 60 + 30) & (et_minutes <= 15 * 60 + 55)
    return cast(pd.DataFrame, cleaned.loc[rth_mask].copy())


def parse_and_clean_candles(candles: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Convert raw Schwab candle dicts into a left-labeled UTC RTH-filtered DataFrame."""
    if not candles:
        return pd.DataFrame(
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([], tz=UTC, name="timestamp"),
        )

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

    return _clean_ohlcv_rth(df)


def _empty_ohlcv_df() -> pd.DataFrame:
    """Return an empty UTC-indexed OHLCV DataFrame with canonical columns."""
    return pd.DataFrame(
        columns=["open", "high", "low", "close", "volume"],
        index=pd.DatetimeIndex([], tz=UTC, name="timestamp"),
    )


def load_existing_csv(csv_path: Path) -> pd.DataFrame:
    """Load and RTH-clean an existing UTC OHLCV CSV, returning empty if absent/corrupt."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return _empty_ohlcv_df()

    try:
        existing = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        return _empty_ohlcv_df()

    if existing.empty or not set(CSV_COLUMNS).issubset(existing.columns):
        return _empty_ohlcv_df()

    existing_ts = pd.to_datetime(
        existing["timestamp"], format="ISO8601", utc=True, errors="coerce"
    )
    existing_df = pd.DataFrame(
        {
            "open": np.asarray(pd.to_numeric(existing["open"], errors="coerce"), dtype=float),
            "high": np.asarray(pd.to_numeric(existing["high"], errors="coerce"), dtype=float),
            "low": np.asarray(pd.to_numeric(existing["low"], errors="coerce"), dtype=float),
            "close": np.asarray(pd.to_numeric(existing["close"], errors="coerce"), dtype=float),
            "volume": np.asarray(pd.to_numeric(existing["volume"], errors="coerce"), dtype=float),
        },
        index=pd.DatetimeIndex(existing_ts, name="timestamp"),
    )
    return _clean_ohlcv_rth(existing_df)


def merge_with_existing_csv(new_df: pd.DataFrame, csv_path: Path) -> pd.DataFrame:
    """Merge newly fetched bars with an existing UTC CSV, keeping older history."""
    cleaned_new = _clean_ohlcv_rth(new_df) if not new_df.empty else new_df
    existing_df = load_existing_csv(csv_path)
    if existing_df.empty:
        return cleaned_new
    if cleaned_new.empty:
        return existing_df

    combined = pd.concat([existing_df, cleaned_new])
    return _clean_ohlcv_rth(combined)


def _last_closed_rth_session_et(now_utc: datetime) -> tuple[datetime, datetime] | None:
    """Return ``(final_bar_et, session_close_et)`` when RTH is closed, or ``None`` if open."""
    now_et = now_utc.astimezone(ET_TZ)
    weekday = now_et.weekday()  # 0=Mon .. 6=Sun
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


def is_rth_data_up_to_date(
    existing_df: pd.DataFrame,
    csv_path: Path,
    now_utc: datetime | None = None,
) -> bool:
    """Return True when ``existing_df`` already covers the latest closed RTH session."""
    if existing_df.empty or not csv_path.exists():
        return False

    now = now_utc or datetime.now(UTC)
    last_closed = _last_closed_rth_session_et(now)
    if last_closed is None:
        return False

    final_bar_et, session_close_et = last_closed
    file_mtime_utc = datetime.fromtimestamp(csv_path.stat().st_mtime, tz=UTC)
    if file_mtime_utc < session_close_et.astimezone(UTC):
        return False

    latest_ts_et = cast(pd.Timestamp, pd.DatetimeIndex(existing_df.index).max()).tz_convert(
        ET_TZ
    )
    latest_dt_et = latest_ts_et.to_pydatetime()
    return latest_dt_et >= final_bar_et or latest_dt_et.date() == final_bar_et.date()


def plan_incremental_windows(
    existing_df: pd.DataFrame,
    csv_path: Path,
    lookback_days: int,
    *,
    no_merge: bool = False,
    skip_existing: bool = False,
    backfill: bool = False,
    now_utc: datetime | None = None,
) -> list[tuple[datetime, datetime]]:
    """Compute minimal ``(start_dt, end_dt)`` UTC windows needed without redownloading data."""
    now = now_utc or datetime.now(UTC)
    target_earliest = now - timedelta(days=lookback_days)

    if no_merge or existing_df.empty:
        return [(target_earliest, now)]

    if skip_existing:
        return []

    windows: list[tuple[datetime, datetime]] = []
    idx_utc = pd.DatetimeIndex(existing_df.index).tz_convert(UTC)
    latest_dt = cast(pd.Timestamp, idx_utc.max()).to_pydatetime()
    earliest_dt = cast(pd.Timestamp, idx_utc.min()).to_pydatetime()

    if not is_rth_data_up_to_date(existing_df, csv_path, now_utc=now) and latest_dt < now:
        windows.append((latest_dt, now))

    if backfill:
        backfill_end = earliest_dt - timedelta(milliseconds=1)
        if target_earliest < backfill_end - timedelta(days=1):
            windows.append((target_earliest, backfill_end))

    return windows


def format_validation_summary(symbol: str, df: pd.DataFrame) -> str:
    """Build a single-line RTH bar validation summary for ``symbol``."""
    if df.empty:
        return f"{symbol}: bars=0 sessions=0 range=N/A et_time=N/A avg_bars_per_day=0.0"

    et_idx = pd.DatetimeIndex(df.index).tz_convert(ET_TZ)
    et_dates = pd.Series(et_idx.date)
    sessions = int(et_dates.nunique())
    bar_count = len(df)
    start_date = str(et_dates.min())
    end_date = str(et_dates.max())
    et_times = et_idx.strftime("%H:%M")
    min_time = str(et_times.min())
    max_time = str(et_times.max())
    avg_bars = bar_count / sessions if sessions > 0 else 0.0
    return (
        f"{symbol}: bars={bar_count} sessions={sessions} "
        f"range={start_date}..{end_date} et_time={min_time}-{max_time} "
        f"avg_bars_per_day={avg_bars:.1f}"
    )


def save_ohlcv_csv(df: pd.DataFrame, csv_path: Path) -> None:
    """Persist cleaned OHLCV bars with uniform ``+00:00`` UTC timestamps."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    dt_idx = pd.DatetimeIndex(out.index)
    utc_idx = dt_idx.tz_convert(UTC) if dt_idx.tz is not None else dt_idx.tz_localize(UTC)
    out.insert(0, "timestamp", utc_idx.strftime("%Y-%m-%dT%H:%M:%S+00:00"))
    out[CSV_COLUMNS].to_csv(csv_path, index=False)


def download_symbol_5m(
    client: Any,
    symbol: str,
    lookback_days: int,
    rate_limiter: MonotonicRateLimiter,
    chunk_days: int = 30,
    *,
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
) -> pd.DataFrame:
    """Fetch 5-minute RTH candles backwards in 30-day chunks; stop on 2 empty chunks."""
    resolved_end = end_dt if end_dt is not None else datetime.now(UTC)
    earliest_dt = (
        start_dt if start_dt is not None else resolved_end - timedelta(days=lookback_days)
    )
    if earliest_dt >= resolved_end:
        return _empty_ohlcv_df()

    all_candles: list[dict[str, Any]] = []
    consecutive_empty = 0

    chunk_end = resolved_end
    while chunk_end > earliest_dt:
        chunk_start = max(earliest_dt, chunk_end - timedelta(days=chunk_days))
        resp = fetch_with_retry(
            lambda s=chunk_start, e=chunk_end: client.get_price_history_every_five_minutes(
                symbol,
                start_datetime=s,
                end_datetime=e,
                need_extended_hours_data=False,
                need_previous_close=False,
            ),
            rate_limiter=rate_limiter,
        )
        payload = resp.json() if hasattr(resp, "json") else {}
        candles = payload.get("candles") or []
        if not candles:
            consecutive_empty += 1
            if consecutive_empty >= 2:
                break
        else:
            consecutive_empty = 0
            all_candles.extend(candles)

        chunk_end = chunk_start - timedelta(milliseconds=1)

    return parse_and_clean_candles(all_candles)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Schwab 5-minute downloader."""
    parser = argparse.ArgumentParser(
        description="Download 5-minute RTH US Equities OHLCV data from Charles Schwab."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Ticker symbols to download (overrides --tickers-file).",
    )
    parser.add_argument(
        "--tickers-file",
        type=Path,
        default=Path("tickers.txt"),
        help="Path to newline-delimited ticker file (default: tickers.txt).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./data/ohlcv_5m"),
        help="Directory for <SYMBOL>_5m.csv files (default: ./data/ohlcv_5m).",
    )
    parser.add_argument(
        "--token-path",
        type=Path,
        default=Path("./schwab_token.json"),
        help="Path to Schwab OAuth token JSON (default: ./schwab_token.json).",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=270,
        help="Calendar days to walk backwards from today (default: 270).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip any ticker that already has a valid non-empty CSV without calling Schwab.",
    )
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="Also fetch older history earlier than existing CSV up to --lookback-days.",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Force full redownload over --lookback-days and overwrite existing CSVs.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for downloading Schwab 5-minute OHLCV candles incrementally."""
    args = parse_args(argv)
    tickers = load_tickers(args.tickers, args.tickers_file)
    client: Any | None = None
    rate_limiter = MonotonicRateLimiter(max_requests=100, period_seconds=60.0)

    for symbol in tickers:
        csv_path = args.out_dir / f"{symbol}_5m.csv"
        existing_df = _empty_ohlcv_df() if args.no_merge else load_existing_csv(csv_path)
        windows = plan_incremental_windows(
            existing_df=existing_df,
            csv_path=csv_path,
            lookback_days=args.lookback_days,
            no_merge=args.no_merge,
            skip_existing=args.skip_existing,
            backfill=args.backfill,
        )
        if not windows:
            status = "skipped (existing)" if args.skip_existing else "up-to-date (skipped)"
            print(f"{status} | {format_validation_summary(symbol, existing_df)}")
            continue

        if client is None:
            client = create_schwab_client(args.token_path)

        fetched_frames: list[pd.DataFrame] = []
        for win_start, win_end in windows:
            part_df = download_symbol_5m(
                client=client,
                symbol=symbol,
                lookback_days=args.lookback_days,
                rate_limiter=rate_limiter,
                start_dt=win_start,
                end_dt=win_end,
            )
            if not part_df.empty:
                fetched_frames.append(part_df)

        fresh_df = (
            _clean_ohlcv_rth(pd.concat(fetched_frames)) if fetched_frames else _empty_ohlcv_df()
        )
        if args.no_merge or existing_df.empty:
            final_df = fresh_df
            save_ohlcv_csv(final_df, csv_path)
        elif fresh_df.empty:
            final_df = existing_df
        else:
            final_df = _clean_ohlcv_rth(pd.concat([existing_df, fresh_df]))
            save_ohlcv_csv(final_df, csv_path)

        print(format_validation_summary(symbol, final_df))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
