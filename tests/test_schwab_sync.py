"""Interface-level tests for ``rth_backtest.schwab_sync`` (zero global monkeypatches)."""

from __future__ import annotations

import os
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import pandas as pd
import pytest

import download_schwab_5m as cli
from rth_backtest.bar_store import ET_TZ, RthBarStore
from rth_backtest.schwab_sync import (
    FakeMarketDataAdapter,
    MonotonicRateLimiter,
    OhlcvSync,
    PriceHistoryError,
    SchwabMarketDataAdapter,
    SyncConfig,
    create_schwab_client,
    load_schwab_credentials,
    parse_candles_to_df,
)


class FakeClock:
    """Deterministic injectable clock for testing rate limiting, retries, and sync windows."""

    def __init__(self, now: datetime, mono: float = 100.0) -> None:
        self._now = now
        self._mono = mono
        self.sleeps: list[float] = []

    def now_utc(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._mono

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        self._mono += float(seconds) + 0.01


def _make_candle(dt_et: datetime, close: float = 100.5) -> dict[str, Any]:
    return {
        "datetime": int(dt_et.astimezone(UTC).timestamp() * 1000),
        "open": 100.0,
        "high": max(101.0, close),
        "low": min(99.5, close),
        "close": close,
        "volume": 10_000,
    }


def test_dead_merge_helper_removed_and_credentials_safety(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Dead merge_with_existing_csv is removed; credentials validate and never leak secrets."""
    assert not hasattr(cli, "merge_with_existing_csv")

    with pytest.raises(OSError, match="SCHWAB_API_KEY"):
        load_schwab_credentials(env={}, load_env_file=False)

    sentinel_client = object()
    token_path = tmp_path / "missing_token.json"
    client = create_schwab_client(
        token_path,
        env={
            "SCHWAB_API_KEY": "KEY_SHOULD_NOT_PRINT",
            "SCHWAB_APP_SECRET": "SECRET_SHOULD_NOT_PRINT",
        },
        load_env_file=False,
        client_builder=lambda **kwargs: sentinel_client,
    )
    assert client is sentinel_client
    captured = capsys.readouterr().out
    assert "rotates the Schwab refresh token" in captured
    assert "KEY_SHOULD_NOT_PRINT" not in captured
    assert "SECRET_SHOULD_NOT_PRINT" not in captured


def test_rate_limiter_retries_and_4xx_secret_redaction(tmp_path: Path) -> None:
    """Sliding-window 100/min throttle, 429/network retries, and 4xx safety via FakeClock."""
    now = datetime(2025, 6, 11, 17, 0, tzinfo=ET_TZ).astimezone(UTC)
    clock = FakeClock(now=now, mono=100.0)

    tight = MonotonicRateLimiter(max_requests=2, period_seconds=10.0, clock=clock)
    tight.acquire()
    tight.acquire()
    tight.acquire()
    assert clock.sleeps == [pytest.approx(10.0)]

    # 401 secret redaction via SchwabMarketDataAdapter response handling
    class _StubResp:
        def __init__(self, status_code: int, text: str = "", headers: dict[str, str] | None = None):
            self.status_code = status_code
            self.text = text
            self.headers = headers or {}

        def json(self) -> dict[str, Any]:
            return {"candles": []}

    class _StubClient:
        def __init__(self, resp: Any) -> None:
            self._resp = resp

        def get_price_history_every_five_minutes(self, *_args: Any, **_kwargs: Any) -> Any:
            return self._resp

    adapter_401 = SchwabMarketDataAdapter(
        token_path=tmp_path / "tok.json",
        client_factory=lambda _p: _StubClient(
            _StubResp(401, text='{"bearer":"SUPER_SECRET_TOKEN_XYZ"}')
        ),
    )
    assert adapter_401.client_initialized is False
    with pytest.raises(PriceHistoryError) as exc_info:
        adapter_401.fetch_candles("NVDA", now - timedelta(days=1), now)
    assert "HTTP 401" in str(exc_info.value)
    assert "SUPER_SECRET_TOKEN_XYZ" not in str(exc_info.value)
    assert adapter_401.client_initialized is True

    # Bounded 429 retries + transient network retry recovery through OhlcvSync
    retry_clock = FakeClock(now=now, mono=0.0)
    store = RthBarStore(tmp_path / "data_429", timeframe="5m")
    always_429 = FakeMarketDataAdapter(
        scripted_outcomes=[
            PriceHistoryError("429", status_code=429, retry_after="1", retryable=True),
            PriceHistoryError("429", status_code=429, retry_after="1", retryable=True),
            PriceHistoryError("429", status_code=429, retry_after="1", retryable=True),
        ]
    )
    sync_429 = OhlcvSync(
        port=always_429,
        store=store,
        config=SyncConfig(lookback_days=5, max_retries=2),
        clock=retry_clock,
    )
    with pytest.raises(RuntimeError, match="HTTP 429"):
        sync_429.sync_symbol("NVDA")
    assert len(always_429.calls) == 3

    flaky_adapter = FakeMarketDataAdapter(
        scripted_outcomes=[
            httpx.ConnectError("transient"),
            [_make_candle(datetime(2025, 6, 11, 9, 30, tzinfo=ET_TZ))],
        ]
    )
    sync_ok = OhlcvSync(
        port=flaky_adapter,
        store=store,
        config=SyncConfig(lookback_days=5, max_retries=2),
        clock=FakeClock(now=now),
    )
    res = sync_ok.sync_symbol("NVDA")
    assert res.status == "synced"
    assert res.bars == 1
    assert len(flaky_adapter.calls) == 2


def test_parse_candles_rth_vs_extended_hours() -> None:
    """parse_candles_to_df enforces RTH by default and preserves extended hours when toggled."""
    candles = [
        _make_candle(datetime(2025, 6, 2, 9, 25, tzinfo=ET_TZ)),
        _make_candle(datetime(2025, 6, 2, 9, 30, tzinfo=ET_TZ)),
        _make_candle(datetime(2025, 6, 2, 16, 0, tzinfo=ET_TZ)),
    ]
    rth = parse_candles_to_df(candles, timeframe="5m", rth_only=True)
    assert len(rth) == 1
    first_et = cast(pd.Timestamp, pd.DatetimeIndex(rth.index).tz_convert(ET_TZ)[0])
    assert first_et.to_pydatetime().time() == time(9, 30)

    ext = parse_candles_to_df(candles, timeframe="5m", rth_only=False)
    assert len(ext) == 3


def test_incremental_sync_zero_oauth_calls_backfill_and_2_empty_cutoff(tmp_path: Path) -> None:
    """Up-to-date skip makes 0 OAuth/API calls; tail/backfill/cutoff/CLI all work cleanly."""
    out_dir = tmp_path / "ohlcv"
    store = RthBarStore(out_dir, timeframe="5m")

    fri_close = datetime(2025, 6, 6, 15, 55, tzinfo=ET_TZ).astimezone(UTC)
    mon_open = datetime(2025, 6, 2, 9, 30, tzinfo=ET_TZ).astimezone(UTC)
    existing_df = pd.DataFrame(
        {
            "open": [100.0, 105.0],
            "high": [101.0, 106.0],
            "low": [99.0, 104.0],
            "close": [100.5, 105.5],
            "volume": [10_000.0, 12_000.0],
        },
        index=pd.DatetimeIndex([mon_open, fri_close], name="timestamp"),
    )
    csv_path = store.save_symbol("NVDA", existing_df)

    # Set mtime to Friday 17:00 ET (after 16:00 ET close) and test on Sunday 2025-06-08.
    fri_after_close = datetime(2025, 6, 6, 17, 0, tzinfo=ET_TZ).astimezone(UTC)
    os.utime(csv_path, (fri_after_close.timestamp(), fri_after_close.timestamp()))
    sunday_now = datetime(2025, 6, 8, 18, 0, tzinfo=ET_TZ).astimezone(UTC)

    oauth_inits = 0

    def _counting_client_factory(_p: Path) -> Any:
        nonlocal oauth_inits
        oauth_inits += 1
        return object()

    lazy_adapter = SchwabMarketDataAdapter(
        token_path=tmp_path / "never_opened.json",
        client_factory=_counting_client_factory,
    )
    sync_sunday = OhlcvSync(
        port=lazy_adapter,
        store=store,
        config=SyncConfig(lookback_days=270),
        clock=FakeClock(sunday_now),
    )
    sun_res = sync_sunday.sync_symbol("NVDA")
    assert sun_res.status == "up_to_date"
    assert sun_res.windows_fetched == 0
    assert oauth_inits == 0  # Zero OAuth calls when up to date!

    # Half-day saved after close -> up-to-date; mid-session mtime -> stale.
    half_path = store.save_symbol(
        "HALF",
        pd.DataFrame(
            {"open": [50.0], "high": [51.0], "low": [49.0], "close": [50.5], "volume": [5_000.0]},
            index=pd.DatetimeIndex(
                [datetime(2025, 6, 6, 12, 55, tzinfo=ET_TZ).astimezone(UTC)], name="timestamp"
            ),
        ),
    )
    os.utime(half_path, (fri_after_close.timestamp(), fri_after_close.timestamp()))
    half_loaded = store.load_symbol("HALF")
    assert sync_sunday.is_up_to_date("HALF", half_loaded) is True

    mid_session = datetime(2025, 6, 6, 11, 0, tzinfo=ET_TZ).astimezone(UTC)
    os.utime(half_path, (mid_session.timestamp(), mid_session.timestamp()))
    assert sync_sunday.is_up_to_date("HALF", half_loaded) is False

    # Wednesday 2025-06-11: tail-only, skip_existing, and backfill plans
    wed_now = datetime(2025, 6, 11, 17, 0, tzinfo=ET_TZ).astimezone(UTC)
    sync_wed = OhlcvSync(
        port=FakeMarketDataAdapter(),
        store=store,
        config=SyncConfig(lookback_days=270),
        clock=FakeClock(wed_now),
    )
    loaded_nvda = store.load_symbol("NVDA")
    assert sync_wed.plan_windows("NVDA", loaded_nvda) == [(fri_close, wed_now)]

    sync_skip = OhlcvSync(
        port=FakeMarketDataAdapter(),
        store=store,
        config=SyncConfig(lookback_days=270, skip_existing=True),
        clock=FakeClock(wed_now),
    )
    assert sync_skip.plan_windows("NVDA", loaded_nvda) == []

    sync_bf = OhlcvSync(
        port=FakeMarketDataAdapter(),
        store=store,
        config=SyncConfig(lookback_days=270, backfill=True),
        clock=FakeClock(wed_now),
    )
    bf_windows = sync_bf.plan_windows("NVDA", loaded_nvda)
    assert bf_windows == [
        (fri_close, wed_now),
        (wed_now - timedelta(days=270), mon_open - timedelta(milliseconds=1)),
    ]

    # CLI end-to-end with FakeMarketDataAdapter & FakeClock (0 monkeypatches)
    wed_bar_dt = datetime(2025, 6, 11, 15, 55, tzinfo=ET_TZ)
    fake_port = FakeMarketDataAdapter(candles_by_symbol={"NVDA": [_make_candle(wed_bar_dt, 110.5)]})
    assert (
        cli.main(
            ["--tickers", "NVDA", "--out-dir", str(out_dir), "--skip-existing"],
            port=fake_port,
            clock=FakeClock(wed_now),
        )
        == 0
    )
    assert fake_port.calls == []

    assert (
        cli.main(
            ["--tickers", "NVDA", "--out-dir", str(out_dir)],
            port=fake_port,
            clock=FakeClock(wed_now),
        )
        == 0
    )
    assert len(fake_port.calls) == 1
    assert fake_port.calls[0].start_dt == fri_close
    assert fake_port.calls[0].end_dt == wed_now
    assert fake_port.calls[0].timeframe == "5m"
    assert fake_port.calls[0].include_extended_hours is False

    merged = store.load_symbol("NVDA")
    assert len(merged) == 3
    assert pd.DatetimeIndex(merged.index).min() == pd.Timestamp(mon_open)
    assert pd.DatetimeIndex(merged.index).max() == pd.Timestamp(wed_bar_dt.astimezone(UTC))

    # 2-empty-chunk early cutoff on a 270-day lookback (9 chunks max -> stops after 2 empties)
    cutoff_port = FakeMarketDataAdapter()
    cutoff_sync = OhlcvSync(
        port=cutoff_port,
        store=RthBarStore(tmp_path / "cutoff", timeframe="5m"),
        config=SyncConfig(lookback_days=270, empty_chunk_cutoff=2),
        clock=FakeClock(wed_now),
    )
    cutoff_sync.sync_symbol("DEAD")
    assert len(cutoff_port.calls) == 2

    # Multi-timeframe + extended-hours CLI forwarding
    ext_port = FakeMarketDataAdapter()
    assert (
        cli.main(
            [
                "--tickers",
                "SPY",
                "--out-dir",
                str(tmp_path / "ext_15m"),
                "--timeframe",
                "15m",
                "--extended-hours",
                "--lookback-days",
                "30",
            ],
            port=ext_port,
            clock=FakeClock(wed_now),
        )
        == 0
    )
    assert len(ext_port.calls) == 1
    assert ext_port.calls[0].timeframe == "15m"
    assert ext_port.calls[0].include_extended_hours is True


def test_client_init_oserror_fails_fast_and_sync_validates_store_config(tmp_path: Path) -> None:
    """Missing credentials / client-init OSError never retries; OhlcvSync rejects mismatches."""
    now = datetime(2025, 6, 11, 17, 0, tzinfo=ET_TZ).astimezone(UTC)
    clock = FakeClock(now=now, mono=0.0)
    factory_calls = 0

    def _failing_factory(_p: Path) -> Any:
        nonlocal factory_calls
        factory_calls += 1
        return create_schwab_client(tmp_path / "tok.json", env={}, load_env_file=False)

    adapter = SchwabMarketDataAdapter(
        token_path=tmp_path / "tok.json",
        client_factory=_failing_factory,
    )
    store = RthBarStore(tmp_path / "fast_fail", timeframe="5m", rth_only=True)
    sync = OhlcvSync(
        port=adapter,
        store=store,
        config=SyncConfig(timeframe="5m", lookback_days=5, max_retries=4),
        clock=clock,
    )
    with pytest.raises(PriceHistoryError, match="SCHWAB_API_KEY"):
        sync.sync_symbol("NVDA")
    assert factory_calls == 1
    assert clock.sleeps == []

    # Direct OSError from a port (e.g., unreadable token file) is also non-retryable.
    oserror_port = FakeMarketDataAdapter(scripted_outcomes=[OSError("token file unreadable")])
    clock_os = FakeClock(now=now, mono=0.0)
    sync_os = OhlcvSync(
        port=oserror_port,
        store=store,
        config=SyncConfig(timeframe="5m", lookback_days=5, max_retries=4),
        clock=clock_os,
    )
    with pytest.raises(OSError, match="token file unreadable"):
        sync_os.sync_symbol("NVDA")
    assert len(oserror_port.calls) == 1
    assert clock_os.sleeps == []

    # OhlcvSync.__init__ rejects mismatched timeframe or extended-hours mode.
    with pytest.raises(ValueError, match="timeframe"):
        OhlcvSync(
            port=FakeMarketDataAdapter(),
            store=store,
            config=SyncConfig(timeframe="15m"),
        )
    with pytest.raises(ValueError, match="include_extended_hours"):
        OhlcvSync(
            port=FakeMarketDataAdapter(),
            store=store,
            config=SyncConfig(timeframe="5m", include_extended_hours=True),
        )


def test_schwab_sync_preserves_signed_tick_and_rejects_inverted_or_equity_negatives(
    tmp_path: Path,
) -> None:
    """OhlcvSync preserves negative $TICK candles while rejecting inverted bars & <=0 equities."""
    t0 = datetime(2025, 6, 10, 9, 30, tzinfo=ET_TZ)
    t1 = datetime(2025, 6, 10, 9, 35, tzinfo=ET_TZ)
    t2 = datetime(2025, 6, 10, 9, 40, tzinfo=ET_TZ)
    t3 = datetime(2025, 6, 11, 9, 30, tzinfo=ET_TZ)

    def _candle(dt: datetime, o: float, h: float, lo: float, c: float) -> dict[str, Any]:
        return {
            "datetime": int(dt.astimezone(UTC).timestamp() * 1000),
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "volume": 0,
        }

    tick_candles = [
        _candle(t0, -1200.0, -400.0, -1250.0, -600.0),
        _candle(t1, 0.0, 800.0, -100.0, 450.0),
        _candle(t2, -100.0, -200.0, 50.0, -150.0),  # inverted high < low -> must drop
    ]
    spy_candles = [_candle(t0, -10.0, -5.0, -12.0, -8.0)]

    port = FakeMarketDataAdapter(candles_by_symbol={"$TICK": tick_candles, "SPY": spy_candles})
    store = RthBarStore(tmp_path / "sync_signed", timeframe="5m", rth_only=True)
    tuesday_close = datetime(2025, 6, 10, 17, 0, tzinfo=ET_TZ).astimezone(UTC)
    sync = OhlcvSync(
        port=port,
        store=store,
        config=SyncConfig(timeframe="5m", lookback_days=5),
        clock=FakeClock(tuesday_close),
    )

    res_tick = sync.sync_symbol("$TICK")
    assert res_tick.status == "synced"
    assert res_tick.bars == 2
    loaded_tick = store.load_symbol("$TICK")
    assert float(loaded_tick["open"].iloc[0]) == -1200.0
    assert float(loaded_tick["open"].iloc[1]) == 0.0

    # Incremental merge on Wednesday preserves prior negative bars and adds new negative bar.
    port2 = FakeMarketDataAdapter(
        candles_by_symbol={"$TICK": [_candle(t3, -500.0, 200.0, -750.0, 100.0)]}
    )
    wed_close = datetime(2025, 6, 11, 17, 0, tzinfo=ET_TZ).astimezone(UTC)
    sync2 = OhlcvSync(
        port=port2,
        store=store,
        config=SyncConfig(timeframe="5m", lookback_days=5),
        clock=FakeClock(wed_close),
    )
    res_tick2 = sync2.sync_symbol("$TICK")
    assert res_tick2.bars == 3
    assert float(store.load_symbol("$TICK")["low"].iloc[2]) == -750.0

    # Equity symbol SPY still rejects <= 0 candles.
    res_spy = sync.sync_symbol("SPY")
    assert res_spy.bars == 0
    assert store.load_symbol("SPY").empty
