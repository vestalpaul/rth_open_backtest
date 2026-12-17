"""Thin CLI entrypoint for Charles Schwab multi-timeframe OHLCV synchronization."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from rth_backtest.bar_store import ET_TZ, RthBarStore
from rth_backtest.schwab_sync import (
    NATIVE_SCHWAB_TIMEFRAMES,
    Clock,
    FakeMarketDataAdapter,
    MonotonicRateLimiter,
    OhlcvSync,
    PriceHistoryPort,
    SchwabMarketDataAdapter,
    SyncConfig,
    create_schwab_client,
    load_schwab_credentials,
    load_tickers,
    parse_candles_to_df,
)

__all__ = [
    "ET_TZ",
    "Clock",
    "FakeMarketDataAdapter",
    "MonotonicRateLimiter",
    "OhlcvSync",
    "PriceHistoryPort",
    "RthBarStore",
    "SchwabMarketDataAdapter",
    "SyncConfig",
    "create_schwab_client",
    "load_schwab_credentials",
    "load_tickers",
    "main",
    "parse_args",
    "parse_candles_to_df",
]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Schwab multi-timeframe downloader."""
    parser = argparse.ArgumentParser(
        description="Download RTH / extended-hours US Equities OHLCV data from Charles Schwab."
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
        help="Directory for <SYMBOL>_<TF>.csv files (default: ./data/ohlcv_5m).",
    )
    parser.add_argument(
        "--token-path",
        type=Path,
        default=Path("./schwab_token.json"),
        help="Path to Schwab OAuth token JSON (default: ./schwab_token.json).",
    )
    parser.add_argument(
        "--timeframe",
        choices=list(NATIVE_SCHWAB_TIMEFRAMES),
        default="5m",
        help="Candle timeframe to download (default: 5m).",
    )
    parser.add_argument(
        "--extended-hours",
        action="store_true",
        help="Include extended/overnight hours instead of filtering strictly to RTH.",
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


def main(
    argv: Sequence[str] | None = None,
    *,
    port: PriceHistoryPort | None = None,
    clock: Clock | None = None,
) -> int:
    """CLI entrypoint for downloading Schwab OHLCV candles incrementally."""
    args = parse_args(argv)
    tickers = load_tickers(args.tickers, args.tickers_file)

    store = RthBarStore(
        args.out_dir,
        timeframe=args.timeframe,
        rth_only=not args.extended_hours,
    )
    cfg = SyncConfig(
        timeframe=args.timeframe,
        lookback_days=args.lookback_days,
        include_extended_hours=args.extended_hours,
        no_merge=args.no_merge,
        skip_existing=args.skip_existing,
        backfill=args.backfill,
    )
    adapter = port if port is not None else SchwabMarketDataAdapter(token_path=args.token_path)
    sync = OhlcvSync(port=adapter, store=store, config=cfg, clock=clock)

    for result in sync.sync_symbols(tickers):
        if result.status == "skipped_existing":
            print(f"skipped (existing) | {result.summary}")
        elif result.status == "up_to_date":
            print(f"up-to-date (skipped) | {result.summary}")
        else:
            print(result.summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
