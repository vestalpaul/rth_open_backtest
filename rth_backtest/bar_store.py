"""Canonical OHLCV bar normalization, integrity validation, causal resampling, and CSV store."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from collections.abc import Sequence
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from rth_backtest._rust_bridge import RustCoreModuleProtocol, get_rust_core

ET_TZ = ZoneInfo("America/New_York")

Timeframe = Literal["1m", "5m", "15m", "30m", "1h", "1d"]
SUPPORTED_TIMEFRAMES: tuple[Timeframe, ...] = ("1m", "5m", "15m", "30m", "1h", "1d")

INTRADAY_TIMEFRAME_MINUTES: dict[str, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
}

# Last valid left-labeled RTH bar start minute-of-day in America/New_York.
# 1h includes the 15:30 stub bar covering 15:30-16:00 ET.
RTH_LAST_BAR_MINUTE_ET: dict[str, int] = {
    "1m": 15 * 60 + 59,
    "5m": 15 * 60 + 55,
    "15m": 15 * 60 + 45,
    "30m": 15 * 60 + 30,
    "1h": 15 * 60 + 30,
}

_TIMEFRAME_RANK_MINUTES: dict[str, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "1d": 1440,
}

OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
CSV_COLUMNS: list[str] = ["timestamp", "open", "high", "low", "close", "volume"]
SIGNED_INTERNAL_SYMBOLS: frozenset[str] = frozenset(
    {"$TICK", "$TICK_BC", "$ADD", "$VOLD", "NYSE_TICK"}
)
_OHLCV_MMAP_SCHEMA_VERSION = 1


def _validate_safe_symbol(symbol: str) -> str:
    """Validate and normalize a ticker symbol, rejecting path-traversal sequences."""
    clean_sym = symbol.strip().upper()
    if (
        not clean_sym
        or clean_sym in {".", ".."}
        or ".." in clean_sym
        or any(ch in {"/", "\\", ":", "\x00"} for ch in clean_sym)
        or Path(clean_sym).name != clean_sym
    ):
        raise ValueError(f"Invalid ticker symbol '{symbol}'")
    return clean_sym


def _reconstruct_ohlcv_df(
    ts_arr: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    vols: np.ndarray,
    *,
    tz: tzinfo,
) -> pd.DataFrame:
    """Build a canonical OHLCV DataFrame matching Pandas 3.1.2 timestamp resolution."""
    if len(ts_arr) == 0:
        return empty_ohlcv_df(tz=tz)
    if bool(np.all(ts_arr % 1000 == 0)):
        idx = pd.DatetimeIndex(
            pd.to_datetime(ts_arr // 1000, unit="us", utc=True),
            name="timestamp",
        ).tz_convert(tz)
    else:
        idx = pd.DatetimeIndex(
            pd.to_datetime(ts_arr, unit="ns", utc=True),
            name="timestamp",
        ).tz_convert(tz)
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        },
        index=idx,
    )


def _df_to_ohlcv_arrays(
    cleaned_utc: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract contiguous UTC int64-ns and float64 OHLCV arrays from a cleaned DataFrame."""
    if cleaned_utc.empty:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f, empty_f, empty_f, empty_f
    ts_arr = np.ascontiguousarray(
        pd.DatetimeIndex(cleaned_utc.index).tz_convert(UTC).as_unit("ns").asi8,
        dtype=np.int64,
    )
    opens = np.ascontiguousarray(cleaned_utc["open"].to_numpy(dtype=np.float64))
    highs = np.ascontiguousarray(cleaned_utc["high"].to_numpy(dtype=np.float64))
    lows = np.ascontiguousarray(cleaned_utc["low"].to_numpy(dtype=np.float64))
    closes = np.ascontiguousarray(cleaned_utc["close"].to_numpy(dtype=np.float64))
    vols = np.ascontiguousarray(cleaned_utc["volume"].to_numpy(dtype=np.float64))
    return ts_arr, opens, highs, lows, closes, vols


def is_signed_internal_symbol(symbol: str) -> bool:
    """Return True when ``symbol`` is a signed market breadth internal (values may be <= 0)."""
    return symbol.strip().upper() in SIGNED_INTERNAL_SYMBOLS


def is_market_internal_symbol(symbol: str) -> bool:
    """Return True when ``symbol`` is a market internal or index sidecar (e.g. ``$VIX``)."""
    return symbol.strip().startswith("$") or is_signed_internal_symbol(symbol)


def resolve_symbol_list(
    tickers: Sequence[str] | None,
    tickers_file: Path | None,
) -> list[str] | None:
    """Resolve an explicit ticker list from CLI args or a newline-delimited ticker file."""
    if tickers is not None:
        resolved = list(
            dict.fromkeys(
                t.lstrip("\ufeff").strip().upper()
                for t in tickers
                if t.lstrip("\ufeff").strip()
            )
        )
        if not resolved:
            raise ValueError("tickers must contain at least one non-empty symbol")
        return resolved

    if tickers_file is not None:
        path = Path(tickers_file)
        if not path.is_file():
            raise FileNotFoundError(f"Tickers file not found: {path}")
        symbols: list[str] = []
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            cleaned = raw_line.split("#", 1)[0].lstrip("\ufeff").strip().upper()
            if cleaned:
                symbols.append(cleaned)
        deduped = list(dict.fromkeys(symbols))
        if not deduped:
            raise ValueError(f"No valid ticker symbols found in {path}")
        return deduped

    return None


def validate_timeframe(timeframe: str) -> Timeframe:
    """Validate and narrow a timeframe string to a supported RTH/daily timeframe."""
    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe '{timeframe}'. Supported: {', '.join(SUPPORTED_TIMEFRAMES)}"
        )
    return cast(Timeframe, timeframe)


def bar_timedelta(timeframe: Timeframe) -> pd.Timedelta:
    """Return the bar duration as a ``pandas.Timedelta``."""
    tf = validate_timeframe(timeframe)
    if tf == "1d":
        return cast(pd.Timedelta, pd.Timedelta(days=1))
    return cast(pd.Timedelta, pd.Timedelta(minutes=INTRADAY_TIMEFRAME_MINUTES[tf]))


def empty_ohlcv_df(*, tz: tzinfo = UTC) -> pd.DataFrame:
    """Return an empty timezone-aware OHLCV DataFrame with canonical columns."""
    return pd.DataFrame(
        columns=list(OHLCV_COLUMNS),
        index=pd.DatetimeIndex([], tz=tz, name="timestamp"),
    )


def _extract_datetime_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Normalize a DataFrame's ``timestamp`` column or index to a UTC DatetimeIndex."""
    if "timestamp" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        ts = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True, errors="coerce")
        if bool(ts.isna().all()) and not bool(df["timestamp"].isna().all()):
            ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        return pd.DatetimeIndex(ts, name="timestamp")

    if isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
    else:
        idx = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True, errors="coerce"))

    idx = idx.tz_localize(UTC) if idx.tz is None else idx.tz_convert(UTC)
    idx.name = "timestamp"
    return idx


def clean_ohlcv_bars(
    df: pd.DataFrame,
    *,
    timeframe: Timeframe = "5m",
    rth_only: bool = True,
    tz: tzinfo = UTC,
    allow_non_positive_prices: bool = False,
) -> pd.DataFrame:
    """Normalize timestamps, enforce strict OHLCV integrity, deduplicate, sort, and filter."""
    tf = validate_timeframe(timeframe)
    if df.empty or not set(OHLCV_COLUMNS).issubset(df.columns):
        return empty_ohlcv_df(tz=tz)

    idx_utc = _extract_datetime_index(df)
    cleaned = pd.DataFrame(
        {
            col: np.asarray(pd.to_numeric(df[col], errors="coerce"), dtype=float)
            for col in OHLCV_COLUMNS
        },
        index=idx_utc,
    )
    cleaned = cleaned.loc[cleaned.index.notna()].dropna(subset=list(OHLCV_COLUMNS))
    if cleaned.empty:
        return empty_ohlcv_df(tz=tz)

    open_arr = cleaned["open"].to_numpy(dtype=float)
    high_arr = cleaned["high"].to_numpy(dtype=float)
    low_arr = cleaned["low"].to_numpy(dtype=float)
    close_arr = cleaned["close"].to_numpy(dtype=float)
    vol_arr = cleaned["volume"].to_numpy(dtype=float)
    finite_mask = (
        np.isfinite(open_arr)
        & np.isfinite(high_arr)
        & np.isfinite(low_arr)
        & np.isfinite(close_arr)
        & np.isfinite(vol_arr)
    )
    price_mask = (
        finite_mask
        if allow_non_positive_prices
        else (
            finite_mask
            & (open_arr > 0.0)
            & (high_arr > 0.0)
            & (low_arr > 0.0)
            & (close_arr > 0.0)
        )
    )
    valid_mask = (
        price_mask
        & (vol_arr >= 0.0)
        & (high_arr >= low_arr)
        & (high_arr >= open_arr)
        & (high_arr >= close_arr)
        & (low_arr <= open_arr)
        & (low_arr <= close_arr)
    )
    cleaned = cast(pd.DataFrame, cleaned.loc[valid_mask].copy())
    if cleaned.empty:
        return empty_ohlcv_df(tz=tz)

    cleaned = cast(pd.DataFrame, cleaned.loc[~cleaned.index.duplicated(keep="last")].sort_index())

    if rth_only and tf != "1d":
        et_idx = pd.DatetimeIndex(cleaned.index).tz_convert(ET_TZ)
        et_minutes = et_idx.hour * 60 + et_idx.minute
        last_min = RTH_LAST_BAR_MINUTE_ET[tf]
        rth_mask = (et_minutes >= 9 * 60 + 30) & (et_minutes <= last_min)
        cleaned = cast(pd.DataFrame, cleaned.loc[rth_mask].copy())
        if cleaned.empty:
            return empty_ohlcv_df(tz=tz)

    out_idx = pd.DatetimeIndex(cleaned.index).tz_convert(tz)
    out_idx.name = "timestamp"
    cleaned.index = out_idx
    return cleaned


def resample_ohlcv(
    df: pd.DataFrame,
    source_tf: Timeframe,
    target_tf: Timeframe,
    *,
    rth_only: bool = True,
    allow_non_positive_prices: bool = False,
) -> pd.DataFrame:
    """Deterministically and causally resample OHLCV bars to a coarser timeframe."""
    src = validate_timeframe(source_tf)
    tgt = validate_timeframe(target_tf)

    src_rank = _TIMEFRAME_RANK_MINUTES[src]
    tgt_rank = _TIMEFRAME_RANK_MINUTES[tgt]
    if tgt_rank < src_rank:
        raise ValueError(f"Cannot downsample from coarser '{src}' to finer '{tgt}'")
    if tgt != "1d" and tgt_rank % src_rank != 0:
        raise ValueError(f"Target timeframe '{tgt}' must be an integer multiple of '{src}'")

    out_tz: tzinfo = UTC
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        out_tz = df.index.tz

    if src == tgt:
        return clean_ohlcv_bars(
            df,
            timeframe=tgt,
            rth_only=rth_only,
            tz=out_tz,
            allow_non_positive_prices=allow_non_positive_prices,
        )

    cleaned_et = clean_ohlcv_bars(
        df,
        timeframe=src,
        rth_only=rth_only,
        tz=ET_TZ,
        allow_non_positive_prices=allow_non_positive_prices,
    )
    if cleaned_et.empty:
        return empty_ohlcv_df(tz=out_tz)

    et_idx = pd.DatetimeIndex(cleaned_et.index)
    session_dates = et_idx.strftime("%Y-%m-%d")

    if tgt == "1d":
        grouped = cleaned_et.groupby(session_dates, sort=True).agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        anchor_time = "09:30:00" if rth_only else "00:00:00"
        daily_idx = pd.DatetimeIndex(
            [pd.Timestamp(f"{d} {anchor_time}", tz=ET_TZ) for d in grouped.index],
            name="timestamp",
        )
        grouped.index = daily_idx
        return clean_ohlcv_bars(
            grouped,
            timeframe="1d",
            rth_only=rth_only,
            tz=out_tz,
            allow_non_positive_prices=allow_non_positive_prices,
        )

    target_minutes = INTRADAY_TIMEFRAME_MINUTES[tgt]
    freq = f"{target_minutes}min"

    session_frames: list[pd.DataFrame] = []
    for s_date, sess_df in cleaned_et.groupby(session_dates, sort=True):
        origin: pd.Timestamp | Literal["start_day"]
        if rth_only:
            origin = cast(pd.Timestamp, pd.Timestamp(f"{s_date} 09:30:00", tz=ET_TZ))
        else:
            origin = "start_day"
        agg_df = cast(
            pd.DataFrame,
            sess_df.resample(freq, origin=origin, label="left", closed="left").agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
            ),
        )
        resampled = agg_df.dropna(subset=["open", "high", "low", "close"])
        if not resampled.empty:
            session_frames.append(resampled)

    if not session_frames:
        return empty_ohlcv_df(tz=out_tz)

    combined = pd.concat(session_frames).sort_index()
    return clean_ohlcv_bars(
        combined,
        timeframe=tgt,
        rth_only=rth_only,
        tz=out_tz,
        allow_non_positive_prices=allow_non_positive_prices,
    )


def format_validation_summary(symbol: str, df: pd.DataFrame) -> str:
    """Build a single-line bar validation summary for ``symbol``."""
    if df.empty:
        return f"{symbol}: bars=0 sessions=0 range=N/A et_time=N/A avg_bars_per_day=0.0"

    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize(UTC)
    et_idx = idx.tz_convert(ET_TZ)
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


class RthBarStore:
    """Canonical multi-timeframe CSV store with integrity validation and resampling."""

    def __init__(
        self,
        data_dir: Path,
        timeframe: Timeframe = "5m",
        *,
        rth_only: bool = True,
        enable_mmap_cache: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.timeframe: Timeframe = validate_timeframe(timeframe)
        self.rth_only = rth_only
        self.enable_mmap_cache = bool(enable_mmap_cache)

    def symbol_path(self, symbol: str, *, timeframe: Timeframe | None = None) -> Path:
        """Return canonical ``<SYMBOL>_<TF>.csv`` path inside ``data_dir``."""
        tf = validate_timeframe(timeframe) if timeframe is not None else self.timeframe
        clean_sym = _validate_safe_symbol(symbol)
        return self.data_dir / f"{clean_sym}_{tf}.csv"

    def _mmap_cache_root(self) -> Path:
        return self.data_dir / ".ohlcv_mmap_cache"

    def _mmap_cache_dir(self, symbol: str, timeframe: Timeframe) -> Path:
        safe_sym = _validate_safe_symbol(symbol)
        tf = validate_timeframe(timeframe)
        root = self._mmap_cache_root().resolve()
        cache_dir = (root / f"{safe_sym}_{tf}").resolve()
        try:
            cache_dir.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Resolved cache directory escapes cache root for '{symbol}'"
            ) from exc
        return cache_dir

    def _write_mmap_bundle(
        self,
        core: RustCoreModuleProtocol,
        cache_dir: Path,
        csv_stat: os.stat_result,
        tf: Timeframe,
        allow_non_positive: bool,
        ts_arr: np.ndarray,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        vols: np.ndarray,
    ) -> None:
        """Atomically write an OHLCV `.npy` sidecar bundle, rotating on Windows mmap locks."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        use_rev_subdir = False
        existing_entries = list(cache_dir.iterdir())
        if existing_entries:
            for entry in existing_entries:
                if entry.is_file() and entry.suffix == ".npy":
                    try:
                        entry.unlink()
                    except OSError:
                        use_rev_subdir = True
                elif entry.is_dir() and entry.name.startswith("rev_"):
                    try:
                        shutil.rmtree(entry)
                    except OSError:
                        use_rev_subdir = True

        arrays_subdir = ""
        if use_rev_subdir:
            arrays_subdir = f"rev_{os.getpid()}_{time.time_ns()}"
            core.write_ohlcv_npy_bundle(
                str(cache_dir / arrays_subdir),
                ts_arr,
                opens,
                highs,
                lows,
                closes,
                vols,
            )
        else:
            try:
                core.write_ohlcv_npy_bundle(
                    str(cache_dir),
                    ts_arr,
                    opens,
                    highs,
                    lows,
                    closes,
                    vols,
                )
            except OSError:
                arrays_subdir = f"rev_{os.getpid()}_{time.time_ns()}"
                core.write_ohlcv_npy_bundle(
                    str(cache_dir / arrays_subdir),
                    ts_arr,
                    opens,
                    highs,
                    lows,
                    closes,
                    vols,
                )

        meta = {
            "schema_version": _OHLCV_MMAP_SCHEMA_VERSION,
            "size": int(csv_stat.st_size),
            "mtime_ns": int(csv_stat.st_mtime_ns),
            "tf": tf,
            "rth_only": bool(self.rth_only),
            "allow_non_positive": bool(allow_non_positive),
            "arrays_subdir": arrays_subdir,
        }
        meta_path = cache_dir / "meta.json"
        tmp_meta = cache_dir / f"meta.json.tmp.{os.getpid()}_{time.time_ns()}"
        tmp_meta.write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
        tmp_meta.replace(meta_path)

    def clear_mmap_cache(self) -> None:
        """Invalidate and best-effort remove all `.ohlcv_mmap_cache` sidecar artifacts."""
        cache_root = self._mmap_cache_root()
        if not cache_root.exists():
            return
        for meta_path in list(cache_root.rglob("meta.json")):
            with contextlib.suppress(OSError):
                meta_path.unlink(missing_ok=True)
        for npy_path in list(cache_root.rglob("*.npy")):
            with contextlib.suppress(OSError):
                npy_path.unlink(missing_ok=True)
        shutil.rmtree(cache_root, ignore_errors=True)

    def file_mtime_utc(self, symbol: str) -> datetime | None:
        """Return the UTC modification timestamp of ``symbol``'s CSV if present."""
        path = self.symbol_path(symbol)
        if not path.exists():
            return None
        return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)

    def _load_symbol_pandas(
        self,
        csv_path: Path,
        tf: Timeframe,
        tz: tzinfo,
        allow_non_positive: bool,
    ) -> pd.DataFrame | None:
        """Read and clean a CSV via pandas; return ``None`` on parse/IO failure."""
        try:
            raw = pd.read_csv(csv_path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError):
            return None
        if raw.empty or not set(CSV_COLUMNS).issubset(raw.columns):
            return empty_ohlcv_df(tz=tz)
        return clean_ohlcv_bars(
            raw,
            timeframe=tf,
            rth_only=self.rth_only,
            tz=tz,
            allow_non_positive_prices=allow_non_positive,
        )

    def load_symbol(
        self,
        symbol: str,
        *,
        timeframe: Timeframe | None = None,
        tz: tzinfo = UTC,
    ) -> pd.DataFrame:
        """Load and clean one symbol CSV; return empty DataFrame when absent or corrupt."""
        tf = validate_timeframe(timeframe) if timeframe is not None else self.timeframe
        csv_path = self.symbol_path(symbol, timeframe=tf)
        if not csv_path.exists():
            return empty_ohlcv_df(tz=tz)
        csv_stat = csv_path.stat()
        if csv_stat.st_size == 0:
            return empty_ohlcv_df(tz=tz)

        allow_non_pos = is_signed_internal_symbol(symbol)
        core = get_rust_core() if self.enable_mmap_cache else None
        if core is not None:
            cache_dir = self._mmap_cache_dir(symbol, tf)
            meta_path = cache_dir / "meta.json"
            if meta_path.is_file():
                try:
                    raw_meta = cast(object, json.loads(meta_path.read_text(encoding="utf-8")))
                    if isinstance(raw_meta, dict):
                        meta = cast(dict[str, object], raw_meta)
                        arrays_subdir = meta.get("arrays_subdir", "")
                        if (
                            meta.get("schema_version") == _OHLCV_MMAP_SCHEMA_VERSION
                            and meta.get("size") == int(csv_stat.st_size)
                            and meta.get("mtime_ns") == int(csv_stat.st_mtime_ns)
                            and meta.get("tf") == tf
                            and meta.get("rth_only") is bool(self.rth_only)
                            and meta.get("allow_non_positive") is bool(allow_non_pos)
                            and isinstance(arrays_subdir, str)
                        ):
                            base_resolved = cache_dir.resolve()
                            bundle_dir = (
                                (cache_dir / arrays_subdir).resolve()
                                if arrays_subdir
                                else base_resolved
                            )
                            bundle_dir.relative_to(base_resolved)
                            ts_b, o_b, h_b, l_b, c_b, v_b = core.read_ohlcv_npy_bundle(
                                str(bundle_dir)
                            )
                            b_len = len(ts_b)
                            if (
                                b_len % 8 == 0
                                and len(o_b) == b_len
                                and len(h_b) == b_len
                                and len(l_b) == b_len
                                and len(c_b) == b_len
                                and len(v_b) == b_len
                            ):
                                ts_arr = np.frombuffer(ts_b, dtype="<i8").copy()
                                opens = np.frombuffer(o_b, dtype="<f8").copy()
                                highs = np.frombuffer(h_b, dtype="<f8").copy()
                                lows = np.frombuffer(l_b, dtype="<f8").copy()
                                closes = np.frombuffer(c_b, dtype="<f8").copy()
                                vols = np.frombuffer(v_b, dtype="<f8").copy()
                                return _reconstruct_ohlcv_df(
                                    ts_arr, opens, highs, lows, closes, vols, tz=tz
                                )
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    pass

            parsed = core.parse_and_clean_ohlcv_csv(
                str(csv_path), tf, bool(self.rth_only), bool(allow_non_pos)
            )
            if parsed is not None:
                ts_list, o_list, h_list, l_list, c_list, v_list = parsed
                ts_arr = np.asarray(ts_list, dtype=np.int64)
                opens = np.asarray(o_list, dtype=np.float64)
                highs = np.asarray(h_list, dtype=np.float64)
                lows = np.asarray(l_list, dtype=np.float64)
                closes = np.asarray(c_list, dtype=np.float64)
                vols = np.asarray(v_list, dtype=np.float64)
                self._write_mmap_bundle(
                    core,
                    cache_dir,
                    csv_stat,
                    tf,
                    allow_non_pos,
                    ts_arr,
                    opens,
                    highs,
                    lows,
                    closes,
                    vols,
                )
                return _reconstruct_ohlcv_df(ts_arr, opens, highs, lows, closes, vols, tz=tz)

            cleaned_utc = self._load_symbol_pandas(csv_path, tf, UTC, allow_non_pos)
            if cleaned_utc is None:
                return empty_ohlcv_df(tz=tz)
            ts_arr, opens, highs, lows, closes, vols = _df_to_ohlcv_arrays(cleaned_utc)
            self._write_mmap_bundle(
                core,
                cache_dir,
                csv_stat,
                tf,
                allow_non_pos,
                ts_arr,
                opens,
                highs,
                lows,
                closes,
                vols,
            )
            if cleaned_utc.empty:
                return empty_ohlcv_df(tz=tz)
            out_idx = pd.DatetimeIndex(cleaned_utc.index).tz_convert(tz)
            out_idx.name = "timestamp"
            cleaned_utc.index = out_idx
            return cleaned_utc

        cleaned = self._load_symbol_pandas(csv_path, tf, tz, allow_non_pos)
        if cleaned is None:
            return empty_ohlcv_df(tz=tz)
        return cleaned

    def save_symbol(self, symbol: str, df: pd.DataFrame) -> Path:
        """Normalize OHLCV bars to UTC ISO-8601 and atomically write ``<SYMBOL>_<TF>.csv``."""
        csv_path = self.symbol_path(symbol)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        allow_non_pos = is_signed_internal_symbol(symbol)
        cleaned_utc = clean_ohlcv_bars(
            df,
            timeframe=self.timeframe,
            rth_only=self.rth_only,
            tz=UTC,
            allow_non_positive_prices=allow_non_pos,
        )
        out = cleaned_utc.copy()
        utc_idx = pd.DatetimeIndex(out.index).tz_convert(UTC)
        out.insert(0, "timestamp", utc_idx.strftime("%Y-%m-%dT%H:%M:%S+00:00"))
        tmp_path = csv_path.with_suffix(".csv.tmp")
        out[CSV_COLUMNS].to_csv(tmp_path, index=False)
        tmp_path.replace(csv_path)

        core = get_rust_core() if self.enable_mmap_cache else None
        cache_dir = self._mmap_cache_dir(symbol, self.timeframe)
        if core is not None:
            csv_stat = csv_path.stat()
            ts_arr, opens, highs, lows, closes, vols = _df_to_ohlcv_arrays(cleaned_utc)
            self._write_mmap_bundle(
                core,
                cache_dir,
                csv_stat,
                self.timeframe,
                allow_non_pos,
                ts_arr,
                opens,
                highs,
                lows,
                closes,
                vols,
            )
        else:
            meta_path = cache_dir / "meta.json"
            if meta_path.exists():
                with contextlib.suppress(OSError):
                    meta_path.unlink(missing_ok=True)
        return csv_path

    def load_universe(
        self,
        symbols: Sequence[str] | None = None,
        *,
        resample_from: Timeframe | None = None,
        tz: tzinfo = UTC,
        exclude_internals: bool = False,
    ) -> dict[str, pd.DataFrame]:
        """Load universe OHLCV DataFrames, optionally resampling from ``resample_from``."""
        if not self.data_dir.exists():
            raise FileNotFoundError(f"OHLCV data directory not found: {self.data_dir}")

        source_tf = (
            validate_timeframe(resample_from) if resample_from is not None else self.timeframe
        )

        if symbols is not None:
            requested = [
                s.lstrip("\ufeff").strip().upper()
                for s in symbols
                if s.lstrip("\ufeff").strip()
            ]
            universe: dict[str, pd.DataFrame] = {}
            for sym in dict.fromkeys(requested):
                df = self.load_symbol(sym, timeframe=source_tf, tz=tz)
                if df.empty:
                    continue
                if source_tf != self.timeframe:
                    df = resample_ohlcv(
                        df,
                        source_tf,
                        self.timeframe,
                        rth_only=self.rth_only,
                        allow_non_positive_prices=is_signed_internal_symbol(sym),
                    )
                    if not df.empty:
                        df.index = pd.DatetimeIndex(df.index).tz_convert(tz)
                        df.index.name = "timestamp"
                if not df.empty:
                    universe[sym] = df
            return universe

        suffix = f"_{source_tf}.csv"
        csv_files = sorted(self.data_dir.glob(f"*{suffix}"))
        if not csv_files:
            raise FileNotFoundError(f"No *{suffix} files found in: {self.data_dir}")

        universe = {}
        for path in csv_files:
            sym = path.stem.removesuffix(f"_{source_tf}").lstrip("\ufeff").strip().upper()
            if exclude_internals and is_market_internal_symbol(sym):
                continue
            df = self.load_symbol(sym, timeframe=source_tf, tz=tz)
            if df.empty:
                continue
            if source_tf != self.timeframe:
                df = resample_ohlcv(
                    df,
                    source_tf,
                    self.timeframe,
                    rth_only=self.rth_only,
                    allow_non_positive_prices=is_signed_internal_symbol(sym),
                )
                if not df.empty:
                    df.index = pd.DatetimeIndex(df.index).tz_convert(tz)
                    df.index.name = "timestamp"
            if not df.empty:
                universe[sym] = df
        return universe
