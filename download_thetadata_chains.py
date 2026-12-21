"""Download historical intraday option chains from ThetaData for HistoricalChainFileAdapter."""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib
import json
import math
import os
import pickle
import random
import re
import sys
import threading
import time as pytime
import types
import urllib.parse
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv

_SQRT_2PI = math.sqrt(2.0 * math.pi)
_DEFAULT_RATE = 0.045
_DEFAULT_DIVIDEND_YIELD = 0.013
_MAX_CHUNK_DAYS = 30
_PARQUET_META_KEY = b"rth_thetadata_meta"
_RTH_START = time(9, 30, 0)
_RTH_END = time(16, 0, 0)

_OUTPUT_COLS = [
    "as_of_et",
    "underlying",
    "spot_price",
    "option_symbol",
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
]
_SORT_COLS = ["as_of_et", "expiration", "strike", "right"]

_NON_RETRYABLE_CLASS_NAMES = frozenset(
    {
        "NoDataFoundError",
        "AuthenticationError",
        "InvalidArgumentError",
        "PermissionError",
        "ValueError",
        "TypeError",
    }
)
_NON_RETRYABLE_TOKENS = (
    "NOT_FOUND",
    "INVALID_ARGUMENT",
    "PERMISSION_DENIED",
    "UNAUTHENTICATED",
    "401 UNAUTHORIZED",
    "403 FORBIDDEN",
)

T = TypeVar("T")
RetryCallback = Callable[[Exception, int, float], None]

# Per-process state used when --processes > 1 (Windows spawn-safe).
_WORKER_CLIENT: Any = None
_WORKER_API_KEY: str = ""
_WORKER_SESSION_UUID: str = ""


@dataclass(frozen=True)
class _AuthorizedSessionState:
    """Picklable snapshot of an authenticated ThetaClient session for child processes."""

    session_uuid: str
    mdds_type: str = "PROD"
    mdds_host: str | None = None
    mdds_port: str | None = None
    email: str = ""
    api_key: str | None = None
    stock_subscription: Any = None
    options_subscription: Any = None
    index_subscription: Any = None
    creds_file: Path | None = None


@dataclass(frozen=True)
class _AuthorizedClientProxy:
    """Adapter satisfying ``ThetaClient(existing_authorized_client=...)`` without HTTP re-auth."""

    auth_token: Any
    mdds_type: str
    email: str
    api_key: str | None
    stock_subscription: Any
    options_subscription: Any
    index_subscription: Any
    creds_file: Path | None
    mdds_host: str
    mdds_port: str


def _safe_picklable(value: Any) -> Any:
    try:
        pickle.dumps(value)
    except (pickle.PicklingError, TypeError, AttributeError):
        return str(value)
    return value


def _extract_authorized_session_state(
    client: Any,
    api_key: str = "",
) -> _AuthorizedSessionState | None:
    """Extract a picklable session snapshot when ``client`` holds a live ``session_uuid``."""
    if client is None:
        return None
    auth_token = getattr(client, "auth_token", None)
    raw_uuid = getattr(auth_token, "session_uuid", None)
    if not isinstance(raw_uuid, str):
        return None
    session_uuid = raw_uuid.strip()
    if not session_uuid:
        return None

    raw_creds = getattr(client, "creds_file", None)
    creds_path = Path(raw_creds) if isinstance(raw_creds, (Path, str)) and raw_creds else None
    raw_host = getattr(client, "mdds_host", None)
    raw_port = getattr(client, "mdds_port", None)
    client_api_key = getattr(client, "api_key", None)
    resolved_key = (
        client_api_key
        if isinstance(client_api_key, str) and client_api_key
        else (api_key or None)
    )
    return _AuthorizedSessionState(
        session_uuid=session_uuid,
        mdds_type=str(getattr(client, "mdds_type", None) or "PROD"),
        mdds_host=str(raw_host) if raw_host is not None else None,
        mdds_port=str(raw_port) if raw_port is not None else None,
        email=str(getattr(client, "email", None) or ""),
        api_key=resolved_key,
        stock_subscription=_safe_picklable(getattr(client, "stock_subscription", None)),
        options_subscription=_safe_picklable(getattr(client, "options_subscription", None)),
        index_subscription=_safe_picklable(getattr(client, "index_subscription", None)),
        creds_file=creds_path,
    )


def _build_authorized_client_proxy(state: _AuthorizedSessionState) -> _AuthorizedClientProxy:
    auth_token: Any = types.SimpleNamespace(session_uuid=state.session_uuid)
    with contextlib.suppress(Exception):
        pb_mod = importlib.import_module("thetadata._proto.endpoints_pb2")
        auth_token_cls = getattr(pb_mod, "AuthToken", None)
        if callable(auth_token_cls):
            auth_token = auth_token_cls(session_uuid=state.session_uuid)

    default_host = (
        "mdds-stage.thetadata.us" if state.mdds_type == "STAGE" else "mdds-01.thetadata.us"
    )
    return _AuthorizedClientProxy(
        auth_token=auth_token,
        mdds_type=state.mdds_type,
        email=state.email,
        api_key=state.api_key,
        stock_subscription=state.stock_subscription,
        options_subscription=state.options_subscription,
        index_subscription=state.index_subscription,
        creds_file=state.creds_file,
        mdds_host=state.mdds_host or default_host,
        mdds_port=state.mdds_port or "443",
    )


@dataclass(frozen=True)
class _ProcessJob:
    """Picklable job descriptor for Windows-spawn ProcessPoolExecutor workers."""

    symbol: str
    expiration: date
    win_start: date
    win_end: date
    interval: str
    strike_range: int
    include_ohlc: bool
    cache_path: Path
    strict_cache_meta: bool


def _format_occ_symbol(underlying: str, expiration: date, right: str, strike: float) -> str:
    root = underlying.strip().upper()[:6].ljust(6)
    strike_mills = int(round(strike * 1000.0))
    return f"{root}{expiration:%y%m%d}{right}{strike_mills:08d}"


def _vectorized_bs_gamma(
    spot: np.ndarray,
    strike: np.ndarray,
    t_years: np.ndarray,
    iv: np.ndarray,
    *,
    rate: float = _DEFAULT_RATE,
    dividend_yield: float = _DEFAULT_DIVIDEND_YIELD,
) -> np.ndarray:
    """Compute European BS gamma matching ``rth_backtest.options.pricing.bs_greeks``."""
    gamma = np.zeros_like(spot, dtype=float)
    valid = (spot > 0.0) & (strike > 0.0) & (t_years > 1e-12) & (iv > 1e-12)
    if not np.any(valid):
        return gamma

    s_v = spot[valid]
    k_v = strike[valid]
    t_v = t_years[valid]
    iv_v = iv[valid]

    sqrt_t = np.sqrt(t_v)
    vol_sqrt_t = iv_v * sqrt_t
    d1 = (
        np.log(s_v / k_v) + (rate - dividend_yield + 0.5 * iv_v * iv_v) * t_v
    ) / vol_sqrt_t
    pdf_d1 = np.exp(-0.5 * d1 * d1) / _SQRT_2PI
    df_q = np.exp(-dividend_yield * t_v)
    gamma[valid] = (df_q * pdf_d1) / (s_v * vol_sqrt_t)
    return gamma


def _normalize_to_et_index(raw_timestamps: Any) -> pd.DatetimeIndex:
    ts_idx = pd.DatetimeIndex(pd.to_datetime(raw_timestamps))
    if ts_idx.tz is None:
        return ts_idx.tz_localize("America/New_York")
    return ts_idx.tz_convert("America/New_York")


def _to_naive_midnight_ns(ts_idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if ts_idx.tz is not None:
        ts_idx = ts_idx.tz_convert("America/New_York").tz_localize(None)
    return ts_idx.normalize().as_unit("ns")


def normalize_thetadata_frame(
    greeks_df: pd.DataFrame,
    *,
    symbol: str,
    oi_df: pd.DataFrame | None = None,
    ohlc_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Normalize ThetaData Greeks + OI + OHLC into ``HistoricalChainFileAdapter`` schema."""
    if greeks_df.empty:
        return pd.DataFrame()

    df = greeks_df.copy()
    right_map = {"CALL": "C", "PUT": "P", "C": "C", "P": "P"}
    df["right"] = df["right"].astype(str).str.strip().str.upper().map(right_map)
    df = df[df["right"].isin(["C", "P"])].copy()
    if df.empty:
        return pd.DataFrame()

    ts_idx = _normalize_to_et_index(df["timestamp"])
    df["as_of_et"] = ts_idx
    df["trade_date"] = _to_naive_midnight_ns(ts_idx)

    exp_raw = pd.DatetimeIndex(pd.to_datetime(df["expiration"]))
    exp_norm = (
        exp_raw.tz_localize(None).normalize() if exp_raw.tz is not None else exp_raw.normalize()
    )
    unique_exps = exp_norm.unique()
    ts_utc_ns = ts_idx.tz_convert("UTC").as_unit("ns").asi8

    single_exp_date: date | None = None
    exp_str_to_date: dict[str, date] = {}
    if len(unique_exps) == 1:
        single_exp_ts = cast(pd.Timestamp, unique_exps[0])
        single_exp_date = single_exp_ts.date()
        exp_str = single_exp_date.isoformat()
        df["expiration"] = exp_str
        exp_close_ts = cast(
            pd.Timestamp, pd.Timestamp(f"{exp_str} 16:00:00", tz="America/New_York")
        )
        exp_close_ns = int(exp_close_ts.tz_convert("UTC").as_unit("ns").value)
        secs_to_exp = (exp_close_ns - ts_utc_ns).astype(float) / 1e9
    else:
        exp_close_ns_map: dict[pd.Timestamp, int] = {}
        exp_str_map: dict[pd.Timestamp, str] = {}
        for raw_exp_ts in unique_exps:
            exp_ts = cast(pd.Timestamp, raw_exp_ts)
            exp_d = exp_ts.date()
            exp_s = exp_d.isoformat()
            exp_str_map[exp_ts] = exp_s
            exp_str_to_date[exp_s] = exp_d
            close_ts = cast(pd.Timestamp, pd.Timestamp(f"{exp_s} 16:00:00", tz="America/New_York"))
            exp_close_ns_map[exp_ts] = int(close_ts.tz_convert("UTC").as_unit("ns").value)
        df["expiration"] = exp_norm.map(exp_str_map)
        exp_close_ns_arr = np.asarray(exp_norm.map(exp_close_ns_map), dtype=np.int64)
        secs_to_exp = (exp_close_ns_arr - ts_utc_ns).astype(float) / 1e9

    df["strike"] = df["strike"].astype(float)
    df["bid"] = np.maximum(0.0, df["bid"].astype(float))
    df["ask"] = np.maximum(df["bid"], df["ask"].astype(float))
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["spot_price"] = df["underlying_price"].astype(float)
    df["iv"] = np.maximum(0.0, df["implied_vol"].astype(float))
    df["delta"] = df["delta"].astype(float)
    df["theta"] = df["theta"].astype(float)
    df["vega"] = df["vega"].astype(float) / 100.0

    t_years = np.maximum(0.0, secs_to_exp / (365.0 * 86400.0))
    df["gamma"] = _vectorized_bs_gamma(
        np.asarray(df["spot_price"], dtype=float),
        np.asarray(df["strike"], dtype=float),
        t_years,
        np.asarray(df["iv"], dtype=float),
    )

    if oi_df is not None and not oi_df.empty:
        oi_work = oi_df.copy()
        oi_work["right"] = oi_work["right"].astype(str).str.strip().str.upper().map(right_map)
        oi_work["strike"] = oi_work["strike"].astype(float)
        oi_ts = pd.DatetimeIndex(pd.to_datetime(oi_work["timestamp"]))
        oi_work["trade_date"] = _to_naive_midnight_ns(oi_ts)
        oi_work = oi_work.drop_duplicates(subset=["strike", "right", "trade_date"], keep="last")
        df = df.merge(
            oi_work[["strike", "right", "trade_date", "open_interest"]],
            on=["strike", "right", "trade_date"],
            how="left",
        )
        df["open_interest"] = df["open_interest"].fillna(0).astype(int)
    else:
        df["open_interest"] = 0

    if ohlc_df is not None and not ohlc_df.empty:
        vol_work = ohlc_df.copy()
        vol_work["right"] = vol_work["right"].astype(str).str.strip().str.upper().map(right_map)
        vol_work["strike"] = vol_work["strike"].astype(float)
        vol_idx = _normalize_to_et_index(vol_work["timestamp"]).as_unit(ts_idx.unit)
        vol_work["as_of_et"] = vol_idx
        vol_work = vol_work.drop_duplicates(subset=["strike", "right", "as_of_et"], keep="last")
        df = df.merge(
            vol_work[["strike", "right", "as_of_et", "volume"]],
            on=["strike", "right", "as_of_et"],
            how="left",
        )
        df["volume"] = df["volume"].fillna(0).astype(int)
    else:
        df["volume"] = 0

    sym = symbol.strip().upper()
    df["underlying"] = sym
    if single_exp_date is not None:
        unique_pairs = cast(pd.DataFrame, df[["right", "strike"]]).drop_duplicates()
        occ_pair_map: dict[tuple[str, float], str] = {
            (str(r_val), float(k_val)): _format_occ_symbol(
                sym, single_exp_date, str(r_val), float(k_val)
            )
            for r_val, k_val in zip(unique_pairs["right"], unique_pairs["strike"], strict=True)
        }
        df["option_symbol"] = [
            occ_pair_map[(r_val, k_val)]
            for r_val, k_val in zip(df["right"].tolist(), df["strike"].tolist(), strict=True)
        ]
    else:
        unique_triples = cast(pd.DataFrame, df[["expiration", "right", "strike"]]).drop_duplicates()
        occ_triple_map: dict[tuple[str, str, float], str] = {
            (str(e_val), str(r_val), float(k_val)): _format_occ_symbol(
                sym, exp_str_to_date[str(e_val)], str(r_val), float(k_val)
            )
            for e_val, r_val, k_val in zip(
                unique_triples["expiration"],
                unique_triples["right"],
                unique_triples["strike"],
                strict=True,
            )
        }
        df["option_symbol"] = [
            occ_triple_map[(e_val, r_val, k_val)]
            for e_val, r_val, k_val in zip(
                df["expiration"].tolist(),
                df["right"].tolist(),
                df["strike"].tolist(),
                strict=True,
            )
        ]

    out_df = cast(pd.DataFrame, df[_OUTPUT_COLS])
    return out_df.sort_values(by=_SORT_COLS).reset_index(drop=True)


def _is_no_data_error(exc: BaseException) -> bool:
    """Detect ThetaData NoDataFoundError without hard-importing ``thetadata``."""
    if any(cls.__name__ == "NoDataFoundError" for cls in type(exc).__mro__):
        return True
    err_mod = sys.modules.get("thetadata.errors")
    no_data_cls = getattr(err_mod, "NoDataFoundError", None) if err_mod is not None else None
    return isinstance(no_data_cls, type) and isinstance(exc, no_data_cls)


def _is_non_retryable_error(exc: BaseException) -> bool:
    """Return True when an exception should fail fast with 0 retries."""
    if _is_no_data_error(exc):
        return True
    if any(cls.__name__ in _NON_RETRYABLE_CLASS_NAMES for cls in type(exc).__mro__):
        return True
    code_fn = getattr(exc, "code", None)
    if callable(code_fn):
        with contextlib.suppress(Exception):
            code_str = str(code_fn()).upper()
            if any(tok in code_str for tok in _NON_RETRYABLE_TOKENS):
                return True
    msg_upper = str(exc).upper()
    return any(tok in msg_upper for tok in _NON_RETRYABLE_TOKENS)


def _is_non_retryable_message(msg: str) -> bool:
    msg_upper = msg.upper()
    return any(tok in msg_upper for tok in _NON_RETRYABLE_TOKENS) or any(
        f"{name.upper()}:" in msg_upper or f"({name.upper()}):" in msg_upper
        for name in _NON_RETRYABLE_CLASS_NAMES
    )


def _format_exception_error(exc: BaseException) -> str:
    """Format exception with non-retryable MRO base and gRPC status token when present."""
    exc_name = type(exc).__name__
    prefix = exc_name
    if exc_name not in _NON_RETRYABLE_CLASS_NAMES:
        for base in type(exc).__mro__[1:]:
            if base.__name__ in _NON_RETRYABLE_CLASS_NAMES:
                prefix = f"{exc_name}({base.__name__})"
                break
    msg = str(exc)
    msg_upper = msg.upper()
    code_fn = getattr(exc, "code", None)
    if callable(code_fn):
        with contextlib.suppress(Exception):
            code_str = str(code_fn()).upper()
            for tok in _NON_RETRYABLE_TOKENS:
                if tok in code_str and tok not in msg_upper:
                    return f"{prefix}: [{tok}] {msg}"
    return f"{prefix}: {msg}"


def _classify_error(exc_or_msg: BaseException | str) -> str:
    """Classify an error into ``no_data``, ``rate_limit``, ``timeout``, or ``other``."""
    if isinstance(exc_or_msg, BaseException) and _is_no_data_error(exc_or_msg):
        return "no_data"
    low = str(exc_or_msg).lower()
    rate_limit_keys = ("429", "rate", "resource_exhausted", "too many", "quota", "throttle")
    if any(k in low for k in rate_limit_keys):
        return "rate_limit"
    if any(k in low for k in ("timeout", "timed out", "deadline_exceeded", "deadline")):
        return "timeout"
    return "other"


def _with_retry(
    fn: Callable[[], T],
    *,
    retries: int = 4,
    base_delay: float = 2.0,
    on_retry: RetryCallback | None = None,
    jitter_fn: Callable[[float], float] | None = None,
) -> T:
    """Invoke ``fn`` with jittered exponential backoff and fast-fail on non-retryable errors."""
    attempts = max(1, int(retries))
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if _is_non_retryable_error(exc) or attempt + 1 >= attempts:
                raise
            raw_delay = base_delay * (2**attempt)
            delay = (
                float(jitter_fn(raw_delay))
                if jitter_fn is not None
                else random.uniform(0.5 * raw_delay, 1.5 * raw_delay)
            )
            if on_retry is not None:
                on_retry(exc, attempt, delay)
            pytime.sleep(delay)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Retry loop exited unexpectedly without result or exception.")


def _percent_encoded_pattern(encoded: str) -> str:
    """Build a literal regex matching ``encoded`` with case-insensitive ``%XX`` hex digits."""
    parts: list[str] = []
    i = 0
    n = len(encoded)
    while i < n:
        if (
            encoded[i] == "%"
            and i + 2 < n
            and all(ch in "0123456789abcdefABCDEF" for ch in encoded[i + 1 : i + 3])
        ):
            parts.append("%")
            for hx in encoded[i + 1 : i + 3]:
                if hx.isalpha():
                    parts.append(f"[{hx.lower()}{hx.upper()}]")
                else:
                    parts.append(hx)
            i += 3
        else:
            parts.append(re.escape(encoded[i]))
            i += 1
    return "".join(parts)


def _redact_secret(text: str, secret: str) -> str:
    """Replace occurrences of a non-empty secret (raw and URL-encoded) with ``<REDACTED>``."""
    if not secret:
        return text
    out = text.replace(secret, "<REDACTED>")
    variants = dict.fromkeys(
        (
            urllib.parse.quote(secret, safe=""),
            urllib.parse.quote_plus(secret, safe=""),
        )
    )
    for variant in variants:
        if variant and variant != secret:
            out = re.sub(_percent_encoded_pattern(variant), "<REDACTED>", out)
    return out


def _redact_secrets(text: str, *secrets: str) -> str:
    """Redact multiple non-empty secrets (such as ``api_key`` and ``session_uuid``)."""
    out = text
    for sec in secrets:
        if sec:
            out = _redact_secret(out, sec)
    return out


def _iter_date_chunks(
    win_start: date,
    win_end: date,
    *,
    max_days: int = _MAX_CHUNK_DAYS,
) -> list[tuple[date, date]]:
    """Split inclusive ``[win_start, win_end]`` into chunks with span ``<= max_days``."""
    if win_start > win_end:
        return []
    span = max(1, int(max_days))
    chunks: list[tuple[date, date]] = []
    cur = win_start
    while cur <= win_end:
        chunk_end = min(win_end, cur + timedelta(days=span))
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return chunks


def _build_cache_meta(
    *,
    symbol: str,
    expiration: date,
    win_start: date,
    win_end: date,
    interval: str,
    strike_range: int,
    include_ohlc: bool,
) -> dict[str, Any]:
    return {
        "version": 1,
        "symbol": symbol.strip().upper(),
        "expiration": expiration.isoformat(),
        "win_start": win_start.isoformat(),
        "win_end": win_end.isoformat(),
        "interval": interval,
        "strike_range": int(strike_range),
        "include_ohlc": bool(include_ohlc),
    }


def _write_parquet_atomic(
    df: pd.DataFrame,
    target_path: Path,
    *,
    meta: dict[str, Any] | None = None,
    compression: str = "snappy",
) -> None:
    """Write ``df`` atomically via PyArrow to a sibling temp file, then ``os.replace``."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    if meta is not None:
        existing_meta = dict(table.schema.metadata or {})
        existing_meta[_PARQUET_META_KEY] = json.dumps(meta, sort_keys=True).encode("utf-8")
        table = table.replace_schema_metadata(existing_meta)
    tmp_path = target_path.with_name(
        f"{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        pq.write_table(table, tmp_path, compression=compression)
        os.replace(tmp_path, target_path)
    except BaseException:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise


def _write_json_atomic(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(
        f"{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, target_path)
    except BaseException:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise


def _is_corrupt_parquet(path: Path) -> bool:
    """Return True iff ``path`` exists and is empty or unreadable as a Parquet file."""
    if not path.exists():
        return False
    try:
        if path.stat().st_size <= 0:
            return True
        pq.ParquetFile(path)
    except Exception:
        return True
    return False


def _is_valid_cache_file(
    cache_path: Path,
    *,
    win_start: date,
    win_end: date,
    interval: str,
    strike_range: int,
    include_ohlc: bool,
    strict_cache_meta: bool = False,
) -> bool:
    """Validate Parquet integrity and optional request-coverage metadata."""
    if not cache_path.exists():
        return False
    try:
        if cache_path.stat().st_size <= 0:
            return False
        pf = pq.ParquetFile(cache_path)
        if pf.metadata is None or pf.metadata.num_rows <= 0:
            return False
        schema_meta = pf.schema_arrow.metadata or {}
    except Exception:
        return False

    raw_meta = schema_meta.get(_PARQUET_META_KEY)
    if raw_meta is None:
        return not strict_cache_meta

    try:
        meta = json.loads(raw_meta.decode("utf-8"))
        cached_start = date.fromisoformat(str(meta["win_start"]))
        cached_end = date.fromisoformat(str(meta["win_end"]))
        cached_interval = str(meta["interval"])
        cached_strike_range = int(meta["strike_range"])
        cached_include_ohlc = bool(meta["include_ohlc"])
    except Exception:
        return False

    if cached_start > win_start or cached_end < win_end:
        return False
    if cached_interval != interval:
        return False
    cached_sr_eff = math.inf if cached_strike_range <= 0 else float(cached_strike_range)
    req_sr_eff = math.inf if int(strike_range) <= 0 else float(int(strike_range))
    if cached_sr_eff < req_sr_eff:
        return False
    return not (include_ohlc and not cached_include_ohlc)


def _fetch_chunked_frames(
    chunks: Sequence[tuple[date, date]],
    fetcher: Callable[[date, date], pd.DataFrame],
    *,
    retries: int = 4,
    base_delay: float = 2.0,
    on_retry: RetryCallback | None = None,
    cooldown_wait: Callable[[], None] | None = None,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for c_start, c_end in chunks:
        if cooldown_wait is not None:
            cooldown_wait()
        try:
            frame = _with_retry(
                functools.partial(fetcher, c_start, c_end),
                retries=retries,
                base_delay=base_delay,
                on_retry=on_retry,
            )
        except Exception as exc:
            if _is_no_data_error(exc):
                continue
            raise
        if not frame.empty:
            parts.append(frame)
    if not parts:
        return pd.DataFrame()
    if len(parts) == 1:
        return parts[0]
    return pd.concat(parts, ignore_index=True)


def _download_single_expiration(
    *,
    client: Any,
    symbol: str,
    expiration: date,
    win_start: date,
    win_end: date,
    interval: str,
    strike_range: int,
    include_ohlc: bool,
    cache_path: Path,
    api_key: str = "",
    session_uuid: str = "",
    strict_cache_meta: bool = False,
    on_retry: RetryCallback | None = None,
    cooldown_wait: Callable[[], None] | None = None,
    retries: int = 4,
    base_delay: float = 2.0,
) -> tuple[date, int, str | None]:
    if _is_valid_cache_file(
        cache_path,
        win_start=win_start,
        win_end=win_end,
        interval=interval,
        strike_range=strike_range,
        include_ohlc=include_ohlc,
        strict_cache_meta=strict_cache_meta,
    ):
        return (expiration, -1, None)

    chunks = _iter_date_chunks(win_start, win_end)
    if not chunks:
        return (expiration, 0, None)

    def _fetch_greeks_chunk(c_start: date, c_end: date) -> pd.DataFrame:
        return cast(
            pd.DataFrame,
            client.option_history_greeks_first_order(
                symbol=symbol,
                expiration=expiration,
                start_date=c_start,
                end_date=c_end,
                interval=interval,
                strike_range=strike_range,
                start_time=_RTH_START,
                end_time=_RTH_END,
            ),
        )

    def _fetch_oi_chunk(c_start: date, c_end: date) -> pd.DataFrame:
        return cast(
            pd.DataFrame,
            client.option_history_open_interest(
                symbol=symbol,
                expiration=expiration,
                start_date=c_start,
                end_date=c_end,
                strike_range=strike_range,
            ),
        )

    def _fetch_ohlc_chunk(c_start: date, c_end: date) -> pd.DataFrame:
        return cast(
            pd.DataFrame,
            client.option_history_ohlc(
                symbol=symbol,
                expiration=expiration,
                start_date=c_start,
                end_date=c_end,
                interval=interval,
                strike_range=strike_range,
                start_time=_RTH_START,
                end_time=_RTH_END,
            ),
        )

    try:
        greeks_df = _fetch_chunked_frames(
            chunks,
            _fetch_greeks_chunk,
            retries=retries,
            base_delay=base_delay,
            on_retry=on_retry,
            cooldown_wait=cooldown_wait,
        )
        if greeks_df.empty:
            if _is_corrupt_parquet(cache_path):
                with contextlib.suppress(OSError):
                    cache_path.unlink()
            return (expiration, 0, None)

        oi_df: pd.DataFrame | None = None
        ohlc_df: pd.DataFrame | None = None
        if include_ohlc:
            with ThreadPoolExecutor(max_workers=1) as aux_pool:
                oi_future = aux_pool.submit(
                    _fetch_chunked_frames,
                    chunks,
                    _fetch_oi_chunk,
                    retries=retries,
                    base_delay=base_delay,
                    on_retry=on_retry,
                    cooldown_wait=cooldown_wait,
                )
                ohlc_df = _fetch_chunked_frames(
                    chunks,
                    _fetch_ohlc_chunk,
                    retries=retries,
                    base_delay=base_delay,
                    on_retry=on_retry,
                    cooldown_wait=cooldown_wait,
                )
                oi_df = oi_future.result()
        else:
            oi_df = _fetch_chunked_frames(
                chunks,
                _fetch_oi_chunk,
                retries=retries,
                base_delay=base_delay,
                on_retry=on_retry,
                cooldown_wait=cooldown_wait,
            )

        norm = normalize_thetadata_frame(
            greeks_df,
            symbol=symbol,
            oi_df=oi_df,
            ohlc_df=ohlc_df,
        )
        if norm.empty:
            if _is_corrupt_parquet(cache_path):
                with contextlib.suppress(OSError):
                    cache_path.unlink()
            return (expiration, 0, None)

        meta = _build_cache_meta(
            symbol=symbol,
            expiration=expiration,
            win_start=win_start,
            win_end=win_end,
            interval=interval,
            strike_range=strike_range,
            include_ohlc=include_ohlc,
        )
        _write_parquet_atomic(norm, cache_path, meta=meta)
        return (expiration, len(norm), None)
    except Exception as exc:
        return (
            expiration,
            0,
            _redact_secrets(_format_exception_error(exc), api_key, session_uuid),
        )


class AdaptiveConcurrencyController:
    """Continuous sliding-window AIMD concurrency controller with shared cooldown gate."""

    def __init__(
        self,
        *,
        start_workers: int,
        min_workers: int = 1,
        max_workers: int = 32,
        window_size: int = 10,
        window_seconds: float = 30.0,
        cooldown_seconds: float = 3.0,
        blip_threshold: int = 3,
        plateau_gain_ratio: float = 0.03,
        clock: Callable[[], float] = pytime.monotonic,
        sleep_fn: Callable[[float], None] = pytime.sleep,
    ) -> None:
        self.min_workers = max(1, int(min_workers))
        self.max_workers = max(self.min_workers, int(max_workers))
        self._workers = max(self.min_workers, min(self.max_workers, int(start_workers)))
        self.window_size = max(1, int(window_size))
        self.window_seconds = max(0.001, float(window_seconds))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.blip_threshold = max(1, int(blip_threshold))
        self.plateau_gain_ratio = float(plateau_gain_ratio)
        self._clock = clock
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()

        self._cooldown_until: float = 0.0
        self._window_start: float = self._clock()
        self._window_completions: int = 0
        self._window_real_completions: int = 0
        self._window_rate_limits: int = 0
        self._window_timeouts: int = 0
        self._window_other_errors: int = 0
        self._window_retries: int = 0
        self._last_clean_throughput: float | None = None
        self._last_action: str = "init"

    @property
    def current_workers(self) -> int:
        with self._lock:
            return self._workers

    @property
    def last_action(self) -> str:
        with self._lock:
            return self._last_action

    def cooldown_remaining(self) -> float:
        with self._lock:
            return max(0.0, self._cooldown_until - self._clock())

    def wait_if_cooling_down(self) -> None:
        rem = self.cooldown_remaining()
        if rem > 0.0:
            self._sleep_fn(rem)

    def _apply_rate_limit_locked(self) -> str:
        self._window_rate_limits += 1
        now = self._clock()
        if now >= self._cooldown_until:
            old_w = self._workers
            self._workers = max(self.min_workers, int(old_w * 0.7))
            self._cooldown_until = now + self.cooldown_seconds
            self._last_clean_throughput = None
            self._last_action = f"MD {old_w}->{self._workers} (rate_limit)"
        return self._last_action

    def record_retry(self, exc: BaseException, attempt: int, delay: float) -> None:
        del attempt, delay
        if _is_no_data_error(exc):
            return
        self.record_retry_kind(_classify_error(exc))

    def record_retry_kind(self, kind: str) -> None:
        if kind == "no_data":
            return
        with self._lock:
            self._window_retries += 1
            if kind == "rate_limit":
                self._apply_rate_limit_locked()
            elif kind == "timeout":
                self._window_timeouts += 1
            else:
                self._window_other_errors += 1

    def record_completion(
        self,
        *,
        ok: bool,
        no_data: bool = False,
        err: str | None = None,
    ) -> tuple[int, str | None]:
        with self._lock:
            if err is not None:
                kind = _classify_error(err)
                if kind == "rate_limit":
                    self._apply_rate_limit_locked()
                elif kind == "timeout":
                    self._window_timeouts += 1
                elif kind != "no_data":
                    self._window_other_errors += 1

            self._window_completions += 1
            if ok and not no_data:
                self._window_real_completions += 1

            now = self._clock()
            elapsed = now - self._window_start
            if self._window_completions < self.window_size and elapsed < self.window_seconds:
                return (self._workers, None)

            safe_elapsed = max(1e-6, elapsed)
            throughput = (self._window_real_completions / safe_elapsed) * 60.0
            non_rl_errors = self._window_timeouts + self._window_other_errors
            old_w = self._workers

            if self._window_rate_limits > 0:
                action = f"HOLD {self._workers} (rate_limited={self._window_rate_limits})"
                self._last_clean_throughput = None
            elif non_rl_errors >= self.blip_threshold:
                self._workers = max(self.min_workers, old_w - 1)
                self._last_clean_throughput = None
                action = f"DOWN {old_w}->{self._workers} (errors={non_rl_errors})"
            elif non_rl_errors > 0:
                action = f"HOLD {self._workers} (blip={non_rl_errors})"
            elif self._window_real_completions == 0:
                action = f"HOLD {self._workers} (no_data)"
            elif self._last_clean_throughput is None:
                self._last_clean_throughput = throughput
                self._workers = min(self.max_workers, old_w + 1)
                action = f"AI {old_w}->{self._workers} (clean {throughput:.1f} exp/min)"
            elif throughput >= self._last_clean_throughput * (1.0 + self.plateau_gain_ratio):
                self._last_clean_throughput = throughput
                self._workers = min(self.max_workers, old_w + 1)
                action = f"AI {old_w}->{self._workers} (gain {throughput:.1f} exp/min)"
            else:
                action = (
                    f"HOLD {self._workers} "
                    f"(plateau {throughput:.1f} vs {self._last_clean_throughput:.1f} exp/min)"
                )

            self._last_action = action
            self._window_start = now
            self._window_completions = 0
            self._window_real_completions = 0
            self._window_rate_limits = 0
            self._window_timeouts = 0
            self._window_other_errors = 0
            self._window_retries = 0
            return (self._workers, action)


def _init_worker_process(
    api_key: str,
    session_state: _AuthorizedSessionState | None = None,
) -> None:
    """Windows spawn-safe ProcessPoolExecutor initializer reusing parent auth session."""
    global _WORKER_CLIENT, _WORKER_API_KEY, _WORKER_SESSION_UUID
    _WORKER_API_KEY = api_key
    _WORKER_SESSION_UUID = session_state.session_uuid if session_state is not None else ""
    try:
        from thetadata.client import ThetaClient

        if session_state is not None and session_state.session_uuid:
            proxy = _build_authorized_client_proxy(session_state)
            _WORKER_CLIENT = ThetaClient(
                existing_authorized_client=cast(Any, proxy),
                dataframe_type="pandas",
            )
        else:
            _WORKER_CLIENT = ThetaClient(api_key=api_key, dataframe_type="pandas")
    except Exception as exc:
        redacted = _redact_secrets(str(exc), api_key, _WORKER_SESSION_UUID)
        raise RuntimeError(f"Worker ThetaClient init failed: {redacted}") from None


def _run_process_job(job: _ProcessJob) -> tuple[date, int, str | None, list[str]]:
    """Execute one expiration download inside a worker process and return retry kinds."""
    retry_kinds: list[str] = []

    def _collect_retry(exc: Exception, attempt: int, delay: float) -> None:
        del attempt, delay
        retry_kinds.append(_classify_error(exc))

    exp_d, row_cnt, err = _download_single_expiration(
        client=_WORKER_CLIENT,
        symbol=job.symbol,
        expiration=job.expiration,
        win_start=job.win_start,
        win_end=job.win_end,
        interval=job.interval,
        strike_range=job.strike_range,
        include_ohlc=job.include_ohlc,
        cache_path=job.cache_path,
        api_key=_WORKER_API_KEY,
        session_uuid=_WORKER_SESSION_UUID,
        strict_cache_meta=job.strict_cache_meta,
        on_retry=_collect_retry,
    )
    return (exp_d, row_cnt, err, retry_kinds)


def _coerce_stat_to_et(val: Any, arrow_type: pa.DataType) -> pd.Timestamp:
    if isinstance(val, int):
        unit = getattr(arrow_type, "unit", "ns")
        ts = pd.Timestamp(val, unit=unit, tz="UTC")
        return cast(pd.Timestamp, ts.tz_convert("America/New_York"))
    ts = pd.Timestamp(val)
    if ts.tzinfo is None:
        if pa.types.is_timestamp(arrow_type) and arrow_type.tz is not None:
            return cast(pd.Timestamp, ts.tz_localize("UTC").tz_convert("America/New_York"))
        return cast(pd.Timestamp, ts.tz_localize("America/New_York"))
    return cast(pd.Timestamp, ts.tz_convert("America/New_York"))


def _read_parquet_et_bounds(c_path: Path) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Return ``(min_as_of_et, max_as_of_et)`` for a cached Parquet file."""
    pf = pq.ParquetFile(c_path)
    if pf.metadata is None or pf.metadata.num_rows <= 0:
        return None

    col_idx = pf.schema_arrow.get_field_index("as_of_et")
    if col_idx >= 0:
        arrow_type = pf.schema_arrow.field(col_idx).type
        min_et: pd.Timestamp | None = None
        max_et: pd.Timestamp | None = None
        stats_ok = True
        for rg_idx in range(pf.metadata.num_row_groups):
            col_meta = pf.metadata.row_group(rg_idx).column(col_idx)
            stats = col_meta.statistics
            if stats is None or not stats.has_min_max:
                stats_ok = False
                break
            rg_min = _coerce_stat_to_et(stats.min, arrow_type)
            rg_max = _coerce_stat_to_et(stats.max, arrow_type)
            if min_et is None or rg_min < min_et:
                min_et = rg_min
            if max_et is None or rg_max > max_et:
                max_et = rg_max
        if stats_ok and min_et is not None and max_et is not None:
            return (min_et, max_et)

    ts_frame = pd.read_parquet(c_path, columns=["as_of_et"])
    if ts_frame.empty:
        return None
    ts_idx = _normalize_to_et_index(ts_frame["as_of_et"])
    return (cast(pd.Timestamp, ts_idx.min()), cast(pd.Timestamp, ts_idx.max()))


def _iter_year_months(start_ym: tuple[int, int], end_ym: tuple[int, int]) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    y, m = start_ym
    end_y, end_m = end_ym
    while (y, m) <= (end_y, end_m):
        months.append((y, m))
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
    return months


def merge_cached_parquets_streaming(
    cache_paths: Sequence[Path],
    final_path: Path,
    *,
    compression: str = "snappy",
) -> int:
    """Merge cached expiration Parquets chronologically month-by-month with atomic commit."""
    month_to_files: dict[tuple[int, int], list[Path]] = {}
    skipped_corrupt: set[Path] = set()
    for c_path in cache_paths:
        try:
            if not c_path.exists() or c_path.stat().st_size <= 0:
                continue
            bounds = _read_parquet_et_bounds(c_path)
        except Exception as exc:
            if c_path not in skipped_corrupt:
                skipped_corrupt.add(c_path)
                print(
                    f"[MERGE] WARNING: Skipping corrupt/unreadable cache file {c_path}: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            continue
        if bounds is None:
            continue
        min_et, max_et = bounds
        for ym in _iter_year_months((min_et.year, min_et.month), (max_et.year, max_et.month)):
            month_to_files.setdefault(ym, []).append(c_path)

    if not month_to_files:
        return 0

    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_path.with_name(
        f"{final_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    total_rows = 0
    writer: pq.ParquetWriter | None = None
    writer_schema: pa.Schema | None = None
    try:
        for year, month in sorted(month_to_files):
            month_start = cast(
                pd.Timestamp, pd.Timestamp(year=year, month=month, day=1, tz="America/New_York")
            )
            next_y, next_m = (year + 1, 1) if month == 12 else (year, month + 1)
            month_end = cast(
                pd.Timestamp,
                pd.Timestamp(year=next_y, month=next_m, day=1, tz="America/New_York"),
            )

            month_parts: list[pd.DataFrame] = []
            for c_path in month_to_files[(year, month)]:
                if c_path in skipped_corrupt:
                    continue
                try:
                    part = pd.read_parquet(c_path)
                except Exception as exc:
                    if c_path not in skipped_corrupt:
                        skipped_corrupt.add(c_path)
                        print(
                            f"[MERGE] WARNING: Skipping corrupt/unreadable cache file {c_path}: "
                            f"{type(exc).__name__}: {exc}",
                            flush=True,
                        )
                    continue
                if part.empty:
                    continue
                part_ts = _normalize_to_et_index(part["as_of_et"])
                mask = (part_ts >= month_start) & (part_ts < month_end)
                if bool(np.any(mask)):
                    sliced = cast(pd.DataFrame, part.loc[mask].copy())
                    sliced["as_of_et"] = part_ts[mask]
                    month_parts.append(sliced)

            if not month_parts:
                continue

            month_df = (
                month_parts[0]
                if len(month_parts) == 1
                else pd.concat(month_parts, ignore_index=True)
            )
            month_df = month_df.sort_values(by=_SORT_COLS, kind="mergesort").reset_index(drop=True)

            if writer is None:
                table = pa.Table.from_pandas(month_df, preserve_index=False)
                writer_schema = table.schema
                writer = pq.ParquetWriter(tmp_path, writer_schema, compression=compression)
            else:
                table = pa.Table.from_pandas(month_df, schema=writer_schema, preserve_index=False)
            writer.write_table(table)
            total_rows += len(month_df)

        if writer is not None:
            writer.close()
            writer = None
            os.replace(tmp_path, final_path)
        else:
            with contextlib.suppress(OSError):
                if tmp_path.exists():
                    tmp_path.unlink()
    except BaseException:
        if writer is not None:
            with contextlib.suppress(Exception):
                writer.close()
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise

    return total_rows


def _execute_symbol_jobs(
    *,
    sym: str,
    pending_jobs: list[tuple[date, date, date, Path]],
    total_jobs: int,
    cached_count: int,
    client: Any,
    interval: str,
    strike_range: int,
    include_ohlc: bool,
    api_key: str,
    strict_cache_meta: bool,
    adaptive: bool,
    start_workers: int,
    min_workers: int,
    max_workers: int,
    processes: int,
    max_requeue: int,
) -> tuple[int, dict[date, tuple[date, date, int, str]]]:
    """Run continuous sliding-window downloads via ThreadPoolExecutor or ProcessPoolExecutor."""
    if not pending_jobs:
        return (0, {})

    use_processes = processes > 1
    if adaptive:
        eff_max = min(max_workers, processes) if use_processes else max_workers
        eff_min = min(min_workers, eff_max)
        eff_start = max(eff_min, min(eff_max, start_workers))
        controller: AdaptiveConcurrencyController | None = AdaptiveConcurrencyController(
            start_workers=eff_start,
            min_workers=eff_min,
            max_workers=eff_max,
        )
        pool_size = eff_max
    else:
        controller = None
        pool_size = processes if use_processes else max(1, start_workers)

    queue: deque[tuple[date, date, date, Path]] = deque(pending_jobs)
    attempts: dict[date, int] = {}
    permanent_failures: dict[date, tuple[date, date, int, str]] = {}
    completed_ok = 0
    done_total = cached_count
    session_state = _extract_authorized_session_state(client, api_key)
    session_uuid = session_state.session_uuid if session_state is not None else ""

    if use_processes:
        executor: ThreadPoolExecutor | ProcessPoolExecutor = ProcessPoolExecutor(
            max_workers=pool_size,
            initializer=_init_worker_process,
            initargs=(api_key, session_state),
        )
    else:
        executor = ThreadPoolExecutor(max_workers=pool_size)

    in_flight: dict[Future[Any], tuple[date, date, date, Path]] = {}
    pool_broken = False

    def _abort_broken_pool(
        exc: BrokenProcessPool,
        active_job: tuple[date, date, date, Path] | None,
    ) -> None:
        nonlocal pool_broken
        pool_broken = True
        redacted = _redact_secrets(f"{type(exc).__name__}: {exc}", api_key, session_uuid)
        print(f"[{sym}] BrokenProcessPool ERROR: {redacted}", flush=True)
        unfinished: list[tuple[date, date, date, Path]] = []
        if active_job is not None:
            unfinished.append(active_job)
        unfinished.extend(in_flight.values())
        unfinished.extend(queue)
        for f_pending in in_flight:
            f_pending.cancel()
        in_flight.clear()
        queue.clear()
        for u_exp, u_start, u_end, _ in unfinished:
            if u_exp in permanent_failures:
                continue
            tries = attempts.get(u_exp, 0) + 1
            attempts[u_exp] = tries
            permanent_failures[u_exp] = (u_start, u_end, tries, redacted)

    try:
        while queue or in_flight:
            while queue and len(in_flight) < (
                controller.current_workers if controller is not None else pool_size
            ):
                if controller is not None:
                    controller.wait_if_cooling_down()
                    if len(in_flight) >= controller.current_workers:
                        break
                job = queue.popleft()
                exp_d, w_start, w_end, c_path = job
                if use_processes:
                    pjob = _ProcessJob(
                        symbol=sym,
                        expiration=exp_d,
                        win_start=w_start,
                        win_end=w_end,
                        interval=interval,
                        strike_range=strike_range,
                        include_ohlc=include_ohlc,
                        cache_path=c_path,
                        strict_cache_meta=strict_cache_meta,
                    )
                    try:
                        fut = executor.submit(_run_process_job, pjob)
                    except BrokenProcessPool as exc:
                        _abort_broken_pool(exc, job)
                        break
                else:
                    fut = executor.submit(
                        _download_single_expiration,
                        client=client,
                        symbol=sym,
                        expiration=exp_d,
                        win_start=w_start,
                        win_end=w_end,
                        interval=interval,
                        strike_range=strike_range,
                        include_ohlc=include_ohlc,
                        cache_path=c_path,
                        api_key=api_key,
                        session_uuid=session_uuid,
                        strict_cache_meta=strict_cache_meta,
                        on_retry=controller.record_retry if controller is not None else None,
                        cooldown_wait=(
                            controller.wait_if_cooling_down if controller is not None else None
                        ),
                    )
                in_flight[fut] = job

            if pool_broken or not in_flight:
                break

            done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done_futs:
                job = in_flight.pop(fut)
                exp_d, w_start, w_end, _ = job
                retry_kinds: list[str] = []
                try:
                    res = fut.result()
                    if use_processes:
                        _, row_cnt, err, retry_kinds = res
                    else:
                        _, row_cnt, err = res
                except BrokenProcessPool as exc:
                    _abort_broken_pool(exc, job)
                    break
                except Exception as exc:
                    row_cnt = 0
                    err = _redact_secrets(_format_exception_error(exc), api_key, session_uuid)

                if controller is not None:
                    for rk in retry_kinds:
                        controller.record_retry_kind(rk)

                if err is not None:
                    redacted_err = _redact_secrets(err, api_key, session_uuid)
                    tries = attempts.get(exp_d, 0) + 1
                    attempts[exp_d] = tries
                    if tries <= max_requeue and not _is_non_retryable_message(redacted_err):
                        queue.append(job)
                    else:
                        permanent_failures[exp_d] = (w_start, w_end, tries, redacted_err)
                        print(f"[{sym}] {exp_d} ERROR: {redacted_err}", flush=True)
                    if controller is not None:
                        _, action = controller.record_completion(ok=False, err=redacted_err)
                        if action is not None:
                            print(f"[{sym}] AIMD: {action}", flush=True)
                else:
                    completed_ok += 1
                    done_total += 1
                    no_data = row_cnt == 0
                    if controller is not None:
                        _, action = controller.record_completion(ok=True, no_data=no_data)
                        if action is not None:
                            print(f"[{sym}] AIMD: {action}", flush=True)
                    if done_total % 10 == 0 or (not queue and not in_flight):
                        status = "cached" if row_cnt == -1 else f"{row_cnt} rows"
                        print(
                            f"[{sym}] {done_total}/{total_jobs} ({exp_d}: {status})",
                            flush=True,
                        )
    finally:
        executor.shutdown(wait=True, cancel_futures=pool_broken)

    return (completed_ok, permanent_failures)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download ThetaData intraday option chains for HistoricalChainFileAdapter."
    )
    parser.add_argument("--symbols", nargs="+", default=["SPY", "QQQ"])
    parser.add_argument("--start-date", type=str, default="2026-06-01")
    parser.add_argument("--end-date", type=str, default="2026-12-17")
    parser.add_argument("--max-dte", type=int, default=14)
    parser.add_argument("--interval", type=str, default="5m")
    parser.add_argument("--strike-range", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-ohlc", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("./data/option_chains"))
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="ThetaData API key (prefer THETADATA_API_KEY in .env/environment over CLI flags).",
    )
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Enable continuous sliding-window AIMD concurrency controller.",
    )
    parser.add_argument(
        "--start-workers",
        type=int,
        default=None,
        help="Initial concurrency when --adaptive is enabled (defaults to --workers).",
    )
    parser.add_argument("--min-workers", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=32)
    parser.add_argument(
        "--processes",
        type=int,
        default=1,
        help="Worker process count (1=in-process threads; >1=spawn ProcessPoolExecutor).",
    )
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--newest-first", action="store_true")
    parser.add_argument(
        "--strict-cache-meta",
        action="store_true",
        help="Invalidate legacy cached Parquet files missing coverage metadata.",
    )
    parser.add_argument(
        "--max-requeue",
        type=int,
        default=2,
        help="Maximum requeue attempts per failed expiration.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    api_key = args.api_key or os.environ.get("THETADATA_API_KEY", "").strip()
    if not api_key:
        print("ERROR: Set THETADATA_API_KEY in environment/.env or pass --api-key.", flush=True)
        return 1

    from thetadata.client import ThetaClient

    start_d = datetime.strptime(args.start_date, "%Y-%m-%d").date()
    end_d = datetime.strptime(args.end_date, "%Y-%m-%d").date()
    max_exp_d = end_d + timedelta(days=int(args.max_dte))
    include_ohlc = not args.skip_ohlc
    strike_range = int(args.strike_range)
    strict_cache_meta = bool(args.strict_cache_meta)
    start_workers = (
        int(args.start_workers) if args.start_workers is not None else max(1, int(args.workers))
    )
    min_workers = max(1, int(args.min_workers))
    max_workers = max(min_workers, int(args.max_workers))
    processes = max(1, int(args.processes))
    max_requeue = max(0, int(args.max_requeue))

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        client: Any = ThetaClient(api_key=api_key, dataframe_type="pandas")
    except Exception as exc:
        print(
            f"ERROR: Failed to initialize ThetaClient: {_redact_secret(str(exc), api_key)}",
            flush=True,
        )
        return 1

    main_session = _extract_authorized_session_state(client, api_key)
    main_session_uuid = main_session.session_uuid if main_session is not None else ""
    any_permanent_failures = False

    for raw_sym in args.symbols:
        sym = raw_sym.strip().upper()
        try:
            exps_df = cast(
                pd.DataFrame,
                _with_retry(functools.partial(client.option_list_expirations, symbol=sym)),
            )
        except Exception as exc:
            redacted_list_err = _redact_secrets(str(exc), api_key, main_session_uuid)
            print(
                f"ERROR: [{sym}] Failed to list expirations: {redacted_list_err}",
                flush=True,
            )
            return 1
        exp_idx = pd.DatetimeIndex(pd.to_datetime(exps_df["expiration"]))
        all_exps = sorted(set(exp_idx.date.tolist()))
        target_exps = [d for d in all_exps if start_d <= d <= max_exp_d]
        print(
            f"[{sym}] {len(target_exps)} expirations in "
            f"[{start_d}..{max_exp_d}] (interval={args.interval}, strike_range={strike_range})",
            flush=True,
        )

        cache_dir = out_dir / "_cache" / sym
        all_jobs: list[tuple[date, date, date, Path]] = []
        pending_jobs: list[tuple[date, date, date, Path]] = []
        cached_count = 0
        for exp_d in target_exps:
            w_start = max(start_d, exp_d - timedelta(days=int(args.max_dte)))
            w_end = min(end_d, exp_d)
            if w_start > w_end:
                continue
            c_path = cache_dir / f"{exp_d:%Y-%m-%d}.parquet"
            job = (exp_d, w_start, w_end, c_path)
            all_jobs.append(job)
            if _is_valid_cache_file(
                c_path,
                win_start=w_start,
                win_end=w_end,
                interval=args.interval,
                strike_range=strike_range,
                include_ohlc=include_ohlc,
                strict_cache_meta=strict_cache_meta,
            ):
                cached_count += 1
            else:
                pending_jobs.append(job)

        if args.newest_first:
            pending_jobs.sort(key=lambda item: item[0], reverse=True)

        print(
            f"[{sym}] {cached_count}/{len(all_jobs)} cached, {len(pending_jobs)} pending",
            flush=True,
        )

        _, permanent_failures = _execute_symbol_jobs(
            sym=sym,
            pending_jobs=pending_jobs,
            total_jobs=len(all_jobs),
            cached_count=cached_count,
            client=client,
            interval=args.interval,
            strike_range=strike_range,
            include_ohlc=include_ohlc,
            api_key=api_key,
            strict_cache_meta=strict_cache_meta,
            adaptive=bool(args.adaptive),
            start_workers=start_workers,
            min_workers=min_workers,
            max_workers=max_workers,
            processes=processes,
            max_requeue=max_requeue,
        )

        failed_path = out_dir / f"{sym}_failed_expirations.json"
        if permanent_failures:
            any_permanent_failures = True
            failure_records = [
                {
                    "expiration": exp_d.isoformat(),
                    "win_start": w_start.isoformat(),
                    "win_end": w_end.isoformat(),
                    "attempts": tries,
                    "error": _redact_secrets(err_msg, api_key, main_session_uuid),
                }
                for exp_d, (w_start, w_end, tries, err_msg) in sorted(permanent_failures.items())
            ]
            _write_json_atomic(
                {
                    "symbol": sym,
                    "failed_count": len(failure_records),
                    "failures": failure_records,
                },
                failed_path,
            )
            print(
                f"[{sym}] Wrote {len(failure_records)} permanent failures -> {failed_path}",
                flush=True,
            )
        else:
            with contextlib.suppress(OSError):
                if failed_path.exists():
                    failed_path.unlink()

        if args.skip_merge:
            continue

        final_path = out_dir / f"{sym}_chains.parquet"
        merged_rows = merge_cached_parquets_streaming(
            [c_path for _, _, _, c_path in all_jobs],
            final_path,
        )
        if merged_rows == 0:
            print(
                f"[{sym}] WARNING: No chain rows downloaded (errors={len(permanent_failures)}).",
                flush=True,
            )
            continue

        print(
            f"[{sym}] Saved {merged_rows:,} rows -> {final_path} "
            f"(errors={len(permanent_failures)})",
            flush=True,
        )

    return 1 if any_permanent_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
