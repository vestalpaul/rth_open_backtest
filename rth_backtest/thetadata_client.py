"""Unified ThetaData v3 client: Direct Python SDK (gRPC), Local REST v3, and WebSocket FPSS.

Supports all 83 ThetaData v3 endpoints via the direct ``thetadata`` Python SDK (no Terminal
required), plus optional local Theta Terminal v3 management, REST v3 access, and real-time
WebSocket streaming (``ws://127.0.0.1:25520/v1/events``).

Invariants enforced:
- Single-session safety: authenticate once per process (or inherit via
  ``existing_authorized_client``); never spawn competing sessions concurrently.
- Secret redaction: ``api_key`` and ``session_uuid`` (raw and URL-encoded) are scrubbed from
  error messages before surfacing.
- Account-wide concurrency limiting: semaphore sized to the account's highest subscription
  tier (FREE=1, VALUE=2, STANDARD=4, PRO=8).
- Localhost IP consistency: REST requests normalize ``localhost`` -> ``127.0.0.1`` to prevent
  Theta Terminal HTTP ``476 WRONG_IP`` errors.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import os
import random
import re
import subprocess
import threading
import time as pytime
import urllib.parse
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

import httpx
import pandas as pd
from dotenv import load_dotenv

T = TypeVar("T")
DataFrameBackend = Literal["polars", "pandas"]

TIER_NAMES: dict[int, str] = {
    0: "FREE",
    1: "VALUE",
    2: "STANDARD",
    3: "PRO",
}

TIER_CONCURRENCY: dict[int, int] = {
    0: 1,
    1: 2,
    2: 4,
    3: 8,
}

_NON_RETRYABLE_CLASS_NAMES = frozenset(
    {
        "NoDataFoundError",
        "AuthenticationError",
        "InvalidArgumentError",
        "PermissionError",
        "ValueError",
        "TypeError",
        "AttributeError",
    }
)
_NON_RETRYABLE_TOKENS = (
    "NOT_FOUND",
    "NO DATA FOUND",
    "INVALID_ARGUMENT",
    "PERMISSION_DENIED",
    "UNAUTHENTICATED",
    "401 UNAUTHORIZED",
    "403 FORBIDDEN",
    "471",
    "472",
    "473",
    "476",
    "478",
)


def tier_name(level: int | str | None) -> str:
    """Convert a numeric or string ThetaData subscription tier to its canonical label."""
    if level is None:
        return "UNKNOWN"
    if isinstance(level, int):
        return TIER_NAMES.get(level, f"TIER_{level}")
    text = str(level).strip().upper()
    if text.isdigit():
        return TIER_NAMES.get(int(text), f"TIER_{text}")
    return text or "UNKNOWN"


def tier_rank(level: int | str | None) -> int:
    """Return numeric tier rank (0=FREE, 1=VALUE, 2=STANDARD, 3=PRO)."""
    if isinstance(level, int):
        return max(0, min(3, level))
    if level is None:
        return 0
    text = str(level).strip().upper()
    if text.isdigit():
        return max(0, min(3, int(text)))
    reverse = {name: rank for rank, name in TIER_NAMES.items()}
    return reverse.get(text, 0)


def max_concurrent_for_tiers(*levels: int | str | None) -> int:
    """Return account-wide concurrency cap from the highest subscription tier (non-stacking)."""
    highest = max((tier_rank(lvl) for lvl in levels), default=0)
    return TIER_CONCURRENCY.get(highest, 1)


def _percent_encoded_pattern(encoded: str) -> str:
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


def redact_secrets(text: str, *secrets: str) -> str:
    """Scrub raw and URL-encoded occurrences of every non-empty secret from ``text``."""
    out = text
    for secret in secrets:
        if not secret:
            continue
        out = out.replace(secret, "<REDACTED>")
        for variant in dict.fromkeys(
            (
                urllib.parse.quote(secret, safe=""),
                urllib.parse.quote_plus(secret, safe=""),
            )
        ):
            if variant and variant != secret:
                out = re.sub(_percent_encoded_pattern(variant), "<REDACTED>", out)
    return out


def extract_session_uuid(client: Any) -> str:
    """Safely extract ``client.auth_token.session_uuid`` when present."""
    if client is None:
        return ""
    auth_token = getattr(client, "auth_token", None)
    raw_uuid = getattr(auth_token, "session_uuid", None)
    return raw_uuid.strip() if isinstance(raw_uuid, str) else ""


def is_non_retryable_error(exc: BaseException) -> bool:
    """Return True when ``exc`` should fast-fail with zero retries."""
    if any(cls.__name__ in _NON_RETRYABLE_CLASS_NAMES for cls in type(exc).__mro__):
        return True
    code_fn = getattr(exc, "code", None)
    if callable(code_fn):
        with contextlib.suppress(Exception):
            code_upper = str(code_fn()).upper()
            if any(tok in code_upper for tok in _NON_RETRYABLE_TOKENS):
                return True
    msg_upper = str(exc).upper()
    return any(tok in msg_upper for tok in _NON_RETRYABLE_TOKENS)


def normalize_api_key(raw_key: str) -> str:
    """Normalize a ThetaData API key (trim whitespace; normalize ``td1_prod <hex>`` typo)."""
    cleaned = raw_key.strip()
    if re.fullmatch(r"td1_(?:prod|stage)\s+[0-9a-fA-F]{16,64}", cleaned):
        cleaned = re.sub(r"\s+", "_", cleaned, count=1)
    return cleaned


def strike_to_tenths_of_cent(strike_dollars: float) -> int:
    """Convert dollar strike (e.g. ``140.0``) to ThetaData WS tenths-of-a-cent (``140000``)."""
    if strike_dollars <= 0:
        raise ValueError(f"Strike must be positive, got {strike_dollars}")
    return int(round(float(strike_dollars) * 1000.0))


def format_ws_expiration(expiration: date | str | int) -> int:
    """Convert ``date``/``YYYY-MM-DD``/``YYYYMMDD`` to integer ``YYYYMMDD`` for WS payloads."""
    if isinstance(expiration, int):
        if 19000101 <= expiration <= 21991231:
            return expiration
        raise ValueError(f"Invalid integer expiration: {expiration}")
    if isinstance(expiration, date):
        return int(expiration.strftime("%Y%m%d"))
    text = expiration.strip().replace("-", "")
    if len(text) != 8 or not text.isdigit():
        raise ValueError(f"Invalid expiration format: {expiration!r}")
    return int(text)


def normalize_terminal_base_url(base_url: str) -> str:
    """Ensure local terminal URL uses ``127.0.0.1`` (avoiding HTTP 476 WRONG_IP mismatches)."""
    parsed = urllib.parse.urlsplit(base_url.strip())
    host = parsed.hostname or "127.0.0.1"
    if host.lower() == "localhost":
        host = "127.0.0.1"
    port = f":{parsed.port}" if parsed.port is not None else ""
    netloc = f"{host}{port}"
    scheme = parsed.scheme or "http"
    path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((scheme, netloc, path, "", ""))


@dataclass(frozen=True)
class AccountInfo:
    """Authenticated ThetaData account metadata and effective concurrency limit."""

    mdds_type: str
    mdds_host: str
    stock_tier: str
    options_tier: str
    index_tier: str
    stock_level: int
    options_level: int
    index_level: int
    max_concurrent_requests: int


class ThetaDataSession:
    """Context-managed wrapper over ``thetadata.ThetaClient`` with concurrency & retry safety.

    Provides typed convenience methods for common workflows plus ``call(method, **kwargs)``
    to access all 83 direct gRPC endpoints with automatic concurrency gating, retries, and
    secret redaction.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        dotenv_path: Path | str | None = None,
        existing_authorized_client: Any | None = None,
        dataframe_type: DataFrameBackend = "polars",
        mdds_type: str | None = None,
        timeout: float | None = 60.0,
        retries: int = 3,
        base_delay: float = 1.5,
        client: Any | None = None,
    ) -> None:
        self._owns_client = client is None and existing_authorized_client is None
        self._retries = max(1, int(retries))
        self._base_delay = max(0.0, float(base_delay))
        self._closed = False

        if client is not None:
            self._client = client
            raw_key = api_key or str(getattr(client, "api_key", "") or "")
            self._api_key = normalize_api_key(raw_key)
        else:
            load_dotenv(dotenv_path=dotenv_path)
            resolved_key = normalize_api_key(api_key or os.environ.get("THETADATA_API_KEY", ""))
            self._api_key = resolved_key

            td_mod = importlib.import_module("thetadata")
            theta_cls = td_mod.ThetaClient
            init_kwargs: dict[str, Any] = {"dataframe_type": dataframe_type}
            if mdds_type is not None:
                init_kwargs["mdds_type"] = mdds_type
            sig = inspect.signature(theta_cls.__init__)
            if "timeout" in sig.parameters and timeout is not None:
                init_kwargs["timeout"] = timeout

            if existing_authorized_client is not None:
                init_kwargs["existing_authorized_client"] = existing_authorized_client
            elif resolved_key:
                init_kwargs["api_key"] = resolved_key
            elif dotenv_path is not None:
                init_kwargs["dotenv_path"] = dotenv_path

            try:
                self._client = theta_cls(**init_kwargs)
            except Exception as exc:
                safe_msg = redact_secrets(str(exc), self._api_key)
                raise RuntimeError(f"Failed to initialize ThetaClient: {safe_msg}") from None

        self._session_uuid = extract_session_uuid(self._client)
        self._account = self._build_account_info()
        self._semaphore = threading.BoundedSemaphore(self._account.max_concurrent_requests)

    def _build_account_info(self) -> AccountInfo:
        stock_raw = getattr(self._client, "stock_subscription", 0)
        options_raw = getattr(self._client, "options_subscription", 0)
        index_raw = getattr(self._client, "index_subscription", 0)
        s_lvl = tier_rank(stock_raw)
        o_lvl = tier_rank(options_raw)
        i_lvl = tier_rank(index_raw)
        return AccountInfo(
            mdds_type=str(getattr(self._client, "mdds_type", "PROD") or "PROD"),
            mdds_host=str(getattr(self._client, "mdds_host", "mdds-01.thetadata.us") or ""),
            stock_tier=tier_name(stock_raw),
            options_tier=tier_name(options_raw),
            index_tier=tier_name(index_raw),
            stock_level=s_lvl,
            options_level=o_lvl,
            index_level=i_lvl,
            max_concurrent_requests=max_concurrent_for_tiers(s_lvl, o_lvl, i_lvl),
        )

    @property
    def client(self) -> Any:
        """Underlying ``thetadata.ThetaClient`` instance."""
        return self._client

    @property
    def account(self) -> AccountInfo:
        """Authenticated account subscription tiers and concurrency cap."""
        return self._account

    @classmethod
    def list_methods(cls, *, name_filter: str | None = None) -> list[tuple[str, str]]:
        """List available public ``ThetaClient`` methods and their signatures."""
        td_mod = importlib.import_module("thetadata")
        theta_cls = td_mod.ThetaClient
        needle = (name_filter or "").strip().lower()
        out: list[tuple[str, str]] = []
        for name in sorted(dir(theta_cls)):
            if name.startswith("_") or name == "close":
                continue
            attr = getattr(theta_cls, name, None)
            if not callable(attr):
                continue
            if needle and needle not in name.lower():
                continue
            sig = str(inspect.signature(attr))
            out.append((name, sig))
        return out

    def close(self) -> None:
        """Close the underlying gRPC channel if owned by this session."""
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            close_fn = getattr(self._client, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()

    def __enter__(self) -> ThetaDataSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def call(
        self,
        method_name: str,
        /,
        *,
        retries: int | None = None,
        base_delay: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Invoke any ``ThetaClient`` endpoint with concurrency gating, retry, and redaction."""
        if self._closed:
            raise RuntimeError("ThetaDataSession is closed.")
        fn = getattr(self._client, method_name, None)
        if not callable(fn):
            raise AttributeError(f"Unknown ThetaClient method: {method_name!r}")

        attempts = max(1, self._retries if retries is None else int(retries))
        delay_base = self._base_delay if base_delay is None else max(0.0, float(base_delay))

        def _invoke() -> Any:
            with self._semaphore:
                return fn(**kwargs)

        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                return _invoke()
            except Exception as exc:
                last_exc = exc
                if is_non_retryable_error(exc) or attempt + 1 >= attempts:
                    safe = redact_secrets(str(exc), self._api_key, self._session_uuid)
                    raise RuntimeError(
                        f"ThetaData {method_name} failed ({type(exc).__name__}): {safe}"
                    ) from None
                raw_delay = delay_base * (2**attempt)
                pytime.sleep(random.uniform(0.5 * raw_delay, 1.5 * raw_delay))
        if last_exc is not None:
            safe = redact_secrets(str(last_exc), self._api_key, self._session_uuid)
            raise RuntimeError(f"ThetaData {method_name} failed: {safe}") from None
        raise RuntimeError(f"ThetaData {method_name} exited unexpectedly.")

    # Convenience wrappers for common multi-asset queries
    def calendar_open_today(self) -> Any:
        return self.call("calendar_open_today")

    def interest_rate_eod(self, symbol: str, start_date: date, end_date: date) -> Any:
        return self.call(
            "interest_rate_history_eod",
            symbol=symbol.strip().upper(),
            start_date=start_date,
            end_date=end_date,
        )

    def option_expirations(self, symbol: str) -> Any:
        return self.call("option_list_expirations", symbol=symbol.strip().upper())

    def option_strikes(self, symbol: str, expiration: date | str) -> Any:
        return self.call(
            "option_list_strikes",
            symbol=symbol.strip().upper(),
            expiration=expiration,
        )

    def option_snapshot_greeks(
        self,
        symbol: str,
        expiration: date | str = "*",
        *,
        strike: float | str = "*",
        right: str = "both",
        binomial: bool = False,
        implied_vol_method: str | None = None,
    ) -> Any:
        method = (
            "option_snapshot_binomial_greeks_first_order"
            if binomial
            else "option_snapshot_greeks_first_order"
        )
        params: dict[str, Any] = {
            "symbol": symbol.strip().upper(),
            "expiration": expiration,
            "strike": strike,
            "right": right,
        }
        if implied_vol_method is not None:
            params["implied_vol_method"] = implied_vol_method
        return self.call(method, **params)

    def option_history_greeks(
        self,
        symbol: str,
        expiration: date | str,
        start_date: date,
        end_date: date,
        *,
        interval: str = "5m",
        strike_range: int | None = None,
        binomial: bool = False,
    ) -> Any:
        method = (
            "option_history_binomial_greeks_first_order"
            if binomial
            else "option_history_greeks_first_order"
        )
        params: dict[str, Any] = {
            "symbol": symbol.strip().upper(),
            "expiration": expiration,
            "start_date": start_date,
            "end_date": end_date,
            "interval": interval,
        }
        if strike_range is not None:
            params["strike_range"] = strike_range
        return self.call(method, **params)

    def index_price_history(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        *,
        interval: str = "1m",
    ) -> Any:
        return self.call(
            "index_history_price",
            symbol=symbol.strip().upper().lstrip("$"),
            start_date=start_date,
            end_date=end_date,
            interval=interval,
        )

    def stock_eod(self, symbol: str, start_date: date, end_date: date) -> Any:
        return self.call(
            "stock_history_eod",
            symbol=symbol.strip().upper(),
            start_date=start_date,
            end_date=end_date,
        )


class ThetaTerminalClient:
    """HTTP client and lifecycle helper for local Theta Terminal v3 (``127.0.0.1:25503``)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:25503/v3",
        *,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = normalize_terminal_base_url(base_url)
        self._owns_http = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout)

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> ThetaTerminalClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _url(self, path: str) -> str:
        clean = path.strip()
        if not clean.startswith("/"):
            clean = f"/{clean}"
        return f"{self.base_url}{clean}"

    def mdds_status(self) -> str:
        """Query ``/v3/terminal/mdds/status``; returns ``OFFLINE`` when unreachable."""
        try:
            resp = self._http.get(self._url("/terminal/mdds/status"), timeout=3.0)
            resp.raise_for_status()
            return resp.text.strip()
        except Exception:
            return "OFFLINE"

    def fpss_status(self) -> str:
        """Query ``/v3/terminal/fpss/status``; returns ``OFFLINE`` when unreachable."""
        try:
            resp = self._http.get(self._url("/terminal/fpss/status"), timeout=3.0)
            resp.raise_for_status()
            return resp.text.strip()
        except Exception:
            return "OFFLINE"

    def shutdown(self) -> str:
        """Request graceful shutdown via ``/v3/terminal/shutdown``."""
        resp = self._http.get(self._url("/terminal/shutdown"), timeout=5.0)
        resp.raise_for_status()
        return resp.text.strip()

    def get(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        response_format: Literal["json", "csv", "ndjson"] = "json",
    ) -> Any:
        """Execute a GET request against any v3 REST endpoint."""
        query: dict[str, Any] = dict(params or {})
        query.setdefault("format", response_format)
        resp = self._http.get(self._url(path), params=query)
        resp.raise_for_status()
        if response_format == "json":
            return resp.json()
        return resp.text

    @staticmethod
    def start_local(
        *,
        jar_path: Path,
        dotenv_dir: Path,
        foreground: bool = False,
        wait_seconds: float = 30.0,
        base_url: str = "http://127.0.0.1:25503/v3",
    ) -> tuple[subprocess.Popen[str] | None, str]:
        """Start ``ThetaTerminalv3.jar`` reading ``THETADATA_API_KEY`` from ``dotenv_dir/.env``."""
        if not jar_path.exists():
            raise FileNotFoundError(
                f"ThetaTerminalv3.jar not found at {jar_path}. "
                "Download from https://downloads.thetadata.us/ThetaTerminalv3.jar"
            )
        cmd = ["java", "-jar", str(jar_path.resolve()), "--dotenv-dir", str(dotenv_dir.resolve())]
        if foreground:
            subprocess.run(cmd, cwd=str(jar_path.parent.resolve()), check=False)
            return None, "EXITED"

        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
                subprocess, "DETACHED_PROCESS", 0
            )
        proc = subprocess.Popen(
            cmd,
            cwd=str(jar_path.parent.resolve()),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            creationflags=creationflags,
        )
        deadline = pytime.monotonic() + max(1.0, float(wait_seconds))
        status = "STARTING"
        with ThetaTerminalClient(base_url=base_url) as client:
            while pytime.monotonic() < deadline:
                if proc.poll() is not None:
                    return proc, f"EXITED({proc.returncode})"
                status = client.mdds_status()
                if status == "CONNECTED":
                    return proc, status
                pytime.sleep(0.5)
        return proc, status


class ThetaStreamClient:
    """Async WebSocket FPSS streaming client for ``ws://127.0.0.1:25520/v1/events``.

    Maintains a single WebSocket connection (per ThetaData docs) and auto-increments the
    request ``id`` field so Theta Terminal can auto-resubscribe after reconnects.
    """

    def __init__(self, ws_url: str = "ws://127.0.0.1:25520/v1/events") -> None:
        self.ws_url = ws_url
        self._next_id = 0
        self._ws: Any = None

    def next_request_id(self) -> int:
        req_id = self._next_id
        self._next_id += 1
        return req_id

    def build_stream_payload(
        self,
        *,
        sec_type: Literal["OPTION", "STOCK", "INDEX"],
        req_type: Literal["QUOTE", "TRADE", "FULL_TRADE", "MARKET_VALUE"],
        symbol: str | None = None,
        expiration: date | str | int | None = None,
        strike: float | None = None,
        right: str | None = None,
        add: bool = True,
    ) -> dict[str, Any]:
        """Build a valid JSON subscription payload with auto-incremented ``id``."""
        sec_u = sec_type.strip().upper()
        req_u = req_type.strip().upper()
        req_id = self.next_request_id()

        if req_u == "FULL_TRADE":
            return {
                "msg_type": "STREAM_BULK",
                "sec_type": sec_u,
                "req_type": "TRADE",
                "add": bool(add),
                "id": req_id,
            }

        if not symbol or not symbol.strip():
            raise ValueError("symbol is required for non-bulk stream subscriptions.")

        contract: dict[str, Any] = {"root": symbol.strip().upper().lstrip("$")}
        if sec_u == "OPTION":
            if expiration is None or strike is None or not right:
                raise ValueError("OPTION streams require expiration, strike, and right (C/P).")
            right_u = right.strip().upper()
            if right_u in ("CALL", "C"):
                right_u = "C"
            elif right_u in ("PUT", "P"):
                right_u = "P"
            else:
                raise ValueError(f"Invalid option right: {right!r}")
            contract["expiration"] = format_ws_expiration(expiration)
            contract["strike"] = strike_to_tenths_of_cent(strike)
            contract["right"] = right_u

        # Index price stream uses req_type="TRADE" per ThetaData streaming spec.
        wire_req = "TRADE" if (sec_u == "INDEX" and req_u == "PRICE") else req_u
        return {
            "msg_type": "STREAM",
            "sec_type": sec_u,
            "req_type": wire_req,
            "add": bool(add),
            "id": req_id,
            "contract": contract,
        }

    @staticmethod
    def build_stop_all_payload() -> dict[str, str]:
        return {"msg_type": "STOP"}

    async def __aenter__(self) -> ThetaStreamClient:
        ws_mod = importlib.import_module("websockets")
        self._ws = await ws_mod.connect(self.ws_url)
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
            self._ws = None

    async def send_payload(self, payload: Mapping[str, Any]) -> None:
        if self._ws is None:
            raise RuntimeError("ThetaStreamClient is not connected; use `async with`.")
        await self._ws.send(json.dumps(payload))

    async def subscribe(
        self,
        *,
        sec_type: Literal["OPTION", "STOCK", "INDEX"],
        req_type: Literal["QUOTE", "TRADE", "FULL_TRADE", "MARKET_VALUE"],
        symbol: str | None = None,
        expiration: date | str | int | None = None,
        strike: float | None = None,
        right: str | None = None,
    ) -> int:
        payload = self.build_stream_payload(
            sec_type=sec_type,
            req_type=req_type,
            symbol=symbol,
            expiration=expiration,
            strike=strike,
            right=right,
            add=True,
        )
        await self.send_payload(payload)
        return int(payload["id"])

    async def stop_all(self) -> None:
        await self.send_payload(self.build_stop_all_payload())

    async def messages(self) -> AsyncIterator[dict[str, Any]]:
        if self._ws is None:
            raise RuntimeError("ThetaStreamClient is not connected; use `async with`.")
        while True:
            raw = await self._ws.recv()
            yield cast(dict[str, Any], json.loads(raw))


def coerce_cli_value(raw: str, *, key: str = "") -> Any:
    """Coerce a CLI ``key=value`` string into Python types expected by ``ThetaClient``."""
    val = raw.strip()
    if val == "*":
        return "*"
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("none", "null"):
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", val):
        return datetime.strptime(val, "%Y-%m-%d").date()
    if "," in val:
        return [item.strip() for item in val.split(",") if item.strip()]
    if key == "strike_range" or re.fullmatch(r"-?\d+", val):
        return int(val)
    if re.fullmatch(r"-?\d+\.\d+", val):
        return float(val)
    return val


def parse_kv_pairs(
    pairs: Sequence[str], *, method_sig: inspect.Signature | None = None
) -> dict[str, Any]:
    """Parse ``key=value`` CLI tokens, coercing list-typed snapshot symbol params automatically."""
    out: dict[str, Any] = {}
    for token in pairs:
        if "=" not in token:
            raise ValueError(f"Expected key=value argument, got {token!r}")
        key, raw_val = token.split("=", 1)
        k = key.strip()
        if not k:
            raise ValueError(f"Empty parameter name in {token!r}")
        coerced = coerce_cli_value(raw_val, key=k)
        # ThetaData snapshot endpoints accept `symbol: list[str]`.
        if method_sig is not None and k in method_sig.parameters and isinstance(coerced, str):
            ann = str(method_sig.parameters[k].annotation)
            if "list" in ann.lower() and "str" in ann.lower() and "union" not in ann.lower():
                coerced = [coerced]
        out[k] = coerced
    return out


def dataframe_to_pandas(df: Any) -> pd.DataFrame:
    """Convert either a Polars or Pandas DataFrame to Pandas for uniform export/preview."""
    if isinstance(df, pd.DataFrame):
        return df
    to_pandas = getattr(df, "to_pandas", None)
    if callable(to_pandas):
        return cast(pd.DataFrame, to_pandas())
    return pd.DataFrame(df)


def export_dataframe(df: Any, out_path: Path) -> Path:
    """Save a Polars or Pandas DataFrame to ``.csv`` or ``.parquet``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    pdf = dataframe_to_pandas(df)
    if suffix == ".parquet":
        pdf.to_parquet(out_path, index=False)
    elif suffix == ".csv":
        pdf.to_csv(out_path, index=False)
    else:
        raise ValueError(f"Unsupported export extension {suffix!r}; use .csv or .parquet")
    return out_path


def default_terminal_jar(repo_root: Path | None = None) -> Path:
    root = repo_root or Path(__file__).resolve().parent.parent
    return root / "tools" / "theta_terminal" / "ThetaTerminalv3.jar"


__all__ = [
    "AccountInfo",
    "DataFrameBackend",
    "TIER_CONCURRENCY",
    "TIER_NAMES",
    "ThetaDataSession",
    "ThetaStreamClient",
    "ThetaTerminalClient",
    "coerce_cli_value",
    "dataframe_to_pandas",
    "default_terminal_jar",
    "export_dataframe",
    "extract_session_uuid",
    "format_ws_expiration",
    "is_non_retryable_error",
    "max_concurrent_for_tiers",
    "normalize_api_key",
    "normalize_terminal_base_url",
    "parse_kv_pairs",
    "redact_secrets",
    "strike_to_tenths_of_cent",
    "tier_name",
    "tier_rank",
]
