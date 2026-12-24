"""Unit tests for rth_backtest.thetadata_client and thetadata_cli."""

from __future__ import annotations

import inspect
import types
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from rth_backtest.thetadata_client import (
    ThetaDataSession,
    ThetaStreamClient,
    ThetaTerminalClient,
    coerce_cli_value,
    export_dataframe,
    format_ws_expiration,
    max_concurrent_for_tiers,
    normalize_api_key,
    normalize_terminal_base_url,
    parse_kv_pairs,
    redact_secrets,
    strike_to_tenths_of_cent,
    tier_name,
    tier_rank,
)
from thetadata_cli import build_parser


def test_tier_mapping_and_non_stacking_concurrency() -> None:
    assert tier_name(0) == "FREE"
    assert tier_name(1) == "VALUE"
    assert tier_name(2) == "STANDARD"
    assert tier_name(3) == "PRO"
    assert tier_rank("STANDARD") == 2
    # Standard options (2) + Value index (1) + Free stock (0) -> max tier is STANDARD -> 4.
    assert max_concurrent_for_tiers(0, 2, 1) == 4
    assert max_concurrent_for_tiers(0, 0, 0) == 1
    assert max_concurrent_for_tiers(1, 1, 1) == 2
    assert max_concurrent_for_tiers(2, 3, 2) == 8


def test_normalize_api_key_handles_space_typo() -> None:
    sample = "td1_prod 0123456789abcdef0123456789abcdef"
    assert normalize_api_key(sample) == "td1_prod_0123456789abcdef0123456789abcdef"
    assert normalize_api_key("  td1_prod_abc123  ") == "td1_prod_abc123"


def test_redact_secrets_raw_and_url_encoded() -> None:
    secret = "td1_prod_ab+cd/ef=12"
    session = "sess-uuid-9999"
    raw_msg = f"err key={secret} enc=td1_prod_ab%2bcd%2fef%3d12 sid={session}"
    cleaned = redact_secrets(raw_msg, secret, session)
    assert secret not in cleaned
    assert "td1_prod_ab%2bcd" not in cleaned
    assert session not in cleaned
    assert cleaned.count("<REDACTED>") == 3


def test_ws_helpers_and_stream_payloads() -> None:
    assert strike_to_tenths_of_cent(140.0) == 140000
    assert strike_to_tenths_of_cent(602.5) == 602500
    assert format_ws_expiration(date(2026, 12, 24)) == 20261224
    assert format_ws_expiration("2026-12-24") == 20261224
    assert format_ws_expiration(20261224) == 20261224

    with pytest.raises(ValueError):
        strike_to_tenths_of_cent(0.0)
    with pytest.raises(ValueError):
        format_ws_expiration("bad-date")

    stream = ThetaStreamClient()
    p0 = stream.build_stream_payload(
        sec_type="OPTION",
        req_type="QUOTE",
        symbol="spy",
        expiration="2026-12-24",
        strike=600.0,
        right="call",
    )
    assert p0 == {
        "msg_type": "STREAM",
        "sec_type": "OPTION",
        "req_type": "QUOTE",
        "add": True,
        "id": 0,
        "contract": {
            "root": "SPY",
            "expiration": 20261224,
            "strike": 600000,
            "right": "C",
        },
    }

    p1 = stream.build_stream_payload(sec_type="OPTION", req_type="FULL_TRADE")
    assert p1 == {
        "msg_type": "STREAM_BULK",
        "sec_type": "OPTION",
        "req_type": "TRADE",
        "add": True,
        "id": 1,
    }
    assert stream.build_stop_all_payload() == {"msg_type": "STOP"}


def test_terminal_url_normalizes_localhost() -> None:
    assert normalize_terminal_base_url("http://localhost:25503/v3/") == "http://127.0.0.1:25503/v3"
    assert normalize_terminal_base_url("http://127.0.0.1:25503/v3") == "http://127.0.0.1:25503/v3"


def test_terminal_client_mock_transport() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v3/terminal/mdds/status":
            return httpx.Response(200, text="CONNECTED")
        if request.url.path == "/v3/terminal/fpss/status":
            return httpx.Response(200, text="DISCONNECTED")
        if request.url.path == "/v3/calendar/today":
            return httpx.Response(200, json={"response": [{"type": "open"}]})
        if request.url.path == "/v3/terminal/shutdown":
            return httpx.Response(200, text="OK")
        return httpx.Response(404, text="Not Found")

    http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    with ThetaTerminalClient(
        base_url="http://localhost:25503/v3", http_client=http_client
    ) as term:
        assert term.base_url == "http://127.0.0.1:25503/v3"
        assert term.mdds_status() == "CONNECTED"
        assert term.fpss_status() == "DISCONNECTED"
        assert term.get("/calendar/today") == {"response": [{"type": "open"}]}
        assert term.shutdown() == "OK"
    http_client.close()


class _FakeThetaClient:
    def __init__(self) -> None:
        self.mdds_type = "PROD"
        self.mdds_host = "mdds-01.thetadata.us"
        self.stock_subscription = 0
        self.options_subscription = 2
        self.index_subscription = 1
        self.api_key = "td1_prod_secretvalue1234567890"
        self.auth_token = types.SimpleNamespace(session_uuid="uuid-secret-777")
        self.closed = False
        self.flaky_calls = 0

    def close(self) -> None:
        self.closed = True

    def calendar_open_today(self) -> pd.DataFrame:
        return pd.DataFrame([{"type": "open", "open": "09:30:00", "close": "16:00:00"}])

    def flaky_endpoint(self) -> pd.DataFrame:
        self.flaky_calls += 1
        if self.flaky_calls == 1:
            raise ConnectionError("transient network hiccup")
        return pd.DataFrame([{"ok": True}])

    def secret_failing_endpoint(self) -> Any:
        raise PermissionError(
            f"PERMISSION_DENIED for {self.api_key} session {self.auth_token.session_uuid}"
        )


def test_session_call_retry_and_secret_redaction() -> None:
    fake = _FakeThetaClient()
    with ThetaDataSession(client=fake, retries=3, base_delay=0.0) as session:
        assert session.account.stock_tier == "FREE"
        assert session.account.options_tier == "STANDARD"
        assert session.account.index_tier == "VALUE"
        assert session.account.max_concurrent_requests == 4

        df = session.calendar_open_today()
        assert len(df) == 1

        flaky_df = session.call("flaky_endpoint")
        assert len(flaky_df) == 1
        assert fake.flaky_calls == 2

        with pytest.raises(RuntimeError) as exc_info:
            session.call("secret_failing_endpoint")
        msg = str(exc_info.value)
        assert fake.api_key not in msg
        assert fake.auth_token.session_uuid not in msg
        assert "<REDACTED>" in msg

    # External injected client is not closed by ThetaDataSession.
    assert fake.closed is False


def test_cli_coercion_and_export(tmp_path: Path) -> None:
    assert coerce_cli_value("2026-12-22") == date(2026, 12, 22)
    assert coerce_cli_value("true") is True
    assert coerce_cli_value("false") is False
    assert coerce_cli_value("42") == 42
    assert coerce_cli_value("602.5") == 602.5
    assert coerce_cli_value("SPY,QQQ") == ["SPY", "QQQ"]
    assert coerce_cli_value("*") == "*"

    def _dummy_snapshot(symbol: list[str], expiration: str = "*") -> None:
        return None

    parsed = parse_kv_pairs(
        ["symbol=SPY", "expiration=2026-12-24"],
        method_sig=inspect.signature(_dummy_snapshot),
    )
    assert parsed["symbol"] == ["SPY"]
    assert parsed["expiration"] == date(2026, 12, 24)

    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    csv_path = export_dataframe(df, tmp_path / "out.csv")
    pq_path = export_dataframe(df, tmp_path / "out.parquet")
    assert csv_path.exists() and len(pd.read_csv(csv_path)) == 2
    assert pq_path.exists() and len(pd.read_parquet(pq_path)) == 2

    parser = build_parser()
    ns = parser.parse_args(["query", "interest_rate_history_eod", "symbol=SOFR"])
    assert ns.command == "query"
    assert ns.method == "interest_rate_history_eod"
