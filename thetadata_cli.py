"""Full-featured CLI for ThetaData v3 (Direct Python SDK, Local REST v3, Terminal, Streaming).

Examples:
    python thetadata_cli.py status
    python thetadata_cli.py list-methods --filter option_snapshot
    python thetadata_cli.py query interest_rate_history_eod symbol=SOFR start_date=2026-12-01
    python thetadata_cli.py query option_snapshot_quote symbol=SPY expiration=2026-12-24 --limit 10
    python thetadata_cli.py terminal start
    python thetadata_cli.py terminal status
    python thetadata_cli.py terminal stop
    python thetadata_cli.py rest /calendar/today
    python thetadata_cli.py stream --sec-type OPTION --req-type QUOTE --symbol SPY \
        --expiration 2026-12-24 --strike 600 --right C --max-messages 10
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

from rth_backtest.thetadata_client import (
    ThetaDataSession,
    ThetaStreamClient,
    ThetaTerminalClient,
    dataframe_to_pandas,
    default_terminal_jar,
    export_dataframe,
    parse_kv_pairs,
)

_REPO_ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified ThetaData v3 CLI (Python SDK, Terminal v3, REST v3, WebSocket FPSS)."
    )
    parser.add_argument("--api-key", type=str, default=None, help="Override THETADATA_API_KEY.")
    parser.add_argument(
        "--terminal-url",
        type=str,
        default="http://127.0.0.1:25503/v3",
        help="Base URL for local Theta Terminal v3 REST API.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # status
    p_status = sub.add_parser(
        "status", help="Verify live auth, subscription tiers, calendar, and local Terminal status."
    )
    p_status.add_argument(
        "--terminal-only",
        action="store_true",
        help="Only check local Theta Terminal status (do not open a Python SDK session).",
    )

    # list-methods
    p_list = sub.add_parser("list-methods", help="List available ThetaClient Python SDK methods.")
    p_list.add_argument("--filter", type=str, default=None, help="Case-insensitive substring.")

    # query
    p_query = sub.add_parser("query", help="Invoke any ThetaClient method with key=value args.")
    p_query.add_argument(
        "method", type=str, help="ThetaClient method name (e.g. stock_history_eod)."
    )
    p_query.add_argument("params", nargs="*", help="key=value arguments passed to the method.")
    p_query.add_argument("--dataframe", choices=("polars", "pandas"), default="polars")
    p_query.add_argument("--timeout", type=float, default=60.0)
    p_query.add_argument("--limit", type=int, default=20, help="Preview rows to print.")
    p_query.add_argument("--out", type=Path, default=None, help="Optional .csv or .parquet output.")

    # rest
    p_rest = sub.add_parser("rest", help="Call a local Theta Terminal v3 REST endpoint.")
    p_rest.add_argument("path", type=str, help="Endpoint path under /v3 (e.g. /calendar/today).")
    p_rest.add_argument("params", nargs="*", help="key=value query parameters.")
    p_rest.add_argument("--format", choices=("json", "csv", "ndjson"), default="json")
    p_rest.add_argument("--out", type=Path, default=None, help="Optional output file.")

    # terminal
    p_term = sub.add_parser("terminal", help="Start, check, or stop local Theta Terminal v3.")
    p_term.add_argument("action", choices=("start", "status", "stop"))
    p_term.add_argument("--jar", type=Path, default=default_terminal_jar(_REPO_ROOT))
    p_term.add_argument("--dotenv-dir", type=Path, default=_REPO_ROOT)
    p_term.add_argument("--foreground", action="store_true")
    p_term.add_argument("--wait-sec", type=float, default=30.0)

    # stream
    p_stream = sub.add_parser(
        "stream", help="Stream live WebSocket ticks from local Theta Terminal v3 (FPSS)."
    )
    p_stream.add_argument("--ws-url", type=str, default="ws://127.0.0.1:25520/v1/events")
    p_stream.add_argument("--sec-type", choices=("OPTION", "STOCK", "INDEX"), required=True)
    p_stream.add_argument(
        "--req-type",
        choices=("QUOTE", "TRADE", "FULL_TRADE", "MARKET_VALUE"),
        required=True,
    )
    p_stream.add_argument("--symbol", type=str, default=None)
    p_stream.add_argument("--expiration", type=str, default=None, help="YYYY-MM-DD or YYYYMMDD.")
    p_stream.add_argument("--strike", type=float, default=None, help="Strike in dollars.")
    p_stream.add_argument("--right", choices=("C", "P", "CALL", "PUT"), default=None)
    p_stream.add_argument("--max-messages", type=int, default=20)
    p_stream.add_argument("--timeout", type=float, default=30.0)

    return parser


def _cmd_status(args: argparse.Namespace) -> int:
    with ThetaTerminalClient(base_url=args.terminal_url) as term:
        mdds = term.mdds_status()
        fpss = term.fpss_status()
    print(f"Local Theta Terminal ({args.terminal_url}): MDDS={mdds} | FPSS={fpss}")
    if args.terminal_only:
        return 0

    if mdds == "CONNECTED":
        print(
            "NOTE: Local Theta Terminal is CONNECTED; skipping Python SDK auth to avoid "
            "revoking the Terminal's single active session (stop Terminal first or use REST/MCP)."
        )
        return 0

    with ThetaDataSession(api_key=args.api_key, timeout=20.0) as td:
        acc = td.account
        print(
            f"Python SDK Auth: OK | env={acc.mdds_type} | host={acc.mdds_host} | "
            f"max_concurrent={acc.max_concurrent_requests}"
        )
        print(
            f"Subscriptions: Stock={acc.stock_tier} ({acc.stock_level}) | "
            f"Options={acc.options_tier} ({acc.options_level}) | "
            f"Index={acc.index_tier} ({acc.index_level})"
        )
        cal_df = dataframe_to_pandas(td.calendar_open_today())
        print("Market Calendar Today:")
        print(cal_df.to_string(index=False))
    return 0


def _cmd_list_methods(args: argparse.Namespace) -> int:
    methods = ThetaDataSession.list_methods(name_filter=args.filter)
    print(f"Matched {len(methods)} ThetaClient method(s):")
    for name, sig in methods:
        print(f"  {name}{sig}")
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    td_mod = importlib.import_module("thetadata")
    method_attr = getattr(td_mod.ThetaClient, args.method, None)
    sig = inspect.signature(method_attr) if callable(method_attr) else None
    kwargs = parse_kv_pairs(args.params, method_sig=sig)

    with ThetaDataSession(
        api_key=args.api_key,
        dataframe_type=args.dataframe,
        timeout=args.timeout,
    ) as td:
        result = td.call(args.method, **kwargs)

    pdf = dataframe_to_pandas(result)
    print(f"Shape: {pdf.shape} | Columns: {list(pdf.columns)}")
    if not pdf.empty and args.limit > 0:
        print(pdf.head(args.limit).to_string(index=False))
    if args.out is not None:
        saved = export_dataframe(result, args.out)
        print(f"Exported -> {saved}")
    return 0


def _cmd_rest(args: argparse.Namespace) -> int:
    query_params = parse_kv_pairs(args.params)
    wire_params: dict[str, Any] = {
        k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in query_params.items()
    }
    with ThetaTerminalClient(base_url=args.terminal_url) as term:
        res = term.get(args.path, params=wire_params, response_format=args.format)

    text = json.dumps(res, indent=2) if isinstance(res, (dict, list)) else str(res)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Saved response ({len(text)} chars) -> {args.out}")
    else:
        print(text[:4000])
        if len(text) > 4000:
            print(f"... (truncated; {len(text)} total chars; pass --out to save full response)")
    return 0


def _cmd_terminal(args: argparse.Namespace) -> int:
    if args.action == "status":
        with ThetaTerminalClient(base_url=args.terminal_url) as term:
            print(f"MDDS={term.mdds_status()} | FPSS={term.fpss_status()}")
        return 0
    if args.action == "stop":
        with ThetaTerminalClient(base_url=args.terminal_url) as term:
            if term.mdds_status() == "OFFLINE":
                print("Theta Terminal is already offline.")
                return 0
            resp = term.shutdown()
            print(f"Shutdown response: {resp}")
        return 0

    proc, status = ThetaTerminalClient.start_local(
        jar_path=args.jar,
        dotenv_dir=args.dotenv_dir,
        foreground=bool(args.foreground),
        wait_seconds=float(args.wait_sec),
        base_url=args.terminal_url,
    )
    pid_str = f" (PID {proc.pid})" if proc is not None else ""
    print(f"Theta Terminal start{pid_str}: MDDS={status}")
    return 0 if status in ("CONNECTED", "EXITED") else 1


async def _run_stream(args: argparse.Namespace) -> int:
    sec_type = cast(Literal["OPTION", "STOCK", "INDEX"], args.sec_type)
    req_type = cast(Literal["QUOTE", "TRADE", "FULL_TRADE", "MARKET_VALUE"], args.req_type)
    max_msgs = max(1, int(args.max_messages))

    async with ThetaStreamClient(ws_url=args.ws_url) as stream:
        req_id = await stream.subscribe(
            sec_type=sec_type,
            req_type=req_type,
            symbol=args.symbol,
            expiration=args.expiration,
            strike=args.strike,
            right=args.right,
        )
        print(
            f"Subscribed (req_id={req_id}) on {args.ws_url}; reading up to {max_msgs} messages..."
        )
        seen = 0
        async for msg in stream.messages():
            print(json.dumps(msg))
            seen += 1
            if seen >= max_msgs:
                break
        await stream.stop_all()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            return _cmd_status(args)
        if args.command == "list-methods":
            return _cmd_list_methods(args)
        if args.command == "query":
            return _cmd_query(args)
        if args.command == "rest":
            return _cmd_rest(args)
        if args.command == "terminal":
            return _cmd_terminal(args)
        if args.command == "stream":
            return asyncio.run(asyncio.wait_for(_run_stream(args), timeout=float(args.timeout)))
    except TimeoutError:
        print("Stream timed out waiting for messages (market may be closed).", file=sys.stderr)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
