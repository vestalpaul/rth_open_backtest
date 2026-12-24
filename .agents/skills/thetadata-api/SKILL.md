---
name: thetadata-api
description: >-
  Complete reference and operational playbook for ThetaData v3 in rth_open_backtest
  covering the direct Python SDK (thetadata >= 1.0.19, 83 endpoints), local Theta
  Terminal v3 (REST API + WebSocket FPSS streaming + native MCP server), account
  subscription tiers, concurrency limits, and the single-session invariant. Use when
  querying options chains/Greeks/trades/quotes, index prices, interest rates, market
  calendar, streaming live OPRA quotes/trades, or starting Theta Terminal v3.
---

# ThetaData v3 Playbook — `rth_open_backtest`

## Architecture & Interfaces

ThetaData v3 provides **two mutually exclusive session modes** (never run both simultaneously under the same API key — starting a second authenticated session revokes the first):

1. **Direct Python SDK (`thetadata` v1.0.19, gRPC over TLS, NO Terminal needed)**
   - Recommended for backtesting, historical pulls, ad-hoc snapshots, and batch scripts.
   - Wrapper module: `rth_backtest/thetadata_client.py` (`ThetaDataSession`) and CLI: `thetadata_cli.py`.
   - Existing batch downloaders: `download_thetadata_chains.py` (options chains/Greeks/OI) and `download_thetadata_ohlcv.py` (OHLCV backfill).
   - Auth order: explicit `creds_file` -> `api_key` / `THETADATA_API_KEY` (from env or `.env`) -> `email`/`password` -> `./creds.txt`.
   - Default dataframe backend is `polars` (faster/multithreaded); pass `dataframe_type="pandas"` when pandas is needed.
   - Always pass `timeout=...` on long requests and call `client.close()` (or use `with ThetaDataSession(...) as td:`).
   - **Single-Session Multiprocess Rule:** Authenticate ONCE and pass `existing_authorized_client=...` (or share `session_uuid`) across workers; always redact `api_key` and `session_uuid` from logs/errors.

2. **Local Theta Terminal v3 (`tools/theta_terminal/ThetaTerminalv3.jar`, Java 21+)**
   - Launch with `scripts/start_theta_terminal.ps1` or `.\.venv\Scripts\python.exe thetadata_cli.py terminal start` (uses `--dotenv-dir .` so it reads the repo root `.env` with no duplicated secrets).
   - Bound strictly to `127.0.0.1` in `tools/theta_terminal/config.toml`.
   - Exposes three local interfaces:
     - **REST API v3:** `http://127.0.0.1:25503/v3/...` (83 endpoints; full offline OpenAPI spec at `tools/theta_terminal/openapiv3.yaml`). **Never mix `127.0.0.1` and `localhost`** (causes HTTP `476 WRONG_IP`).
     - **WebSocket Streaming (FPSS):** `ws://127.0.0.1:25520/v1/events` (single connection; auto-incrementing `id` required for auto-resubscription; option strikes in tenths of a cent, e.g. `$140.00 -> 140000`). Wrapper: `ThetaStreamClient`.
     - **Native MCP Server:** `http://127.0.0.1:25503/mcp/sse` (legacy HTTP+SSE, bridged into Antigravity via `mcp-remote` in `~/.gemini/config/mcp_config.json`).
   - System endpoints: `/v3/terminal/mdds/status`, `/v3/terminal/fpss/status`, `/v3/terminal/shutdown`.
   - Always shut down Theta Terminal (`thetadata_cli.py terminal stop`) before running direct Python SDK scripts (`download_thetadata_*.py` or `ThetaDataSession`).

## Verified Account Entitlements & Concurrency

Account concurrency is governed by the **highest tier across asset classes** (tiers do NOT stack):

| Asset Class | Current Tier | Key Capabilities |
| :--- | :--- | :--- |
| **Options** | `STANDARD` (2) | Tick-level history (`2016-01-01+`), real-time snapshots (`quote`, `trade`, `ohlc`, `open_interest`, `greeks`, `binomial_greeks`), 1st-order Greeks & Binomial Greeks & IV & Trade Greeks 1st-order, real-time WS streaming (10k quotes / 15k trades). |
| **Indices** | `VALUE` (1) | 1-min historical `index_history_price` & `index_history_eod` (`2023-01-01+`, CGIF: `SPX`, `VIX`). Note: `index_history_ohlc` and real-time index snapshots require `STANDARD+`. |
| **Stocks** | `FREE` (0) | Historical EOD (`stock_history_eod`, `2023-06-01+`). Use Schwab (`download_schwab_5m.py`) for intraday equities OHLCV. |
| **Interest Rates** | `FREE` | Daily EOD `SOFR` and `TREASURY_M1..Y30` (`2024-01-01+`). |
| **Calendar** | All | `calendar_open_today`, `calendar_on_date`, `calendar_year`. |

- **Max concurrent requests:** `4` account-wide (enforced via `Semaphore(4)` in `ThetaDataSession`).
- **Not included at current tier:** 2nd/3rd-order option Greeks (`PRO`), Flat Files (`PRO`), Stock intraday OHLC/quotes/corporate actions (`VALUE/STANDARD+`), real-time Stock/Index WS streams (`STANDARD+`), NDX/Nasdaq GIDS (`PRO`).

## Data & API Gotchas (from Official Docs)

- **Greeks scaling:** `vega` and `rho` must be divided by `100` to get per-1% / per-100bp values.
- **Binomial Greeks:** American-style for equity options, European-style for `SPX/SPXW/VIX/VIXW/RUT/RUTW/NDX/NDXP/XSP/DJX/XEO`. `implied_vol_method="out_of_the_money"` stabilizes deep ITM IV/delta (requires `strike="*"`, `right="both"`).
- **Index option symbology:** Weekly PM-settled options use separate roots (`SPXW`, `VIXW`, `RUTW`, `NDXP`); `SPX` is AM-settled (no same-day expiration data).
- **Request sizing:** Keep responses under 1M ticks — tick-level options: 1 day for liquid symbols (`SPY`/`SPX`/`AAPL`), 1 week otherwise; 1s/1m intervals: up to 1 month; EOD: up to 1 month.
- **Midnight reset:** Prior-day data is unavailable between `00:00` and `01:45 ET`.
- **Greeks outside RTH:** Unsupported outside RTH (`09:30–16:00 ET`) due to unsynchronized venue updates.

## Quick Commands

```powershell
# Check auth, subscriptions, concurrency, market calendar, and local Terminal status
.\.venv\Scripts\python.exe thetadata_cli.py status

# List all 83 Python SDK methods (optionally filtered)
.\.venv\Scripts\python.exe thetadata_cli.py list-methods --filter option_snapshot

# Run any SDK method and optionally export CSV/Parquet
.\.venv\Scripts\python.exe thetadata_cli.py query interest_rate_history_eod symbol=SOFR start_date=2026-12-01 end_date=2026-12-15
.\.venv\Scripts\python.exe thetadata_cli.py query option_snapshot_greeks_first_order symbol=SPY expiration=2026-12-24 --limit 10

# Manage local Theta Terminal v3 (REST v3 + WebSocket + MCP)
.\.venv\Scripts\python.exe thetadata_cli.py terminal start
.\.venv\Scripts\python.exe thetadata_cli.py terminal status
.\.venv\Scripts\python.exe thetadata_cli.py terminal stop

# Stream live Option quotes/trades (requires Theta Terminal v3 running)
.\.venv\Scripts\python.exe thetadata_cli.py stream --sec-type OPTION --req-type QUOTE --symbol SPY --expiration 2026-12-24 --strike 600 --right C --max-messages 20
```
