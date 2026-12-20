# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (tracking `origin/main`)
- **Latest Milestone:** Gate B Signed Off (`PASS`: `0 CRITICAL`, `0 HIGH`, `0 MEDIUM`, `0 LOW` — `L-1..L-3` and `utf-8-sig` closed) on Parquet CSR `mmap` v2 cache, `365d` BS / Friday `trading_session_dte()` parity, 3 Opt-In OI/GEX Wall & Regime-Pin levers (`front_run_intraday_walls_t1`, `AVWAP_LIQ_LVN_WALL_MAGNET` / `dead_zone_put_sizing_mult`, `require_positive_gex_pin_alignment`, all default `False` / `1.0`), and ThetaData chain downloader with secret redaction.

## Active Modules & Data
- `rth_backtest/bar_store.py` — Multi-timeframe `RthBarStore` (`1m`–`1d`), `SIGNED_INTERNAL_SYMBOLS` negative/zero preservation, OHLCV integrity, causal resampling.
- `rth_backtest/schwab_sync.py` — `OhlcvSync` + `PriceHistoryPort`, `100 req/min` throttle, signed internal symbol forwarding.
- `rth_backtest/options/` (`pricing.py`, `chain_store.py`, `execution.py`) — Pure Black-Scholes (`252d` synthetic + `365d` `calendar_years_to_expiry`), `trading_session_dte()`, schema v2 CSR `mmap` sidecar cache with custom DTE persistence & Windows lock-nonce fallback.
- `rth_backtest/analytics.py`, `engine.py`, `validation.py`, `visualize.py` — Canonical KPIs, `PreparedBacktestUniverse`, disjoint WFA, PNG/HTML tearsheet renderer.
- `rth_backtest/strategies/institutional_short_dte/` (`config.py`, `regime.py`, `signals.py`, `profile_and_execution.py`, `telemetry.py`, `runner.py`) — 3-Layer Institutional Short-DTE Options Engine with trading-DTE Fri->Mon stops/gates, intraday OI/GEX walls/max-pain, opt-in Rules 1–3, and 34-column telemetry.
- Root CLI shims (`download_schwab_5m.py`, `download_thetadata_chains.py` with secret redaction, `backtest_rth_reversal.py`, `walk_forward_sweep.py`, `visualize_backtest.py`, `backtest_short_dte_options.py`) + `.env.example` (`THETADATA_API_KEY`) + `tests/test_*.py`.

## Verification & Open Backlog
- **Gate A & Gate B Verified (Python 3.14.9):** `ruff check --no-cache .` **0 errors**, `basedpyright` **0 errors, 0 warnings, 0 notes**, `0` suppressions across all `.py` files, `pytest -v` **72/72 PASS**; Gate B `PASS` (`0 CRITICAL`, `0 HIGH`, `0 MEDIUM`, `0 LOW`; `L-1..L-3` and `utf-8-sig` closed; 6/6 single-mutation probes killed; Hide-the-Future bit-identical).
- **ThetaData 130-Session A/B (`2026-06-15..2026-12-16`, `$VIX`):**
  - `v3_base` (`config4_short_dte.json`, `63.93s` cold v2): `70` trades (`484` rej), `41.4%` WR, `PF 1.56`, `Sharpe 1.49`, `Sortino 3.88`, `Max DD -5.96%`, `Net +$3,743.90` (`+7.49%`).
  - `v3_walls` (`config5_walls_short_dte.json`, `45.82s` warm): `64` trades (`505` rej), `40.6%` WR, `PF 1.66`, `Sharpe 1.51`, `Sortino 4.25`, `Max DD -5.14%`, `Net +$3,444.86` (`+6.89%`). Wall-magnet cohort (`26` trades): `$79.39` exp (`0.084R`, `VTE 3.69`) vs non-magnet (`38` trades): `$36.34` exp (`0.054R`, `VTE 1.16`).
- **Open Backlog:**
  - **Next Research Pass:** Backfill ThetaData chains with `--strike-range 60`, then address QQQ 1-lot `T1_BE` drag, morning chop stops, and intraday vs overnight hold policy.
