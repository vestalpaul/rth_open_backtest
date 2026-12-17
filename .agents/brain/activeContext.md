# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (tracking `origin/main`)
- **Latest Milestone:** Runner `O(N log N)` Optimization, `N-L1` Closure, Signed `$TICK` Breadth Internals (`$TICK`/`$ADD`/`$VOLD`/`NYSE_TICK`), PNG `constrained_layout` Fix, JSON-Configurable Profitability Levers (`block_positive_gex_entries`, `min_vix_entry`, `max_vix_entry`, `put_setup_a_min_rvol`, `allow_selective_trend_window`, `single_contract_t1_trail_be`), and Causal `--start-date`/`--end-date` IS/OOS Windowing — **Gate B Micro-Audit Verdict: PASS** (ready for `git push` on `main`).

## Active Modules & Data
- `rth_backtest/bar_store.py` — Multi-timeframe `RthBarStore` (`1m`–`1d`), `SIGNED_INTERNAL_SYMBOLS` negative/zero preservation, OHLCV integrity, causal resampling.
- `rth_backtest/schwab_sync.py` — `OhlcvSync` + `PriceHistoryPort`, `100 req/min` throttle, signed internal symbol forwarding.
- `rth_backtest/options/` (`pricing.py`, `chain_store.py`, `execution.py`) — Pure Black-Scholes pricing/Greeks, strictly causal `shift(1)` Yang-Zhang HV, `OptionChainPort`.
- `rth_backtest/analytics.py`, `engine.py`, `validation.py`, `visualize.py` — Canonical KPIs, `PreparedBacktestUniverse`, disjoint WFA, PNG/HTML tearsheet renderer (0 `constrained_layout` warnings).
- `rth_backtest/strategies/institutional_short_dte/` (`config.py`, `regime.py`, `signals.py`, `profile_and_execution.py`, `telemetry.py`, `runner.py`) — 3-Layer Institutional Short-DTE Options Engine (`O(N log N)` causal pre-indexing, JSON-configurable profitability levers, `T1_BE` 1-contract trailing, causal `start_date`/`end_date` windowing).
- Root CLI shims (`download_schwab_5m.py`, `backtest_rth_reversal.py`, `walk_forward_sweep.py`, `visualize_backtest.py`, `backtest_short_dte_options.py`) + `GLOSSARY.md` + `tests/test_*.py`.

## Verification & Open Backlog
- **Gate B Micro-Audit Verified (Python 3.14.9):** `pytest -v` **59/59 PASS** (`170.04s`), `ruff check .` **0 errors**, `basedpyright` **0 errors, 0 warnings, 0 notes**, `0` suppressions across all `.py` files, 4/4 ephemeral adversarial probes PASS, bit-identical read-only workspace hash (`342` files).
- **Config #4 Benchmark (`2026-06-15..2026-12-16`, 130 sessions, synthetic BS + `$VIX` TWAP + signed `$TICK`):** `45` trades, `44.4%` WR, `PF 2.06`, `Sharpe 1.76`, `Sortino 5.58`, `Max DD -1.82%`, `Net +$2,960.30` (IS `PF 2.38`/`Sharpe 1.93`, OOS `PF 1.95`/`Sharpe 1.72`).
- **Open Backlog:** Optionally switch `from_json_file()` to `utf-8-sig` for PowerShell 5.1 BOM tolerance; validate Config #4 on `1m` high-res window & real historical option chains (`--chain-dir`).
