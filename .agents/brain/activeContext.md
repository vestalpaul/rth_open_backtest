# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (tracking `origin/main`)
- **Latest Milestone:** Phase 1 Core Architecture Deepenings (Candidates 1–6 + Multi-Timeframe `1m`/`5m`/`15m`/`30m`/`1h`/`1d` + Extended Hours) + Phase 2A Unified Options Core & RTH Reversal Options + Phase 2B 3-Layer Institutional Short-DTE Options Engine (`SPY`/`QQQ`) — **Final Gate B Verdict: PASS** (all 13 findings `C-1`, `C-2`, `H-1`–`H-4`, `M-1`–`M-3`, `L-1`–`L-4` verified `CLOSED`).

## Active Modules & Data
- `rth_backtest/bar_store.py` — Multi-timeframe `RthBarStore` (`1m`, `5m`, `15m`, `30m`, `1h`, `1d`), extended hours (`18:00–09:29:59 ET`), OHLCV integrity, zero-lookahead causal resampling.
- `rth_backtest/schwab_sync.py` — `OhlcvSync` + `PriceHistoryPort` (`SchwabMarketDataAdapter`, `FakeMarketDataAdapter`) + `Clock` seam + `100 req/min` throttle + non-retryable credential/OAuth guards.
- `rth_backtest/options/` (`pricing.py`, `chain_store.py`, `execution.py`) — Pure Black-Scholes pricing/Greeks with full finite checks, strictly causal `shift(1)` Yang-Zhang HV, `OptionChainPort` (`CausalSyntheticChainAdapter`, ET-localized `HistoricalChainFileAdapter`), conservative single-leg / debit-spread / credit-spread execution.
- `rth_backtest/analytics.py`, `engine.py`, `validation.py`, `visualize.py` — Single canonical KPIs, `PreparedBacktestUniverse` with feature-keyed cache & coupled `peak_concurrent`, `ValidationSuite` with disjoint WFA, PNG/HTML tearsheet renderer (with Options cards + A/B Strategy Telemetry Summary panel).
- `rth_backtest/strategies/institutional_short_dte/` (`config.py`, `regime.py`, `signals.py`, `profile_and_execution.py`, `telemetry.py`, `runner.py`) — 3-Layer Institutional Short-DTE Options Engine (`SPY`/`QQQ` -> `XSP`/`SPX`/`XND`) with Runner Lock credit accounting, expiration intrinsic settlement & causal BS fallback, calibrated default ETF spreads, causal Day-1 anchors, live `remaining_dte` flattens, bounded 1m anti-chase, intrabar `HARD_PREMIUM_STOP`, and A/B telemetry.
- Root CLI shims (`download_schwab_5m.py`, `backtest_rth_reversal.py`, `walk_forward_sweep.py`, `visualize_backtest.py`, `backtest_short_dte_options.py`) + `GLOSSARY.md` + `tests/test_*.py`.

## Verification & Open Backlog
- **Final Gate B Verified (Python 3.14.9):** `pytest -v` **48/48 PASS** (`112.96s`), `ruff check .` **0 errors**, `basedpyright` **0 errors, 0 warnings, 0 notes**, `0` suppressions across `32` `.py` files, `6/6` mutation-sensitivity probes caught, bit-identical Hide-the-Future invariance across Phase 1/2A/2B.
- **Non-Blocking Backlog (`LOW`):** `N-L1` — `evaluate_three_layer_stops` `CHART_STOP` (`profile_and_execution.py:1213-1229`) sets `is_full_stop=True` even when `t1_done` or `is_zero_risk_locked` is `True`; optionally adjust to `is_full_stop=not (position.t1_done or is_zero_risk_locked)` in a future maintenance pass.
