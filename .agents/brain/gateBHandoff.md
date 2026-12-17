# Gate B Handoff — Phase 2A/2B Gate B Remediation Complete

- **Scope:** Phase 2A/2B Gate B Remediation (no git commits/pushes, no live Schwab OAuth/API calls).
- **Prior Finding IDs Addressed:** `C-1`, `C-2`, `H-1`, `H-2`, `H-3`, `H-4`, `M-1`, `M-2`, `M-3`, `L-1`, `L-2`, `L-3`, `L-4`.
- **Gate A Stamp (Python 3.14.9):** `.\.venv\Scripts\pytest.exe -v` **48/48 PASS** (114.60s, 3 upstream warnings); `.\.venv\Scripts\ruff.exe check .` **0 errors**; `.\.venv\Scripts\basedpyright.exe` **0 errors, 0 warnings, 0 notes**.
- **Suppressions Check:** **0** `# type: ignore`, `# pyright: ignore`, or `# noqa` across the repository.
- **Modified File Ranges:**
  - `rth_backtest/options/pricing.py:127-160,193-197,291-298` (`L-1`: finite `time_to_expiry`, `rate`, `dividend_yield`).
  - `rth_backtest/options/chain_store.py:361-379,455-465` (`H-1`: tz-naive `as_of_et` ET localization).
  - `rth_backtest/analytics.py:116` (`L-3`: `entry_credit_debit` per-share `+debit/-credit` convention).
  - `rth_backtest/strategies/institutional_short_dte/config.py:480` (`H-4`: `pre_catalyst_max_dte` on `RiskLimitsConfig`).
  - `rth_backtest/strategies/institutional_short_dte/signals.py:7,355-357` (`L-4`: Day-1 pre-market `cur_date - timedelta(days=1)` ONH/ONL).
  - `rth_backtest/strategies/institutional_short_dte/profile_and_execution.py:153,1124-1210,1265-1279` (`C-1`, `H-4`: `locked_short_credit_per_share`, zero-risk free-spread stop exemption, live `remaining_dte` flattens).
  - `rth_backtest/strategies/institutional_short_dte/runner.py:1-1286` (`C-1`, `C-2`, `H-2`, `H-3`, `M-2`, `M-3`, `L-2`, `L-3`, `L-4`: expiration settlement, causal `bs_price` fallback, calibrated default chain spreads, Day-1 bar-0 anchors, intrabar `HARD_PREMIUM_STOP`, bounded 1m anti-chase, dynamic `peak_concurrent`, `prior_close ± em_1d`, same-day `vix_rising_2bars`).
  - `tests/test_options_core.py:559-639` (`H-1`, `L-1` regressions) & `tests/test_institutional_short_dte.py:1129-1647` (`M-1` real-trade smoke/tearsheet + `C-1`, `C-2`, `H-3`, `H-4`, `M-2`, `M-3`, `L-3`, `L-4` regressions).
