# Gate B Handoff — Signed $TICK, PNG Layout Fix, Configurable Profitability Levers & Causal IS/OOS Windowing

- **Scope:** Signed `$TICK`/`$ADD`/`$VOLD`/`NYSE_TICK` preservation, `visualize.py` `constrained_layout` fix, JSON-configurable Layer1/Layer2/Risk levers, and causal `--start-date`/`--end-date` IS/OOS windowing (no git commits/pushes, no live Schwab OAuth/API calls).
- **Gate A Stamp (Python 3.14.9):** `.\.venv\Scripts\pytest.exe -v` **59/59 PASS** (`195.59s`, 3 upstream warnings); `.\.venv\Scripts\ruff.exe check .` **All checks passed!**; `.\.venv\Scripts\basedpyright.exe` **0 errors, 0 warnings, 0 notes**.
- **Suppressions Check:** **0** `# noqa`, `# type: ignore`, or `# pyright: ignore` across all `.py` files.
- **Modified File Ranges:**
  - `rth_backtest/bar_store.py:48-55,98-181,197-273,332-415` (`SIGNED_INTERNAL_SYMBOLS`, `is_signed_internal_symbol`, `allow_non_positive_prices` in `clean_ohlcv_bars`/`resample_ohlcv`/`RthBarStore`).
  - `rth_backtest/schwab_sync.py:29,376-411,665-727` (`allow_non_positive_prices` forwarding in `parse_candles_to_df` & `OhlcvSync`).
  - `rth_backtest/visualize.py:69-280` (`GridSpec` + `subgridspec`, omit empty sensitivity row, 0 `UserWarning`s).
  - `rth_backtest/strategies/institutional_short_dte/config.py:6,205-272,293-339,520-564` (`block_positive_gex_entries`, `min_vix_entry`, `max_vix_entry`, `put_setup_a_min_rvol`, `allow_selective_trend_window`, `single_contract_t1_trail_be`, `bool`-before-`int` in `from_dict`).
  - `rth_backtest/strategies/institutional_short_dte/signals.py:699-708` (`put_setup_a_min_rvol` guard).
  - `rth_backtest/strategies/institutional_short_dte/profile_and_execution.py:1119-1134,1471-1481` (`allow_selective_trend_window`, `single_contract_t1_trail_be`).
  - `rth_backtest/strategies/institutional_short_dte/runner.py:138-147,760-819,942-983,1244-1275,1425-1457` (causal `_truncate_df_end_date`, `start_date`/`end_date` warmup & windowing, `qty == 0` `T1_BE` handling, Layer 1 entry gates).
  - `backtest_short_dte_options.py:48-49,120-121` (`--start-date`, `--end-date` CLI flags).
  - `tests/test_bar_store.py:195-260`, `tests/test_schwab_sync.py:401-461`, `tests/test_analytics_visualize.py:106-152`, `tests/test_institutional_short_dte.py:2109-2437`.
