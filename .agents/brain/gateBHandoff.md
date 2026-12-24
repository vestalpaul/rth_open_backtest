# Gate B Handoff — Wave 4 Remediation Re-Audit (`MED-W4-1/2`, `LOW-W4-1/2/3a/3b`)

- **Gate B Mode:** `Mode A: Full Quant & Mutation Audit (Wave 4 Remediation Re-Audit)`
- **GATE_A_HASH:** `GATE_A_HASH=E0AC6B40D21E4AD313B02C5F1F18A0CD6A4D0A5AF80214C5C28E64FD2ECE24BB FILES=40`
- **Gate A Stamp (Python 3.14.9, `.venv`):** `39` `.py` files, `0` suppressions, `ruff check --no-cache .` `0` errors, `basedpyright` `0 errors, 0 warnings, 0 notes`, `pytest -v` `108/108 PASS` (`232.18s`, 3 upstream deprecation warnings).
- **Prior Findings Addressed:** `MED-W4-1` (`M2` `-25%` crash + intraday crash), `MED-W4-2` (`M5` cross-session `N`-bar + 5-session `breadth_5m` replay), `LOW-W4-1` (duplicate/blank `candidate_id` guard), `LOW-W4-2` (`NaN` RVOL SQLite `0.0` round-trip), `LOW-W4-3a` (compact 2×3 CLI fixture, `72->6` runs), `LOW-W4-3b` (`END_OF_BACKTEST` RTH clamp).
- **Backward Compatibility:** Strategy/risk defaults & 34-col `TradeTelemetryRecord` schema unchanged; zero OAuth/secret access; `108/108` tests preserved.

## Protected Critical-Path Files Touched
- `rth_backtest/strategies/institutional_short_dte/runner.py` (`L2667-L2676`): clamp `END_OF_BACKTEST` flatten to final RTH bar via `sym_5m_arrays[sym].is_rth` (fallback `len(df5) - 1`).
- `rth_backtest/strategies/institutional_short_dte/walk_forward.py` (`L93-L108`, `L417-L422`, `L562-L598`): add & enforce `validate_unique_candidates` in `evaluate_candidates_by_quarter` and `run_short_dte_walk_forward`.

## Supporting Modified Ranges
- `rth_backtest/strategies/institutional_short_dte/__init__.py` (`L129`, `L244`): export `validate_unique_candidates`.
- `tests/test_institutional_short_dte.py` (`L11`, `L15`, `L85`, `L96`, `L5917-L5946`, `L6046-L6054`, `L6131-L6147`, `L6188-L6475`, `L6546-L6771`): close `MED-W4-1`, `MED-W4-2`, `LOW-W4-1`, `LOW-W4-2`, `LOW-W4-3a`, `LOW-W4-3b`.

## Key Audit Focus (`M1..M10` — `10/10` Mutation Kill Verification)
1. **`M2` (`MED-W4-1`):** Opposing `-25%` crash on `target_d` asserts `trend_crash[target_d] == "BULLISH"` & `days[23] == "BEARISH"`, plus intraday `>= 14:00 ET` `-25%` crash keeps `BULL_TREND_PUT_SETUP_A_BLOCKED` firing.
2. **`M5` (`MED-W4-2`):** Direct `_same_session_nbar_return` boundary unit test + 5-session (`d0..d4`) `BREADTH_ETF_VWAP` replay (`+100%` `d1` gap & falling bars, omitted `d2` breadth, real `d3` `CALL` entry, `d4` corruption without `end_date` truncation).
3. **`M9` (`LOW-W4-3b`) & `M10` (`LOW-W4-1`):** `19:55 ET` sentinel (`999.0`) on `3_5_DTE` `END_OF_BACKTEST` clamps exit to `16:00:00 ET` & `spot_exit < 900.0`; duplicate/blank `candidate_id`s raise `ValueError` in both WFA entrypoints; `LOW-W4-2` reloads `rvol_5m_at_entry == 0.0` from SQLite; `LOW-W4-3a` CLI fixture asserts non-empty folds/summaries.
