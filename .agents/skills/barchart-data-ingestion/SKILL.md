---
name: barchart-data-ingestion
description: >-
  Runbook and data-integrity guardrails for analyzing, normalizing, and archiving
  Barchart historical intraday CSV exports (e.g., $TICK, $VIX, market internals)
  into rth_open_backtest's RthBarStore canonical sidecar layout. Use when ingesting
  or updating files from data/Barchart Data/ or other multi-chunk Barchart CSV
  downloads, checking parity against Schwab/ThetaData stores, or adding parallel
  vendor sidecars ($VIX_BC, $TICK_BC).
---

# Barchart Intraday CSV Ingestion Playbook — `rth_open_backtest`

## Raw Barchart Export Quirks

- **Multi-chunk exports:** Barchart splits intraday downloads at 20,000 rows (`file.csv`, `file (1).csv`, ...) in **reverse-chronological** order with overlapping boundary timestamps.
- **Schema & footer:** Read with `encoding="utf-8-sig"`, drop trailing disclaimer lines starting with `"Downloaded"`, and map `Time -> timestamp`, `Open/High/Low/Latest/Volume -> open/high/low/close/volume`.
- **Timestamps:** Naive **`America/New_York` (ET) left-labeled bar-open** timestamps (`%Y-%m-%d %H:%M`, verified across EDT and EST). Localize with `tz_localize(ET_TZ, ambiguous="infer", nonexistent="raise")` and convert to `UTC`.

## Verified Feed Discrepancies & Safety Redlines

1. **Preserve default baselines (Non-Destructive Default):**
   - Never overwrite `data/ohlcv_5m/$VIX_5m.csv`, `data/ohlcv_5m/$TICK_5m.csv`, `data/ohlcv_1m/$VIX_1m.csv`, or `data/ohlcv_1m/$TICK_1m.csv` without explicit user approval—doing so can shift Wave 6A/8A/8B historical reproduction.
   - Default to parallel `$<BASE>_BC_<TF>.csv` sidecars (`$VIX_BC`, `$TICK_BC`) and verify pre- vs. post-migration SHA-256 hashes of untouched defaults.
2. **Barchart `$TICK` (`+10,000` Offset + `~0.65×` Amplitude Difference):**
   - Subtract `10000.0` from `open`, `high`, `low`, `close` (Barchart centers NYSE TICK at `10,000` to avoid negative prices).
   - Even after `-10,000`, Barchart TICK has `~0.65×` the std of Schwab `$TICK` (`r = 0.75–0.81` at `0m` lag) and opens near `0` at `09:30 ET` rather than gap values. **Never splice Barchart TICK directly onto Schwab `$TICK`** without accounting for the `~1.53×` scale discontinuity; note fixed thresholds (e.g., `tick_min = 400.0`) are `~1.5×` stricter on `$TICK_BC`.
3. **Barchart `$VIX` (`rth_only=True` Mandatory on Canonical Stores):**
   - Raw Barchart VIX exports include CBOE Global Trading Hours (`03:15–09:15 ET`) and post-close (`16:00–16:15 ET`).
   - Always save canonical `$VIX_BC` CSVs with `rth_only=True` (`09:30–15:55`/`15:59 ET`) because `backtest_short_dte_options.py` and `walk_forward_short_dte.py` load `data/ohlcv_5m` with `rth_only=False`—ETH bars would corrupt `compute_vix_intraday_vwap`.
   - Known CBOE quirks: VIX 5m includes short `09:30–11:30 ET` holiday sessions; VIX 1m starts at `09:31 ET` (`389` bars/day).
4. **Signed Internal Registration in `RthBarStore`:**
   - Any new signed internal symbol (e.g., `$TICK_BC`, `$ADD_BC`) MUST be added to `SIGNED_INTERNAL_SYMBOLS` in `rth_backtest/bar_store.py` (with unit test assertions in `tests/test_bar_store.py`), otherwise `clean_ohlcv_bars` silently drops all `<= 0` bars.
   - Prefixing with `$` automatically excludes the sidecar from unscoped equity universe loads via `is_market_internal_symbol(...)` / `exclude_internals=True`.

## Step-by-Step Workflow

1. **Analyze before moving:**
   - Stitch chunks in memory; assert `bad_dt == 0`, `conflicts == 0` on duplicate timestamps, and `0` OHLC violations.
   - Cross-check overlapping dates against existing `data/ohlcv_1m/` and `data/ohlcv_5m/` stores across both EDT and EST months (offset, amplitude/scale ratio, lag correlation, missing dates, early-close padding).
   - If the user's integration preference (parallel sidecars vs. in-place replacement vs. archiving raw chunks) is unspecified, present findings and ask before modifying files.
2. **Record baseline hashes:** Capture SHA-256 hashes of existing `$VIX` / `$TICK` CSVs before writing.
3. **Register signed symbols (if adding new signed sidecars):** Update `SIGNED_INTERNAL_SYMBOLS` in `rth_backtest/bar_store.py` and `test_signed_internal_symbols_preserve_negative_and_zero_bars` in `tests/test_bar_store.py`.
4. **Normalize and save via `RthBarStore`:**
   - Run a one-shot `.venv\Scripts\python.exe -` script (do not leave throwaway `.py` files in the repo).
   - Save RTH-only canonical CSVs via `RthBarStore(..., rth_only=True).save_symbol(...)`.
   - For 1m-only internals like `$TICK_BC`, causally derive 5m via `resample_ohlcv(df_1m, "1m", "5m", rth_only=True, allow_non_positive_prices=True)`.
5. **Archive raw exports:**
   - Move original chunks (preserving filenames and ETH bars) into `data/raw/barchart/<dataset>/` (e.g., `tick_1m/`, `vix_1m/`, `vix_5m/`), remove the staging folder (e.g., `data/Barchart Data/`), and update `data/raw/barchart/README.md`.

## Verification Checklist

- [ ] Pre/post SHA-256 hashes of untouched `$VIX`/`$TICK` defaults match 100%.
- [ ] All canonical CSVs reload cleanly via `RthBarStore.load_symbol(...)` (`format_validation_summary`, strictly monotonic unique UTC index, `0` NaNs/non-finites/OHLC errors).
- [ ] `RthBarStore(..., timeframe="5m").load_universe(exclude_internals=True)` excludes `$VIX_BC` / `$TICK_BC`.
- [ ] If `.py` files were edited, `.\.venv\Scripts\pytest.exe`, `.\.venv\Scripts\ruff.exe check .`, and `.\.venv\Scripts\basedpyright.exe` all pass with 0 errors.
- [ ] `.agents/brain/activeContext.md` updated and verified `<= 4,096` bytes.
- [ ] **PowerShell CLI usage:** Always single-quote `$`-prefixed symbols (`--vix-symbol '$VIX_BC' --tick-symbol '$TICK_BC'`) so PowerShell does not expand `$` variables.
