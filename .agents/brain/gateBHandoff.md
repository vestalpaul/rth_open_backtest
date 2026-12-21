# Gate B Handoff — Wave 1 (Infrastructure, Low-RAM CSR Cold Build & `$TICK` Continuity)

- **Gate B Mode:** `Mode A: Full Quant & Mutation Audit`
- **GATE_A_HASH:** `GATE_A_HASH=3EF9569D25D9F03F49F097D834415CABB49E3DB6AC78426C958478DE5060392B FILES=35`
- **Gate A Stamp (Python 3.14.9, `.venv`):** `34` `.py` files, `0` suppressions, `ruff check --no-cache .` `0` errors, `basedpyright` `0 errors, 0 warnings, 0 notes`, `pytest -v` `93/93 PASS` (3 upstream deprecation warnings).
- **Backward Compatibility:** Strategy/risk thresholds & 34-col `TradeTelemetryRecord` unchanged; `ANTI_CHASE_TIMEOUT` untouched; CSV chain path & `_MMAP_CACHE_SCHEMA_VERSION = 2` unchanged; `download_thetadata_ohlcv.py` `--overwrite` defaults `False` & `--venue` defaults `None`.

## Protected Critical-Path Files Touched
- `download_thetadata_ohlcv.py` (`L1-L747`, NEW)
- `rth_backtest/options/chain_store.py` (`L5`, `L773-L984`, `L1229-L1282`, `L1291`, `L1296`, `L1396-L1481`, `L1525-L1536`)
- `backtest_short_dte_options.py` (`L8`, `L14`, `L26-L114`, `L174-L185`, `L197-L219`)
- `rth_backtest/strategies/institutional_short_dte/runner.py` (`L1025`, `L1309-L1316`)

## Supporting Modified Ranges
- `pyproject.toml` (`L33`, `L60`)
- `tests/test_options_core.py` (`L17`, `L2719-L3303`)
- `tests/test_institutional_short_dte.py` (`L15`, `L5421-L5612`)

## Key Audit Focus
1. `download_thetadata_ohlcv.py`: Schwab-priority `pd.concat([theta_df, existing_df])` (`keep="last"`), inclusive `<= 28d` chunking, causal left-labeled `index_history_price` RTH `[09:30, 16:00)` aggregation, `--probe-tick` signed `$TICK` preservation, MRO/gRPC fast-fail (`attempts == 1`), dual-secret (`api_key` + `session_uuid`) raw/`%XX`/`quote_plus` redaction.
2. `chain_store.py`: No `b"rth_thetadata_meta"` gating; inline Parquet core-column read; monotonic identity skip of `argsort`/`iloc`; release of `df_sorted`/`df`/`ts_*` before symbol scan; PyArrow `iter_batches` `final_mask` alignment under dropped `keep_group=False` snapshots & empty-string parity vs CSV; post-save `mmap_mode="r"` rebind + `gc.collect()`.
3. `backtest_short_dte_options.py` & `runner.py`: Strict `< min(tick_1m_dates)` ET `$TICK` splice (no intra-session mixing), CLI `1m` vs `5m` RTH session-gap `WARNING:`, and same-session `tick_dates[t_end - 1] == bar_date` + bounded same-session `t_start` lookback guard.
