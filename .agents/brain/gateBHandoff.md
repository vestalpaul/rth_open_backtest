# Gate B Handoff — Wave 10

- **Active Gate B Mode:** Mode A: Full Quant & Mutation Audit
- **Gate A Verification:** `GATE_A_HASH=E353BA6172313BE377D99A7EBE6E2691F65C183E64E164EE5B42A9BF709819A1` `FILES=43` (`42` `.py` + `pyproject.toml`, `11/11` root `*.py`, `pytest 166/166 PASS`, `ruff 0`, `basedpyright 0/0/0`, `0` suppressions)

## Modified Ranges (`path:line`)
- `rth_backtest/options/chain_store.py`: `L9,L17,L675-679,L780-805,L1046-1051,L1268-1748,L2025-2030`
- `rth_backtest/strategies/institutional_short_dte/walk_forward.py`: `L5-34,L2035-2198,L2403-2671,L2773-2797`
- `rth_backtest/strategies/institutional_short_dte/__init__.py`: `L139,L143,L232,L274`
- `walk_forward_short_dte.py`: `L15-34,L54-73,L121-130,L161,L211-226`
- `backtest_short_dte_options.py`: `L22,L181`
- `tests/test_options_core.py`: `L3381-3797`
- `tests/test_institutional_short_dte.py`: `L74,L107,L15687-16780` (file end `L16787`)

## Backward-Compatibility Summary
- `signals.py`/`regime.py`/`profile_and_execution.py`/`runner.py`/`engine.py`, `build_wave4..build_wave9`, and `outputs/canonical_tier13_short_dte.json` untouched; canonical `W10_C00 == replace(W9_C01, primary_symbols=("SPY","QQQ"))`; unsorted Parquet `mergesort` fallback; `workers=1` default & non-file `chain_port` sequential fallback; `bars_1m`/coverage scoped to primary symbols.

## Key Audit Focus (`M1..M5`)
- **M1:** 2-pass streaming CSR `mmap` v2 cold build (no `pd.read_parquet` on monotonic), cross-batch `snap_spot`, custom/default DTE `.npy` cleanup, `rev_...` lock-nonce & double-`OSError` read-only fallback (no double `_save_mmap_cache`), `clear_materialized_cache()`.
- **M2:** 12-candidate Wave 10 grid (`W10_C00..C11`), `W10_C05`/`C11` branch from `C03`/`C09`, `36/98` canonical vs `18/47` default catalysts, `W10_C00 == W9_C01(SPY,QQQ)` oracle parity.
- **M3:** End-to-end `CALL_SETUP_A` rung isolation (`VIX=12.2` `13.5->11.5`, `POSITIVE_GEX` bull exemption & `$4.95` pin-aligned `NEUTRAL` `$468` haircut rejection, 1-lot `(0.25, 0.12)` ratchet spy `BREAKEVEN_STOP` vs `PROFIT_RATCHET_STOP` + PUT `(0.40, 0.20)` guard).
- **M4:** `resolve_required_bar_symbols` sidecar loading (`SPY`-only `QQQ_5m` without `QQQ_1m` warnings), `--workers 2` vs `1` Windows-spawn Parquet WFA bit-identity, `workers=0`/`True` `ValueError` guards.
- **M5:** 10-session `10x` OHLC / `100x` volume Hide-the-Future prefix bit-identity on `W10_C04` (`SPY+QQQ`) and `W10_C11` (`SPY`-only + `QQQ_5m` + `STOP_RISK_PCT`).
