# Gate B Handoff — Phase 2C `rth_rust_core`

- **Active Gate B Mode:** `Mode A: Full Quant & Mutation Audit`
- **Gate A Status:** `PASS`
- **GATE_A_HASH:** `574AB6EC5A13AFA06AB84E8B8562FD3216FCBE92F0C43093E41866A0F5B079E9` (`FILES=45`: 44 `.py` + `pyproject.toml`)
- **RUST_CRATE_HASH:** `B9F70700605297711DA840C8AB33F73C37CCA51CAE258E3929DBC8275D597DE8` (`RUST_FILES=17`, excluding `target/`)

## Gate A Results
- `cargo test --manifest-path rust/rth_rust_core/Cargo.toml`: `52 passed; 0 failed` (doc-tests: `0 passed; 0 failed`)
- Suppression scan (`# noqa`, `# type: ignore`, `# pyright: ignore`): `0` across `44` `.py` files
- `ruff check --no-cache .`: `All checks passed!`
- `basedpyright`: `0 errors, 0 warnings, 0 notes`
- `pytest -v`: `212 passed, 18 warnings in 66.03s` (`PYTEST_WALL_CLOCK_SEC=67.43`)

## Phase 2C Surgical Remediation Delta
- **`equities.rs` (`py_floordiv_pos`):** Updated to match CPython `Objects/floatobject.c::float_divmod` identically for positive finite inputs (including `d - f > 0.5` round-up guard and non-positive/non-finite `0` guard). Added Rust unit tests pinning `CARR` `(100.0, 0.8528734319041646) -> 117`, exact multiples, `k - 1e-15`, `k + 1e-15`, and `k + 0.5` boundaries.
- **`ohlcv_io.rs` & `npy_mmap.rs` (`< 4 MiB` `fs::read` optimization):** Added `MMAP_THRESHOLD_BYTES = 4 * 1024 * 1024` in `ohlcv_io.rs`. Files `< 4 MiB` use `std::fs::read` (`load_npy_bytes`) to eliminate small-file Windows `CreateFileMappingW`/`MapViewOfFile` overhead and active-mmap locks; files `>= 4 MiB` use `memmap2::Mmap` (`load_npy_mmap`). Both share identical `.npy` header/dtype/endianness/1-D C-contiguous/exact-byte-length validation, covered by `test_npy_loader_fs_read_and_mmap_paths_valid_and_corrupt`.
- **`P2C-LOW-01` (`rth_backtest/engine.py`):** Hardened `StrategyConfig.__post_init__` with `VWAP_MODES` membership, `not isinstance(..., bool)` integer/float guards, `rvol_min_periods <= rvol_lookback_days`, finite checks, `>= 0.0` bounds on risk/sizing/cost/`scale*_pct`, `> 0.0` bounds on `scale1_r`/`scale2_r`/`max_stop_atr`, and `min_disp_atr <= max_disp_atr`.
- **`P2C-LOW-02` (`push_to_github.ps1`):** Prefixed `\.chain_mmap_cache(?:[\\/]|$)` and `\.ohlcv_mmap_cache(?:[\\/]|$)` in `$blockedPathPattern` with `(?:.*[\\/])?` to block nested non-`data/` sidecar caches at any depth.
- **`P2C-LOW-03` + `float_divmod` parity (`tests/test_rust_core_parity.py`):** Added `close == 102.0` duplicate `keep="last"` assertion in `test_m12`, plus `volume_capped=True` (`vols[i] != vols[i+1]`), end-to-end `CARR`-ratio (`117` shares), 5,000-pair brute-force `(v, w)` `float // float` fuzz parity against CPython, and `StrategyConfig.__post_init__` validation checks in `test_m14_execution_edge_cases_parity`.

## Phase 2C Scope
- Rust: `rust/rth_rust_core/src/{lib,ohlcv_io,npy_mmap,features,equities}.rs`
- Python: `rth_backtest/{_rust_bridge,bar_store,engine}.py`, `rth_backtest/options/pricing.py`, `rth_backtest/strategies/institutional_short_dte/regime.py`, `tests/test_rust_core_parity.py`
- Repo config: `.gitignore`, `push_to_github.ps1`
- Untouched: `rust/rth_rust_core/Cargo.toml`, `outputs/canonical_tier13_short_dte.json` (`0AABD57C8F086526A2F80FC3498F1D100AC79E6AB47C45220DE4A595A956B8A0`)

## Key Audit Focus
- Mutation probes: `M12`, `M13`, `M14`
- Verify `ohlcv_io` CSV/NPY roundtrip, `< 4 MiB` `fs::read` vs `>= 4 MiB` `mmap` parity & BOM/RTH filtering, `features` causal HV/trend parity, and `equities` ATR/TOD-RVOL/CPython `float_divmod`/same-bar BE parity.
