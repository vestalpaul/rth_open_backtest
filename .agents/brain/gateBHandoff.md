# Gate B Handoff - Phase 2A rth_rust_core

- Status: GATE A PASS (stopped before Gate B / commit)
- Baseline Commit: `241c86f`
- Scope: Zero-Copy CSR Selection & `RUNNER_LOCK`, Batched `1m` Intrabar Window Marking, `RustSyntheticChainGenerator` for `CausalSyntheticChainAdapter`
- `GATE_A_HASH`: `0A67098BDDD64A271FE949CE5550C7DB2197894717787627183F11E81E87861F` (`FILES=45`)
- `RUST_CRATE_HASH`: `29B2A37BC620764D88642A8CA9F94B103A7FEEFF24CD12B016EB916D2F359188` (`RUST_FILES=12`)
- `cargo test`: `21 passed; 0 failed; 0 ignored` (doc-tests `0 passed; 0 failed`)
- `ruff check --no-cache .`: `All checks passed!`
- `basedpyright`: `0 errors, 0 warnings, 0 notes`
- Inline suppressions (`noqa`/`type: ignore`/`pyright: ignore`): `0` across `44` `.py` files
- `pytest -v`: `194 passed, 18 warnings in 85.23s` (`-n 6 --dist=worksteal`)
- `PYTEST_WALL_CLOCK_SEC`: `86.38` (`3.12x` speedup vs prior `269.49s`)
- Modified files: `rth_backtest/_rust_bridge.py`, `rth_backtest/options/chain_store.py`, `rth_backtest/strategies/institutional_short_dte/runner.py`, `rust/rth_rust_core/src/dte.rs`, `rust/rth_rust_core/src/lib.rs`, `rust/rth_rust_core/src/store.rs`, `tests/test_rust_core_parity.py`
- Added files: `rust/rth_rust_core/src/selection.rs`, `rust/rth_rust_core/src/synthetic.rs`
- Guardrails: `outputs/canonical_tier13_short_dte.json` untouched; no `git commit` or `git push` run.
