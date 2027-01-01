# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (Wave 6A promoted; Waves 6B–11 + Phase 1/2A committed; Phase 2B `rth_rust_core` Gate A/B/C verified)
- **Latest Milestone:** **Phase 2B `rth_rust_core` — Gate A/B/C `PASS` (`0` Backlog)** (`552AB7BB...`/`92486864...`, `cargo 40/40`, `pytest 203/203` `76.74s`; `HIST 14.23s` [`11.86x`], `SYNTH 11.00s` [`7.94x`], `0` drift). `canonical_tier13_short_dte.json` (`0AABD57C...`) untouched.

## Active Modules & Data
- `rust/rth_rust_core/`: PyO3 `0.24` `abi3-py311` (`memmap2`, `libm`, `serde_json`, `0` `rust-numpy`) CSR `mmap` v2 + `from_buffers` + `BufferScalar` `memoryview` guard, BS/Greeks/PPF, US DST DTE, `{calendar,volume_profile,features,selection,synthetic,gex,store}.rs`.
- `rth_backtest/`: `_rust_bridge.py` (`Protocol`-typed, `RTH_DISABLE_RUST=1` toggle), `bar_store.py`, `schwab_sync.py` (`100 req/min`), `thetadata_client.py`, `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, streaming CSR `mmap` v2 + Rust fast methods + Windows `rev_*` lock release), `{analytics,engine,validation,portfolio_combine,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py` (Waves 4–11 + lazy `get_chain` deferral).
- Root CLIs: `{download_schwab_5m,download_barchart_1m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte,combine_portfolio_sleeves}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Data (`data/ohlcv_{5m,1m}/`): SIP `SPY`/`QQQ`/`IWM`/`XLK`/`RSP_BC` `5m` (`63.2k`r, `814`s, `2023-10-02..2026-12-29`); `1m` (`315.8k`r); `$VIX` (`835`s/`831`s); chains (`SPY 117.2M`/`QQQ 117.4M`/`IWM 90.6M`r + `.chain_mmap_cache` v2); `$TICK_5m` (`186`s); `$VIX_BC_5m` (`770`s).

## Verification & WFA Status
- **Phase 2B `rth_rust_core` (`calendar.rs`, `volume_profile.rs`, `features.rs` — Gate A/B/C `PASS`, `Mode B`):** `552AB7BB...`/`92486864...` (`RUST_FILES=15`), `cargo 40/40`, `pytest 203/203` (`-n 6`, `76.74s`), `22/22` kills, `0` suppressions; `P2B-HIGH-01`/`P2B-MED-01`/`P2B-LOW-01..02` & `P2A-LOW-01..03` `CLOSED`. `W6_C02`: `HIST` `14.233s` vs `168.789s` (`11.86x`, `67`t `+$2,537.31` `PF 1.79`); `SYNTH` `10.996s` vs `87.257s` (`7.94x`, `38`t `+$102.49` `PF 1.05`); `max_eq_diff=0.000e+00`.
- **Phase 2A `rth_rust_core` (Gate A/B `PASS[W]` / Gate C `PASS`, `Mode A`):** `0A67098B...`/`29B2A37B...`, `cargo 21/21`, `pytest 194/194` (`-n 6`, `94.03s`), `14/14` kills (`12+2`), `get_chain()==0`, `0`-ULP HTF. `W6_C02`: `HIST` `82.07s` vs `168.438s` (`2.05x`, `67`t `+$2,537.31` `PF 1.79`); `SYNTH` `61.628s` vs `84.455s` (`1.37x`, `38`t `+$102.49` `PF 1.05`).
- **`pytest-xdist`, Vectorization & Backlog Closure (Gate A/B `PASS`, `Mode A`):** `8D55556B...`/`4EB5D7EE...`, `cargo 14/14`, `pytest 187/187` (`-n 6`, `269.49s`, `2.21x`), `_make_rth_bars` `18/18` `0`-ULP, `32/32` `M1..M6` + `W11-LOW-01/02` `CLOSED`.
- **Phase 1 `rth_rust_core` (Gate A/B + Gate C A/B):** `W6_C02`: `rust_on=93.402s` vs `py_off=204.982s` (`2.19x`, `67`t `+$2,537.31` `PF 1.79`, `0` drift). `RUST-LOW-01/02` `CLOSED`.
- **Wave 11 (`2/4`, `NOT PROMOTED`):** `9B90B4BE...` (`61/61` killed; `W11-LOW-01/02` `CLOSED`). `11F`: `63`t `+$3,290.24` `PF 2.68` `DD 3.79%` `Sharpe 1.4454` `8/11` Qs `>= $0`. `10F`: `57`t `+$3,797.43` `PF 3.36`.
- **Waves 8A–10 (`NOT PROMOTED`):** `W10` `1/4` (`E353BA61...`, `11F`: `80`t `+$1,940.45` `PF 1.54` `DD 8.40%`); `W9` `0/4` (`40FAC99C...`, `11F`: `134`t `+$1,061.92` `PF 1.17`); `W8B` `3/4` (`B63AFB86...`, `56`t `PF 2.26` `+$2,233.97`); `W8A` `3/4` (`DA3E9D43...`, `58`t `PF 2.26` `+$2,450.97`).
- **Wave 6A Promoted (Sole Prod):** `W6_C02` (`canonical_tier13_short_dte.json`; `Q2..Q6`: `63`t `PF 2.40` `1-lot 2.14` `DD -1.75%` `+$3,269.86` `Sharpe 1.41`).
