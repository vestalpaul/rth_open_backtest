# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (Wave 6A promoted; Waves 6B–10 committed; Wave 11 + Phase 1 `rth_rust_core` uncommitted)
- **Latest Milestone:** **Phase 1 `rth_rust_core` Zero-Copy CSR `mmap` v2 — Gate A `PASS` + Gate B `PASS WITH WARNINGS` (`Mode A`, `32/32` combined mutants killed; `RUST-LOW-01/02` open) + Gate C A/B Sign-Off** (`W6_C02`: `rust_on=93.402s` vs `py_off=204.982s`, `2.19x`, `0` drift; `GATE_A_HASH=040D5DBA...` `FILES=45`, `RUST_CRATE_HASH=0EED0515...` `RUST_FILES=10`, `cargo test 10/10`, `pytest 179/179`). `canonical_tier13_short_dte.json` (`W6_C02`, `0AABD57C...`) untouched.

## Active Modules & Data
- `rust/rth_rust_core/`: PyO3 `0.24` `abi3-py311` (`memmap2`, `libm`, `serde_json`, `0` `rust-numpy`) zero-copy `.npy` CSR `mmap` v2 + `from_buffers`, BS/Greeks/Acklam PPF, US `America/New_York` DST DTE, 2-stage `find_contract`, `mark_position_at_ns`, `extract_em_inputs_at_ns`, `compute_gex_at_ns`, `compute_iv_term_ratio_at_ns`.
- `rth_backtest/`: `_rust_bridge.py` (`Protocol`-typed, `RTH_DISABLE_RUST=1` toggle), `bar_store.py`, `schwab_sync.py` (`100 req/min`), `thetadata_client.py`, `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, streaming CSR `mmap` v2 + Rust fast methods + Windows `rev_*` lock release), `{analytics,engine,validation,portfolio_combine,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py` (Waves 4–11 + lazy `get_chain` deferral).
- Root CLIs: `{download_schwab_5m,download_barchart_1m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte,combine_portfolio_sleeves}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Data (`data/ohlcv_{5m,1m}/`): SIP `SPY`/`QQQ`/`IWM`/`XLK`/`RSP_BC` `5m` (`63.2k`r, `814`s, `2023-10-02..2026-12-29`); `1m` (`315.8k`r); `$VIX` (`835`s/`831`s); chains (`SPY 117.2M`/`QQQ 117.4M`/`IWM 90.6M`r + `.chain_mmap_cache` v2); `$TICK_5m` (`186`s); `$VIX_BC_5m` (`770`s).

## Verification & WFA Status
- **Phase 1 `rth_rust_core` (Gate A `PASS` + Gate B `PASS WITH WARNINGS` + Gate C A/B Sign-Off):** `Mode A` (`0` C/H/M, `32/32` killed; `RUST-LOW-01/02` open). `W6_C02`: `rust_on=93.402s` vs `py_off=204.982s` (`2.19x`, `67`t `+$2,537.31` `PF 1.79`, `max_eq_diff=0.000e+00`).
- **Wave 11 (`2/4`, `NOT PROMOTED`):** Gate B `PASS WITH WARNINGS` (`9B90B4BE...`, `61/61` killed; `W11-LOW-01/02` open). `Anchored 11F` (`682d`): `63`t `+$3,290.24` `PF 2.68` `1-lot 2.79` `DD 3.79%` `Sharpe 1.4454` `8/11` Qs `>= $0` (`W11_C02` modal `6/11`). `Rolling 10F`: `57`t `+$3,797.43` `PF 3.36` `DD 3.78%`. `W11_C02_RSP_BC`: `60`t `+$3,998.32` `PF 2.66`.
- **Wave 10 (`1/4`, `NOT PROMOTED`):** `E353BA61...` (`34/34` killed). `Anchored 11F`: `80`t `+$1,940.45` `PF 1.54` `DD 8.40%` `Sharpe 0.7786`. `W10_C00`: `+$3,783.37` `PF 1.88`.
- **Wave 9 (`0/4`, `NOT PROMOTED`):** `40FAC99C...` (`51/51` killed). `Anchored 11F`: `134`t `+$1,061.92` `PF 1.17` `DD 12.96%` (`IWM -$2,129.07`).
- **Barchart `W6_C02` A/B (`$50k`):** `$VIX_BC`+`RSP` (`70`t `+$3,261.06` `PF 2.21`) matched `$VIX`+`RSP` (`69`t `+$3,331.26` `PF 2.27`).
- **Wave 8B (`3/4`, `NOT PROMOTED`):** `B63AFB86...` (`84/84` killed). `306d`: `56`t `PF 2.26` `+$2,233.97` `DD 6.01%` `Sharpe 1.4878`.
- **Wave 8A (`3/4`, `NOT PROMOTED`):** `DA3E9D43...` (`35/35` killed). `306d`: `58`t `PF 2.26` `+$2,450.97` `DD 7.64%` `Sharpe 1.5736`.
- **Wave 7A/7B (`1/4`, `NOT PROMOTED`):** `7B` `306d`: `24`t `PF 0.77` `-$263.93` (`3A` `PF 1.86`); `7A` `306d`: `15`t `PF 1.19` `+$92.76` (`3A` `PF 2.19`).
- **Wave 6A Promoted (Sole Prod):** `W6_C02` (`outputs/canonical_tier13_short_dte.json`; `Q2..Q6`: `63`t `PF 2.40` `1-lot 2.14` `DD -1.75%` `+$3,269.86` `Sharpe 1.41`).
