# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (Wave 6A promoted; Waves 6B–10 committed; Wave 11 + Phase 1 `rth_rust_core` uncommitted)
- **Latest Milestone:** **`pytest-xdist`, Vectorized `_make_rth_bars` & `LOW`-Backlog Closure — Gate A `PASS` + Gate B `PASS` (`Mode A`, `0` open)** (`GATE_A_HASH=8D55556B...`, `RUST_CRATE_HASH=4EB5D7EE...`, `cargo 14/14`, `pytest 187/187` `-n 6` `269.49s` [`2.21x`], `32/32` `M1..M6` kills, `0` open backlog: `RUST-LOW-01/02`, `W11-LOW-01/02` `CLOSED`). `canonical_tier13_short_dte.json` (`0AABD57C...`) untouched.

## Active Modules & Data
- `rust/rth_rust_core/`: PyO3 `0.24` `abi3-py311` (`memmap2`, `libm`, `serde_json`, `0` `rust-numpy`) zero-copy `.npy` CSR `mmap` v2 + `from_buffers`, BS/Greeks/Acklam PPF, US `America/New_York` DST DTE, 2-stage `find_contract`, `mark_position_at_ns`, `extract_em_inputs_at_ns`, `compute_gex_at_ns`, `compute_iv_term_ratio_at_ns`.
- `rth_backtest/`: `_rust_bridge.py` (`Protocol`-typed, `RTH_DISABLE_RUST=1` toggle), `bar_store.py`, `schwab_sync.py` (`100 req/min`), `thetadata_client.py`, `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, streaming CSR `mmap` v2 + Rust fast methods + Windows `rev_*` lock release), `{analytics,engine,validation,portfolio_combine,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py` (Waves 4–11 + lazy `get_chain` deferral).
- Root CLIs: `{download_schwab_5m,download_barchart_1m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte,combine_portfolio_sleeves}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Data (`data/ohlcv_{5m,1m}/`): SIP `SPY`/`QQQ`/`IWM`/`XLK`/`RSP_BC` `5m` (`63.2k`r, `814`s, `2023-10-02..2026-12-29`); `1m` (`315.8k`r); `$VIX` (`835`s/`831`s); chains (`SPY 117.2M`/`QQQ 117.4M`/`IWM 90.6M`r + `.chain_mmap_cache` v2); `$TICK_5m` (`186`s); `$VIX_BC_5m` (`770`s).

## Verification & WFA Status
- **`pytest-xdist`, Vectorization & Backlog Closure (Gate A/B `PASS`, `Mode A`):** `8D55556B...`/`4EB5D7EE...`, `cargo 14/14`, `pytest 187/187` (`-n 6 --dist=worksteal`, `269.49s`, `2.21x`, `16/16` det.), `_make_rth_bars` `18/18` `0`-ULP, `32/32` `M1..M6` + `3/3` `W11-LOW-01` + `9/9` `W11-LOW-02` killed; **`0` open**.
- **Phase 1 `rth_rust_core` (Gate A/B + Gate C A/B):** `W6_C02`: `rust_on=93.402s` vs `py_off=204.982s` (`2.19x`, `67`t `+$2,537.31` `PF 1.79`, `0` drift). `RUST-LOW-01/02` `CLOSED`.
- **Wave 11 (`2/4`, `NOT PROMOTED`):** `9B90B4BE...` (`61/61` killed; `W11-LOW-01/02` `CLOSED`). `11F`: `63`t `+$3,290.24` `PF 2.68` `DD 3.79%` `Sharpe 1.4454` `8/11` Qs `>= $0`. `10F`: `57`t `+$3,797.43` `PF 3.36`.
- **Wave 10 (`1/4`, `NOT PROMOTED`):** `E353BA61...` (`34/34` killed). `11F`: `80`t `+$1,940.45` `PF 1.54` `DD 8.40%` `Sharpe 0.7786`. `W10_C00`: `+$3,783.37` `PF 1.88`.
- **Wave 9 (`0/4`, `NOT PROMOTED`):** `40FAC99C...` (`51/51` killed). `11F`: `134`t `+$1,061.92` `PF 1.17` `DD 12.96%` (`IWM -$2,129.07`).
- **Barchart `W6_C02` A/B (`$50k`):** `$VIX_BC`+`RSP` (`70`t `+$3,261.06` `PF 2.21`) matched `$VIX`+`RSP` (`69`t `+$3,331.26` `PF 2.27`).
- **Wave 8B (`3/4`, `NOT PROMOTED`):** `B63AFB86...` (`84/84` killed). `306d`: `56`t `PF 2.26` `+$2,233.97` `DD 6.01%`.
- **Wave 8A (`3/4`, `NOT PROMOTED`):** `DA3E9D43...` (`35/35` killed). `306d`: `58`t `PF 2.26` `+$2,450.97` `DD 7.64%`.
- **Wave 6A Promoted (Sole Prod):** `W6_C02` (`canonical_tier13_short_dte.json`; `Q2..Q6`: `63`t `PF 2.40` `1-lot 2.14` `DD -1.75%` `+$3,269.86` `Sharpe 1.41`).
