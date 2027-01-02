# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (Wave 6A prod; Waves 6B–11 + P1/2A/2B/2C committed; Phase 3 `rth_rust_core` Gate A/B/C `PASS`)
- **Latest Milestone:** **Phase 3 `rth_rust_core` — Gate A/B/C `PASS` (`Mode B`)** (`87142574...`/`8C6B0584...`, `FILES=45`, `RUST=21`, `cargo 70/70`, `pytest 218/218`, `0` suppressions; `P3-HIGH-01`/`P3-LOW-01` `CLOSED`). `W6_C02`: `6.791s` vs `159.889s` (`23.55x`). `144`-run `12Q` W11 Rayon WFA: `9.337s`, `3861.6 MB` peak RSS. `canonical_tier13_short_dte.json` (`0AABD57C...`) untouched.

## Active Modules & Data
- `rust/rth_rust_core/`: PyO3 `0.24` `abi3-py311` (`memmap2`, `libm`, `serde_json`, `rayon`, `0` `rust-numpy`) CSR `mmap` v2 (`Arc<CsrChainInner>`) + `.ohlcv_mmap_cache` v1 + `BufferScalar` `memoryview` guard, BS/Greeks/PPF, US DST DTE, `{ohlcv_io,equities,calendar,volume_profile,features,selection,synthetic,gex,store,short_dte_config,short_dte_signals,short_dte_exec,short_dte_runner}.rs`.
- `rth_backtest/`: `_rust_bridge.py` (`Protocol`-typed, `RTH_DISABLE_RUST=1` toggle, `RustShortDteUniverse` & Rayon WFA bridge), `bar_store.py` (`.ohlcv_mmap_cache` v1 + Windows `rev_*` lock rotation), `schwab_sync.py` (`100 req/min`), `thetadata_client.py`, `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, causal YZ HV fast path, CSR `mmap` v2 + Windows `rev_*`), `{analytics,engine,validation,portfolio_combine,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py`.
- Root CLIs: `{download_schwab_5m,download_barchart_1m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte,combine_portfolio_sleeves}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Data (`data/ohlcv_{5m,1m}/`): SIP `SPY`/`QQQ`/`IWM`/`XLK`/`RSP_BC` `5m` (`63.2k`r, `814`s, `2023-10-02..2026-12-29`); `1m` (`315.8k`r); `$VIX` (`835`s/`831`s); chains (`SPY 117.2M`/`QQQ 117.4M`/`IWM 90.6M`r + `.chain_mmap_cache` v2); `$TICK_5m` (`186`s); `$VIX_BC_5m` (`770`s).

## Verification & WFA Status
- **Phase 3 `rth_rust_core` (Gate A/B/C `PASS`, `Mode B`):** `87142574...`/`8C6B0584...` (`FILES=45`, `RUST_FILES=21`), `cargo 70/70`, `ruff 0`, `basedpyright 0/0/0`, `pytest 218/218` (`61.53s`), `0` suppressions; `P3-HIGH-01`/`P3-LOW-01` `CLOSED`. `W6_C02`: `6.791s` vs `159.889s` (`23.55x`, `67`t `+$2,537.31` `PF 1.79` `eq=0.000e+00`). `2Q×3` spot: `3.232s` vs `104.247s` (`32.26x`, `0.000e+00`). `144`-run `12Q` W11 Rayon WFA (`workers=6`): `9.337s`, `3861.6 MB` peak RSS, exact `11F` `63`t `+$3,290.24` `PF 2.68` `DD 3.79%`, `10F` `57`t `+$3,797.43` `PF 3.36` `DD 3.78%`, static `W11_C02` `60`t `+$3,998.32` (`3.036s`).
- **Phase 2C `rth_rust_core` (Gate A/B/C `PASS`, `Mode B`):** `6615469B...`/`32C8F7E1...`, `cargo 52/52`, `pytest 212/212`, `16/16` `M12..M14`. Eq `256`s `warm` `6.91s` (`8.21x`); `W6_C02` `16.520s` (`9.96x`).
- **Phase 2B `rth_rust_core` (Gate A/B/C `PASS`, `Mode B`):** `552AB7BB...`/`92486864...`, `cargo 40/40`, `pytest 203/203`, `22/22` kills. `W6_C02`: `HIST` `14.233s` (`11.86x`); `SYNTH` `10.996s` (`7.94x`).
- **Phase 2A & P1 (`PASS`):** P2A `0A67098B...`/`29B2A37B...` (`cargo 21/21`, `pytest 194/194`); P1 `W6_C02` `93.40s` (`2.19x`).
- **Waves 8A–11 (`NOT PROMOTED`):** `W11` `2/4` (`9B90B4BE...`, `11F` `63`t `+$3,290.24` `PF 2.68` `DD 3.79%`); `W10` `1/4`; `W9` `0/4`; `W8B` `3/4`; `W8A` `3/4`.
- **Wave 6A Promoted (Sole Prod):** `W6_C02` (`canonical_tier13_short_dte.json`; `Q2..Q6`: `63`t `PF 2.40` `1-lot 2.14` `DD -1.75%` `+$3,269.86` `Sharpe 1.41`).
