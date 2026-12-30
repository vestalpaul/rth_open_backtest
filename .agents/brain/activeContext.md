# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (Wave 6A promoted; Waves 6B–8B committed; Wave 9 + `download_barchart_1m.py` + `RSP_5m` ready to commit)
- **Latest Milestone:** **Wave 9 (`$10k` `SPY+QQQ+IWM`, `12Q` `2024-01-02..2026-12-16`) — Gate A/B `PASS`, Gate C `0/4` (`NOT PROMOTED`, `0` open)** (`GATE_A_HASH=40FAC99C... FILES=43`, `pytest 161/161`, `0` suppressions, `ruff 0`, `basedpyright 0/0/0`). `canonical_tier13_short_dte.json` (`W6_C02`, `0AABD57C...`) untouched.

## Active Modules & Data
- `rth_backtest/`: `bar_store.py`, `schwab_sync.py` (`100 req/min`), `thetadata_client.py`, `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, CSR `mmap` v2), `{analytics,engine,validation,portfolio_combine,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py` (Waves 4–9, `--grid wave9`, `--quarters multiyear_12q`, `--primary-symbols`, causal 5m VPA, `STOP_RISK_PCT`, `5_10_DTE`, Credit Spreads, `DAILY_TREND_STOP`, 34-col telemetry).
- Root CLIs: `{download_schwab_5m,download_barchart_1m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte,combine_portfolio_sleeves}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Data (`data/ohlcv_{5m,1m}/`): SIP `SPY`/`QQQ`/`IWM` `1m` (`315.8k`r) & `5m` (`63.2k`r, `814`s, `2023-10-02..2026-12-29`); `$VIX` (`835`s/`831`s) & chains (`SPY 117.2M`/`QQQ 117.4M`/`IWM 90.6M`r + `.chain_mmap_cache` v2); `$TICK_5m` (`186`s), `RSP_5m` (`61,709`r, `812`s, `2023-10-02..2026-12-24`); `$VIX_BC_5m` (`770`s, default `--vix-symbol`), `$VIX_BC_1m` (`27`s), `$TICK_BC` (`500`s, `-10k`).

## Verification & WFA Status
- **Wave 9 (`0/4`, `NOT PROMOTED`):** Gate B `PASS` (`40FAC99C...`, `51/51` killed). `Anchored 11F` (`682d`): `134`t `+$1,061.92` `PF 1.17` `1-lot 1.37` `DD 12.96%` `Sharpe 0.3991` `6/11` Qs (`SPY +$3,181.51 PF 2.60`, `QQQ +$9.48 PF 1.01`, `IWM -$2,129.07 PF 0.09`). `Rolling 10F` (`619d`): `123`t `+$663.25` `PF 1.11`. `W9_C01` `12Q` (`743d`): `133`t `+$1,485.65` `PF 1.24`. Static `Q02..Q12`: `W9_C00 +$859.56 PF 1.12`, `W9_C01 +$1,568.62 PF 1.26`, `W9_C01_2SYM_REF` (`SPY+QQQ`) `100`t `+$3,783.37` `PF 1.88` `Sharpe 1.0236` `DD 8.41%` (`SPY +$3,828.99 PF 2.59`).
- **Barchart `W6_C02` A/B (`$50k`):** `$VIX_BC`+`RSP` (`70`t `+$3,261.06` `PF 2.21`) matched `$VIX`+`RSP` (`69`t `+$3,331.26` `PF 2.27`) on `69/69` common trades. `$TICK_BC` hurt CALLs; keep `RSP`.
- **Wave 8B (`3/4`, `NOT PROMOTED`):** `B63AFB86...` (`84/84` killed). `306d`: `56`t `PF 2.26` `+$2,233.97` `DD 6.01%` `Sharpe 1.4878` `4/5` Qs; `242d`: `52`t `PF 3.05` `+$2,962.00`.
- **Wave 8A (`3/4`, `NOT PROMOTED`):** `DA3E9D43...` (`35/35` killed). `306d`: `58`t `PF 2.26` `+$2,450.97` `DD 7.64%` `Sharpe 1.5736` `4/5` Qs; `242d`: `49`t `PF 3.10` `+$2,856.01`.
- **Engineering Hygiene (`PASS`, `LOW-1/2` `CLOSED`):** `EAD5624A...` (`FILES=42`, `141/141`).
- **Wave 7B (`1/4`, `NOT PROMOTED`):** `306d`: `24`t `PF 0.77` `-$263.93`; `3A` `PF 1.86` `+$3,005.93`.
- **Wave 7A (`1/4`, `NOT PROMOTED`):** `306d`: `15`t `PF 1.19` `+$92.76`; `3A` `PF 2.19` `+$3,362.62`.
- **Wave 6B (`1/4`, `NOT PROMOTED`):** Eq `165`d `PF 0.89` `-$3,625.81`; `3A` `PF 0.92` `-$1,163.24`.
- **Wave 6A Promoted (Sole Prod):** `W6_C02_w5_c09_rsp_breadth_control` (`outputs/canonical_tier13_short_dte.json`; `Q2..Q6`: `63`t `PF 2.40` `1-lot 2.14` `DD -1.75%` `+$3,269.86` `Sharpe 1.41`).
