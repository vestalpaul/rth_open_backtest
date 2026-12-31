# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (Wave 6A promoted; Waves 6B–9 committed; Wave 10 Gate C complete, uncommitted pending review)
- **Latest Milestone:** **Wave 10 (`$10k` `SPY+QQQ` vs `SPY`-only `CALL_SETUP_A`, `12Q` `2024-01-02..2026-12-16`) — Gate A/B `PASS`, Gate C `1/4` (`NOT PROMOTED`, `2` non-blocking `LOW`)** (`GATE_A_HASH=E353BA61... FILES=43`, `pytest 166/166`, `0` suppressions, `ruff 0`, `basedpyright 0/0/0`). `canonical_tier13_short_dte.json` (`W6_C02`, `0AABD57C...`) untouched.

## Active Modules & Data
- `rth_backtest/`: `bar_store.py`, `schwab_sync.py` (`100 req/min`), `thetadata_client.py`, `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, streaming CSR `mmap` v2 + `clear_materialized_cache`), `{analytics,engine,validation,portfolio_combine,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py` (Waves 4–10, `--grid wave10`, `--quarters multiyear_12q`, `--workers`, paired `QQQ_5m` sidecar, causal 5m VPA, `STOP_RISK_PCT`, `5_10_DTE`, Credit Spreads, `DAILY_TREND_STOP`, 34-col telemetry).
- Root CLIs: `{download_schwab_5m,download_barchart_1m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte,combine_portfolio_sleeves}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Data (`data/ohlcv_{5m,1m}/`): SIP `SPY`/`QQQ`/`IWM` `1m` (`315.8k`r) & `5m` (`63.2k`r, `814`s, `2023-10-02..2026-12-29`); `$VIX` (`835`s/`831`s) & chains (`SPY 117.2M`/`QQQ 117.4M`/`IWM 90.6M`r + `.chain_mmap_cache` v2); `$TICK_5m` (`186`s), `RSP_5m` (`61,709`r, `812`s); `$VIX_BC_5m` (`770`s, default `--vix-symbol`), `$VIX_BC_1m` (`27`s), `$TICK_BC` (`500`s, `-10k`).

## Verification & WFA Status
- **Wave 10 (`1/4`, `NOT PROMOTED`):** Gate B `PASS` (`E353BA61...`, `34/34` killed; `W10-LOW-01/02` open). `Anchored 11F` (`682d`): `80`t `+$1,940.45` `PF 1.54` `1-lot 1.45` `DD 8.40%` `Sharpe 0.7786` `1-lot 0.6116` `8/11` Qs `>= $0` (`7/11 > $0`, `W10_C06` modal `6/11`; `SPY +$2,421.00 PF 1.93`, `QQQ -$480.55 PF 0.52`, `CALL 3t +$479.00`). `Rolling 10F` (`619d`): `86`t `+$2,258.33` `PF 1.58`. `Consensus W10_C06` `12Q` (`743d`): `65`t `+$2,122.78` `PF 1.81` `DD 7.19%`. Static `Q02..Q12`: `W10_C00` `100`t `+$3,783.37` `PF 1.88` `Sharpe 1.0236` `DD 8.41%` (exact `W9_C01_2SYM_REF` parity); `W10_C06` `64`t `+$2,133.92` `PF 1.82` `Sharpe 0.9355` `DD 8.27%`.
- **Wave 9 (`0/4`, `NOT PROMOTED`):** Gate B `PASS` (`40FAC99C...`, `51/51` killed). `Anchored 11F` (`682d`): `134`t `+$1,061.92` `PF 1.17` `DD 12.96%` `Sharpe 0.3991` (`IWM -$2,129.07 PF 0.09`). `W9_C01_2SYM_REF`: `+$3,783.37` `PF 1.88`.
- **Barchart `W6_C02` A/B (`$50k`):** `$VIX_BC`+`RSP` (`70`t `+$3,261.06` `PF 2.21`) matched `$VIX`+`RSP` (`69`t `+$3,331.26` `PF 2.27`).
- **Wave 8B (`3/4`, `NOT PROMOTED`):** `B63AFB86...` (`84/84` killed). `306d`: `56`t `PF 2.26` `+$2,233.97` `DD 6.01%` `Sharpe 1.4878`.
- **Wave 8A (`3/4`, `NOT PROMOTED`):** `DA3E9D43...` (`35/35` killed). `306d`: `58`t `PF 2.26` `+$2,450.97` `DD 7.64%` `Sharpe 1.5736`.
- **Engineering Hygiene (`PASS`):** `EAD5624A...` (`FILES=42`, `141/141`).
- **Wave 7B (`1/4`, `NOT PROMOTED`):** `306d`: `24`t `PF 0.77` `-$263.93`; `3A` `PF 1.86` `+$3,005.93`.
- **Wave 7A (`1/4`, `NOT PROMOTED`):** `306d`: `15`t `PF 1.19` `+$92.76`; `3A` `PF 2.19` `+$3,362.62`.
- **Wave 6B (`1/4`, `NOT PROMOTED`):** Eq `165`d `PF 0.89` `-$3,625.81`; `3A` `PF 0.92` `-$1,163.24`.
- **Wave 6A Promoted (Sole Prod):** `W6_C02` (`outputs/canonical_tier13_short_dte.json`; `Q2..Q6`: `63`t `PF 2.40` `1-lot 2.14` `DD -1.75%` `+$3,269.86` `Sharpe 1.41`).