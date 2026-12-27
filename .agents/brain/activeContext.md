# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (tracking `origin/main`; Wave 6A promoted; Wave 6B, 7A & 7B checkpointed)
- **Latest Milestone:** **Wave 7B Gate C COMPLETE — `1/4 PASS` (`NOT PROMOTED`, `W6_C02` retained solo)** (`GATE_A_HASH=5C049AD9E4128CFC8F021AC8CA171D0290D49E49815D9779F65B41D6218AD42B FILES=42`, Mode B Gate B `PASS`). Report: `outputs/wave7b_theta_swing_validation_report.md`. `outputs/canonical_tier13_short_dte.json` (`W6_C02`) untouched as sole production sleeve.

## Active Modules & Data
- `rth_backtest/bar_store.py` (`RthBarStore`), `schwab_sync.py` (`OhlcvSync`, `100 req/min`), `thetadata_client.py` (`ThetaDataSession`/`ThetaTerminalClient`/`ThetaStreamClient`), `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, CSR `mmap` v2), `{analytics,engine,validation,portfolio_combine,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py` (3-Layer Engine, Tier 1–3, Wave 4–7B, `5_10_DTE`, Bull Put Credit Spreads, `CREDIT_HIGH_IV_ONLY`, theta/swing exit decoupling, `DAILY_TREND_STOP`, 34-col telemetry).
- Root CLIs: `{download_schwab_5m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte,combine_portfolio_sleeves}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Sidecars & core 5m (`data/ohlcv_5m/`, synced through `2026-12-24` via Schwab): `$VIX_5m.csv` (`439`s), `$TICK_5m.csv` (`186`s, `2026-04-01..2026-12-24`), `RSP_5m.csv` (`427`s), `SPY_5m.csv` (`430`s), `QQQ_5m.csv` (`429`s).

## Verification & WFA Status
- **Wave 7B Gate A/B/C (`1/4 PASS`, `NOT PROMOTED`):** Mode B Gate B `PASS` (`0` prod edits since Mode A `B3F49964...`, `45/45` mutants killed, `139/139 PASS`, `ruff` `0`, `basedpyright` `0/0/0`). Anchored `306d`: `24`t `PF 0.77` `1-lot PF 0.87` `-$263.93` `DD 1.55%` `Sharpe -0.37` (`1/5` Qs `>= $0`, modal `W7B_C00` `4/5`, `0` shorts); Rolling `242d`: `11`t `PF 0.44` `-$307.66`; Consensus `390d` (`W7B_C00`): `21`t `PF 1.82` `+$498.73`; `12×6` matrix `6/12` positive (`W7B_C06`/`C07`/`C10` `4/6 Q>0`, `W7B_C09` `-$1,013.08`); `3A` `$100k` `PF 1.86` `+$3,005.93` `DD 1.53%` `Sharpe 1.18` `corr +0.2049` `loss_coinc 2.61%` (`W7B-3` `PASS`; `W7B-1,2,4` `FAIL`). `3B` `$75k`: `+$3,137.90` `Sharpe 1.30`; `3C` `390d`: `+$3,819.19` `DD 0.92%` `Sharpe 1.32`.
- **Wave 7A Gate A/B/C (Prior — `1/4 PASS`, `NOT PROMOTED`):** Anchored `306d`: `15`t `PF 1.19` `+$92.76` (`1/5` Qs `>= $0`); Consensus `390d` (`W7_C00`): `21`t `PF 1.82` `+$498.73`; `3A` `$100k` `PF 2.19` `+$3,362.62` `corr +0.2413` (`W7A-3` `PASS`; `W7A-1,2,4` `FAIL`).
- **Wave 6B Gate C (Prior — `NOT PROMOTED`, `1/4` gates):** Equities `165`d `PF 0.89` (`-$3,625.81`); `3A` `$70k` `PF 0.92` (`-$1,163.24`, `corr +0.0502`).
- **Wave 6A Promoted Sleeve (Unchanged — Sole Production Sleeve):** `W6_C02_w5_c09_rsp_breadth_control` in `outputs/canonical_tier13_short_dte.json` (`Anchored Q2..Q6`: `63`t `PF 2.40` `1-lot PF 2.14` `DD -1.75%` `+$3,269.86` `Sharpe 1.41`).
