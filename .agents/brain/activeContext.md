# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (tracking `origin/main`; Wave 6A promoted; Wave 6B infrastructure + two-sleeve combiner checkpointed)
- **Latest Milestone:** **Wave 6B Gate C COMPLETE — `NOT PROMOTED — Short-DTE Retained Solo` (`1/4` gates)** — Executed 248-stock 5m equities WFA (Rolling & Anchored, `2026-04-06..2026-11-27`) and 3 double-OOS 2-sleeve combines (`Short-DTE + Equities`). Cross-sleeve orthogonality passed (`corr=+0.0502`), but equities sleeve lost OOS across both WFA modes; `outputs/canonical_tier13_short_dte.json` remains sole promoted sleeve.

## Active Modules & Data
- `rth_backtest/bar_store.py` (`RthBarStore`), `schwab_sync.py` (`OhlcvSync`, `100 req/min`), `thetadata_client.py` (`ThetaDataSession`/`ThetaTerminalClient`/`ThetaStreamClient`), `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, CSR `mmap` v2), `{analytics,engine,validation,portfolio_combine,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py` (3-Layer Engine, Tier 1–3, Wave 4–6A, 34-col telemetry).
- Root CLIs: `{download_schwab_5m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte,combine_portfolio_sleeves}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Sidecars & core 5m (`data/ohlcv_5m/`, synced through `2026-12-24` via Schwab): `$VIX_5m.csv` (`439`s), `$TICK_5m.csv` (`186`s, `2026-04-01..2026-12-24`), `RSP_5m.csv` (`427`s), `SPY_5m.csv` (`430`s), `QQQ_5m.csv` (`429`s).

## Verification & WFA Status
- **Wave 6B Gate A/B Stamps (Py 3.14.9, `.venv`):** `41` `.py` + `pyproject.toml`, `0` suppressions, `ruff` `0` err, `basedpyright` `0/0/0`, `pytest -v` **`120/120 PASS`**, `GATE_A_HASH=51FC3F66784E2A5B13B55F9AAE33E17FA83BAC5F8FD6E61C4F0A5CBAF85ED16E` (`FILES=42`); Gate B `PASS` (`0` CRIT/HIGH/Block-MED, `2` new LOW deferred: `W6B-LOW-1`, `W6B-LOW-2` + `W6A-LOW-1`, `W5-LOW-2`; **14/14** `M1..M8` killed).
- **Wave 6B Gate C Results (`outputs/wave6b_two_sleeve_validation_report.md`):**
  - **Equities Baseline (`165`d, `1x/2x/3x`):** `827`t `40.75%` `PF 0.89` `-$3,625.81` (`Sharpe -1.43`, `DD 31.17%`); `2x PF 0.80`; `3x PF 0.68`. Top-1/48 Sharpe `-0.36` (`0/48` profitable).
  - **Equities Rolling OOS (`105`d, 6 folds):** `313`t `42.49%` `PF 0.84` `-$2,186.45` (`Sharpe -1.54`, `DD 16.09%`).
  - **Equities Anchored OOS (`105`d, 6 folds):** `347`t `40.06%` `PF 0.78` `-$3,389.24` (`Sharpe -2.23`, `DD 18.63%`).
  - **Double-OOS `3A` Native `$70k` (`105`d):** `338`t `PF 0.92` `-$1,163.24` (`Sharpe -0.78`, `DD 3.58%`, `corr +0.0502`, `loss_coinc 5.71%`).
  - **Double-OOS `3B` Equal `$100k` (`105`d):** `338`t `PF 0.87` `-$4,442.92` (`Sharpe -1.29`, `DD 7.21%`).
  - **Union `3C` Native `$70k` (`306`d):** `376`t `PF 1.07` `+$1,083.41` (`Sharpe 0.36`, `DD 3.59%`, `corr +0.0212`).
- **Wave 6A Promoted Sleeve (Unchanged — Sole Production Sleeve):** `W6_C02_w5_c09_rsp_breadth_control` in `outputs/canonical_tier13_short_dte.json` (`Anchored Q2..Q6`: `63`t `PF 2.40` `1-lot PF 2.14` `DD -1.75%` `+$3,269.86` `Sharpe 1.41`).
