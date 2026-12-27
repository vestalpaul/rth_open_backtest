# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (tracking `origin/main`; Wave 6A promoted; Wave 6B & Wave 7A checkpointed)
- **Latest Milestone:** **Wave 7A Gate C COMPLETE — `1/4 PASS` (`NOT PROMOTED`, `W6_C02` Retained Solo)** (`GATE_A_HASH=7170CC133C36A8E5FFFB524003BB0588293E82AE50CE41F43CC9BD2AF49BE1A6 FILES=42`, `129/129 PASS`, `0` open findings). Report: `outputs/wave7a_bull_sleeve_validation_report.md`. `outputs/canonical_tier13_short_dte.json` (`W6_C02`) remains sole production sleeve; `canonical_bull_options_sleeve.json` & `canonical_two_sleeve_portfolio.json` NOT created.

## Active Modules & Data
- `rth_backtest/bar_store.py` (`RthBarStore`), `schwab_sync.py` (`OhlcvSync`, `100 req/min`), `thetadata_client.py` (`ThetaDataSession`/`ThetaTerminalClient`/`ThetaStreamClient`), `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, CSR `mmap` v2), `{analytics,engine,validation,portfolio_combine,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py` (3-Layer Engine, Tier 1–3, Wave 4–7A, `5_10_DTE`, Bull Put Credit Spreads, IV-adaptive router, 34-col telemetry).
- Root CLIs: `{download_schwab_5m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte,combine_portfolio_sleeves}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Sidecars & core 5m (`data/ohlcv_5m/`, synced through `2026-12-24` via Schwab): `$VIX_5m.csv` (`439`s), `$TICK_5m.csv` (`186`s, `2026-04-01..2026-12-24`), `RSP_5m.csv` (`427`s), `SPY_5m.csv` (`430`s), `QQQ_5m.csv` (`429`s).

## Verification & WFA Status
- **Wave 7A Gate A/B Stamp (Py 3.14.9, `.venv`):** `41` `.py` + `pyproject.toml`, `0` suppressions, `ruff` `0` err, `basedpyright` `0/0/0`, `pytest -v` **`129/129 PASS`**, `GATE_A_HASH=7170CC133C36A8E5FFFB524003BB0588293E82AE50CE41F43CC9BD2AF49BE1A6` (`FILES=42`); Mode A Gate B **`PASS`** (`0` open findings; `M1`–`M14` `21/21` sub-mutants killed).
- **Wave 7A Gate C Results (`outputs/wave7a_bull_sleeve_validation_report.md`, `0` short rows, `0` missing 1m warnings):**
  - **Anchored 5-Fold (`Q2..Q6`, `306d`):** `15`t `PF 1.19` `1-lot PF 1.19` `+$92.76` `DD 0.78%` `Sharpe 0.17` (`1/5` Qs `>= $0`; modal winner `W7_C00` `4/5`).
  - **Rolling 4-Fold (`Q3..Q6`, `242d`):** `12`t `PF 0.47` `-$229.30` `DD 0.86%` `Sharpe -0.82`.
  - **Consensus `390d` (`W7_C00`):** `21`t `33.3%` `PF 1.82` `+$498.73` `DD 0.78%` `Sharpe 0.67`.
  - **12×6 Matrix:** Only `W7_C00` (`+$498.73`) positive; all `3_5_DTE`/`5_10_DTE` debit, credit & hybrid variants negative (`-$250.36..-$1,086.09`).
  - **Combines:** `3A` Equal `$100k` (`306d`): `78`t `PF 2.19` `+$3,362.62` `DD 1.11%` `Sharpe 1.34` `corr +0.2413` `loss_coinc 2.29%`. `3B` Core-Sat `$75k` (`306d`): `+$3,316.24` `PF 2.28` `DD 1.32%` `Sharpe 1.38`. `3C` Consensus `$100k` (`390d`): `88`t `PF 2.18` `+$3,819.19` `DD 0.92%` `Sharpe 1.32` `corr +0.2015`.
  - **Gates:** `W7A-1` **FAIL**, `W7A-2` **FAIL**, `W7A-3` **PASS**, `W7A-4` **FAIL** (`1/4 PASS`).
- **Wave 6B Gate C (Prior — `NOT PROMOTED`, `1/4` gates):** Equities `165`d `PF 0.89` (`-$3,625.81`); `3A` `$70k` `PF 0.92` (`-$1,163.24`, `corr +0.0502`).
- **Wave 6A Promoted Sleeve (Unchanged — Sole Production Sleeve):** `W6_C02_w5_c09_rsp_breadth_control` in `outputs/canonical_tier13_short_dte.json` (`Anchored Q2..Q6`: `63`t `PF 2.40` `1-lot PF 2.14` `DD -1.75%` `+$3,269.86` `Sharpe 1.41`).
