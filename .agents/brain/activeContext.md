# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (tracking `origin/main`; Wave 6A Gate A/B/C complete, awaiting user `git commit`/`push`)
- **Latest Milestone:** **Wave 6A Gate C COMPLETE (`PROMOTED — 4/4 Gates`)** — Ran `12×6` disjoint WFA (`--grid wave6a --min-is-trades 15 --min-is-trades-per-quarter 6 --modified-sharpe --defensive-is-fallback`), promoted modal consensus `W6_C02_w5_c09_rsp_breadth_control` (`3/5` anchored folds) to `outputs/canonical_tier13_short_dte.json`, ran `390d` replay with SQLite telemetry, and wrote `outputs/wave6a_wfa_validation_report.md`. Zero `.py`/`pyproject.toml`/`data/*` edits during Gate C.

## Active Modules & Data
- `rth_backtest/bar_store.py` (`RthBarStore`), `schwab_sync.py` (`OhlcvSync`, `100 req/min`), `thetadata_client.py` (`ThetaDataSession`/`ThetaTerminalClient`/`ThetaStreamClient`), `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, CSR `mmap` v2), `{analytics,engine,validation,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py` (3-Layer Engine, Tier 1–3, Wave 4–6A, 34-col telemetry).
- Root CLIs: `{download_schwab_5m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Sidecars & core 5m (`data/ohlcv_5m/`, synced through `2026-12-24` via Schwab): `$VIX_5m.csv` (`439`s), `$TICK_5m.csv` (`186`s, `2026-04-01..2026-12-24`; ThetaData verified no `TICK`/`TICKQ`), `RSP_5m.csv` (`427`s), `SPY_5m.csv` (`430`s), `QQQ_5m.csv` (`429`s).

## Verification & Wave 6A WFA Status
- **Wave 6A Gate A/B Stamps (Py 3.14.9, `.venv`):** `ruff` 0 err, `basedpyright` 0/0/0, 0 suppressions, `pytest` **116/116 PASS**, `GATE_A_HASH=CB90697C3A405CCDFDD08ED09C0692F238732F2B761C17FAA505C6003871A8F1` (`FILES=40`). Gate B (`Mode A`) **`PASS`** (0 CRIT/HIGH/Block-MED, 2 LOW deferred: `W6A-LOW-1` `paired_session_open` `is_rth` parity, `W5-LOW-2` greedy single-`long_leg_c`; Wave 5 `LOW-1` closed; **3/3** dynamic probes PASS; **17/17** `M1`–`M9` mutants killed).
- **Wave 6A Results (`outputs/wave6a_wfa_validation_report.md`, `outputs/wave6a_wfa_6q/`):**
  - **5-Fold Anchored OOS (`Q2..Q6`, `306d`, Fallback ON):** `63`t `38.1%` `PF 2.40` `1-lot PF 2.14` `DD -1.75%` `+$3,269.86` (`1-lot +$2,252.42`, `Sharpe 1.41`, `SPY PF 2.53`, `QQQ PF 2.09`, worst Q2 `-$512.03`).
  - **Fallback OFF Diagnostic (`Q2..Q6`):** `62`t `40.3%` `PF 2.34` `1-lot PF 2.15` `+$3,262.15` (`1-lot +$2,275.91`, worst Q2 `-$519.74` via `W6_C05`). Improvement is overwhelmingly organic.
  - **4-Fold Rolling 2Q OOS (`Q3..Q6`, `242d`):** `46`t `43.5%` `PF 3.30` `1-lot PF 2.92` `DD -0.72%` `+$3,533.40` (`Sharpe 1.78`, `3/4` +Q, Q6 `-$140.96`).
  - **Consensus `390d` (`W6_C02_w5_c09_rsp_breadth_control`):** `67`t `40.3%` `PF 2.27` `Sharpe 1.26` `Calmar 2.42` `DD -1.75%` `+$3,320.46`.
  - **Verdict: `PROMOTED (4/4)`** — `W6A-1..W6A-4` all **PASS**; promoted to `outputs/canonical_tier13_short_dte.json`.
