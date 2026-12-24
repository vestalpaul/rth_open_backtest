# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (tracking `origin/main`; Wave 4 Gate C & `/learn` customization updates recorded)
- **Latest Milestone:** **Wave 4 Gate C COMPLETE (`NOT PROMOTED — 3/4 Gates`)** — Built `data/ohlcv_5m/RSP_5m.csv` (`32,093`r/`415`s, `2025-04-15..2026-12-09`, HF IEX `1m->5m` + 2 EW proxy days `2026-11-25/27`; `86.19%` `RSP>VWAP` overlap agreement), ran `12×6` disjoint WFA (`walk_forward_short_dte.py`) on real ThetaData `$VIX`, continuous `390d` `C00_uga_control` & consensus `C01_cap1_primary` replays, and wrote `outputs/wave4_wfa_validation_report.md`. Zero `.py`/`pyproject.toml` edits during Gate C.

## Active Modules & Data
- `rth_backtest/bar_store.py` (`RthBarStore`), `schwab_sync.py` (`OhlcvSync`, `100 req/min`), `thetadata_client.py` (`ThetaDataSession`/`ThetaTerminalClient`/`ThetaStreamClient`), `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, CSR `mmap` v2), `{analytics,engine,validation,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py` (3-Layer Engine, Tier 1–3, Wave 4, 34-col telemetry).
- Root CLIs: `{download_schwab_5m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Sidecars (`data/ohlcv_5m/`): `$VIX_5m.csv` (`436`s), `$TICK_5m.csv` (`183`s, `>=2026-04-01`), `RSP_5m.csv` (`415`s, `2025-04-15..2026-12-09`, 6 trailing dates absent).

## Verification & Wave 4 WFA Status
- **Wave 4 Gate A/B Stamps (Py 3.14.9, `.venv`):** `ruff` 0 err, `basedpyright` 0/0/0, 0 suppressions, `pytest` **108/108 PASS**, `GATE_A_HASH=E0AC6B40D21E4AD313B02C5F1F18A0CD6A4D0A5AF80214C5C28E64FD2ECE24BB` (`FILES=40`). Gate B **`PASS`** (0 CRIT/HIGH/Block-MED, 10/10 mutants killed).
- **Wave 4 Results (`outputs/wave4_wfa_validation_report.md`, `outputs/wave4_wfa_6q/`):**
  - `C00_uga_control` (390d, bug fixes vs W3C-1 `+$2,146.03`): `184`t `37.5%` `PF 0.97` `DD -11.78%` `-$407.61` (`1-lot +$299.37/PF 1.05`).
  - **5-Fold Anchored OOS (`Q2..Q6`, `306`d):** `106`t `41.5%` `PF 1.53` `DD -4.33%` `+$3,326.49` (`1-lot +$2,042.54/PF 1.63`, `Sharpe 0.96`). Consensus: `C01_cap1_primary` (3/5 folds; 390d `150`t `PF 1.30` `+$2,811.12`).
  - **4-Fold Rolling 2Q OOS (`Q3..Q6`, `242`d):** `79`t `45.6%` `PF 2.48` `DD -1.29%` `+$5,103.52` (`Sharpe 1.74`, 4/4 +Q).
  - **Verdict: `NOT PROMOTED (3/4)`** — G1/G2/G3 **PASS**, G4 **FAIL** (`Q2 -$1,777.03 < -$1,250`, `Sharpe 0.96 < 1.00`). `canonical_tier13_short_dte.json` NOT created.
