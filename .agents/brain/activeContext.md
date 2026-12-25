# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (tracking `origin/main`; Wave 5 Gate A/B/C complete, awaiting user `git commit`/`push`)
- **Latest Milestone:** **Wave 5 Gate C COMPLETE (`NOT PROMOTED — 3/4 Gates`)** — Ran `12×6` disjoint WFA (`--grid wave5 --min-is-trades 15 --min-is-trades-per-quarter 6 --modified-sharpe`), exported modal consensus `W5_C10_c07_call_tick_fb` (`3/5` anchored folds), ran `390d` replay with SQLite telemetry, and wrote `outputs/wave5_wfa_validation_report.md`. Zero `.py`/`pyproject.toml`/`data/*` edits during Gate C.

## Active Modules & Data
- `rth_backtest/bar_store.py` (`RthBarStore`), `schwab_sync.py` (`OhlcvSync`, `100 req/min`), `thetadata_client.py` (`ThetaDataSession`/`ThetaTerminalClient`/`ThetaStreamClient`), `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, CSR `mmap` v2), `{analytics,engine,validation,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py` (3-Layer Engine, Tier 1–3, Wave 4–5, 34-col telemetry).
- Root CLIs: `{download_schwab_5m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Sidecars (`data/ohlcv_5m/`): `$VIX_5m.csv` (`436`s), `$TICK_5m.csv` (`183`s, `>=2026-04-01`), `RSP_5m.csv` (`415`s, `2025-04-15..2026-12-09`).

## Verification & Wave 5 WFA Status
- **Wave 5 Gate A/B Stamps (Py 3.14.9, `.venv`):** `ruff` 0 err, `basedpyright` 0/0/0, 0 suppressions, `pytest` **112/112 PASS**, `GATE_A_HASH=81C68DB2FA375BDAE585E516981AEE708CA725713A2F6A466F6630117C3A12C9` (`FILES=40`). Gate B (`Mode A` + `Mode B` `MED-1` closure) **`PASS`** (0 CRIT/HIGH/Block-MED, 2 LOW deferred: `LOW-1` WFA CSV schema, `LOW-2` greedy single-`long_leg_c`; **12/12** Wave 5 mutants killed).
- **Wave 5 Results (`outputs/wave5_wfa_validation_report.md`, `outputs/wave5_wfa_6q/`):**
  - **5-Fold Anchored OOS (`Q2..Q6`, `306d`):** `71`t `39.4%` `PF 1.52` `1-lot PF 1.67` `DD -3.48%` `+$2,080.49` (`1-lot +$1,626.28`, `Sharpe 0.86`, `SPY PF 1.64`, `QQQ PF 1.30`).
  - **4-Fold Rolling 2Q OOS (`Q3..Q6`, `242d`):** `49`t `44.9%` `PF 3.06` `1-lot PF 2.64` `DD -1.02%` `+$3,482.83` (`Sharpe 1.75`, `4/4` +Q).
  - **Consensus `390d` (`W5_C10_c07_call_tick_fb` vs. `W5_C00`):** `57`t `40.4%` `PF 2.23` `Sharpe 1.11` `Calmar 2.06` `DD -1.75%` `+$2,813.88` (vs. `W5_C00` `150`t `PF 1.30` `DD -8.03%` `+$2,811.12`).
  - **Verdict: `NOT PROMOTED (3/4)`** — W5-1/W5-2/W5-3 **PASS**, W5-4 **FAIL** (`Q2 -$1,518.94 < -$1,250`, `Sharpe 0.86 < 1.00`). `canonical_tier13_short_dte.json` NOT created.
