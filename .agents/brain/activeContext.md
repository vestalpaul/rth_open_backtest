# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (tracking `origin/main`; Wave 6A promoted; Waves 6B–8B committed; Barchart `$TICK_BC` + default `$VIX_BC` & skill ready to commit)
- **Latest Milestone:** **Wave 8B (`$10,000` Post-PDT VPA Upgrade + `--grid wave8b`) — Gate A/B `PASS`, Gate C `3/4 PASS` (`NOT PROMOTED`, `0` open findings)** (`GATE_A_HASH=B63AFB8677DA0D6438761B3AC190C6C949EE5EE9F2B8AA365C34C49AE9DC5A3C FILES=42`, `pytest 155/155 PASS`, `0` suppressions, `ruff 0`, `basedpyright 0/0/0`). `outputs/canonical_tier13_short_dte.json` (`W6_C02`) untouched (`SHA256=0AABD57C...`) as sole production sleeve.

## Active Modules & Data
- `rth_backtest/bar_store.py` (`RthBarStore`), `schwab_sync.py` (`OhlcvSync`, `100 req/min`), `thetadata_client.py` (`ThetaDataSession`/`ThetaTerminalClient`/`ThetaStreamClient`), `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, CSR `mmap` v2), `{analytics,engine,validation,portfolio_combine,visualize}.py`, `strategies/institutional_short_dte/{config,regime,signals,profile_and_execution,runner,telemetry,walk_forward}.py` (3-Layer Engine, Tier 1–3, Wave 4–8B, causal 5m VPA + VPA climax/scratch exits, `STOP_RISK_PCT`, `--grid wave8a|wave8b`, `5_10_DTE`, Bull Put Credit Spreads, `DAILY_TREND_STOP`, 34-col telemetry).
- Root CLIs: `{download_schwab_5m,download_thetadata_chains,download_thetadata_ohlcv,thetadata_cli,backtest_rth_reversal,walk_forward_sweep,visualize_backtest,backtest_short_dte_options,walk_forward_short_dte,combine_portfolio_sleeves}.py` + `scripts/start_theta_terminal.ps1` + `tests/`.
- Sidecars & core 5m (`data/ohlcv_5m/`, synced through `2026-12-24` via Schwab): `$VIX_5m.csv` (`439`s), `$TICK_5m.csv` (`186`s, `2026-04-01..2026-12-24`), `RSP_5m.csv` (`427`s), `SPY_5m.csv` (`430`s), `QQQ_5m.csv` (`429`s). Barchart sidecars (`data/raw/barchart/`, skill `.agents/skills/barchart-data-ingestion/`): `$VIX_BC_5m.csv` (`770`s, `2023-12-21..2026-12-28`, default `--vix-symbol` in Short-DTE CLIs), `$VIX_BC_1m.csv` (`27`s), `$TICK_BC_1m.csv`/`$TICK_BC_5m.csv` (`500`s, `-10k`, in `SIGNED_INTERNAL_SYMBOLS`).

## Verification & WFA Status
- **Barchart `W6_C02` 5-Arm A/B (`2025-06-02..2026-12-16`, `$50k`):** `$VIX_BC`+`RSP` (`70`t `+$3,261.06` `PF 2.21`) matched `$VIX`+`RSP` (`69`t `+$3,331.26` `PF 2.27`) on `69/69` common trades (`100%` `Q4–Q6`, `+1` `SPY` PUT `2026-03-11` `-$70.20`). `$TICK_BC` hurt CALLs (`400`: `2C` `-$42.15`; `260`: `9C` `-$285.88`); keep `RSP`.
- **Wave 8B (`3/4`, `NOT PROMOTED`):** Gate B `PASS` (`B63AFB86...`, `FILES=42`, `84/84` killed). `306d`: `56`t `PF 2.26` `1-lot 2.33` `+$2,233.97` `DD 6.01%` `Sharpe 1.4878` `4/5` Qs; `242d`: `52`t `PF 3.05` `+$2,962.00` `DD 2.91%`; `W8B_C03`: `59`t `PF 2.31` `+$2,619.97` `DD 5.55%`. `W8B-4 FAIL` vs `W8B_C00`/`C01`.
- **Wave 8A (`3/4`, `NOT PROMOTED`):** Gate B `PASS` (`DA3E9D43...`, `148/148`, `35/35` killed). `306d`: `58`t `PF 2.26` `1-lot 2.44` `+$2,450.97` `DD 7.64%` `Sharpe 1.5736` `4/5` Qs; `242d`: `49`t `PF 3.10` `+$2,856.01` `DD 2.93%`; `W8A_C02`: `55`t `PF 2.43` `+$2,657.95` `DD 5.03%`. `W8A-4 FAIL` vs `W8A_C00`.
- **Engineering Hygiene (Prior — `PASS`, `LOW-1/2` `CLOSED`):** `GATE_A_HASH=EAD5624A...` (`FILES=42`, `141/141`).
- **Wave 7B (Prior — `1/4`, `NOT PROMOTED`):** `306d`: `24`t `PF 0.77` `-$263.93` (`1/5` Qs `>= $0`); `3A` `$100k` `PF 1.86` `+$3,005.93` `corr +0.2049`.
- **Wave 7A (Prior — `1/4`, `NOT PROMOTED`):** `306d`: `15`t `PF 1.19` `+$92.76` (`1/5` Qs `>= $0`); `3A` `$100k` `PF 2.19` `+$3,362.62`.
- **Wave 6B (Prior — `1/4`, `NOT PROMOTED`):** Eq `165`d `PF 0.89` (`-$3,625.81`); `3A` `$70k` `PF 0.92` (`-$1,163.24`).
- **Wave 6A Promoted (Sole Prod):** `W6_C02_w5_c09_rsp_breadth_control` (`outputs/canonical_tier13_short_dte.json`; `Q2..Q6`: `63`t `PF 2.40` `1-lot 2.14` `DD -1.75%` `+$3,269.86` `Sharpe 1.41`).
