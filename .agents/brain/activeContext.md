# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (tracking `origin/main`)
- **Latest Milestone:** Wave 1 Multi-Year Validation Infra (`download_thetadata_ohlcv.py` Schwab-priority merge / `<=28d` chunking / `--probe-tick` / dual-secret redaction; `chain_store.py` low-RAM Parquet CSR cold-build + streamed `option_symbol` scan + `np.memmap` rebind; `backtest_short_dte_options.py` `splice_tick_bars()` + `1m` coverage warning; `runner.py` same-session `$TICK` staleness guard). Prior shared-session fix, `M-1..L-7`, CSR `mmap` v2, `365d` BS, Tier 1–3 & OI/GEX walls intact.

## Active Modules & Data
- `rth_backtest/bar_store.py` — `RthBarStore` (`1m`–`1d`), `SIGNED_INTERNAL_SYMBOLS`, causal resampling.
- `rth_backtest/schwab_sync.py` — `OhlcvSync` + `PriceHistoryPort`, `100 req/min` throttle.
- `rth_backtest/options/` (`pricing`, `chain_store`, `execution`) — BS (`252d`/`365d`), `trading_session_dte()`, CSR `mmap` v2.
- `rth_backtest/{analytics,engine,validation,visualize}.py` — KPIs, disjoint WFA, tearsheets.
- `rth_backtest/strategies/institutional_short_dte/` — 3-Layer Engine, Tier 1–3, 34-col telemetry.
- Root CLIs (`download_schwab_5m`, `download_thetadata_chains`, `download_thetadata_ohlcv`, `backtest_rth_reversal`, `walk_forward_sweep`, `visualize_backtest`, `backtest_short_dte_options`).py + `.env.example` + `tests/`.

## Verification & Open Backlog
- **Gate A Stamp (Python 3.14.9, `.venv`):** `ruff check --no-cache .` **0 errors**, `basedpyright` **0/0/0**, `0` suppressions across `34` `.py` files, `pytest -v` **93/93 PASS** (3 upstream deprecation warnings); `GATE_A_HASH=3EF9569D25D9F03F49F097D834415CABB49E3DB6AC78426C958478DE5060392B`.
- **Gate B Stamp (`Mode A: Full Quant & Mutation Audit`):** **`PASS`** (`0 CRITICAL`, `0 HIGH`, `0 Blocking MEDIUM`, `3 LOW` non-blocking `LOW-W1-1..3`; **8/8** surgical in-memory mutations killed).
- **Disjoint IS (75d: `2026-06-15..09-30`) / OOS (55d: `2026-10-01..12-16`) / Full (130d) ThetaData Ablation (`$VIX`, untracked `outputs/config6..8*.json`):**
  - Cutoff locked strictly on IS Sortino/PF: **`config8b` (`10:20:00`)** (`Sortino 6.14`, `PF 2.27`) > `config8a` (`10:15:00`) (`Sortino 5.67`, `PF 2.17`).
  - `config5_walls` (Full 130d): `69` trades (`519` rej), `39.1%` WR, `PF 1.64`, `Sharpe 1.44`, `Sortino 4.28`, `DD -4.89%`, `Net +$3,261.12` (QQQ `-$457.81` / `PF 0.82`; 1-lot BE `10 / -$777.50`).
  - `config6_tier1` (Full 130d): `58` trades (`567` rej), `48.3%` WR, `PF 2.07`, `Sharpe 1.80`, `Sortino 6.14`, `DD -2.67%`, `Net +$3,930.08` (IS `+$2,084.55 / PF 2.01 / Sortino 5.18`, OOS `+$1,738.05 / PF 2.05 / Sortino 6.84`, QQQ `+$769.06 / PF 1.50`, 1-lot BE `4 / -$113.47`, Ratchet `2 / +$126.31`, 1-lot EOD_UNL `2 / +$272.40`).
  - `config7_tier12` (Full 130d): `62` trades (`560` rej), `51.6%` WR, `PF 1.78`, `Sharpe 1.47`, `Sortino 4.09`, `DD -3.38%`, `Net +$3,180.80` (QQQ `+$269.45 / PF 1.15`, `21` spreads — Tier 2 IV threshold `0.24` dragged IS QQQ).
  - `config8_tier123` (Full 130d, `8b 10:20`): `59` trades (`658` rej), `54.2%` WR, `PF 1.99`, `Sharpe 1.60`, `Sortino 4.87`, `DD -2.32%`, `Net +$3,298.80` (SPY `PF 2.98`, QQQ `+$298.69 / PF 1.16`, `24` spreads; all EOD_UNL `4 / +$570.20`).
  - **`config9_tier13` (Full 130d — NEW WINNER, `10:20`, no Tier 2 IV `0.24`):** `53` trades (`664` rej), `56.6%` WR, `PF 3.40`, `Sharpe 2.62`, `Sortino 13.37`, `DD -1.23%`, `Net +$5,559.33` (`+$1,629.25` vs `config6_tier1`; IS `+$3,550.74 / PF 4.25 / Sortino 16.34`, OOS `+$1,981.82 / PF 3.05 / Sortino 11.03`, SPY `+$3,496.65 / PF 3.63`, QQQ `+$2,062.68 / PF 3.09 / 13 spreads`, 1-lot BE `4 / -$113.47`, Ratchet `2 / +$126.31`, EOD_UNL `4 / +$570.20`).
- **Open Backlog:** Awaiting explicit `"yes"` commit for Wave 1; then Wave 2 `2025-04-15..2026-12-17` OHLCV backfill & `--strike-range 60` chains + cold CSR cache; verify `config9_tier13` (`LOW-W1-1..3` deferred).
