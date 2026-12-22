# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main` (tracking `origin/main`)
- **Latest Milestone:** Wave 3 Stages 3.1–3.3 Blind OOT & 390d Benchmark **DONE** (0 `.py`/`pyproject.toml`/`data/*`/`config*_multiyear.json` edits; 0 retuning). Prior Wave 1/2/3.0 intact (`VXX_5m.csv`, `C_BLEND_50_50` repaired `$VIX_5m.csv`, `$VIX_VXX_VOL_5m.csv`, 390-sess CSR `mmap` v2).

## Active Modules & Data
- `rth_backtest/bar_store.py` (`RthBarStore`), `schwab_sync.py` (`OhlcvSync`, `100 req/min`), `options/{pricing,chain_store,execution}.py` (BS `252d`/`365d`, CSR `mmap` v2), `{analytics,engine,validation,visualize}.py`, `strategies/institutional_short_dte/` (3-Layer Engine, Tier 1–3, 34-col telemetry).
- Root CLIs (`download_schwab_5m`, `download_thetadata_chains`, `download_thetadata_ohlcv`, `backtest_rth_reversal`, `walk_forward_sweep`, `visualize_backtest`, `backtest_short_dte_options`).py + `tests/`.

## Verification & Wave 3 Results
- **Gate A Stamp (Py 3.14.9, `.venv`):** `ruff` 0 err, `basedpyright` 0/0/0, 0 suppressions (34 `.py`), `pytest` **93/93 PASS**; `GATE_A_HASH=3EF9569D25D9F03F49F097D834415CABB49E3DB6AC78426C958478DE5060392B` (`git diff --stat` empty for code/data/configs).
- **Gate B Stamp:** **`PASS`** (0 CRIT/HIGH/Block-MED, 3 LOW `LOW-W1-1..3` deferred; 8/8 mutations killed).
- **Prior 130d Ablation (`2026-06-15..12-16`, `$VIX`):** `config5_walls` `69`t `PF 1.64` `+$3,261.12`; `config6_tier1` `58`t `PF 2.07` `+$3,930.08`; `config7_tier12` `62`t `PF 1.78` `+$3,180.80`; `config8_tier123` (`10:20`) `59`t `PF 1.99` `+$3,298.80`; `config9_tier13` (`10:20`) `53`t `PF 3.40` `+$5,559.33`.
- **Wave 3 Blind OOT (`2025-06-02..2026-06-12`, 260d) & Full (`..2026-12-16`, 390d) — `outputs/wave3_multiyear_validation_report.md`:**
  - `W3A-1` (130d multiyear): `58`t, `50.0%` WR, `PF 2.92`, `DD -1.63%`, `+$6,108.94` (`1-lot +$3,224.09/PF 3.04`). `W3A-2` (130d pure-SIP `2026-06-01+`): `45`t, `53.3%` WR, `PF 2.31`, `+$3,409.63` (`41` shared, `17` only A-1, `4` only A-2).
  - `W3B-1` (260d OOT, `tier13`, `$VIX`): `125`t, `31.2%` WR, `PF 0.57`, `DD -9.28%`, `-$3,883.02` (`1-lot -$1,765.38/PF 0.61`; `debit_spread` `+$46.72/1-lot +$655.85/PF 1.44` vs `long_option` `-$3,929.74/PF 0.25`).
  - `W3B-1b` (250d IEX): `116`t `PF 0.53` `-$3,950.71`. `W3B-2` (`5m`): `129`t `PF 0.51` `-$4,819.60`. `W3B-3` (`tier1`): `159`t `PF 0.71` `-$3,195.81`. `W3B-4` (`walls`): `188`t `PF 0.50` `-$7,682.32`. `W3B-5` (`VXX VWAP`): `120`t `PF 0.47` `-$5,043.61`.
  - `W3C-1` (390d, `tier13`, `$VIX`): `180`t, `36.7%` WR, `PF 1.16`, `DD -9.28%`, `+$1,871.42` (`1-lot +$1,642.21/PF 1.27`; `debit_spread` `84`t `+$6,177.71/PF 2.21` vs `long_option` `96`t `-$4,306.29/PF 0.37`). `W3C-2` (`tier1`): `218`t `PF 1.14` `+$2,085.97`. `W3C-3` (`walls`): `261`t `PF 0.80` `-$3,955.89`. `W3C-4` (`VXX VWAP`): `175`t `PF 1.03` `+$317.22`.
  - **4-Gate Verdict: `NOT PROMOTED (0/4 PASS)`** — G1 `FAIL` (`0.57<1.60`, `1.16<1.75`), G2 `FAIL` (`-9.28%<-6.0%`), G3 `FAIL` (`SPY -$2,022.35/PF 0.59`, `QQQ -$1,860.67/PF 0.53`), G4 `FAIL` (`1/4` OOT qtrs positive: `Q3_OOT` only). Tearsheets + SQLite in `outputs/w3c_full_390d_tier13/`.
