# RTH Open Reversal Backtest (`rth-open-backtest`)

A zero-lookahead 5-minute US Equities Regular Trading Hours (09:30–16:00 ET) Open Reversal backtesting, walk-forward validation, and reporting suite powered by Charles Schwab market data.

## Project Structure

```text
rth_open_backtest/
├── download_schwab_5m.py     # Charles Schwab 5-minute RTH OHLCV downloader (rate-limited, incremental merge)
├── backtest_rth_reversal.py  # Zero-lookahead signal engine, intrabar execution simulator, and portfolio constraints
├── walk_forward_sweep.py     # 48-combo sensitivity sweep, 1x/2x/3x friction stress test, and disjoint WFA
├── visualize_backtest.py     # High-DPI static PNG tearsheet and interactive Plotly HTML report generator
├── tickers.txt               # Default 250-symbol liquid US equities universe
├── tests/
│   └── test_backtest.py      # Unit & integration tests (zero-lookahead, execution, WFA, downloader, visuals)
├── .env.example              # Template for Schwab API credentials
└── pyproject.toml            # Dependencies, Ruff, basedpyright, and pytest configuration
```

## Prerequisites & Setup

- **Python 3.11+**
- A **Charles Schwab Developer** app (App Key, App Secret, and Callback URL) for downloading historical 5-minute candles.

### 1. Create and activate a virtual environment

**PowerShell (Windows):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure Schwab credentials

Copy `.env.example` to `.env` and fill in your Schwab developer credentials:

```env
SCHWAB_API_KEY=your_app_key_here
SCHWAB_APP_SECRET=your_app_secret_here
SCHWAB_CALLBACK_URL=https://127.0.0.1:8182/callback
```

> **Note on Schwab OAuth:** The first time you run `download_schwab_5m.py` without an existing `schwab_token.json`, `schwab-py` launches a browser OAuth flow on your callback URL. Completing OAuth rotates the refresh token for that App Key, which will require re-authenticating any other app sharing the same App Key. If you already have a valid token file, pass `--token-path <path>` to reuse it.

---

## Quickstart

### Step 1 — Download 5-minute RTH OHLCV data

Start with a few tickers as a quick smoke test:

```powershell
python download_schwab_5m.py --tickers NVDA AAPL TSLA
```

Or download the full 250-symbol universe from `tickers.txt` (takes ~25 minutes under the 100 req/min rate limit with 30-day chunks over 270 calendar days):

```powershell
python download_schwab_5m.py
```

Cleaned RTH-only (`09:30–15:55 ET`) CSV files are saved to `./data/ohlcv_5m/<SYMBOL>_5m.csv` with uniform UTC timestamps (`+00:00`). Re-running is **incremental by default**:
- Already up-to-date tickers (covering through the latest closed RTH session) are skipped with **0 API calls**.
- Existing tickers with newer sessions available only fetch the missing tail since their last saved bar and merge it into the existing CSV.
- Pass `--skip-existing` to skip any symbol that already has a valid CSV (useful for resuming an interrupted run), `--backfill` to also fetch older history up to `--lookback-days` without redownloading existing bars, or `--no-merge` to force a full fresh redownload.

### Step 2 — Run the backtest & walk-forward analysis

- **Baseline portfolio backtest only:**
  ```powershell
  python backtest_rth_reversal.py
  ```

- **Full validation pipeline** (exports baseline results, 48-combo sensitivity grid, 1x/2x/3x friction stress test, and disjoint walk-forward out-of-sample results):
  ```powershell
  python walk_forward_sweep.py
  ```

### Step 3 — Generate visual tearsheets

```powershell
python visualize_backtest.py
```

Open `./outputs/backtest_report.html` in a browser for the interactive Plotly dashboard, or view `./outputs/backtest_tearsheet.png` for the 4-row high-DPI static summary.

---

## Strategy & Execution Model

### Zero-Lookahead Features (`prepare_features`)
- **Prior-day Daily ATR(14):** Wilder RMA True Range computed on daily RTH bars and shifted forward by 1 session (`shift(1)`).
- **RTH Open:** Session `09:30 ET` bar open.
- **Intraday VWAP:** Cumulative typical-price volume weighted average reset daily at `09:30 ET`.
- **Time-of-Day RVOL:** Both `session_rvol` (cumulative volume) and `bar_rvol` (single 5-minute bar volume) compare strictly against the same `HH:MM` bar time over the prior 20 sessions (`shift(1)`, min 5 sessions).
- **Runner EMA:** Causal 5-minute 9-EMA on RTH closes.

### Trade Management Defaults (`StrategyConfig`)
| Parameter | Default | Description |
| --- | --- | --- |
| Trigger window | `09:35` – `10:55 ET` | Signal evaluation window; entry fills on next bar open |
| Displacement filter | `0.25` – `0.80` ATR | Initial move away from `09:30` RTH open before reclaim |
| RVOL filters | `session_rvol >= 1.50`, `bar_rvol >= 1.25` | Time-of-day normalized volume confirmation |
| VWAP mode | `strict_confluence` | Options: `off`, `avoid_opposing` (`min_vwap_clearance_atr=0.15`), `strict_confluence` |
| Initial stop | Excursion + `0.05` ATR buffer | Capped at `max_stop_atr = 0.50` |
| Scale 1 / Scale 2 | `50%` at `1.5R` / `25%` at `2.5R` | Requires `limit_trade_through = $0.01`; stop moves to breakeven after Scale 1 |
| Time stop | `6` bars (30 min) | Exits at close if Scale 1 not hit and MFE `< 0.50R` |
| Runner & EOD flatten | 9-EMA close trail / `15:50 ET` | Final 25% trails 9-EMA after Scale 2; all open shares flatten at EOD |
| Position sizing | `$100` dollar risk | Capped by `1%` (`max_bar_vol_pct=0.01`) of causal pre-entry bar volume |
| Execution friction | `max(3 bps, 0.005 * ATR14)` + `$0.005/sh` | Stop fills apply `1.5x` slippage; conservative same-bar breakeven stop check enabled |

### Portfolio Constraints (`PortfolioConfig`)
- **Initial capital:** `$20,000`
- **Max concurrent positions:** `5` (same-timestamp ties ranked by descending `session_rvol`; opposing/duplicate positions on the same symbol are blocked)
- **Max daily trades:** `10`
- **Max daily loss:** `3.0R` (tracked conservatively on planned risk)
- **Max gross leverage:** `2.0x`

### Sensitivity Sweep, Stress Test & Walk-Forward (`walk_forward_sweep.py`)
- **Sensitivity Grid (48 combinations):**
  - `vwap_mode`: `off`, `avoid_opposing`, `strict_confluence`
  - `min_disp_atr`: `0.20`, `0.25`, `0.30`, `0.35`
  - `min_session_rvol`: `1.25`, `1.50`, `1.75`, `2.00`
- **Friction Stress Test:** Evaluates baseline strategy at `1x`, `2x`, and `3x` slippage multipliers.
- **Walk-Forward Analysis (WFA):** Strictly chronological, disjoint out-of-sample folds (`step_days >= test_days`, default 60-day train / 20-day test / 20-day step; supports `--anchored`).

---

## CLI Reference

### `download_schwab_5m.py`
| Flag | Default | Description |
| --- | --- | --- |
| `--tickers` | *(none)* | Space-separated symbols to download (overrides `--tickers-file`) |
| `--tickers-file` | `tickers.txt` | Newline-delimited ticker file |
| `--out-dir` | `./data/ohlcv_5m` | Output directory for `<SYMBOL>_5m.csv` |
| `--token-path` | `./schwab_token.json` | Schwab OAuth token JSON path |
| `--lookback-days` | `270` | Calendar days to walk backwards in 30-day chunks |
| `--skip-existing` | `False` | Skip any ticker with an existing valid non-empty CSV (0 API calls) |
| `--backfill` | `False` | Also fetch older missing history earlier than the existing CSV up to `--lookback-days` |
| `--no-merge` | `False` | Force full redownload over `--lookback-days` and overwrite existing CSVs |

### `backtest_rth_reversal.py`
| Flag | Default | Description |
| --- | --- | --- |
| `--data-dir` | `./data/ohlcv_5m` | Directory containing `<SYMBOL>_5m.csv` files |
| `--out-dir` | `./outputs` | Output directory for CSV artifacts |
| `--vwap-mode` | `strict_confluence` | `off`, `avoid_opposing`, or `strict_confluence` |
| `--initial-capital` | `20000.0` | Starting portfolio equity ($) |
| `--dollar-risk` | `100.0` | Target dollar risk per trade ($) |
| `--slippage-bps` | `3.0` | Basis-point slippage floor |
| `--slippage-atr-mult` | `0.005` | ATR(14)-scaled slippage floor multiplier |

### `walk_forward_sweep.py`
| Flag | Default | Description |
| --- | --- | --- |
| `--data-dir` | `./data/ohlcv_5m` | Directory containing `<SYMBOL>_5m.csv` files |
| `--out-dir` | `./outputs` | Output directory for sweep, stress, and WFA CSVs |
| `--initial-capital` | `20000.0` | Starting portfolio equity ($) |
| `--dollar-risk` | `100.0` | Target dollar risk per trade ($) |
| `--train-days` | `60` | In-sample training sessions per fold |
| `--test-days` | `20` | Out-of-sample test sessions per fold |
| `--step-days` | `20` | Fold advance in sessions (must be `>= --test-days`) |
| `--anchored` | `False` | Use anchored expanding training windows instead of rolling |
| `--min-is-trades` | `10` | Minimum in-sample trades required to qualify a combo in WFA |

### `visualize_backtest.py`
| Flag | Default | Description |
| --- | --- | --- |
| `--out-dir` | `./outputs` | Directory containing backtest CSVs and where tearsheets are written |

---

## Generated Outputs (`./outputs/`)

| File | Produced By | Description |
| --- | --- | --- |
| `portfolio_trade_log.csv` | `backtest_rth_reversal.py` / `walk_forward_sweep.py` | Executed baseline trade log with R-multiples, MFE/MAE, and exit reasons |
| `portfolio_equity_curve.csv` | `backtest_rth_reversal.py` / `walk_forward_sweep.py` | Daily equity, daily return, peak equity, and drawdown series |
| `sensitivity_grid.csv` | `walk_forward_sweep.py` | Ranked 48-combo parameter sensitivity metrics |
| `friction_stress_test.csv` | `walk_forward_sweep.py` | `1x`, `2x`, and `3x` slippage stress test summary |
| `walk_forward_folds.csv` | `walk_forward_sweep.py` | Per-fold IS/OOS metrics, selected parameters, and WFE |
| `oos_equity_curve.csv` | `walk_forward_sweep.py` | Stitched out-of-sample daily equity curve |
| `oos_trade_log.csv` | `walk_forward_sweep.py` | Stitched out-of-sample executed trade log |
| `backtest_tearsheet.png` | `visualize_backtest.py` | 4-row high-DPI static tearsheet (equity, heatmaps, per-ticker & exit breakdowns) |
| `backtest_report.html` | `visualize_backtest.py` | Self-contained interactive Plotly HTML report |

---

## Development & Verification

Run the test suite, linter, and type checker from the project root:

```powershell
pytest
ruff check .
basedpyright
```
