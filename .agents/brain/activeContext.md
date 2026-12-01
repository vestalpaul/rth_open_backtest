# Active Context — rth_open_backtest

## Repo & Git State
- **Branch:** `main`
- **Recent Commits:**
  - `dd47464` Update backtest and README
  - `a49f996` Initial commit: RTH open reversal backtest
- **Working Tree:** Clean prior to `.agents/` scaffold.

## Active Modules & Data
- `download_schwab_5m.py` — Charles Schwab 5m RTH (`09:30–15:55 ET`) OHLCV downloader (`100 req/min`, incremental merge, 30-day chunks over 270 calendar days).
- `backtest_rth_reversal.py` — Zero-lookahead `prepare_features`, intrabar simulator, `StrategyConfig`, and `PortfolioConfig`.
- `walk_forward_sweep.py` — 48-combo sensitivity sweep, `1x`/`2x`/`3x` friction stress test, and disjoint WFA.
- `visualize_backtest.py` — High-DPI PNG tearsheet and interactive Plotly HTML report.
- `tests/test_backtest.py` — Unit & integration tests (zero-lookahead, execution, WFA, downloader, visuals).
- `tickers.txt` (250-symbol liquid US equities universe), `data/ohlcv_5m/`, `outputs/` (`portfolio_trade_log.csv`, `portfolio_equity_curve.csv`, `backtest_tearsheet.png`, `backtest_report.html`).

## Open Items
- `.venv` bootstrapped on Python `3.14.9` (direct `pip install` of `pyproject.toml` runtime + dev deps); `pytest` (17/17 PASS), `ruff check .` (0 errors), and `basedpyright` (0 errors/warnings/notes) all verified passing.
- Optional packaging cleanup: `pip install -e ".[dev]"` fails under `setuptools` flat-layout discovery (`['data', 'outputs']`) unless `[tool.setuptools]` `py-modules` is added to `pyproject.toml`.
