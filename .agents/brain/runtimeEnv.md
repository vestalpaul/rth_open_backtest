# Runtime Environment — rth_open_backtest

## Python & Virtual Environment (Windows PowerShell)
- **Requirement:** Python `>= 3.11` (`pyproject.toml`); `.venv` bootstrapped on Python `3.14.9` (`uv` available at `C:\Users\vesta\.local\bin\uv.exe`).
- **Activate / Install:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  # Note: pip install -e ".[dev]" fails under setuptools flat-layout discovery (['data', 'outputs']) while data/ & outputs/ exist; install runtime + dev deps directly:
  .\.venv\Scripts\python.exe -m pip install schwab-py httpx pandas numpy python-dotenv tzdata matplotlib plotly pytest ruff basedpyright
  ```

## Environment Variables (Names Only — `.env.example` / `.env`)
- `SCHWAB_API_KEY`
- `SCHWAB_APP_SECRET`
- `SCHWAB_CALLBACK_URL` (default `https://127.0.0.1:8182/callback`)
- **Canonical Token File:** `./schwab_token.json` (pass `--token-path <path>` to reuse an existing token file).

## CLI Entry Points
- **Download 5m RTH data:** `.\.venv\Scripts\python.exe download_schwab_5m.py [--tickers NVDA AAPL TSLA] [--skip-existing] [--backfill] [--no-merge] [--token-path ./schwab_token.json]`
- **Baseline backtest:** `.\.venv\Scripts\python.exe backtest_rth_reversal.py [--vwap-mode strict_confluence] [--initial-capital 20000.0] [--dollar-risk 100.0]`
- **Sensitivity, stress & WFA:** `.\.venv\Scripts\python.exe walk_forward_sweep.py [--train-days 60] [--test-days 20] [--step-days 20] [--anchored]`
- **Visualizations:** `.\.venv\Scripts\python.exe visualize_backtest.py --out-dir ./outputs`
- **Download ThetaData OHLCV / `$TICK`:** `.\.venv\Scripts\python.exe download_thetadata_ohlcv.py [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--probe-tick]`
- **Short-DTE options backtest:** `.\.venv\Scripts\python.exe backtest_short_dte_options.py [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--out-json <path>]`
