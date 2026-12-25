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
- `THETADATA_API_KEY` (production key `td1_prod_...`, single active session per key)
- **Canonical Token File:** `./schwab_token.json` (pass `--token-path <path>` to reuse an existing token file; never trigger fresh browser OAuth without `"yes"` confirmation).

## CLI Entry Points
- **Download 5m RTH data:** `.\.venv\Scripts\python.exe download_schwab_5m.py [--tickers NVDA AAPL TSLA] [--skip-existing] [--backfill] [--no-merge] [--token-path ./schwab_token.json]`
- **Baseline backtest:** `.\.venv\Scripts\python.exe backtest_rth_reversal.py [--vwap-mode strict_confluence] [--initial-capital 20000.0] [--dollar-risk 100.0]`
- **Sensitivity, stress & WFA:** `.\.venv\Scripts\python.exe walk_forward_sweep.py [--tickers-file ./tickers.txt] [--start-date YYYY-MM-DD --end-date YYYY-MM-DD] [--train-days 60] [--test-days 20] [--step-days 20] [--anchored] [--min-is-trades 15] [--modified-sharpe] [--render-tearsheet]`
- **2-Sleeve portfolio combine:** `.\.venv\Scripts\python.exe combine_portfolio_sleeves.py --sleeve-a-dir <dir> --sleeve-a-name <name> --sleeve-a-capital <float> --sleeve-a-weight <float> --sleeve-b-dir <dir> --sleeve-b-name <name> --sleeve-b-capital <float> --sleeve-b-weight <float> --alignment <intersection|union> --out-dir <dir> [--render-tearsheet]`
- **Visualizations:** `.\.venv\Scripts\python.exe visualize_backtest.py --out-dir ./outputs`
- **Download ThetaData OHLCV / `$TICK`:** `.\.venv\Scripts\python.exe download_thetadata_ohlcv.py [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--probe-tick]`
- **Short-DTE options backtest:** `.\.venv\Scripts\python.exe backtest_short_dte_options.py [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--vix-symbol '$VIX'] [--tick-symbol '$TICK'] [--breadth-symbol RSP] [--config-json <path>] [--sqlite-path <path>] [--out-dir <path>] [--render-tearsheet]`
- **Short-DTE 6-quarter disjoint WFA:** `.\.venv\Scripts\python.exe walk_forward_short_dte.py [--data-dir ./data/ohlcv_5m] [--data-1m-dir ./data/ohlcv_1m] [--chain-dir ./data/option_chains] [--config-json <path>] [--vix-symbol '$VIX'] [--tick-symbol '$TICK'] [--breadth-symbol RSP] [--min-is-trades 15] [--train-quarters-rolling 2] [--out-dir ./outputs/w4_walk_forward] [--render-tearsheet]`
- **Unified ThetaData v3 CLI (SDK / Terminal / REST / Stream):** `.\.venv\Scripts\python.exe thetadata_cli.py <status|list-methods|query|rest|terminal|stream>`
- **Launch Theta Terminal v3 (REST + WS + MCP):** `.\scripts\start_theta_terminal.ps1 [-Background]` (reads root `.env` via `--dotenv-dir`, bound to `127.0.0.1:25503` / `25520`)
