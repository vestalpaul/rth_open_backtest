# Test Oracle — rth_open_backtest

## Verification Gates (`pyproject.toml` — Verified in `.venv`, Python `3.14.9`)
```powershell
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\basedpyright.exe
```
- `pytest` (`9.2.0`, `testpaths = ["tests"]`, `pythonpath = ["."]`): **93/93 PASS** (3 upstream deprecation warnings in `authlib`/`websockets`/`schwab-py`).
- `ruff` (`0.17.6`, `target-version = "py311"`, `line-length = 100`, rules `E, F, W, I, UP, B, SIM`): **All checks passed** (0 errors).
- `basedpyright` (`1.40.2`, `typeCheckingMode = "standard"`, 34 `.py` files, `0` inline suppressions): **0 errors, 0 warnings, 0 notes**.

## Zero-Lookahead & Execution Redlines
- **Daily ATR(14):** Wilder RMA True Range on daily RTH bars shifted forward 1 session (`shift(1)`).
- **20-Session ToD RVOL:** Both `session_rvol` and `bar_rvol` compare strictly against same `HH:MM` bar over prior 20 sessions (`shift(1)`, min 5 sessions).
- **Causal 9-EMA & VWAP:** Causal 5m 9-EMA on RTH closes; intraday VWAP resets daily at `09:30 ET`.
- **Entry & Exits:** Trigger window `09:35–10:55 ET`, entry fills on next bar open; Scale 1 (`50%` @ `1.5R`) & Scale 2 (`25%` @ `2.5R`) require `limit_trade_through = $0.01`; stop moves to BE after Scale 1 with `conservative_same_bar_be` enabled; time stop `6` bars if MFE `< 0.50R`; EOD flatten `15:50 ET`.
- **Friction & Sizing:** `max(3 bps, 0.005 * ATR14)` + `$0.005/sh` (`1.5x` slippage on stops); `$100` risk capped by `1%` (`max_bar_vol_pct = 0.01`) causal pre-entry bar volume.
- **Portfolio & WFA:** `$20,000` capital, max `5` concurrent, max `10` daily trades, max `3.0R` daily loss, `2.0x` gross leverage; disjoint WFA requires `step_days >= test_days` (default 60/20/20).
- **Downloader:** `100 req/min` client rate limit; RTH-only (`09:30–15:55 ET`) UTC CSVs.
