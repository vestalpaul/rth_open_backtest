# Test Oracle — rth_open_backtest

## Verification Gates (`pyproject.toml` — Verified in `.venv`, Python `3.14.9`)
```powershell
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\basedpyright.exe
```
- `pytest` (`9.2.0`, `testpaths = ["tests"]`, `pythonpath = ["."]`): **129/129 PASS** (3 upstream deprecation warnings in `authlib`/`websockets`/`schwab-py`).
- `ruff` (`0.17.6`, `target-version = "py311"`, `line-length = 100`, rules `E, F, W, I, UP, B, SIM`): **All checks passed** (0 errors).
- `basedpyright` (`1.40.2`, `typeCheckingMode = "standard"`, 41 `.py` files, `0` inline suppressions): **0 errors, 0 warnings, 0 notes**.
- **Open Backlog:** `0` open findings (`W7A-LOW-1..3`, `W6A-LOW-1`, `W5-LOW-2` all `CLOSED`).

## Zero-Lookahead & Execution Redlines
- **Daily ATR(14):** Wilder RMA True Range on daily RTH bars shifted forward 1 session (`shift(1)`).
- **20-Session ToD RVOL:** Both `session_rvol` and `bar_rvol` compare strictly against same `HH:MM` bar over prior 20 sessions (`shift(1)`, min 5 sessions).
- **Causal 9-EMA & VWAP:** Causal 5m 9-EMA on RTH closes; intraday VWAP resets daily at `09:30 ET`.
- **Entry & Exits:** Trigger window `09:35–10:55 ET`, entry fills on next bar open; Scale 1 (`50%` @ `1.5R`) & Scale 2 (`25%` @ `2.5R`) require `limit_trade_through = $0.01`; BE stop after Scale 1 with `conservative_same_bar_be`; time stop `6` bars if MFE `< 0.50R`; EOD flatten `15:50 ET`.
- **Friction & Sizing:** `max(3 bps, 0.005 * ATR14)` + `$0.005/sh` (`1.5x` slippage on stops); `$100` risk capped by `1%` (`max_bar_vol_pct = 0.01`) causal pre-entry bar volume.
- **Portfolio & WFA:** `$20,000` equity-reversal capital (short-DTE `$50,000`), max `5` concurrent, max `10` daily trades, max `3.0R` daily loss, `2.0x` gross leverage; disjoint WFA requires `step_days >= test_days`.
- **Wave 4–6A Short-DTE Invariants (`17/17` Wave 6A `M1`–`M9` Mutants Killed):** `RUNNER_LOCK` preserves `option_structure`, `CAUSAL_SMA` uses `shift(1)` daily close (no intraday crash flip), epoch-reset RVOL + `strict_rvol_warmup`, pre-`start_date` IV Rank warmup, same-session `_same_session_nbar_return` for `BREADTH_ETF_VWAP`, `CALL_SETUP_B` RVOL floor, `max_concurrent_same_direction`, `END_OF_BACKTEST` clamped to `16:00 ET` RTH, `validate_unique_candidates`, debit-spread delta-band & per-leg spread caps with `$0.05` `long_option` fallback, `min_contract_iv_put`, bull-trend `PUT_SETUP_B` block/retest RVOL, chart-stop geometry on spreads, bull-regime `CALL` unlock (`exempt_bull_trend_calls_from_positive_gex`, `call_breadth_allow_vwap_trend_pullback`, `call_setup_b_buffered_stop`, `call_wall_front_run_positive_gex_only`, `allow_high_iv_call_debit_spread`, 1-lot CALL `(0.25, 0.12)` post-close ratchet), and Israelsen Modified Sharpe + quarter-scaled `min_is_trades_per_quarter` + defensive negative-IS fallback WFA selection (`--grid wave6a --min-is-trades-per-quarter 6 --modified-sharpe --defensive-is-fallback`).
- **Wave 6B Equities Isolation & Portfolio Combiner Invariants (`GATE_A_HASH=DE080EEEF08A62A122A7D6BFEB615E49FAEA81EF74C3171AE312D002C09E681B`):** `is_market_internal_symbol` / `exclude_internals=True` strips `$VIX`/`$TICK`/`$ADD`/`$VOLD`/`NYSE_TICK` from unscoped loads while honoring `--tickers-file`; BOM-safe `utf-8-sig` + `\ufeff` stripping across loaders; `PreparedBacktestUniverse` preserves pre-`start_date` `ATR(14)`/`RVOL(20)` warmup and blocks post-`end_date` leaks; `WalkForwardConfig.use_modified_sharpe` applies Israelsen Modified Sharpe on negative-IS folds; `combine_portfolio_sleeves` enforces exact dollar conservation (`w_a * pnl_a + w_b * pnl_b`), `pnl / prev_equity` compounding, duplicate-date & non-finite/negative `trades_count` rejection, matched `*_equity_curve.csv` -> `*_trade_log.csv` pairing, and strict `"intersection"` / `"union"` alignment.
- **Wave 7A Bull-Market Options Engine & Backlog Closure Invariants (`GATE_A_HASH=7170CC133C36A8E5FFFB524003BB0588293E82AE50CE41F43CC9BD2AF49BE1A6`, `M1`–`M14` `21/21` sub-mutants killed):** `--grid wave7a` (`W7_C00`..`W7_C11`, pure bull/CALL sleeve with puts disabled across all 12), `5_10_DTE` tier (`dte_min=5, dte_max=10`), defined-risk Bull Put Credit Spreads (`credit_spread` with `mid - 0.01` entry limit pricing, collateral-based sizing, width-clamped buy-to-close stop slippage, `+Theta` `TIME_STOP` skip, `[0, width]` expiration settlement), `DEFAULT` + `call_dte_tier_override` resolution (`W7A-LOW-2`/`M11`), unnested `short_q` IV/date refresh (`W7A-LOW-3`/`M12`), `is_rth` guard on `paired_session_open` (`W6A-LOW-1`/`M13`), non-greedy debit-spread `ordered_long_cands` (`W5-LOW-2`/`M14`), and tightened `M5b` chart-stop test (`W7A-LOW-1`).
- **Downloader:** `100 req/min` client rate limit; RTH-only (`09:30–15:55 ET`) UTC CSVs.
