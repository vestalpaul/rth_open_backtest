# Gate B Handoff — Low Bundle Closure (`L-1`, `L-2`, `L-3`, `utf-8-sig`)

- **Gate B Mode:** `Mode B: Fast Micro-Audit` (`quant-safety-auditor`, read-only verification)
- **Gate A Stamp:** PASS (`33` `.py` files scanned, `0` suppressions; `ruff check --no-cache .`: `0` errors; `basedpyright`: `0` errors, `0` warnings, `0` notes; `pytest -v`: **74/74 PASS** in `183.75s`, 3 known upstream `authlib`/`websockets`/`schwab-py` warnings)
- **Closed IDs:**
  1. `L-1` — `download_thetadata_chains.py:320-337`: Wrapped `ThetaClient(api_key=api_key, dataframe_type="pandas")` init and per-symbol `_with_retry(lambda s=sym: client.option_list_expirations(symbol=s))` in `try ... except Exception as exc:`, printing `_redact_secret(str(exc), api_key)` and returning exit code `1`.
  2. `L-2` — `rth_backtest/options/chain_store.py:581`: Replaced `dt_et.weekday` with `dt_et.day_of_week` in `_vectorized_trading_days_to_expiry()`.
  3. `L-3` — `rth_backtest/strategies/institutional_short_dte/profile_and_execution.py:727,766`: Added `<= 0.0 or` zero-room guard on `wall_t1` in `build_target_ladder()` for Positive-GEX PUT (`(spot - wall_t1) <= 0.0 or (spot - wall_t1) < min_wall_room`) and CALL (`(wall_t1 - spot) <= 0.0 or (wall_t1 - spot) < min_wall_room`); Negative-GEX PUT remains uncapped/unrejected.
  4. `utf-8-sig` — `rth_backtest/strategies/institutional_short_dte/config.py:840`: Switched `InstitutionalOptionsConfig.from_json_file()` to `encoding="utf-8-sig"` (`to_json_file()` remains `encoding="utf-8"`).
- **Ground-Truth Tests Added / Updated:**
  - `tests/test_options_core.py:1010-1081`: Extended `test_thetadata_downloader_redacts_api_key_in_errors` to verify `main()` returns `1`, prints `<REDACTED>`, and emits `0` occurrences of `secret` for both `ThetaClient(...)` init and `option_list_expirations(...)` failures.
  - `tests/test_options_core.py:1084-1116`: Added `test_vectorized_trading_days_to_expiry_matches_scalar_mon_to_sun_no_warnings` across Mon–Sun with zero warnings.
  - `tests/test_institutional_short_dte.py:3738-3773`: Added zero-room `wall_t1` assertions (`min_wall_t1_room_em_mult=0.0`, Positive-GEX PUT, Negative-GEX PUT, CALL).
  - `tests/test_institutional_short_dte.py:3975-3980`: Added `test_config_from_json_file_accepts_utf8_bom`.
- **Untouched / Constraints:** `./schwab_token.json` and `.env` never read/touched; no `git commit` / `git push` run.
