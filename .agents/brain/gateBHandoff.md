# Gate B Handoff — Wave 7A + Low Backlog Closures
- **Gate B Mode:** `Mode A: Full Quant & Mutation Audit`
- **GATE_A_HASH:** `GATE_A_HASH=7170CC133C36A8E5FFFB524003BB0588293E82AE50CE41F43CC9BD2AF49BE1A6 FILES=42`
- **Gate A Stamp (Py 3.14.9, `.venv`):** `41` `.py` files (`FILES=42`), `0` suppressions, `ruff` `0` err, `basedpyright` `0/0/0`, `pytest -v` `129/129 PASS` (`545.64s`, 3 upstream warnings).
- **Prior Findings Closed:** `W7A-LOW-1` (tightened M5b threshold), `W7A-LOW-2` (`DEFAULT` + `call_dte_tier_override`), `W7A-LOW-3` (independent `short_q` IV/date refresh), `W6A-LOW-1` (`is_rth` guard on `paired_session_open`), `W5-LOW-2` (non-greedy debit-spread `long_cands` loop).
- **Backward Compatibility:** `120/120` prior pytest tests + `W6_C02` canonical behavior `100%` bit-identical; 34-col `TradeTelemetryRecord` unchanged.
## Modified Critical-Path Files (`path:line` Ranges)
- `rth_backtest/strategies/institutional_short_dte/profile_and_execution.py`: L967-1000 (`W7A-LOW-2` CALL `tier_name` init before mode branch), L1249-1336 (`W5-LOW-2` `ordered_long_cands` sorted loop); plus Wave 7A L163/931-945/963-1210/1592-1644/1789-1900/2133-2146.
- `rth_backtest/strategies/institutional_short_dte/runner.py`: L1867-1900 (`W7A-LOW-3` unnested `long_valid`/`short_valid` IV & `last_valid_iv_date` refresh), L2064-2069 (`W6A-LOW-1` `bool(p_arr.is_rth[p_idx])` guard); plus Wave 7A L116/519-521/664-695/825-1022/1593-1626/2413-2802.
- `rth_backtest/strategies/institutional_short_dte/{config,signals,walk_forward,__init__}.py` & `walk_forward_short_dte.py`: Wave 7A (`5_10_DTE`, credit/debit router, `wave7a` WFA grid, consensus artifacts).
- `tests/test_institutional_short_dte.py`: L9358-9389 (`W7A-LOW-1` `0.15` M5b kill + `0.02`/`0.001` tight controls), L9826-10088 (`M11..M14`), plus L8840-9825 (`M1..M10`).
## Key Audit Focus (`M1..M14` incl. `M5b`)
- `M1..M4`: Legacy 3-tier `from_dict` + validation; `require_bull_trend_for_calls` crash invariance; `call_max_vix_vwap_ratio`; `compute_credit_entry_limit_price` + credit filters.
- `M5 / M5b`: Collateral sizing (`1` vs `7` cts) & unit-risk `$4.20` chart-stop geometry; `0.15` kills `M5b` (`0.2057 > 0.15`); `0.02` rejects `09:50` & `0.001` yields `trades == 0`.
- `M6..M10`: Credit spread E2E (`+$106.80`, 5m/1m `-$277.20`, crash `-$802.60`, OTM `+$197.40`, Session 3 invariance); IV router; `wave7a` 12-cand grid + modal consensus CLI.
- `M11` (`W7A-LOW-2`): `DEFAULT` + `call_dte_tier_override="5_10_DTE"` picks `5_10_DTE` for `CALL` and `1_2_DTE` for `PUT`.
- `M12` (`W7A-LOW-3`): `d2` `09:35` omits `590P` while `595P` (`iv=0.45`) is valid; `last_valid_iv_date` refreshes to `d2` so 1m BS `HARD_PREMIUM_STOP` fires `< 09:40 ET`.
- `M13` (`W6A-LOW-1`): `QQQ` `08:00` pre-market + `12:00` RTH (`510.0`) -> `paired_session_open is None` on `09:35..11:55 ET` and `510.0` on `>= 12:05 ET`.
- `M14` (`W5-LOW-2`): `600C` (`0.625`, no wing) skipped for `598C/603C` `debit_spread` under `enforce_debit_spread_delta_band=True`.
