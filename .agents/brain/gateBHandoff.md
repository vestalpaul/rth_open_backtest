# Gate B Handoff — Wave 6B Equities Isolation, Date Slicing, Modified-Sharpe WFA & 2-Sleeve Combiner

- **Gate B Mode:** `Mode A: Full Quant & Mutation Audit`
- **GATE_A_HASH:** `GATE_A_HASH=51FC3F66784E2A5B13B55F9AAE33E17FA83BAC5F8FD6E61C4F0A5CBAF85ED16E FILES=42`
- **Gate A Stamp (Py 3.14.9, `.venv`):** `41` `.py` files, `0` suppressions, `ruff check --no-cache .` `0` errors, `basedpyright` `0 errors, 0 warnings, 0 notes`, `pytest -v` `120/120 PASS` (`602.72s`, 3 upstream deprecation warnings).
- **Backward Compatibility:** All defaults (`exclude_internals=False`, `start_date=None`, `end_date=None`, `use_modified_sharpe=False`) preserve legacy behavior; `116/116` pre-existing tests pass unchanged + `4` new Wave 6B tests (`120/120`); `10/10` root `.py` modules registered in `pyproject.toml`.

## Modified & New Files (`path:line` Ranges)
- `rth_backtest/bar_store.py`: `L56-L88,L422,L462-L463` (`is_market_internal_symbol`, `resolve_symbol_list`, `load_universe(exclude_internals=False)`)
- `rth_backtest/analytics.py`: `L567-L583` (`compute_modified_sharpe_from_daily_returns`)
- `rth_backtest/engine.py`: `L10,L291-L316,L908-L1026` (`validate_session_date_bounds`, `PreparedBacktestUniverse` causal date slicing)
- `rth_backtest/validation.py`: `L5,L20-L27,L46-L88,L216-L505` (`WalkForwardConfig.use_modified_sharpe`, `ValidationSuite` date bounds, Modified Sharpe ranking, `mod_sharpe_ratio`/`is_mod_sharpe`/`oos_mod_sharpe`)
- `rth_backtest/portfolio_combine.py` (`[NEW]`, `538` lines): `AlignmentMode`, `SleeveSpec`, `CombinedPortfolioResult`, `combine_portfolio_sleeves`, `load_sleeve_from_dir`
- `backtest_rth_reversal.py`: `L22,L35,L43,L113-L141,L183-L196`; `walk_forward_sweep.py`: `L11-L17,L37,L95-L128,L135-L174`
- `combine_portfolio_sleeves.py` (`[NEW]`, `114` lines): thin CLI + `--render-tearsheet`; `pyproject.toml`: `L36,L66`; `tests/test_validation.py`: `L6-L39,L138-L666` (4 orthogonal Wave 6B tests)

## Key Audit Focus (`M1..M8`)
- `M1`: `is_market_internal_symbol` / `exclude_internals=True` omission (`$VIX` or `$TICK` leaking into unscoped universe loads in `bar_store.py`)
- `M2`: Pre-`start_date` feature truncation in `PreparedBacktestUniverse` (computing `prepare_features` on sliced bars instead of full warmup history in `engine.py`)
- `M3`: Post-`end_date` candidate/date leak in `PreparedBacktestUniverse` or `ValidationSuite` (`engine.py` / `validation.py`)
- `M4`: Raw `sharpe_ratio` (`mean / std`) used instead of `compute_modified_sharpe_from_daily_returns` (`mean * std` when `mean < 0`) when `use_modified_sharpe=True` (`analytics.py` / `validation.py`)
- `M5`: Missing `weight` scaling on `daily_pnl` or `initial_capital` breaking dollar conservation in `combine_portfolio_sleeves` (`portfolio_combine.py`)
- `M6`: `"intersection"` vs `"union"` date-set mixup or duplicate `session_date` silently accepted in `SleeveSpec` (`portfolio_combine.py`)
- `M7`: Previous-day vs current-day compounding denominator (`pnl / equity` instead of `pnl / prev_equity`) in combined `daily_return` (`portfolio_combine.py`)
- `M8`: `--tickers-file` ignored in `backtest_rth_reversal.py` or `walk_forward_sweep.py`
