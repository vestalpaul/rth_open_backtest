# Hard Constraints — rth_open_backtest

## Shared Schwab App Key OAuth Token Rotation Invariant
- **Rule:** Always reuse `./schwab_token.json` via `--token-path` and inject `schwab.auth.client_from_token_file` (never `easy_client`) in automated/scripted pulls so expired tokens fail fast without launching browser OAuth unless the user gives explicit `"yes"` confirmation in chat.
- **Break Condition:** Completing browser OAuth rotates the refresh token for the shared App Key and invalidates sibling apps (`schwab_autotrader`, `Stock Analyzer`, `SchwabQuantAndroid`).
- **Maintenance Tax:** Re-authenticating all sibling Schwab workspaces and Android Keystore vault.

## Zero-Lookahead & Disjoint Walk-Forward Invariant
- **Rule:** Keep `shift(1)` on prior-day Daily ATR(14), 20-session Time-of-Day RVOL, and `CAUSAL_SMA`, keep 9-EMA strictly causal, enforce `step_days >= test_days` in disjoint WFA folds, rank negative-IS folds with Israelsen Modified Sharpe (`mean * std` when `mean < 0`), and freeze all `.py`/config/gate thresholds during Gate C promotion runs.
- **Break Condition:** Future-bar leakage, overlapping OOS windows, raw negative-Sharpe (`mean / std`) inversion selecting high-variance losers, or post-hoc Gate C threshold drift.
- **Maintenance Tax:** Invalidated backtest research and full re-run of 48-combo sweeps and WFA.

## Conservative Intrabar Fill & Friction Invariant
- **Rule:** Preserve `$0.01` `limit_trade_through`, `conservative_same_bar_be`, `1.5x` stop slippage, `1%` causal bar-volume sizing cap, and `credit_spread` `(width - credit) * 100` collateral sizing with `[0.01, width]`-clamped `+offset` buy-to-close stop slippage.
- **Break Condition:** Optimistic limit-touch, same-bar stop ordering, under-margined credit sizing, or inverted `-offset` credit buyback slippage masking execution drag.
- **Maintenance Tax:** Strategy over-allocation to illiquid/fragile intraday setups.

## Schwab Downloader Rate-Limit Invariant
- **Rule:** Maintain the `100 req/min` throttle and incremental merge defaults in `download_schwab_5m.py`.
- **Break Condition:** Exceeding Schwab's 120 req/min cap (`429` throttling) or re-downloading 250 tickers unnecessarily.
- **Maintenance Tax:** Blocked market-data pulls and wasted ~25-minute backfill cycles.

## ThetaData Single-Session Multiprocess Invariant
- **Rule:** Authenticate `ThetaClient` once in `main()` and propagate its `session_uuid` to `--processes > 1` workers via `ThetaClient(existing_authorized_client=...)` (never re-call `ThetaClient(api_key=...)` per worker), redacting both `api_key` and `session_uuid`.
- **Break Condition:** Per-worker `auth_user` logins revoke sibling workers' and `main()`'s `session_uuid` (`UNAUTHENTICATED`), permanently failing `(N-1)/N` expirations and aborting subsequent symbols.
- **Maintenance Tax:** Hours of degraded 1-worker throughput, partial symbol backfills, and mandatory retry sweeps.

## Feed-Epoch, Sliced-Warmup & RTH Session-Boundary Invariant
- **Rule:** Read ticker/config files with BOM-safe `utf-8-sig` and `exclude_internals=True` on unscoped equity loads, partition rolling volume features (`rvol_5m`, `comp_vp`) across `2026-06-01` (IEX-to-SIP), seed `prior_session_atm_ivs` causally before `--start-date`, guard `$TICK`/`breadth_5m`/`N`-bar returns by `bar_date`, clamp `END_OF_BACKTEST` to `< 16:00 ET` RTH, and preserve immutable `entry_structure` across `RUNNER_LOCK`.
- **Break Condition:** UTF-8 BOM (`\ufeffNVDA`) dropping ticker 1, `$VIX`/`$TICK` polluting equity calendars, cross-feed `~35x` RVOL spikes, unseeded `None` IV Rank, overnight/post-close leakage, or `RUNNER_LOCK` misattributed to `debit_spread`.
- **Maintenance Tax:** Invalidated OOT/WFA attribution, survivorship-biased option-structure splits, and full multi-quarter backtest re-runs.
