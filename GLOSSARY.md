# Domain Glossary

This glossary defines the core quantitative and domain concepts used across the US equities and stock-options backtesting engine.

- **RTH Session**: Regular Trading Hours on US equity exchanges, spanning 09:30 to 16:00 Eastern Time (`America/New_York`). Left-labeled intraday bars span from `09:30` through the final bar opening before `16:00` (for example, `15:55` on 5-minute bars and `15:30` on 1-hour bars).
- **Extended Session**: Trading hours outside the RTH window, including overnight/Globex (`18:00–03:59:59 ET`), pre-market (`04:00–09:29:59 ET`), and after-hours (`16:00–17:59:59 ET`).
- **Bar Store**: The canonical repository of normalized, integrity-checked, chronologically sorted OHLCV price bars across supported intraday and daily timeframes (`1m`, `5m`, `15m`, `30m`, `1h`, `1d`), including deterministic causal resampling and corrupt-file tolerance.
- **Prepared Universe**: A multi-symbol collection of market data paired with strictly causal derived features cached by the feature-computation parameters so strategy evaluations never read stale indicators or peek into future sessions.
- **Causal Feature**: Any indicator computed exclusively from data available at or before bar close `t`, such as prior-session shifted Daily ATR(14), prior-20-session Time-of-Day Relative Volume, causal 9-EMA, and daily-reset intraday VWAP.
- **Time-of-Day Relative Volume (ToD RVOL)**: Volume at a specific Eastern Time bar slot (`HH:MM`) compared strictly against the historical rolling average at that exact same `HH:MM` slot over prior sessions, preventing morning/afternoon volume distortion.
- **Candidate Trade**: A simulated position generated from a single symbol's signals and conservative intrabar fill rules prior to portfolio-level concurrency, daily trade count, daily loss, and gross leverage filtering.
- **Limit Trade-Through**: Conservative target fill assumption requiring price to trade strictly beyond a limit target by a configured margin (`$0.01`) rather than merely touching it.
- **Portfolio Result**: The constrained set of accepted and rejected trades, calendar-aligned daily equity curve, drawdown series, per-symbol breakdown, and canonical performance summary metrics.
- **Artifact Bundle**: A typed, self-consistent collection of backtest outputs (trade log, equity curve, KPI summary, sensitivity grid, friction stress table, walk-forward folds, and out-of-sample equity/trades) shared between simulation, validation, and reporting.
- **Validation Suite**: Parameter sensitivity sweeps, multi-tier slippage friction stress tests, and walk-forward optimization evaluated over a Prepared Universe.
- **Disjoint Walk-Forward Fold**: A chronological `(train_window, test_window)` split whose step size is at least as large as its test window length so out-of-sample windows never overlap.
- **Option Chain Snapshot**: A point-in-time surface of option contracts (calls and puts across expirations and strikes) stamped as of a specific Eastern Time timestamp with no future quote leakage.
- **Causal Volatility**: Annualized realized volatility estimated strictly from prior completed sessions to parameterize synthetic option pricing without forward leakage.
- **GEX Regime**: Dealer gamma exposure classification (positive vs. negative gamma) and key option-market walls/flip levels used to condition directional risk and position sizing.
- **Expected Move Envelope**: Implied 1-sigma price horizon cone derived from straddle pricing or annualized implied volatility to screen whether profit targets are realistically reachable.
- **Anchored VWAP**: Volume-weighted average price accumulated strictly from a specified historical anchor event forward with zero pre-anchor volume bleed.
- **Volume Profile**: Price-bucketed volume distribution identifying Point of Control, 70% Value Area bounds, High Volume Nodes, and Low Volume Nodes.
- **Driver Tag**: Attribution label categorizing why a trade setup occurred (such as structural confluence vs. low-conviction or chop regimes) for expectancy auditing.
- **Free-Spread Runner Lock**: Converting an open profitable single-leg option runner into a zero-cost-basis vertical debit spread by selling an outer strike whose bid equals or exceeds the original entry fill price.
