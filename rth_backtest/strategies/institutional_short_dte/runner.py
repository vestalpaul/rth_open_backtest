"""Chronological replay engine for the 3-Layer Institutional Short-DTE Options Strategy."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import cast

import pandas as pd

from rth_backtest.analytics import (
    PortfolioConfig,
    PortfolioResult,
    RejectedTradeRecord,
    TradeRecord,
    compute_portfolio_analytics,
)
from rth_backtest.bar_store import ET_TZ
from rth_backtest.options.chain_store import (
    CausalSyntheticChainAdapter,
    OptionChainPort,
    OptionChainSnapshot,
)
from rth_backtest.options.pricing import (
    OptionRight,
    bs_price,
    compute_causal_daily_hv,
    to_et_timestamp,
    years_to_expiry,
)
from rth_backtest.strategies.institutional_short_dte.config import (
    AnchorPivot,
    InstitutionalOptionsConfig,
    SymbolAnchors,
)
from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
    OpenOptionPosition,
    SessionRiskTracker,
    TargetLadder,
    VolumeProfile,
    build_target_ladder,
    check_anti_chase_cancel,
    compute_asymmetric_position_size,
    compute_fib_confluence,
    compute_volume_profile,
    evaluate_80_percent_rule,
    evaluate_free_spread_runner_lock,
    evaluate_profit_scaling,
    evaluate_three_layer_stops,
    evaluate_time_gate,
    select_option_contract,
)
from rth_backtest.strategies.institutional_short_dte.regime import (
    GexRegimeState,
    compute_expected_move_envelopes,
    compute_gex_profile,
    evaluate_calendar_gates,
)
from rth_backtest.strategies.institutional_short_dte.signals import (
    ClosedBarContext,
    SetupSignal,
    SetupStateMachine,
    compute_intraday_vwap_bands,
    compute_multi_anchor_avwaps,
    compute_rvol_5m,
    compute_session_liquidity,
    compute_vix_intraday_vwap,
)
from rth_backtest.strategies.institutional_short_dte.telemetry import (
    CallEfficiencyAlert,
    TradeTelemetryRecord,
    build_ab_comparison_table,
    build_direction_audit_table,
    compute_vega_theta_efficiency,
    evaluate_call_efficiency_alert,
)


@dataclass
class _ActiveExecutionState:
    position: OpenOptionPosition
    signal: SetupSignal
    ladder: TargetLadder
    gex_state: GexRegimeState
    vix_entry: float
    tick_at_entry: float
    em_1d_dollars: float
    entry_iv: float
    entry_delta: float
    risk_budget_usd: float
    spot_entry: float
    realized_cash_usd: float = 0.0
    total_commission_usd: float = 0.0
    weighted_exit_num: float = 0.0
    weighted_exit_den: int = 0
    time_to_t1_minutes: float | None = None
    locked_short_credit: float = 0.0
    tranche_events: list[str] = field(default_factory=list)


@dataclass
class InstitutionalBacktestResult:
    """Complete backtest outputs, telemetry records, and A/B audit tables."""

    portfolio: PortfolioResult
    telemetry_records: list[TradeTelemetryRecord]
    ab_comparison: pd.DataFrame
    direction_audit: pd.DataFrame
    call_efficiency_alert: CallEfficiencyAlert
    vix_vwap_mode: str = "TWAP_FALLBACK"

    def to_artifacts(self):
        """Convert to canonical ``BacktestArtifacts`` compatible with ``visualize.py``."""
        from rth_backtest.analytics import BacktestArtifacts

        return BacktestArtifacts.from_portfolio_result(
            self.portfolio,
            ab_telemetry=self.ab_comparison,
        )


def _normalize_et_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    work = df.copy()
    if isinstance(work.index, pd.DatetimeIndex):
        idx = work.index
    elif "timestamp" in work.columns:
        idx = pd.DatetimeIndex(pd.to_datetime(work["timestamp"], utc=True, errors="coerce"))
    else:
        raise ValueError("OHLCV DataFrame must have a DatetimeIndex or 'timestamp' column")
    work.index = idx.tz_localize(ET_TZ) if idx.tz is None else idx.tz_convert(ET_TZ)
    work.index.name = "timestamp"
    return work.sort_index()


def _is_position_expired(pos: OpenOptionPosition, as_of_et: pd.Timestamp) -> bool:
    """Return True when ``as_of_et`` is at or past expiration settlement (16:00 ET)."""
    ts_et = to_et_timestamp(as_of_et)
    exp_close_et = to_et_timestamp(datetime.combine(pos.expiration, time(16, 0, 0)))
    return bool(ts_et >= exp_close_et or ts_et.date() > pos.expiration)


def _compute_expiration_intrinsic(pos: OpenOptionPosition, spot: float) -> float:
    """Compute exact non-negative intrinsic settlement value per share at expiration."""
    long_int = (
        max(0.0, spot - pos.long_strike)
        if pos.right == "C"
        else max(0.0, pos.long_strike - spot)
    )
    if pos.short_strike is None:
        return float(long_int)
    short_int = (
        max(0.0, spot - pos.short_strike)
        if pos.right == "C"
        else max(0.0, pos.short_strike - spot)
    )
    return float(max(0.0, long_int - short_int))


def _mark_position_quotes(
    pos: OpenOptionPosition,
    chain: OptionChainSnapshot,
    *,
    as_of_et: pd.Timestamp,
    spot_price: float,
    entry_iv: float,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.0,
    min_half_spread: float = 0.01,
    spread_pct_of_mid: float = 0.002,
) -> tuple[float, float, float]:
    """Return ``(mark_mid, mark_bid, current_iv)`` with causal ``bs_price`` fallback."""
    t_rem = years_to_expiry(as_of_et, pos.expiration)

    def _reprice_missing_leg(
        strike: float, iv_fallback: float
    ) -> tuple[float, float, float, float]:
        iv_use = iv_fallback if (math.isfinite(iv_fallback) and iv_fallback > 0.0) else 0.25
        mid = bs_price(
            spot_price,
            strike,
            t_rem,
            risk_free_rate,
            iv_use,
            pos.right,
            dividend_yield=dividend_yield,
        )
        half_sp = (
            max(min_half_spread, spread_pct_of_mid * mid)
            if (t_rem > 0.0 and mid > 0.0)
            else 0.0
        )
        bid = max(0.0, mid - half_sp)
        ask = mid + half_sp
        return mid, bid, ask, iv_use

    long_c = chain.find_contract(pos.right, pos.long_strike, pos.expiration)
    if long_c is not None:
        long_mid, long_bid, long_iv = long_c.mid, long_c.bid, long_c.iv
    else:
        long_mid, long_bid, _, long_iv = _reprice_missing_leg(pos.long_strike, entry_iv)

    if pos.short_strike is None:
        return long_mid, long_bid, long_iv

    short_c = chain.find_contract(pos.right, pos.short_strike, pos.expiration)
    if short_c is not None:
        short_mid, short_ask = short_c.mid, short_c.ask
    else:
        short_mid, _, short_ask, _ = _reprice_missing_leg(pos.short_strike, long_iv)

    spread_mid = max(0.0, long_mid - short_mid)
    spread_bid = max(0.0, long_bid - short_ask)
    return spread_mid, spread_bid, long_iv


def _default_anchors_for(symbol: str, df_5m: pd.DataFrame) -> SymbolAnchors:
    """Build strictly causal Day-1 opening anchors without scanning future bars."""
    if df_5m.empty:
        raise ValueError(f"Cannot infer anchors from empty bars for {symbol}")
    first_date = pd.DatetimeIndex(df_5m.index).date[0].isoformat()
    first_open = float(df_5m["open"].iloc[0])
    pivot = AnchorPivot(date=first_date, price=first_open)
    return SymbolAnchors(
        macro_high_A=pivot,
        climax_low_B=pivot,
        lower_high_C=pivot,
    )


class InstitutionalShortDteRunner:
    """Chronological 3-Layer Institutional Short-DTE replay engine for SPY & QQQ."""

    def __init__(
        self,
        config: InstitutionalOptionsConfig | None = None,
        *,
        chain_port: OptionChainPort | None = None,
    ) -> None:
        self.config = config or InstitutionalOptionsConfig()
        self.chain_port: OptionChainPort = chain_port or CausalSyntheticChainAdapter(
            risk_free_rate=self.config.layer1.risk_free_rate,
            dividend_yield=self.config.layer1.dividend_yield,
            min_half_spread=0.01,
            spread_pct_of_mid=0.002,
        )

    def _mark_position_at(
        self,
        act: _ActiveExecutionState,
        sym: str,
        as_of_et: pd.Timestamp,
        spot_px: float,
        causal_iv: float,
        chain: OptionChainSnapshot | None = None,
    ) -> tuple[float, float, float]:
        if chain is not None:
            return _mark_position_quotes(
                act.position,
                chain,
                as_of_et=as_of_et,
                spot_price=spot_px,
                entry_iv=act.entry_iv,
                risk_free_rate=self.config.layer1.risk_free_rate,
                dividend_yield=self.config.layer1.dividend_yield,
            )
        if isinstance(self.chain_port, CausalSyntheticChainAdapter):
            empty_snap = OptionChainSnapshot(
                as_of_et=as_of_et,
                underlying=sym,
                spot_price=spot_px,
                contracts=(),
            )
            return _mark_position_quotes(
                act.position,
                empty_snap,
                as_of_et=as_of_et,
                spot_price=spot_px,
                entry_iv=self.chain_port._resolve_iv(causal_iv),
                risk_free_rate=self.chain_port.risk_free_rate,
                dividend_yield=self.chain_port.dividend_yield,
                min_half_spread=self.chain_port.min_half_spread,
                spread_pct_of_mid=self.chain_port.spread_pct_of_mid,
            )
        snap = self.chain_port.get_chain(
            sym,
            as_of_et,
            spot_px,
            causal_iv=causal_iv,
            min_dte=0,
            max_dte=14,
        )
        return _mark_position_quotes(
            act.position,
            snap,
            as_of_et=as_of_et,
            spot_price=spot_px,
            entry_iv=act.entry_iv,
            risk_free_rate=self.config.layer1.risk_free_rate,
            dividend_yield=self.config.layer1.dividend_yield,
        )

    def _finalize_position(
        self,
        active: _ActiveExecutionState,
        *,
        exit_ts_et: pd.Timestamp,
        exit_price: float,
        exit_spot: float,
        exit_iv: float,
        vix_exit: float,
        exit_reason: str,
        is_full_stop: bool,
        risk_tracker: SessionRiskTracker,
    ) -> tuple[TradeRecord, TradeTelemetryRecord]:
        pos = active.position
        mult = float(self.config.risk.contract_multiplier)
        comm_per_ct = self.config.risk.commission_per_contract
        rem = pos.remaining_contracts
        if rem > 0:
            active.realized_cash_usd += float(rem) * exit_price * mult
            if exit_reason != "EXPIRATION_SETTLEMENT":
                legs_mult = 2 if pos.short_strike is not None else 1
                active.total_commission_usd += float(rem * legs_mult) * comm_per_ct
            active.weighted_exit_num += float(rem) * exit_price
            active.weighted_exit_den += rem
            pos.remaining_contracts = 0

        entry_cost = float(pos.initial_contracts) * pos.entry_fill_price * mult
        realized_pnl_usd = (
            active.realized_cash_usd
            + active.locked_short_credit
            - entry_cost
            - active.total_commission_usd
        )
        realized_pnl_pct = (realized_pnl_usd / entry_cost) if entry_cost > 0.0 else 0.0
        risk_budget = max(1e-6, active.risk_budget_usd)
        r_mult = realized_pnl_usd / risk_budget
        weighted_exit_mid = (
            active.weighted_exit_num / float(active.weighted_exit_den)
            if active.weighted_exit_den > 0
            else exit_price
        )

        risk_tracker.record_trade_close(
            direction=pos.direction,
            realized_pnl_usd=realized_pnl_usd,
            is_full_stop=is_full_stop,
        )

        vte = compute_vega_theta_efficiency(
            direction=pos.direction,
            entry_delta=active.entry_delta,
            spot_entry=active.spot_entry,
            spot_exit=exit_spot,
            contracts=pos.initial_contracts,
            realized_pnl_usd=realized_pnl_usd,
            contract_multiplier=self.config.risk.contract_multiplier,
        )

        combined_reason = (
            f"{'+'.join(active.tranche_events)}+{exit_reason}"
            if active.tranche_events
            else exit_reason
        )
        bars_held = max(
            1, int(round((exit_ts_et - pos.entry_timestamp_et).total_seconds() / 300.0))
        )
        trade_rec = TradeRecord(
            symbol=pos.symbol,
            direction="long" if pos.direction == "CALL" else "short",
            session_date=pos.entry_timestamp_et.date().isoformat(),
            trigger_time=active.signal.timestamp_et,
            entry_time=pos.entry_timestamp_et,
            exit_time=exit_ts_et,
            entry_price=pos.entry_fill_price,
            entry_fill_price=pos.entry_fill_price,
            stop_price=pos.chart_invalidation_level,
            risk_per_share=pos.entry_fill_price,
            atr14=active.em_1d_dollars,
            session_rvol=active.signal.rvol_5m,
            bar_rvol=active.signal.rvol_5m,
            vwap_dist_atr=0.0,
            disp_atr=0.0,
            shares=pos.initial_contracts * self.config.risk.contract_multiplier,
            risk_shares=pos.initial_contracts * self.config.risk.contract_multiplier,
            max_vol_shares=pos.initial_contracts * self.config.risk.contract_multiplier,
            volume_capped=False,
            planned_dollar_risk=risk_budget,
            actual_dollar_risk=risk_budget,
            gross_pnl=realized_pnl_usd + active.total_commission_usd,
            commission=active.total_commission_usd,
            net_pnl=realized_pnl_usd,
            r_multiple=r_mult,
            mfe_r=pos.mfe_pct,
            mae_r=abs(pos.mae_pct),
            bars_held=bars_held,
            scale1_hit=pos.t1_done,
            scale2_hit=pos.t2_done,
            exit_reason=combined_reason,
            entry_notional=entry_cost,
            instrument="debit_spread" if pos.short_strike is not None else "long_option",
            option_structure="debit_spread" if pos.short_strike is not None else "long_option",
            contracts=pos.initial_contracts,
            dte=pos.dte_at_entry,
            entry_iv=active.entry_iv,
            entry_delta=active.entry_delta,
            long_strike=pos.long_strike,
            short_strike=pos.short_strike,
            entry_credit_debit=pos.entry_fill_price,
            max_risk=entry_cost,
        )

        telem_rec = TradeTelemetryRecord(
            trade_id=pos.trade_id,
            symbol=pos.symbol,
            vehicle=pos.vehicle,
            direction=pos.direction,
            setup_type=active.signal.setup_type,
            driver_tag=active.ladder.driver_tag,
            fib_confluence_flag=active.ladder.fib_confluence_flag,
            gex_regime=active.gex_state.regime,
            dte_at_entry=pos.dte_at_entry,
            entry_timestamp_et=pos.entry_timestamp_et.isoformat(),
            exit_timestamp_et=exit_ts_et.isoformat(),
            spot_entry=active.spot_entry,
            spot_exit=exit_spot,
            vix_entry=active.vix_entry,
            vix_exit=vix_exit,
            tick_at_entry=active.tick_at_entry,
            rvol_5m_at_entry=active.signal.rvol_5m,
            em_1d_dollars=active.em_1d_dollars,
            target_t1_em_multiple=active.ladder.t1_z_score,
            entry_delta=active.entry_delta,
            entry_iv=active.entry_iv,
            exit_iv=exit_iv,
            entry_fill_mid=pos.entry_fill_price,
            weighted_exit_mid=weighted_exit_mid,
            contracts=pos.initial_contracts,
            realized_pnl_usd=realized_pnl_usd,
            realized_pnl_pct=realized_pnl_pct,
            risk_budget_usd=risk_budget,
            r_multiple=r_mult,
            time_to_t1_minutes=active.time_to_t1_minutes,
            mae_pct=pos.mae_pct,
            mfe_pct=pos.mfe_pct,
            exit_reason=combined_reason,
            vega_theta_efficiency=vte,
        )
        return trade_rec, telem_rec

    def run(
        self,
        bars_5m_by_symbol: Mapping[str, pd.DataFrame],
        *,
        bars_1m_by_symbol: Mapping[str, pd.DataFrame] | None = None,
        vix_5m: pd.DataFrame | None = None,
        tick_1m: pd.DataFrame | None = None,
    ) -> InstitutionalBacktestResult:
        """Execute chronological bar-by-bar simulation across primary symbols."""
        norm_5m: dict[str, pd.DataFrame] = {
            sym.upper(): _normalize_et_df(df)
            for sym, df in bars_5m_by_symbol.items()
            if not df.empty
        }
        norm_1m: dict[str, pd.DataFrame] = (
            {
                sym.upper(): _normalize_et_df(df)
                for sym, df in bars_1m_by_symbol.items()
                if not df.empty
            }
            if bars_1m_by_symbol is not None
            else {}
        )
        if not norm_5m:
            empty_port = compute_portfolio_analytics(
                [], [], [], PortfolioConfig(initial_capital=self.config.account_equity)
            )
            return InstitutionalBacktestResult(
                portfolio=empty_port,
                telemetry_records=[],
                ab_comparison=build_ab_comparison_table([]),
                direction_audit=build_direction_audit_table([]),
                call_efficiency_alert=evaluate_call_efficiency_alert(
                    [], config=self.config.telemetry
                ),
            )

        vix_df = (
            _normalize_et_df(vix_5m)
            if vix_5m is not None and not vix_5m.empty
            else pd.DataFrame()
        )
        vix_vwap_series, vix_mode = compute_vix_intraday_vwap(vix_df)
        tick_df = (
            _normalize_et_df(tick_1m)
            if tick_1m is not None and not tick_1m.empty
            else pd.DataFrame()
        )

        # Precompute strictly causal per-symbol feature tables.
        vwap_by_sym: dict[str, pd.DataFrame] = {}
        rvol_by_sym: dict[str, pd.Series] = {}
        avwap_by_sym: dict[str, pd.DataFrame] = {}
        hv_by_sym: dict[str, pd.Series] = {}
        prior_close_by_sym_date: dict[tuple[str, str], float] = {}
        anchors_by_sym: dict[str, SymbolAnchors] = {}

        for sym, df5 in norm_5m.items():
            vwap_by_sym[sym] = compute_intraday_vwap_bands(df5)
            rvol_by_sym[sym] = compute_rvol_5m(
                df5,
                lookback_sessions=self.config.layer2.rvol_lookback_sessions,
                min_periods=self.config.layer2.rvol_min_periods,
            )
            anc = self.config.anchor_pivots.get(sym) or _default_anchors_for(sym, df5)
            anchors_by_sym[sym] = anc
            avwap_by_sym[sym] = compute_multi_anchor_avwaps(df5, anc)
            hv_by_sym[sym] = compute_causal_daily_hv(df5)

            rth_df = cast(
                pd.DataFrame,
                df5.loc[
                    (pd.DatetimeIndex(df5.index).time >= time(9, 30, 0))
                    & (pd.DatetimeIndex(df5.index).time < time(16, 0, 0))
                ],
            )
            daily_closes = cast(
                pd.Series,
                rth_df.groupby(pd.DatetimeIndex(rth_df.index).strftime("%Y-%m-%d"))[
                    "close"
                ].last(),
            )
            shifted_pc = daily_closes.shift(1)
            for d_str, pc_val in shifted_pc.to_dict().items():
                if isinstance(pc_val, (int, float)) and math.isfinite(float(pc_val)):
                    prior_close_by_sym_date[(sym, str(d_str))] = float(pc_val)

        # Build sorted timeline of closed RTH 5m bars across all primary symbols.
        events: list[tuple[pd.Timestamp, str, int]] = []
        session_dates_set: set[str] = set()
        for sym in self.config.primary_symbols:
            s_up = sym.upper()
            if s_up not in norm_5m:
                continue
            df5 = norm_5m[s_up]
            et_idx = pd.DatetimeIndex(df5.index)
            for pos_i, ts in enumerate(et_idx):
                if time(9, 30, 0) <= ts.time() < time(16, 0, 0):
                    events.append((ts, s_up, pos_i))
                    session_dates_set.add(ts.date().isoformat())

        events.sort(key=lambda item: (item[0], item[1]))

        setup_sm = SetupStateMachine(config=self.config.layer2)
        risk_tracker = SessionRiskTracker(
            start_of_day_equity=self.config.account_equity,
            config=self.config.risk,
        )
        active_positions: dict[str, _ActiveExecutionState] = {}
        accepted_trades: list[TradeRecord] = []
        rejected_trades: list[RejectedTradeRecord] = []
        telemetry_records: list[TradeTelemetryRecord] = []
        prior_vp_cache: dict[tuple[str, str], VolumeProfile] = {}

        current_equity = self.config.account_equity
        current_session_date: str | None = None
        trade_seq = 0
        peak_concurrent = 0

        for bar_ts, sym, row_idx in events:
            sess_str = bar_ts.date().isoformat()
            if sess_str != current_session_date:
                current_session_date = sess_str
                setup_sm.reset_session()
                risk_tracker.reset_day(current_equity)

            bar_close_et = to_et_timestamp(cast(pd.Timestamp, bar_ts + pd.Timedelta(minutes=5)))
            df5 = norm_5m[sym]
            row = df5.iloc[row_idx]
            prev_row = df5.iloc[row_idx - 1] if row_idx > 0 else row
            spot = float(row["close"])

            # Lookup causal VIX and TICK up to bar_close_et.
            vix_close: float | None = None
            vix_vwap: float | None = None
            vix_rising = False
            if not vix_df.empty:
                v_sub = cast(pd.DataFrame, vix_df.loc[vix_df.index < bar_close_et])
                if not v_sub.empty:
                    vix_close = float(v_sub["close"].iloc[-1])
                    vw_sub = vix_vwap_series.loc[v_sub.index]
                    if pd.notna(vw_sub.iloc[-1]):
                        vix_vwap = float(vw_sub.iloc[-1])
                    lb = self.config.layer2.vix_rising_lookback_bars
                    v_today = cast(
                        pd.DataFrame,
                        v_sub.loc[pd.DatetimeIndex(v_sub.index).date == bar_ts.date()],
                    )
                    if len(v_today) > lb:
                        vix_rising = bool(
                            v_today["close"].iloc[-1] > v_today["close"].iloc[-1 - lb]
                        )

            tick_close: float | None = None
            tick_3bar: float | None = None
            if not tick_df.empty:
                t_sub = cast(pd.DataFrame, tick_df.loc[tick_df.index < bar_close_et])
                if not t_sub.empty:
                    tick_close = float(t_sub["close"].iloc[-1])
                    win_n = min(len(t_sub), self.config.layer2.call_tick_window_bars)
                    tick_3bar = float(t_sub["close"].iloc[-win_n:].mean())

            cal_gate = evaluate_calendar_gates(bar_close_et, self.config)
            raw_hv = hv_by_sym[sym].get(sess_str)
            causal_iv = float(raw_hv) if raw_hv is not None and pd.notna(raw_hv) else 0.25
            if not math.isfinite(causal_iv) or causal_iv <= 0.0:
                causal_iv = 0.25

            # 1. Manage open position on this symbol first.
            if sym in active_positions:
                act = active_positions[sym]
                if _is_position_expired(act.position, bar_close_et):
                    intrinsic = _compute_expiration_intrinsic(act.position, spot)
                    if act.position.entry_fill_price > 0.0:
                        eff_mark = intrinsic + act.position.locked_short_credit_per_share
                        exp_pct = (
                            eff_mark - act.position.entry_fill_price
                        ) / act.position.entry_fill_price
                        act.position.mfe_pct = max(act.position.mfe_pct, exp_pct)
                        act.position.mae_pct = min(act.position.mae_pct, exp_pct)
                    t_rec, tel_rec = self._finalize_position(
                        act,
                        exit_ts_et=bar_close_et,
                        exit_price=intrinsic,
                        exit_spot=spot,
                        exit_iv=0.0,
                        vix_exit=vix_close if vix_close is not None else act.vix_entry,
                        exit_reason="EXPIRATION_SETTLEMENT",
                        is_full_stop=False,
                        risk_tracker=risk_tracker,
                    )
                    accepted_trades.append(t_rec)
                    telemetry_records.append(tel_rec)
                    current_equity += t_rec.net_pnl
                    del active_positions[sym]
                    continue

                # Intrabar HARD_PREMIUM_STOP check on 1m bars or adverse 5m wick before bar close.
                intra_points: list[tuple[pd.Timestamp, float]] = []
                if sym in norm_1m:
                    df1_pos = norm_1m[sym]
                    intra_1m = cast(
                        pd.DataFrame,
                        df1_pos.loc[(df1_pos.index >= bar_ts) & (df1_pos.index < bar_close_et)],
                    )
                    for ts_1m, hi_1m, lo_1m in zip(
                        intra_1m.index,
                        intra_1m["high"].to_numpy(dtype=float),
                        intra_1m["low"].to_numpy(dtype=float),
                        strict=True,
                    ):
                        intra_ts = to_et_timestamp(
                            cast(pd.Timestamp, cast(pd.Timestamp, ts_1m) + pd.Timedelta(minutes=1))
                        )
                        intra_spot = (
                            float(hi_1m)
                            if act.position.direction == "PUT"
                            else float(lo_1m)
                        )
                        intra_points.append((intra_ts, intra_spot))
                if not intra_points:
                    intra_spot = (
                        float(row["high"])
                        if act.position.direction == "PUT"
                        else float(row["low"])
                    )
                    intra_points.append(
                        (
                            to_et_timestamp(
                                cast(pd.Timestamp, bar_close_et - pd.Timedelta(seconds=1))
                            ),
                            intra_spot,
                        )
                    )

                hard_pct = (
                    self.config.risk.put_hard_premium_stop_pct
                    if act.position.direction == "PUT"
                    else self.config.risk.call_hard_premium_stop_pct
                )
                closed_intrabar = False
                for intra_ts, intra_spot in intra_points:
                    i_mid, i_bid, i_iv = self._mark_position_at(
                        act, sym, intra_ts, intra_spot, causal_iv
                    )
                    intra_dec = evaluate_three_layer_stops(
                        act.position,
                        as_of_et=intra_ts,
                        current_mark_mid=i_mid,
                        current_bid=i_bid,
                        spot_5m_close=None,
                        is_5m_bar_close=False,
                        execution_vehicle=self.config.execution_vehicle,
                        calendar_gate=None,
                        config=self.config.risk,
                    )
                    eff_intra_mark = i_mid + act.position.locked_short_credit_per_share
                    hard_limit = act.position.entry_fill_price * (1.0 + hard_pct) + 1e-9
                    be_protected_hard = (
                        intra_dec.triggered
                        and intra_dec.layer == "BREAKEVEN_STOP"
                        and eff_intra_mark <= hard_limit
                    )
                    if intra_dec.triggered and (
                        intra_dec.layer == "HARD_PREMIUM_STOP" or be_protected_hard
                    ):
                        t_rec, tel_rec = self._finalize_position(
                            act,
                            exit_ts_et=intra_ts,
                            exit_price=intra_dec.exit_limit_price,
                            exit_spot=intra_spot,
                            exit_iv=i_iv,
                            vix_exit=vix_close if vix_close is not None else act.vix_entry,
                            exit_reason=intra_dec.layer,
                            is_full_stop=intra_dec.is_full_stop,
                            risk_tracker=risk_tracker,
                        )
                        accepted_trades.append(t_rec)
                        telemetry_records.append(tel_rec)
                        current_equity += t_rec.net_pnl
                        del active_positions[sym]
                        closed_intrabar = True
                        break
                if closed_intrabar:
                    continue

                chain = self.chain_port.get_chain(
                    sym,
                    bar_close_et,
                    spot,
                    causal_iv=causal_iv,
                    min_dte=0,
                    max_dte=14,
                )
                mark_mid, mark_bid, mark_iv = self._mark_position_at(
                    act, sym, bar_close_et, spot, causal_iv, chain=chain
                )
                stop_dec = evaluate_three_layer_stops(
                    act.position,
                    as_of_et=bar_close_et,
                    current_mark_mid=mark_mid,
                    current_bid=mark_bid,
                    spot_5m_close=spot,
                    is_5m_bar_close=True,
                    execution_vehicle=self.config.execution_vehicle,
                    calendar_gate=cal_gate,
                    config=self.config.risk,
                )
                if stop_dec.triggered:
                    t_rec, tel_rec = self._finalize_position(
                        act,
                        exit_ts_et=bar_close_et,
                        exit_price=stop_dec.exit_limit_price,
                        exit_spot=spot,
                        exit_iv=mark_iv,
                        vix_exit=vix_close if vix_close is not None else act.vix_entry,
                        exit_reason=stop_dec.layer,
                        is_full_stop=stop_dec.is_full_stop,
                        risk_tracker=risk_tracker,
                    )
                    accepted_trades.append(t_rec)
                    telemetry_records.append(tel_rec)
                    current_equity += t_rec.net_pnl
                    del active_positions[sym]
                else:
                    scale = evaluate_profit_scaling(
                        act.position,
                        current_mark_mid=mark_mid,
                        spot_price=spot,
                        config=self.config.risk,
                    )
                    if scale is not None:
                        qty = scale.contracts_to_close
                        mult = float(self.config.risk.contract_multiplier)
                        legs_mult = 2 if act.position.short_strike is not None else 1
                        act.realized_cash_usd += float(qty) * mark_bid * mult
                        act.total_commission_usd += (
                            float(qty * legs_mult) * self.config.risk.commission_per_contract
                        )
                        act.weighted_exit_num += float(qty) * mark_bid
                        act.weighted_exit_den += qty
                        act.position.remaining_contracts -= qty
                        act.tranche_events.append(scale.tranche)
                        if scale.tranche == "T1":
                            act.position.t1_done = True
                            act.time_to_t1_minutes = (
                                bar_close_et - act.position.entry_timestamp_et
                            ).total_seconds() / 60.0
                        else:
                            act.position.t2_done = True
                        if scale.move_stop_to_breakeven:
                            act.position.breakeven_stop_active = True

                        if act.position.remaining_contracts <= 0:
                            t_rec, tel_rec = self._finalize_position(
                                act,
                                exit_ts_et=bar_close_et,
                                exit_price=mark_bid,
                                exit_spot=spot,
                                exit_iv=mark_iv,
                                vix_exit=vix_close if vix_close is not None else act.vix_entry,
                                exit_reason="TARGET_COMPLETE",
                                is_full_stop=False,
                                risk_tracker=risk_tracker,
                            )
                            accepted_trades.append(t_rec)
                            telemetry_records.append(tel_rec)
                            current_equity += t_rec.net_pnl
                            del active_positions[sym]
                            continue

                    # Optional Free-Spread Runner Lock on remaining runner.
                    lock_order = evaluate_free_spread_runner_lock(
                        act.position,
                        current_long_mark=mark_mid,
                        chain=chain,
                        config=self.config.risk,
                    )
                    if lock_order is not None:
                        act.position.runner_lock_active = True
                        act.position.short_strike = lock_order.short_strike
                        act.position.locked_short_credit_per_share = lock_order.short_leg_bid
                        credit_usd = (
                            lock_order.short_leg_bid
                            * float(lock_order.contracts)
                            * float(self.config.risk.contract_multiplier)
                        )
                        act.locked_short_credit += credit_usd
                        act.total_commission_usd += (
                            float(lock_order.contracts) * self.config.risk.commission_per_contract
                        )
                        act.tranche_events.append("RUNNER_LOCK")
                continue

            # 2. Evaluate new signals if no position currently open for this symbol.
            paired_sym = "QQQ" if sym == "SPY" else "SPY"
            paired_spot: float | None = None
            paired_vwap: float | None = None
            if paired_sym in norm_5m:
                p_df = norm_5m[paired_sym]
                p_sub = cast(pd.DataFrame, p_df.loc[p_df.index < bar_close_et])
                if not p_sub.empty:
                    paired_spot = float(p_sub["close"].iloc[-1])
                    p_vw = vwap_by_sym[paired_sym].loc[p_sub.index[-1], "intraday_vwap"]
                    if pd.notna(p_vw):
                        paired_vwap = float(p_vw)

            liq = compute_session_liquidity(
                df5,
                bar_close_et,
                bar_minutes=5,
                gap_min_pct=self.config.layer2.gap_min_pct,
            )
            vw_row = vwap_by_sym[sym].iloc[row_idx]
            av_row = avwap_by_sym[sym].iloc[row_idx]
            raw_rvol = rvol_by_sym[sym].iloc[row_idx]
            rvol_val = float(raw_rvol) if pd.notna(raw_rvol) else 1.0

            ctx = ClosedBarContext(
                symbol=sym,
                bar_timestamp_et=bar_close_et,
                is_closed_bar=True,
                open_5m=float(row["open"]),
                high_5m=float(row["high"]),
                low_5m=float(row["low"]),
                close_5m=spot,
                volume_5m=float(row["volume"]),
                prev_open_5m=float(prev_row["open"]),
                prev_high_5m=float(prev_row["high"]),
                prev_low_5m=float(prev_row["low"]),
                prev_close_5m=float(prev_row["close"]),
                rvol_5m=rvol_val,
                intraday_vwap=float(vw_row["intraday_vwap"]),
                vwap_plus1=float(vw_row["vwap_plus1"]),
                vwap_minus1=float(vw_row["vwap_minus1"]),
                vwap_plus2=float(vw_row["vwap_plus2"]),
                vwap_minus2=float(vw_row["vwap_minus2"]),
                liquidity=liq,
                avwap_macro_high_A=(
                    float(av_row["avwap_macro_high_A"])
                    if pd.notna(av_row["avwap_macro_high_A"])
                    else None
                ),
                avwap_climax_low_B=(
                    float(av_row["avwap_climax_low_B"])
                    if pd.notna(av_row["avwap_climax_low_B"])
                    else None
                ),
                avwap_lower_high_C=(
                    float(av_row["avwap_lower_high_C"])
                    if pd.notna(av_row["avwap_lower_high_C"])
                    else None
                ),
                climax_low_B_price=anchors_by_sym[sym].climax_low_B.price,
                paired_spot=paired_spot,
                paired_vwap=paired_vwap,
                vix_close=vix_close,
                vix_vwap=vix_vwap,
                vix_rising_2bars=vix_rising,
                tick_close=tick_close,
                tick_3bar_avg=tick_3bar,
            )

            signals = setup_sm.evaluate_bar(ctx)
            if not signals:
                continue

            # Layer 1 GEX & Expected Move.
            chain = self.chain_port.get_chain(
                sym,
                bar_close_et,
                spot,
                causal_iv=causal_iv,
                min_dte=0,
                max_dte=14,
            )
            gex_state = compute_gex_profile(
                chain, config=self.config.layer1, vix_value=vix_close
            )
            prior_close = prior_close_by_sym_date.get((sym, sess_str), spot)
            em_envs = compute_expected_move_envelopes(
                prior_close,
                causal_iv,
                horizons=(1.0, 2.0),
                config=self.config.layer1,
            )
            em_1d = em_envs[1.0].em_1sigma

            # Layer 3 Volume Profile (Prior-Session cached per day + causal Composite).
            if (sym, sess_str) not in prior_vp_cache:
                src_vp_df = norm_1m.get(sym, df5)
                src_bm = 1 if sym in norm_1m else 5
                prior_dates = sorted(
                    {d for d in pd.DatetimeIndex(src_vp_df.index).date if d.isoformat() < sess_str}
                )
                if prior_dates:
                    p_d = prior_dates[-1]
                    p_sub = cast(
                        pd.DataFrame,
                        src_vp_df.loc[pd.DatetimeIndex(src_vp_df.index).date == p_d],
                    )
                    prior_vp_cache[(sym, sess_str)] = compute_volume_profile(
                        p_sub,
                        bucket_size=self.config.layer3.vp_bucket_size,
                        value_area_pct=self.config.layer3.vp_value_area_pct,
                        hvn_std_mult=self.config.layer3.vp_hvn_std_mult,
                        lvn_std_mult=self.config.layer3.vp_lvn_std_mult,
                        lvn_percentile=self.config.layer3.vp_lvn_percentile,
                        proportional=self.config.layer3.vp_use_proportional_distribution,
                        bar_minutes=src_bm,
                    )
                else:
                    prior_vp_cache[(sym, sess_str)] = compute_volume_profile(
                        df5.iloc[0:0],
                        bucket_size=self.config.layer3.vp_bucket_size,
                    )

            prior_vp = prior_vp_cache[(sym, sess_str)]
            comp_vp = compute_volume_profile(
                df5,
                bucket_size=self.config.layer3.vp_bucket_size,
                value_area_pct=self.config.layer3.vp_value_area_pct,
                hvn_std_mult=self.config.layer3.vp_hvn_std_mult,
                lvn_std_mult=self.config.layer3.vp_lvn_std_mult,
                lvn_percentile=self.config.layer3.vp_lvn_percentile,
                proportional=self.config.layer3.vp_use_proportional_distribution,
                as_of_et=bar_close_et,
                start_date=anchors_by_sym[sym].macro_high_A.date,
                bar_minutes=5,
            )

            # 80% Rule check on closed 30m bars today.
            today_df = cast(
                pd.DataFrame,
                df5.loc[
                    (pd.DatetimeIndex(df5.index).date == bar_ts.date())
                    & (df5.index <= bar_ts)
                    & (pd.DatetimeIndex(df5.index).time >= time(9, 30, 0))
                ],
            )
            eighty_sig = None
            if not today_df.empty and prior_vp.vah > prior_vp.val:
                today_open = float(today_df["open"].iloc[0])
                closed_30m: list[float] = []
                if len(today_df) >= 6:
                    for b_i in range(5, len(today_df), 6):
                        closed_30m.append(float(today_df["close"].iloc[b_i]))
                eighty_sig = evaluate_80_percent_rule(
                    prior_vp.val, prior_vp.vah, today_open, closed_30m
                )

            for sig in signals:
                macro_lvls: list[float] = [anchors_by_sym[sym].climax_low_B.price]
                if liq.pdl is not None:
                    macro_lvls.append(liq.pdl)
                if liq.pdh is not None:
                    macro_lvls.append(liq.pdh)

                struct_lvls: list[float] = list(comp_vp.lvns) + [
                    ctx.intraday_vwap,
                    prior_close + em_1d,
                    prior_close - em_1d,
                ]
                if ctx.avwap_climax_low_B is not None:
                    struct_lvls.append(ctx.avwap_climax_low_B)

                fib_flag = compute_fib_confluence(
                    (spot,),
                    anchors_by_sym[sym],
                    tuple(struct_lvls),
                    enabled=self.config.optional_fib_tiebreaker_enabled,
                    ratios=self.config.layer3.fib_ratios,
                    tolerance_pct=self.config.layer3.fib_confluence_tolerance_pct,
                )

                ladder = build_target_ladder(
                    sig.direction,
                    spot,
                    em_1d,
                    prior_vp,
                    comp_vp,
                    gex_state,
                    eighty_sig,
                    tuple(macro_lvls),
                    fib_confluence_flag=fib_flag,
                    config=self.config.layer3,
                )
                if ladder is None:
                    continue
                if ladder.driver_tag == "INSIDE_HVN" and not self.config.shadow_mode_log_inside_hvn:
                    continue

                plan = select_option_contract(
                    symbol=sym,
                    direction=sig.direction,
                    chain=chain,
                    config=self.config,
                    calendar_gate=cal_gate,
                    vix_value=vix_close,
                    target_t2=ladder.t2,
                )
                if plan is None:
                    continue

                t_gate = evaluate_time_gate(
                    bar_close_et,
                    dte_calendar=plan.dte_calendar,
                    execution_vehicle=self.config.execution_vehicle,
                    is_a_plus_lvn_avwap=(
                        ladder.driver_tag == "AVWAP_LIQ_LVN" and ladder.traverses_lvn
                    ),
                    calendar_gate=cal_gate,
                    config=self.config.risk,
                )
                if not t_gate.entries_allowed:
                    rejected_trades.append(
                        RejectedTradeRecord(
                            symbol=sym,
                            direction="long" if sig.direction == "CALL" else "short",
                            session_date=sess_str,
                            entry_time=bar_close_et,
                            exit_time=bar_close_et,
                            session_rvol=sig.rvol_5m,
                            vwap_dist_atr=0.0,
                            hypothetical_r=0.0,
                            hypothetical_net_pnl=0.0,
                            entry_notional=0.0,
                            reject_reason=t_gate.reason,
                        )
                    )
                    continue

                cb_ok, cb_reason = risk_tracker.can_open_trade(sig.direction)
                if not cb_ok:
                    rejected_trades.append(
                        RejectedTradeRecord(
                            symbol=sym,
                            direction="long" if sig.direction == "CALL" else "short",
                            session_date=sess_str,
                            entry_time=bar_close_et,
                            exit_time=bar_close_et,
                            session_rvol=sig.rvol_5m,
                            vwap_dist_atr=0.0,
                            hypothetical_r=0.0,
                            hypothetical_net_pnl=0.0,
                            entry_notional=0.0,
                            reject_reason=cb_reason,
                        )
                    )
                    continue

                # Anti-chase guard on next 1m bar bounded strictly within timeout window.
                if sym in norm_1m:
                    df1 = norm_1m[sym]
                    timeout_end_et = to_et_timestamp(
                        cast(
                            pd.Timestamp,
                            bar_close_et
                            + pd.Timedelta(seconds=self.config.risk.anti_chase_timeout_seconds),
                        )
                    )
                    next_1m = cast(
                        pd.DataFrame,
                        df1.loc[(df1.index >= bar_close_et) & (df1.index < timeout_end_et)],
                    )
                    if next_1m.empty:
                        cancel = True
                        cancel_reason = (
                            f"ANTI_CHASE_TIMEOUT (no 1m bar within "
                            f"{self.config.risk.anti_chase_timeout_seconds}s)"
                        )
                    else:
                        b1_ts = cast(pd.Timestamp, next_1m.index[0])
                        b1 = next_1m.iloc[0]
                        elapsed_sec = float(
                            (
                                cast(pd.Timestamp, b1_ts + pd.Timedelta(minutes=1)) - bar_close_et
                            ).total_seconds()
                        )
                        cancel, cancel_reason = check_anti_chase_cancel(
                            signal_close=sig.signal_close,
                            bar_1m_high=float(b1["high"]),
                            bar_1m_low=float(b1["low"]),
                            elapsed_seconds=elapsed_sec,
                            config=self.config.risk,
                        )
                    if cancel:
                        rejected_trades.append(
                            RejectedTradeRecord(
                                symbol=sym,
                                direction="long" if sig.direction == "CALL" else "short",
                                session_date=sess_str,
                                entry_time=bar_close_et,
                                exit_time=bar_close_et,
                                session_rvol=sig.rvol_5m,
                                vwap_dist_atr=0.0,
                                hypothetical_r=0.0,
                                hypothetical_net_pnl=0.0,
                                entry_notional=0.0,
                                reject_reason=cancel_reason,
                            )
                        )
                        continue

                sizing = compute_asymmetric_position_size(
                    account_equity=current_equity,
                    direction=sig.direction,
                    gex_regime=gex_state.regime,
                    entry_limit_price=plan.entry_limit_price,
                    config=self.config,
                )
                if not sizing.accepted:
                    rejected_trades.append(
                        RejectedTradeRecord(
                            symbol=sym,
                            direction="long" if sig.direction == "CALL" else "short",
                            session_date=sess_str,
                            entry_time=bar_close_et,
                            exit_time=bar_close_et,
                            session_rvol=sig.rvol_5m,
                            vwap_dist_atr=0.0,
                            hypothetical_r=0.0,
                            hypothetical_net_pnl=0.0,
                            entry_notional=0.0,
                            reject_reason=sizing.reason,
                        )
                    )
                    continue

                trade_seq += 1
                trade_id = f"{bar_close_et:%Y%m%d}-{sym}-{trade_seq:03d}"
                right: OptionRight = "P" if sig.direction == "PUT" else "C"
                pos = OpenOptionPosition(
                    trade_id=trade_id,
                    symbol=sym,
                    vehicle=plan.execution_symbol,
                    direction=sig.direction,
                    entry_timestamp_et=bar_close_et,
                    dte_at_entry=plan.dte_calendar,
                    right=right,
                    long_strike=plan.position_spec.long_strike,
                    short_strike=plan.position_spec.short_strike,
                    expiration=plan.position_spec.expiration,
                    entry_fill_price=plan.entry_limit_price,
                    initial_contracts=sizing.contracts,
                    remaining_contracts=sizing.contracts,
                    chart_invalidation_level=sig.chart_invalidation_level,
                    t1_price=ladder.t1,
                    t2_price=ladder.t2,
                )
                legs_mult = 2 if plan.position_spec.short_strike is not None else 1
                entry_comm = (
                    float(sizing.contracts * legs_mult) * self.config.risk.commission_per_contract
                )
                active_positions[sym] = _ActiveExecutionState(
                    position=pos,
                    signal=sig,
                    ladder=ladder,
                    gex_state=gex_state,
                    vix_entry=vix_close if vix_close is not None else 20.0,
                    tick_at_entry=tick_close if tick_close is not None else 0.0,
                    em_1d_dollars=em_1d,
                    entry_iv=plan.position_spec.entry_iv,
                    entry_delta=plan.position_spec.entry_delta,
                    risk_budget_usd=sizing.max_debit_usd,
                    spot_entry=spot,
                    total_commission_usd=entry_comm,
                )
                peak_concurrent = max(peak_concurrent, len(active_positions))
                break

        # Flatten any open position remaining at the end of replay.
        for sym, act in list(active_positions.items()):
            df5 = norm_5m[sym]
            last_ts = to_et_timestamp(cast(pd.Timestamp, df5.index[-1] + pd.Timedelta(minutes=5)))
            last_spot = float(df5["close"].iloc[-1])
            sess_str = df5.index[-1].date().isoformat()
            raw_hv_end = hv_by_sym[sym].get(sess_str)
            causal_iv = (
                float(raw_hv_end) if raw_hv_end is not None and pd.notna(raw_hv_end) else 0.25
            )
            if not math.isfinite(causal_iv) or causal_iv <= 0.0:
                causal_iv = 0.25
            if _is_position_expired(act.position, last_ts):
                exit_px = _compute_expiration_intrinsic(act.position, last_spot)
                exit_iv = 0.0
                end_reason = "EXPIRATION_SETTLEMENT"
            else:
                chain = self.chain_port.get_chain(
                    sym, last_ts, last_spot, causal_iv=causal_iv, min_dte=0, max_dte=14
                )
                _, exit_px, exit_iv = self._mark_position_at(
                    act, sym, last_ts, last_spot, causal_iv, chain=chain
                )
                end_reason = "END_OF_BACKTEST"
            t_rec, tel_rec = self._finalize_position(
                act,
                exit_ts_et=last_ts,
                exit_price=exit_px,
                exit_spot=last_spot,
                exit_iv=exit_iv,
                vix_exit=act.vix_entry,
                exit_reason=end_reason,
                is_full_stop=False,
                risk_tracker=risk_tracker,
            )
            accepted_trades.append(t_rec)
            telemetry_records.append(tel_rec)
            current_equity += t_rec.net_pnl
            del active_positions[sym]

        p_cfg = PortfolioConfig(initial_capital=self.config.account_equity)
        portfolio = compute_portfolio_analytics(
            accepted_trades,
            rejected_trades,
            sorted(session_dates_set),
            p_cfg,
            peak_concurrent=peak_concurrent,
        )
        ab_table = build_ab_comparison_table(telemetry_records)
        dir_table = build_direction_audit_table(telemetry_records)
        alert = evaluate_call_efficiency_alert(
            telemetry_records, config=self.config.telemetry
        )
        return InstitutionalBacktestResult(
            portfolio=portfolio,
            telemetry_records=telemetry_records,
            ab_comparison=ab_table,
            direction_audit=dir_table,
            call_efficiency_alert=alert,
            vix_vwap_mode=vix_mode,
        )
