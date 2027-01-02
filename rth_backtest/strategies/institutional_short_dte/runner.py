"""Chronological replay engine for the 3-Layer Institutional Short-DTE Options Strategy."""

from __future__ import annotations

import bisect
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Literal, cast

import numpy as np
import pandas as pd

from rth_backtest._rust_bridge import (
    RustCsrChainStoreProtocol,
    RustShortDteUniverseProtocol,
    ShortDteBreadthInputTuple,
    ShortDteOhlcvInputTuple,
    ShortDteSimOutputTuple,
    ShortDteTickInputTuple,
    ShortDteVixInputTuple,
    build_short_dte_universe_fast,
    get_rust_core,
    is_rust_enabled,
    run_short_dte_simulation_fast,
)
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
    HistoricalChainFileAdapter,
    OptionChainPort,
    OptionChainSnapshot,
    OptionContract,
)
from rth_backtest.options.pricing import (
    OptionRight,
    bs_price,
    calendar_years_to_expiry,
    compute_causal_daily_hv,
    to_et_timestamp,
    trading_session_dte,
    years_to_expiry,
)
from rth_backtest.strategies.institutional_short_dte.config import (
    AnchorPivot,
    DailyTrendBias,
    InstitutionalOptionsConfig,
    SymbolAnchors,
)
from rth_backtest.strategies.institutional_short_dte.profile_and_execution import (
    DriverTag,
    IncrementalVolumeProfile,
    OpenOptionPosition,
    SessionRiskTracker,
    TargetLadder,
    VolumeProfile,
    _effective_entry_structure,
    build_target_ladder,
    check_anti_chase_cancel,
    compute_asymmetric_position_size,
    compute_fib_confluence,
    compute_volume_profile,
    compute_volume_profile_from_arrays,
    evaluate_80_percent_rule,
    evaluate_free_spread_runner_lock,
    evaluate_profit_scaling,
    evaluate_three_layer_stops,
    evaluate_time_gate,
    merge_incremental_volume_profiles,
    rth_minutes_between,
    select_option_contract_with_reason,
)
from rth_backtest.strategies.institutional_short_dte.regime import (
    CalendarGateState,
    GexRegimeState,
    build_rust_calendar_gate_index,
    compute_causal_daily_trend_regime,
    compute_chain_iv_term_ratio,
    compute_expected_move_envelopes,
    compute_gex_profile,
    evaluate_calendar_gates,
)
from rth_backtest.strategies.institutional_short_dte.signals import (
    ClosedBarContext,
    SessionLiquidityLevels,
    SetupSignal,
    SetupStateMachine,
    TradeDirection,
    UnfilledGapZone,
    compute_causal_vpa_5m_features,
    compute_intraday_vwap_bands,
    compute_multi_anchor_avwaps,
    compute_rolling_multi_anchor_avwaps,
    compute_rvol_5m,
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

_ORIG_COMPUTE_VOLUME_PROFILE = compute_volume_profile
_ORIG_COMPUTE_VOLUME_PROFILE_FROM_ARRAYS = compute_volume_profile_from_arrays
_ORIG_SELECT_OPTION_CONTRACT_WITH_REASON = select_option_contract_with_reason
_ORIG_COMPUTE_ASYMMETRIC_POSITION_SIZE = compute_asymmetric_position_size
_ORIG_EVALUATE_THREE_LAYER_STOPS = evaluate_three_layer_stops
_ORIG_EVALUATE_PROFIT_SCALING = evaluate_profit_scaling
_ORIG_EVALUATE_FREE_SPREAD_RUNNER_LOCK = evaluate_free_spread_runner_lock
_ORIG_EVALUATE_TIME_GATE = evaluate_time_gate
_ORIG_CHECK_ANTI_CHASE_CANCEL = check_anti_chase_cancel
_ORIG_BUILD_TARGET_LADDER = build_target_ladder
_ORIG_COMPUTE_CAUSAL_DAILY_TREND_REGIME = compute_causal_daily_trend_regime
_ORIG_COMPUTE_GEX_PROFILE = compute_gex_profile
_ORIG_EVALUATE_CALENDAR_GATES = evaluate_calendar_gates
_ORIG_SETUP_STATE_MACHINE = SetupStateMachine
_ORIG_SETUP_STATE_MACHINE_EVALUATE_BAR = SetupStateMachine.evaluate_bar
_ORIG_SESSION_RISK_TRACKER = SessionRiskTracker
_ORIG_SESSION_RISK_TRACKER_RECORD_CLOSE = SessionRiskTracker.record_trade_close
_ORIG_SESSION_RISK_TRACKER_CAN_OPEN = SessionRiskTracker.can_open_trade

_FAST_PORT_METHODS: tuple[str, ...] = (
    "mark_position_fast",
    "mark_position_1m_window_fast",
    "compute_gex_fast",
    "compute_iv_term_ratio_fast",
    "select_option_contract_fast",
    "extract_em_inputs_fast",
    "find_runner_lock_short_fast",
)
_ORIG_HIST_FAST: dict[str, object] = {
    name: getattr(HistoricalChainFileAdapter, name) for name in _FAST_PORT_METHODS
}
_ORIG_SYNTH_FAST: dict[str, object] = {
    name: getattr(CausalSyntheticChainAdapter, name) for name in _FAST_PORT_METHODS
}


def _any_runner_hook_monkeypatched() -> bool:
    return (
        compute_volume_profile is not _ORIG_COMPUTE_VOLUME_PROFILE
        or compute_volume_profile_from_arrays is not _ORIG_COMPUTE_VOLUME_PROFILE_FROM_ARRAYS
        or select_option_contract_with_reason is not _ORIG_SELECT_OPTION_CONTRACT_WITH_REASON
        or compute_asymmetric_position_size is not _ORIG_COMPUTE_ASYMMETRIC_POSITION_SIZE
        or evaluate_three_layer_stops is not _ORIG_EVALUATE_THREE_LAYER_STOPS
        or evaluate_profit_scaling is not _ORIG_EVALUATE_PROFIT_SCALING
        or evaluate_free_spread_runner_lock is not _ORIG_EVALUATE_FREE_SPREAD_RUNNER_LOCK
        or evaluate_time_gate is not _ORIG_EVALUATE_TIME_GATE
        or check_anti_chase_cancel is not _ORIG_CHECK_ANTI_CHASE_CANCEL
        or build_target_ladder is not _ORIG_BUILD_TARGET_LADDER
        or compute_causal_daily_trend_regime is not _ORIG_COMPUTE_CAUSAL_DAILY_TREND_REGIME
        or compute_gex_profile is not _ORIG_COMPUTE_GEX_PROFILE
        or evaluate_calendar_gates is not _ORIG_EVALUATE_CALENDAR_GATES
        or SetupStateMachine is not _ORIG_SETUP_STATE_MACHINE
        or SetupStateMachine.evaluate_bar is not _ORIG_SETUP_STATE_MACHINE_EVALUATE_BAR
        or SessionRiskTracker is not _ORIG_SESSION_RISK_TRACKER
        or SessionRiskTracker.record_trade_close is not _ORIG_SESSION_RISK_TRACKER_RECORD_CLOSE
        or SessionRiskTracker.can_open_trade is not _ORIG_SESSION_RISK_TRACKER_CAN_OPEN
    )


def can_use_rust_short_dte_kernel(
    chain_port: OptionChainPort | None,
    symbols_to_check: Iterable[str],
) -> bool:
    """Return True iff the full Rust short-DTE kernel can execute without bypassing spies."""
    if not is_rust_enabled() or _any_runner_hook_monkeypatched():
        return False
    if chain_port is None:
        return True
    if isinstance(chain_port, HistoricalChainFileAdapter):
        for name, orig in _ORIG_HIST_FAST.items():
            if name in chain_port.__dict__ or getattr(type(chain_port), name, None) is not orig:
                return False
        for sym in symbols_to_check:
            sym_u = sym.strip().upper()
            if not sym_u:
                continue
            col_store = chain_port._get_store(sym_u)
            if len(col_store.ts_ns) > 0:
                rs = col_store._get_rust_store()
                if rs is None or not rs.has_delta():
                    return False
        return True
    if isinstance(chain_port, CausalSyntheticChainAdapter):
        for name, orig in _ORIG_SYNTH_FAST.items():
            if name in chain_port.__dict__ or getattr(type(chain_port), name, None) is not orig:
                return False
        return chain_port._get_rust_gen() is not None
    return False


def _date_to_ymd(d: date) -> int:
    return d.year * 10000 + d.month * 100 + d.day


def _df_to_rust_ohlcv_tuple(sym: str, df_et: pd.DataFrame) -> ShortDteOhlcvInputTuple:
    idx = pd.DatetimeIndex(df_et.index)
    ts_ns = np.ascontiguousarray(_to_utc_ns_array(idx), dtype=np.int64)
    date_ymd = np.ascontiguousarray(
        (idx.year * 10000 + idx.month * 100 + idx.day).to_numpy(dtype=np.int32),
        dtype=np.int32,
    )
    opens = np.ascontiguousarray(df_et["open"].to_numpy(dtype=np.float64), dtype=np.float64)
    highs = np.ascontiguousarray(df_et["high"].to_numpy(dtype=np.float64), dtype=np.float64)
    lows = np.ascontiguousarray(df_et["low"].to_numpy(dtype=np.float64), dtype=np.float64)
    closes = np.ascontiguousarray(df_et["close"].to_numpy(dtype=np.float64), dtype=np.float64)
    vols = (
        np.ascontiguousarray(df_et["volume"].to_numpy(dtype=np.float64), dtype=np.float64)
        if "volume" in df_et.columns
        else np.zeros(len(df_et), dtype=np.float64)
    )
    return (sym.strip().upper(), ts_ns, date_ymd, opens, highs, lows, closes, vols)


def _df_to_rust_vix_tuple(df_et: pd.DataFrame) -> ShortDteVixInputTuple:
    idx = pd.DatetimeIndex(df_et.index)
    ts_ns = np.ascontiguousarray(_to_utc_ns_array(idx), dtype=np.int64)
    date_ymd = np.ascontiguousarray(
        (idx.year * 10000 + idx.month * 100 + idx.day).to_numpy(dtype=np.int32),
        dtype=np.int32,
    )
    opens = np.ascontiguousarray(df_et["open"].to_numpy(dtype=np.float64), dtype=np.float64)
    highs = np.ascontiguousarray(df_et["high"].to_numpy(dtype=np.float64), dtype=np.float64)
    lows = np.ascontiguousarray(df_et["low"].to_numpy(dtype=np.float64), dtype=np.float64)
    closes = np.ascontiguousarray(df_et["close"].to_numpy(dtype=np.float64), dtype=np.float64)
    has_volume_col = "volume" in df_et.columns
    vols = (
        np.ascontiguousarray(df_et["volume"].to_numpy(dtype=np.float64), dtype=np.float64)
        if has_volume_col
        else np.zeros(len(df_et), dtype=np.float64)
    )
    return (ts_ns, date_ymd, opens, highs, lows, closes, vols, has_volume_col)


def _df_to_rust_tick_tuple(df_et: pd.DataFrame) -> ShortDteTickInputTuple:
    idx = pd.DatetimeIndex(df_et.index)
    ts_ns = np.ascontiguousarray(_to_utc_ns_array(idx), dtype=np.int64)
    date_ymd = np.ascontiguousarray(
        (idx.year * 10000 + idx.month * 100 + idx.day).to_numpy(dtype=np.int32),
        dtype=np.int32,
    )
    closes = np.ascontiguousarray(df_et["close"].to_numpy(dtype=np.float64), dtype=np.float64)
    return (ts_ns, date_ymd, closes)


def _df_to_rust_breadth_tuple(df_et: pd.DataFrame) -> ShortDteBreadthInputTuple:
    _, ts_ns, date_ymd, opens, highs, lows, closes, vols = _df_to_rust_ohlcv_tuple(
        "BREADTH", df_et
    )
    return (ts_ns, date_ymd, opens, highs, lows, closes, vols)


def _serialize_config_for_rust(cfg: InstitutionalOptionsConfig) -> str:
    """Validate config invariants (including post-mutation and NaN/Inf) and serialize to JSON."""
    cfg.__post_init__()
    cfg.layer1.__post_init__()
    cfg.layer2.__post_init__()
    cfg.layer3.__post_init__()
    for tier in cfg.layer3.contract_tiers.values():
        tier.__post_init__()
    cfg.risk.__post_init__()
    return json.dumps(cfg.to_dict(), allow_nan=False)


def _build_rust_short_dte_universe(
    norm_5m: Mapping[str, pd.DataFrame],
    norm_1m: Mapping[str, pd.DataFrame] | None,
    vix_df: pd.DataFrame | None,
    tick_df: pd.DataFrame | None,
    breadth_df: pd.DataFrame | None,
    chain_port: OptionChainPort | None,
    chain_symbols: Iterable[str],
) -> RustShortDteUniverseProtocol | None:
    symbols_5m = [_df_to_rust_ohlcv_tuple(sym, df) for sym, df in norm_5m.items() if not df.empty]
    symbols_1m = [
        _df_to_rust_ohlcv_tuple(sym, df) for sym, df in (norm_1m or {}).items() if not df.empty
    ]
    vix_tup = (
        _df_to_rust_vix_tuple(vix_df) if vix_df is not None and not vix_df.empty else None
    )
    tick_tup = (
        _df_to_rust_tick_tuple(tick_df) if tick_df is not None and not tick_df.empty else None
    )
    breadth_tup = (
        _df_to_rust_breadth_tuple(breadth_df)
        if breadth_df is not None and not breadth_df.empty
        else None
    )

    if isinstance(chain_port, HistoricalChainFileAdapter):
        uniq_syms = list(
            dict.fromkeys(
                [
                    *(s.strip().upper() for s in chain_symbols if s and s.strip()),
                    *(s.strip().upper() for s in norm_5m if s and s.strip()),
                ]
            )
        )
        historical_chains: list[tuple[str, RustCsrChainStoreProtocol | None]] = []
        for sym in uniq_syms:
            col_store = chain_port._get_store(sym)
            if len(col_store.ts_ns) > 0:
                rs = col_store._get_rust_store()
                if rs is None or not rs.has_delta():
                    return None
                historical_chains.append((sym, rs))
            else:
                historical_chains.append((sym, None))
        return build_short_dte_universe_fast(
            symbols_5m,
            symbols_1m,
            vix_5m=vix_tup,
            tick_1m=tick_tup,
            breadth_5m=breadth_tup,
            chain_mode="historical",
            historical_chains=historical_chains,
            hist_max_staleness_minutes=chain_port.max_staleness_minutes,
            hist_min_valid_quote_ratio=chain_port.min_valid_quote_ratio,
            hist_same_session_only=chain_port.same_session_only,
        )
    if isinstance(chain_port, CausalSyntheticChainAdapter):
        gen = chain_port._get_rust_gen()
        if gen is None:
            return None
        return build_short_dte_universe_fast(
            symbols_5m,
            symbols_1m,
            vix_5m=vix_tup,
            tick_1m=tick_tup,
            breadth_5m=breadth_tup,
            chain_mode="synthetic",
            synthetic_chain=gen,
        )
    if chain_port is None:
        return build_short_dte_universe_fast(
            symbols_5m,
            symbols_1m,
            vix_5m=vix_tup,
            tick_1m=tick_tup,
            breadth_5m=breadth_tup,
            chain_mode="config_synthetic",
        )
    return None


def reconstruct_short_dte_result_from_rust(
    sim_out: ShortDteSimOutputTuple,
    config: InstitutionalOptionsConfig,
) -> InstitutionalBacktestResult:
    """Reconstruct ``InstitutionalBacktestResult`` from raw Rust simulation output tuples."""
    (
        raw_trades,
        raw_rejections,
        raw_telemetry,
        _daily_equity,
        session_date_ords,
        peak_concurrent,
        vix_vwap_mode,
    ) = sim_out
    ns_to_ts: dict[int, pd.Timestamp] = {}

    def _ns_to_et(ns: int) -> pd.Timestamp:
        ts = ns_to_ts.get(ns)
        if ts is None:
            ts = cast(pd.Timestamp, pd.Timestamp(int(ns), unit="ns", tz="UTC").tz_convert(ET_TZ))
            ns_to_ts[ns] = ts
        return ts

    accepted_trades: list[TradeRecord] = [
        TradeRecord(
            symbol=r[0],
            direction=cast(Literal["long", "short"], r[1]),
            session_date=r[2],
            trigger_time=_ns_to_et(r[3]),
            entry_time=_ns_to_et(r[4]),
            exit_time=_ns_to_et(r[5]),
            entry_price=r[6],
            entry_fill_price=r[7],
            stop_price=r[8],
            risk_per_share=r[9],
            atr14=r[10],
            session_rvol=r[11],
            bar_rvol=r[12],
            vwap_dist_atr=r[13],
            disp_atr=r[14],
            shares=r[15],
            risk_shares=r[16],
            max_vol_shares=r[17],
            volume_capped=r[18],
            planned_dollar_risk=r[19],
            actual_dollar_risk=r[20],
            gross_pnl=r[21],
            commission=r[22],
            net_pnl=r[23],
            r_multiple=r[24],
            mfe_r=r[25],
            mae_r=r[26],
            bars_held=r[27],
            scale1_hit=r[28],
            scale2_hit=r[29],
            exit_reason=r[30],
            entry_notional=r[31],
            instrument=r[32],
            option_structure=r[33],
            contracts=r[34],
            dte=r[35],
            entry_iv=r[36],
            entry_delta=r[37],
            long_strike=r[38],
            short_strike=r[39],
            entry_credit_debit=r[40],
            max_risk=r[41],
        )
        for r in raw_trades
    ]
    rejected_trades: list[RejectedTradeRecord] = [
        RejectedTradeRecord(
            symbol=r[0],
            direction=cast(Literal["long", "short"], r[1]),
            session_date=r[2],
            entry_time=_ns_to_et(r[3]),
            exit_time=_ns_to_et(r[4]),
            session_rvol=r[5],
            vwap_dist_atr=r[6],
            hypothetical_r=r[7],
            hypothetical_net_pnl=r[8],
            entry_notional=r[9],
            reject_reason=r[10],
        )
        for r in raw_rejections
    ]
    telemetry_records: list[TradeTelemetryRecord] = [
        TradeTelemetryRecord(
            trade_id=r[0],
            symbol=r[1],
            vehicle=r[2],
            direction=cast(TradeDirection, r[3]),
            setup_type=r[4],
            driver_tag=cast(DriverTag, r[5]),
            fib_confluence_flag=r[6],
            gex_regime=r[7],
            dte_at_entry=r[8],
            entry_timestamp_et=r[9],
            exit_timestamp_et=r[10],
            spot_entry=r[11],
            spot_exit=r[12],
            vix_entry=r[13],
            vix_exit=r[14],
            tick_at_entry=r[15],
            rvol_5m_at_entry=r[16],
            em_1d_dollars=r[17],
            target_t1_em_multiple=r[18],
            entry_delta=r[19],
            entry_iv=r[20],
            exit_iv=r[21],
            entry_fill_mid=r[22],
            weighted_exit_mid=r[23],
            contracts=r[24],
            realized_pnl_usd=r[25],
            realized_pnl_pct=r[26],
            risk_budget_usd=r[27],
            r_multiple=r[28],
            time_to_t1_minutes=r[29],
            mae_pct=r[30],
            mfe_pct=r[31],
            exit_reason=r[32],
            vega_theta_efficiency=r[33],
        )
        for r in raw_telemetry
    ]
    session_dates = [date.fromordinal(o).isoformat() for o in sorted(set(session_date_ords))]
    p_cfg = PortfolioConfig(initial_capital=config.account_equity)
    portfolio = compute_portfolio_analytics(
        accepted_trades,
        rejected_trades,
        session_dates,
        p_cfg,
        peak_concurrent=peak_concurrent,
    )
    return InstitutionalBacktestResult(
        portfolio=portfolio,
        telemetry_records=telemetry_records,
        ab_comparison=build_ab_comparison_table(telemetry_records),
        direction_audit=build_direction_audit_table(telemetry_records),
        call_efficiency_alert=evaluate_call_efficiency_alert(
            telemetry_records, config=config.telemetry
        ),
        vix_vwap_mode=vix_vwap_mode,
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
    last_valid_iv: float = 0.25
    last_valid_short_iv: float = 0.25
    last_valid_iv_date: date = date(1970, 1, 1)
    last_valid_half_spread: float = 0.01
    max_risk_per_contract_usd: float = 0.0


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


def _to_utc_ns_array(idx: pd.DatetimeIndex) -> np.ndarray:
    """Extract sorted int64 nanosecond epoch timestamps regardless of index unit."""
    return np.asarray(idx.as_unit("ns").asi8, dtype=np.int64)


def _ts_to_ns(ts: pd.Timestamp) -> int:
    """Convert an ET/UTC Timestamp to int64 nanoseconds regardless of unit."""
    return int(ts.as_unit("ns").value)


def _truncate_df_end_date(df: pd.DataFrame, end_dt: date | None) -> pd.DataFrame:
    """Drop all bars strictly after ``end_dt`` (ET calendar date) for zero-lookahead truncation."""
    if end_dt is None or df.empty:
        return df
    next_day = end_dt + timedelta(days=1)
    end_exclusive_et = cast(
        pd.Timestamp, pd.Timestamp(f"{next_day.isoformat()} 00:00:00", tz=ET_TZ)
    )
    return cast(pd.DataFrame, df.loc[pd.DatetimeIndex(df.index) < end_exclusive_et].copy())


@dataclass(frozen=True)
class _SessionLiquidityInvariant:
    session_date: date
    session_date_str: str
    pdh: float | None
    pdl: float | None
    pdc: float | None
    onh: float | None
    onl: float | None
    orh_15: float | None
    orl_15: float | None
    or_mid: float | None
    ibh_60: float | None
    ibl_60: float | None
    session_open: float | None
    gap_low: float | None
    gap_high: float | None
    gap_pct: float | None
    gap_direction: Literal["UP", "DOWN"] | None


def _preindex_session_liquidity(
    df5: pd.DataFrame,
    *,
    gap_min_pct: float,
) -> dict[date, _SessionLiquidityInvariant]:
    """Precompute causal per-session liquidity invariants without future leakage."""
    if df5.empty:
        return {}
    et_idx = pd.DatetimeIndex(df5.index)
    ts_ns = _to_utc_ns_array(et_idx)
    opens = df5["open"].to_numpy(dtype=float)
    highs = df5["high"].to_numpy(dtype=float)
    lows = df5["low"].to_numpy(dtype=float)
    closes = df5["close"].to_numpy(dtype=float)

    core = get_rust_core()
    if core is not None:
        raw_rows = core.preindex_session_liquidity_fast(
            np.ascontiguousarray(ts_ns, dtype=np.int64),
            np.ascontiguousarray(opens, dtype=np.float64),
            np.ascontiguousarray(highs, dtype=np.float64),
            np.ascontiguousarray(lows, dtype=np.float64),
            np.ascontiguousarray(closes, dtype=np.float64),
            float(gap_min_pct),
        )
        out_rs: dict[date, _SessionLiquidityInvariant] = {}
        for row in raw_rows:
            s_ord = row[0]
            d_cur = date.fromordinal(s_ord)
            gap_dir_code = row[15]
            gap_dir_rs: Literal["UP", "DOWN"] | None = (
                "UP" if gap_dir_code == 1 else ("DOWN" if gap_dir_code == -1 else None)
            )
            out_rs[d_cur] = _SessionLiquidityInvariant(
                session_date=d_cur,
                session_date_str=d_cur.isoformat(),
                pdh=row[1],
                pdl=row[2],
                pdc=row[3],
                onh=row[4],
                onl=row[5],
                orh_15=row[6],
                orl_15=row[7],
                or_mid=row[8],
                ibh_60=row[9],
                ibl_60=row[10],
                session_open=row[11],
                gap_low=row[12],
                gap_high=row[13],
                gap_pct=row[14],
                gap_direction=gap_dir_rs,
            )
        return out_rs

    dates = et_idx.date
    times = et_idx.time

    rth_start = time(9, 30, 0)
    rth_end = time(16, 0, 0)
    orb_end = time(9, 45, 0)
    ib_end = time(10, 30, 0)

    rth_dates: list[date] = []
    rth_open_first: dict[date, float] = {}
    rth_high_max: dict[date, float] = {}
    rth_low_min: dict[date, float] = {}
    rth_close_last: dict[date, float] = {}
    orb_high_max: dict[date, float] = {}
    orb_low_min: dict[date, float] = {}
    ib_high_max: dict[date, float] = {}
    ib_low_min: dict[date, float] = {}

    def _nan_max(a: float, b: float) -> float:
        return math.nan if (math.isnan(a) or math.isnan(b)) else (a if a >= b else b)

    def _nan_min(a: float, b: float) -> float:
        return math.nan if (math.isnan(a) or math.isnan(b)) else (a if a <= b else b)

    for i in range(len(df5)):
        t_i = times[i]
        if not (rth_start <= t_i < rth_end):
            continue
        d_i = dates[i]
        hi = float(highs[i])
        lo = float(lows[i])
        cl = float(closes[i])
        op = float(opens[i])
        if d_i not in rth_open_first:
            rth_dates.append(d_i)
            rth_open_first[d_i] = op
            rth_high_max[d_i] = hi
            rth_low_min[d_i] = lo
        else:
            rth_high_max[d_i] = _nan_max(rth_high_max[d_i], hi)
            rth_low_min[d_i] = _nan_min(rth_low_min[d_i], lo)
        rth_close_last[d_i] = cl

        if t_i < orb_end:
            if d_i not in orb_high_max:
                orb_high_max[d_i] = hi
                orb_low_min[d_i] = lo
            else:
                orb_high_max[d_i] = _nan_max(orb_high_max[d_i], hi)
                orb_low_min[d_i] = _nan_min(orb_low_min[d_i], lo)

        if t_i < ib_end:
            if d_i not in ib_high_max:
                ib_high_max[d_i] = hi
                ib_low_min[d_i] = lo
            else:
                ib_high_max[d_i] = _nan_max(ib_high_max[d_i], hi)
                ib_low_min[d_i] = _nan_min(ib_low_min[d_i], lo)

    out: dict[date, _SessionLiquidityInvariant] = {}
    for k, d_cur in enumerate(rth_dates):
        prior_date = rth_dates[k - 1] if k > 0 else None
        if prior_date is not None:
            pdh: float | None = rth_high_max[prior_date]
            pdl: float | None = rth_low_min[prior_date]
            pdc: float | None = rth_close_last[prior_date]
        else:
            pdh = None
            pdl = None
            pdc = None

        overnight_start_date = (
            prior_date if prior_date is not None else (d_cur - timedelta(days=1))
        )
        on_start_ns = _ts_to_ns(
            to_et_timestamp(datetime.combine(overnight_start_date, time(18, 0, 0)))
        )
        on_end_ns = _ts_to_ns(to_et_timestamp(datetime.combine(d_cur, time(9, 29, 59))))
        on_lo_i = int(np.searchsorted(ts_ns, on_start_ns, side="left"))
        on_hi_i = int(np.searchsorted(ts_ns, on_end_ns, side="right"))
        if on_lo_i < on_hi_i:
            onh: float | None = float(np.max(highs[on_lo_i:on_hi_i]))
            onl: float | None = float(np.min(lows[on_lo_i:on_hi_i]))
        else:
            onh = None
            onl = None

        if d_cur in orb_high_max:
            orh_15: float | None = orb_high_max[d_cur]
            orl_15: float | None = orb_low_min[d_cur]
            or_mid: float | None = 0.5 * (orh_15 + orl_15)
        else:
            orh_15 = None
            orl_15 = None
            or_mid = None

        if d_cur in ib_high_max:
            ibh_60: float | None = ib_high_max[d_cur]
            ibl_60: float | None = ib_low_min[d_cur]
        else:
            ibh_60 = None
            ibl_60 = None

        sess_open = rth_open_first[d_cur]
        gap_low: float | None = None
        gap_high: float | None = None
        gap_pct: float | None = None
        gap_dir: Literal["UP", "DOWN"] | None = None
        if pdc is not None and pdc > 0.0:
            g_pct = (sess_open - pdc) / pdc
            if abs(g_pct) >= gap_min_pct:
                gap_dir = "UP" if g_pct > 0.0 else "DOWN"
                gap_pct = g_pct
                gap_low = min(pdc, sess_open)
                gap_high = max(pdc, sess_open)

        out[d_cur] = _SessionLiquidityInvariant(
            session_date=d_cur,
            session_date_str=d_cur.isoformat(),
            pdh=pdh,
            pdl=pdl,
            pdc=pdc,
            onh=onh,
            onl=onl,
            orh_15=orh_15,
            orl_15=orl_15,
            or_mid=or_mid,
            ibh_60=ibh_60,
            ibl_60=ibl_60,
            session_open=sess_open,
            gap_low=gap_low,
            gap_high=gap_high,
            gap_pct=gap_pct,
            gap_direction=gap_dir,
        )
    return out


def _build_causal_liquidity(
    inv: _SessionLiquidityInvariant,
    bar_close_et: pd.Timestamp,
    *,
    today_min_low: float,
    today_max_high: float,
) -> SessionLiquidityLevels:
    """Materialize causal ``SessionLiquidityLevels`` as of ``bar_close_et``."""
    cur_time = bar_close_et.time()
    orb_unlocked = cur_time >= time(9, 45, 0)
    ib_unlocked = cur_time >= time(10, 30, 0)
    gap_zones: tuple[UnfilledGapZone, ...] = ()
    if (
        inv.pdc is not None
        and inv.session_open is not None
        and inv.gap_low is not None
        and inv.gap_high is not None
        and inv.gap_pct is not None
        and inv.gap_direction is not None
    ):
        filled = (
            bool(today_min_low <= inv.pdc)
            if inv.gap_direction == "UP"
            else bool(today_max_high >= inv.pdc)
        )
        gap_zones = (
            UnfilledGapZone(
                session_date=inv.session_date_str,
                prior_close=inv.pdc,
                session_open=inv.session_open,
                gap_low=inv.gap_low,
                gap_high=inv.gap_high,
                gap_pct=inv.gap_pct,
                direction=inv.gap_direction,
                filled=filled,
            ),
        )
    return SessionLiquidityLevels(
        as_of_et=bar_close_et,
        session_date=inv.session_date_str,
        pdh=inv.pdh,
        pdl=inv.pdl,
        pdc=inv.pdc,
        onh=inv.onh,
        onl=inv.onl,
        orh_15=inv.orh_15 if orb_unlocked else None,
        orl_15=inv.orl_15 if orb_unlocked else None,
        or_mid=inv.or_mid if orb_unlocked else None,
        ibh_60=inv.ibh_60 if ib_unlocked else None,
        ibl_60=inv.ibl_60 if ib_unlocked else None,
        unfilled_gap_zones=gap_zones,
    )


def _index_date_slices(df: pd.DataFrame) -> tuple[list[date], dict[date, tuple[int, int]]]:
    """Index sorted unique dates to half-open row-slice bounds ``(start, end)``."""
    if df.empty:
        return [], {}
    core = get_rust_core()
    if core is not None:
        ts_ns = np.ascontiguousarray(_to_utc_ns_array(pd.DatetimeIndex(df.index)), dtype=np.int64)
        ords, _secs, _is_rth = core.extract_et_bar_fields(ts_ns)
        unique_dates: list[date] = []
        bounds: dict[date, tuple[int, int]] = {}
        cur_ord: int | None = None
        cur_d: date | None = None
        start_i = 0
        for i, o_i in enumerate(ords):
            if o_i != cur_ord:
                if cur_d is not None:
                    bounds[cur_d] = (start_i, i)
                cur_ord = o_i
                cur_d = date.fromordinal(o_i)
                unique_dates.append(cur_d)
                start_i = i
        if cur_d is not None:
            bounds[cur_d] = (start_i, len(ords))
        return unique_dates, bounds

    dates = pd.DatetimeIndex(df.index).date
    unique_dates = []
    bounds = {}
    cur_d = None
    start_i = 0
    for i, d_i in enumerate(dates):
        if d_i != cur_d:
            if cur_d is not None:
                bounds[cur_d] = (start_i, i)
            cur_d = d_i
            unique_dates.append(d_i)
            start_i = i
    if cur_d is not None:
        bounds[cur_d] = (start_i, len(dates))
    return unique_dates, bounds


def _safe_rvol(val: float) -> float:
    """Sanitize non-finite RVOL values to 0.0 for NOT NULL SQLite/CSV telemetry."""
    return float(val) if math.isfinite(val) else 0.0


def _same_session_nbar_return(
    closes: np.ndarray,
    dates: list[date],
    is_rth: np.ndarray,
    idx: int,
    bar_date: date,
    lookback_bars: int,
    session_open: float | None,
) -> float | None:
    """Compute strictly causal same-session N-bar return (or vs session open)."""
    if idx < 0 or dates[idx] != bar_date or not bool(is_rth[idx]):
        return None
    cur_close = float(closes[idx])
    if not math.isfinite(cur_close):
        return None
    base: float | None
    if (
        idx >= lookback_bars
        and dates[idx - lookback_bars] == bar_date
        and bool(is_rth[idx - lookback_bars])
    ):
        base = float(closes[idx - lookback_bars])
    else:
        base = session_open
    if base is None or not math.isfinite(base) or base <= 0.0:
        return None
    return float((cur_close - base) / base)


@dataclass
class _Symbol5mArrays:
    ts_ns: np.ndarray
    dates: list[date]
    is_rth: np.ndarray
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    volumes: np.ndarray
    intraday_vwap: np.ndarray
    vwap_p1: np.ndarray
    vwap_m1: np.ndarray
    vwap_p2: np.ndarray
    vwap_m2: np.ndarray
    avwap_a: np.ndarray
    avwap_b: np.ndarray
    avwap_c: np.ndarray
    rvol: np.ndarray
    liq_by_date: dict[date, _SessionLiquidityInvariant]
    anchor_start_date: date
    comp_vp: IncrementalVolumeProfile
    vp_source_df: pd.DataFrame
    vp_bar_minutes: int
    vp_dates: list[date]
    vp_bounds: dict[date, tuple[int, int]]
    vpa_spread_ratio: np.ndarray
    vpa_clv: np.ndarray
    vpa_upper_wick: np.ndarray
    vpa_lower_wick: np.ndarray
    vpa_prev_rvol: np.ndarray
    vpa_prev2_rvol: np.ndarray
    vp_highs: np.ndarray
    vp_lows: np.ndarray
    vp_closes: np.ndarray
    vp_vols: np.ndarray
    vp_session_profiles: dict[date, IncrementalVolumeProfile] = field(default_factory=dict)
    climax_low_b_arr: np.ndarray | None = None


@dataclass
class _Symbol1mArrays:
    ts_ns: np.ndarray
    close_ts_ns: np.ndarray
    close_ts_et: list[pd.Timestamp]
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    volumes: np.ndarray
    valid_vp_ohlc: np.ndarray


def _is_valid_vp_ohlc(hi: float, lo: float, cl: float) -> bool:
    """Return True when bar OHLC is finite, ordered, and has a finite typical price."""
    return (
        math.isfinite(hi)
        and math.isfinite(lo)
        and math.isfinite(cl)
        and hi >= lo
        and math.isfinite((hi + lo + cl) / 3.0)
    )


def _valid_vp_ohlc_mask(
    highs: np.ndarray, lows: np.ndarray, closes: np.ndarray
) -> np.ndarray:
    """Vectorized validity mask matching ``_is_valid_vp_ohlc`` for float64 arrays."""
    with np.errstate(over="ignore", invalid="ignore"):
        tp = (highs + lows + closes) / 3.0
    return (
        np.isfinite(highs)
        & np.isfinite(lows)
        & np.isfinite(closes)
        & (highs >= lows)
        & np.isfinite(tp)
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
    if pos.entry_structure == "credit_spread":
        width = abs(pos.short_strike - pos.long_strike)
        return float(min(width, max(0.0, short_int - long_int)))
    return float(max(0.0, long_int - short_int))


def _has_valid_contract_quote(contract: OptionContract | None) -> bool:
    """Return True iff ``contract`` carries finite, non-zero-ask quotes."""
    if contract is None:
        return False
    if not (
        math.isfinite(contract.bid)
        and math.isfinite(contract.ask)
        and math.isfinite(contract.mid)
    ):
        return False
    if contract.bid < 0.0 or contract.ask <= 0.0 or contract.mid <= 0.0:
        return False
    return contract.ask >= contract.bid


def _extract_chain_em_inputs(
    chain: OptionChainSnapshot,
    spot: float,
    fallback_iv: float,
) -> tuple[float, dict[float, float] | None]:
    """Extract nearest-ATM 1-trading-DTE straddle mid and ATM IV from live chain contracts."""
    if not chain.contracts or spot <= 0.0:
        return fallback_iv, None

    as_of_d = to_et_timestamp(chain.as_of_et).date()
    as_of_iso = as_of_d.isoformat()
    dte_cache: dict[date, int] = {}

    def _trad_dte(exp: date) -> int:
        cached = dte_cache.get(exp)
        if cached is None:
            cached = (
                0
                if exp <= as_of_d
                else max(0, int(np.busday_count(as_of_iso, exp.isoformat())))
            )
            dte_cache[exp] = cached
        return cached

    valid = [c for c in chain.contracts if _has_valid_contract_quote(c) and c.mid > 0.0]
    if not valid:
        return fallback_iv, None

    one_dte = [c for c in valid if _trad_dte(c.expiration) == 1]
    straddle_map: dict[float, float] | None = None
    if one_dte:
        target_exp = min(c.expiration for c in one_dte)
        exp_pool = [c for c in one_dte if c.expiration == target_exp]
        calls_by_strike: dict[float, OptionContract] = {}
        puts_by_strike: dict[float, OptionContract] = {}
        for c in exp_pool:
            key = round(c.strike, 4)
            if c.right == "C" and key not in calls_by_strike:
                calls_by_strike[key] = c
            elif c.right == "P" and key not in puts_by_strike:
                puts_by_strike[key] = c
        common_strikes = [k for k in calls_by_strike if k in puts_by_strike]
        if common_strikes:
            atm_key = min(common_strikes, key=lambda k: (abs(k - spot), k))
            straddle_mid = calls_by_strike[atm_key].mid + puts_by_strike[atm_key].mid
            if math.isfinite(straddle_mid) and straddle_mid > 0.0:
                straddle_map = {1.0: float(straddle_mid)}

    iv_pool = [c for c in one_dte if math.isfinite(c.iv) and c.iv > 0.0]
    if not iv_pool:
        iv_pool = [
            c for c in valid if _trad_dte(c.expiration) >= 1 and math.isfinite(c.iv) and c.iv > 0.0
        ]
    if not iv_pool:
        iv_pool = [c for c in valid if math.isfinite(c.iv) and c.iv > 0.0]

    resolved_iv = fallback_iv
    if iv_pool:
        best_strike = min(iv_pool, key=lambda c: (abs(c.strike - spot), c.strike)).strike
        atm_ivs = [c.iv for c in iv_pool if math.isclose(c.strike, best_strike, abs_tol=1e-4)]
        if atm_ivs:
            mean_iv = sum(atm_ivs) / float(len(atm_ivs))
            if math.isfinite(mean_iv) and mean_iv > 0.0:
                resolved_iv = float(mean_iv)

    return resolved_iv, straddle_map


def _mark_position_quotes(
    pos: OpenOptionPosition,
    chain: OptionChainSnapshot,
    *,
    as_of_et: pd.Timestamp,
    spot_price: float,
    entry_iv: float,
    short_entry_iv: float | None = None,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.0,
    min_half_spread: float = 0.01,
    spread_pct_of_mid: float = 0.002,
    use_calendar_time: bool = False,
) -> tuple[float, float, float]:
    """Return ``(mark_mid, mark_bid, current_iv)`` with causal ``bs_price`` fallback."""
    t_rem = (
        calendar_years_to_expiry(as_of_et, pos.expiration)
        if use_calendar_time
        else years_to_expiry(as_of_et, pos.expiration)
    )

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
    if long_c is not None and _has_valid_contract_quote(long_c):
        long_mid, long_bid = long_c.mid, long_c.bid
        long_iv = long_c.iv if (math.isfinite(long_c.iv) and long_c.iv > 0.0) else entry_iv
    else:
        long_mid, long_bid, _, long_iv = _reprice_missing_leg(pos.long_strike, entry_iv)

    if pos.short_strike is None:
        return long_mid, long_bid, long_iv

    short_c = chain.find_contract(pos.right, pos.short_strike, pos.expiration)
    if short_c is not None and _has_valid_contract_quote(short_c):
        short_mid, short_ask = short_c.mid, short_c.ask
        short_iv_cur = (
            short_c.iv
            if (math.isfinite(short_c.iv) and short_c.iv > 0.0)
            else (
                short_entry_iv
                if (
                    short_entry_iv is not None
                    and math.isfinite(short_entry_iv)
                    and short_entry_iv > 0.0
                )
                else long_iv
            )
        )
    else:
        short_iv_fb = (
            short_entry_iv
            if (
                short_entry_iv is not None
                and math.isfinite(short_entry_iv)
                and short_entry_iv > 0.0
            )
            else long_iv
        )
        short_mid, _, short_ask, short_iv_cur = _reprice_missing_leg(
            pos.short_strike, short_iv_fb
        )

    if pos.entry_structure == "credit_spread":
        width = abs(pos.short_strike - pos.long_strike)
        close_mid = min(width, max(0.0, short_mid - long_mid))
        close_ask = min(width, max(close_mid, short_ask - long_bid))
        return close_mid, close_ask, short_iv_cur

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

    def _effective_dividend_yield(self, *, use_calendar_time: bool) -> float:
        if use_calendar_time and self.config.layer1.dividend_yield == 0.0:
            return self.config.layer1.historical_dividend_yield
        return self.config.layer1.dividend_yield

    def _mark_position_at(
        self,
        act: _ActiveExecutionState,
        sym: str,
        as_of_et: pd.Timestamp,
        spot_px: float,
        causal_iv: float,
        chain: OptionChainSnapshot | None = None,
    ) -> tuple[float, float, float]:
        is_hist = not isinstance(self.chain_port, CausalSyntheticChainAdapter)
        div_y = self._effective_dividend_yield(use_calendar_time=is_hist)
        if chain is not None:
            return _mark_position_quotes(
                act.position,
                chain,
                as_of_et=as_of_et,
                spot_price=spot_px,
                entry_iv=act.last_valid_iv if is_hist else act.entry_iv,
                short_entry_iv=act.last_valid_short_iv if is_hist else None,
                risk_free_rate=self.config.layer1.risk_free_rate,
                dividend_yield=div_y,
                use_calendar_time=is_hist,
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
                use_calendar_time=False,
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
            entry_iv=act.last_valid_iv,
            short_entry_iv=act.last_valid_short_iv,
            risk_free_rate=self.config.layer1.risk_free_rate,
            dividend_yield=div_y,
            use_calendar_time=True,
        )

    def _check_intrabar_stop_hit(
        self,
        act: _ActiveExecutionState,
        *,
        intra_ts: pd.Timestamp,
        intra_spot: float,
        i_mid: float,
        i_bid: float,
        i_iv: float,
        hard_pct: float,
        vix_close: float | None,
        risk_tracker: SessionRiskTracker,
    ) -> tuple[TradeRecord, TradeTelemetryRecord] | None:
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
            update_excursions=False,
        )
        if act.position.entry_structure == "credit_spread":
            unrealized_pct = (
                (act.position.entry_fill_price - i_mid) / act.position.entry_fill_price
                if act.position.entry_fill_price > 0.0
                else 0.0
            )
            be_protected_hard = (
                intra_dec.triggered
                and intra_dec.layer == "BREAKEVEN_STOP"
                and unrealized_pct <= hard_pct + 1e-9
            )
        else:
            eff_intra_mark = i_mid + act.position.locked_short_credit_per_share
            hard_limit = act.position.entry_fill_price * (1.0 + hard_pct) + 1e-9
            be_protected_hard = (
                intra_dec.triggered
                and intra_dec.layer == "BREAKEVEN_STOP"
                and eff_intra_mark <= hard_limit
            )
            unrealized_pct = (
                (eff_intra_mark - act.position.entry_fill_price) / act.position.entry_fill_price
                if act.position.entry_fill_price > 0.0
                else 0.0
            )
        be_allowed = intra_dec.layer == "BREAKEVEN_STOP" and (
            self.config.risk.intrabar_breakeven_stop or be_protected_hard
        )
        if intra_dec.triggered and (
            intra_dec.layer in ("HARD_PREMIUM_STOP", "PROFIT_RATCHET_STOP") or be_allowed
        ):
            act.position.mae_pct = min(act.position.mae_pct, unrealized_pct)
            return self._finalize_position(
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
        return None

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

        orig_struct = (
            pos.entry_structure
            if pos.entry_structure is not None
            else (
                "debit_spread"
                if (pos.short_strike is not None and not pos.runner_lock_active)
                else "long_option"
            )
        )
        if orig_struct == "credit_spread":
            entry_credit_total = float(pos.initial_contracts) * pos.entry_fill_price * mult
            close_debit_total = active.realized_cash_usd
            realized_pnl_usd = (
                entry_credit_total - close_debit_total - active.total_commission_usd
            )
            max_risk_unit = (
                active.max_risk_per_contract_usd
                if active.max_risk_per_contract_usd > 0.0
                else (pos.entry_fill_price * mult)
            )
            max_risk_total = float(pos.initial_contracts) * max_risk_unit
            realized_pnl_pct = (
                (realized_pnl_usd / max_risk_total) if max_risk_total > 0.0 else 0.0
            )
            weighted_exit_mid = (
                active.weighted_exit_num / float(active.weighted_exit_den)
                if active.weighted_exit_den > 0
                else exit_price
            )
            rec_risk_per_share = max_risk_unit / mult
            rec_actual_dollar_risk = max_risk_total
            rec_entry_notional = max_risk_total
            rec_entry_credit_debit = -pos.entry_fill_price
            rec_max_risk = max_risk_total
        else:
            entry_cost = float(pos.initial_contracts) * pos.entry_fill_price * mult
            realized_pnl_usd = (
                active.realized_cash_usd
                + active.locked_short_credit
                - entry_cost
                - active.total_commission_usd
            )
            realized_pnl_pct = (realized_pnl_usd / entry_cost) if entry_cost > 0.0 else 0.0
            weighted_exit_num_total = active.weighted_exit_num + (
                active.locked_short_credit / mult
            )
            weighted_exit_mid = (
                weighted_exit_num_total / float(active.weighted_exit_den)
                if active.weighted_exit_den > 0
                else exit_price
            )
            rec_risk_per_share = pos.entry_fill_price
            rec_actual_dollar_risk = max(1e-6, active.risk_budget_usd)
            rec_entry_notional = entry_cost
            rec_entry_credit_debit = pos.entry_fill_price
            rec_max_risk = entry_cost

        risk_budget = max(1e-6, active.risk_budget_usd)
        r_mult = realized_pnl_usd / risk_budget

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
            1, int(round(rth_minutes_between(pos.entry_timestamp_et, exit_ts_et) / 5.0))
        )
        safe_rvol = _safe_rvol(active.signal.rvol_5m)
        trade_rec = TradeRecord(
            symbol=pos.symbol,
            direction="long" if pos.direction == "CALL" else "short",
            session_date=exit_ts_et.date().isoformat(),
            trigger_time=active.signal.timestamp_et,
            entry_time=pos.entry_timestamp_et,
            exit_time=exit_ts_et,
            entry_price=pos.entry_fill_price,
            entry_fill_price=pos.entry_fill_price,
            stop_price=pos.chart_invalidation_level,
            risk_per_share=rec_risk_per_share,
            atr14=active.em_1d_dollars,
            session_rvol=safe_rvol,
            bar_rvol=safe_rvol,
            vwap_dist_atr=0.0,
            disp_atr=0.0,
            shares=pos.initial_contracts * self.config.risk.contract_multiplier,
            risk_shares=pos.initial_contracts * self.config.risk.contract_multiplier,
            max_vol_shares=pos.initial_contracts * self.config.risk.contract_multiplier,
            volume_capped=False,
            planned_dollar_risk=risk_budget,
            actual_dollar_risk=rec_actual_dollar_risk,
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
            entry_notional=rec_entry_notional,
            instrument=orig_struct,
            option_structure=orig_struct,
            contracts=pos.initial_contracts,
            dte=pos.dte_at_entry,
            entry_iv=active.entry_iv,
            entry_delta=active.entry_delta,
            long_strike=pos.long_strike,
            short_strike=pos.short_strike,
            entry_credit_debit=rec_entry_credit_debit,
            max_risk=rec_max_risk,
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
            rvol_5m_at_entry=safe_rvol,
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
        breadth_5m: pd.DataFrame | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        show_progress: bool = False,
    ) -> InstitutionalBacktestResult:
        """Execute chronological bar-by-bar simulation across primary symbols."""
        start_dt = date.fromisoformat(start_date.strip()) if start_date is not None else None
        end_dt = date.fromisoformat(end_date.strip()) if end_date is not None else None
        if start_dt is not None and end_dt is not None and start_dt > end_dt:
            raise ValueError(
                f"start_date ({start_dt.isoformat()}) must be <= end_date ({end_dt.isoformat()})"
            )
        cfg_json = _serialize_config_for_rust(self.config)

        norm_5m: dict[str, pd.DataFrame] = {}
        for sym, df in bars_5m_by_symbol.items():
            if df.empty:
                continue
            truncated = _truncate_df_end_date(_normalize_et_df(df), end_dt)
            if not truncated.empty:
                norm_5m[sym.upper()] = truncated

        norm_1m: dict[str, pd.DataFrame] = {}
        if bars_1m_by_symbol is not None:
            for sym, df in bars_1m_by_symbol.items():
                if df.empty:
                    continue
                truncated_1m = _truncate_df_end_date(_normalize_et_df(df), end_dt)
                if not truncated_1m.empty:
                    norm_1m[sym.upper()] = truncated_1m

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
            _truncate_df_end_date(_normalize_et_df(vix_5m), end_dt)
            if vix_5m is not None and not vix_5m.empty
            else pd.DataFrame()
        )
        tick_df = (
            _truncate_df_end_date(_normalize_et_df(tick_1m), end_dt)
            if tick_1m is not None and not tick_1m.empty
            else pd.DataFrame()
        )
        breadth_trunc_df = (
            _truncate_df_end_date(_normalize_et_df(breadth_5m), end_dt)
            if breadth_5m is not None and not breadth_5m.empty
            else pd.DataFrame()
        )

        needed_syms = [
            s
            for s in dict.fromkeys(
                [
                    *(
                        sym.strip().upper()
                        for sym in self.config.primary_symbols
                        if sym and sym.strip()
                    ),
                    self.config.layer2.confirmation_symbol.strip().upper()
                    if self.config.layer2.confirmation_symbol
                    else "",
                    "SPY",
                    "QQQ",
                    *norm_5m.keys(),
                ]
            )
            if s
        ]
        if can_use_rust_short_dte_kernel(self.chain_port, needed_syms):
            universe = _build_rust_short_dte_universe(
                norm_5m,
                norm_1m,
                vix_df,
                tick_df,
                breadth_trunc_df,
                self.chain_port,
                needed_syms,
            )
            if universe is not None:
                try:
                    sim_out = run_short_dte_simulation_fast(
                        universe,
                        start_date_ymd=_date_to_ymd(start_dt) if start_dt is not None else None,
                        end_date_ymd=_date_to_ymd(end_dt) if end_dt is not None else None,
                        config_json=cfg_json,
                    )
                finally:
                    del universe
                res = reconstruct_short_dte_result_from_rust(sim_out, self.config)
                if show_progress:
                    n_sess = len(sim_out[4])
                    print(
                        f"[short-dte] progress: {n_sess}/{n_sess} sessions complete | "
                        f"trades={len(res.portfolio.trades)} "
                        f"rejected={len(res.portfolio.rejected_trades)}"
                    )
                return res

        vix_vwap_series, vix_mode = compute_vix_intraday_vwap(vix_df)

        core = get_rust_core()
        cal_gate_idx = build_rust_calendar_gate_index(self.config)
        ord_to_date: dict[int, date] = {}
        ord_to_iso: dict[int, str] = {}

        def _ord_date(o: int) -> date:
            d_cached = ord_to_date.get(o)
            if d_cached is None:
                d_cached = date.fromordinal(o)
                ord_to_date[o] = d_cached
            return d_cached

        def _ord_iso(o: int) -> str:
            s_cached = ord_to_iso.get(o)
            if s_cached is None:
                s_cached = _ord_date(o).isoformat()
                ord_to_iso[o] = s_cached
            return s_cached

        vix_ts_ns = (
            _to_utc_ns_array(pd.DatetimeIndex(vix_df.index))
            if not vix_df.empty
            else np.empty(0, dtype=np.int64)
        )
        vix_closes = (
            vix_df["close"].to_numpy(dtype=float) if not vix_df.empty else np.empty(0, dtype=float)
        )
        vix_vwap_arr = (
            vix_vwap_series.to_numpy(dtype=float) if not vix_df.empty else np.empty(0, dtype=float)
        )
        if not vix_df.empty:
            if core is not None:
                vix_ords, _vix_secs, _vix_rth = core.extract_et_bar_fields(
                    np.ascontiguousarray(vix_ts_ns, dtype=np.int64)
                )
                vix_dates = [_ord_date(o) for o in vix_ords]
            else:
                vix_dates = list(pd.DatetimeIndex(vix_df.index).date)
        else:
            vix_dates = []

        tick_ts_ns = (
            _to_utc_ns_array(pd.DatetimeIndex(tick_df.index))
            if not tick_df.empty
            else np.empty(0, dtype=np.int64)
        )
        tick_closes = (
            tick_df["close"].to_numpy(dtype=float)
            if not tick_df.empty
            else np.empty(0, dtype=float)
        )
        if not tick_df.empty:
            if core is not None:
                tick_ords, _tick_secs, _tick_rth = core.extract_et_bar_fields(
                    np.ascontiguousarray(tick_ts_ns, dtype=np.int64)
                )
                tick_dates = [_ord_date(o) for o in tick_ords]
            else:
                tick_dates = list(pd.DatetimeIndex(tick_df.index).date)
        else:
            tick_dates = []

        breadth_df = (
            _truncate_df_end_date(_normalize_et_df(breadth_5m), end_dt)
            if breadth_5m is not None and not breadth_5m.empty
            else pd.DataFrame()
        )
        if not breadth_df.empty:
            breadth_vw_df = compute_intraday_vwap_bands(breadth_df)
            breadth_idx = pd.DatetimeIndex(breadth_df.index)
            breadth_ts_ns = _to_utc_ns_array(breadth_idx)
            breadth_opens = breadth_df["open"].to_numpy(dtype=float)
            breadth_closes = breadth_df["close"].to_numpy(dtype=float)
            breadth_vwap_arr = breadth_vw_df["intraday_vwap"].to_numpy(dtype=float)
            if core is not None:
                b_ords, _b_secs, b_rth_buf = core.extract_et_bar_fields(
                    np.ascontiguousarray(breadth_ts_ns, dtype=np.int64)
                )
                breadth_dates = [_ord_date(o) for o in b_ords]
                breadth_is_rth = np.frombuffer(b_rth_buf, dtype=np.bool_).copy()
            else:
                breadth_dates = list(breadth_idx.date)
                breadth_times = breadth_idx.time
                breadth_is_rth = np.array(
                    [time(9, 30, 0) <= t_i < time(16, 0, 0) for t_i in breadth_times],
                    dtype=bool,
                )
            breadth_session_open: dict[date, float] = {}
            for i_b in range(len(breadth_dates)):
                if bool(breadth_is_rth[i_b]) and breadth_dates[i_b] not in breadth_session_open:
                    breadth_session_open[breadth_dates[i_b]] = float(breadth_opens[i_b])
        else:
            breadth_ts_ns = np.empty(0, dtype=np.int64)
            breadth_closes = np.empty(0, dtype=float)
            breadth_vwap_arr = np.empty(0, dtype=float)
            breadth_dates = []
            breadth_is_rth = np.empty(0, dtype=bool)
            breadth_session_open = {}

        # Precompute strictly causal per-symbol feature tables and NumPy lookup arrays.
        hv_by_sym: dict[str, pd.Series] = {}
        prior_close_by_sym_date: dict[tuple[str, str], float] = {}
        anchors_by_sym: dict[str, SymbolAnchors] = {}
        daily_trend_by_sym: dict[str, dict[str, DailyTrendBias]] = {}
        sym_5m_arrays: dict[str, _Symbol5mArrays] = {}

        for sym, df5 in norm_5m.items():
            vw_df = compute_intraday_vwap_bands(df5)
            rvol_s = compute_rvol_5m(
                df5,
                lookback_sessions=self.config.layer2.rvol_lookback_sessions,
                min_periods=self.config.layer2.rvol_min_periods,
                epoch_reset_dates=self.config.layer2.rvol_epoch_reset_dates,
            )
            vpa_df = compute_causal_vpa_5m_features(
                df5,
                rvol_5m=rvol_s,
                spread_lookback_bars=self.config.layer2.vpa_spread_lookback_bars,
                spread_min_periods=self.config.layer2.vpa_spread_min_periods,
            )
            daily_trend_by_sym[sym] = compute_causal_daily_trend_regime(
                df5,
                fast_sessions=self.config.layer1.daily_sma_fast_sessions,
                slow_sessions=self.config.layer1.daily_sma_slow_sessions,
                fallback_bias=self.config.daily_trend_bias,
            )
            anc = self.config.anchor_pivots.get(sym) or _default_anchors_for(sym, df5)
            anchors_by_sym[sym] = anc
            df5_idx = pd.DatetimeIndex(df5.index)
            df5_ts_ns = _to_utc_ns_array(df5_idx)
            if core is not None:
                df5_ords, _df5_secs, df5_rth_buf = core.extract_et_bar_fields(
                    np.ascontiguousarray(df5_ts_ns, dtype=np.int64)
                )
                df5_dates = [_ord_date(o) for o in df5_ords]
                df5_is_rth = np.frombuffer(df5_rth_buf, dtype=np.bool_).copy()
                rth_date_strs = [
                    _ord_iso(o) for o, r in zip(df5_ords, df5_is_rth, strict=True) if r
                ]
            else:
                df5_dates = list(df5_idx.date)
                df5_is_rth = np.array(
                    [time(9, 30, 0) <= t_i < time(16, 0, 0) for t_i in df5_idx.time],
                    dtype=bool,
                )
                rth_date_strs = [
                    d.isoformat() for d, r in zip(df5_dates, df5_is_rth, strict=True) if r
                ]

            if self.config.layer2.rolling_anchor_lookback_sessions is not None:
                av_df = compute_rolling_multi_anchor_avwaps(
                    df5, self.config.layer2.rolling_anchor_lookback_sessions
                )
                climax_low_b_arr: np.ndarray | None = av_df["climax_low_B_price"].to_numpy(
                    dtype=float
                )
                anchor_start_d = df5_dates[0]
            else:
                av_df = compute_multi_anchor_avwaps(df5, anc)
                climax_low_b_arr = None
                anchor_start_d = date.fromisoformat(str(anc.macro_high_A.date)[:10])
            hv_by_sym[sym] = compute_causal_daily_hv(df5)

            rth_df = cast(pd.DataFrame, df5.loc[df5_is_rth])
            daily_closes = cast(
                pd.Series,
                rth_df.groupby(pd.Index(rth_date_strs))["close"].last(),
            )
            shifted_pc = daily_closes.shift(1)
            for d_str, pc_val in shifted_pc.to_dict().items():
                if isinstance(pc_val, (int, float)) and math.isfinite(float(pc_val)):
                    prior_close_by_sym_date[(sym, str(d_str))] = float(pc_val)

            src_vp_raw = norm_1m.get(sym, df5)
            if core is not None:
                vp_raw_ts_ns = np.ascontiguousarray(
                    _to_utc_ns_array(pd.DatetimeIndex(src_vp_raw.index)), dtype=np.int64
                )
                _vp_ords, _vp_secs, vp_rth_buf = core.extract_et_bar_fields(vp_raw_ts_ns)
                src_vp_rth = cast(
                    pd.DataFrame,
                    src_vp_raw.loc[np.frombuffer(vp_rth_buf, dtype=np.bool_).copy()],
                )
            else:
                src_vp_times = pd.DatetimeIndex(src_vp_raw.index).time
                src_vp_rth = cast(
                    pd.DataFrame,
                    src_vp_raw.loc[
                        (src_vp_times >= time(9, 30, 0)) & (src_vp_times < time(16, 0, 0))
                    ],
                )
            src_bm = 1 if sym in norm_1m else 5
            vp_highs_arr = np.ascontiguousarray(
                src_vp_rth["high"].to_numpy(dtype=np.float64), dtype=np.float64
            )
            vp_lows_arr = np.ascontiguousarray(
                src_vp_rth["low"].to_numpy(dtype=np.float64), dtype=np.float64
            )
            vp_closes_arr = np.ascontiguousarray(
                src_vp_rth["close"].to_numpy(dtype=np.float64), dtype=np.float64
            )
            vp_vols_arr = np.ascontiguousarray(
                src_vp_rth["volume"].to_numpy(dtype=np.float64), dtype=np.float64
            )
            vp_valid_mask = _valid_vp_ohlc_mask(vp_highs_arr, vp_lows_arr, vp_closes_arr)
            if not bool(vp_valid_mask.all()):
                src_vp_rth = cast(pd.DataFrame, src_vp_rth.loc[vp_valid_mask])
                vp_highs_arr = np.ascontiguousarray(vp_highs_arr[vp_valid_mask], dtype=np.float64)
                vp_lows_arr = np.ascontiguousarray(vp_lows_arr[vp_valid_mask], dtype=np.float64)
                vp_closes_arr = np.ascontiguousarray(vp_closes_arr[vp_valid_mask], dtype=np.float64)
                vp_vols_arr = np.ascontiguousarray(vp_vols_arr[vp_valid_mask], dtype=np.float64)
            vp_dates, vp_bounds = _index_date_slices(src_vp_rth)
            sym_5m_arrays[sym] = _Symbol5mArrays(
                ts_ns=df5_ts_ns,
                dates=df5_dates,
                is_rth=df5_is_rth,
                opens=df5["open"].to_numpy(dtype=float),
                highs=df5["high"].to_numpy(dtype=float),
                lows=df5["low"].to_numpy(dtype=float),
                closes=df5["close"].to_numpy(dtype=float),
                volumes=df5["volume"].to_numpy(dtype=float),
                intraday_vwap=vw_df["intraday_vwap"].to_numpy(dtype=float),
                vwap_p1=vw_df["vwap_plus1"].to_numpy(dtype=float),
                vwap_m1=vw_df["vwap_minus1"].to_numpy(dtype=float),
                vwap_p2=vw_df["vwap_plus2"].to_numpy(dtype=float),
                vwap_m2=vw_df["vwap_minus2"].to_numpy(dtype=float),
                avwap_a=av_df["avwap_macro_high_A"].to_numpy(dtype=float),
                avwap_b=av_df["avwap_climax_low_B"].to_numpy(dtype=float),
                avwap_c=av_df["avwap_lower_high_C"].to_numpy(dtype=float),
                rvol=rvol_s.to_numpy(dtype=float),
                liq_by_date=_preindex_session_liquidity(
                    df5, gap_min_pct=self.config.layer2.gap_min_pct
                ),
                anchor_start_date=anchor_start_d,
                comp_vp=IncrementalVolumeProfile(
                    bucket_size=self.config.layer3.vp_bucket_size,
                    value_area_pct=self.config.layer3.vp_value_area_pct,
                    hvn_std_mult=self.config.layer3.vp_hvn_std_mult,
                    lvn_std_mult=self.config.layer3.vp_lvn_std_mult,
                    lvn_percentile=self.config.layer3.vp_lvn_percentile,
                    proportional=self.config.layer3.vp_use_proportional_distribution,
                ),
                vp_source_df=src_vp_rth,
                vp_bar_minutes=src_bm,
                vp_dates=vp_dates,
                vp_bounds=vp_bounds,
                vpa_spread_ratio=vpa_df["spread_ratio_5m"].to_numpy(dtype=float),
                vpa_clv=vpa_df["clv_5m"].to_numpy(dtype=float),
                vpa_upper_wick=vpa_df["upper_wick_ratio_5m"].to_numpy(dtype=float),
                vpa_lower_wick=vpa_df["lower_wick_ratio_5m"].to_numpy(dtype=float),
                vpa_prev_rvol=vpa_df["prev_rvol_5m"].to_numpy(dtype=float),
                vpa_prev2_rvol=vpa_df["prev2_rvol_5m"].to_numpy(dtype=float),
                vp_highs=vp_highs_arr,
                vp_lows=vp_lows_arr,
                vp_closes=vp_closes_arr,
                vp_vols=vp_vols_arr,
                climax_low_b_arr=climax_low_b_arr,
            )

        sym_1m_arrays: dict[str, _Symbol1mArrays] = {}
        for sym, df1 in norm_1m.items():
            idx1 = pd.DatetimeIndex(df1.index)
            close_idx1 = idx1 + pd.Timedelta(minutes=1)
            h1 = df1["high"].to_numpy(dtype=np.float64)
            l1 = df1["low"].to_numpy(dtype=np.float64)
            c1 = df1["close"].to_numpy(dtype=np.float64)
            v1 = df1["volume"].to_numpy(dtype=np.float64)
            sym_1m_arrays[sym] = _Symbol1mArrays(
                ts_ns=_to_utc_ns_array(idx1),
                close_ts_ns=_to_utc_ns_array(close_idx1),
                close_ts_et=list(close_idx1),
                highs=h1,
                lows=l1,
                closes=c1,
                volumes=v1,
                valid_vp_ohlc=_valid_vp_ohlc_mask(h1, l1, c1),
            )

        # Build sorted timeline of closed RTH 5m bars across all primary symbols.
        events: list[tuple[pd.Timestamp, pd.Timestamp, int, int, date, str, str, int]] = []
        session_dates_set: set[str] = set()
        for sym in self.config.primary_symbols:
            s_up = sym.upper()
            if s_up not in norm_5m:
                continue
            df5 = norm_5m[s_up]
            arr = sym_5m_arrays[s_up]
            et_idx = pd.DatetimeIndex(df5.index)
            close_idx = et_idx + pd.Timedelta(minutes=5)
            ts_ns_arr = arr.ts_ns
            close_ns_arr = _to_utc_ns_array(close_idx)
            et_dates = arr.dates
            et_is_rth = arr.is_rth
            for pos_i in range(len(et_idx)):
                if bool(et_is_rth[pos_i]):
                    d_i = et_dates[pos_i]
                    if start_dt is not None and d_i < start_dt:
                        if d_i >= arr.anchor_start_date:
                            h_i = float(arr.highs[pos_i])
                            l_i = float(arr.lows[pos_i])
                            c_i = float(arr.closes[pos_i])
                            if _is_valid_vp_ohlc(h_i, l_i, c_i):
                                arr.comp_vp.add_bar(h_i, l_i, c_i, float(arr.volumes[pos_i]))
                        continue
                    d_iso = _ord_iso(d_i.toordinal())
                    events.append(
                        (
                            cast(pd.Timestamp, et_idx[pos_i]),
                            cast(pd.Timestamp, close_idx[pos_i]),
                            int(ts_ns_arr[pos_i]),
                            int(close_ns_arr[pos_i]),
                            d_i,
                            d_iso,
                            s_up,
                            pos_i,
                        )
                    )
                    session_dates_set.add(d_iso)

        if self.config.risk.same_bar_symbol_priority == "PRIMARY_ORDER":
            primary_order_map = {
                s.upper(): i for i, s in enumerate(self.config.primary_symbols)
            }
            events.sort(
                key=lambda item: (item[0], primary_order_map.get(item[6], 999), item[6])
            )
        else:
            events.sort(key=lambda item: (item[0], item[6]))
        total_sessions = len(session_dates_set)
        sym_sess_last_row: dict[tuple[str, str], int] = {}
        for _e_ts, _e_close, _e_ns, _e_cns, _e_d, e_sess, e_sym, e_row in events:
            sym_sess_last_row[(e_sym, e_sess)] = e_row

        prior_session_atm_ivs: dict[str, list[float]] = {}
        session_last_atm_iv: dict[str, float] = {}

        if start_dt is not None:
            iv_lb = self.config.layer3.iv_rank_lookback_sessions
            for s_cfg in self.config.primary_symbols:
                s_up = s_cfg.upper()
                if s_up not in norm_5m:
                    continue
                df5_w = norm_5m[s_up]
                arr_w = sym_5m_arrays[s_up]
                et_idx_w = pd.DatetimeIndex(df5_w.index)
                et_dates_w = arr_w.dates
                et_is_rth_w = arr_w.is_rth
                warmup_last_row: dict[date, int] = {}
                for pos_w in range(len(et_idx_w)):
                    d_w = et_dates_w[pos_w]
                    if d_w < start_dt and bool(et_is_rth_w[pos_w]):
                        warmup_last_row[d_w] = pos_w
                if not warmup_last_row:
                    continue
                warmup_dates = sorted(warmup_last_row)[-iv_lb:]
                hist_w: list[float] = []
                for d_w in warmup_dates:
                    r_w = warmup_last_row[d_w]
                    close_ts_w = to_et_timestamp(
                        cast(pd.Timestamp, et_idx_w[r_w] + pd.Timedelta(minutes=5))
                    )
                    spot_w = float(arr_w.closes[r_w])
                    raw_hv_w = hv_by_sym[s_up].get(d_w.isoformat())
                    causal_iv_w = (
                        float(raw_hv_w)
                        if raw_hv_w is not None and pd.notna(raw_hv_w)
                        else 0.25
                    )
                    if not math.isfinite(causal_iv_w) or causal_iv_w <= 0.0:
                        causal_iv_w = 0.25
                    if (
                        isinstance(
                            self.chain_port,
                            (HistoricalChainFileAdapter, CausalSyntheticChainAdapter),
                        )
                        and is_rust_enabled()
                    ):
                        _, iv_w, _ = self.chain_port.extract_em_inputs_fast(
                            s_up, close_ts_w, spot_w, causal_iv_w, min_dte=0, max_dte=14
                        )
                    else:
                        snap_w = self.chain_port.get_chain(
                            s_up,
                            close_ts_w,
                            spot_w,
                            causal_iv=causal_iv_w,
                            min_dte=0,
                            max_dte=14,
                        )
                        iv_w, _ = _extract_chain_em_inputs(snap_w, spot_w, causal_iv_w)
                    if math.isfinite(iv_w) and iv_w > 0.0:
                        hist_w.append(iv_w)
                if hist_w:
                    prior_session_atm_ivs[s_up] = hist_w[-iv_lb:]

        def _record_session_close_iv(
            s_name: str,
            ts_et: pd.Timestamp,
            spot_px: float,
            c_iv: float,
            existing_chain: OptionChainSnapshot | None = None,
        ) -> None:
            if existing_chain is not None:
                iv_val, _ = _extract_chain_em_inputs(existing_chain, spot_px, c_iv)
                has_contracts = bool(existing_chain.contracts)
            elif (
                isinstance(
                    self.chain_port,
                    (HistoricalChainFileAdapter, CausalSyntheticChainAdapter),
                )
                and is_rust_enabled()
            ):
                has_contracts, iv_val, _ = self.chain_port.extract_em_inputs_fast(
                    s_name, ts_et, spot_px, c_iv, min_dte=0, max_dte=14
                )
            else:
                c_snap = self.chain_port.get_chain(
                    s_name, ts_et, spot_px, causal_iv=c_iv, min_dte=0, max_dte=14
                )
                iv_val, _ = _extract_chain_em_inputs(c_snap, spot_px, c_iv)
                has_contracts = bool(c_snap.contracts)
            if (
                math.isfinite(iv_val)
                and iv_val > 0.0
                and (has_contracts or s_name not in session_last_atm_iv)
            ):
                session_last_atm_iv[s_name] = iv_val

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
        prior_comp_vp_cache: dict[tuple[str, str], IncrementalVolumeProfile] = {}
        sym_today_vp: dict[str, IncrementalVolumeProfile] = {}
        rvol_epoch_dates = sorted(
            {date.fromisoformat(d) for d in self.config.layer2.rvol_epoch_reset_dates}
        )
        vp_comp_lb = self.config.layer3.vp_composite_lookback_sessions

        sym_cur_sess: dict[str, str] = {}
        sym_today_min_low: dict[str, float] = {}
        sym_today_max_high: dict[str, float] = {}
        sym_today_open: dict[str, float] = {}
        sym_today_rth_count: dict[str, int] = {}
        sym_closed_30m: dict[str, list[float]] = {}

        current_equity = self.config.account_equity
        current_session_date: str | None = None
        session_counter = 0
        trade_seq = 0
        peak_concurrent = 0

        for (
            _bar_ts,
            bar_close_et,
            bar_ts_ns,
            bar_close_ns,
            bar_date,
            sess_str,
            sym,
            row_idx,
        ) in events:
            if sess_str != current_session_date:
                if current_session_date is not None:
                    for s_iv, iv_val in session_last_atm_iv.items():
                        if math.isfinite(iv_val) and iv_val > 0.0:
                            hist = prior_session_atm_ivs.setdefault(s_iv, [])
                            hist.append(iv_val)
                            max_lb = self.config.layer3.iv_rank_lookback_sessions
                            if len(hist) > max_lb:
                                del hist[:-max_lb]
                    session_last_atm_iv.clear()
                if show_progress and current_session_date is not None and session_counter % 25 == 0:
                    print(
                        f"[short-dte] progress: {session_counter}/{total_sessions} sessions "
                        f"({current_session_date}) | trades={len(accepted_trades)} "
                        f"open={len(active_positions)}"
                    )
                current_session_date = sess_str
                session_counter += 1
                setup_sm.reset_session()
                risk_tracker.reset_day(current_equity)

            arr = sym_5m_arrays[sym]
            bar_open = float(arr.opens[row_idx])
            bar_high = float(arr.highs[row_idx])
            bar_low = float(arr.lows[row_idx])
            spot = float(arr.closes[row_idx])
            bar_vol = float(arr.volumes[row_idx])

            # Maintain causal per-symbol intraday state on every closed RTH bar.
            if sess_str != sym_cur_sess.get(sym):
                sym_cur_sess[sym] = sess_str
                sym_today_min_low[sym] = bar_low
                sym_today_max_high[sym] = bar_high
                sym_today_open[sym] = bar_open
                sym_today_rth_count[sym] = 1
                sym_closed_30m[sym] = []
                if vp_comp_lb is not None:
                    sym_today_vp[sym] = IncrementalVolumeProfile(
                        bucket_size=self.config.layer3.vp_bucket_size,
                        value_area_pct=self.config.layer3.vp_value_area_pct,
                        hvn_std_mult=self.config.layer3.vp_hvn_std_mult,
                        lvn_std_mult=self.config.layer3.vp_lvn_std_mult,
                        lvn_percentile=self.config.layer3.vp_lvn_percentile,
                        proportional=self.config.layer3.vp_use_proportional_distribution,
                    )
            else:
                if bar_low < sym_today_min_low[sym]:
                    sym_today_min_low[sym] = bar_low
                if bar_high > sym_today_max_high[sym]:
                    sym_today_max_high[sym] = bar_high
                sym_today_rth_count[sym] += 1

            if sym_today_rth_count[sym] % 6 == 0:
                sym_closed_30m[sym].append(spot)

            if vp_comp_lb is not None:
                today_prof = sym_today_vp[sym]
                if sym in sym_1m_arrays:
                    m1_vp = sym_1m_arrays[sym]
                    v_lo = int(np.searchsorted(m1_vp.ts_ns, bar_ts_ns, side="left"))
                    v_hi = int(np.searchsorted(m1_vp.ts_ns, bar_close_ns, side="left"))
                    if v_lo < v_hi:
                        v_mask = m1_vp.valid_vp_ohlc[v_lo:v_hi]
                        if bool(v_mask.all()):
                            today_prof.add_bars_slice(
                                m1_vp.highs[v_lo:v_hi],
                                m1_vp.lows[v_lo:v_hi],
                                m1_vp.closes[v_lo:v_hi],
                                m1_vp.volumes[v_lo:v_hi],
                            )
                        elif bool(v_mask.any()):
                            today_prof.add_bars_slice(
                                m1_vp.highs[v_lo:v_hi][v_mask],
                                m1_vp.lows[v_lo:v_hi][v_mask],
                                m1_vp.closes[v_lo:v_hi][v_mask],
                                m1_vp.volumes[v_lo:v_hi][v_mask],
                            )
                    elif _is_valid_vp_ohlc(bar_high, bar_low, spot):
                        today_prof.add_bar(bar_high, bar_low, spot, bar_vol)
                elif _is_valid_vp_ohlc(bar_high, bar_low, spot):
                    today_prof.add_bar(bar_high, bar_low, spot, bar_vol)
            elif bar_date >= arr.anchor_start_date and _is_valid_vp_ohlc(bar_high, bar_low, spot):
                arr.comp_vp.add_bar(bar_high, bar_low, spot, bar_vol)

            # Lookup causal VIX and TICK up to bar_close_et via searchsorted.
            vix_close: float | None = None
            vix_vwap: float | None = None
            vix_rising = False
            if len(vix_ts_ns) > 0:
                v_idx = int(np.searchsorted(vix_ts_ns, bar_close_ns, side="left")) - 1
                if v_idx >= 0:
                    vix_close = float(vix_closes[v_idx])
                    vw_val = float(vix_vwap_arr[v_idx])
                    if not math.isnan(vw_val):
                        vix_vwap = vw_val
                    lb = self.config.layer2.vix_rising_lookback_bars
                    if (
                        v_idx >= lb
                        and vix_dates[v_idx] == bar_date
                        and vix_dates[v_idx - lb] == bar_date
                    ):
                        vix_rising = bool(vix_closes[v_idx] > vix_closes[v_idx - lb])

            tick_close: float | None = None
            tick_3bar: float | None = None
            if len(tick_ts_ns) > 0:
                t_end = int(np.searchsorted(tick_ts_ns, bar_close_ns, side="left"))
                if t_end > 0 and tick_dates[t_end - 1] == bar_date:
                    tick_close = float(tick_closes[t_end - 1])
                    raw_win = int(self.config.layer2.call_tick_window_bars)
                    t_start = max(0, t_end - raw_win) if raw_win > 0 else 0
                    while t_start < t_end and tick_dates[t_start] != bar_date:
                        t_start += 1
                    if t_start < t_end:
                        tick_3bar = float(np.mean(tick_closes[t_start:t_end]))

            if cal_gate_idx is not None:
                post_cat_o, prohib_ov_o, opex_pin_o, min_exp_ord_o, reasons_o = (
                    cal_gate_idx.evaluate_at_ns(bar_close_ns)
                )
                cal_gate = CalendarGateState(
                    as_of_et=bar_close_et,
                    post_catalyst_observe_only=post_cat_o,
                    prohibit_overnight_0_2_dte=prohib_ov_o,
                    opex_pin_gate_active=opex_pin_o,
                    min_allowed_expiration=(
                        _ord_date(min_exp_ord_o) if min_exp_ord_o is not None else None
                    ),
                    active_reasons=tuple(reasons_o),
                )
            else:
                cal_gate = evaluate_calendar_gates(bar_close_et, self.config)
            raw_hv = hv_by_sym[sym].get(sess_str)
            causal_iv = float(raw_hv) if raw_hv is not None and pd.notna(raw_hv) else 0.25
            if not math.isfinite(causal_iv) or causal_iv <= 0.0:
                causal_iv = 0.25

            is_last_bar_of_session = row_idx == sym_sess_last_row.get((sym, sess_str))
            conf_sym = self.config.layer2.confirmation_symbol
            if conf_sym is not None and conf_sym != sym:
                paired_sym = conf_sym
            else:
                paired_sym = "QQQ" if sym == "SPY" else "SPY"
            if self.config.layer1.daily_trend_mode == "CAUSAL_SMA":
                sym_bias = daily_trend_by_sym[sym].get(sess_str, self.config.daily_trend_bias)
                single_primary_short_circuit = (
                    len(self.config.primary_symbols) == 1
                    and not self.config.layer1.use_paired_daily_trend_on_single_primary
                )
                if single_primary_short_circuit or paired_sym not in daily_trend_by_sym:
                    eff_daily_bias: DailyTrendBias = sym_bias
                else:
                    paired_bias = daily_trend_by_sym[paired_sym].get(
                        sess_str, self.config.daily_trend_bias
                    )
                    if sym_bias == "BULLISH" and paired_bias == "BULLISH":
                        eff_daily_bias = "BULLISH"
                    elif sym_bias == "BEARISH" and paired_bias != "BULLISH":
                        eff_daily_bias = "BEARISH"
                    else:
                        eff_daily_bias = "NEUTRAL"
            else:
                eff_daily_bias = self.config.daily_trend_bias

            # 1. Manage open position on this symbol first.
            if sym in active_positions:
                act = active_positions[sym]
                if _is_position_expired(act.position, bar_close_et):
                    intrinsic = _compute_expiration_intrinsic(act.position, spot)
                    if act.position.entry_fill_price > 0.0:
                        if act.position.entry_structure == "credit_spread":
                            exp_pct = (
                                act.position.entry_fill_price - intrinsic
                            ) / act.position.entry_fill_price
                        else:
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
                    if is_last_bar_of_session:
                        _record_session_close_iv(sym, bar_close_et, spot, causal_iv)
                    continue

                # Intrabar HARD_PREMIUM_STOP / ratchet / BE check on 1m bars or adverse 5m wick.
                if act.position.entry_structure == "credit_spread":
                    hard_pct = -abs(self.config.risk.credit_spread_stop_loss_mult)
                elif (
                    act.position.short_strike is not None
                    and not act.position.runner_lock_active
                    and self.config.risk.debit_spread_hard_stop_pct is not None
                ):
                    hard_pct = self.config.risk.debit_spread_hard_stop_pct
                else:
                    hard_pct = (
                        self.config.risk.put_hard_premium_stop_pct
                        if act.position.direction == "PUT"
                        else self.config.risk.call_hard_premium_stop_pct
                    )
                closed_intrabar = False

                if isinstance(self.chain_port, CausalSyntheticChainAdapter):
                    intra_ts_list: list[pd.Timestamp] = []
                    intra_ns_list: list[int] = []
                    intra_spots: list[float] = []
                    if sym in sym_1m_arrays:
                        m1 = sym_1m_arrays[sym]
                        lo_i = int(np.searchsorted(m1.ts_ns, bar_ts_ns, side="left"))
                        hi_i = int(np.searchsorted(m1.ts_ns, bar_close_ns, side="left"))
                        m1_px = m1.highs if act.position.direction == "PUT" else m1.lows
                        for j in range(lo_i, hi_i):
                            intra_ts_list.append(m1.close_ts_et[j])
                            intra_ns_list.append(int(m1.close_ts_ns[j]))
                            intra_spots.append(float(m1_px[j]))
                    if not intra_ts_list:
                        fb_ts = to_et_timestamp(
                            cast(pd.Timestamp, bar_close_et - pd.Timedelta(seconds=1))
                        )
                        intra_ts_list.append(fb_ts)
                        intra_ns_list.append(_ts_to_ns(fb_ts))
                        intra_spots.append(
                            bar_high if act.position.direction == "PUT" else bar_low
                        )
                    if is_rust_enabled():
                        win_marks = self.chain_port.mark_position_1m_window_fast(
                            sym,
                            intra_ts_list,
                            intra_ns_list,
                            intra_spots,
                            right=act.position.right,
                            expiration=act.position.expiration,
                            long_strike=act.position.long_strike,
                            short_strike=act.position.short_strike,
                            is_credit_spread=(
                                act.position.entry_structure == "credit_spread"
                            ),
                            causal_iv=causal_iv,
                        )
                        for k_idx, i_mid, i_bid, i_iv in win_marks:
                            hit = self._check_intrabar_stop_hit(
                                act,
                                intra_ts=intra_ts_list[k_idx],
                                intra_spot=intra_spots[k_idx],
                                i_mid=i_mid,
                                i_bid=i_bid,
                                i_iv=i_iv,
                                hard_pct=hard_pct,
                                vix_close=vix_close,
                                risk_tracker=risk_tracker,
                            )
                            if hit is not None:
                                t_rec, tel_rec = hit
                                accepted_trades.append(t_rec)
                                telemetry_records.append(tel_rec)
                                current_equity += t_rec.net_pnl
                                del active_positions[sym]
                                closed_intrabar = True
                                break
                    else:
                        for intra_ts, intra_spot in zip(
                            intra_ts_list, intra_spots, strict=True
                        ):
                            i_mid, i_bid, i_iv = self._mark_position_at(
                                act, sym, intra_ts, intra_spot, causal_iv
                            )
                            hit = self._check_intrabar_stop_hit(
                                act,
                                intra_ts=intra_ts,
                                intra_spot=intra_spot,
                                i_mid=i_mid,
                                i_bid=i_bid,
                                i_iv=i_iv,
                                hard_pct=hard_pct,
                                vix_close=vix_close,
                                risk_tracker=risk_tracker,
                            )
                            if hit is not None:
                                t_rec, tel_rec = hit
                                accepted_trades.append(t_rec)
                                telemetry_records.append(tel_rec)
                                current_equity += t_rec.net_pnl
                                del active_positions[sym]
                                closed_intrabar = True
                                break
                elif sym in sym_1m_arrays:
                    m1 = sym_1m_arrays[sym]
                    lo_i = int(np.searchsorted(m1.ts_ns, bar_ts_ns, side="left"))
                    hi_i = int(np.searchsorted(m1.ts_ns, bar_close_ns, side="left"))
                    if lo_i < hi_i:
                        m1_px = m1.highs if act.position.direction == "PUT" else m1.lows
                        div_y_m1 = self._effective_dividend_yield(use_calendar_time=True)
                        if (
                            isinstance(self.chain_port, HistoricalChainFileAdapter)
                            and is_rust_enabled()
                        ):
                            win_marks_h = self.chain_port.mark_position_1m_window_fast(
                                sym,
                                m1.close_ts_et[lo_i:hi_i],
                                m1.close_ts_ns[lo_i:hi_i].tolist(),
                                m1_px[lo_i:hi_i].tolist(),
                                right=act.position.right,
                                expiration=act.position.expiration,
                                long_strike=act.position.long_strike,
                                short_strike=act.position.short_strike,
                                is_credit_spread=(
                                    act.position.entry_structure == "credit_spread"
                                ),
                                entry_iv=act.last_valid_iv,
                                short_entry_iv=act.last_valid_short_iv,
                                risk_free_rate=self.config.layer1.risk_free_rate,
                                dividend_yield=div_y_m1,
                                min_half_spread=act.last_valid_half_spread,
                                use_calendar_time=True,
                                min_dte=0,
                                max_dte=14,
                                allow_bs_reprice_fallback=(
                                    self.config.risk.historical_intrabar_bs_reprice
                                    and act.last_valid_iv_date == bar_date
                                ),
                            )
                            for k_idx, i_mid, i_bid, i_iv in win_marks_h:
                                j = lo_i + k_idx
                                hit = self._check_intrabar_stop_hit(
                                    act,
                                    intra_ts=m1.close_ts_et[j],
                                    intra_spot=float(m1_px[j]),
                                    i_mid=i_mid,
                                    i_bid=i_bid,
                                    i_iv=i_iv,
                                    hard_pct=hard_pct,
                                    vix_close=vix_close,
                                    risk_tracker=risk_tracker,
                                )
                                if hit is not None:
                                    t_rec, tel_rec = hit
                                    accepted_trades.append(t_rec)
                                    telemetry_records.append(tel_rec)
                                    current_equity += t_rec.net_pnl
                                    del active_positions[sym]
                                    closed_intrabar = True
                                    break
                        else:
                            for j in range(lo_i, hi_i):
                                m1_close_ts = m1.close_ts_et[j]
                                m1_adverse_spot = float(m1_px[j])
                                snap_1m = self.chain_port.get_chain(
                                    sym,
                                    m1_close_ts,
                                    m1_adverse_spot,
                                    causal_iv=causal_iv,
                                    min_dte=0,
                                    max_dte=14,
                                )
                                if snap_1m.contracts and snap_1m.as_of_et == m1_close_ts:
                                    i_mid, i_bid, i_iv = _mark_position_quotes(
                                        act.position,
                                        snap_1m,
                                        as_of_et=m1_close_ts,
                                        spot_price=m1_adverse_spot,
                                        entry_iv=act.last_valid_iv,
                                        short_entry_iv=act.last_valid_short_iv,
                                        risk_free_rate=self.config.layer1.risk_free_rate,
                                        dividend_yield=div_y_m1,
                                        min_half_spread=act.last_valid_half_spread,
                                        use_calendar_time=True,
                                    )
                                elif (
                                    self.config.risk.historical_intrabar_bs_reprice
                                    and act.last_valid_iv_date == bar_date
                                ):
                                    empty_snap = OptionChainSnapshot(
                                        as_of_et=m1_close_ts,
                                        underlying=sym,
                                        spot_price=m1_adverse_spot,
                                        contracts=(),
                                    )
                                    i_mid, i_bid, i_iv = _mark_position_quotes(
                                        act.position,
                                        empty_snap,
                                        as_of_et=m1_close_ts,
                                        spot_price=m1_adverse_spot,
                                        entry_iv=act.last_valid_iv,
                                        short_entry_iv=act.last_valid_short_iv,
                                        risk_free_rate=self.config.layer1.risk_free_rate,
                                        dividend_yield=div_y_m1,
                                        min_half_spread=act.last_valid_half_spread,
                                        use_calendar_time=True,
                                    )
                                else:
                                    continue
                                hit = self._check_intrabar_stop_hit(
                                    act,
                                    intra_ts=m1_close_ts,
                                    intra_spot=m1_adverse_spot,
                                    i_mid=i_mid,
                                    i_bid=i_bid,
                                    i_iv=i_iv,
                                    hard_pct=hard_pct,
                                    vix_close=vix_close,
                                    risk_tracker=risk_tracker,
                                )
                                if hit is not None:
                                    t_rec, tel_rec = hit
                                    accepted_trades.append(t_rec)
                                    telemetry_records.append(tel_rec)
                                    current_equity += t_rec.net_pnl
                                    del active_positions[sym]
                                    closed_intrabar = True
                                    break
                    elif (
                        self.config.risk.historical_intrabar_bs_reprice
                        and act.last_valid_iv_date == bar_date
                    ):
                        intra_ts = to_et_timestamp(
                            cast(pd.Timestamp, bar_close_et - pd.Timedelta(seconds=1))
                        )
                        intra_spot = bar_high if act.position.direction == "PUT" else bar_low
                        empty_snap = OptionChainSnapshot(
                            as_of_et=intra_ts,
                            underlying=sym,
                            spot_price=intra_spot,
                            contracts=(),
                        )
                        i_mid, i_bid, i_iv = _mark_position_quotes(
                            act.position,
                            empty_snap,
                            as_of_et=intra_ts,
                            spot_price=intra_spot,
                            entry_iv=act.last_valid_iv,
                            short_entry_iv=act.last_valid_short_iv,
                            risk_free_rate=self.config.layer1.risk_free_rate,
                            dividend_yield=self._effective_dividend_yield(use_calendar_time=True),
                            min_half_spread=act.last_valid_half_spread,
                            use_calendar_time=True,
                        )
                        hit = self._check_intrabar_stop_hit(
                            act,
                            intra_ts=intra_ts,
                            intra_spot=intra_spot,
                            i_mid=i_mid,
                            i_bid=i_bid,
                            i_iv=i_iv,
                            hard_pct=hard_pct,
                            vix_close=vix_close,
                            risk_tracker=risk_tracker,
                        )
                        if hit is not None:
                            t_rec, tel_rec = hit
                            accepted_trades.append(t_rec)
                            telemetry_records.append(tel_rec)
                            current_equity += t_rec.net_pnl
                            del active_positions[sym]
                            closed_intrabar = True
                elif (
                    self.config.risk.historical_intrabar_bs_reprice
                    and act.last_valid_iv_date == bar_date
                ):
                    intra_ts = to_et_timestamp(
                        cast(pd.Timestamp, bar_close_et - pd.Timedelta(seconds=1))
                    )
                    intra_spot = bar_high if act.position.direction == "PUT" else bar_low
                    empty_snap = OptionChainSnapshot(
                        as_of_et=intra_ts,
                        underlying=sym,
                        spot_price=intra_spot,
                        contracts=(),
                    )
                    i_mid, i_bid, i_iv = _mark_position_quotes(
                        act.position,
                        empty_snap,
                        as_of_et=intra_ts,
                        spot_price=intra_spot,
                        entry_iv=act.last_valid_iv,
                        short_entry_iv=act.last_valid_short_iv,
                        risk_free_rate=self.config.layer1.risk_free_rate,
                        dividend_yield=self._effective_dividend_yield(use_calendar_time=True),
                        min_half_spread=act.last_valid_half_spread,
                        use_calendar_time=True,
                    )
                    hit = self._check_intrabar_stop_hit(
                        act,
                        intra_ts=intra_ts,
                        intra_spot=intra_spot,
                        i_mid=i_mid,
                        i_bid=i_bid,
                        i_iv=i_iv,
                        hard_pct=hard_pct,
                        vix_close=vix_close,
                        risk_tracker=risk_tracker,
                    )
                    if hit is not None:
                        t_rec, tel_rec = hit
                        accepted_trades.append(t_rec)
                        telemetry_records.append(tel_rec)
                        current_equity += t_rec.net_pnl
                        del active_positions[sym]
                        closed_intrabar = True
                if closed_intrabar:
                    if is_last_bar_of_session:
                        _record_session_close_iv(sym, bar_close_et, spot, causal_iv)
                    continue

                pos_chain: OptionChainSnapshot | None = None
                port_mark = self.chain_port
                if (
                    isinstance(
                        port_mark,
                        (HistoricalChainFileAdapter, CausalSyntheticChainAdapter),
                    )
                    and is_rust_enabled()
                ):
                    if is_last_bar_of_session:
                        _record_session_close_iv(sym, bar_close_et, spot, causal_iv)
                    if isinstance(port_mark, HistoricalChainFileAdapter):
                        fast_mark = port_mark.mark_position_fast(
                            sym,
                            bar_close_et,
                            right=act.position.right,
                            expiration=act.position.expiration,
                            long_strike=act.position.long_strike,
                            short_strike=act.position.short_strike,
                            is_credit_spread=(act.position.entry_structure == "credit_spread"),
                            spot_price=spot,
                            entry_iv=act.last_valid_iv,
                            short_entry_iv=act.last_valid_short_iv,
                            risk_free_rate=self.config.layer1.risk_free_rate,
                            dividend_yield=self._effective_dividend_yield(use_calendar_time=True),
                            use_calendar_time=True,
                            min_dte=0,
                            max_dte=14,
                            require_exact_snapshot_ts=False,
                        )
                    else:
                        fast_mark = port_mark.mark_position_fast(
                            sym,
                            bar_close_et,
                            right=act.position.right,
                            expiration=act.position.expiration,
                            long_strike=act.position.long_strike,
                            short_strike=act.position.short_strike,
                            is_credit_spread=(act.position.entry_structure == "credit_spread"),
                            spot_price=spot,
                            causal_iv=causal_iv,
                            entry_iv=act.entry_iv,
                            short_entry_iv=None,
                            risk_free_rate=self.config.layer1.risk_free_rate,
                            dividend_yield=self._effective_dividend_yield(use_calendar_time=False),
                            use_calendar_time=False,
                            min_dte=0,
                            max_dte=14,
                        )
                    if fast_mark is None:
                        raise RuntimeError("Unexpected None from mark_position_fast")
                    (
                        mark_mid,
                        mark_bid,
                        mark_iv,
                        long_valid,
                        long_raw_iv,
                        long_hs,
                        short_valid,
                        short_raw_iv,
                        short_hs,
                    ) = fast_mark
                    if long_valid:
                        if math.isfinite(long_raw_iv) and long_raw_iv > 0.0:
                            act.last_valid_iv = long_raw_iv
                        elif math.isfinite(mark_iv) and mark_iv > 0.0:
                            act.last_valid_iv = mark_iv
                    if short_valid and math.isfinite(short_raw_iv) and short_raw_iv > 0.0:
                        act.last_valid_short_iv = short_raw_iv
                    if long_valid or short_valid:
                        act.last_valid_iv_date = bar_date
                        half_sp = 0.01
                        if long_valid:
                            half_sp = max(half_sp, long_hs)
                        if short_valid:
                            half_sp = max(half_sp, short_hs)
                        act.last_valid_half_spread = half_sp
                else:
                    pos_chain = self.chain_port.get_chain(
                        sym,
                        bar_close_et,
                        spot,
                        causal_iv=causal_iv,
                        min_dte=0,
                        max_dte=14,
                    )
                    if is_last_bar_of_session:
                        _record_session_close_iv(
                            sym, bar_close_et, spot, causal_iv, existing_chain=pos_chain
                        )
                    mark_mid, mark_bid, mark_iv = self._mark_position_at(
                        act, sym, bar_close_et, spot, causal_iv, chain=pos_chain
                    )
                    long_q = pos_chain.find_contract(
                        act.position.right, act.position.long_strike, act.position.expiration
                    )
                    short_q = (
                        pos_chain.find_contract(
                            act.position.right,
                            act.position.short_strike,
                            act.position.expiration,
                        )
                        if act.position.short_strike is not None
                        else None
                    )
                    long_valid = long_q is not None and _has_valid_contract_quote(long_q)
                    short_valid = short_q is not None and _has_valid_contract_quote(short_q)
                    if long_valid and long_q is not None:
                        if math.isfinite(long_q.iv) and long_q.iv > 0.0:
                            act.last_valid_iv = long_q.iv
                        elif math.isfinite(mark_iv) and mark_iv > 0.0:
                            act.last_valid_iv = mark_iv
                    if (
                        short_valid
                        and short_q is not None
                        and math.isfinite(short_q.iv)
                        and short_q.iv > 0.0
                    ):
                        act.last_valid_short_iv = short_q.iv
                    if long_valid or short_valid:
                        act.last_valid_iv_date = bar_date
                        half_sp = 0.01
                        if long_valid and long_q is not None:
                            half_sp = max(half_sp, long_q.half_spread)
                        if short_valid and short_q is not None:
                            half_sp = max(half_sp, short_q.half_spread)
                        act.last_valid_half_spread = half_sp
                vpa_rvol_raw = float(arr.rvol[row_idx])
                vpa_clv_raw = float(arr.vpa_clv[row_idx])
                vpa_sp_raw = float(arr.vpa_spread_ratio[row_idx])
                vpa_uw_raw = float(arr.vpa_upper_wick[row_idx])
                vpa_lw_raw = float(arr.vpa_lower_wick[row_idx])
                vpa_pr_raw = float(arr.vpa_prev_rvol[row_idx])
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
                    effective_daily_bias=eff_daily_bias,
                    bar_5m_open=bar_open if math.isfinite(bar_open) else None,
                    bar_5m_rvol=vpa_rvol_raw if math.isfinite(vpa_rvol_raw) else None,
                    bar_5m_clv=vpa_clv_raw if math.isfinite(vpa_clv_raw) else None,
                    bar_5m_spread_ratio=vpa_sp_raw if math.isfinite(vpa_sp_raw) else None,
                    bar_5m_upper_wick_ratio=vpa_uw_raw if math.isfinite(vpa_uw_raw) else None,
                    bar_5m_lower_wick_ratio=vpa_lw_raw if math.isfinite(vpa_lw_raw) else None,
                    prev_5m_rvol=vpa_pr_raw if math.isfinite(vpa_pr_raw) else None,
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
                        if act.position.entry_structure == "credit_spread":
                            sp_w = (
                                abs(act.position.short_strike - act.position.long_strike)
                                if act.position.short_strike is not None
                                else 5.0
                            )
                            scale_exec_px = min(sp_w, max(0.01, round(mark_bid, 4)))
                        else:
                            scale_exec_px = mark_bid
                        if qty > 0:
                            mult = float(self.config.risk.contract_multiplier)
                            legs_mult = 2 if act.position.short_strike is not None else 1
                            act.realized_cash_usd += float(qty) * scale_exec_px * mult
                            act.total_commission_usd += (
                                float(qty * legs_mult) * self.config.risk.commission_per_contract
                            )
                            act.weighted_exit_num += float(qty) * scale_exec_px
                            act.weighted_exit_den += qty
                            act.position.remaining_contracts -= qty
                            act.tranche_events.append(scale.tranche)
                        elif scale.tranche == "T1" and scale.move_stop_to_breakeven:
                            act.tranche_events.append("T1_BE")
                        if scale.tranche == "T1":
                            act.position.t1_done = True
                            act.time_to_t1_minutes = rth_minutes_between(
                                act.position.entry_timestamp_et, bar_close_et
                            )
                        else:
                            act.position.t2_done = True
                        if scale.move_stop_to_breakeven:
                            act.position.breakeven_stop_active = True

                        if act.position.remaining_contracts <= 0:
                            t_rec, tel_rec = self._finalize_position(
                                act,
                                exit_ts_et=bar_close_et,
                                exit_price=scale_exec_px,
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

                    arm_pct = (
                        self.config.risk.call_single_contract_ratchet_arm_pct
                        if (
                            act.position.direction == "CALL"
                            and self.config.risk.call_single_contract_ratchet_arm_pct is not None
                        )
                        else self.config.risk.single_contract_ratchet_arm_pct
                    )
                    act_entry_trading_dte = (
                        act.position.dte_trading_at_entry
                        if act.position.dte_trading_at_entry is not None
                        else trading_session_dte(
                            to_et_timestamp(act.position.entry_timestamp_et).date(),
                            act.position.expiration,
                        )
                    )
                    act_is_multiday_debit = (
                        _effective_entry_structure(act.position) == "debit_spread"
                        and act_entry_trading_dte
                        >= self.config.risk.multiday_spread_min_trading_dte
                    )
                    if (
                        act.position.entry_structure != "credit_spread"
                        and not (
                            act_is_multiday_debit
                            and self.config.risk.disable_ratchet_on_multiday_spreads
                        )
                        and arm_pct is not None
                        and act.position.initial_contracts == 1
                        and not act.position.profit_ratchet_active
                        and act.position.mfe_pct >= arm_pct
                    ):
                        act.position.profit_ratchet_active = True

                    # Optional Free-Spread Runner Lock on remaining runner.
                    lock_order = None
                    locked_short_iv: float | None = None
                    can_try_lock = (
                        not act.position.runner_lock_active
                        and act.position.short_strike is None
                        and act.position.remaining_contracts >= 1
                        and act.position.entry_fill_price > 0.0
                        and (
                            (mark_mid - act.position.entry_fill_price)
                            / act.position.entry_fill_price
                        )
                        >= (
                            self.config.risk.runner_lock_put_gain_pct
                            if act.position.direction == "PUT"
                            else self.config.risk.runner_lock_call_gain_pct
                        )
                    )
                    if can_try_lock:
                        if (
                            pos_chain is None
                            and isinstance(
                                self.chain_port,
                                (HistoricalChainFileAdapter, CausalSyntheticChainAdapter),
                            )
                            and is_rust_enabled()
                        ):
                            if isinstance(self.chain_port, HistoricalChainFileAdapter):
                                lock_order, locked_short_iv = (
                                    self.chain_port.find_runner_lock_short_fast(
                                        act.position,
                                        current_long_mark=mark_mid,
                                        as_of_et=bar_close_et,
                                        spot_price=spot,
                                        config=self.config.risk,
                                        min_dte=0,
                                        max_dte=14,
                                    )
                                )
                            else:
                                lock_order, locked_short_iv = (
                                    self.chain_port.find_runner_lock_short_fast(
                                        act.position,
                                        current_long_mark=mark_mid,
                                        as_of_et=bar_close_et,
                                        spot_price=spot,
                                        causal_iv=causal_iv,
                                        config=self.config.risk,
                                        min_dte=0,
                                        max_dte=14,
                                    )
                                )
                        else:
                            if pos_chain is None:
                                pos_chain = self.chain_port.get_chain(
                                    sym,
                                    bar_close_et,
                                    spot,
                                    causal_iv=causal_iv,
                                    min_dte=0,
                                    max_dte=14,
                                )
                            lock_order = evaluate_free_spread_runner_lock(
                                act.position,
                                current_long_mark=mark_mid,
                                chain=pos_chain,
                                config=self.config.risk,
                            )
                    if lock_order is not None:
                        act.position.runner_lock_active = True
                        act.position.short_strike = lock_order.short_strike
                        act.position.locked_short_credit_per_share = lock_order.short_leg_bid
                        if locked_short_iv is None and pos_chain is not None:
                            locked_short_c = pos_chain.find_contract(
                                act.position.right,
                                lock_order.short_strike,
                                act.position.expiration,
                            )
                            if locked_short_c is not None:
                                locked_short_iv = locked_short_c.iv
                        if (
                            locked_short_iv is not None
                            and math.isfinite(locked_short_iv)
                            and locked_short_iv > 0.0
                        ):
                            act.last_valid_short_iv = locked_short_iv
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
            lb_imp = self.config.layer2.call_impulse_lookback_bars
            primary_ret_nbar = _same_session_nbar_return(
                arr.closes,
                arr.dates,
                arr.is_rth,
                row_idx,
                bar_date,
                lb_imp,
                sym_today_open.get(sym),
            )
            paired_spot: float | None = None
            paired_vwap: float | None = None
            paired_pdl: float | None = None
            paired_ret_nbar: float | None = None
            paired_session_open: float | None = None
            if paired_sym in sym_5m_arrays:
                p_arr = sym_5m_arrays[paired_sym]
                p_idx = int(np.searchsorted(p_arr.ts_ns, bar_close_ns, side="left")) - 1
                if p_idx >= 0:
                    p_inv_cur = p_arr.liq_by_date.get(bar_date)
                    if p_arr.dates[p_idx] == bar_date and bool(p_arr.is_rth[p_idx]):
                        p_sp = float(p_arr.closes[p_idx])
                        if math.isfinite(p_sp):
                            paired_spot = p_sp
                        p_vw = float(p_arr.intraday_vwap[p_idx])
                        if math.isfinite(p_vw):
                            paired_vwap = p_vw
                        if p_inv_cur is not None:
                            paired_session_open = p_inv_cur.session_open
                    paired_ret_nbar = _same_session_nbar_return(
                        p_arr.closes,
                        p_arr.dates,
                        p_arr.is_rth,
                        p_idx,
                        bar_date,
                        lb_imp,
                        p_inv_cur.session_open if p_inv_cur is not None else None,
                    )
                p_inv = p_arr.liq_by_date.get(bar_date)
                paired_pdl = p_inv.pdl if p_inv is not None else None

            breadth_close: float | None = None
            breadth_vwap: float | None = None
            breadth_ret_nbar: float | None = None
            if len(breadth_ts_ns) > 0:
                b_idx = int(np.searchsorted(breadth_ts_ns, bar_close_ns, side="left")) - 1
                if b_idx >= 0 and breadth_dates[b_idx] == bar_date and bool(breadth_is_rth[b_idx]):
                    b_cl = float(breadth_closes[b_idx])
                    if math.isfinite(b_cl):
                        breadth_close = b_cl
                    b_vw = float(breadth_vwap_arr[b_idx])
                    if math.isfinite(b_vw):
                        breadth_vwap = b_vw
                    breadth_ret_nbar = _same_session_nbar_return(
                        breadth_closes,
                        breadth_dates,
                        breadth_is_rth,
                        b_idx,
                        bar_date,
                        lb_imp,
                        breadth_session_open.get(bar_date),
                    )

            liq = _build_causal_liquidity(
                arr.liq_by_date[bar_date],
                bar_close_et,
                today_min_low=sym_today_min_low[sym],
                today_max_high=sym_today_max_high[sym],
            )
            # Hoist once-per-day prior-session Volume Profile lookup for optional context wiring.
            if (sym, sess_str) not in prior_vp_cache:
                prior_pos = bisect.bisect_left(arr.vp_dates, bar_date)
                if prior_pos > 0:
                    p_d = arr.vp_dates[prior_pos - 1]
                    s_lo, s_hi = arr.vp_bounds[p_d]
                    if compute_volume_profile is not _ORIG_COMPUTE_VOLUME_PROFILE:
                        prior_vp_cache[(sym, sess_str)] = compute_volume_profile(
                            arr.vp_source_df.iloc[s_lo:s_hi],
                            bucket_size=self.config.layer3.vp_bucket_size,
                            value_area_pct=self.config.layer3.vp_value_area_pct,
                            hvn_std_mult=self.config.layer3.vp_hvn_std_mult,
                            lvn_std_mult=self.config.layer3.vp_lvn_std_mult,
                            lvn_percentile=self.config.layer3.vp_lvn_percentile,
                            proportional=self.config.layer3.vp_use_proportional_distribution,
                            bar_minutes=arr.vp_bar_minutes,
                        )
                    else:
                        prior_vp_cache[(sym, sess_str)] = compute_volume_profile_from_arrays(
                            arr.vp_highs[s_lo:s_hi],
                            arr.vp_lows[s_lo:s_hi],
                            arr.vp_closes[s_lo:s_hi],
                            arr.vp_vols[s_lo:s_hi],
                            bucket_size=self.config.layer3.vp_bucket_size,
                            value_area_pct=self.config.layer3.vp_value_area_pct,
                            hvn_std_mult=self.config.layer3.vp_hvn_std_mult,
                            lvn_std_mult=self.config.layer3.vp_lvn_std_mult,
                            lvn_percentile=self.config.layer3.vp_lvn_percentile,
                            proportional=self.config.layer3.vp_use_proportional_distribution,
                        )
                elif compute_volume_profile is not _ORIG_COMPUTE_VOLUME_PROFILE:
                    prior_vp_cache[(sym, sess_str)] = compute_volume_profile(
                        arr.vp_source_df.iloc[0:0],
                        bucket_size=self.config.layer3.vp_bucket_size,
                    )
                else:
                    empty_f64 = np.empty(0, dtype=np.float64)
                    prior_vp_cache[(sym, sess_str)] = compute_volume_profile_from_arrays(
                        empty_f64,
                        empty_f64,
                        empty_f64,
                        empty_f64,
                        bucket_size=self.config.layer3.vp_bucket_size,
                    )
            prior_vp = prior_vp_cache[(sym, sess_str)]

            prev_idx = row_idx - 1 if row_idx > 0 else row_idx
            raw_rvol = float(arr.rvol[row_idx])
            if self.config.layer2.strict_rvol_warmup:
                rvol_val = raw_rvol
            else:
                rvol_val = raw_rvol if not math.isnan(raw_rvol) else 1.0
            av_a = float(arr.avwap_a[row_idx])
            av_b = float(arr.avwap_b[row_idx])
            av_c = float(arr.avwap_c[row_idx])
            if arr.climax_low_b_arr is not None:
                raw_cb = float(arr.climax_low_b_arr[row_idx])
                climax_low_b_px: float | None = raw_cb if math.isfinite(raw_cb) else None
            else:
                climax_low_b_px = anchors_by_sym[sym].climax_low_B.price

            if self.config.layer2.wire_profile_and_reclaim_context:
                upper_hvn_edge: float | None = min(
                    (h for h in prior_vp.hvns if h > spot), default=None
                )
                primary_reclaim_pivot: float | None = liq.pdl
                paired_reclaim_pivot: float | None = paired_pdl
            else:
                upper_hvn_edge = None
                primary_reclaim_pivot = None
                paired_reclaim_pivot = None

            ctx = ClosedBarContext(
                symbol=sym,
                bar_timestamp_et=bar_close_et,
                is_closed_bar=True,
                open_5m=bar_open,
                high_5m=bar_high,
                low_5m=bar_low,
                close_5m=spot,
                volume_5m=bar_vol,
                prev_open_5m=float(arr.opens[prev_idx]),
                prev_high_5m=float(arr.highs[prev_idx]),
                prev_low_5m=float(arr.lows[prev_idx]),
                prev_close_5m=float(arr.closes[prev_idx]),
                rvol_5m=rvol_val,
                intraday_vwap=float(arr.intraday_vwap[row_idx]),
                vwap_plus1=float(arr.vwap_p1[row_idx]),
                vwap_minus1=float(arr.vwap_m1[row_idx]),
                vwap_plus2=float(arr.vwap_p2[row_idx]),
                vwap_minus2=float(arr.vwap_m2[row_idx]),
                liquidity=liq,
                avwap_macro_high_A=av_a if not math.isnan(av_a) else None,
                avwap_climax_low_B=av_b if not math.isnan(av_b) else None,
                avwap_lower_high_C=av_c if not math.isnan(av_c) else None,
                climax_low_B_price=climax_low_b_px,
                upper_hvn_edge=upper_hvn_edge,
                paired_spot=paired_spot,
                paired_vwap=paired_vwap,
                paired_reclaim_pivot=paired_reclaim_pivot,
                primary_reclaim_pivot=primary_reclaim_pivot,
                vix_close=vix_close,
                vix_vwap=vix_vwap,
                vix_rising_2bars=vix_rising,
                tick_close=tick_close,
                tick_3bar_avg=tick_3bar,
                primary_ret_nbar=primary_ret_nbar,
                paired_ret_nbar=paired_ret_nbar,
                breadth_close=breadth_close,
                breadth_vwap=breadth_vwap,
                breadth_ret_nbar=breadth_ret_nbar,
                primary_session_open=sym_today_open.get(sym),
                paired_session_open=paired_session_open,
                breadth_session_open=(
                    breadth_session_open.get(bar_date) if breadth_close is not None else None
                ),
                spread_ratio_5m=(
                    float(arr.vpa_spread_ratio[row_idx])
                    if math.isfinite(float(arr.vpa_spread_ratio[row_idx]))
                    else None
                ),
                clv_5m=(
                    float(arr.vpa_clv[row_idx])
                    if math.isfinite(float(arr.vpa_clv[row_idx]))
                    else None
                ),
                upper_wick_ratio_5m=(
                    float(arr.vpa_upper_wick[row_idx])
                    if math.isfinite(float(arr.vpa_upper_wick[row_idx]))
                    else None
                ),
                lower_wick_ratio_5m=(
                    float(arr.vpa_lower_wick[row_idx])
                    if math.isfinite(float(arr.vpa_lower_wick[row_idx]))
                    else None
                ),
                prev_rvol_5m=(
                    float(arr.vpa_prev_rvol[row_idx])
                    if math.isfinite(float(arr.vpa_prev_rvol[row_idx]))
                    else None
                ),
                prev2_rvol_5m=(
                    float(arr.vpa_prev2_rvol[row_idx])
                    if math.isfinite(float(arr.vpa_prev2_rvol[row_idx]))
                    else None
                ),
            )

            signals = setup_sm.evaluate_bar(ctx)
            if not signals:
                if is_last_bar_of_session:
                    _record_session_close_iv(sym, bar_close_et, spot, causal_iv)
                continue

            # Layer 1 GEX & Expected Move.
            need_iv_term = (
                self.config.layer1.positive_gex_min_iv_term_ratio is not None
                or self.config.layer1.min_put_iv_term_ratio is not None
            )
            chain: OptionChainSnapshot | None = None
            if (
                isinstance(
                    self.chain_port,
                    (HistoricalChainFileAdapter, CausalSyntheticChainAdapter),
                )
                and is_rust_enabled()
            ):
                if isinstance(self.chain_port, HistoricalChainFileAdapter):
                    gex_state = self.chain_port.compute_gex_fast(
                        sym,
                        bar_close_et,
                        spot,
                        config=self.config.layer1,
                        vix_value=vix_close,
                        min_dte=0,
                        max_dte=14,
                    )
                    iv_term_ratio: float | None = (
                        self.chain_port.compute_iv_term_ratio_fast(
                            sym, bar_close_et, spot, min_dte=0, max_dte=14
                        )
                        if need_iv_term
                        else None
                    )
                    has_em_contracts, em_iv, straddle_1d = (
                        self.chain_port.extract_em_inputs_fast(
                            sym, bar_close_et, spot, causal_iv, min_dte=0, max_dte=14
                        )
                    )
                else:
                    gex_state = self.chain_port.compute_gex_fast(
                        sym,
                        bar_close_et,
                        spot,
                        causal_iv=causal_iv,
                        config=self.config.layer1,
                        vix_value=vix_close,
                        min_dte=0,
                        max_dte=14,
                    )
                    iv_term_ratio = (
                        self.chain_port.compute_iv_term_ratio_fast(
                            sym, bar_close_et, spot, causal_iv=causal_iv, min_dte=0, max_dte=14
                        )
                        if need_iv_term
                        else None
                    )
                    has_em_contracts, em_iv, straddle_1d = (
                        self.chain_port.extract_em_inputs_fast(
                            sym,
                            bar_close_et,
                            spot,
                            causal_iv,
                            causal_iv=causal_iv,
                            min_dte=0,
                            max_dte=14,
                        )
                    )
                em_straddle_map: dict[float, float] | None = (
                    {1.0: float(straddle_1d)} if straddle_1d is not None else None
                )
            else:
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
                iv_term_ratio = (
                    compute_chain_iv_term_ratio(chain) if need_iv_term else None
                )
                em_iv, em_straddle_map = _extract_chain_em_inputs(chain, spot, causal_iv)
                has_em_contracts = bool(chain.contracts)
            prior_close = prior_close_by_sym_date.get((sym, sess_str), spot)
            if (
                math.isfinite(em_iv)
                and em_iv > 0.0
                and (has_em_contracts or sym not in session_last_atm_iv)
            ):
                session_last_atm_iv[sym] = em_iv
            entry_iv_rank: float | None = None
            iv_hist = prior_session_atm_ivs.get(sym)
            if (
                iv_hist is not None
                and len(iv_hist) >= self.config.layer3.iv_rank_min_periods
                and math.isfinite(em_iv)
                and em_iv > 0.0
            ):
                iv_win = iv_hist[-self.config.layer3.iv_rank_lookback_sessions :]
                iv_lo = min(iv_win)
                iv_hi = max(iv_win)
                if iv_hi > iv_lo + 1e-12:
                    entry_iv_rank = max(0.0, min(100.0, 100.0 * (em_iv - iv_lo) / (iv_hi - iv_lo)))
                elif em_iv > iv_hi + 1e-12:
                    entry_iv_rank = 100.0
                elif em_iv < iv_lo - 1e-12:
                    entry_iv_rank = 0.0
                else:
                    entry_iv_rank = 50.0
            em_envs = compute_expected_move_envelopes(
                prior_close,
                em_iv,
                horizons=(1.0, 2.0),
                atm_straddle_mid_by_horizon=em_straddle_map,
                config=self.config.layer1,
            )
            em_1d = em_envs[1.0].em_1sigma

            # Incremental causal Composite Volume Profile (only when a signal fired).
            if vp_comp_lb is not None:
                vp_key = (sym, sess_str)
                if vp_key not in prior_comp_vp_cache:
                    merged_prior = IncrementalVolumeProfile(
                        bucket_size=self.config.layer3.vp_bucket_size,
                        value_area_pct=self.config.layer3.vp_value_area_pct,
                        hvn_std_mult=self.config.layer3.vp_hvn_std_mult,
                        lvn_std_mult=self.config.layer3.vp_lvn_std_mult,
                        lvn_percentile=self.config.layer3.vp_lvn_percentile,
                        proportional=self.config.layer3.vp_use_proportional_distribution,
                    )
                    prior_end_pos = bisect.bisect_left(arr.vp_dates, bar_date)
                    cand_dates = arr.vp_dates[:prior_end_pos]
                    if rvol_epoch_dates and cand_dates:
                        cur_epoch = bisect.bisect_right(rvol_epoch_dates, bar_date)
                        epoch_dates = [
                            d_c
                            for d_c in cand_dates
                            if bisect.bisect_right(rvol_epoch_dates, d_c) == cur_epoch
                        ]
                        if epoch_dates:
                            cand_dates = epoch_dates
                    selected_prior = cand_dates[-vp_comp_lb:]
                    for p_d in selected_prior:
                        p_prof = arr.vp_session_profiles.get(p_d)
                        if p_prof is None:
                            p_prof = IncrementalVolumeProfile(
                                bucket_size=self.config.layer3.vp_bucket_size,
                                value_area_pct=self.config.layer3.vp_value_area_pct,
                                hvn_std_mult=self.config.layer3.vp_hvn_std_mult,
                                lvn_std_mult=self.config.layer3.vp_lvn_std_mult,
                                lvn_percentile=self.config.layer3.vp_lvn_percentile,
                                proportional=self.config.layer3.vp_use_proportional_distribution,
                            )
                            s_lo, s_hi = arr.vp_bounds[p_d]
                            p_prof.add_bars_slice(
                                arr.vp_highs[s_lo:s_hi],
                                arr.vp_lows[s_lo:s_hi],
                                arr.vp_closes[s_lo:s_hi],
                                arr.vp_vols[s_lo:s_hi],
                            )
                            arr.vp_session_profiles[p_d] = p_prof
                        merged_prior.merge_from(p_prof)
                    prior_comp_vp_cache[vp_key] = merged_prior
                comp_vp = merge_incremental_volume_profiles(
                    (prior_comp_vp_cache[vp_key], sym_today_vp[sym]),
                    bucket_size=self.config.layer3.vp_bucket_size,
                    value_area_pct=self.config.layer3.vp_value_area_pct,
                    hvn_std_mult=self.config.layer3.vp_hvn_std_mult,
                    lvn_std_mult=self.config.layer3.vp_lvn_std_mult,
                    lvn_percentile=self.config.layer3.vp_lvn_percentile,
                    proportional=self.config.layer3.vp_use_proportional_distribution,
                )
            else:
                comp_vp = arr.comp_vp.snapshot()

            # 80% Rule check on closed 30m bars today.
            eighty_sig = None
            if prior_vp.vah > prior_vp.val:
                eighty_sig = evaluate_80_percent_rule(
                    prior_vp.val,
                    prior_vp.vah,
                    sym_today_open[sym],
                    sym_closed_30m[sym],
                )

            for sig in signals:
                eff_min_vix = (
                    self.config.layer1.min_vix_entry_call
                    if (
                        sig.direction == "CALL"
                        and self.config.layer1.min_vix_entry_call is not None
                    )
                    else self.config.layer1.min_vix_entry
                )
                l1_reject_reason: str | None = None
                if (
                    self.config.layer1.block_positive_gex_entries
                    and gex_state.regime in ("POSITIVE_GEX", "POSITIVE_GEX_PROXY")
                ):
                    l1_reject_reason = "POSITIVE_GEX_BLOCKED"
                elif eff_min_vix is not None and (
                    vix_close is None or not math.isfinite(vix_close) or vix_close < eff_min_vix
                ):
                    l1_reject_reason = "VIX_BELOW_MIN"
                elif self.config.layer1.max_vix_entry is not None and (
                    vix_close is None
                    or not math.isfinite(vix_close)
                    or vix_close > self.config.layer1.max_vix_entry
                ):
                    l1_reject_reason = "VIX_ABOVE_MAX"
                elif (
                    self.config.layer1.require_positive_gex_pin_alignment
                    and gex_state.regime in ("POSITIVE_GEX", "POSITIVE_GEX_PROXY")
                    and not (
                        sig.direction == "CALL"
                        and eff_daily_bias == "BULLISH"
                        and self.config.layer1.exempt_bull_trend_calls_from_positive_gex
                    )
                ):
                    pin_center = (
                        gex_state.intraday_max_pain
                        if gex_state.intraday_max_pain is not None
                        else gex_state.gamma_flip
                    )
                    if pin_center is not None and math.isfinite(pin_center):
                        deadband = self.config.layer1.pin_alignment_deadband_dollars
                        against_pin = (
                            (sig.direction == "PUT" and spot < pin_center - deadband)
                            or (sig.direction == "CALL" and spot > pin_center + deadband)
                        )
                        if against_pin:
                            l1_reject_reason = "POSITIVE_GEX_AGAINST_PIN"
                if (
                    l1_reject_reason is None
                    and self.config.layer1.positive_gex_min_iv_term_ratio is not None
                    and gex_state.regime in ("POSITIVE_GEX", "POSITIVE_GEX_PROXY")
                    and (
                        iv_term_ratio is None
                        or not math.isfinite(iv_term_ratio)
                        or iv_term_ratio < self.config.layer1.positive_gex_min_iv_term_ratio
                    )
                ):
                    l1_reject_reason = "POSITIVE_GEX_IV_TERM_BELOW_MIN"
                if (
                    l1_reject_reason is None
                    and sig.direction == "PUT"
                    and self.config.layer1.min_put_iv_term_ratio is not None
                    and (
                        iv_term_ratio is None
                        or not math.isfinite(iv_term_ratio)
                        or iv_term_ratio < self.config.layer1.min_put_iv_term_ratio
                    )
                ):
                    l1_reject_reason = "PUT_IV_TERM_BELOW_MIN"
                if (
                    l1_reject_reason is None
                    and sig.direction == "PUT"
                    and self.config.layer1.min_atm_iv_entry_put is not None
                    and (
                        not math.isfinite(em_iv)
                        or em_iv < self.config.layer1.min_atm_iv_entry_put
                    )
                ):
                    l1_reject_reason = "ATM_IV_BELOW_MIN_PUT"
                if (
                    l1_reject_reason is None
                    and sig.setup_type == "PUT_SETUP_A"
                    and self.config.layer1.block_put_setup_a_in_bull_trend
                    and eff_daily_bias == "BULLISH"
                    and (
                        self.config.layer1.bull_trend_put_min_vix is None
                        or vix_close is None
                        or not math.isfinite(vix_close)
                        or vix_close < self.config.layer1.bull_trend_put_min_vix
                    )
                ):
                    l1_reject_reason = "BULL_TREND_PUT_SETUP_A_BLOCKED"
                if (
                    l1_reject_reason is None
                    and sig.setup_type == "PUT_SETUP_B"
                    and self.config.layer1.block_put_setup_b_in_bull_trend
                    and eff_daily_bias == "BULLISH"
                    and (
                        self.config.layer1.bull_trend_put_min_vix is None
                        or vix_close is None
                        or not math.isfinite(vix_close)
                        or vix_close < self.config.layer1.bull_trend_put_min_vix
                    )
                ):
                    l1_reject_reason = "BULL_TREND_PUT_SETUP_B_BLOCKED"
                if (
                    l1_reject_reason is None
                    and sig.direction == "CALL"
                    and self.config.layer1.require_bull_trend_for_calls
                    and eff_daily_bias != "BULLISH"
                ):
                    l1_reject_reason = "NON_BULL_TREND_CALL_BLOCKED"
                if (
                    l1_reject_reason is None
                    and sig.direction == "CALL"
                    and self.config.layer1.block_calls_in_bear_trend
                    and eff_daily_bias == "BEARISH"
                ):
                    l1_reject_reason = "BEAR_TREND_CALL_BLOCKED"
                if l1_reject_reason is not None:
                    rejected_trades.append(
                        RejectedTradeRecord(
                            symbol=sym,
                            direction="long" if sig.direction == "CALL" else "short",
                            session_date=sess_str,
                            entry_time=bar_close_et,
                            exit_time=bar_close_et,
                            session_rvol=_safe_rvol(sig.rvol_5m),
                            vwap_dist_atr=0.0,
                            hypothetical_r=0.0,
                            hypothetical_net_pnl=0.0,
                            entry_notional=0.0,
                            reject_reason=l1_reject_reason,
                        )
                    )
                    continue

                macro_lvls: list[float] = (
                    [climax_low_b_px] if climax_low_b_px is not None else []
                )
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
                if (
                    sig.direction == "PUT"
                    and self.config.layer3.require_put_gex_wall_magnet
                    and not ladder.has_gex_wall_magnet
                ):
                    rejected_trades.append(
                        RejectedTradeRecord(
                            symbol=sym,
                            direction="short",
                            session_date=sess_str,
                            entry_time=bar_close_et,
                            exit_time=bar_close_et,
                            session_rvol=_safe_rvol(sig.rvol_5m),
                            vwap_dist_atr=0.0,
                            hypothetical_r=0.0,
                            hypothetical_net_pnl=0.0,
                            entry_notional=0.0,
                            reject_reason="NO_GEX_WALL_MAGNET",
                        )
                    )
                    continue

                if (
                    chain is None
                    and isinstance(
                        self.chain_port,
                        (HistoricalChainFileAdapter, CausalSyntheticChainAdapter),
                    )
                    and is_rust_enabled()
                ):
                    if isinstance(self.chain_port, HistoricalChainFileAdapter):
                        plan, plan_reason = self.chain_port.select_option_contract_fast(
                            sym,
                            bar_close_et,
                            spot,
                            direction=sig.direction,
                            config=self.config,
                            calendar_gate=cal_gate,
                            vix_value=vix_close,
                            entry_iv_rank=entry_iv_rank,
                            atm_iv=em_iv,
                            target_t2=ladder.t2,
                            min_dte=0,
                            max_dte=14,
                        )
                    else:
                        plan, plan_reason = self.chain_port.select_option_contract_fast(
                            sym,
                            bar_close_et,
                            spot,
                            direction=sig.direction,
                            config=self.config,
                            causal_iv=causal_iv,
                            calendar_gate=cal_gate,
                            vix_value=vix_close,
                            entry_iv_rank=entry_iv_rank,
                            atm_iv=em_iv,
                            target_t2=ladder.t2,
                            min_dte=0,
                            max_dte=14,
                        )
                else:
                    if chain is None:
                        chain = self.chain_port.get_chain(
                            sym,
                            bar_close_et,
                            spot,
                            causal_iv=causal_iv,
                            min_dte=0,
                            max_dte=14,
                        )

                    plan, plan_reason = select_option_contract_with_reason(
                        symbol=sym,
                        direction=sig.direction,
                        chain=chain,
                        config=self.config,
                        calendar_gate=cal_gate,
                        vix_value=vix_close,
                        entry_iv_rank=entry_iv_rank,
                        atm_iv=em_iv,
                        target_t2=ladder.t2,
                    )
                if plan is None:
                    rejected_trades.append(
                        RejectedTradeRecord(
                            symbol=sym,
                            direction="long" if sig.direction == "CALL" else "short",
                            session_date=sess_str,
                            entry_time=bar_close_et,
                            exit_time=bar_close_et,
                            session_rvol=_safe_rvol(sig.rvol_5m),
                            vwap_dist_atr=0.0,
                            hypothetical_r=0.0,
                            hypothetical_net_pnl=0.0,
                            entry_notional=0.0,
                            reject_reason=plan_reason,
                        )
                    )
                    continue

                max_cs_pct = self.config.layer3.max_implied_chart_stop_pct
                unit_risk_per_share = plan.max_risk_per_contract_usd / float(
                    self.config.risk.contract_multiplier
                )
                skip_chart_stop_geom = (
                    plan.position_spec.structure == "credit_spread"
                    and self.config.risk.credit_spread_chart_stop_mode != "INTRADAY_5M"
                ) or (
                    plan.position_spec.structure == "debit_spread"
                    and self.config.risk.disable_5m_chart_stop_on_multiday_debit_spreads
                    and plan.dte_trading_sessions
                    >= self.config.risk.multiday_spread_min_trading_dte
                )
                if (
                    max_cs_pct is not None
                    and not skip_chart_stop_geom
                    and (
                        not plan.is_spread_substitution
                        or self.config.layer3.apply_chart_stop_geometry_to_spreads
                    )
                    and unit_risk_per_share > 0.0
                    and math.isfinite(plan.position_spec.entry_delta)
                ):
                    chart_dist = (
                        max(0.0, sig.chart_invalidation_level - spot)
                        if sig.direction == "PUT"
                        else max(0.0, spot - sig.chart_invalidation_level)
                    )
                    implied_cs_pct = (
                        chart_dist * abs(plan.position_spec.entry_delta)
                    ) / unit_risk_per_share
                    if implied_cs_pct > max_cs_pct:
                        rejected_trades.append(
                            RejectedTradeRecord(
                                symbol=sym,
                                direction="long" if sig.direction == "CALL" else "short",
                                session_date=sess_str,
                                entry_time=bar_close_et,
                                exit_time=bar_close_et,
                                session_rvol=_safe_rvol(sig.rvol_5m),
                                vwap_dist_atr=0.0,
                                hypothetical_r=0.0,
                                hypothetical_net_pnl=0.0,
                                entry_notional=0.0,
                                reject_reason="CHART_STOP_GEOMETRY_TOO_WIDE",
                            )
                        )
                        continue

                t_gate = evaluate_time_gate(
                    bar_close_et,
                    dte_calendar=plan.dte_calendar,
                    dte_trading_sessions=plan.dte_trading_sessions,
                    execution_vehicle=self.config.execution_vehicle,
                    is_a_plus_lvn_avwap=(
                        ladder.driver_tag in ("AVWAP_LIQ_LVN", "AVWAP_LIQ_LVN_WALL_MAGNET")
                        and ladder.traverses_lvn
                    ),
                    has_gex_wall_magnet=ladder.has_gex_wall_magnet,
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
                            session_rvol=_safe_rvol(sig.rvol_5m),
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
                            session_rvol=_safe_rvol(sig.rvol_5m),
                            vwap_dist_atr=0.0,
                            hypothetical_r=0.0,
                            hypothetical_net_pnl=0.0,
                            entry_notional=0.0,
                            reject_reason=cb_reason,
                        )
                    )
                    continue

                max_same_dir = self.config.risk.max_concurrent_same_direction
                if (
                    max_same_dir is not None
                    and sum(
                        1
                        for a in active_positions.values()
                        if a.position.direction == sig.direction
                    )
                    >= max_same_dir
                ):
                    rejected_trades.append(
                        RejectedTradeRecord(
                            symbol=sym,
                            direction="long" if sig.direction == "CALL" else "short",
                            session_date=sess_str,
                            entry_time=bar_close_et,
                            exit_time=bar_close_et,
                            session_rvol=_safe_rvol(sig.rvol_5m),
                            vwap_dist_atr=0.0,
                            hypothetical_r=0.0,
                            hypothetical_net_pnl=0.0,
                            entry_notional=0.0,
                            reject_reason="MAX_CONCURRENT_SAME_DIRECTION",
                        )
                    )
                    continue

                # Anti-chase guard on next 1m bar bounded strictly within timeout window.
                if sym in sym_1m_arrays:
                    m1 = sym_1m_arrays[sym]
                    timeout_end_et = to_et_timestamp(
                        cast(
                            pd.Timestamp,
                            bar_close_et
                            + pd.Timedelta(seconds=self.config.risk.anti_chase_timeout_seconds),
                        )
                    )
                    timeout_ns = _ts_to_ns(timeout_end_et)
                    a_lo = int(np.searchsorted(m1.ts_ns, bar_close_ns, side="left"))
                    a_hi = int(np.searchsorted(m1.ts_ns, timeout_ns, side="left"))
                    if a_lo >= a_hi:
                        cancel = True
                        cancel_reason = (
                            f"ANTI_CHASE_TIMEOUT (no 1m bar within "
                            f"{self.config.risk.anti_chase_timeout_seconds}s)"
                        )
                    else:
                        b1_close_ts = m1.close_ts_et[a_lo]
                        elapsed_sec = float((b1_close_ts - bar_close_et).total_seconds())
                        cancel, cancel_reason = check_anti_chase_cancel(
                            signal_close=sig.signal_close,
                            bar_1m_high=float(m1.highs[a_lo]),
                            bar_1m_low=float(m1.lows[a_lo]),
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
                                session_rvol=_safe_rvol(sig.rvol_5m),
                                vwap_dist_atr=0.0,
                                hypothetical_r=0.0,
                                hypothetical_net_pnl=0.0,
                                entry_notional=0.0,
                                reject_reason=cancel_reason,
                            )
                        )
                        continue

                pos_structure: Literal["long_option", "debit_spread", "credit_spread"] = cast(
                    Literal["long_option", "debit_spread", "credit_spread"],
                    plan.position_spec.structure,
                )
                sizing = compute_asymmetric_position_size(
                    account_equity=current_equity,
                    direction=sig.direction,
                    gex_regime=gex_state.regime,
                    entry_limit_price=plan.entry_limit_price,
                    config=self.config,
                    has_gex_wall_magnet=ladder.has_gex_wall_magnet,
                    effective_daily_bias=eff_daily_bias,
                    max_risk_per_contract_usd=plan.max_risk_per_contract_usd,
                    entry_structure=pos_structure,
                )
                if not sizing.accepted:
                    rejected_trades.append(
                        RejectedTradeRecord(
                            symbol=sym,
                            direction="long" if sig.direction == "CALL" else "short",
                            session_date=sess_str,
                            entry_time=bar_close_et,
                            exit_time=bar_close_et,
                            session_rvol=_safe_rvol(sig.rvol_5m),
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
                right: OptionRight = (
                    plan.position_spec.legs[0].contract.right
                    if plan.position_spec.legs
                    else ("P" if sig.direction == "PUT" else "C")
                )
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
                    max_hold_minutes=plan.intended_max_hold_minutes,
                    dte_trading_at_entry=plan.dte_trading_sessions,
                    entry_structure=pos_structure,
                )
                legs_mult = 2 if plan.position_spec.short_strike is not None else 1
                entry_comm = (
                    float(sizing.contracts * legs_mult) * self.config.risk.commission_per_contract
                )
                entry_half_spreads = [
                    leg.contract.half_spread
                    for leg in plan.position_spec.legs
                    if math.isfinite(leg.contract.half_spread)
                ]
                init_half_spread = max(0.01, max(entry_half_spreads, default=0.01))
                init_iv = (
                    plan.position_spec.entry_iv
                    if (
                        math.isfinite(plan.position_spec.entry_iv)
                        and plan.position_spec.entry_iv > 0.0
                    )
                    else causal_iv
                )
                init_long_iv = init_iv
                init_short_iv = init_iv
                for leg in plan.position_spec.legs:
                    if math.isfinite(leg.contract.iv) and leg.contract.iv > 0.0:
                        if leg.side == "buy":
                            init_long_iv = leg.contract.iv
                        elif leg.side == "sell":
                            init_short_iv = leg.contract.iv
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
                    last_valid_iv=init_long_iv,
                    last_valid_short_iv=init_short_iv,
                    last_valid_iv_date=bar_close_et.date(),
                    last_valid_half_spread=init_half_spread,
                    max_risk_per_contract_usd=plan.max_risk_per_contract_usd,
                )
                peak_concurrent = max(peak_concurrent, len(active_positions))
                setup_sm.mark_signal_accepted(sig, sess_str)
                break

        # Flatten any open position remaining at the end of replay using the final RTH bar.
        for sym, act in list(active_positions.items()):
            df5 = norm_5m[sym]
            rth_positions = np.flatnonzero(sym_5m_arrays[sym].is_rth)
            end_row = int(rth_positions[-1]) if len(rth_positions) > 0 else (len(df5) - 1)
            end_bar_ts = cast(pd.Timestamp, df5.index[end_row])
            last_ts = to_et_timestamp(cast(pd.Timestamp, end_bar_ts + pd.Timedelta(minutes=5)))
            last_spot = float(df5["close"].iloc[end_row])
            sess_str = end_bar_ts.date().isoformat()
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
                port_end = self.chain_port
                if (
                    isinstance(
                        port_end,
                        (HistoricalChainFileAdapter, CausalSyntheticChainAdapter),
                    )
                    and is_rust_enabled()
                ):
                    if isinstance(port_end, HistoricalChainFileAdapter):
                        end_fast = port_end.mark_position_fast(
                            sym,
                            last_ts,
                            right=act.position.right,
                            expiration=act.position.expiration,
                            long_strike=act.position.long_strike,
                            short_strike=act.position.short_strike,
                            is_credit_spread=(act.position.entry_structure == "credit_spread"),
                            spot_price=last_spot,
                            entry_iv=act.last_valid_iv,
                            short_entry_iv=act.last_valid_short_iv,
                            risk_free_rate=self.config.layer1.risk_free_rate,
                            dividend_yield=self._effective_dividend_yield(use_calendar_time=True),
                            use_calendar_time=True,
                            min_dte=0,
                            max_dte=14,
                            require_exact_snapshot_ts=False,
                        )
                    else:
                        end_fast = port_end.mark_position_fast(
                            sym,
                            last_ts,
                            right=act.position.right,
                            expiration=act.position.expiration,
                            long_strike=act.position.long_strike,
                            short_strike=act.position.short_strike,
                            is_credit_spread=(act.position.entry_structure == "credit_spread"),
                            spot_price=last_spot,
                            causal_iv=causal_iv,
                            entry_iv=act.entry_iv,
                            short_entry_iv=None,
                            risk_free_rate=self.config.layer1.risk_free_rate,
                            dividend_yield=self._effective_dividend_yield(use_calendar_time=False),
                            use_calendar_time=False,
                            min_dte=0,
                            max_dte=14,
                        )
                    if end_fast is None:
                        raise RuntimeError("Unexpected None from mark_position_fast")
                    exit_px, exit_iv = end_fast[1], end_fast[2]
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

        if show_progress:
            print(
                f"[short-dte] progress: {total_sessions}/{total_sessions} sessions complete | "
                f"trades={len(accepted_trades)} rejected={len(rejected_trades)}"
            )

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
