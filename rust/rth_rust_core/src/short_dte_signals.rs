//! Exact causal signal alignment gates and closed-bar setup state machine.

use crate::short_dte_config::Layer2Config;

const NS_PER_MINUTE: i64 = 60_000_000_000;

#[inline]
fn py_min2(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

#[inline]
fn py_max2(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CallBreadthMode {
    TickStrict,
    CrossIndexImpulse,
    BreadthEtfVwap,
    TickOrNonTickFallback,
}

impl CallBreadthMode {
    pub(crate) fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "TICK_STRICT" => Ok(Self::TickStrict),
            "CROSS_INDEX_IMPULSE" => Ok(Self::CrossIndexImpulse),
            "BREADTH_ETF_VWAP" => Ok(Self::BreadthEtfVwap),
            "TICK_OR_NON_TICK_FALLBACK" => Ok(Self::TickOrNonTickFallback),
            _ => Err(format!("Invalid call_breadth_mode: '{s}'")),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum TradeDirection {
    Put,
    Call,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum SetupType {
    PutSetupA,
    PutSetupB,
    CallSetupA,
    CallSetupB,
}

impl SetupType {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::PutSetupA => "PUT_SETUP_A",
            Self::PutSetupB => "PUT_SETUP_B",
            Self::CallSetupA => "CALL_SETUP_A",
            Self::CallSetupB => "CALL_SETUP_B",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum LevelKind {
    IntradayVwap,
    AvwapLowerHighC,
    Pdh,
    Onh,
    UpperHvn,
    Pdl,
    Onl,
    Orl15,
    ClimaxLowB,
    AvwapClimaxLowB,
    Orh15,
}

impl LevelKind {
    #[inline]
    pub(crate) const fn is_macro_pivot_stop(self) -> bool {
        matches!(
            self,
            Self::Pdl | Self::Pdh | Self::ClimaxLowB | Self::AvwapClimaxLowB
        )
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct RustSetupSignal {
    pub sym_idx: usize,
    pub bar_ts_ns: i64,
    pub direction: TradeDirection,
    pub setup_type: SetupType,
    pub reference_level_kind: LevelKind,
    pub chart_invalidation_level: f64,
    pub signal_close: f64,
    pub rvol_5m: f64,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct RustClosedBarContext {
    pub sym_idx: usize,
    pub session_ord: i32,
    pub bar_ts_ns: i64,
    pub bar_timeframe_minutes: i32,
    pub is_closed_bar: bool,
    pub open_5m: f64,
    pub high_5m: f64,
    pub low_5m: f64,
    pub close_5m: f64,
    pub prev_open_5m: f64,
    pub prev_high_5m: f64,
    pub prev_low_5m: f64,
    pub prev_close_5m: f64,
    pub rvol_5m: f64,
    pub intraday_vwap: f64,
    pub vwap_plus2: f64,
    pub vwap_minus2: f64,
    pub pdh: Option<f64>,
    pub pdl: Option<f64>,
    pub onh: Option<f64>,
    pub onl: Option<f64>,
    pub orh_15: Option<f64>,
    pub orl_15: Option<f64>,
    pub or_mid: Option<f64>,
    pub avwap_climax_low_b: Option<f64>,
    pub avwap_lower_high_c: Option<f64>,
    pub climax_low_b_price: Option<f64>,
    pub upper_hvn_edge: Option<f64>,
    pub paired_spot: Option<f64>,
    pub paired_vwap: Option<f64>,
    pub paired_reclaim_pivot: Option<f64>,
    pub primary_reclaim_pivot: Option<f64>,
    pub vix_close: Option<f64>,
    pub vix_vwap: Option<f64>,
    pub vix_rising_2bars: bool,
    pub tick_close: Option<f64>,
    pub tick_3bar_avg: Option<f64>,
    pub primary_ret_nbar: Option<f64>,
    pub paired_ret_nbar: Option<f64>,
    pub breadth_close: Option<f64>,
    pub breadth_vwap: Option<f64>,
    pub breadth_ret_nbar: Option<f64>,
    pub primary_session_open: Option<f64>,
    pub paired_session_open: Option<f64>,
    pub breadth_session_open: Option<f64>,
    pub spread_ratio_5m: Option<f64>,
    pub clv_5m: Option<f64>,
    pub upper_wick_ratio_5m: Option<f64>,
    pub lower_wick_ratio_5m: Option<f64>,
    pub prev_rvol_5m: Option<f64>,
}

/// Section 3.1 VWAP +/- 2 sigma overextension guard matching ``signals.check_overextension_guard``.
#[inline]
pub(crate) fn check_overextension_guard(
    direction: TradeDirection,
    close_5m: f64,
    vwap_plus2: f64,
    vwap_minus2: f64,
) -> bool {
    if direction == TradeDirection::Put && vwap_minus2.is_finite() && close_5m < vwap_minus2 {
        return false;
    }
    if direction == TradeDirection::Call && vwap_plus2.is_finite() && close_5m > vwap_plus2 {
        return false;
    }
    true
}

/// Section 3.3 Put Alignment Gate matching ``signals.evaluate_put_alignment_gate``.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_put_alignment_gate(
    paired_spot: Option<f64>,
    paired_vwap: Option<f64>,
    vix_close: Option<f64>,
    vix_vwap: Option<f64>,
    vix_rising_2bars: bool,
    put_require_breadth_below_vwap: bool,
    breadth_close: Option<f64>,
    breadth_vwap: Option<f64>,
) -> bool {
    let (Some(ps), Some(pv)) = (paired_spot, paired_vwap) else {
        return false;
    };
    if !pv.is_finite() || ps >= pv {
        return false;
    }
    let vix_above = vix_close.is_some_and(|vc| {
        vix_vwap.is_some_and(|vv| vc.is_finite() && vv.is_finite() && vc > vv)
    });
    if !(vix_above || vix_rising_2bars) {
        return false;
    }
    if put_require_breadth_below_vwap {
        let (Some(bc), Some(bv)) = (breadth_close, breadth_vwap) else {
            return false;
        };
        if !bc.is_finite() || !bv.is_finite() || bc >= bv {
            return false;
        }
    }
    true
}

/// Section 3.3 Counter-Trend Call Alignment Gate matching ``signals.evaluate_call_alignment_gate``.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_call_alignment_gate(
    primary_spot: f64,
    primary_vwap: f64,
    primary_reclaim_pivot: Option<f64>,
    paired_spot: Option<f64>,
    paired_vwap: Option<f64>,
    paired_reclaim_pivot: Option<f64>,
    vix_close: Option<f64>,
    vix_vwap: Option<f64>,
    tick_close: Option<f64>,
    tick_3bar_avg: Option<f64>,
    tick_min: f64,
    vix_rising_2bars: bool,
    call_breadth_mode: CallBreadthMode,
    call_impulse_min_ret_pct: f64,
    primary_ret_nbar: Option<f64>,
    paired_ret_nbar: Option<f64>,
    breadth_close: Option<f64>,
    breadth_vwap: Option<f64>,
    breadth_ret_nbar: Option<f64>,
    call_breadth_allow_vwap_trend_pullback: bool,
    primary_session_open: Option<f64>,
    paired_session_open: Option<f64>,
    breadth_session_open: Option<f64>,
    call_max_vix_vwap_ratio: f64,
) -> bool {
    let (Some(vc), Some(vv)) = (vix_close, vix_vwap) else {
        return false;
    };
    if !vc.is_finite() || !vv.is_finite() {
        return false;
    }
    if call_max_vix_vwap_ratio <= 1.0 {
        if vc >= vv {
            return false;
        }
    } else {
        let vix_cap = vv * call_max_vix_vwap_ratio;
        if vc >= vix_cap {
            return false;
        }
        if vc >= vv && vix_rising_2bars {
            return false;
        }
    }

    let eff_mode = if call_breadth_mode == CallBreadthMode::TickOrNonTickFallback {
        let has_tick = tick_close.is_some_and(f64::is_finite)
            || tick_3bar_avg.is_some_and(f64::is_finite);
        if has_tick {
            CallBreadthMode::TickStrict
        } else if breadth_close.is_some() {
            CallBreadthMode::BreadthEtfVwap
        } else {
            CallBreadthMode::CrossIndexImpulse
        }
    } else {
        call_breadth_mode
    };

    if eff_mode == CallBreadthMode::TickStrict {
        let tick_ok = tick_close.is_some_and(|v| v.is_finite() && v >= tick_min)
            || tick_3bar_avg.is_some_and(|v| v.is_finite() && v >= tick_min);
        if !tick_ok {
            return false;
        }
    } else {
        if vix_rising_2bars {
            return false;
        }
        if !(primary_vwap.is_finite() && primary_spot > primary_vwap) {
            return false;
        }
        if !paired_spot.is_some_and(|ps| paired_vwap.is_some_and(|pv| pv.is_finite() && ps > pv)) {
            return false;
        }
        if eff_mode == CallBreadthMode::BreadthEtfVwap
            && !breadth_close.is_some_and(|bc| {
                breadth_vwap.is_some_and(|bv| bc.is_finite() && bv.is_finite() && bc > bv)
            })
        {
            return false;
        }
        let session_trend_ok = call_breadth_allow_vwap_trend_pullback
            && primary_spot.is_finite()
            && primary_session_open.is_some_and(|o| o.is_finite() && primary_spot > o)
            && paired_spot.is_some_and(|ps| {
                ps.is_finite()
                    && paired_session_open.is_some_and(|po| po.is_finite() && ps > po)
            })
            && (eff_mode != CallBreadthMode::BreadthEtfVwap
                || breadth_close.is_some_and(|bc| {
                    bc.is_finite()
                        && breadth_session_open.is_some_and(|bo| bo.is_finite() && bc > bo)
                }));
        if !session_trend_ok {
            if primary_ret_nbar.is_none_or(|r| !r.is_finite() || r < call_impulse_min_ret_pct) {
                return false;
            }
            if paired_ret_nbar.is_none_or(|r| !r.is_finite() || r < call_impulse_min_ret_pct) {
                return false;
            }
            if eff_mode == CallBreadthMode::BreadthEtfVwap
                && breadth_ret_nbar.is_none_or(|r| !r.is_finite() || r <= 0.0)
            {
                return false;
            }
        }
    }

    let primary_ok = (primary_vwap.is_finite() && primary_spot > primary_vwap)
        || primary_reclaim_pivot.is_some_and(|p| primary_spot > p);
    if !primary_ok {
        return false;
    }

    let (Some(ps), Some(pv)) = (paired_spot, paired_vwap) else {
        return false;
    };
    (pv.is_finite() && ps > pv) || paired_reclaim_pivot.is_some_and(|p| ps > p)
}

#[derive(Copy, Clone, Debug)]
struct PendingBreakdown {
    sym_idx: usize,
    level_kind: LevelKind,
    level_price: f64,
    bars_elapsed: i32,
    break_rvol: f64,
    min_approach_rvol: f64,
}

#[derive(Copy, Clone, Debug)]
struct RecentSweep {
    sym_idx: usize,
    level_kind: LevelKind,
    level_price: f64,
    bars_elapsed: i32,
}

/// Insertion-ordered state machine matching ``signals.SetupStateMachine`` bit-for-bit.
#[derive(Clone, Debug)]
pub(crate) struct RustSetupStateMachine {
    pending_breakdowns: Vec<PendingBreakdown>,
    recent_sweeps: Vec<RecentSweep>,
    vwap_pullback_fired_session: Vec<Option<i32>>,
    vwap_pullback_last_ts: Vec<Option<(i32, i64)>>,
}

impl RustSetupStateMachine {
    pub(crate) fn new(num_symbols: usize) -> Self {
        Self {
            pending_breakdowns: Vec::new(),
            recent_sweeps: Vec::new(),
            vwap_pullback_fired_session: vec![None; num_symbols],
            vwap_pullback_last_ts: vec![None; num_symbols],
        }
    }

    pub(crate) fn reset_session(&mut self, sym_idx: Option<usize>) {
        match sym_idx {
            None => {
                self.pending_breakdowns.clear();
                self.recent_sweeps.clear();
                self.vwap_pullback_fired_session.fill(None);
                self.vwap_pullback_last_ts.fill(None);
            }
            Some(idx) => {
                self.pending_breakdowns.retain(|pb| pb.sym_idx != idx);
                self.recent_sweeps.retain(|sw| sw.sym_idx != idx);
                if idx < self.vwap_pullback_fired_session.len() {
                    self.vwap_pullback_fired_session[idx] = None;
                }
                if idx < self.vwap_pullback_last_ts.len() {
                    self.vwap_pullback_last_ts[idx] = None;
                }
            }
        }
    }

    pub(crate) fn mark_signal_accepted(&mut self, signal: &RustSetupSignal, session_ord: i32) {
        if signal.setup_type == SetupType::CallSetupB
            && signal.reference_level_kind == LevelKind::IntradayVwap
        {
            if signal.sym_idx < self.vwap_pullback_fired_session.len() {
                self.vwap_pullback_fired_session[signal.sym_idx] = Some(session_ord);
                self.vwap_pullback_last_ts[signal.sym_idx] = Some((session_ord, signal.bar_ts_ns));
            }
        }
    }

    #[inline]
    fn stop_buffer(cfg: &Layer2Config, level_kind: LevelKind, spot: f64) -> f64 {
        let pct_buf = spot * cfg.chart_stop_buffer_pct;
        if level_kind.is_macro_pivot_stop() {
            py_max2(pct_buf, cfg.macro_pivot_stop_buffer_dollars)
        } else {
            pct_buf
        }
    }

    pub(crate) fn evaluate_bar(
        &mut self,
        cfg: &Layer2Config,
        call_breadth_mode: CallBreadthMode,
        ctx: &RustClosedBarContext,
        out: &mut Vec<RustSetupSignal>,
    ) {
        out.clear();
        if !ctx.is_closed_bar {
            return;
        }
        let sym_idx = ctx.sym_idx;

        let put_ext = check_overextension_guard(
            TradeDirection::Put,
            ctx.close_5m,
            ctx.vwap_plus2,
            ctx.vwap_minus2,
        );
        let call_ext = check_overextension_guard(
            TradeDirection::Call,
            ctx.close_5m,
            ctx.vwap_plus2,
            ctx.vwap_minus2,
        );
        let put_gate = evaluate_put_alignment_gate(
            ctx.paired_spot,
            ctx.paired_vwap,
            ctx.vix_close,
            ctx.vix_vwap,
            ctx.vix_rising_2bars,
            cfg.put_require_breadth_below_vwap,
            ctx.breadth_close,
            ctx.breadth_vwap,
        );
        let call_gate = evaluate_call_alignment_gate(
            ctx.close_5m,
            ctx.intraday_vwap,
            ctx.primary_reclaim_pivot,
            ctx.paired_spot,
            ctx.paired_vwap,
            ctx.paired_reclaim_pivot,
            ctx.vix_close,
            ctx.vix_vwap,
            ctx.tick_close,
            ctx.tick_3bar_avg,
            cfg.call_tick_min,
            ctx.vix_rising_2bars,
            call_breadth_mode,
            cfg.call_impulse_min_ret_pct,
            ctx.primary_ret_nbar,
            ctx.paired_ret_nbar,
            ctx.breadth_close,
            ctx.breadth_vwap,
            ctx.breadth_ret_nbar,
            cfg.call_breadth_allow_vwap_trend_pullback,
            ctx.primary_session_open,
            ctx.paired_session_open,
            ctx.breadth_session_open,
            cfg.call_max_vix_vwap_ratio,
        );

        // 1. PUT_SETUP_A — Failed Relief Bounce into Resistance
        if cfg.enable_put_setup_a {
            let mut res_levels: [(LevelKind, f64); 5] = [(LevelKind::IntradayVwap, 0.0); 5];
            let mut res_len = 0usize;
            if ctx.intraday_vwap.is_finite() {
                res_levels[res_len] = (LevelKind::IntradayVwap, ctx.intraday_vwap);
                res_len += 1;
            }
            if let Some(v) = ctx.avwap_lower_high_c {
                if v.is_finite() {
                    res_levels[res_len] = (LevelKind::AvwapLowerHighC, v);
                    res_len += 1;
                }
            }
            if let Some(v) = ctx.pdh {
                res_levels[res_len] = (LevelKind::Pdh, v);
                res_len += 1;
            }
            if let Some(v) = ctx.onh {
                res_levels[res_len] = (LevelKind::Onh, v);
                res_len += 1;
            }
            if let Some(v) = ctx.upper_hvn_edge {
                res_levels[res_len] = (LevelKind::UpperHvn, v);
                res_len += 1;
            }

            let bearish_engulfing = ctx.close_5m < ctx.open_5m
                && ctx.prev_close_5m > ctx.prev_open_5m
                && ctx.open_5m >= ctx.prev_close_5m
                && ctx.close_5m <= ctx.prev_open_5m;
            let lower_high_rejection =
                ctx.close_5m < ctx.open_5m && ctx.high_5m <= ctx.prev_high_5m;
            let vpa_upthrust_rejection = cfg.enable_put_setup_a_vpa_upthrust
                && ctx.prev_rvol_5m.is_some()
                && ctx.high_5m > ctx.prev_high_5m
                && ctx
                    .upper_wick_ratio_5m
                    .is_some_and(|w| w.is_finite() && w >= cfg.put_setup_a_upthrust_min_upper_wick)
                && ctx
                    .clv_5m
                    .is_some_and(|c| c.is_finite() && c <= cfg.put_setup_a_upthrust_max_clv)
                && ctx.rvol_5m.is_finite()
                && ctx.rvol_5m >= cfg.put_setup_a_upthrust_min_rvol;
            let put_a_rvol_ok = cfg.put_setup_a_min_rvol <= 0.0
                || (ctx.rvol_5m.is_finite() && ctx.rvol_5m >= cfg.put_setup_a_min_rvol);

            if (bearish_engulfing || lower_high_rejection || vpa_upthrust_rejection)
                && put_ext
                && put_gate
                && put_a_rvol_ok
            {
                let tol = cfg.resistance_tolerance_pct;
                for &(kind, lvl) in &res_levels[..res_len] {
                    let tagged =
                        ctx.high_5m >= lvl * (1.0 - tol) && ctx.high_5m <= lvl * (1.0 + tol) * 1.002;
                    if tagged && ctx.close_5m < lvl {
                        let swing_high = py_max2(ctx.high_5m, ctx.prev_high_5m);
                        let stop_lvl = swing_high + ctx.close_5m * cfg.chart_stop_buffer_pct;
                        out.push(RustSetupSignal {
                            sym_idx,
                            bar_ts_ns: ctx.bar_ts_ns,
                            direction: TradeDirection::Put,
                            setup_type: SetupType::PutSetupA,
                            reference_level_kind: kind,
                            chart_invalidation_level: stop_lvl,
                            signal_close: ctx.close_5m,
                            rvol_5m: ctx.rvol_5m,
                        });
                        break;
                    }
                }
            }
        }

        // 2. PUT_SETUP_B — Confirmed Support Breakdown & Two-Phase Retest State Machine
        let rvol_ok = ctx.rvol_5m.is_finite() && ctx.rvol_5m >= cfg.rvol_breakout_min;
        if !cfg.enable_put_setup_b {
            self.pending_breakdowns.retain(|pb| pb.sym_idx != sym_idx);
        } else {
            let mut support_levels: [(LevelKind, f64); 5] = [(LevelKind::Pdl, 0.0); 5];
            let mut sup_len = 0usize;
            if let Some(v) = ctx.pdl {
                support_levels[sup_len] = (LevelKind::Pdl, v);
                sup_len += 1;
            }
            if let Some(v) = ctx.onl {
                support_levels[sup_len] = (LevelKind::Onl, v);
                sup_len += 1;
            }
            if let Some(v) = ctx.orl_15 {
                support_levels[sup_len] = (LevelKind::Orl15, v);
                sup_len += 1;
            }
            if let Some(v) = ctx.climax_low_b_price {
                support_levels[sup_len] = (LevelKind::ClimaxLowB, v);
                sup_len += 1;
            }
            if let Some(v) = ctx.avwap_climax_low_b {
                if v.is_finite() {
                    support_levels[sup_len] = (LevelKind::AvwapClimaxLowB, v);
                    sup_len += 1;
                }
            }

            let mut put_b_emitted = false;
            self.pending_breakdowns.retain_mut(|pb| {
                if pb.sym_idx != sym_idx {
                    return true;
                }
                pb.bars_elapsed += 1;
                if pb.bars_elapsed > cfg.retest_max_bars || ctx.close_5m > pb.level_price {
                    return false;
                }
                let retest_floor = pb.level_price * (1.0 - cfg.retest_tolerance_pct);
                let touched_from_below = ctx.high_5m >= retest_floor;
                let bearish_close = ctx.close_5m < ctx.open_5m && ctx.close_5m < pb.level_price;
                let put_b_retest_rvol_ok = cfg.put_setup_b_retest_min_rvol <= 0.0
                    || (ctx.rvol_5m.is_finite() && ctx.rvol_5m >= cfg.put_setup_b_retest_min_rvol);
                // Evaluate dry-up BEFORE updating min_approach_rvol.
                let put_b_retest_dryup_ok = !cfg.put_setup_b_require_retest_volume_dryup
                    || (pb.break_rvol.is_finite()
                        && (pb.bars_elapsed == 1
                            || (pb.min_approach_rvol.is_finite()
                                && pb.min_approach_rvol < pb.break_rvol)));

                if !put_b_emitted
                    && touched_from_below
                    && bearish_close
                    && put_b_retest_rvol_ok
                    && put_b_retest_dryup_ok
                    && put_ext
                    && put_gate
                {
                    let stop_lvl =
                        pb.level_price + Self::stop_buffer(cfg, pb.level_kind, ctx.close_5m);
                    out.push(RustSetupSignal {
                        sym_idx,
                        bar_ts_ns: ctx.bar_ts_ns,
                        direction: TradeDirection::Put,
                        setup_type: SetupType::PutSetupB,
                        reference_level_kind: pb.level_kind,
                        chart_invalidation_level: stop_lvl,
                        signal_close: ctx.close_5m,
                        rvol_5m: ctx.rvol_5m,
                    });
                    put_b_emitted = true;
                    return false;
                }

                if ctx.rvol_5m.is_finite() {
                    pb.min_approach_rvol = py_min2(pb.min_approach_rvol, ctx.rvol_5m);
                }
                true
            });

            // Phase 1 breakdown detection (never fires PUT_SETUP_B on the break bar itself).
            if rvol_ok {
                for &(kind, lvl) in &support_levels[..sup_len] {
                    let already_pending = self
                        .pending_breakdowns
                        .iter()
                        .any(|pb| pb.sym_idx == sym_idx && pb.level_kind == kind);
                    if already_pending {
                        continue;
                    }
                    let broke_below = ctx.close_5m < lvl
                        && (ctx.prev_close_5m >= lvl || ctx.open_5m >= lvl || ctx.high_5m >= lvl);
                    if broke_below {
                        self.pending_breakdowns.push(PendingBreakdown {
                            sym_idx,
                            level_kind: kind,
                            level_price: lvl,
                            bars_elapsed: 0,
                            break_rvol: ctx.rvol_5m,
                            min_approach_rvol: f64::INFINITY,
                        });
                    }
                }
            }
        }

        // 3. CALL_SETUP_A — Liquidity-Sweep Double-Bottom Reclaim
        if !cfg.enable_call_setup_a {
            self.recent_sweeps.retain(|sw| sw.sym_idx != sym_idx);
        } else {
            let mut sweep_levels: [(LevelKind, f64); 4] = [(LevelKind::Pdl, 0.0); 4];
            let mut sw_len = 0usize;
            if let Some(v) = ctx.pdl {
                sweep_levels[sw_len] = (LevelKind::Pdl, v);
                sw_len += 1;
            }
            if let Some(v) = ctx.onl {
                sweep_levels[sw_len] = (LevelKind::Onl, v);
                sw_len += 1;
            }
            if cfg.include_orl15_in_call_setup_a {
                if let Some(v) = ctx.orl_15 {
                    sweep_levels[sw_len] = (LevelKind::Orl15, v);
                    sw_len += 1;
                }
            }
            if let Some(v) = ctx.climax_low_b_price {
                sweep_levels[sw_len] = (LevelKind::ClimaxLowB, v);
                sw_len += 1;
            }

            let mut call_a_emitted = false;
            let reclaim_rvol_ok = ctx.rvol_5m.is_finite() && ctx.rvol_5m >= cfg.rvol_reclaim_min;
            self.recent_sweeps.retain_mut(|sw| {
                if sw.sym_idx != sym_idx {
                    return true;
                }
                sw.bars_elapsed += 1;
                if sw.bars_elapsed > cfg.sweep_reclaim_max_bars {
                    return false;
                }
                let reclaimed_both = ctx.close_5m > sw.level_price
                    && ctx.intraday_vwap.is_finite()
                    && ctx.close_5m > ctx.intraday_vwap;
                if !call_a_emitted && reclaimed_both && reclaim_rvol_ok && call_ext && call_gate {
                    let lvl_stop =
                        sw.level_price - Self::stop_buffer(cfg, sw.level_kind, ctx.close_5m);
                    let stop_lvl = py_max2(lvl_stop, ctx.intraday_vwap);
                    out.push(RustSetupSignal {
                        sym_idx,
                        bar_ts_ns: ctx.bar_ts_ns,
                        direction: TradeDirection::Call,
                        setup_type: SetupType::CallSetupA,
                        reference_level_kind: sw.level_kind,
                        chart_invalidation_level: stop_lvl,
                        signal_close: ctx.close_5m,
                        rvol_5m: ctx.rvol_5m,
                    });
                    call_a_emitted = true;
                    return false;
                }
                true
            });

            if cfg.enable_call_setup_a_stopping_hammer && !call_a_emitted && call_ext && call_gate {
                let mut popped_kind: Option<LevelKind> = None;
                for &(kind, lvl) in &sweep_levels[..sw_len] {
                    if ctx.low_5m < lvl
                        && ctx.close_5m > lvl
                        && ctx.intraday_vwap.is_finite()
                        && ctx.close_5m > ctx.intraday_vwap
                        && ctx
                            .lower_wick_ratio_5m
                            .is_some_and(|w| w.is_finite() && w >= cfg.call_setup_a_hammer_min_lower_wick)
                        && ctx
                            .clv_5m
                            .is_some_and(|c| c.is_finite() && c >= cfg.call_setup_a_hammer_min_clv)
                        && ctx.rvol_5m.is_finite()
                        && ctx.rvol_5m >= cfg.call_setup_a_hammer_min_rvol
                    {
                        let stop_lvl = py_max2(
                            lvl - Self::stop_buffer(cfg, kind, ctx.close_5m),
                            ctx.intraday_vwap,
                        );
                        out.push(RustSetupSignal {
                            sym_idx,
                            bar_ts_ns: ctx.bar_ts_ns,
                            direction: TradeDirection::Call,
                            setup_type: SetupType::CallSetupA,
                            reference_level_kind: kind,
                            chart_invalidation_level: stop_lvl,
                            signal_close: ctx.close_5m,
                            rvol_5m: ctx.rvol_5m,
                        });
                        popped_kind = Some(kind);
                        break;
                    }
                }
                if let Some(kind) = popped_kind {
                    self.recent_sweeps
                        .retain(|sw| !(sw.sym_idx == sym_idx && sw.level_kind == kind));
                }
            }

            let sweep_rvol_ok = cfg.call_setup_a_sweep_min_rvol <= 0.0
                || (ctx.rvol_5m.is_finite() && ctx.rvol_5m >= cfg.call_setup_a_sweep_min_rvol);
            for &(kind, lvl) in &sweep_levels[..sw_len] {
                if sweep_rvol_ok && ctx.low_5m < lvl && ctx.close_5m <= lvl {
                    let already_present = self
                        .recent_sweeps
                        .iter()
                        .any(|sw| sw.sym_idx == sym_idx && sw.level_kind == kind);
                    if !already_present {
                        self.recent_sweeps.push(RecentSweep {
                            sym_idx,
                            level_kind: kind,
                            level_price: lvl,
                            bars_elapsed: 0,
                        });
                    }
                }
            }
        }

        // 4. CALL_SETUP_B — Post-Catalyst ORB / VWAP Pullback Hold
        if !cfg.enable_call_setup_b {
            if sym_idx < self.vwap_pullback_fired_session.len() {
                self.vwap_pullback_fired_session[sym_idx] = None;
                self.vwap_pullback_last_ts[sym_idx] = None;
            }
        } else if call_ext && call_gate && ctx.intraday_vwap.is_finite() {
            let sess_ord = ctx.session_ord;
            let pb_tol = cfg.vwap_pullback_tolerance_pct;
            let touched_vwap = ctx.low_5m <= ctx.intraday_vwap * (1.0 + pb_tol)
                && ctx.low_5m >= ctx.intraday_vwap * (1.0 - pb_tol * 3.0);
            let bullish_hold = ctx.close_5m > ctx.open_5m
                && ctx.close_5m > ctx.intraday_vwap
                && ctx.low_5m >= ctx.prev_low_5m * (1.0 - 0.0005);
            let call_b_rvol_ok = cfg.call_setup_b_min_rvol <= 0.0
                || (ctx.rvol_5m.is_finite() && ctx.rvol_5m >= cfg.call_setup_b_min_rvol);
            let pullback_not_latched = match cfg.vwap_pullback_cooldown_bars {
                None => self.vwap_pullback_fired_session[sym_idx] != Some(sess_ord),
                Some(cd_bars) => match self.vwap_pullback_last_ts[sym_idx] {
                    None => true,
                    Some((last_sess, last_ns)) => {
                        if last_sess != sess_ord {
                            true
                        } else {
                            let cooldown_ns = (ctx.bar_timeframe_minutes as i64)
                                .saturating_mul(cd_bars as i64)
                                .saturating_mul(NS_PER_MINUTE);
                            (ctx.bar_ts_ns - last_ns) >= cooldown_ns
                        }
                    }
                },
            };
            let pullback_dryup_ok = !cfg.call_setup_b_pullback_require_volume_dryup
                || ctx.prev_rvol_5m.is_some_and(|pr| {
                    pr.is_finite() && pr <= 1.0 && ctx.rvol_5m.is_finite() && ctx.rvol_5m > pr
                });
            let path1_ready = pullback_not_latched
                && touched_vwap
                && bullish_hold
                && call_b_rvol_ok
                && pullback_dryup_ok;

            let orb_clv_ok = cfg
                .call_setup_b_orb_min_clv
                .is_none_or(|min_c| ctx.clv_5m.is_some_and(|c| c.is_finite() && c >= min_c));
            let orb_spread_ok = cfg.call_setup_b_orb_min_spread_ratio.is_none_or(|min_s| {
                ctx.spread_ratio_5m
                    .is_some_and(|s| s.is_finite() && s >= min_s)
            });
            let orb_wick_ok = cfg.call_setup_b_orb_max_upper_wick.is_none_or(|max_w| {
                ctx.upper_wick_ratio_5m
                    .is_some_and(|w| w.is_finite() && w <= max_w)
            });
            let path2_ready = ctx.orh_15.is_some_and(|orh| {
                ctx.close_5m > orh
                    && ctx.prev_close_5m <= orh
                    && rvol_ok
                    && orb_clv_ok
                    && orb_spread_ok
                    && orb_wick_ok
            });

            if path1_ready || path2_ready {
                if path1_ready && !cfg.defer_vwap_pullback_latch_until_accepted {
                    self.vwap_pullback_fired_session[sym_idx] = Some(sess_ord);
                    self.vwap_pullback_last_ts[sym_idx] = Some((sess_ord, ctx.bar_ts_ns));
                }
                let stop_lvl = if cfg.call_setup_b_buffered_stop {
                    let stop_buf = ctx.close_5m * cfg.chart_stop_buffer_pct;
                    if path1_ready {
                        py_min2(
                            py_min2(ctx.low_5m, ctx.prev_low_5m),
                            ctx.intraday_vwap,
                        ) - stop_buf
                    } else {
                        py_min2(ctx.low_5m, ctx.orh_15.expect("path2_ready implies orh_15"))
                            - stop_buf
                    }
                } else {
                    let mut stop_c = ctx.intraday_vwap;
                    if let Some(or_mid) = ctx.or_mid {
                        if or_mid < ctx.close_5m {
                            stop_c = py_max2(stop_c, or_mid);
                        }
                    }
                    stop_c
                };
                let ref_kind = if path1_ready {
                    LevelKind::IntradayVwap
                } else {
                    LevelKind::Orh15
                };
                out.push(RustSetupSignal {
                    sym_idx,
                    bar_ts_ns: ctx.bar_ts_ns,
                    direction: TradeDirection::Call,
                    setup_type: SetupType::CallSetupB,
                    reference_level_kind: ref_kind,
                    chart_invalidation_level: stop_lvl,
                    signal_close: ctx.close_5m,
                    rvol_5m: ctx.rvol_5m,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_put_ctx() -> RustClosedBarContext {
        RustClosedBarContext {
            sym_idx: 0,
            session_ord: 739_000,
            bar_ts_ns: 1_700_000_000_000_000_000,
            bar_timeframe_minutes: 5,
            is_closed_bar: true,
            open_5m: 500.5,
            high_5m: 501.0,
            low_5m: 499.0,
            close_5m: 499.5,
            prev_open_5m: 500.0,
            prev_high_5m: 501.5,
            prev_low_5m: 499.5,
            prev_close_5m: 501.0,
            rvol_5m: 1.5,
            intraday_vwap: 501.0,
            vwap_plus2: 505.0,
            vwap_minus2: 495.0,
            pdh: None,
            pdl: Some(500.0),
            onh: None,
            onl: Some(500.1),
            orh_15: None,
            orl_15: None,
            or_mid: None,
            avwap_climax_low_b: None,
            avwap_lower_high_c: None,
            climax_low_b_price: None,
            upper_hvn_edge: None,
            paired_spot: Some(400.0),
            paired_vwap: Some(402.0),
            paired_reclaim_pivot: None,
            primary_reclaim_pivot: None,
            vix_close: Some(20.0),
            vix_vwap: Some(19.0),
            vix_rising_2bars: false,
            tick_close: Some(500.0),
            tick_3bar_avg: Some(450.0),
            primary_ret_nbar: Some(0.002),
            paired_ret_nbar: Some(0.002),
            breadth_close: Some(150.0),
            breadth_vwap: Some(151.0),
            breadth_ret_nbar: Some(0.001),
            primary_session_open: Some(498.0),
            paired_session_open: Some(399.0),
            breadth_session_open: Some(149.0),
            spread_ratio_5m: Some(1.0),
            clv_5m: Some(0.25),
            upper_wick_ratio_5m: Some(0.6),
            lower_wick_ratio_5m: Some(0.1),
            prev_rvol_5m: Some(0.9),
        }
    }

    fn base_call_ctx() -> RustClosedBarContext {
        let mut ctx = base_put_ctx();
        ctx.open_5m = 500.8;
        ctx.high_5m = 502.5;
        ctx.low_5m = 500.6;
        ctx.close_5m = 502.0;
        ctx.prev_open_5m = 500.7;
        ctx.prev_high_5m = 501.2;
        ctx.prev_low_5m = 500.65;
        ctx.prev_close_5m = 500.9;
        ctx.intraday_vwap = 501.0;
        ctx.paired_spot = Some(403.0);
        ctx.paired_vwap = Some(402.0);
        ctx.vix_close = Some(18.0);
        ctx.vix_vwap = Some(19.0);
        ctx.breadth_close = Some(152.0);
        ctx.breadth_vwap = Some(151.0);
        ctx.clv_5m = Some(0.8);
        ctx.lower_wick_ratio_5m = Some(0.7);
        ctx
    }

    #[test]
    fn test_overextension_and_alignment_gates() {
        assert!(!check_overextension_guard(TradeDirection::Put, 494.9, 505.0, 495.0));
        assert!(check_overextension_guard(TradeDirection::Put, 495.0, 505.0, 495.0));
        assert!(!check_overextension_guard(TradeDirection::Call, 505.1, 505.0, 495.0));
        assert!(check_overextension_guard(TradeDirection::Call, 505.0, 505.0, 495.0));
        assert!(check_overextension_guard(TradeDirection::Put, 400.0, f64::NAN, f64::NAN));

        // Put gate with breadth requirement.
        assert!(evaluate_put_alignment_gate(
            Some(400.0), Some(402.0), Some(20.0), Some(19.0), false, true, Some(149.0), Some(150.0)
        ));
        assert!(!evaluate_put_alignment_gate(
            Some(400.0), Some(402.0), Some(20.0), Some(19.0), false, true, Some(150.0), Some(150.0)
        ));
        // VIX rising 2 bars suffices even if VIX <= VIX VWAP.
        assert!(evaluate_put_alignment_gate(
            Some(400.0), Some(402.0), Some(18.0), Some(19.0), true, false, None, None
        ));

        // Call gate: TICK_OR_NON_TICK_FALLBACK falls through cleanly.
        assert!(evaluate_call_alignment_gate(
            502.0, 501.0, None, Some(403.0), Some(402.0), None, Some(18.0), Some(19.0),
            None, None, 400.0, false, CallBreadthMode::TickOrNonTickFallback, 0.0008,
            Some(0.001), Some(0.001), Some(152.0), Some(151.0), Some(0.001),
            false, None, None, None, 1.0,
        ));
        // Mild VIX pullback allowed when ratio > 1.0 and NOT rising 2 bars.
        assert!(evaluate_call_alignment_gate(
            502.0, 501.0, None, Some(403.0), Some(402.0), None, Some(19.2), Some(19.0),
            Some(500.0), None, 400.0, false, CallBreadthMode::TickStrict, 0.0008,
            None, None, None, None, None, false, None, None, None, 1.02,
        ));
        // Blocked when VIX rising 2 bars during mild VIX pullback.
        assert!(!evaluate_call_alignment_gate(
            502.0, 501.0, None, Some(403.0), Some(402.0), None, Some(19.2), Some(19.0),
            Some(500.0), None, 400.0, true, CallBreadthMode::TickStrict, 0.0008,
            None, None, None, None, None, false, None, None, None, 1.02,
        ));
        // Trend pullback bypasses impulse check in BREADTH_ETF_VWAP mode.
        assert!(evaluate_call_alignment_gate(
            502.0, 501.0, None, Some(403.0), Some(402.0), None, Some(18.0), Some(19.0),
            None, None, 400.0, false, CallBreadthMode::BreadthEtfVwap, 0.005,
            Some(0.0), Some(0.0), Some(152.0), Some(151.0), Some(-0.001),
            true, Some(500.0), Some(400.0), Some(150.0), 1.0,
        ));
    }

    #[test]
    fn test_put_b_insertion_order_non_breaking_and_dryup_ordering() {
        let mut cfg = Layer2Config::default();
        cfg.enable_put_setup_a = false;
        cfg.enable_call_setup_a = false;
        cfg.enable_call_setup_b = false;
        cfg.retest_max_bars = 3;
        cfg.put_setup_b_require_retest_volume_dryup = true;
        let mut sm = RustSetupStateMachine::new(1);
        let mut out = Vec::new();

        // Bar 0: break BOTH PDL (500.0) and ONL (500.1) with rvol=2.0.
        // Insertion order is PDL then ONL.
        let mut b0 = base_put_ctx();
        b0.open_5m = 500.5;
        b0.high_5m = 500.5;
        b0.low_5m = 499.0;
        b0.close_5m = 499.5;
        b0.prev_close_5m = 500.5;
        b0.rvol_5m = 2.0;
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b0, &mut out);
        assert!(out.is_empty());
        assert_eq!(sm.pending_breakdowns.len(), 2);
        assert_eq!(sm.pending_breakdowns[0].level_kind, LevelKind::Pdl);
        assert_eq!(sm.pending_breakdowns[1].level_kind, LevelKind::Onl);

        // Bar 1: retest fires on PDL (bars_elapsed=1 -> dryup ok even though min_approach_rvol=inf).
        // Use high_5m=499.9 (>= retest_floor 499.25, < PDL 500.0) and prev_close_5m=499.5 so Phase-1
        // does not immediately re-register PDL.
        // ONL must STILL advance bars_elapsed to 1 and record min_approach_rvol=2.5 (NOT break early!).
        let mut b1 = base_put_ctx();
        b1.open_5m = 499.8;
        b1.high_5m = 499.9;
        b1.low_5m = 499.2;
        b1.close_5m = 499.4;
        b1.prev_close_5m = 499.5;
        b1.rvol_5m = 2.5;
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b1, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].setup_type, SetupType::PutSetupB);
        assert_eq!(out[0].reference_level_kind, LevelKind::Pdl);
        // Macro pivot stop buffer is $1.00 on PDL.
        assert!((out[0].chart_invalidation_level - 501.0).abs() < 1e-12);
        // Secondary ONL entry MUST have progressed bars_elapsed=1 and min_approach_rvol=2.5!
        assert_eq!(sm.pending_breakdowns.len(), 1);
        assert_eq!(sm.pending_breakdowns[0].level_kind, LevelKind::Onl);
        assert_eq!(sm.pending_breakdowns[0].bars_elapsed, 1);
        assert!((sm.pending_breakdowns[0].min_approach_rvol - 2.5).abs() < 1e-12);

        // Bar 2: ONL retest with rvol=0.5 (retest_floor for ONL 500.1 is 499.34985).
        // Because dry-up is checked BEFORE updating min_approach_rvol (still 2.5 >= break_rvol 2.0),
        // it must NOT fire on bar 2!
        let mut b2 = b1;
        b2.rvol_5m = 0.5;
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b2, &mut out);
        assert!(out.is_empty());
        assert_eq!(sm.pending_breakdowns[0].bars_elapsed, 2);
        assert!((sm.pending_breakdowns[0].min_approach_rvol - 0.5).abs() < 1e-12);

        // Bar 3: now min_approach_rvol=0.5 < break_rvol=2.0 -> ONL fires!
        let mut b3 = b1;
        b3.rvol_5m = 1.0;
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b3, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].reference_level_kind, LevelKind::Onl);
        assert!(sm.pending_breakdowns.is_empty());

        // Verify Phase-1 DOES re-register a level if high_5m touches >= lvl on the firing bar.
        let mut b4 = base_put_ctx();
        b4.onl = None;
        b4.open_5m = 500.2;
        b4.high_5m = 500.2;
        b4.close_5m = 499.4;
        b4.prev_close_5m = 500.2;
        b4.rvol_5m = 2.0;
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b4, &mut out);
        assert!(out.is_empty());
        assert_eq!(sm.pending_breakdowns.len(), 1);
        let mut b5 = b4;
        b5.high_5m = 500.0; // touches PDL
        b5.rvol_5m = 2.0;
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b5, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].reference_level_kind, LevelKind::Pdl);
        assert_eq!(sm.pending_breakdowns.len(), 1);
        assert_eq!(sm.pending_breakdowns[0].bars_elapsed, 0);
    }

    #[test]
    fn test_call_a_stopping_hammer_pops_matching_sweep() {
        let mut cfg = Layer2Config::default();
        cfg.enable_put_setup_a = false;
        cfg.enable_put_setup_b = false;
        cfg.enable_call_setup_b = false;
        cfg.enable_call_setup_a_stopping_hammer = true;
        let mut sm = RustSetupStateMachine::new(1);
        let mut out = Vec::new();

        // Bar 0: record pending sweeps on PDL (500.0) and ONL (500.1).
        let mut b0 = base_call_ctx();
        b0.low_5m = 499.5;
        b0.close_5m = 499.8;
        b0.rvol_5m = 1.0;
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b0, &mut out);
        assert!(out.is_empty());
        assert_eq!(sm.recent_sweeps.len(), 2);

        // Bar 1: reclaim fails (rvol below reclaim_min? No, use low rvol? Hammer requires rvol>=1.5,
        // so set rvol_reclaim_min=5.0 so 2-phase reclaim doesn't fire and stopping hammer runs).
        cfg.rvol_reclaim_min = 5.0;
        let mut b1 = base_call_ctx();
        b1.low_5m = 499.9;
        b1.close_5m = 502.0;
        b1.rvol_5m = 2.0;
        b1.lower_wick_ratio_5m = Some(0.65);
        b1.clv_5m = Some(0.80);
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b1, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].setup_type, SetupType::CallSetupA);
        assert_eq!(out[0].reference_level_kind, LevelKind::Pdl);
        // PDL popped, ONL preserved with bars_elapsed incremented!
        assert_eq!(sm.recent_sweeps.len(), 1);
        assert_eq!(sm.recent_sweeps[0].level_kind, LevelKind::Onl);
        assert_eq!(sm.recent_sweeps[0].bars_elapsed, 1);
    }

    #[test]
    fn test_call_b_deferred_latch_and_cooldown() {
        let mut cfg = Layer2Config::default();
        cfg.enable_put_setup_a = false;
        cfg.enable_put_setup_b = false;
        cfg.enable_call_setup_a = false;
        cfg.defer_vwap_pullback_latch_until_accepted = true;
        cfg.vwap_pullback_cooldown_bars = Some(2);
        let mut sm = RustSetupStateMachine::new(1);
        let mut out = Vec::new();

        let b0 = base_call_ctx();
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b0, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].setup_type, SetupType::CallSetupB);
        assert_eq!(out[0].reference_level_kind, LevelKind::IntradayVwap);
        // Deferred -> NOT latched yet, fires again on identical bar.
        assert!(sm.vwap_pullback_last_ts[0].is_none());
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b0, &mut out);
        assert_eq!(out.len(), 1);

        // Accept signal -> latched for 2 bars (10 minutes).
        let accepted = out[0];
        sm.mark_signal_accepted(&accepted, b0.session_ord);

        let mut b1 = b0;
        b1.bar_ts_ns += 5 * NS_PER_MINUTE;
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b1, &mut out);
        assert!(out.is_empty());

        let mut b2 = b0;
        b2.bar_ts_ns += 10 * NS_PER_MINUTE;
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b2, &mut out);
        assert_eq!(out.len(), 1);

        // Disabling call_setup_b clears latches.
        cfg.enable_call_setup_b = false;
        sm.evaluate_bar(&cfg, CallBreadthMode::TickStrict, &b2, &mut out);
        assert!(out.is_empty());
        assert!(sm.vwap_pullback_fired_session[0].is_none());
        assert!(sm.vwap_pullback_last_ts[0].is_none());
    }
}
