//! Execution, target-ladder, time-gate, sizing, risk-tracker, stop, scaling, and
//! settlement kernels matching ``profile_and_execution.py``, ``regime.py``, ``telemetry.py``,
//! and ``runner.py`` bit-for-bit.

use crate::calendar::et_ord_time_to_utc_ns;
use crate::dte::{
    civil_from_unix_days, count_weekdays_half_open, date_ord_from_civil, trading_session_dte_impl,
    unix_days_from_civil, utc_ns_to_et, weekday_from_ord, ORDINAL_EPOCH_OFFSET,
};
use crate::gex::RustGexResult;
use crate::selection::{py_round_4, py_round_ties_even};
use crate::short_dte_config::{
    Layer1Config, Layer3Config, RiskLimitsConfig, ShortDteKernelConfig, SymbolAnchorsConfig,
};
use crate::short_dte_signals::{RustSetupSignal, TradeDirection};

const NS_PER_SEC: i64 = 1_000_000_000;
const TRADING_DAYS_PER_YEAR: f64 = 252.0;

#[inline]
pub(crate) fn round4_even(x: f64) -> f64 {
    py_round_4(x)
}

#[inline]
pub(crate) fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

#[inline]
pub(crate) fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Strictly parse integer ``YYYYMMDD`` to Python proleptic Gregorian ordinal.
pub(crate) fn parse_ymd_to_ord(ymd: i32) -> Result<i32, String> {
    if !(10_101..=99_991_231).contains(&ymd) {
        return Err(format!("Invalid YYYYMMDD date integer: {ymd}"));
    }
    let year = ymd / 10_000;
    let month = ((ymd / 100) % 100) as u32;
    let day = (ymd % 100) as u32;
    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) {
        return Err(format!("YYYYMMDD date out of range: {ymd}"));
    }
    let dim = days_in_month(year, month);
    if day < 1 || day > dim {
        return Err(format!("Invalid day {day} for {year:04}-{month:02} in {ymd}"));
    }
    Ok(date_ord_from_civil(year, month, day) as i32)
}

#[inline]
pub(crate) fn format_date_iso(date_ord: i32) -> String {
    let (y, m, d) = civil_from_unix_days(date_ord as i64 - ORDINAL_EPOCH_OFFSET);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Format UTC epoch nanoseconds as an ISO-8601 ``America/New_York`` timestamp string.
pub(crate) fn format_et_iso(utc_ns: i64) -> String {
    let et = utc_ns_to_et(utc_ns);
    let utc_secs = utc_ns.div_euclid(NS_PER_SEC);
    let sub_ns = utc_ns.rem_euclid(NS_PER_SEC);
    let et_unix_days = unix_days_from_civil(et.year, et.month, et.day);
    let et_secs_as_utc = et_unix_days * 86_400
        + (et.hour as i64) * 3600
        + (et.minute as i64) * 60
        + (et.second as i64);
    let off_secs = et_secs_as_utc - utc_secs;
    let off_sign = if off_secs < 0 { '-' } else { '+' };
    let off_abs = off_secs.abs();
    let off_h = off_abs / 3600;
    let off_m = (off_abs % 3600) / 60;
    if sub_ns == 0 {
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}{}{:02}:{:02}",
            et.year, et.month, et.day, et.hour, et.minute, et.second, off_sign, off_h, off_m
        )
    } else {
        let micros = sub_ns / 1_000;
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:06}{}{:02}:{:02}",
            et.year, et.month, et.day, et.hour, et.minute, et.second, micros, off_sign, off_h, off_m
        )
    }
}

#[inline]
pub(crate) fn safe_rvol(val: f64) -> f64 {
    if val.is_finite() {
        val
    } else {
        0.0
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum EntryStructure {
    LongOption,
    DebitSpread,
    CreditSpread,
}

impl EntryStructure {
    pub(crate) fn from_str(s: &str) -> Self {
        match s {
            "credit_spread" => Self::CreditSpread,
            "debit_spread" => Self::DebitSpread,
            _ => Self::LongOption,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::LongOption => "long_option",
            Self::DebitSpread => "debit_spread",
            Self::CreditSpread => "credit_spread",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct VolumeProfileSnap {
    pub poc: f64,
    pub vah: f64,
    pub val: f64,
    pub hvns: Vec<f64>,
    pub lvns: Vec<f64>,
}

impl VolumeProfileSnap {
    pub(crate) fn empty() -> Self {
        Self {
            poc: 0.0,
            vah: 0.0,
            val: 0.0,
            hvns: Vec::new(),
            lvns: Vec::new(),
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct EightyPercentSignal {
    pub active: bool,
    pub direction: Option<TradeDirection>,
    pub target_boundary: Option<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct TargetLadder {
    pub t1: f64,
    pub t2: f64,
    #[allow(dead_code)]
    pub runner: f64,
    pub t1_z_score: f64,
    pub traverses_lvn: bool,
    #[allow(dead_code)]
    pub inside_hvn: bool,
    pub driver_tag: &'static str,
    pub fib_confluence_flag: bool,
    pub has_gex_wall_magnet: bool,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct CalendarGateState {
    pub post_catalyst_observe_only: bool,
    pub prohibit_overnight_0_2_dte: bool,
    pub opex_pin_gate_active: bool,
    pub min_allowed_exp_ord: Option<i32>,
}

#[derive(Clone, Debug)]
pub(crate) struct TimeGateDecision {
    pub entries_allowed: bool,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub(crate) struct SizingDecision {
    pub accepted: bool,
    pub contracts: i64,
    pub max_debit_usd: f64,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub(crate) struct StopDecision {
    pub triggered: bool,
    pub layer: &'static str,
    pub exit_limit_price: f64,
    pub is_full_stop: bool,
}

impl StopDecision {
    #[inline]
    fn none() -> Self {
        Self {
            triggered: false,
            layer: "NONE",
            exit_limit_price: 0.0,
            is_full_stop: false,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct ScaleAction {
    pub tranche: &'static str,
    pub contracts_to_close: i64,
    pub move_stop_to_breakeven: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct OpenPosition {
    pub trade_id: String,
    pub symbol: String,
    pub vehicle: String,
    pub direction: TradeDirection,
    pub entry_ts_ns: i64,
    pub entry_date_ord: i32,
    pub dte_at_entry: i32,
    pub is_call: bool,
    pub long_strike: f64,
    pub short_strike: Option<f64>,
    pub exp_ord: i32,
    pub entry_fill_price: f64,
    pub initial_contracts: i64,
    pub remaining_contracts: i64,
    pub chart_invalidation_level: f64,
    pub t1_price: f64,
    pub t2_price: f64,
    pub max_hold_minutes: Option<i32>,
    pub dte_trading_at_entry: i32,
    pub entry_structure: EntryStructure,
    pub t1_done: bool,
    pub t2_done: bool,
    pub breakeven_stop_active: bool,
    pub profit_ratchet_active: bool,
    pub runner_lock_active: bool,
    pub locked_short_credit_per_share: f64,
    pub mfe_pct: f64,
    pub mae_pct: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct ActiveExecutionState {
    pub position: OpenPosition,
    pub signal: RustSetupSignal,
    pub ladder: TargetLadder,
    pub gex_regime: String,
    pub vix_entry: f64,
    pub tick_at_entry: f64,
    pub em_1d_dollars: f64,
    pub entry_iv: f64,
    pub entry_delta: f64,
    pub risk_budget_usd: f64,
    pub spot_entry: f64,
    pub total_commission_usd: f64,
    pub realized_cash_usd: f64,
    pub locked_short_credit: f64,
    pub weighted_exit_num: f64,
    pub weighted_exit_den: i64,
    pub tranche_events: Vec<&'static str>,
    pub time_to_t1_minutes: Option<f64>,
    pub last_valid_iv: f64,
    pub last_valid_short_iv: f64,
    pub last_valid_iv_date_ord: i32,
    pub last_valid_half_spread: f64,
    pub max_risk_per_contract_usd: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct RustTradeRecord {
    pub symbol: String,
    pub direction: String,
    pub session_date: String,
    pub trigger_time_ns: i64,
    pub entry_time_ns: i64,
    pub exit_time_ns: i64,
    pub entry_price: f64,
    pub entry_fill_price: f64,
    pub stop_price: f64,
    pub risk_per_share: f64,
    pub atr14: f64,
    pub session_rvol: f64,
    pub bar_rvol: f64,
    pub vwap_dist_atr: f64,
    pub disp_atr: f64,
    pub shares: i64,
    pub risk_shares: i64,
    pub max_vol_shares: i64,
    pub volume_capped: bool,
    pub planned_dollar_risk: f64,
    pub actual_dollar_risk: f64,
    pub gross_pnl: f64,
    pub commission: f64,
    pub net_pnl: f64,
    pub r_multiple: f64,
    pub mfe_r: f64,
    pub mae_r: f64,
    pub bars_held: i64,
    pub scale1_hit: bool,
    pub scale2_hit: bool,
    pub exit_reason: String,
    pub entry_notional: f64,
    pub instrument: String,
    pub option_structure: String,
    pub contracts: i64,
    pub dte: i32,
    pub entry_iv: f64,
    pub entry_delta: f64,
    pub long_strike: f64,
    pub short_strike: Option<f64>,
    pub entry_credit_debit: f64,
    pub max_risk: f64,
    pub exit_session_ord: i32,
}

#[derive(Clone, Debug)]
pub(crate) struct RustRejectedTradeRecord {
    pub symbol: String,
    pub direction: String,
    pub session_date: String,
    pub entry_time_ns: i64,
    pub exit_time_ns: i64,
    pub session_rvol: f64,
    pub vwap_dist_atr: f64,
    pub hypothetical_r: f64,
    pub hypothetical_net_pnl: f64,
    pub entry_notional: f64,
    pub reject_reason: String,
}

#[derive(Clone, Debug)]
pub(crate) struct RustTradeTelemetryRecord {
    pub trade_id: String,
    pub symbol: String,
    pub vehicle: String,
    pub direction: String,
    pub setup_type: String,
    pub driver_tag: String,
    pub fib_confluence_flag: bool,
    pub gex_regime: String,
    pub dte_at_entry: i32,
    pub entry_timestamp_et: String,
    pub exit_timestamp_et: String,
    pub spot_entry: f64,
    pub spot_exit: f64,
    pub vix_entry: f64,
    pub vix_exit: f64,
    pub tick_at_entry: f64,
    pub rvol_5m_at_entry: f64,
    pub em_1d_dollars: f64,
    pub target_t1_em_multiple: f64,
    pub entry_delta: f64,
    pub entry_iv: f64,
    pub exit_iv: f64,
    pub entry_fill_mid: f64,
    pub weighted_exit_mid: f64,
    pub contracts: i64,
    pub realized_pnl_usd: f64,
    pub realized_pnl_pct: f64,
    pub risk_budget_usd: f64,
    pub r_multiple: f64,
    pub time_to_t1_minutes: Option<f64>,
    pub mae_pct: f64,
    pub mfe_pct: f64,
    pub exit_reason: String,
    pub vega_theta_efficiency: Option<f64>,
}

#[inline]
pub(crate) fn check_inside_hvn(spot: f64, hvns: &[f64], tolerance_pct: f64) -> (bool, Option<f64>) {
    for &h in hvns {
        if h > 0.0 && (spot - h).abs() / h <= tolerance_pct {
            return (true, Some(h));
        }
    }
    (false, None)
}

pub(crate) fn evaluate_80_percent_rule(
    prior_val: f64,
    prior_vah: f64,
    today_rth_open: f64,
    closed_30m_closes: &[f64],
) -> Option<EightyPercentSignal> {
    if prior_vah <= prior_val {
        return None;
    }
    if closed_30m_closes.len() < 2 {
        return Some(EightyPercentSignal {
            active: false,
            direction: None,
            target_boundary: None,
        });
    }
    let n = closed_30m_closes.len();
    let both_inside = closed_30m_closes[n - 2] >= prior_val
        && closed_30m_closes[n - 2] <= prior_vah
        && closed_30m_closes[n - 1] >= prior_val
        && closed_30m_closes[n - 1] <= prior_vah;
    if !both_inside {
        return Some(EightyPercentSignal {
            active: false,
            direction: None,
            target_boundary: None,
        });
    }
    if today_rth_open > prior_vah {
        return Some(EightyPercentSignal {
            active: true,
            direction: Some(TradeDirection::Put),
            target_boundary: Some(prior_val),
        });
    }
    if today_rth_open < prior_val {
        return Some(EightyPercentSignal {
            active: true,
            direction: Some(TradeDirection::Call),
            target_boundary: Some(prior_vah),
        });
    }
    Some(EightyPercentSignal {
        active: false,
        direction: None,
        target_boundary: None,
    })
}

pub(crate) fn compute_fib_confluence(
    candidate_levels: &[f64],
    anchors: &SymbolAnchorsConfig,
    active_structural_levels: &[f64],
    enabled: bool,
    ratios: &[f64],
    tolerance_pct: f64,
) -> bool {
    if !enabled {
        return false;
    }
    let swing = anchors.macro_high_a.price - anchors.climax_low_b.price;
    if swing <= 0.0 {
        return false;
    }
    let c = anchors.lower_high_c.price;
    for &r in ratios {
        let fib = c - r * swing;
        if fib <= 0.0 {
            continue;
        }
        let near_structure = active_structural_levels
            .iter()
            .any(|&lvl| lvl > 0.0 && (fib - lvl).abs() / lvl <= tolerance_pct);
        let near_candidate = candidate_levels
            .iter()
            .any(|&lvl| lvl > 0.0 && (fib - lvl).abs() / lvl <= tolerance_pct);
        if near_structure && (candidate_levels.is_empty() || near_candidate) {
            return true;
        }
    }
    false
}

#[inline]
pub(crate) fn compute_expected_move_1d(
    prior_close: f64,
    em_iv: f64,
    straddle_1d: Option<f64>,
    straddle_em_factor: f64,
) -> f64 {
    if let Some(s) = straddle_1d {
        if s > 0.0 {
            return straddle_em_factor * s;
        }
    }
    prior_close * em_iv * (1.0_f64 / TRADING_DAYS_PER_YEAR).sqrt()
}

/// Matching ``regime.evaluate_target_reachability`` verbatim with default ``Layer1Config``.
#[inline]
pub(crate) fn evaluate_target_reachability_default(
    spot_price: f64,
    target_price: f64,
    em_1sigma: f64,
    is_t1: bool,
) -> (bool, f64) {
    let def = Layer1Config::default();
    if em_1sigma <= 1e-12 || !em_1sigma.is_finite() {
        return (false, f64::INFINITY);
    }
    let z = (target_price - spot_price).abs() / em_1sigma;
    if z <= def.z_high_prob_max || z <= def.z_standard_max {
        (true, z)
    } else if z <= def.z_stretch_max {
        (!is_t1, z)
    } else {
        (false, z)
    }
}

#[inline]
fn is_positive_gex(regime: &str) -> bool {
    regime == "POSITIVE_GEX" || regime == "POSITIVE_GEX_PROXY"
}

#[inline]
fn is_negative_gex(regime: &str) -> bool {
    regime == "NEGATIVE_GEX" || regime == "NEGATIVE_GEX_PROXY"
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_target_ladder(
    direction: TradeDirection,
    spot: f64,
    em_1sigma: f64,
    prior_profile: &VolumeProfileSnap,
    composite_profile: &VolumeProfileSnap,
    gex_state: Option<&RustGexResult>,
    eighty_pct_signal: Option<EightyPercentSignal>,
    macro_levels: &[f64],
    fib_confluence_flag: bool,
    cfg: &Layer3Config,
) -> Option<TargetLadder> {
    let front_run = cfg.vp_front_run_dollars;
    let min_wall_room = cfg.min_wall_t1_room_em_mult * em_1sigma;

    let mut combined_hvns: Vec<f64> =
        Vec::with_capacity(prior_profile.hvns.len() + composite_profile.hvns.len());
    combined_hvns.extend_from_slice(&prior_profile.hvns);
    combined_hvns.extend_from_slice(&composite_profile.hvns);
    combined_hvns.sort_by(f64::total_cmp);
    combined_hvns.dedup_by(|a, b| *a == *b);

    let (inside_hvn, _) = check_inside_hvn(spot, &combined_hvns, cfg.vp_inside_hvn_tolerance_pct);

    let (t1, t2, runner, traverses_lvn) = if direction == TradeDirection::Put {
        let mut t1_cands: Vec<f64> = vec![spot - 0.5 * em_1sigma];
        if prior_profile.poc > 0.0 && prior_profile.poc < spot - front_run {
            let cand = prior_profile.poc + front_run;
            if !cfg.enforce_min_t1_room_on_profile_nodes || (spot - cand) >= min_wall_room {
                t1_cands.push(cand);
            }
        }
        for &h in &combined_hvns {
            if h > 0.0 && h < spot - front_run {
                let cand = h + front_run;
                if !cfg.enforce_min_t1_room_on_profile_nodes || (spot - cand) >= min_wall_room {
                    t1_cands.push(cand);
                }
            }
        }
        if cfg.front_run_intraday_walls_t1 {
            if let Some(gex) = gex_state {
                if is_positive_gex(&gex.regime) {
                    if let Some(ipw) = gex.intraday_put_wall {
                        let wall_t1 = ipw + front_run;
                        if (spot - wall_t1) <= 0.0 || (spot - wall_t1) < min_wall_room {
                            return None;
                        }
                        t1_cands.push(wall_t1);
                    }
                }
            }
        }
        let t1_val = t1_cands
            .into_iter()
            .filter(|&c| c < spot)
            .fold(f64::NEG_INFINITY, f64::max);
        let t1_val = if t1_val.is_finite() {
            t1_val
        } else {
            spot - 0.5 * em_1sigma
        };

        let mut t2_cands: Vec<f64> = vec![spot - em_1sigma];
        if let Some(gex) = gex_state {
            if let Some(pw) = gex.put_wall {
                if pw < t1_val {
                    t2_cands.push(pw);
                }
            }
        }
        if let Some(ep) = eighty_pct_signal {
            if ep.active && ep.direction == Some(TradeDirection::Put) {
                if let Some(tb) = ep.target_boundary {
                    if tb < t1_val {
                        t2_cands.push(tb);
                    }
                }
            }
        }
        for &m in macro_levels {
            if m > 0.0 && m < t1_val {
                t2_cands.push(m);
            }
        }
        let t2_val = t2_cands
            .into_iter()
            .filter(|&c| c < t1_val)
            .fold(f64::NEG_INFINITY, f64::max);
        let t2_val = if t2_val.is_finite() {
            t2_val
        } else {
            spot - em_1sigma
        };
        let runner_val = (t2_val - 0.25 * em_1sigma).min(spot - 1.5 * em_1sigma);
        let trav = prior_profile
            .lvns
            .iter()
            .chain(composite_profile.lvns.iter())
            .any(|&lvn| t1_val <= lvn && lvn <= spot);
        (t1_val, t2_val, runner_val, trav)
    } else {
        let mut t1_cands: Vec<f64> = vec![spot + 0.5 * em_1sigma];
        if prior_profile.poc > spot + front_run {
            let cand = prior_profile.poc - front_run;
            if !cfg.enforce_min_t1_room_on_profile_nodes || (cand - spot) >= min_wall_room {
                t1_cands.push(cand);
            }
        }
        for &h in &combined_hvns {
            if h > spot + front_run {
                let cand = h - front_run;
                if !cfg.enforce_min_t1_room_on_profile_nodes || (cand - spot) >= min_wall_room {
                    t1_cands.push(cand);
                }
            }
        }
        if cfg.front_run_intraday_walls_t1 {
            if let Some(gex) = gex_state {
                if let Some(icw) = gex.intraday_call_wall {
                    if cfg.call_wall_front_run_positive_gex_only {
                        if is_positive_gex(&gex.regime) && icw > spot {
                            let wall_t1 = icw - front_run;
                            if (wall_t1 - spot) <= 0.0 || (wall_t1 - spot) < min_wall_room {
                                return None;
                            }
                            t1_cands.push(wall_t1);
                        }
                    } else {
                        let wall_t1 = icw - front_run;
                        if (wall_t1 - spot) <= 0.0 || (wall_t1 - spot) < min_wall_room {
                            return None;
                        }
                        t1_cands.push(wall_t1);
                    }
                }
            }
        }
        let t1_val = t1_cands
            .into_iter()
            .filter(|&c| c > spot)
            .fold(f64::INFINITY, f64::min);
        let t1_val = if t1_val.is_finite() {
            t1_val
        } else {
            spot + 0.5 * em_1sigma
        };

        let mut t2_cands: Vec<f64> = vec![spot + em_1sigma];
        if let Some(gex) = gex_state {
            if let Some(cw) = gex.call_wall {
                if cw > t1_val {
                    t2_cands.push(cw);
                }
            }
        }
        if let Some(ep) = eighty_pct_signal {
            if ep.active && ep.direction == Some(TradeDirection::Call) {
                if let Some(tb) = ep.target_boundary {
                    if tb > t1_val {
                        t2_cands.push(tb);
                    }
                }
            }
        }
        for &m in macro_levels {
            if m > t1_val {
                t2_cands.push(m);
            }
        }
        let t2_val = t2_cands
            .into_iter()
            .filter(|&c| c > t1_val)
            .fold(f64::INFINITY, f64::min);
        let t2_val = if t2_val.is_finite() {
            t2_val
        } else {
            spot + em_1sigma
        };
        let runner_val = (t2_val + 0.25 * em_1sigma).max(spot + 1.5 * em_1sigma);
        let trav = prior_profile
            .lvns
            .iter()
            .chain(composite_profile.lvns.iter())
            .any(|&lvn| spot <= lvn && lvn <= t1_val);
        (t1_val, t2_val, runner_val, trav)
    };

    // Match profile_and_execution.py:1181 verbatim (default Layer1Config thresholds).
    let (passed, z_score) = evaluate_target_reachability_default(spot, t1, em_1sigma, true);
    if !passed {
        return None;
    }

    let mut magnet_wall: Option<f64> = None;
    if let Some(gex) = gex_state {
        if is_negative_gex(&gex.regime) {
            magnet_wall = if direction == TradeDirection::Put {
                gex.intraday_put_wall.or(gex.put_wall)
            } else {
                gex.intraday_call_wall.or(gex.call_wall)
            };
        }
    }
    let has_gex_wall_magnet = magnet_wall.is_some_and(|mw| {
        (spot - mw).abs() <= cfg.wall_break_proximity_dollars
            || (t1 - mw).abs() <= cfg.wall_break_proximity_dollars
    });

    let driver_tag = if inside_hvn && !traverses_lvn {
        "INSIDE_HVN"
    } else if cfg.tag_wall_magnet_driver && has_gex_wall_magnet {
        "AVWAP_LIQ_LVN_WALL_MAGNET"
    } else {
        "AVWAP_LIQ_LVN"
    };

    Some(TargetLadder {
        t1,
        t2,
        runner,
        t1_z_score: z_score,
        traverses_lvn,
        inside_hvn,
        driver_tag,
        fib_confluence_flag,
        has_gex_wall_magnet,
    })
}

pub(crate) fn resolve_execution_symbol(
    symbol: &str,
    vehicle: &str,
    account_equity: f64,
    large_account_spx_threshold: f64,
) -> String {
    let sym = symbol.trim().to_ascii_uppercase();
    if vehicle == "ETF" {
        return sym;
    }
    if sym == "SPY" {
        return if account_equity >= large_account_spx_threshold {
            "SPX".to_string()
        } else {
            "XSP".to_string()
        };
    }
    if sym == "QQQ" {
        return "XND".to_string();
    }
    sym
}

pub(crate) fn evaluate_time_gate(
    as_of_utc_ns: i64,
    dte_trading_sessions: i32,
    is_a_plus_lvn_avwap: bool,
    has_gex_wall_magnet: bool,
    calendar_gate: Option<&CalendarGateState>,
    cfg: &ShortDteKernelConfig,
) -> TimeGateDecision {
    if calendar_gate.is_some_and(|cg| cg.post_catalyst_observe_only) {
        return TimeGateDecision {
            entries_allowed: false,
            reason: "Post-08:30 ET catalyst settlement OBSERVE_ONLY".to_string(),
        };
    }
    let et = utc_ns_to_et(as_of_utc_ns);
    let t_now = (et.hour * 3600 + et.minute * 60 + et.second) as i32;

    if t_now >= cfg.hard_0dte_flatten_sec {
        return TimeGateDecision {
            entries_allowed: false,
            reason: ">= 15:30 ET HARD_0DTE_FLATTEN".to_string(),
        };
    }
    if t_now >= cfg.exits_only_start_sec {
        return TimeGateDecision {
            entries_allowed: false,
            reason: "15:15-15:29:59 ET EXITS_ONLY".to_string(),
        };
    }
    if t_now >= cfg.prime_window_2_start_sec {
        return TimeGateDecision {
            entries_allowed: true,
            reason: "14:00-15:14:59 ET PRIME_WINDOW_2".to_string(),
        };
    }
    if t_now >= cfg.pre_afternoon_wait_start_sec {
        return TimeGateDecision {
            entries_allowed: false,
            reason: "13:30-13:59:59 ET PRE_AFTERNOON_WAIT".to_string(),
        };
    }
    if t_now >= cfg.midday_chop_start_sec {
        let entries_ok = dte_trading_sessions > 2;
        return TimeGateDecision {
            entries_allowed: entries_ok,
            reason: "11:30-13:29:59 ET MIDDAY_CHOP_BAN (0-2 DTE blocked; stops active)".to_string(),
        };
    }
    if t_now >= cfg.selective_trend_start_sec {
        let wall_ok = !cfg.risk.selective_trend_require_wall_magnet || has_gex_wall_magnet;
        let entries_ok = cfg.risk.allow_selective_trend_window && is_a_plus_lvn_avwap && wall_ok;
        let sel_reason = if !cfg.risk.allow_selective_trend_window {
            "10:45-11:29:59 ET SELECTIVE_TREND_BLOCKED (disabled by config)"
        } else if !wall_ok {
            "10:45-11:29:59 ET SELECTIVE_TREND_NO_WALL_MAGNET"
        } else {
            "10:45-11:29:59 ET SELECTIVE_TREND (A+ LVN + AVWAP only)"
        };
        return TimeGateDecision {
            entries_allowed: entries_ok,
            reason: sel_reason.to_string(),
        };
    }
    if t_now >= cfg.prime_window_1_start_sec {
        return TimeGateDecision {
            entries_allowed: true,
            reason: "09:45-10:44:59 ET PRIME_WINDOW_1".to_string(),
        };
    }
    if t_now >= cfg.observe_only_start_sec {
        return TimeGateDecision {
            entries_allowed: false,
            reason: "09:30-09:44:59 ET OBSERVE_ONLY".to_string(),
        };
    }
    TimeGateDecision {
        entries_allowed: false,
        reason: "Pre-09:30 ET market closed".to_string(),
    }
}

#[inline]
pub(crate) fn anti_chase_no_bar_reason(timeout_seconds: i32) -> String {
    format!("ANTI_CHASE_TIMEOUT (no 1m bar within {timeout_seconds}s)")
}

pub(crate) fn check_anti_chase_cancel(
    signal_close: f64,
    bar_1m_high: f64,
    bar_1m_low: f64,
    elapsed_seconds: f64,
    cfg: &RiskLimitsConfig,
) -> (bool, String) {
    if elapsed_seconds > (cfg.anti_chase_timeout_seconds as f64) {
        return (
            true,
            format!(
                "ANTI_CHASE_TIMEOUT ({elapsed_seconds:.0}s > {}s)",
                cfg.anti_chase_timeout_seconds
            ),
        );
    }
    if signal_close > 0.0 {
        let max_move_pct = (bar_1m_high - signal_close)
            .abs()
            .max((bar_1m_low - signal_close).abs())
            / signal_close;
        if max_move_pct > cfg.anti_chase_max_1m_move_pct {
            return (
                true,
                format!(
                    "ANTI_CHASE_MOVE ({:.3}% > {:.2}%)",
                    max_move_pct * 100.0,
                    cfg.anti_chase_max_1m_move_pct * 100.0
                ),
            );
        }
    }
    (false, "OK".to_string())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_asymmetric_position_size(
    account_equity: f64,
    direction: TradeDirection,
    gex_regime: &str,
    entry_limit_price: f64,
    cfg: &ShortDteKernelConfig,
    has_gex_wall_magnet: bool,
    effective_daily_bias: &str,
    max_risk_per_contract_usd: Option<f64>,
    entry_structure: EntryStructure,
) -> SizingDecision {
    let risk = &cfg.risk;
    let eff_wall_magnet = if direction == TradeDirection::Put
        && effective_daily_bias == "BULLISH"
        && cfg.layer1.disable_put_wall_magnet_boost_in_bull_trend
    {
        false
    } else {
        has_gex_wall_magnet
    };
    let base_alloc = if direction == TradeDirection::Put {
        risk.put_alloc_pct
    } else {
        risk.call_alloc_pct
    };
    let exempt_pos_gex_call = cfg.layer1.exempt_bull_trend_calls_from_positive_gex
        && direction == TradeDirection::Call
        && effective_daily_bias == "BULLISH";
    let mut mult = if is_positive_gex(gex_regime) && !exempt_pos_gex_call {
        cfg.layer1.positive_gex_sizing_mult
    } else {
        1.0
    };
    if direction == TradeDirection::Put && !eff_wall_magnet {
        if is_positive_gex(gex_regime) {
            mult = mult.min(risk.dead_zone_put_sizing_mult);
        } else {
            mult *= risk.dead_zone_put_sizing_mult;
        }
    }
    if (effective_daily_bias == "BEARISH" && direction == TradeDirection::Call)
        || (effective_daily_bias == "BULLISH" && direction == TradeDirection::Put)
    {
        mult *= cfg.layer1.counter_trend_sizing_mult;
    }

    if risk.sizing_mode == "STOP_RISK_PCT" {
        let contract_cost = max_risk_per_contract_usd
            .unwrap_or_else(|| entry_limit_price * (risk.contract_multiplier as f64));
        if !contract_cost.is_finite() || contract_cost <= 0.0 {
            return SizingDecision {
                accepted: false,
                contracts: 0,
                max_debit_usd: 0.0,
                reason: "Invalid non-positive contract risk cost".to_string(),
            };
        }
        if !account_equity.is_finite() || account_equity <= 0.0 {
            return SizingDecision {
                accepted: false,
                contracts: 0,
                max_debit_usd: 0.0,
                reason: "Invalid non-positive account equity".to_string(),
            };
        }
        let (stop_loss_per_contract_usd, eff_stop_frac) =
            if entry_structure == EntryStructure::CreditSpread {
                let credit_stop_usd = entry_limit_price
                    * (risk.contract_multiplier as f64)
                    * risk.credit_spread_stop_loss_mult.abs();
                if !credit_stop_usd.is_finite() || credit_stop_usd <= 0.0 {
                    return SizingDecision {
                        accepted: false,
                        contracts: 0,
                        max_debit_usd: 0.0,
                        reason: "Invalid non-positive credit spread stop risk".to_string(),
                    };
                }
                let sl = contract_cost.min(credit_stop_usd);
                (sl, sl / contract_cost)
            } else {
                let frac = if entry_structure == EntryStructure::DebitSpread {
                    risk.debit_spread_hard_stop_pct
                        .map(f64::abs)
                        .unwrap_or_else(|| {
                            if direction == TradeDirection::Put {
                                risk.put_hard_premium_stop_pct.abs()
                            } else {
                                risk.call_hard_premium_stop_pct.abs()
                            }
                        })
                } else if direction == TradeDirection::Put {
                    risk.put_hard_premium_stop_pct.abs()
                } else {
                    risk.call_hard_premium_stop_pct.abs()
                };
                (contract_cost * frac, frac)
            };
        if !stop_loss_per_contract_usd.is_finite()
            || stop_loss_per_contract_usd <= 0.0
            || !eff_stop_frac.is_finite()
            || eff_stop_frac <= 0.0
        {
            return SizingDecision {
                accepted: false,
                contracts: 0,
                max_debit_usd: 0.0,
                reason: "Invalid non-positive planned stop risk per contract".to_string(),
            };
        }
        let raw_stop_pct = if direction == TradeDirection::Put {
            risk.put_stop_risk_pct
        } else {
            risk.call_stop_risk_pct
        };
        let base_stop_risk_pct = raw_stop_pct.unwrap_or(base_alloc * eff_stop_frac);
        let eff_stop_risk_pct = base_stop_risk_pct * mult;
        let target_stop_risk_usd = account_equity * eff_stop_risk_pct;
        let contracts_by_risk = (target_stop_risk_usd / stop_loss_per_contract_usd).floor() as i64;
        let risk_debit_budget_usd = target_stop_risk_usd / eff_stop_frac;
        let (contracts, effective_debit_budget_usd, hard_notional_cap_opt) =
            if let Some(max_not_pct) = risk.max_position_notional_pct {
                let cap_usd = account_equity * max_not_pct;
                let contracts_by_cap = (cap_usd / contract_cost).floor() as i64;
                (
                    contracts_by_risk.min(contracts_by_cap),
                    risk_debit_budget_usd.min(cap_usd),
                    Some(cap_usd),
                )
            } else {
                (contracts_by_risk, risk_debit_budget_usd, None)
            };
        if contracts < 1 {
            let reason = match hard_notional_cap_opt {
                None => format!(
                    "contracts == 0 (stop_risk=${target_stop_risk_usd:.2} < stop_cost=${stop_loss_per_contract_usd:.2})"
                ),
                Some(cap_usd) => format!(
                    "contracts == 0 (stop_risk=${target_stop_risk_usd:.2} vs stop_cost=${stop_loss_per_contract_usd:.2}, cap=${cap_usd:.2} vs cost=${contract_cost:.2})"
                ),
            };
            return SizingDecision {
                accepted: false,
                contracts: 0,
                max_debit_usd: effective_debit_budget_usd,
                reason,
            };
        }
        return SizingDecision {
            accepted: true,
            contracts,
            max_debit_usd: effective_debit_budget_usd,
            reason: "SIZING_OK".to_string(),
        };
    }

    let eff_alloc = base_alloc * mult;
    let max_debit_usd = account_equity * eff_alloc;
    let contract_cost = max_risk_per_contract_usd
        .unwrap_or_else(|| entry_limit_price * (risk.contract_multiplier as f64));
    if !contract_cost.is_finite() || contract_cost <= 0.0 {
        return SizingDecision {
            accepted: false,
            contracts: 0,
            max_debit_usd,
            reason: "Invalid non-positive contract risk cost".to_string(),
        };
    }
    let contracts = (max_debit_usd / contract_cost).floor() as i64;
    if contracts < 1 {
        return SizingDecision {
            accepted: false,
            contracts: 0,
            max_debit_usd,
            reason: format!(
                "contracts == 0 (max_debit=${max_debit_usd:.2} < cost=${contract_cost:.2})"
            ),
        };
    }
    SizingDecision {
        accepted: true,
        contracts,
        max_debit_usd,
        reason: "SIZING_OK".to_string(),
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SessionRiskTracker {
    start_of_day_equity: f64,
    global_max_consecutive_stops: i32,
    global_daily_drawdown_pct: f64,
    call_max_stops_per_day: i32,
    consecutive_full_stops: i32,
    call_full_stops_today: i32,
    daily_realized_pnl_usd: f64,
}

impl SessionRiskTracker {
    pub(crate) fn new(start_of_day_equity: f64, cfg: &RiskLimitsConfig) -> Self {
        Self {
            start_of_day_equity,
            global_max_consecutive_stops: cfg.global_max_consecutive_stops,
            global_daily_drawdown_pct: cfg.global_daily_drawdown_pct,
            call_max_stops_per_day: cfg.call_max_stops_per_day,
            consecutive_full_stops: 0,
            call_full_stops_today: 0,
            daily_realized_pnl_usd: 0.0,
        }
    }

    pub(crate) fn reset_day(&mut self, new_equity: f64) {
        self.start_of_day_equity = new_equity;
        self.consecutive_full_stops = 0;
        self.call_full_stops_today = 0;
        self.daily_realized_pnl_usd = 0.0;
    }

    pub(crate) fn record_trade_close(
        &mut self,
        direction: TradeDirection,
        realized_pnl_usd: f64,
        is_full_stop: bool,
    ) {
        self.daily_realized_pnl_usd += realized_pnl_usd;
        if is_full_stop {
            self.consecutive_full_stops += 1;
            if direction == TradeDirection::Call {
                self.call_full_stops_today += 1;
            }
        } else if realized_pnl_usd > 0.0 {
            self.consecutive_full_stops = 0;
        }
    }

    pub(crate) fn can_open_trade(&self, direction: TradeDirection) -> (bool, String) {
        if self.consecutive_full_stops >= self.global_max_consecutive_stops {
            return (
                false,
                format!(
                    "GLOBAL_LOCKOUT: consecutive_full_stops={}",
                    self.consecutive_full_stops
                ),
            );
        }
        let dd_limit = -self.global_daily_drawdown_pct * self.start_of_day_equity;
        if self.daily_realized_pnl_usd <= dd_limit {
            return (
                false,
                format!(
                    "GLOBAL_LOCKOUT: daily_realized_pnl=${:.2} <= ${dd_limit:.2}",
                    self.daily_realized_pnl_usd
                ),
            );
        }
        if direction == TradeDirection::Call
            && self.call_full_stops_today >= self.call_max_stops_per_day
        {
            return (
                false,
                format!(
                    "CALL_LOCKOUT: call_full_stops_today={}",
                    self.call_full_stops_today
                ),
            );
        }
        (true, "OK".to_string())
    }
}

/// Exact RTH (09:30:00–16:00:00 ET, Mon–Fri) elapsed minutes matching
/// ``profile_and_execution.rth_minutes_between`` including microsecond precision.
pub(crate) fn rth_minutes_between(start_utc_ns: i64, end_utc_ns: i64) -> f64 {
    if end_utc_ns <= start_utc_ns {
        return 0.0;
    }
    let s_et = utc_ns_to_et(start_utc_ns);
    let e_et = utc_ns_to_et(end_utc_ns);
    let s_us = start_utc_ns.rem_euclid(NS_PER_SEC) / 1_000;
    let e_us = end_utc_ns.rem_euclid(NS_PER_SEC) / 1_000;

    let rth_open_min: f64 = 9.5 * 60.0;
    let rth_close_min: f64 = 16.0 * 60.0;
    let rth_day_min: f64 = 390.0;

    let s_mod = (s_et.hour as f64) * 60.0
        + (s_et.minute as f64)
        + (s_et.second as f64) / 60.0
        + (s_us as f64) / 60_000_000.0;
    let e_mod = (e_et.hour as f64) * 60.0
        + (e_et.minute as f64)
        + (e_et.second as f64) / 60.0
        + (e_us as f64) / 60_000_000.0;

    if s_et.date_ord == e_et.date_ord {
        if s_et.weekday >= 5 {
            return 0.0;
        }
        let lo = rth_open_min.max(s_mod);
        let hi = rth_close_min.min(e_mod);
        return 0.0_f64.max(hi - lo);
    }

    let start_rem = if s_et.weekday < 5 {
        0.0_f64.max(rth_close_min - rth_open_min.max(s_mod))
    } else {
        0.0
    };
    let end_elap = if e_et.weekday < 5 {
        0.0_f64.max(rth_close_min.min(e_mod) - rth_open_min)
    } else {
        0.0
    };
    let next_d = s_et.date_ord as i64 + 1;
    let end_d = e_et.date_ord as i64;
    let mid_bdays = if next_d < end_d {
        count_weekdays_half_open(next_d, end_d)
    } else {
        0
    };
    start_rem + (mid_bdays as f64) * rth_day_min + end_elap
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_three_layer_stops(
    position: &mut OpenPosition,
    as_of_utc_ns: i64,
    current_mark_mid: f64,
    current_bid: f64,
    spot_5m_close: Option<f64>,
    is_5m_bar_close: bool,
    execution_vehicle: &str,
    calendar_gate: Option<&CalendarGateState>,
    cfg: &ShortDteKernelConfig,
    update_excursions: bool,
    effective_daily_bias: Option<&str>,
    bar_5m_open: Option<f64>,
    bar_5m_rvol: Option<f64>,
    bar_5m_clv: Option<f64>,
    bar_5m_spread_ratio: Option<f64>,
    bar_5m_upper_wick_ratio: Option<f64>,
    bar_5m_lower_wick_ratio: Option<f64>,
    prev_5m_rvol: Option<f64>,
) -> StopDecision {
    let risk = &cfg.risk;
    let et = utc_ns_to_et(as_of_utc_ns);
    let t_now = (et.hour * 3600 + et.minute * 60 + et.second) as i32;
    let remaining_dte = position.exp_ord - et.date_ord;
    let remaining_trading_dte = trading_session_dte_impl(et.date_ord, position.exp_ord);
    let entry_trading_dte = position.dte_trading_at_entry;
    let eff_structure = position.entry_structure;
    let is_multiday_debit_spread = eff_structure == EntryStructure::DebitSpread
        && entry_trading_dte >= risk.multiday_spread_min_trading_dte;

    if eff_structure == EntryStructure::CreditSpread {
        let spread_width = position
            .short_strike
            .map(|sk| (sk - position.long_strike).abs())
            .unwrap_or(5.0);
        let btc_mkt_limit = spread_width
            .min(0.01_f64.max(round4_even(current_bid + risk.stop_marketable_limit_offset)));
        if remaining_dte <= 0 && execution_vehicle == "ETF" && t_now >= cfg.hard_0dte_flatten_sec {
            return StopDecision {
                triggered: true,
                layer: "EOD_0DTE_FLATTEN",
                exit_limit_price: btc_mkt_limit,
                is_full_stop: false,
            };
        }
        if calendar_gate.is_some_and(|cg| cg.prohibit_overnight_0_2_dte)
            && remaining_trading_dte <= risk.pre_catalyst_max_dte
        {
            return StopDecision {
                triggered: true,
                layer: "PRE_CATALYST_FLATTEN",
                exit_limit_price: btc_mkt_limit,
                is_full_stop: false,
            };
        }
        let unrealized_pct = if position.entry_fill_price > 0.0 {
            (position.entry_fill_price - current_mark_mid) / position.entry_fill_price
        } else {
            0.0
        };
        if update_excursions {
            position.mfe_pct = position.mfe_pct.max(unrealized_pct);
            position.mae_pct = position.mae_pct.min(unrealized_pct);
        }
        if position.breakeven_stop_active
            && current_mark_mid
                >= 0.01_f64.max(position.entry_fill_price - risk.breakeven_buffer_dollars) - 1e-9
        {
            return StopDecision {
                triggered: true,
                layer: "BREAKEVEN_STOP",
                exit_limit_price: btc_mkt_limit,
                is_full_stop: false,
            };
        }
        let hard_pct = -risk.credit_spread_stop_loss_mult.abs();
        if unrealized_pct <= hard_pct + 1e-9 {
            return StopDecision {
                triggered: true,
                layer: "HARD_PREMIUM_STOP",
                exit_limit_price: btc_mkt_limit,
                is_full_stop: true,
            };
        }
        if is_5m_bar_close {
            if let Some(s_close) = spot_5m_close {
                if risk.credit_spread_chart_stop_mode == "INTRADAY_5M" {
                    let breached = if position.direction == TradeDirection::Put {
                        s_close > position.chart_invalidation_level
                    } else {
                        s_close < position.chart_invalidation_level
                    };
                    if breached {
                        return StopDecision {
                            triggered: true,
                            layer: "CHART_STOP",
                            exit_limit_price: btc_mkt_limit,
                            is_full_stop: !position.t1_done,
                        };
                    }
                } else if risk.credit_spread_chart_stop_mode == "SHORT_STRIKE_TOUCH" {
                    if let Some(short_k) = position.short_strike {
                        let breached = if !position.is_call {
                            let trig = short_k * (1.0 + risk.credit_short_strike_stop_buffer_pct);
                            s_close <= trig
                        } else {
                            let trig = short_k * (1.0 - risk.credit_short_strike_stop_buffer_pct);
                            s_close >= trig
                        };
                        if breached {
                            return StopDecision {
                                triggered: true,
                                layer: "CHART_STOP",
                                exit_limit_price: btc_mkt_limit,
                                is_full_stop: !position.t1_done,
                            };
                        }
                    }
                }
            }
        }
        if risk.exit_spreads_on_bull_trend_loss
            && is_5m_bar_close
            && position.direction == TradeDirection::Call
            && effective_daily_bias.is_some_and(|b| b != "BULLISH")
            && et.date_ord > position.entry_date_ord
        {
            return StopDecision {
                triggered: true,
                layer: "DAILY_TREND_STOP",
                exit_limit_price: btc_mkt_limit,
                is_full_stop: false,
            };
        }
        let elapsed_rth_min = rth_minutes_between(position.entry_ts_ns, as_of_utc_ns);
        if !risk.disable_max_hold_on_credit_spreads {
            if let Some(mh) = position.max_hold_minutes {
                if elapsed_rth_min >= mh as f64 {
                    return StopDecision {
                        triggered: true,
                        layer: "MAX_HOLD_FLATTEN",
                        exit_limit_price: btc_mkt_limit,
                        is_full_stop: false,
                    };
                }
            }
        }
        return StopDecision::none();
    }

    let mkt_limit = 0.01_f64.max(round4_even(current_bid - risk.stop_marketable_limit_offset));

    if remaining_dte <= 0 && execution_vehicle == "ETF" && t_now >= cfg.hard_0dte_flatten_sec {
        return StopDecision {
            triggered: true,
            layer: "EOD_0DTE_FLATTEN",
            exit_limit_price: mkt_limit,
            is_full_stop: false,
        };
    }

    if calendar_gate.is_some_and(|cg| cg.prohibit_overnight_0_2_dte)
        && remaining_trading_dte <= risk.pre_catalyst_max_dte
    {
        return StopDecision {
            triggered: true,
            layer: "PRE_CATALYST_FLATTEN",
            exit_limit_price: mkt_limit,
            is_full_stop: false,
        };
    }

    let effective_mark = current_mark_mid + position.locked_short_credit_per_share;
    let unrealized_pct = if position.entry_fill_price > 0.0 {
        (effective_mark - position.entry_fill_price) / position.entry_fill_price
    } else {
        0.0
    };
    if update_excursions {
        position.mfe_pct = position.mfe_pct.max(unrealized_pct);
        position.mae_pct = position.mae_pct.min(unrealized_pct);
    }
    let is_zero_risk_locked = position.runner_lock_active
        && (position.entry_fill_price - position.locked_short_credit_per_share) <= 1e-9;

    let (ratchet_arm_pct, ratchet_floor_pct) = if position.direction == TradeDirection::Call {
        (
            risk.call_single_contract_ratchet_arm_pct
                .or(risk.single_contract_ratchet_arm_pct),
            risk.call_single_contract_ratchet_floor_pct
                .unwrap_or(risk.single_contract_ratchet_floor_pct),
        )
    } else {
        (
            risk.single_contract_ratchet_arm_pct,
            risk.single_contract_ratchet_floor_pct,
        )
    };
    if !is_zero_risk_locked
        && !(is_multiday_debit_spread && risk.disable_ratchet_on_multiday_spreads)
        && position.initial_contracts == 1
        && position.profit_ratchet_active
        && ratchet_arm_pct.is_some()
        && unrealized_pct <= ratchet_floor_pct + 1e-9
    {
        return StopDecision {
            triggered: true,
            layer: "PROFIT_RATCHET_STOP",
            exit_limit_price: mkt_limit,
            is_full_stop: false,
        };
    }

    if !is_zero_risk_locked
        && position.breakeven_stop_active
        && effective_mark <= position.entry_fill_price + risk.breakeven_buffer_dollars + 1e-9
    {
        let exit_px = if risk.intrabar_breakeven_stop {
            mkt_limit
        } else {
            0.01_f64.max(round4_even(current_bid))
        };
        return StopDecision {
            triggered: true,
            layer: "BREAKEVEN_STOP",
            exit_limit_price: exit_px,
            is_full_stop: false,
        };
    }

    let hard_pct = if position.short_strike.is_some() && !position.runner_lock_active {
        risk.debit_spread_hard_stop_pct.unwrap_or(
            if position.direction == TradeDirection::Put {
                risk.put_hard_premium_stop_pct
            } else {
                risk.call_hard_premium_stop_pct
            },
        )
    } else if position.direction == TradeDirection::Put {
        risk.put_hard_premium_stop_pct
    } else {
        risk.call_hard_premium_stop_pct
    };
    if !is_zero_risk_locked && unrealized_pct <= hard_pct + 1e-9 {
        return StopDecision {
            triggered: true,
            layer: "HARD_PREMIUM_STOP",
            exit_limit_price: mkt_limit,
            is_full_stop: true,
        };
    }

    if is_5m_bar_close
        && !(is_multiday_debit_spread && risk.disable_5m_chart_stop_on_multiday_debit_spreads)
    {
        if let Some(s_close) = spot_5m_close {
            let breached = if position.direction == TradeDirection::Put {
                s_close > position.chart_invalidation_level
            } else {
                s_close < position.chart_invalidation_level
            };
            if breached {
                return StopDecision {
                    triggered: true,
                    layer: "CHART_STOP",
                    exit_limit_price: mkt_limit,
                    is_full_stop: !(position.t1_done || is_zero_risk_locked),
                };
            }
        }
    }

    if risk.exit_spreads_on_bull_trend_loss
        && is_multiday_debit_spread
        && !is_zero_risk_locked
        && is_5m_bar_close
        && position.direction == TradeDirection::Call
        && effective_daily_bias.is_some_and(|b| b != "BULLISH")
        && et.date_ord > position.entry_date_ord
    {
        return StopDecision {
            triggered: true,
            layer: "DAILY_TREND_STOP",
            exit_limit_price: mkt_limit,
            is_full_stop: false,
        };
    }

    let elapsed_rth_min = rth_minutes_between(position.entry_ts_ns, as_of_utc_ns);

    if is_5m_bar_close && as_of_utc_ns > position.entry_ts_ns && !is_zero_risk_locked {
        if risk.enable_vpa_climax_profit_lock {
            let runner_lock_thresh = if position.direction == TradeDirection::Put {
                risk.runner_lock_put_gain_pct
            } else {
                risk.runner_lock_call_gain_pct
            };
            let climax_rvol_ok =
                bar_5m_rvol.is_some_and(|rv| rv.is_finite() && rv >= risk.vpa_climax_min_rvol);
            if position.remaining_contracts == 1
                && position.t1_done
                && unrealized_pct >= risk.vpa_climax_min_gain_pct - 1e-9
                && !(position.short_strike.is_none()
                    && unrealized_pct >= runner_lock_thresh - 1e-9)
                && climax_rvol_ok
            {
                let opp_climax = if position.direction == TradeDirection::Put {
                    (bar_5m_lower_wick_ratio
                        .is_some_and(|w| w.is_finite() && w >= risk.vpa_climax_reversal_wick_min)
                        && bar_5m_clv.is_some_and(|c| c.is_finite() && c >= 0.60))
                        || (bar_5m_spread_ratio.is_some_and(|s| {
                            s.is_finite() && s <= risk.vpa_climax_stall_max_spread_ratio
                        }) && bar_5m_open
                            .zip(spot_5m_close)
                            .is_some_and(|(o, c)| c > o))
                } else {
                    (bar_5m_upper_wick_ratio
                        .is_some_and(|w| w.is_finite() && w >= risk.vpa_climax_reversal_wick_min)
                        && bar_5m_clv.is_some_and(|c| c.is_finite() && c <= 0.40))
                        || (bar_5m_spread_ratio.is_some_and(|s| {
                            s.is_finite() && s <= risk.vpa_climax_stall_max_spread_ratio
                        }) && bar_5m_open
                            .zip(spot_5m_close)
                            .is_some_and(|(o, c)| c < o))
                };
                if opp_climax {
                    return StopDecision {
                        triggered: true,
                        layer: "VPA_CLIMAX_PROFIT_LOCK",
                        exit_limit_price: mkt_limit,
                        is_full_stop: false,
                    };
                }
            }
        }

        if risk.enable_vpa_anomaly_scratch {
            let scratch_rvol_ok =
                bar_5m_rvol.is_some_and(|rv| rv.is_finite() && rv >= risk.vpa_scratch_min_rvol);
            if !position.t1_done
                && elapsed_rth_min > 0.0
                && elapsed_rth_min <= risk.vpa_scratch_max_elapsed_minutes + 1e-9
                && unrealized_pct <= risk.vpa_scratch_min_loss_pct + 1e-9
                && scratch_rvol_ok
            {
                let cur_rv = bar_5m_rvol.unwrap_or(0.0);
                let prev_rv_higher = prev_5m_rvol.is_some_and(|pr| pr.is_finite() && cur_rv > pr);
                let opp_abs = if position.direction == TradeDirection::Put {
                    bar_5m_open.zip(spot_5m_close).is_some_and(|(o, c)| c > o)
                        && bar_5m_clv.is_some_and(|c| c.is_finite() && c >= 0.70)
                        && (bar_5m_lower_wick_ratio.is_some_and(|w| w.is_finite() && w >= 0.45)
                            || prev_rv_higher)
                } else {
                    bar_5m_open.zip(spot_5m_close).is_some_and(|(o, c)| c < o)
                        && bar_5m_clv.is_some_and(|c| c.is_finite() && c <= 0.30)
                        && (bar_5m_upper_wick_ratio.is_some_and(|w| w.is_finite() && w >= 0.45)
                            || prev_rv_higher)
                };
                if opp_abs {
                    return StopDecision {
                        triggered: true,
                        layer: "VPA_ANOMALY_SCRATCH",
                        exit_limit_price: mkt_limit,
                        is_full_stop: false,
                    };
                }
            }
        }
    }

    if risk.eod_unlocked_flatten_mode != "OFF"
        && t_now >= cfg.eod_unlocked_flatten_sec
        && !is_zero_risk_locked
        && position.short_strike.is_none()
        && remaining_trading_dte >= 0
        && remaining_trading_dte <= risk.eod_unlocked_flatten_max_dte
    {
        let should_flatten = risk.eod_unlocked_flatten_mode == "ALL"
            || (risk.eod_unlocked_flatten_mode == "SELECTIVE"
                && (weekday_from_ord(et.date_ord as i64) == 4
                    || elapsed_rth_min >= risk.eod_unlocked_morning_hold_min
                    || position.t1_done));
        if should_flatten {
            return StopDecision {
                triggered: true,
                layer: "EOD_UNLOCKED_FLATTEN",
                exit_limit_price: mkt_limit,
                is_full_stop: false,
            };
        }
    }

    if entry_trading_dte >= 0 && entry_trading_dte <= risk.time_stop_max_dte {
        let (min_hold, min_mfe) = if position.direction == TradeDirection::Put {
            (risk.put_time_stop_minutes, risk.put_time_stop_mfe_min_pct)
        } else {
            (risk.call_time_stop_minutes, risk.call_time_stop_mfe_min_pct)
        };
        if elapsed_rth_min >= min_hold && position.mfe_pct < min_mfe {
            return StopDecision {
                triggered: true,
                layer: "TIME_STOP",
                exit_limit_price: 0.01_f64.max(round4_even(0.5 * (current_bid + current_mark_mid))),
                is_full_stop: false,
            };
        }
    }

    if !is_zero_risk_locked {
        if let Some(mh) = position.max_hold_minutes {
            if elapsed_rth_min >= mh as f64 {
                return StopDecision {
                    triggered: true,
                    layer: "MAX_HOLD_FLATTEN",
                    exit_limit_price: mkt_limit,
                    is_full_stop: false,
                };
            }
        }
    }

    StopDecision::none()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_intrabar_stop_hit(
    act: &mut ActiveExecutionState,
    intra_ts_ns: i64,
    intra_spot: f64,
    i_mid: f64,
    i_bid: f64,
    i_iv: f64,
    hard_pct: f64,
    vix_close: Option<f64>,
    cfg: &ShortDteKernelConfig,
    risk_tracker: &mut SessionRiskTracker,
) -> Option<(RustTradeRecord, RustTradeTelemetryRecord)> {
    let intra_dec = evaluate_three_layer_stops(
        &mut act.position,
        intra_ts_ns,
        i_mid,
        i_bid,
        None,
        false,
        &cfg.execution_vehicle,
        None,
        cfg,
        false,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    );
    let (unrealized_pct, be_protected_hard) =
        if act.position.entry_structure == EntryStructure::CreditSpread {
            let u_pct = if act.position.entry_fill_price > 0.0 {
                (act.position.entry_fill_price - i_mid) / act.position.entry_fill_price
            } else {
                0.0
            };
            let bph = intra_dec.triggered
                && intra_dec.layer == "BREAKEVEN_STOP"
                && u_pct <= hard_pct + 1e-9;
            (u_pct, bph)
        } else {
            let eff_intra_mark = i_mid + act.position.locked_short_credit_per_share;
            let hard_limit = act.position.entry_fill_price * (1.0 + hard_pct) + 1e-9;
            let bph = intra_dec.triggered
                && intra_dec.layer == "BREAKEVEN_STOP"
                && eff_intra_mark <= hard_limit;
            let u_pct = if act.position.entry_fill_price > 0.0 {
                (eff_intra_mark - act.position.entry_fill_price) / act.position.entry_fill_price
            } else {
                0.0
            };
            (u_pct, bph)
        };
    let be_allowed = intra_dec.layer == "BREAKEVEN_STOP"
        && (cfg.risk.intrabar_breakeven_stop || be_protected_hard);
    if intra_dec.triggered
        && (intra_dec.layer == "HARD_PREMIUM_STOP"
            || intra_dec.layer == "PROFIT_RATCHET_STOP"
            || be_allowed)
    {
        act.position.mae_pct = act.position.mae_pct.min(unrealized_pct);
        let vix_exit = vix_close.unwrap_or(act.vix_entry);
        return Some(finalize_position(
            act,
            intra_ts_ns,
            intra_dec.exit_limit_price,
            intra_spot,
            i_iv,
            vix_exit,
            intra_dec.layer,
            intra_dec.is_full_stop,
            &cfg.risk,
            risk_tracker,
        ));
    }
    None
}

pub(crate) fn evaluate_profit_scaling(
    position: &OpenPosition,
    current_mark_mid: f64,
    spot_price: f64,
    risk: &RiskLimitsConfig,
) -> Option<ScaleAction> {
    if position.remaining_contracts <= 0 || position.entry_fill_price <= 0.0 {
        return None;
    }
    if position.entry_structure == EntryStructure::CreditSpread {
        let gain_pct =
            (position.entry_fill_price - current_mark_mid) / position.entry_fill_price;
        if !position.t1_done && gain_pct >= risk.credit_spread_profit_target_pct {
            return Some(ScaleAction {
                tranche: "T1",
                contracts_to_close: position.remaining_contracts,
                move_stop_to_breakeven: false,
            });
        }
        return None;
    }

    let effective_mark = current_mark_mid + position.locked_short_credit_per_share;
    let gain_pct = (effective_mark - position.entry_fill_price) / position.entry_fill_price;
    let (t1_gain, t2_gain) = if position.direction == TradeDirection::Put {
        (risk.put_t1_gain_pct, risk.put_t2_gain_pct)
    } else {
        (risk.call_t1_gain_pct, risk.call_t2_gain_pct)
    };
    let is_multiday_debit_spread = position.entry_structure == EntryStructure::DebitSpread
        && position.dte_trading_at_entry >= risk.multiday_spread_min_trading_dte;
    let disable_spot_targets = is_multiday_debit_spread && risk.disable_spot_t1_on_multiday_spreads;

    let t1_spot_hit = if disable_spot_targets {
        false
    } else if position.direction == TradeDirection::Put {
        spot_price <= position.t1_price
    } else {
        spot_price >= position.t1_price
    };
    if !position.t1_done && (gain_pct >= t1_gain || t1_spot_hit) {
        if position.initial_contracts == 1 && risk.single_contract_t1_trail_be {
            return Some(ScaleAction {
                tranche: "T1",
                contracts_to_close: 0,
                move_stop_to_breakeven: true,
            });
        }
        let qty = if position.initial_contracts == 1 {
            position.remaining_contracts
        } else {
            let raw_qty = ((position.initial_contracts as f64) * risk.t1_scale_pct).floor() as i64;
            1_i64.max(position.remaining_contracts.min(raw_qty))
        };
        return Some(ScaleAction {
            tranche: "T1",
            contracts_to_close: qty,
            move_stop_to_breakeven: true,
        });
    }

    let t2_spot_hit = if disable_spot_targets {
        false
    } else if position.direction == TradeDirection::Put {
        spot_price <= position.t2_price
    } else {
        spot_price >= position.t2_price
    };
    if position.t1_done
        && !position.t2_done
        && position.remaining_contracts >= 2
        && (gain_pct >= t2_gain || t2_spot_hit)
    {
        let desired =
            1_i64.max(py_round_ties_even((position.initial_contracts as f64) * risk.t2_scale_pct) as i64);
        let qty = (position.remaining_contracts - 1).min(desired);
        if qty >= 1 {
            return Some(ScaleAction {
                tranche: "T2",
                contracts_to_close: qty,
                move_stop_to_breakeven: true,
            });
        }
    }
    None
}

#[inline]
pub(crate) fn is_position_expired(pos: &OpenPosition, as_of_utc_ns: i64, as_of_date_ord: i32) -> bool {
    as_of_utc_ns >= et_ord_time_to_utc_ns(pos.exp_ord, 16, 0, 0) || as_of_date_ord > pos.exp_ord
}

#[inline]
pub(crate) fn compute_expiration_intrinsic(pos: &OpenPosition, spot: f64) -> f64 {
    let long_int = if pos.is_call {
        0.0_f64.max(spot - pos.long_strike)
    } else {
        0.0_f64.max(pos.long_strike - spot)
    };
    let Some(short_k) = pos.short_strike else {
        return long_int;
    };
    let short_int = if pos.is_call {
        0.0_f64.max(spot - short_k)
    } else {
        0.0_f64.max(short_k - spot)
    };
    if pos.entry_structure == EntryStructure::CreditSpread {
        let width = (short_k - pos.long_strike).abs();
        width.min(0.0_f64.max(short_int - long_int))
    } else {
        0.0_f64.max(long_int - short_int)
    }
}

#[inline]
pub(crate) fn compute_vega_theta_efficiency(
    direction: TradeDirection,
    entry_delta: f64,
    spot_entry: f64,
    spot_exit: f64,
    contracts: i64,
    realized_pnl_usd: f64,
    contract_multiplier: i32,
) -> Option<f64> {
    let favorable_spot_move = if direction == TradeDirection::Put {
        spot_entry - spot_exit
    } else {
        spot_exit - spot_entry
    };
    if realized_pnl_usd <= 0.0 || favorable_spot_move <= 0.0 || contracts <= 0 {
        return None;
    }
    let theoretical_delta_pnl = entry_delta.abs()
        * (spot_exit - spot_entry).abs()
        * (contract_multiplier as f64)
        * (contracts as f64);
    if theoretical_delta_pnl <= 1e-9 {
        return None;
    }
    Some(realized_pnl_usd / theoretical_delta_pnl)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_position(
    active: &mut ActiveExecutionState,
    exit_ts_ns: i64,
    exit_price: f64,
    exit_spot: f64,
    exit_iv: f64,
    vix_exit: f64,
    exit_reason: &str,
    is_full_stop: bool,
    risk: &RiskLimitsConfig,
    risk_tracker: &mut SessionRiskTracker,
) -> (RustTradeRecord, RustTradeTelemetryRecord) {
    let mult = risk.contract_multiplier as f64;
    let comm_per_ct = risk.commission_per_contract;
    let rem = active.position.remaining_contracts;
    if rem > 0 {
        active.realized_cash_usd += (rem as f64) * exit_price * mult;
        if exit_reason != "EXPIRATION_SETTLEMENT" {
            let legs_mult: i64 = if active.position.short_strike.is_some() {
                2
            } else {
                1
            };
            active.total_commission_usd += ((rem * legs_mult) as f64) * comm_per_ct;
        }
        active.weighted_exit_num += (rem as f64) * exit_price;
        active.weighted_exit_den += rem;
        active.position.remaining_contracts = 0;
    }

    let orig_struct = active.position.entry_structure;
    let orig_struct_str = orig_struct.as_str().to_string();
    let (
        realized_pnl_usd,
        realized_pnl_pct,
        weighted_exit_mid,
        rec_risk_per_share,
        rec_actual_dollar_risk,
        rec_entry_notional,
        rec_entry_credit_debit,
        rec_max_risk,
    ) = if orig_struct == EntryStructure::CreditSpread {
        let entry_credit_total =
            (active.position.initial_contracts as f64) * active.position.entry_fill_price * mult;
        let close_debit_total = active.realized_cash_usd;
        let pnl = entry_credit_total - close_debit_total - active.total_commission_usd;
        let max_risk_unit = if active.max_risk_per_contract_usd > 0.0 {
            active.max_risk_per_contract_usd
        } else {
            active.position.entry_fill_price * mult
        };
        let max_risk_total = (active.position.initial_contracts as f64) * max_risk_unit;
        let pnl_pct = if max_risk_total > 0.0 {
            pnl / max_risk_total
        } else {
            0.0
        };
        let w_exit = if active.weighted_exit_den > 0 {
            active.weighted_exit_num / (active.weighted_exit_den as f64)
        } else {
            exit_price
        };
        (
            pnl,
            pnl_pct,
            w_exit,
            max_risk_unit / mult,
            max_risk_total,
            max_risk_total,
            -active.position.entry_fill_price,
            max_risk_total,
        )
    } else {
        let entry_cost =
            (active.position.initial_contracts as f64) * active.position.entry_fill_price * mult;
        let pnl = active.realized_cash_usd + active.locked_short_credit
            - entry_cost
            - active.total_commission_usd;
        let pnl_pct = if entry_cost > 0.0 {
            pnl / entry_cost
        } else {
            0.0
        };
        let weighted_exit_num_total = active.weighted_exit_num + active.locked_short_credit / mult;
        let w_exit = if active.weighted_exit_den > 0 {
            weighted_exit_num_total / (active.weighted_exit_den as f64)
        } else {
            exit_price
        };
        (
            pnl,
            pnl_pct,
            w_exit,
            active.position.entry_fill_price,
            1e-6_f64.max(active.risk_budget_usd),
            entry_cost,
            active.position.entry_fill_price,
            entry_cost,
        )
    };

    let risk_budget = 1e-6_f64.max(active.risk_budget_usd);
    let r_mult = realized_pnl_usd / risk_budget;

    risk_tracker.record_trade_close(active.position.direction, realized_pnl_usd, is_full_stop);

    let vte = compute_vega_theta_efficiency(
        active.position.direction,
        active.entry_delta,
        active.spot_entry,
        exit_spot,
        active.position.initial_contracts,
        realized_pnl_usd,
        risk.contract_multiplier,
    );

    let combined_reason = if active.tranche_events.is_empty() {
        exit_reason.to_string()
    } else {
        format!("{}+{exit_reason}", active.tranche_events.join("+"))
    };
    let bars_held = 1_i64
        .max(py_round_ties_even(rth_minutes_between(active.position.entry_ts_ns, exit_ts_ns) / 5.0) as i64);
    let safe_rv = safe_rvol(active.signal.rvol_5m);
    let exit_et = utc_ns_to_et(exit_ts_ns);
    let exit_session_ord = exit_et.date_ord;
    let dir_lower = if active.position.direction == TradeDirection::Call {
        "long"
    } else {
        "short"
    };
    let dir_upper = if active.position.direction == TradeDirection::Call {
        "CALL"
    } else {
        "PUT"
    };
    let shares = active.position.initial_contracts * (risk.contract_multiplier as i64);

    let trade_rec = RustTradeRecord {
        symbol: active.position.symbol.clone(),
        direction: dir_lower.to_string(),
        session_date: format_date_iso(exit_session_ord),
        trigger_time_ns: active.signal.bar_ts_ns,
        entry_time_ns: active.position.entry_ts_ns,
        exit_time_ns: exit_ts_ns,
        entry_price: active.position.entry_fill_price,
        entry_fill_price: active.position.entry_fill_price,
        stop_price: active.position.chart_invalidation_level,
        risk_per_share: rec_risk_per_share,
        atr14: active.em_1d_dollars,
        session_rvol: safe_rv,
        bar_rvol: safe_rv,
        vwap_dist_atr: 0.0,
        disp_atr: 0.0,
        shares,
        risk_shares: shares,
        max_vol_shares: shares,
        volume_capped: false,
        planned_dollar_risk: risk_budget,
        actual_dollar_risk: rec_actual_dollar_risk,
        gross_pnl: realized_pnl_usd + active.total_commission_usd,
        commission: active.total_commission_usd,
        net_pnl: realized_pnl_usd,
        r_multiple: r_mult,
        mfe_r: active.position.mfe_pct,
        mae_r: active.position.mae_pct.abs(),
        bars_held,
        scale1_hit: active.position.t1_done,
        scale2_hit: active.position.t2_done,
        exit_reason: combined_reason.clone(),
        entry_notional: rec_entry_notional,
        instrument: orig_struct_str.clone(),
        option_structure: orig_struct_str,
        contracts: active.position.initial_contracts,
        dte: active.position.dte_at_entry,
        entry_iv: active.entry_iv,
        entry_delta: active.entry_delta,
        long_strike: active.position.long_strike,
        short_strike: active.position.short_strike,
        entry_credit_debit: rec_entry_credit_debit,
        max_risk: rec_max_risk,
        exit_session_ord,
    };

    let telem_rec = RustTradeTelemetryRecord {
        trade_id: active.position.trade_id.clone(),
        symbol: active.position.symbol.clone(),
        vehicle: active.position.vehicle.clone(),
        direction: dir_upper.to_string(),
        setup_type: active.signal.setup_type.as_str().to_string(),
        driver_tag: active.ladder.driver_tag.to_string(),
        fib_confluence_flag: active.ladder.fib_confluence_flag,
        gex_regime: active.gex_regime.clone(),
        dte_at_entry: active.position.dte_at_entry,
        entry_timestamp_et: format_et_iso(active.position.entry_ts_ns),
        exit_timestamp_et: format_et_iso(exit_ts_ns),
        spot_entry: active.spot_entry,
        spot_exit: exit_spot,
        vix_entry: active.vix_entry,
        vix_exit,
        tick_at_entry: active.tick_at_entry,
        rvol_5m_at_entry: safe_rv,
        em_1d_dollars: active.em_1d_dollars,
        target_t1_em_multiple: active.ladder.t1_z_score,
        entry_delta: active.entry_delta,
        entry_iv: active.entry_iv,
        exit_iv,
        entry_fill_mid: active.position.entry_fill_price,
        weighted_exit_mid,
        contracts: active.position.initial_contracts,
        realized_pnl_usd,
        realized_pnl_pct,
        risk_budget_usd: risk_budget,
        r_multiple: r_mult,
        time_to_t1_minutes: active.time_to_t1_minutes,
        mae_pct: active.position.mae_pct,
        mfe_pct: active.position.mfe_pct,
        exit_reason: combined_reason,
        vega_theta_efficiency: vte,
    };

    (trade_rec, telem_rec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calendar::et_civil_time_to_utc_ns;

    fn sample_pos(dir: TradeDirection, entry_ns: i64, exp_ord: i32) -> OpenPosition {
        OpenPosition {
            trade_id: "20240610-SPY-001".to_string(),
            symbol: "SPY".to_string(),
            vehicle: "SPY".to_string(),
            direction: dir,
            entry_ts_ns: entry_ns,
            entry_date_ord: utc_ns_to_et(entry_ns).date_ord,
            dte_at_entry: 1,
            is_call: dir == TradeDirection::Call,
            long_strike: 500.0,
            short_strike: None,
            exp_ord,
            entry_fill_price: 2.00,
            initial_contracts: 3,
            remaining_contracts: 1,
            chart_invalidation_level: 505.0,
            t1_price: 495.0,
            t2_price: 490.0,
            max_hold_minutes: Some(360),
            dte_trading_at_entry: 1,
            entry_structure: EntryStructure::LongOption,
            t1_done: true,
            t2_done: false,
            breakeven_stop_active: true,
            profit_ratchet_active: false,
            runner_lock_active: false,
            locked_short_credit_per_share: 0.0,
            mfe_pct: 0.65,
            mae_pct: -0.05,
        }
    }

    #[test]
    fn test_round4_even_ties_to_even() {
        // Verified against CPython 3.x IEEE-754 exact decimal round(x, 4)
        assert_eq!(round4_even(0.00005), 0.0001);
        assert_eq!(round4_even(0.00015), 0.0001);
        assert_eq!(round4_even(1.00005), 1.0001);
        assert_eq!(round4_even(1.00015), 1.0002);
        assert_eq!(round4_even(2.00025), 2.0002);
        assert_eq!(round4_even(2.00035), 2.0004);
        assert_eq!(round4_even(1.25005), 1.2501);
        assert_eq!(round4_even(0.00025), 0.0003);
        assert_eq!(round4_even(0.0), 0.0);
        assert_eq!(round4_even(2.5), 2.5);
    }

    #[test]
    fn test_build_target_ladder_inside_hvn_and_wall_magnet() {
        let mut l3 = Layer3Config::default();
        l3.tag_wall_magnet_driver = true;
        l3.wall_break_proximity_dollars = 1.50;

        let prior_hvn = VolumeProfileSnap {
            poc: 500.0,
            vah: 502.0,
            val: 498.0,
            hvns: vec![500.0],
            lvns: vec![],
        };
        let comp_empty = VolumeProfileSnap::empty();
        let lad_hvn = build_target_ladder(
            TradeDirection::Put,
            500.1,
            4.0,
            &prior_hvn,
            &comp_empty,
            None,
            None,
            &[],
            false,
            &l3,
        )
        .expect("ladder should pass");
        assert!(lad_hvn.inside_hvn);
        assert!(!lad_hvn.traverses_lvn);
        assert_eq!(lad_hvn.driver_tag, "INSIDE_HVN");

        // NEGATIVE_GEX wall magnet near T1 (spot - 0.5*em = 498.0, put_wall = 497.0)
        let gex = RustGexResult {
            matched_ns: Some(0),
            resolved_spot: 500.0,
            per_strike: Vec::new(),
            total_gex: -1000.0,
            intraday_total_gex: -1000.0,
            gamma_flip: Some(502.0),
            call_wall: Some(505.0),
            put_wall: Some(497.0),
            intraday_call_wall: Some(505.0),
            intraday_put_wall: Some(497.0),
            intraday_max_pain: Some(500.0),
            regime: "NEGATIVE_GEX".to_string(),
            sizing_mult: 1.0,
            used_vix_proxy: false,
        };
        let prior_lvn = VolumeProfileSnap {
            poc: 503.0,
            vah: 504.0,
            val: 496.0,
            hvns: vec![503.0],
            lvns: vec![499.0],
        };
        let lad_mag = build_target_ladder(
            TradeDirection::Put,
            500.0,
            4.0,
            &prior_lvn,
            &comp_empty,
            Some(&gex),
            None,
            &[],
            false,
            &l3,
        )
        .expect("magnet ladder should pass");
        assert!(lad_mag.has_gex_wall_magnet);
        assert!(lad_mag.traverses_lvn);
        assert_eq!(lad_mag.driver_tag, "AVWAP_LIQ_LVN_WALL_MAGNET");
    }

    #[test]
    fn test_compute_asymmetric_position_size_floor_ratios() {
        let mut cfg = ShortDteKernelConfig::from_json_str("{}").unwrap();
        cfg.account_equity = 50_000.0;
        cfg.risk.put_alloc_pct = 0.015; // $750
        let dec = compute_asymmetric_position_size(
            50_000.0,
            TradeDirection::Put,
            "NEGATIVE_GEX",
            2.00,
            &cfg,
            true,
            "BEARISH",
            Some(250.0),
            EntryStructure::LongOption,
        );
        assert!(dec.accepted);
        assert_eq!(dec.contracts, 3);
        assert!((dec.max_debit_usd - 750.0).abs() < 1e-12);

        // STOP_RISK_PCT mode with notional cap
        cfg.risk.sizing_mode = "STOP_RISK_PCT".to_string();
        cfg.risk.put_stop_risk_pct = Some(0.01); // $500 stop risk
        cfg.risk.put_hard_premium_stop_pct = -0.25; // $50 stop risk per $200 ct
        cfg.risk.max_position_notional_pct = Some(0.02); // $1000 cap -> 5 cts
        let dec_sr = compute_asymmetric_position_size(
            50_000.0,
            TradeDirection::Put,
            "NEGATIVE_GEX",
            2.00,
            &cfg,
            true,
            "BEARISH",
            Some(200.0),
            EntryStructure::LongOption,
        );
        assert!(dec_sr.accepted);
        assert_eq!(dec_sr.contracts, 5); // min(10 by risk, 5 by cap)
    }

    #[test]
    fn test_vpa_climax_suppressed_by_single_leg_runner_lock_ceiling() {
        let mut cfg = ShortDteKernelConfig::from_json_str("{}").unwrap();
        cfg.risk.enable_vpa_climax_profit_lock = true;
        cfg.risk.vpa_climax_min_gain_pct = 0.28;
        cfg.risk.vpa_climax_min_rvol = 1.60;
        cfg.risk.runner_lock_put_gain_pct = 0.60;

        let entry_ns = et_civil_time_to_utc_ns(2024, 6, 10, 9, 45, 0);
        let check_ns = et_civil_time_to_utc_ns(2024, 6, 10, 10, 0, 0);
        let exp_ord = date_ord_from_civil(2024, 6, 11) as i32;

        // Single-leg remaining=1 at +65% (>= runner_lock_put_gain_pct 60%) -> suppressed!
        let mut pos_single = sample_pos(TradeDirection::Put, entry_ns, exp_ord);
        let d_suppressed = evaluate_three_layer_stops(
            &mut pos_single,
            check_ns,
            3.30, // +65%
            3.25,
            Some(496.0),
            true,
            "ETF",
            None,
            &cfg,
            true,
            Some("BEARISH"),
            Some(495.5),
            Some(2.0),
            Some(0.80),
            Some(1.0),
            Some(0.10),
            Some(0.60),
            Some(1.0),
        );
        assert!(!d_suppressed.triggered);

        // At +40% (< 60% runner lock threshold) -> VPA_CLIMAX_PROFIT_LOCK fires!
        let mut pos_mid = sample_pos(TradeDirection::Put, entry_ns, exp_ord);
        let d_hit = evaluate_three_layer_stops(
            &mut pos_mid,
            check_ns,
            2.80, // +40%
            2.75,
            Some(496.0),
            true,
            "ETF",
            None,
            &cfg,
            true,
            Some("BEARISH"),
            Some(495.5),
            Some(2.0),
            Some(0.80),
            Some(1.0),
            Some(0.10),
            Some(0.60),
            Some(1.0),
        );
        assert!(d_hit.triggered);
        assert_eq!(d_hit.layer, "VPA_CLIMAX_PROFIT_LOCK");

        // Same-timestamp bar (as_of == entry_ts) -> suppressed!
        let mut pos_same = sample_pos(TradeDirection::Put, entry_ns, exp_ord);
        let d_same = evaluate_three_layer_stops(
            &mut pos_same,
            entry_ns,
            2.80,
            2.75,
            Some(496.0),
            true,
            "ETF",
            None,
            &cfg,
            true,
            Some("BEARISH"),
            Some(495.5),
            Some(2.0),
            Some(0.80),
            Some(1.0),
            Some(0.10),
            Some(0.60),
            Some(1.0),
        );
        assert!(!d_same.triggered);
    }

    #[test]
    fn test_profit_scaling_t1_floor_vs_t2_ties_to_even() {
        let mut risk = RiskLimitsConfig::default();
        risk.t1_scale_pct = 0.50;
        risk.t2_scale_pct = 0.30; // 5 * 0.30 = 1.5 -> round_ties_even = 2
        let entry_ns = et_civil_time_to_utc_ns(2024, 6, 10, 9, 45, 0);
        let exp_ord = date_ord_from_civil(2024, 6, 11) as i32;

        // T1: floor(5 * 0.50) = 2
        let mut pos = sample_pos(TradeDirection::Put, entry_ns, exp_ord);
        pos.initial_contracts = 5;
        pos.remaining_contracts = 5;
        pos.t1_done = false;
        let a1 = evaluate_profit_scaling(&pos, 2.60, 496.0, &risk).expect("T1 should trigger");
        assert_eq!(a1.tranche, "T1");
        assert_eq!(a1.contracts_to_close, 2);

        // T2: round_ties_even(5 * 0.30) = round_ties_even(1.5) = 2 (clamped <= remaining - 1 = 2)
        pos.t1_done = true;
        pos.remaining_contracts = 3;
        let a2 = evaluate_profit_scaling(&pos, 3.30, 489.0, &risk).expect("T2 should trigger");
        assert_eq!(a2.tranche, "T2");
        assert_eq!(a2.contracts_to_close, 2);

        // T2 ties-to-even check: 5 * 0.50 = 2.5 -> 2 (even!), remaining=4 -> 2
        risk.t2_scale_pct = 0.50;
        pos.remaining_contracts = 4;
        let a2_even = evaluate_profit_scaling(&pos, 3.30, 489.0, &risk).expect("T2 should trigger");
        assert_eq!(a2_even.contracts_to_close, 2);
    }

    #[test]
    fn test_rth_minutes_between_microseconds_and_weekends() {
        let fri_open = et_civil_time_to_utc_ns(2024, 6, 7, 9, 30, 0);
        let fri_mid = fri_open + 30 * 60 * NS_PER_SEC + 500_000_000; // 30m 0.5s
        assert!((rth_minutes_between(fri_open, fri_mid) - (30.0 + 0.5 / 60.0)).abs() < 1e-12);

        let mon_1000 = et_civil_time_to_utc_ns(2024, 6, 10, 10, 0, 0);
        // Fri full day (390m) + Mon 30m = 420m
        assert!((rth_minutes_between(fri_open, mon_1000) - 420.0).abs() < 1e-12);
    }
}
