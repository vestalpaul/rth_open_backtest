//! Direct O(1) / sparse synthetic Black-Scholes option chain generator and analytics.

use std::collections::{HashMap, HashSet};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::bs_math::{bs_price_unchecked, norm_cdf, norm_pdf, py_isclose, round_4_key};
use crate::dte::{
    add_trading_days_ord, calendar_years_to_expiry_impl, civil_from_unix_days,
    count_weekdays_half_open, trading_days_to_expiry_impl, utc_ns_to_et_date_ord,
    ORDINAL_EPOCH_OFFSET,
};
use crate::gex::{
    classify_vix_proxy, compute_gex_from_active, compute_iv_term_ratio_from_rows, GexActiveRow,
    GexParams, IvTermRow, RustGexResult,
};
use crate::selection::{
    py_round_6, py_round_ties_even, select_contract_from_rows, ActiveSelectionRow,
    RustContractSelectionResult, SelectionParams, SyntheticLegTuple,
};

const TRADING_DAYS_PER_YEAR: f64 = 252.0;

#[inline]
fn has_valid_quote(bid: f64, ask: f64, mid: f64) -> bool {
    bid.is_finite()
        && ask.is_finite()
        && mid.is_finite()
        && bid >= 0.0
        && ask > 0.0
        && mid > 0.0
        && ask >= bid
}

#[inline]
fn strike_increment_inner(spot: f64) -> Result<f64, String> {
    if spot <= 0.0 || !spot.is_finite() {
        return Err(format!("spot must be finite and > 0, got {spot}"));
    }
    if spot < 25.0 {
        Ok(0.50)
    } else if spot < 200.0 {
        Ok(1.00)
    } else if spot < 500.0 {
        Ok(2.50)
    } else {
        Ok(5.00)
    }
}

/// Standard US equity option strike increment ($0.50/$1/$2.50/$5).
#[inline]
pub fn strike_increment(spot: f64) -> PyResult<f64> {
    strike_increment_inner(spot).map_err(PyValueError::new_err)
}

/// Round ``raw_strike`` to the nearest ``step`` increment matching ``pricing.round_strike``.
#[inline]
pub fn round_strike_default(raw_strike: f64, step: f64) -> f64 {
    let rounded = py_round_ties_even(raw_strike / step) * step;
    py_round_6(step.max(rounded))
}

/// Canonical 21-character OCC option symbol matching ``chain_store._format_occ_symbol``.
#[inline]
pub fn format_occ_symbol(sym: &str, exp_ord: i32, is_call: bool, strike: f64) -> String {
    let upper = sym.trim().to_ascii_uppercase();
    let root_trunc: String = upper.chars().take(6).collect();
    let (year, month, day) = civil_from_unix_days(exp_ord as i64 - ORDINAL_EPOCH_OFFSET);
    let yy = year.rem_euclid(100);
    let right = if is_call { 'C' } else { 'P' };
    let strike_mills = py_round_ties_even(strike * 1000.0) as i64;
    format!("{root_trunc:<6}{yy:02}{month:02}{day:02}{right}{strike_mills:08}")
}

/// Unchecked BS Greeks matching ``bs_math::bs_greeks_impl`` bit-for-bit.
#[inline]
fn bs_greeks_unchecked(
    spot: f64,
    strike: f64,
    time_to_expiry: f64,
    rate: f64,
    volatility: f64,
    is_call: bool,
    dividend_yield: f64,
) -> (f64, f64, f64, f64) {
    if time_to_expiry <= 1e-12 || volatility <= 1e-12 {
        let t_pos = 0.0_f64.max(time_to_expiry);
        let df_q = (-dividend_yield * t_pos).exp();
        let df_r = (-rate * t_pos).exp();
        let fwd_spot = spot * df_q;
        let disc_strike = strike * df_r;
        let is_atm = py_isclose(fwd_spot, disc_strike, 1e-12, 1e-12);
        let delta = if is_call {
            if is_atm {
                0.5 * df_q
            } else if fwd_spot > disc_strike {
                df_q
            } else {
                0.0
            }
        } else if is_atm {
            -0.5 * df_q
        } else if fwd_spot < disc_strike {
            -df_q
        } else {
            0.0
        };
        return (delta, 0.0, 0.0, 0.0);
    }

    let sqrt_t = time_to_expiry.sqrt();
    let vol_sqrt_t = volatility * sqrt_t;
    let d1 = ((spot / strike).ln()
        + (rate - dividend_yield + 0.5 * volatility * volatility) * time_to_expiry)
        / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;

    let df_q = (-dividend_yield * time_to_expiry).exp();
    let df_r = (-rate * time_to_expiry).exp();
    let pdf_d1 = norm_pdf(d1);

    let (delta, d_price_d_t) = if is_call {
        let cdf_d1 = norm_cdf(d1);
        let cdf_d2 = norm_cdf(d2);
        let dp = (spot * df_q * pdf_d1 * volatility) / (2.0 * sqrt_t)
            + rate * strike * df_r * cdf_d2
            - dividend_yield * spot * df_q * cdf_d1;
        (df_q * cdf_d1, dp)
    } else {
        let cdf_neg_d1 = norm_cdf(-d1);
        let cdf_neg_d2 = norm_cdf(-d2);
        let dp = (spot * df_q * pdf_d1 * volatility) / (2.0 * sqrt_t)
            - rate * strike * df_r * cdf_neg_d2
            + dividend_yield * spot * df_q * cdf_neg_d1;
        (-df_q * cdf_neg_d1, dp)
    };

    let gamma = (df_q * pdf_d1) / (spot * vol_sqrt_t);
    let theta = -d_price_d_t / 365.0;
    let vega = 0.01 * spot * df_q * pdf_d1 * sqrt_t;
    (delta, gamma, theta, vega)
}

#[inline]
fn synth_oi_and_vol(strike: f64, spot_price: f64) -> (i32, i32) {
    let moneyness_dist = (strike - spot_price).abs() / spot_price;
    let oi = (py_round_ties_even(5000.0 * (-3.0 * moneyness_dist).exp()) as i32).max(100);
    let vol = (oi / 4).max(20);
    (oi, vol)
}

#[inline]
fn validate_spot_inner(spot_price: f64) -> Result<(), String> {
    if spot_price <= 0.0 || !spot_price.is_finite() {
        return Err(format!(
            "spot_price must be finite and > 0, got {spot_price}"
        ));
    }
    Ok(())
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct SyntheticChainSpec {
    pub(crate) iv_rv_multiplier: f64,
    pub(crate) risk_free_rate: f64,
    pub(crate) dividend_yield: f64,
    pub(crate) min_half_spread: f64,
    pub(crate) spread_pct_of_mid: f64,
    pub(crate) default_rv: f64,
    pub(crate) min_iv: f64,
    pub(crate) max_iv: f64,
    pub(crate) dte_grid: [i32; 128],
    pub(crate) dte_grid_len: usize,
    pub(crate) num_strikes_each_side: i32,
}

#[pyclass(frozen, get_all)]
#[derive(Debug, Clone)]
pub struct RustSyntheticChainColumns {
    pub exp_ord: Vec<i32>,
    pub dte_calendar: Vec<i32>,
    pub dte_trading: Vec<f64>,
    pub is_call: Vec<u8>,
    pub strike: Vec<f64>,
    pub bid: Vec<f64>,
    pub ask: Vec<f64>,
    pub mid: Vec<f64>,
    pub iv: Vec<f64>,
    pub delta: Vec<f64>,
    pub gamma: Vec<f64>,
    pub theta: Vec<f64>,
    pub vega: Vec<f64>,
    pub open_interest: Vec<i32>,
    pub volume: Vec<i32>,
    pub option_symbol: Vec<String>,
}

#[pyclass(frozen)]
pub struct RustSyntheticChainGenerator {
    spec: SyntheticChainSpec,
}

impl RustSyntheticChainGenerator {
    #[inline]
    pub(crate) fn spec(&self) -> SyntheticChainSpec {
        self.spec
    }
}

impl SyntheticChainSpec {
    #[inline]
    pub(crate) fn dte_grid_slice(&self) -> &[i32] {
        &self.dte_grid[..self.dte_grid_len]
    }

    #[inline]
    fn resolve_iv(&self, causal_iv: Option<f64>) -> f64 {
        let rv = match causal_iv {
            Some(v) if v.is_finite() && v > 0.0 => v,
            _ => self.default_rv,
        };
        self.min_iv.max(self.max_iv.min(rv * self.iv_rv_multiplier))
    }

    fn build_expirations(&self, base_ord: i32, min_dte: i32, max_dte: i32) -> Vec<i32> {
        let mut exps: Vec<i32> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::new();
        for &td in self.dte_grid_slice() {
            let exp_ord = add_trading_days_ord(base_ord, td);
            let cal_dte = exp_ord - base_ord;
            if min_dte <= cal_dte && cal_dte <= max_dte && seen.insert(exp_ord) {
                exps.push(exp_ord);
            }
        }
        if exps.is_empty() && min_dte >= 0 {
            exps.push(add_trading_days_ord(base_ord, min_dte));
        }
        exps.sort_unstable();
        exps
    }

    fn strike_grid_params(
        &self,
        as_of_utc_ns: i64,
        spot_price: f64,
        iv: f64,
        exps: &[i32],
    ) -> Result<(f64, f64, i64), String> {
        let step = strike_increment_inner(spot_price)?;
        let atm = round_strike_default(spot_price, step);
        let mut max_t = 0.0_f64;
        for &exp in exps {
            let t = trading_days_to_expiry_impl(as_of_utc_ns, exp) / TRADING_DAYS_PER_YEAR;
            if t > max_t {
                max_t = t;
            }
        }
        let sigma_span = 2.5 * iv * (max_t.max(1.0 / TRADING_DAYS_PER_YEAR)).sqrt() * spot_price;
        let n_side = (self.num_strikes_each_side as i64).max((sigma_span / step).ceil() as i64);
        Ok((step, atm, n_side))
    }

    fn build_strikes(&self, step: f64, atm: f64, n_side: i64) -> Vec<f64> {
        let mut strikes: Vec<f64> = Vec::with_capacity((2 * n_side + 1) as usize);
        for offset in -n_side..=n_side {
            let raw = atm + (offset as f64) * step;
            if raw > 0.0 {
                strikes.push(py_round_6(step.max(raw)));
            }
        }
        strikes.sort_by(|a, b| a.total_cmp(b));
        strikes.dedup_by(|a, b| *a == *b);
        strikes
    }

    /// O(1) two-stage strike membership lookup on the synthetic strike grid matching
    /// ``OptionChainSnapshot.find_contract()``.
    fn find_strike_on_grid(
        target_strike: f64,
        step: f64,
        atm: f64,
        n_side: i64,
    ) -> Option<f64> {
        if !target_strike.is_finite() {
            return None;
        }
        let tol = (1e-5 * target_strike.abs()).max(1e-3);
        let mut min_valid_offset: Option<i64> = None;
        let raw_lo = ((-atm / step).floor() as i64 - 1).max(-n_side);
        for offset in raw_lo..=n_side {
            if atm + (offset as f64) * step > 0.0 {
                min_valid_offset = Some(offset);
                break;
            }
        }
        let min_off = min_valid_offset?;

        let est_lo = (((target_strike - tol - atm) / step).floor() as i64 - 1)
            .max(min_off)
            .min(n_side);
        let est_hi = (((target_strike + tol - atm) / step).ceil() as i64 + 1)
            .max(min_off)
            .min(n_side);

        let mut cands: Vec<f64> = Vec::with_capacity(8);
        if target_strike <= step + tol {
            let k_min = py_round_6(step.max(atm + (min_off as f64) * step));
            cands.push(k_min);
        }
        for offset in est_lo..=est_hi {
            let raw = atm + (offset as f64) * step;
            if raw > 0.0 {
                let k = py_round_6(step.max(raw));
                if cands.last().is_none_or(|&prev| prev != k) {
                    cands.push(k);
                }
            }
        }
        cands.sort_by(|a, b| a.total_cmp(b));
        cands.dedup();

        // Stage 1: first matching round(strike, 4) key.
        if let Some(t_key) = round_4_key(target_strike) {
            for &k in &cands {
                if round_4_key(k) == Some(t_key) {
                    if py_isclose(k, target_strike, 1e-6, 1e-4) {
                        return Some(k);
                    }
                    break;
                }
            }
        }
        // Stage 2: linear scan for first isclose match.
        for &k in &cands {
            if py_isclose(k, target_strike, 1e-6, 1e-4) {
                return Some(k);
            }
        }
        None
    }

    #[inline]
    fn reprice_leg_with_params(
        spot_price: f64,
        strike: f64,
        t_rem: f64,
        rate: f64,
        iv_fallback: f64,
        is_call: bool,
        dividend_yield: f64,
        min_half_spread: f64,
        spread_pct_of_mid: f64,
    ) -> (f64, f64, f64, f64) {
        let iv_use = if iv_fallback.is_finite() && iv_fallback > 0.0 {
            iv_fallback
        } else {
            0.25
        };
        let m = bs_price_unchecked(spot_price, strike, t_rem, rate, iv_use, is_call, dividend_yield);
        let half_sp = if t_rem > 0.0 && m > 0.0 {
            min_half_spread.max(spread_pct_of_mid * m)
        } else {
            0.0
        };
        let b = 0.0_f64.max(m - half_sp);
        let a = m + half_sp;
        (m, b, a, iv_use)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_gex_at_ns(
        &self,
        as_of_utc_ns: i64,
        spot_price: f64,
        causal_iv: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        gex_dte_min: i32,
        gex_dte_max: i32,
        gex_intraday_dte_max: i32,
        dealer_sign_convention: f64,
        gamma_flip_span_pct: f64,
        gamma_flip_grid_step: f64,
        risk_free_rate: f64,
        dividend_yield: f64,
        positive_gex_sizing_mult: f64,
        vix_value: Option<f64>,
        vix_negative_gex_threshold: f64,
        vix_positive_gex_threshold: f64,
    ) -> Result<RustGexResult, String> {
        validate_spot_inner(spot_price)?;
        let params = GexParams {
            gex_intraday_dte_max,
            dealer_sign_convention,
            gamma_flip_span_pct,
            gamma_flip_grid_step,
            risk_free_rate,
            dividend_yield,
            positive_gex_sizing_mult,
            vix_value,
            vix_negative_gex_threshold,
            vix_positive_gex_threshold,
        };
        let base_ord = utc_ns_to_et_date_ord(as_of_utc_ns);
        let exps = self.build_expirations(base_ord, min_dte, max_dte);
        if exps.is_empty() {
            return Ok(classify_vix_proxy(Some(as_of_utc_ns), spot_price, &params));
        }

        let iv = self.resolve_iv(causal_iv);
        let (step, atm, n_side) = self.strike_grid_params(as_of_utc_ns, spot_price, iv, &exps)?;
        let strikes = self.build_strikes(step, atm, n_side);

        let eff_lo = min_dte.max(gex_dte_min);
        let eff_hi = max_dte.min(gex_dte_max);
        let mut active: Vec<GexActiveRow> = Vec::new();
        for &exp_ord in &exps {
            let cal_dte = exp_ord - base_ord;
            if cal_dte < eff_lo || cal_dte > eff_hi {
                continue;
            }
            let dte_trad = trading_days_to_expiry_impl(as_of_utc_ns, exp_ord);
            let t_years = dte_trad / TRADING_DAYS_PER_YEAR;
            for &strike in &strikes {
                let (oi, _) = synth_oi_and_vol(strike, spot_price);
                for is_call in [true, false] {
                    let (_, gamma, _, _) = bs_greeks_unchecked(
                        spot_price,
                        strike,
                        t_years,
                        self.risk_free_rate,
                        iv,
                        is_call,
                        self.dividend_yield,
                    );
                    active.push(GexActiveRow {
                        strike,
                        dte_trading: dte_trad,
                        exp_ord,
                        is_call,
                        iv,
                        gamma,
                        oi: oi as i64,
                    });
                }
            }
        }
        Ok(compute_gex_from_active(
            as_of_utc_ns,
            base_ord,
            spot_price,
            &active,
            &params,
        ))
    }

    pub(crate) fn extract_em_inputs_at_ns(
        &self,
        as_of_utc_ns: i64,
        spot_price: f64,
        causal_iv: Option<f64>,
        fallback_iv: f64,
        min_dte: i32,
        max_dte: i32,
    ) -> Result<(bool, f64, Option<f64>), String> {
        validate_spot_inner(spot_price)?;
        let base_ord = utc_ns_to_et_date_ord(as_of_utc_ns);
        let exps = self.build_expirations(base_ord, min_dte, max_dte);
        if exps.is_empty() {
            return Ok((false, fallback_iv, None));
        }
        let iv = self.resolve_iv(causal_iv);
        let (step, atm, n_side) = self.strike_grid_params(as_of_utc_ns, spot_price, iv, &exps)?;
        let strikes = self.build_strikes(step, atm, n_side);
        if strikes.is_empty() {
            return Ok((false, fallback_iv, None));
        }

        let mut min_one_dte_exp: Option<i32> = None;
        let mut valid_rows: Vec<(i32, i32, bool, f64, f64)> = Vec::new();

        for &exp_ord in &exps {
            let t_dte = if exp_ord <= base_ord {
                0
            } else {
                count_weekdays_half_open(base_ord as i64, exp_ord as i64) as i32
            };
            let dte_trad = trading_days_to_expiry_impl(as_of_utc_ns, exp_ord);
            let t_years = dte_trad / TRADING_DAYS_PER_YEAR;
            for &strike in &strikes {
                for is_call in [true, false] {
                    let mid = bs_price_unchecked(
                        spot_price,
                        strike,
                        t_years,
                        self.risk_free_rate,
                        iv,
                        is_call,
                        self.dividend_yield,
                    );
                    let half_sp = self.min_half_spread.max(self.spread_pct_of_mid * mid);
                    let bid = 0.0_f64.max(mid - half_sp);
                    let ask = mid + half_sp;
                    if !has_valid_quote(bid, ask, mid) {
                        continue;
                    }
                    if t_dte == 1 {
                        min_one_dte_exp = Some(match min_one_dte_exp {
                            Some(cur) => cur.min(exp_ord),
                            None => exp_ord,
                        });
                    }
                    valid_rows.push((exp_ord, t_dte, is_call, strike, mid));
                }
            }
        }

        if valid_rows.is_empty() {
            return Ok((true, fallback_iv, None));
        }

        let mut straddle_mid_opt: Option<f64> = None;
        if let Some(target_exp) = min_one_dte_exp {
            let mut calls_by_k: HashMap<i128, f64> = HashMap::new();
            let mut puts_by_k: HashMap<i128, f64> = HashMap::new();
            for &(e_ord, t_dte, is_call, strike, mid) in &valid_rows {
                if t_dte != 1 || e_ord != target_exp {
                    continue;
                }
                if let Some(rk) = round_4_key(strike) {
                    if is_call {
                        calls_by_k.entry(rk).or_insert(mid);
                    } else {
                        puts_by_k.entry(rk).or_insert(mid);
                    }
                }
            }
            let mut best_atm: Option<(f64, f64, i128)> = None;
            for (&rk, _) in &calls_by_k {
                if !puts_by_k.contains_key(&rk) {
                    continue;
                }
                let k_f = (rk as f64) / 10_000.0;
                let dist = (k_f - spot_price).abs();
                let better = match best_atm {
                    None => true,
                    Some((bd, bk, _)) => dist < bd || (dist == bd && k_f < bk),
                };
                if better {
                    best_atm = Some((dist, k_f, rk));
                }
            }
            if let Some((_, _, atm_rk)) = best_atm {
                let s_mid = calls_by_k[&atm_rk] + puts_by_k[&atm_rk];
                if s_mid.is_finite() && s_mid > 0.0 {
                    straddle_mid_opt = Some(s_mid);
                }
            }
        }

        let mut resolved_iv = fallback_iv;
        if iv.is_finite() && iv > 0.0 {
            let mut iv_pool: Vec<f64> = valid_rows
                .iter()
                .filter(|&&(_, t_dte, _, _, _)| t_dte == 1)
                .map(|&(_, _, _, strike, _)| strike)
                .collect();
            if iv_pool.is_empty() {
                iv_pool = valid_rows
                    .iter()
                    .filter(|&&(_, t_dte, _, _, _)| t_dte >= 1)
                    .map(|&(_, _, _, strike, _)| strike)
                    .collect();
            }
            if iv_pool.is_empty() {
                iv_pool = valid_rows.iter().map(|&(_, _, _, strike, _)| strike).collect();
            }
            if !iv_pool.is_empty() {
                let best_strike = iv_pool
                    .iter()
                    .copied()
                    .min_by(|&a, &b| {
                        (a - spot_price)
                            .abs()
                            .total_cmp(&(b - spot_price).abs())
                            .then_with(|| a.total_cmp(&b))
                    })
                    .expect("non-empty iv_pool");
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for &k in &iv_pool {
                    if py_isclose(k, best_strike, 1e-9, 1e-4) {
                        sum += iv;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    let mean_iv = sum / (cnt as f64);
                    if mean_iv.is_finite() && mean_iv > 0.0 {
                        resolved_iv = mean_iv;
                    }
                }
            }
        }

        Ok((true, resolved_iv, straddle_mid_opt))
    }

    pub(crate) fn compute_iv_term_ratio_at_ns(
        &self,
        as_of_utc_ns: i64,
        spot_price: f64,
        causal_iv: Option<f64>,
        min_dte: i32,
        max_dte: i32,
    ) -> Result<Option<f64>, String> {
        validate_spot_inner(spot_price)?;
        let base_ord = utc_ns_to_et_date_ord(as_of_utc_ns);
        let exps = self.build_expirations(base_ord, min_dte, max_dte);
        if exps.is_empty() {
            return Ok(None);
        }
        let iv = self.resolve_iv(causal_iv);
        if !(iv.is_finite() && iv > 0.0) {
            return Ok(None);
        }
        let (step, atm, n_side) = self.strike_grid_params(as_of_utc_ns, spot_price, iv, &exps)?;
        let strikes = self.build_strikes(step, atm, n_side);

        let mut rows: Vec<IvTermRow> = Vec::new();
        for &exp_ord in &exps {
            let t_dte = if exp_ord < base_ord {
                -1
            } else if exp_ord == base_ord {
                0
            } else {
                count_weekdays_half_open(base_ord as i64, exp_ord as i64) as i32
            };
            let dte_trad = trading_days_to_expiry_impl(as_of_utc_ns, exp_ord);
            let t_years = dte_trad / TRADING_DAYS_PER_YEAR;
            for &strike in &strikes {
                if !(strike.is_finite() && strike > 0.0) {
                    continue;
                }
                for is_call in [true, false] {
                    let mid = bs_price_unchecked(
                        spot_price,
                        strike,
                        t_years,
                        self.risk_free_rate,
                        iv,
                        is_call,
                        self.dividend_yield,
                    );
                    let half_sp = self.min_half_spread.max(self.spread_pct_of_mid * mid);
                    let bid = 0.0_f64.max(mid - half_sp);
                    let ask = mid + half_sp;
                    if bid.is_finite()
                        && ask.is_finite()
                        && mid.is_finite()
                        && bid >= 0.0
                        && ask >= bid
                        && mid > 0.0
                    {
                        rows.push(IvTermRow {
                            exp_ord,
                            trad_dte: t_dte,
                            strike,
                            iv,
                        });
                    }
                }
            }
        }
        Ok(compute_iv_term_ratio_from_rows(&rows, spot_price))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mark_position_at_ns(
        &self,
        as_of_utc_ns: i64,
        is_call: bool,
        exp_ord: i32,
        long_strike: f64,
        short_strike: Option<f64>,
        is_credit_spread: bool,
        spot_price: f64,
        causal_iv: Option<f64>,
    ) -> Result<(f64, f64, f64), String> {
        validate_spot_inner(spot_price)?;
        let t_rem = trading_days_to_expiry_impl(as_of_utc_ns, exp_ord) / TRADING_DAYS_PER_YEAR;
        let iv = self.resolve_iv(causal_iv);
        let (long_mid, long_bid, _, long_iv) = Self::reprice_leg_with_params(
            spot_price,
            long_strike,
            t_rem,
            self.risk_free_rate,
            iv,
            is_call,
            self.dividend_yield,
            self.min_half_spread,
            self.spread_pct_of_mid,
        );
        let Some(short_k) = short_strike else {
            return Ok((long_mid, long_bid, long_iv));
        };
        let (short_mid, _, short_ask, short_iv_cur) = Self::reprice_leg_with_params(
            spot_price,
            short_k,
            t_rem,
            self.risk_free_rate,
            long_iv,
            is_call,
            self.dividend_yield,
            self.min_half_spread,
            self.spread_pct_of_mid,
        );
        if is_credit_spread {
            let width = (short_k - long_strike).abs();
            let close_mid = width.min(0.0_f64.max(short_mid - long_mid));
            let close_ask = width.min(close_mid.max(short_ask - long_bid));
            Ok((close_mid, close_ask, short_iv_cur))
        } else {
            let spread_mid = 0.0_f64.max(long_mid - short_mid);
            let spread_bid = 0.0_f64.max(long_bid - short_ask);
            Ok((spread_mid, spread_bid, long_iv))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mark_position_1m_window_at_ns(
        &self,
        close_ns_vec: &[i64],
        adverse_spots: &[f64],
        is_call: bool,
        exp_ord: i32,
        long_strike: f64,
        short_strike: Option<f64>,
        is_credit_spread: bool,
        causal_iv: Option<f64>,
    ) -> Result<Vec<(usize, f64, f64, f64)>, String> {
        if close_ns_vec.len() != adverse_spots.len() {
            return Err(format!(
                "close_ns_vec length {} != adverse_spots length {}",
                close_ns_vec.len(),
                adverse_spots.len()
            ));
        }
        let mut out = Vec::with_capacity(close_ns_vec.len());
        for (k, (&ts_ns, &spot_px)) in close_ns_vec.iter().zip(adverse_spots.iter()).enumerate() {
            let (m, b, iv) = self.mark_position_at_ns(
                ts_ns,
                is_call,
                exp_ord,
                long_strike,
                short_strike,
                is_credit_spread,
                spot_px,
                causal_iv,
            )?;
            out.push((k, m, b, iv));
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mark_position_chain_at_ns(
        &self,
        as_of_utc_ns: i64,
        min_dte: i32,
        max_dte: i32,
        is_call: bool,
        exp_ord: i32,
        long_strike: f64,
        short_strike: Option<f64>,
        is_credit_spread: bool,
        spot_price: f64,
        causal_iv: Option<f64>,
        entry_iv: f64,
        short_entry_iv: Option<f64>,
        fallback_risk_free_rate: f64,
        fallback_dividend_yield: f64,
        fallback_min_half_spread: f64,
        fallback_spread_pct_of_mid: f64,
        use_calendar_time: bool,
    ) -> Result<(f64, f64, f64, bool, f64, f64, bool, f64, f64), String> {
        validate_spot_inner(spot_price)?;
        let t_rem = if use_calendar_time {
            calendar_years_to_expiry_impl(as_of_utc_ns, exp_ord)
        } else {
            trading_days_to_expiry_impl(as_of_utc_ns, exp_ord) / TRADING_DAYS_PER_YEAR
        };

        let base_ord = utc_ns_to_et_date_ord(as_of_utc_ns);
        let exps = self.build_expirations(base_ord, min_dte, max_dte);
        let exp_present = exps.contains(&exp_ord);
        let iv = self.resolve_iv(causal_iv);
        let grid_opt = if exp_present {
            let (step, atm, n_side) =
                self.strike_grid_params(as_of_utc_ns, spot_price, iv, &exps)?;
            let t_chain = trading_days_to_expiry_impl(as_of_utc_ns, exp_ord) / TRADING_DAYS_PER_YEAR;
            Some((step, atm, n_side, t_chain))
        } else {
            None
        };

        let quote_leg = |target_k: f64| -> Option<(f64, f64, f64, f64, f64)> {
            let (step, atm, n_side, t_chain) = grid_opt?;
            let k = Self::find_strike_on_grid(target_k, step, atm, n_side)?;
            let m = bs_price_unchecked(
                spot_price,
                k,
                t_chain,
                self.risk_free_rate,
                iv,
                is_call,
                self.dividend_yield,
            );
            let half_sp = self.min_half_spread.max(self.spread_pct_of_mid * m);
            let b = 0.0_f64.max(m - half_sp);
            let a = m + half_sp;
            if has_valid_quote(b, a, m) {
                Some((m, b, a, iv, 0.5 * 0.0_f64.max(a - b)))
            } else {
                None
            }
        };

        let (long_mid, long_bid, long_iv, long_valid, long_raw_iv, long_half_spread) =
            if let Some((m, b, _, r_iv, hs)) = quote_leg(long_strike) {
                let l_iv = if r_iv.is_finite() && r_iv > 0.0 {
                    r_iv
                } else {
                    entry_iv
                };
                (m, b, l_iv, true, r_iv, hs)
            } else {
                let (rm, rb, _, riv) = Self::reprice_leg_with_params(
                    spot_price,
                    long_strike,
                    t_rem,
                    fallback_risk_free_rate,
                    entry_iv,
                    is_call,
                    fallback_dividend_yield,
                    fallback_min_half_spread,
                    fallback_spread_pct_of_mid,
                );
                (rm, rb, riv, false, 0.0, 0.0)
            };

        let Some(short_k) = short_strike else {
            return Ok((
                long_mid,
                long_bid,
                long_iv,
                long_valid,
                long_raw_iv,
                long_half_spread,
                false,
                0.0,
                0.0,
            ));
        };

        let short_iv_fb = match short_entry_iv {
            Some(v) if v.is_finite() && v > 0.0 => v,
            _ => long_iv,
        };

        let (short_mid, short_ask, short_iv_cur, short_valid, short_raw_iv, short_half_spread) =
            if let Some((m, _, a, r_iv, hs)) = quote_leg(short_k) {
                let s_iv = if r_iv.is_finite() && r_iv > 0.0 {
                    r_iv
                } else {
                    short_iv_fb
                };
                (m, a, s_iv, true, r_iv, hs)
            } else {
                let (rm, _, ra, riv) = Self::reprice_leg_with_params(
                    spot_price,
                    short_k,
                    t_rem,
                    fallback_risk_free_rate,
                    short_iv_fb,
                    is_call,
                    fallback_dividend_yield,
                    fallback_min_half_spread,
                    fallback_spread_pct_of_mid,
                );
                (rm, ra, riv, false, 0.0, 0.0)
            };

        if is_credit_spread {
            let width = (short_k - long_strike).abs();
            let close_mid = width.min(0.0_f64.max(short_mid - long_mid));
            let close_ask = width.min(close_mid.max(short_ask - long_bid));
            Ok((
                close_mid,
                close_ask,
                short_iv_cur,
                long_valid,
                long_raw_iv,
                long_half_spread,
                short_valid,
                short_raw_iv,
                short_half_spread,
            ))
        } else {
            let spread_mid = 0.0_f64.max(long_mid - short_mid);
            let spread_bid = 0.0_f64.max(long_bid - short_ask);
            Ok((
                spread_mid,
                spread_bid,
                long_iv,
                long_valid,
                long_raw_iv,
                long_half_spread,
                short_valid,
                short_raw_iv,
                short_half_spread,
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_contract_at_ns(
        &self,
        underlying: &str,
        as_of_utc_ns: i64,
        spot_price: f64,
        causal_iv: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        is_call_direction: bool,
        use_credit_spread: bool,
        force_debit_spread: bool,
        reject_credit_iv_below_min: bool,
        min_allowed_exp_ord: Option<i32>,
        dte_min: i32,
        dte_max: i32,
        delta_min: f64,
        delta_max: f64,
        min_option_open_interest: i32,
        max_option_spread_dollars: f64,
        max_option_spread_pct_of_mid: f64,
        credit_spread_max_leg_spread_dollars: f64,
        credit_spread_max_leg_spread_pct_of_mid: f64,
        credit_spread_put_short_delta_min: f64,
        credit_spread_put_short_delta_max: f64,
        spread_width_min_dollars: f64,
        spread_width_max_dollars: f64,
        min_credit_dollars: f64,
        min_credit_to_width_ratio: f64,
        option_tick_size: f64,
        entry_limit_mid_offset: f64,
        contract_multiplier: i32,
        high_iv_rank_threshold: f64,
        high_vix_spread_threshold: f64,
        high_atm_iv_spread_threshold: Option<f64>,
        allow_high_iv_call_debit_spread: bool,
        allow_high_iv_put_debit_spread: bool,
        debit_spread_max_leg_spread_dollars: Option<f64>,
        enforce_debit_spread_delta_band: bool,
        debit_spread_fallback_to_long_option: bool,
        debit_spread_long_delta_min: f64,
        debit_spread_long_delta_max: f64,
        debit_spread_short_delta_min: f64,
        debit_spread_short_delta_max: f64,
        min_contract_iv_put: Option<f64>,
        vix_value: Option<f64>,
        entry_iv_rank: Option<f64>,
        atm_iv: Option<f64>,
        target_t2: Option<f64>,
    ) -> Result<RustContractSelectionResult, String> {
        if reject_credit_iv_below_min {
            return Ok(RustContractSelectionResult::rejected(
                Some(as_of_utc_ns),
                spot_price,
                "CREDIT_IV_BELOW_MIN",
            ));
        }
        validate_spot_inner(spot_price)?;
        let base_ord = utc_ns_to_et_date_ord(as_of_utc_ns);
        let exps = self.build_expirations(base_ord, min_dte, max_dte);
        if exps.is_empty() {
            return Ok(RustContractSelectionResult::rejected(
                Some(as_of_utc_ns),
                spot_price,
                "OPTION_CHAIN_EMPTY",
            ));
        }

        let iv = self.resolve_iv(causal_iv);
        let (step, atm, n_side) = self.strike_grid_params(as_of_utc_ns, spot_price, iv, &exps)?;
        let strikes = self.build_strikes(step, atm, n_side);
        let right_is_call = if use_credit_spread {
            false
        } else {
            is_call_direction
        };

        let mut rows: Vec<ActiveSelectionRow> = Vec::with_capacity(exps.len() * strikes.len());
        let mut idx = 0usize;
        for &exp_ord in &exps {
            let dte_cal = exp_ord - base_ord;
            let dte_trad = trading_days_to_expiry_impl(as_of_utc_ns, exp_ord);
            let t_years = dte_trad / TRADING_DAYS_PER_YEAR;
            for &strike in &strikes {
                let (oi, _) = synth_oi_and_vol(strike, spot_price);
                let mid = bs_price_unchecked(
                    spot_price,
                    strike,
                    t_years,
                    self.risk_free_rate,
                    iv,
                    right_is_call,
                    self.dividend_yield,
                );
                let (delta, _, _, _) = bs_greeks_unchecked(
                    spot_price,
                    strike,
                    t_years,
                    self.risk_free_rate,
                    iv,
                    right_is_call,
                    self.dividend_yield,
                );
                let half_sp = self.min_half_spread.max(self.spread_pct_of_mid * mid);
                let bid = 0.0_f64.max(mid - half_sp);
                let ask = mid + half_sp;
                rows.push(ActiveSelectionRow {
                    row_idx: idx,
                    exp_ord,
                    dte_cal,
                    dte_trad,
                    is_call: right_is_call,
                    strike,
                    bid,
                    ask,
                    mid,
                    iv,
                    delta,
                    open_interest: oi,
                });
                idx += 1;
            }
        }

        let params = SelectionParams {
            is_call_direction,
            use_credit_spread,
            force_debit_spread,
            reject_credit_iv_below_min: false,
            min_allowed_exp_ord,
            dte_min,
            dte_max,
            delta_min,
            delta_max,
            min_option_open_interest,
            max_option_spread_dollars,
            max_option_spread_pct_of_mid,
            credit_spread_max_leg_spread_dollars,
            credit_spread_max_leg_spread_pct_of_mid,
            credit_spread_put_short_delta_min,
            credit_spread_put_short_delta_max,
            spread_width_min_dollars,
            spread_width_max_dollars,
            min_credit_dollars,
            min_credit_to_width_ratio,
            option_tick_size,
            entry_limit_mid_offset,
            contract_multiplier,
            high_iv_rank_threshold,
            high_vix_spread_threshold,
            high_atm_iv_spread_threshold,
            allow_high_iv_call_debit_spread,
            allow_high_iv_put_debit_spread,
            debit_spread_max_leg_spread_dollars,
            enforce_debit_spread_delta_band,
            debit_spread_fallback_to_long_option,
            debit_spread_long_delta_min,
            debit_spread_long_delta_max,
            debit_spread_short_delta_min,
            debit_spread_short_delta_max,
            min_contract_iv_put,
            vix_value,
            entry_iv_rank,
            atm_iv,
            target_t2,
        };

        let mut res = select_contract_from_rows(&rows, base_ord, &params);
        res.matched_ns = Some(as_of_utc_ns);
        res.resolved_spot = spot_price;
        if res.accepted {
            let p_row = rows[res.primary_row_idx];
            res.primary_leg = Some(self.build_full_leg_tuple(
                underlying,
                as_of_utc_ns,
                base_ord,
                spot_price,
                iv,
                p_row.exp_ord,
                p_row.is_call,
                p_row.strike,
            ));
            if let Some(s_idx) = res.secondary_row_idx {
                let s_row = rows[s_idx];
                res.secondary_leg = Some(self.build_full_leg_tuple(
                    underlying,
                    as_of_utc_ns,
                    base_ord,
                    spot_price,
                    iv,
                    s_row.exp_ord,
                    s_row.is_call,
                    s_row.strike,
                ));
            }
        }
        Ok(res)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_runner_lock_short_at_ns(
        &self,
        as_of_utc_ns: i64,
        spot_price: f64,
        causal_iv: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        target_exp_ord: i32,
        target_is_call: bool,
        long_strike: f64,
        entry_fill_price: f64,
        min_width: f64,
        max_width: f64,
        min_open_interest: i32,
        max_spread_dollars: f64,
        max_spread_pct_of_mid: f64,
    ) -> Result<Option<(f64, f64, f64)>, String> {
        validate_spot_inner(spot_price)?;
        let base_ord = utc_ns_to_et_date_ord(as_of_utc_ns);
        let exps = self.build_expirations(base_ord, min_dte, max_dte);
        if !exps.contains(&target_exp_ord) {
            return Ok(None);
        }

        let iv = self.resolve_iv(causal_iv);
        let (step, atm, n_side) = self.strike_grid_params(as_of_utc_ns, spot_price, iv, &exps)?;
        let dte_trad = trading_days_to_expiry_impl(as_of_utc_ns, target_exp_ord);
        let t_years = dte_trad / TRADING_DAYS_PER_YEAR;

        let (k_lo, k_hi) = if target_is_call {
            (long_strike + min_width, long_strike + max_width)
        } else {
            (long_strike - max_width, long_strike - min_width)
        };
        let off_lo = (((k_lo - atm) / step).floor() as i64 - 1).max(-n_side);
        let off_hi = (((k_hi - atm) / step).ceil() as i64 + 1).min(n_side);

        let mut seen_k: Vec<f64> = Vec::new();
        let mut best: Option<(f64, f64, f64, f64)> = None;
        for offset in off_lo..=off_hi {
            let raw = atm + (offset as f64) * step;
            if raw <= 0.0 {
                continue;
            }
            let strike = py_round_6(step.max(raw));
            if seen_k.last().is_some_and(|&prev| prev == strike) {
                continue;
            }
            seen_k.push(strike);

            let width = if !target_is_call {
                long_strike - strike
            } else {
                strike - long_strike
            };
            if !(min_width <= width && width <= max_width) {
                continue;
            }
            let (oi, _) = synth_oi_and_vol(strike, spot_price);
            if oi < min_open_interest {
                continue;
            }
            let mid = bs_price_unchecked(
                spot_price,
                strike,
                t_years,
                self.risk_free_rate,
                iv,
                target_is_call,
                self.dividend_yield,
            );
            let half_sp = self.min_half_spread.max(self.spread_pct_of_mid * mid);
            let bid = 0.0_f64.max(mid - half_sp);
            let ask = mid + half_sp;
            if !(bid.is_finite() && ask.is_finite() && mid.is_finite()) {
                continue;
            }
            if bid <= 0.0 || ask < bid || mid <= 0.0 {
                continue;
            }
            let sp = 0.0_f64.max(ask - bid);
            if sp > max_spread_dollars || (sp / mid) > max_spread_pct_of_mid {
                continue;
            }
            if bid < entry_fill_price {
                continue;
            }
            let neg_dist = -(strike - long_strike).abs();
            let better = match best {
                None => true,
                Some((_, best_bid, _, best_nd)) => {
                    bid > best_bid || (bid == best_bid && neg_dist > best_nd)
                }
            };
            if better {
                best = Some((strike, bid, iv, neg_dist));
            }
        }
        Ok(best.map(|(s, b, v, _)| (s, b, v)))
    }

    pub(crate) fn synthesize_columns_at_ns(
        &self,
        underlying: &str,
        as_of_utc_ns: i64,
        spot_price: f64,
        causal_iv: Option<f64>,
        min_dte: i32,
        max_dte: i32,
    ) -> Result<RustSyntheticChainColumns, String> {
        validate_spot_inner(spot_price)?;
        let base_ord = utc_ns_to_et_date_ord(as_of_utc_ns);
        let exps = self.build_expirations(base_ord, min_dte, max_dte);
        if exps.is_empty() {
            return Ok(RustSyntheticChainColumns {
                exp_ord: Vec::new(),
                dte_calendar: Vec::new(),
                dte_trading: Vec::new(),
                is_call: Vec::new(),
                strike: Vec::new(),
                bid: Vec::new(),
                ask: Vec::new(),
                mid: Vec::new(),
                iv: Vec::new(),
                delta: Vec::new(),
                gamma: Vec::new(),
                theta: Vec::new(),
                vega: Vec::new(),
                open_interest: Vec::new(),
                volume: Vec::new(),
                option_symbol: Vec::new(),
            });
        }
        let iv = self.resolve_iv(causal_iv);
        let (step, atm, n_side) = self.strike_grid_params(as_of_utc_ns, spot_price, iv, &exps)?;
        let strikes = self.build_strikes(step, atm, n_side);
        let cap = exps.len() * strikes.len() * 2;

        let mut c_exp = Vec::with_capacity(cap);
        let mut c_dcal = Vec::with_capacity(cap);
        let mut c_dtrad = Vec::with_capacity(cap);
        let mut c_isc = Vec::with_capacity(cap);
        let mut c_k = Vec::with_capacity(cap);
        let mut c_bid = Vec::with_capacity(cap);
        let mut c_ask = Vec::with_capacity(cap);
        let mut c_mid = Vec::with_capacity(cap);
        let mut c_iv = Vec::with_capacity(cap);
        let mut c_delta = Vec::with_capacity(cap);
        let mut c_gamma = Vec::with_capacity(cap);
        let mut c_theta = Vec::with_capacity(cap);
        let mut c_vega = Vec::with_capacity(cap);
        let mut c_oi = Vec::with_capacity(cap);
        let mut c_vol = Vec::with_capacity(cap);
        let mut c_sym = Vec::with_capacity(cap);

        for &exp_ord in &exps {
            let dte_cal = exp_ord - base_ord;
            let dte_trad = trading_days_to_expiry_impl(as_of_utc_ns, exp_ord);
            let t_years = dte_trad / TRADING_DAYS_PER_YEAR;
            for &strike in &strikes {
                let (oi, vol) = synth_oi_and_vol(strike, spot_price);
                for is_call in [true, false] {
                    let mid = bs_price_unchecked(
                        spot_price,
                        strike,
                        t_years,
                        self.risk_free_rate,
                        iv,
                        is_call,
                        self.dividend_yield,
                    );
                    let (delta, gamma, theta, vega) = bs_greeks_unchecked(
                        spot_price,
                        strike,
                        t_years,
                        self.risk_free_rate,
                        iv,
                        is_call,
                        self.dividend_yield,
                    );
                    let half_sp = self.min_half_spread.max(self.spread_pct_of_mid * mid);
                    let bid = 0.0_f64.max(mid - half_sp);
                    let ask = mid + half_sp;
                    let occ = format_occ_symbol(underlying, exp_ord, is_call, strike);
                    c_exp.push(exp_ord);
                    c_dcal.push(dte_cal);
                    c_dtrad.push(dte_trad);
                    c_isc.push(if is_call { 1u8 } else { 0u8 });
                    c_k.push(strike);
                    c_bid.push(bid);
                    c_ask.push(ask);
                    c_mid.push(mid);
                    c_iv.push(iv);
                    c_delta.push(delta);
                    c_gamma.push(gamma);
                    c_theta.push(theta);
                    c_vega.push(vega);
                    c_oi.push(oi);
                    c_vol.push(vol);
                    c_sym.push(occ);
                }
            }
        }

        Ok(RustSyntheticChainColumns {
            exp_ord: c_exp,
            dte_calendar: c_dcal,
            dte_trading: c_dtrad,
            is_call: c_isc,
            strike: c_k,
            bid: c_bid,
            ask: c_ask,
            mid: c_mid,
            iv: c_iv,
            delta: c_delta,
            gamma: c_gamma,
            theta: c_theta,
            vega: c_vega,
            open_interest: c_oi,
            volume: c_vol,
            option_symbol: c_sym,
        })
    }
    fn build_full_leg_tuple(
        &self,
        sym: &str,
        as_of_utc_ns: i64,
        base_ord: i32,
        spot_price: f64,
        iv: f64,
        exp_ord: i32,
        is_call: bool,
        strike: f64,
    ) -> SyntheticLegTuple {
        let dte_cal = exp_ord - base_ord;
        let dte_trad = trading_days_to_expiry_impl(as_of_utc_ns, exp_ord);
        let t_years = dte_trad / TRADING_DAYS_PER_YEAR;
        let mid = bs_price_unchecked(
            spot_price,
            strike,
            t_years,
            self.risk_free_rate,
            iv,
            is_call,
            self.dividend_yield,
        );
        let (delta, gamma, theta, vega) = bs_greeks_unchecked(
            spot_price,
            strike,
            t_years,
            self.risk_free_rate,
            iv,
            is_call,
            self.dividend_yield,
        );
        let half_sp = self.min_half_spread.max(self.spread_pct_of_mid * mid);
        let bid = 0.0_f64.max(mid - half_sp);
        let ask = mid + half_sp;
        let (oi, vol) = synth_oi_and_vol(strike, spot_price);
        let occ = format_occ_symbol(sym, exp_ord, is_call, strike);
        SyntheticLegTuple(
            exp_ord, dte_cal, dte_trad, is_call, strike, bid, ask, mid, iv, delta, gamma, theta,
            vega, oi, vol, occ,
        )
    }
}

#[pymethods]
impl RustSyntheticChainGenerator {
    #[new]
    #[pyo3(signature = (
        iv_rv_multiplier,
        risk_free_rate,
        dividend_yield,
        min_half_spread,
        spread_pct_of_mid,
        default_rv,
        min_iv,
        max_iv,
        dte_grid,
        num_strikes_each_side,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        iv_rv_multiplier: f64,
        risk_free_rate: f64,
        dividend_yield: f64,
        min_half_spread: f64,
        spread_pct_of_mid: f64,
        default_rv: f64,
        min_iv: f64,
        max_iv: f64,
        dte_grid: Vec<i32>,
        num_strikes_each_side: i32,
    ) -> PyResult<Self> {
        if !iv_rv_multiplier.is_finite() || iv_rv_multiplier <= 0.0 {
            return Err(PyValueError::new_err("iv_rv_multiplier must be finite and > 0"));
        }
        if !min_half_spread.is_finite() || min_half_spread < 0.0 {
            return Err(PyValueError::new_err("min_half_spread must be finite and >= 0"));
        }
        if !spread_pct_of_mid.is_finite() || spread_pct_of_mid < 0.0 {
            return Err(PyValueError::new_err("spread_pct_of_mid must be finite and >= 0"));
        }
        if num_strikes_each_side < 1 {
            return Err(PyValueError::new_err("num_strikes_each_side must be >= 1"));
        }
        let mut grid: Vec<i32> = dte_grid.into_iter().filter(|&d| d >= 0).collect();
        grid.sort_unstable();
        grid.dedup();
        if grid.len() > 128 {
            return Err(PyValueError::new_err(format!(
                "dte_grid length {} exceeds maximum supported size 128",
                grid.len()
            )));
        }
        let mut dte_grid_arr = [0i32; 128];
        for (idx, &v) in grid.iter().enumerate() {
            dte_grid_arr[idx] = v;
        }
        Ok(Self {
            spec: SyntheticChainSpec {
                iv_rv_multiplier,
                risk_free_rate,
                dividend_yield,
                min_half_spread,
                spread_pct_of_mid,
                default_rv,
                min_iv,
                max_iv,
                dte_grid: dte_grid_arr,
                dte_grid_len: grid.len(),
                num_strikes_each_side,
            },
        })
    }

    #[pyo3(signature = (
        as_of_utc_ns,
        spot_price,
        causal_iv,
        min_dte,
        max_dte,
        gex_dte_min,
        gex_dte_max,
        gex_intraday_dte_max,
        dealer_sign_convention,
        gamma_flip_span_pct,
        gamma_flip_grid_step,
        risk_free_rate,
        dividend_yield,
        positive_gex_sizing_mult,
        vix_value,
        vix_negative_gex_threshold,
        vix_positive_gex_threshold,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn compute_gex_at_ns(
        &self,
        as_of_utc_ns: i64,
        spot_price: f64,
        causal_iv: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        gex_dte_min: i32,
        gex_dte_max: i32,
        gex_intraday_dte_max: i32,
        dealer_sign_convention: f64,
        gamma_flip_span_pct: f64,
        gamma_flip_grid_step: f64,
        risk_free_rate: f64,
        dividend_yield: f64,
        positive_gex_sizing_mult: f64,
        vix_value: Option<f64>,
        vix_negative_gex_threshold: f64,
        vix_positive_gex_threshold: f64,
    ) -> PyResult<RustGexResult> {
        self.spec
            .compute_gex_at_ns(
                as_of_utc_ns,
                spot_price,
                causal_iv,
                min_dte,
                max_dte,
                gex_dte_min,
                gex_dte_max,
                gex_intraday_dte_max,
                dealer_sign_convention,
                gamma_flip_span_pct,
                gamma_flip_grid_step,
                risk_free_rate,
                dividend_yield,
                positive_gex_sizing_mult,
                vix_value,
                vix_negative_gex_threshold,
                vix_positive_gex_threshold,
            )
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (as_of_utc_ns, spot_price, causal_iv, fallback_iv, min_dte, max_dte))]
    pub fn extract_em_inputs_at_ns(
        &self,
        as_of_utc_ns: i64,
        spot_price: f64,
        causal_iv: Option<f64>,
        fallback_iv: f64,
        min_dte: i32,
        max_dte: i32,
    ) -> PyResult<(bool, f64, Option<f64>)> {
        self.spec
            .extract_em_inputs_at_ns(
                as_of_utc_ns,
                spot_price,
                causal_iv,
                fallback_iv,
                min_dte,
                max_dte,
            )
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (as_of_utc_ns, spot_price, causal_iv, min_dte, max_dte))]
    pub fn compute_iv_term_ratio_at_ns(
        &self,
        as_of_utc_ns: i64,
        spot_price: f64,
        causal_iv: Option<f64>,
        min_dte: i32,
        max_dte: i32,
    ) -> PyResult<Option<f64>> {
        self.spec
            .compute_iv_term_ratio_at_ns(as_of_utc_ns, spot_price, causal_iv, min_dte, max_dte)
            .map_err(PyValueError::new_err)
    }

    /// Direct O(1) synthetic BS mark matching ``_mark_position_at`` with ``chain=None``
    /// on ``CausalSyntheticChainAdapter``. Returns ``(mark_mid, mark_bid_or_ask, mark_iv)``.
    #[pyo3(signature = (
        as_of_utc_ns,
        is_call,
        exp_ord,
        long_strike,
        short_strike,
        is_credit_spread,
        spot_price,
        causal_iv,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn mark_position_at_ns(
        &self,
        as_of_utc_ns: i64,
        is_call: bool,
        exp_ord: i32,
        long_strike: f64,
        short_strike: Option<f64>,
        is_credit_spread: bool,
        spot_price: f64,
        causal_iv: Option<f64>,
    ) -> PyResult<(f64, f64, f64)> {
        self.spec
            .mark_position_at_ns(
                as_of_utc_ns,
                is_call,
                exp_ord,
                long_strike,
                short_strike,
                is_credit_spread,
                spot_price,
                causal_iv,
            )
            .map_err(PyValueError::new_err)
    }

    /// Batch O(1) synthetic BS marks over 1m window timestamps and adverse spots.
    #[pyo3(signature = (
        close_ns_vec,
        adverse_spots,
        is_call,
        exp_ord,
        long_strike,
        short_strike,
        is_credit_spread,
        causal_iv,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn mark_position_1m_window_at_ns(
        &self,
        close_ns_vec: Vec<i64>,
        adverse_spots: Vec<f64>,
        is_call: bool,
        exp_ord: i32,
        long_strike: f64,
        short_strike: Option<f64>,
        is_credit_spread: bool,
        causal_iv: Option<f64>,
    ) -> PyResult<Vec<(usize, f64, f64, f64)>> {
        self.spec
            .mark_position_1m_window_at_ns(
                &close_ns_vec,
                &adverse_spots,
                is_call,
                exp_ord,
                long_strike,
                short_strike,
                is_credit_spread,
                causal_iv,
            )
            .map_err(PyValueError::new_err)
    }

    /// Direct O(1) parity with ``pos_chain = adapter.get_chain(...)`` +
    /// ``_mark_position_quotes(pos, pos_chain, ...)``.
    /// Returns ``(mark_mid, mark_bid_or_ask, mark_iv, long_valid, long_raw_iv,
    /// long_half_spread, short_valid, short_raw_iv, short_half_spread)``.
    #[pyo3(signature = (
        as_of_utc_ns,
        min_dte,
        max_dte,
        is_call,
        exp_ord,
        long_strike,
        short_strike,
        is_credit_spread,
        spot_price,
        causal_iv,
        entry_iv,
        short_entry_iv,
        fallback_risk_free_rate,
        fallback_dividend_yield,
        fallback_min_half_spread,
        fallback_spread_pct_of_mid,
        use_calendar_time,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn mark_position_chain_at_ns(
        &self,
        as_of_utc_ns: i64,
        min_dte: i32,
        max_dte: i32,
        is_call: bool,
        exp_ord: i32,
        long_strike: f64,
        short_strike: Option<f64>,
        is_credit_spread: bool,
        spot_price: f64,
        causal_iv: Option<f64>,
        entry_iv: f64,
        short_entry_iv: Option<f64>,
        fallback_risk_free_rate: f64,
        fallback_dividend_yield: f64,
        fallback_min_half_spread: f64,
        fallback_spread_pct_of_mid: f64,
        use_calendar_time: bool,
    ) -> PyResult<(f64, f64, f64, bool, f64, f64, bool, f64, f64)> {
        self.spec
            .mark_position_chain_at_ns(
                as_of_utc_ns,
                min_dte,
                max_dte,
                is_call,
                exp_ord,
                long_strike,
                short_strike,
                is_credit_spread,
                spot_price,
                causal_iv,
                entry_iv,
                short_entry_iv,
                fallback_risk_free_rate,
                fallback_dividend_yield,
                fallback_min_half_spread,
                fallback_spread_pct_of_mid,
                use_calendar_time,
            )
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (
        underlying,
        as_of_utc_ns,
        spot_price,
        causal_iv,
        min_dte,
        max_dte,
        is_call_direction,
        use_credit_spread,
        force_debit_spread,
        reject_credit_iv_below_min,
        min_allowed_exp_ord,
        dte_min,
        dte_max,
        delta_min,
        delta_max,
        min_option_open_interest,
        max_option_spread_dollars,
        max_option_spread_pct_of_mid,
        credit_spread_max_leg_spread_dollars,
        credit_spread_max_leg_spread_pct_of_mid,
        credit_spread_put_short_delta_min,
        credit_spread_put_short_delta_max,
        spread_width_min_dollars,
        spread_width_max_dollars,
        min_credit_dollars,
        min_credit_to_width_ratio,
        option_tick_size,
        entry_limit_mid_offset,
        contract_multiplier,
        high_iv_rank_threshold,
        high_vix_spread_threshold,
        high_atm_iv_spread_threshold,
        allow_high_iv_call_debit_spread,
        allow_high_iv_put_debit_spread,
        debit_spread_max_leg_spread_dollars,
        enforce_debit_spread_delta_band,
        debit_spread_fallback_to_long_option,
        debit_spread_long_delta_min,
        debit_spread_long_delta_max,
        debit_spread_short_delta_min,
        debit_spread_short_delta_max,
        min_contract_iv_put,
        vix_value,
        entry_iv_rank,
        atm_iv,
        target_t2,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn select_contract_at_ns(
        &self,
        underlying: &str,
        as_of_utc_ns: i64,
        spot_price: f64,
        causal_iv: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        is_call_direction: bool,
        use_credit_spread: bool,
        force_debit_spread: bool,
        reject_credit_iv_below_min: bool,
        min_allowed_exp_ord: Option<i32>,
        dte_min: i32,
        dte_max: i32,
        delta_min: f64,
        delta_max: f64,
        min_option_open_interest: i32,
        max_option_spread_dollars: f64,
        max_option_spread_pct_of_mid: f64,
        credit_spread_max_leg_spread_dollars: f64,
        credit_spread_max_leg_spread_pct_of_mid: f64,
        credit_spread_put_short_delta_min: f64,
        credit_spread_put_short_delta_max: f64,
        spread_width_min_dollars: f64,
        spread_width_max_dollars: f64,
        min_credit_dollars: f64,
        min_credit_to_width_ratio: f64,
        option_tick_size: f64,
        entry_limit_mid_offset: f64,
        contract_multiplier: i32,
        high_iv_rank_threshold: f64,
        high_vix_spread_threshold: f64,
        high_atm_iv_spread_threshold: Option<f64>,
        allow_high_iv_call_debit_spread: bool,
        allow_high_iv_put_debit_spread: bool,
        debit_spread_max_leg_spread_dollars: Option<f64>,
        enforce_debit_spread_delta_band: bool,
        debit_spread_fallback_to_long_option: bool,
        debit_spread_long_delta_min: f64,
        debit_spread_long_delta_max: f64,
        debit_spread_short_delta_min: f64,
        debit_spread_short_delta_max: f64,
        min_contract_iv_put: Option<f64>,
        vix_value: Option<f64>,
        entry_iv_rank: Option<f64>,
        atm_iv: Option<f64>,
        target_t2: Option<f64>,
    ) -> PyResult<RustContractSelectionResult> {
        self.spec
            .select_contract_at_ns(
                underlying,
                as_of_utc_ns,
                spot_price,
                causal_iv,
                min_dte,
                max_dte,
                is_call_direction,
                use_credit_spread,
                force_debit_spread,
                reject_credit_iv_below_min,
                min_allowed_exp_ord,
                dte_min,
                dte_max,
                delta_min,
                delta_max,
                min_option_open_interest,
                max_option_spread_dollars,
                max_option_spread_pct_of_mid,
                credit_spread_max_leg_spread_dollars,
                credit_spread_max_leg_spread_pct_of_mid,
                credit_spread_put_short_delta_min,
                credit_spread_put_short_delta_max,
                spread_width_min_dollars,
                spread_width_max_dollars,
                min_credit_dollars,
                min_credit_to_width_ratio,
                option_tick_size,
                entry_limit_mid_offset,
                contract_multiplier,
                high_iv_rank_threshold,
                high_vix_spread_threshold,
                high_atm_iv_spread_threshold,
                allow_high_iv_call_debit_spread,
                allow_high_iv_put_debit_spread,
                debit_spread_max_leg_spread_dollars,
                enforce_debit_spread_delta_band,
                debit_spread_fallback_to_long_option,
                debit_spread_long_delta_min,
                debit_spread_long_delta_max,
                debit_spread_short_delta_min,
                debit_spread_short_delta_max,
                min_contract_iv_put,
                vix_value,
                entry_iv_rank,
                atm_iv,
                target_t2,
            )
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (
        as_of_utc_ns,
        spot_price,
        causal_iv,
        min_dte,
        max_dte,
        target_exp_ord,
        target_is_call,
        long_strike,
        entry_fill_price,
        min_width,
        max_width,
        min_open_interest,
        max_spread_dollars,
        max_spread_pct_of_mid,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn find_runner_lock_short_at_ns(
        &self,
        as_of_utc_ns: i64,
        spot_price: f64,
        causal_iv: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        target_exp_ord: i32,
        target_is_call: bool,
        long_strike: f64,
        entry_fill_price: f64,
        min_width: f64,
        max_width: f64,
        min_open_interest: i32,
        max_spread_dollars: f64,
        max_spread_pct_of_mid: f64,
    ) -> PyResult<Option<(f64, f64, f64)>> {
        self.spec
            .find_runner_lock_short_at_ns(
                as_of_utc_ns,
                spot_price,
                causal_iv,
                min_dte,
                max_dte,
                target_exp_ord,
                target_is_call,
                long_strike,
                entry_fill_price,
                min_width,
                max_width,
                min_open_interest,
                max_spread_dollars,
                max_spread_pct_of_mid,
            )
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (underlying, as_of_utc_ns, spot_price, causal_iv, min_dte, max_dte))]
    pub fn synthesize_columns_at_ns(
        &self,
        underlying: &str,
        as_of_utc_ns: i64,
        spot_price: f64,
        causal_iv: Option<f64>,
        min_dte: i32,
        max_dte: i32,
    ) -> PyResult<RustSyntheticChainColumns> {
        self.spec
            .synthesize_columns_at_ns(underlying, as_of_utc_ns, spot_price, causal_iv, min_dte, max_dte)
            .map_err(PyValueError::new_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dte::{date_ord_from_civil, unix_days_from_civil};

    fn make_gen() -> RustSyntheticChainGenerator {
        RustSyntheticChainGenerator::new(
            1.1,
            0.045,
            0.0,
            0.01,
            0.002,
            0.20,
            0.08,
            1.50,
            vec![0, 1, 2, 3, 5, 7],
            15,
        )
        .expect("valid gen")
    }

    #[test]
    fn test_strike_helpers_and_occ_symbol() {
        assert_eq!(strike_increment(15.0).unwrap(), 0.5);
        assert_eq!(strike_increment(100.0).unwrap(), 1.0);
        assert_eq!(strike_increment(400.0).unwrap(), 2.5);
        assert_eq!(strike_increment(550.0).unwrap(), 5.0);
        assert!(strike_increment(0.0).is_err());

        assert_eq!(round_strike_default(502.5, 5.0), 500.0); // 100.5 -> even 100 * 5 = 500
        assert_eq!(round_strike_default(507.5, 5.0), 510.0); // 101.5 -> even 102 * 5 = 510

        let exp = date_ord_from_civil(2024, 1, 12) as i32;
        assert_eq!(
            format_occ_symbol("spy", exp, true, 500.0),
            "SPY   240112C00500000"
        );
        assert_eq!(
            format_occ_symbol("qqq", exp, false, 402.5),
            "QQQ   240112P00402500"
        );
    }

    #[test]
    fn test_synthetic_generator_all_methods_and_aged_expiry_miss() {
        let gen = make_gen();
        // 2024-01-05 (Fri) 10:00:00 EST = 15:00:00 UTC
        let ts = (unix_days_from_civil(2024, 1, 5) * 86_400 + 15 * 3600) * 1_000_000_000;
        let exp1 = date_ord_from_civil(2024, 1, 8) as i32; // Mon (1 trad DTE)
        let exp4 = date_ord_from_civil(2024, 1, 11) as i32; // Thu (4 trad DTE - NOT in dte_grid)

        // synthesize_columns_at_ns
        let cols = gen
            .synthesize_columns_at_ns("SPY", ts, 500.0, Some(0.20), 0, 14)
            .expect("cols");
        assert!(!cols.exp_ord.is_empty());
        assert_eq!(cols.exp_ord.len(), cols.option_symbol.len());
        assert_eq!(cols.is_call[0], 1);
        assert_eq!(cols.is_call[1], 0);

        // extract_em_inputs_at_ns
        let (has, em_iv, straddle) = gen
            .extract_em_inputs_at_ns(ts, 500.0, Some(0.20), 0.30, 0, 14)
            .expect("em");
        assert!(has);
        assert!((em_iv - 0.22).abs() < 1e-12);
        assert!(straddle.expect("straddle") > 0.0);

        // compute_gex_at_ns
        let gex = gen
            .compute_gex_at_ns(
                ts, 500.0, Some(0.20), 0, 14, 0, 7, 1, 1.0, 0.05, 0.5, 0.045, 0.0, 0.5, None, 20.0,
                16.0,
            )
            .expect("gex");
        assert!(!gex.used_vix_proxy);
        assert_eq!(gex.matched_ns, Some(ts));

        // compute_iv_term_ratio_at_ns (flat IV -> ratio == 1.0)
        let ratio = gen
            .compute_iv_term_ratio_at_ns(ts, 500.0, Some(0.20), 0, 14)
            .expect("term")
            .expect("some");
        assert!((ratio - 1.0).abs() < 1e-12);

        // mark_position_at_ns & 1m batch
        let m1 = gen
            .mark_position_at_ns(ts, true, exp1, 500.0, None, false, 500.0, Some(0.20))
            .expect("m1");
        let batch = gen
            .mark_position_1m_window_at_ns(
                vec![ts, ts],
                vec![500.0, 501.0],
                true,
                exp1,
                500.0,
                None,
                false,
                Some(0.20),
            )
            .expect("batch");
        assert_eq!(batch.len(), 2);
        assert!((batch[0].1 - m1.0).abs() < 1e-12);
        assert!(batch[1].1 > batch[0].1);

        // mark_position_chain_at_ns: exp1 in grid -> long_valid=true
        let mc_hit = gen
            .mark_position_chain_at_ns(
                ts, 0, 14, true, exp1, 500.0, None, false, 500.0, Some(0.20), 0.22, None, 0.045,
                0.0, 0.01, 0.002, false,
            )
            .expect("mc_hit");
        assert!(mc_hit.3);

        // mark_position_chain_at_ns: aged 4-DTE NOT in grid -> long_valid=false, BS fallback
        let mc_miss = gen
            .mark_position_chain_at_ns(
                ts, 0, 14, true, exp4, 500.0, None, false, 500.0, Some(0.20), 0.22, None, 0.045,
                0.0, 0.01, 0.002, false,
            )
            .expect("mc_miss");
        assert!(!mc_miss.3);
        assert!(mc_miss.0 > 0.0);

        // select_contract_at_ns
        let sel = gen
            .select_contract_at_ns(
                "SPY", ts, 500.0, Some(0.20), 0, 14, true, false, false, false, None, 1, 5, 0.35,
                0.55, 100, 1.0, 0.25, 1.0, 0.25, 0.20, 0.35, 5.0, 15.0, 0.20, 0.10, 0.01, 0.01,
                100, 70.0, 25.0, None, true, true, None, true, false, 0.45, 0.65, 0.20, 0.40,
                None, Some(15.0), Some(30.0), Some(0.22), None,
            )
            .expect("sel");
        assert!(sel.accepted);
        assert_eq!(sel.structure, "long_option");
        assert!(sel.primary_leg.is_some());
        assert!(sel.secondary_leg.is_none());

        // find_runner_lock_short_at_ns
        let rl = gen
            .find_runner_lock_short_at_ns(
                ts, 500.0, Some(0.20), 0, 14, exp1, true, 495.0, 1.0, 5.0, 15.0, 100, 1.0, 0.25,
            )
            .expect("rl");
        assert!(rl.is_some());
        let (rl_strike, rl_bid, rl_iv) = rl.unwrap();
        assert!(rl_strike >= 500.0);
        assert!(rl_bid >= 1.0);
        assert!((rl_iv - 0.22).abs() < 1e-12);
    }

    #[test]
    fn test_mark_position_at_ns_rejects_invalid_spot() {
        let gen = make_gen();
        let ts = 1_704_465_000_i64 * 1_000_000_000;
        let exp = crate::dte::date_ord_from_civil(2024, 1, 8) as i32;
        for bad_spot in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let res = gen.mark_position_at_ns(ts, true, exp, 500.0, None, false, bad_spot, Some(0.20));
            assert!(res.is_err(), "expected error for bad spot={bad_spot}");
        }
    }
}
