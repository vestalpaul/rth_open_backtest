//! Bit-exact Python rounding, contract selection, and runner-lock short selection kernels.

use std::collections::BTreeMap;

use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::dte::trading_session_dte_impl;

/// Tuple matching ``OptionContract`` fields for a synthesized leg:
/// ``(exp_ord, dte_cal, dte_trad, is_call, strike, bid, ask, mid, iv, delta, gamma, theta, vega, open_interest, volume, option_symbol)``.
/// Wrapped in a struct because Rust/PyO3 only derive ``Debug`` and ``IntoPyObject`` up to arity 12.
#[derive(Debug, Clone)]
pub struct SyntheticLegTuple(
    pub i32,
    pub i32,
    pub f64,
    pub bool,
    pub f64,
    pub f64,
    pub f64,
    pub f64,
    pub f64,
    pub f64,
    pub f64,
    pub f64,
    pub f64,
    pub i32,
    pub i32,
    pub String,
);

impl<'py> IntoPyObject<'py> for SyntheticLegTuple {
    type Target = PyTuple;
    type Output = Bound<'py, PyTuple>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let items: [PyObject; 16] = [
            self.0.into_pyobject(py)?.into_any().unbind(),
            self.1.into_pyobject(py)?.into_any().unbind(),
            self.2.into_pyobject(py)?.into_any().unbind(),
            self.3.into_pyobject(py)?.to_owned().into_any().unbind(),
            self.4.into_pyobject(py)?.into_any().unbind(),
            self.5.into_pyobject(py)?.into_any().unbind(),
            self.6.into_pyobject(py)?.into_any().unbind(),
            self.7.into_pyobject(py)?.into_any().unbind(),
            self.8.into_pyobject(py)?.into_any().unbind(),
            self.9.into_pyobject(py)?.into_any().unbind(),
            self.10.into_pyobject(py)?.into_any().unbind(),
            self.11.into_pyobject(py)?.into_any().unbind(),
            self.12.into_pyobject(py)?.into_any().unbind(),
            self.13.into_pyobject(py)?.into_any().unbind(),
            self.14.into_pyobject(py)?.into_any().unbind(),
            self.15.into_pyobject(py)?.into_any().unbind(),
        ];
        PyTuple::new(py, items)
    }
}

impl<'py> IntoPyObject<'py> for &SyntheticLegTuple {
    type Target = PyTuple;
    type Output = Bound<'py, PyTuple>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        self.clone().into_pyobject(py)
    }
}

#[inline]
fn f64_cmp(a: f64, b: f64) -> std::cmp::Ordering {
    a.total_cmp(&b)
}

/// Exact IEEE-754 round-half-to-even matching Python ``round(x)``.
#[inline]
pub fn py_round_ties_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// Exact IEEE-754 round-half-to-even to ``digits`` decimal places (supports 4 and 6).
/// Uses exact binary mantissa/exponent scaling by ``5^digits * 2^digits`` and
/// decimal re-parsing so results match CPython ``round(x, digits)`` 0-ULP bit-for-bit.
#[inline]
pub fn py_round_ndigits(x: f64, digits: u32) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let pow5: u128 = match digits {
        4 => 625,
        6 => 15_625,
        _ => {
            let mut v = 1u128;
            for _ in 0..digits {
                v *= 5;
            }
            v
        }
    };

    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    let (mant, exp2): (u128, i32) = if exp_bits == 0 {
        (frac as u128, -1074)
    } else {
        (((1u64 << 52) | frac) as u128, exp_bits - 1075)
    };

    // Any IEEE-754 float with exp2 >= 0 is already an exact integer.
    if exp2 >= 0 {
        return x;
    }

    let num = match mant.checked_mul(pow5) {
        Some(v) => v,
        None => return x,
    };
    let shift = exp2 + digits as i32;
    let q: u128 = if shift >= 0 {
        let lshift = shift as u32;
        if lshift >= num.leading_zeros() {
            return x;
        }
        num << lshift
    } else {
        let rshift = (-shift) as u32;
        if rshift >= 128 {
            0
        } else {
            let base = num >> rshift;
            let rem_mask = (1u128 << rshift) - 1;
            let rem = num & rem_mask;
            let half = 1u128 << (rshift - 1);
            if rem > half || (rem == half && (base & 1) == 1) {
                base + 1
            } else {
                base
            }
        }
    };

    if q == 0 {
        return if neg { -0.0 } else { 0.0 };
    }
    let sign = if neg { "-" } else { "" };
    let formatted = format!("{sign}{q}e-{digits}");
    formatted.parse::<f64>().unwrap_or(x)
}

#[inline]
pub fn py_round_4(x: f64) -> f64 {
    py_round_ndigits(x, 4)
}

#[inline]
pub fn py_round_6(x: f64) -> f64 {
    py_round_ndigits(x, 6)
}

/// Entry limit price matching ``profile_and_execution.compute_entry_limit_price``.
#[inline]
pub fn compute_entry_limit_price(
    bid: f64,
    ask: f64,
    mid: f64,
    option_tick_size: f64,
    entry_limit_mid_offset: f64,
) -> f64 {
    let tick = if option_tick_size > 0.0 {
        option_tick_size
    } else {
        0.01
    };
    let target = py_round_ties_even((mid + entry_limit_mid_offset) / tick) * tick;
    py_round_4(bid.max(ask.min(target)))
}

/// Credit entry limit price matching ``profile_and_execution.compute_credit_entry_limit_price``.
#[inline]
pub fn compute_credit_entry_limit_price(
    bid: f64,
    ask: f64,
    mid: f64,
    option_tick_size: f64,
    entry_limit_mid_offset: f64,
) -> f64 {
    let tick = if option_tick_size > 0.0 {
        option_tick_size
    } else {
        0.01
    };
    let target = py_round_ties_even((mid - entry_limit_mid_offset) / tick) * tick;
    py_round_4(ask.min(bid.max(target)))
}

#[derive(Debug, Clone, Copy)]
pub struct ActiveSelectionRow {
    pub row_idx: usize,
    pub exp_ord: i32,
    pub dte_cal: i32,
    #[allow(dead_code)]
    pub dte_trad: f64,
    pub is_call: bool,
    pub strike: f64,
    pub bid: f64,
    pub ask: f64,
    pub mid: f64,
    pub iv: f64,
    pub delta: f64,
    pub open_interest: i32,
}

impl ActiveSelectionRow {
    #[inline]
    fn spread(self) -> f64 {
        0.0_f64.max(self.ask - self.bid)
    }
}

#[derive(Debug, Clone)]
pub struct SelectionParams {
    pub is_call_direction: bool,
    pub use_credit_spread: bool,
    pub force_debit_spread: bool,
    pub reject_credit_iv_below_min: bool,
    pub min_allowed_exp_ord: Option<i32>,
    pub dte_min: i32,
    pub dte_max: i32,
    pub delta_min: f64,
    pub delta_max: f64,
    pub min_option_open_interest: i32,
    pub max_option_spread_dollars: f64,
    pub max_option_spread_pct_of_mid: f64,
    pub credit_spread_max_leg_spread_dollars: f64,
    pub credit_spread_max_leg_spread_pct_of_mid: f64,
    pub credit_spread_put_short_delta_min: f64,
    pub credit_spread_put_short_delta_max: f64,
    pub spread_width_min_dollars: f64,
    pub spread_width_max_dollars: f64,
    pub min_credit_dollars: f64,
    pub min_credit_to_width_ratio: f64,
    pub option_tick_size: f64,
    pub entry_limit_mid_offset: f64,
    pub contract_multiplier: i32,
    pub high_iv_rank_threshold: f64,
    pub high_vix_spread_threshold: f64,
    pub high_atm_iv_spread_threshold: Option<f64>,
    pub allow_high_iv_call_debit_spread: bool,
    pub allow_high_iv_put_debit_spread: bool,
    pub debit_spread_max_leg_spread_dollars: Option<f64>,
    pub enforce_debit_spread_delta_band: bool,
    pub debit_spread_fallback_to_long_option: bool,
    pub debit_spread_long_delta_min: f64,
    pub debit_spread_long_delta_max: f64,
    pub debit_spread_short_delta_min: f64,
    pub debit_spread_short_delta_max: f64,
    pub min_contract_iv_put: Option<f64>,
    pub vix_value: Option<f64>,
    pub entry_iv_rank: Option<f64>,
    pub atm_iv: Option<f64>,
    pub target_t2: Option<f64>,
}

#[pyclass(frozen, get_all)]
#[derive(Debug, Clone)]
pub struct RustContractSelectionResult {
    pub matched_ns: Option<i64>,
    pub resolved_spot: f64,
    pub accepted: bool,
    pub reject_reason: String,
    pub structure: String,
    pub exp_ord: i32,
    pub dte_calendar: i32,
    pub dte_trading_sessions: i32,
    pub long_strike: f64,
    pub short_strike: Option<f64>,
    pub entry_limit_price: f64,
    pub max_risk_per_contract_usd: f64,
    pub is_spread_substitution: bool,
    pub entry_iv: f64,
    pub entry_delta: f64,
    pub primary_row_idx: usize,
    pub secondary_row_idx: Option<usize>,
    pub primary_leg: Option<SyntheticLegTuple>,
    pub secondary_leg: Option<SyntheticLegTuple>,
}

impl RustContractSelectionResult {
    pub fn rejected(matched_ns: Option<i64>, resolved_spot: f64, reason: &str) -> Self {
        Self {
            matched_ns,
            resolved_spot,
            accepted: false,
            reject_reason: reason.to_string(),
            structure: String::new(),
            exp_ord: 0,
            dte_calendar: 0,
            dte_trading_sessions: 0,
            long_strike: 0.0,
            short_strike: None,
            entry_limit_price: 0.0,
            max_risk_per_contract_usd: 0.0,
            is_spread_substitution: false,
            entry_iv: 0.0,
            entry_delta: 0.0,
            primary_row_idx: 0,
            secondary_row_idx: None,
            primary_leg: None,
            secondary_leg: None,
        }
    }
}

#[inline]
fn fails_min_put_iv(is_call_direction: bool, min_contract_iv_put: Option<f64>, entry_iv: f64) -> bool {
    !is_call_direction
        && min_contract_iv_put.is_some_and(|m| !entry_iv.is_finite() || entry_iv < m)
}

fn filter_liquid_and_tier<'a>(
    right_pool: &[&'a ActiveSelectionRow],
    as_of_ord: i32,
    min_allowed_exp_ord: Option<i32>,
    min_option_open_interest: i32,
    max_spread_dollars: f64,
    max_spread_pct_of_mid: f64,
    dte_min: i32,
    dte_max: i32,
) -> (Vec<&'a ActiveSelectionRow>, Vec<&'a ActiveSelectionRow>) {
    let mut liq: Vec<&'a ActiveSelectionRow> = Vec::new();
    for &c in right_pool {
        if let Some(min_exp) = min_allowed_exp_ord {
            if c.exp_ord < min_exp {
                continue;
            }
        }
        if c.open_interest < min_option_open_interest {
            continue;
        }
        if !c.bid.is_finite()
            || !c.ask.is_finite()
            || !c.mid.is_finite()
            || c.bid < 0.0
            || c.ask < c.bid
        {
            continue;
        }
        if c.mid <= 0.0 {
            continue;
        }
        let sp = c.spread();
        if sp > max_spread_dollars {
            continue;
        }
        if (sp / c.mid) > max_spread_pct_of_mid {
            continue;
        }
        liq.push(c);
    }

    let unexpired: Vec<&'a ActiveSelectionRow> =
        liq.iter().copied().filter(|c| c.exp_ord >= as_of_ord).collect();
    let mut in_tier: Vec<&'a ActiveSelectionRow> = unexpired
        .iter()
        .copied()
        .filter(|c| {
            let td = trading_session_dte_impl(as_of_ord, c.exp_ord);
            dte_min <= td && td <= dte_max
        })
        .collect();
    if in_tier.is_empty() && min_allowed_exp_ord.is_some() && !unexpired.is_empty() {
        let earliest_post_opex = unexpired.iter().map(|c| c.exp_ord).min().unwrap_or(0);
        in_tier = unexpired
            .into_iter()
            .filter(|c| c.exp_ord == earliest_post_opex)
            .collect();
    }
    (liq, in_tier)
}

pub fn select_contract_from_rows(
    rows: &[ActiveSelectionRow],
    as_of_ord: i32,
    params: &SelectionParams,
) -> RustContractSelectionResult {
    if params.reject_credit_iv_below_min {
        return RustContractSelectionResult::rejected(None, 0.0, "CREDIT_IV_BELOW_MIN");
    }

    if params.use_credit_spread {
        let put_pool: Vec<&ActiveSelectionRow> = rows.iter().filter(|c| !c.is_call).collect();
        if put_pool.is_empty() {
            return RustContractSelectionResult::rejected(None, 0.0, "OPTION_CHAIN_EMPTY");
        }
        let mut liq_puts: Vec<&ActiveSelectionRow> = Vec::new();
        for c in put_pool {
            if let Some(min_exp) = params.min_allowed_exp_ord {
                if c.exp_ord < min_exp {
                    continue;
                }
            }
            if c.open_interest < params.min_option_open_interest {
                continue;
            }
            if !(c.bid.is_finite() && c.ask.is_finite() && c.mid.is_finite()) {
                continue;
            }
            if c.mid <= 0.0 || c.bid < 0.0 || c.ask < c.bid {
                continue;
            }
            let sp = c.spread();
            if sp > params.credit_spread_max_leg_spread_dollars {
                continue;
            }
            if (sp / c.mid) > params.credit_spread_max_leg_spread_pct_of_mid {
                continue;
            }
            liq_puts.push(c);
        }
        if liq_puts.is_empty() {
            return RustContractSelectionResult::rejected(None, 0.0, "OPTION_LIQUIDITY_FILTER");
        }

        let unexpired_puts: Vec<&ActiveSelectionRow> = liq_puts
            .into_iter()
            .filter(|c| c.exp_ord >= as_of_ord)
            .collect();
        let mut in_tier_puts: Vec<&ActiveSelectionRow> = unexpired_puts
            .iter()
            .copied()
            .filter(|c| {
                let td = trading_session_dte_impl(as_of_ord, c.exp_ord);
                params.dte_min <= td && td <= params.dte_max
            })
            .collect();
        if in_tier_puts.is_empty() && params.min_allowed_exp_ord.is_some() && !unexpired_puts.is_empty()
        {
            let earliest_post_opex = unexpired_puts.iter().map(|c| c.exp_ord).min().unwrap_or(0);
            in_tier_puts = unexpired_puts
                .into_iter()
                .filter(|c| c.exp_ord == earliest_post_opex)
                .collect();
        }
        if in_tier_puts.is_empty() {
            return RustContractSelectionResult::rejected(None, 0.0, "OPTION_DTE_TIER_MISSING");
        }

        let mut by_exp_put: BTreeMap<i32, Vec<&ActiveSelectionRow>> = BTreeMap::new();
        for c in in_tier_puts {
            by_exp_put.entry(c.exp_ord).or_default().push(c);
        }

        let short_rng_min = params.credit_spread_put_short_delta_min;
        let short_rng_max = params.credit_spread_put_short_delta_max;
        let short_target = 0.5 * (short_rng_min + short_rng_max);

        for (exp, exp_pool) in by_exp_put {
            let mut short_cands: Vec<&ActiveSelectionRow> = exp_pool
                .iter()
                .copied()
                .filter(|c| {
                    let ad = c.delta.abs();
                    short_rng_min <= ad && ad <= short_rng_max && c.bid > 0.0
                })
                .collect();
            short_cands.sort_by(|a, b| {
                f64_cmp((a.delta.abs() - short_target).abs(), (b.delta.abs() - short_target).abs())
                    .then_with(|| f64_cmp(a.spread(), b.spread()))
                    .then_with(|| f64_cmp(-a.strike, -b.strike))
            });

            for short_leg_c in short_cands {
                let mut long_cands: Vec<&ActiveSelectionRow> = exp_pool
                    .iter()
                    .copied()
                    .filter(|c| {
                        let width_raw = short_leg_c.strike - c.strike;
                        c.strike < short_leg_c.strike
                            && params.spread_width_min_dollars <= width_raw
                            && width_raw <= params.spread_width_max_dollars
                            && (short_leg_c.delta - c.delta).abs() >= 0.08
                    })
                    .collect();
                long_cands.sort_by(|a, b| {
                    let ka = ((short_leg_c.strike - a.strike) - params.spread_width_min_dollars).abs();
                    let kb = ((short_leg_c.strike - b.strike) - params.spread_width_min_dollars).abs();
                    f64_cmp(ka, kb).then_with(|| f64_cmp(a.spread(), b.spread()))
                });

                for long_leg_c in long_cands {
                    let width = py_round_4(short_leg_c.strike - long_leg_c.strike);
                    let credit_mid = short_leg_c.mid - long_leg_c.mid;
                    if credit_mid <= 0.0 {
                        continue;
                    }
                    let credit_bid = 0.0_f64.max(short_leg_c.bid - long_leg_c.ask);
                    let credit_ask = credit_mid.max(short_leg_c.ask - long_leg_c.bid);
                    let entry_credit = compute_credit_entry_limit_price(
                        credit_bid,
                        credit_ask,
                        credit_mid,
                        params.option_tick_size,
                        params.entry_limit_mid_offset,
                    );
                    if entry_credit < params.min_credit_dollars
                        || !(0.0 < entry_credit && entry_credit < width - 0.05)
                        || (entry_credit / width) < params.min_credit_to_width_ratio
                    {
                        continue;
                    }
                    let max_risk_usd =
                        py_round_4((width - entry_credit) * (params.contract_multiplier as f64));
                    return RustContractSelectionResult {
                        matched_ns: None,
                        resolved_spot: 0.0,
                        accepted: true,
                        reject_reason: String::new(),
                        structure: "credit_spread".to_string(),
                        exp_ord: exp,
                        dte_calendar: short_leg_c.dte_cal,
                        dte_trading_sessions: trading_session_dte_impl(as_of_ord, exp),
                        long_strike: long_leg_c.strike,
                        short_strike: Some(short_leg_c.strike),
                        entry_limit_price: entry_credit,
                        max_risk_per_contract_usd: max_risk_usd,
                        is_spread_substitution: true,
                        entry_iv: short_leg_c.iv,
                        entry_delta: long_leg_c.delta - short_leg_c.delta,
                        primary_row_idx: short_leg_c.row_idx,
                        secondary_row_idx: Some(long_leg_c.row_idx),
                        primary_leg: None,
                        secondary_leg: None,
                    };
                }
            }
        }
        return RustContractSelectionResult::rejected(None, 0.0, "OPTION_CREDIT_SPREAD_FILTER");
    }

    let right_pool: Vec<&ActiveSelectionRow> = rows
        .iter()
        .filter(|c| c.is_call == params.is_call_direction)
        .collect();
    if right_pool.is_empty() {
        return RustContractSelectionResult::rejected(None, 0.0, "OPTION_CHAIN_EMPTY");
    }

    let (liquid, in_tier_exp) = filter_liquid_and_tier(
        &right_pool,
        as_of_ord,
        params.min_allowed_exp_ord,
        params.min_option_open_interest,
        params.max_option_spread_dollars,
        params.max_option_spread_pct_of_mid,
        params.dte_min,
        params.dte_max,
    );

    let high_iv = params
        .entry_iv_rank
        .is_some_and(|r| r.is_finite() && r >= params.high_iv_rank_threshold)
        || params
            .vix_value
            .is_some_and(|v| v >= params.high_vix_spread_threshold)
        || params.high_atm_iv_spread_threshold.is_some_and(|thr| {
            params
                .atm_iv
                .is_some_and(|a| a.is_finite() && a >= thr)
        });

    let should_use_spread = params.force_debit_spread
        || (high_iv
            && ((params.is_call_direction && params.allow_high_iv_call_debit_spread)
                || (!params.is_call_direction && params.allow_high_iv_put_debit_spread)));

    if should_use_spread {
        let (spread_liquid, spread_in_tier_exp) = match params.debit_spread_max_leg_spread_dollars {
            None => (liquid.clone(), in_tier_exp.clone()),
            Some(max_sp) => filter_liquid_and_tier(
                &right_pool,
                as_of_ord,
                params.min_allowed_exp_ord,
                params.min_option_open_interest,
                max_sp,
                params.max_option_spread_pct_of_mid,
                params.dte_min,
                params.dte_max,
            ),
        };
        if params.enforce_debit_spread_delta_band && !params.debit_spread_fallback_to_long_option {
            if spread_liquid.is_empty() {
                return RustContractSelectionResult::rejected(None, 0.0, "OPTION_LIQUIDITY_FILTER");
            }
            if spread_in_tier_exp.is_empty() {
                return RustContractSelectionResult::rejected(None, 0.0, "OPTION_DTE_TIER_MISSING");
            }
        }

        let long_rng_min = params.debit_spread_long_delta_min;
        let long_rng_max = params.debit_spread_long_delta_max;
        let short_rng_min = params.debit_spread_short_delta_min;
        let short_rng_max = params.debit_spread_short_delta_max;
        let long_target = 0.5 * (long_rng_min + long_rng_max);
        let short_target = 0.5 * (short_rng_min + short_rng_max);

        let mut by_exp: BTreeMap<i32, Vec<&ActiveSelectionRow>> = BTreeMap::new();
        for c in spread_in_tier_exp {
            by_exp.entry(c.exp_ord).or_default().push(c);
        }

        for (exp, exp_pool) in by_exp {
            let mut long_cands: Vec<&ActiveSelectionRow> = exp_pool
                .iter()
                .copied()
                .filter(|c| {
                    let ad = c.delta.abs();
                    long_rng_min <= ad && ad <= long_rng_max
                })
                .collect();
            if long_cands.is_empty() {
                if params.enforce_debit_spread_delta_band {
                    continue;
                }
                long_cands = exp_pool.clone();
            }
            long_cands.sort_by(|a, b| {
                f64_cmp((a.delta.abs() - long_target).abs(), (b.delta.abs() - long_target).abs())
            });

            for long_leg_c in long_cands {
                let mut short_cands: Vec<&ActiveSelectionRow> = exp_pool
                    .iter()
                    .copied()
                    .filter(|c| {
                        let w = (c.strike - long_leg_c.strike).abs();
                        let dir_ok = if params.is_call_direction {
                            c.strike > long_leg_c.strike
                        } else {
                            c.strike < long_leg_c.strike
                        };
                        let ad = c.delta.abs();
                        params.spread_width_min_dollars <= w
                            && w <= params.spread_width_max_dollars
                            && dir_ok
                            && short_rng_min <= ad
                            && ad <= short_rng_max
                            && (!params.enforce_debit_spread_delta_band
                                || (long_leg_c.delta - c.delta).abs() >= 0.15)
                    })
                    .collect();
                if short_cands.is_empty() && !params.enforce_debit_spread_delta_band {
                    short_cands = exp_pool
                        .iter()
                        .copied()
                        .filter(|c| {
                            let w = (c.strike - long_leg_c.strike).abs();
                            let dir_ok = if params.is_call_direction {
                                c.strike > long_leg_c.strike
                            } else {
                                c.strike < long_leg_c.strike
                            };
                            params.spread_width_min_dollars <= w
                                && w <= params.spread_width_max_dollars
                                && dir_ok
                        })
                        .collect();
                }
                if short_cands.is_empty() {
                    continue;
                }

                // Strict '<' comparison matches Python min() returning the FIRST minimum on ties.
                let short_leg_c = if let Some(t2) = params.target_t2 {
                    let mut best = short_cands[0];
                    let mut best_k1 = (best.strike - t2).abs();
                    let mut best_k2 = (best.delta.abs() - short_target).abs();
                    for &c in &short_cands[1..] {
                        let k1 = (c.strike - t2).abs();
                        let k2 = (c.delta.abs() - short_target).abs();
                        if k1 < best_k1 || (k1 == best_k1 && k2 < best_k2) {
                            best = c;
                            best_k1 = k1;
                            best_k2 = k2;
                        }
                    }
                    best
                } else {
                    let mut best = short_cands[0];
                    let mut best_k = (best.delta.abs() - short_target).abs();
                    for &c in &short_cands[1..] {
                        let k = (c.delta.abs() - short_target).abs();
                        if k < best_k {
                            best = c;
                            best_k = k;
                        }
                    }
                    best
                };

                let net_mid = 0.01_f64.max(long_leg_c.mid - short_leg_c.mid);
                let net_bid = 0.01_f64.max(long_leg_c.bid - short_leg_c.ask);
                let net_ask = net_mid.max(long_leg_c.ask - short_leg_c.bid);
                let limit_px = compute_entry_limit_price(
                    net_bid,
                    net_ask,
                    net_mid,
                    params.option_tick_size,
                    params.entry_limit_mid_offset,
                );
                if fails_min_put_iv(
                    params.is_call_direction,
                    params.min_contract_iv_put,
                    long_leg_c.iv,
                ) {
                    return RustContractSelectionResult::rejected(
                        None,
                        0.0,
                        "CONTRACT_IV_BELOW_MIN_PUT",
                    );
                }
                return RustContractSelectionResult {
                    matched_ns: None,
                    resolved_spot: 0.0,
                    accepted: true,
                    reject_reason: String::new(),
                    structure: "debit_spread".to_string(),
                    exp_ord: exp,
                    dte_calendar: long_leg_c.dte_cal,
                    dte_trading_sessions: trading_session_dte_impl(as_of_ord, exp),
                    long_strike: long_leg_c.strike,
                    short_strike: Some(short_leg_c.strike),
                    entry_limit_price: limit_px,
                    max_risk_per_contract_usd: limit_px * (params.contract_multiplier as f64),
                    is_spread_substitution: true,
                    entry_iv: long_leg_c.iv,
                    entry_delta: long_leg_c.delta - short_leg_c.delta,
                    primary_row_idx: long_leg_c.row_idx,
                    secondary_row_idx: Some(short_leg_c.row_idx),
                    primary_leg: None,
                    secondary_leg: None,
                };
            }
        }

        if params.enforce_debit_spread_delta_band && !params.debit_spread_fallback_to_long_option {
            return RustContractSelectionResult::rejected(
                None,
                0.0,
                "OPTION_SPREAD_DELTA_BAND_MISSING",
            );
        }
    }

    if liquid.is_empty() {
        return RustContractSelectionResult::rejected(None, 0.0, "OPTION_LIQUIDITY_FILTER");
    }
    if in_tier_exp.is_empty() {
        return RustContractSelectionResult::rejected(None, 0.0, "OPTION_DTE_TIER_MISSING");
    }

    let delta_cands: Vec<&ActiveSelectionRow> = in_tier_exp
        .into_iter()
        .filter(|c| {
            let ad = c.delta.abs();
            params.delta_min <= ad && ad <= params.delta_max
        })
        .collect();
    if delta_cands.is_empty() {
        return RustContractSelectionResult::rejected(None, 0.0, "OPTION_DELTA_BAND_MISSING");
    }

    let target_d = 0.5 * (params.delta_min + params.delta_max);
    // Strict '<' comparison matches Python min() returning the FIRST minimum on ties.
    let mut chosen = delta_cands[0];
    let mut best_dte = chosen.dte_cal;
    let mut best_dd = (chosen.delta.abs() - target_d).abs();
    let mut best_sp = chosen.spread();
    for &c in &delta_cands[1..] {
        let dte = c.dte_cal;
        let dd = (c.delta.abs() - target_d).abs();
        let sp = c.spread();
        if dte < best_dte
            || (dte == best_dte && (dd < best_dd || (dd == best_dd && sp < best_sp)))
        {
            chosen = c;
            best_dte = dte;
            best_dd = dd;
            best_sp = sp;
        }
    }

    let limit_px = compute_entry_limit_price(
        chosen.bid,
        chosen.ask,
        chosen.mid,
        params.option_tick_size,
        params.entry_limit_mid_offset,
    );
    if fails_min_put_iv(
        params.is_call_direction,
        params.min_contract_iv_put,
        chosen.iv,
    ) {
        return RustContractSelectionResult::rejected(None, 0.0, "CONTRACT_IV_BELOW_MIN_PUT");
    }
    RustContractSelectionResult {
        matched_ns: None,
        resolved_spot: 0.0,
        accepted: true,
        reject_reason: String::new(),
        structure: "long_option".to_string(),
        exp_ord: chosen.exp_ord,
        dte_calendar: chosen.dte_cal,
        dte_trading_sessions: trading_session_dte_impl(as_of_ord, chosen.exp_ord),
        long_strike: chosen.strike,
        short_strike: None,
        entry_limit_price: limit_px,
        max_risk_per_contract_usd: limit_px * (params.contract_multiplier as f64),
        is_spread_substitution: false,
        entry_iv: chosen.iv,
        entry_delta: chosen.delta,
        primary_row_idx: chosen.row_idx,
        secondary_row_idx: None,
        primary_leg: None,
        secondary_leg: None,
    }
}

/// Select the best outer short leg for ``evaluate_free_spread_runner_lock``.
/// Returns ``Some((row_idx, strike, bid, iv))`` using strict ``>`` tie-breaking
/// so ties return the FIRST maximum, matching Python ``max()``.
pub fn find_runner_lock_short_from_rows(
    rows: &[ActiveSelectionRow],
    target_exp_ord: i32,
    target_is_call: bool,
    long_strike: f64,
    entry_fill_price: f64,
    min_width: f64,
    max_width: f64,
    min_open_interest: i32,
    max_spread_dollars: f64,
    max_spread_pct_of_mid: f64,
) -> Option<(usize, f64, f64, f64)> {
    let mut best: Option<(usize, f64, f64, f64, f64)> = None; // (row_idx, strike, bid, iv, neg_dist)
    for c in rows {
        if c.exp_ord != target_exp_ord || c.is_call != target_is_call {
            continue;
        }
        let width = if !target_is_call {
            long_strike - c.strike
        } else {
            c.strike - long_strike
        };
        if !(min_width <= width && width <= max_width) {
            continue;
        }
        if !(c.bid.is_finite() && c.ask.is_finite() && c.mid.is_finite()) {
            continue;
        }
        if c.bid <= 0.0 || c.ask < c.bid || c.mid <= 0.0 {
            continue;
        }
        if c.open_interest < min_open_interest {
            continue;
        }
        let sp = c.spread();
        if sp > max_spread_dollars {
            continue;
        }
        if (sp / c.mid) > max_spread_pct_of_mid {
            continue;
        }
        if c.bid < entry_fill_price {
            continue;
        }
        let neg_dist = -(c.strike - long_strike).abs();
        let better = match best {
            None => true,
            Some((_, _, best_bid, _, best_nd)) => {
                c.bid > best_bid || (c.bid == best_bid && neg_dist > best_nd)
            }
        };
        if better {
            best = Some((c.row_idx, c.strike, c.bid, c.iv, neg_dist));
        }
    }
    best.map(|(row_idx, strike, bid, iv, _)| (row_idx, strike, bid, iv))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dte::date_ord_from_civil;

    fn base_params(as_of_ord: i32) -> SelectionParams {
        let _ = as_of_ord;
        SelectionParams {
            is_call_direction: true,
            use_credit_spread: false,
            force_debit_spread: false,
            reject_credit_iv_below_min: false,
            min_allowed_exp_ord: None,
            dte_min: 1,
            dte_max: 5,
            delta_min: 0.35,
            delta_max: 0.55,
            min_option_open_interest: 100,
            max_option_spread_dollars: 0.50,
            max_option_spread_pct_of_mid: 0.20,
            credit_spread_max_leg_spread_dollars: 0.50,
            credit_spread_max_leg_spread_pct_of_mid: 0.20,
            credit_spread_put_short_delta_min: 0.20,
            credit_spread_put_short_delta_max: 0.35,
            spread_width_min_dollars: 1.0,
            spread_width_max_dollars: 5.0,
            min_credit_dollars: 0.20,
            min_credit_to_width_ratio: 0.15,
            option_tick_size: 0.01,
            entry_limit_mid_offset: 0.01,
            contract_multiplier: 100,
            high_iv_rank_threshold: 70.0,
            high_vix_spread_threshold: 25.0,
            high_atm_iv_spread_threshold: None,
            allow_high_iv_call_debit_spread: true,
            allow_high_iv_put_debit_spread: true,
            debit_spread_max_leg_spread_dollars: None,
            enforce_debit_spread_delta_band: true,
            debit_spread_fallback_to_long_option: false,
            debit_spread_long_delta_min: 0.45,
            debit_spread_long_delta_max: 0.65,
            debit_spread_short_delta_min: 0.20,
            debit_spread_short_delta_max: 0.40,
            min_contract_iv_put: None,
            vix_value: Some(15.0),
            entry_iv_rank: Some(30.0),
            atm_iv: Some(0.18),
            target_t2: None,
        }
    }

    #[test]
    fn test_py_rounding_ties_to_even_and_limits() {
        assert_eq!(py_round_ties_even(2.5), 2.0);
        assert_eq!(py_round_ties_even(3.5), 4.0);
        assert_eq!(py_round_4(1.00005), 1.0001);
        assert_eq!(py_round_4(0.00015), 0.0001);
        assert_eq!(py_round_6(500.1234565), 500.123456);
        assert_eq!(py_round_4(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert!(py_round_4(f64::NAN).is_nan());
        assert_eq!(py_round_4(1e20), 1e20);

        assert_eq!(compute_entry_limit_price(1.00, 1.10, 1.05, 0.01, 0.01), 1.06);
        assert_eq!(compute_entry_limit_price(1.00, 1.05, 1.05, 0.01, 0.01), 1.05);
        assert_eq!(compute_credit_entry_limit_price(1.00, 1.10, 1.05, 0.01, 0.01), 1.04);
        assert_eq!(compute_credit_entry_limit_price(1.05, 1.10, 1.05, 0.01, 0.01), 1.05);
    }

    #[test]
    fn test_select_contract_all_structures_and_reject_reasons() {
        let as_of = date_ord_from_civil(2024, 1, 5) as i32; // Fri
        let exp1 = date_ord_from_civil(2024, 1, 8) as i32; // Mon (1 trad DTE, 3 cal)
        let exp5 = date_ord_from_civil(2024, 1, 12) as i32; // Fri (5 trad DTE, 7 cal)
        let exp10 = date_ord_from_civil(2024, 1, 19) as i32; // 10 trad DTE

        // 1. CREDIT_IV_BELOW_MIN short-circuits before touching rows
        let mut p = base_params(as_of);
        p.reject_credit_iv_below_min = true;
        let r = select_contract_from_rows(&[], as_of, &p);
        assert!(!r.accepted);
        assert_eq!(r.reject_reason, "CREDIT_IV_BELOW_MIN");

        // 2. OPTION_CHAIN_EMPTY
        p = base_params(as_of);
        let r = select_contract_from_rows(&[], as_of, &p);
        assert_eq!(r.reject_reason, "OPTION_CHAIN_EMPTY");

        // 3. OPTION_LIQUIDITY_FILTER
        let illiq = vec![ActiveSelectionRow {
            row_idx: 0,
            exp_ord: exp1,
            dte_cal: 3,
            dte_trad: 1.0,
            is_call: true,
            strike: 500.0,
            bid: 1.0,
            ask: 1.2,
            mid: 1.1,
            iv: 0.20,
            delta: 0.45,
            open_interest: 10,
        }];
        let r = select_contract_from_rows(&illiq, as_of, &p);
        assert_eq!(r.reject_reason, "OPTION_LIQUIDITY_FILTER");

        // 4. OPTION_DTE_TIER_MISSING
        let wrong_dte = vec![ActiveSelectionRow {
            exp_ord: exp10,
            dte_cal: 14,
            dte_trad: 10.0,
            open_interest: 500,
            ..illiq[0]
        }];
        let r = select_contract_from_rows(&wrong_dte, as_of, &p);
        assert_eq!(r.reject_reason, "OPTION_DTE_TIER_MISSING");

        // 5. OPTION_DELTA_BAND_MISSING
        let bad_delta = vec![ActiveSelectionRow {
            exp_ord: exp1,
            dte_cal: 3,
            dte_trad: 1.0,
            open_interest: 500,
            delta: 0.80,
            ..illiq[0]
        }];
        let r = select_contract_from_rows(&bad_delta, as_of, &p);
        assert_eq!(r.reject_reason, "OPTION_DELTA_BAND_MISSING");

        // 6. CONTRACT_IV_BELOW_MIN_PUT (long option)
        let mut p_put = base_params(as_of);
        p_put.is_call_direction = false;
        p_put.min_contract_iv_put = Some(0.25);
        let low_iv_put = vec![ActiveSelectionRow {
            row_idx: 0,
            exp_ord: exp1,
            dte_cal: 3,
            dte_trad: 1.0,
            is_call: false,
            strike: 495.0,
            bid: 2.0,
            ask: 2.1,
            mid: 2.05,
            iv: 0.20,
            delta: -0.45,
            open_interest: 500,
        }];
        let r = select_contract_from_rows(&low_iv_put, as_of, &p_put);
        assert_eq!(r.reject_reason, "CONTRACT_IV_BELOW_MIN_PUT");

        // 7. Long option accepted + OPEX roll fallback
        let mut p_opex = base_params(as_of);
        p_opex.min_allowed_exp_ord = Some(exp10);
        p_opex.dte_min = 3;
        p_opex.dte_max = 5;
        let opex_rows = vec![
            ActiveSelectionRow {
                row_idx: 0,
                exp_ord: exp5,
                dte_cal: 7,
                dte_trad: 5.0,
                is_call: true,
                strike: 500.0,
                bid: 3.0,
                ask: 3.1,
                mid: 3.05,
                iv: 0.20,
                delta: 0.45,
                open_interest: 500,
            },
            ActiveSelectionRow {
                row_idx: 1,
                exp_ord: exp10,
                dte_cal: 14,
                dte_trad: 10.0,
                is_call: true,
                strike: 500.0,
                bid: 5.0,
                ask: 5.1,
                mid: 5.05,
                iv: 0.21,
                delta: 0.45,
                open_interest: 500,
            },
        ];
        let r = select_contract_from_rows(&opex_rows, as_of, &p_opex);
        assert!(r.accepted);
        assert_eq!(r.structure, "long_option");
        assert_eq!(r.exp_ord, exp10);
        assert_eq!(r.primary_row_idx, 1);
        assert_eq!(r.secondary_row_idx, None);

        // 8. Debit spread accepted + OPTION_SPREAD_DELTA_BAND_MISSING
        let mut p_deb = base_params(as_of);
        p_deb.force_debit_spread = true;
        let deb_rows = vec![
            ActiveSelectionRow {
                row_idx: 0,
                exp_ord: exp1,
                dte_cal: 3,
                dte_trad: 1.0,
                is_call: true,
                strike: 500.0,
                bid: 3.0,
                ask: 3.1,
                mid: 3.05,
                iv: 0.22,
                delta: 0.55,
                open_interest: 500,
            },
            ActiveSelectionRow {
                row_idx: 1,
                exp_ord: exp1,
                dte_cal: 3,
                dte_trad: 1.0,
                is_call: true,
                strike: 503.0,
                bid: 1.4,
                ask: 1.5,
                mid: 1.45,
                iv: 0.21,
                delta: 0.30,
                open_interest: 500,
            },
        ];
        let r = select_contract_from_rows(&deb_rows, as_of, &p_deb);
        assert!(r.accepted);
        assert_eq!(r.structure, "debit_spread");
        assert_eq!(r.long_strike, 500.0);
        assert_eq!(r.short_strike, Some(503.0));
        assert_eq!(r.primary_row_idx, 0);
        assert_eq!(r.secondary_row_idx, Some(1));
        assert!((r.entry_limit_price - 1.61).abs() < 1e-12);

        let r_miss = select_contract_from_rows(&deb_rows[..1], as_of, &p_deb);
        assert_eq!(r_miss.reject_reason, "OPTION_SPREAD_DELTA_BAND_MISSING");

        // 9. Credit spread accepted + OPTION_CREDIT_SPREAD_FILTER
        let mut p_cr = base_params(as_of);
        p_cr.use_credit_spread = true;
        let cr_rows = vec![
            ActiveSelectionRow {
                row_idx: 0,
                exp_ord: exp1,
                dte_cal: 3,
                dte_trad: 1.0,
                is_call: false,
                strike: 495.0,
                bid: 1.00,
                ask: 1.10,
                mid: 1.05,
                iv: 0.25,
                delta: -0.28,
                open_interest: 500,
            },
            ActiveSelectionRow {
                row_idx: 1,
                exp_ord: exp1,
                dte_cal: 3,
                dte_trad: 1.0,
                is_call: false,
                strike: 493.0,
                bid: 0.50,
                ask: 0.56,
                mid: 0.53,
                iv: 0.27,
                delta: -0.15,
                open_interest: 500,
            },
        ];
        let r = select_contract_from_rows(&cr_rows, as_of, &p_cr);
        assert!(r.accepted);
        assert_eq!(r.structure, "credit_spread");
        assert_eq!(r.short_strike, Some(495.0));
        assert_eq!(r.long_strike, 493.0);
        assert_eq!(r.primary_row_idx, 0);
        assert_eq!(r.secondary_row_idx, Some(1));
        assert!((r.entry_limit_price - 0.51).abs() < 1e-12);
        assert!((r.max_risk_per_contract_usd - 149.0).abs() < 1e-12);

        p_cr.min_credit_dollars = 1.50;
        let r_rej = select_contract_from_rows(&cr_rows, as_of, &p_cr);
        assert_eq!(r_rej.reject_reason, "OPTION_CREDIT_SPREAD_FILTER");
    }

    #[test]
    fn test_find_runner_lock_short_tie_break_first_max() {
        let exp = date_ord_from_civil(2024, 1, 8) as i32;
        let rows = vec![
            ActiveSelectionRow {
                row_idx: 10,
                exp_ord: exp,
                dte_cal: 3,
                dte_trad: 1.0,
                is_call: true,
                strike: 505.0,
                bid: 2.00,
                ask: 2.10,
                mid: 2.05,
                iv: 0.22,
                delta: 0.30,
                open_interest: 500,
            },
            ActiveSelectionRow {
                row_idx: 11,
                exp_ord: exp,
                dte_cal: 3,
                dte_trad: 1.0,
                is_call: true,
                strike: 505.0,
                bid: 2.00,
                ask: 2.10,
                mid: 2.05,
                iv: 0.29,
                delta: 0.30,
                open_interest: 500,
            },
            ActiveSelectionRow {
                row_idx: 12,
                exp_ord: exp,
                dte_cal: 3,
                dte_trad: 1.0,
                is_call: true,
                strike: 510.0,
                bid: 2.00,
                ask: 2.10,
                mid: 2.05,
                iv: 0.24,
                delta: 0.20,
                open_interest: 500,
            },
        ];
        // Same bid=2.00: closer strike (505.0) beats 510.0; between duplicate 505.0 rows, FIRST row (10) wins.
        let hit = find_runner_lock_short_from_rows(
            &rows, exp, true, 500.0, 1.50, 2.0, 15.0, 100, 0.50, 0.25,
        )
        .expect("should hit");
        assert_eq!(hit.0, 10);
        assert_eq!(hit.1, 505.0);
        assert_eq!(hit.2, 2.00);
        assert_eq!(hit.3, 0.22);
    }

    #[test]
    fn test_filter_liquid_and_tier_rejects_non_finite_and_crossed_quotes() {
        let as_of = crate::dte::date_ord_from_civil(2024, 1, 5) as i32;
        let exp = crate::dte::date_ord_from_civil(2024, 1, 8) as i32;
        let make_row = |idx: usize, bid: f64, ask: f64, mid: f64| ActiveSelectionRow {
            row_idx: idx,
            exp_ord: exp,
            dte_cal: 3,
            dte_trad: 1.0,
            is_call: true,
            strike: 500.0,
            bid,
            ask,
            mid,
            iv: 0.22,
            delta: 0.50,
            open_interest: 500,
        };
        let rows = [
            make_row(0, f64::INFINITY, 2.10, 2.05),
            make_row(1, 2.00, f64::INFINITY, 2.05),
            make_row(2, 2.00, 2.10, f64::INFINITY),
            make_row(3, f64::NAN, 2.10, 2.05),
            make_row(4, 2.00, f64::NAN, 2.05),
            make_row(5, 2.00, 2.10, f64::NAN),
            make_row(6, -0.05, 2.10, 1.025),
            make_row(7, 2.20, 2.10, 2.15),
            make_row(8, 2.00, 2.10, 2.05),
        ];
        let pool: Vec<&ActiveSelectionRow> = rows.iter().collect();
        let (liq, in_tier) = filter_liquid_and_tier(&pool, as_of, None, 100, 1.0, 0.25, 1, 5);
        assert_eq!(liq.len(), 1);
        assert_eq!(liq[0].row_idx, 8);
        assert_eq!(in_tier.len(), 1);
        assert_eq!(in_tier[0].row_idx, 8);
    }
}
