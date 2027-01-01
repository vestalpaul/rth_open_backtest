//! Point-in-time GEX profile, gamma-flip interpolation, and ATM IV term-ratio helpers.

use std::collections::HashMap;

use pyo3::prelude::*;

use crate::bs_math::py_isclose;
use crate::dte::trading_session_dte_impl;

const TRADING_DAYS_PER_YEAR: f64 = 252.0;
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

#[pyclass(frozen, get_all)]
#[derive(Debug, Clone)]
pub struct RustGexResult {
    pub matched_ns: Option<i64>,
    pub resolved_spot: f64,
    /// Per-strike tuples: (strike, call_gex, put_gex, net_gex, call_oi, put_oi)
    pub per_strike: Vec<(f64, f64, f64, f64, i64, i64)>,
    pub total_gex: f64,
    pub intraday_total_gex: f64,
    pub put_wall: Option<f64>,
    pub call_wall: Option<f64>,
    pub gamma_flip: Option<f64>,
    pub regime: String,
    pub sizing_mult: f64,
    pub used_vix_proxy: bool,
    pub intraday_put_wall: Option<f64>,
    pub intraday_call_wall: Option<f64>,
    pub intraday_max_pain: Option<f64>,
}

pub struct GexParams {
    pub gex_intraday_dte_max: i32,
    pub dealer_sign_convention: f64,
    pub gamma_flip_span_pct: f64,
    pub gamma_flip_grid_step: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub positive_gex_sizing_mult: f64,
    pub vix_value: Option<f64>,
    pub vix_negative_gex_threshold: f64,
    pub vix_positive_gex_threshold: f64,
}

#[inline]
fn norm_f64_key(x: f64) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    }
}

pub fn classify_vix_proxy(
    matched_ns: Option<i64>,
    resolved_spot: f64,
    params: &GexParams,
) -> RustGexResult {
    let (regime, mult) = match params.vix_value {
        Some(v) if v.is_finite() => {
            if v >= params.vix_negative_gex_threshold {
                ("NEGATIVE_GEX_PROXY", 1.0)
            } else if v < params.vix_positive_gex_threshold {
                ("POSITIVE_GEX_PROXY", params.positive_gex_sizing_mult)
            } else {
                ("NEUTRAL_GEX_PROXY", 1.0)
            }
        }
        _ => ("NEUTRAL_GEX_PROXY", 1.0),
    };
    RustGexResult {
        matched_ns,
        resolved_spot,
        per_strike: Vec::new(),
        total_gex: 0.0,
        intraday_total_gex: 0.0,
        put_wall: None,
        call_wall: None,
        gamma_flip: None,
        regime: regime.to_string(),
        sizing_mult: mult,
        used_vix_proxy: true,
        intraday_put_wall: None,
        intraday_call_wall: None,
        intraday_max_pain: None,
    }
}

#[derive(Default)]
struct StrikeAgg {
    strike: f64,
    call_gex: f64,
    put_gex: f64,
    call_oi: i64,
    put_oi: i64,
}

#[derive(Clone, Copy)]
pub struct GexActiveRow {
    pub strike: f64,
    pub dte_trading: f64,
    pub exp_ord: i32,
    pub is_call: bool,
    pub iv: f64,
    pub gamma: f64,
    pub oi: i64,
}

fn interpolate_gamma_flip(active: &[GexActiveRow], spot: f64, params: &GexParams) -> Option<f64> {
    if active.is_empty()
        || !spot.is_finite()
        || spot <= 0.0
        || !params.gamma_flip_grid_step.is_finite()
        || params.gamma_flip_grid_step <= 0.0
        || !params.gamma_flip_span_pct.is_finite()
        || params.gamma_flip_span_pct < 0.0
    {
        return None;
    }
    let low_s = 0.5_f64.max(spot * (1.0 - params.gamma_flip_span_pct));
    let high_s = spot * (1.0 + params.gamma_flip_span_pct);
    let step = params.gamma_flip_grid_step;
    let span_steps = (high_s - low_s) / step;
    if !low_s.is_finite()
        || !high_s.is_finite()
        || high_s < low_s
        || !span_steps.is_finite()
        || span_steps > 100_000.0
    {
        return None;
    }
    let sign_conv = params.dealer_sign_convention;

    let mut grid: Vec<f64> = Vec::new();
    let mut cur = low_s;
    while cur <= high_s + 1e-9 {
        grid.push(cur);
        let next = cur + step;
        if next <= cur {
            break;
        }
        cur = next;
    }
    if grid.is_empty() {
        return None;
    }

    // Precompute per-contract terms independent of S.
    struct ContractTerm {
        log_k: f64,
        drift_t: f64,
        inv_vol_sqrt_t: f64,
        signed_oi_dfq: f64,
    }

    let mut terms: Vec<ContractTerm> = Vec::with_capacity(active.len());
    for c in active {
        if c.oi <= 0 || c.iv <= 1e-9 {
            continue;
        }
        let mut t_y = c.dte_trading / TRADING_DAYS_PER_YEAR;
        if t_y <= 1e-9 && c.gamma > 0.0 {
            t_y = (1.0 / 390.0) / TRADING_DAYS_PER_YEAR;
        }
        if t_y <= 1e-9 {
            continue;
        }
        let sqrt_t = t_y.sqrt();
        let vol_sqrt_t = c.iv * sqrt_t;
        let df_q = (-params.dividend_yield * t_y).exp();
        let signed_oi = if c.is_call { sign_conv } else { -sign_conv } * (c.oi as f64);
        terms.push(ContractTerm {
            log_k: c.strike.ln(),
            drift_t: (params.risk_free_rate - params.dividend_yield + 0.5 * c.iv * c.iv) * t_y,
            inv_vol_sqrt_t: 1.0 / vol_sqrt_t,
            signed_oi_dfq: signed_oi * df_q * INV_SQRT_2PI / vol_sqrt_t,
        });
    }
    if terms.is_empty() {
        return None;
    }

    let mut gex_vals: Vec<f64> = Vec::with_capacity(grid.len());
    for &s_val in &grid {
        let log_s = s_val.ln();
        // (100 * S^2 * 0.01) / S == S
        let mut sum = 0.0_f64;
        for t in &terms {
            let d1 = (log_s - t.log_k + t.drift_t) * t.inv_vol_sqrt_t;
            sum += t.signed_oi_dfq * (-0.5 * d1 * d1).exp();
        }
        gex_vals.push(sum * s_val);
    }

    let mut best_flip: Option<(f64, f64)> = None; // (dist_to_spot, s_flip)
    for (idx, (&s_val, &g_val)) in grid.iter().zip(gex_vals.iter()).enumerate() {
        if py_isclose(g_val, 0.0, 1e-9, 1e-9) {
            let dist = (s_val - spot).abs();
            if best_flip.is_none_or(|(bd, _)| dist < bd) {
                best_flip = Some((dist, s_val));
            }
            continue;
        }
        if idx == 0 {
            continue;
        }
        let prev_s = grid[idx - 1];
        let prev_g = gex_vals[idx - 1];
        if (prev_g < 0.0 && g_val > 0.0) || (prev_g > 0.0 && g_val < 0.0) {
            let denom = g_val - prev_g;
            if !py_isclose(denom, 0.0, 1e-9, 1e-12) {
                let s_flip = prev_s - prev_g * (s_val - prev_s) / denom;
                let dist = (s_flip - spot).abs();
                if best_flip.is_none_or(|(bd, _)| dist < bd) {
                    best_flip = Some((dist, s_flip));
                }
            }
        }
    }
    best_flip.map(|(_, s)| s)
}

#[inline]
fn f64_cmp(a: f64, b: f64) -> std::cmp::Ordering {
    a.total_cmp(&b)
}

pub fn compute_gex_from_active(
    matched_ns: i64,
    as_of_ord: i32,
    spot: f64,
    active: &[GexActiveRow],
    params: &GexParams,
) -> RustGexResult {
    let has_gamma_oi = active.iter().any(|c| c.oi > 0 && c.gamma > 0.0);
    if active.is_empty()
        || !has_gamma_oi
        || !spot.is_finite()
        || spot <= 0.0
        || !params.gamma_flip_grid_step.is_finite()
        || params.gamma_flip_grid_step <= 0.0
        || !params.gamma_flip_span_pct.is_finite()
        || params.gamma_flip_span_pct < 0.0
    {
        return classify_vix_proxy(Some(matched_ns), spot, params);
    }

    let scale = 100.0 * (spot * spot) * 0.01;
    let sign_conv = params.dealer_sign_convention;
    let mut strike_agg: HashMap<u64, StrikeAgg> = HashMap::new();
    let mut intra_agg: HashMap<u64, StrikeAgg> = HashMap::new();
    let mut intraday_total = 0.0_f64;

    for c in active {
        let gex_contrib = c.gamma * (c.oi as f64) * scale;
        let key = norm_f64_key(c.strike);
        let entry = strike_agg.entry(key).or_insert_with(|| StrikeAgg {
            strike: if c.strike == 0.0 { 0.0 } else { c.strike },
            ..StrikeAgg::default()
        });
        let signed_val = if c.is_call {
            let v = sign_conv * gex_contrib;
            entry.call_gex += v;
            entry.call_oi += c.oi;
            v
        } else {
            let v = -sign_conv * gex_contrib;
            entry.put_gex += v;
            entry.put_oi += c.oi;
            v
        };

        let sess_dte = trading_session_dte_impl(as_of_ord, c.exp_ord);
        if sess_dte >= 0 && sess_dte <= params.gex_intraday_dte_max {
            intraday_total += signed_val;
            let i_entry = intra_agg.entry(key).or_insert_with(|| StrikeAgg {
                strike: if c.strike == 0.0 { 0.0 } else { c.strike },
                ..StrikeAgg::default()
            });
            if c.is_call {
                i_entry.call_gex += signed_val;
                i_entry.call_oi += c.oi;
            } else {
                i_entry.put_gex += signed_val;
                i_entry.put_oi += c.oi;
            }
        }
    }

    let mut per_strike: Vec<(f64, f64, f64, f64, i64, i64)> = strike_agg
        .into_values()
        .map(|a| (a.strike, a.call_gex, a.put_gex, a.call_gex + a.put_gex, a.call_oi, a.put_oi))
        .collect();
    per_strike.sort_by(|a, b| f64_cmp(a.0, b.0));

    let mut intra_per_strike: Vec<(f64, f64, f64, f64, i64, i64)> = intra_agg
        .into_values()
        .map(|a| (a.strike, a.call_gex, a.put_gex, a.call_gex + a.put_gex, a.call_oi, a.put_oi))
        .collect();
    intra_per_strike.sort_by(|a, b| f64_cmp(a.0, b.0));

    let total_gex: f64 = per_strike.iter().map(|s| s.3).sum();

    let put_wall = per_strike
        .iter()
        .filter(|s| s.0 <= spot)
        .min_by(|a, b| {
            f64_cmp(a.3, b.3)
                .then_with(|| (-a.5).cmp(&(-b.5)))
                .then_with(|| f64_cmp((a.0 - spot).abs(), (b.0 - spot).abs()))
        })
        .map(|s| s.0);

    let call_wall = per_strike
        .iter()
        .filter(|s| s.0 >= spot)
        .max_by(|a, b| {
            f64_cmp(a.3, b.3)
                .then_with(|| a.4.cmp(&b.4))
                .then_with(|| f64_cmp(-(a.0 - spot).abs(), -(b.0 - spot).abs()))
        })
        .map(|s| s.0);

    let intraday_put_wall = intra_per_strike
        .iter()
        .filter(|s| s.0 <= spot && s.5 > 0)
        .min_by(|a, b| {
            f64_cmp(a.3, b.3)
                .then_with(|| (-a.5).cmp(&(-b.5)))
                .then_with(|| f64_cmp((a.0 - spot).abs(), (b.0 - spot).abs()))
        })
        .map(|s| s.0);

    let intraday_call_wall = intra_per_strike
        .iter()
        .filter(|s| s.0 >= spot && s.4 > 0)
        .max_by(|a, b| {
            f64_cmp(a.3, b.3)
                .then_with(|| a.4.cmp(&b.4))
                .then_with(|| f64_cmp(-(a.0 - spot).abs(), -(b.0 - spot).abs()))
        })
        .map(|s| s.0);

    let oi_strikes: Vec<&(f64, f64, f64, f64, i64, i64)> = intra_per_strike
        .iter()
        .filter(|s| (s.4 + s.5) > 0)
        .collect();
    let intraday_max_pain = if oi_strikes.len() >= 3 {
        let mut best: Option<(f64, f64, f64)> = None; // (pain, dist, strike)
        for cand in &oi_strikes {
            let k_i = cand.0;
            let mut pain = 0.0_f64;
            for other in &oi_strikes {
                let diff = k_i - other.0;
                if diff > 0.0 {
                    pain += diff * (other.4 as f64);
                } else if diff < 0.0 {
                    pain += (-diff) * (other.5 as f64);
                }
            }
            let dist = (k_i - spot).abs();
            let better = match best {
                None => true,
                Some((bp, bd, _)) => {
                    pain < bp || (pain == bp && dist < bd)
                }
            };
            if better {
                best = Some((pain, dist, k_i));
            }
        }
        best.map(|(_, _, k)| k)
    } else {
        None
    };

    let gamma_flip = interpolate_gamma_flip(active, spot, params);
    let is_neg = match gamma_flip {
        Some(gf) => spot < gf,
        None => total_gex < 0.0,
    };
    let regime = if is_neg { "NEGATIVE_GEX" } else { "POSITIVE_GEX" };
    let sizing_mult = if is_neg {
        1.0
    } else {
        params.positive_gex_sizing_mult
    };

    RustGexResult {
        matched_ns: Some(matched_ns),
        resolved_spot: spot,
        per_strike,
        total_gex,
        intraday_total_gex: intraday_total,
        put_wall,
        call_wall,
        gamma_flip,
        regime: regime.to_string(),
        sizing_mult,
        used_vix_proxy: false,
        intraday_put_wall,
        intraday_call_wall,
        intraday_max_pain,
    }
}

#[derive(Clone, Copy)]
pub struct IvTermRow {
    pub exp_ord: i32,
    pub trad_dte: i32,
    pub strike: f64,
    pub iv: f64,
}

pub fn compute_iv_term_ratio_from_rows(rows: &[IvTermRow], spot: f64) -> Option<f64> {
    if rows.is_empty() || !spot.is_finite() || spot <= 0.0 {
        return None;
    }

    let atm_avg_iv = |pool: &[&IvTermRow]| -> f64 {
        let best_strike = pool
            .iter()
            .min_by(|a, b| {
                f64_cmp((a.strike - spot).abs(), (b.strike - spot).abs())
                    .then_with(|| f64_cmp(a.strike, b.strike))
            })
            .expect("non-empty pool")
            .strike;
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for c in pool {
            if py_isclose(c.strike, best_strike, 1e-9, 1e-4) {
                sum += c.iv;
                cnt += 1;
            }
        }
        sum / (cnt as f64)
    };

    let mut front_pool: Vec<&IvTermRow> = rows
        .iter()
        .filter(|r| (1..=2).contains(&r.trad_dte))
        .collect();
    if front_pool.is_empty() {
        front_pool = rows.iter().filter(|r| r.trad_dte == 0).collect();
    }
    if front_pool.is_empty() {
        return None;
    }
    let front_exp = front_pool.iter().map(|r| r.exp_ord).min()?;
    let front_exp_pool: Vec<&IvTermRow> = front_pool
        .into_iter()
        .filter(|r| r.exp_ord == front_exp)
        .collect();
    let front_iv = atm_avg_iv(&front_exp_pool);

    let back_pool: Vec<&IvTermRow> = rows
        .iter()
        .filter(|r| (5..=10).contains(&r.trad_dte))
        .collect();
    if back_pool.is_empty() {
        return None;
    }
    let mut back_exps: Vec<(i32, i32)> = back_pool
        .iter()
        .map(|r| ((r.trad_dte - 7).abs(), r.exp_ord))
        .collect();
    back_exps.sort();
    let back_exp = back_exps[0].1;
    let back_exp_pool: Vec<&IvTermRow> = back_pool
        .into_iter()
        .filter(|r| r.exp_ord == back_exp)
        .collect();
    let back_iv = atm_avg_iv(&back_exp_pool);

    if front_iv.is_finite() && front_iv > 0.0 && back_iv.is_finite() && back_iv > 0.0 {
        let ratio = front_iv / back_iv;
        if ratio.is_finite() {
            return Some(ratio);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vix_proxy_fallback() {
        let p = GexParams {
            gex_intraday_dte_max: 1,
            dealer_sign_convention: 1.0,
            gamma_flip_span_pct: 0.05,
            gamma_flip_grid_step: 0.5,
            risk_free_rate: 0.045,
            dividend_yield: 0.0,
            positive_gex_sizing_mult: 0.5,
            vix_value: Some(14.0),
            vix_negative_gex_threshold: 20.0,
            vix_positive_gex_threshold: 16.0,
        };
        let r = classify_vix_proxy(None, 500.0, &p);
        assert!(r.used_vix_proxy);
        assert_eq!(r.regime, "POSITIVE_GEX_PROXY");
        assert_eq!(r.sizing_mult, 0.5);
    }

    #[test]
    fn test_iv_term_ratio_basic() {
        let rows = vec![
            IvTermRow { exp_ord: 10, trad_dte: 1, strike: 500.0, iv: 0.24 },
            IvTermRow { exp_ord: 10, trad_dte: 1, strike: 500.0, iv: 0.26 },
            IvTermRow { exp_ord: 16, trad_dte: 7, strike: 500.0, iv: 0.20 },
        ];
        let ratio = compute_iv_term_ratio_from_rows(&rows, 500.0).expect("ratio");
        assert!((ratio - 1.25).abs() < 1e-12);
    }

    fn base_params() -> GexParams {
        GexParams {
            gex_intraday_dte_max: 1,
            dealer_sign_convention: 1.0,
            gamma_flip_span_pct: 0.05,
            gamma_flip_grid_step: 0.5,
            risk_free_rate: 0.045,
            dividend_yield: 0.0,
            positive_gex_sizing_mult: 0.5,
            vix_value: Some(22.0),
            vix_negative_gex_threshold: 20.0,
            vix_positive_gex_threshold: 16.0,
        }
    }

    fn sample_active() -> Vec<GexActiveRow> {
        vec![
            GexActiveRow {
                strike: 500.0,
                dte_trading: 1.0,
                exp_ord: 10,
                is_call: true,
                iv: 0.24,
                gamma: 0.05,
                oi: 1000,
            },
            GexActiveRow {
                strike: 495.0,
                dte_trading: 1.0,
                exp_ord: 10,
                is_call: false,
                iv: 0.26,
                gamma: 0.05,
                oi: 1200,
            },
        ]
    }

    #[test]
    fn test_gex_non_finite_spot_and_step() {
        let active = sample_active();
        for bad_spot in [f64::INFINITY, f64::NAN, 0.0, -500.0] {
            let p = base_params();
            assert!(interpolate_gamma_flip(&active, bad_spot, &p).is_none());
            let r = compute_gex_from_active(100, 9, bad_spot, &active, &p);
            assert!(r.used_vix_proxy);
            assert_eq!(r.regime, "NEGATIVE_GEX_PROXY");
        }

        for bad_step in [f64::INFINITY, f64::NAN, 0.0, -0.5] {
            let mut p = base_params();
            p.gamma_flip_grid_step = bad_step;
            assert!(interpolate_gamma_flip(&active, 500.0, &p).is_none());
            let r = compute_gex_from_active(100, 9, 500.0, &active, &p);
            assert!(r.used_vix_proxy);
        }

        for bad_span in [f64::INFINITY, f64::NAN, -0.05] {
            let mut p = base_params();
            p.gamma_flip_span_pct = bad_span;
            assert!(interpolate_gamma_flip(&active, 500.0, &p).is_none());
            let r = compute_gex_from_active(100, 9, 500.0, &active, &p);
            assert!(r.used_vix_proxy);
        }
    }

    #[test]
    fn test_gamma_flip_ulp_stalled_large_spot() {
        let active = sample_active();
        let p = base_params();
        assert!(interpolate_gamma_flip(&active, 1e18, &p).is_none());

        // Single-point / ULP-stalled grid (1 ULP at 1e18 is 128.0 > step 0.5):
        // must break out of while loop cleanly without hanging or OOM.
        let mut p_zero_span = base_params();
        p_zero_span.gamma_flip_span_pct = 0.0;
        let res = interpolate_gamma_flip(&active, 1e18, &p_zero_span);
        assert!(res.is_none_or(|v| v.is_finite() && v == 1e18));
    }
}
