//! Zero-copy CSR historical option chain store with O(log N) lookup and analytics.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::bs_math::{bs_price_unchecked, py_isclose, round_4_key};
use crate::dte::{
    calendar_years_to_expiry_impl, count_weekdays_half_open, trading_days_to_expiry_impl,
    utc_ns_to_et_date_ord,
};
use crate::gex::{
    classify_vix_proxy, compute_gex_from_active, compute_iv_term_ratio_from_rows, GexActiveRow,
    GexParams, IvTermRow, RustGexResult,
};
use crate::npy_mmap::{load_npy_mmap, load_py_buffer, read_meta_json, TypedArray};
use crate::selection::{
    find_runner_lock_short_from_rows, select_contract_from_rows, ActiveSelectionRow,
    RustContractSelectionResult, SelectionParams,
};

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

fn validate_csr_lengths_inner(
    ts_ns: &[i64],
    indptr: &[i64],
    snap_spot: &[f64],
    exp_ord: &[i32],
    is_call: &[u8],
    strike: &[f64],
    bid: &[f64],
    ask: &[f64],
    mid: &[f64],
    iv: &[f64],
    gamma: &[f64],
    open_interest: &[i32],
    custom_dte_calendar: Option<&[i32]>,
    custom_dte_trading: Option<&[f64]>,
    delta: Option<&[f64]>,
) -> Result<Vec<bool>, String> {
    let n_snaps = ts_ns.len();
    if !ts_ns.windows(2).all(|w| w[0] <= w[1]) {
        return Err("CSR ts_ns must be sorted in non-decreasing order".to_string());
    }
    if indptr.len() != n_snaps + 1 {
        return Err(format!(
            "CSR indptr length mismatch: got {}, expected {}",
            indptr.len(),
            n_snaps + 1
        ));
    }
    if snap_spot.len() != n_snaps {
        return Err(format!(
            "snap_spot length mismatch: got {}, expected {n_snaps}",
            snap_spot.len()
        ));
    }
    let n_rows = exp_ord.len();
    if is_call.len() != n_rows
        || strike.len() != n_rows
        || bid.len() != n_rows
        || ask.len() != n_rows
        || mid.len() != n_rows
        || iv.len() != n_rows
        || gamma.len() != n_rows
        || open_interest.len() != n_rows
    {
        return Err("CSR contract column array length mismatch".to_string());
    }
    if let Some(cal) = custom_dte_calendar {
        if cal.len() != n_rows {
            return Err("custom_dte_calendar length mismatch".to_string());
        }
    }
    if let Some(trad) = custom_dte_trading {
        if trad.len() != n_rows {
            return Err("custom_dte_trading length mismatch".to_string());
        }
    }
    if let Some(d_arr) = delta {
        if d_arr.len() != n_rows {
            return Err("delta length mismatch".to_string());
        }
    }

    let mut prev_ptr = indptr[0];
    if prev_ptr < 0 || prev_ptr as usize > n_rows {
        return Err("CSR indptr[0] out of bounds".to_string());
    }
    for (s_idx, &p) in indptr.iter().enumerate().skip(1) {
        if p < prev_ptr || p as usize > n_rows {
            return Err(format!(
                "CSR indptr[{s_idx}] invalid ({p}, prev={prev_ptr}, n_rows={n_rows})"
            ));
        }
        prev_ptr = p;
    }

    // Precompute per-snapshot sortedness on (exp_ord, strike) for binary search.
    let mut exp_strike_sorted = Vec::with_capacity(n_snaps);
    for s_idx in 0..n_snaps {
        let lo = indptr[s_idx] as usize;
        let hi = indptr[s_idx + 1] as usize;
        let mut sorted = true;
        if hi > lo {
            let mut prev_e = exp_ord[lo];
            let mut prev_k = strike[lo];
            if !prev_k.is_finite() {
                sorted = false;
            } else {
                for i in (lo + 1)..hi {
                    let e = exp_ord[i];
                    let k = strike[i];
                    if !k.is_finite() || e < prev_e || (e == prev_e && k < prev_k) {
                        sorted = false;
                        break;
                    }
                    prev_e = e;
                    prev_k = k;
                }
            }
        }
        exp_strike_sorted.push(sorted);
    }

    Ok(exp_strike_sorted)
}

#[allow(clippy::too_many_arguments)]
fn validate_csr_lengths(
    ts_ns: &[i64],
    indptr: &[i64],
    snap_spot: &[f64],
    exp_ord: &[i32],
    is_call: &[u8],
    strike: &[f64],
    bid: &[f64],
    ask: &[f64],
    mid: &[f64],
    iv: &[f64],
    gamma: &[f64],
    open_interest: &[i32],
    custom_dte_calendar: Option<&[i32]>,
    custom_dte_trading: Option<&[f64]>,
    delta: Option<&[f64]>,
) -> PyResult<Vec<bool>> {
    validate_csr_lengths_inner(
        ts_ns,
        indptr,
        snap_spot,
        exp_ord,
        is_call,
        strike,
        bid,
        ask,
        mid,
        iv,
        gamma,
        open_interest,
        custom_dte_calendar,
        custom_dte_trading,
        delta,
    )
    .map_err(PyValueError::new_err)
}

pub(crate) struct CsrChainInner {
    pub(crate) ts_ns: TypedArray<i64>,
    pub(crate) indptr: TypedArray<i64>,
    pub(crate) snap_spot: TypedArray<f64>,
    pub(crate) exp_ord: TypedArray<i32>,
    pub(crate) is_call: TypedArray<u8>,
    pub(crate) strike: TypedArray<f64>,
    pub(crate) bid: TypedArray<f64>,
    pub(crate) ask: TypedArray<f64>,
    pub(crate) mid: TypedArray<f64>,
    pub(crate) iv: TypedArray<f64>,
    pub(crate) gamma: TypedArray<f64>,
    pub(crate) open_interest: TypedArray<i32>,
    pub(crate) custom_dte_calendar: Option<TypedArray<i32>>,
    pub(crate) custom_dte_trading: Option<TypedArray<f64>>,
    pub(crate) delta: Option<TypedArray<f64>>,
    pub(crate) exp_strike_sorted: Vec<bool>,
}

#[pyclass]
pub struct RustCsrChainStore {
    inner: Arc<CsrChainInner>,
}

impl RustCsrChainStore {
    pub(crate) fn clone_inner(&self) -> Arc<CsrChainInner> {
        Arc::clone(&self.inner)
    }
}

impl CsrChainInner {
    pub(crate) fn snapshot_count(&self) -> usize {
        self.ts_ns.len()
    }

    pub(crate) fn has_delta(&self) -> bool {
        self.delta.is_some()
    }

    #[inline]
    pub(crate) fn leg_iv_and_half_spread(&self, row_idx: usize) -> (f64, f64) {
        let iv_val = self.iv.as_slice()[row_idx];
        let half_sp = 0.5 * 0.0_f64.max(self.ask.as_slice()[row_idx] - self.bid.as_slice()[row_idx]);
        (iv_val, half_sp)
    }

    fn resolve_snapshot(
        &self,
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
    ) -> Option<(usize, i64, i32)> {
        let ts = self.ts_ns.as_slice();
        if ts.is_empty() {
            return None;
        }
        // upper_bound(ts, query_ns) - 1 (strict <= query_ns, zero lookahead)
        let pos = ts.partition_point(|&v| v <= query_ns);
        if pos == 0 {
            return None;
        }
        let idx = pos - 1;
        let matched_ns = ts[idx];
        let matched_ord = utc_ns_to_et_date_ord(matched_ns);
        if same_session_only {
            let query_ord = utc_ns_to_et_date_ord(query_ns);
            if matched_ord != query_ord {
                return None;
            }
        }
        if let Some(max_stale) = max_staleness_minutes {
            let age_minutes = ((query_ns as i128 - matched_ns as i128) as f64) / 60_000_000_000.0;
            if age_minutes > max_stale {
                return None;
            }
        }
        Some((idx, matched_ns, matched_ord))
    }

    #[inline]
    fn row_dte_cal(&self, row_idx: usize, snap_et_ord: i32) -> i32 {
        match &self.custom_dte_calendar {
            Some(arr) => arr.as_slice()[row_idx],
            None => self.exp_ord.as_slice()[row_idx] - snap_et_ord,
        }
    }

    #[inline]
    fn row_dte_trad(&self, row_idx: usize, matched_ns: i64) -> f64 {
        match &self.custom_dte_trading {
            Some(arr) => arr.as_slice()[row_idx],
            None => trading_days_to_expiry_impl(matched_ns, self.exp_ord.as_slice()[row_idx]),
        }
    }

    /// Two-stage exact lookup matching ``OptionChainSnapshot.find_contract()``
    /// over rows filtered by ``min_dte <= dte_cal <= max_dte``.
    fn find_contract_row(
        &self,
        snap_idx: usize,
        snap_et_ord: i32,
        target_is_call: bool,
        target_strike: f64,
        target_exp_ord: i32,
        min_dte: i32,
        max_dte: i32,
    ) -> Option<usize> {
        let indptr = self.indptr.as_slice();
        let lo_full = indptr[snap_idx] as usize;
        let hi_full = indptr[snap_idx + 1] as usize;
        if lo_full >= hi_full {
            return None;
        }

        let exp_arr = self.exp_ord.as_slice();
        let is_call_arr = self.is_call.as_slice();
        let strike_arr = self.strike.as_slice();
        let target_flag: u8 = if target_is_call { 1 } else { 0 };
        let target_round_key = round_4_key(target_strike);

        let (lo, hi) = if self.exp_strike_sorted[snap_idx] && target_strike.is_finite() {
            let exp_slice = &exp_arr[lo_full..hi_full];
            let e_lo = exp_slice.partition_point(|&e| e < target_exp_ord);
            let e_hi = exp_slice.partition_point(|&e| e <= target_exp_ord);
            if e_lo >= e_hi {
                return None;
            }
            let tol = (1e-5 * target_strike.abs()).max(1e-3);
            let k_slice = &strike_arr[lo_full + e_lo..lo_full + e_hi];
            let k_lo = k_slice.partition_point(|&k| k < target_strike - tol);
            let k_hi = k_slice.partition_point(|&k| k <= target_strike + tol);
            (lo_full + e_lo + k_lo, lo_full + e_lo + k_hi)
        } else {
            (lo_full, hi_full)
        };

        // Stage 1: first matching round(strike, 4) key (dict.setdefault semantics).
        if let Some(t_key) = target_round_key {
            let mut stage1_hit: Option<usize> = None;
            for i in lo..hi {
                if exp_arr[i] != target_exp_ord || is_call_arr[i] != target_flag {
                    continue;
                }
                let dte_c = self.row_dte_cal(i, snap_et_ord);
                if dte_c < min_dte || dte_c > max_dte {
                    continue;
                }
                if round_4_key(strike_arr[i]) == Some(t_key) {
                    stage1_hit = Some(i);
                    break;
                }
            }
            if let Some(i) = stage1_hit {
                if py_isclose(strike_arr[i], target_strike, 1e-6, 1e-4) {
                    return Some(i);
                }
                // If first Stage-1 duplicate fails isclose, fall through to Stage 2.
            }
        }

        // Stage 2: linear scan within window for first isclose match.
        for i in lo..hi {
            if exp_arr[i] != target_exp_ord || is_call_arr[i] != target_flag {
                continue;
            }
            let dte_c = self.row_dte_cal(i, snap_et_ord);
            if dte_c < min_dte || dte_c > max_dte {
                continue;
            }
            if py_isclose(strike_arr[i], target_strike, 1e-6, 1e-4) {
                return Some(i);
            }
        }
        None
    }

    pub(crate) fn mark_empty_snap_bs(
        query_ns: i64,
        is_call: bool,
        exp_ord: i32,
        long_strike: f64,
        short_strike: Option<f64>,
        is_credit_spread: bool,
        spot_price: f64,
        entry_iv: f64,
        short_entry_iv: Option<f64>,
        risk_free_rate: f64,
        dividend_yield: f64,
        min_half_spread: f64,
        spread_pct_of_mid: f64,
        use_calendar_time: bool,
    ) -> Result<(f64, f64, f64), String> {
        let t_rem = if use_calendar_time {
            calendar_years_to_expiry_impl(query_ns, exp_ord)
        } else {
            trading_days_to_expiry_impl(query_ns, exp_ord) / 252.0
        };
        let reprice = |strike_px: f64, iv_fb: f64| -> (f64, f64, f64, f64) {
            let iv_use = if iv_fb.is_finite() && iv_fb > 0.0 {
                iv_fb
            } else {
                0.25
            };
            let m = bs_price_unchecked(
                spot_price,
                strike_px,
                t_rem,
                risk_free_rate,
                iv_use,
                is_call,
                dividend_yield,
            );
            let half_sp = if t_rem > 0.0 && m > 0.0 {
                min_half_spread.max(spread_pct_of_mid * m)
            } else {
                0.0
            };
            (m, 0.0_f64.max(m - half_sp), m + half_sp, iv_use)
        };
        let (long_mid, long_bid, _, long_iv) = reprice(long_strike, entry_iv);
        let Some(short_k) = short_strike else {
            return Ok((long_mid, long_bid, long_iv));
        };
        let short_iv_fb = match short_entry_iv {
            Some(v) if v.is_finite() && v > 0.0 => v,
            _ => long_iv,
        };
        let (short_mid, _, short_ask, short_iv_cur) = reprice(short_k, short_iv_fb);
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

    fn has_filtered_contracts(
        &self,
        snap_idx: usize,
        snap_et_ord: i32,
        min_dte: i32,
        max_dte: i32,
    ) -> bool {
        let indptr = self.indptr.as_slice();
        let lo = indptr[snap_idx] as usize;
        let hi = indptr[snap_idx + 1] as usize;
        if lo >= hi {
            return false;
        }
        if self.custom_dte_calendar.is_none() {
            let exp_arr = self.exp_ord.as_slice();
            for &e in &exp_arr[lo..hi] {
                let dte_c = e - snap_et_ord;
                if dte_c >= min_dte && dte_c <= max_dte {
                    return true;
                }
            }
            return false;
        }
        for i in lo..hi {
            let dte_c = self.row_dte_cal(i, snap_et_ord);
            if dte_c >= min_dte && dte_c <= max_dte {
                return true;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mark_position_at_ns_inner(
        &self,
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        is_call: bool,
        exp_ord: i32,
        long_strike: f64,
        short_strike: Option<f64>,
        is_credit_spread: bool,
        spot_price: f64,
        entry_iv: f64,
        short_entry_iv: Option<f64>,
        risk_free_rate: f64,
        dividend_yield: f64,
        min_half_spread: f64,
        spread_pct_of_mid: f64,
        use_calendar_time: bool,
        require_exact_snapshot_ts: bool,
    ) -> Result<Option<(f64, f64, f64, bool, f64, f64, bool, f64, f64)>, String> {
        let resolved = self.resolve_snapshot(query_ns, same_session_only, max_staleness_minutes);
        if require_exact_snapshot_ts {
            match resolved {
                Some((snap_idx, matched_ns, snap_et_ord))
                    if matched_ns == query_ns
                        && self.has_filtered_contracts(snap_idx, snap_et_ord, min_dte, max_dte) => {}
                _ => return Ok(None),
            }
        }

        let t_rem = if use_calendar_time {
            calendar_years_to_expiry_impl(query_ns, exp_ord)
        } else {
            trading_days_to_expiry_impl(query_ns, exp_ord) / 252.0
        };

        let reprice_missing_leg = |strike_px: f64, iv_fb: f64| -> (f64, f64, f64, f64) {
            let iv_use = if iv_fb.is_finite() && iv_fb > 0.0 {
                iv_fb
            } else {
                0.25
            };
            let m = bs_price_unchecked(
                spot_price,
                strike_px,
                t_rem,
                risk_free_rate,
                iv_use,
                is_call,
                dividend_yield,
            );
            let half_sp = if t_rem > 0.0 && m > 0.0 {
                min_half_spread.max(spread_pct_of_mid * m)
            } else {
                0.0
            };
            let b = 0.0_f64.max(m - half_sp);
            let a = m + half_sp;
            (m, b, a, iv_use)
        };

        let bid_arr = self.bid.as_slice();
        let ask_arr = self.ask.as_slice();
        let mid_arr = self.mid.as_slice();
        let iv_arr = self.iv.as_slice();

        let (long_mid, long_bid, long_iv, long_valid, long_raw_iv, long_half_spread) =
            if let Some((snap_idx, _, snap_et_ord)) = resolved {
                if let Some(r_idx) = self.find_contract_row(
                    snap_idx,
                    snap_et_ord,
                    is_call,
                    long_strike,
                    exp_ord,
                    min_dte,
                    max_dte,
                ) {
                    let b = bid_arr[r_idx];
                    let a = ask_arr[r_idx];
                    let m = mid_arr[r_idx];
                    let r_iv = iv_arr[r_idx];
                    if has_valid_quote(b, a, m) {
                        let l_iv = if r_iv.is_finite() && r_iv > 0.0 {
                            r_iv
                        } else {
                            entry_iv
                        };
                        let hs = 0.5 * 0.0_f64.max(a - b);
                        (m, b, l_iv, true, r_iv, hs)
                    } else {
                        let (rm, rb, _, riv) = reprice_missing_leg(long_strike, entry_iv);
                        (rm, rb, riv, false, 0.0, 0.0)
                    }
                } else {
                    let (rm, rb, _, riv) = reprice_missing_leg(long_strike, entry_iv);
                    (rm, rb, riv, false, 0.0, 0.0)
                }
            } else {
                let (rm, rb, _, riv) = reprice_missing_leg(long_strike, entry_iv);
                (rm, rb, riv, false, 0.0, 0.0)
            };

        let Some(short_k) = short_strike else {
            return Ok(Some((
                long_mid,
                long_bid,
                long_iv,
                long_valid,
                long_raw_iv,
                long_half_spread,
                false,
                0.0,
                0.0,
            )));
        };

        let short_iv_fb = match short_entry_iv {
            Some(v) if v.is_finite() && v > 0.0 => v,
            _ => long_iv,
        };

        let (short_mid, short_ask, short_iv_cur, short_valid, short_raw_iv, short_half_spread) =
            if let Some((snap_idx, _, snap_et_ord)) = resolved {
                if let Some(r_idx) = self.find_contract_row(
                    snap_idx,
                    snap_et_ord,
                    is_call,
                    short_k,
                    exp_ord,
                    min_dte,
                    max_dte,
                ) {
                    let b = bid_arr[r_idx];
                    let a = ask_arr[r_idx];
                    let m = mid_arr[r_idx];
                    let r_iv = iv_arr[r_idx];
                    if has_valid_quote(b, a, m) {
                        let s_iv = if r_iv.is_finite() && r_iv > 0.0 {
                            r_iv
                        } else {
                            short_iv_fb
                        };
                        let hs = 0.5 * 0.0_f64.max(a - b);
                        (m, a, s_iv, true, r_iv, hs)
                    } else {
                        let (rm, _, ra, riv) = reprice_missing_leg(short_k, short_iv_fb);
                        (rm, ra, riv, false, 0.0, 0.0)
                    }
                } else {
                    let (rm, _, ra, riv) = reprice_missing_leg(short_k, short_iv_fb);
                    (rm, ra, riv, false, 0.0, 0.0)
                }
            } else {
                let (rm, _, ra, riv) = reprice_missing_leg(short_k, short_iv_fb);
                (rm, ra, riv, false, 0.0, 0.0)
            };

        if is_credit_spread {
            let width = (short_k - long_strike).abs();
            let close_mid = width.min(0.0_f64.max(short_mid - long_mid));
            let close_ask = width.min(close_mid.max(short_ask - long_bid));
            Ok(Some((
                close_mid,
                close_ask,
                short_iv_cur,
                long_valid,
                long_raw_iv,
                long_half_spread,
                short_valid,
                short_raw_iv,
                short_half_spread,
            )))
        } else {
            let spread_mid = 0.0_f64.max(long_mid - short_mid);
            let spread_bid = 0.0_f64.max(long_bid - short_ask);
            Ok(Some((
                spread_mid,
                spread_bid,
                long_iv,
                long_valid,
                long_raw_iv,
                long_half_spread,
                short_valid,
                short_raw_iv,
                short_half_spread,
            )))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_em_inputs_at_ns(
        &self,
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        spot: f64,
        fallback_iv: f64,
    ) -> (bool, f64, Option<f64>) {
        let Some((snap_idx, _, snap_et_ord)) =
            self.resolve_snapshot(query_ns, same_session_only, max_staleness_minutes)
        else {
            return (false, fallback_iv, None);
        };

        let indptr = self.indptr.as_slice();
        let lo = indptr[snap_idx] as usize;
        let hi = indptr[snap_idx + 1] as usize;
        if lo >= hi {
            return (false, fallback_iv, None);
        }

        let exp_arr = self.exp_ord.as_slice();
        let is_call_arr = self.is_call.as_slice();
        let strike_arr = self.strike.as_slice();
        let bid_arr = self.bid.as_slice();
        let ask_arr = self.ask.as_slice();
        let mid_arr = self.mid.as_slice();
        let iv_arr = self.iv.as_slice();

        let mut has_filtered = false;
        let mut min_one_dte_exp: Option<i32> = None;
        let mut valid_rows: Vec<(usize, i32)> = Vec::new();
        let mut dte_cache: HashMap<i32, i32> = HashMap::new();

        for i in lo..hi {
            let dte_c = self.row_dte_cal(i, snap_et_ord);
            if dte_c < min_dte || dte_c > max_dte {
                continue;
            }
            has_filtered = true;
            if spot <= 0.0 {
                continue;
            }
            if !has_valid_quote(bid_arr[i], ask_arr[i], mid_arr[i]) {
                continue;
            }
            let e_ord = exp_arr[i];
            let t_dte = *dte_cache.entry(e_ord).or_insert_with(|| {
                if e_ord <= snap_et_ord {
                    0
                } else {
                    count_weekdays_half_open(snap_et_ord as i64, e_ord as i64) as i32
                }
            });
            if t_dte == 1 {
                min_one_dte_exp = Some(match min_one_dte_exp {
                    Some(cur) => cur.min(e_ord),
                    None => e_ord,
                });
            }
            valid_rows.push((i, t_dte));
        }

        if !has_filtered || spot <= 0.0 || valid_rows.is_empty() {
            return (has_filtered, fallback_iv, None);
        }

        let mut straddle_mid_opt: Option<f64> = None;
        if let Some(target_exp) = min_one_dte_exp {
            let mut calls_by_k: HashMap<i128, f64> = HashMap::new();
            let mut puts_by_k: HashMap<i128, f64> = HashMap::new();
            for &(i, t_dte) in &valid_rows {
                if t_dte != 1 || exp_arr[i] != target_exp {
                    continue;
                }
                if let Some(rk) = round_4_key(strike_arr[i]) {
                    if is_call_arr[i] == 1 {
                        calls_by_k.entry(rk).or_insert(mid_arr[i]);
                    } else {
                        puts_by_k.entry(rk).or_insert(mid_arr[i]);
                    }
                }
            }
            let mut best_atm: Option<(f64, f64, i128)> = None;
            for (&rk, _) in &calls_by_k {
                if !puts_by_k.contains_key(&rk) {
                    continue;
                }
                let k_f = (rk as f64) / 10_000.0;
                let dist = (k_f - spot).abs();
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

        let mut iv_pool: Vec<usize> = valid_rows
            .iter()
            .filter(|&&(i, t_dte)| t_dte == 1 && iv_arr[i].is_finite() && iv_arr[i] > 0.0)
            .map(|&(i, _)| i)
            .collect();
        if iv_pool.is_empty() {
            iv_pool = valid_rows
                .iter()
                .filter(|&&(i, t_dte)| t_dte >= 1 && iv_arr[i].is_finite() && iv_arr[i] > 0.0)
                .map(|&(i, _)| i)
                .collect();
        }
        if iv_pool.is_empty() {
            iv_pool = valid_rows
                .iter()
                .filter(|&&(i, _)| iv_arr[i].is_finite() && iv_arr[i] > 0.0)
                .map(|&(i, _)| i)
                .collect();
        }

        let mut resolved_iv = fallback_iv;
        if !iv_pool.is_empty() {
            let best_strike = iv_pool
                .iter()
                .map(|&i| strike_arr[i])
                .min_by(|&a, &b| {
                    (a - spot)
                        .abs()
                        .total_cmp(&(b - spot).abs())
                        .then_with(|| a.total_cmp(&b))
                })
                .expect("non-empty iv_pool");
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for &i in &iv_pool {
                if py_isclose(strike_arr[i], best_strike, 1e-9, 1e-4) {
                    sum += iv_arr[i];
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

        (true, resolved_iv, straddle_mid_opt)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_gex_at_ns(
        &self,
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        query_spot: f64,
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
    ) -> RustGexResult {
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

        let Some((snap_idx, matched_ns, snap_et_ord)) =
            self.resolve_snapshot(query_ns, same_session_only, max_staleness_minutes)
        else {
            return classify_vix_proxy(None, query_spot, &params);
        };

        let raw_snap_spot = self.snap_spot.as_slice()[snap_idx];
        let resolved_spot = if raw_snap_spot.is_finite() && raw_snap_spot > 0.0 {
            raw_snap_spot
        } else {
            query_spot
        };
        if !resolved_spot.is_finite() || resolved_spot <= 0.0 {
            return classify_vix_proxy(Some(matched_ns), resolved_spot, &params);
        }

        let indptr = self.indptr.as_slice();
        let lo = indptr[snap_idx] as usize;
        let hi = indptr[snap_idx + 1] as usize;
        if lo >= hi {
            return classify_vix_proxy(Some(matched_ns), resolved_spot, &params);
        }

        let eff_dte_lo = min_dte.max(gex_dte_min);
        let eff_dte_hi = max_dte.min(gex_dte_max);
        let exp_arr = self.exp_ord.as_slice();
        let is_call_arr = self.is_call.as_slice();
        let strike_arr = self.strike.as_slice();
        let iv_arr = self.iv.as_slice();
        let gamma_arr = self.gamma.as_slice();
        let oi_arr = self.open_interest.as_slice();

        let mut active: Vec<GexActiveRow> = Vec::new();
        for i in lo..hi {
            let dte_c = self.row_dte_cal(i, snap_et_ord);
            if dte_c < eff_dte_lo || dte_c > eff_dte_hi {
                continue;
            }
            active.push(GexActiveRow {
                strike: strike_arr[i],
                dte_trading: self.row_dte_trad(i, matched_ns),
                exp_ord: exp_arr[i],
                is_call: is_call_arr[i] == 1,
                iv: iv_arr[i],
                gamma: gamma_arr[i],
                oi: oi_arr[i] as i64,
            });
        }

        compute_gex_from_active(matched_ns, snap_et_ord, resolved_spot, &active, &params)
    }

    pub(crate) fn compute_iv_term_ratio_at_ns(
        &self,
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        query_spot: f64,
    ) -> Option<f64> {
        let (snap_idx, _, snap_et_ord) =
            self.resolve_snapshot(query_ns, same_session_only, max_staleness_minutes)?;
        let raw_snap_spot = self.snap_spot.as_slice()[snap_idx];
        let resolved_spot = if raw_snap_spot.is_finite() && raw_snap_spot > 0.0 {
            raw_snap_spot
        } else {
            query_spot
        };
        if !resolved_spot.is_finite() || resolved_spot <= 0.0 {
            return None;
        }

        let indptr = self.indptr.as_slice();
        let lo = indptr[snap_idx] as usize;
        let hi = indptr[snap_idx + 1] as usize;
        if lo >= hi {
            return None;
        }

        let exp_arr = self.exp_ord.as_slice();
        let strike_arr = self.strike.as_slice();
        let bid_arr = self.bid.as_slice();
        let ask_arr = self.ask.as_slice();
        let mid_arr = self.mid.as_slice();
        let iv_arr = self.iv.as_slice();

        let mut dte_cache: HashMap<i32, i32> = HashMap::new();
        let mut rows: Vec<IvTermRow> = Vec::new();
        for i in lo..hi {
            let dte_c = self.row_dte_cal(i, snap_et_ord);
            if dte_c < min_dte || dte_c > max_dte {
                continue;
            }
            let b = bid_arr[i];
            let a = ask_arr[i];
            let m = mid_arr[i];
            let v = iv_arr[i];
            let k = strike_arr[i];
            if !(b.is_finite()
                && a.is_finite()
                && m.is_finite()
                && v.is_finite()
                && k.is_finite()
                && b >= 0.0
                && a >= b
                && m > 0.0
                && v > 0.0
                && k > 0.0)
            {
                continue;
            }
            let e_ord = exp_arr[i];
            let t_dte = *dte_cache.entry(e_ord).or_insert_with(|| {
                if e_ord < snap_et_ord {
                    -1
                } else if e_ord == snap_et_ord {
                    0
                } else {
                    count_weekdays_half_open(snap_et_ord as i64, e_ord as i64) as i32
                }
            });
            rows.push(IvTermRow {
                exp_ord: e_ord,
                trad_dte: t_dte,
                strike: k,
                iv: v,
            });
        }
        compute_iv_term_ratio_from_rows(&rows, resolved_spot)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mark_position_1m_window_at_ns_inner(
        &self,
        close_ns_vec: &[i64],
        adverse_spots: &[f64],
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        is_call: bool,
        expiration_ord: i32,
        long_strike: f64,
        short_strike: Option<f64>,
        is_credit_spread: bool,
        entry_iv: f64,
        short_entry_iv: Option<f64>,
        risk_free_rate: f64,
        dividend_yield: f64,
        min_half_spread: f64,
        spread_pct_of_mid: f64,
        use_calendar_time: bool,
        allow_bs_reprice_fallback: bool,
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
            let hit = self.mark_position_at_ns_inner(
                ts_ns,
                same_session_only,
                max_staleness_minutes,
                min_dte,
                max_dte,
                is_call,
                expiration_ord,
                long_strike,
                short_strike,
                is_credit_spread,
                spot_px,
                entry_iv,
                short_entry_iv,
                risk_free_rate,
                dividend_yield,
                min_half_spread,
                spread_pct_of_mid,
                use_calendar_time,
                true,
            )?;
            if let Some((m, b, iv, ..)) = hit {
                out.push((k, m, b, iv));
            } else if allow_bs_reprice_fallback {
                let (m, b, iv) = Self::mark_empty_snap_bs(
                    ts_ns,
                    is_call,
                    expiration_ord,
                    long_strike,
                    short_strike,
                    is_credit_spread,
                    spot_px,
                    entry_iv,
                    short_entry_iv,
                    risk_free_rate,
                    dividend_yield,
                    min_half_spread,
                    spread_pct_of_mid,
                    use_calendar_time,
                )?;
                out.push((k, m, b, iv));
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_contract_at_ns_inner(
        &self,
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        query_spot: f64,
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
                None,
                query_spot,
                "CREDIT_IV_BELOW_MIN",
            ));
        }
        let Some(delta_arr) = self.delta.as_ref().map(TypedArray::as_slice) else {
            return Err("RustCsrChainStore has no delta array loaded".to_string());
        };
        let Some((snap_idx, matched_ns, snap_et_ord)) =
            self.resolve_snapshot(query_ns, same_session_only, max_staleness_minutes)
        else {
            return Ok(RustContractSelectionResult::rejected(
                None,
                query_spot,
                "OPTION_CHAIN_EMPTY",
            ));
        };
        let raw_snap_spot = self.snap_spot.as_slice()[snap_idx];
        let resolved_spot = if raw_snap_spot.is_finite() && raw_snap_spot > 0.0 {
            raw_snap_spot
        } else {
            query_spot
        };

        let indptr = self.indptr.as_slice();
        let lo = indptr[snap_idx] as usize;
        let hi = indptr[snap_idx + 1] as usize;
        let exp_arr = self.exp_ord.as_slice();
        let is_call_arr = self.is_call.as_slice();
        let strike_arr = self.strike.as_slice();
        let bid_arr = self.bid.as_slice();
        let ask_arr = self.ask.as_slice();
        let mid_arr = self.mid.as_slice();
        let iv_arr = self.iv.as_slice();
        let oi_arr = self.open_interest.as_slice();

        let mut rows: Vec<ActiveSelectionRow> = Vec::with_capacity(hi.saturating_sub(lo));
        for i in lo..hi {
            let dte_c = self.row_dte_cal(i, snap_et_ord);
            if dte_c < min_dte || dte_c > max_dte {
                continue;
            }
            rows.push(ActiveSelectionRow {
                row_idx: i,
                exp_ord: exp_arr[i],
                dte_cal: dte_c,
                dte_trad: self.row_dte_trad(i, matched_ns),
                is_call: is_call_arr[i] == 1,
                strike: strike_arr[i],
                bid: bid_arr[i],
                ask: ask_arr[i],
                mid: mid_arr[i],
                iv: iv_arr[i],
                delta: delta_arr[i],
                open_interest: oi_arr[i],
            });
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

        let mut res = select_contract_from_rows(&rows, snap_et_ord, &params);
        res.matched_ns = Some(matched_ns);
        res.resolved_spot = resolved_spot;
        Ok(res)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_runner_lock_short_at_ns(
        &self,
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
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
    ) -> Option<(f64, f64, f64)> {
        let (snap_idx, _, snap_et_ord) =
            self.resolve_snapshot(query_ns, same_session_only, max_staleness_minutes)?;
        let indptr = self.indptr.as_slice();
        let lo = indptr[snap_idx] as usize;
        let hi = indptr[snap_idx + 1] as usize;
        if lo >= hi {
            return None;
        }
        let exp_arr = self.exp_ord.as_slice();
        let is_call_arr = self.is_call.as_slice();
        let strike_arr = self.strike.as_slice();
        let bid_arr = self.bid.as_slice();
        let ask_arr = self.ask.as_slice();
        let mid_arr = self.mid.as_slice();
        let iv_arr = self.iv.as_slice();
        let oi_arr = self.open_interest.as_slice();

        let mut rows: Vec<ActiveSelectionRow> = Vec::with_capacity(hi - lo);
        for i in lo..hi {
            let dte_c = self.row_dte_cal(i, snap_et_ord);
            if dte_c < min_dte || dte_c > max_dte {
                continue;
            }
            rows.push(ActiveSelectionRow {
                row_idx: i,
                exp_ord: exp_arr[i],
                dte_cal: dte_c,
                dte_trad: 0.0,
                is_call: is_call_arr[i] == 1,
                strike: strike_arr[i],
                bid: bid_arr[i],
                ask: ask_arr[i],
                mid: mid_arr[i],
                iv: iv_arr[i],
                delta: 0.0,
                open_interest: oi_arr[i],
            });
        }

        let (_, best_strike, best_bid, row_iv) = find_runner_lock_short_from_rows(
            &rows,
            target_exp_ord,
            target_is_call,
            long_strike,
            entry_fill_price,
            min_width,
            max_width,
            min_open_interest,
            max_spread_dollars,
            max_spread_pct_of_mid,
        )?;
        let resolved_iv = self
            .find_contract_row(
                snap_idx,
                snap_et_ord,
                target_is_call,
                best_strike,
                target_exp_ord,
                min_dte,
                max_dte,
            )
            .map(|r_idx| iv_arr[r_idx])
            .unwrap_or(row_iv);
        Some((best_strike, best_bid, resolved_iv))
    }
}

#[pymethods]
impl RustCsrChainStore {
    #[staticmethod]
    pub fn from_mmap_dir(cache_dir: &str) -> PyResult<Self> {
        let dir = Path::new(cache_dir);
        let (meta, arrays_dir) = read_meta_json(dir)?;

        let ts_ns = load_npy_mmap::<i64>(&arrays_dir.join("ts_ns.npy"), "<i8")?;
        let indptr = load_npy_mmap::<i64>(&arrays_dir.join("indptr.npy"), "<i8")?;
        let snap_spot = load_npy_mmap::<f64>(&arrays_dir.join("snap_spot.npy"), "<f8")?;
        let exp_ord = load_npy_mmap::<i32>(&arrays_dir.join("exp_ord.npy"), "<i4")?;
        let is_call = load_npy_mmap::<u8>(&arrays_dir.join("is_call.npy"), "|u1")?;
        let strike = load_npy_mmap::<f64>(&arrays_dir.join("strike.npy"), "<f8")?;
        let bid = load_npy_mmap::<f64>(&arrays_dir.join("bid.npy"), "<f8")?;
        let ask = load_npy_mmap::<f64>(&arrays_dir.join("ask.npy"), "<f8")?;
        let mid = load_npy_mmap::<f64>(&arrays_dir.join("mid.npy"), "<f8")?;
        let iv = load_npy_mmap::<f64>(&arrays_dir.join("iv.npy"), "<f8")?;
        let gamma = load_npy_mmap::<f64>(&arrays_dir.join("gamma.npy"), "<f8")?;
        let open_interest = load_npy_mmap::<i32>(&arrays_dir.join("open_interest.npy"), "<i4")?;

        let custom_dte_calendar = if meta.has_custom_dte_calendar {
            Some(load_npy_mmap::<i32>(
                &arrays_dir.join("custom_dte_calendar.npy"),
                "<i4",
            )?)
        } else {
            None
        };
        let custom_dte_trading = if meta.has_custom_dte_trading {
            Some(load_npy_mmap::<f64>(
                &arrays_dir.join("custom_dte_trading.npy"),
                "<f8",
            )?)
        } else {
            None
        };
        let delta_path = arrays_dir.join("delta.npy");
        let delta = if delta_path.is_file() {
            Some(load_npy_mmap::<f64>(&delta_path, "<f8")?)
        } else {
            None
        };

        let exp_strike_sorted = validate_csr_lengths(
            ts_ns.as_slice(),
            indptr.as_slice(),
            snap_spot.as_slice(),
            exp_ord.as_slice(),
            is_call.as_slice(),
            strike.as_slice(),
            bid.as_slice(),
            ask.as_slice(),
            mid.as_slice(),
            iv.as_slice(),
            gamma.as_slice(),
            open_interest.as_slice(),
            custom_dte_calendar.as_ref().map(TypedArray::as_slice),
            custom_dte_trading.as_ref().map(TypedArray::as_slice),
            delta.as_ref().map(TypedArray::as_slice),
        )?;

        Ok(Self {
            inner: Arc::new(CsrChainInner {
                ts_ns,
                indptr,
                snap_spot,
                exp_ord,
                is_call,
                strike,
                bid,
                ask,
                mid,
                iv,
                gamma,
                open_interest,
                custom_dte_calendar,
                custom_dte_trading,
                delta,
                exp_strike_sorted,
            }),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        ts_ns,
        indptr,
        snap_spot,
        exp_ord,
        is_call,
        strike,
        bid,
        ask,
        mid,
        iv,
        gamma,
        open_interest,
        custom_dte_calendar=None,
        custom_dte_trading=None,
        delta=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        ts_ns: &Bound<'_, PyAny>,
        indptr: &Bound<'_, PyAny>,
        snap_spot: &Bound<'_, PyAny>,
        exp_ord: &Bound<'_, PyAny>,
        is_call: &Bound<'_, PyAny>,
        strike: &Bound<'_, PyAny>,
        bid: &Bound<'_, PyAny>,
        ask: &Bound<'_, PyAny>,
        mid: &Bound<'_, PyAny>,
        iv: &Bound<'_, PyAny>,
        gamma: &Bound<'_, PyAny>,
        open_interest: &Bound<'_, PyAny>,
        custom_dte_calendar: Option<&Bound<'_, PyAny>>,
        custom_dte_trading: Option<&Bound<'_, PyAny>>,
        delta: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ts_ns_a = load_py_buffer::<i64>(ts_ns, "ts_ns")?;
        let indptr_a = load_py_buffer::<i64>(indptr, "indptr")?;
        let snap_spot_a = load_py_buffer::<f64>(snap_spot, "snap_spot")?;
        let exp_ord_a = load_py_buffer::<i32>(exp_ord, "exp_ord")?;
        let is_call_a = load_py_buffer::<u8>(is_call, "is_call")?;
        let strike_a = load_py_buffer::<f64>(strike, "strike")?;
        let bid_a = load_py_buffer::<f64>(bid, "bid")?;
        let ask_a = load_py_buffer::<f64>(ask, "ask")?;
        let mid_a = load_py_buffer::<f64>(mid, "mid")?;
        let iv_a = load_py_buffer::<f64>(iv, "iv")?;
        let gamma_a = load_py_buffer::<f64>(gamma, "gamma")?;
        let open_interest_a = load_py_buffer::<i32>(open_interest, "open_interest")?;
        let cust_cal_a = match custom_dte_calendar {
            Some(obj) => Some(load_py_buffer::<i32>(obj, "custom_dte_calendar")?),
            None => None,
        };
        let cust_trad_a = match custom_dte_trading {
            Some(obj) => Some(load_py_buffer::<f64>(obj, "custom_dte_trading")?),
            None => None,
        };
        let delta_a = match delta {
            Some(obj) => Some(load_py_buffer::<f64>(obj, "delta")?),
            None => None,
        };

        let exp_strike_sorted = validate_csr_lengths(
            ts_ns_a.as_slice(),
            indptr_a.as_slice(),
            snap_spot_a.as_slice(),
            exp_ord_a.as_slice(),
            is_call_a.as_slice(),
            strike_a.as_slice(),
            bid_a.as_slice(),
            ask_a.as_slice(),
            mid_a.as_slice(),
            iv_a.as_slice(),
            gamma_a.as_slice(),
            open_interest_a.as_slice(),
            cust_cal_a.as_ref().map(TypedArray::as_slice),
            cust_trad_a.as_ref().map(TypedArray::as_slice),
            delta_a.as_ref().map(TypedArray::as_slice),
        )?;

        Ok(Self {
            inner: Arc::new(CsrChainInner {
                ts_ns: ts_ns_a,
                indptr: indptr_a,
                snap_spot: snap_spot_a,
                exp_ord: exp_ord_a,
                is_call: is_call_a,
                strike: strike_a,
                bid: bid_a,
                ask: ask_a,
                mid: mid_a,
                iv: iv_a,
                gamma: gamma_a,
                open_interest: open_interest_a,
                custom_dte_calendar: cust_cal_a,
                custom_dte_trading: cust_trad_a,
                delta: delta_a,
                exp_strike_sorted,
            }),
        })
    }

    #[pyo3(signature = ())]
    pub fn snapshot_count(&self) -> usize {
        self.inner.snapshot_count()
    }

    #[pyo3(signature = ())]
    pub fn has_delta(&self) -> bool {
        self.inner.has_delta()
    }

    /// Return ``(mark_mid, mark_bid, mark_iv, long_valid, long_raw_iv, long_half_spread,
    /// short_valid, short_raw_iv, short_half_spread)``, or ``None`` when
    /// ``require_exact_snapshot_ts=True`` and no exact non-empty snapshot exists.
    #[pyo3(signature = (
        query_ns,
        same_session_only,
        max_staleness_minutes,
        min_dte,
        max_dte,
        is_call,
        exp_ord,
        long_strike,
        short_strike,
        is_credit_spread,
        spot_price,
        entry_iv,
        short_entry_iv,
        risk_free_rate,
        dividend_yield,
        min_half_spread,
        spread_pct_of_mid,
        use_calendar_time,
        require_exact_snapshot_ts,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn mark_position_at_ns(
        &self,
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        is_call: bool,
        exp_ord: i32,
        long_strike: f64,
        short_strike: Option<f64>,
        is_credit_spread: bool,
        spot_price: f64,
        entry_iv: f64,
        short_entry_iv: Option<f64>,
        risk_free_rate: f64,
        dividend_yield: f64,
        min_half_spread: f64,
        spread_pct_of_mid: f64,
        use_calendar_time: bool,
        require_exact_snapshot_ts: bool,
    ) -> PyResult<Option<(f64, f64, f64, bool, f64, f64, bool, f64, f64)>> {
        self.inner
            .mark_position_at_ns_inner(
                query_ns,
                same_session_only,
                max_staleness_minutes,
                min_dte,
                max_dte,
                is_call,
                exp_ord,
                long_strike,
                short_strike,
                is_credit_spread,
                spot_price,
                entry_iv,
                short_entry_iv,
                risk_free_rate,
                dividend_yield,
                min_half_spread,
                spread_pct_of_mid,
                use_calendar_time,
                require_exact_snapshot_ts,
            )
            .map_err(PyValueError::new_err)
    }

    /// Return ``(has_filtered_contracts, resolved_iv, straddle_1d_mid_or_none)``.
    #[pyo3(signature = (
        query_ns,
        same_session_only,
        max_staleness_minutes,
        min_dte,
        max_dte,
        spot,
        fallback_iv,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn extract_em_inputs_at_ns(
        &self,
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        spot: f64,
        fallback_iv: f64,
    ) -> (bool, f64, Option<f64>) {
        self.inner.extract_em_inputs_at_ns(
            query_ns,
            same_session_only,
            max_staleness_minutes,
            min_dte,
            max_dte,
            spot,
            fallback_iv,
        )
    }

    #[pyo3(signature = (
        query_ns,
        same_session_only,
        max_staleness_minutes,
        min_dte,
        max_dte,
        query_spot,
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
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        query_spot: f64,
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
    ) -> RustGexResult {
        self.inner.compute_gex_at_ns(
            query_ns,
            same_session_only,
            max_staleness_minutes,
            min_dte,
            max_dte,
            query_spot,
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
    }

    #[pyo3(signature = (
        query_ns,
        same_session_only,
        max_staleness_minutes,
        min_dte,
        max_dte,
        query_spot,
    ))]
    pub fn compute_iv_term_ratio_at_ns(
        &self,
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        query_spot: f64,
    ) -> Option<f64> {
        self.inner.compute_iv_term_ratio_at_ns(
            query_ns,
            same_session_only,
            max_staleness_minutes,
            min_dte,
            max_dte,
            query_spot,
        )
    }

    /// Batch exact-timestamp marks over a 1m window, optionally falling back to BS reprice.
    /// Returns ``Vec<(idx, mark_mid, mark_bid_or_ask, mark_iv)>``.
    #[pyo3(signature = (
        close_ns_vec,
        adverse_spots,
        same_session_only,
        max_staleness_minutes,
        min_dte,
        max_dte,
        is_call,
        expiration_ord,
        long_strike,
        short_strike,
        is_credit_spread,
        entry_iv,
        short_entry_iv,
        risk_free_rate,
        dividend_yield,
        min_half_spread,
        spread_pct_of_mid,
        use_calendar_time,
        allow_bs_reprice_fallback,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn mark_position_1m_window_at_ns(
        &self,
        close_ns_vec: Vec<i64>,
        adverse_spots: Vec<f64>,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        is_call: bool,
        expiration_ord: i32,
        long_strike: f64,
        short_strike: Option<f64>,
        is_credit_spread: bool,
        entry_iv: f64,
        short_entry_iv: Option<f64>,
        risk_free_rate: f64,
        dividend_yield: f64,
        min_half_spread: f64,
        spread_pct_of_mid: f64,
        use_calendar_time: bool,
        allow_bs_reprice_fallback: bool,
    ) -> PyResult<Vec<(usize, f64, f64, f64)>> {
        self.inner
            .mark_position_1m_window_at_ns_inner(
                &close_ns_vec,
                &adverse_spots,
                same_session_only,
                max_staleness_minutes,
                min_dte,
                max_dte,
                is_call,
                expiration_ord,
                long_strike,
                short_strike,
                is_credit_spread,
                entry_iv,
                short_entry_iv,
                risk_free_rate,
                dividend_yield,
                min_half_spread,
                spread_pct_of_mid,
                use_calendar_time,
                allow_bs_reprice_fallback,
            )
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (
        query_ns,
        same_session_only,
        max_staleness_minutes,
        min_dte,
        max_dte,
        query_spot,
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
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
        min_dte: i32,
        max_dte: i32,
        query_spot: f64,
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
        self.inner
            .select_contract_at_ns_inner(
                query_ns,
                same_session_only,
                max_staleness_minutes,
                min_dte,
                max_dte,
                query_spot,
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
        query_ns,
        same_session_only,
        max_staleness_minutes,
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
        query_ns: i64,
        same_session_only: bool,
        max_staleness_minutes: Option<f64>,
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
    ) -> Option<(f64, f64, f64)> {
        self.inner.find_runner_lock_short_at_ns(
            query_ns,
            same_session_only,
            max_staleness_minutes,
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dte::{date_ord_from_civil, unix_days_from_civil};

    fn make_test_store() -> RustCsrChainStore {
        // 2024-01-05 10:00:00 EST = 15:00:00 UTC
        let ts = (unix_days_from_civil(2024, 1, 5) * 86_400 + 15 * 3600) * 1_000_000_000;
        let exp1 = date_ord_from_civil(2024, 1, 8) as i32; // Mon (1 trading DTE, 3 cal DTE)
        let exp2 = date_ord_from_civil(2024, 1, 16) as i32; // 7 trading DTE
        let exp_ord = vec![exp1, exp1, exp2];
        let is_call = vec![1u8, 0u8, 1u8];
        let strike = vec![500.0, 500.0, 500.0];
        let bid = vec![2.4, 2.3, 5.0];
        let ask = vec![2.6, 2.5, 5.2];
        let mid = vec![2.5, 2.4, 5.1];
        let iv = vec![0.24, 0.26, 0.20];
        let gamma = vec![0.05, 0.05, 0.02];
        let oi = vec![1000, 1200, 500];
        let sorted = validate_csr_lengths_inner(
            &[ts],
            &[0, 3],
            &[500.0],
            &exp_ord,
            &is_call,
            &strike,
            &bid,
            &ask,
            &mid,
            &iv,
            &gamma,
            &oi,
            None,
            None,
            None,
        )
        .expect("valid");
        RustCsrChainStore {
            inner: Arc::new(CsrChainInner {
                ts_ns: TypedArray::Owned(vec![ts]),
                indptr: TypedArray::Owned(vec![0, 3]),
                snap_spot: TypedArray::Owned(vec![500.0]),
                exp_ord: TypedArray::Owned(exp_ord),
                is_call: TypedArray::Owned(is_call),
                strike: TypedArray::Owned(strike),
                bid: TypedArray::Owned(bid),
                ask: TypedArray::Owned(ask),
                mid: TypedArray::Owned(mid),
                iv: TypedArray::Owned(iv),
                gamma: TypedArray::Owned(gamma),
                open_interest: TypedArray::Owned(oi),
                custom_dte_calendar: None,
                custom_dte_trading: None,
                delta: None,
                exp_strike_sorted: sorted,
            }),
        }
    }

    #[test]
    fn test_store_mark_em_gex_and_iv_term() {
        let store = make_test_store();
        let ts = store.inner.ts_ns.as_slice()[0];
        let exp1 = store.inner.exp_ord.as_slice()[0];

        let (has, em_iv, straddle) =
            store.extract_em_inputs_at_ns(ts, true, None, 0, 14, 500.0, 0.30);
        assert!(has);
        assert!((em_iv - 0.25).abs() < 1e-12);
        assert!((straddle.expect("straddle") - 4.9).abs() < 1e-12);

        let mark = store
            .mark_position_at_ns(
                ts, true, None, 0, 14, true, exp1, 500.0, None, false, 500.0, 0.20, None, 0.045,
                0.0, 0.01, 0.002, true, true,
            )
            .expect("ok")
            .expect("exact hit");
        assert!((mark.0 - 2.5).abs() < 1e-12);
        assert!((mark.1 - 2.4).abs() < 1e-12);
        assert!(mark.3);

        let gex = store.compute_gex_at_ns(
            ts, true, None, 0, 14, 499.0, 0, 7, 1, 1.0, 0.05, 0.5, 0.045, 0.0, 0.5, None, 20.0,
            16.0,
        );
        assert!(!gex.used_vix_proxy);
        assert_eq!(gex.resolved_spot, 500.0);
        assert_eq!(gex.matched_ns, Some(ts));

        let term = store
            .compute_iv_term_ratio_at_ns(ts, true, None, 0, 14, 500.0)
            .expect("term");
        assert!((term - 1.25).abs() < 1e-12);
    }

    #[test]
    fn test_validate_csr_rejects_unsorted_ts_ns() {
        let ts1 = (unix_days_from_civil(2024, 1, 5) * 86_400 + 15 * 3600) * 1_000_000_000;
        let ts2 = ts1 - 1_000_000_000;
        let err = validate_csr_lengths_inner(
            &[ts1, ts2],
            &[0, 0, 0],
            &[500.0, 500.0],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
        )
        .expect_err("unsorted ts_ns must fail");
        assert!(err.contains("CSR ts_ns must be sorted in non-decreasing order"));
    }

    #[test]
    fn test_store_non_finite_and_ulp_stalled_guards() {
        let mut store = make_test_store();
        let ts = store.inner.ts_ns.as_slice()[0];

        // Non-finite snap_spot falls back to valid query_spot.
        for bad_snap in [f64::INFINITY, f64::NAN] {
            Arc::get_mut(&mut store.inner).unwrap().snap_spot = TypedArray::Owned(vec![bad_snap]);
            let gex = store.compute_gex_at_ns(
                ts, true, None, 0, 14, 500.0, 0, 7, 1, 1.0, 0.05, 0.5, 0.045, 0.0, 0.5, None,
                20.0, 16.0,
            );
            assert!(!gex.used_vix_proxy);
            assert_eq!(gex.resolved_spot, 500.0);

            let term = store
                .compute_iv_term_ratio_at_ns(ts, true, None, 0, 14, 500.0)
                .expect("fallback query_spot term");
            assert!((term - 1.25).abs() < 1e-12);

            // Both snap_spot and query_spot non-finite -> VIX proxy / None.
            let gex_bad = store.compute_gex_at_ns(
                ts, true, None, 0, 14, bad_snap, 0, 7, 1, 1.0, 0.05, 0.5, 0.045, 0.0, 0.5,
                Some(25.0), 20.0, 16.0,
            );
            assert!(gex_bad.used_vix_proxy);
            assert_eq!(gex_bad.matched_ns, Some(ts));
            assert_eq!(gex_bad.regime, "NEGATIVE_GEX_PROXY");

            assert!(store
                .compute_iv_term_ratio_at_ns(ts, true, None, 0, 14, bad_snap)
                .is_none());
        }

        // Non-finite gamma_flip_grid_step returns VIX proxy cleanly.
        Arc::get_mut(&mut store.inner).unwrap().snap_spot = TypedArray::Owned(vec![500.0]);
        for bad_step in [f64::INFINITY, f64::NAN, 0.0, -0.5] {
            let gex = store.compute_gex_at_ns(
                ts, true, None, 0, 14, 500.0, 0, 7, 1, 1.0, 0.05, bad_step, 0.045, 0.0, 0.5,
                Some(14.0), 20.0, 16.0,
            );
            assert!(gex.used_vix_proxy);
            assert!(gex.gamma_flip.is_none());
        }

        // ULP-stalled spot = 1e18 with step = 0.5 terminates cleanly.
        Arc::get_mut(&mut store.inner).unwrap().snap_spot = TypedArray::Owned(vec![1e18]);
        let gex_huge = store.compute_gex_at_ns(
            ts, true, None, 0, 14, 1e18, 0, 7, 1, 1.0, 0.05, 0.5, 0.045, 0.0, 0.5, None, 20.0,
            16.0,
        );
        assert!(gex_huge.gamma_flip.is_none());

        let gex_huge_zero_span = store.compute_gex_at_ns(
            ts, true, None, 0, 14, 1e18, 0, 7, 1, 1.0, 0.0, 0.5, 0.045, 0.0, 0.5, None, 20.0,
            16.0,
        );
        assert!(gex_huge_zero_span
            .gamma_flip
            .is_none_or(|v| v.is_finite() && v == 1e18));
    }

    #[test]
    fn test_store_window_selection_and_runner_lock() {
        let mut store = make_test_store();
        let ts = store.inner.ts_ns.as_slice()[0];
        let exp1 = store.inner.exp_ord.as_slice()[0];
        let ts_miss = ts + 60_000_000_000;

        // has_delta false -> select_contract_at_ns errors cleanly
        assert!(!store.has_delta());
        let err = store.select_contract_at_ns(
            ts, true, None, 0, 14, 500.0, true, false, false, false, None, 1, 5, 0.35, 0.55, 100,
            1.0, 0.25, 1.0, 0.25, 0.20, 0.35, 1.0, 5.0, 0.20, 0.10, 0.01, 0.01, 100, 70.0, 25.0,
            None, true, true, None, true, false, 0.45, 0.65, 0.20, 0.40, None, None, None, None,
            None,
        );
        assert!(err.is_err());

        // Populate delta and select long call
        Arc::get_mut(&mut store.inner).unwrap().delta = Some(TypedArray::Owned(vec![0.48, -0.52, 0.50]));
        assert!(store.has_delta());
        let sel = store
            .select_contract_at_ns(
                ts, true, None, 0, 14, 500.0, true, false, false, false, None, 1, 5, 0.35, 0.55,
                100, 1.0, 0.25, 1.0, 0.25, 0.20, 0.35, 1.0, 5.0, 0.20, 0.10, 0.01, 0.01, 100,
                70.0, 25.0, None, true, true, None, true, false, 0.45, 0.65, 0.20, 0.40, None,
                None, None, None, None,
            )
            .expect("sel ok");
        assert!(sel.accepted);
        assert_eq!(sel.structure, "long_option");
        assert_eq!(sel.primary_row_idx, 0);
        assert_eq!(sel.matched_ns, Some(ts));

        // mark_position_1m_window_at_ns: exact hit + BS fallback
        let w = store
            .mark_position_1m_window_at_ns(
                vec![ts, ts_miss],
                vec![500.0, 502.0],
                true,
                None,
                0,
                14,
                true,
                exp1,
                500.0,
                None,
                false,
                0.22,
                None,
                0.045,
                0.0,
                0.01,
                0.002,
                true,
                true,
            )
            .expect("window ok");
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].0, 0);
        assert!((w[0].1 - 2.5).abs() < 1e-12);
        assert_eq!(w[1].0, 1);
        assert!(w[1].1 > 0.0);

        let w_no_fb = store
            .mark_position_1m_window_at_ns(
                vec![ts, ts_miss],
                vec![500.0, 502.0],
                true,
                None,
                0,
                14,
                true,
                exp1,
                500.0,
                None,
                false,
                0.22,
                None,
                0.045,
                0.0,
                0.01,
                0.002,
                true,
                false,
            )
            .expect("window ok");
        assert_eq!(w_no_fb.len(), 1);

        // find_runner_lock_short_at_ns
        let rl = store
            .find_runner_lock_short_at_ns(
                ts, true, None, 0, 14, exp1, true, 495.0, 1.5, 2.0, 10.0, 100, 1.0, 0.25,
            )
            .expect("rl hit");
        assert_eq!(rl.0, 500.0);
        assert!((rl.1 - 2.4).abs() < 1e-12);
        assert!((rl.2 - 0.24).abs() < 1e-12);

        // reject_credit_iv_below_min short-circuits even without delta
        Arc::get_mut(&mut store.inner).unwrap().delta = None;
        let rej = store
            .select_contract_at_ns(
                ts, true, None, 0, 14, 500.0, true, false, false, true, None, 1, 5, 0.35, 0.55,
                100, 1.0, 0.25, 1.0, 0.25, 0.20, 0.35, 1.0, 5.0, 0.20, 0.10, 0.01, 0.01, 100,
                70.0, 25.0, None, true, true, None, true, false, 0.45, 0.65, 0.20, 0.40, None,
                None, None, None, None,
            )
            .expect("ok");
        assert!(!rej.accepted);
        assert_eq!(rej.reject_reason, "CREDIT_IV_BELOW_MIN");
    }
}
