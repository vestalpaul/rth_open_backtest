//! Zero-copy 5m causal feature extraction and session liquidity pre-indexing kernels.

use std::collections::{BTreeMap, HashMap, VecDeque};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use pyo3::IntoPyObject;

use crate::calendar::et_ord_time_to_utc_ns;
use crate::dte::utc_ns_to_et;
use crate::npy_mmap::load_py_buffer;

const RTH_START_SEC: i32 = 9 * 3600 + 30 * 60;
const RTH_END_SEC: i32 = 16 * 3600;
const ORB_END_SEC: i32 = 9 * 3600 + 45 * 60;
const IB_END_SEC: i32 = 10 * 3600 + 30 * 60;

pub type SessionLiquidityTuple = (
    i32,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    f64,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    i8,
);

fn check_same_len(expected: usize, got: usize, name: &str) -> PyResult<()> {
    if got != expected {
        return Err(PyValueError::new_err(format!(
            "Buffer '{name}' length mismatch: got {got}, expected {expected}"
        )));
    }
    Ok(())
}

pub(crate) fn extract_et_bar_fields_impl(ts_ns: &[i64]) -> (Vec<i32>, Vec<i32>, Vec<u8>) {
    let n = ts_ns.len();
    let mut date_ords = Vec::with_capacity(n);
    let mut sec_of_day = Vec::with_capacity(n);
    let mut is_rth = Vec::with_capacity(n);
    for &ts in ts_ns {
        let et = utc_ns_to_et(ts);
        let sec = (et.hour * 3600 + et.minute * 60 + et.second) as i32;
        date_ords.push(et.date_ord);
        sec_of_day.push(sec);
        is_rth.push(u8::from((RTH_START_SEC..RTH_END_SEC).contains(&sec)));
    }
    (date_ords, sec_of_day, is_rth)
}

#[pyfunction]
pub fn extract_et_bar_fields(ts_ns_buf: &Bound<'_, PyAny>) -> PyResult<(Vec<i32>, Vec<i32>, Vec<u8>)> {
    let ts = load_py_buffer::<i64>(ts_ns_buf, "ts_ns")?;
    Ok(extract_et_bar_fields_impl(ts.as_slice()))
}

pub(crate) fn compute_intraday_vwap_bands_impl(
    ts_ns: &[i64],
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    vols: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = ts_ns.len();
    let mut vwap = vec![f64::NAN; n];
    let mut sigma = vec![f64::NAN; n];
    let mut p1 = vec![f64::NAN; n];
    let mut m1 = vec![f64::NAN; n];
    let mut p2 = vec![f64::NAN; n];
    let mut m2 = vec![f64::NAN; n];

    let mut cur_date: Option<i32> = None;
    let mut cum_pv = 0.0;
    let mut cum_p2v = 0.0;
    let mut cum_v = 0.0;

    for i in 0..n {
        let et = utc_ns_to_et(ts_ns[i]);
        let sec = (et.hour * 3600 + et.minute * 60 + et.second) as i32;
        if cur_date != Some(et.date_ord) {
            cur_date = Some(et.date_ord);
            cum_pv = 0.0;
            cum_p2v = 0.0;
            cum_v = 0.0;
        }
        if !(RTH_START_SEC..RTH_END_SEC).contains(&sec) {
            continue;
        }
        let v_i = if vols[i].is_finite() {
            0.0_f64.max(vols[i])
        } else {
            0.0
        };
        let tp_i = (highs[i] + lows[i] + closes[i]) / 3.0;
        cum_pv += tp_i * v_i;
        cum_p2v += (tp_i * tp_i) * v_i;
        cum_v += v_i;
        if cum_v > 0.0 {
            let v_val = cum_pv / cum_v;
            let var_val = 0.0_f64.max((cum_p2v / cum_v) - (v_val * v_val));
            let s_val = var_val.sqrt();
            vwap[i] = v_val;
            sigma[i] = s_val;
            p1[i] = v_val + s_val;
            m1[i] = v_val - s_val;
            p2[i] = v_val + 2.0 * s_val;
            m2[i] = v_val - 2.0 * s_val;
        }
    }
    (vwap, sigma, p1, m1, p2, m2)
}

#[pyfunction]
pub fn compute_intraday_vwap_bands_fast(
    ts_ns_buf: &Bound<'_, PyAny>,
    highs_buf: &Bound<'_, PyAny>,
    lows_buf: &Bound<'_, PyAny>,
    closes_buf: &Bound<'_, PyAny>,
    vols_buf: &Bound<'_, PyAny>,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    let ts = load_py_buffer::<i64>(ts_ns_buf, "ts_ns")?;
    let highs = load_py_buffer::<f64>(highs_buf, "highs")?;
    let lows = load_py_buffer::<f64>(lows_buf, "lows")?;
    let closes = load_py_buffer::<f64>(closes_buf, "closes")?;
    let vols = load_py_buffer::<f64>(vols_buf, "vols")?;
    let n = ts.len();
    check_same_len(n, highs.len(), "highs")?;
    check_same_len(n, lows.len(), "lows")?;
    check_same_len(n, closes.len(), "closes")?;
    check_same_len(n, vols.len(), "vols")?;
    Ok(compute_intraday_vwap_bands_impl(
        ts.as_slice(),
        highs.as_slice(),
        lows.as_slice(),
        closes.as_slice(),
        vols.as_slice(),
    ))
}

pub(crate) fn compute_vix_intraday_vwap_impl(
    ts_ns: &[i64],
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    vols: &[f64],
    has_positive_volume: bool,
) -> (Vec<f64>, bool) {
    let n = ts_ns.len();
    if n == 0 {
        return (Vec::new(), false);
    }
    let mut out = vec![f64::NAN; n];
    let mut cur_date: Option<i32> = None;

    if has_positive_volume {
        let mut cum_pv = 0.0;
        let mut cum_v = 0.0;
        for i in 0..n {
            let et = utc_ns_to_et(ts_ns[i]);
            let sec = (et.hour * 3600 + et.minute * 60 + et.second) as i32;
            if cur_date != Some(et.date_ord) {
                cur_date = Some(et.date_ord);
                cum_pv = 0.0;
                cum_v = 0.0;
            }
            if !(RTH_START_SEC..RTH_END_SEC).contains(&sec) {
                continue;
            }
            let v_i = if vols[i].is_finite() {
                0.0_f64.max(vols[i])
            } else {
                0.0
            };
            let tp_i = (highs[i] + lows[i] + closes[i]) / 3.0;
            cum_pv += tp_i * v_i;
            cum_v += v_i;
            if cum_v > 0.0 {
                out[i] = cum_pv / cum_v;
            }
        }
        (out, true)
    } else {
        let mut cum_p = 0.0;
        let mut count = 0usize;
        for i in 0..n {
            let et = utc_ns_to_et(ts_ns[i]);
            let sec = (et.hour * 3600 + et.minute * 60 + et.second) as i32;
            if cur_date != Some(et.date_ord) {
                cur_date = Some(et.date_ord);
                cum_p = 0.0;
                count = 0;
            }
            if !(RTH_START_SEC..RTH_END_SEC).contains(&sec) {
                continue;
            }
            let tp_i = (highs[i] + lows[i] + closes[i]) / 3.0;
            cum_p += tp_i;
            count += 1;
            out[i] = cum_p / (count as f64);
        }
        (out, false)
    }
}

#[pyfunction]
pub fn compute_vix_intraday_vwap_fast(
    ts_ns_buf: &Bound<'_, PyAny>,
    highs_buf: &Bound<'_, PyAny>,
    lows_buf: &Bound<'_, PyAny>,
    closes_buf: &Bound<'_, PyAny>,
    vols_buf: &Bound<'_, PyAny>,
    has_positive_volume: bool,
) -> PyResult<(Vec<f64>, bool)> {
    let ts = load_py_buffer::<i64>(ts_ns_buf, "ts_ns")?;
    let highs = load_py_buffer::<f64>(highs_buf, "highs")?;
    let lows = load_py_buffer::<f64>(lows_buf, "lows")?;
    let closes = load_py_buffer::<f64>(closes_buf, "closes")?;
    let vols = load_py_buffer::<f64>(vols_buf, "vols")?;
    let n = ts.len();
    check_same_len(n, highs.len(), "highs")?;
    check_same_len(n, lows.len(), "lows")?;
    check_same_len(n, closes.len(), "closes")?;
    check_same_len(n, vols.len(), "vols")?;
    Ok(compute_vix_intraday_vwap_impl(
        ts.as_slice(),
        highs.as_slice(),
        lows.as_slice(),
        closes.as_slice(),
        vols.as_slice(),
        has_positive_volume,
    ))
}

pub(crate) fn compute_rvol_5m_impl(
    ts_ns: &[i64],
    vols: &[f64],
    lookback_sessions: usize,
    min_periods: usize,
    mut epoch_reset_ords: Vec<i32>,
) -> Vec<f64> {
    let n = ts_ns.len();
    if n == 0 {
        return Vec::new();
    }
    epoch_reset_ords.sort_unstable();
    epoch_reset_ords.dedup();
    let has_epochs = !epoch_reset_ords.is_empty();

    let mut out = vec![f64::NAN; n];
    let mut windows: HashMap<(usize, i32), VecDeque<f64>> = HashMap::new();

    for i in 0..n {
        let et = utc_ns_to_et(ts_ns[i]);
        let epoch_idx = if has_epochs {
            epoch_reset_ords.partition_point(|&r| r <= et.date_ord)
        } else {
            0
        };
        let hhmm = (et.hour * 60 + et.minute) as i32;
        let win = windows
            .entry((epoch_idx, hhmm))
            .or_insert_with(|| VecDeque::with_capacity(lookback_sessions));

        // Direct window sum over shifted prior observations (zero running-sum drift).
        let mut sum = 0.0;
        let mut valid_count = 0usize;
        for &w_v in win.iter() {
            if !w_v.is_nan() {
                sum += w_v;
                valid_count += 1;
            }
        }
        if valid_count > 0 && valid_count >= min_periods {
            let base = sum / (valid_count as f64);
            if base > 0.0 && base.is_finite() {
                out[i] = vols[i] / base;
            }
        }

        win.push_back(vols[i]);
        if win.len() > lookback_sessions {
            win.pop_front();
        }
    }
    out
}

#[pyfunction]
pub fn compute_rvol_5m_fast(
    ts_ns_buf: &Bound<'_, PyAny>,
    vols_buf: &Bound<'_, PyAny>,
    lookback_sessions: usize,
    min_periods: usize,
    epoch_reset_ords: Vec<i32>,
) -> PyResult<Vec<f64>> {
    if lookback_sessions < 1 {
        return Err(PyValueError::new_err(format!(
            "lookback_sessions must be >= 1, got {lookback_sessions}"
        )));
    }
    let ts = load_py_buffer::<i64>(ts_ns_buf, "ts_ns")?;
    let vols = load_py_buffer::<f64>(vols_buf, "vols")?;
    check_same_len(ts.len(), vols.len(), "vols")?;
    Ok(compute_rvol_5m_impl(
        ts.as_slice(),
        vols.as_slice(),
        lookback_sessions,
        min_periods,
        epoch_reset_ords,
    ))
}

pub(crate) fn compute_causal_vpa_5m_impl(
    ts_ns: &[i64],
    opens: &[f64],
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    rvol: &[f64],
    spread_lookback_bars: usize,
    spread_min_periods: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = ts_ns.len();
    let mut spread_ratio = vec![f64::NAN; n];
    let mut clv = vec![f64::NAN; n];
    let mut upper_wick = vec![f64::NAN; n];
    let mut lower_wick = vec![f64::NAN; n];
    let mut prev_rvol = vec![f64::NAN; n];
    let mut prev2_rvol = vec![f64::NAN; n];
    if n == 0 {
        return (spread_ratio, clv, upper_wick, lower_wick, prev_rvol, prev2_rvol);
    }

    let mut date_ords = Vec::with_capacity(n);
    let mut is_rth = Vec::with_capacity(n);
    let mut spread_arr = vec![f64::NAN; n];

    let mut spread_window: VecDeque<f64> = VecDeque::with_capacity(spread_lookback_bars);
    let mut valid_buf: Vec<f64> = Vec::with_capacity(spread_lookback_bars);

    for i in 0..n {
        let et = utc_ns_to_et(ts_ns[i]);
        let sec = (et.hour * 3600 + et.minute * 60 + et.second) as i32;
        let rth = (RTH_START_SEC..RTH_END_SEC).contains(&sec);
        date_ords.push(et.date_ord);
        is_rth.push(rth);

        if !rth {
            continue;
        }
        let op = opens[i];
        let hi = highs[i];
        let lo = lows[i];
        let cl = closes[i];
        if hi.is_finite() && lo.is_finite() && hi >= lo {
            spread_arr[i] = 0.0_f64.max(hi - lo);
        }
        if op.is_finite() && hi.is_finite() && lo.is_finite() && cl.is_finite() {
            let rng = hi - lo;
            if rng >= 0.0 {
                if rng > 1e-9 {
                    clv[i] = ((cl - lo) / rng).clamp(0.0, 1.0);
                    upper_wick[i] = ((hi - op.max(cl)) / rng).clamp(0.0, 1.0);
                    lower_wick[i] = ((op.min(cl) - lo) / rng).clamp(0.0, 1.0);
                } else {
                    clv[i] = 0.5;
                    upper_wick[i] = 0.0;
                    lower_wick[i] = 0.0;
                }
            }
        }

        // Shift(1) rolling median over prior RTH bars (preserving NaN slots in window).
        valid_buf.clear();
        for &sv in &spread_window {
            if !sv.is_nan() {
                valid_buf.push(sv);
            }
        }
        if valid_buf.len() >= spread_min_periods {
            valid_buf.sort_by(f64::total_cmp);
            let m = valid_buf.len();
            let base_v = if m % 2 == 1 {
                valid_buf[m / 2]
            } else {
                0.5 * (valid_buf[m / 2 - 1] + valid_buf[m / 2])
            };
            let sp_v = spread_arr[i];
            if base_v.is_finite() && base_v > 1e-9 && sp_v.is_finite() {
                spread_ratio[i] = sp_v / base_v;
            }
        }
        spread_window.push_back(spread_arr[i]);
        if spread_window.len() > spread_lookback_bars {
            spread_window.pop_front();
        }
    }

    for i in 0..n {
        if !is_rth[i] {
            continue;
        }
        if i >= 1 && is_rth[i - 1] && date_ords[i - 1] == date_ords[i] && rvol[i - 1].is_finite() {
            prev_rvol[i] = rvol[i - 1];
        }
        if i >= 2 && is_rth[i - 2] && date_ords[i - 2] == date_ords[i] && rvol[i - 2].is_finite() {
            prev2_rvol[i] = rvol[i - 2];
        }
    }

    (spread_ratio, clv, upper_wick, lower_wick, prev_rvol, prev2_rvol)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn compute_causal_vpa_5m_fast(
    ts_ns_buf: &Bound<'_, PyAny>,
    opens_buf: &Bound<'_, PyAny>,
    highs_buf: &Bound<'_, PyAny>,
    lows_buf: &Bound<'_, PyAny>,
    closes_buf: &Bound<'_, PyAny>,
    rvol_buf: &Bound<'_, PyAny>,
    spread_lookback_bars: usize,
    spread_min_periods: usize,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    if spread_lookback_bars < 1 {
        return Err(PyValueError::new_err(format!(
            "spread_lookback_bars must be >= 1, got {spread_lookback_bars}"
        )));
    }
    if spread_min_periods < 1 || spread_min_periods > spread_lookback_bars {
        return Err(PyValueError::new_err(format!(
            "spread_min_periods must be in [1, spread_lookback_bars], got {spread_min_periods}"
        )));
    }
    let ts = load_py_buffer::<i64>(ts_ns_buf, "ts_ns")?;
    let opens = load_py_buffer::<f64>(opens_buf, "opens")?;
    let highs = load_py_buffer::<f64>(highs_buf, "highs")?;
    let lows = load_py_buffer::<f64>(lows_buf, "lows")?;
    let closes = load_py_buffer::<f64>(closes_buf, "closes")?;
    let rvol = load_py_buffer::<f64>(rvol_buf, "rvol")?;
    let n = ts.len();
    check_same_len(n, opens.len(), "opens")?;
    check_same_len(n, highs.len(), "highs")?;
    check_same_len(n, lows.len(), "lows")?;
    check_same_len(n, closes.len(), "closes")?;
    check_same_len(n, rvol.len(), "rvol")?;
    Ok(compute_causal_vpa_5m_impl(
        ts.as_slice(),
        opens.as_slice(),
        highs.as_slice(),
        lows.as_slice(),
        closes.as_slice(),
        rvol.as_slice(),
        spread_lookback_bars,
        spread_min_periods,
    ))
}

pub(crate) fn compute_anchored_vwap_impl(
    ts_ns: &[i64],
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    vols: &[f64],
    anchor_ord: i32,
) -> Vec<f64> {
    let n = ts_ns.len();
    let mut out = vec![f64::NAN; n];
    let mut cum_pv = 0.0;
    let mut cum_v = 0.0;

    for i in 0..n {
        let d_i = utc_ns_to_et(ts_ns[i]).date_ord;
        if d_i < anchor_ord {
            continue;
        }
        let v_i = if vols[i].is_finite() {
            0.0_f64.max(vols[i])
        } else {
            0.0
        };
        let tp_i = (highs[i] + lows[i] + closes[i]) / 3.0;
        cum_pv += tp_i * v_i;
        cum_v += v_i;
        out[i] = if cum_v > 0.0 { cum_pv / cum_v } else { tp_i };
    }
    out
}

#[pyfunction]
pub fn compute_anchored_vwap_fast(
    ts_ns_buf: &Bound<'_, PyAny>,
    highs_buf: &Bound<'_, PyAny>,
    lows_buf: &Bound<'_, PyAny>,
    closes_buf: &Bound<'_, PyAny>,
    vols_buf: &Bound<'_, PyAny>,
    anchor_ord: i32,
) -> PyResult<Vec<f64>> {
    let ts = load_py_buffer::<i64>(ts_ns_buf, "ts_ns")?;
    let highs = load_py_buffer::<f64>(highs_buf, "highs")?;
    let lows = load_py_buffer::<f64>(lows_buf, "lows")?;
    let closes = load_py_buffer::<f64>(closes_buf, "closes")?;
    let vols = load_py_buffer::<f64>(vols_buf, "vols")?;
    let n = ts.len();
    check_same_len(n, highs.len(), "highs")?;
    check_same_len(n, lows.len(), "lows")?;
    check_same_len(n, closes.len(), "closes")?;
    check_same_len(n, vols.len(), "vols")?;
    Ok(compute_anchored_vwap_impl(
        ts.as_slice(),
        highs.as_slice(),
        lows.as_slice(),
        closes.as_slice(),
        vols.as_slice(),
        anchor_ord,
    ))
}

pub(crate) fn compute_rolling_multi_anchor_avwaps_impl(
    ts_ns: &[i64],
    opens: &[f64],
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    vols: &[f64],
    lookback_sessions: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = ts_ns.len();
    let mut avwap_a = vec![f64::NAN; n];
    let mut avwap_b = vec![f64::NAN; n];
    let mut avwap_c = vec![f64::NAN; n];
    let mut climax_b_px = vec![f64::NAN; n];
    if n == 0 {
        return (avwap_a, avwap_b, avwap_c, climax_b_px);
    }

    let mut tp = Vec::with_capacity(n);
    let mut prefix_pv = vec![0.0_f64; n + 1];
    let mut prefix_v = vec![0.0_f64; n + 1];
    let mut dates = Vec::with_capacity(n);

    for i in 0..n {
        let tp_i = (highs[i] + lows[i] + closes[i]) / 3.0;
        let clean_v = if vols[i].is_finite() && vols[i] > 0.0 {
            vols[i]
        } else {
            0.0
        };
        tp.push(tp_i);
        prefix_pv[i + 1] = prefix_pv[i] + tp_i * clean_v;
        prefix_v[i + 1] = prefix_v[i] + clean_v;
        dates.push(utc_ns_to_et(ts_ns[i]).date_ord);
    }

    let mut sess_starts: Vec<usize> = Vec::new();
    let mut sess_ends: Vec<usize> = Vec::new();
    let mut daily_highs: Vec<f64> = Vec::new();
    let mut daily_lows: Vec<f64> = Vec::new();

    let mut run_start = 0usize;
    for i in 1..=n {
        if i == n || dates[i] != dates[run_start] {
            sess_starts.push(run_start);
            sess_ends.push(i);
            let mut dh = highs[run_start];
            let mut dl = lows[run_start];
            for j in (run_start + 1)..i {
                if highs[j].is_nan() || highs[j] > dh {
                    dh = highs[j];
                }
                if lows[j].is_nan() || lows[j] < dl {
                    dl = lows[j];
                }
            }
            daily_highs.push(dh);
            daily_lows.push(dl);
            run_start = i;
        }
    }

    for k in 0..sess_starts.len() {
        let s_k = sess_starts[k];
        let e_k = sess_ends[k];
        let (idx_a, idx_b, idx_c, climax_px) = if k == 0 {
            (0usize, 0usize, 0usize, opens[s_k])
        } else {
            let w_start = k.saturating_sub(lookback_sessions);
            let mut a = w_start;
            let mut best_high = daily_highs[w_start];
            for (j, &dh) in daily_highs.iter().enumerate().take(k).skip(w_start + 1) {
                if dh > best_high {
                    best_high = dh;
                    a = j;
                }
            }
            let mut b = w_start;
            let mut best_low = daily_lows[w_start];
            for (j, &dl) in daily_lows.iter().enumerate().take(k).skip(w_start + 1) {
                if dl <= best_low {
                    best_low = dl;
                    b = j;
                }
            }
            let c_px = daily_lows[b];
            let c = if b + 1 < k {
                let mut ci = b + 1;
                let mut best_c = daily_highs[ci];
                for (j, &dh) in daily_highs.iter().enumerate().take(k).skip(b + 2) {
                    if dh > best_c {
                        best_c = dh;
                        ci = j;
                    }
                }
                ci
            } else {
                a
            };
            (a, b, c, c_px)
        };

        let anc_a = sess_starts[idx_a];
        let anc_b = sess_starts[idx_b];
        let anc_c = sess_starts[idx_c];
        for i in s_k..e_k {
            let pv_a = prefix_pv[i + 1] - prefix_pv[anc_a];
            let vv_a = prefix_v[i + 1] - prefix_v[anc_a];
            avwap_a[i] = if vv_a > 0.0 { pv_a / vv_a } else { tp[i] };

            let pv_b = prefix_pv[i + 1] - prefix_pv[anc_b];
            let vv_b = prefix_v[i + 1] - prefix_v[anc_b];
            avwap_b[i] = if vv_b > 0.0 { pv_b / vv_b } else { tp[i] };

            let pv_c = prefix_pv[i + 1] - prefix_pv[anc_c];
            let vv_c = prefix_v[i + 1] - prefix_v[anc_c];
            avwap_c[i] = if vv_c > 0.0 { pv_c / vv_c } else { tp[i] };

            climax_b_px[i] = climax_px;
        }
    }

    (avwap_a, avwap_b, avwap_c, climax_b_px)
}

#[pyfunction]
pub fn compute_rolling_multi_anchor_avwaps_fast(
    ts_ns_buf: &Bound<'_, PyAny>,
    opens_buf: &Bound<'_, PyAny>,
    highs_buf: &Bound<'_, PyAny>,
    lows_buf: &Bound<'_, PyAny>,
    closes_buf: &Bound<'_, PyAny>,
    vols_buf: &Bound<'_, PyAny>,
    lookback_sessions: usize,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    if lookback_sessions < 1 {
        return Err(PyValueError::new_err(format!(
            "lookback_sessions must be >= 1, got {lookback_sessions}"
        )));
    }
    let ts = load_py_buffer::<i64>(ts_ns_buf, "ts_ns")?;
    let opens = load_py_buffer::<f64>(opens_buf, "opens")?;
    let highs = load_py_buffer::<f64>(highs_buf, "highs")?;
    let lows = load_py_buffer::<f64>(lows_buf, "lows")?;
    let closes = load_py_buffer::<f64>(closes_buf, "closes")?;
    let vols = load_py_buffer::<f64>(vols_buf, "vols")?;
    let n = ts.len();
    check_same_len(n, opens.len(), "opens")?;
    check_same_len(n, highs.len(), "highs")?;
    check_same_len(n, lows.len(), "lows")?;
    check_same_len(n, closes.len(), "closes")?;
    check_same_len(n, vols.len(), "vols")?;
    Ok(compute_rolling_multi_anchor_avwaps_impl(
        ts.as_slice(),
        opens.as_slice(),
        highs.as_slice(),
        lows.as_slice(),
        closes.as_slice(),
        vols.as_slice(),
        lookback_sessions,
    ))
}

struct SessionAgg {
    date_ord: i32,
    rth_open: f64,
    rth_high: f64,
    rth_low: f64,
    rth_close: f64,
    orb: Option<(f64, f64)>,
    ib: Option<(f64, f64)>,
}

#[inline]
fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b > a {
        b
    } else {
        a
    }
}

#[inline]
fn nan_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b < a {
        b
    } else {
        a
    }
}

pub(crate) fn preindex_session_liquidity_impl(
    ts_ns: &[i64],
    opens: &[f64],
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    gap_min_pct: f64,
) -> Vec<SessionLiquidityTuple> {
    let n = ts_ns.len();
    if n == 0 {
        return Vec::new();
    }

    let mut sessions: Vec<SessionAgg> = Vec::new();
    let mut sess_idx_map: HashMap<i32, usize> = HashMap::new();

    for i in 0..n {
        let et = utc_ns_to_et(ts_ns[i]);
        let sec = (et.hour * 3600 + et.minute * 60 + et.second) as i32;
        if !(RTH_START_SEC..RTH_END_SEC).contains(&sec) {
            continue;
        }
        let d_i = et.date_ord;
        let op = opens[i];
        let hi = highs[i];
        let lo = lows[i];
        let cl = closes[i];

        let agg = if let Some(&idx) = sess_idx_map.get(&d_i) {
            let a = &mut sessions[idx];
            a.rth_high = nan_max(a.rth_high, hi);
            a.rth_low = nan_min(a.rth_low, lo);
            a.rth_close = cl;
            a
        } else {
            let idx = sessions.len();
            sess_idx_map.insert(d_i, idx);
            sessions.push(SessionAgg {
                date_ord: d_i,
                rth_open: op,
                rth_high: hi,
                rth_low: lo,
                rth_close: cl,
                orb: None,
                ib: None,
            });
            &mut sessions[idx]
        };

        if sec < ORB_END_SEC {
            agg.orb = Some(match agg.orb {
                Some((oh, ol)) => (nan_max(oh, hi), nan_min(ol, lo)),
                None => (hi, lo),
            });
        }
        if sec < IB_END_SEC {
            agg.ib = Some(match agg.ib {
                Some((ih, il)) => (nan_max(ih, hi), nan_min(il, lo)),
                None => (hi, lo),
            });
        }
    }

    let mut out = Vec::with_capacity(sessions.len());
    for k in 0..sessions.len() {
        let cur = &sessions[k];
        let d_cur = cur.date_ord;
        let (prior_ord, pdh, pdl, pdc) = if k > 0 {
            let p = &sessions[k - 1];
            (Some(p.date_ord), Some(p.rth_high), Some(p.rth_low), Some(p.rth_close))
        } else {
            (None, None, None, None)
        };

        let overnight_start_ord = prior_ord.unwrap_or(d_cur - 1);
        let on_start_ns = et_ord_time_to_utc_ns(overnight_start_ord, 18, 0, 0);
        let on_end_ns = et_ord_time_to_utc_ns(d_cur, 9, 29, 59);
        let on_lo_i = ts_ns.partition_point(|&t| t < on_start_ns);
        let on_hi_i = ts_ns.partition_point(|&t| t <= on_end_ns);
        let (onh, onl) = if on_lo_i < on_hi_i {
            let mut mx = highs[on_lo_i];
            let mut mn = lows[on_lo_i];
            for j in (on_lo_i + 1)..on_hi_i {
                mx = nan_max(mx, highs[j]);
                mn = nan_min(mn, lows[j]);
            }
            (Some(mx), Some(mn))
        } else {
            (None, None)
        };

        let (orh_15, orl_15, or_mid) = match cur.orb {
            Some((oh, ol)) => (Some(oh), Some(ol), Some(0.5 * (oh + ol))),
            None => (None, None, None),
        };
        let (ibh_60, ibl_60) = match cur.ib {
            Some((ih, il)) => (Some(ih), Some(il)),
            None => (None, None),
        };

        let sess_open = cur.rth_open;
        let mut gap_low: Option<f64> = None;
        let mut gap_high: Option<f64> = None;
        let mut gap_pct: Option<f64> = None;
        let mut gap_dir_code: i8 = 0;
        if let Some(pdc_v) = pdc {
            if pdc_v > 0.0 {
                let g_pct = (sess_open - pdc_v) / pdc_v;
                if g_pct.abs() >= gap_min_pct {
                    gap_dir_code = if g_pct > 0.0 { 1 } else { -1 };
                    gap_pct = Some(g_pct);
                    gap_low = Some(pdc_v.min(sess_open));
                    gap_high = Some(pdc_v.max(sess_open));
                }
            }
        }

        out.push((
            d_cur,
            pdh,
            pdl,
            pdc,
            onh,
            onl,
            orh_15,
            orl_15,
            or_mid,
            ibh_60,
            ibl_60,
            sess_open,
            gap_low,
            gap_high,
            gap_pct,
            gap_dir_code,
        ));
    }
    out
}

#[pyfunction]
pub fn preindex_session_liquidity_fast(
    py: Python<'_>,
    ts_ns_buf: &Bound<'_, PyAny>,
    opens_buf: &Bound<'_, PyAny>,
    highs_buf: &Bound<'_, PyAny>,
    lows_buf: &Bound<'_, PyAny>,
    closes_buf: &Bound<'_, PyAny>,
    gap_min_pct: f64,
) -> PyResult<Vec<Py<PyTuple>>> {
    let ts = load_py_buffer::<i64>(ts_ns_buf, "ts_ns")?;
    let opens = load_py_buffer::<f64>(opens_buf, "opens")?;
    let highs = load_py_buffer::<f64>(highs_buf, "highs")?;
    let lows = load_py_buffer::<f64>(lows_buf, "lows")?;
    let closes = load_py_buffer::<f64>(closes_buf, "closes")?;
    let n = ts.len();
    check_same_len(n, opens.len(), "opens")?;
    check_same_len(n, highs.len(), "highs")?;
    check_same_len(n, lows.len(), "lows")?;
    check_same_len(n, closes.len(), "closes")?;
    let rows = preindex_session_liquidity_impl(
        ts.as_slice(),
        opens.as_slice(),
        highs.as_slice(),
        lows.as_slice(),
        closes.as_slice(),
        gap_min_pct,
    );
    let mut out = Vec::with_capacity(rows.len());
    for (
        d_cur,
        pdh,
        pdl,
        pdc,
        onh,
        onl,
        orh_15,
        orl_15,
        or_mid,
        ibh_60,
        ibl_60,
        sess_open,
        gap_low,
        gap_high,
        gap_pct,
        gap_dir_code,
    ) in rows
    {
        let items = [
            d_cur.into_pyobject(py)?.into_any(),
            pdh.into_pyobject(py)?.into_any(),
            pdl.into_pyobject(py)?.into_any(),
            pdc.into_pyobject(py)?.into_any(),
            onh.into_pyobject(py)?.into_any(),
            onl.into_pyobject(py)?.into_any(),
            orh_15.into_pyobject(py)?.into_any(),
            orl_15.into_pyobject(py)?.into_any(),
            or_mid.into_pyobject(py)?.into_any(),
            ibh_60.into_pyobject(py)?.into_any(),
            ibl_60.into_pyobject(py)?.into_any(),
            sess_open.into_pyobject(py)?.into_any(),
            gap_low.into_pyobject(py)?.into_any(),
            gap_high.into_pyobject(py)?.into_any(),
            gap_pct.into_pyobject(py)?.into_any(),
            gap_dir_code.into_pyobject(py)?.into_any(),
        ];
        out.push(PyTuple::new(py, items)?.unbind());
    }
    Ok(out)
}

#[inline]
fn rolling_mean_skipna(slice: &[f64], min_periods: usize) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for &v in slice {
        if !v.is_nan() {
            sum += v;
            count += 1;
        }
    }
    if count >= min_periods && count > 0 {
        sum / (count as f64)
    } else {
        f64::NAN
    }
}

#[inline]
fn rolling_var_ddof1_skipna(slice: &[f64], min_periods: usize) -> (usize, f64) {
    let mut sum = 0.0;
    let mut count = 0usize;
    for &v in slice {
        if !v.is_nan() {
            sum += v;
            count += 1;
        }
    }
    if count < min_periods || count < 2 {
        return (count, f64::NAN);
    }
    let mean = sum / (count as f64);
    let mut sq = 0.0;
    for &v in slice {
        if !v.is_nan() {
            let d = v - mean;
            sq += d * d;
        }
    }
    let var = (sq / ((count - 1) as f64)).max(0.0);
    (count, var)
}

pub(crate) fn compute_causal_daily_hv_impl(
    ts_ns: &[i64],
    opens: &[f64],
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    window: usize,
    min_periods: usize,
    annualization_days: i64,
    min_vol: f64,
    max_vol: f64,
) -> (Vec<i32>, Vec<f64>) {
    let n = ts_ns.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let is_sorted = ts_ns.windows(2).all(|w| w[0] <= w[1]);
    let mut order: Vec<usize> = Vec::new();
    if !is_sorted {
        order = (0..n).collect();
        order.sort_by_key(|&idx| ts_ns[idx]);
    }

    struct DailyOhlcAgg {
        open: f64,
        high: f64,
        low: f64,
        close: f64,
    }

    let mut daily_map: BTreeMap<i32, DailyOhlcAgg> = BTreeMap::new();
    for pos in 0..n {
        let idx = if is_sorted { pos } else { order[pos] };
        let date_ord = utc_ns_to_et(ts_ns[idx]).date_ord;
        let op = opens[idx];
        let hi = highs[idx];
        let lo = lows[idx];
        let cl = closes[idx];

        let entry = daily_map.entry(date_ord).or_insert(DailyOhlcAgg {
            open: f64::NAN,
            high: f64::NAN,
            low: f64::NAN,
            close: f64::NAN,
        });
        if entry.open.is_nan() && !op.is_nan() {
            entry.open = op;
        }
        if !hi.is_nan() && (entry.high.is_nan() || hi > entry.high) {
            entry.high = hi;
        }
        if !lo.is_nan() && (entry.low.is_nan() || lo < entry.low) {
            entry.low = lo;
        }
        if !cl.is_nan() {
            entry.close = cl;
        }
    }

    let mut sess_ords: Vec<i32> = Vec::with_capacity(daily_map.len());
    let mut d_open: Vec<f64> = Vec::with_capacity(daily_map.len());
    let mut d_high: Vec<f64> = Vec::with_capacity(daily_map.len());
    let mut d_low: Vec<f64> = Vec::with_capacity(daily_map.len());
    let mut d_close: Vec<f64> = Vec::with_capacity(daily_map.len());

    for (ord, agg) in daily_map {
        if agg.open.is_finite()
            && agg.open > 0.0
            && agg.high.is_finite()
            && agg.high > 0.0
            && agg.low.is_finite()
            && agg.low > 0.0
            && agg.close.is_finite()
            && agg.close > 0.0
        {
            sess_ords.push(ord);
            d_open.push(agg.open);
            d_high.push(agg.high);
            d_low.push(agg.low);
            d_close.push(agg.close);
        }
    }

    let m = sess_ords.len();
    if m == 0 {
        return (Vec::new(), Vec::new());
    }

    let eff_min = window.min(min_periods).max(2);
    let mut log_o = vec![f64::NAN; m];
    let mut log_c = Vec::with_capacity(m);
    let mut rs = Vec::with_capacity(m);
    let mut cc_ret = vec![f64::NAN; m];

    for i in 0..m {
        if i >= 1 {
            log_o[i] = (d_open[i] / d_close[i - 1]).ln();
            cc_ret[i] = (d_close[i] / d_close[i - 1]).ln();
        }
        log_c.push((d_close[i] / d_open[i]).ln());
        let rs_raw = (d_high[i] / d_close[i]).ln() * (d_high[i] / d_open[i]).ln()
            + (d_low[i] / d_close[i]).ln() * (d_low[i] / d_open[i]).ln();
        rs.push(if rs_raw.is_nan() {
            f64::NAN
        } else {
            rs_raw.max(0.0)
        });
    }

    let ann_f = annualization_days as f64;
    let sqrt_ann = ann_f.sqrt();
    let mut combined = vec![f64::NAN; m];

    for i in 0..m {
        let lo = (i + 1).saturating_sub(window);
        let (count_o, var_o) = rolling_var_ddof1_skipna(&log_o[lo..=i], eff_min);
        let (_, var_c) = rolling_var_ddof1_skipna(&log_c[lo..=i], eff_min);
        let mean_rs = rolling_mean_skipna(&rs[lo..=i], eff_min);
        let (_, var_cc) = rolling_var_ddof1_skipna(&cc_ret[lo..=i], eff_min);

        let n_obs = if count_o >= eff_min {
            count_o as f64
        } else {
            f64::NAN
        };
        let k = if n_obs >= 2.0 {
            0.34 / (1.34 + (n_obs + 1.0) / (n_obs - 1.0))
        } else {
            f64::NAN
        };
        let yz_var_raw = var_o + k * var_c + (1.0 - k) * mean_rs;
        let yz_var = if yz_var_raw.is_nan() {
            f64::NAN
        } else {
            yz_var_raw.max(0.0)
        };
        let yz_vol = (yz_var * ann_f).sqrt();
        let cc_vol = var_cc.sqrt() * sqrt_ann;

        combined[i] = if yz_vol.is_finite() && yz_vol > 1e-12 {
            yz_vol
        } else {
            cc_vol
        };
    }

    let mut causal = vec![f64::NAN; m];
    for i in 1..m {
        let v = combined[i - 1];
        if !v.is_nan() {
            causal[i] = v.clamp(min_vol, max_vol);
        }
    }

    (sess_ords, causal)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn compute_causal_daily_hv_fast(
    ts_ns_buf: &Bound<'_, PyAny>,
    opens_buf: &Bound<'_, PyAny>,
    highs_buf: &Bound<'_, PyAny>,
    lows_buf: &Bound<'_, PyAny>,
    closes_buf: &Bound<'_, PyAny>,
    window: i64,
    min_periods: i64,
    annualization_days: i64,
    min_vol: f64,
    max_vol: f64,
) -> PyResult<(Vec<i32>, Vec<f64>)> {
    if window < 2 {
        return Err(PyValueError::new_err(format!(
            "window must be >= 2, got {window}"
        )));
    }
    if min_periods < 1 {
        return Err(PyValueError::new_err(format!(
            "min_periods must be >= 1, got {min_periods}"
        )));
    }
    if annualization_days <= 0 {
        return Err(PyValueError::new_err(format!(
            "annualization_days must be > 0, got {annualization_days}"
        )));
    }
    if !min_vol.is_finite() || !max_vol.is_finite() || min_vol > max_vol {
        return Err(PyValueError::new_err(format!(
            "min_vol/max_vol must be finite with min_vol <= max_vol, got ({min_vol}, {max_vol})"
        )));
    }

    let ts = load_py_buffer::<i64>(ts_ns_buf, "ts_ns")?;
    let opens = load_py_buffer::<f64>(opens_buf, "opens")?;
    let highs = load_py_buffer::<f64>(highs_buf, "highs")?;
    let lows = load_py_buffer::<f64>(lows_buf, "lows")?;
    let closes = load_py_buffer::<f64>(closes_buf, "closes")?;
    let n = ts.len();
    check_same_len(n, opens.len(), "opens")?;
    check_same_len(n, highs.len(), "highs")?;
    check_same_len(n, lows.len(), "lows")?;
    check_same_len(n, closes.len(), "closes")?;
    Ok(compute_causal_daily_hv_impl(
        ts.as_slice(),
        opens.as_slice(),
        highs.as_slice(),
        lows.as_slice(),
        closes.as_slice(),
        window as usize,
        min_periods as usize,
        annualization_days,
        min_vol,
        max_vol,
    ))
}

pub(crate) fn compute_causal_daily_trend_impl(
    ts_ns: &[i64],
    closes: &[f64],
    fast_sessions: usize,
    slow_sessions: usize,
    fallback_code: u8,
) -> (Vec<i32>, Vec<u8>) {
    let n = ts_ns.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let is_sorted = ts_ns.windows(2).all(|w| w[0] <= w[1]);
    let mut order: Vec<usize> = Vec::new();
    if !is_sorted {
        order = (0..n).collect();
        order.sort_by_key(|&idx| ts_ns[idx]);
    }

    let mut daily_close_map: BTreeMap<i32, f64> = BTreeMap::new();
    for pos in 0..n {
        let idx = if is_sorted { pos } else { order[pos] };
        let et = utc_ns_to_et(ts_ns[idx]);
        let sec = (et.hour * 3600 + et.minute * 60 + et.second) as i32;
        if !(RTH_START_SEC..RTH_END_SEC).contains(&sec) {
            continue;
        }
        let cl = closes[idx];
        let entry = daily_close_map.entry(et.date_ord).or_insert(f64::NAN);
        if !cl.is_nan() {
            *entry = cl;
        }
    }

    let m = daily_close_map.len();
    if m == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut date_ords = Vec::with_capacity(m);
    let mut daily_closes = Vec::with_capacity(m);
    for (d_ord, cl) in daily_close_map {
        date_ords.push(d_ord);
        daily_closes.push(cl);
    }

    let mut pdc = vec![f64::NAN; m];
    for i in 1..m {
        pdc[i] = daily_closes[i - 1];
    }

    let min_fast = fast_sessions.min(10);
    let min_slow = slow_sessions.min(20);
    let mut codes = Vec::with_capacity(m);
    for i in 0..m {
        let lo_f = (i + 1).saturating_sub(fast_sessions);
        let lo_s = (i + 1).saturating_sub(slow_sessions);
        let p_val = pdc[i];
        let f_val = rolling_mean_skipna(&pdc[lo_f..=i], min_fast);
        let s_val = rolling_mean_skipna(&pdc[lo_s..=i], min_slow);
        let code = if !(p_val.is_finite() && f_val.is_finite() && s_val.is_finite()) {
            fallback_code
        } else if p_val > f_val && f_val >= s_val {
            1u8
        } else if p_val < f_val && (f_val <= s_val || p_val < s_val) {
            0u8
        } else {
            2u8
        };
        codes.push(code);
    }

    (date_ords, codes)
}

#[pyfunction]
pub fn compute_causal_daily_trend_fast(
    ts_ns_buf: &Bound<'_, PyAny>,
    closes_buf: &Bound<'_, PyAny>,
    fast_sessions: i64,
    slow_sessions: i64,
    fallback_code: i64,
) -> PyResult<(Vec<i32>, Vec<u8>)> {
    if fast_sessions < 5 {
        return Err(PyValueError::new_err(format!(
            "fast_sessions must be >= 5, got {fast_sessions}"
        )));
    }
    if slow_sessions < fast_sessions {
        return Err(PyValueError::new_err(format!(
            "slow_sessions ({slow_sessions}) must be >= fast_sessions ({fast_sessions})"
        )));
    }
    if !(0..=2).contains(&fallback_code) {
        return Err(PyValueError::new_err(format!(
            "fallback_code must be in 0..=2, got {fallback_code}"
        )));
    }

    let ts = load_py_buffer::<i64>(ts_ns_buf, "ts_ns")?;
    let closes = load_py_buffer::<f64>(closes_buf, "closes")?;
    check_same_len(ts.len(), closes.len(), "closes")?;
    Ok(compute_causal_daily_trend_impl(
        ts.as_slice(),
        closes.as_slice(),
        fast_sessions as usize,
        slow_sessions as usize,
        fallback_code as u8,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calendar::et_civil_time_to_utc_ns;
    use crate::dte::date_ord_from_civil;

    #[test]
    fn test_extract_et_bar_fields_and_vwap_bands() {
        let ts = [
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 25, 0),  // premarket
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 30, 0),  // RTH
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 35, 0),  // RTH
            et_civil_time_to_utc_ns(2024, 6, 10, 16, 0, 0),  // postmarket
        ];
        let (ords, secs, rth) = extract_et_bar_fields_impl(&ts);
        let d0 = date_ord_from_civil(2024, 6, 10) as i32;
        assert_eq!(ords, vec![d0, d0, d0, d0]);
        assert_eq!(secs, vec![9 * 3600 + 25 * 60, 9 * 3600 + 30 * 60, 9 * 3600 + 35 * 60, 16 * 3600]);
        assert_eq!(rth, vec![0, 1, 1, 0]);

        let h = [100.0, 102.0, 105.0, 110.0];
        let l = [98.0, 99.0, 102.0, 108.0];
        let c = [99.0, 99.0, 102.0, 109.0]; // tp = [99, 100, 103, 109]
        let v = [10.0, 100.0, 100.0, 50.0];
        let (vwap, sig, p1, m1, p2, m2) = compute_intraday_vwap_bands_impl(&ts, &h, &l, &c, &v);
        assert!(vwap[0].is_nan());
        assert!((vwap[1] - 100.0).abs() < 1e-12);
        assert!((sig[1] - 0.0).abs() < 1e-12);
        assert!((vwap[2] - 101.5).abs() < 1e-12);
        assert!((sig[2] - 1.5).abs() < 1e-12);
        assert!((p1[2] - 103.0).abs() < 1e-12);
        assert!((m1[2] - 100.0).abs() < 1e-12);
        assert!((p2[2] - 104.5).abs() < 1e-12);
        assert!((m2[2] - 98.5).abs() < 1e-12);
        assert!(vwap[3].is_nan());
    }

    #[test]
    fn test_vix_vwap_and_twap() {
        let (empty, mode_empty) = compute_vix_intraday_vwap_impl(&[], &[], &[], &[], &[], true);
        assert!(empty.is_empty());
        assert!(!mode_empty);

        let ts = [
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 30, 0),
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 35, 0),
        ];
        let h = [15.0, 18.0];
        let l = [15.0, 18.0];
        let c = [15.0, 18.0];
        let v_zero = [0.0, 0.0];
        let (twap, mode_t) = compute_vix_intraday_vwap_impl(&ts, &h, &l, &c, &v_zero, false);
        assert!(!mode_t);
        assert!((twap[0] - 15.0).abs() < 1e-12);
        assert!((twap[1] - 16.5).abs() < 1e-12);

        let v_pos = [10.0, 30.0];
        let (vwap, mode_v) = compute_vix_intraday_vwap_impl(&ts, &h, &l, &c, &v_pos, true);
        assert!(mode_v);
        assert!((vwap[1] - 17.25).abs() < 1e-12);
    }

    #[test]
    fn test_rvol_epoch_reset_and_nan_window() {
        let ts = [
            et_civil_time_to_utc_ns(2024, 6, 3, 9, 30, 0),
            et_civil_time_to_utc_ns(2024, 6, 4, 9, 30, 0),
            et_civil_time_to_utc_ns(2024, 6, 5, 9, 30, 0),
            et_civil_time_to_utc_ns(2024, 6, 6, 9, 30, 0),
        ];
        let vols = [100.0, f64::NAN, 200.0, 400.0];
        let reset = date_ord_from_civil(2024, 6, 6) as i32;
        let rvol = compute_rvol_5m_impl(&ts, &vols, 2, 1, vec![reset]);
        assert!(rvol[0].is_nan());
        assert!(rvol[1].is_nan()); // vols[1] is NaN -> NaN / 100
        assert!((rvol[2] - 2.0).abs() < 1e-12); // window=[100, NaN] -> base=100 -> 200/100=2.0
        assert!(rvol[3].is_nan()); // epoch reset on 2024-06-06 clears window
        // Re-check index 2 properly
        let rvol_no_reset = compute_rvol_5m_impl(&ts, &vols, 2, 1, vec![]);
        assert!((rvol_no_reset[2] - 2.0).abs() < 1e-12);
        assert!((rvol_no_reset[3] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_causal_vpa_median_doji_and_rth_boundary() {
        let ts = [
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 25, 0), // premarket
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 30, 0), // RTH spread=1.0
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 35, 0), // RTH spread=3.0 (even med next)
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 40, 0), // RTH doji spread=0.0
            et_civil_time_to_utc_ns(2024, 6, 11, 9, 30, 0), // next session RTH
        ];
        let o = [100.0, 100.0, 101.0, 102.0, 105.0];
        let h = [105.0, 101.0, 104.0, 102.0, 107.0];
        let l = [99.0, 100.0, 101.0, 102.0, 103.0];
        let c = [102.0, 100.5, 103.0, 102.0, 106.0];
        let rvol = [9.0, 1.5, 2.0, 2.5, 3.0];

        let (sr, clv, uw, lw, pr, pr2) =
            compute_causal_vpa_5m_impl(&ts, &o, &h, &l, &c, &rvol, 3, 2);
        assert!(sr[0].is_nan());
        assert!(clv[0].is_nan());
        assert!(sr[1].is_nan());
        assert!((clv[1] - 0.5).abs() < 1e-12);
        assert!((uw[1] - 0.5).abs() < 1e-12);
        assert!((lw[1] - 0.0).abs() < 1e-12);
        assert!(sr[2].is_nan());
        // bar 3 (doji): prior window=[1.0, 3.0] -> median=2.0 -> 0.0/2.0 = 0.0
        assert!((sr[3] - 0.0).abs() < 1e-12);
        assert!((clv[3] - 0.5).abs() < 1e-12);
        assert!((uw[3] - 0.0).abs() < 1e-12);
        assert!((lw[3] - 0.0).abs() < 1e-12);
        // bar 4 (next session): prior window=[1.0, 3.0, 0.0] -> sorted=[0,1,3] -> med=1.0 -> 4.0/1.0 = 4.0
        assert!((sr[4] - 4.0).abs() < 1e-12);
        // Same-session lagged RVOL
        assert!(pr[1].is_nan());
        assert!((pr[2] - 1.5).abs() < 1e-12);
        assert!(pr2[2].is_nan());
        assert!((pr2[3] - 1.5).abs() < 1e-12);
        assert!(pr[4].is_nan());
        assert!(pr2[4].is_nan());
    }

    #[test]
    fn test_avwap_and_rolling_multi_anchor() {
        let ts = [
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 30, 0),
            et_civil_time_to_utc_ns(2024, 6, 11, 9, 30, 0),
            et_civil_time_to_utc_ns(2024, 6, 12, 9, 30, 0),
        ];
        let o = [100.0, 102.0, 105.0];
        let h = [105.0, 104.0, 108.0];
        let l = [98.0, 95.0, 101.0];
        let c = [100.0, 100.0, 106.0];
        let v = [10.0, 20.0, 30.0];

        let anc = date_ord_from_civil(2024, 6, 11) as i32;
        let av = compute_anchored_vwap_impl(&ts, &h, &l, &c, &v, anc);
        assert!(av[0].is_nan());
        let tp1 = (104.0 + 95.0 + 100.0) / 3.0;
        assert!((av[1] - tp1).abs() < 1e-12);

        let (a, b, c_out, b_px) =
            compute_rolling_multi_anchor_avwaps_impl(&ts, &o, &h, &l, &c, &v, 2);
        assert!((b_px[0] - 100.0).abs() < 1e-12); // k==0 uses opens[s_k]
        assert!((b_px[1] - 98.0).abs() < 1e-12);
        assert!((b_px[2] - 95.0).abs() < 1e-12); // day 1 has lower low 95
        assert!(a[2].is_finite() && b[2].is_finite() && c_out[2].is_finite());
        // idx_b=1, idx_c falls back to idx_a=0 on k=2
        assert!((c_out[2] - a[2]).abs() < 1e-12);
    }

    #[test]
    fn test_preindex_session_liquidity_with_overnight_and_gap() {
        let ts = [
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 30, 0),
            et_civil_time_to_utc_ns(2024, 6, 10, 10, 0, 0),
            et_civil_time_to_utc_ns(2024, 6, 10, 19, 0, 0), // overnight
            et_civil_time_to_utc_ns(2024, 6, 11, 8, 0, 0),  // overnight
            et_civil_time_to_utc_ns(2024, 6, 11, 9, 30, 0), // gap up
        ];
        let o = [100.0, 101.0, 102.0, 103.0, 105.0];
        let h = [102.0, 103.0, 106.0, 104.0, 107.0];
        let l = [99.0, 100.0, 101.0, 98.0, 104.0];
        let c = [101.0, 102.0, 103.0, 103.5, 106.0];

        let out = preindex_session_liquidity_impl(&ts, &o, &h, &l, &c, 0.01);
        assert_eq!(out.len(), 2);
        let d0 = date_ord_from_civil(2024, 6, 10) as i32;
        let d1 = date_ord_from_civil(2024, 6, 11) as i32;
        assert_eq!(out[0].0, d0);
        assert!(out[0].1.is_none()); // no prior session
        assert_eq!(out[0].6, Some(102.0)); // ORH_15
        assert_eq!(out[0].7, Some(99.0)); // ORL_15
        assert_eq!(out[0].8, Some(100.5)); // OR_MID
        assert_eq!(out[0].9, Some(103.0)); // IBH_60
        assert_eq!(out[0].10, Some(99.0)); // IBL_60

        assert_eq!(out[1].0, d1);
        assert_eq!(out[1].1, Some(103.0)); // PDH
        assert_eq!(out[1].2, Some(99.0));  // PDL
        assert_eq!(out[1].3, Some(102.0)); // PDC
        assert_eq!(out[1].4, Some(106.0)); // ONH
        assert_eq!(out[1].5, Some(98.0));  // ONL
        assert_eq!(out[1].12, Some(102.0)); // gap_low
        assert_eq!(out[1].13, Some(105.0)); // gap_high
        assert!(out[1].14.unwrap() > 0.02);
        assert_eq!(out[1].15, 1); // UP
    }

    #[test]
    fn test_preindex_session_liquidity_nan_propagation() {
        // Case 1: NaN on bar 0 (09:30) and overnight bar 0 propagates through subsequent valid bars
        let ts = [
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 30, 0),  // bar 0 (NaN)
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 35, 0),  // bar 1 (valid)
            et_civil_time_to_utc_ns(2024, 6, 10, 19, 0, 0),  // ON bar 0 (NaN)
            et_civil_time_to_utc_ns(2024, 6, 11, 8, 0, 0),   // ON bar 1 (valid)
            et_civil_time_to_utc_ns(2024, 6, 11, 9, 30, 0),  // next session
        ];
        let o = [100.0, 101.0, 102.0, 103.0, 105.0];
        let h = [f64::NAN, 103.0, f64::NAN, 104.0, 107.0];
        let l = [f64::NAN, 100.0, f64::NAN, 98.0, 104.0];
        let c = [101.0, 102.0, 103.0, 103.5, 106.0];
        let out = preindex_session_liquidity_impl(&ts, &o, &h, &l, &c, 0.01);
        assert!(out[0].6.unwrap().is_nan());  // ORH_15
        assert!(out[0].7.unwrap().is_nan());  // ORL_15
        assert!(out[0].9.unwrap().is_nan());  // IBH_60
        assert!(out[0].10.unwrap().is_nan()); // IBL_60
        assert!(out[1].1.unwrap().is_nan());  // PDH
        assert!(out[1].2.unwrap().is_nan());  // PDL
        assert!(out[1].4.unwrap().is_nan());  // ONH
        assert!(out[1].5.unwrap().is_nan());  // ONL

        // Case 2: NaN on bar 1 (09:35) and overnight bar 1 propagates over valid bar 0
        let h2 = [102.0, f64::NAN, 106.0, f64::NAN, 107.0];
        let l2 = [99.0, f64::NAN, 101.0, f64::NAN, 104.0];
        let out2 = preindex_session_liquidity_impl(&ts, &o, &h2, &l2, &c, 0.01);
        assert!(out2[0].6.unwrap().is_nan());  // ORH_15
        assert!(out2[0].7.unwrap().is_nan());  // ORL_15
        assert!(out2[0].9.unwrap().is_nan());  // IBH_60
        assert!(out2[0].10.unwrap().is_nan()); // IBL_60
        assert!(out2[1].1.unwrap().is_nan());  // PDH
        assert!(out2[1].2.unwrap().is_nan());  // PDL
        assert!(out2[1].4.unwrap().is_nan());  // ONH
        assert!(out2[1].5.unwrap().is_nan());  // ONL
    }

    #[test]
    fn test_compute_causal_daily_hv_yz_and_c2c_fallback() {
        let mut ts = Vec::new();
        let mut o = Vec::new();
        let mut h = Vec::new();
        let mut l = Vec::new();
        let mut c = Vec::new();

        // 6 sessions: constant open/high/low/close on each day except close drift -> RS=0, var_c=0, var_o>0
        let days = [10u32, 11, 12, 13, 14, 17];
        let prices = [100.0, 102.0, 101.0, 105.0, 103.0, 106.0];
        for (i, &day) in days.iter().enumerate() {
            ts.push(et_civil_time_to_utc_ns(2024, 6, day, 9, 30, 0));
            let p = prices[i];
            o.push(p);
            h.push(p);
            l.push(p);
            c.push(p);
        }

        // Unsorted check: reverse last two elements
        let (ords, hv) = compute_causal_daily_hv_impl(&ts, &o, &h, &l, &c, 4, 2, 252, 0.05, 3.0);
        assert_eq!(ords.len(), 6);
        assert!(hv[0].is_nan()); // shift(1)
        assert!(hv[1].is_nan()); // day 0 had only 0 log_o obs
        assert!(hv[2].is_nan()); // day 1 had only 1 log_o obs (< eff_min=2)
        // day 2 has 2 log_o obs -> shifted into hv[3]
        assert!(hv[3].is_finite() && hv[3] >= 0.05 && hv[3] <= 3.0);

        // Flat prices -> yz_vol == 0 -> C2C fallback (also 0) -> clamped to min_vol=0.05
        let flat = [100.0; 6];
        let (_, hv_flat) =
            compute_causal_daily_hv_impl(&ts, &flat, &flat, &flat, &flat, 4, 2, 252, 0.05, 3.0);
        assert!((hv_flat[3] - 0.05).abs() < 1e-12);

        // Shuffled order produces identical result
        let mut ts_shuf = ts.clone();
        let mut o_shuf = o.clone();
        let mut h_shuf = h.clone();
        let mut l_shuf = l.clone();
        let mut c_shuf = c.clone();
        ts_shuf.reverse();
        o_shuf.reverse();
        h_shuf.reverse();
        l_shuf.reverse();
        c_shuf.reverse();
        let (ords_s, hv_s) =
            compute_causal_daily_hv_impl(&ts_shuf, &o_shuf, &h_shuf, &l_shuf, &c_shuf, 4, 2, 252, 0.05, 3.0);
        assert_eq!(ords, ords_s);
        for i in 0..hv.len() {
            if hv[i].is_nan() {
                assert!(hv_s[i].is_nan());
            } else {
                assert!((hv[i] - hv_s[i]).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn test_compute_causal_daily_trend_codes_and_shift() {
        let mut ts = Vec::new();
        let mut cl = Vec::new();
        // 15 strictly rising sessions + 1 sharp drop session (total 16 sessions)
        let mut day_ord = date_ord_from_civil(2024, 5, 1) as i32;
        for i in 0..16 {
            while crate::dte::weekday_from_ord(day_ord as i64) >= 5 {
                day_ord += 1;
            }
            ts.push(crate::calendar::et_ord_time_to_utc_ns(day_ord, 9, 30, 0));
            let val = if i < 14 { 100.0 + (i as f64) * 2.0 } else { 80.0 };
            cl.push(val);
            day_ord += 1;
        }
        // fast=5, slow=5 -> min_fast=5, min_slow=5; fallback=2 (NEUTRAL)
        let (ords, codes) = compute_causal_daily_trend_impl(&ts, &cl, 5, 5, 2);
        assert_eq!(ords.len(), 16);
        // First 5 sessions lack 5 valid pdc values -> fallback=2
        for &code in &codes[..5] {
            assert_eq!(code, 2);
        }
        // Session 5 uses pdc=daily_closes[4]=108 > sma5(100..108)=104 -> BULLISH (1)
        assert_eq!(codes[5], 1);
        // Session 14 uses pdc=daily_closes[13]=126 (still before drop!) -> BULLISH (1)
        assert_eq!(codes[14], 1);
        // Session 15 uses pdc=daily_closes[14]=80 < sma5 -> BEARISH (0)
        assert_eq!(codes[15], 0);
    }
}
