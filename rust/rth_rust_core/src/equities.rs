//! Zero-copy equities feature preparation and conservative intrabar trade-simulation kernels.

use std::collections::{BTreeMap, HashMap, VecDeque};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use pyo3::IntoPyObject;

use crate::dte::utc_ns_to_et;
use crate::features::compute_causal_daily_hv_impl;
use crate::npy_mmap::load_py_buffer;

const RTH_OPEN_MINUTE_ET: i32 = 9 * 60 + 30;
const NS_PER_MINUTE: i64 = 60 * 1_000_000_000;

fn check_same_len(expected: usize, got: usize, name: &str) -> PyResult<()> {
    if got != expected {
        return Err(PyValueError::new_err(format!(
            "Buffer '{name}' length mismatch: got {got}, expected {expected}"
        )));
    }
    Ok(())
}

/// Exact CPython float floor division `v // w` (matches `Objects/floatobject.c::float_divmod`
/// identically for positive finite inputs, avoiding IEEE-754 drift such as `100.0 // 0.2 == 499.0`
/// and `100.0 // 0.8528734319041646 == 117.0` where raw `(v - m) / w` can round up to `118.0`).
#[inline]
pub(crate) fn py_floordiv_pos(v: f64, w: f64) -> i64 {
    if !(v > 0.0 && w > 0.0 && v.is_finite() && w.is_finite()) {
        return 0;
    }
    let mut m = v % w;
    let mut d = (v - m) / w;
    if m != 0.0 && ((w < 0.0) != (m < 0.0)) {
        m += w;
        d -= 1.0;
    }
    let _ = m;
    let mut floordiv = if d != 0.0 {
        let f = d.floor();
        if d - f > 0.5 { f + 1.0 } else { f }
    } else {
        0.0
    };
    if floordiv < 0.0 {
        floordiv = 0.0;
    }
    floordiv as i64
}

#[inline]
fn format_hhmm(hour: u32, minute: u32) -> [u8; 5] {
    [
        b'0' + (hour / 10) as u8,
        b'0' + (hour % 10) as u8,
        b':',
        b'0' + (minute / 10) as u8,
        b'0' + (minute % 10) as u8,
    ]
}

#[inline]
fn max_skipna_3(a: f64, b: f64, c: f64) -> f64 {
    let mut best = f64::NAN;
    for v in [a, b, c] {
        if !v.is_nan() && (best.is_nan() || v > best) {
            best = v;
        }
    }
    best
}

pub struct PreparedEquitiesFeatures {
    pub date_ords: Vec<i32>,
    pub bar_minutes_et: Vec<i32>,
    pub atr14: Vec<f64>,
    pub rth_open: Vec<f64>,
    pub cum_vol: Vec<f64>,
    pub vwap: Vec<f64>,
    pub avg_cum_vol_tod: Vec<f64>,
    pub session_rvol: Vec<f64>,
    pub avg_bar_vol_tod: Vec<f64>,
    pub bar_rvol: Vec<f64>,
    pub ema_runner: Vec<f64>,
    pub causal_hv: Vec<f64>,
    pub valid_session: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_equities_features_impl(
    ts_ns: &[i64],
    opens: &[f64],
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    vols: &[f64],
    atr_period: usize,
    rvol_lookback_days: usize,
    rvol_min_periods: usize,
    ema_period: usize,
    hv_window_days: usize,
    hv_min_periods: usize,
    hv_annualization_days: i64,
    hv_min_vol: f64,
    hv_max_vol: f64,
) -> PreparedEquitiesFeatures {
    let n = ts_ns.len();
    if n == 0 {
        return PreparedEquitiesFeatures {
            date_ords: Vec::new(),
            bar_minutes_et: Vec::new(),
            atr14: Vec::new(),
            rth_open: Vec::new(),
            cum_vol: Vec::new(),
            vwap: Vec::new(),
            avg_cum_vol_tod: Vec::new(),
            session_rvol: Vec::new(),
            avg_bar_vol_tod: Vec::new(),
            bar_rvol: Vec::new(),
            ema_runner: Vec::new(),
            causal_hv: Vec::new(),
            valid_session: Vec::new(),
        };
    }

    let is_sorted = ts_ns.windows(2).all(|w| w[0] <= w[1]);
    let mut order: Vec<usize> = Vec::new();
    if !is_sorted {
        order = (0..n).collect();
        order.sort_by_key(|&idx| ts_ns[idx]);
    }

    let mut date_ords = Vec::with_capacity(n);
    let mut bar_minutes_et = Vec::with_capacity(n);

    let mut s_ts = Vec::with_capacity(if is_sorted { 0 } else { n });
    let mut s_o = Vec::with_capacity(if is_sorted { 0 } else { n });
    let mut s_h = Vec::with_capacity(if is_sorted { 0 } else { n });
    let mut s_l = Vec::with_capacity(if is_sorted { 0 } else { n });
    let mut s_c = Vec::with_capacity(if is_sorted { 0 } else { n });
    let mut s_v = Vec::with_capacity(if is_sorted { 0 } else { n });

    let (ts_ref, o_ref, h_ref, l_ref, c_ref, v_ref): (&[i64], &[f64], &[f64], &[f64], &[f64], &[f64]) =
        if is_sorted {
            (ts_ns, opens, highs, lows, closes, vols)
        } else {
            for &idx in &order {
                s_ts.push(ts_ns[idx]);
                s_o.push(opens[idx]);
                s_h.push(highs[idx]);
                s_l.push(lows[idx]);
                s_c.push(closes[idx]);
                s_v.push(vols[idx]);
            }
            (&s_ts, &s_o, &s_h, &s_l, &s_c, &s_v)
        };

    struct DailyHlc {
        high: f64,
        low: f64,
        close: f64,
    }
    let mut daily_map: BTreeMap<i32, DailyHlc> = BTreeMap::new();
    let mut rth_open_map: HashMap<i32, f64> = HashMap::new();

    for i in 0..n {
        let et = utc_ns_to_et(ts_ref[i]);
        let d_ord = et.date_ord;
        let min_et = (et.hour * 60 + et.minute) as i32;
        date_ords.push(d_ord);
        bar_minutes_et.push(min_et);

        let entry = daily_map.entry(d_ord).or_insert(DailyHlc {
            high: f64::NAN,
            low: f64::NAN,
            close: f64::NAN,
        });
        let hi = h_ref[i];
        let lo = l_ref[i];
        let cl = c_ref[i];
        if !hi.is_nan() && (entry.high.is_nan() || hi > entry.high) {
            entry.high = hi;
        }
        if !lo.is_nan() && (entry.low.is_nan() || lo < entry.low) {
            entry.low = lo;
        }
        if !cl.is_nan() {
            entry.close = cl;
        }
        if min_et == RTH_OPEN_MINUTE_ET {
            rth_open_map.entry(d_ord).or_insert(o_ref[i]);
        }
    }

    // Wilder RMA ATR(atr_period) shifted +1 session.
    let atr_alpha = 1.0 / (atr_period as f64);
    let mut prior_atr_map: HashMap<i32, f64> = HashMap::with_capacity(daily_map.len());
    let mut prev_close = f64::NAN;
    let mut prev_daily_atr = f64::NAN;
    let mut ewma = f64::NAN;
    let mut ewma_valid = 0usize;

    for (d_ord, agg) in daily_map {
        prior_atr_map.insert(d_ord, prev_daily_atr);

        let r1 = agg.high - agg.low;
        let r2 = (agg.high - prev_close).abs();
        let r3 = (agg.low - prev_close).abs();
        let tr = max_skipna_3(r1, r2, r3);
        if !tr.is_nan() {
            if ewma_valid == 0 {
                ewma = tr;
            } else {
                ewma = (1.0 - atr_alpha) * ewma + atr_alpha * tr;
            }
            ewma_valid += 1;
        }
        prev_daily_atr = if ewma_valid >= atr_period {
            ewma
        } else {
            f64::NAN
        };
        prev_close = agg.close;
    }

    // Causal daily Yang-Zhang HV (already shifted +1 session).
    let (hv_ords, hv_vals) = compute_causal_daily_hv_impl(
        ts_ref,
        o_ref,
        h_ref,
        l_ref,
        c_ref,
        hv_window_days,
        hv_min_periods,
        hv_annualization_days,
        hv_min_vol,
        hv_max_vol,
    );
    let mut hv_map: HashMap<i32, f64> = HashMap::with_capacity(hv_ords.len());
    for (ord, val) in hv_ords.into_iter().zip(hv_vals) {
        hv_map.insert(ord, val);
    }

    let mut atr14 = Vec::with_capacity(n);
    let mut rth_open = Vec::with_capacity(n);
    let mut cum_vol = Vec::with_capacity(n);
    let mut vwap = Vec::with_capacity(n);
    let mut avg_cum_vol_tod = vec![f64::NAN; n];
    let mut session_rvol = vec![f64::NAN; n];
    let mut avg_bar_vol_tod = vec![f64::NAN; n];
    let mut bar_rvol = vec![f64::NAN; n];
    let mut ema_runner = vec![f64::NAN; n];
    let mut causal_hv = Vec::with_capacity(n);
    let mut valid_session = Vec::with_capacity(n);

    let mut cur_date: Option<i32> = None;
    let mut running_vol = 0.0;
    let mut running_tp_vol = 0.0;

    let mut cum_tod_windows: Vec<VecDeque<f64>> = (0..1440).map(|_| VecDeque::new()).collect();
    let mut bar_tod_windows: Vec<VecDeque<f64>> = (0..1440).map(|_| VecDeque::new()).collect();

    let ema_alpha = 2.0 / ((ema_period as f64) + 1.0);
    let mut ema_val = f64::NAN;
    let mut ema_started = false;

    for i in 0..n {
        let d_ord = date_ords[i];
        let min_et = bar_minutes_et[i] as usize;
        let hi = h_ref[i];
        let lo = l_ref[i];
        let cl = c_ref[i];
        let vo = v_ref[i];

        if cur_date != Some(d_ord) {
            cur_date = Some(d_ord);
            running_vol = 0.0;
            running_tp_vol = 0.0;
        }
        let tp = (hi + lo + cl) / 3.0;
        running_vol += vo;
        running_tp_vol += tp * vo;
        cum_vol.push(running_vol);
        vwap.push(if running_vol == 0.0 {
            f64::NAN
        } else {
            running_tp_vol / running_vol
        });

        // Time-of-day shift(1) rolling mean for cum_vol.
        let cw = &mut cum_tod_windows[min_et];
        let mut c_sum = 0.0;
        let mut c_cnt = 0usize;
        for &w_v in cw.iter() {
            if !w_v.is_nan() {
                c_sum += w_v;
                c_cnt += 1;
            }
        }
        if c_cnt >= rvol_min_periods && c_cnt > 0 {
            let avg_c = c_sum / (c_cnt as f64);
            avg_cum_vol_tod[i] = avg_c;
            if avg_c.is_finite() && avg_c != 0.0 {
                session_rvol[i] = running_vol / avg_c;
            }
        }
        cw.push_back(running_vol);
        if cw.len() > rvol_lookback_days {
            cw.pop_front();
        }

        // Time-of-day shift(1) rolling mean for bar volume.
        let bw = &mut bar_tod_windows[min_et];
        let mut b_sum = 0.0;
        let mut b_cnt = 0usize;
        for &w_v in bw.iter() {
            if !w_v.is_nan() {
                b_sum += w_v;
                b_cnt += 1;
            }
        }
        if b_cnt >= rvol_min_periods && b_cnt > 0 {
            let avg_b = b_sum / (b_cnt as f64);
            avg_bar_vol_tod[i] = avg_b;
            if avg_b.is_finite() && avg_b != 0.0 {
                bar_rvol[i] = vo / avg_b;
            }
        }
        bw.push_back(vo);
        if bw.len() > rvol_lookback_days {
            bw.pop_front();
        }

        // Causal intraday EMA across all bars.
        if !cl.is_nan() {
            if !ema_started {
                ema_val = cl;
                ema_started = true;
            } else {
                ema_val = (1.0 - ema_alpha) * ema_val + ema_alpha * cl;
            }
        }
        if ema_started {
            ema_runner[i] = ema_val;
        }

        let a_val = *prior_atr_map.get(&d_ord).unwrap_or(&f64::NAN);
        let ro_val = *rth_open_map.get(&d_ord).unwrap_or(&f64::NAN);
        let hv_val = *hv_map.get(&d_ord).unwrap_or(&f64::NAN);
        atr14.push(a_val);
        rth_open.push(ro_val);
        causal_hv.push(hv_val);
        valid_session.push(u8::from(!a_val.is_nan() && !ro_val.is_nan()));
    }

    PreparedEquitiesFeatures {
        date_ords,
        bar_minutes_et,
        atr14,
        rth_open,
        cum_vol,
        vwap,
        avg_cum_vol_tod,
        session_rvol,
        avg_bar_vol_tod,
        bar_rvol,
        ema_runner,
        causal_hv,
        valid_session,
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn prepare_equities_features_fast<'py>(
    py: Python<'py>,
    ts_ns_buf: &Bound<'_, PyAny>,
    opens_buf: &Bound<'_, PyAny>,
    highs_buf: &Bound<'_, PyAny>,
    lows_buf: &Bound<'_, PyAny>,
    closes_buf: &Bound<'_, PyAny>,
    vols_buf: &Bound<'_, PyAny>,
    atr_period: i64,
    rvol_lookback_days: i64,
    rvol_min_periods: i64,
    ema_period: i64,
    hv_window_days: i64,
    hv_min_periods: i64,
    hv_annualization_days: i64,
    hv_min_vol: f64,
    hv_max_vol: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    // Validate ALL scalar parameters BEFORE loading or checking empty buffers.
    if atr_period < 1 {
        return Err(PyValueError::new_err(format!(
            "atr_period must be >= 1, got {atr_period}"
        )));
    }
    if rvol_lookback_days < 1 {
        return Err(PyValueError::new_err(format!(
            "rvol_lookback_days must be >= 1, got {rvol_lookback_days}"
        )));
    }
    if rvol_min_periods < 1 || rvol_min_periods > rvol_lookback_days {
        return Err(PyValueError::new_err(format!(
            "rvol_min_periods must be in [1, rvol_lookback_days], got {rvol_min_periods}"
        )));
    }
    if ema_period < 1 {
        return Err(PyValueError::new_err(format!(
            "ema_period must be >= 1, got {ema_period}"
        )));
    }
    if hv_window_days < 2 {
        return Err(PyValueError::new_err(format!(
            "hv_window_days must be >= 2, got {hv_window_days}"
        )));
    }
    if hv_min_periods < 1 {
        return Err(PyValueError::new_err(format!(
            "hv_min_periods must be >= 1, got {hv_min_periods}"
        )));
    }
    if hv_annualization_days <= 0 {
        return Err(PyValueError::new_err(format!(
            "hv_annualization_days must be > 0, got {hv_annualization_days}"
        )));
    }
    if !hv_min_vol.is_finite() || !hv_max_vol.is_finite() || hv_min_vol > hv_max_vol {
        return Err(PyValueError::new_err(format!(
            "hv_min_vol/hv_max_vol must be finite with hv_min_vol <= hv_max_vol, got ({hv_min_vol}, {hv_max_vol})"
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

    let feat = prepare_equities_features_impl(
        ts.as_slice(),
        opens.as_slice(),
        highs.as_slice(),
        lows.as_slice(),
        closes.as_slice(),
        vols.as_slice(),
        atr_period as usize,
        rvol_lookback_days as usize,
        rvol_min_periods as usize,
        ema_period as usize,
        hv_window_days as usize,
        hv_min_periods as usize,
        hv_annualization_days,
        hv_min_vol,
        hv_max_vol,
    );

    let items = [
        feat.date_ords.into_pyobject(py)?.into_any(),
        feat.bar_minutes_et.into_pyobject(py)?.into_any(),
        feat.atr14.into_pyobject(py)?.into_any(),
        feat.rth_open.into_pyobject(py)?.into_any(),
        feat.cum_vol.into_pyobject(py)?.into_any(),
        feat.vwap.into_pyobject(py)?.into_any(),
        feat.avg_cum_vol_tod.into_pyobject(py)?.into_any(),
        feat.session_rvol.into_pyobject(py)?.into_any(),
        feat.avg_bar_vol_tod.into_pyobject(py)?.into_any(),
        feat.bar_rvol.into_pyobject(py)?.into_any(),
        feat.ema_runner.into_pyobject(py)?.into_any(),
        feat.causal_hv.into_pyobject(py)?.into_any(),
        feat.valid_session.into_pyobject(py)?.into_any(),
    ];
    PyTuple::new(py, items)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VwapMode {
    Off,
    AvoidOpposing,
    StrictConfluence,
}

impl VwapMode {
    fn parse(s: &str) -> PyResult<Self> {
        match s {
            "off" => Ok(Self::Off),
            "avoid_opposing" => Ok(Self::AvoidOpposing),
            "strict_confluence" => Ok(Self::StrictConfluence),
            _ => Err(PyValueError::new_err(format!(
                "Unsupported vwap_mode '{s}'. Expected 'off', 'avoid_opposing', or 'strict_confluence'"
            ))),
        }
    }
}

#[inline]
fn compute_slippage_per_share(
    price: f64,
    atr14: f64,
    slippage_bps: f64,
    slippage_atr_mult: f64,
    stop_slippage_mult: f64,
    is_stop: bool,
) -> f64 {
    let bps_slip = price.abs() * (slippage_bps / 10_000.0);
    let atr_slip = slippage_atr_mult * atr14.max(0.0);
    let base = bps_slip.max(atr_slip);
    base * if is_stop { stop_slippage_mult } else { 1.0 }
}

#[inline]
fn passes_vwap_filter(
    is_long: bool,
    close_px: f64,
    vwap_px: f64,
    atr14: f64,
    mode: VwapMode,
    min_vwap_clearance_atr: f64,
) -> bool {
    if mode == VwapMode::Off {
        return true;
    }
    if !vwap_px.is_finite() || atr14 <= 0.0 {
        return false;
    }
    if is_long {
        if close_px >= vwap_px {
            return true;
        }
        if mode == VwapMode::StrictConfluence {
            return false;
        }
        ((vwap_px - close_px) / atr14) >= min_vwap_clearance_atr
    } else {
        if close_px <= vwap_px {
            return true;
        }
        if mode == VwapMode::StrictConfluence {
            return false;
        }
        ((close_px - vwap_px) / atr14) >= min_vwap_clearance_atr
    }
}

#[derive(Debug, Clone)]
struct SimTrade {
    is_long: bool,
    date_ord: i32,
    trigger_ts_ns: i64,
    entry_ts_ns: i64,
    exit_ts_ns: i64,
    entry_price: f64,
    entry_fill_price: f64,
    stop_price: f64,
    risk_per_share: f64,
    atr14: f64,
    session_rvol: f64,
    bar_rvol: f64,
    vwap_dist_atr: f64,
    disp_atr: f64,
    shares: i64,
    risk_shares: i64,
    max_vol_shares: i64,
    volume_capped: bool,
    planned_dollar_risk: f64,
    actual_dollar_risk: f64,
    gross_pnl: f64,
    commission: f64,
    net_pnl: f64,
    r_multiple: f64,
    mfe_r: f64,
    mae_r: f64,
    bars_held: i64,
    scale1_hit: bool,
    scale2_hit: bool,
    exit_reason: &'static str,
    entry_notional: f64,
}

#[derive(Clone, Copy)]
struct EquitiesSimParams<'a> {
    bar_minutes: i64,
    trigger_start_time: &'a [u8],
    trigger_end_time: &'a [u8],
    eod_flatten_time: &'a [u8],
    min_disp_atr: f64,
    max_disp_atr: f64,
    min_session_rvol: f64,
    min_bar_rvol: f64,
    vwap_mode: VwapMode,
    min_vwap_clearance_atr: f64,
    stop_buffer_atr: f64,
    max_stop_atr: f64,
    scale1_r: f64,
    scale1_pct: f64,
    scale2_r: f64,
    scale2_pct: f64,
    time_stop_bars: i64,
    time_stop_min_mfe_r: f64,
    dollar_risk: f64,
    max_bar_vol_pct: f64,
    slippage_bps: f64,
    slippage_atr_mult: f64,
    stop_slippage_mult: f64,
    commission_per_share: f64,
    limit_trade_through: f64,
    conservative_same_bar_be: bool,
}

#[allow(clippy::too_many_arguments)]
fn simulate_equities_ticker_impl(
    ts_ns: &[i64],
    opens: &[f64],
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    vols: &[f64],
    atr14_arr: &[f64],
    rth_open_arr: &[f64],
    vwaps: &[f64],
    avg_bar_vols_tod: &[f64],
    sess_rvols: &[f64],
    bar_rvols: &[f64],
    emas: &[f64],
    valid_session: &[u8],
    p: EquitiesSimParams<'_>,
) -> Vec<SimTrade> {
    let n = ts_ns.len();
    if n == 0 {
        return Vec::new();
    }

    let bar_delta_ns = p.bar_minutes * NS_PER_MINUTE;

    let mut sessions: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    let mut bar_times: Vec<[u8; 5]> = Vec::with_capacity(n);
    for i in 0..n {
        let et = utc_ns_to_et(ts_ns[i]);
        bar_times.push(format_hhmm(et.hour, et.minute));
        sessions.entry(et.date_ord).or_default().push(i);
    }

    let mut trades = Vec::new();

    for (date_ord, idxs) in sessions {
        if idxs.is_empty() {
            continue;
        }
        let s0 = idxs[0];
        if valid_session[s0] == 0 {
            continue;
        }
        let atr14 = atr14_arr[s0];
        let rth_open = rth_open_arr[s0];
        if !atr14.is_finite() || atr14 <= 0.0 || !rth_open.is_finite() || rth_open <= 0.0 {
            continue;
        }

        let mut session_high = highs[s0];
        let mut session_low = lows[s0];
        let mut attempted_long = false;
        let mut attempted_short = false;

        let n_bars = idxs.len();
        if n_bars < 3 {
            continue;
        }
        for i in 1..(n_bars - 1) {
            let gi = idxs[i];
            let gi_prev = idxs[i - 1];
            let gi_next = idxs[i + 1];

            let b_high = highs[gi];
            let b_low = lows[gi];
            let b_close = closes[gi];
            let prev_close = closes[gi_prev];
            let b_time = &bar_times[gi][..];

            session_high = session_high.max(b_high);
            session_low = session_low.min(b_low);

            if b_time < p.trigger_start_time || b_time > p.trigger_end_time {
                continue;
            }
            let next_time = &bar_times[gi_next][..];
            if next_time >= p.eod_flatten_time {
                continue;
            }

            let b_sess_rvol = sess_rvols[gi];
            let b_bar_rvol = bar_rvols[gi];
            let b_vwap = vwaps[gi];

            let mut candidates = [false; 2]; // [long, short]
            let mut n_cand = 0usize;
            if !attempted_long
                && prev_close <= rth_open
                && rth_open < b_close
                && session_low < rth_open
            {
                candidates[n_cand] = true;
                n_cand += 1;
            }
            if !attempted_short
                && prev_close >= rth_open
                && rth_open > b_close
                && session_high > rth_open
            {
                candidates[n_cand] = false;
                n_cand += 1;
            }

            for &is_long in &candidates[..n_cand] {
                let disp_atr = if is_long {
                    (rth_open - session_low) / atr14
                } else {
                    (session_high - rth_open) / atr14
                };
                if !(p.min_disp_atr <= disp_atr && disp_atr <= p.max_disp_atr) {
                    continue;
                }
                if !b_sess_rvol.is_finite() || b_sess_rvol < p.min_session_rvol {
                    continue;
                }
                if !b_bar_rvol.is_finite() || b_bar_rvol < p.min_bar_rvol {
                    continue;
                }
                if !passes_vwap_filter(
                    is_long,
                    b_close,
                    b_vwap,
                    atr14,
                    p.vwap_mode,
                    p.min_vwap_clearance_atr,
                ) {
                    continue;
                }

                // Latch immediately after VWAP filter passes (matching engine.py:670-673).
                if is_long {
                    attempted_long = true;
                } else {
                    attempted_short = true;
                }

                let raw_entry = opens[gi_next];
                let trig_vol = vols[gi];
                let next_tod_avg_vol = avg_bar_vols_tod[gi_next];
                let causal_entry_vol = if next_tod_avg_vol.is_finite() {
                    trig_vol.min(next_tod_avg_vol)
                } else {
                    trig_vol
                };

                let mut stop_price = if is_long {
                    session_low - p.stop_buffer_atr * atr14
                } else {
                    session_high + p.stop_buffer_atr * atr14
                };
                let mut risk_per_share = if is_long {
                    raw_entry - stop_price
                } else {
                    stop_price - raw_entry
                };
                if risk_per_share > p.max_stop_atr * atr14 {
                    stop_price = if is_long {
                        b_low - p.stop_buffer_atr * atr14
                    } else {
                        b_high + p.stop_buffer_atr * atr14
                    };
                    risk_per_share = if is_long {
                        raw_entry - stop_price
                    } else {
                        stop_price - raw_entry
                    };
                }
                if risk_per_share <= 0.0 || risk_per_share > p.max_stop_atr * atr14 {
                    continue;
                }

                let mut vwap_dist_atr = if is_long {
                    (b_close - b_vwap) / atr14
                } else {
                    (b_vwap - b_close) / atr14
                };
                if !vwap_dist_atr.is_finite() {
                    vwap_dist_atr = 0.0;
                }

                let risk_shares = py_floordiv_pos(p.dollar_risk, risk_per_share);
                let max_vol_shares = if causal_entry_vol.is_finite() {
                    (causal_entry_vol * p.max_bar_vol_pct).trunc() as i64
                } else {
                    0
                };
                let shares = risk_shares.min(max_vol_shares);
                if shares <= 0 {
                    continue;
                }

                // _simulate_position
                let entry_idx = i + 1;
                let entry_ts_ns = ts_ns[gi_next];
                let entry_price = raw_entry;
                let entry_slip = compute_slippage_per_share(
                    entry_price,
                    atr14,
                    p.slippage_bps,
                    p.slippage_atr_mult,
                    p.stop_slippage_mult,
                    false,
                );
                let entry_fill = if is_long {
                    entry_price + entry_slip
                } else {
                    entry_price - entry_slip
                };

                let target_1 = if is_long {
                    entry_price + p.scale1_r * risk_per_share
                } else {
                    entry_price - p.scale1_r * risk_per_share
                };
                let target_2 = if is_long {
                    entry_price + p.scale2_r * risk_per_share
                } else {
                    entry_price - p.scale2_r * risk_per_share
                };

                let mut remaining = shares;
                let mut active_stop = stop_price;
                let mut scale1_hit = false;
                let mut scale2_hit = false;
                let mut gross_pnl = 0.0;
                let mut total_commission = (shares as f64) * p.commission_per_share;
                let mut mfe_r = 0.0_f64;
                let mut mae_r = 0.0_f64;
                let mut bars_held = 0i64;
                let mut exit_ts_ns = entry_ts_ns + bar_delta_ns;
                let mut exit_reason: &'static str = "eod_flatten";

                let last_idx = n_bars - 1;
                for (k, &gk) in idxs.iter().enumerate().skip(entry_idx) {
                    bars_held += 1;
                    let k_open = opens[gk];
                    let k_high = highs[gk];
                    let k_low = lows[gk];
                    let k_close = closes[gk];
                    let k_ema = emas[gk];
                    let k_time = &bar_times[gk][..];
                    let bar_end_ts_ns = ts_ns[gk] + bar_delta_ns;

                    let fav_exc = if is_long {
                        k_high - entry_price
                    } else {
                        entry_price - k_low
                    };
                    let adv_exc = if is_long {
                        entry_price - k_low
                    } else {
                        k_high - entry_price
                    };
                    mfe_r = mfe_r.max(fav_exc / risk_per_share);
                    mae_r = mae_r.max(adv_exc / risk_per_share);

                    // 1. Active stop-loss evaluated first (with gap handling).
                    let stop_triggered = if is_long {
                        k_low <= active_stop
                    } else {
                        k_high >= active_stop
                    };
                    if stop_triggered {
                        let trigger_px = if is_long {
                            k_open.min(active_stop)
                        } else {
                            k_open.max(active_stop)
                        };
                        let slip = compute_slippage_per_share(
                            trigger_px,
                            atr14,
                            p.slippage_bps,
                            p.slippage_atr_mult,
                            p.stop_slippage_mult,
                            true,
                        );
                        let fill_px = if is_long {
                            trigger_px - slip
                        } else {
                            trigger_px + slip
                        };
                        if remaining > 0 {
                            let pnl = if is_long {
                                (fill_px - entry_fill) * (remaining as f64)
                            } else {
                                (entry_fill - fill_px) * (remaining as f64)
                            };
                            gross_pnl += pnl;
                            total_commission += (remaining as f64) * p.commission_per_share;
                        }
                        exit_ts_ns = bar_end_ts_ns;
                        exit_reason = if scale1_hit {
                            "be_stop"
                        } else {
                            "initial_stop"
                        };
                        break;
                    }

                    // 2. Scale 1 (trade-through required) + move stop to breakeven.
                    if !scale1_hit {
                        let hit_s1 = if is_long {
                            k_high >= target_1 + p.limit_trade_through - 1e-9
                        } else {
                            k_low <= target_1 - p.limit_trade_through + 1e-9
                        };
                        if hit_s1 {
                            let raw_q1 = ((shares as f64) * p.scale1_pct).round_ties_even() as i64;
                            let qty1 = remaining.min(1.max(raw_q1));
                            if qty1 > 0 {
                                let pnl = if is_long {
                                    (target_1 - entry_fill) * (qty1 as f64)
                                } else {
                                    (entry_fill - target_1) * (qty1 as f64)
                                };
                                gross_pnl += pnl;
                                total_commission += (qty1 as f64) * p.commission_per_share;
                                remaining -= qty1;
                            }
                            scale1_hit = true;
                            active_stop = entry_price;
                            if remaining <= 0 {
                                exit_ts_ns = bar_end_ts_ns;
                                exit_reason = "scale1_full";
                                break;
                            }

                            if p.conservative_same_bar_be {
                                let be_breach = if k == entry_idx {
                                    if is_long {
                                        k_low < active_stop
                                    } else {
                                        k_high > active_stop
                                    }
                                } else if is_long {
                                    k_low <= active_stop
                                } else {
                                    k_high >= active_stop
                                };
                                if be_breach {
                                    let slip = compute_slippage_per_share(
                                        active_stop,
                                        atr14,
                                        p.slippage_bps,
                                        p.slippage_atr_mult,
                                        p.stop_slippage_mult,
                                        true,
                                    );
                                    let fill_px = if is_long {
                                        active_stop - slip
                                    } else {
                                        active_stop + slip
                                    };
                                    if remaining > 0 {
                                        let pnl = if is_long {
                                            (fill_px - entry_fill) * (remaining as f64)
                                        } else {
                                            (entry_fill - fill_px) * (remaining as f64)
                                        };
                                        gross_pnl += pnl;
                                        total_commission +=
                                            (remaining as f64) * p.commission_per_share;
                                    }
                                    exit_ts_ns = bar_end_ts_ns;
                                    exit_reason = "same_bar_be_stop";
                                    break;
                                }
                            }
                        }
                    }

                    // 3. Scale 2 (trade-through required) -> activate EMA runner trail.
                    if scale1_hit && !scale2_hit && remaining > 0 {
                        let hit_s2 = if is_long {
                            k_high >= target_2 + p.limit_trade_through - 1e-9
                        } else {
                            k_low <= target_2 - p.limit_trade_through + 1e-9
                        };
                        if hit_s2 {
                            let raw_q2 = ((shares as f64) * p.scale2_pct).round_ties_even() as i64;
                            let qty2 = remaining.min(1.max(raw_q2));
                            if qty2 > 0 {
                                let pnl = if is_long {
                                    (target_2 - entry_fill) * (qty2 as f64)
                                } else {
                                    (entry_fill - target_2) * (qty2 as f64)
                                };
                                gross_pnl += pnl;
                                total_commission += (qty2 as f64) * p.commission_per_share;
                                remaining -= qty2;
                            }
                            scale2_hit = true;
                            if remaining <= 0 {
                                exit_ts_ns = bar_end_ts_ns;
                                exit_reason = "scale2_full";
                                break;
                            }
                        }
                    }

                    // 4. Time Stop.
                    if bars_held == p.time_stop_bars
                        && !scale1_hit
                        && mfe_r < p.time_stop_min_mfe_r
                        && remaining > 0
                    {
                        let slip = compute_slippage_per_share(
                            k_close,
                            atr14,
                            p.slippage_bps,
                            p.slippage_atr_mult,
                            p.stop_slippage_mult,
                            false,
                        );
                        let fill_px = if is_long {
                            k_close - slip
                        } else {
                            k_close + slip
                        };
                        let pnl = if is_long {
                            (fill_px - entry_fill) * (remaining as f64)
                        } else {
                            (entry_fill - fill_px) * (remaining as f64)
                        };
                        gross_pnl += pnl;
                        total_commission += (remaining as f64) * p.commission_per_share;
                        exit_ts_ns = bar_end_ts_ns;
                        exit_reason = "time_stop";
                        break;
                    }

                    // 5. Runner EMA close trail once Scale 2 completes.
                    if scale2_hit && remaining > 0 && k_ema.is_finite() {
                        let ema_breach = if is_long {
                            k_close < k_ema
                        } else {
                            k_close > k_ema
                        };
                        if ema_breach {
                            let slip = compute_slippage_per_share(
                                k_close,
                                atr14,
                                p.slippage_bps,
                                p.slippage_atr_mult,
                                p.stop_slippage_mult,
                                false,
                            );
                            let fill_px = if is_long {
                                k_close - slip
                            } else {
                                k_close + slip
                            };
                            let pnl = if is_long {
                                (fill_px - entry_fill) * (remaining as f64)
                            } else {
                                (entry_fill - fill_px) * (remaining as f64)
                            };
                            gross_pnl += pnl;
                            total_commission += (remaining as f64) * p.commission_per_share;
                            exit_ts_ns = bar_end_ts_ns;
                            exit_reason = "ema_trail";
                            break;
                        }
                    }

                    // 6. Hard EOD flatten (or final session bar).
                    if (k_time >= p.eod_flatten_time || k == last_idx) && remaining > 0 {
                        let slip = compute_slippage_per_share(
                            k_close,
                            atr14,
                            p.slippage_bps,
                            p.slippage_atr_mult,
                            p.stop_slippage_mult,
                            false,
                        );
                        let fill_px = if is_long {
                            k_close - slip
                        } else {
                            k_close + slip
                        };
                        let pnl = if is_long {
                            (fill_px - entry_fill) * (remaining as f64)
                        } else {
                            (entry_fill - fill_px) * (remaining as f64)
                        };
                        gross_pnl += pnl;
                        total_commission += (remaining as f64) * p.commission_per_share;
                        exit_ts_ns = bar_end_ts_ns;
                        exit_reason = "eod_flatten";
                        break;
                    }
                }

                let actual_dollar_risk = (shares as f64) * risk_per_share;
                let net_pnl = gross_pnl - total_commission;
                let r_multiple = if actual_dollar_risk > 0.0 {
                    net_pnl / actual_dollar_risk
                } else {
                    0.0
                };

                trades.push(SimTrade {
                    is_long,
                    date_ord,
                    trigger_ts_ns: ts_ns[gi],
                    entry_ts_ns,
                    exit_ts_ns,
                    entry_price,
                    entry_fill_price: entry_fill,
                    stop_price,
                    risk_per_share,
                    atr14,
                    session_rvol: b_sess_rvol,
                    bar_rvol: b_bar_rvol,
                    vwap_dist_atr,
                    disp_atr,
                    shares,
                    risk_shares,
                    max_vol_shares,
                    volume_capped: max_vol_shares < risk_shares,
                    planned_dollar_risk: p.dollar_risk,
                    actual_dollar_risk,
                    gross_pnl,
                    commission: total_commission,
                    net_pnl,
                    r_multiple,
                    mfe_r,
                    mae_r,
                    bars_held,
                    scale1_hit,
                    scale2_hit,
                    exit_reason,
                    entry_notional: (shares as f64) * entry_price,
                });
            }
        }
    }

    trades
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn simulate_equities_ticker_fast<'py>(
    py: Python<'py>,
    ts_ns_buf: &Bound<'_, PyAny>,
    opens_buf: &Bound<'_, PyAny>,
    highs_buf: &Bound<'_, PyAny>,
    lows_buf: &Bound<'_, PyAny>,
    closes_buf: &Bound<'_, PyAny>,
    vols_buf: &Bound<'_, PyAny>,
    atr14_buf: &Bound<'_, PyAny>,
    rth_open_buf: &Bound<'_, PyAny>,
    vwaps_buf: &Bound<'_, PyAny>,
    avg_bar_vols_tod_buf: &Bound<'_, PyAny>,
    sess_rvols_buf: &Bound<'_, PyAny>,
    bar_rvols_buf: &Bound<'_, PyAny>,
    emas_buf: &Bound<'_, PyAny>,
    valid_session_buf: &Bound<'_, PyAny>,
    bar_minutes: i64,
    trigger_start_time: &str,
    trigger_end_time: &str,
    eod_flatten_time: &str,
    min_disp_atr: f64,
    max_disp_atr: f64,
    min_session_rvol: f64,
    min_bar_rvol: f64,
    vwap_mode: &str,
    min_vwap_clearance_atr: f64,
    stop_buffer_atr: f64,
    max_stop_atr: f64,
    scale1_r: f64,
    scale1_pct: f64,
    scale2_r: f64,
    scale2_pct: f64,
    time_stop_bars: i64,
    time_stop_min_mfe_r: f64,
    dollar_risk: f64,
    max_bar_vol_pct: f64,
    slippage_bps: f64,
    slippage_atr_mult: f64,
    stop_slippage_mult: f64,
    commission_per_share: f64,
    limit_trade_through: f64,
    conservative_same_bar_be: bool,
) -> PyResult<Vec<Bound<'py, PyTuple>>> {
    // Validate ALL scalar parameters BEFORE loading or checking empty buffers.
    if bar_minutes <= 0 {
        return Err(PyValueError::new_err(format!(
            "bar_minutes must be > 0, got {bar_minutes}"
        )));
    }
    if time_stop_bars <= 0 {
        return Err(PyValueError::new_err(format!(
            "time_stop_bars must be > 0, got {time_stop_bars}"
        )));
    }
    let parsed_vwap_mode = VwapMode::parse(vwap_mode)?;

    let finite_checks = [
        ("min_disp_atr", min_disp_atr),
        ("max_disp_atr", max_disp_atr),
        ("min_session_rvol", min_session_rvol),
        ("min_bar_rvol", min_bar_rvol),
        ("min_vwap_clearance_atr", min_vwap_clearance_atr),
        ("stop_buffer_atr", stop_buffer_atr),
        ("max_stop_atr", max_stop_atr),
        ("scale1_r", scale1_r),
        ("scale1_pct", scale1_pct),
        ("scale2_r", scale2_r),
        ("scale2_pct", scale2_pct),
        ("time_stop_min_mfe_r", time_stop_min_mfe_r),
        ("dollar_risk", dollar_risk),
        ("max_bar_vol_pct", max_bar_vol_pct),
        ("slippage_bps", slippage_bps),
        ("slippage_atr_mult", slippage_atr_mult),
        ("stop_slippage_mult", stop_slippage_mult),
        ("commission_per_share", commission_per_share),
        ("limit_trade_through", limit_trade_through),
    ];
    for (name, val) in finite_checks {
        if !val.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{name} must be finite, got {val}"
            )));
        }
    }
    if dollar_risk < 0.0
        || max_bar_vol_pct < 0.0
        || slippage_bps < 0.0
        || slippage_atr_mult < 0.0
        || stop_slippage_mult < 0.0
        || commission_per_share < 0.0
        || limit_trade_through < 0.0
        || scale1_pct < 0.0
        || scale2_pct < 0.0
    {
        return Err(PyValueError::new_err(
            "risk/sizing/cost/scale_pct parameters must be >= 0",
        ));
    }
    if scale1_r <= 0.0 || scale2_r <= 0.0 || max_stop_atr <= 0.0 {
        return Err(PyValueError::new_err(
            "scale1_r, scale2_r, and max_stop_atr must be > 0",
        ));
    }
    if min_disp_atr > max_disp_atr {
        return Err(PyValueError::new_err(format!(
            "min_disp_atr ({min_disp_atr}) must be <= max_disp_atr ({max_disp_atr})"
        )));
    }

    let ts = load_py_buffer::<i64>(ts_ns_buf, "ts_ns")?;
    let opens = load_py_buffer::<f64>(opens_buf, "opens")?;
    let highs = load_py_buffer::<f64>(highs_buf, "highs")?;
    let lows = load_py_buffer::<f64>(lows_buf, "lows")?;
    let closes = load_py_buffer::<f64>(closes_buf, "closes")?;
    let vols = load_py_buffer::<f64>(vols_buf, "vols")?;
    let atr14 = load_py_buffer::<f64>(atr14_buf, "atr14")?;
    let rth_open = load_py_buffer::<f64>(rth_open_buf, "rth_open")?;
    let vwaps = load_py_buffer::<f64>(vwaps_buf, "vwaps")?;
    let avg_bar_vols_tod = load_py_buffer::<f64>(avg_bar_vols_tod_buf, "avg_bar_vols_tod")?;
    let sess_rvols = load_py_buffer::<f64>(sess_rvols_buf, "sess_rvols")?;
    let bar_rvols = load_py_buffer::<f64>(bar_rvols_buf, "bar_rvols")?;
    let emas = load_py_buffer::<f64>(emas_buf, "emas")?;
    let valid_session = load_py_buffer::<u8>(valid_session_buf, "valid_session")?;

    let n = ts.len();
    check_same_len(n, opens.len(), "opens")?;
    check_same_len(n, highs.len(), "highs")?;
    check_same_len(n, lows.len(), "lows")?;
    check_same_len(n, closes.len(), "closes")?;
    check_same_len(n, vols.len(), "vols")?;
    check_same_len(n, atr14.len(), "atr14")?;
    check_same_len(n, rth_open.len(), "rth_open")?;
    check_same_len(n, vwaps.len(), "vwaps")?;
    check_same_len(n, avg_bar_vols_tod.len(), "avg_bar_vols_tod")?;
    check_same_len(n, sess_rvols.len(), "sess_rvols")?;
    check_same_len(n, bar_rvols.len(), "bar_rvols")?;
    check_same_len(n, emas.len(), "emas")?;
    check_same_len(n, valid_session.len(), "valid_session")?;

    if n == 0 {
        return Ok(Vec::new());
    }

    let params = EquitiesSimParams {
        bar_minutes,
        trigger_start_time: trigger_start_time.as_bytes(),
        trigger_end_time: trigger_end_time.as_bytes(),
        eod_flatten_time: eod_flatten_time.as_bytes(),
        min_disp_atr,
        max_disp_atr,
        min_session_rvol,
        min_bar_rvol,
        vwap_mode: parsed_vwap_mode,
        min_vwap_clearance_atr,
        stop_buffer_atr,
        max_stop_atr,
        scale1_r,
        scale1_pct,
        scale2_r,
        scale2_pct,
        time_stop_bars,
        time_stop_min_mfe_r,
        dollar_risk,
        max_bar_vol_pct,
        slippage_bps,
        slippage_atr_mult,
        stop_slippage_mult,
        commission_per_share,
        limit_trade_through,
        conservative_same_bar_be,
    };

    let trades = simulate_equities_ticker_impl(
        ts.as_slice(),
        opens.as_slice(),
        highs.as_slice(),
        lows.as_slice(),
        closes.as_slice(),
        vols.as_slice(),
        atr14.as_slice(),
        rth_open.as_slice(),
        vwaps.as_slice(),
        avg_bar_vols_tod.as_slice(),
        sess_rvols.as_slice(),
        bar_rvols.as_slice(),
        emas.as_slice(),
        valid_session.as_slice(),
        params,
    );

    let mut out = Vec::with_capacity(trades.len());
    for t in trades {
        let items = [
            t.is_long.into_pyobject(py)?.to_owned().into_any(),
            t.date_ord.into_pyobject(py)?.into_any(),
            t.trigger_ts_ns.into_pyobject(py)?.into_any(),
            t.entry_ts_ns.into_pyobject(py)?.into_any(),
            t.exit_ts_ns.into_pyobject(py)?.into_any(),
            t.entry_price.into_pyobject(py)?.into_any(),
            t.entry_fill_price.into_pyobject(py)?.into_any(),
            t.stop_price.into_pyobject(py)?.into_any(),
            t.risk_per_share.into_pyobject(py)?.into_any(),
            t.atr14.into_pyobject(py)?.into_any(),
            t.session_rvol.into_pyobject(py)?.into_any(),
            t.bar_rvol.into_pyobject(py)?.into_any(),
            t.vwap_dist_atr.into_pyobject(py)?.into_any(),
            t.disp_atr.into_pyobject(py)?.into_any(),
            t.shares.into_pyobject(py)?.into_any(),
            t.risk_shares.into_pyobject(py)?.into_any(),
            t.max_vol_shares.into_pyobject(py)?.into_any(),
            t.volume_capped.into_pyobject(py)?.to_owned().into_any(),
            t.planned_dollar_risk.into_pyobject(py)?.into_any(),
            t.actual_dollar_risk.into_pyobject(py)?.into_any(),
            t.gross_pnl.into_pyobject(py)?.into_any(),
            t.commission.into_pyobject(py)?.into_any(),
            t.net_pnl.into_pyobject(py)?.into_any(),
            t.r_multiple.into_pyobject(py)?.into_any(),
            t.mfe_r.into_pyobject(py)?.into_any(),
            t.mae_r.into_pyobject(py)?.into_any(),
            t.bars_held.into_pyobject(py)?.into_any(),
            t.scale1_hit.into_pyobject(py)?.to_owned().into_any(),
            t.scale2_hit.into_pyobject(py)?.to_owned().into_any(),
            t.exit_reason.into_pyobject(py)?.into_any(),
            t.entry_notional.into_pyobject(py)?.into_any(),
        ];
        out.push(PyTuple::new(py, items)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calendar::et_civil_time_to_utc_ns;

    #[test]
    fn test_py_floordiv_pos_ieee754_parity() {
        // Matches CPython Objects/floatobject.c::float_divmod identically.
        assert_eq!(py_floordiv_pos(100.0, 0.2), 499);
        assert_eq!(py_floordiv_pos(100.0, 0.25), 400);
        assert_eq!(py_floordiv_pos(0.0, 0.5), 0);
        assert_eq!(py_floordiv_pos(100.0, 3.0), 33);
        // CARR regression: (v - m) / w rounds slightly below 118.0 -> 117.
        assert_eq!(py_floordiv_pos(100.0, 0.852_873_431_904_164_6), 117);
        // Exact integer multiples and non-positive/non-finite guards.
        assert_eq!(py_floordiv_pos(12.0, 4.0), 3);
        assert_eq!(py_floordiv_pos(1000.0, 0.5), 2000);
        assert_eq!(py_floordiv_pos(-1.0, 0.5), 0);
        assert_eq!(py_floordiv_pos(1.0, 0.0), 0);
        assert_eq!(py_floordiv_pos(f64::NAN, 1.0), 0);
        assert_eq!(py_floordiv_pos(f64::INFINITY, 1.0), 0);
        // Boundary cases around k - 1e-15, k + 1e-15, and k + 0.5.
        let k = 10.0_f64;
        assert_eq!(py_floordiv_pos(k - 1e-15, 1.0), 9);
        assert_eq!(py_floordiv_pos(k + 1e-15, 1.0), 10);
        assert_eq!(py_floordiv_pos(k + 0.5, 1.0), 10);
        assert_eq!(py_floordiv_pos(k + 0.5, 1.0_f64.next_up()), 10);
        assert_eq!(py_floordiv_pos(k + 0.5 + 1e-12, 1.0), 10);
    }

    #[test]
    fn test_round_ties_even_parity() {
        assert_eq!((2.5_f64).round_ties_even() as i64, 2);
        assert_eq!((3.5_f64).round_ties_even() as i64, 4);
        assert_eq!((5.0_f64 * 0.5).round_ties_even() as i64, 2);
        assert_eq!((3.0_f64 * 0.5).round_ties_even() as i64, 2);
    }

    #[test]
    fn test_prepare_equities_features_atr_and_tod_rvol() {
        // 3 sessions, 2 bars each (09:30 and 09:35 ET).
        let ts = [
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 30, 0),
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 35, 0),
            et_civil_time_to_utc_ns(2024, 6, 11, 9, 30, 0),
            et_civil_time_to_utc_ns(2024, 6, 11, 9, 35, 0),
            et_civil_time_to_utc_ns(2024, 6, 12, 9, 30, 0),
            et_civil_time_to_utc_ns(2024, 6, 12, 9, 35, 0),
        ];
        let o = [100.0, 101.0, 103.0, 104.0, 102.0, 103.0];
        let h = [102.0, 103.0, 105.0, 106.0, 104.0, 105.0];
        let l = [99.0, 100.0, 102.0, 103.0, 101.0, 102.0];
        let c = [101.0, 102.0, 104.0, 105.0, 103.0, 104.0];
        let v = [100.0, 200.0, 300.0, 400.0, 200.0, 600.0];

        // atr_period=2, rvol_lookback=2, rvol_min=1, ema_period=2
        let feat = prepare_equities_features_impl(
            &ts, &o, &h, &l, &c, &v, 2, 2, 1, 2, 4, 2, 252, 0.05, 3.0,
        );
        // Day 0: TR=103-99=4 (ewma=4, valid=1 < 2 -> NaN). Shifted into day 0 -> NaN, day 1 -> NaN.
        assert!(feat.atr14[0].is_nan());
        assert!(feat.atr14[2].is_nan());
        // Day 1: dh=106, dl=102, prev_c=102 -> TR=max(4,4,0)=4. ewma=0.5*4+0.5*4=4. Shifted into day 2.
        assert!((feat.atr14[4] - 4.0).abs() < 1e-12);
        assert_eq!(feat.valid_session, vec![0, 0, 0, 0, 1, 1]);
        // rth_open
        assert!((feat.rth_open[0] - 100.0).abs() < 1e-12);
        assert!((feat.rth_open[1] - 100.0).abs() < 1e-12);
        // ToD RVOL at 09:30: day 0 -> NaN; day 1 -> 300/100=3.0; day 2 -> 200/mean(100,300)=1.0
        assert!(feat.bar_rvol[0].is_nan());
        assert!((feat.bar_rvol[2] - 3.0).abs() < 1e-12);
        assert!((feat.bar_rvol[4] - 1.0).abs() < 1e-12);
        // session_rvol at 09:35: day 1 -> (300+400)/(100+200)=7/3; day 2 -> (200+600)/mean(300,700)=1.6
        assert!((feat.session_rvol[3] - 7.0 / 3.0).abs() < 1e-12);
        assert!((feat.session_rvol[5] - 1.6).abs() < 1e-12);
        // EMA(span=2 -> alpha=2/3): ema[0]=101, ema[1]=(1/3)*101+(2/3)*102
        assert!((feat.ema_runner[0] - 101.0).abs() < 1e-12);
        assert!((feat.ema_runner[1] - (101.0 / 3.0 + 204.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn test_conservative_same_bar_be_marubozu_vs_wick() {
        // 4 bars: 09:30 dip below rth_open(100), 09:35 reclaim close>100 (trigger long),
        // 09:40 entry bar hits target_1 (+1.5R), 09:45 EOD flatten.
        let ts = [
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 30, 0),
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 35, 0),
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 40, 0),
            et_civil_time_to_utc_ns(2024, 6, 10, 9, 45, 0),
        ];
        // rth_open=100, session_low=99, stop_buffer=0 -> stop=99, raw_entry=100 -> risk=1.0, target_1=101.5
        let o = [100.0, 99.5, 100.0, 101.0];
        let h = [100.2, 100.6, 102.0, 101.5];
        let l_marubozu = [99.0, 99.5, 100.0, 100.5]; // low == entry_price on entry bar -> NOT stopped
        let l_wick = [99.0, 99.5, 99.9, 100.5];     // low < entry_price on entry bar -> same_bar_be_stop
        let c = [99.5, 100.5, 101.6, 101.0];
        let v = [100_000.0; 4];
        let atr = [2.0; 4];
        let rth_open = [100.0; 4];
        let vwap = [100.0; 4];
        let avg_vol = [100_000.0; 4];
        let rvol = [2.0; 4];
        let ema = [100.0; 4];
        let valid = [1u8; 4];

        let p = EquitiesSimParams {
            bar_minutes: 5,
            trigger_start_time: b"09:30",
            trigger_end_time: b"11:00",
            eod_flatten_time: b"15:50",
            min_disp_atr: 0.1,
            max_disp_atr: 5.0,
            min_session_rvol: 1.0,
            min_bar_rvol: 1.0,
            vwap_mode: VwapMode::Off,
            min_vwap_clearance_atr: 0.0,
            stop_buffer_atr: 0.0,
            max_stop_atr: 5.0,
            scale1_r: 1.5,
            scale1_pct: 0.5,
            scale2_r: 2.5,
            scale2_pct: 0.25,
            time_stop_bars: 6,
            time_stop_min_mfe_r: 0.5,
            dollar_risk: 100.0,
            max_bar_vol_pct: 0.01,
            slippage_bps: 0.0,
            slippage_atr_mult: 0.0,
            stop_slippage_mult: 1.5,
            commission_per_share: 0.0,
            limit_trade_through: 0.01,
            conservative_same_bar_be: true,
        };

        let t_maru = simulate_equities_ticker_impl(
            &ts, &o, &h, &l_marubozu, &c, &v, &atr, &rth_open, &vwap, &avg_vol, &rvol, &rvol, &ema,
            &valid, p,
        );
        assert_eq!(t_maru.len(), 1);
        assert!(t_maru[0].scale1_hit);
        assert_eq!(t_maru[0].exit_reason, "eod_flatten");

        let t_wick = simulate_equities_ticker_impl(
            &ts, &o, &h, &l_wick, &c, &v, &atr, &rth_open, &vwap, &avg_vol, &rvol, &rvol, &ema,
            &valid, p,
        );
        assert_eq!(t_wick.len(), 1);
        assert!(t_wick[0].scale1_hit);
        assert_eq!(t_wick[0].exit_reason, "same_bar_be_stop");
    }
}
