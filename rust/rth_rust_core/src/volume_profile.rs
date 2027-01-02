//! Causal incremental and batch Volume Profile kernels matching ``profile_and_execution.py``.

use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::npy_mmap::load_py_buffer;

pub type VolumeProfileTuple = (
    Vec<f64>,
    Vec<f64>,
    f64,
    f64,
    f64,
    Vec<f64>,
    Vec<f64>,
    f64,
    f64,
    f64,
);

#[inline]
fn is_exact_pow2(x: f64) -> bool {
    x.is_finite() && x > 0.0 && libm::frexp(x).0 == 0.5
}

#[inline]
fn round_6_ties_even(x: f64) -> f64 {
    let r = (x * 1_000_000.0).round_ties_even() / 1_000_000.0;
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

const MAX_VP_BUCKETS: usize = 10_000_000;
const MAX_VP_BUCKETS_F64: f64 = 10_000_000.0;

fn validate_profile_params_str(
    bucket_size: f64,
    value_area_pct: f64,
    hvn_std_mult: f64,
    lvn_std_mult: f64,
    lvn_percentile: f64,
) -> Result<(), String> {
    if !bucket_size.is_finite() || bucket_size <= 0.0 {
        return Err(format!(
            "bucket_size must be positive and finite, got {bucket_size}"
        ));
    }
    if !value_area_pct.is_finite() || value_area_pct <= 0.0 || value_area_pct > 1.0 {
        return Err(format!(
            "value_area_pct must be finite and in (0, 1], got {value_area_pct}"
        ));
    }
    if !hvn_std_mult.is_finite() {
        return Err(format!(
            "hvn_std_mult must be finite, got {hvn_std_mult}"
        ));
    }
    if !lvn_std_mult.is_finite() {
        return Err(format!(
            "lvn_std_mult must be finite, got {lvn_std_mult}"
        ));
    }
    if !lvn_percentile.is_finite() || !(0.0..=100.0).contains(&lvn_percentile) {
        return Err(format!(
            "lvn_percentile must be finite and in [0, 100], got {lvn_percentile}"
        ));
    }
    Ok(())
}

#[inline]
fn validate_bar_ohlc_str(high: f64, low: f64, close: f64) -> Result<(), String> {
    if !high.is_finite() || !low.is_finite() || !close.is_finite() || high < low {
        return Err(format!(
            "Invalid bar OHLC: high={high}, low={low}, close={close}"
        ));
    }
    let tp = (high + low + close) / 3.0;
    if !tp.is_finite() {
        return Err(format!(
            "Bar typical price overflow: high={high}, low={low}, close={close}"
        ));
    }
    Ok(())
}

fn checked_bucket_grid_str(
    min_price: f64,
    max_price: f64,
    bucket_size: f64,
) -> Result<(f64, f64, usize), String> {
    if !min_price.is_finite() || !max_price.is_finite() || max_price < min_price {
        return Err(format!(
            "Invalid volume profile price range: min_price={min_price}, max_price={max_price}"
        ));
    }
    let q_min = (min_price / bucket_size).floor();
    let q_max = (max_price / bucket_size).ceil();
    let q_lo_lim = (i64::MIN / 4) as f64;
    let q_hi_lim = (i64::MAX / 4) as f64;
    if !q_min.is_finite()
        || !q_max.is_finite()
        || !(q_lo_lim..=q_hi_lim).contains(&q_min)
        || !(q_lo_lim..=q_hi_lim).contains(&q_max)
    {
        return Err(format!(
            "Volume profile bucket index out of range for [{min_price}, {max_price}] / {bucket_size}"
        ));
    }
    let start_bucket = q_min * bucket_size;
    let end_bucket = q_max * bucket_size;
    if !start_bucket.is_finite() || !end_bucket.is_finite() {
        return Err(format!(
            "Volume profile bucket bounds overflow for [{min_price}, {max_price}] / {bucket_size}"
        ));
    }
    let raw_steps = ((end_bucket - start_bucket) / bucket_size).round_ties_even();
    if !raw_steps.is_finite() || raw_steps < 0.0 || raw_steps >= MAX_VP_BUCKETS_F64 {
        return Err(format!(
            "Volume profile bucket count exceeds MAX_VP_BUCKETS ({MAX_VP_BUCKETS}) for [{min_price}, {max_price}] / {bucket_size}"
        ));
    }
    let n_buckets = (raw_steps as usize) + 1;
    debug_assert!((1..=MAX_VP_BUCKETS).contains(&n_buckets));
    Ok((start_bucket, end_bucket, n_buckets))
}

#[cfg(test)]
fn checked_bucket_grid(
    min_price: f64,
    max_price: f64,
    bucket_size: f64,
) -> PyResult<(f64, f64, usize)> {
    checked_bucket_grid_str(min_price, max_price, bucket_size).map_err(PyValueError::new_err)
}

#[allow(clippy::too_many_arguments)]
fn fill_volume_buckets_str(
    bucket_vols: &mut [f64],
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    vols: &[f64],
    start_bucket: f64,
    bucket_size: f64,
    n_buckets: usize,
    proportional: bool,
) -> Result<(), String> {
    let n = highs.len();
    let max_idx_f64 = n_buckets.saturating_sub(1) as f64;
    for i in 0..n {
        let v = vols[i];
        if !v.is_finite() || v <= 0.0 {
            continue;
        }
        let hi = highs[i];
        let lo = lows[i];
        let cl = closes[i];
        if proportional && hi > lo {
            let raw_lo = ((lo - start_bucket) / bucket_size).floor();
            let raw_hi = ((hi - start_bucket) / bucket_size).floor();
            if !raw_lo.is_finite() || !raw_hi.is_finite() {
                return Err(format!(
                    "Volume profile proportional bucket index overflow for [{lo}, {hi}]"
                ));
            }
            let idx_lo = raw_lo.max(0.0).min(max_idx_f64) as usize;
            let idx_hi = raw_hi.max(0.0).min(max_idx_f64) as usize;
            if idx_lo <= idx_hi {
                let span = (idx_hi - idx_lo + 1) as f64;
                let share = v / span;
                for slot in &mut bucket_vols[idx_lo..=idx_hi] {
                    *slot += share;
                }
            }
        } else {
            let tp = (hi + lo + cl) / 3.0;
            if !tp.is_finite() {
                return Err(format!(
                    "Bar typical price is not finite: high={hi}, low={lo}, close={cl}"
                ));
            }
            let raw_idx = ((tp - start_bucket) / bucket_size).round_ties_even();
            if !raw_idx.is_finite() {
                return Err(format!(
                    "Volume profile bucket index overflow for typical price {tp}"
                ));
            }
            let idx = raw_idx.max(0.0).min(max_idx_f64) as usize;
            bucket_vols[idx] += v;
        }
    }
    Ok(())
}

fn np_percentile_linear(values: &[f64], percentile: f64) -> f64 {
    let n = values.len();
    if n == 0 {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    if n == 1 {
        return sorted[0];
    }
    let pos = (percentile / 100.0) * ((n - 1) as f64);
    if pos <= 0.0 {
        return sorted[0];
    }
    let max_pos = (n - 1) as f64;
    if pos >= max_pos {
        return sorted[n - 1];
    }
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - (lo as f64);
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

fn build_volume_profile_from_buckets(
    bucket_prices: Vec<f64>,
    bucket_vols: Vec<f64>,
    value_area_pct: f64,
    hvn_std_mult: f64,
    lvn_std_mult: f64,
    lvn_percentile: f64,
) -> VolumeProfileTuple {
    let n_buckets = bucket_prices.len();
    let total_vol: f64 = bucket_vols.iter().copied().sum();
    if total_vol <= 0.0 {
        let mid_b = bucket_prices[n_buckets / 2];
        return (
            bucket_prices,
            bucket_vols,
            mid_b,
            mid_b,
            mid_b,
            Vec::new(),
            Vec::new(),
            0.0,
            0.0,
            0.0,
        );
    }

    // First-max argmax matching numpy.argmax.
    let mut poc_idx = 0usize;
    let mut max_vol = bucket_vols[0];
    for (i, &v) in bucket_vols.iter().enumerate().skip(1) {
        if v > max_vol {
            max_vol = v;
            poc_idx = i;
        }
    }
    let poc_price = bucket_prices[poc_idx];

    let mut va_lo = poc_idx;
    let mut va_hi = poc_idx;
    let mut va_vol = bucket_vols[poc_idx];
    let target_vol = value_area_pct * total_vol;

    while va_vol < target_vol && (va_lo > 0 || va_hi < n_buckets - 1) {
        let mut up_sum = 0.0;
        let mut up_step = 0usize;
        if va_hi < n_buckets - 1 {
            let up_end = n_buckets.min(va_hi + 3);
            up_sum = bucket_vols[va_hi + 1..up_end].iter().copied().sum();
            up_step = up_end - 1 - va_hi;
        }

        let mut dn_sum = 0.0;
        let mut dn_step = 0usize;
        if va_lo > 0 {
            let dn_start = va_lo.saturating_sub(2);
            dn_sum = bucket_vols[dn_start..va_lo].iter().copied().sum();
            dn_step = va_lo - dn_start;
        }

        if up_step == 0 && dn_step == 0 {
            break;
        }
        if up_sum >= dn_sum && up_step > 0 {
            va_hi += up_step;
            va_vol += up_sum;
        } else if dn_step > 0 {
            va_lo -= dn_step;
            va_vol += dn_sum;
        } else {
            va_hi += up_step;
            va_vol += up_sum;
        }
    }

    let vah_price = bucket_prices[va_hi];
    let val_price = bucket_prices[va_lo];

    let mean_vol = total_vol / (n_buckets as f64);
    let var_sum: f64 = bucket_vols
        .iter()
        .map(|&v| {
            let d = v - mean_vol;
            d * d
        })
        .sum();
    let std_vol = (var_sum / (n_buckets as f64)).sqrt();
    let hvn_thresh = mean_vol + hvn_std_mult * std_vol;
    let lvn_thresh = mean_vol - lvn_std_mult * std_vol;
    let p25 = np_percentile_linear(&bucket_vols, lvn_percentile);
    let lvn_cutoff = if lvn_thresh > 0.0 {
        lvn_thresh.max(p25)
    } else {
        p25
    };

    let mut hvns: Vec<f64> = Vec::new();
    for i in 0..n_buckets {
        let v = bucket_vols[i];
        if v >= hvn_thresh && v > 0.0 {
            let left_ok = i == 0 || v >= bucket_vols[i - 1];
            let right_ok = i == n_buckets - 1 || v >= bucket_vols[i + 1];
            if left_ok && right_ok {
                hvns.push(bucket_prices[i]);
            }
        }
    }
    if hvns.is_empty() {
        hvns.push(poc_price);
    }

    let mut lvns: Vec<f64> = Vec::new();
    if n_buckets > 2 {
        for i in 1..(n_buckets - 1) {
            if bucket_vols[i] <= lvn_cutoff {
                lvns.push(bucket_prices[i]);
            }
        }
    }

    (
        bucket_prices,
        bucket_vols,
        poc_price,
        vah_price,
        val_price,
        hvns,
        lvns,
        total_vol,
        mean_vol,
        std_vol,
    )
}

fn empty_profile_tuple() -> VolumeProfileTuple {
    (
        Vec::new(),
        Vec::new(),
        0.0,
        0.0,
        0.0,
        Vec::new(),
        Vec::new(),
        0.0,
        0.0,
        0.0,
    )
}

#[derive(Clone)]
#[pyclass]
pub struct RustIncrementalVolumeProfile {
    bucket_size: f64,
    value_area_pct: f64,
    hvn_std_mult: f64,
    lvn_std_mult: f64,
    lvn_percentile: f64,
    proportional: bool,
    fast_pow2: bool,
    has_bars: bool,
    min_price: f64,
    max_price: f64,
    bucket_vols: HashMap<i64, f64>,
    doji_bars: Vec<(f64, f64)>,
    raw_highs: Vec<f64>,
    raw_lows: Vec<f64>,
    raw_closes: Vec<f64>,
    raw_vols: Vec<f64>,
}

impl RustIncrementalVolumeProfile {
    pub(crate) fn new_inner(
        bucket_size: f64,
        value_area_pct: f64,
        hvn_std_mult: f64,
        lvn_std_mult: f64,
        lvn_percentile: f64,
        proportional: bool,
    ) -> Result<Self, String> {
        validate_profile_params_str(
            bucket_size,
            value_area_pct,
            hvn_std_mult,
            lvn_std_mult,
            lvn_percentile,
        )?;
        let fast_pow2 = proportional && is_exact_pow2(bucket_size);
        Ok(Self {
            bucket_size,
            value_area_pct,
            hvn_std_mult,
            lvn_std_mult,
            lvn_percentile,
            proportional,
            fast_pow2,
            has_bars: false,
            min_price: f64::INFINITY,
            max_price: f64::NEG_INFINITY,
            bucket_vols: HashMap::new(),
            doji_bars: Vec::new(),
            raw_highs: Vec::new(),
            raw_lows: Vec::new(),
            raw_closes: Vec::new(),
            raw_vols: Vec::new(),
        })
    }

    fn push_validated_bar(&mut self, high: f64, low: f64, close: f64, volume: f64) {
        if !self.fast_pow2 {
            self.raw_highs.push(high);
            self.raw_lows.push(low);
            self.raw_closes.push(close);
            self.raw_vols.push(volume);
            return;
        }

        if !volume.is_finite() || volume <= 0.0 {
            return;
        }

        let bs = self.bucket_size;
        if high > low {
            let k_lo = (low / bs).floor() as i64;
            let k_hi = (high / bs).floor() as i64;
            let span = (k_hi - k_lo + 1) as f64;
            let share = volume / span;
            for k in k_lo..=k_hi {
                *self.bucket_vols.entry(k).or_insert(0.0) += share;
            }
        } else {
            let tp = (high + low + close) / 3.0;
            self.doji_bars.push((tp, volume));
        }
    }

    pub(crate) fn add_bar_inner(
        &mut self,
        high: f64,
        low: f64,
        close: f64,
        volume: f64,
    ) -> Result<(), String> {
        validate_bar_ohlc_str(high, low, close)?;
        let (cand_min, cand_max) = if self.has_bars {
            (self.min_price.min(low), self.max_price.max(high))
        } else {
            (low, high)
        };
        checked_bucket_grid_str(cand_min, cand_max, self.bucket_size)?;

        self.has_bars = true;
        self.min_price = cand_min;
        self.max_price = cand_max;
        self.push_validated_bar(high, low, close, volume);
        Ok(())
    }

    pub(crate) fn add_bars_slice_inner(
        &mut self,
        hs: &[f64],
        ls: &[f64],
        cs: &[f64],
        vs: &[f64],
    ) -> Result<(), String> {
        let n = hs.len();
        if ls.len() != n || cs.len() != n || vs.len() != n {
            return Err(format!(
                "Buffer length mismatch: highs={n}, lows={}, closes={}, vols={}",
                ls.len(),
                cs.len(),
                vs.len()
            ));
        }
        if n == 0 {
            return Ok(());
        }
        let mut cand_min = if self.has_bars {
            self.min_price
        } else {
            f64::INFINITY
        };
        let mut cand_max = if self.has_bars {
            self.max_price
        } else {
            f64::NEG_INFINITY
        };
        for i in 0..n {
            let hi = hs[i];
            let lo = ls[i];
            let cl = cs[i];
            validate_bar_ohlc_str(hi, lo, cl)?;
            if lo < cand_min {
                cand_min = lo;
            }
            if hi > cand_max {
                cand_max = hi;
            }
        }
        checked_bucket_grid_str(cand_min, cand_max, self.bucket_size)?;

        self.has_bars = true;
        self.min_price = cand_min;
        self.max_price = cand_max;
        for i in 0..n {
            self.push_validated_bar(hs[i], ls[i], cs[i], vs[i]);
        }
        Ok(())
    }

    pub(crate) fn merge_from_inner(
        &mut self,
        other: &RustIncrementalVolumeProfile,
    ) -> Result<(), String> {
        if !other.has_bars {
            return Ok(());
        }
        let (cand_min, cand_max) = if self.has_bars {
            (
                self.min_price.min(other.min_price),
                self.max_price.max(other.max_price),
            )
        } else {
            (other.min_price, other.max_price)
        };
        checked_bucket_grid_str(cand_min, cand_max, self.bucket_size)?;

        self.has_bars = true;
        self.min_price = cand_min;
        self.max_price = cand_max;
        if self.fast_pow2 && other.fast_pow2 && self.bucket_size == other.bucket_size {
            for (&k, &v) in &other.bucket_vols {
                *self.bucket_vols.entry(k).or_insert(0.0) += v;
            }
            self.doji_bars.extend_from_slice(&other.doji_bars);
        } else {
            self.raw_highs.extend_from_slice(&other.raw_highs);
            self.raw_lows.extend_from_slice(&other.raw_lows);
            self.raw_closes.extend_from_slice(&other.raw_closes);
            self.raw_vols.extend_from_slice(&other.raw_vols);
        }
        Ok(())
    }

    pub(crate) fn snapshot_inner(&self) -> Result<VolumeProfileTuple, String> {
        if !self.has_bars {
            return Ok(empty_profile_tuple());
        }
        let bs = self.bucket_size;
        let (start_bucket, _end_bucket, n_buckets) =
            checked_bucket_grid_str(self.min_price, self.max_price, bs)?;
        let bucket_prices: Vec<f64> = (0..n_buckets)
            .map(|i| round_6_ties_even(start_bucket + (i as f64) * bs))
            .collect();

        let mut bucket_vols = vec![0.0_f64; n_buckets];
        if self.fast_pow2 {
            let k_min = (self.min_price / bs).floor() as i64;
            for i in 0..n_buckets {
                if let Some(&v) = self.bucket_vols.get(&(k_min + i as i64)) {
                    bucket_vols[i] = v;
                }
            }
            let max_idx_f64 = n_buckets.saturating_sub(1) as f64;
            for &(tp, vol) in &self.doji_bars {
                if !tp.is_finite() {
                    return Err(format!("Doji typical price is not finite: {tp}"));
                }
                let raw_idx = ((tp - start_bucket) / bs).round_ties_even();
                if !raw_idx.is_finite() {
                    return Err(format!("Doji bucket index overflow for typical price {tp}"));
                }
                let idx = raw_idx.max(0.0).min(max_idx_f64) as usize;
                bucket_vols[idx] += vol;
            }
        } else {
            fill_volume_buckets_str(
                &mut bucket_vols,
                &self.raw_highs,
                &self.raw_lows,
                &self.raw_closes,
                &self.raw_vols,
                start_bucket,
                bs,
                n_buckets,
                self.proportional,
            )?;
        }

        Ok(build_volume_profile_from_buckets(
            bucket_prices,
            bucket_vols,
            self.value_area_pct,
            self.hvn_std_mult,
            self.lvn_std_mult,
            self.lvn_percentile,
        ))
    }

    #[cfg(test)]
    fn add_bars_slice_impl(
        &mut self,
        hs: &[f64],
        ls: &[f64],
        cs: &[f64],
        vs: &[f64],
    ) -> PyResult<()> {
        self.add_bars_slice_inner(hs, ls, cs, vs)
            .map_err(PyValueError::new_err)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_volume_profile_slice_inner(
    hs: &[f64],
    ls: &[f64],
    cs: &[f64],
    vs: &[f64],
    bucket_size: f64,
    value_area_pct: f64,
    hvn_std_mult: f64,
    lvn_std_mult: f64,
    lvn_percentile: f64,
    proportional: bool,
) -> Result<VolumeProfileTuple, String> {
    validate_profile_params_str(
        bucket_size,
        value_area_pct,
        hvn_std_mult,
        lvn_std_mult,
        lvn_percentile,
    )?;
    let n = hs.len();
    if ls.len() != n || cs.len() != n || vs.len() != n {
        return Err(format!(
            "Buffer length mismatch: highs={n}, lows={}, closes={}, vols={}",
            ls.len(),
            cs.len(),
            vs.len()
        ));
    }
    if n == 0 {
        return Ok(empty_profile_tuple());
    }
    let mut min_price = f64::INFINITY;
    let mut max_price = f64::NEG_INFINITY;
    for i in 0..n {
        let hi = hs[i];
        let lo = ls[i];
        let cl = cs[i];
        validate_bar_ohlc_str(hi, lo, cl)?;
        if lo < min_price {
            min_price = lo;
        }
        if hi > max_price {
            max_price = hi;
        }
    }
    let (start_bucket, _end_bucket, n_buckets) =
        checked_bucket_grid_str(min_price, max_price, bucket_size)?;
    let bucket_prices: Vec<f64> = (0..n_buckets)
        .map(|i| round_6_ties_even(start_bucket + (i as f64) * bucket_size))
        .collect();
    let mut bucket_vols = vec![0.0_f64; n_buckets];
    fill_volume_buckets_str(
        &mut bucket_vols,
        hs,
        ls,
        cs,
        vs,
        start_bucket,
        bucket_size,
        n_buckets,
        proportional,
    )?;
    Ok(build_volume_profile_from_buckets(
        bucket_prices,
        bucket_vols,
        value_area_pct,
        hvn_std_mult,
        lvn_std_mult,
        lvn_percentile,
    ))
}

#[pymethods]
impl RustIncrementalVolumeProfile {
    #[new]
    #[pyo3(signature = (
        bucket_size=0.25,
        value_area_pct=0.70,
        hvn_std_mult=1.0,
        lvn_std_mult=0.5,
        lvn_percentile=25.0,
        proportional=true,
    ))]
    pub fn new(
        bucket_size: f64,
        value_area_pct: f64,
        hvn_std_mult: f64,
        lvn_std_mult: f64,
        lvn_percentile: f64,
        proportional: bool,
    ) -> PyResult<Self> {
        Self::new_inner(
            bucket_size,
            value_area_pct,
            hvn_std_mult,
            lvn_std_mult,
            lvn_percentile,
            proportional,
        )
        .map_err(PyValueError::new_err)
    }

    pub fn add_bar(&mut self, high: f64, low: f64, close: f64, volume: f64) -> PyResult<()> {
        self.add_bar_inner(high, low, close, volume)
            .map_err(PyValueError::new_err)
    }

    pub fn add_bars_slice(
        &mut self,
        highs_buf: &Bound<'_, PyAny>,
        lows_buf: &Bound<'_, PyAny>,
        closes_buf: &Bound<'_, PyAny>,
        vols_buf: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let highs = load_py_buffer::<f64>(highs_buf, "highs")?;
        let lows = load_py_buffer::<f64>(lows_buf, "lows")?;
        let closes = load_py_buffer::<f64>(closes_buf, "closes")?;
        let vols = load_py_buffer::<f64>(vols_buf, "vols")?;
        self.add_bars_slice_inner(
            highs.as_slice(),
            lows.as_slice(),
            closes.as_slice(),
            vols.as_slice(),
        )
        .map_err(PyValueError::new_err)
    }

    pub fn merge_from(&mut self, other: &RustIncrementalVolumeProfile) -> PyResult<()> {
        self.merge_from_inner(other).map_err(PyValueError::new_err)
    }

    pub fn clone_profile(&self) -> Self {
        self.clone()
    }

    pub fn snapshot(&self) -> PyResult<VolumeProfileTuple> {
        self.snapshot_inner().map_err(PyValueError::new_err)
    }
}

#[pyfunction]
#[pyo3(signature = (
    highs_buf,
    lows_buf,
    closes_buf,
    vols_buf,
    bucket_size=0.25,
    value_area_pct=0.70,
    hvn_std_mult=1.0,
    lvn_std_mult=0.5,
    lvn_percentile=25.0,
    proportional=true,
))]
#[allow(clippy::too_many_arguments)]
pub fn compute_volume_profile_arrays(
    highs_buf: &Bound<'_, PyAny>,
    lows_buf: &Bound<'_, PyAny>,
    closes_buf: &Bound<'_, PyAny>,
    vols_buf: &Bound<'_, PyAny>,
    bucket_size: f64,
    value_area_pct: f64,
    hvn_std_mult: f64,
    lvn_std_mult: f64,
    lvn_percentile: f64,
    proportional: bool,
) -> PyResult<VolumeProfileTuple> {
    let highs = load_py_buffer::<f64>(highs_buf, "highs")?;
    let lows = load_py_buffer::<f64>(lows_buf, "lows")?;
    let closes = load_py_buffer::<f64>(closes_buf, "closes")?;
    let vols = load_py_buffer::<f64>(vols_buf, "vols")?;
    compute_volume_profile_slice_inner(
        highs.as_slice(),
        lows.as_slice(),
        closes.as_slice(),
        vols.as_slice(),
        bucket_size,
        value_area_pct,
        hvn_std_mult,
        lvn_std_mult,
        lvn_percentile,
        proportional,
    )
    .map_err(PyValueError::new_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pow2_vs_non_pow2_and_proportional() {
        let mut p_pow2 = RustIncrementalVolumeProfile::new(0.25, 0.70, 1.0, 0.5, 25.0, true).unwrap();
        let mut p_non = RustIncrementalVolumeProfile::new(0.10, 0.70, 1.0, 0.5, 25.0, true).unwrap();
        let mut p_tp = RustIncrementalVolumeProfile::new(0.25, 0.70, 1.0, 0.5, 25.0, false).unwrap();

        let bars = [
            (101.0, 100.0, 100.5, 1000.0),
            (100.5, 100.5, 100.5, 200.0), // doji
            (101.25, 100.75, 101.0, 500.0),
            (102.0, 101.0, 101.5, 0.0),       // zero vol
            (102.0, 101.0, 101.5, f64::NAN),  // NaN vol
        ];
        for (h, l, c, v) in bars {
            p_pow2.add_bar(h, l, c, v).unwrap();
            p_non.add_bar(h, l, c, v).unwrap();
            p_tp.add_bar(h, l, c, v).unwrap();
        }

        let s_pow2 = p_pow2.snapshot().unwrap();
        let s_non = p_non.snapshot().unwrap();
        let s_tp = p_tp.snapshot().unwrap();
        assert!((s_pow2.7 - 1700.0).abs() < 1e-9);
        assert!((s_non.7 - 1700.0).abs() < 1e-9);
        assert!((s_tp.7 - 1700.0).abs() < 1e-9);
        assert!(s_pow2.4 <= s_pow2.2 && s_pow2.2 <= s_pow2.3); // val <= poc <= vah
        assert!(!s_pow2.5.is_empty());
        assert!(!s_non.5.is_empty());
        assert_eq!(s_tp.2, 100.5);
    }

    #[test]
    fn test_merge_and_clone_profile() {
        let mut p1 = RustIncrementalVolumeProfile::new(0.25, 0.70, 1.0, 0.5, 25.0, true).unwrap();
        let mut p2 = RustIncrementalVolumeProfile::new(0.25, 0.70, 1.0, 0.5, 25.0, true).unwrap();
        p1.add_bar(101.0, 100.0, 100.5, 400.0).unwrap();
        p2.add_bar(101.5, 100.5, 101.0, 600.0).unwrap();
        p2.add_bar(100.75, 100.75, 100.75, 250.0).unwrap(); // doji

        let p1_clone = p1.clone_profile();
        p1.merge_from(&p2).unwrap();

        let mut expected = RustIncrementalVolumeProfile::new(0.25, 0.70, 1.0, 0.5, 25.0, true).unwrap();
        expected.add_bar(101.0, 100.0, 100.5, 400.0).unwrap();
        expected.add_bar(101.5, 100.5, 101.0, 600.0).unwrap();
        expected.add_bar(100.75, 100.75, 100.75, 250.0).unwrap();

        let s_merged = p1.snapshot().unwrap();
        let s_exp = expected.snapshot().unwrap();
        let s_orig = p1_clone.snapshot().unwrap();
        assert_eq!(s_orig.7, 400.0);
        assert_eq!(s_merged.0, s_exp.0);
        for (a, b) in s_merged.1.iter().zip(s_exp.1.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        assert_eq!(s_merged.2, s_exp.2);
        assert_eq!(s_merged.3, s_exp.3);
        assert_eq!(s_merged.4, s_exp.4);
    }

    #[test]
    fn test_round_6_ties_even_and_zero_volume() {
        assert_eq!(round_6_ties_even(-0.0), 0.0);
        assert!((round_6_ties_even(1.000_002_5) - 1.000_002).abs() < 1e-12);
        assert!((round_6_ties_even(1.000_003_5) - 1.000_004).abs() < 1e-12);

        let mut p = RustIncrementalVolumeProfile::new(0.25, 0.70, 1.0, 0.5, 25.0, true).unwrap();
        p.add_bar(101.0, 100.0, 100.5, 0.0).unwrap();
        let s = p.snapshot().unwrap();
        assert_eq!(s.7, 0.0);
        assert_eq!(s.2, s.3);
        assert_eq!(s.2, s.4);
        assert!(s.5.is_empty());
        assert!(s.6.is_empty());
    }

    #[test]
    fn test_invalid_params_rejected() {
        assert!(RustIncrementalVolumeProfile::new(0.0, 0.70, 1.0, 0.5, 25.0, true).is_err());
        assert!(RustIncrementalVolumeProfile::new(f64::NAN, 0.70, 1.0, 0.5, 25.0, true).is_err());
        assert!(RustIncrementalVolumeProfile::new(0.25, 0.0, 1.0, 0.5, 25.0, true).is_err());
        assert!(RustIncrementalVolumeProfile::new(0.25, 1.5, 1.0, 0.5, 25.0, true).is_err());
        assert!(RustIncrementalVolumeProfile::new(0.25, 0.70, f64::NAN, 0.5, 25.0, true).is_err());
        assert!(RustIncrementalVolumeProfile::new(0.25, 0.70, f64::INFINITY, 0.5, 25.0, true).is_err());
        assert!(RustIncrementalVolumeProfile::new(0.25, 0.70, 1.0, f64::NEG_INFINITY, 25.0, true).is_err());
        assert!(RustIncrementalVolumeProfile::new(0.25, 0.70, 1.0, 0.5, -0.1, true).is_err());
        assert!(RustIncrementalVolumeProfile::new(0.25, 0.70, 1.0, 0.5, 100.1, true).is_err());
        assert!(RustIncrementalVolumeProfile::new(0.25, 0.70, 1.0, 0.5, f64::NAN, true).is_err());
    }

    #[test]
    fn test_ohlc_validation_bucket_cap_and_atomic_rejection() {
        let mut p = RustIncrementalVolumeProfile::new(0.25, 0.70, 1.0, 0.5, 25.0, true).unwrap();
        p.add_bar(101.0, 100.0, 100.5, 100.0).unwrap();

        // NaN, +/-Inf, high < low, and typical-price overflow are rejected without mutating state
        assert!(p.add_bar(f64::NAN, 100.0, 100.5, 50.0).is_err());
        assert!(p.add_bar(101.0, f64::NEG_INFINITY, 100.5, 50.0).is_err());
        assert!(p.add_bar(101.0, 100.0, f64::INFINITY, 50.0).is_err());
        assert!(p.add_bar(99.0, 100.0, 99.5, 50.0).is_err());
        assert!(p.add_bar(f64::MAX, f64::MAX * 0.5, f64::MAX, 50.0).is_err());
        // Zero-volume bar still validates OHLC and bucket span
        assert!(p.add_bar(f64::NAN, 100.0, 100.5, 0.0).is_err());
        assert!(p.add_bar(10_000_000.0, 100.0, 100.5, 0.0).is_err());

        // MAX_VP_BUCKETS cap
        assert!(checked_bucket_grid(0.0, 2_500_000.0, 0.25).is_err()); // 10_000_001 buckets
        assert_eq!(checked_bucket_grid(0.0, 2_499_999.75, 0.25).unwrap().2, MAX_VP_BUCKETS);

        // Atomic batch rejection leaves prior state intact
        let hs = [102.0, 10_000_000.0];
        let ls = [101.0, 100.0];
        let cs = [101.5, 101.0];
        let vs = [500.0, 500.0];
        assert!(p.add_bars_slice_impl(&hs, &ls, &cs, &vs).is_err());
        let s = p.snapshot().unwrap();
        assert!((s.7 - 100.0).abs() < 1e-12);

        // Atomic batch rejection when second bar has NaN OHLC
        let hs_nan = [102.0, f64::NAN];
        let ls_nan = [101.0, 100.0];
        let cs_nan = [101.5, 101.0];
        let vs_nan = [500.0, 500.0];
        assert!(p.add_bars_slice_impl(&hs_nan, &ls_nan, &cs_nan, &vs_nan).is_err());
        let s2 = p.snapshot().unwrap();
        assert!((s2.7 - 100.0).abs() < 1e-12);

        // Atomic merge_from rejection leaves self intact
        let mut p_far = RustIncrementalVolumeProfile::new(0.25, 0.70, 1.0, 0.5, 25.0, true).unwrap();
        p_far.add_bar(10_000_001.0, 10_000_000.0, 10_000_000.5, 200.0).unwrap();
        assert!(p.merge_from(&p_far).is_err());
        let s3 = p.snapshot().unwrap();
        assert!((s3.7 - 100.0).abs() < 1e-12);
    }
}
