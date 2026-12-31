//! Pure stateless Black-Scholes pricing, analytical Greeks, and exact rounding helpers.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const SQRT_2: f64 = std::f64::consts::SQRT_2;
// sqrt(2 * pi)
const SQRT_2PI: f64 = 2.506_628_274_631_000_7;
// 1 / sqrt(2 * pi)
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

// Acklam rational approximation coefficients for inverse standard normal CDF.
const PPF_A: [f64; 6] = [
    -3.969_683_028_665_376e1,
    2.209_460_984_245_205e2,
    -2.759_285_104_469_687e2,
    1.383_577_518_672_690e2,
    -3.066_479_806_614_716e1,
    2.506_628_277_459_239e0,
];
const PPF_B: [f64; 5] = [
    -5.447_609_879_822_406e1,
    1.615_858_368_580_409e2,
    -1.556_989_798_598_866e2,
    6.680_131_188_771_972e1,
    -1.328_068_155_288_572e1,
];
const PPF_C: [f64; 6] = [
    -7.784_894_002_430_293e-3,
    -3.223_964_580_411_365e-1,
    -2.400_758_277_161_838e0,
    -2.549_732_539_343_734e0,
    4.374_664_141_464_968e0,
    2.938_163_982_698_783e0,
];
const PPF_D: [f64; 4] = [
    7.784_695_709_041_462e-3,
    3.224_671_290_700_398e-1,
    2.445_134_137_142_996e0,
    3.754_408_661_907_416e0,
];

/// Exact Python ``math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)``.
#[inline]
pub fn py_isclose(a: f64, b: f64, rel_tol: f64, abs_tol: f64) -> bool {
    if a == b {
        return true;
    }
    if a.is_infinite() || b.is_infinite() || a.is_nan() || b.is_nan() {
        return false;
    }
    let diff = (a - b).abs();
    diff <= (rel_tol * a.abs().max(b.abs())).max(abs_tol)
}

/// Exact integer key corresponding to Python ``round(x, 4)`` (round-half-to-even
/// on the exact IEEE-754 binary value). Returns ``None`` for non-finite inputs or
/// values whose scaled integer magnitude exceeds ``i128``.
#[inline]
pub fn round_4_key(x: f64) -> Option<i128> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some(0);
    }
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    let (mant, exp2): (u128, i32) = if exp_bits == 0 {
        // Subnormal: value = frac * 2^-1074
        (frac as u128, -1074)
    } else {
        // Normal: value = (2^52 + frac) * 2^(exp_bits - 1023 - 52)
        (((1u64 << 52) | frac) as u128, exp_bits - 1075)
    };

    // |x| * 10000 = mant * 625 * 2^(exp2 + 4)
    let num = mant.checked_mul(625)?;
    let shift = exp2 + 4;
    let mag: u128 = if shift >= 0 {
        let lshift = shift as u32;
        if lshift >= 128 {
            return None;
        }
        let leading = num.leading_zeros();
        if lshift >= leading {
            return None;
        }
        num << lshift
    } else {
        let rshift = (-shift) as u32;
        if rshift >= 128 {
            0
        } else {
            let q = num >> rshift;
            let rem_mask = (1u128 << rshift) - 1;
            let rem = num & rem_mask;
            let half = 1u128 << (rshift - 1);
            if rem > half || (rem == half && (q & 1) == 1) {
                q + 1
            } else {
                q
            }
        }
    };

    if mag > i128::MAX as u128 {
        return None;
    }
    let signed = mag as i128;
    Some(if neg { -signed } else { signed })
}

#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() * INV_SQRT_2PI
}

#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x / SQRT_2)
}

pub fn norm_ppf_impl(p: f64) -> PyResult<f64> {
    if !(p > 0.0 && p < 1.0) {
        return Err(PyValueError::new_err(format!(
            "Probability p must be strictly in (0, 1), got {p}"
        )));
    }

    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    let mut x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        let num = (((((PPF_C[0] * q + PPF_C[1]) * q + PPF_C[2]) * q + PPF_C[3]) * q + PPF_C[4])
            * q)
            + PPF_C[5];
        let den = (((PPF_D[0] * q + PPF_D[1]) * q + PPF_D[2]) * q + PPF_D[3]) * q + 1.0;
        num / den
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        let num = ((((((PPF_A[0] * r + PPF_A[1]) * r + PPF_A[2]) * r + PPF_A[3]) * r + PPF_A[4])
            * r)
            + PPF_A[5])
            * q;
        let den = (((((PPF_B[0] * r + PPF_B[1]) * r + PPF_B[2]) * r + PPF_B[3]) * r + PPF_B[4])
            * r)
            + 1.0;
        num / den
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        let num = (((((PPF_C[0] * q + PPF_C[1]) * q + PPF_C[2]) * q + PPF_C[3]) * q + PPF_C[4])
            * q)
            + PPF_C[5];
        let den = (((PPF_D[0] * q + PPF_D[1]) * q + PPF_D[2]) * q + PPF_D[3]) * q + 1.0;
        -(num / den)
    };

    for _ in 0..2 {
        let err = norm_cdf(x) - p;
        let u = err * SQRT_2PI * (0.5 * x * x).exp();
        let denom = 1.0 + 0.5 * x * u;
        if denom != 0.0 {
            x -= u / denom;
        }
    }
    Ok(x)
}

fn validate_bs_inputs(
    spot: f64,
    strike: f64,
    time_to_expiry: f64,
    rate: f64,
    volatility: f64,
    right: &str,
    dividend_yield: f64,
) -> PyResult<bool> {
    if spot <= 0.0 || !spot.is_finite() {
        return Err(PyValueError::new_err(format!(
            "spot must be finite and > 0, got {spot}"
        )));
    }
    if strike <= 0.0 || !strike.is_finite() {
        return Err(PyValueError::new_err(format!(
            "strike must be finite and > 0, got {strike}"
        )));
    }
    if !time_to_expiry.is_finite() {
        return Err(PyValueError::new_err(format!(
            "time_to_expiry must be finite, got {time_to_expiry}"
        )));
    }
    if !rate.is_finite() {
        return Err(PyValueError::new_err(format!(
            "rate must be finite, got {rate}"
        )));
    }
    if !dividend_yield.is_finite() {
        return Err(PyValueError::new_err(format!(
            "dividend_yield must be finite, got {dividend_yield}"
        )));
    }
    if volatility < 0.0 || !volatility.is_finite() {
        return Err(PyValueError::new_err(format!(
            "volatility must be finite and >= 0, got {volatility}"
        )));
    }
    match right {
        "C" => Ok(true),
        "P" => Ok(false),
        _ => Err(PyValueError::new_err(format!(
            "right must be 'C' or 'P', got '{right}'"
        ))),
    }
}

#[inline]
pub fn bs_price_unchecked(
    spot: f64,
    strike: f64,
    time_to_expiry: f64,
    rate: f64,
    volatility: f64,
    is_call: bool,
    dividend_yield: f64,
) -> f64 {
    if time_to_expiry <= 0.0 {
        let intrinsic = if is_call {
            spot - strike
        } else {
            strike - spot
        };
        return 0.0_f64.max(intrinsic);
    }

    let df_q = (-dividend_yield * time_to_expiry).exp();
    let df_r = (-rate * time_to_expiry).exp();
    if volatility <= 1e-12 {
        let fwd = spot * df_q - strike * df_r;
        let val = if is_call { fwd } else { -fwd };
        return 0.0_f64.max(val);
    }

    let sqrt_t = time_to_expiry.sqrt();
    let vol_sqrt_t = volatility * sqrt_t;
    let d1 = ((spot / strike).ln()
        + (rate - dividend_yield + 0.5 * volatility * volatility) * time_to_expiry)
        / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;

    let price = if is_call {
        spot * df_q * norm_cdf(d1) - strike * df_r * norm_cdf(d2)
    } else {
        strike * df_r * norm_cdf(-d2) - spot * df_q * norm_cdf(-d1)
    };
    0.0_f64.max(price)
}

pub fn bs_price_impl(
    spot: f64,
    strike: f64,
    time_to_expiry: f64,
    rate: f64,
    volatility: f64,
    right: &str,
    dividend_yield: f64,
) -> PyResult<f64> {
    let is_call = validate_bs_inputs(
        spot,
        strike,
        time_to_expiry,
        rate,
        volatility,
        right,
        dividend_yield,
    )?;
    Ok(bs_price_unchecked(
        spot,
        strike,
        time_to_expiry,
        rate,
        volatility,
        is_call,
        dividend_yield,
    ))
}

pub fn bs_greeks_impl(
    spot: f64,
    strike: f64,
    time_to_expiry: f64,
    rate: f64,
    volatility: f64,
    right: &str,
    dividend_yield: f64,
) -> PyResult<(f64, f64, f64, f64)> {
    let is_call = validate_bs_inputs(
        spot,
        strike,
        time_to_expiry,
        rate,
        volatility,
        right,
        dividend_yield,
    )?;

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
        return Ok((delta, 0.0, 0.0, 0.0));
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
    Ok((delta, gamma, theta, vega))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_norm_cdf_and_ppf_roundtrip() {
        for &p in &[1e-6, 0.001, 0.02424, 0.02425, 0.1, 0.5, 0.9, 0.97575, 0.999, 1.0 - 1e-6] {
            let x = norm_ppf_impl(p).expect("ppf ok");
            let p2 = norm_cdf(x);
            assert!((p2 - p).abs() < 1e-12, "p={p}, p2={p2}");
        }
        assert!(norm_ppf_impl(0.0).is_err());
        assert!(norm_ppf_impl(1.0).is_err());
        assert!(norm_ppf_impl(f64::NAN).is_err());
    }

    #[test]
    fn test_round_4_key_ties_to_even() {
        // 1.00005 and 100.00005 are both slightly above half in IEEE-754 -> round up to .0001
        assert_eq!(round_4_key(1.00005), Some(10001));
        assert_eq!(round_4_key(100.00005), Some(1_000_001));
        // 0.00015 is slightly below half in IEEE-754 -> rounds to 0.0001
        assert_eq!(round_4_key(0.00015), Some(1));
        // Exact binary fraction
        assert_eq!(round_4_key(0.0625), Some(625));
        assert_eq!(round_4_key(-0.0), Some(0));
        assert_eq!(round_4_key(f64::NAN), None);
        assert_eq!(round_4_key(f64::INFINITY), None);
    }

    #[test]
    fn test_bs_put_call_parity_and_guards() {
        let s = 550.0;
        let k = 555.0;
        let t = 5.0 / 252.0;
        let r = 0.045;
        let q = 0.013;
        let v = 0.22;
        let c = bs_price_unchecked(s, k, t, r, v, true, q);
        let p = bs_price_unchecked(s, k, t, r, v, false, q);
        let rhs = s * (-q * t).exp() - k * (-r * t).exp();
        assert!(((c - p) - rhs).abs() < 1e-11);

        assert_eq!(bs_price_unchecked(500.0, 490.0, 0.0, r, v, true, q), 10.0);
        assert_eq!(bs_price_unchecked(500.0, 490.0, 0.0, r, v, false, q), 0.0);
        let (dc, gc, tc, vc) = bs_greeks_impl(s, s, 0.0, 0.0, 0.0, "C", 0.0).expect("atm");
        assert!((dc - 0.5).abs() < 1e-12 && gc == 0.0 && tc == 0.0 && vc == 0.0);
    }
}
