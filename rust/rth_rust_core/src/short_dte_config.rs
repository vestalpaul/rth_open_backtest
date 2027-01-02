//! Serde schema, strict validation, and pre-parsed cutoffs for the Short-DTE kernel.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::calendar::et_civil_time_to_utc_ns;
use crate::dte::{date_ord_from_civil, unix_days_from_civil};

/// Parse ``HH:MM`` or ``HH:MM:SS`` into seconds since midnight ``0..86400``.
pub(crate) fn parse_hhmmss_to_secs(s: &str) -> Result<i32, String> {
    let trimmed = s.trim();
    let parts: Vec<&str> = trimmed.split(':').collect();
    if parts.len() != 2 && parts.len() != 3 {
        return Err(format!("Invalid time string '{s}': expected HH:MM or HH:MM:SS"));
    }
    let h: i32 = parts[0]
        .parse()
        .map_err(|_| format!("Invalid hour in time string '{s}'"))?;
    let m: i32 = parts[1]
        .parse()
        .map_err(|_| format!("Invalid minute in time string '{s}'"))?;
    let sec: i32 = if parts.len() == 3 {
        parts[2]
            .parse()
            .map_err(|_| format!("Invalid second in time string '{s}'"))?
    } else {
        0
    };
    if !(0..24).contains(&h) || !(0..60).contains(&m) || !(0..60).contains(&sec) {
        return Err(format!("Time string out of range [00:00:00, 23:59:59]: '{s}'"));
    }
    Ok(h * 3600 + m * 60 + sec)
}

#[inline]
fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i32, month: u32) -> u32 {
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

/// Parse an ISO ``YYYY-MM-DD`` date string into a Python proleptic Gregorian ordinal.
pub(crate) fn parse_iso_date_ord(s: &str) -> Result<i32, String> {
    let trimmed = s.trim();
    let parts: Vec<&str> = trimmed.split('-').collect();
    if parts.len() != 3 || parts[0].len() != 4 || parts[1].len() != 2 || parts[2].len() != 2 {
        return Err(format!("Invalid ISO date '{s}': expected YYYY-MM-DD"));
    }
    let year: i32 = parts[0]
        .parse()
        .map_err(|_| format!("Invalid year in ISO date '{s}'"))?;
    let month: u32 = parts[1]
        .parse()
        .map_err(|_| format!("Invalid month in ISO date '{s}'"))?;
    let day: u32 = parts[2]
        .parse()
        .map_err(|_| format!("Invalid day in ISO date '{s}'"))?;
    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) {
        return Err(format!("ISO date out of range: '{s}'"));
    }
    let dim = days_in_month(year, month);
    if day < 1 || day > dim {
        return Err(format!("Invalid day {day} for {year:04}-{month:02} in '{s}'"));
    }
    Ok(date_ord_from_civil(year, month, day) as i32)
}

/// Parse a catalyst timestamp string into UTC epoch nanoseconds.
/// Supports `"YYYY-MM-DD HH:MM:SS"`, `"YYYY-MM-DD HH:MM"`, `"YYYY-MM-DDTHH:MM:SS"`,
/// `"YYYY-MM-DD"`, optional fractional seconds (up to 9 digits), and optional `"Z"` or
/// `"+/-HH:MM"` / `"+/-HHMM"` offset. Naive strings are interpreted as `America/New_York`.
pub(crate) fn parse_catalyst_timestamp_to_utc_ns(raw: &str) -> Result<i64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("Empty catalyst timestamp".to_string());
    }
    let (date_part, rest_opt) = if let Some(idx) = s.find(['T', 't', ' ']) {
        (&s[..idx], Some(s[idx + 1..].trim()))
    } else {
        (s, None)
    };
    let d_parts: Vec<&str> = date_part.split('-').collect();
    if d_parts.len() != 3 || d_parts[0].len() != 4 || d_parts[1].len() != 2 || d_parts[2].len() != 2
    {
        return Err(format!("Invalid catalyst date in '{raw}': expected YYYY-MM-DD"));
    }
    let year: i32 = d_parts[0]
        .parse()
        .map_err(|_| format!("Invalid year in catalyst timestamp '{raw}'"))?;
    let month: u32 = d_parts[1]
        .parse()
        .map_err(|_| format!("Invalid month in catalyst timestamp '{raw}'"))?;
    let day: u32 = d_parts[2]
        .parse()
        .map_err(|_| format!("Invalid day in catalyst timestamp '{raw}'"))?;
    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) {
        return Err(format!("Catalyst date out of range in '{raw}'"));
    }
    let dim = days_in_month(year, month);
    if day < 1 || day > dim {
        return Err(format!("Invalid day {day} for {year:04}-{month:02} in '{raw}'"));
    }

    let Some(rest) = rest_opt else {
        return Ok(et_civil_time_to_utc_ns(year, month, day, 0, 0, 0));
    };
    if rest.is_empty() {
        return Err(format!("Missing time after separator in catalyst timestamp '{raw}'"));
    }

    // Split optional timezone suffix ('Z'/'z' or '+/-HH:MM' / '+/-HHMM').
    let (time_and_frac, tz_offset_secs): (&str, Option<i64>) = if let Some(stripped) =
        rest.strip_suffix('Z').or_else(|| rest.strip_suffix('z'))
    {
        (stripped, Some(0))
    } else if let Some(pos) = rest.rfind(['+', '-']) {
        let sign: i64 = if &rest[pos..pos + 1] == "+" { 1 } else { -1 };
        let tz_str = &rest[pos + 1..];
        let (tz_h, tz_m): (i64, i64) = if let Some((h_s, m_s)) = tz_str.split_once(':') {
            if h_s.len() != 2 || m_s.len() != 2 {
                return Err(format!("Invalid timezone offset in catalyst timestamp '{raw}'"));
            }
            (
                h_s.parse()
                    .map_err(|_| format!("Invalid tz hour in '{raw}'"))?,
                m_s.parse()
                    .map_err(|_| format!("Invalid tz minute in '{raw}'"))?,
            )
        } else if tz_str.len() == 4 {
            (
                tz_str[..2]
                    .parse()
                    .map_err(|_| format!("Invalid tz hour in '{raw}'"))?,
                tz_str[2..]
                    .parse()
                    .map_err(|_| format!("Invalid tz minute in '{raw}'"))?,
            )
        } else if tz_str.len() == 2 {
            (
                tz_str
                    .parse()
                    .map_err(|_| format!("Invalid tz hour in '{raw}'"))?,
                0,
            )
        } else {
            return Err(format!("Invalid timezone offset in catalyst timestamp '{raw}'"));
        };
        if !(0..=23).contains(&tz_h) || !(0..=59).contains(&tz_m) {
            return Err(format!("Timezone offset out of range in '{raw}'"));
        }
        (&rest[..pos], Some(sign * (tz_h * 3600 + tz_m * 60)))
    } else {
        (rest, None)
    };

    let (time_str, subsec_ns): (&str, i64) = if let Some((t_s, f_s)) = time_and_frac.split_once('.') {
        if f_s.is_empty() || !f_s.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("Invalid fractional seconds in catalyst timestamp '{raw}'"));
        }
        let mut ns = 0i64;
        let mut scale = 100_000_000i64;
        for b in f_s.bytes().take(9) {
            ns += ((b - b'0') as i64) * scale;
            scale /= 10;
        }
        (t_s, ns)
    } else {
        (time_and_frac, 0)
    };

    let t_parts: Vec<&str> = time_str.split(':').collect();
    if t_parts.len() != 2 && t_parts.len() != 3 {
        return Err(format!("Invalid time in catalyst timestamp '{raw}': expected HH:MM or HH:MM:SS"));
    }
    let h: u32 = t_parts[0]
        .parse()
        .map_err(|_| format!("Invalid hour in catalyst timestamp '{raw}'"))?;
    let m: u32 = t_parts[1]
        .parse()
        .map_err(|_| format!("Invalid minute in catalyst timestamp '{raw}'"))?;
    let sec: u32 = if t_parts.len() == 3 {
        t_parts[2]
            .parse()
            .map_err(|_| format!("Invalid second in catalyst timestamp '{raw}'"))?
    } else {
        0
    };
    if h >= 24 || m >= 60 || sec >= 60 {
        return Err(format!("Time out of range in catalyst timestamp '{raw}'"));
    }

    let base_ns = match tz_offset_secs {
        Some(off_secs) => {
            let unix_days = unix_days_from_civil(year, month, day);
            let local_sod = (h as i64) * 3600 + (m as i64) * 60 + (sec as i64);
            let utc_secs = unix_days * 86_400 + local_sod - off_secs;
            utc_secs * 1_000_000_000
        }
        None => et_civil_time_to_utc_ns(year, month, day, h, m, sec),
    };
    Ok(base_ns + subsec_ns)
}

#[cfg(test)]
pub(crate) fn validate_option_structure(s: &str) -> Result<(), String> {
    match s {
        "long_option" | "debit_spread" | "credit_spread" => Ok(()),
        _ => Err(format!("Invalid option_structure: '{s}'")),
    }
}

#[inline]
fn check_finite(name: &str, v: f64) -> Result<(), String> {
    if !v.is_finite() {
        return Err(format!("{name} must be finite, got {v}"));
    }
    Ok(())
}

#[inline]
fn check_slice_finite(name: &str, vals: &[f64]) -> Result<(), String> {
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("{name}[{i}] must be finite, got {v}"));
        }
    }
    Ok(())
}

#[inline]
fn check_range_f64(
    name: &str,
    v: f64,
    lo: f64,
    hi: Option<f64>,
    lo_inc: bool,
    hi_inc: bool,
) -> Result<(), String> {
    check_finite(name, v)?;
    if if lo_inc { v < lo } else { v <= lo } {
        let op = if lo_inc { ">=" } else { ">" };
        return Err(format!("{name} must be {op} {lo}, got {v}"));
    }
    if let Some(h) = hi {
        if if hi_inc { v > h } else { v >= h } {
            let op = if hi_inc { "<=" } else { "<" };
            return Err(format!("{name} must be {op} {h}, got {v}"));
        }
    }
    Ok(())
}

#[inline]
fn check_opt_range_f64(
    name: &str,
    v: Option<f64>,
    lo: f64,
    hi: Option<f64>,
    lo_inc: bool,
    hi_inc: bool,
) -> Result<(), String> {
    if let Some(x) = v {
        check_range_f64(name, x, lo, hi, lo_inc, hi_inc)?;
    }
    Ok(())
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct AnchorPivotConfig {
    pub date: String,
    pub price: f64,
}

impl Default for AnchorPivotConfig {
    fn default() -> Self {
        Self {
            date: String::new(),
            price: 0.0,
        }
    }
}

impl AnchorPivotConfig {
    pub fn validate(&self, label: &str) -> Result<(), String> {
        if self.date.trim().is_empty() {
            return Err(format!("{label}.date must be non-empty"));
        }
        check_finite(&format!("{label}.price"), self.price)?;
        if self.price <= 0.0 {
            return Err(format!("{label}.price must be positive, got {}", self.price));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct SymbolAnchorsConfig {
    #[serde(rename = "macro_high_A")]
    pub macro_high_a: AnchorPivotConfig,
    #[serde(rename = "climax_low_B")]
    pub climax_low_b: AnchorPivotConfig,
    #[serde(rename = "lower_high_C")]
    pub lower_high_c: AnchorPivotConfig,
}

impl SymbolAnchorsConfig {
    pub fn validate(&self, sym: &str) -> Result<(), String> {
        self.macro_high_a.validate(&format!("anchor_pivots.{sym}.macro_high_A"))?;
        self.climax_low_b.validate(&format!("anchor_pivots.{sym}.climax_low_B"))?;
        self.lower_high_c.validate(&format!("anchor_pivots.{sym}.lower_high_C"))?;
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct MacroCatalystConfig {
    pub timestamp_et: String,
    pub name: String,
    pub block_overnight_holds: bool,
}

impl Default for MacroCatalystConfig {
    fn default() -> Self {
        Self {
            timestamp_et: String::new(),
            name: String::new(),
            block_overnight_holds: true,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct DeltaTierConfig {
    pub name: String,
    pub dte_min: i32,
    pub dte_max: i32,
    pub put_delta_min: f64,
    pub put_delta_max: f64,
    pub call_delta_min: f64,
    pub call_delta_max: f64,
    pub max_hold_minutes_put: i32,
    pub max_hold_minutes_call: i32,
}

impl Default for DeltaTierConfig {
    fn default() -> Self {
        Self {
            name: "1_2_DTE".to_string(),
            dte_min: 1,
            dte_max: 2,
            put_delta_min: 0.45,
            put_delta_max: 0.60,
            call_delta_min: 0.55,
            call_delta_max: 0.65,
            max_hold_minutes_put: 360,
            max_hold_minutes_call: 240,
        }
    }
}

impl DeltaTierConfig {
    pub fn validate(&self, key: &str) -> Result<(), String> {
        if self.dte_min < 0 || self.dte_max < self.dte_min {
            return Err(format!(
                "Invalid DTE bounds for tier {key}: [{}, {}]",
                self.dte_min, self.dte_max
            ));
        }
        check_finite(&format!("contract_tiers.{key}.put_delta_min"), self.put_delta_min)?;
        check_finite(&format!("contract_tiers.{key}.put_delta_max"), self.put_delta_max)?;
        check_finite(&format!("contract_tiers.{key}.call_delta_min"), self.call_delta_min)?;
        check_finite(&format!("contract_tiers.{key}.call_delta_max"), self.call_delta_max)?;
        if !(0.0 < self.put_delta_min && self.put_delta_min <= self.put_delta_max && self.put_delta_max < 1.0) {
            return Err(format!("Invalid put delta range for tier {key}"));
        }
        if !(0.0 < self.call_delta_min && self.call_delta_min <= self.call_delta_max && self.call_delta_max < 1.0) {
            return Err(format!("Invalid call delta range for tier {key}"));
        }
        Ok(())
    }
}

pub fn default_contract_tiers() -> BTreeMap<String, DeltaTierConfig> {
    let mut m = BTreeMap::new();
    m.insert(
        "0_DTE".to_string(),
        DeltaTierConfig {
            name: "0_DTE".to_string(),
            dte_min: 0,
            dte_max: 0,
            put_delta_min: 0.40,
            put_delta_max: 0.55,
            call_delta_min: 0.50,
            call_delta_max: 0.65,
            max_hold_minutes_put: 60,
            max_hold_minutes_call: 45,
        },
    );
    m.insert(
        "1_2_DTE".to_string(),
        DeltaTierConfig {
            name: "1_2_DTE".to_string(),
            dte_min: 1,
            dte_max: 2,
            put_delta_min: 0.45,
            put_delta_max: 0.60,
            call_delta_min: 0.55,
            call_delta_max: 0.65,
            max_hold_minutes_put: 360,
            max_hold_minutes_call: 240,
        },
    );
    m.insert(
        "3_5_DTE".to_string(),
        DeltaTierConfig {
            name: "3_5_DTE".to_string(),
            dte_min: 3,
            dte_max: 5,
            put_delta_min: 0.50,
            put_delta_max: 0.65,
            call_delta_min: 0.60,
            call_delta_max: 0.70,
            max_hold_minutes_put: 1170,
            max_hold_minutes_call: 780,
        },
    );
    m.insert(
        "5_10_DTE".to_string(),
        DeltaTierConfig {
            name: "5_10_DTE".to_string(),
            dte_min: 5,
            dte_max: 10,
            put_delta_min: 0.50,
            put_delta_max: 0.65,
            call_delta_min: 0.55,
            call_delta_max: 0.70,
            max_hold_minutes_put: 1950,
            max_hold_minutes_call: 2340,
        },
    );
    m
}

pub fn default_anchor_pivots() -> BTreeMap<String, SymbolAnchorsConfig> {
    let mut m = BTreeMap::new();
    m.insert(
        "SPY".to_string(),
        SymbolAnchorsConfig {
            macro_high_a: AnchorPivotConfig {
                date: "2026-10-06".to_string(),
                price: 781.62,
            },
            climax_low_b: AnchorPivotConfig {
                date: "2026-11-20".to_string(),
                price: 686.75,
            },
            lower_high_c: AnchorPivotConfig {
                date: "2026-12-02".to_string(),
                price: 741.32,
            },
        },
    );
    m.insert(
        "QQQ".to_string(),
        SymbolAnchorsConfig {
            macro_high_a: AnchorPivotConfig {
                date: "2026-10-06".to_string(),
                price: 762.86,
            },
            climax_low_b: AnchorPivotConfig {
                date: "2026-11-20".to_string(),
                price: 606.23,
            },
            lower_high_c: AnchorPivotConfig {
                date: "2026-12-03".to_string(),
                price: 675.47,
            },
        },
    );
    m
}

pub fn default_macro_catalysts() -> Vec<MacroCatalystConfig> {
    vec![
        MacroCatalystConfig {
            timestamp_et: "2026-12-16T08:30:00-05:00".to_string(),
            name: "Advance Retail Sales".to_string(),
            block_overnight_holds: true,
        },
        MacroCatalystConfig {
            timestamp_et: "2026-12-17T08:30:00-05:00".to_string(),
            name: "Jobless Claims / Housing Starts / Philly Fed".to_string(),
            block_overnight_holds: true,
        },
    ]
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Layer1Config {
    pub gex_dte_min: i32,
    pub gex_dte_max: i32,
    pub gex_intraday_dte_max: i32,
    pub dealer_sign_convention: f64,
    pub gamma_flip_span_pct: f64,
    pub gamma_flip_grid_step: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub historical_dividend_yield: f64,
    pub positive_gex_sizing_mult: f64,
    pub vix_negative_gex_threshold: f64,
    pub vix_positive_gex_threshold: f64,
    pub straddle_em_factor: f64,
    pub em_horizons_days: Vec<f64>,
    pub em_sigma_multipliers: Vec<f64>,
    pub z_high_prob_max: f64,
    pub z_standard_max: f64,
    pub z_stretch_max: f64,
    pub pre_catalyst_cutoff_et: String,
    pub pre_catalyst_max_dte: i32,
    pub post_catalyst_observe_end_et: String,
    pub opex_thursday_cutoff_et: String,
    pub block_positive_gex_entries: bool,
    pub min_vix_entry: Option<f64>,
    pub max_vix_entry: Option<f64>,
    pub require_positive_gex_pin_alignment: bool,
    pub pin_alignment_deadband_dollars: f64,
    pub min_vix_entry_call: Option<f64>,
    pub counter_trend_sizing_mult: f64,
    pub daily_trend_mode: String,
    pub daily_sma_fast_sessions: i32,
    pub daily_sma_slow_sessions: i32,
    pub min_atm_iv_entry_put: Option<f64>,
    pub block_put_setup_a_in_bull_trend: bool,
    pub block_put_setup_b_in_bull_trend: bool,
    pub bull_trend_put_min_vix: Option<f64>,
    pub block_calls_in_bear_trend: bool,
    pub disable_put_wall_magnet_boost_in_bull_trend: bool,
    pub exempt_bull_trend_calls_from_positive_gex: bool,
    pub require_bull_trend_for_calls: bool,
    pub use_paired_daily_trend_on_single_primary: bool,
    pub positive_gex_min_iv_term_ratio: Option<f64>,
    pub min_put_iv_term_ratio: Option<f64>,
}

impl Default for Layer1Config {
    fn default() -> Self {
        Self {
            gex_dte_min: 0,
            gex_dte_max: 7,
            gex_intraday_dte_max: 2,
            dealer_sign_convention: 1.0,
            gamma_flip_span_pct: 0.05,
            gamma_flip_grid_step: 0.50,
            risk_free_rate: 0.045,
            dividend_yield: 0.0,
            historical_dividend_yield: 0.013,
            positive_gex_sizing_mult: 0.65,
            vix_negative_gex_threshold: 20.0,
            vix_positive_gex_threshold: 16.0,
            straddle_em_factor: 0.85,
            em_horizons_days: vec![0.5, 1.0, 2.0, 3.0, 5.0],
            em_sigma_multipliers: vec![0.5, 1.0, 1.5],
            z_high_prob_max: 0.50,
            z_standard_max: 1.00,
            z_stretch_max: 1.50,
            pre_catalyst_cutoff_et: "15:45:00".to_string(),
            pre_catalyst_max_dte: 2,
            post_catalyst_observe_end_et: "09:44:59".to_string(),
            opex_thursday_cutoff_et: "12:00:00".to_string(),
            block_positive_gex_entries: false,
            min_vix_entry: None,
            max_vix_entry: None,
            require_positive_gex_pin_alignment: false,
            pin_alignment_deadband_dollars: 0.25,
            min_vix_entry_call: None,
            counter_trend_sizing_mult: 1.0,
            daily_trend_mode: "STATIC".to_string(),
            daily_sma_fast_sessions: 20,
            daily_sma_slow_sessions: 50,
            min_atm_iv_entry_put: None,
            block_put_setup_a_in_bull_trend: false,
            block_put_setup_b_in_bull_trend: false,
            bull_trend_put_min_vix: None,
            block_calls_in_bear_trend: false,
            disable_put_wall_magnet_boost_in_bull_trend: false,
            exempt_bull_trend_calls_from_positive_gex: false,
            require_bull_trend_for_calls: false,
            use_paired_daily_trend_on_single_primary: false,
            positive_gex_min_iv_term_ratio: None,
            min_put_iv_term_ratio: None,
        }
    }
}

impl Layer1Config {
    pub fn validate(&self) -> Result<(), String> {
        check_finite("layer1.dealer_sign_convention", self.dealer_sign_convention)?;
        check_finite("layer1.gamma_flip_span_pct", self.gamma_flip_span_pct)?;
        check_finite("layer1.gamma_flip_grid_step", self.gamma_flip_grid_step)?;
        check_finite("layer1.risk_free_rate", self.risk_free_rate)?;
        check_finite("layer1.dividend_yield", self.dividend_yield)?;
        check_finite("layer1.historical_dividend_yield", self.historical_dividend_yield)?;
        check_finite("layer1.positive_gex_sizing_mult", self.positive_gex_sizing_mult)?;
        check_finite("layer1.vix_negative_gex_threshold", self.vix_negative_gex_threshold)?;
        check_finite("layer1.vix_positive_gex_threshold", self.vix_positive_gex_threshold)?;
        check_finite("layer1.straddle_em_factor", self.straddle_em_factor)?;
        check_slice_finite("layer1.em_horizons_days", &self.em_horizons_days)?;
        check_slice_finite("layer1.em_sigma_multipliers", &self.em_sigma_multipliers)?;
        check_finite("layer1.z_high_prob_max", self.z_high_prob_max)?;
        check_finite("layer1.z_standard_max", self.z_standard_max)?;
        check_finite("layer1.z_stretch_max", self.z_stretch_max)?;
        check_opt_range_f64("layer1.min_vix_entry", self.min_vix_entry, 0.0, None, true, false)?;
        check_opt_range_f64("layer1.max_vix_entry", self.max_vix_entry, 0.0, None, true, false)?;
        if let (Some(lo), Some(hi)) = (self.min_vix_entry, self.max_vix_entry) {
            if lo > hi {
                return Err(format!("min_vix_entry ({lo}) must be <= max_vix_entry ({hi})"));
            }
        }
        check_range_f64(
            "layer1.pin_alignment_deadband_dollars",
            self.pin_alignment_deadband_dollars,
            0.0,
            None,
            true,
            false,
        )?;
        check_opt_range_f64(
            "layer1.min_vix_entry_call",
            self.min_vix_entry_call,
            0.0,
            None,
            true,
            false,
        )?;
        check_range_f64(
            "layer1.counter_trend_sizing_mult",
            self.counter_trend_sizing_mult,
            0.0,
            None,
            false,
            false,
        )?;
        if self.daily_trend_mode != "STATIC" && self.daily_trend_mode != "CAUSAL_SMA" {
            return Err(format!("Invalid daily_trend_mode: {}", self.daily_trend_mode));
        }
        if self.daily_sma_fast_sessions < 5 {
            return Err(format!(
                "daily_sma_fast_sessions must be int >= 5, got {}",
                self.daily_sma_fast_sessions
            ));
        }
        if self.daily_sma_slow_sessions < self.daily_sma_fast_sessions {
            return Err(format!(
                "daily_sma_slow_sessions ({}) must be int >= daily_sma_fast_sessions ({})",
                self.daily_sma_slow_sessions, self.daily_sma_fast_sessions
            ));
        }
        check_opt_range_f64(
            "layer1.min_atm_iv_entry_put",
            self.min_atm_iv_entry_put,
            0.0,
            None,
            false,
            false,
        )?;
        check_opt_range_f64(
            "layer1.bull_trend_put_min_vix",
            self.bull_trend_put_min_vix,
            0.0,
            None,
            true,
            false,
        )?;
        check_opt_range_f64(
            "layer1.positive_gex_min_iv_term_ratio",
            self.positive_gex_min_iv_term_ratio,
            0.0,
            None,
            false,
            false,
        )?;
        check_opt_range_f64(
            "layer1.min_put_iv_term_ratio",
            self.min_put_iv_term_ratio,
            0.0,
            None,
            false,
            false,
        )?;
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Layer2Config {
    pub rvol_lookback_sessions: i32,
    pub rvol_min_periods: i32,
    pub rvol_breakout_min: f64,
    pub rvol_reclaim_min: f64,
    pub call_tick_min: f64,
    pub call_tick_window_bars: i32,
    pub gap_min_pct: f64,
    pub resistance_tolerance_pct: f64,
    pub retest_tolerance_pct: f64,
    pub retest_max_bars: i32,
    pub sweep_reclaim_max_bars: i32,
    pub vwap_pullback_tolerance_pct: f64,
    pub chart_stop_buffer_pct: f64,
    pub macro_pivot_stop_buffer_dollars: f64,
    pub vix_rising_lookback_bars: i32,
    pub put_setup_a_min_rvol: f64,
    pub enable_put_setup_b: bool,
    pub put_setup_b_retest_min_rvol: f64,
    pub defer_vwap_pullback_latch_until_accepted: bool,
    pub rolling_anchor_lookback_sessions: Option<i32>,
    pub wire_profile_and_reclaim_context: bool,
    pub rvol_epoch_reset_dates: Vec<String>,
    pub strict_rvol_warmup: bool,
    pub call_breadth_mode: String,
    pub call_setup_b_min_rvol: f64,
    pub call_impulse_lookback_bars: i32,
    pub call_impulse_min_ret_pct: f64,
    pub enable_call_setup_a: bool,
    pub enable_call_setup_b: bool,
    pub call_breadth_allow_vwap_trend_pullback: bool,
    pub call_setup_b_buffered_stop: bool,
    pub enable_put_setup_a: bool,
    pub call_max_vix_vwap_ratio: f64,
    pub vpa_spread_lookback_bars: i32,
    pub vpa_spread_min_periods: i32,
    pub enable_put_setup_a_vpa_upthrust: bool,
    pub put_setup_a_upthrust_min_upper_wick: f64,
    pub put_setup_a_upthrust_max_clv: f64,
    pub put_setup_a_upthrust_min_rvol: f64,
    pub call_setup_b_orb_min_clv: Option<f64>,
    pub call_setup_b_orb_min_spread_ratio: Option<f64>,
    pub call_setup_b_orb_max_upper_wick: Option<f64>,
    pub call_setup_b_pullback_require_volume_dryup: bool,
    pub vwap_pullback_cooldown_bars: Option<i32>,
    pub put_setup_b_require_retest_volume_dryup: bool,
    pub call_setup_a_sweep_min_rvol: f64,
    pub enable_call_setup_a_stopping_hammer: bool,
    pub call_setup_a_hammer_min_lower_wick: f64,
    pub call_setup_a_hammer_min_clv: f64,
    pub call_setup_a_hammer_min_rvol: f64,
    pub confirmation_symbol: Option<String>,
    pub put_require_breadth_below_vwap: bool,
    pub include_orl15_in_call_setup_a: bool,
}

impl Default for Layer2Config {
    fn default() -> Self {
        Self {
            rvol_lookback_sessions: 20,
            rvol_min_periods: 5,
            rvol_breakout_min: 1.25,
            rvol_reclaim_min: 1.20,
            call_tick_min: 400.0,
            call_tick_window_bars: 3,
            gap_min_pct: 0.0025,
            resistance_tolerance_pct: 0.0015,
            retest_tolerance_pct: 0.0015,
            retest_max_bars: 6,
            sweep_reclaim_max_bars: 6,
            vwap_pullback_tolerance_pct: 0.0010,
            chart_stop_buffer_pct: 0.0005,
            macro_pivot_stop_buffer_dollars: 1.00,
            vix_rising_lookback_bars: 2,
            put_setup_a_min_rvol: 0.0,
            enable_put_setup_b: true,
            put_setup_b_retest_min_rvol: 0.0,
            defer_vwap_pullback_latch_until_accepted: false,
            rolling_anchor_lookback_sessions: None,
            wire_profile_and_reclaim_context: false,
            rvol_epoch_reset_dates: Vec::new(),
            strict_rvol_warmup: false,
            call_breadth_mode: "TICK_STRICT".to_string(),
            call_setup_b_min_rvol: 0.0,
            call_impulse_lookback_bars: 3,
            call_impulse_min_ret_pct: 0.0008,
            enable_call_setup_a: true,
            enable_call_setup_b: true,
            call_breadth_allow_vwap_trend_pullback: false,
            call_setup_b_buffered_stop: false,
            enable_put_setup_a: true,
            call_max_vix_vwap_ratio: 1.0,
            vpa_spread_lookback_bars: 20,
            vpa_spread_min_periods: 5,
            enable_put_setup_a_vpa_upthrust: false,
            put_setup_a_upthrust_min_upper_wick: 0.50,
            put_setup_a_upthrust_max_clv: 0.35,
            put_setup_a_upthrust_min_rvol: 1.25,
            call_setup_b_orb_min_clv: None,
            call_setup_b_orb_min_spread_ratio: None,
            call_setup_b_orb_max_upper_wick: None,
            call_setup_b_pullback_require_volume_dryup: false,
            vwap_pullback_cooldown_bars: None,
            put_setup_b_require_retest_volume_dryup: false,
            call_setup_a_sweep_min_rvol: 0.0,
            enable_call_setup_a_stopping_hammer: false,
            call_setup_a_hammer_min_lower_wick: 0.55,
            call_setup_a_hammer_min_clv: 0.65,
            call_setup_a_hammer_min_rvol: 1.50,
            confirmation_symbol: None,
            put_require_breadth_below_vwap: false,
            include_orl15_in_call_setup_a: false,
        }
    }
}

impl Layer2Config {
    pub fn validate(&mut self) -> Result<Vec<i32>, String> {
        check_finite("layer2.rvol_breakout_min", self.rvol_breakout_min)?;
        check_finite("layer2.rvol_reclaim_min", self.rvol_reclaim_min)?;
        check_finite("layer2.call_tick_min", self.call_tick_min)?;
        check_finite("layer2.gap_min_pct", self.gap_min_pct)?;
        check_finite("layer2.resistance_tolerance_pct", self.resistance_tolerance_pct)?;
        check_finite("layer2.retest_tolerance_pct", self.retest_tolerance_pct)?;
        check_finite("layer2.vwap_pullback_tolerance_pct", self.vwap_pullback_tolerance_pct)?;
        check_finite("layer2.chart_stop_buffer_pct", self.chart_stop_buffer_pct)?;
        check_finite("layer2.macro_pivot_stop_buffer_dollars", self.macro_pivot_stop_buffer_dollars)?;
        check_range_f64("layer2.put_setup_a_min_rvol", self.put_setup_a_min_rvol, 0.0, None, true, false)?;
        check_range_f64(
            "layer2.put_setup_b_retest_min_rvol",
            self.put_setup_b_retest_min_rvol,
            0.0,
            None,
            true,
            false,
        )?;
        if let Some(lb) = self.rolling_anchor_lookback_sessions {
            if lb < 5 {
                return Err(format!(
                    "rolling_anchor_lookback_sessions must be >= 5 when set, got {lb}"
                ));
            }
        }
        let mut reset_ords: Vec<i32> = Vec::with_capacity(self.rvol_epoch_reset_dates.len());
        let mut norm_dates: Vec<String> = Vec::with_capacity(self.rvol_epoch_reset_dates.len());
        for d in &self.rvol_epoch_reset_dates {
            let trimmed = d.trim();
            let ord = parse_iso_date_ord(trimmed)?;
            reset_ords.push(ord);
            norm_dates.push(trimmed.to_string());
        }
        reset_ords.sort_unstable();
        reset_ords.dedup();
        norm_dates.sort();
        norm_dates.dedup();
        self.rvol_epoch_reset_dates = norm_dates;

        if !matches!(
            self.call_breadth_mode.as_str(),
            "TICK_STRICT"
                | "CROSS_INDEX_IMPULSE"
                | "BREADTH_ETF_VWAP"
                | "TICK_OR_NON_TICK_FALLBACK"
        ) {
            return Err(format!("Invalid call_breadth_mode: {}", self.call_breadth_mode));
        }
        check_range_f64("layer2.call_setup_b_min_rvol", self.call_setup_b_min_rvol, 0.0, None, true, false)?;
        if self.call_impulse_lookback_bars < 1 {
            return Err(format!(
                "call_impulse_lookback_bars must be int >= 1, got {}",
                self.call_impulse_lookback_bars
            ));
        }
        check_range_f64(
            "layer2.call_impulse_min_ret_pct",
            self.call_impulse_min_ret_pct,
            0.0,
            None,
            true,
            false,
        )?;
        check_range_f64(
            "layer2.call_max_vix_vwap_ratio",
            self.call_max_vix_vwap_ratio,
            1.0,
            None,
            true,
            false,
        )?;
        if self.vpa_spread_lookback_bars < 1 {
            return Err(format!(
                "vpa_spread_lookback_bars must be int >= 1, got {}",
                self.vpa_spread_lookback_bars
            ));
        }
        if !(1 <= self.vpa_spread_min_periods && self.vpa_spread_min_periods <= self.vpa_spread_lookback_bars) {
            return Err(format!(
                "vpa_spread_min_periods must be int in [1, vpa_spread_lookback_bars], got {}",
                self.vpa_spread_min_periods
            ));
        }
        if let Some(ref sym) = self.confirmation_symbol {
            let norm = sym.trim().to_ascii_uppercase();
            if norm.is_empty() {
                return Err("confirmation_symbol must be non-empty when set".to_string());
            }
            self.confirmation_symbol = Some(norm);
        }
        if let Some(cd) = self.vwap_pullback_cooldown_bars {
            if cd < 1 {
                return Err(format!(
                    "vwap_pullback_cooldown_bars must be int >= 1 or None, got {cd}"
                ));
            }
        }
        check_range_f64(
            "layer2.put_setup_a_upthrust_min_upper_wick",
            self.put_setup_a_upthrust_min_upper_wick,
            0.0,
            Some(1.0),
            false,
            true,
        )?;
        check_range_f64(
            "layer2.put_setup_a_upthrust_max_clv",
            self.put_setup_a_upthrust_max_clv,
            0.0,
            Some(1.0),
            true,
            false,
        )?;
        check_range_f64(
            "layer2.put_setup_a_upthrust_min_rvol",
            self.put_setup_a_upthrust_min_rvol,
            0.0,
            None,
            true,
            false,
        )?;
        check_range_f64(
            "layer2.call_setup_a_sweep_min_rvol",
            self.call_setup_a_sweep_min_rvol,
            0.0,
            None,
            true,
            false,
        )?;
        check_range_f64(
            "layer2.call_setup_a_hammer_min_lower_wick",
            self.call_setup_a_hammer_min_lower_wick,
            0.0,
            Some(1.0),
            false,
            true,
        )?;
        check_range_f64(
            "layer2.call_setup_a_hammer_min_clv",
            self.call_setup_a_hammer_min_clv,
            0.0,
            Some(1.0),
            false,
            true,
        )?;
        check_range_f64(
            "layer2.call_setup_a_hammer_min_rvol",
            self.call_setup_a_hammer_min_rvol,
            0.0,
            None,
            false,
            false,
        )?;
        check_opt_range_f64(
            "layer2.call_setup_b_orb_min_clv",
            self.call_setup_b_orb_min_clv,
            0.0,
            Some(1.0),
            false,
            true,
        )?;
        check_opt_range_f64(
            "layer2.call_setup_b_orb_min_spread_ratio",
            self.call_setup_b_orb_min_spread_ratio,
            0.0,
            None,
            false,
            false,
        )?;
        check_opt_range_f64(
            "layer2.call_setup_b_orb_max_upper_wick",
            self.call_setup_b_orb_max_upper_wick,
            0.0,
            Some(1.0),
            true,
            false,
        )?;
        Ok(reset_ords)
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Layer3Config {
    pub vp_bucket_size: f64,
    pub vp_value_area_pct: f64,
    pub vp_hvn_std_mult: f64,
    pub vp_lvn_std_mult: f64,
    pub vp_lvn_percentile: f64,
    pub vp_inside_hvn_tolerance_pct: f64,
    pub vp_front_run_dollars: f64,
    pub vp_use_proportional_distribution: bool,
    pub fib_ratios: Vec<f64>,
    pub fib_confluence_tolerance_pct: f64,
    pub max_option_spread_dollars: f64,
    pub max_option_spread_pct_of_mid: f64,
    pub min_option_open_interest: i32,
    pub high_iv_rank_threshold: f64,
    pub high_vix_spread_threshold: f64,
    pub spread_width_min_dollars: f64,
    pub spread_width_max_dollars: f64,
    pub debit_spread_call_long_delta: [f64; 2],
    pub debit_spread_call_short_delta: [f64; 2],
    pub debit_spread_put_long_delta: [f64; 2],
    pub debit_spread_put_short_delta: [f64; 2],
    pub allow_high_iv_put_debit_spread: bool,
    pub large_account_spx_threshold: f64,
    pub contract_tiers: BTreeMap<String, DeltaTierConfig>,
    pub default_dte_tier: String,
    pub front_run_intraday_walls_t1: bool,
    pub min_wall_t1_room_em_mult: f64,
    pub wall_break_proximity_dollars: f64,
    pub tag_wall_magnet_driver: bool,
    pub require_put_gex_wall_magnet: bool,
    pub high_atm_iv_spread_threshold: Option<f64>,
    pub iv_rank_lookback_sessions: i32,
    pub iv_rank_min_periods: i32,
    pub max_implied_chart_stop_pct: Option<f64>,
    pub vp_composite_lookback_sessions: Option<i32>,
    pub enforce_debit_spread_delta_band: bool,
    pub debit_spread_max_leg_spread_dollars: Option<f64>,
    pub debit_spread_fallback_to_long_option: bool,
    pub min_contract_iv_put: Option<f64>,
    pub apply_chart_stop_geometry_to_spreads: bool,
    pub allow_high_iv_call_debit_spread: bool,
    pub call_wall_front_run_positive_gex_only: bool,
    pub call_structure_mode: String,
    pub call_dte_tier_override: Option<String>,
    pub credit_dte_tier_override: Option<String>,
    pub credit_spread_put_short_delta: [f64; 2],
    pub credit_spread_max_leg_spread_dollars: f64,
    pub credit_spread_max_leg_spread_pct_of_mid: f64,
    pub min_credit_dollars: f64,
    pub min_credit_to_width_ratio: f64,
    pub bull_credit_min_vix: f64,
    pub bull_credit_min_iv_rank: Option<f64>,
    pub enforce_min_t1_room_on_profile_nodes: bool,
}

impl Default for Layer3Config {
    fn default() -> Self {
        Self {
            vp_bucket_size: 0.25,
            vp_value_area_pct: 0.70,
            vp_hvn_std_mult: 1.0,
            vp_lvn_std_mult: 0.5,
            vp_lvn_percentile: 25.0,
            vp_inside_hvn_tolerance_pct: 0.0015,
            vp_front_run_dollars: 0.35,
            vp_use_proportional_distribution: true,
            fib_ratios: vec![0.382, 0.50, 0.618, 0.786, 1.00],
            fib_confluence_tolerance_pct: 0.0015,
            max_option_spread_dollars: 0.05,
            max_option_spread_pct_of_mid: 0.02,
            min_option_open_interest: 500,
            high_iv_rank_threshold: 60.0,
            high_vix_spread_threshold: 25.0,
            spread_width_min_dollars: 5.0,
            spread_width_max_dollars: 10.0,
            debit_spread_call_long_delta: [0.60, 0.65],
            debit_spread_call_short_delta: [0.25, 0.35],
            debit_spread_put_long_delta: [0.55, 0.65],
            debit_spread_put_short_delta: [0.25, 0.35],
            allow_high_iv_put_debit_spread: false,
            large_account_spx_threshold: 250_000.0,
            contract_tiers: default_contract_tiers(),
            default_dte_tier: "1_2_DTE".to_string(),
            front_run_intraday_walls_t1: false,
            min_wall_t1_room_em_mult: 0.15,
            wall_break_proximity_dollars: 1.50,
            tag_wall_magnet_driver: false,
            require_put_gex_wall_magnet: false,
            high_atm_iv_spread_threshold: None,
            iv_rank_lookback_sessions: 60,
            iv_rank_min_periods: 20,
            max_implied_chart_stop_pct: None,
            vp_composite_lookback_sessions: None,
            enforce_debit_spread_delta_band: false,
            debit_spread_max_leg_spread_dollars: None,
            debit_spread_fallback_to_long_option: false,
            min_contract_iv_put: None,
            apply_chart_stop_geometry_to_spreads: false,
            allow_high_iv_call_debit_spread: true,
            call_wall_front_run_positive_gex_only: false,
            call_structure_mode: "DEFAULT".to_string(),
            call_dte_tier_override: None,
            credit_dte_tier_override: None,
            credit_spread_put_short_delta: [0.22, 0.32],
            credit_spread_max_leg_spread_dollars: 0.12,
            credit_spread_max_leg_spread_pct_of_mid: 0.05,
            min_credit_dollars: 0.35,
            min_credit_to_width_ratio: 0.10,
            bull_credit_min_vix: 15.0,
            bull_credit_min_iv_rank: Some(25.0),
            enforce_min_t1_room_on_profile_nodes: false,
        }
    }
}

impl Layer3Config {
    pub fn validate(&mut self) -> Result<(), String> {
        check_finite("layer3.vp_bucket_size", self.vp_bucket_size)?;
        check_finite("layer3.vp_value_area_pct", self.vp_value_area_pct)?;
        check_finite("layer3.vp_hvn_std_mult", self.vp_hvn_std_mult)?;
        check_finite("layer3.vp_lvn_std_mult", self.vp_lvn_std_mult)?;
        check_finite("layer3.vp_lvn_percentile", self.vp_lvn_percentile)?;
        check_finite("layer3.vp_inside_hvn_tolerance_pct", self.vp_inside_hvn_tolerance_pct)?;
        check_finite("layer3.vp_front_run_dollars", self.vp_front_run_dollars)?;
        check_slice_finite("layer3.fib_ratios", &self.fib_ratios)?;
        check_finite("layer3.fib_confluence_tolerance_pct", self.fib_confluence_tolerance_pct)?;
        check_finite("layer3.max_option_spread_dollars", self.max_option_spread_dollars)?;
        check_finite("layer3.max_option_spread_pct_of_mid", self.max_option_spread_pct_of_mid)?;
        check_finite("layer3.high_iv_rank_threshold", self.high_iv_rank_threshold)?;
        check_finite("layer3.high_vix_spread_threshold", self.high_vix_spread_threshold)?;
        check_finite("layer3.spread_width_min_dollars", self.spread_width_min_dollars)?;
        check_finite("layer3.spread_width_max_dollars", self.spread_width_max_dollars)?;
        check_slice_finite("layer3.debit_spread_call_long_delta", &self.debit_spread_call_long_delta)?;
        check_slice_finite("layer3.debit_spread_call_short_delta", &self.debit_spread_call_short_delta)?;
        check_slice_finite("layer3.debit_spread_put_long_delta", &self.debit_spread_put_long_delta)?;
        check_slice_finite("layer3.debit_spread_put_short_delta", &self.debit_spread_put_short_delta)?;
        check_finite("layer3.large_account_spx_threshold", self.large_account_spx_threshold)?;
        check_range_f64(
            "layer3.min_wall_t1_room_em_mult",
            self.min_wall_t1_room_em_mult,
            0.0,
            None,
            true,
            false,
        )?;
        check_range_f64(
            "layer3.wall_break_proximity_dollars",
            self.wall_break_proximity_dollars,
            0.0,
            None,
            true,
            false,
        )?;
        check_opt_range_f64(
            "layer3.high_atm_iv_spread_threshold",
            self.high_atm_iv_spread_threshold,
            0.0,
            None,
            false,
            false,
        )?;
        if self.iv_rank_lookback_sessions < 5 {
            return Err(format!(
                "iv_rank_lookback_sessions must be >= 5, got {}",
                self.iv_rank_lookback_sessions
            ));
        }
        if !(1 <= self.iv_rank_min_periods && self.iv_rank_min_periods <= self.iv_rank_lookback_sessions) {
            return Err(format!(
                "iv_rank_min_periods ({}) must be in [1, {}]",
                self.iv_rank_min_periods, self.iv_rank_lookback_sessions
            ));
        }
        check_opt_range_f64(
            "layer3.max_implied_chart_stop_pct",
            self.max_implied_chart_stop_pct,
            0.0,
            None,
            false,
            false,
        )?;
        if let Some(lb) = self.vp_composite_lookback_sessions {
            if lb < 5 {
                return Err(format!(
                    "vp_composite_lookback_sessions must be int >= 5 when set, got {lb}"
                ));
            }
        }
        check_opt_range_f64(
            "layer3.debit_spread_max_leg_spread_dollars",
            self.debit_spread_max_leg_spread_dollars,
            0.0,
            None,
            false,
            false,
        )?;
        check_opt_range_f64(
            "layer3.min_contract_iv_put",
            self.min_contract_iv_put,
            0.0,
            None,
            false,
            false,
        )?;

        let mut merged = default_contract_tiers();
        for (k, v) in std::mem::take(&mut self.contract_tiers) {
            merged.insert(k, v);
        }
        for (k, v) in &merged {
            v.validate(k)?;
        }
        self.contract_tiers = merged;

        if !self.contract_tiers.contains_key(&self.default_dte_tier) {
            return Err(format!(
                "default_dte_tier ({}) must be in contract_tiers",
                self.default_dte_tier
            ));
        }
        if let Some(ref tier) = self.call_dte_tier_override {
            if !self.contract_tiers.contains_key(tier) {
                return Err(format!(
                    "call_dte_tier_override ({tier}) must be in contract_tiers"
                ));
            }
        }
        if let Some(ref tier) = self.credit_dte_tier_override {
            if !self.contract_tiers.contains_key(tier) {
                return Err(format!(
                    "credit_dte_tier_override ({tier}) must be in contract_tiers"
                ));
            }
        }
        if !matches!(
            self.call_structure_mode.as_str(),
            "DEFAULT"
                | "ALWAYS_DEBIT_SPREAD"
                | "BULL_PUT_CREDIT_SPREAD"
                | "CREDIT_HIGH_IV_DEBIT_LOW_IV"
                | "CREDIT_HIGH_IV_ONLY"
        ) {
            return Err(format!(
                "Invalid call_structure_mode: {}",
                self.call_structure_mode
            ));
        }
        let [sd_lo, sd_hi] = self.credit_spread_put_short_delta;
        check_finite("layer3.credit_spread_put_short_delta[0]", sd_lo)?;
        check_finite("layer3.credit_spread_put_short_delta[1]", sd_hi)?;
        if !(0.0 < sd_lo && sd_lo <= sd_hi && sd_hi < 1.0) {
            return Err(format!(
                "credit_spread_put_short_delta must satisfy 0.0 < lo <= hi < 1.0, got [{sd_lo}, {sd_hi}]"
            ));
        }
        check_range_f64(
            "layer3.credit_spread_max_leg_spread_dollars",
            self.credit_spread_max_leg_spread_dollars,
            0.0,
            None,
            false,
            false,
        )?;
        check_range_f64(
            "layer3.credit_spread_max_leg_spread_pct_of_mid",
            self.credit_spread_max_leg_spread_pct_of_mid,
            0.0,
            None,
            false,
            false,
        )?;
        check_range_f64(
            "layer3.min_credit_dollars",
            self.min_credit_dollars,
            0.0,
            None,
            false,
            false,
        )?;
        check_range_f64(
            "layer3.min_credit_to_width_ratio",
            self.min_credit_to_width_ratio,
            0.0,
            Some(1.0),
            false,
            false,
        )?;
        check_range_f64(
            "layer3.bull_credit_min_vix",
            self.bull_credit_min_vix,
            0.0,
            None,
            true,
            false,
        )?;
        check_opt_range_f64(
            "layer3.bull_credit_min_iv_rank",
            self.bull_credit_min_iv_rank,
            0.0,
            Some(100.0),
            true,
            true,
        )?;
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct RiskLimitsConfig {
    pub put_alloc_pct: f64,
    pub put_alloc_min_pct: f64,
    pub put_alloc_max_pct: f64,
    pub call_alloc_pct: f64,
    pub call_alloc_min_pct: f64,
    pub call_alloc_max_pct: f64,
    pub entry_limit_mid_offset: f64,
    pub entry_limit_max_inside_ask: f64,
    pub option_tick_size: f64,
    pub anti_chase_max_1m_move_pct: f64,
    pub anti_chase_timeout_seconds: i32,
    pub global_max_consecutive_stops: i32,
    pub global_daily_drawdown_pct: f64,
    pub call_max_stops_per_day: i32,
    pub put_hard_premium_stop_pct: f64,
    pub put_hard_premium_ceiling_pct: f64,
    pub call_hard_premium_stop_pct: f64,
    pub call_hard_premium_ceiling_pct: f64,
    pub put_time_stop_minutes: f64,
    pub put_time_stop_mfe_min_pct: f64,
    pub call_time_stop_minutes: f64,
    pub call_time_stop_mfe_min_pct: f64,
    pub time_stop_max_dte: i32,
    pub pre_catalyst_max_dte: i32,
    pub stop_marketable_limit_offset: f64,
    pub t1_scale_pct: f64,
    pub t2_scale_pct: f64,
    pub put_t1_gain_pct: f64,
    pub put_t2_gain_pct: f64,
    pub call_t1_gain_pct: f64,
    pub call_t2_gain_pct: f64,
    pub runner_lock_put_gain_pct: f64,
    pub runner_lock_call_gain_pct: f64,
    pub runner_lock_min_width: f64,
    pub runner_lock_max_width: f64,
    pub commission_per_contract: f64,
    pub contract_multiplier: i32,
    pub observe_only_start_et: String,
    pub prime_window_1_start_et: String,
    pub selective_trend_start_et: String,
    pub midday_chop_start_et: String,
    pub pre_afternoon_wait_start_et: String,
    pub prime_window_2_start_et: String,
    pub exits_only_start_et: String,
    pub hard_0dte_flatten_et: String,
    pub allow_selective_trend_window: bool,
    pub single_contract_t1_trail_be: bool,
    pub historical_intrabar_bs_reprice: bool,
    pub runner_lock_min_open_interest: i32,
    pub runner_lock_max_spread_dollars: f64,
    pub runner_lock_max_spread_pct_of_mid: f64,
    pub dead_zone_put_sizing_mult: f64,
    pub debit_spread_hard_stop_pct: Option<f64>,
    pub intrabar_breakeven_stop: bool,
    pub breakeven_buffer_dollars: f64,
    pub single_contract_ratchet_arm_pct: Option<f64>,
    pub single_contract_ratchet_floor_pct: f64,
    pub eod_unlocked_flatten_mode: String,
    pub eod_unlocked_flatten_et: String,
    pub eod_unlocked_flatten_max_dte: i32,
    pub eod_unlocked_morning_hold_min: f64,
    pub selective_trend_require_wall_magnet: bool,
    pub max_concurrent_same_direction: Option<i32>,
    pub same_bar_symbol_priority: String,
    pub call_single_contract_ratchet_arm_pct: Option<f64>,
    pub call_single_contract_ratchet_floor_pct: Option<f64>,
    pub credit_spread_profit_target_pct: f64,
    pub credit_spread_stop_loss_mult: f64,
    pub credit_spread_chart_stop_mode: String,
    pub credit_short_strike_stop_buffer_pct: f64,
    pub disable_max_hold_on_credit_spreads: bool,
    pub multiday_spread_min_trading_dte: i32,
    pub disable_spot_t1_on_multiday_spreads: bool,
    pub disable_5m_chart_stop_on_multiday_debit_spreads: bool,
    pub disable_ratchet_on_multiday_spreads: bool,
    pub exit_spreads_on_bull_trend_loss: bool,
    #[serde(alias = "position_sizing_mode")]
    pub sizing_mode: String,
    pub put_stop_risk_pct: Option<f64>,
    pub call_stop_risk_pct: Option<f64>,
    pub max_position_notional_pct: Option<f64>,
    pub enable_vpa_climax_profit_lock: bool,
    pub vpa_climax_min_gain_pct: f64,
    pub vpa_climax_min_rvol: f64,
    pub vpa_climax_reversal_wick_min: f64,
    pub vpa_climax_stall_max_spread_ratio: f64,
    pub enable_vpa_anomaly_scratch: bool,
    pub vpa_scratch_max_elapsed_minutes: f64,
    pub vpa_scratch_min_loss_pct: f64,
    pub vpa_scratch_min_rvol: f64,
}

impl Default for RiskLimitsConfig {
    fn default() -> Self {
        Self {
            put_alloc_pct: 0.015,
            put_alloc_min_pct: 0.010,
            put_alloc_max_pct: 0.020,
            call_alloc_pct: 0.0075,
            call_alloc_min_pct: 0.005,
            call_alloc_max_pct: 0.0125,
            entry_limit_mid_offset: 0.01,
            entry_limit_max_inside_ask: 0.02,
            option_tick_size: 0.01,
            anti_chase_max_1m_move_pct: 0.0015,
            anti_chase_timeout_seconds: 90,
            global_max_consecutive_stops: 2,
            global_daily_drawdown_pct: 0.015,
            call_max_stops_per_day: 2,
            put_hard_premium_stop_pct: -0.25,
            put_hard_premium_ceiling_pct: -0.30,
            call_hard_premium_stop_pct: -0.20,
            call_hard_premium_ceiling_pct: -0.25,
            put_time_stop_minutes: 35.0,
            put_time_stop_mfe_min_pct: 0.12,
            call_time_stop_minutes: 25.0,
            call_time_stop_mfe_min_pct: 0.10,
            time_stop_max_dte: 1,
            pre_catalyst_max_dte: 2,
            stop_marketable_limit_offset: 0.02,
            t1_scale_pct: 0.50,
            t2_scale_pct: 0.35,
            put_t1_gain_pct: 0.25,
            put_t2_gain_pct: 0.60,
            call_t1_gain_pct: 0.20,
            call_t2_gain_pct: 0.45,
            runner_lock_put_gain_pct: 0.60,
            runner_lock_call_gain_pct: 0.45,
            runner_lock_min_width: 3.0,
            runner_lock_max_width: 5.0,
            commission_per_contract: 0.65,
            contract_multiplier: 100,
            observe_only_start_et: "09:30:00".to_string(),
            prime_window_1_start_et: "09:45:00".to_string(),
            selective_trend_start_et: "10:45:00".to_string(),
            midday_chop_start_et: "11:30:00".to_string(),
            pre_afternoon_wait_start_et: "13:30:00".to_string(),
            prime_window_2_start_et: "14:00:00".to_string(),
            exits_only_start_et: "15:15:00".to_string(),
            hard_0dte_flatten_et: "15:30:00".to_string(),
            allow_selective_trend_window: true,
            single_contract_t1_trail_be: false,
            historical_intrabar_bs_reprice: true,
            runner_lock_min_open_interest: 500,
            runner_lock_max_spread_dollars: 0.15,
            runner_lock_max_spread_pct_of_mid: 0.02,
            dead_zone_put_sizing_mult: 1.0,
            debit_spread_hard_stop_pct: None,
            intrabar_breakeven_stop: false,
            breakeven_buffer_dollars: 0.0,
            single_contract_ratchet_arm_pct: None,
            single_contract_ratchet_floor_pct: 0.20,
            eod_unlocked_flatten_mode: "OFF".to_string(),
            eod_unlocked_flatten_et: "15:45:00".to_string(),
            eod_unlocked_flatten_max_dte: 2,
            eod_unlocked_morning_hold_min: 180.0,
            selective_trend_require_wall_magnet: false,
            max_concurrent_same_direction: None,
            same_bar_symbol_priority: "ALPHABETICAL".to_string(),
            call_single_contract_ratchet_arm_pct: None,
            call_single_contract_ratchet_floor_pct: None,
            credit_spread_profit_target_pct: 0.50,
            credit_spread_stop_loss_mult: 1.25,
            credit_spread_chart_stop_mode: "INTRADAY_5M".to_string(),
            credit_short_strike_stop_buffer_pct: 0.0,
            disable_max_hold_on_credit_spreads: false,
            multiday_spread_min_trading_dte: 3,
            disable_spot_t1_on_multiday_spreads: false,
            disable_5m_chart_stop_on_multiday_debit_spreads: false,
            disable_ratchet_on_multiday_spreads: false,
            exit_spreads_on_bull_trend_loss: false,
            sizing_mode: "NOTIONAL_ALLOC".to_string(),
            put_stop_risk_pct: None,
            call_stop_risk_pct: None,
            max_position_notional_pct: None,
            enable_vpa_climax_profit_lock: false,
            vpa_climax_min_gain_pct: 0.28,
            vpa_climax_min_rvol: 1.60,
            vpa_climax_reversal_wick_min: 0.50,
            vpa_climax_stall_max_spread_ratio: 0.65,
            enable_vpa_anomaly_scratch: false,
            vpa_scratch_max_elapsed_minutes: 20.0,
            vpa_scratch_min_loss_pct: -0.06,
            vpa_scratch_min_rvol: 1.50,
        }
    }
}

impl RiskLimitsConfig {
    pub fn validate(&self) -> Result<(), String> {
        check_finite("risk.put_alloc_pct", self.put_alloc_pct)?;
        check_finite("risk.put_alloc_min_pct", self.put_alloc_min_pct)?;
        check_finite("risk.put_alloc_max_pct", self.put_alloc_max_pct)?;
        check_finite("risk.call_alloc_pct", self.call_alloc_pct)?;
        check_finite("risk.call_alloc_min_pct", self.call_alloc_min_pct)?;
        check_finite("risk.call_alloc_max_pct", self.call_alloc_max_pct)?;
        check_finite("risk.entry_limit_mid_offset", self.entry_limit_mid_offset)?;
        check_finite("risk.entry_limit_max_inside_ask", self.entry_limit_max_inside_ask)?;
        check_finite("risk.option_tick_size", self.option_tick_size)?;
        check_finite("risk.anti_chase_max_1m_move_pct", self.anti_chase_max_1m_move_pct)?;
        check_finite("risk.global_daily_drawdown_pct", self.global_daily_drawdown_pct)?;
        check_finite("risk.put_hard_premium_stop_pct", self.put_hard_premium_stop_pct)?;
        check_finite("risk.put_hard_premium_ceiling_pct", self.put_hard_premium_ceiling_pct)?;
        check_finite("risk.call_hard_premium_stop_pct", self.call_hard_premium_stop_pct)?;
        check_finite("risk.call_hard_premium_ceiling_pct", self.call_hard_premium_ceiling_pct)?;
        check_finite("risk.put_time_stop_minutes", self.put_time_stop_minutes)?;
        check_finite("risk.put_time_stop_mfe_min_pct", self.put_time_stop_mfe_min_pct)?;
        check_finite("risk.call_time_stop_minutes", self.call_time_stop_minutes)?;
        check_finite("risk.call_time_stop_mfe_min_pct", self.call_time_stop_mfe_min_pct)?;
        check_finite("risk.stop_marketable_limit_offset", self.stop_marketable_limit_offset)?;
        check_finite("risk.t1_scale_pct", self.t1_scale_pct)?;
        check_finite("risk.t2_scale_pct", self.t2_scale_pct)?;
        check_finite("risk.put_t1_gain_pct", self.put_t1_gain_pct)?;
        check_finite("risk.put_t2_gain_pct", self.put_t2_gain_pct)?;
        check_finite("risk.call_t1_gain_pct", self.call_t1_gain_pct)?;
        check_finite("risk.call_t2_gain_pct", self.call_t2_gain_pct)?;
        check_finite("risk.runner_lock_put_gain_pct", self.runner_lock_put_gain_pct)?;
        check_finite("risk.runner_lock_call_gain_pct", self.runner_lock_call_gain_pct)?;
        check_finite("risk.runner_lock_min_width", self.runner_lock_min_width)?;
        check_finite("risk.runner_lock_max_width", self.runner_lock_max_width)?;
        check_finite("risk.commission_per_contract", self.commission_per_contract)?;

        if !(self.put_alloc_min_pct <= self.put_alloc_pct && self.put_alloc_pct <= self.put_alloc_max_pct) {
            return Err(format!(
                "put_alloc_pct={} outside [{}, {}]",
                self.put_alloc_pct, self.put_alloc_min_pct, self.put_alloc_max_pct
            ));
        }
        if !(self.call_alloc_min_pct <= self.call_alloc_pct && self.call_alloc_pct <= self.call_alloc_max_pct) {
            return Err(format!(
                "call_alloc_pct={} outside [{}, {}]",
                self.call_alloc_pct, self.call_alloc_min_pct, self.call_alloc_max_pct
            ));
        }
        if self.contract_multiplier <= 0 {
            return Err("contract_multiplier must be positive".to_string());
        }
        if self.commission_per_contract < 0.0 {
            return Err("commission_per_contract must be non-negative".to_string());
        }
        if self.runner_lock_min_open_interest < 0 {
            return Err("runner_lock_min_open_interest must be non-negative".to_string());
        }
        check_range_f64(
            "risk.runner_lock_max_spread_dollars",
            self.runner_lock_max_spread_dollars,
            0.0,
            None,
            true,
            false,
        )?;
        check_range_f64(
            "risk.runner_lock_max_spread_pct_of_mid",
            self.runner_lock_max_spread_pct_of_mid,
            0.0,
            None,
            true,
            false,
        )?;
        check_range_f64(
            "risk.dead_zone_put_sizing_mult",
            self.dead_zone_put_sizing_mult,
            0.0,
            None,
            false,
            false,
        )?;
        if let Some(ds) = self.debit_spread_hard_stop_pct {
            check_finite("risk.debit_spread_hard_stop_pct", ds)?;
            if ds >= 0.0 {
                return Err(format!("debit_spread_hard_stop_pct must be finite and < 0, got {ds}"));
            }
        }
        check_range_f64(
            "risk.breakeven_buffer_dollars",
            self.breakeven_buffer_dollars,
            0.0,
            None,
            true,
            false,
        )?;
        check_opt_range_f64(
            "risk.single_contract_ratchet_arm_pct",
            self.single_contract_ratchet_arm_pct,
            0.0,
            None,
            false,
            false,
        )?;
        check_range_f64(
            "risk.single_contract_ratchet_floor_pct",
            self.single_contract_ratchet_floor_pct,
            0.0,
            None,
            true,
            false,
        )?;
        if let Some(arm) = self.single_contract_ratchet_arm_pct {
            if self.single_contract_ratchet_floor_pct >= arm {
                return Err(format!(
                    "single_contract_ratchet_floor_pct ({}) must be < single_contract_ratchet_arm_pct ({arm})",
                    self.single_contract_ratchet_floor_pct
                ));
            }
        }
        if !matches!(self.eod_unlocked_flatten_mode.as_str(), "OFF" | "SELECTIVE" | "ALL") {
            return Err(format!(
                "Invalid eod_unlocked_flatten_mode: {}",
                self.eod_unlocked_flatten_mode
            ));
        }
        if self.eod_unlocked_flatten_max_dte < 0 {
            return Err(format!(
                "eod_unlocked_flatten_max_dte must be >= 0, got {}",
                self.eod_unlocked_flatten_max_dte
            ));
        }
        check_range_f64(
            "risk.eod_unlocked_morning_hold_min",
            self.eod_unlocked_morning_hold_min,
            0.0,
            None,
            true,
            false,
        )?;
        if let Some(mc) = self.max_concurrent_same_direction {
            if mc < 1 {
                return Err(format!(
                    "max_concurrent_same_direction must be int >= 1 when set, got {mc}"
                ));
            }
        }
        if !matches!(self.same_bar_symbol_priority.as_str(), "ALPHABETICAL" | "PRIMARY_ORDER") {
            return Err(format!(
                "Invalid same_bar_symbol_priority: {}",
                self.same_bar_symbol_priority
            ));
        }
        check_opt_range_f64(
            "risk.call_single_contract_ratchet_arm_pct",
            self.call_single_contract_ratchet_arm_pct,
            0.0,
            None,
            false,
            false,
        )?;
        check_opt_range_f64(
            "risk.call_single_contract_ratchet_floor_pct",
            self.call_single_contract_ratchet_floor_pct,
            0.0,
            None,
            true,
            false,
        )?;
        let eff_call_arm = self
            .call_single_contract_ratchet_arm_pct
            .or(self.single_contract_ratchet_arm_pct);
        let eff_call_floor = self
            .call_single_contract_ratchet_floor_pct
            .unwrap_or(self.single_contract_ratchet_floor_pct);
        if let Some(arm) = eff_call_arm {
            if eff_call_floor >= arm {
                return Err(format!(
                    "effective call ratchet floor ({eff_call_floor}) must be < effective call ratchet arm ({arm})"
                ));
            }
        }
        check_range_f64(
            "risk.credit_spread_profit_target_pct",
            self.credit_spread_profit_target_pct,
            0.0,
            Some(1.0),
            false,
            false,
        )?;
        check_range_f64(
            "risk.credit_spread_stop_loss_mult",
            self.credit_spread_stop_loss_mult,
            0.0,
            None,
            false,
            false,
        )?;
        if !matches!(
            self.credit_spread_chart_stop_mode.as_str(),
            "INTRADAY_5M" | "SHORT_STRIKE_TOUCH" | "NONE"
        ) {
            return Err(format!(
                "Invalid credit_spread_chart_stop_mode: {}",
                self.credit_spread_chart_stop_mode
            ));
        }
        check_range_f64(
            "risk.credit_short_strike_stop_buffer_pct",
            self.credit_short_strike_stop_buffer_pct,
            0.0,
            Some(0.10),
            true,
            true,
        )?;
        if self.multiday_spread_min_trading_dte < 1 {
            return Err(format!(
                "multiday_spread_min_trading_dte must be int >= 1, got {}",
                self.multiday_spread_min_trading_dte
            ));
        }
        if !matches!(self.sizing_mode.as_str(), "NOTIONAL_ALLOC" | "STOP_RISK_PCT") {
            return Err(format!("Invalid sizing_mode: {}", self.sizing_mode));
        }
        check_opt_range_f64("risk.put_stop_risk_pct", self.put_stop_risk_pct, 0.0, Some(1.0), false, false)?;
        check_opt_range_f64("risk.call_stop_risk_pct", self.call_stop_risk_pct, 0.0, Some(1.0), false, false)?;
        check_opt_range_f64(
            "risk.max_position_notional_pct",
            self.max_position_notional_pct,
            0.0,
            Some(1.0),
            false,
            false,
        )?;
        if self.sizing_mode == "STOP_RISK_PCT" {
            if self.put_hard_premium_stop_pct >= 0.0 {
                return Err(format!(
                    "put_hard_premium_stop_pct must be finite and < 0 in STOP_RISK_PCT mode, got {}",
                    self.put_hard_premium_stop_pct
                ));
            }
            if self.call_hard_premium_stop_pct >= 0.0 {
                return Err(format!(
                    "call_hard_premium_stop_pct must be finite and < 0 in STOP_RISK_PCT mode, got {}",
                    self.call_hard_premium_stop_pct
                ));
            }
            if let Some(max_not) = self.max_position_notional_pct {
                if let Some(p_risk) = self.put_stop_risk_pct {
                    if p_risk > max_not {
                        return Err(format!(
                            "put_stop_risk_pct ({p_risk}) must be <= max_position_notional_pct ({max_not})"
                        ));
                    }
                }
                if let Some(c_risk) = self.call_stop_risk_pct {
                    if c_risk > max_not {
                        return Err(format!(
                            "call_stop_risk_pct ({c_risk}) must be <= max_position_notional_pct ({max_not})"
                        ));
                    }
                }
            }
        }
        check_range_f64("risk.vpa_climax_min_gain_pct", self.vpa_climax_min_gain_pct, 0.0, Some(5.0), false, false)?;
        check_range_f64("risk.vpa_climax_min_rvol", self.vpa_climax_min_rvol, 0.0, None, false, false)?;
        check_range_f64("risk.vpa_climax_reversal_wick_min", self.vpa_climax_reversal_wick_min, 0.0, Some(1.0), false, true)?;
        check_range_f64("risk.vpa_climax_stall_max_spread_ratio", self.vpa_climax_stall_max_spread_ratio, 0.0, None, false, false)?;
        check_range_f64("risk.vpa_scratch_max_elapsed_minutes", self.vpa_scratch_max_elapsed_minutes, 0.0, None, false, false)?;
        check_range_f64("risk.vpa_scratch_min_loss_pct", self.vpa_scratch_min_loss_pct, -1.0, Some(0.0), false, true)?;
        check_range_f64("risk.vpa_scratch_min_rvol", self.vpa_scratch_min_rvol, 0.0, None, false, false)?;
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct TelemetryConfig {
    pub vega_theta_efficiency_alert_threshold: f64,
    pub vega_theta_rolling_window: i32,
    pub min_ab_sample_trades: i32,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            vega_theta_efficiency_alert_threshold: 0.80,
            vega_theta_rolling_window: 10,
            min_ab_sample_trades: 25,
        }
    }
}

impl TelemetryConfig {
    pub fn validate(&self) -> Result<(), String> {
        check_finite(
            "telemetry.vega_theta_efficiency_alert_threshold",
            self.vega_theta_efficiency_alert_threshold,
        )?;
        Ok(())
    }
}

/// Deterministic feature-precomputation cache key for WFA ``(quarter_idx, feature_key)`` dedup.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ShortDteFeatureKey {
    pub daily_trend_bias: String,
    pub primary_symbols: Vec<String>,
    pub confirmation_symbol: Option<String>,
    pub anchor_pivots: Vec<(String, String, u64, String, u64, String, u64)>,
    pub daily_trend_mode: String,
    pub daily_sma_fast_sessions: i32,
    pub daily_sma_slow_sessions: i32,
    pub rvol_lookback_sessions: i32,
    pub rvol_min_periods: i32,
    pub rvol_epoch_reset_ords: Vec<i32>,
    pub strict_rvol_warmup: bool,
    pub call_tick_window_bars: i32,
    pub gap_min_pct_bits: u64,
    pub vix_rising_lookback_bars: i32,
    pub rolling_anchor_lookback_sessions: Option<i32>,
    pub call_impulse_lookback_bars: i32,
    pub vpa_spread_lookback_bars: i32,
    pub vpa_spread_min_periods: i32,
    pub wire_profile_and_reclaim_context: bool,
    pub vp_bucket_size_bits: u64,
    pub vp_value_area_pct_bits: u64,
    pub vp_hvn_std_mult_bits: u64,
    pub vp_lvn_std_mult_bits: u64,
    pub vp_lvn_percentile_bits: u64,
    pub vp_use_proportional_distribution: bool,
    pub vp_composite_lookback_sessions: Option<i32>,
    pub iv_rank_lookback_sessions: i32,
    pub iv_rank_min_periods: i32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct ShortDteKernelConfig {
    #[serde(alias = "initial_capital")]
    pub account_equity: f64,
    pub daily_trend_bias: String,
    pub execution_vehicle: String,
    pub primary_symbols: Vec<String>,
    pub anchor_pivots: BTreeMap<String, SymbolAnchorsConfig>,
    pub macro_catalysts_et: Vec<MacroCatalystConfig>,
    pub opex_dates: Vec<String>,
    pub optional_fib_tiebreaker_enabled: bool,
    pub shadow_mode_log_inside_hvn: bool,
    pub layer1: Layer1Config,
    pub layer2: Layer2Config,
    pub layer3: Layer3Config,
    pub risk: RiskLimitsConfig,
    pub telemetry: TelemetryConfig,

    // Pre-parsed intraday second cutoffs & ordinals populated by `validate()`.
    #[serde(skip)]
    pub pre_catalyst_cutoff_sec: i32,
    #[serde(skip)]
    pub post_catalyst_observe_end_sec: i32,
    #[serde(skip)]
    pub opex_thursday_cutoff_sec: i32,
    #[serde(skip)]
    pub observe_only_start_sec: i32,
    #[serde(skip)]
    pub prime_window_1_start_sec: i32,
    #[serde(skip)]
    pub selective_trend_start_sec: i32,
    #[serde(skip)]
    pub midday_chop_start_sec: i32,
    #[serde(skip)]
    pub pre_afternoon_wait_start_sec: i32,
    #[serde(skip)]
    pub prime_window_2_start_sec: i32,
    #[serde(skip)]
    pub exits_only_start_sec: i32,
    #[serde(skip)]
    pub hard_0dte_flatten_sec: i32,
    #[serde(skip)]
    pub eod_unlocked_flatten_sec: i32,
    #[serde(skip)]
    pub opex_ords: Vec<i32>,
    #[serde(skip)]
    pub rvol_epoch_reset_ords: Vec<i32>,
    #[serde(skip)]
    pub catalyst_tuples: Vec<(i64, bool, String)>,
}

impl Default for ShortDteKernelConfig {
    fn default() -> Self {
        Self {
            account_equity: 50_000.0,
            daily_trend_bias: "BEARISH".to_string(),
            execution_vehicle: "ETF".to_string(),
            primary_symbols: vec!["SPY".to_string(), "QQQ".to_string()],
            anchor_pivots: default_anchor_pivots(),
            macro_catalysts_et: default_macro_catalysts(),
            opex_dates: vec!["2026-12-18".to_string()],
            optional_fib_tiebreaker_enabled: false,
            shadow_mode_log_inside_hvn: false,
            layer1: Layer1Config::default(),
            layer2: Layer2Config::default(),
            layer3: Layer3Config::default(),
            risk: RiskLimitsConfig::default(),
            telemetry: TelemetryConfig::default(),
            pre_catalyst_cutoff_sec: 0,
            post_catalyst_observe_end_sec: 0,
            opex_thursday_cutoff_sec: 0,
            observe_only_start_sec: 0,
            prime_window_1_start_sec: 0,
            selective_trend_start_sec: 0,
            midday_chop_start_sec: 0,
            pre_afternoon_wait_start_sec: 0,
            prime_window_2_start_sec: 0,
            exits_only_start_sec: 0,
            hard_0dte_flatten_sec: 0,
            eod_unlocked_flatten_sec: 0,
            opex_ords: Vec::new(),
            rvol_epoch_reset_ords: Vec::new(),
            catalyst_tuples: Vec::new(),
        }
    }
}

impl ShortDteKernelConfig {
    pub fn from_json_str(payload: &str) -> Result<Self, String> {
        let stripped = payload.strip_prefix('\u{feff}').unwrap_or(payload);
        let mut cfg: Self = serde_json::from_str(stripped)
            .map_err(|e| format!("Invalid ShortDteKernelConfig JSON: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&mut self) -> Result<(), String> {
        check_finite("account_equity", self.account_equity)?;
        if self.account_equity <= 0.0 {
            return Err(format!(
                "account_equity must be positive, got {}",
                self.account_equity
            ));
        }
        if !matches!(self.daily_trend_bias.as_str(), "BEARISH" | "BULLISH" | "NEUTRAL") {
            return Err(format!("Invalid daily_trend_bias: {}", self.daily_trend_bias));
        }
        if !matches!(self.execution_vehicle.as_str(), "ETF" | "INDEX_CASH_SETTLED") {
            return Err(format!("Invalid execution_vehicle: {}", self.execution_vehicle));
        }

        // Normalize primary_symbols (trim, uppercase, drop empties).
        self.primary_symbols = self
            .primary_symbols
            .iter()
            .map(|s| s.trim().to_ascii_uppercase())
            .filter(|s| !s.is_empty())
            .collect();

        // Uppercase anchor_pivots keys and validate pivots.
        let mut norm_anchors: BTreeMap<String, SymbolAnchorsConfig> = BTreeMap::new();
        for (k, v) in std::mem::take(&mut self.anchor_pivots) {
            let up = k.trim().to_ascii_uppercase();
            v.validate(&up)?;
            norm_anchors.insert(up, v);
        }
        self.anchor_pivots = norm_anchors;

        // Validate sub-configs.
        self.layer1.validate()?;
        self.rvol_epoch_reset_ords = self.layer2.validate()?;
        self.layer3.validate()?;
        self.risk.validate()?;
        self.telemetry.validate()?;

        // Pre-parse intraday time cutoffs (seconds since midnight).
        self.pre_catalyst_cutoff_sec = parse_hhmmss_to_secs(&self.layer1.pre_catalyst_cutoff_et)?;
        self.post_catalyst_observe_end_sec =
            parse_hhmmss_to_secs(&self.layer1.post_catalyst_observe_end_et)?;
        self.opex_thursday_cutoff_sec =
            parse_hhmmss_to_secs(&self.layer1.opex_thursday_cutoff_et)?;
        self.observe_only_start_sec = parse_hhmmss_to_secs(&self.risk.observe_only_start_et)?;
        self.prime_window_1_start_sec = parse_hhmmss_to_secs(&self.risk.prime_window_1_start_et)?;
        self.selective_trend_start_sec =
            parse_hhmmss_to_secs(&self.risk.selective_trend_start_et)?;
        self.midday_chop_start_sec = parse_hhmmss_to_secs(&self.risk.midday_chop_start_et)?;
        self.pre_afternoon_wait_start_sec =
            parse_hhmmss_to_secs(&self.risk.pre_afternoon_wait_start_et)?;
        self.prime_window_2_start_sec = parse_hhmmss_to_secs(&self.risk.prime_window_2_start_et)?;
        self.exits_only_start_sec = parse_hhmmss_to_secs(&self.risk.exits_only_start_et)?;
        self.hard_0dte_flatten_sec = parse_hhmmss_to_secs(&self.risk.hard_0dte_flatten_et)?;
        self.eod_unlocked_flatten_sec = parse_hhmmss_to_secs(&self.risk.eod_unlocked_flatten_et)?;

        // Pre-parse OpEx dates.
        let mut opex_ords = Vec::with_capacity(self.opex_dates.len());
        for d in &self.opex_dates {
            opex_ords.push(parse_iso_date_ord(d)?);
        }
        self.opex_ords = opex_ords;

        // Pre-parse macro catalysts into UTC nanoseconds.
        let mut cat_tuples = Vec::with_capacity(self.macro_catalysts_et.len());
        for cat in &self.macro_catalysts_et {
            let utc_ns = parse_catalyst_timestamp_to_utc_ns(&cat.timestamp_et)?;
            cat_tuples.push((utc_ns, cat.block_overnight_holds, cat.name.clone()));
        }
        self.catalyst_tuples = cat_tuples;

        Ok(())
    }

    pub(crate) fn feature_key(&self) -> ShortDteFeatureKey {
        let anchors = self
            .anchor_pivots
            .iter()
            .map(|(sym, a)| {
                (
                    sym.clone(),
                    a.macro_high_a.date.clone(),
                    a.macro_high_a.price.to_bits(),
                    a.climax_low_b.date.clone(),
                    a.climax_low_b.price.to_bits(),
                    a.lower_high_c.date.clone(),
                    a.lower_high_c.price.to_bits(),
                )
            })
            .collect();
        ShortDteFeatureKey {
            daily_trend_bias: self.daily_trend_bias.clone(),
            primary_symbols: self.primary_symbols.clone(),
            confirmation_symbol: self.layer2.confirmation_symbol.clone(),
            anchor_pivots: anchors,
            daily_trend_mode: self.layer1.daily_trend_mode.clone(),
            daily_sma_fast_sessions: self.layer1.daily_sma_fast_sessions,
            daily_sma_slow_sessions: self.layer1.daily_sma_slow_sessions,
            rvol_lookback_sessions: self.layer2.rvol_lookback_sessions,
            rvol_min_periods: self.layer2.rvol_min_periods,
            rvol_epoch_reset_ords: self.rvol_epoch_reset_ords.clone(),
            strict_rvol_warmup: self.layer2.strict_rvol_warmup,
            call_tick_window_bars: self.layer2.call_tick_window_bars,
            gap_min_pct_bits: self.layer2.gap_min_pct.to_bits(),
            vix_rising_lookback_bars: self.layer2.vix_rising_lookback_bars,
            rolling_anchor_lookback_sessions: self.layer2.rolling_anchor_lookback_sessions,
            call_impulse_lookback_bars: self.layer2.call_impulse_lookback_bars,
            vpa_spread_lookback_bars: self.layer2.vpa_spread_lookback_bars,
            vpa_spread_min_periods: self.layer2.vpa_spread_min_periods,
            wire_profile_and_reclaim_context: self.layer2.wire_profile_and_reclaim_context,
            vp_bucket_size_bits: self.layer3.vp_bucket_size.to_bits(),
            vp_value_area_pct_bits: self.layer3.vp_value_area_pct.to_bits(),
            vp_hvn_std_mult_bits: self.layer3.vp_hvn_std_mult.to_bits(),
            vp_lvn_std_mult_bits: self.layer3.vp_lvn_std_mult.to_bits(),
            vp_lvn_percentile_bits: self.layer3.vp_lvn_percentile.to_bits(),
            vp_use_proportional_distribution: self.layer3.vp_use_proportional_distribution,
            vp_composite_lookback_sessions: self.layer3.vp_composite_lookback_sessions,
            iv_rank_lookback_sessions: self.layer3.iv_rank_lookback_sessions,
            iv_rank_min_periods: self.layer3.iv_rank_min_periods,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_json_roundtrip_and_cutoffs() {
        let cfg = ShortDteKernelConfig::from_json_str("{}").expect("default valid");
        assert_eq!(cfg.account_equity, 50_000.0);
        assert_eq!(cfg.daily_trend_bias, "BEARISH");
        assert_eq!(cfg.primary_symbols, vec!["SPY", "QQQ"]);
        assert_eq!(cfg.layer3.contract_tiers.len(), 4);
        assert!(cfg.layer3.contract_tiers.contains_key("0_DTE"));
        assert_eq!(cfg.pre_catalyst_cutoff_sec, 15 * 3600 + 45 * 60);
        assert_eq!(cfg.post_catalyst_observe_end_sec, 9 * 3600 + 44 * 60 + 59);
        assert_eq!(cfg.opex_thursday_cutoff_sec, 12 * 3600);
        assert_eq!(cfg.prime_window_1_start_sec, 9 * 3600 + 45 * 60);
        assert_eq!(cfg.hard_0dte_flatten_sec, 15 * 3600 + 30 * 60);
        assert_eq!(cfg.opex_ords.len(), 1);
        assert_eq!(cfg.opex_ords[0], date_ord_from_civil(2026, 12, 18) as i32);

        // Aliases work seamlessly.
        let aliased = ShortDteKernelConfig::from_json_str(
            r#"{"initial_capital": 125000.0, "primary_symbols": [" spy ", "qqq"], "risk": {"position_sizing_mode": "STOP_RISK_PCT"}}"#,
        )
        .expect("aliased valid");
        assert_eq!(aliased.account_equity, 125_000.0);
        assert_eq!(aliased.primary_symbols, vec!["SPY", "QQQ"]);
        assert_eq!(aliased.risk.sizing_mode, "STOP_RISK_PCT");

        // BOM stripped & epoch resets deduplicated/sorted.
        let bom_cfg = ShortDteKernelConfig::from_json_str(
            "\u{feff}{\"layer2\": {\"rvol_epoch_reset_dates\": [\"2026-06-01\", \"2025-01-02\", \"2026-06-01\"]}}",
        )
        .expect("bom valid");
        assert_eq!(bom_cfg.rvol_epoch_reset_ords.len(), 2);
        assert!(bom_cfg.rvol_epoch_reset_ords[0] < bom_cfg.rvol_epoch_reset_ords[1]);
    }

    #[test]
    fn test_rejects_nan_inf_and_invalid_bounds() {
        // Direct struct NaN / Inf checks (serde_json itself rejects literal NaN/Inf).
        let mut cfg = ShortDteKernelConfig::default();
        cfg.account_equity = f64::NAN;
        assert!(cfg.validate().is_err());

        let mut cfg = ShortDteKernelConfig::default();
        cfg.layer1.gamma_flip_grid_step = f64::INFINITY;
        assert!(cfg.validate().is_err());

        let mut cfg = ShortDteKernelConfig::default();
        cfg.layer1.min_vix_entry = Some(f64::NAN);
        assert!(cfg.validate().is_err());

        let mut cfg = ShortDteKernelConfig::default();
        cfg.layer1.em_horizons_days.push(f64::INFINITY);
        assert!(cfg.validate().is_err());

        let mut cfg = ShortDteKernelConfig::default();
        cfg.layer3.credit_spread_put_short_delta = [0.22, f64::NAN];
        assert!(cfg.validate().is_err());

        let mut cfg = ShortDteKernelConfig::default();
        cfg.anchor_pivots.get_mut("SPY").unwrap().macro_high_a.price = f64::INFINITY;
        assert!(cfg.validate().is_err());

        // account_equity <= 0.0 and commission_per_contract < 0.0
        assert!(ShortDteKernelConfig::from_json_str(r#"{"account_equity": 0.0}"#).is_err());
        assert!(ShortDteKernelConfig::from_json_str(r#"{"account_equity": -100.0}"#).is_err());
        assert!(
            ShortDteKernelConfig::from_json_str(r#"{"risk": {"commission_per_contract": -0.01}}"#)
                .is_err()
        );
        assert!(
            ShortDteKernelConfig::from_json_str(r#"{"risk": {"contract_multiplier": 0}}"#)
                .is_err()
        );
        assert!(
            ShortDteKernelConfig::from_json_str(
                r#"{"risk": {"put_alloc_pct": 0.05, "put_alloc_max_pct": 0.02}}"#
            )
            .is_err()
        );
        assert!(
            ShortDteKernelConfig::from_json_str(
                r#"{"risk": {"single_contract_ratchet_arm_pct": 0.20, "single_contract_ratchet_floor_pct": 0.20}}"#
            )
            .is_err()
        );
        assert!(
            ShortDteKernelConfig::from_json_str(
                r#"{"layer1": {"daily_sma_fast_sessions": 4}}"#
            )
            .is_err()
        );
        assert!(
            ShortDteKernelConfig::from_json_str(
                r#"{"layer1": {"daily_sma_fast_sessions": 20, "daily_sma_slow_sessions": 10}}"#
            )
            .is_err()
        );
        assert!(
            ShortDteKernelConfig::from_json_str(
                r#"{"layer2": {"confirmation_symbol": "   "}}"#
            )
            .is_err()
        );
    }

    #[test]
    fn test_rejects_unknown_enums_and_bad_tiers() {
        for payload in [
            r#"{"daily_trend_bias": "SIDEWAYS"}"#,
            r#"{"execution_vehicle": "FUTURES"}"#,
            r#"{"layer1": {"daily_trend_mode": "EMA"}}"#,
            r#"{"layer2": {"call_breadth_mode": "BOGUS"}}"#,
            r#"{"layer3": {"call_structure_mode": "MAGIC"}}"#,
            r#"{"layer3": {"default_dte_tier": "99_DTE"}}"#,
            r#"{"layer3": {"call_dte_tier_override": "99_DTE"}}"#,
            r#"{"layer3": {"credit_dte_tier_override": "99_DTE"}}"#,
            r#"{"risk": {"credit_spread_chart_stop_mode": "TICK"}}"#,
            r#"{"risk": {"eod_unlocked_flatten_mode": "MAYBE"}}"#,
            r#"{"risk": {"same_bar_symbol_priority": "RANDOM"}}"#,
            r#"{"risk": {"sizing_mode": "KELLY"}}"#,
        ] {
            assert!(
                ShortDteKernelConfig::from_json_str(payload).is_err(),
                "expected error for {payload}"
            );
        }
        assert!(validate_option_structure("long_option").is_ok());
        assert!(validate_option_structure("iron_condor").is_err());
    }

    #[test]
    fn test_parse_hhmmss_and_iso_date() {
        assert_eq!(parse_hhmmss_to_secs("09:30").unwrap(), 9 * 3600 + 30 * 60);
        assert_eq!(parse_hhmmss_to_secs("15:45:30").unwrap(), 15 * 3600 + 45 * 60 + 30);
        assert_eq!(parse_hhmmss_to_secs("00:00:00").unwrap(), 0);
        assert_eq!(parse_hhmmss_to_secs("23:59:59").unwrap(), 86_399);
        assert!(parse_hhmmss_to_secs("24:00:00").is_err());
        assert!(parse_hhmmss_to_secs("12:60").is_err());
        assert!(parse_hhmmss_to_secs("12:00:60").is_err());
        assert!(parse_hhmmss_to_secs("bad").is_err());

        assert!(parse_iso_date_ord("2024-02-29").is_ok());
        assert!(parse_iso_date_ord("2023-02-29").is_err());
        assert!(parse_iso_date_ord("2024-13-01").is_err());
        assert!(parse_iso_date_ord("2024-04-31").is_err());
    }

    #[test]
    fn test_parse_catalyst_timestamp_formats() {
        // Explicit -05:00 (EST) matches naive ET civil time in winter.
        let t_off = parse_catalyst_timestamp_to_utc_ns("2026-12-16T08:30:00-05:00").unwrap();
        let t_naive = parse_catalyst_timestamp_to_utc_ns("2026-12-16 08:30:00").unwrap();
        let t_no_sec = parse_catalyst_timestamp_to_utc_ns("2026-12-16 08:30").unwrap();
        assert_eq!(t_off, t_naive);
        assert_eq!(t_off, t_no_sec);

        // Explicit Z (UTC) matches 08:30 EDT (-04:00) in summer.
        let t_z = parse_catalyst_timestamp_to_utc_ns("2024-06-12T12:30:00Z").unwrap();
        let t_edt = parse_catalyst_timestamp_to_utc_ns("2024-06-12 08:30:00").unwrap();
        assert_eq!(t_z, t_edt);

        // Date-only maps to 00:00:00 ET.
        let t_d = parse_catalyst_timestamp_to_utc_ns("2024-06-12").unwrap();
        assert_eq!(t_d, et_civil_time_to_utc_ns(2024, 6, 12, 0, 0, 0));

        // Malformed rejected.
        assert!(parse_catalyst_timestamp_to_utc_ns("").is_err());
        assert!(parse_catalyst_timestamp_to_utc_ns("2023-02-29 08:30:00").is_err());
        assert!(parse_catalyst_timestamp_to_utc_ns("2024-06-12T25:00:00Z").is_err());
        assert!(parse_catalyst_timestamp_to_utc_ns("not-a-date").is_err());
        assert!(
            ShortDteKernelConfig::from_json_str(
                r#"{"macro_catalysts_et": [{"timestamp_et": "bad-ts", "name": "X"}]}"#
            )
            .is_err()
        );
    }

    #[test]
    fn test_feature_key_eq_and_sensitivity() {
        let a = ShortDteKernelConfig::from_json_str("{}").unwrap();
        let b = ShortDteKernelConfig::from_json_str(r#"{"risk": {"put_t1_gain_pct": 0.40}}"#).unwrap();
        let c = ShortDteKernelConfig::from_json_str(r#"{"layer2": {"gap_min_pct": 0.005}}"#).unwrap();
        let cfg_bear =
            ShortDteKernelConfig::from_json_str(r#"{"daily_trend_bias": "BEARISH"}"#).unwrap();
        let cfg_bull =
            ShortDteKernelConfig::from_json_str(r#"{"daily_trend_bias": "BULLISH"}"#).unwrap();
        let cfg_neut =
            ShortDteKernelConfig::from_json_str(r#"{"daily_trend_bias": "NEUTRAL"}"#).unwrap();
        assert_eq!(a.feature_key(), b.feature_key());
        assert_ne!(a.feature_key(), c.feature_key());
        assert_ne!(cfg_bear.feature_key(), cfg_bull.feature_key());
        assert_ne!(cfg_bear.feature_key(), cfg_neut.feature_key());
        assert_ne!(cfg_bull.feature_key(), cfg_neut.feature_key());
    }
}
