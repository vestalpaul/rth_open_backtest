//! Exact US ``America/New_York`` DST conversion and trading/calendar DTE helpers.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub const ORDINAL_EPOCH_OFFSET: i64 = 719_163; // 1970-01-01 ordinal in Python date
const SECS_PER_DAY: i64 = 86_400;
const NS_PER_SEC: i64 = 1_000_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EtDateTime {
    pub year: i32,
    pub month: u32,
    pub day: u32,
    pub date_ord: i32,
    pub weekday: i32, // 0 = Mon .. 6 = Sun
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

/// Howard Hinnant's ``civil_from_days``: unix days since 1970-01-01 -> (year, month, day).
#[inline]
pub fn civil_from_unix_days(unix_days: i64) -> (i32, u32, u32) {
    let z = unix_days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y as i32, m as u32, d as u32)
}

/// Howard Hinnant's ``days_from_civil``: (year, month, day) -> unix days since 1970-01-01.
#[inline]
pub fn unix_days_from_civil(year: i32, month: u32, day: u32) -> i64 {
    let y = year as i64 - if month <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u64;
    let m = month as u64;
    let d = day as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

#[inline]
pub fn date_ord_from_civil(year: i32, month: u32, day: u32) -> i64 {
    unix_days_from_civil(year, month, day) + ORDINAL_EPOCH_OFFSET
}

/// Weekday matching Python ``date.weekday()``: 0 = Monday .. 6 = Sunday.
#[inline]
pub fn weekday_from_ord(date_ord: i64) -> i32 {
    (date_ord - 1).rem_euclid(7) as i32
}

/// Ordinal of the 2nd Sunday of March for ``year`` (US DST start since 2007).
#[inline]
fn march_second_sunday_ord(year: i32) -> i64 {
    let mar1_ord = date_ord_from_civil(year, 3, 1);
    let mar1_wd = weekday_from_ord(mar1_ord) as i64;
    let days_to_first_sun = (6 - mar1_wd).rem_euclid(7);
    mar1_ord + days_to_first_sun + 7
}

/// Ordinal of the 1st Sunday of November for ``year`` (US DST end since 2007).
#[inline]
fn nov_first_sunday_ord(year: i32) -> i64 {
    let nov1_ord = date_ord_from_civil(year, 11, 1);
    let nov1_wd = weekday_from_ord(nov1_ord) as i64;
    let days_to_first_sun = (6 - nov1_wd).rem_euclid(7);
    nov1_ord + days_to_first_sun
}

/// Convert UTC nanoseconds since epoch to exact ``America/New_York`` components.
/// Uses post-2007 US DST rule: 2nd Sunday of March 02:00 EST (07:00 UTC) to
/// 1st Sunday of November 02:00 EDT (06:00 UTC).
#[inline]
pub fn utc_ns_to_et(utc_ns: i64) -> EtDateTime {
    let utc_secs = utc_ns.div_euclid(NS_PER_SEC);
    let utc_days = utc_secs.div_euclid(SECS_PER_DAY);
    let (utc_year, _, _) = civil_from_unix_days(utc_days);

    let dst_start_utc = (march_second_sunday_ord(utc_year) - ORDINAL_EPOCH_OFFSET) * SECS_PER_DAY
        + 7 * 3600;
    let dst_end_utc = (nov_first_sunday_ord(utc_year) - ORDINAL_EPOCH_OFFSET) * SECS_PER_DAY
        + 6 * 3600;

    let offset_secs = if utc_secs >= dst_start_utc && utc_secs < dst_end_utc {
        -4 * 3600
    } else {
        -5 * 3600
    };

    let et_secs = utc_secs + offset_secs;
    let et_days = et_secs.div_euclid(SECS_PER_DAY);
    let et_sod = et_secs.rem_euclid(SECS_PER_DAY);

    let (year, month, day) = civil_from_unix_days(et_days);
    let date_ord = et_days + ORDINAL_EPOCH_OFFSET;
    let weekday = weekday_from_ord(date_ord);
    let hour = (et_sod / 3600) as u32;
    let minute = ((et_sod % 3600) / 60) as u32;
    let second = (et_sod % 60) as u32;

    EtDateTime {
        year,
        month,
        day,
        date_ord: date_ord as i32,
        weekday,
        hour,
        minute,
        second,
    }
}

#[inline]
pub fn utc_ns_to_et_date_ord(utc_ns: i64) -> i32 {
    utc_ns_to_et(utc_ns).date_ord
}

/// O(1) count of weekday ordinals (Mon..Fri) in the half-open interval ``[start_ord, end_ord)``.
#[inline]
pub fn count_weekdays_half_open(start_ord: i64, end_ord: i64) -> i64 {
    if end_ord <= start_ord {
        return 0;
    }
    let n = end_ord - start_ord;
    let full_weeks = n / 7;
    let rem = n % 7;
    let mut count = full_weeks * 5;
    let start_wd = weekday_from_ord(start_ord) as i64;
    for k in 0..rem {
        if (start_wd + k) % 7 < 5 {
            count += 1;
        }
    }
    count
}

/// Advance ``start_ord`` forward by ``trading_days`` weekday sessions (Mon-Fri).
/// If ``trading_days <= 0``, returns ``start_ord``.
#[inline]
pub fn add_trading_days_ord(start_ord: i32, trading_days: i32) -> i32 {
    if trading_days <= 0 {
        return start_ord;
    }
    let mut cur = start_ord;
    let mut remaining = trading_days;
    while remaining > 0 {
        cur += 1;
        if weekday_from_ord(cur as i64) < 5 {
            remaining -= 1;
        }
    }
    cur
}

#[inline]
pub fn trading_session_dte_impl(as_of_ord: i32, exp_ord: i32) -> i32 {
    if exp_ord < as_of_ord {
        return -1;
    }
    if exp_ord == as_of_ord {
        return 0;
    }
    count_weekdays_half_open(as_of_ord as i64, exp_ord as i64) as i32
}

#[inline]
pub fn trading_days_to_expiry_impl(as_of_utc_ns: i64, exp_ord: i32) -> f64 {
    let et = utc_ns_to_et(as_of_utc_ns);
    if et.date_ord > exp_ord {
        return 0.0;
    }
    let minute_of_day = et.hour as f64 * 60.0 + et.minute as f64 + (et.second as f64) / 60.0;
    let today_rem = if et.weekday < 5 {
        if minute_of_day <= 9.5 * 60.0 {
            1.0
        } else if minute_of_day >= 16.0 * 60.0 {
            0.0
        } else {
            (16.0 * 60.0 - minute_of_day) / 390.0
        }
    } else {
        0.0
    };
    if et.date_ord == exp_ord {
        return today_rem;
    }
    let future_bdays = count_weekdays_half_open(et.date_ord as i64 + 1, exp_ord as i64 + 1);
    today_rem + future_bdays as f64
}

pub fn years_to_expiry_impl(
    as_of_utc_ns: i64,
    exp_ord: i32,
    trading_days_per_year: f64,
) -> PyResult<f64> {
    if trading_days_per_year <= 0.0 || !trading_days_per_year.is_finite() {
        return Err(PyValueError::new_err(
            "trading_days_per_year must be positive",
        ));
    }
    Ok(trading_days_to_expiry_impl(as_of_utc_ns, exp_ord) / trading_days_per_year)
}

#[inline]
pub fn calendar_years_to_expiry_impl(as_of_utc_ns: i64, exp_ord: i32) -> f64 {
    let unix_days = exp_ord as i64 - ORDINAL_EPOCH_OFFSET;
    let (exp_year, _, _) = civil_from_unix_days(unix_days);
    let exp_ord64 = exp_ord as i64;
    // On the 1st Sunday of November DST ends at 02:00 local, so 16:00 local is EST (21:00 UTC).
    let is_edt_at_1600 =
        exp_ord64 >= march_second_sunday_ord(exp_year) && exp_ord64 < nov_first_sunday_ord(exp_year);
    let close_utc_secs = unix_days * SECS_PER_DAY + if is_edt_at_1600 { 20 * 3600 } else { 21 * 3600 };
    let close_utc_ns = (close_utc_secs as i128) * (NS_PER_SEC as i128);
    let delta_ns = close_utc_ns - (as_of_utc_ns as i128);
    let delta_secs = (delta_ns as f64) / 1_000_000_000.0;
    0.0_f64.max(delta_secs / (365.0 * 86_400.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dst_transitions_2024() {
        // 2024-03-10 is 2nd Sunday of March: 06:59:59 UTC = 01:59:59 EST, 07:00:00 UTC = 03:00:00 EDT
        let mar10_unix = unix_days_from_civil(2024, 3, 10);
        let before = utc_ns_to_et((mar10_unix * SECS_PER_DAY + 6 * 3600 + 59 * 60 + 59) * NS_PER_SEC);
        assert_eq!((before.hour, before.minute, before.second), (1, 59, 59));
        let after = utc_ns_to_et((mar10_unix * SECS_PER_DAY + 7 * 3600) * NS_PER_SEC);
        assert_eq!((after.hour, after.minute, after.second), (3, 0, 0));

        // 2024-11-03 is 1st Sunday of November: 05:59:59 UTC = 01:59:59 EDT, 06:00:00 UTC = 01:00:00 EST
        let nov03_unix = unix_days_from_civil(2024, 11, 3);
        let before = utc_ns_to_et((nov03_unix * SECS_PER_DAY + 5 * 3600 + 59 * 60 + 59) * NS_PER_SEC);
        assert_eq!((before.hour, before.minute, before.second), (1, 59, 59));
        let after = utc_ns_to_et((nov03_unix * SECS_PER_DAY + 6 * 3600) * NS_PER_SEC);
        assert_eq!((after.hour, after.minute, after.second), (1, 0, 0));
    }

    #[test]
    fn test_trading_session_dte_and_calendar_years() {
        let fri = date_ord_from_civil(2024, 1, 5) as i32; // Fri
        let mon = date_ord_from_civil(2024, 1, 8) as i32; // Mon
        let tue = date_ord_from_civil(2024, 1, 9) as i32; // Tue
        assert_eq!(trading_session_dte_impl(fri, fri), 0);
        assert_eq!(trading_session_dte_impl(fri, mon), 1);
        assert_eq!(trading_session_dte_impl(fri, tue), 2);
        assert_eq!(trading_session_dte_impl(mon, fri), -1);

        // 2024-03-08 16:00 EST (21:00 UTC) -> 2024-03-11 16:00 EDT (20:00 UTC) = 71 hours
        let as_of = (unix_days_from_civil(2024, 3, 8) * SECS_PER_DAY + 21 * 3600) * NS_PER_SEC;
        let exp = date_ord_from_civil(2024, 3, 11) as i32;
        let cal_y = calendar_years_to_expiry_impl(as_of, exp);
        let expected = (71.0 * 3600.0) / (365.0 * 86_400.0);
        assert!((cal_y - expected).abs() < 1e-15);
    }

    #[test]
    fn test_negative_utc_ns_before_epoch() {
        // 1969-12-31 23:00:00 UTC -> 1969-12-31 18:00:00 EST
        let et = utc_ns_to_et(-3600 * NS_PER_SEC);
        assert_eq!((et.year, et.month, et.day, et.hour), (1969, 12, 31, 18));
    }

    #[test]
    fn test_add_trading_days_ord_weekends_and_zero() {
        let fri = date_ord_from_civil(2024, 1, 5) as i32; // Fri
        let sat = date_ord_from_civil(2024, 1, 6) as i32; // Sat
        let mon = date_ord_from_civil(2024, 1, 8) as i32; // Mon
        let tue = date_ord_from_civil(2024, 1, 9) as i32; // Tue
        let next_fri = date_ord_from_civil(2024, 1, 12) as i32; // Fri

        assert_eq!(add_trading_days_ord(fri, 0), fri);
        assert_eq!(add_trading_days_ord(fri, -2), fri);
        assert_eq!(add_trading_days_ord(fri, 1), mon);
        assert_eq!(add_trading_days_ord(fri, 2), tue);
        assert_eq!(add_trading_days_ord(fri, 5), next_fri);
        assert_eq!(add_trading_days_ord(sat, 1), mon);
        assert_eq!(add_trading_days_ord(sat, 0), sat);
    }
}
