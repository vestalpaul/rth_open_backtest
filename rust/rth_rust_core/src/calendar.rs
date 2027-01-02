//! Calendar gate evaluator and exact US ``America/New_York`` civil-to-UTC helpers.

use pyo3::prelude::*;

use crate::dte::{
    add_trading_days_ord, civil_from_unix_days, date_ord_from_civil, unix_days_from_civil,
    utc_ns_to_et, weekday_from_ord, ORDINAL_EPOCH_OFFSET,
};

const SECS_PER_DAY: i64 = 86_400;
const NS_PER_SEC: i64 = 1_000_000_000;
const NINE_THIRTY_NS: i64 = (9 * 3600 + 30 * 60) * NS_PER_SEC;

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

/// Convert civil ``America/New_York`` wall time (``fold=0``) to UTC epoch nanoseconds.
#[inline]
pub(crate) fn et_civil_time_to_utc_ns(
    year: i32,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
) -> i64 {
    let ord = date_ord_from_civil(year, month, day);
    let mar_sun = march_second_sunday_ord(year);
    let nov_sun = nov_first_sunday_ord(year);
    let local_sod = (hour as i64) * 3600 + (minute as i64) * 60 + (second as i64);
    let is_edt = if ord > mar_sun && ord < nov_sun {
        true
    } else if ord == mar_sun {
        local_sod >= 2 * 3600
    } else if ord == nov_sun {
        local_sod < 2 * 3600
    } else {
        false
    };
    let unix_days = unix_days_from_civil(year, month, day);
    let utc_secs = unix_days * SECS_PER_DAY + local_sod + if is_edt { 4 * 3600 } else { 5 * 3600 };
    utc_secs * NS_PER_SEC
}

/// Convert Python date ordinal + civil ``America/New_York`` time to UTC epoch nanoseconds.
#[inline]
pub(crate) fn et_ord_time_to_utc_ns(date_ord: i32, hour: u32, minute: u32, second: u32) -> i64 {
    let (year, month, day) = civil_from_unix_days(date_ord as i64 - ORDINAL_EPOCH_OFFSET);
    et_civil_time_to_utc_ns(year, month, day, hour, minute, second)
}

#[derive(Debug, Clone)]
struct PrecomputedCatalyst {
    utc_ns: i64,
    block_overnight_holds: bool,
    cat_date_ord: i32,
    cat_ns_of_day: i64,
    post_reason: String,
    pre_reason: String,
}

#[derive(Debug, Clone)]
struct PrecomputedOpex {
    opex_ord: i32,
    thu_ord: i32,
    rolled: i32,
    reason: String,
}

/// Pre-indexed macro catalyst and OpEx pin gate evaluator matching ``evaluate_calendar_gates``.
#[pyclass(frozen)]
pub struct RustCalendarGateIndex {
    catalysts: Vec<PrecomputedCatalyst>,
    opex: Vec<PrecomputedOpex>,
    pre_cutoff_ns: i64,
    post_observe_end_ns: i64,
    opex_thu_cutoff_ns: i64,
}

impl RustCalendarGateIndex {
    pub(crate) fn new_inner(
        catalysts: Vec<(i64, bool, String)>,
        opex_ords: Vec<i32>,
        pre_cutoff_sec: i32,
        post_observe_end_sec: i32,
        opex_thu_cutoff_sec: i32,
    ) -> Self {
        let pre_catalysts = catalysts
            .into_iter()
            .map(|(cat_utc_ns, block_overnight_holds, name)| {
                let et = utc_ns_to_et(cat_utc_ns);
                let cat_ns_of_day =
                    ((et.hour as i64) * 3600 + (et.minute as i64) * 60 + (et.second as i64))
                        * NS_PER_SEC
                        + cat_utc_ns.rem_euclid(NS_PER_SEC);
                PrecomputedCatalyst {
                    utc_ns: cat_utc_ns,
                    block_overnight_holds,
                    cat_date_ord: et.date_ord,
                    cat_ns_of_day,
                    post_reason: format!("POST_CATALYST_OBSERVE_ONLY({name})"),
                    pre_reason: format!("PRE_CATALYST_OVERNIGHT_BLOCK({name})"),
                }
            })
            .collect();

        let pre_opex = opex_ords
            .into_iter()
            .map(|opex_ord| {
                let rolled = add_trading_days_ord(opex_ord, 1);
                let (ry, rm, rd) = civil_from_unix_days(rolled as i64 - ORDINAL_EPOCH_OFFSET);
                PrecomputedOpex {
                    opex_ord,
                    thu_ord: opex_ord - 1,
                    rolled,
                    reason: format!("OPEX_PIN_GATE(roll>={ry:04}-{rm:02}-{rd:02})"),
                }
            })
            .collect();

        Self {
            catalysts: pre_catalysts,
            opex: pre_opex,
            pre_cutoff_ns: (pre_cutoff_sec as i64) * NS_PER_SEC,
            post_observe_end_ns: (post_observe_end_sec as i64) * NS_PER_SEC,
            opex_thu_cutoff_ns: (opex_thu_cutoff_sec as i64) * NS_PER_SEC,
        }
    }

    pub(crate) fn evaluate_at_ns_inner(
        &self,
        as_of_utc_ns: i64,
    ) -> (bool, bool, bool, Option<i32>, Vec<String>) {
        let et = utc_ns_to_et(as_of_utc_ns);
        let cur_ns_of_day =
            ((et.hour as i64) * 3600 + (et.minute as i64) * 60 + (et.second as i64)) * NS_PER_SEC
                + as_of_utc_ns.rem_euclid(NS_PER_SEC);
        let next_rth_ord = add_trading_days_ord(et.date_ord, 1);
        let next_rth_open_utc_ns = et_ord_time_to_utc_ns(next_rth_ord, 9, 30, 0);

        let mut post_cat_observe = false;
        let mut prohibit_overnight = false;
        let mut reasons: Vec<String> = Vec::new();

        for cat in &self.catalysts {
            if cat.cat_date_ord == et.date_ord
                && cat.cat_ns_of_day <= NINE_THIRTY_NS
                && cur_ns_of_day <= self.post_observe_end_ns
            {
                post_cat_observe = true;
                reasons.push(cat.post_reason.clone());
            }
            if cat.block_overnight_holds
                && as_of_utc_ns < cat.utc_ns
                && cat.utc_ns <= next_rth_open_utc_ns
                && cur_ns_of_day >= self.pre_cutoff_ns
            {
                prohibit_overnight = true;
                reasons.push(cat.pre_reason.clone());
            }
        }

        let mut opex_pin_active = false;
        let mut min_allowed_exp: Option<i32> = None;
        for op in &self.opex {
            if (et.date_ord == op.thu_ord && cur_ns_of_day >= self.opex_thu_cutoff_ns)
                || et.date_ord == op.opex_ord
            {
                opex_pin_active = true;
                min_allowed_exp = Some(match min_allowed_exp {
                    Some(cur) => cur.max(op.rolled),
                    None => op.rolled,
                });
                reasons.push(op.reason.clone());
            }
        }

        (
            post_cat_observe,
            prohibit_overnight,
            opex_pin_active,
            min_allowed_exp,
            reasons,
        )
    }
}

#[pymethods]
impl RustCalendarGateIndex {
    #[new]
    pub fn new(
        catalysts: Vec<(i64, bool, String)>,
        opex_ords: Vec<i32>,
        pre_cutoff_sec: i32,
        post_observe_end_sec: i32,
        opex_thu_cutoff_sec: i32,
    ) -> Self {
        Self::new_inner(
            catalysts,
            opex_ords,
            pre_cutoff_sec,
            post_observe_end_sec,
            opex_thu_cutoff_sec,
        )
    }

    pub fn evaluate_at_ns(
        &self,
        as_of_utc_ns: i64,
    ) -> (bool, bool, bool, Option<i32>, Vec<String>) {
        self.evaluate_at_ns_inner(as_of_utc_ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_et_civil_time_to_utc_ns_dst_transitions() {
        // 2024-03-10 spring forward: 01:59:59 EST -> 06:59:59 UTC, 03:00:00 EDT -> 07:00:00 UTC
        let before_sf = et_civil_time_to_utc_ns(2024, 3, 10, 1, 59, 59);
        let et_b = utc_ns_to_et(before_sf);
        assert_eq!((et_b.year, et_b.month, et_b.day, et_b.hour, et_b.minute, et_b.second), (2024, 3, 10, 1, 59, 59));

        let after_sf = et_civil_time_to_utc_ns(2024, 3, 10, 3, 0, 0);
        let et_a = utc_ns_to_et(after_sf);
        assert_eq!((et_a.year, et_a.month, et_a.day, et_a.hour, et_a.minute, et_a.second), (2024, 3, 10, 3, 0, 0));
        assert_eq!(after_sf - before_sf, NS_PER_SEC);

        // 2024-11-03 fall back (fold=0): 01:30:00 EDT -> 05:30:00 UTC, 02:00:00 EST -> 07:00:00 UTC
        let fb_130 = et_civil_time_to_utc_ns(2024, 11, 3, 1, 30, 0);
        let fb_200 = et_civil_time_to_utc_ns(2024, 11, 3, 2, 0, 0);
        assert_eq!(fb_200 - fb_130, 90 * 60 * NS_PER_SEC);
        let et_130 = utc_ns_to_et(fb_130);
        assert_eq!((et_130.hour, et_130.minute), (1, 30));
        let et_200 = utc_ns_to_et(fb_200);
        assert_eq!((et_200.hour, et_200.minute), (2, 0));
    }

    #[test]
    fn test_calendar_gate_post_catalyst_boundary() {
        let cpi_ns = et_civil_time_to_utc_ns(2024, 6, 12, 8, 30, 0);
        let idx = RustCalendarGateIndex::new(
            vec![(cpi_ns, true, "CPI".to_string())],
            vec![],
            15 * 3600 + 45 * 60,
            9 * 3600 + 44 * 60 + 59,
            15 * 3600,
        );
        let t_in = et_civil_time_to_utc_ns(2024, 6, 12, 9, 44, 59);
        let (post_in, pre_in, opex_in, _, reasons_in) = idx.evaluate_at_ns(t_in);
        assert!(post_in);
        assert!(!pre_in);
        assert!(!opex_in);
        assert_eq!(reasons_in, vec!["POST_CATALYST_OBSERVE_ONLY(CPI)"]);

        let t_out = et_civil_time_to_utc_ns(2024, 6, 12, 9, 45, 0);
        let (post_out, _, _, _, reasons_out) = idx.evaluate_at_ns(t_out);
        assert!(!post_out);
        assert!(reasons_out.is_empty());
    }

    #[test]
    fn test_calendar_gate_fri_to_mon_overnight_block() {
        // Catalyst on Monday 2024-06-10 08:30 ET; check Friday 2024-06-07 15:44:59 vs 15:45:00
        let mon_cat = et_civil_time_to_utc_ns(2024, 6, 10, 8, 30, 0);
        let idx = RustCalendarGateIndex::new(
            vec![(mon_cat, true, "MON_MACRO".to_string())],
            vec![],
            15 * 3600 + 45 * 60,
            9 * 3600 + 44 * 60 + 59,
            15 * 3600,
        );
        let fri_before = et_civil_time_to_utc_ns(2024, 6, 7, 15, 44, 59);
        let (_, pre_b, _, _, rb) = idx.evaluate_at_ns(fri_before);
        assert!(!pre_b);
        assert!(rb.is_empty());

        let fri_at = et_civil_time_to_utc_ns(2024, 6, 7, 15, 45, 0);
        let (_, pre_a, _, _, ra) = idx.evaluate_at_ns(fri_at);
        assert!(pre_a);
        assert_eq!(ra, vec!["PRE_CATALYST_OVERNIGHT_BLOCK(MON_MACRO)"]);
    }

    #[test]
    fn test_calendar_gate_opex_pin_roll() {
        let opex_fri = date_ord_from_civil(2024, 6, 21) as i32;
        let expected_mon = date_ord_from_civil(2024, 6, 24) as i32;
        let idx = RustCalendarGateIndex::new(
            vec![],
            vec![opex_fri],
            15 * 3600 + 45 * 60,
            9 * 3600 + 44 * 60 + 59,
            15 * 3600,
        );
        let thu_before = et_civil_time_to_utc_ns(2024, 6, 20, 14, 59, 59);
        assert!(!idx.evaluate_at_ns(thu_before).2);

        let thu_at = et_civil_time_to_utc_ns(2024, 6, 20, 15, 0, 0);
        let (_, _, active_t, min_exp_t, reasons_t) = idx.evaluate_at_ns(thu_at);
        assert!(active_t);
        assert_eq!(min_exp_t, Some(expected_mon));
        assert_eq!(reasons_t, vec!["OPEX_PIN_GATE(roll>=2024-06-24)"]);

        let fri_open = et_civil_time_to_utc_ns(2024, 6, 21, 9, 30, 0);
        let (_, _, active_f, min_exp_f, _) = idx.evaluate_at_ns(fri_open);
        assert!(active_f);
        assert_eq!(min_exp_f, Some(expected_mon));
    }
}
