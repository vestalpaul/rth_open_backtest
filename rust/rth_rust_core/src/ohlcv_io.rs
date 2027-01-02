//! Fast OHLCV CSV cleaner and 64-byte-aligned `.npy` v1.0 sidecar bundle I/O.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::dte::{unix_days_from_civil, utc_ns_to_et};
use crate::npy_mmap::{load_npy_bytes, load_npy_mmap, load_py_buffer, TypedArray};

const SECS_PER_DAY: i64 = 86_400;
const NS_PER_SEC: i64 = 1_000_000_000;
const RTH_START_MIN_ET: u32 = 9 * 60 + 30;
const MMAP_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024;

const REQUIRED_COLS: [&str; 6] = ["timestamp", "open", "high", "low", "close", "volume"];

pub type OhlcvColumns = (
    Vec<i64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
);

#[inline]
fn empty_ohlcv_columns() -> OhlcvColumns {
    (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
}

#[inline]
fn rth_last_bar_minute_et(timeframe: &str) -> PyResult<u32> {
    match timeframe {
        "1m" => Ok(15 * 60 + 59),
        "5m" => Ok(15 * 60 + 55),
        "15m" => Ok(15 * 60 + 45),
        "30m" => Ok(15 * 60 + 30),
        "1h" => Ok(15 * 60 + 30),
        "1d" => Ok(0),
        _ => Err(PyValueError::new_err(format!(
            "Unsupported timeframe '{timeframe}'. Supported: 1m, 5m, 15m, 30m, 1h, 1d"
        ))),
    }
}

#[inline]
fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

#[inline]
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

#[inline]
fn parse_fixed_u32(bytes: &[u8]) -> Option<u32> {
    let mut val = 0u32;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(val)
}

#[inline]
fn is_na_token(tok: &str) -> bool {
    tok.is_empty()
        || tok.eq_ignore_ascii_case("na")
        || tok.eq_ignore_ascii_case("nan")
        || tok.eq_ignore_ascii_case("nat")
        || tok.eq_ignore_ascii_case("none")
        || tok.eq_ignore_ascii_case("null")
        || tok.eq_ignore_ascii_case("n/a")
        || tok.eq_ignore_ascii_case("#n/a")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IsoParse {
    Ok(i64),
    Overflow,
    NotIso,
}

/// Parse standard ISO-8601 timestamp into UTC nanoseconds since Unix epoch.
/// Supports `YYYY-MM-DD` and `YYYY-MM-DD[T|t| ]HH:MM[:SS[.fraction]][Z|z|+HH:MM|-HH:MM|+HHMM|-HHMM|+HH|-HH]`.
/// Naive timestamps (without explicit offset) are treated as UTC.
fn parse_iso8601_utc_ns(tok: &str) -> IsoParse {
    let b = tok.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return IsoParse::NotIso;
    }
    let year_u = match parse_fixed_u32(&b[0..4]) {
        Some(v) => v as i32,
        None => return IsoParse::NotIso,
    };
    let month = match parse_fixed_u32(&b[5..7]) {
        Some(v) if (1..=12).contains(&v) => v,
        _ => return IsoParse::NotIso,
    };
    let dim = days_in_month(year_u, month);
    let day = match parse_fixed_u32(&b[8..10]) {
        Some(v) if v >= 1 && v <= dim => v,
        _ => return IsoParse::NotIso,
    };

    let mut hour: u32 = 0;
    let mut minute: u32 = 0;
    let mut second: u32 = 0;
    let mut frac_ns: i64 = 0;
    let mut tz_offset_secs: i64 = 0;

    if b.len() > 10 {
        let sep = b[10];
        if sep != b'T' && sep != b't' && sep != b' ' {
            return IsoParse::NotIso;
        }
        let mut pos = 11usize;
        if b.len() < pos + 5 || b[pos + 2] != b':' {
            return IsoParse::NotIso;
        }
        hour = match parse_fixed_u32(&b[pos..pos + 2]) {
            Some(v) if v <= 23 => v,
            _ => return IsoParse::NotIso,
        };
        minute = match parse_fixed_u32(&b[pos + 3..pos + 5]) {
            Some(v) if v <= 59 => v,
            _ => return IsoParse::NotIso,
        };
        pos += 5;

        if pos < b.len() && b[pos] == b':' {
            if b.len() < pos + 3 {
                return IsoParse::NotIso;
            }
            second = match parse_fixed_u32(&b[pos + 1..pos + 3]) {
                Some(v) if v <= 59 => v,
                _ => return IsoParse::NotIso,
            };
            pos += 3;

            if pos < b.len() && b[pos] == b'.' {
                pos += 1;
                let frac_start = pos;
                let mut scale: i64 = 100_000_000;
                while pos < b.len() && b[pos].is_ascii_digit() {
                    if scale > 0 {
                        frac_ns += ((b[pos] - b'0') as i64) * scale;
                        scale /= 10;
                    }
                    pos += 1;
                }
                if pos == frac_start {
                    return IsoParse::NotIso;
                }
            }
        }

        if pos < b.len() {
            let tz_bytes = &b[pos..];
            match tz_bytes {
                [b'Z'] | [b'z'] => {
                    tz_offset_secs = 0;
                }
                _ => {
                    let sign = match tz_bytes[0] {
                        b'+' => 1i64,
                        b'-' => -1i64,
                        _ => return IsoParse::NotIso,
                    };
                    let rest = &tz_bytes[1..];
                    let (tz_h, tz_m) = match rest.len() {
                        2 => {
                            let h = match parse_fixed_u32(rest) {
                                Some(v) if v <= 23 => v,
                                _ => return IsoParse::NotIso,
                            };
                            (h, 0u32)
                        }
                        4 => {
                            let h = match parse_fixed_u32(&rest[0..2]) {
                                Some(v) if v <= 23 => v,
                                _ => return IsoParse::NotIso,
                            };
                            let m = match parse_fixed_u32(&rest[2..4]) {
                                Some(v) if v <= 59 => v,
                                _ => return IsoParse::NotIso,
                            };
                            (h, m)
                        }
                        5 if rest[2] == b':' => {
                            let h = match parse_fixed_u32(&rest[0..2]) {
                                Some(v) if v <= 23 => v,
                                _ => return IsoParse::NotIso,
                            };
                            let m = match parse_fixed_u32(&rest[3..5]) {
                                Some(v) if v <= 59 => v,
                                _ => return IsoParse::NotIso,
                            };
                            (h, m)
                        }
                        _ => return IsoParse::NotIso,
                    };
                    tz_offset_secs = sign * ((tz_h as i64) * 3600 + (tz_m as i64) * 60);
                }
            }
        }
    }

    let unix_days = unix_days_from_civil(year_u, month, day);
    let local_sod = (hour as i64) * 3600 + (minute as i64) * 60 + (second as i64);
    let day_secs = match unix_days.checked_mul(SECS_PER_DAY) {
        Some(v) => v,
        None => return IsoParse::Overflow,
    };
    let utc_secs = match day_secs
        .checked_add(local_sod)
        .and_then(|v| v.checked_sub(tz_offset_secs))
    {
        Some(v) => v,
        None => return IsoParse::Overflow,
    };
    let utc_ns = match utc_secs
        .checked_mul(NS_PER_SEC)
        .and_then(|v| v.checked_add(frac_ns))
    {
        Some(v) => v,
        None => return IsoParse::Overflow,
    };
    IsoParse::Ok(utc_ns)
}

#[derive(Clone, Copy)]
struct ParsedBarRow {
    ts_ns: i64,
    row_seq: usize,
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
}

fn parse_and_clean_ohlcv_str(
    text: &str,
    timeframe: &str,
    rth_only: bool,
    allow_non_positive_prices: bool,
) -> PyResult<Option<OhlcvColumns>> {
    let last_min_et = rth_last_bar_minute_et(timeframe)?;
    if text.trim().is_empty() {
        return Ok(Some(empty_ohlcv_columns()));
    }
    if text.as_bytes().contains(&b'"') {
        return Ok(None);
    }

    let mut lines = text.split('\n');
    let mut header_line: Option<&str> = None;
    let mut is_first_line = true;
    for raw in lines.by_ref() {
        let mut line = raw.trim_end_matches('\r');
        if is_first_line {
            line = line.strip_prefix('\u{feff}').unwrap_or(line);
            is_first_line = false;
        }
        if !line.trim().is_empty() {
            header_line = Some(line);
            break;
        }
    }

    let header = match header_line {
        Some(h) => h,
        None => return Ok(Some(empty_ohlcv_columns())),
    };
    let header_cols: Vec<&str> = header.split(',').collect();
    let header_col_count = header_cols.len();

    let mut col_indices = [None::<usize>; 6];
    for (idx, col_name) in header_cols.iter().enumerate() {
        for (req_i, &req_name) in REQUIRED_COLS.iter().enumerate() {
            if *col_name == req_name {
                if col_indices[req_i].is_some() {
                    // Duplicate required column names -> defer to pandas.
                    return Ok(None);
                }
                col_indices[req_i] = Some(idx);
            }
        }
    }

    let (ts_idx, o_idx, h_idx, l_idx, c_idx, v_idx) = match (
        col_indices[0],
        col_indices[1],
        col_indices[2],
        col_indices[3],
        col_indices[4],
        col_indices[5],
    ) {
        (Some(t), Some(o), Some(h), Some(l), Some(c), Some(v)) => (t, o, h, l, c, v),
        _ => return Ok(Some(empty_ohlcv_columns())),
    };

    let mut rows: Vec<ParsedBarRow> = Vec::new();
    let mut iso_ok_count: usize = 0;
    let mut non_iso_non_na_count: usize = 0;
    let mut row_seq: usize = 0;

    for raw in lines {
        let line = raw.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() != header_col_count {
            return Ok(None);
        }

        let current_seq = row_seq;
        row_seq += 1;

        let ts_tok = fields[ts_idx].trim();
        if is_na_token(ts_tok) {
            continue;
        }
        let ts_ns = match parse_iso8601_utc_ns(ts_tok) {
            IsoParse::Ok(ns) => {
                iso_ok_count += 1;
                ns
            }
            IsoParse::Overflow => {
                // Syntactic ISO timestamp that overflows i64 ns coerces to NaT.
                continue;
            }
            IsoParse::NotIso => {
                non_iso_non_na_count += 1;
                continue;
            }
        };

        let open = match fields[o_idx].trim().parse::<f64>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let high = match fields[h_idx].trim().parse::<f64>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let low = match fields[l_idx].trim().parse::<f64>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let close = match fields[c_idx].trim().parse::<f64>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let volume = match fields[v_idx].trim().parse::<f64>() {
            Ok(v) => v,
            Err(_) => continue,
        };

        if !(open.is_finite()
            && high.is_finite()
            && low.is_finite()
            && close.is_finite()
            && volume.is_finite())
        {
            continue;
        }
        if !allow_non_positive_prices && !(open > 0.0 && high > 0.0 && low > 0.0 && close > 0.0) {
            continue;
        }
        if !(volume >= 0.0
            && high >= low
            && high >= open
            && high >= close
            && low <= open
            && low <= close)
        {
            continue;
        }

        rows.push(ParsedBarRow {
            ts_ns,
            row_seq: current_seq,
            open,
            high,
            low,
            close,
            volume,
        });
    }

    if iso_ok_count == 0 && non_iso_non_na_count > 0 {
        return Ok(None);
    }
    if rows.is_empty() {
        return Ok(Some(empty_ohlcv_columns()));
    }

    rows.sort_unstable_by_key(|r| (r.ts_ns, r.row_seq));

    let filter_rth = rth_only && timeframe != "1d";
    let mut ts_out = Vec::with_capacity(rows.len());
    let mut o_out = Vec::with_capacity(rows.len());
    let mut h_out = Vec::with_capacity(rows.len());
    let mut l_out = Vec::with_capacity(rows.len());
    let mut c_out = Vec::with_capacity(rows.len());
    let mut v_out = Vec::with_capacity(rows.len());

    let n = rows.len();
    for i in 0..n {
        // Keep only the last row of each equal-ts_ns run (keep="last").
        if i + 1 < n && rows[i + 1].ts_ns == rows[i].ts_ns {
            continue;
        }
        let r = rows[i];
        if filter_rth {
            let et = utc_ns_to_et(r.ts_ns);
            let min_et = et.hour * 60 + et.minute;
            if min_et < RTH_START_MIN_ET || min_et > last_min_et {
                continue;
            }
        }
        ts_out.push(r.ts_ns);
        o_out.push(r.open);
        h_out.push(r.high);
        l_out.push(r.low);
        c_out.push(r.close);
        v_out.push(r.volume);
    }

    Ok(Some((ts_out, o_out, h_out, l_out, c_out, v_out)))
}

#[pyfunction]
pub fn parse_and_clean_ohlcv_csv(
    csv_path: &str,
    timeframe: &str,
    rth_only: bool,
    allow_non_positive_prices: bool,
) -> PyResult<Option<OhlcvColumns>> {
    // Validate timeframe BEFORE any file existence / empty short-circuit.
    let _ = rth_last_bar_minute_et(timeframe)?;

    let path = Path::new(csv_path);
    let raw_bytes = match fs::read(path) {
        Ok(b) => b,
        Err(_) => return Ok(Some(empty_ohlcv_columns())),
    };
    if raw_bytes.is_empty() {
        return Ok(Some(empty_ohlcv_columns()));
    }
    let text = match std::str::from_utf8(&raw_bytes) {
        Ok(s) => s,
        Err(_) => return Ok(Some(empty_ohlcv_columns())),
    };
    parse_and_clean_ohlcv_str(text, timeframe, rth_only, allow_non_positive_prices)
}

fn build_npy_v1_header(descr: &str, len: usize) -> PyResult<Vec<u8>> {
    let dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({len},), }}");
    let unpadded = 10usize
        .checked_add(dict.len())
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| PyValueError::new_err(".npy header length overflow"))?;
    let padded_total = (unpadded + 63) & !63;
    let header_len = padded_total - 10;
    if header_len > u16::MAX as usize {
        return Err(PyValueError::new_err(format!(
            ".npy v1.0 header too large: {header_len}"
        )));
    }
    let pad_spaces = padded_total - unpadded;

    let mut hdr = Vec::with_capacity(padded_total);
    hdr.extend_from_slice(b"\x93NUMPY\x01\x00");
    hdr.extend_from_slice(&(header_len as u16).to_le_bytes());
    hdr.extend_from_slice(dict.as_bytes());
    hdr.resize(hdr.len() + pad_spaces, b' ');
    hdr.push(b'\n');
    Ok(hdr)
}

fn write_npy_i64(path: &Path, data: &[i64]) -> PyResult<()> {
    let hdr = build_npy_v1_header("<i8", data.len())?;
    let file = File::create(path).map_err(|e| {
        PyOSError::new_err(format!("Failed to create '{}': {e}", path.display()))
    })?;
    let mut w = BufWriter::new(file);
    w.write_all(&hdr).map_err(|e| {
        PyOSError::new_err(format!("Failed to write header '{}': {e}", path.display()))
    })?;
    for &v in data {
        w.write_all(&v.to_le_bytes()).map_err(|e| {
            PyOSError::new_err(format!("Failed to write data '{}': {e}", path.display()))
        })?;
    }
    w.flush().map_err(|e| {
        PyOSError::new_err(format!("Failed to flush '{}': {e}", path.display()))
    })?;
    Ok(())
}

fn write_npy_f64(path: &Path, data: &[f64]) -> PyResult<()> {
    let hdr = build_npy_v1_header("<f8", data.len())?;
    let file = File::create(path).map_err(|e| {
        PyOSError::new_err(format!("Failed to create '{}': {e}", path.display()))
    })?;
    let mut w = BufWriter::new(file);
    w.write_all(&hdr).map_err(|e| {
        PyOSError::new_err(format!("Failed to write header '{}': {e}", path.display()))
    })?;
    for &v in data {
        w.write_all(&v.to_le_bytes()).map_err(|e| {
            PyOSError::new_err(format!("Failed to write data '{}': {e}", path.display()))
        })?;
    }
    w.flush().map_err(|e| {
        PyOSError::new_err(format!("Failed to flush '{}': {e}", path.display()))
    })?;
    Ok(())
}

fn check_len(expected: usize, got: usize, name: &str) -> PyResult<()> {
    if got != expected {
        return Err(PyValueError::new_err(format!(
            "Buffer '{name}' length mismatch: got {got}, expected {expected}"
        )));
    }
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn write_ohlcv_npy_bundle(
    dir_path: &str,
    ts_ns_buf: &Bound<'_, PyAny>,
    opens_buf: &Bound<'_, PyAny>,
    highs_buf: &Bound<'_, PyAny>,
    lows_buf: &Bound<'_, PyAny>,
    closes_buf: &Bound<'_, PyAny>,
    vols_buf: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let ts = load_py_buffer::<i64>(ts_ns_buf, "ts_ns")?;
    let opens = load_py_buffer::<f64>(opens_buf, "open")?;
    let highs = load_py_buffer::<f64>(highs_buf, "high")?;
    let lows = load_py_buffer::<f64>(lows_buf, "low")?;
    let closes = load_py_buffer::<f64>(closes_buf, "close")?;
    let vols = load_py_buffer::<f64>(vols_buf, "volume")?;

    let n = ts.len();
    check_len(n, opens.len(), "open")?;
    check_len(n, highs.len(), "high")?;
    check_len(n, lows.len(), "low")?;
    check_len(n, closes.len(), "close")?;
    check_len(n, vols.len(), "volume")?;

    let dir = Path::new(dir_path);
    fs::create_dir_all(dir).map_err(|e| {
        PyOSError::new_err(format!("Failed to create dir '{}': {e}", dir.display()))
    })?;

    write_npy_i64(&dir.join("ts_ns.npy"), ts.as_slice())?;
    write_npy_f64(&dir.join("open.npy"), opens.as_slice())?;
    write_npy_f64(&dir.join("high.npy"), highs.as_slice())?;
    write_npy_f64(&dir.join("low.npy"), lows.as_slice())?;
    write_npy_f64(&dir.join("close.npy"), closes.as_slice())?;
    write_npy_f64(&dir.join("volume.npy"), vols.as_slice())?;
    Ok(())
}

#[cfg(target_endian = "little")]
#[inline]
fn slice_as_le_pybytes<'py, T: Copy>(py: Python<'py>, data: &[T]) -> Bound<'py, PyBytes> {
    let byte_len = std::mem::size_of_val(data);
    if byte_len == 0 {
        return PyBytes::new(py, &[]);
    }
    // SAFETY: `T` is `i64` or `f64` (plain scalar with all bit patterns valid),
    // and target platform is compile-time verified little-endian.
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, byte_len) };
    PyBytes::new(py, bytes)
}

/// Load a `.npy` column using `std::fs::read` below `MMAP_THRESHOLD_BYTES` (4 MiB)
/// to avoid Windows `CreateFileMappingW`/`MapViewOfFile` overhead and active-mmap locks
/// on small intraday sidecars, and `memmap2::Mmap` at or above the threshold.
/// Both paths enforce the identical `.npy` header, dtype, endianness, 1-D C-contiguous,
/// and exact-byte-length validator.
fn load_ohlcv_npy_array<T: Copy + Send + Sync + 'static>(
    path: &Path,
    expected_descr: &str,
) -> PyResult<TypedArray<T>> {
    let meta = fs::metadata(path).map_err(|e| {
        PyValueError::new_err(format!("Failed to stat '{}': {e}", path.display()))
    })?;
    if meta.len() < MMAP_THRESHOLD_BYTES {
        load_npy_bytes::<T>(path, expected_descr)
    } else {
        load_npy_mmap::<T>(path, expected_descr)
    }
}

#[pyfunction]
pub fn read_ohlcv_npy_bundle<'py>(
    py: Python<'py>,
    dir_path: &str,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
)> {
    let dir = Path::new(dir_path);
    let ts = load_ohlcv_npy_array::<i64>(&dir.join("ts_ns.npy"), "<i8")?;
    let opens = load_ohlcv_npy_array::<f64>(&dir.join("open.npy"), "<f8")?;
    let highs = load_ohlcv_npy_array::<f64>(&dir.join("high.npy"), "<f8")?;
    let lows = load_ohlcv_npy_array::<f64>(&dir.join("low.npy"), "<f8")?;
    let closes = load_ohlcv_npy_array::<f64>(&dir.join("close.npy"), "<f8")?;
    let vols = load_ohlcv_npy_array::<f64>(&dir.join("volume.npy"), "<f8")?;

    let n = ts.len();
    check_len(n, opens.len(), "open.npy")?;
    check_len(n, highs.len(), "high.npy")?;
    check_len(n, lows.len(), "low.npy")?;
    check_len(n, closes.len(), "close.npy")?;
    check_len(n, vols.len(), "volume.npy")?;

    Ok((
        slice_as_le_pybytes(py, ts.as_slice()),
        slice_as_le_pybytes(py, opens.as_slice()),
        slice_as_le_pybytes(py, highs.as_slice()),
        slice_as_le_pybytes(py, lows.as_slice()),
        slice_as_le_pybytes(py, closes.as_slice()),
        slice_as_le_pybytes(py, vols.as_slice()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_timeframe_validation_and_rth_last_bar_minute() {
        assert_eq!(rth_last_bar_minute_et("1m").unwrap(), 959);
        assert_eq!(rth_last_bar_minute_et("5m").unwrap(), 955);
        assert_eq!(rth_last_bar_minute_et("15m").unwrap(), 945);
        assert_eq!(rth_last_bar_minute_et("30m").unwrap(), 930);
        assert_eq!(rth_last_bar_minute_et("1h").unwrap(), 930);
        assert_eq!(rth_last_bar_minute_et("1d").unwrap(), 0);
        assert!(rth_last_bar_minute_et("2m").is_err());
        assert!(rth_last_bar_minute_et("").is_err());
    }

    #[test]
    fn test_parse_iso8601_formats_and_validation() {
        // 2024-03-11 09:30:00-04:00 == 2024-03-11T13:30:00Z
        let expected_ns =
            (unix_days_from_civil(2024, 3, 11) * SECS_PER_DAY + 13 * 3600 + 30 * 60) * NS_PER_SEC;
        assert_eq!(
            parse_iso8601_utc_ns("2024-03-11T13:30:00Z"),
            IsoParse::Ok(expected_ns)
        );
        assert_eq!(
            parse_iso8601_utc_ns("2024-03-11 13:30:00+00:00"),
            IsoParse::Ok(expected_ns)
        );
        assert_eq!(
            parse_iso8601_utc_ns("2024-03-11t09:30:00-04:00"),
            IsoParse::Ok(expected_ns)
        );
        assert_eq!(
            parse_iso8601_utc_ns("2024-03-11T09:30-0400"),
            IsoParse::Ok(expected_ns)
        );
        assert_eq!(
            parse_iso8601_utc_ns("2024-03-11T09:30-04"),
            IsoParse::Ok(expected_ns)
        );
        assert_eq!(
            parse_iso8601_utc_ns("2024-03-11T13:30:00.123456789Z"),
            IsoParse::Ok(expected_ns + 123_456_789)
        );
        assert_eq!(
            parse_iso8601_utc_ns("2024-03-11T13:30:00.5Z"),
            IsoParse::Ok(expected_ns + 500_000_000)
        );
        // Naive treated as UTC
        assert_eq!(
            parse_iso8601_utc_ns("2024-03-11 13:30:00"),
            IsoParse::Ok(expected_ns)
        );
        // Date-only
        let date_ns = unix_days_from_civil(2024, 2, 29) * SECS_PER_DAY * NS_PER_SEC;
        assert_eq!(parse_iso8601_utc_ns("2024-02-29"), IsoParse::Ok(date_ns));
        // Invalid leap day & bounds
        assert_eq!(parse_iso8601_utc_ns("2023-02-29"), IsoParse::NotIso);
        assert_eq!(parse_iso8601_utc_ns("2024-13-01"), IsoParse::NotIso);
        assert_eq!(parse_iso8601_utc_ns("2024-03-11T24:00:00Z"), IsoParse::NotIso);
        assert_eq!(parse_iso8601_utc_ns("2024-03-11T12:60:00Z"), IsoParse::NotIso);
        assert_eq!(parse_iso8601_utc_ns("2024-03-11T12:00:60Z"), IsoParse::NotIso);
        assert_eq!(parse_iso8601_utc_ns("2024-03-11T12:00:00+25:00"), IsoParse::NotIso);
        // Overflow on valid syntactic date far in the future
        assert_eq!(parse_iso8601_utc_ns("9999-01-01T00:00:00Z"), IsoParse::Overflow);
    }

    #[test]
    fn test_parse_csv_bom_dedup_keep_last_and_rth_filter() {
        // 2024-06-10 EDT (-04:00):
        //   09:25 ET -> 13:25 UTC (premarket, filtered out)
        //   09:30 ET -> 13:30 UTC (duplicate, keep last close=101.5)
        //   15:30 ET -> 19:30 UTC (kept for 1h stub bar!)
        //   15:55 ET -> 19:55 UTC (filtered out for 1h, kept for 5m)
        //   16:00 ET -> 20:00 UTC (postmarket, filtered out)
        let csv = "\u{feff}timestamp,open,high,low,close,volume\r\n\
2024-06-10T13:25:00Z,100,101,99,100.5,10\r\n\
2024-06-10T13:30:00Z,100,102,99,100.5,100\r\n\
2024-06-10T13:30:00Z,100,103,99,101.5,200\r\n\
2024-06-10T13:30:00Z,100,98,99,100,50\r\n\
2024-06-10T19:30:00Z,101,104,100,103,300\r\n\
2024-06-10T19:55:00Z,103,105,102,104,400\r\n\
2024-06-10T20:00:00Z,104,106,103,105,500\r\n";

        let res_1h = parse_and_clean_ohlcv_str(csv, "1h", true, false)
            .unwrap()
            .unwrap();
        assert_eq!(res_1h.0.len(), 2);
        assert_eq!(res_1h.4, vec![101.5, 103.0]);
        assert_eq!(res_1h.5, vec![200.0, 300.0]);

        let res_5m = parse_and_clean_ohlcv_str(csv, "5m", true, false)
            .unwrap()
            .unwrap();
        assert_eq!(res_5m.0.len(), 3);
        assert_eq!(res_5m.4, vec![101.5, 103.0, 104.0]);

        // Unfiltered includes premarket and postmarket
        let res_all = parse_and_clean_ohlcv_str(csv, "5m", false, false)
            .unwrap()
            .unwrap();
        assert_eq!(res_all.0.len(), 5);
    }

    #[test]
    fn test_parse_csv_signed_internal_and_fallbacks() {
        // Signed internal allows negative prices
        let signed = "timestamp,open,high,low,close,volume\n\
2024-06-10T13:30:00Z,-500,-100,-800,-200,0\n";
        let disallowed = parse_and_clean_ohlcv_str(signed, "5m", true, false)
            .unwrap()
            .unwrap();
        assert!(disallowed.0.is_empty());
        let allowed = parse_and_clean_ohlcv_str(signed, "5m", true, true)
            .unwrap()
            .unwrap();
        assert_eq!(allowed.0.len(), 1);
        assert_eq!(allowed.4, vec![-200.0]);

        // Quotes -> None fallback
        let quoted = "timestamp,open,high,low,close,volume\n\"2024-06-10T13:30:00Z\",1,2,1,1.5,10\n";
        assert!(parse_and_clean_ohlcv_str(quoted, "5m", true, false)
            .unwrap()
            .is_none());

        // Ragged row -> None fallback
        let ragged = "timestamp,open,high,low,close,volume\n2024-06-10T13:30:00Z,1,2,1,1.5\n";
        assert!(parse_and_clean_ohlcv_str(ragged, "5m", true, false)
            .unwrap()
            .is_none());

        // Exotic non-ISO timestamps with zero valid ISO -> None fallback
        let exotic = "timestamp,open,high,low,close,volume\nMay 1 2025 09:30,1,2,1,1.5,10\n";
        assert!(parse_and_clean_ohlcv_str(exotic, "5m", true, false)
            .unwrap()
            .is_none());

        // Missing column -> empty Some
        let missing_col = "timestamp,open,high,low,close\n2024-06-10T13:30:00Z,1,2,1,1.5\n";
        assert!(parse_and_clean_ohlcv_str(missing_col, "5m", true, false)
            .unwrap()
            .unwrap()
            .0
            .is_empty());
    }

    #[test]
    fn test_npy_bundle_write_and_read_roundtrip() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("rth_ohlcv_npy_test_{nanos}"));
        fs::create_dir_all(&tmp_dir).unwrap();

        let ts = vec![1_700_000_000_000_000_000i64, 1_700_000_300_000_000_000i64];
        let vals = vec![100.25f64, 101.75f64];

        let hdr_i = build_npy_v1_header("<i8", ts.len()).unwrap();
        assert_eq!(hdr_i.len() % 64, 0);
        let hdr_f = build_npy_v1_header("<f8", vals.len()).unwrap();
        assert_eq!(hdr_f.len() % 64, 0);

        write_npy_i64(&tmp_dir.join("ts_ns.npy"), &ts).unwrap();
        write_npy_f64(&tmp_dir.join("open.npy"), &vals).unwrap();

        let loaded_ts = load_npy_mmap::<i64>(&tmp_dir.join("ts_ns.npy"), "<i8").unwrap();
        let loaded_open = load_npy_mmap::<f64>(&tmp_dir.join("open.npy"), "<f8").unwrap();
        assert_eq!(loaded_ts.as_slice(), ts.as_slice());
        assert_eq!(loaded_open.as_slice(), vals.as_slice());

        // Drop mmap handles before removing on Windows
        drop(loaded_ts);
        drop(loaded_open);
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_npy_loader_fs_read_and_mmap_paths_valid_and_corrupt() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("rth_ohlcv_npy_paths_{nanos}"));
        fs::create_dir_all(&tmp_dir).unwrap();

        // 1. Small file (< MMAP_THRESHOLD_BYTES) exercises std::fs::read path.
        let small_vals = vec![10.5f64, 20.25f64, 30.75f64];
        let small_path = tmp_dir.join("small.npy");
        write_npy_f64(&small_path, &small_vals).unwrap();
        let loaded_small = load_ohlcv_npy_array::<f64>(&small_path, "<f8").unwrap();
        assert!(matches!(loaded_small, TypedArray::Owned(_)));
        assert_eq!(loaded_small.as_slice(), small_vals.as_slice());

        // Corrupt small file: wrong dtype and truncated payload both fail.
        assert!(load_ohlcv_npy_array::<i64>(&small_path, "<i8").is_err());
        let corrupt_small = tmp_dir.join("corrupt_small.npy");
        let mut raw = fs::read(&small_path).unwrap();
        raw.pop();
        fs::write(&corrupt_small, &raw).unwrap();
        assert!(load_ohlcv_npy_array::<f64>(&corrupt_small, "<f8").is_err());

        // 2. Large file (>= MMAP_THRESHOLD_BYTES) exercises memmap2::Mmap path.
        let n_large = (MMAP_THRESHOLD_BYTES as usize / std::mem::size_of::<f64>()) + 8;
        let large_vals: Vec<f64> = (0..n_large).map(|i| i as f64 * 0.25).collect();
        let large_path = tmp_dir.join("large.npy");
        write_npy_f64(&large_path, &large_vals).unwrap();
        let large_meta = fs::metadata(&large_path).unwrap();
        assert!(large_meta.len() >= MMAP_THRESHOLD_BYTES);

        let loaded_large = load_ohlcv_npy_array::<f64>(&large_path, "<f8").unwrap();
        assert!(matches!(loaded_large, TypedArray::Mapped { .. }));
        assert_eq!(loaded_large.len(), n_large);
        assert_eq!(loaded_large.as_slice()[0], 0.0);
        assert_eq!(loaded_large.as_slice()[n_large - 1], (n_large - 1) as f64 * 0.25);

        // Corrupt large file: wrong dtype fails on mmap path.
        assert!(load_ohlcv_npy_array::<i64>(&large_path, "<i8").is_err());

        // Drop mmap handle before removing on Windows.
        drop(loaded_large);
        let corrupt_large = tmp_dir.join("corrupt_large.npy");
        let mut lraw = fs::read(&large_path).unwrap();
        lraw.pop();
        fs::write(&corrupt_large, &lraw).unwrap();
        assert!(load_ohlcv_npy_array::<f64>(&corrupt_large, "<f8").is_err());

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
