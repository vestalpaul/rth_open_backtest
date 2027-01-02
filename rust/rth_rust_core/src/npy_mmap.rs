//! Zero-copy NumPy ``.npy`` v1/v2/v3 memory-mapped reader and buffer validator.

use std::fs::File;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyByteArrayMethods, PyBytes};
use serde::Deserialize;

/// A contiguous immutable typed slice backed either by a zero-copy OS ``Mmap``
/// or by an aligned owned ``Vec<T>`` (for empty arrays, unaligned payloads, or
/// Python in-memory buffers).
pub enum TypedArray<T: Copy + Send + Sync + 'static> {
    Mapped {
        _mmap: Arc<Mmap>,
        ptr: *const T,
        len: usize,
        _marker: PhantomData<T>,
    },
    Owned(Vec<T>),
}

// SAFETY: Mmap is immutable read-only memory kept alive by Arc<Mmap> for the
// lifetime of `TypedArray`, and `T` is `Copy + Send + Sync + 'static` primitive data.
unsafe impl<T: Copy + Send + Sync + 'static> Send for TypedArray<T> {}
unsafe impl<T: Copy + Send + Sync + 'static> Sync for TypedArray<T> {}

impl<T: Copy + Send + Sync + 'static> TypedArray<T> {
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        match self {
            TypedArray::Mapped { ptr, len, .. } => {
                if *len == 0 {
                    &[]
                } else {
                    // SAFETY: Verified non-null, aligned to align_of::<T>(), initialized,
                    // in bounds of `_mmap`, and immutable for the lifetime of `&self`.
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
            TypedArray::Owned(vec) => vec.as_slice(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            TypedArray::Mapped { len, .. } => *len,
            TypedArray::Owned(vec) => vec.len(),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct MmapMetaJson {
    pub schema_version: u32,
    #[serde(default)]
    pub arrays_subdir: String,
    #[serde(default)]
    pub has_custom_dte_calendar: bool,
    #[serde(default)]
    pub has_custom_dte_trading: bool,
}

pub fn read_meta_json(cache_dir: &Path) -> PyResult<(MmapMetaJson, PathBuf)> {
    let meta_path = cache_dir.join("meta.json");
    let raw = std::fs::read_to_string(&meta_path).map_err(|e| {
        PyValueError::new_err(format!("Failed to read '{}': {e}", meta_path.display()))
    })?;
    let meta: MmapMetaJson = serde_json::from_str(&raw).map_err(|e| {
        PyValueError::new_err(format!("Invalid JSON in '{}': {e}", meta_path.display()))
    })?;
    if meta.schema_version != 2 {
        return Err(PyValueError::new_err(format!(
            "Unsupported mmap cache schema_version={}, expected 2",
            meta.schema_version
        )));
    }
    let arrays_dir = if meta.arrays_subdir.is_empty() {
        cache_dir.to_path_buf()
    } else {
        cache_dir.join(&meta.arrays_subdir)
    };
    Ok((meta, arrays_dir))
}

fn extract_header_str_field<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("'{key}':");
    let idx = header.find(&pat)?;
    let rest = header[idx + pat.len()..].trim_start();
    if let Some(after_quote) = rest.strip_prefix('\'') {
        let end = after_quote.find('\'')?;
        Some(&after_quote[..end])
    } else if let Some(after_dquote) = rest.strip_prefix('"') {
        let end = after_dquote.find('"')?;
        Some(&after_dquote[..end])
    } else {
        None
    }
}

fn extract_header_bool_field(header: &str, key: &str) -> Option<bool> {
    let pat = format!("'{key}':");
    let idx = header.find(&pat)?;
    let rest = header[idx + pat.len()..].trim_start();
    if rest.starts_with("False") {
        Some(false)
    } else if rest.starts_with("True") {
        Some(true)
    } else {
        None
    }
}

fn extract_header_1d_shape(header: &str) -> Option<usize> {
    let pat = "'shape':";
    let idx = header.find(pat)?;
    let rest = header[idx + pat.len()..].trim_start();
    let inner = rest.strip_prefix('(')?;
    let close = inner.find(')')?;
    let body = inner[..close].trim();
    let parts: Vec<&str> = body
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() != 1 {
        return None;
    }
    // Check that 1-D shape has trailing comma or single integer cleanly.
    parts[0].parse::<usize>().ok()
}

fn parse_npy_header(bytes: &[u8], expected_descr: &str, label: &str) -> PyResult<(usize, usize)> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(PyValueError::new_err(format!(
            "Invalid .npy magic header in '{label}'"
        )));
    }
    let major = bytes[6];
    let (header_offset, header_len) = match major {
        1 => {
            let hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (10usize, hl)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(PyValueError::new_err(format!(
                    "Truncated .npy v{major} header in '{label}'"
                )));
            }
            let hl = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (12usize, hl)
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unsupported .npy version {major} in '{label}'"
            )));
        }
    };
    let data_offset = header_offset.checked_add(header_len).ok_or_else(|| {
        PyValueError::new_err(format!("Header overflow in '{label}'"))
    })?;
    if data_offset > bytes.len() {
        return Err(PyValueError::new_err(format!(
            "Truncated .npy header payload in '{label}'"
        )));
    }
    let header_bytes = &bytes[header_offset..data_offset];
    let header_str = std::str::from_utf8(header_bytes).map_err(|e| {
        PyValueError::new_err(format!("Non-UTF8 .npy header in '{label}': {e}"))
    })?;

    let descr = extract_header_str_field(header_str, "descr").ok_or_else(|| {
        PyValueError::new_err(format!("Missing descr in .npy header '{label}'"))
    })?;
    if descr != expected_descr {
        return Err(PyValueError::new_err(format!(
            "Dtype mismatch in '{label}': got '{descr}', expected '{expected_descr}'"
        )));
    }

    let fortran_order = extract_header_bool_field(header_str, "fortran_order").ok_or_else(|| {
        PyValueError::new_err(format!("Missing fortran_order in .npy header '{label}'"))
    })?;
    if fortran_order {
        return Err(PyValueError::new_err(format!(
            "Fortran-ordered .npy not supported in '{label}'"
        )));
    }

    let elem_count = extract_header_1d_shape(header_str).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Expected 1-D shape in .npy header '{label}', got: {header_str}"
        ))
    })?;

    Ok((data_offset, elem_count))
}

fn copy_bytes_to_vec<T: Copy + Send + Sync + 'static>(
    payload: &[u8],
    elem_count: usize,
) -> PyResult<Vec<T>> {
    let elem_size = std::mem::size_of::<T>();
    let expected_bytes = elem_count
        .checked_mul(elem_size)
        .ok_or_else(|| PyValueError::new_err("Array byte size overflow"))?;
    if payload.len() != expected_bytes {
        return Err(PyValueError::new_err(format!(
            "Buffer byte length mismatch: got {}, expected {}",
            payload.len(),
            expected_bytes
        )));
    }
    if elem_count == 0 {
        return Ok(Vec::new());
    }
    let mut out: Vec<T> = Vec::with_capacity(elem_count);
    // SAFETY: `out` has capacity `elem_count * size_of::<T>()`, `payload` has exact
    // length `elem_count * size_of::<T>()`, and `T` is a plain `Copy` scalar type
    // with all bit patterns valid (`i32`, `i64`, `f64`, `u8`).
    unsafe {
        std::ptr::copy_nonoverlapping(
            payload.as_ptr(),
            out.as_mut_ptr() as *mut u8,
            expected_bytes,
        );
        out.set_len(elem_count);
    }
    Ok(out)
}

/// Validate and decode a 1-D C-contiguous `.npy` payload from raw bytes (shared by both
/// `memmap2::Mmap` and `std::fs::read` paths).
pub(crate) fn validate_and_load_npy_bytes<T: Copy + Send + Sync + 'static>(
    bytes: &[u8],
    expected_descr: &str,
    label: &str,
) -> PyResult<Vec<T>> {
    let (data_offset, elem_count) = parse_npy_header(bytes, expected_descr, label)?;
    let elem_size = std::mem::size_of::<T>();
    let expected_bytes = elem_count
        .checked_mul(elem_size)
        .ok_or_else(|| PyValueError::new_err(format!("Size overflow in '{label}'")))?;
    let actual_bytes = bytes.len().saturating_sub(data_offset);
    if actual_bytes != expected_bytes {
        return Err(PyValueError::new_err(format!(
            "Byte length mismatch in '{label}': payload={actual_bytes}, expected={expected_bytes}"
        )));
    }
    copy_bytes_to_vec::<T>(&bytes[data_offset..data_offset + expected_bytes], elem_count)
}

pub fn load_npy_bytes<T: Copy + Send + Sync + 'static>(
    path: &Path,
    expected_descr: &str,
) -> PyResult<TypedArray<T>> {
    let bytes = std::fs::read(path).map_err(|e| {
        PyValueError::new_err(format!("Failed to read '{}': {e}", path.display()))
    })?;
    let label = path.to_string_lossy();
    let vec = validate_and_load_npy_bytes::<T>(&bytes, expected_descr, &label)?;
    Ok(TypedArray::Owned(vec))
}

pub fn load_npy_mmap<T: Copy + Send + Sync + 'static>(
    path: &Path,
    expected_descr: &str,
) -> PyResult<TypedArray<T>> {
    let file = File::open(path).map_err(|e| {
        PyValueError::new_err(format!("Failed to open '{}': {e}", path.display()))
    })?;
    // SAFETY: Cache files are immutable once meta.json is written.
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| {
        PyValueError::new_err(format!("Failed to mmap '{}': {e}", path.display()))
    })?;
    let label = path.to_string_lossy();
    let (data_offset, elem_count) = parse_npy_header(&mmap, expected_descr, &label)?;
    let elem_size = std::mem::size_of::<T>();
    let expected_bytes = elem_count
        .checked_mul(elem_size)
        .ok_or_else(|| PyValueError::new_err(format!("Size overflow in '{label}'")))?;
    let actual_bytes = mmap.len().saturating_sub(data_offset);
    if actual_bytes != expected_bytes {
        return Err(PyValueError::new_err(format!(
            "Byte length mismatch in '{label}': payload={actual_bytes}, expected={expected_bytes}"
        )));
    }
    if elem_count == 0 {
        return Ok(TypedArray::Owned(Vec::new()));
    }
    let data_ptr = unsafe { mmap.as_ptr().add(data_offset) };
    if (data_ptr as usize) % std::mem::align_of::<T>() == 0 {
        let arc_mmap = Arc::new(mmap);
        Ok(TypedArray::Mapped {
            _mmap: arc_mmap,
            ptr: data_ptr as *const T,
            len: elem_count,
            _marker: PhantomData,
        })
    } else {
        let vec = copy_bytes_to_vec::<T>(&mmap[data_offset..data_offset + expected_bytes], elem_count)?;
        Ok(TypedArray::Owned(vec))
    }
}

/// Scalar types accepted by [`load_py_buffer`] with PEP 3118 `memoryview.format` validation.
pub trait BufferScalar: Copy + Send + Sync + 'static {
    fn matches_memoryview_format(stripped_code: &str, itemsize: usize) -> bool;
}

impl BufferScalar for f64 {
    #[inline]
    fn matches_memoryview_format(stripped_code: &str, itemsize: usize) -> bool {
        stripped_code == "d" && itemsize == 8
    }
}

impl BufferScalar for i64 {
    #[inline]
    fn matches_memoryview_format(stripped_code: &str, itemsize: usize) -> bool {
        matches!(stripped_code, "q" | "l") && itemsize == 8
    }
}

impl BufferScalar for i32 {
    #[inline]
    fn matches_memoryview_format(stripped_code: &str, itemsize: usize) -> bool {
        matches!(stripped_code, "i" | "l") && itemsize == 4
    }
}

impl BufferScalar for u8 {
    #[inline]
    fn matches_memoryview_format(stripped_code: &str, itemsize: usize) -> bool {
        stripped_code == "B" && itemsize == 1
    }
}

pub fn load_py_buffer<T: BufferScalar>(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<TypedArray<T>> {
    let elem_size = std::mem::size_of::<T>();
    let owned_bytes;
    let slice: &[u8] = if let Ok(py_bytes) = obj.downcast::<PyBytes>() {
        py_bytes.as_bytes()
    } else if let Ok(py_bytearray) = obj.downcast::<PyByteArray>() {
        owned_bytes = py_bytearray.to_vec();
        owned_bytes.as_slice()
    } else {
        let mv = obj
            .py()
            .import("builtins")
            .and_then(|b| b.getattr("memoryview"))
            .and_then(|cls| cls.call1((obj,)))
            .map_err(|e| {
                PyValueError::new_err(format!("Failed to create memoryview for '{name}': {e}"))
            })?;
        let ndim: usize = mv
            .getattr("ndim")
            .and_then(|v| v.extract())
            .map_err(|e| {
                PyValueError::new_err(format!("Failed to read memoryview.ndim for '{name}': {e}"))
            })?;
        if ndim != 1 {
            return Err(PyValueError::new_err(format!(
                "Buffer '{name}' must be 1-D, got ndim={ndim}"
            )));
        }
        let itemsize: usize = mv
            .getattr("itemsize")
            .and_then(|v| v.extract())
            .map_err(|e| {
                PyValueError::new_err(format!(
                    "Failed to read memoryview.itemsize for '{name}': {e}"
                ))
            })?;
        if itemsize != elem_size {
            return Err(PyValueError::new_err(format!(
                "Buffer '{name}' itemsize mismatch: got {itemsize}, expected {elem_size}"
            )));
        }
        let fmt: String = mv
            .getattr("format")
            .and_then(|v| v.extract())
            .map_err(|e| {
                PyValueError::new_err(format!(
                    "Failed to read memoryview.format for '{name}': {e}"
                ))
            })?;
        if fmt.starts_with('>') || fmt.starts_with('!') {
            return Err(PyValueError::new_err(format!(
                "Buffer '{name}' must not be big-endian, got format '{fmt}'"
            )));
        }
        let stripped = fmt
            .strip_prefix('@')
            .or_else(|| fmt.strip_prefix('='))
            .or_else(|| fmt.strip_prefix('<'))
            .or_else(|| fmt.strip_prefix('|'))
            .unwrap_or(fmt.as_str());
        if !T::matches_memoryview_format(stripped, itemsize) {
            return Err(PyValueError::new_err(format!(
                "Buffer '{name}' dtype mismatch: got format '{fmt}' (itemsize={itemsize})"
            )));
        }
        let b_obj = mv.call_method0("tobytes").map_err(|e| {
            PyValueError::new_err(format!("Failed to extract bytes for '{name}': {e}"))
        })?;
        owned_bytes = b_obj
            .downcast::<PyBytes>()
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "memoryview.tobytes() for '{name}' did not return bytes"
                ))
            })?
            .as_bytes()
            .to_vec();
        owned_bytes.as_slice()
    };
    if slice.len() % elem_size != 0 {
        return Err(PyValueError::new_err(format!(
            "Buffer '{name}' length {} is not a multiple of element size {elem_size}",
            slice.len()
        )));
    }
    let elem_count = slice.len() / elem_size;
    let vec = copy_bytes_to_vec::<T>(slice, elem_count)?;
    Ok(TypedArray::Owned(vec))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_npy_v1_header() {
        let dict = b"{'descr': '<f8', 'fortran_order': False, 'shape': (3,), }          \n";
        let mut buf = Vec::new();
        buf.extend_from_slice(b"\x93NUMPY\x01\x00");
        buf.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        buf.extend_from_slice(dict);
        let (off, n) = parse_npy_header(&buf, "<f8", "test.npy").expect("ok");
        assert_eq!(off, 10 + dict.len());
        assert_eq!(n, 3);
        assert!(parse_npy_header(&buf, "<i8", "test.npy").is_err());
    }

    #[test]
    fn test_buffer_scalar_matches_memoryview_format() {
        // f64
        assert!(f64::matches_memoryview_format("d", 8));
        assert!(!f64::matches_memoryview_format("f", 4));
        assert!(!f64::matches_memoryview_format("d", 4));
        assert!(!f64::matches_memoryview_format("q", 8));

        // i64
        assert!(i64::matches_memoryview_format("q", 8));
        assert!(i64::matches_memoryview_format("l", 8));
        assert!(!i64::matches_memoryview_format("l", 4));
        assert!(!i64::matches_memoryview_format("i", 4));
        assert!(!i64::matches_memoryview_format("d", 8));

        // i32 (LLP64 Windows long is 4 bytes)
        assert!(i32::matches_memoryview_format("i", 4));
        assert!(i32::matches_memoryview_format("l", 4));
        assert!(!i32::matches_memoryview_format("l", 8));
        assert!(!i32::matches_memoryview_format("q", 8));
        assert!(!i32::matches_memoryview_format("f", 4));

        // u8 rejects bool ("?") and signed int8 ("b")
        assert!(u8::matches_memoryview_format("B", 1));
        assert!(!u8::matches_memoryview_format("B", 2));
        assert!(!u8::matches_memoryview_format("?", 1));
        assert!(!u8::matches_memoryview_format("b", 1));
    }
}
