//! PyO3 ABI3 extension module exposing zero-copy option chain storage and BS/DTE kernels.

mod bs_math;
mod dte;
mod gex;
mod npy_mmap;
mod selection;
mod store;
mod synthetic;

use pyo3::prelude::*;

use crate::bs_math::{bs_greeks_impl, bs_price_impl, norm_cdf as norm_cdf_impl, norm_ppf_impl};
use crate::dte::{
    add_trading_days_ord, calendar_years_to_expiry_impl, trading_days_to_expiry_impl,
    trading_session_dte_impl, years_to_expiry_impl,
};
use crate::gex::RustGexResult;
use crate::selection::RustContractSelectionResult;
use crate::store::RustCsrChainStore;
use crate::synthetic::{
    format_occ_symbol as format_occ_symbol_impl, round_strike_default as round_strike_default_impl,
    strike_increment as strike_increment_impl, RustSyntheticChainColumns,
    RustSyntheticChainGenerator,
};

#[pyfunction]
fn norm_cdf(x: f64) -> f64 {
    norm_cdf_impl(x)
}

#[pyfunction]
fn norm_ppf(p: f64) -> PyResult<f64> {
    norm_ppf_impl(p)
}

#[pyfunction]
#[pyo3(signature = (spot, strike, time_to_expiry, rate, volatility, right, dividend_yield=0.0))]
fn bs_price(
    spot: f64,
    strike: f64,
    time_to_expiry: f64,
    rate: f64,
    volatility: f64,
    right: &str,
    dividend_yield: f64,
) -> PyResult<f64> {
    bs_price_impl(spot, strike, time_to_expiry, rate, volatility, right, dividend_yield)
}

#[pyfunction]
#[pyo3(signature = (spot, strike, time_to_expiry, rate, volatility, right, dividend_yield=0.0))]
fn bs_greeks(
    spot: f64,
    strike: f64,
    time_to_expiry: f64,
    rate: f64,
    volatility: f64,
    right: &str,
    dividend_yield: f64,
) -> PyResult<(f64, f64, f64, f64)> {
    bs_greeks_impl(spot, strike, time_to_expiry, rate, volatility, right, dividend_yield)
}

#[pyfunction]
fn trading_session_dte(as_of_ord: i32, exp_ord: i32) -> i32 {
    trading_session_dte_impl(as_of_ord, exp_ord)
}

#[pyfunction]
fn trading_days_to_expiry(as_of_utc_ns: i64, exp_ord: i32) -> f64 {
    trading_days_to_expiry_impl(as_of_utc_ns, exp_ord)
}

#[pyfunction]
#[pyo3(signature = (as_of_utc_ns, exp_ord, trading_days_per_year=252.0))]
fn years_to_expiry(as_of_utc_ns: i64, exp_ord: i32, trading_days_per_year: f64) -> PyResult<f64> {
    years_to_expiry_impl(as_of_utc_ns, exp_ord, trading_days_per_year)
}

#[pyfunction]
fn calendar_years_to_expiry(as_of_utc_ns: i64, exp_ord: i32) -> f64 {
    calendar_years_to_expiry_impl(as_of_utc_ns, exp_ord)
}

#[pyfunction]
fn add_trading_days(start_ord: i32, trading_days: i32) -> i32 {
    add_trading_days_ord(start_ord, trading_days)
}

#[pyfunction]
fn strike_increment(spot: f64) -> PyResult<f64> {
    strike_increment_impl(spot)
}

#[pyfunction]
fn round_strike_default(raw_strike: f64, step: f64) -> f64 {
    round_strike_default_impl(raw_strike, step)
}

#[pyfunction]
fn format_occ_symbol(sym: &str, exp_ord: i32, is_call: bool, strike: f64) -> String {
    format_occ_symbol_impl(sym, exp_ord, is_call, strike)
}

#[pymodule]
fn rth_rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(norm_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(norm_ppf, m)?)?;
    m.add_function(wrap_pyfunction!(bs_price, m)?)?;
    m.add_function(wrap_pyfunction!(bs_greeks, m)?)?;
    m.add_function(wrap_pyfunction!(trading_session_dte, m)?)?;
    m.add_function(wrap_pyfunction!(trading_days_to_expiry, m)?)?;
    m.add_function(wrap_pyfunction!(years_to_expiry, m)?)?;
    m.add_function(wrap_pyfunction!(calendar_years_to_expiry, m)?)?;
    m.add_function(wrap_pyfunction!(add_trading_days, m)?)?;
    m.add_function(wrap_pyfunction!(strike_increment, m)?)?;
    m.add_function(wrap_pyfunction!(round_strike_default, m)?)?;
    m.add_function(wrap_pyfunction!(format_occ_symbol, m)?)?;
    m.add_class::<RustGexResult>()?;
    m.add_class::<RustContractSelectionResult>()?;
    m.add_class::<RustCsrChainStore>()?;
    m.add_class::<RustSyntheticChainGenerator>()?;
    m.add_class::<RustSyntheticChainColumns>()?;
    Ok(())
}
