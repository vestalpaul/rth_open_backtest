//! Pure-Rust, GIL-free Short-DTE simulation runner and Rayon WFA grid engine.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use pyo3::IntoPyObject;
use rayon::prelude::*;

use crate::calendar::RustCalendarGateIndex;
use crate::dte::utc_ns_to_et;
use crate::features::{
    compute_anchored_vwap_impl, compute_causal_daily_hv_impl, compute_causal_daily_trend_impl,
    compute_causal_vpa_5m_impl, compute_intraday_vwap_bands_impl,
    compute_rolling_multi_anchor_avwaps_impl, compute_rvol_5m_impl, compute_vix_intraday_vwap_impl,
    extract_et_bar_fields_impl, preindex_session_liquidity_impl,
};
use crate::gex::{classify_vix_proxy, GexParams, RustGexResult};
use crate::npy_mmap::load_py_buffer;
use crate::selection::{py_round_4, RustContractSelectionResult};
use crate::short_dte_config::{
    parse_iso_date_ord, AnchorPivotConfig, ShortDteFeatureKey, ShortDteKernelConfig,
    SymbolAnchorsConfig,
};
use crate::short_dte_exec::{
    anti_chase_no_bar_reason, build_target_ladder, check_anti_chase_cancel,
    check_intrabar_stop_hit, compute_asymmetric_position_size, compute_expected_move_1d,
    compute_expiration_intrinsic, compute_fib_confluence, evaluate_80_percent_rule,
    evaluate_profit_scaling, evaluate_three_layer_stops, evaluate_time_gate, finalize_position,
    format_date_iso, is_position_expired, parse_ymd_to_ord, resolve_execution_symbol, safe_rvol,
    ActiveExecutionState, CalendarGateState, EntryStructure, OpenPosition,
    RustRejectedTradeRecord, RustTradeRecord, RustTradeTelemetryRecord, SessionRiskTracker,
    VolumeProfileSnap,
};
use crate::short_dte_signals::{
    CallBreadthMode, RustClosedBarContext, RustSetupSignal, RustSetupStateMachine, SetupType,
    TradeDirection,
};
use crate::store::{CsrChainInner, RustCsrChainStore};
use crate::synthetic::{RustSyntheticChainGenerator, SyntheticChainSpec};
use crate::volume_profile::{compute_volume_profile_slice_inner, RustIncrementalVolumeProfile};

const NS_PER_SEC: i64 = 1_000_000_000;
const FIVE_MIN_NS: i64 = 5 * 60 * NS_PER_SEC;
const ONE_MIN_NS: i64 = 60 * NS_PER_SEC;
const ORB_END_SEC: i32 = 9 * 3600 + 45 * 60;
const IB_END_SEC: i32 = 10 * 3600 + 30 * 60;
const DEFAULT_SYNTH_DTE_GRID: [i32; 11] = [0, 1, 2, 3, 5, 7, 10, 14, 21, 30, 45];

// -----------------------------------------------------------------------------
// PyO3 return wrappers (explicit IntoPyObject for tuples > arity 12)
// -----------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct PyTradeTuple(pub(crate) RustTradeRecord);

impl<'py> IntoPyObject<'py> for PyTradeTuple {
    type Target = PyTuple;
    type Output = Bound<'py, PyTuple>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let r = self.0;
        let items: [PyObject; 43] = [
            r.symbol.into_pyobject(py)?.into_any().unbind(),
            r.direction.into_pyobject(py)?.into_any().unbind(),
            r.session_date.into_pyobject(py)?.into_any().unbind(),
            r.trigger_time_ns.into_pyobject(py)?.into_any().unbind(),
            r.entry_time_ns.into_pyobject(py)?.into_any().unbind(),
            r.exit_time_ns.into_pyobject(py)?.into_any().unbind(),
            r.entry_price.into_pyobject(py)?.into_any().unbind(),
            r.entry_fill_price.into_pyobject(py)?.into_any().unbind(),
            r.stop_price.into_pyobject(py)?.into_any().unbind(),
            r.risk_per_share.into_pyobject(py)?.into_any().unbind(),
            r.atr14.into_pyobject(py)?.into_any().unbind(),
            r.session_rvol.into_pyobject(py)?.into_any().unbind(),
            r.bar_rvol.into_pyobject(py)?.into_any().unbind(),
            r.vwap_dist_atr.into_pyobject(py)?.into_any().unbind(),
            r.disp_atr.into_pyobject(py)?.into_any().unbind(),
            r.shares.into_pyobject(py)?.into_any().unbind(),
            r.risk_shares.into_pyobject(py)?.into_any().unbind(),
            r.max_vol_shares.into_pyobject(py)?.into_any().unbind(),
            r.volume_capped.into_pyobject(py)?.to_owned().into_any().unbind(),
            r.planned_dollar_risk.into_pyobject(py)?.into_any().unbind(),
            r.actual_dollar_risk.into_pyobject(py)?.into_any().unbind(),
            r.gross_pnl.into_pyobject(py)?.into_any().unbind(),
            r.commission.into_pyobject(py)?.into_any().unbind(),
            r.net_pnl.into_pyobject(py)?.into_any().unbind(),
            r.r_multiple.into_pyobject(py)?.into_any().unbind(),
            r.mfe_r.into_pyobject(py)?.into_any().unbind(),
            r.mae_r.into_pyobject(py)?.into_any().unbind(),
            r.bars_held.into_pyobject(py)?.into_any().unbind(),
            r.scale1_hit.into_pyobject(py)?.to_owned().into_any().unbind(),
            r.scale2_hit.into_pyobject(py)?.to_owned().into_any().unbind(),
            r.exit_reason.into_pyobject(py)?.into_any().unbind(),
            r.entry_notional.into_pyobject(py)?.into_any().unbind(),
            r.instrument.into_pyobject(py)?.into_any().unbind(),
            r.option_structure.into_pyobject(py)?.into_any().unbind(),
            r.contracts.into_pyobject(py)?.into_any().unbind(),
            r.dte.into_pyobject(py)?.into_any().unbind(),
            r.entry_iv.into_pyobject(py)?.into_any().unbind(),
            r.entry_delta.into_pyobject(py)?.into_any().unbind(),
            r.long_strike.into_pyobject(py)?.into_any().unbind(),
            r.short_strike.into_pyobject(py)?.into_any().unbind(),
            r.entry_credit_debit.into_pyobject(py)?.into_any().unbind(),
            r.max_risk.into_pyobject(py)?.into_any().unbind(),
            r.exit_session_ord.into_pyobject(py)?.into_any().unbind(),
        ];
        PyTuple::new(py, items)
    }
}

#[derive(Clone, Debug)]
pub struct PyRejectedTuple(pub(crate) RustRejectedTradeRecord);

impl<'py> IntoPyObject<'py> for PyRejectedTuple {
    type Target = PyTuple;
    type Output = Bound<'py, PyTuple>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let r = self.0;
        let items: [PyObject; 11] = [
            r.symbol.into_pyobject(py)?.into_any().unbind(),
            r.direction.into_pyobject(py)?.into_any().unbind(),
            r.session_date.into_pyobject(py)?.into_any().unbind(),
            r.entry_time_ns.into_pyobject(py)?.into_any().unbind(),
            r.exit_time_ns.into_pyobject(py)?.into_any().unbind(),
            r.session_rvol.into_pyobject(py)?.into_any().unbind(),
            r.vwap_dist_atr.into_pyobject(py)?.into_any().unbind(),
            r.hypothetical_r.into_pyobject(py)?.into_any().unbind(),
            r.hypothetical_net_pnl.into_pyobject(py)?.into_any().unbind(),
            r.entry_notional.into_pyobject(py)?.into_any().unbind(),
            r.reject_reason.into_pyobject(py)?.into_any().unbind(),
        ];
        PyTuple::new(py, items)
    }
}

#[derive(Clone, Debug)]
pub struct PyTelemetryTuple(pub(crate) RustTradeTelemetryRecord);

impl<'py> IntoPyObject<'py> for PyTelemetryTuple {
    type Target = PyTuple;
    type Output = Bound<'py, PyTuple>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let r = self.0;
        let items: [PyObject; 34] = [
            r.trade_id.into_pyobject(py)?.into_any().unbind(),
            r.symbol.into_pyobject(py)?.into_any().unbind(),
            r.vehicle.into_pyobject(py)?.into_any().unbind(),
            r.direction.into_pyobject(py)?.into_any().unbind(),
            r.setup_type.into_pyobject(py)?.into_any().unbind(),
            r.driver_tag.into_pyobject(py)?.into_any().unbind(),
            r.fib_confluence_flag.into_pyobject(py)?.to_owned().into_any().unbind(),
            r.gex_regime.into_pyobject(py)?.into_any().unbind(),
            r.dte_at_entry.into_pyobject(py)?.into_any().unbind(),
            r.entry_timestamp_et.into_pyobject(py)?.into_any().unbind(),
            r.exit_timestamp_et.into_pyobject(py)?.into_any().unbind(),
            r.spot_entry.into_pyobject(py)?.into_any().unbind(),
            r.spot_exit.into_pyobject(py)?.into_any().unbind(),
            r.vix_entry.into_pyobject(py)?.into_any().unbind(),
            r.vix_exit.into_pyobject(py)?.into_any().unbind(),
            r.tick_at_entry.into_pyobject(py)?.into_any().unbind(),
            r.rvol_5m_at_entry.into_pyobject(py)?.into_any().unbind(),
            r.em_1d_dollars.into_pyobject(py)?.into_any().unbind(),
            r.target_t1_em_multiple.into_pyobject(py)?.into_any().unbind(),
            r.entry_delta.into_pyobject(py)?.into_any().unbind(),
            r.entry_iv.into_pyobject(py)?.into_any().unbind(),
            r.exit_iv.into_pyobject(py)?.into_any().unbind(),
            r.entry_fill_mid.into_pyobject(py)?.into_any().unbind(),
            r.weighted_exit_mid.into_pyobject(py)?.into_any().unbind(),
            r.contracts.into_pyobject(py)?.into_any().unbind(),
            r.realized_pnl_usd.into_pyobject(py)?.into_any().unbind(),
            r.realized_pnl_pct.into_pyobject(py)?.into_any().unbind(),
            r.risk_budget_usd.into_pyobject(py)?.into_any().unbind(),
            r.r_multiple.into_pyobject(py)?.into_any().unbind(),
            r.time_to_t1_minutes.into_pyobject(py)?.into_any().unbind(),
            r.mae_pct.into_pyobject(py)?.into_any().unbind(),
            r.mfe_pct.into_pyobject(py)?.into_any().unbind(),
            r.exit_reason.into_pyobject(py)?.into_any().unbind(),
            r.vega_theta_efficiency.into_pyobject(py)?.into_any().unbind(),
        ];
        PyTuple::new(py, items)
    }
}

pub type SimulationOutputTuple = (
    Vec<PyTradeTuple>,
    Vec<PyRejectedTuple>,
    Vec<PyTelemetryTuple>,
    Vec<(i32, f64)>,
    Vec<i32>,
    usize,
    String,
);

pub type WfaCellOutputTuple = (String, usize, SimulationOutputTuple);

#[derive(Clone, Debug)]
struct SimulationResult {
    trades: Vec<RustTradeRecord>,
    rejections: Vec<RustRejectedTradeRecord>,
    telemetry: Vec<RustTradeTelemetryRecord>,
    daily_equity: Vec<(i32, f64)>,
    session_date_ords: Vec<i32>,
    peak_concurrent: usize,
    vix_vwap_mode: String,
}

impl SimulationResult {
    fn empty(vix_vwap_mode: &str) -> Self {
        Self {
            trades: Vec::new(),
            rejections: Vec::new(),
            telemetry: Vec::new(),
            daily_equity: Vec::new(),
            session_date_ords: Vec::new(),
            peak_concurrent: 0,
            vix_vwap_mode: vix_vwap_mode.to_string(),
        }
    }

    fn into_py_tuple(self) -> SimulationOutputTuple {
        (
            self.trades.into_iter().map(PyTradeTuple).collect(),
            self.rejections.into_iter().map(PyRejectedTuple).collect(),
            self.telemetry.into_iter().map(PyTelemetryTuple).collect(),
            self.daily_equity,
            self.session_date_ords,
            self.peak_concurrent,
            self.vix_vwap_mode,
        )
    }
}

// -----------------------------------------------------------------------------
// Raw Universe (immutable, Send + Sync, zero PyO3 handles)
// -----------------------------------------------------------------------------

#[derive(Clone)]
struct RawOhlcvBars {
    ts_ns: Vec<i64>,
    date_ords: Vec<i32>,
    opens: Vec<f64>,
    highs: Vec<f64>,
    lows: Vec<f64>,
    closes: Vec<f64>,
    volumes: Vec<f64>,
    has_volume_col: bool,
}

impl RawOhlcvBars {
    #[inline]
    fn trunc_end(&self, end_ord: Option<i32>) -> usize {
        match end_ord {
            Some(e) => self.date_ords.partition_point(|&d| d <= e),
            None => self.ts_ns.len(),
        }
    }
}

#[derive(Clone)]
struct RawTickBars {
    ts_ns: Vec<i64>,
    date_ords: Vec<i32>,
    closes: Vec<f64>,
}

impl RawTickBars {
    #[inline]
    fn trunc_end(&self, end_ord: Option<i32>) -> usize {
        match end_ord {
            Some(e) => self.date_ords.partition_point(|&d| d <= e),
            None => self.ts_ns.len(),
        }
    }
}

#[derive(Clone)]
enum ChainBackend {
    Historical {
        stores: BTreeMap<String, Option<Arc<CsrChainInner>>>,
        max_staleness_minutes: Option<f64>,
        #[allow(dead_code)]
        min_valid_quote_ratio: f64,
        same_session_only: bool,
    },
    Synthetic(SyntheticChainSpec),
    ConfigSynthetic,
}

type OhlcvInputTuple<'py> = (
    String,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

type VixInputTuple<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    bool,
);

type TickInputTuple<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);

type BreadthInputTuple<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

fn load_raw_ohlcv(
    label: &str,
    ts_buf: &Bound<'_, PyAny>,
    ymd_buf: &Bound<'_, PyAny>,
    o_buf: &Bound<'_, PyAny>,
    h_buf: &Bound<'_, PyAny>,
    l_buf: &Bound<'_, PyAny>,
    c_buf: &Bound<'_, PyAny>,
    v_buf: &Bound<'_, PyAny>,
    has_volume_col: bool,
) -> PyResult<RawOhlcvBars> {
    let ts_a = load_py_buffer::<i64>(ts_buf, &format!("{label}.ts_ns"))?;
    let ymd_a = load_py_buffer::<i32>(ymd_buf, &format!("{label}.date_ymd"))?;
    let o_a = load_py_buffer::<f64>(o_buf, &format!("{label}.open"))?;
    let h_a = load_py_buffer::<f64>(h_buf, &format!("{label}.high"))?;
    let l_a = load_py_buffer::<f64>(l_buf, &format!("{label}.low"))?;
    let c_a = load_py_buffer::<f64>(c_buf, &format!("{label}.close"))?;
    let v_a = load_py_buffer::<f64>(v_buf, &format!("{label}.volume"))?;
    let n = ts_a.len();
    if ymd_a.len() != n
        || o_a.len() != n
        || h_a.len() != n
        || l_a.len() != n
        || c_a.len() != n
        || v_a.len() != n
    {
        return Err(PyValueError::new_err(format!(
            "Buffer length mismatch for '{label}': ts_ns={n}, date_ymd={}, open={}, high={}, low={}, close={}, volume={}",
            ymd_a.len(),
            o_a.len(),
            h_a.len(),
            l_a.len(),
            c_a.len(),
            v_a.len()
        )));
    }
    let ts_sl = ts_a.as_slice();
    if !ts_sl.windows(2).all(|w| w[0] <= w[1]) {
        return Err(PyValueError::new_err(format!(
            "'{label}.ts_ns' must be sorted in non-decreasing order"
        )));
    }
    let ymd_sl = ymd_a.as_slice();
    let mut date_ords = Vec::with_capacity(n);
    for &ymd in ymd_sl {
        date_ords.push(parse_ymd_to_ord(ymd).map_err(PyValueError::new_err)?);
    }
    if !date_ords.windows(2).all(|w| w[0] <= w[1]) {
        return Err(PyValueError::new_err(format!(
            "'{label}.date_ymd' must be sorted in non-decreasing order"
        )));
    }
    Ok(RawOhlcvBars {
        ts_ns: ts_sl.to_vec(),
        date_ords,
        opens: o_a.as_slice().to_vec(),
        highs: h_a.as_slice().to_vec(),
        lows: l_a.as_slice().to_vec(),
        closes: c_a.as_slice().to_vec(),
        volumes: v_a.as_slice().to_vec(),
        has_volume_col,
    })
}

/// Immutable, thread-safe OHLCV + chain universe shared across Rayon worker threads.
#[pyclass(frozen)]
pub struct RustShortDteUniverse {
    symbols_5m: BTreeMap<String, RawOhlcvBars>,
    symbols_1m: BTreeMap<String, RawOhlcvBars>,
    vix_5m: Option<RawOhlcvBars>,
    tick_1m: Option<RawTickBars>,
    breadth_5m: Option<RawOhlcvBars>,
    chain_backend: ChainBackend,
}

#[pymethods]
impl RustShortDteUniverse {
    #[new]
    #[pyo3(signature = (
        symbols_5m,
        symbols_1m,
        vix_5m=None,
        tick_1m=None,
        breadth_5m=None,
        chain_mode="config_synthetic",
        historical_chains=None,
        hist_max_staleness_minutes=None,
        hist_min_valid_quote_ratio=0.0,
        hist_same_session_only=true,
        synthetic_chain=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        symbols_5m: Vec<OhlcvInputTuple<'_>>,
        symbols_1m: Vec<OhlcvInputTuple<'_>>,
        vix_5m: Option<VixInputTuple<'_>>,
        tick_1m: Option<TickInputTuple<'_>>,
        breadth_5m: Option<BreadthInputTuple<'_>>,
        chain_mode: &str,
        historical_chains: Option<Vec<(String, Option<PyRef<'_, RustCsrChainStore>>)>>,
        hist_max_staleness_minutes: Option<f64>,
        hist_min_valid_quote_ratio: f64,
        hist_same_session_only: bool,
        synthetic_chain: Option<PyRef<'_, RustSyntheticChainGenerator>>,
    ) -> PyResult<Self> {
        let mut s5_map: BTreeMap<String, RawOhlcvBars> = BTreeMap::new();
        for (sym, ts_b, ymd_b, o_b, h_b, l_b, c_b, v_b) in symbols_5m {
            let key = sym.trim().to_ascii_uppercase();
            if key.is_empty() {
                return Err(PyValueError::new_err("symbols_5m symbol name must be non-empty"));
            }
            let bars = load_raw_ohlcv(&format!("5m:{key}"), &ts_b, &ymd_b, &o_b, &h_b, &l_b, &c_b, &v_b, true)?;
            if !bars.ts_ns.is_empty() {
                s5_map.insert(key, bars);
            }
        }

        let mut s1_map: BTreeMap<String, RawOhlcvBars> = BTreeMap::new();
        for (sym, ts_b, ymd_b, o_b, h_b, l_b, c_b, v_b) in symbols_1m {
            let key = sym.trim().to_ascii_uppercase();
            if key.is_empty() {
                return Err(PyValueError::new_err("symbols_1m symbol name must be non-empty"));
            }
            let bars = load_raw_ohlcv(&format!("1m:{key}"), &ts_b, &ymd_b, &o_b, &h_b, &l_b, &c_b, &v_b, true)?;
            if !bars.ts_ns.is_empty() {
                s1_map.insert(key, bars);
            }
        }

        let vix_opt = match vix_5m {
            Some((ts_b, ymd_b, o_b, h_b, l_b, c_b, v_b, has_vol)) => {
                let bars = load_raw_ohlcv("vix_5m", &ts_b, &ymd_b, &o_b, &h_b, &l_b, &c_b, &v_b, has_vol)?;
                if bars.ts_ns.is_empty() { None } else { Some(bars) }
            }
            None => None,
        };

        let tick_opt = match tick_1m {
            Some((ts_b, ymd_b, c_b)) => {
                let ts_a = load_py_buffer::<i64>(&ts_b, "tick_1m.ts_ns")?;
                let ymd_a = load_py_buffer::<i32>(&ymd_b, "tick_1m.date_ymd")?;
                let c_a = load_py_buffer::<f64>(&c_b, "tick_1m.close")?;
                let n = ts_a.len();
                if ymd_a.len() != n || c_a.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "Buffer length mismatch for 'tick_1m': ts_ns={n}, date_ymd={}, close={}",
                        ymd_a.len(),
                        c_a.len()
                    )));
                }
                let ts_sl = ts_a.as_slice();
                if !ts_sl.windows(2).all(|w| w[0] <= w[1]) {
                    return Err(PyValueError::new_err(
                        "'tick_1m.ts_ns' must be sorted in non-decreasing order",
                    ));
                }
                let mut date_ords = Vec::with_capacity(n);
                for &ymd in ymd_a.as_slice() {
                    date_ords.push(parse_ymd_to_ord(ymd).map_err(PyValueError::new_err)?);
                }
                if !date_ords.windows(2).all(|w| w[0] <= w[1]) {
                    return Err(PyValueError::new_err(
                        "'tick_1m.date_ymd' must be sorted in non-decreasing order",
                    ));
                }
                if n == 0 {
                    None
                } else {
                    Some(RawTickBars {
                        ts_ns: ts_sl.to_vec(),
                        date_ords,
                        closes: c_a.as_slice().to_vec(),
                    })
                }
            }
            None => None,
        };

        let breadth_opt = match breadth_5m {
            Some((ts_b, ymd_b, o_b, h_b, l_b, c_b, v_b)) => {
                let bars = load_raw_ohlcv("breadth_5m", &ts_b, &ymd_b, &o_b, &h_b, &l_b, &c_b, &v_b, true)?;
                if bars.ts_ns.is_empty() { None } else { Some(bars) }
            }
            None => None,
        };

        let chain_backend = match chain_mode {
            "historical" => {
                let mut stores: BTreeMap<String, Option<Arc<CsrChainInner>>> = BTreeMap::new();
                if let Some(items) = historical_chains {
                    for (sym, store_opt) in items {
                        let key = sym.trim().to_ascii_uppercase();
                        if let Some(st) = store_opt {
                            if !st.has_delta() {
                                return Err(PyValueError::new_err(format!(
                                    "Historical CSR chain store for '{key}' is missing delta column"
                                )));
                            }
                            stores.insert(key, Some(st.clone_inner()));
                        } else {
                            stores.insert(key, None);
                        }
                    }
                }
                ChainBackend::Historical {
                    stores,
                    max_staleness_minutes: hist_max_staleness_minutes,
                    min_valid_quote_ratio: hist_min_valid_quote_ratio,
                    same_session_only: hist_same_session_only,
                }
            }
            "synthetic" => {
                let Some(gen) = synthetic_chain else {
                    return Err(PyValueError::new_err(
                        "synthetic_chain must be provided when chain_mode == 'synthetic'",
                    ));
                };
                ChainBackend::Synthetic(gen.spec())
            }
            "config_synthetic" => ChainBackend::ConfigSynthetic,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Invalid chain_mode '{other}': expected 'historical', 'synthetic', or 'config_synthetic'"
                )));
            }
        };

        Ok(Self {
            symbols_5m: s5_map,
            symbols_1m: s1_map,
            vix_5m: vix_opt,
            tick_1m: tick_opt,
            breadth_5m: breadth_opt,
            chain_backend,
        })
    }
}

// -----------------------------------------------------------------------------
// Precomputed Feature Bundle (strictly truncated to end_ord)
// -----------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SessionLiqInv {
    pdh: Option<f64>,
    pdl: Option<f64>,
    onh: Option<f64>,
    onl: Option<f64>,
    orh_15: Option<f64>,
    orl_15: Option<f64>,
    or_mid: Option<f64>,
}

struct SymbolFeatureData {
    sym_name: String,
    end_5m: usize,
    end_1m: usize,
    date_ords: Vec<i32>,
    is_rth: Vec<u8>,
    vwap: Vec<f64>,
    vwap_p2: Vec<f64>,
    vwap_m2: Vec<f64>,
    rvol: Vec<f64>,
    vpa_spread_ratio: Vec<f64>,
    vpa_clv: Vec<f64>,
    vpa_upper_wick: Vec<f64>,
    vpa_lower_wick: Vec<f64>,
    vpa_prev_rvol: Vec<f64>,
    avwap_b: Vec<f64>,
    avwap_c: Vec<f64>,
    climax_low_b_arr: Option<Vec<f64>>,
    anchors: SymbolAnchorsConfig,
    anchor_start_ord: i32,
    hv_by_ord: BTreeMap<i32, f64>,
    daily_trend_by_ord: BTreeMap<i32, &'static str>,
    prior_close_by_ord: BTreeMap<i32, f64>,
    liq_by_ord: BTreeMap<i32, SessionLiqInv>,
    vp_dates: Vec<i32>,
    vp_bounds: Vec<(usize, usize)>,
    vp_highs: Vec<f64>,
    vp_lows: Vec<f64>,
    vp_closes: Vec<f64>,
    vp_vols: Vec<f64>,
    m1_valid_vp: Vec<u8>,
}

struct FeatureBundle {
    sym_names: Vec<String>,
    sym_to_idx: BTreeMap<String, usize>,
    syms: Vec<SymbolFeatureData>,
    vix_end: usize,
    vix_vwap: Vec<f64>,
    vix_vwap_mode: String,
    tick_end: usize,
    breadth_end: usize,
    breadth_is_rth: Vec<u8>,
    breadth_vwap: Vec<f64>,
    breadth_session_open: BTreeMap<i32, f64>,
}

#[inline]
fn is_valid_vp_ohlc(hi: f64, lo: f64, cl: f64) -> bool {
    hi.is_finite()
        && lo.is_finite()
        && cl.is_finite()
        && hi >= lo
        && ((hi + lo + cl) / 3.0).is_finite()
}

#[inline]
fn same_session_nbar_return(
    closes: &[f64],
    dates: &[i32],
    is_rth: &[u8],
    idx: usize,
    bar_date_ord: i32,
    lookback_bars: usize,
    session_open: Option<f64>,
) -> Option<f64> {
    if dates[idx] != bar_date_ord || is_rth[idx] == 0 {
        return None;
    }
    let cur_close = closes[idx];
    if !cur_close.is_finite() {
        return None;
    }
    let base = if idx >= lookback_bars
        && dates[idx - lookback_bars] == bar_date_ord
        && is_rth[idx - lookback_bars] != 0
    {
        Some(closes[idx - lookback_bars])
    } else {
        session_open
    };
    let b = base?;
    if !b.is_finite() || b <= 0.0 {
        return None;
    }
    Some((cur_close - b) / b)
}

#[inline]
fn parse_anchor_date_prefix(raw: &str) -> Result<i32, String> {
    let trimmed = raw.trim();
    let prefix = if trimmed.len() >= 10 {
        &trimmed[..10]
    } else {
        trimmed
    };
    parse_iso_date_ord(prefix)
}

#[inline]
fn build_config_synthetic_spec(cfg: &ShortDteKernelConfig) -> SyntheticChainSpec {
    let mut grid = [0i32; 128];
    for (i, &d) in DEFAULT_SYNTH_DTE_GRID.iter().enumerate() {
        grid[i] = d;
    }
    SyntheticChainSpec {
        iv_rv_multiplier: 1.10,
        risk_free_rate: cfg.layer1.risk_free_rate,
        dividend_yield: cfg.layer1.dividend_yield,
        min_half_spread: 0.01,
        spread_pct_of_mid: 0.002,
        default_rv: 0.30,
        min_iv: 0.05,
        max_iv: 3.00,
        dte_grid: grid,
        dte_grid_len: DEFAULT_SYNTH_DTE_GRID.len(),
        num_strikes_each_side: 15,
    }
}

fn build_feature_bundle(
    universe: &RustShortDteUniverse,
    end_ord: Option<i32>,
    cfg: &ShortDteKernelConfig,
) -> Result<FeatureBundle, String> {
    let (vix_end, vix_vwap, vix_vwap_mode) = match &universe.vix_5m {
        Some(vix) => {
            let e = vix.trunc_end(end_ord);
            if e == 0 {
                (0usize, Vec::new(), "TWAP_FALLBACK".to_string())
            } else {
                let has_pos_vol = vix.has_volume_col
                    && vix.volumes[..e].iter().any(|&v| v.is_finite() && v > 0.0);
                let (vw, used_vwap) = compute_vix_intraday_vwap_impl(
                    &vix.ts_ns[..e],
                    &vix.highs[..e],
                    &vix.lows[..e],
                    &vix.closes[..e],
                    &vix.volumes[..e],
                    has_pos_vol,
                );
                let mode = if used_vwap { "VWAP" } else { "TWAP_FALLBACK" };
                (e, vw, mode.to_string())
            }
        }
        None => (0usize, Vec::new(), "TWAP_FALLBACK".to_string()),
    };

    let tick_end = match &universe.tick_1m {
        Some(tk) => tk.trunc_end(end_ord),
        None => 0usize,
    };

    let (breadth_end, breadth_is_rth, breadth_vwap, breadth_session_open) =
        match &universe.breadth_5m {
            Some(br) => {
                let e = br.trunc_end(end_ord);
                if e == 0 {
                    (0usize, Vec::new(), Vec::new(), BTreeMap::new())
                } else {
                    let (b_ords, _b_secs, b_rth) = extract_et_bar_fields_impl(&br.ts_ns[..e]);
                    let (b_vw, ..) = compute_intraday_vwap_bands_impl(
                        &br.ts_ns[..e],
                        &br.highs[..e],
                        &br.lows[..e],
                        &br.closes[..e],
                        &br.volumes[..e],
                    );
                    let mut sess_open: BTreeMap<i32, f64> = BTreeMap::new();
                    for i in 0..e {
                        if b_rth[i] != 0 {
                            sess_open.entry(b_ords[i]).or_insert(br.opens[i]);
                        }
                    }
                    (e, b_rth, b_vw, sess_open)
                }
            }
            None => (0usize, Vec::new(), Vec::new(), BTreeMap::new()),
        };

    let fallback_code: u8 = match cfg.daily_trend_bias.as_str() {
        "BEARISH" => 0,
        "BULLISH" => 1,
        _ => 2,
    };

    let mut sym_names: Vec<String> = Vec::new();
    let mut sym_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut syms: Vec<SymbolFeatureData> = Vec::new();

    for (sym, bars5) in &universe.symbols_5m {
        let e5 = bars5.trunc_end(end_ord);
        if e5 == 0 {
            continue;
        }
        let ts5 = &bars5.ts_ns[..e5];
        let o5 = &bars5.opens[..e5];
        let h5 = &bars5.highs[..e5];
        let l5 = &bars5.lows[..e5];
        let c5 = &bars5.closes[..e5];
        let v5 = &bars5.volumes[..e5];

        let (date_ords, _secs, is_rth) = extract_et_bar_fields_impl(ts5);
        let (vwap, _sig, _p1, _m1, vwap_p2, vwap_m2) =
            compute_intraday_vwap_bands_impl(ts5, h5, l5, c5, v5);
        let rvol = compute_rvol_5m_impl(
            ts5,
            v5,
            cfg.layer2.rvol_lookback_sessions as usize,
            cfg.layer2.rvol_min_periods as usize,
            cfg.rvol_epoch_reset_ords.clone(),
        );
        let (vpa_sp, vpa_clv, vpa_uw, vpa_lw, vpa_pr, _vpa_pr2) = compute_causal_vpa_5m_impl(
            ts5,
            o5,
            h5,
            l5,
            c5,
            &rvol,
            cfg.layer2.vpa_spread_lookback_bars as usize,
            cfg.layer2.vpa_spread_min_periods as usize,
        );
        let (tr_ords, tr_codes) = compute_causal_daily_trend_impl(
            ts5,
            c5,
            cfg.layer1.daily_sma_fast_sessions as usize,
            cfg.layer1.daily_sma_slow_sessions as usize,
            fallback_code,
        );
        let mut daily_trend_by_ord: BTreeMap<i32, &'static str> = BTreeMap::new();
        for (ord, code) in tr_ords.into_iter().zip(tr_codes.into_iter()) {
            let label = match code {
                1 => "BULLISH",
                0 => "BEARISH",
                _ => "NEUTRAL",
            };
            daily_trend_by_ord.insert(ord, label);
        }

        let anchors = cfg.anchor_pivots.get(sym).cloned().unwrap_or_else(|| {
            let first_iso = format_date_iso(date_ords[0]);
            let pivot = AnchorPivotConfig {
                date: first_iso,
                price: o5[0],
            };
            SymbolAnchorsConfig {
                macro_high_a: pivot.clone(),
                climax_low_b: pivot.clone(),
                lower_high_c: pivot,
            }
        });

        let (avwap_b, avwap_c, climax_low_b_arr, anchor_start_ord) =
            if let Some(lb) = cfg.layer2.rolling_anchor_lookback_sessions {
                let (_av_a, av_b, av_c, cb_px) =
                    compute_rolling_multi_anchor_avwaps_impl(ts5, o5, h5, l5, c5, v5, lb as usize);
                (av_b, av_c, Some(cb_px), date_ords[0])
            } else {
                let ord_a = parse_anchor_date_prefix(&anchors.macro_high_a.date)?;
                let ord_b = parse_anchor_date_prefix(&anchors.climax_low_b.date)?;
                let ord_c = parse_anchor_date_prefix(&anchors.lower_high_c.date)?;
                let av_b = compute_anchored_vwap_impl(ts5, h5, l5, c5, v5, ord_b);
                let av_c = compute_anchored_vwap_impl(ts5, h5, l5, c5, v5, ord_c);
                (av_b, av_c, None, ord_a)
            };

        let (hv_ords, hv_vals) =
            compute_causal_daily_hv_impl(ts5, o5, h5, l5, c5, 20, 5, 252, 0.05, 3.00);
        let mut hv_by_ord: BTreeMap<i32, f64> = BTreeMap::new();
        for (ord, v) in hv_ords.into_iter().zip(hv_vals.into_iter()) {
            if v.is_finite() {
                hv_by_ord.insert(ord, v);
            }
        }

        // Prior RTH session close shifted by 1.
        let mut rth_last_close: BTreeMap<i32, f64> = BTreeMap::new();
        for i in 0..e5 {
            if is_rth[i] != 0 {
                rth_last_close.insert(date_ords[i], c5[i]);
            }
        }
        let mut prior_close_by_ord: BTreeMap<i32, f64> = BTreeMap::new();
        let mut prev_cl: Option<f64> = None;
        for (ord, cl) in rth_last_close {
            if let Some(pc) = prev_cl {
                if pc.is_finite() {
                    prior_close_by_ord.insert(ord, pc);
                }
            }
            prev_cl = Some(cl);
        }

        let liq_rows = preindex_session_liquidity_impl(ts5, o5, h5, l5, c5, cfg.layer2.gap_min_pct);
        let mut liq_by_ord: BTreeMap<i32, SessionLiqInv> = BTreeMap::new();
        for row in liq_rows {
            liq_by_ord.insert(
                row.0,
                SessionLiqInv {
                    pdh: row.1,
                    pdl: row.2,
                    onh: row.4,
                    onl: row.5,
                    orh_15: row.6,
                    orl_15: row.7,
                    or_mid: row.8,
                },
            );
        }

        // Truncated 1m bars & VP source arrays.
        let (end_1m, m1_valid_vp, vp_ords_src, vp_h_src, vp_l_src, vp_c_src, vp_v_src, vp_rth_src) =
            if let Some(bars1) = universe.symbols_1m.get(sym) {
                let e1 = bars1.trunc_end(end_ord);
                let mut valid_1m = Vec::with_capacity(e1);
                for i in 0..e1 {
                    valid_1m.push(u8::from(is_valid_vp_ohlc(
                        bars1.highs[i],
                        bars1.lows[i],
                        bars1.closes[i],
                    )));
                }
                let (o1, _s1, r1) = extract_et_bar_fields_impl(&bars1.ts_ns[..e1]);
                (
                    e1,
                    valid_1m,
                    o1,
                    &bars1.highs[..e1],
                    &bars1.lows[..e1],
                    &bars1.closes[..e1],
                    &bars1.volumes[..e1],
                    r1,
                )
            } else {
                (0usize, Vec::new(), date_ords.clone(), h5, l5, c5, v5, is_rth.clone())
            };

        let mut vp_dates: Vec<i32> = Vec::new();
        let mut vp_bounds: Vec<(usize, usize)> = Vec::new();
        let mut vp_highs: Vec<f64> = Vec::new();
        let mut vp_lows: Vec<f64> = Vec::new();
        let mut vp_closes: Vec<f64> = Vec::new();
        let mut vp_vols: Vec<f64> = Vec::new();
        let mut cur_d: Option<i32> = None;
        let mut start_i = 0usize;
        for i in 0..vp_rth_src.len() {
            if vp_rth_src[i] == 0 {
                continue;
            }
            let hi = vp_h_src[i];
            let lo = vp_l_src[i];
            let cl = vp_c_src[i];
            if !is_valid_vp_ohlc(hi, lo, cl) {
                continue;
            }
            let d = vp_ords_src[i];
            let pos = vp_highs.len();
            if cur_d != Some(d) {
                if cur_d.is_some() {
                    vp_bounds.push((start_i, pos));
                }
                cur_d = Some(d);
                vp_dates.push(d);
                start_i = pos;
            }
            vp_highs.push(hi);
            vp_lows.push(lo);
            vp_closes.push(cl);
            vp_vols.push(vp_v_src[i]);
        }
        if cur_d.is_some() {
            vp_bounds.push((start_i, vp_highs.len()));
        }

        let idx = syms.len();
        sym_names.push(sym.clone());
        sym_to_idx.insert(sym.clone(), idx);
        syms.push(SymbolFeatureData {
            sym_name: sym.clone(),
            end_5m: e5,
            end_1m,
            date_ords,
            is_rth,
            vwap,
            vwap_p2,
            vwap_m2,
            rvol,
            vpa_spread_ratio: vpa_sp,
            vpa_clv,
            vpa_upper_wick: vpa_uw,
            vpa_lower_wick: vpa_lw,
            vpa_prev_rvol: vpa_pr,
            avwap_b,
            avwap_c,
            climax_low_b_arr,
            anchors,
            anchor_start_ord,
            hv_by_ord,
            daily_trend_by_ord,
            prior_close_by_ord,
            liq_by_ord,
            vp_dates,
            vp_bounds,
            vp_highs,
            vp_lows,
            vp_closes,
            vp_vols,
            m1_valid_vp,
        });
    }

    Ok(FeatureBundle {
        sym_names,
        sym_to_idx,
        syms,
        vix_end,
        vix_vwap,
        vix_vwap_mode,
        tick_end,
        breadth_end,
        breadth_is_rth,
        breadth_vwap,
        breadth_session_open,
    })
}

// -----------------------------------------------------------------------------
// Chain Dispatch Helpers (GIL-free)
// -----------------------------------------------------------------------------

#[derive(Copy, Clone)]
enum ResolvedChain<'a> {
    Historical {
        store: Option<&'a CsrChainInner>,
        max_staleness_minutes: Option<f64>,
        same_session_only: bool,
    },
    Synthetic(SyntheticChainSpec),
}

impl<'a> ResolvedChain<'a> {
    #[inline]
    fn is_historical(self) -> bool {
        matches!(self, Self::Historical { .. })
    }

    fn compute_gex(
        self,
        as_of_ns: i64,
        spot: f64,
        causal_iv: f64,
        vix_value: Option<f64>,
        cfg: &ShortDteKernelConfig,
    ) -> Result<RustGexResult, String> {
        let l1 = &cfg.layer1;
        match self {
            Self::Historical {
                store: Some(st),
                max_staleness_minutes,
                same_session_only,
            } => Ok(st.compute_gex_at_ns(
                as_of_ns,
                same_session_only,
                max_staleness_minutes,
                0,
                14,
                spot,
                l1.gex_dte_min,
                l1.gex_dte_max,
                l1.gex_intraday_dte_max,
                l1.dealer_sign_convention,
                l1.gamma_flip_span_pct,
                l1.gamma_flip_grid_step,
                l1.risk_free_rate,
                l1.dividend_yield,
                l1.positive_gex_sizing_mult,
                vix_value,
                l1.vix_negative_gex_threshold,
                l1.vix_positive_gex_threshold,
            )),
            Self::Historical { store: None, .. } => {
                let params = GexParams {
                    gex_intraday_dte_max: l1.gex_intraday_dte_max,
                    dealer_sign_convention: l1.dealer_sign_convention,
                    gamma_flip_span_pct: l1.gamma_flip_span_pct,
                    gamma_flip_grid_step: l1.gamma_flip_grid_step,
                    risk_free_rate: l1.risk_free_rate,
                    dividend_yield: l1.dividend_yield,
                    positive_gex_sizing_mult: l1.positive_gex_sizing_mult,
                    vix_value,
                    vix_negative_gex_threshold: l1.vix_negative_gex_threshold,
                    vix_positive_gex_threshold: l1.vix_positive_gex_threshold,
                };
                Ok(classify_vix_proxy(None, spot, &params))
            }
            Self::Synthetic(spec) => spec.compute_gex_at_ns(
                as_of_ns,
                spot,
                Some(causal_iv),
                0,
                14,
                l1.gex_dte_min,
                l1.gex_dte_max,
                l1.gex_intraday_dte_max,
                l1.dealer_sign_convention,
                l1.gamma_flip_span_pct,
                l1.gamma_flip_grid_step,
                l1.risk_free_rate,
                l1.dividend_yield,
                l1.positive_gex_sizing_mult,
                vix_value,
                l1.vix_negative_gex_threshold,
                l1.vix_positive_gex_threshold,
            ),
        }
    }

    fn compute_iv_term_ratio(
        self,
        as_of_ns: i64,
        spot: f64,
        causal_iv: f64,
    ) -> Result<Option<f64>, String> {
        match self {
            Self::Historical {
                store: Some(st),
                max_staleness_minutes,
                same_session_only,
            } => Ok(st.compute_iv_term_ratio_at_ns(
                as_of_ns,
                same_session_only,
                max_staleness_minutes,
                0,
                14,
                spot,
            )),
            Self::Historical { store: None, .. } => Ok(None),
            Self::Synthetic(spec) => {
                spec.compute_iv_term_ratio_at_ns(as_of_ns, spot, Some(causal_iv), 0, 14)
            }
        }
    }

    fn extract_em_inputs(
        self,
        as_of_ns: i64,
        spot: f64,
        causal_iv: f64,
    ) -> Result<(bool, f64, Option<f64>), String> {
        match self {
            Self::Historical {
                store: Some(st),
                max_staleness_minutes,
                same_session_only,
            } => Ok(st.extract_em_inputs_at_ns(
                as_of_ns,
                same_session_only,
                max_staleness_minutes,
                0,
                14,
                spot,
                causal_iv,
            )),
            Self::Historical { store: None, .. } => Ok((false, causal_iv, None)),
            Self::Synthetic(spec) => {
                spec.extract_em_inputs_at_ns(as_of_ns, spot, Some(causal_iv), causal_iv, 0, 14)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mark_position(
        self,
        as_of_ns: i64,
        pos: &OpenPosition,
        spot: f64,
        causal_iv: f64,
        act: &ActiveExecutionState,
        cfg: &ShortDteKernelConfig,
    ) -> Result<(f64, f64, f64, bool, f64, f64, bool, f64, f64), String> {
        let is_credit = pos.entry_structure == EntryStructure::CreditSpread;
        match self {
            Self::Historical {
                store: Some(st),
                max_staleness_minutes,
                same_session_only,
            } => {
                let div_y = if cfg.layer1.dividend_yield == 0.0 {
                    cfg.layer1.historical_dividend_yield
                } else {
                    cfg.layer1.dividend_yield
                };
                let hit = st.mark_position_at_ns_inner(
                    as_of_ns,
                    same_session_only,
                    max_staleness_minutes,
                    0,
                    14,
                    pos.is_call,
                    pos.exp_ord,
                    pos.long_strike,
                    pos.short_strike,
                    is_credit,
                    spot,
                    act.last_valid_iv,
                    Some(act.last_valid_short_iv),
                    cfg.layer1.risk_free_rate,
                    div_y,
                    0.01,
                    0.002,
                    true,
                    false,
                )?;
                Ok(hit.expect("require_exact_snapshot_ts=false always returns Some"))
            }
            Self::Historical { store: None, .. } => {
                let div_y = if cfg.layer1.dividend_yield == 0.0 {
                    cfg.layer1.historical_dividend_yield
                } else {
                    cfg.layer1.dividend_yield
                };
                let (m, b, iv) = CsrChainInner::mark_empty_snap_bs(
                    as_of_ns,
                    pos.is_call,
                    pos.exp_ord,
                    pos.long_strike,
                    pos.short_strike,
                    is_credit,
                    spot,
                    act.last_valid_iv,
                    Some(act.last_valid_short_iv),
                    cfg.layer1.risk_free_rate,
                    div_y,
                    0.01,
                    0.002,
                    true,
                )?;
                Ok((m, b, iv, false, 0.0, 0.0, false, 0.0, 0.0))
            }
            Self::Synthetic(spec) => spec.mark_position_chain_at_ns(
                as_of_ns,
                0,
                14,
                pos.is_call,
                pos.exp_ord,
                pos.long_strike,
                pos.short_strike,
                is_credit,
                spot,
                Some(causal_iv),
                act.entry_iv,
                None,
                cfg.layer1.risk_free_rate,
                cfg.layer1.dividend_yield,
                0.01,
                0.002,
                false,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mark_1m_window(
        self,
        close_ns_vec: &[i64],
        adverse_spots: &[f64],
        pos: &OpenPosition,
        causal_iv: f64,
        act: &ActiveExecutionState,
        allow_bs_reprice_fallback: bool,
        cfg: &ShortDteKernelConfig,
    ) -> Result<Vec<(usize, f64, f64, f64)>, String> {
        let is_credit = pos.entry_structure == EntryStructure::CreditSpread;
        match self {
            Self::Synthetic(spec) => spec.mark_position_1m_window_at_ns(
                close_ns_vec,
                adverse_spots,
                pos.is_call,
                pos.exp_ord,
                pos.long_strike,
                pos.short_strike,
                is_credit,
                Some(causal_iv),
            ),
            Self::Historical {
                store: Some(st),
                max_staleness_minutes,
                same_session_only,
            } => {
                let div_y = if cfg.layer1.dividend_yield == 0.0 {
                    cfg.layer1.historical_dividend_yield
                } else {
                    cfg.layer1.dividend_yield
                };
                st.mark_position_1m_window_at_ns_inner(
                    close_ns_vec,
                    adverse_spots,
                    same_session_only,
                    max_staleness_minutes,
                    0,
                    14,
                    pos.is_call,
                    pos.exp_ord,
                    pos.long_strike,
                    pos.short_strike,
                    is_credit,
                    act.last_valid_iv,
                    Some(act.last_valid_short_iv),
                    cfg.layer1.risk_free_rate,
                    div_y,
                    act.last_valid_half_spread,
                    0.002,
                    true,
                    allow_bs_reprice_fallback,
                )
            }
            Self::Historical { store: None, .. } => {
                if !allow_bs_reprice_fallback {
                    return Ok(Vec::new());
                }
                let div_y = if cfg.layer1.dividend_yield == 0.0 {
                    cfg.layer1.historical_dividend_yield
                } else {
                    cfg.layer1.dividend_yield
                };
                let mut out = Vec::with_capacity(close_ns_vec.len());
                for (k, (&ts_ns, &spot_px)) in
                    close_ns_vec.iter().zip(adverse_spots.iter()).enumerate()
                {
                    let (m, b, iv) = CsrChainInner::mark_empty_snap_bs(
                        ts_ns,
                        pos.is_call,
                        pos.exp_ord,
                        pos.long_strike,
                        pos.short_strike,
                        is_credit,
                        spot_px,
                        act.last_valid_iv,
                        Some(act.last_valid_short_iv),
                        cfg.layer1.risk_free_rate,
                        div_y,
                        act.last_valid_half_spread,
                        0.002,
                        true,
                    )?;
                    out.push((k, m, b, iv));
                }
                Ok(out)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn select_contract(
        self,
        sym: &str,
        as_of_ns: i64,
        spot: f64,
        causal_iv: f64,
        direction: TradeDirection,
        cal_gate: &CalendarGateState,
        vix_value: Option<f64>,
        entry_iv_rank: Option<f64>,
        atm_iv: f64,
        target_t2: f64,
        cfg: &ShortDteKernelConfig,
    ) -> Result<(RustContractSelectionResult, Option<i32>), String> {
        let l3 = &cfg.layer3;
        let risk = &cfg.risk;
        let is_call_dir = direction == TradeDirection::Call;
        let mut use_credit_spread = false;
        let mut force_debit_spread = false;
        let mut reject_credit_iv_below_min = false;
        let mut tier_name = l3.default_dte_tier.as_str();

        if is_call_dir {
            tier_name = l3
                .call_dte_tier_override
                .as_deref()
                .unwrap_or(l3.default_dte_tier.as_str());
            match l3.call_structure_mode.as_str() {
                "ALWAYS_DEBIT_SPREAD" => force_debit_spread = true,
                "BULL_PUT_CREDIT_SPREAD" => {
                    tier_name = l3
                        .credit_dte_tier_override
                        .as_deref()
                        .or(l3.call_dte_tier_override.as_deref())
                        .unwrap_or(l3.default_dte_tier.as_str());
                    use_credit_spread = true;
                }
                "CREDIT_HIGH_IV_DEBIT_LOW_IV" | "CREDIT_HIGH_IV_ONLY" => {
                    let use_cr = vix_value
                        .is_some_and(|v| v.is_finite() && v >= l3.bull_credit_min_vix)
                        || l3.bull_credit_min_iv_rank.is_some_and(|min_r| {
                            entry_iv_rank.is_some_and(|r| r.is_finite() && r >= min_r)
                        });
                    if use_cr {
                        tier_name = l3
                            .credit_dte_tier_override
                            .as_deref()
                            .or(l3.call_dte_tier_override.as_deref())
                            .unwrap_or(l3.default_dte_tier.as_str());
                        use_credit_spread = true;
                    } else if l3.call_structure_mode == "CREDIT_HIGH_IV_ONLY" {
                        reject_credit_iv_below_min = true;
                    } else {
                        force_debit_spread = true;
                    }
                }
                _ => {}
            }
        }

        let min_allowed_exp_ord = if cal_gate.opex_pin_gate_active {
            if let Some(min_exp) = cal_gate.min_allowed_exp_ord {
                if tier_name == "0_DTE" || tier_name == "1_2_DTE" {
                    tier_name = "3_5_DTE";
                }
                Some(min_exp)
            } else {
                None
            }
        } else {
            None
        };

        let tier_cfg = l3
            .contract_tiers
            .get(tier_name)
            .ok_or_else(|| format!("Missing contract tier '{tier_name}'"))?;

        let (delta_min, delta_max, max_hold) = if use_credit_spread {
            (
                tier_cfg.call_delta_min,
                tier_cfg.call_delta_max,
                Some(tier_cfg.max_hold_minutes_call),
            )
        } else if !is_call_dir {
            (
                tier_cfg.put_delta_min,
                tier_cfg.put_delta_max,
                Some(tier_cfg.max_hold_minutes_put),
            )
        } else {
            (
                tier_cfg.call_delta_min,
                tier_cfg.call_delta_max,
                Some(tier_cfg.max_hold_minutes_call),
            )
        };
        let (ds_long, ds_short) = if is_call_dir {
            (l3.debit_spread_call_long_delta, l3.debit_spread_call_short_delta)
        } else {
            (l3.debit_spread_put_long_delta, l3.debit_spread_put_short_delta)
        };

        let res = match self {
            Self::Historical {
                store: Some(st),
                max_staleness_minutes,
                same_session_only,
            } => st.select_contract_at_ns_inner(
                as_of_ns,
                same_session_only,
                max_staleness_minutes,
                0,
                14,
                spot,
                is_call_dir,
                use_credit_spread,
                force_debit_spread,
                reject_credit_iv_below_min,
                min_allowed_exp_ord,
                tier_cfg.dte_min,
                tier_cfg.dte_max,
                delta_min,
                delta_max,
                l3.min_option_open_interest,
                l3.max_option_spread_dollars,
                l3.max_option_spread_pct_of_mid,
                l3.credit_spread_max_leg_spread_dollars,
                l3.credit_spread_max_leg_spread_pct_of_mid,
                l3.credit_spread_put_short_delta[0],
                l3.credit_spread_put_short_delta[1],
                l3.spread_width_min_dollars,
                l3.spread_width_max_dollars,
                l3.min_credit_dollars,
                l3.min_credit_to_width_ratio,
                risk.option_tick_size,
                risk.entry_limit_mid_offset,
                risk.contract_multiplier,
                l3.high_iv_rank_threshold,
                l3.high_vix_spread_threshold,
                l3.high_atm_iv_spread_threshold,
                l3.allow_high_iv_call_debit_spread,
                l3.allow_high_iv_put_debit_spread,
                l3.debit_spread_max_leg_spread_dollars,
                l3.enforce_debit_spread_delta_band,
                l3.debit_spread_fallback_to_long_option,
                ds_long[0],
                ds_long[1],
                ds_short[0],
                ds_short[1],
                l3.min_contract_iv_put,
                vix_value,
                entry_iv_rank,
                Some(atm_iv),
                Some(target_t2),
            )?,
            Self::Historical { store: None, .. } => {
                if reject_credit_iv_below_min {
                    RustContractSelectionResult::rejected(Some(as_of_ns), spot, "CREDIT_IV_BELOW_MIN")
                } else {
                    RustContractSelectionResult::rejected(Some(as_of_ns), spot, "OPTION_CHAIN_EMPTY")
                }
            }
            Self::Synthetic(spec) => spec.select_contract_at_ns(
                sym,
                as_of_ns,
                spot,
                Some(causal_iv),
                0,
                14,
                is_call_dir,
                use_credit_spread,
                force_debit_spread,
                reject_credit_iv_below_min,
                min_allowed_exp_ord,
                tier_cfg.dte_min,
                tier_cfg.dte_max,
                delta_min,
                delta_max,
                l3.min_option_open_interest,
                l3.max_option_spread_dollars,
                l3.max_option_spread_pct_of_mid,
                l3.credit_spread_max_leg_spread_dollars,
                l3.credit_spread_max_leg_spread_pct_of_mid,
                l3.credit_spread_put_short_delta[0],
                l3.credit_spread_put_short_delta[1],
                l3.spread_width_min_dollars,
                l3.spread_width_max_dollars,
                l3.min_credit_dollars,
                l3.min_credit_to_width_ratio,
                risk.option_tick_size,
                risk.entry_limit_mid_offset,
                risk.contract_multiplier,
                l3.high_iv_rank_threshold,
                l3.high_vix_spread_threshold,
                l3.high_atm_iv_spread_threshold,
                l3.allow_high_iv_call_debit_spread,
                l3.allow_high_iv_put_debit_spread,
                l3.debit_spread_max_leg_spread_dollars,
                l3.enforce_debit_spread_delta_band,
                l3.debit_spread_fallback_to_long_option,
                ds_long[0],
                ds_long[1],
                ds_short[0],
                ds_short[1],
                l3.min_contract_iv_put,
                vix_value,
                entry_iv_rank,
                Some(atm_iv),
                Some(target_t2),
            )?,
        };
        Ok((res, max_hold))
    }

    fn find_runner_lock_short(
        self,
        as_of_ns: i64,
        spot: f64,
        causal_iv: f64,
        pos: &OpenPosition,
        cfg: &ShortDteKernelConfig,
    ) -> Result<Option<(f64, f64, f64)>, String> {
        let risk = &cfg.risk;
        match self {
            Self::Historical {
                store: Some(st),
                max_staleness_minutes,
                same_session_only,
            } => Ok(st.find_runner_lock_short_at_ns(
                as_of_ns,
                same_session_only,
                max_staleness_minutes,
                0,
                14,
                pos.exp_ord,
                pos.is_call,
                pos.long_strike,
                pos.entry_fill_price,
                risk.runner_lock_min_width,
                risk.runner_lock_max_width,
                risk.runner_lock_min_open_interest,
                risk.runner_lock_max_spread_dollars,
                risk.runner_lock_max_spread_pct_of_mid,
            )),
            Self::Historical { store: None, .. } => Ok(None),
            Self::Synthetic(spec) => spec.find_runner_lock_short_at_ns(
                as_of_ns,
                spot,
                Some(causal_iv),
                0,
                14,
                pos.exp_ord,
                pos.is_call,
                pos.long_strike,
                pos.entry_fill_price,
                risk.runner_lock_min_width,
                risk.runner_lock_max_width,
                risk.runner_lock_min_open_interest,
                risk.runner_lock_max_spread_dollars,
                risk.runner_lock_max_spread_pct_of_mid,
            ),
        }
    }

    #[inline]
    fn initial_leg_iv_and_hs(
        self,
        sel: &RustContractSelectionResult,
        entry_structure: EntryStructure,
        causal_iv: f64,
    ) -> (f64, f64, f64) {
        let init_iv = if sel.entry_iv.is_finite() && sel.entry_iv > 0.0 {
            sel.entry_iv
        } else {
            causal_iv
        };
        let mut init_long_iv = init_iv;
        let mut init_short_iv = init_iv;
        let mut init_hs = 0.01_f64;

        let primary_is_buy = entry_structure != EntryStructure::CreditSpread;
        match self {
            Self::Historical {
                store: Some(st), ..
            } => {
                let (p_iv, p_hs) = st.leg_iv_and_half_spread(sel.primary_row_idx);
                if p_hs.is_finite() {
                    init_hs = init_hs.max(p_hs);
                }
                if p_iv.is_finite() && p_iv > 0.0 {
                    if primary_is_buy {
                        init_long_iv = p_iv;
                    } else {
                        init_short_iv = p_iv;
                    }
                }
                if let Some(s_row) = sel.secondary_row_idx {
                    let (s_iv, s_hs) = st.leg_iv_and_half_spread(s_row);
                    if s_hs.is_finite() {
                        init_hs = init_hs.max(s_hs);
                    }
                    if s_iv.is_finite() && s_iv > 0.0 {
                        if primary_is_buy {
                            init_short_iv = s_iv;
                        } else {
                            init_long_iv = s_iv;
                        }
                    }
                }
            }
            Self::Historical { store: None, .. } => {}
            Self::Synthetic(_) => {
                if let Some(ref p_leg) = sel.primary_leg {
                    let p_hs = 0.5 * 0.0_f64.max(p_leg.6 - p_leg.5);
                    if p_hs.is_finite() {
                        init_hs = init_hs.max(p_hs);
                    }
                    let p_iv = p_leg.8;
                    if p_iv.is_finite() && p_iv > 0.0 {
                        if primary_is_buy {
                            init_long_iv = p_iv;
                        } else {
                            init_short_iv = p_iv;
                        }
                    }
                }
                if let Some(ref s_leg) = sel.secondary_leg {
                    let s_hs = 0.5 * 0.0_f64.max(s_leg.6 - s_leg.5);
                    if s_hs.is_finite() {
                        init_hs = init_hs.max(s_hs);
                    }
                    let s_iv = s_leg.8;
                    if s_iv.is_finite() && s_iv > 0.0 {
                        if primary_is_buy {
                            init_short_iv = s_iv;
                        } else {
                            init_long_iv = s_iv;
                        }
                    }
                }
            }
        }
        (init_long_iv, init_short_iv, init_hs)
    }
}

#[inline]
fn resolve_chain_for_symbol<'a>(
    universe: &'a RustShortDteUniverse,
    sym: &str,
    cfg: &ShortDteKernelConfig,
) -> ResolvedChain<'a> {
    match &universe.chain_backend {
        ChainBackend::Historical {
            stores,
            max_staleness_minutes,
            same_session_only,
            ..
        } => ResolvedChain::Historical {
            store: stores.get(sym).and_then(|o| o.as_deref()),
            max_staleness_minutes: *max_staleness_minutes,
            same_session_only: *same_session_only,
        },
        ChainBackend::Synthetic(spec) => ResolvedChain::Synthetic(*spec),
        ChainBackend::ConfigSynthetic => {
            ResolvedChain::Synthetic(build_config_synthetic_spec(cfg))
        }
    }
}

// -----------------------------------------------------------------------------
// Core Simulation Engine (100% pure Rust, GIL-free)
// -----------------------------------------------------------------------------

#[inline]
fn vp_snap_from_tuple(
    tup: (Vec<f64>, Vec<f64>, f64, f64, f64, Vec<f64>, Vec<f64>, f64, f64, f64),
) -> VolumeProfileSnap {
    VolumeProfileSnap {
        poc: tup.2,
        vah: tup.3,
        val: tup.4,
        hvns: tup.5,
        lvns: tup.6,
    }
}

#[inline]
fn make_rejection(
    sym: &str,
    dir: TradeDirection,
    sess_str: &str,
    bar_close_ns: i64,
    rvol_5m: f64,
    reason: String,
) -> RustRejectedTradeRecord {
    RustRejectedTradeRecord {
        symbol: sym.to_string(),
        direction: if dir == TradeDirection::Call {
            "long".to_string()
        } else {
            "short".to_string()
        },
        session_date: sess_str.to_string(),
        entry_time_ns: bar_close_ns,
        exit_time_ns: bar_close_ns,
        session_rvol: safe_rvol(rvol_5m),
        vwap_dist_atr: 0.0,
        hypothetical_r: 0.0,
        hypothetical_net_pnl: 0.0,
        entry_notional: 0.0,
        reject_reason: reason,
    }
}

fn run_simulation_with_bundle(
    universe: &RustShortDteUniverse,
    fb: &FeatureBundle,
    start_ord: Option<i32>,
    cfg: &ShortDteKernelConfig,
) -> Result<SimulationResult, String> {
    if fb.syms.is_empty() {
        return Ok(SimulationResult::empty("TWAP_FALLBACK"));
    }
    let call_breadth_mode = CallBreadthMode::from_str(&cfg.layer2.call_breadth_mode)?;
    let cal_gate_idx = RustCalendarGateIndex::new_inner(
        cfg.catalyst_tuples.clone(),
        cfg.opex_ords.clone(),
        cfg.pre_catalyst_cutoff_sec,
        cfg.post_catalyst_observe_end_sec,
        cfg.opex_thursday_cutoff_sec,
    );

    let l3 = &cfg.layer3;
    let vp_comp_lb = l3.vp_composite_lookback_sessions;
    let num_syms = fb.syms.len();

    // Per-symbol incremental composite VP (used when vp_comp_lb is None).
    let mut sym_comp_vp: Vec<RustIncrementalVolumeProfile> = Vec::with_capacity(num_syms);
    for _ in 0..num_syms {
        sym_comp_vp.push(RustIncrementalVolumeProfile::new_inner(
            l3.vp_bucket_size,
            l3.vp_value_area_pct,
            l3.vp_hvn_std_mult,
            l3.vp_lvn_std_mult,
            l3.vp_lvn_percentile,
            l3.vp_use_proportional_distribution,
        )?);
    }

    // Build sorted event timeline across primary symbols (in config order).
    let mut events: Vec<(i64, i64, i32, usize, usize, usize)> = Vec::new();
    let mut session_ords_set: Vec<i32> = Vec::new();
    for (p_idx, p_sym) in cfg.primary_symbols.iter().enumerate() {
        let Some(&sym_idx) = fb.sym_to_idx.get(p_sym) else {
            continue;
        };
        let sf = &fb.syms[sym_idx];
        let raw5 = &universe.symbols_5m[p_sym];
        for pos_i in 0..sf.end_5m {
            if sf.is_rth[pos_i] == 0 {
                continue;
            }
            let d_i = sf.date_ords[pos_i];
            if let Some(s_ord) = start_ord {
                if d_i < s_ord {
                    if vp_comp_lb.is_none() && d_i >= sf.anchor_start_ord {
                        let hi = raw5.highs[pos_i];
                        let lo = raw5.lows[pos_i];
                        let cl = raw5.closes[pos_i];
                        if is_valid_vp_ohlc(hi, lo, cl) {
                            sym_comp_vp[sym_idx].add_bar_inner(hi, lo, cl, raw5.volumes[pos_i])?;
                        }
                    }
                    continue;
                }
            }
            let bar_ts = raw5.ts_ns[pos_i];
            events.push((bar_ts, bar_ts + FIVE_MIN_NS, d_i, p_idx, sym_idx, pos_i));
            session_ords_set.push(d_i);
        }
    }

    if cfg.risk.same_bar_symbol_priority == "PRIMARY_ORDER" {
        events.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| fb.sym_names[a.4].cmp(&fb.sym_names[b.4]))
        });
    } else {
        events.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| fb.sym_names[a.4].cmp(&fb.sym_names[b.4]))
        });
    }

    session_ords_set.sort_unstable();
    session_ords_set.dedup();

    // Last RTH bar row per (sym_idx, sess_ord).
    let mut sym_sess_last_row: HashMap<(usize, i32), usize> = HashMap::new();
    for &(_ts, _cns, d_i, _p_idx, sym_idx, pos_i) in &events {
        sym_sess_last_row.insert((sym_idx, d_i), pos_i);
    }

    // Seed prior_session_atm_ivs causally before start_ord.
    let mut prior_session_atm_ivs: Vec<Vec<f64>> = vec![Vec::new(); num_syms];
    let mut session_last_atm_iv: Vec<Option<f64>> = vec![None; num_syms];
    if let Some(s_ord) = start_ord {
        let iv_lb = l3.iv_rank_lookback_sessions as usize;
        for p_sym in &cfg.primary_symbols {
            let Some(&sym_idx) = fb.sym_to_idx.get(p_sym) else {
                continue;
            };
            let sf = &fb.syms[sym_idx];
            let raw5 = &universe.symbols_5m[p_sym];
            let mut warmup_last_row: BTreeMap<i32, usize> = BTreeMap::new();
            for pos_w in 0..sf.end_5m {
                let d_w = sf.date_ords[pos_w];
                if d_w < s_ord && sf.is_rth[pos_w] != 0 {
                    warmup_last_row.insert(d_w, pos_w);
                }
            }
            if warmup_last_row.is_empty() {
                continue;
            }
            let all_w: Vec<(i32, usize)> = warmup_last_row.into_iter().collect();
            let take_from = all_w.len().saturating_sub(iv_lb);
            let chain = resolve_chain_for_symbol(universe, p_sym, cfg);
            let mut hist_w: Vec<f64> = Vec::new();
            for &(d_w, r_w) in &all_w[take_from..] {
                let close_ns_w = raw5.ts_ns[r_w] + FIVE_MIN_NS;
                let spot_w = raw5.closes[r_w];
                let causal_iv_w = sf
                    .hv_by_ord
                    .get(&d_w)
                    .copied()
                    .filter(|&v| v.is_finite() && v > 0.0)
                    .unwrap_or(0.25);
                let (_has_c, iv_w, _) = chain.extract_em_inputs(close_ns_w, spot_w, causal_iv_w)?;
                if iv_w.is_finite() && iv_w > 0.0 {
                    hist_w.push(iv_w);
                }
            }
            if !hist_w.is_empty() {
                let start_keep = hist_w.len().saturating_sub(iv_lb);
                prior_session_atm_ivs[sym_idx] = hist_w[start_keep..].to_vec();
            }
        }
    }

    let record_session_close_iv =
        |sym_idx: usize,
         sym_name: &str,
         ts_ns: i64,
         spot_px: f64,
         c_iv: f64,
         session_last: &mut [Option<f64>]|
         -> Result<(), String> {
            let chain = resolve_chain_for_symbol(universe, sym_name, cfg);
            let (has_c, iv_val, _) = chain.extract_em_inputs(ts_ns, spot_px, c_iv)?;
            if iv_val.is_finite() && iv_val > 0.0 && (has_c || session_last[sym_idx].is_none()) {
                session_last[sym_idx] = Some(iv_val);
            }
            Ok(())
        };

    let mut setup_sm = RustSetupStateMachine::new(num_syms);
    let mut risk_tracker = SessionRiskTracker::new(cfg.account_equity, &cfg.risk);
    // Insertion-ordered active positions (never HashMap iteration order!).
    let mut active_positions: Vec<(usize, ActiveExecutionState)> = Vec::new();
    let mut accepted_trades: Vec<RustTradeRecord> = Vec::new();
    let mut rejected_trades: Vec<RustRejectedTradeRecord> = Vec::new();
    let mut telemetry_records: Vec<RustTradeTelemetryRecord> = Vec::new();

    let mut prior_vp_cache: HashMap<(usize, i32), VolumeProfileSnap> = HashMap::new();
    let mut prior_comp_vp_cache: HashMap<(usize, i32), RustIncrementalVolumeProfile> =
        HashMap::new();
    let mut vp_session_profiles: HashMap<(usize, i32), RustIncrementalVolumeProfile> =
        HashMap::new();
    let mut sym_today_vp: Vec<Option<RustIncrementalVolumeProfile>> = vec![None; num_syms];

    let mut sym_cur_sess: Vec<Option<i32>> = vec![None; num_syms];
    let mut sym_today_min_low: Vec<f64> = vec![0.0; num_syms];
    let mut sym_today_max_high: Vec<f64> = vec![0.0; num_syms];
    let mut sym_today_open: Vec<f64> = vec![0.0; num_syms];
    let mut sym_today_rth_count: Vec<usize> = vec![0; num_syms];
    let mut sym_closed_30m: Vec<Vec<f64>> = vec![Vec::new(); num_syms];

    let mut current_equity = cfg.account_equity;
    let mut current_session_ord: Option<i32> = None;
    let mut trade_seq: usize = 0;
    let mut peak_concurrent: usize = 0;
    let mut sig_buf: Vec<RustSetupSignal> = Vec::with_capacity(4);
    let rvol_epoch_ords = &cfg.rvol_epoch_reset_ords;
    let lb_imp = cfg.layer2.call_impulse_lookback_bars as usize;

    for (bar_ts_ns, bar_close_ns, bar_date_ord, _p_idx, sym_idx, row_idx) in events {
        if current_session_ord != Some(bar_date_ord) {
            if current_session_ord.is_some() {
                let max_lb = l3.iv_rank_lookback_sessions as usize;
                for s_i in 0..num_syms {
                    if let Some(iv_val) = session_last_atm_iv[s_i].take() {
                        if iv_val.is_finite() && iv_val > 0.0 {
                            let hist = &mut prior_session_atm_ivs[s_i];
                            hist.push(iv_val);
                            if hist.len() > max_lb {
                                let drop_n = hist.len() - max_lb;
                                hist.drain(0..drop_n);
                            }
                        }
                    }
                }
            }
            current_session_ord = Some(bar_date_ord);
            setup_sm.reset_session(None);
            risk_tracker.reset_day(current_equity);
        }

        let sf = &fb.syms[sym_idx];
        let sym_name = sf.sym_name.as_str();
        let raw5 = &universe.symbols_5m[sym_name];
        let bar_open = raw5.opens[row_idx];
        let bar_high = raw5.highs[row_idx];
        let bar_low = raw5.lows[row_idx];
        let spot = raw5.closes[row_idx];
        let bar_vol = raw5.volumes[row_idx];

        if sym_cur_sess[sym_idx] != Some(bar_date_ord) {
            sym_cur_sess[sym_idx] = Some(bar_date_ord);
            sym_today_min_low[sym_idx] = bar_low;
            sym_today_max_high[sym_idx] = bar_high;
            sym_today_open[sym_idx] = bar_open;
            sym_today_rth_count[sym_idx] = 1;
            sym_closed_30m[sym_idx].clear();
            if vp_comp_lb.is_some() {
                sym_today_vp[sym_idx] = Some(RustIncrementalVolumeProfile::new_inner(
                    l3.vp_bucket_size,
                    l3.vp_value_area_pct,
                    l3.vp_hvn_std_mult,
                    l3.vp_lvn_std_mult,
                    l3.vp_lvn_percentile,
                    l3.vp_use_proportional_distribution,
                )?);
            }
        } else {
            if bar_low < sym_today_min_low[sym_idx] {
                sym_today_min_low[sym_idx] = bar_low;
            }
            if bar_high > sym_today_max_high[sym_idx] {
                sym_today_max_high[sym_idx] = bar_high;
            }
            sym_today_rth_count[sym_idx] += 1;
        }
        if sym_today_rth_count[sym_idx] % 6 == 0 {
            sym_closed_30m[sym_idx].push(spot);
        }

        if vp_comp_lb.is_some() {
            let today_prof = sym_today_vp[sym_idx]
                .as_mut()
                .expect("initialized on session start");
            if let Some(raw1) = universe.symbols_1m.get(sym_name) {
                let ts1 = &raw1.ts_ns[..sf.end_1m];
                let v_lo = ts1.partition_point(|&t| t < bar_ts_ns);
                let v_hi = ts1.partition_point(|&t| t < bar_close_ns);
                if v_lo < v_hi {
                    let mask = &sf.m1_valid_vp[v_lo..v_hi];
                    if mask.iter().all(|&m| m != 0) {
                        today_prof.add_bars_slice_inner(
                            &raw1.highs[v_lo..v_hi],
                            &raw1.lows[v_lo..v_hi],
                            &raw1.closes[v_lo..v_hi],
                            &raw1.volumes[v_lo..v_hi],
                        )?;
                    } else {
                        for j in v_lo..v_hi {
                            if sf.m1_valid_vp[j] != 0 {
                                today_prof.add_bar_inner(
                                    raw1.highs[j],
                                    raw1.lows[j],
                                    raw1.closes[j],
                                    raw1.volumes[j],
                                )?;
                            }
                        }
                    }
                } else if is_valid_vp_ohlc(bar_high, bar_low, spot) {
                    today_prof.add_bar_inner(bar_high, bar_low, spot, bar_vol)?;
                }
            } else if is_valid_vp_ohlc(bar_high, bar_low, spot) {
                today_prof.add_bar_inner(bar_high, bar_low, spot, bar_vol)?;
            }
        } else if bar_date_ord >= sf.anchor_start_ord && is_valid_vp_ohlc(bar_high, bar_low, spot) {
            sym_comp_vp[sym_idx].add_bar_inner(bar_high, bar_low, spot, bar_vol)?;
        }

        // Lookup causal VIX and TICK up to bar_close_ns.
        let mut vix_close: Option<f64> = None;
        let mut vix_vwap: Option<f64> = None;
        let mut vix_rising = false;
        if let Some(vix) = &universe.vix_5m {
            if fb.vix_end > 0 {
                let v_pos = vix.ts_ns[..fb.vix_end].partition_point(|&t| t < bar_close_ns);
                if v_pos > 0 {
                    let v_idx = v_pos - 1;
                    vix_close = Some(vix.closes[v_idx]);
                    let vw_val = fb.vix_vwap[v_idx];
                    if !vw_val.is_nan() {
                        vix_vwap = Some(vw_val);
                    }
                    let lb = cfg.layer2.vix_rising_lookback_bars as usize;
                    if v_idx >= lb
                        && vix.date_ords[v_idx] == bar_date_ord
                        && vix.date_ords[v_idx - lb] == bar_date_ord
                    {
                        vix_rising = vix.closes[v_idx] > vix.closes[v_idx - lb];
                    }
                }
            }
        }

        let mut tick_close: Option<f64> = None;
        let mut tick_3bar: Option<f64> = None;
        if let Some(tk) = &universe.tick_1m {
            if fb.tick_end > 0 {
                let t_end = tk.ts_ns[..fb.tick_end].partition_point(|&t| t < bar_close_ns);
                if t_end > 0 && tk.date_ords[t_end - 1] == bar_date_ord {
                    tick_close = Some(tk.closes[t_end - 1]);
                    let raw_win = cfg.layer2.call_tick_window_bars;
                    let mut t_start = if raw_win > 0 {
                        t_end.saturating_sub(raw_win as usize)
                    } else {
                        0
                    };
                    while t_start < t_end && tk.date_ords[t_start] != bar_date_ord {
                        t_start += 1;
                    }
                    if t_start < t_end {
                        let sum: f64 = tk.closes[t_start..t_end].iter().copied().sum();
                        tick_3bar = Some(sum / ((t_end - t_start) as f64));
                    }
                }
            }
        }

        let (post_cat, prohib_ov, opex_pin, min_exp_ord, _) =
            cal_gate_idx.evaluate_at_ns_inner(bar_close_ns);
        let cal_gate = CalendarGateState {
            post_catalyst_observe_only: post_cat,
            prohibit_overnight_0_2_dte: prohib_ov,
            opex_pin_gate_active: opex_pin,
            min_allowed_exp_ord: min_exp_ord,
        };

        let causal_iv = sf
            .hv_by_ord
            .get(&bar_date_ord)
            .copied()
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(0.25);
        let is_last_bar_of_session =
            sym_sess_last_row.get(&(sym_idx, bar_date_ord)).copied() == Some(row_idx);

        let paired_sym_name: &str = match &cfg.layer2.confirmation_symbol {
            Some(c) if c != sym_name => c.as_str(),
            _ => {
                if sym_name == "SPY" {
                    "QQQ"
                } else {
                    "SPY"
                }
            }
        };
        let eff_daily_bias: &str = if cfg.layer1.daily_trend_mode == "CAUSAL_SMA" {
            let sym_bias = sf
                .daily_trend_by_ord
                .get(&bar_date_ord)
                .copied()
                .unwrap_or(cfg.daily_trend_bias.as_str());
            let single_short = cfg.primary_symbols.len() == 1
                && !cfg.layer1.use_paired_daily_trend_on_single_primary;
            if single_short {
                sym_bias
            } else if let Some(&p_idx) = fb.sym_to_idx.get(paired_sym_name) {
                let paired_bias = fb.syms[p_idx]
                    .daily_trend_by_ord
                    .get(&bar_date_ord)
                    .copied()
                    .unwrap_or(cfg.daily_trend_bias.as_str());
                if sym_bias == "BULLISH" && paired_bias == "BULLISH" {
                    "BULLISH"
                } else if sym_bias == "BEARISH" && paired_bias != "BULLISH" {
                    "BEARISH"
                } else {
                    "NEUTRAL"
                }
            } else {
                sym_bias
            }
        } else {
            cfg.daily_trend_bias.as_str()
        };

        let chain = resolve_chain_for_symbol(universe, sym_name, cfg);

        // 1. Manage open position on this symbol first.
        if let Some(act_pos) = active_positions.iter().position(|(si, _)| *si == sym_idx) {
            if is_position_expired(&active_positions[act_pos].1.position, bar_close_ns, bar_date_ord)
            {
                let (_, mut act) = active_positions.remove(act_pos);
                let intrinsic = compute_expiration_intrinsic(&act.position, spot);
                if act.position.entry_fill_price > 0.0 {
                    let exp_pct = if act.position.entry_structure == EntryStructure::CreditSpread {
                        (act.position.entry_fill_price - intrinsic) / act.position.entry_fill_price
                    } else {
                        let eff_mark = intrinsic + act.position.locked_short_credit_per_share;
                        (eff_mark - act.position.entry_fill_price) / act.position.entry_fill_price
                    };
                    act.position.mfe_pct = act.position.mfe_pct.max(exp_pct);
                    act.position.mae_pct = act.position.mae_pct.min(exp_pct);
                }
                let vix_exit = vix_close.unwrap_or(act.vix_entry);
                let (t_rec, tel_rec) = finalize_position(
                    &mut act,
                    bar_close_ns,
                    intrinsic,
                    spot,
                    0.0,
                    vix_exit,
                    "EXPIRATION_SETTLEMENT",
                    false,
                    &cfg.risk,
                    &mut risk_tracker,
                );
                current_equity += t_rec.net_pnl;
                accepted_trades.push(t_rec);
                telemetry_records.push(tel_rec);
                if is_last_bar_of_session {
                    record_session_close_iv(
                        sym_idx,
                        sym_name,
                        bar_close_ns,
                        spot,
                        causal_iv,
                        &mut session_last_atm_iv,
                    )?;
                }
                continue;
            }

            let hard_pct = {
                let p = &active_positions[act_pos].1.position;
                if p.entry_structure == EntryStructure::CreditSpread {
                    -cfg.risk.credit_spread_stop_loss_mult.abs()
                } else if p.short_strike.is_some() && !p.runner_lock_active {
                    cfg.risk.debit_spread_hard_stop_pct.unwrap_or(
                        if p.direction == TradeDirection::Put {
                            cfg.risk.put_hard_premium_stop_pct
                        } else {
                            cfg.risk.call_hard_premium_stop_pct
                        },
                    )
                } else if p.direction == TradeDirection::Put {
                    cfg.risk.put_hard_premium_stop_pct
                } else {
                    cfg.risk.call_hard_premium_stop_pct
                }
            };

            let mut closed_intrabar = false;
            {
                let act = &mut active_positions[act_pos].1;
                let dir_is_put = act.position.direction == TradeDirection::Put;
                let mut intra_ns_vec: Vec<i64> = Vec::new();
                let mut intra_spots: Vec<f64> = Vec::new();
                let mut allow_bs_fb = false;

                if !chain.is_historical() {
                    if let Some(raw1) = universe.symbols_1m.get(sym_name) {
                        let ts1 = &raw1.ts_ns[..sf.end_1m];
                        let lo_i = ts1.partition_point(|&t| t < bar_ts_ns);
                        let hi_i = ts1.partition_point(|&t| t < bar_close_ns);
                        let px_sl = if dir_is_put {
                            &raw1.highs[lo_i..hi_i]
                        } else {
                            &raw1.lows[lo_i..hi_i]
                        };
                        for (j, &sp_px) in px_sl.iter().enumerate() {
                            intra_ns_vec.push(ts1[lo_i + j] + ONE_MIN_NS);
                            intra_spots.push(sp_px);
                        }
                    }
                    if intra_ns_vec.is_empty() {
                        intra_ns_vec.push(bar_close_ns - NS_PER_SEC);
                        intra_spots.push(if dir_is_put { bar_high } else { bar_low });
                    }
                } else if let Some(raw1) = universe.symbols_1m.get(sym_name) {
                    let ts1 = &raw1.ts_ns[..sf.end_1m];
                    let lo_i = ts1.partition_point(|&t| t < bar_ts_ns);
                    let hi_i = ts1.partition_point(|&t| t < bar_close_ns);
                    allow_bs_fb = cfg.risk.historical_intrabar_bs_reprice
                        && act.last_valid_iv_date_ord == bar_date_ord;
                    if lo_i < hi_i {
                        let px_sl = if dir_is_put {
                            &raw1.highs[lo_i..hi_i]
                        } else {
                            &raw1.lows[lo_i..hi_i]
                        };
                        for (j, &sp_px) in px_sl.iter().enumerate() {
                            intra_ns_vec.push(ts1[lo_i + j] + ONE_MIN_NS);
                            intra_spots.push(sp_px);
                        }
                    } else if allow_bs_fb {
                        intra_ns_vec.push(bar_close_ns - NS_PER_SEC);
                        intra_spots.push(if dir_is_put { bar_high } else { bar_low });
                    }
                } else {
                    allow_bs_fb = cfg.risk.historical_intrabar_bs_reprice
                        && act.last_valid_iv_date_ord == bar_date_ord;
                    if allow_bs_fb {
                        intra_ns_vec.push(bar_close_ns - NS_PER_SEC);
                        intra_spots.push(if dir_is_put { bar_high } else { bar_low });
                    }
                }

                if !intra_ns_vec.is_empty() {
                    let win_marks = chain.mark_1m_window(
                        &intra_ns_vec,
                        &intra_spots,
                        &act.position,
                        causal_iv,
                        act,
                        allow_bs_fb,
                        cfg,
                    )?;
                    for (k_idx, i_mid, i_bid, i_iv) in win_marks {
                        if let Some((t_rec, tel_rec)) = check_intrabar_stop_hit(
                            act,
                            intra_ns_vec[k_idx],
                            intra_spots[k_idx],
                            i_mid,
                            i_bid,
                            i_iv,
                            hard_pct,
                            vix_close,
                            cfg,
                            &mut risk_tracker,
                        ) {
                            current_equity += t_rec.net_pnl;
                            accepted_trades.push(t_rec);
                            telemetry_records.push(tel_rec);
                            closed_intrabar = true;
                            break;
                        }
                    }
                }
            }
            if closed_intrabar {
                active_positions.remove(act_pos);
                if is_last_bar_of_session {
                    record_session_close_iv(
                        sym_idx,
                        sym_name,
                        bar_close_ns,
                        spot,
                        causal_iv,
                        &mut session_last_atm_iv,
                    )?;
                }
                continue;
            }

            if is_last_bar_of_session {
                record_session_close_iv(
                    sym_idx,
                    sym_name,
                    bar_close_ns,
                    spot,
                    causal_iv,
                    &mut session_last_atm_iv,
                )?;
            }

            let mut closed_bar = false;
            {
                let act = &mut active_positions[act_pos].1;
                let (
                    mark_mid,
                    mark_bid,
                    mark_iv,
                    long_valid,
                    long_raw_iv,
                    long_hs,
                    short_valid,
                    short_raw_iv,
                    short_hs,
                ) = chain.mark_position(bar_close_ns, &act.position, spot, causal_iv, act, cfg)?;

                if long_valid {
                    if long_raw_iv.is_finite() && long_raw_iv > 0.0 {
                        act.last_valid_iv = long_raw_iv;
                    } else if mark_iv.is_finite() && mark_iv > 0.0 {
                        act.last_valid_iv = mark_iv;
                    }
                }
                if short_valid && short_raw_iv.is_finite() && short_raw_iv > 0.0 {
                    act.last_valid_short_iv = short_raw_iv;
                }
                if long_valid || short_valid {
                    act.last_valid_iv_date_ord = bar_date_ord;
                    let mut hs = 0.01_f64;
                    if long_valid {
                        hs = hs.max(long_hs);
                    }
                    if short_valid {
                        hs = hs.max(short_hs);
                    }
                    act.last_valid_half_spread = hs;
                }

                let opt_fin = |v: f64| if v.is_finite() { Some(v) } else { None };
                let stop_dec = evaluate_three_layer_stops(
                    &mut act.position,
                    bar_close_ns,
                    mark_mid,
                    mark_bid,
                    Some(spot),
                    true,
                    &cfg.execution_vehicle,
                    Some(&cal_gate),
                    cfg,
                    true,
                    Some(eff_daily_bias),
                    opt_fin(bar_open),
                    opt_fin(sf.rvol[row_idx]),
                    opt_fin(sf.vpa_clv[row_idx]),
                    opt_fin(sf.vpa_spread_ratio[row_idx]),
                    opt_fin(sf.vpa_upper_wick[row_idx]),
                    opt_fin(sf.vpa_lower_wick[row_idx]),
                    opt_fin(sf.vpa_prev_rvol[row_idx]),
                );
                if stop_dec.triggered {
                    let vix_exit = vix_close.unwrap_or(act.vix_entry);
                    let (t_rec, tel_rec) = finalize_position(
                        act,
                        bar_close_ns,
                        stop_dec.exit_limit_price,
                        spot,
                        mark_iv,
                        vix_exit,
                        stop_dec.layer,
                        stop_dec.is_full_stop,
                        &cfg.risk,
                        &mut risk_tracker,
                    );
                    current_equity += t_rec.net_pnl;
                    accepted_trades.push(t_rec);
                    telemetry_records.push(tel_rec);
                    closed_bar = true;
                } else {
                    if let Some(scale) =
                        evaluate_profit_scaling(&act.position, mark_mid, spot, &cfg.risk)
                    {
                        let qty = scale.contracts_to_close;
                        let scale_exec_px =
                            if act.position.entry_structure == EntryStructure::CreditSpread {
                                let sp_w = act
                                    .position
                                    .short_strike
                                    .map(|sk| (sk - act.position.long_strike).abs())
                                    .unwrap_or(5.0);
                                sp_w.min(0.01_f64.max(py_round_4(mark_bid)))
                            } else {
                                mark_bid
                            };
                        if qty > 0 {
                            let mult = cfg.risk.contract_multiplier as f64;
                            let legs_mult: i64 = if act.position.short_strike.is_some() {
                                2
                            } else {
                                1
                            };
                            act.realized_cash_usd += (qty as f64) * scale_exec_px * mult;
                            act.total_commission_usd +=
                                ((qty * legs_mult) as f64) * cfg.risk.commission_per_contract;
                            act.weighted_exit_num += (qty as f64) * scale_exec_px;
                            act.weighted_exit_den += qty;
                            act.position.remaining_contracts -= qty;
                            act.tranche_events.push(scale.tranche);
                        } else if scale.tranche == "T1" && scale.move_stop_to_breakeven {
                            act.tranche_events.push("T1_BE");
                        }
                        if scale.tranche == "T1" {
                            act.position.t1_done = true;
                            act.time_to_t1_minutes = Some(
                                crate::short_dte_exec::rth_minutes_between(
                                    act.position.entry_ts_ns,
                                    bar_close_ns,
                                ),
                            );
                        } else {
                            act.position.t2_done = true;
                        }
                        if scale.move_stop_to_breakeven {
                            act.position.breakeven_stop_active = true;
                        }

                        if act.position.remaining_contracts <= 0 {
                            let vix_exit = vix_close.unwrap_or(act.vix_entry);
                            let (t_rec, tel_rec) = finalize_position(
                                act,
                                bar_close_ns,
                                scale_exec_px,
                                spot,
                                mark_iv,
                                vix_exit,
                                "TARGET_COMPLETE",
                                false,
                                &cfg.risk,
                                &mut risk_tracker,
                            );
                            current_equity += t_rec.net_pnl;
                            accepted_trades.push(t_rec);
                            telemetry_records.push(tel_rec);
                            closed_bar = true;
                        }
                    }

                    if !closed_bar {
                        // Post-close 1-contract ratchet arming (strictly on prior 5m bar close).
                        let arm_pct = if act.position.direction == TradeDirection::Call {
                            cfg.risk
                                .call_single_contract_ratchet_arm_pct
                                .or(cfg.risk.single_contract_ratchet_arm_pct)
                        } else {
                            cfg.risk.single_contract_ratchet_arm_pct
                        };
                        let act_is_multiday_debit =
                            act.position.entry_structure == EntryStructure::DebitSpread
                                && act.position.dte_trading_at_entry
                                    >= cfg.risk.multiday_spread_min_trading_dte;
                        if act.position.entry_structure != EntryStructure::CreditSpread
                            && !(act_is_multiday_debit
                                && cfg.risk.disable_ratchet_on_multiday_spreads)
                            && act.position.initial_contracts == 1
                            && !act.position.profit_ratchet_active
                            && arm_pct.is_some_and(|a| act.position.mfe_pct >= a)
                        {
                            act.position.profit_ratchet_active = true;
                        }

                        // Optional Free-Spread Runner Lock on remaining single-leg runner.
                        let can_try_lock = !act.position.runner_lock_active
                            && act.position.short_strike.is_none()
                            && act.position.remaining_contracts >= 1
                            && act.position.entry_fill_price > 0.0
                            && ((mark_mid - act.position.entry_fill_price)
                                / act.position.entry_fill_price)
                                >= if act.position.direction == TradeDirection::Put {
                                    cfg.risk.runner_lock_put_gain_pct
                                } else {
                                    cfg.risk.runner_lock_call_gain_pct
                                };
                        if can_try_lock {
                            if let Some((short_strike, short_bid, short_iv)) = chain
                                .find_runner_lock_short(
                                    bar_close_ns,
                                    spot,
                                    causal_iv,
                                    &act.position,
                                    cfg,
                                )?
                            {
                                let cts = act.position.remaining_contracts;
                                act.position.runner_lock_active = true;
                                act.position.short_strike = Some(short_strike);
                                act.position.locked_short_credit_per_share = short_bid;
                                if short_iv.is_finite() && short_iv > 0.0 {
                                    act.last_valid_short_iv = short_iv;
                                }
                                act.locked_short_credit += short_bid
                                    * (cts as f64)
                                    * (cfg.risk.contract_multiplier as f64);
                                act.total_commission_usd +=
                                    (cts as f64) * cfg.risk.commission_per_contract;
                                act.tranche_events.push("RUNNER_LOCK");
                            }
                        }
                    }
                }
            }
            if closed_bar {
                active_positions.remove(act_pos);
            }
            continue;
        }

        // 2. Evaluate new signals if no position currently open for this symbol.
        let primary_ret_nbar = same_session_nbar_return(
            &raw5.closes[..sf.end_5m],
            &sf.date_ords,
            &sf.is_rth,
            row_idx,
            bar_date_ord,
            lb_imp,
            Some(sym_today_open[sym_idx]),
        );

        let mut paired_spot: Option<f64> = None;
        let mut paired_vwap: Option<f64> = None;
        let mut paired_pdl: Option<f64> = None;
        let mut paired_ret_nbar: Option<f64> = None;
        let mut paired_session_open: Option<f64> = None;
        if let Some(&p_sym_idx) = fb.sym_to_idx.get(paired_sym_name) {
            let p_sf = &fb.syms[p_sym_idx];
            let p_raw5 = &universe.symbols_5m[paired_sym_name];
            let p_pos = p_raw5.ts_ns[..p_sf.end_5m].partition_point(|&t| t < bar_close_ns);
            if p_pos > 0 {
                let p_idx = p_pos - 1;
                let p_inv_cur = p_sf.liq_by_ord.get(&bar_date_ord);
                if p_sf.date_ords[p_idx] == bar_date_ord && p_sf.is_rth[p_idx] != 0 {
                    let p_sp = p_raw5.closes[p_idx];
                    if p_sp.is_finite() {
                        paired_spot = Some(p_sp);
                    }
                    let p_vw = p_sf.vwap[p_idx];
                    if p_vw.is_finite() {
                        paired_vwap = Some(p_vw);
                    }
                    paired_session_open = p_inv_cur.and_then(|_| {
                        // Look up first RTH bar open for paired symbol on bar_date_ord if needed.
                        let mut first_o: Option<f64> = None;
                        let lo_s = p_sf.date_ords.partition_point(|&d| d < bar_date_ord);
                        for k in lo_s..p_sf.end_5m {
                            if p_sf.date_ords[k] != bar_date_ord {
                                break;
                            }
                            if p_sf.is_rth[k] != 0 {
                                first_o = Some(p_raw5.opens[k]);
                                break;
                            }
                        }
                        first_o
                    });
                }
                let p_sess_open_for_ret = p_inv_cur.and_then(|_| {
                    paired_session_open.or_else(|| {
                        let lo_s = p_sf.date_ords.partition_point(|&d| d < bar_date_ord);
                        for k in lo_s..p_sf.end_5m {
                            if p_sf.date_ords[k] != bar_date_ord {
                                break;
                            }
                            if p_sf.is_rth[k] != 0 {
                                return Some(p_raw5.opens[k]);
                            }
                        }
                        None
                    })
                });
                paired_ret_nbar = same_session_nbar_return(
                    &p_raw5.closes[..p_sf.end_5m],
                    &p_sf.date_ords,
                    &p_sf.is_rth,
                    p_idx,
                    bar_date_ord,
                    lb_imp,
                    p_sess_open_for_ret,
                );
            }
            paired_pdl = p_sf.liq_by_ord.get(&bar_date_ord).and_then(|inv| inv.pdl);
        }

        let mut breadth_close: Option<f64> = None;
        let mut breadth_vwap: Option<f64> = None;
        let mut breadth_ret_nbar: Option<f64> = None;
        let mut breadth_sess_open: Option<f64> = None;
        if let Some(br) = &universe.breadth_5m {
            if fb.breadth_end > 0 {
                let b_pos = br.ts_ns[..fb.breadth_end].partition_point(|&t| t < bar_close_ns);
                if b_pos > 0 {
                    let b_idx = b_pos - 1;
                    if br.date_ords[b_idx] == bar_date_ord && fb.breadth_is_rth[b_idx] != 0 {
                        let b_cl = br.closes[b_idx];
                        if b_cl.is_finite() {
                            breadth_close = Some(b_cl);
                            breadth_sess_open = fb.breadth_session_open.get(&bar_date_ord).copied();
                        }
                        let b_vw = fb.breadth_vwap[b_idx];
                        if b_vw.is_finite() {
                            breadth_vwap = Some(b_vw);
                        }
                        breadth_ret_nbar = same_session_nbar_return(
                            &br.closes[..fb.breadth_end],
                            &br.date_ords[..fb.breadth_end],
                            &fb.breadth_is_rth,
                            b_idx,
                            bar_date_ord,
                            lb_imp,
                            fb.breadth_session_open.get(&bar_date_ord).copied(),
                        );
                    }
                }
            }
        }

        let liq_inv = sf
            .liq_by_ord
            .get(&bar_date_ord)
            .ok_or_else(|| format!("Missing session liquidity invariant for {sym_name}"))?;
        let close_et = utc_ns_to_et(bar_close_ns);
        let close_sec = (close_et.hour * 3600 + close_et.minute * 60 + close_et.second) as i32;
        let orb_unlocked = close_sec >= ORB_END_SEC;
        let _ib_unlocked = close_sec >= IB_END_SEC;

        let prior_vp = if let Some(cached) = prior_vp_cache.get(&(sym_idx, bar_date_ord)) {
            cached
        } else {
            let p_pos = sf.vp_dates.partition_point(|&d| d < bar_date_ord);
            let snap = if p_pos > 0 {
                let (s_lo, s_hi) = sf.vp_bounds[p_pos - 1];
                vp_snap_from_tuple(compute_volume_profile_slice_inner(
                    &sf.vp_highs[s_lo..s_hi],
                    &sf.vp_lows[s_lo..s_hi],
                    &sf.vp_closes[s_lo..s_hi],
                    &sf.vp_vols[s_lo..s_hi],
                    l3.vp_bucket_size,
                    l3.vp_value_area_pct,
                    l3.vp_hvn_std_mult,
                    l3.vp_lvn_std_mult,
                    l3.vp_lvn_percentile,
                    l3.vp_use_proportional_distribution,
                )?)
            } else {
                VolumeProfileSnap::empty()
            };
            prior_vp_cache.entry((sym_idx, bar_date_ord)).or_insert(snap)
        };

        let prev_idx = row_idx.saturating_sub(1);
        let raw_rvol = sf.rvol[row_idx];
        let rvol_val = if cfg.layer2.strict_rvol_warmup {
            raw_rvol
        } else if !raw_rvol.is_nan() {
            raw_rvol
        } else {
            1.0
        };
        let av_b = sf.avwap_b[row_idx];
        let av_c = sf.avwap_c[row_idx];
        let climax_low_b_px = match &sf.climax_low_b_arr {
            Some(arr) => {
                let v = arr[row_idx];
                if v.is_finite() { Some(v) } else { None }
            }
            None => Some(sf.anchors.climax_low_b.price),
        };
        let (upper_hvn_edge, primary_reclaim_pivot, paired_reclaim_pivot) =
            if cfg.layer2.wire_profile_and_reclaim_context {
                let uh = prior_vp
                    .hvns
                    .iter()
                    .copied()
                    .filter(|&h| h > spot)
                    .fold(f64::INFINITY, f64::min);
                (
                    if uh.is_finite() { Some(uh) } else { None },
                    liq_inv.pdl,
                    paired_pdl,
                )
            } else {
                (None, None, None)
            };

        let opt_fin = |v: f64| if v.is_finite() { Some(v) } else { None };
        let ctx = RustClosedBarContext {
            sym_idx,
            session_ord: bar_date_ord,
            bar_ts_ns: bar_close_ns,
            bar_timeframe_minutes: 5,
            is_closed_bar: true,
            open_5m: bar_open,
            high_5m: bar_high,
            low_5m: bar_low,
            close_5m: spot,
            prev_open_5m: raw5.opens[prev_idx],
            prev_high_5m: raw5.highs[prev_idx],
            prev_low_5m: raw5.lows[prev_idx],
            prev_close_5m: raw5.closes[prev_idx],
            rvol_5m: rvol_val,
            intraday_vwap: sf.vwap[row_idx],
            vwap_plus2: sf.vwap_p2[row_idx],
            vwap_minus2: sf.vwap_m2[row_idx],
            pdh: liq_inv.pdh,
            pdl: liq_inv.pdl,
            onh: liq_inv.onh,
            onl: liq_inv.onl,
            orh_15: if orb_unlocked { liq_inv.orh_15 } else { None },
            orl_15: if orb_unlocked { liq_inv.orl_15 } else { None },
            or_mid: if orb_unlocked { liq_inv.or_mid } else { None },
            avwap_climax_low_b: if !av_b.is_nan() { Some(av_b) } else { None },
            avwap_lower_high_c: if !av_c.is_nan() { Some(av_c) } else { None },
            climax_low_b_price: climax_low_b_px,
            upper_hvn_edge,
            paired_spot,
            paired_vwap,
            paired_reclaim_pivot,
            primary_reclaim_pivot,
            vix_close,
            vix_vwap,
            vix_rising_2bars: vix_rising,
            tick_close,
            tick_3bar_avg: tick_3bar,
            primary_ret_nbar,
            paired_ret_nbar,
            breadth_close,
            breadth_vwap,
            breadth_ret_nbar,
            primary_session_open: Some(sym_today_open[sym_idx]),
            paired_session_open,
            breadth_session_open: breadth_sess_open,
            spread_ratio_5m: opt_fin(sf.vpa_spread_ratio[row_idx]),
            clv_5m: opt_fin(sf.vpa_clv[row_idx]),
            upper_wick_ratio_5m: opt_fin(sf.vpa_upper_wick[row_idx]),
            lower_wick_ratio_5m: opt_fin(sf.vpa_lower_wick[row_idx]),
            prev_rvol_5m: opt_fin(sf.vpa_prev_rvol[row_idx]),
        };

        setup_sm.evaluate_bar(&cfg.layer2, call_breadth_mode, &ctx, &mut sig_buf);
        if sig_buf.is_empty() {
            if is_last_bar_of_session {
                record_session_close_iv(
                    sym_idx,
                    sym_name,
                    bar_close_ns,
                    spot,
                    causal_iv,
                    &mut session_last_atm_iv,
                )?;
            }
            continue;
        }

        // Layer 1 GEX & Expected Move.
        let need_iv_term = cfg.layer1.positive_gex_min_iv_term_ratio.is_some()
            || cfg.layer1.min_put_iv_term_ratio.is_some();
        let gex_state = chain.compute_gex(bar_close_ns, spot, causal_iv, vix_close, cfg)?;
        let iv_term_ratio = if need_iv_term {
            chain.compute_iv_term_ratio(bar_close_ns, spot, causal_iv)?
        } else {
            None
        };
        let (has_em_contracts, em_iv, straddle_1d) =
            chain.extract_em_inputs(bar_close_ns, spot, causal_iv)?;
        let prior_close = sf
            .prior_close_by_ord
            .get(&bar_date_ord)
            .copied()
            .unwrap_or(spot);
        if em_iv.is_finite()
            && em_iv > 0.0
            && (has_em_contracts || session_last_atm_iv[sym_idx].is_none())
        {
            session_last_atm_iv[sym_idx] = Some(em_iv);
        }

        let entry_iv_rank: Option<f64> = {
            let hist = &prior_session_atm_ivs[sym_idx];
            if hist.len() >= l3.iv_rank_min_periods as usize && em_iv.is_finite() && em_iv > 0.0 {
                let lb = l3.iv_rank_lookback_sessions as usize;
                let win = &hist[hist.len().saturating_sub(lb)..];
                let iv_lo = win.iter().copied().fold(f64::INFINITY, f64::min);
                let iv_hi = win.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if iv_hi > iv_lo + 1e-12 {
                    Some((100.0 * (em_iv - iv_lo) / (iv_hi - iv_lo)).clamp(0.0, 100.0))
                } else if em_iv > iv_hi + 1e-12 {
                    Some(100.0)
                } else if em_iv < iv_lo - 1e-12 {
                    Some(0.0)
                } else {
                    Some(50.0)
                }
            } else {
                None
            }
        };

        let em_1d = compute_expected_move_1d(
            prior_close,
            em_iv,
            straddle_1d,
            cfg.layer1.straddle_em_factor,
        );

        let comp_vp = if let Some(lb) = vp_comp_lb {
            let vp_key = (sym_idx, bar_date_ord);
            if !prior_comp_vp_cache.contains_key(&vp_key) {
                let mut merged_prior = RustIncrementalVolumeProfile::new_inner(
                    l3.vp_bucket_size,
                    l3.vp_value_area_pct,
                    l3.vp_hvn_std_mult,
                    l3.vp_lvn_std_mult,
                    l3.vp_lvn_percentile,
                    l3.vp_use_proportional_distribution,
                )?;
                let prior_end_pos = sf.vp_dates.partition_point(|&d| d < bar_date_ord);
                let mut cand_pos: Vec<usize> = (0..prior_end_pos).collect();
                if !rvol_epoch_ords.is_empty() && !cand_pos.is_empty() {
                    let cur_epoch = rvol_epoch_ords.partition_point(|&r| r <= bar_date_ord);
                    let ep_pos: Vec<usize> = cand_pos
                        .iter()
                        .copied()
                        .filter(|&p| {
                            rvol_epoch_ords.partition_point(|&r| r <= sf.vp_dates[p]) == cur_epoch
                        })
                        .collect();
                    if !ep_pos.is_empty() {
                        cand_pos = ep_pos;
                    }
                }
                let start_sel = cand_pos.len().saturating_sub(lb as usize);
                for &p in &cand_pos[start_sel..] {
                    let p_d = sf.vp_dates[p];
                    let sp_key = (sym_idx, p_d);
                    let p_prof = if let Some(existing) = vp_session_profiles.get(&sp_key) {
                        existing
                    } else {
                        let mut fresh = RustIncrementalVolumeProfile::new_inner(
                            l3.vp_bucket_size,
                            l3.vp_value_area_pct,
                            l3.vp_hvn_std_mult,
                            l3.vp_lvn_std_mult,
                            l3.vp_lvn_percentile,
                            l3.vp_use_proportional_distribution,
                        )?;
                        let (s_lo, s_hi) = sf.vp_bounds[p];
                        fresh.add_bars_slice_inner(
                            &sf.vp_highs[s_lo..s_hi],
                            &sf.vp_lows[s_lo..s_hi],
                            &sf.vp_closes[s_lo..s_hi],
                            &sf.vp_vols[s_lo..s_hi],
                        )?;
                        vp_session_profiles.entry(sp_key).or_insert(fresh)
                    };
                    merged_prior.merge_from_inner(p_prof)?;
                }
                prior_comp_vp_cache.insert(vp_key, merged_prior);
            }
            let mut merged_now = prior_comp_vp_cache[&vp_key].clone();
            if let Some(today_prof) = sym_today_vp[sym_idx].as_ref() {
                merged_now.merge_from_inner(today_prof)?;
            }
            vp_snap_from_tuple(merged_now.snapshot_inner()?)
        } else {
            vp_snap_from_tuple(sym_comp_vp[sym_idx].snapshot_inner()?)
        };

        let eighty_sig = if prior_vp.vah > prior_vp.val {
            evaluate_80_percent_rule(
                prior_vp.val,
                prior_vp.vah,
                sym_today_open[sym_idx],
                &sym_closed_30m[sym_idx],
            )
        } else {
            None
        };

        let sess_str = format_date_iso(bar_date_ord);
        let is_pos_gex =
            gex_state.regime == "POSITIVE_GEX" || gex_state.regime == "POSITIVE_GEX_PROXY";

        for sig in sig_buf.iter().copied() {
            let eff_min_vix = if sig.direction == TradeDirection::Call {
                cfg.layer1.min_vix_entry_call.or(cfg.layer1.min_vix_entry)
            } else {
                cfg.layer1.min_vix_entry
            };
            let mut l1_reject: Option<&str> = None;
            if cfg.layer1.block_positive_gex_entries && is_pos_gex {
                l1_reject = Some("POSITIVE_GEX_BLOCKED");
            } else if eff_min_vix.is_some_and(|m| vix_close.is_none_or(|v| !v.is_finite() || v < m))
            {
                l1_reject = Some("VIX_BELOW_MIN");
            } else if cfg
                .layer1
                .max_vix_entry
                .is_some_and(|m| vix_close.is_none_or(|v| !v.is_finite() || v > m))
            {
                l1_reject = Some("VIX_ABOVE_MAX");
            } else if cfg.layer1.require_positive_gex_pin_alignment
                && is_pos_gex
                && !(sig.direction == TradeDirection::Call
                    && eff_daily_bias == "BULLISH"
                    && cfg.layer1.exempt_bull_trend_calls_from_positive_gex)
            {
                let pin_center = gex_state.intraday_max_pain.or(gex_state.gamma_flip);
                if let Some(pc) = pin_center {
                    if pc.is_finite() {
                        let db = cfg.layer1.pin_alignment_deadband_dollars;
                        let against_pin = (sig.direction == TradeDirection::Put && spot < pc - db)
                            || (sig.direction == TradeDirection::Call && spot > pc + db);
                        if against_pin {
                            l1_reject = Some("POSITIVE_GEX_AGAINST_PIN");
                        }
                    }
                }
            }
            if l1_reject.is_none()
                && is_pos_gex
                && cfg
                    .layer1
                    .positive_gex_min_iv_term_ratio
                    .is_some_and(|m| iv_term_ratio.is_none_or(|r| !r.is_finite() || r < m))
            {
                l1_reject = Some("POSITIVE_GEX_IV_TERM_BELOW_MIN");
            }
            if l1_reject.is_none()
                && sig.direction == TradeDirection::Put
                && cfg
                    .layer1
                    .min_put_iv_term_ratio
                    .is_some_and(|m| iv_term_ratio.is_none_or(|r| !r.is_finite() || r < m))
            {
                l1_reject = Some("PUT_IV_TERM_BELOW_MIN");
            }
            if l1_reject.is_none()
                && sig.direction == TradeDirection::Put
                && cfg
                    .layer1
                    .min_atm_iv_entry_put
                    .is_some_and(|m| !em_iv.is_finite() || em_iv < m)
            {
                l1_reject = Some("ATM_IV_BELOW_MIN_PUT");
            }
            let bull_put_vix_blocked = cfg
                .layer1
                .bull_trend_put_min_vix
                .is_none_or(|m| vix_close.is_none_or(|v| !v.is_finite() || v < m));
            if l1_reject.is_none()
                && sig.setup_type == SetupType::PutSetupA
                && cfg.layer1.block_put_setup_a_in_bull_trend
                && eff_daily_bias == "BULLISH"
                && bull_put_vix_blocked
            {
                l1_reject = Some("BULL_TREND_PUT_SETUP_A_BLOCKED");
            }
            if l1_reject.is_none()
                && sig.setup_type == SetupType::PutSetupB
                && cfg.layer1.block_put_setup_b_in_bull_trend
                && eff_daily_bias == "BULLISH"
                && bull_put_vix_blocked
            {
                l1_reject = Some("BULL_TREND_PUT_SETUP_B_BLOCKED");
            }
            if l1_reject.is_none()
                && sig.direction == TradeDirection::Call
                && cfg.layer1.require_bull_trend_for_calls
                && eff_daily_bias != "BULLISH"
            {
                l1_reject = Some("NON_BULL_TREND_CALL_BLOCKED");
            }
            if l1_reject.is_none()
                && sig.direction == TradeDirection::Call
                && cfg.layer1.block_calls_in_bear_trend
                && eff_daily_bias == "BEARISH"
            {
                l1_reject = Some("BEAR_TREND_CALL_BLOCKED");
            }
            if let Some(reason) = l1_reject {
                rejected_trades.push(make_rejection(
                    sym_name,
                    sig.direction,
                    &sess_str,
                    bar_close_ns,
                    sig.rvol_5m,
                    reason.to_string(),
                ));
                continue;
            }

            let mut macro_lvls: Vec<f64> = Vec::with_capacity(3);
            if let Some(cb) = climax_low_b_px {
                macro_lvls.push(cb);
            }
            if let Some(pdl) = liq_inv.pdl {
                macro_lvls.push(pdl);
            }
            if let Some(pdh) = liq_inv.pdh {
                macro_lvls.push(pdh);
            }

            let mut struct_lvls: Vec<f64> = Vec::with_capacity(comp_vp.lvns.len() + 4);
            struct_lvls.extend_from_slice(&comp_vp.lvns);
            struct_lvls.push(ctx.intraday_vwap);
            struct_lvls.push(prior_close + em_1d);
            struct_lvls.push(prior_close - em_1d);
            if let Some(ab) = ctx.avwap_climax_low_b {
                struct_lvls.push(ab);
            }

            let fib_flag = compute_fib_confluence(
                &[spot],
                &sf.anchors,
                &struct_lvls,
                cfg.optional_fib_tiebreaker_enabled,
                &l3.fib_ratios,
                l3.fib_confluence_tolerance_pct,
            );

            let Some(ladder) = build_target_ladder(
                sig.direction,
                spot,
                em_1d,
                prior_vp,
                &comp_vp,
                Some(&gex_state),
                eighty_sig,
                &macro_lvls,
                fib_flag,
                l3,
            ) else {
                continue;
            };
            if ladder.driver_tag == "INSIDE_HVN" && !cfg.shadow_mode_log_inside_hvn {
                continue;
            }
            if sig.direction == TradeDirection::Put
                && l3.require_put_gex_wall_magnet
                && !ladder.has_gex_wall_magnet
            {
                rejected_trades.push(make_rejection(
                    sym_name,
                    sig.direction,
                    &sess_str,
                    bar_close_ns,
                    sig.rvol_5m,
                    "NO_GEX_WALL_MAGNET".to_string(),
                ));
                continue;
            }

            let (sel, max_hold_minutes) = chain.select_contract(
                sym_name,
                bar_close_ns,
                spot,
                causal_iv,
                sig.direction,
                &cal_gate,
                vix_close,
                entry_iv_rank,
                em_iv,
                ladder.t2,
                cfg,
            )?;
            if !sel.accepted {
                rejected_trades.push(make_rejection(
                    sym_name,
                    sig.direction,
                    &sess_str,
                    bar_close_ns,
                    sig.rvol_5m,
                    sel.reject_reason,
                ));
                continue;
            }

            let entry_structure = EntryStructure::from_str(&sel.structure);
            let max_cs_pct = l3.max_implied_chart_stop_pct;
            let unit_risk_per_share =
                sel.max_risk_per_contract_usd / (cfg.risk.contract_multiplier as f64);
            let skip_cs_geom = (entry_structure == EntryStructure::CreditSpread
                && cfg.risk.credit_spread_chart_stop_mode != "INTRADAY_5M")
                || (entry_structure == EntryStructure::DebitSpread
                    && cfg.risk.disable_5m_chart_stop_on_multiday_debit_spreads
                    && sel.dte_trading_sessions >= cfg.risk.multiday_spread_min_trading_dte);
            if let Some(mcs) = max_cs_pct {
                if !skip_cs_geom
                    && (!sel.is_spread_substitution || l3.apply_chart_stop_geometry_to_spreads)
                    && unit_risk_per_share > 0.0
                    && sel.entry_delta.is_finite()
                {
                    let chart_dist = if sig.direction == TradeDirection::Put {
                        0.0_f64.max(sig.chart_invalidation_level - spot)
                    } else {
                        0.0_f64.max(spot - sig.chart_invalidation_level)
                    };
                    let implied_cs_pct =
                        (chart_dist * sel.entry_delta.abs()) / unit_risk_per_share;
                    if implied_cs_pct > mcs {
                        rejected_trades.push(make_rejection(
                            sym_name,
                            sig.direction,
                            &sess_str,
                            bar_close_ns,
                            sig.rvol_5m,
                            "CHART_STOP_GEOMETRY_TOO_WIDE".to_string(),
                        ));
                        continue;
                    }
                }
            }

            let is_a_plus = (ladder.driver_tag == "AVWAP_LIQ_LVN"
                || ladder.driver_tag == "AVWAP_LIQ_LVN_WALL_MAGNET")
                && ladder.traverses_lvn;
            let t_gate = evaluate_time_gate(
                bar_close_ns,
                sel.dte_trading_sessions,
                is_a_plus,
                ladder.has_gex_wall_magnet,
                Some(&cal_gate),
                cfg,
            );
            if !t_gate.entries_allowed {
                rejected_trades.push(make_rejection(
                    sym_name,
                    sig.direction,
                    &sess_str,
                    bar_close_ns,
                    sig.rvol_5m,
                    t_gate.reason,
                ));
                continue;
            }

            let (cb_ok, cb_reason) = risk_tracker.can_open_trade(sig.direction);
            if !cb_ok {
                rejected_trades.push(make_rejection(
                    sym_name,
                    sig.direction,
                    &sess_str,
                    bar_close_ns,
                    sig.rvol_5m,
                    cb_reason,
                ));
                continue;
            }

            if let Some(max_same_dir) = cfg.risk.max_concurrent_same_direction {
                let same_dir_cnt = active_positions
                    .iter()
                    .filter(|(_, a)| a.position.direction == sig.direction)
                    .count() as i32;
                if same_dir_cnt >= max_same_dir {
                    rejected_trades.push(make_rejection(
                        sym_name,
                        sig.direction,
                        &sess_str,
                        bar_close_ns,
                        sig.rvol_5m,
                        "MAX_CONCURRENT_SAME_DIRECTION".to_string(),
                    ));
                    continue;
                }
            }

            // Anti-chase guard on next 1m bar strictly within timeout window.
            if let Some(raw1) = universe.symbols_1m.get(sym_name) {
                let timeout_ns =
                    bar_close_ns + (cfg.risk.anti_chase_timeout_seconds as i64) * NS_PER_SEC;
                let ts1 = &raw1.ts_ns[..sf.end_1m];
                let a_lo = ts1.partition_point(|&t| t < bar_close_ns);
                let a_hi = ts1.partition_point(|&t| t < timeout_ns);
                let (cancel, cancel_reason) = if a_lo >= a_hi {
                    (true, anti_chase_no_bar_reason(cfg.risk.anti_chase_timeout_seconds))
                } else {
                    let b1_close_ns = ts1[a_lo] + ONE_MIN_NS;
                    let elapsed_sec = ((b1_close_ns - bar_close_ns) as f64) / 1_000_000_000.0;
                    check_anti_chase_cancel(
                        sig.signal_close,
                        raw1.highs[a_lo],
                        raw1.lows[a_lo],
                        elapsed_sec,
                        &cfg.risk,
                    )
                };
                if cancel {
                    rejected_trades.push(make_rejection(
                        sym_name,
                        sig.direction,
                        &sess_str,
                        bar_close_ns,
                        sig.rvol_5m,
                        cancel_reason,
                    ));
                    continue;
                }
            }

            let sizing = compute_asymmetric_position_size(
                current_equity,
                sig.direction,
                &gex_state.regime,
                sel.entry_limit_price,
                cfg,
                ladder.has_gex_wall_magnet,
                eff_daily_bias,
                Some(sel.max_risk_per_contract_usd),
                entry_structure,
            );
            if !sizing.accepted {
                rejected_trades.push(make_rejection(
                    sym_name,
                    sig.direction,
                    &sess_str,
                    bar_close_ns,
                    sig.rvol_5m,
                    sizing.reason,
                ));
                continue;
            }

            trade_seq += 1;
            let trade_id = format!(
                "{:04}{:02}{:02}-{sym_name}-{trade_seq:03}",
                close_et.year, close_et.month, close_et.day
            );
            let pos_is_call = if entry_structure == EntryStructure::CreditSpread {
                false
            } else {
                sig.direction == TradeDirection::Call
            };
            let exec_sym = resolve_execution_symbol(
                sym_name,
                &cfg.execution_vehicle,
                cfg.account_equity,
                l3.large_account_spx_threshold,
            );
            let pos = OpenPosition {
                trade_id,
                symbol: sym_name.to_string(),
                vehicle: exec_sym,
                direction: sig.direction,
                entry_ts_ns: bar_close_ns,
                entry_date_ord: close_et.date_ord,
                dte_at_entry: sel.dte_calendar,
                is_call: pos_is_call,
                long_strike: sel.long_strike,
                short_strike: sel.short_strike,
                exp_ord: sel.exp_ord,
                entry_fill_price: sel.entry_limit_price,
                initial_contracts: sizing.contracts,
                remaining_contracts: sizing.contracts,
                chart_invalidation_level: sig.chart_invalidation_level,
                t1_price: ladder.t1,
                t2_price: ladder.t2,
                max_hold_minutes,
                dte_trading_at_entry: sel.dte_trading_sessions,
                entry_structure,
                t1_done: false,
                t2_done: false,
                breakeven_stop_active: false,
                profit_ratchet_active: false,
                runner_lock_active: false,
                locked_short_credit_per_share: 0.0,
                mfe_pct: 0.0,
                mae_pct: 0.0,
            };
            let legs_mult: i64 = if sel.short_strike.is_some() { 2 } else { 1 };
            let entry_comm =
                ((sizing.contracts * legs_mult) as f64) * cfg.risk.commission_per_contract;
            let (init_long_iv, init_short_iv, init_hs) =
                chain.initial_leg_iv_and_hs(&sel, entry_structure, causal_iv);
            let act = ActiveExecutionState {
                position: pos,
                signal: sig,
                ladder,
                gex_regime: gex_state.regime.clone(),
                vix_entry: vix_close.unwrap_or(20.0),
                tick_at_entry: tick_close.unwrap_or(0.0),
                em_1d_dollars: em_1d,
                entry_iv: sel.entry_iv,
                entry_delta: sel.entry_delta,
                risk_budget_usd: sizing.max_debit_usd,
                spot_entry: spot,
                total_commission_usd: entry_comm,
                realized_cash_usd: 0.0,
                locked_short_credit: 0.0,
                weighted_exit_num: 0.0,
                weighted_exit_den: 0,
                tranche_events: Vec::new(),
                time_to_t1_minutes: None,
                last_valid_iv: init_long_iv,
                last_valid_short_iv: init_short_iv,
                last_valid_iv_date_ord: close_et.date_ord,
                last_valid_half_spread: init_hs,
                max_risk_per_contract_usd: sel.max_risk_per_contract_usd,
            };
            active_positions.push((sym_idx, act));
            peak_concurrent = peak_concurrent.max(active_positions.len());
            setup_sm.mark_signal_accepted(&sig, bar_date_ord);
            break;
        }
    }

    // Flatten any open positions remaining at the end of replay in insertion order.
    for (sym_idx, mut act) in active_positions {
        let sf = &fb.syms[sym_idx];
        let sym_name = sf.sym_name.as_str();
        let raw5 = &universe.symbols_5m[sym_name];
        let end_row = (0..sf.end_5m)
            .rev()
            .find(|&i| sf.is_rth[i] != 0)
            .unwrap_or(sf.end_5m - 1);
        let last_ns = raw5.ts_ns[end_row] + FIVE_MIN_NS;
        let last_et = utc_ns_to_et(last_ns);
        let last_spot = raw5.closes[end_row];
        let sess_ord = sf.date_ords[end_row];
        let causal_iv = sf
            .hv_by_ord
            .get(&sess_ord)
            .copied()
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(0.25);
        let (exit_px, exit_iv, end_reason) =
            if is_position_expired(&act.position, last_ns, last_et.date_ord) {
                (
                    compute_expiration_intrinsic(&act.position, last_spot),
                    0.0,
                    "EXPIRATION_SETTLEMENT",
                )
            } else {
                let chain = resolve_chain_for_symbol(universe, sym_name, cfg);
                let mark =
                    chain.mark_position(last_ns, &act.position, last_spot, causal_iv, &act, cfg)?;
                (mark.1, mark.2, "END_OF_BACKTEST")
            };
        let vix_exit = act.vix_entry;
        let (t_rec, tel_rec) = finalize_position(
            &mut act,
            last_ns,
            exit_px,
            last_spot,
            exit_iv,
            vix_exit,
            end_reason,
            false,
            &cfg.risk,
            &mut risk_tracker,
        );
        accepted_trades.push(t_rec);
        telemetry_records.push(tel_rec);
    }

    // Build daily equity curve across sorted session_date_ords.
    let mut pnl_by_ord: BTreeMap<i32, f64> = BTreeMap::new();
    for t in &accepted_trades {
        *pnl_by_ord.entry(t.exit_session_ord).or_insert(0.0) += t.net_pnl;
    }
    let mut daily_equity: Vec<(i32, f64)> = Vec::with_capacity(session_ords_set.len());
    let mut cum_pnl = 0.0_f64;
    for &d_ord in &session_ords_set {
        if let Some(&d_pnl) = pnl_by_ord.get(&d_ord) {
            cum_pnl += d_pnl;
        }
        daily_equity.push((d_ord, cfg.account_equity + cum_pnl));
    }

    Ok(SimulationResult {
        trades: accepted_trades,
        rejections: rejected_trades,
        telemetry: telemetry_records,
        daily_equity,
        session_date_ords: session_ords_set,
        peak_concurrent,
        vix_vwap_mode: fb.vix_vwap_mode.clone(),
    })
}

fn run_single_inner(
    universe: &RustShortDteUniverse,
    start_ord: Option<i32>,
    end_ord: Option<i32>,
    cfg: &ShortDteKernelConfig,
) -> Result<SimulationResult, String> {
    if let (Some(s), Some(e)) = (start_ord, end_ord) {
        if s > e {
            return Err(format!("start_date_ord ({s}) must be <= end_date_ord ({e})"));
        }
    }
    let fb = build_feature_bundle(universe, end_ord, cfg)?;
    run_simulation_with_bundle(universe, &fb, start_ord, cfg)
}

fn run_wfa_grid_inner(
    universe: &RustShortDteUniverse,
    quarters: &[(String, i32, i32)],
    configs: &[ShortDteKernelConfig],
    workers: usize,
) -> Result<Vec<(String, usize, SimulationResult)>, String> {
    if workers < 1 {
        return Err("workers must be >= 1".to_string());
    }
    if quarters.is_empty() || configs.is_empty() {
        return Ok(Vec::new());
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|e| format!("Failed to build Rayon thread pool (workers={workers}): {e}"))?;

    pool.install(|| -> Result<Vec<(String, usize, SimulationResult)>, String> {
        // Deduplicate (q_idx, feature_key) across all (quarter, candidate) pairs.
        let mut unique_specs: Vec<(usize, ShortDteFeatureKey, usize)> = Vec::new();
        let mut key_to_bundle_idx: HashMap<(usize, ShortDteFeatureKey), usize> = HashMap::new();
        let mut cell_bundle_idx: Vec<usize> = Vec::with_capacity(quarters.len() * configs.len());

        for (q_idx, _q) in quarters.iter().enumerate() {
            for (c_idx, cfg) in configs.iter().enumerate() {
                let fkey = cfg.feature_key();
                let b_idx = if let Some(&existing) = key_to_bundle_idx.get(&(q_idx, fkey.clone())) {
                    existing
                } else {
                    let ni = unique_specs.len();
                    key_to_bundle_idx.insert((q_idx, fkey.clone()), ni);
                    unique_specs.push((q_idx, fkey, c_idx));
                    ni
                };
                cell_bundle_idx.push(b_idx);
            }
        }

        // Precompute each unique (q_idx, feature_key) strictly truncated to quarter.end_ord.
        let bundles_res: Result<Vec<Arc<FeatureBundle>>, String> = unique_specs
            .par_iter()
            .map(|&(q_idx, _, rep_c_idx)| {
                let end_ord = quarters[q_idx].2;
                let fb = build_feature_bundle(universe, Some(end_ord), &configs[rep_c_idx])?;
                Ok(Arc::new(fb))
            })
            .collect();
        let bundles = bundles_res?;

        let n_cands = configs.len();
        let total_cells = quarters.len() * n_cands;
        let results: Result<Vec<(String, usize, SimulationResult)>, String> = (0..total_cells)
            .into_par_iter()
            .map(|flat_idx| {
                let q_idx = flat_idx / n_cands;
                let c_idx = flat_idx % n_cands;
                let (ref q_id, start_ord, _end_ord) = quarters[q_idx];
                let fb = &bundles[cell_bundle_idx[flat_idx]];
                let sim = run_simulation_with_bundle(universe, fb, Some(start_ord), &configs[c_idx])?;
                Ok((q_id.clone(), c_idx, sim))
            })
            .collect();
        results
    })
}

// -----------------------------------------------------------------------------
// PyO3 Exports
// -----------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (universe, start_date_ymd=None, end_date_ymd=None, config_json="{}"))]
pub fn run_short_dte_simulation_fast(
    py: Python<'_>,
    universe: &RustShortDteUniverse,
    start_date_ymd: Option<i32>,
    end_date_ymd: Option<i32>,
    config_json: &str,
) -> PyResult<SimulationOutputTuple> {
    let start_ord = match start_date_ymd {
        Some(v) => Some(parse_ymd_to_ord(v).map_err(PyValueError::new_err)?),
        None => None,
    };
    let end_ord = match end_date_ymd {
        Some(v) => Some(parse_ymd_to_ord(v).map_err(PyValueError::new_err)?),
        None => None,
    };
    if let (Some(s), Some(e)) = (start_ord, end_ord) {
        if s > e {
            return Err(PyValueError::new_err(format!(
                "start_date_ymd ({:?}) must be <= end_date_ymd ({:?})",
                start_date_ymd, end_date_ymd
            )));
        }
    }
    let cfg = ShortDteKernelConfig::from_json_str(config_json).map_err(PyValueError::new_err)?;
    let sim = py
        .allow_threads(|| run_single_inner(universe, start_ord, end_ord, &cfg))
        .map_err(PyRuntimeError::new_err)?;
    Ok(sim.into_py_tuple())
}

#[pyfunction]
#[pyo3(signature = (universe, quarters, candidate_configs_json, workers=None))]
pub fn run_short_dte_wfa_grid_fast(
    py: Python<'_>,
    universe: &RustShortDteUniverse,
    quarters: Vec<(String, i32, i32)>,
    candidate_configs_json: Vec<String>,
    workers: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<WfaCellOutputTuple>> {
    // Upfront strict validation BEFORE any empty early return.
    let validated_workers: usize = match workers {
        None => 1usize,
        Some(obj) => {
            if obj.is_instance_of::<pyo3::types::PyBool>() {
                return Err(PyValueError::new_err("workers must be an int >= 1"));
            }
            let w_i64: i64 = obj
                .extract()
                .map_err(|_| PyValueError::new_err("workers must be an int >= 1"))?;
            if w_i64 < 1 {
                return Err(PyValueError::new_err("workers must be an int >= 1"));
            }
            usize::try_from(w_i64)
                .map_err(|_| PyValueError::new_err("workers must be an int >= 1"))?
        }
    };
    let mut parsed_quarters: Vec<(String, i32, i32)> = Vec::with_capacity(quarters.len());
    for (q_id, s_ymd, e_ymd) in quarters {
        let q_trim = q_id.trim();
        if q_trim.is_empty() {
            return Err(PyValueError::new_err("quarter id must be non-empty"));
        }
        let s_ord = parse_ymd_to_ord(s_ymd).map_err(PyValueError::new_err)?;
        let e_ord = parse_ymd_to_ord(e_ymd).map_err(PyValueError::new_err)?;
        if s_ord > e_ord {
            return Err(PyValueError::new_err(format!(
                "Quarter '{q_trim}' has start_date_ymd ({s_ymd}) > end_date_ymd ({e_ymd})"
            )));
        }
        parsed_quarters.push((q_trim.to_string(), s_ord, e_ord));
    }
    let mut parsed_configs: Vec<ShortDteKernelConfig> =
        Vec::with_capacity(candidate_configs_json.len());
    for (idx, raw_json) in candidate_configs_json.iter().enumerate() {
        let cfg = ShortDteKernelConfig::from_json_str(raw_json).map_err(|e| {
            PyValueError::new_err(format!("Invalid candidate_configs_json[{idx}]: {e}"))
        })?;
        parsed_configs.push(cfg);
    }
    if parsed_quarters.is_empty() || parsed_configs.is_empty() {
        return Ok(Vec::new());
    }

    let raw_out = py
        .allow_threads(|| {
            run_wfa_grid_inner(universe, &parsed_quarters, &parsed_configs, validated_workers)
        })
        .map_err(PyRuntimeError::new_err)?;
    Ok(raw_out
        .into_iter()
        .map(|(q_id, c_idx, sim)| (q_id, c_idx, sim.into_py_tuple()))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calendar::et_civil_time_to_utc_ns;
    use crate::dte::{date_ord_from_civil, weekday_from_ord};

    fn build_synthetic_bars(
        start_y: i32,
        start_m: u32,
        start_d: u32,
        num_days: usize,
        base_px: f64,
        shock_from_day: Option<(usize, f64)>,
    ) -> RawOhlcvBars {
        let mut ts_ns = Vec::new();
        let mut date_ords = Vec::new();
        let mut opens = Vec::new();
        let mut highs = Vec::new();
        let mut lows = Vec::new();
        let mut closes = Vec::new();
        let mut volumes = Vec::new();

        let mut d_ord = date_ord_from_civil(start_y, start_m, start_d) as i32;
        let mut day_count = 0usize;
        while day_count < num_days {
            if weekday_from_ord(d_ord as i64) >= 5 {
                d_ord += 1;
                continue;
            }
            let (y, m, d) = crate::dte::civil_from_unix_days(
                d_ord as i64 - crate::dte::ORDINAL_EPOCH_OFFSET,
            );
            let mult = match shock_from_day {
                Some((s_day, s_mult)) if day_count >= s_day => s_mult,
                _ => 1.0,
            };
            for bar_i in 0..78u32 {
                let total_min = 9 * 60 + 30 + bar_i * 5;
                let hh = total_min / 60;
                let mm = total_min % 60;
                let t = et_civil_time_to_utc_ns(y, m, d, hh, mm, 0);
                let drift = ((day_count as f64) * 0.25) + ((bar_i as f64) - 30.0) * 0.03;
                let o = (base_px + drift) * mult;
                let wave = if bar_i % 2 == 0 { 0.35 } else { -0.35 };
                let c = (o + wave * mult).max(1.0);
                let h = o.max(c) + 0.25 * mult;
                let l = (o.min(c) - 0.25 * mult).max(0.5);
                let v = (10_000.0 + (bar_i as f64) * 200.0) * mult;
                ts_ns.push(t);
                date_ords.push(d_ord);
                opens.push(o);
                highs.push(h);
                lows.push(l);
                closes.push(c);
                volumes.push(v);
            }
            d_ord += 1;
            day_count += 1;
        }
        RawOhlcvBars {
            ts_ns,
            date_ords,
            opens,
            highs,
            lows,
            closes,
            volumes,
            has_volume_col: true,
        }
    }

    fn make_test_universe(shock_q2: bool) -> (RustShortDteUniverse, i32, i32, i32, i32) {
        let shock = if shock_q2 { Some((8, 10.0)) } else { None };
        let spy = build_synthetic_bars(2024, 6, 3, 11, 500.0, shock);
        let qqq = build_synthetic_bars(2024, 6, 3, 11, 450.0, shock);
        let vix = build_synthetic_bars(2024, 6, 3, 11, 18.0, shock);

        let unique_ords: Vec<i32> = {
            let mut u = spy.date_ords.clone();
            u.dedup();
            u
        };
        let q1_s = unique_ords[5];
        let q1_e = unique_ords[7];
        let q2_s = unique_ords[8];
        let q2_e = unique_ords[10];

        let mut s5 = BTreeMap::new();
        s5.insert("SPY".to_string(), spy);
        s5.insert("QQQ".to_string(), qqq);
        let univ = RustShortDteUniverse {
            symbols_5m: s5,
            symbols_1m: BTreeMap::new(),
            vix_5m: Some(vix),
            tick_1m: None,
            breadth_5m: None,
            chain_backend: ChainBackend::ConfigSynthetic,
        };
        (univ, q1_s, q1_e, q2_s, q2_e)
    }

    #[test]
    fn test_wfa_grid_validation_errors_before_empty_return() {
        let (univ, q1_s, q1_e, _, _) = make_test_universe(false);
        let cfg = ShortDteKernelConfig::from_json_str("{}").unwrap();

        // workers == 0 rejected even with empty quarters/configs
        let err = run_wfa_grid_inner(&univ, &[], &[], 0);
        assert!(err.is_err());

        // Empty quarters/configs with workers >= 1 succeeds with empty vec
        let ok = run_wfa_grid_inner(&univ, &[], &[cfg.clone()], 2).unwrap();
        assert!(ok.is_empty());

        // Start > end rejected inside run_single_inner even on empty universe
        let empty_univ = RustShortDteUniverse {
            symbols_5m: BTreeMap::new(),
            symbols_1m: BTreeMap::new(),
            vix_5m: None,
            tick_1m: None,
            breadth_5m: None,
            chain_backend: ChainBackend::ConfigSynthetic,
        };
        assert!(run_single_inner(&empty_univ, Some(q1_e), Some(q1_s), &cfg).is_err());
    }

    #[test]
    fn test_wfa_grid_deterministic_multithread_and_hide_the_future() {
        let (univ_base, q1_s, q1_e, q2_s, q2_e) = make_test_universe(false);
        let (univ_shock, ..) = make_test_universe(true);

        let c0 = ShortDteKernelConfig::from_json_str(
            r#"{"layer2": {"call_breadth_mode": "CROSS_INDEX_IMPULSE"}, "risk": {"put_alloc_pct": 0.015}}"#,
        )
        .unwrap();
        let c1 = ShortDteKernelConfig::from_json_str(
            r#"{"layer2": {"call_breadth_mode": "CROSS_INDEX_IMPULSE"}, "risk": {"put_alloc_pct": 0.020}}"#,
        )
        .unwrap();
        let quarters = vec![
            ("Q1".to_string(), q1_s, q1_e),
            ("Q2".to_string(), q2_s, q2_e),
        ];
        let configs = vec![c0, c1];

        let res_w1 = run_wfa_grid_inner(&univ_base, &quarters, &configs, 1).unwrap();
        let res_w4 = run_wfa_grid_inner(&univ_base, &quarters, &configs, 4).unwrap();
        assert_eq!(res_w1.len(), 4);
        assert_eq!(res_w4.len(), 4);

        // Deterministic ordering and 0-ULP parity across workers=1 vs workers=4
        for i in 0..4 {
            assert_eq!(res_w1[i].0, res_w4[i].0);
            assert_eq!(res_w1[i].1, res_w4[i].1);
            assert_eq!(res_w1[i].2.session_date_ords, res_w4[i].2.session_date_ords);
            assert_eq!(res_w1[i].2.daily_equity.len(), res_w4[i].2.daily_equity.len());
            for (a, b) in res_w1[i].2.daily_equity.iter().zip(res_w4[i].2.daily_equity.iter()) {
                assert_eq!(a.0, b.0);
                assert_eq!(a.1.to_bits(), b.1.to_bits());
            }
            assert_eq!(res_w1[i].2.trades.len(), res_w4[i].2.trades.len());
            assert_eq!(res_w1[i].2.rejections.len(), res_w4[i].2.rejections.len());
        }

        // Hide-the-Future: 10x price/volume shock in Q2 produces 0-ULP identical Q1 outputs!
        let res_shock = run_wfa_grid_inner(&univ_shock, &quarters, &configs, 2).unwrap();
        for i in 0..2 {
            // indices 0, 1 are Q1 candidates
            assert_eq!(res_w1[i].0, "Q1");
            assert_eq!(res_shock[i].0, "Q1");
            assert_eq!(res_w1[i].2.vix_vwap_mode, res_shock[i].2.vix_vwap_mode);
            assert_eq!(res_w1[i].2.daily_equity.len(), res_shock[i].2.daily_equity.len());
            for (a, b) in res_w1[i].2.daily_equity.iter().zip(res_shock[i].2.daily_equity.iter()) {
                assert_eq!(a.0, b.0);
                assert_eq!(a.1.to_bits(), b.1.to_bits());
            }
            assert_eq!(res_w1[i].2.trades.len(), res_shock[i].2.trades.len());
            for (ta, tb) in res_w1[i].2.trades.iter().zip(res_shock[i].2.trades.iter()) {
                assert_eq!(ta.net_pnl.to_bits(), tb.net_pnl.to_bits());
            }
            assert_eq!(res_w1[i].2.rejections.len(), res_shock[i].2.rejections.len());
        }
    }
}
