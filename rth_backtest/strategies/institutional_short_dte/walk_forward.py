"""Disjoint quarterly walk-forward validation for the Institutional Short-DTE Engine."""

from __future__ import annotations

import gc
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rth_backtest._rust_bridge import run_short_dte_wfa_grid_fast
from rth_backtest.analytics import (
    PortfolioConfig,
    PortfolioResult,
    RejectedTradeRecord,
    TradeRecord,
    compute_portfolio_analytics,
)
from rth_backtest.options.chain_store import HistoricalChainFileAdapter, OptionChainPort
from rth_backtest.options.pricing import to_et_timestamp
from rth_backtest.strategies.institutional_short_dte.config import (
    InstitutionalOptionsConfig,
    MacroCatalyst,
)
from rth_backtest.strategies.institutional_short_dte.runner import (
    InstitutionalBacktestResult,
    InstitutionalShortDteRunner,
    _build_rust_short_dte_universe,
    _date_to_ymd,
    _normalize_et_df,
    _serialize_config_for_rust,
    _truncate_df_end_date,
    can_use_rust_short_dte_kernel,
    reconstruct_short_dte_result_from_rust,
)
from rth_backtest.strategies.institutional_short_dte.telemetry import TradeTelemetryRecord

_ORIG_INSTITUTIONAL_RUNNER = InstitutionalShortDteRunner
_ORIG_INSTITUTIONAL_RUNNER_RUN = InstitutionalShortDteRunner.run


@dataclass(frozen=True)
class QuarterSlice:
    """Chronological closed ET date interval representing one WFA quarter."""

    name: str
    start_date: str
    end_date: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("QuarterSlice.name must be non-empty")
        start_d = date.fromisoformat(self.start_date.strip())
        end_d = date.fromisoformat(self.end_date.strip())
        if start_d > end_d:
            raise ValueError(
                f"QuarterSlice '{self.name}' start_date ({self.start_date}) "
                f"must be <= end_date ({self.end_date})"
            )
        object.__setattr__(self, "start_date", start_d.isoformat())
        object.__setattr__(self, "end_date", end_d.isoformat())


DEFAULT_WAVE4_QUARTERS: tuple[QuarterSlice, ...] = (
    QuarterSlice(name="Q1", start_date="2025-06-02", end_date="2025-09-30"),
    QuarterSlice(name="Q2", start_date="2025-10-01", end_date="2025-12-31"),
    QuarterSlice(name="Q3", start_date="2026-01-02", end_date="2026-03-31"),
    QuarterSlice(name="Q4", start_date="2026-04-01", end_date="2026-06-12"),
    QuarterSlice(name="Q5", start_date="2026-06-15", end_date="2026-09-30"),
    QuarterSlice(name="Q6", start_date="2026-10-01", end_date="2026-12-16"),
)

DEFAULT_WAVE9_MULTIYEAR_QUARTERS: tuple[QuarterSlice, ...] = (
    QuarterSlice(name="Q01", start_date="2024-01-02", end_date="2024-03-31"),
    QuarterSlice(name="Q02", start_date="2024-04-01", end_date="2024-06-30"),
    QuarterSlice(name="Q03", start_date="2024-07-01", end_date="2024-09-30"),
    QuarterSlice(name="Q04", start_date="2024-10-01", end_date="2024-12-31"),
    QuarterSlice(name="Q05", start_date="2025-01-02", end_date="2025-03-31"),
    QuarterSlice(name="Q06", start_date="2025-04-01", end_date="2025-05-30"),
    QuarterSlice(name="Q07", start_date="2025-06-02", end_date="2025-09-30"),
    QuarterSlice(name="Q08", start_date="2025-10-01", end_date="2025-12-31"),
    QuarterSlice(name="Q09", start_date="2026-01-02", end_date="2026-03-31"),
    QuarterSlice(name="Q10", start_date="2026-04-01", end_date="2026-06-12"),
    QuarterSlice(name="Q11", start_date="2026-06-15", end_date="2026-09-30"),
    QuarterSlice(name="Q12", start_date="2026-10-01", end_date="2026-12-16"),
)

WAVE9_PRE2025_06_OPEX_DATES: tuple[str, ...] = (
    "2024-01-19",
    "2024-02-16",
    "2024-03-15",
    "2024-04-19",
    "2024-05-17",
    "2024-06-21",
    "2024-07-19",
    "2024-08-16",
    "2024-09-20",
    "2024-10-18",
    "2024-11-15",
    "2024-12-20",
    "2025-01-17",
    "2025-02-21",
    "2025-03-21",
    "2025-04-17",
    "2025-05-16",
)

WAVE9_PRE2025_06_MACRO_CATALYSTS_ET: tuple[MacroCatalyst, ...] = (
    MacroCatalyst(
        timestamp_et="2024-01-05T08:30:00-05:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-01-11T08:30:00-05:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-01-31T14:00:00-05:00",
        name="FOMC Rate Decision",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-02-02T08:30:00-05:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-02-13T08:30:00-05:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-03-08T08:30:00-05:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-03-12T08:30:00-04:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-03-20T14:00:00-04:00",
        name="FOMC Rate Decision",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-04-05T08:30:00-04:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-04-10T08:30:00-04:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-05-01T14:00:00-04:00",
        name="FOMC Rate Decision",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-05-03T08:30:00-04:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-05-15T08:30:00-04:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-06-07T08:30:00-04:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-06-12T08:30:00-04:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-06-12T14:00:00-04:00",
        name="FOMC Rate Decision",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-07-05T08:30:00-04:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-07-11T08:30:00-04:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-07-31T14:00:00-04:00",
        name="FOMC Rate Decision",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-08-02T08:30:00-04:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-08-14T08:30:00-04:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-09-06T08:30:00-04:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-09-11T08:30:00-04:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-09-18T14:00:00-04:00",
        name="FOMC Rate Decision",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-10-04T08:30:00-04:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-10-10T08:30:00-04:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-11-01T08:30:00-04:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-11-07T14:00:00-05:00",
        name="FOMC Rate Decision",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-11-13T08:30:00-05:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-12-06T08:30:00-05:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-12-11T08:30:00-05:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2024-12-18T14:00:00-05:00",
        name="FOMC Rate Decision",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-01-10T08:30:00-05:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-01-15T08:30:00-05:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-01-29T14:00:00-05:00",
        name="FOMC Rate Decision",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-02-07T08:30:00-05:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-02-12T08:30:00-05:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-03-07T08:30:00-05:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-03-12T08:30:00-04:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-03-19T14:00:00-04:00",
        name="FOMC Rate Decision",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-04-04T08:30:00-04:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-04-10T08:30:00-04:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-05-02T08:30:00-04:00",
        name="BLS Employment Situation (NFP)",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-05-07T14:00:00-04:00",
        name="FOMC Rate Decision",
        block_overnight_holds=True,
    ),
    MacroCatalyst(
        timestamp_et="2025-05-13T08:30:00-04:00",
        name="BLS CPI",
        block_overnight_holds=True,
    ),
)


def validate_disjoint_quarters(quarters: Sequence[QuarterSlice]) -> tuple[QuarterSlice, ...]:
    """Assert quarters are non-empty, strictly ordered, and non-overlapping."""
    if not quarters:
        raise ValueError("quarters must be non-empty")
    q_tuple = tuple(quarters)
    seen_names: set[str] = set()
    for i, cur in enumerate(q_tuple):
        if cur.name in seen_names:
            raise ValueError(f"Duplicate quarter name: '{cur.name}'")
        seen_names.add(cur.name)
        if i > 0:
            prev = q_tuple[i - 1]
            if date.fromisoformat(prev.end_date) >= date.fromisoformat(cur.start_date):
                raise ValueError(
                    f"Quarters must be strictly disjoint and chronological: "
                    f"'{prev.name}' ends {prev.end_date} >= '{cur.name}' starts {cur.start_date}"
                )
    return q_tuple


@dataclass(frozen=True)
class ShortDteCandidateSpec:
    """Pre-registered hypothesis candidate evaluated inside quarterly WFA."""

    candidate_id: str
    complexity_rank: int
    description: str
    config: InstitutionalOptionsConfig


def validate_unique_candidates(
    candidates: Sequence[ShortDteCandidateSpec],
) -> tuple[ShortDteCandidateSpec, ...]:
    """Assert candidates are non-empty with non-blank, unique ``candidate_id`` values."""
    if not candidates:
        raise ValueError("candidates must be non-empty")
    cand_tuple = tuple(candidates)
    seen_ids: set[str] = set()
    for cand in cand_tuple:
        cid = cand.candidate_id.strip()
        if not cid:
            raise ValueError("candidate_id must be non-empty")
        if cid in seen_ids:
            raise ValueError(f"Duplicate candidate_id: '{cand.candidate_id}'")
        seen_ids.add(cid)
    return cand_tuple


def build_wave4_hypothesis_grid(
    base_cfg: InstitutionalOptionsConfig,
) -> tuple[ShortDteCandidateSpec, ...]:
    """Build the 12 pre-registered Wave 4 hypothesis candidates."""
    base_l2 = replace(
        base_cfg.layer2,
        rvol_epoch_reset_dates=("2026-06-01",),
        strict_rvol_warmup=True,
    )
    base_l3 = replace(
        base_cfg.layer3,
        vp_composite_lookback_sessions=30,
    )
    c00_cfg = replace(base_cfg, layer2=base_l2, layer3=base_l3)
    c01_cfg = replace(
        c00_cfg,
        risk=replace(
            c00_cfg.risk,
            max_concurrent_same_direction=1,
            same_bar_symbol_priority="PRIMARY_ORDER",
        ),
    )
    c02_l1 = replace(
        c00_cfg.layer1,
        daily_trend_mode="CAUSAL_SMA",
        daily_sma_fast_sessions=20,
        daily_sma_slow_sessions=50,
        block_put_setup_a_in_bull_trend=True,
        bull_trend_put_min_vix=20.0,
        disable_put_wall_magnet_boost_in_bull_trend=True,
        counter_trend_sizing_mult=0.65,
    )
    c02_cfg = replace(c00_cfg, layer1=c02_l1)
    c03_cfg = replace(c02_cfg, layer1=replace(c02_cfg.layer1, min_atm_iv_entry_put=0.14))
    c04_cfg = replace(
        c03_cfg,
        risk=replace(
            c03_cfg.risk,
            max_concurrent_same_direction=1,
            same_bar_symbol_priority="PRIMARY_ORDER",
        ),
    )
    c05_cfg = replace(c04_cfg, layer1=replace(c04_cfg.layer1, bull_trend_put_min_vix=None))

    c06_cfg = replace(
        c04_cfg,
        layer1=replace(c04_cfg.layer1, block_calls_in_bear_trend=True),
        layer2=replace(
            c04_cfg.layer2,
            call_breadth_mode="CROSS_INDEX_IMPULSE",
            call_setup_b_min_rvol=1.0,
        ),
    )
    c07_cfg = replace(
        c04_cfg,
        layer1=replace(c04_cfg.layer1, block_calls_in_bear_trend=True),
        layer2=replace(
            c04_cfg.layer2,
            call_breadth_mode="BREADTH_ETF_VWAP",
            call_setup_b_min_rvol=1.0,
        ),
    )
    c08_cfg = replace(
        c04_cfg,
        layer1=replace(c04_cfg.layer1, block_calls_in_bear_trend=True),
        layer2=replace(
            c04_cfg.layer2,
            call_breadth_mode="TICK_OR_NON_TICK_FALLBACK",
            call_setup_b_min_rvol=1.0,
        ),
    )
    c09_cfg = replace(
        c05_cfg,
        layer1=replace(c05_cfg.layer1, block_calls_in_bear_trend=True),
        layer2=replace(
            c05_cfg.layer2,
            call_breadth_mode="CROSS_INDEX_IMPULSE",
            call_setup_b_min_rvol=1.0,
        ),
    )
    c10_cfg = replace(
        c05_cfg,
        layer1=replace(c05_cfg.layer1, block_calls_in_bear_trend=True),
        layer2=replace(
            c05_cfg.layer2,
            call_breadth_mode="BREADTH_ETF_VWAP",
            call_setup_b_min_rvol=1.0,
        ),
    )
    c11_cfg = replace(
        c05_cfg,
        layer1=replace(c05_cfg.layer1, block_calls_in_bear_trend=True),
        layer2=replace(
            c05_cfg.layer2,
            call_breadth_mode="TICK_OR_NON_TICK_FALLBACK",
            call_setup_b_min_rvol=1.0,
        ),
    )

    return (
        ShortDteCandidateSpec(
            candidate_id="C00_uga_control",
            complexity_rank=0,
            description="UGA control with epoch-reset RVOL, strict warmup, and 30d comp VP",
            config=c00_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="C01_cap1_primary",
            complexity_rank=1,
            description="C00 + max_concurrent_same_direction=1 & PRIMARY_ORDER",
            config=c01_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="C02_causal_sma_vix20",
            complexity_rank=2,
            description="C00 + CAUSAL_SMA(20/50), bull PUT_A block (VIX<20), no wall boost, 0.65x",
            config=c02_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="C03_c02_atm_iv14",
            complexity_rank=3,
            description="C02 + min_atm_iv_entry_put=0.14",
            config=c03_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="C04_c03_cap1",
            complexity_rank=4,
            description="C03 + max_concurrent_same_direction=1 & PRIMARY_ORDER",
            config=c04_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="C05_c04_bull_put_off",
            complexity_rank=5,
            description="C04 with bull_trend_put_min_vix=None (strict bull PUT_A block)",
            config=c05_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="C06_c04_call_cross",
            complexity_rank=6,
            description="C04 + CROSS_INDEX_IMPULSE, CALL_B RVOL>=1.0, bear CALL block",
            config=c06_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="C07_c04_call_breadth",
            complexity_rank=7,
            description="C04 + BREADTH_ETF_VWAP, CALL_B RVOL>=1.0, bear CALL block",
            config=c07_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="C08_c04_call_tick_fb",
            complexity_rank=8,
            description="C04 + TICK_OR_NON_TICK_FALLBACK, CALL_B RVOL>=1.0, bear CALL block",
            config=c08_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="C09_c05_call_cross",
            complexity_rank=9,
            description="C05 + CROSS_INDEX_IMPULSE, CALL_B RVOL>=1.0, bear CALL block",
            config=c09_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="C10_c05_call_breadth",
            complexity_rank=10,
            description="C05 + BREADTH_ETF_VWAP, CALL_B RVOL>=1.0, bear CALL block",
            config=c10_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="C11_c05_call_tick_fb",
            complexity_rank=11,
            description="C05 + TICK_OR_NON_TICK_FALLBACK, CALL_B RVOL>=1.0, bear CALL block",
            config=c11_cfg,
        ),
    )


def build_wave5_hypothesis_grid(
    base_cfg: InstitutionalOptionsConfig,
) -> tuple[ShortDteCandidateSpec, ...]:
    """Build the 12 pre-registered Wave 5 hypothesis candidates."""
    w5_c00_cfg = replace(
        base_cfg,
        layer2=replace(
            base_cfg.layer2,
            rvol_epoch_reset_dates=("2026-06-01",),
            strict_rvol_warmup=True,
        ),
        layer3=replace(
            base_cfg.layer3,
            vp_composite_lookback_sessions=30,
        ),
        risk=replace(
            base_cfg.risk,
            max_concurrent_same_direction=1,
            same_bar_symbol_priority="PRIMARY_ORDER",
        ),
    )
    w5_c01_cfg = replace(
        w5_c00_cfg,
        layer2=replace(w5_c00_cfg.layer2, call_setup_b_min_rvol=1.0),
        layer3=replace(
            w5_c00_cfg.layer3,
            enforce_debit_spread_delta_band=True,
            debit_spread_max_leg_spread_dollars=0.12,
            debit_spread_fallback_to_long_option=True,
            apply_chart_stop_geometry_to_spreads=True,
        ),
    )
    w5_c02_cfg = replace(
        w5_c01_cfg,
        risk=replace(
            w5_c01_cfg.risk,
            put_alloc_pct=0.013,
            dead_zone_put_sizing_mult=1.0,
        ),
    )
    w5_c03_cfg = replace(
        w5_c01_cfg,
        layer1=replace(
            w5_c01_cfg.layer1,
            daily_trend_mode="CAUSAL_SMA",
            daily_sma_fast_sessions=20,
            daily_sma_slow_sessions=50,
            block_put_setup_a_in_bull_trend=True,
            block_put_setup_b_in_bull_trend=True,
            bull_trend_put_min_vix=20.0,
            disable_put_wall_magnet_boost_in_bull_trend=True,
            counter_trend_sizing_mult=0.65,
            min_atm_iv_entry_put=0.14,
        ),
        layer2=replace(w5_c01_cfg.layer2, put_setup_b_retest_min_rvol=1.0),
        layer3=replace(w5_c01_cfg.layer3, min_contract_iv_put=0.14),
    )
    w5_c04_cfg = replace(
        w5_c03_cfg,
        risk=replace(
            w5_c03_cfg.risk,
            put_alloc_pct=0.013,
            dead_zone_put_sizing_mult=1.0,
        ),
    )
    w5_c05_cfg = replace(
        w5_c04_cfg,
        layer1=replace(w5_c04_cfg.layer1, bull_trend_put_min_vix=None),
    )
    w5_c06_cfg = replace(
        w5_c04_cfg,
        layer2=replace(w5_c04_cfg.layer2, enable_put_setup_b=False),
    )
    w5_c07_cfg = replace(
        w5_c05_cfg,
        layer2=replace(w5_c05_cfg.layer2, enable_put_setup_b=False),
    )
    w5_c08_cfg = replace(
        w5_c05_cfg,
        layer1=replace(w5_c05_cfg.layer1, block_calls_in_bear_trend=True),
        layer2=replace(w5_c05_cfg.layer2, call_breadth_mode="TICK_OR_NON_TICK_FALLBACK"),
    )
    w5_c09_cfg = replace(
        w5_c05_cfg,
        layer1=replace(w5_c05_cfg.layer1, block_calls_in_bear_trend=True),
        layer2=replace(w5_c05_cfg.layer2, call_breadth_mode="BREADTH_ETF_VWAP"),
    )
    w5_c10_cfg = replace(
        w5_c07_cfg,
        layer1=replace(w5_c07_cfg.layer1, block_calls_in_bear_trend=True),
        layer2=replace(w5_c07_cfg.layer2, call_breadth_mode="TICK_OR_NON_TICK_FALLBACK"),
    )
    w5_c11_cfg = replace(
        w5_c07_cfg,
        layer1=replace(w5_c07_cfg.layer1, block_calls_in_bear_trend=True),
        layer2=replace(w5_c07_cfg.layer2, call_breadth_mode="TICK_STRICT"),
    )

    return (
        ShortDteCandidateSpec(
            candidate_id="W5_C00_w4_consensus_control",
            complexity_rank=0,
            description="Exact Wave 4 consensus control (C01_cap1_primary)",
            config=w5_c00_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W5_C01_spread_micro_fix",
            complexity_rank=1,
            description="W5_C00 + strict spread delta band, $0.12 leg cap, fallback, CALL_B RVOL",
            config=w5_c01_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W5_C02_uniform_risk",
            complexity_rank=2,
            description="W5_C01 + uniform 1.3% put risk (dead_zone_put_sizing_mult=1.0)",
            config=w5_c02_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W5_C03_sma_all_puts_vix20",
            complexity_rank=3,
            description="W5_C01 + CAUSAL_SMA(20/50), PUT_A/B bull block (VIX<20), IV>=0.14",
            config=w5_c03_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W5_C04_sma_all_puts_vix20_uniform",
            complexity_rank=4,
            description="W5_C03 + uniform 1.3% put risk (dead_zone_put_sizing_mult=1.0)",
            config=w5_c04_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W5_C05_sma_all_puts_strict_bull",
            complexity_rank=5,
            description="W5_C04 with bull_trend_put_min_vix=None (strict bull PUT_A/B block)",
            config=w5_c05_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W5_C06_put_a_only_vix20_uniform",
            complexity_rank=6,
            description="W5_C04 with enable_put_setup_b=False (PUT_SETUP_A only)",
            config=w5_c06_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W5_C07_put_a_only_strict_bull_uniform",
            complexity_rank=7,
            description="W5_C05 with enable_put_setup_b=False (PUT_SETUP_A only)",
            config=w5_c07_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W5_C08_c05_call_tick_fb",
            complexity_rank=8,
            description="W5_C05 + bear CALL block + TICK_OR_NON_TICK_FALLBACK",
            config=w5_c08_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W5_C09_c05_call_breadth_rsp",
            complexity_rank=9,
            description="W5_C05 + bear CALL block + BREADTH_ETF_VWAP",
            config=w5_c09_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W5_C10_c07_call_tick_fb",
            complexity_rank=10,
            description="W5_C07 + bear CALL block + TICK_OR_NON_TICK_FALLBACK",
            config=w5_c10_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W5_C11_c07_call_tick_strict",
            complexity_rank=11,
            description="W5_C07 + bear CALL block + TICK_STRICT",
            config=w5_c11_cfg,
        ),
    )


def build_wave6a_hypothesis_grid(
    base_cfg: InstitutionalOptionsConfig,
) -> tuple[ShortDteCandidateSpec, ...]:
    """Build the 12 pre-registered Wave 6A hypothesis candidates."""
    w5 = build_wave5_hypothesis_grid(base_cfg)
    w6_c00_cfg = w5[1].config
    w6_c01_cfg = w5[10].config
    w6_c02_cfg = w5[9].config
    w6_c03_cfg = replace(
        w6_c01_cfg,
        layer2=replace(
            w6_c01_cfg.layer2,
            enable_call_setup_a=False,
            call_setup_b_buffered_stop=True,
        ),
        layer3=replace(
            w6_c01_cfg.layer3,
            call_wall_front_run_positive_gex_only=True,
        ),
    )
    w6_c04_cfg = replace(
        w6_c03_cfg,
        layer1=replace(
            w6_c03_cfg.layer1,
            exempt_bull_trend_calls_from_positive_gex=True,
            min_vix_entry_call=11.5,
        ),
    )
    w6_c05_cfg = replace(
        w6_c04_cfg,
        layer2=replace(
            w6_c04_cfg.layer2,
            call_breadth_allow_vwap_trend_pullback=True,
        ),
    )
    w6_c06_cfg = replace(
        w6_c05_cfg,
        layer2=replace(
            w6_c05_cfg.layer2,
            call_breadth_mode="BREADTH_ETF_VWAP",
        ),
    )
    w6_c07_cfg = replace(
        w6_c05_cfg,
        layer3=replace(
            w6_c05_cfg.layer3,
            allow_high_iv_call_debit_spread=False,
        ),
        risk=replace(
            w6_c05_cfg.risk,
            call_single_contract_ratchet_arm_pct=0.25,
            call_single_contract_ratchet_floor_pct=0.12,
        ),
    )
    w6_c08_cfg = replace(
        w6_c06_cfg,
        layer3=replace(
            w6_c06_cfg.layer3,
            allow_high_iv_call_debit_spread=False,
        ),
        risk=replace(
            w6_c06_cfg.risk,
            call_single_contract_ratchet_arm_pct=0.25,
            call_single_contract_ratchet_floor_pct=0.12,
        ),
    )
    w6_c09_cfg = replace(
        w6_c07_cfg,
        risk=replace(
            w6_c07_cfg.risk,
            allow_selective_trend_window=True,
        ),
    )
    w6_c10_cfg = replace(
        w6_c08_cfg,
        risk=replace(
            w6_c08_cfg.risk,
            allow_selective_trend_window=True,
        ),
    )
    w6_c11_cfg = replace(
        w6_c09_cfg,
        layer1=replace(
            w6_c09_cfg.layer1,
            bull_trend_put_min_vix=20.0,
        ),
    )

    return (
        ShortDteCandidateSpec(
            candidate_id="W6_C00_w5_c01_ungated_control",
            complexity_rank=0,
            description="Wave 5 un-gated spread-microstructure control (W5_C01_spread_micro_fix)",
            config=w6_c00_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W6_C01_w5_c10_consensus_control",
            complexity_rank=1,
            description="Wave 5 modal consensus winner control (W5_C10_c07_call_tick_fb)",
            config=w6_c01_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W6_C02_w5_c09_rsp_breadth_control",
            complexity_rank=2,
            description=(
                "Wave 5 5/6-positive-quarter RSP breadth control (W5_C09_c05_call_breadth_rsp)"
            ),
            config=w6_c02_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W6_C03_c10_call_b_only_buffered_stop",
            complexity_rank=3,
            description=(
                "W6_C01 + CALL_SETUP_B only, buffered CALL_B stop, POSITIVE_GEX-only call wall"
            ),
            config=w6_c03_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W6_C04_c03_bull_pos_gex_unlock",
            complexity_rank=4,
            description=(
                "W6_C03 + bull CALL POSITIVE_GEX pin/haircut exemption + min_vix_entry_call=11.5"
            ),
            config=w6_c04_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W6_C05_c04_vwap_trend_pullback_fb",
            complexity_rank=5,
            description=(
                "W6_C04 + session/VWAP trend pullback alignment (TICK_OR_NON_TICK_FALLBACK)"
            ),
            config=w6_c05_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W6_C06_c04_vwap_trend_pullback_rsp",
            complexity_rank=6,
            description="W6_C05 with pure RSP BREADTH_ETF_VWAP across all quarters",
            config=w6_c06_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W6_C07_c05_call_ratchet_single_leg",
            complexity_rank=7,
            description="W6_C05 + 1-lot CALL ratchet (0.25/0.12) + single-leg CALL convexity",
            config=w6_c07_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W6_C08_c06_call_ratchet_single_leg_rsp",
            complexity_rank=8,
            description=(
                "W6_C06 + 1-lot CALL ratchet (0.25/0.12) + single-leg CALL convexity (RSP)"
            ),
            config=w6_c08_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W6_C09_c07_selective_morning_window",
            complexity_rank=9,
            description=(
                "W6_C07 + allow_selective_trend_window=True (morning A+ LVN+AVWAP window)"
            ),
            config=w6_c09_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W6_C10_c08_selective_morning_window_rsp",
            complexity_rank=10,
            description="W6_C08 + allow_selective_trend_window=True (RSP + morning A+ window)",
            config=w6_c10_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W6_C11_c09_vix20_bull_put_override",
            complexity_rank=11,
            description="W6_C09 + bull_trend_put_min_vix=20.0 high-vol shock-put override",
            config=w6_c11_cfg,
        ),
    )


def build_wave7a_hypothesis_grid(
    base_cfg: InstitutionalOptionsConfig,
) -> tuple[ShortDteCandidateSpec, ...]:
    """Build the 12 pre-registered Wave 7A Bull-Market Options Engine candidates."""
    w6 = build_wave6a_hypothesis_grid(base_cfg)
    w7_c00_cfg = replace(
        w6[2].config,
        layer1=replace(w6[2].config.layer1, require_bull_trend_for_calls=False),
        layer2=replace(
            w6[2].config.layer2,
            enable_put_setup_a=False,
            enable_put_setup_b=False,
            enable_call_setup_a=True,
            call_max_vix_vwap_ratio=1.0,
        ),
        layer3=replace(
            w6[2].config.layer3,
            call_structure_mode="DEFAULT",
            call_dte_tier_override=None,
            credit_dte_tier_override=None,
        ),
        risk=replace(w6[2].config.risk, allow_selective_trend_window=False),
    )
    w7_c01_cfg = replace(
        w7_c00_cfg,
        layer1=replace(
            w7_c00_cfg.layer1,
            require_bull_trend_for_calls=True,
            exempt_bull_trend_calls_from_positive_gex=True,
            min_vix_entry_call=11.5,
        ),
        layer2=replace(
            w7_c00_cfg.layer2,
            call_setup_b_buffered_stop=True,
            call_breadth_allow_vwap_trend_pullback=True,
        ),
        layer3=replace(
            w7_c00_cfg.layer3,
            call_wall_front_run_positive_gex_only=True,
        ),
        risk=replace(
            w7_c00_cfg.risk,
            allow_selective_trend_window=True,
            call_alloc_pct=0.015,
            call_alloc_max_pct=0.020,
        ),
    )
    w7_c02_cfg = replace(
        w7_c01_cfg,
        layer3=replace(
            w7_c01_cfg.layer3,
            call_structure_mode="ALWAYS_DEBIT_SPREAD",
            call_dte_tier_override="3_5_DTE",
            debit_spread_fallback_to_long_option=False,
        ),
        risk=replace(
            w7_c01_cfg.risk,
            call_t1_gain_pct=0.30,
            call_t2_gain_pct=0.60,
            debit_spread_hard_stop_pct=-0.35,
        ),
    )
    w7_c03_cfg = replace(
        w7_c02_cfg,
        layer3=replace(w7_c02_cfg.layer3, call_dte_tier_override="5_10_DTE"),
        risk=replace(w7_c02_cfg.risk, call_t1_gain_pct=0.35, call_t2_gain_pct=0.70),
    )
    w7_c04_cfg = replace(
        w7_c03_cfg,
        layer2=replace(w7_c03_cfg.layer2, call_max_vix_vwap_ratio=1.015),
    )
    w7_c05_cfg = replace(
        w7_c01_cfg,
        layer3=replace(
            w7_c01_cfg.layer3,
            call_structure_mode="BULL_PUT_CREDIT_SPREAD",
            call_dte_tier_override="3_5_DTE",
            credit_spread_put_short_delta=(0.22, 0.32),
            min_credit_dollars=0.35,
            min_credit_to_width_ratio=0.10,
        ),
        risk=replace(
            w7_c01_cfg.risk,
            credit_spread_profit_target_pct=0.50,
            credit_spread_stop_loss_mult=1.25,
        ),
    )
    w7_c06_cfg = replace(
        w7_c05_cfg,
        layer2=replace(w7_c05_cfg.layer2, call_max_vix_vwap_ratio=1.015),
    )
    w7_c07_cfg = replace(
        w7_c06_cfg,
        layer3=replace(
            w7_c06_cfg.layer3,
            call_dte_tier_override="5_10_DTE",
            credit_spread_put_short_delta=(0.24, 0.34),
            min_credit_dollars=0.45,
            min_credit_to_width_ratio=0.12,
        ),
        risk=replace(
            w7_c06_cfg.risk,
            credit_spread_profit_target_pct=0.55,
            credit_spread_stop_loss_mult=1.25,
        ),
    )
    w7_c08_cfg = replace(
        w7_c06_cfg,
        layer3=replace(
            w7_c06_cfg.layer3,
            call_dte_tier_override="5_10_DTE",
            credit_spread_put_short_delta=(0.18, 0.28),
            min_credit_dollars=0.35,
            min_credit_to_width_ratio=0.09,
        ),
        risk=replace(
            w7_c06_cfg.risk,
            credit_spread_profit_target_pct=0.50,
            credit_spread_stop_loss_mult=1.50,
        ),
    )
    w7_c09_cfg = replace(
        w7_c07_cfg,
        layer2=replace(w7_c07_cfg.layer2, call_breadth_mode="TICK_OR_NON_TICK_FALLBACK"),
    )
    w7_c10_cfg = replace(
        w7_c07_cfg,
        layer3=replace(
            w7_c07_cfg.layer3,
            call_structure_mode="CREDIT_HIGH_IV_DEBIT_LOW_IV",
            bull_credit_min_vix=15.0,
            bull_credit_min_iv_rank=25.0,
            debit_spread_fallback_to_long_option=False,
        ),
        risk=replace(
            w7_c07_cfg.risk,
            call_t1_gain_pct=0.35,
            call_t2_gain_pct=0.70,
            debit_spread_hard_stop_pct=-0.35,
        ),
    )
    w7_c11_cfg = replace(
        w7_c10_cfg,
        layer1=replace(w7_c10_cfg.layer1, pre_catalyst_max_dte=5),
        layer3=replace(
            w7_c10_cfg.layer3,
            bull_credit_min_vix=16.0,
            credit_dte_tier_override="3_5_DTE",
            call_dte_tier_override="5_10_DTE",
            min_credit_dollars=0.35,
            min_credit_to_width_ratio=0.10,
        ),
        risk=replace(w7_c10_cfg.risk, pre_catalyst_max_dte=5),
    )

    return (
        ShortDteCandidateSpec(
            candidate_id="W7_C00_w6c02_call_only_control",
            complexity_rank=0,
            description="W6_C02 call-only control (puts disabled, default structure)",
            config=w7_c00_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7_C01_bull_only_long_call_control",
            complexity_rank=1,
            description="W7_C00 + bull-only CALL unlock, buffered stop, 1.5% call alloc",
            config=w7_c01_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7_C02_swing_call_debit_3_5dte",
            complexity_rank=2,
            description="W7_C01 + ALWAYS_DEBIT_SPREAD 3_5_DTE (T1 0.30, T2 0.60, HS -0.35)",
            config=w7_c02_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7_C03_swing_call_debit_5_10dte",
            complexity_rank=3,
            description="W7_C02 + 5_10_DTE swing call vertical (T1 0.35, T2 0.70)",
            config=w7_c03_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7_C04_swing_call_debit_5_10dte_vix_pb",
            complexity_rank=4,
            description="W7_C03 + call_max_vix_vwap_ratio=1.015 mild VIX pullback guard",
            config=w7_c04_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7_C05_bull_put_credit_3_5dte_d27_pt50",
            complexity_rank=5,
            description="W7_C01 + Bull Put Credit Spread 3_5_DTE d22-32 PT50 SL1.25x",
            config=w7_c05_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7_C06_bull_put_credit_3_5dte_vix_pb",
            complexity_rank=6,
            description="W7_C05 + call_max_vix_vwap_ratio=1.015 mild VIX pullback guard",
            config=w7_c06_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7_C07_bull_put_credit_5_10dte_d29_pt55",
            complexity_rank=7,
            description="W7_C06 + 5_10_DTE Bull Put Credit Spread d24-34 cr>=0.45/12% PT55",
            config=w7_c07_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7_C08_bull_put_credit_5_10dte_otm23_pt50",
            complexity_rank=8,
            description="W7_C06 + 5_10_DTE Bull Put Credit Spread d18-28 cr>=0.35/9% PT50 SL1.5x",
            config=w7_c08_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7_C09_bull_put_credit_5_10dte_tick_fb",
            complexity_rank=9,
            description="W7_C07 + TICK_OR_NON_TICK_FALLBACK breadth mode",
            config=w7_c09_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7_C10_hybrid_credit_vix15_else_5_10_debit",
            complexity_rank=10,
            description="W7_C07 + IV-adaptive router (VIX>=15 or IVR>=25 credit else 5_10 debit)",
            config=w7_c10_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7_C11_hybrid_credit35_vix16_else_debit510",
            complexity_rank=11,
            description="W7_C10 + VIX>=16 3_5 credit else 5_10 debit + pre_catalyst_max_dte=5",
            config=w7_c11_cfg,
        ),
    )


def build_wave7b_hypothesis_grid(
    base_cfg: InstitutionalOptionsConfig,
) -> tuple[ShortDteCandidateSpec, ...]:
    """Build the 12 pre-registered Wave 7B decoupled bull-options candidates."""
    w6 = build_wave6a_hypothesis_grid(base_cfg)
    w7b_c00_cfg = replace(
        w6[2].config,
        layer1=replace(w6[2].config.layer1, require_bull_trend_for_calls=False),
        layer2=replace(
            w6[2].config.layer2,
            enable_put_setup_a=False,
            enable_put_setup_b=False,
            enable_call_setup_a=True,
            enable_call_setup_b=True,
            call_max_vix_vwap_ratio=1.0,
        ),
        layer3=replace(
            w6[2].config.layer3,
            call_structure_mode="DEFAULT",
            call_dte_tier_override=None,
            credit_dte_tier_override=None,
        ),
        risk=replace(w6[2].config.risk, allow_selective_trend_window=False),
    )
    w7b_c01_cfg = replace(
        w7b_c00_cfg,
        layer1=replace(
            w7b_c00_cfg.layer1,
            require_bull_trend_for_calls=True,
            exempt_bull_trend_calls_from_positive_gex=True,
            min_vix_entry_call=13.5,
        ),
        layer3=replace(
            w7b_c00_cfg.layer3,
            call_structure_mode="BULL_PUT_CREDIT_SPREAD",
            call_dte_tier_override="3_5_DTE",
            credit_spread_put_short_delta=(0.20, 0.30),
            min_credit_dollars=0.35,
            min_credit_to_width_ratio=0.10,
            call_wall_front_run_positive_gex_only=True,
        ),
        risk=replace(
            w7b_c00_cfg.risk,
            call_alloc_pct=0.015,
            call_alloc_max_pct=0.020,
            credit_spread_chart_stop_mode="NONE",
            disable_max_hold_on_credit_spreads=True,
            credit_spread_profit_target_pct=0.50,
            credit_spread_stop_loss_mult=1.75,
            max_concurrent_same_direction=2,
        ),
    )
    w7b_c02_cfg = replace(
        w7b_c01_cfg,
        risk=replace(
            w7b_c01_cfg.risk,
            credit_spread_chart_stop_mode="SHORT_STRIKE_TOUCH",
            credit_short_strike_stop_buffer_pct=0.0,
        ),
    )
    w7b_c03_cfg = replace(
        w7b_c01_cfg,
        layer2=replace(w7b_c01_cfg.layer2, call_max_vix_vwap_ratio=1.015),
        risk=replace(w7b_c01_cfg.risk, exit_spreads_on_bull_trend_loss=True),
    )
    w7b_c04_cfg = replace(
        w7b_c03_cfg,
        layer3=replace(
            w7b_c03_cfg.layer3,
            call_dte_tier_override="5_10_DTE",
            credit_spread_put_short_delta=(0.18, 0.28),
            min_credit_dollars=0.35,
            min_credit_to_width_ratio=0.09,
        ),
    )
    w7b_c05_cfg = replace(
        w7b_c04_cfg,
        risk=replace(w7b_c04_cfg.risk, allow_selective_trend_window=True),
    )
    w7b_c06_cfg = replace(
        w7b_c03_cfg,
        risk=replace(w7b_c03_cfg.risk, allow_selective_trend_window=True),
    )
    w7b_c07_cfg = replace(
        w7b_c06_cfg,
        layer1=replace(w7b_c06_cfg.layer1, min_vix_entry_call=12.5),
        layer2=replace(w7b_c06_cfg.layer2, call_breadth_allow_vwap_trend_pullback=True),
        layer3=replace(
            w7b_c06_cfg.layer3,
            call_structure_mode="CREDIT_HIGH_IV_ONLY",
            bull_credit_min_vix=14.5,
            bull_credit_min_iv_rank=20.0,
            credit_spread_put_short_delta=(0.22, 0.32),
        ),
    )
    w7b_c08_cfg = replace(
        w7b_c06_cfg,
        layer1=replace(w7b_c06_cfg.layer1, min_vix_entry_call=12.0),
        layer2=replace(
            w7b_c06_cfg.layer2,
            enable_call_setup_b=False,
            call_breadth_allow_vwap_trend_pullback=True,
        ),
        layer3=replace(w7b_c06_cfg.layer3, credit_spread_put_short_delta=(0.22, 0.32)),
    )
    w7b_c09_cfg = replace(
        w7b_c03_cfg,
        layer3=replace(
            w7b_c03_cfg.layer3,
            call_structure_mode="ALWAYS_DEBIT_SPREAD",
            call_dte_tier_override="5_10_DTE",
            debit_spread_fallback_to_long_option=False,
        ),
        risk=replace(
            w7b_c03_cfg.risk,
            allow_selective_trend_window=True,
            call_t1_gain_pct=0.35,
            call_t2_gain_pct=0.70,
            debit_spread_hard_stop_pct=-0.35,
            disable_spot_t1_on_multiday_spreads=True,
            disable_5m_chart_stop_on_multiday_debit_spreads=True,
            disable_ratchet_on_multiday_spreads=True,
        ),
    )
    w7b_c10_cfg = replace(
        w7b_c09_cfg,
        layer1=replace(w7b_c09_cfg.layer1, min_vix_entry_call=12.0),
        layer3=replace(
            w7b_c09_cfg.layer3,
            call_structure_mode="CREDIT_HIGH_IV_DEBIT_LOW_IV",
            credit_dte_tier_override="3_5_DTE",
            call_dte_tier_override="5_10_DTE",
            bull_credit_min_vix=15.0,
            bull_credit_min_iv_rank=25.0,
            credit_spread_put_short_delta=(0.20, 0.30),
            min_credit_dollars=0.35,
            min_credit_to_width_ratio=0.10,
        ),
    )
    w7b_c11_cfg = replace(
        w7b_c10_cfg,
        layer2=replace(
            w7b_c10_cfg.layer2,
            call_breadth_mode="TICK_OR_NON_TICK_FALLBACK",
            call_breadth_allow_vwap_trend_pullback=True,
        ),
        risk=replace(
            w7b_c10_cfg.risk,
            credit_spread_chart_stop_mode="SHORT_STRIKE_TOUCH",
        ),
    )

    candidates = (
        ShortDteCandidateSpec(
            candidate_id="W7B_C00_w7a_call_only_control",
            complexity_rank=0,
            description="W6_C02 call-only control (puts disabled, default structure)",
            config=w7b_c00_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7B_C01_pos_gex_theta_credit_3_5dte_nostop",
            complexity_rank=1,
            description="W7B_C00 + bull credit 3_5_DTE d20-30 no 5m chart stop/max-hold SL1.75x",
            config=w7b_c01_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7B_C02_theta_credit_3_5dte_short_strike_touch",
            complexity_rank=2,
            description="W7B_C01 + closed-5m SHORT_STRIKE_TOUCH chart stop (buffer 0%)",
            config=w7b_c02_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7B_C03_theta_credit_3_5dte_daily_sma_exit",
            complexity_rank=3,
            description="W7B_C01 + VIX/VWAP ratio 1.015 + DAILY_TREND_STOP exit",
            config=w7b_c03_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7B_C04_theta_credit_5_10dte_otm23_daily_sma",
            complexity_rank=4,
            description="W7B_C03 + 5_10_DTE OTM d18-28 cr>=0.35/9%",
            config=w7b_c04_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7B_C05_theta_credit_5_10dte_selective_vix135",
            complexity_rank=5,
            description="W7B_C04 + allow_selective_trend_window=True",
            config=w7b_c05_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7B_C06_theta_credit_3_5dte_selective_vix135",
            complexity_rank=6,
            description="W7B_C03 + allow_selective_trend_window=True",
            config=w7b_c06_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7B_C07_theta_credit_high_iv_only_vix145",
            complexity_rank=7,
            description="W7B_C06 + CREDIT_HIGH_IV_ONLY (VIX>=14.5 or IVR>=20) d22-32",
            config=w7b_c07_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7B_C08_theta_credit_setup_a_reclaim_only",
            complexity_rank=8,
            description="W7B_C06 + CALL_SETUP_A reclaim only (CALL_SETUP_B disabled) d22-32",
            config=w7b_c08_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7B_C09_swing_call_debit_5_10dte_decoupled",
            complexity_rank=9,
            description="W7B_C03 + decoupled 5_10_DTE debit spread (no spot T1/5m stop/ratchet)",
            config=w7b_c09_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7B_C10_hybrid_decoupled_credit35_vix15_debit510",
            complexity_rank=10,
            description="W7B_C09 + hybrid VIX>=15/IVR>=25 3_5 credit else decoupled 5_10 debit",
            config=w7b_c10_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W7B_C11_hybrid_decoupled_tick_fb_strike_touch",
            complexity_rank=11,
            description="W7B_C10 + TICK_OR_NON_TICK_FALLBACK + SHORT_STRIKE_TOUCH stop",
            config=w7b_c11_cfg,
        ),
    )
    return validate_unique_candidates(candidates)


def build_wave8a_hypothesis_grid(
    base_cfg: InstitutionalOptionsConfig,
) -> tuple[ShortDteCandidateSpec, ...]:
    """Build the 12 pre-registered Wave 8A small-account sizing & structure candidates."""
    w6_c02 = build_wave6a_hypothesis_grid(base_cfg)[2].config
    w8a_base = replace(
        w6_c02,
        account_equity=10_000.0,
        layer2=replace(
            w6_c02.layer2,
            enable_put_setup_a=True,
            enable_put_setup_b=True,
            enable_call_setup_a=True,
            enable_call_setup_b=True,
        ),
        layer3=replace(
            w6_c02.layer3,
            call_structure_mode="DEFAULT",
            call_dte_tier_override=None,
            credit_dte_tier_override=None,
            allow_high_iv_put_debit_spread=True,
            allow_high_iv_call_debit_spread=True,
            high_iv_rank_threshold=60.0,
        ),
        risk=replace(
            w6_c02.risk,
            sizing_mode="NOTIONAL_ALLOC",
            put_stop_risk_pct=None,
            call_stop_risk_pct=None,
            max_position_notional_pct=None,
            eod_unlocked_flatten_mode="SELECTIVE",
            allow_selective_trend_window=False,
        ),
    )
    w8a_c00_cfg = replace(
        w8a_base,
        layer1=replace(w8a_base.layer1, positive_gex_sizing_mult=0.90),
        risk=replace(
            w8a_base.risk,
            put_alloc_pct=0.050,
            put_alloc_max_pct=0.060,
            call_alloc_pct=0.052,
            call_alloc_max_pct=0.060,
            global_daily_drawdown_pct=0.030,
        ),
    )
    w8a_c01_cfg = replace(
        w8a_base,
        layer1=replace(w8a_base.layer1, positive_gex_sizing_mult=0.70),
        risk=replace(
            w8a_base.risk,
            put_alloc_pct=0.065,
            put_alloc_max_pct=0.080,
            call_alloc_pct=0.0625,
            call_alloc_max_pct=0.075,
            global_daily_drawdown_pct=0.035,
        ),
    )
    w8a_c02_cfg = replace(
        w8a_c00_cfg,
        layer2=replace(w8a_c00_cfg.layer2, enable_call_setup_b=False),
    )
    w8a_c03_cfg = replace(
        w8a_c01_cfg,
        layer2=replace(w8a_c01_cfg.layer2, enable_call_setup_b=False),
    )
    w8a_c04_cfg = replace(
        w8a_c02_cfg,
        risk=replace(w8a_c02_cfg.risk, eod_unlocked_flatten_mode="ALL"),
    )
    w8a_c05_cfg = replace(
        w8a_c03_cfg,
        risk=replace(w8a_c03_cfg.risk, eod_unlocked_flatten_mode="ALL"),
    )
    w8a_c06_cfg = replace(
        w8a_c02_cfg,
        layer3=replace(w8a_c02_cfg.layer3, allow_high_iv_put_debit_spread=False),
    )
    w8a_c07_cfg = replace(
        w8a_c03_cfg,
        layer3=replace(w8a_c03_cfg.layer3, allow_high_iv_put_debit_spread=False),
    )
    w8a_c08_cfg = replace(
        w8a_c07_cfg,
        layer3=replace(w8a_c07_cfg.layer3, allow_high_iv_call_debit_spread=False),
    )
    w8a_c09_cfg = replace(
        w8a_c03_cfg,
        layer3=replace(w8a_c03_cfg.layer3, high_iv_rank_threshold=85.0),
    )
    w8a_c10_cfg = replace(
        w8a_c06_cfg,
        layer1=replace(w8a_c06_cfg.layer1, positive_gex_sizing_mult=0.90),
        risk=replace(
            w8a_c06_cfg.risk,
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.0125,
            call_stop_risk_pct=0.0110,
            max_position_notional_pct=0.070,
            global_daily_drawdown_pct=0.030,
        ),
    )
    w8a_c11_cfg = replace(
        w8a_c07_cfg,
        layer1=replace(w8a_c07_cfg.layer1, positive_gex_sizing_mult=0.70),
        risk=replace(
            w8a_c07_cfg.risk,
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.0160,
            call_stop_risk_pct=0.0125,
            max_position_notional_pct=0.080,
            global_daily_drawdown_pct=0.035,
        ),
    )

    candidates = (
        ShortDteCandidateSpec(
            candidate_id="W8A_C00_w6c02_10k_tier1_control",
            complexity_rank=0,
            description="W6_C02 $10k Tier 1 control (pos_gex 0.90, put 5.0%/call 5.2%, DD 3.0%)",
            config=w8a_c00_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8A_C01_w6c02_10k_tier2_parity",
            complexity_rank=1,
            description="W6_C02 $10k Tier 2 parity (pos_gex 0.70, put 6.5%/call 6.25%, DD 3.5%)",
            config=w8a_c01_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8A_C02_tier1_no_call_b",
            complexity_rank=2,
            description="W8A_C00 + enable_call_setup_b=False",
            config=w8a_c02_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8A_C03_tier2_no_call_b",
            complexity_rank=3,
            description="W8A_C01 + enable_call_setup_b=False",
            config=w8a_c03_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8A_C04_tier1_eod_all",
            complexity_rank=4,
            description="W8A_C02 + eod_unlocked_flatten_mode=ALL",
            config=w8a_c04_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8A_C05_tier2_eod_all",
            complexity_rank=5,
            description="W8A_C03 + eod_unlocked_flatten_mode=ALL",
            config=w8a_c05_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8A_C06_tier1_no_put_ds",
            complexity_rank=6,
            description="W8A_C02 + allow_high_iv_put_debit_spread=False",
            config=w8a_c06_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8A_C07_tier2_no_put_ds",
            complexity_rank=7,
            description="W8A_C03 + allow_high_iv_put_debit_spread=False",
            config=w8a_c07_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8A_C08_tier2_long_only_all",
            complexity_rank=8,
            description="W8A_C07 + allow_high_iv_call_debit_spread=False",
            config=w8a_c08_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8A_C09_tier2_ivr85_ds",
            complexity_rank=9,
            description="W8A_C03 + high_iv_rank_threshold=85.0",
            config=w8a_c09_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8A_C10_stoprisk_125_cap70",
            complexity_rank=10,
            description="W8A_C06 + STOP_RISK_PCT (put 1.25%/call 1.10%, cap 7.0%, pos_gex 0.90)",
            config=w8a_c10_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8A_C11_stoprisk_160_cap80",
            complexity_rank=11,
            description="W8A_C07 + STOP_RISK_PCT (put 1.60%/call 1.25%, cap 8.0%, pos_gex 0.70)",
            config=w8a_c11_cfg,
        ),
    )
    return validate_unique_candidates(candidates)


def build_wave8b_hypothesis_grid(
    base_cfg: InstitutionalOptionsConfig,
) -> tuple[ShortDteCandidateSpec, ...]:
    """Build the pre-registered 12-candidate Wave 8B VPA hypothesis grid."""
    w8a_grid = build_wave8a_hypothesis_grid(base_cfg)

    def _pin_defaults(cfg: InstitutionalOptionsConfig) -> InstitutionalOptionsConfig:
        return replace(
            cfg,
            layer2=replace(
                cfg.layer2,
                vpa_spread_lookback_bars=20,
                vpa_spread_min_periods=5,
                enable_put_setup_a_vpa_upthrust=False,
                put_setup_a_upthrust_min_upper_wick=0.50,
                put_setup_a_upthrust_max_clv=0.35,
                put_setup_a_upthrust_min_rvol=1.25,
                call_setup_b_orb_min_clv=None,
                call_setup_b_orb_min_spread_ratio=None,
                call_setup_b_orb_max_upper_wick=None,
                call_setup_b_pullback_require_volume_dryup=False,
                vwap_pullback_cooldown_bars=None,
                put_setup_b_require_retest_volume_dryup=False,
                call_setup_a_sweep_min_rvol=0.0,
                enable_call_setup_a_stopping_hammer=False,
                call_setup_a_hammer_min_lower_wick=0.55,
                call_setup_a_hammer_min_clv=0.65,
                call_setup_a_hammer_min_rvol=1.50,
            ),
            layer3=replace(cfg.layer3, allow_high_iv_put_debit_spread=True),
            risk=replace(
                cfg.risk,
                enable_vpa_climax_profit_lock=False,
                vpa_climax_min_gain_pct=0.28,
                vpa_climax_min_rvol=1.60,
                vpa_climax_reversal_wick_min=0.50,
                vpa_climax_stall_max_spread_ratio=0.65,
                enable_vpa_anomaly_scratch=False,
                vpa_scratch_max_elapsed_minutes=20.0,
                vpa_scratch_min_loss_pct=-0.06,
                vpa_scratch_min_rvol=1.50,
            ),
        )

    w8b_c00_cfg = _pin_defaults(w8a_grid[0].config)
    w8b_c01_cfg = _pin_defaults(w8a_grid[2].config)

    c02_l2 = replace(
        w8b_c00_cfg.layer2,
        call_setup_b_orb_min_clv=0.65,
        call_setup_b_orb_min_spread_ratio=0.90,
        call_setup_b_orb_max_upper_wick=0.35,
        call_setup_b_pullback_require_volume_dryup=True,
    )
    w8b_c02_cfg = replace(w8b_c00_cfg, layer2=c02_l2)

    w8b_c03_cfg = replace(
        w8b_c01_cfg,
        layer2=replace(
            w8b_c01_cfg.layer2,
            enable_put_setup_a_vpa_upthrust=True,
            put_setup_a_upthrust_min_upper_wick=0.50,
            put_setup_a_upthrust_max_clv=0.35,
            put_setup_a_upthrust_min_rvol=1.25,
        ),
    )

    w8b_c04_cfg = replace(
        w8b_c01_cfg,
        layer2=replace(
            w8b_c01_cfg.layer2,
            put_setup_b_require_retest_volume_dryup=True,
            call_setup_a_sweep_min_rvol=1.30,
            enable_call_setup_a_stopping_hammer=True,
            call_setup_a_hammer_min_lower_wick=0.55,
            call_setup_a_hammer_min_clv=0.65,
            call_setup_a_hammer_min_rvol=1.50,
        ),
    )

    w8b_c05_cfg = replace(
        w8b_c02_cfg,
        layer2=replace(
            w8b_c02_cfg.layer2,
            enable_put_setup_a_vpa_upthrust=True,
            put_setup_a_upthrust_min_upper_wick=0.50,
            put_setup_a_upthrust_max_clv=0.35,
            put_setup_a_upthrust_min_rvol=1.25,
            put_setup_b_require_retest_volume_dryup=True,
            call_setup_a_sweep_min_rvol=1.30,
            enable_call_setup_a_stopping_hammer=True,
            call_setup_a_hammer_min_lower_wick=0.55,
            call_setup_a_hammer_min_clv=0.65,
            call_setup_a_hammer_min_rvol=1.50,
        ),
    )

    w8b_c06_cfg = replace(
        w8b_c01_cfg,
        risk=replace(
            w8b_c01_cfg.risk,
            enable_vpa_climax_profit_lock=True,
            vpa_climax_min_gain_pct=0.28,
            vpa_climax_min_rvol=1.60,
            vpa_climax_reversal_wick_min=0.50,
            vpa_climax_stall_max_spread_ratio=0.65,
        ),
    )

    w8b_c07_cfg = replace(
        w8b_c01_cfg,
        risk=replace(
            w8b_c01_cfg.risk,
            enable_vpa_anomaly_scratch=True,
            vpa_scratch_max_elapsed_minutes=20.0,
            vpa_scratch_min_loss_pct=-0.06,
            vpa_scratch_min_rvol=1.50,
        ),
    )

    w8b_c08_cfg = replace(
        w8b_c06_cfg,
        risk=replace(
            w8b_c06_cfg.risk,
            enable_vpa_anomaly_scratch=True,
            vpa_scratch_max_elapsed_minutes=20.0,
            vpa_scratch_min_loss_pct=-0.06,
            vpa_scratch_min_rvol=1.50,
        ),
    )

    w8b_c09_cfg = replace(
        w8b_c05_cfg,
        risk=replace(
            w8b_c05_cfg.risk,
            enable_vpa_climax_profit_lock=True,
            vpa_climax_min_gain_pct=0.28,
            vpa_climax_min_rvol=1.60,
            vpa_climax_reversal_wick_min=0.50,
            vpa_climax_stall_max_spread_ratio=0.65,
        ),
    )

    w8b_c10_cfg = replace(
        w8b_c05_cfg,
        layer2=replace(w8b_c05_cfg.layer2, vwap_pullback_cooldown_bars=6),
        risk=w8b_c08_cfg.risk,
    )

    w8b_c11_cfg = replace(
        w8b_c10_cfg,
        risk=replace(
            w8b_c10_cfg.risk,
            eod_unlocked_flatten_mode="ALL",
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.0125,
            call_stop_risk_pct=0.0110,
            max_position_notional_pct=0.070,
        ),
    )

    candidates = (
        ShortDteCandidateSpec(
            candidate_id="W8B_C00_w8ac00_10k_tier1_control",
            complexity_rank=0,
            description="W8A_C00 $10k Tier 1 baseline control with Wave 8B defaults pinned",
            config=w8b_c00_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8B_C01_w8ac02_no_call_b_control",
            complexity_rank=1,
            description="W8A_C02 $10k Tier 1 no-CALL-B baseline control with Wave 8B defaults",
            config=w8b_c01_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8B_C02_call_b_vpa_effort_filter",
            complexity_rank=2,
            description="W8B_C00 + CALL_SETUP_B ORB effort & pullback dry-up VPA filters",
            config=w8b_c02_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8B_C03_put_a_vpa_upthrust",
            complexity_rank=3,
            description="W8B_C01 + PUT_SETUP_A VPA upthrust rejection entry",
            config=w8b_c03_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8B_C04_retest_dryup_stopping_hammer",
            complexity_rank=4,
            description="W8B_C01 + PUT_B retest dry-up + CALL_A sweep RVOL & stopping hammer",
            config=w8b_c04_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8B_C05_vpa_entry_suite_full",
            complexity_rank=5,
            description="W8B_C02 + C03 upthrust + C04 retest dry-up & stopping hammer",
            config=w8b_c05_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8B_C06_climax_profit_lock_only",
            complexity_rank=6,
            description="W8B_C01 + VPA climax profit lock exit on 1-lot post-T1 runner",
            config=w8b_c06_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8B_C07_anomaly_scratch_only",
            complexity_rank=7,
            description="W8B_C01 + VPA anomaly scratch exit on early opposing absorption",
            config=w8b_c07_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8B_C08_climax_lock_plus_scratch",
            complexity_rank=8,
            description="W8B_C06 + VPA anomaly scratch exit",
            config=w8b_c08_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8B_C09_vpa_entries_plus_climax_lock",
            complexity_rank=9,
            description="W8B_C05 + VPA climax profit lock exit",
            config=w8b_c09_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8B_C10_vpa_full_post_pdt_reentry",
            complexity_rank=10,
            description="W8B_C05 + C08 VPA exits + vwap_pullback_cooldown_bars=6",
            config=w8b_c10_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W8B_C11_vpa_full_eod_all_stoprisk",
            complexity_rank=11,
            description="W8B_C10 + EOD ALL flatten + STOP_RISK_PCT (1.25%/1.10%, cap 7.0%)",
            config=w8b_c11_cfg,
        ),
    )
    return validate_unique_candidates(candidates)


def build_wave9_hypothesis_grid(
    base_cfg: InstitutionalOptionsConfig,
) -> tuple[ShortDteCandidateSpec, ...]:
    """Build the 12 pre-registered Wave 9 SPY/QQQ/IWM multi-year hypothesis candidates."""
    w8b_grid = build_wave8b_hypothesis_grid(base_cfg)
    merged_opex = tuple(
        sorted(
            {
                d.strip()
                for d in (*WAVE9_PRE2025_06_OPEX_DATES, *base_cfg.opex_dates)
                if d.strip()
            }
        )
    )
    seen_catalysts: dict[tuple[pd.Timestamp, str], MacroCatalyst] = {}
    for catalyst in (*WAVE9_PRE2025_06_MACRO_CATALYSTS_ET, *base_cfg.macro_catalysts_et):
        key = (to_et_timestamp(catalyst.timestamp_et), catalyst.name)
        if key not in seen_catalysts:
            seen_catalysts[key] = catalyst
    merged_catalysts = tuple(
        seen_catalysts[k] for k in sorted(seen_catalysts, key=lambda item: (item[0], item[1]))
    )

    def _pin_wave9_base(cfg: InstitutionalOptionsConfig) -> InstitutionalOptionsConfig:
        return replace(
            cfg,
            account_equity=10_000.0,
            primary_symbols=("SPY", "QQQ", "IWM"),
            opex_dates=merged_opex,
            macro_catalysts_et=merged_catalysts,
            layer2=replace(
                cfg.layer2,
                rvol_epoch_reset_dates=(),
                macro_pivot_stop_buffer_dollars=1.0,
                enable_put_setup_a_vpa_upthrust=False,
            ),
            layer3=replace(
                cfg.layer3,
                max_option_spread_pct_of_mid=0.02,
                spread_width_min_dollars=5.0,
                spread_width_max_dollars=10.0,
                allow_high_iv_put_debit_spread=True,
            ),
            risk=replace(
                cfg.risk,
                runner_lock_min_width=3.0,
                runner_lock_max_width=5.0,
                enable_vpa_climax_profit_lock=False,
                eod_unlocked_flatten_mode="SELECTIVE",
                max_concurrent_same_direction=1,
                same_bar_symbol_priority="PRIMARY_ORDER",
            ),
        )

    w9_c00_cfg = _pin_wave9_base(w8b_grid[0].config)
    w9_c01_cfg = _pin_wave9_base(w8b_grid[1].config)

    w9_c02_cfg = replace(
        w9_c00_cfg,
        layer2=replace(
            w9_c00_cfg.layer2,
            call_setup_b_orb_min_clv=0.65,
            call_setup_b_orb_min_spread_ratio=0.90,
            call_setup_b_orb_max_upper_wick=0.35,
            call_setup_b_pullback_require_volume_dryup=True,
        ),
    )
    w9_c03_cfg = replace(
        w9_c01_cfg,
        layer2=replace(
            w9_c01_cfg.layer2,
            put_setup_b_require_retest_volume_dryup=True,
        ),
    )
    w9_c04_cfg = replace(
        w9_c03_cfg,
        layer2=replace(
            w9_c03_cfg.layer2,
            call_setup_a_sweep_min_rvol=1.30,
            enable_call_setup_a_stopping_hammer=True,
            call_setup_a_hammer_min_lower_wick=0.55,
            call_setup_a_hammer_min_clv=0.65,
            call_setup_a_hammer_min_rvol=1.50,
        ),
    )
    w9_c05_cfg = replace(
        w9_c01_cfg,
        risk=replace(
            w9_c01_cfg.risk,
            enable_vpa_anomaly_scratch=True,
            vpa_scratch_max_elapsed_minutes=20.0,
            vpa_scratch_min_loss_pct=-0.06,
            vpa_scratch_min_rvol=1.50,
        ),
    )
    w9_c06_cfg = replace(
        w9_c01_cfg,
        layer3=replace(
            w9_c01_cfg.layer3,
            max_option_spread_pct_of_mid=0.03,
        ),
    )
    w9_c07_cfg = replace(
        w9_c06_cfg,
        layer2=replace(
            w9_c06_cfg.layer2,
            macro_pivot_stop_buffer_dollars=0.50,
        ),
        layer3=replace(
            w9_c06_cfg.layer3,
            spread_width_min_dollars=2.0,
        ),
    )
    w9_c08_cfg = replace(
        w9_c02_cfg,
        layer2=replace(
            w9_c02_cfg.layer2,
            put_setup_b_require_retest_volume_dryup=True,
        ),
        risk=w9_c05_cfg.risk,
    )
    w9_c09_cfg = replace(
        w9_c07_cfg,
        layer2=replace(
            w9_c07_cfg.layer2,
            put_setup_b_require_retest_volume_dryup=True,
        ),
        risk=w9_c05_cfg.risk,
    )
    w9_c10_cfg = replace(
        w9_c09_cfg,
        risk=replace(
            w9_c09_cfg.risk,
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.0125,
            call_stop_risk_pct=0.0110,
            max_position_notional_pct=0.070,
        ),
    )
    w9_c11_cfg = replace(
        w9_c08_cfg,
        layer2=replace(
            w9_c08_cfg.layer2,
            macro_pivot_stop_buffer_dollars=0.50,
            vwap_pullback_cooldown_bars=6,
        ),
        layer3=replace(
            w9_c08_cfg.layer3,
            max_option_spread_pct_of_mid=0.03,
            spread_width_min_dollars=2.0,
        ),
        risk=replace(
            w9_c08_cfg.risk,
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.0125,
            call_stop_risk_pct=0.0110,
            max_position_notional_pct=0.060,
            max_concurrent_same_direction=2,
        ),
    )

    candidates = (
        ShortDteCandidateSpec(
            candidate_id="W9_C00_trio_10k_tier1_control",
            complexity_rank=0,
            description="W8B_C00 SPY/QQQ/IWM $10k Tier 1 control with Wave 9 base pinned",
            config=w9_c00_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W9_C01_trio_10k_no_call_b_control",
            complexity_rank=1,
            description="W8B_C01 SPY/QQQ/IWM $10k Tier 1 no-CALL-B control with Wave 9 base pinned",
            config=w9_c01_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W9_C02_trio_call_b_vpa_effort",
            complexity_rank=2,
            description="W9_C00 + CALL_SETUP_B ORB effort & pullback dry-up VPA filters",
            config=w9_c02_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W9_C03_trio_put_b_fixed_retest_dryup",
            complexity_rank=3,
            description="W9_C01 + fixed PUT_SETUP_B retest volume dry-up check",
            config=w9_c03_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W9_C04_trio_retest_dryup_plus_call_a_vpa",
            complexity_rank=4,
            description="W9_C03 + CALL_SETUP_A sweep RVOL & stopping hammer VPA filters",
            config=w9_c04_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W9_C05_trio_vpa_anomaly_scratch",
            complexity_rank=5,
            description="W9_C01 + VPA anomaly scratch exit on early opposing absorption",
            config=w9_c05_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W9_C06_trio_iwm_spread_pct_03",
            complexity_rank=6,
            description="W9_C01 + max_option_spread_pct_of_mid=0.03",
            config=w9_c06_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W9_C07_trio_iwm_microstructure_full",
            complexity_rank=7,
            description="W9_C06 + spread_width_min_dollars=2.0 + macro_pivot_stop_buffer=$0.50",
            config=w9_c07_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W9_C08_trio_vpa_clean_suite",
            complexity_rank=8,
            description="W9_C02 + PUT_SETUP_B retest dry-up + VPA anomaly scratch exit",
            config=w9_c08_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W9_C09_trio_iwm_micro_plus_vpa_clean",
            complexity_rank=9,
            description="W9_C07 + PUT_SETUP_B retest dry-up + VPA anomaly scratch exit",
            config=w9_c09_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W9_C10_trio_stoprisk_125_cap70",
            complexity_rank=10,
            description="W9_C09 + STOP_RISK_PCT (put 1.25%/call 1.10%, cap 7.0%)",
            config=w9_c10_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W9_C11_trio_stoprisk_2slot_conc",
            complexity_rank=11,
            description="W9_C08 + IWM micro + cooldown 6 + STOP_RISK_PCT (cap 6.0%, 2 slots)",
            config=w9_c11_cfg,
        ),
    )
    return validate_unique_candidates(candidates)


def resolve_required_bar_symbols(
    primary_symbols: Sequence[str],
    *,
    confirmation_symbols: Sequence[str | None] = (),
) -> tuple[str, ...]:
    """Return normalized symbols plus cross-symbol SMT confirmation dependencies."""
    ordered = list(
        dict.fromkeys(s.strip().upper() for s in primary_symbols if s and s.strip())
    )
    if "SPY" in ordered and "QQQ" not in ordered:
        ordered.append("QQQ")
    if any(sym != "SPY" for sym in ordered) and "SPY" not in ordered:
        ordered.append("SPY")
    for raw_conf in confirmation_symbols:
        if raw_conf is None:
            continue
        conf = raw_conf.strip().upper()
        if conf and conf not in ordered:
            ordered.append(conf)
    return tuple(ordered)


def build_wave10_hypothesis_grid(
    base_cfg: InstitutionalOptionsConfig,
) -> tuple[ShortDteCandidateSpec, ...]:
    """Build the 12-candidate Wave 10 grid across (SPY, QQQ) and (SPY,) legs."""
    w9_grid = build_wave9_hypothesis_grid(base_cfg)
    w9_c01 = w9_grid[1].config

    w10_c00_cfg = replace(
        w9_c01,
        primary_symbols=("SPY", "QQQ"),
        layer1=replace(
            w9_c01.layer1,
            min_vix_entry=16.0,
            max_vix_entry=25.0,
            min_vix_entry_call=13.5,
            exempt_bull_trend_calls_from_positive_gex=False,
        ),
        layer2=replace(
            w9_c01.layer2,
            enable_call_setup_a=True,
            enable_call_setup_b=False,
            call_max_vix_vwap_ratio=1.0,
            call_setup_a_sweep_min_rvol=0.0,
            enable_call_setup_a_stopping_hammer=False,
            put_setup_b_require_retest_volume_dryup=False,
        ),
        risk=replace(
            w9_c01.risk,
            call_single_contract_ratchet_arm_pct=None,
            call_single_contract_ratchet_floor_pct=None,
            sizing_mode="NOTIONAL_ALLOC",
            put_stop_risk_pct=None,
            call_stop_risk_pct=None,
            max_position_notional_pct=None,
        ),
    )
    w10_c01_cfg = replace(
        w10_c00_cfg,
        layer1=replace(w10_c00_cfg.layer1, min_vix_entry_call=11.5),
    )
    w10_c02_cfg = replace(
        w10_c01_cfg,
        layer1=replace(w10_c01_cfg.layer1, exempt_bull_trend_calls_from_positive_gex=True),
    )
    w10_c03_cfg = replace(
        w10_c02_cfg,
        risk=replace(
            w10_c02_cfg.risk,
            call_single_contract_ratchet_arm_pct=0.25,
            call_single_contract_ratchet_floor_pct=0.12,
        ),
    )
    w10_c04_cfg = replace(
        w10_c03_cfg,
        layer2=replace(
            w10_c03_cfg.layer2,
            call_setup_a_sweep_min_rvol=0.0,
            enable_call_setup_a_stopping_hammer=True,
            call_setup_a_hammer_min_lower_wick=0.55,
            call_setup_a_hammer_min_clv=0.65,
            call_setup_a_hammer_min_rvol=1.50,
            put_setup_b_require_retest_volume_dryup=True,
        ),
    )
    w10_c05_cfg = replace(
        w10_c03_cfg,
        risk=replace(
            w10_c03_cfg.risk,
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.0150,
            call_stop_risk_pct=0.0120,
            max_position_notional_pct=0.065,
        ),
    )

    candidates = (
        ShortDteCandidateSpec(
            candidate_id="W10_C00_2sym_no_call_b_control",
            complexity_rank=0,
            description="W9_C01 anchored on SPY+QQQ with pinned guardrails",
            config=w10_c00_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W10_C01_2sym_call_a_vix115",
            complexity_rank=1,
            description="W10_C00 + min_vix_entry_call=11.5",
            config=w10_c01_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W10_C02_2sym_call_a_vix115_posgex",
            complexity_rank=2,
            description="W10_C01 + exempt_bull_trend_calls_from_positive_gex=True",
            config=w10_c02_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W10_C03_2sym_call_a_unlock_ratchet25",
            complexity_rank=3,
            description="W10_C02 + call single-contract ratchet arm=0.25/floor=0.12",
            config=w10_c03_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W10_C04_2sym_call_a_hammer_put_b_dryup",
            complexity_rank=4,
            description="W10_C03 + CALL_SETUP_A stopping hammer + PUT_SETUP_B retest dry-up",
            config=w10_c04_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W10_C05_2sym_call_a_unlock_stoprisk150",
            complexity_rank=5,
            description="W10_C03 + STOP_RISK_PCT (put 1.50%/call 1.20%, cap 6.5%)",
            config=w10_c05_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W10_C06_spy_no_call_b_control",
            complexity_rank=6,
            description="SPY-only leg of W10_C00",
            config=replace(w10_c00_cfg, primary_symbols=("SPY",)),
        ),
        ShortDteCandidateSpec(
            candidate_id="W10_C07_spy_call_a_vix115",
            complexity_rank=7,
            description="SPY-only leg of W10_C01",
            config=replace(w10_c01_cfg, primary_symbols=("SPY",)),
        ),
        ShortDteCandidateSpec(
            candidate_id="W10_C08_spy_call_a_vix115_posgex",
            complexity_rank=8,
            description="SPY-only leg of W10_C02",
            config=replace(w10_c02_cfg, primary_symbols=("SPY",)),
        ),
        ShortDteCandidateSpec(
            candidate_id="W10_C09_spy_call_a_unlock_ratchet25",
            complexity_rank=9,
            description="SPY-only leg of W10_C03",
            config=replace(w10_c03_cfg, primary_symbols=("SPY",)),
        ),
        ShortDteCandidateSpec(
            candidate_id="W10_C10_spy_call_a_hammer_put_b_dryup",
            complexity_rank=10,
            description="SPY-only leg of W10_C04",
            config=replace(w10_c04_cfg, primary_symbols=("SPY",)),
        ),
        ShortDteCandidateSpec(
            candidate_id="W10_C11_spy_call_a_unlock_stoprisk150",
            complexity_rank=11,
            description="SPY-only leg of W10_C05",
            config=replace(w10_c05_cfg, primary_symbols=("SPY",)),
        ),
    )
    return validate_unique_candidates(candidates)


def build_wave11_hypothesis_grid(
    base_cfg: InstitutionalOptionsConfig,
) -> tuple[ShortDteCandidateSpec, ...]:
    """Build the 12-candidate Wave 11 orthogonal SPY hypothesis grid."""
    w10_c06 = build_wave10_hypothesis_grid(base_cfg)[6].config

    w11_c00_cfg = replace(
        w10_c06,
        layer1=replace(
            w10_c06.layer1,
            block_positive_gex_entries=False,
            use_paired_daily_trend_on_single_primary=False,
            positive_gex_min_iv_term_ratio=None,
            min_put_iv_term_ratio=None,
        ),
        layer2=replace(
            w10_c06.layer2,
            confirmation_symbol=None,
            put_require_breadth_below_vwap=False,
            include_orl15_in_call_setup_a=False,
        ),
        layer3=replace(
            w10_c06.layer3,
            enforce_min_t1_room_on_profile_nodes=False,
        ),
    )
    w11_c01_cfg = replace(
        w11_c00_cfg,
        layer1=replace(
            w11_c00_cfg.layer1,
            use_paired_daily_trend_on_single_primary=True,
        ),
    )
    w11_c02_cfg = replace(
        w11_c01_cfg,
        layer1=replace(
            w11_c01_cfg.layer1,
            block_positive_gex_entries=True,
        ),
    )
    w11_c03_cfg = replace(
        w11_c01_cfg,
        layer1=replace(
            w11_c01_cfg.layer1,
            positive_gex_min_iv_term_ratio=1.00,
        ),
    )
    w11_c04_cfg = replace(
        w11_c01_cfg,
        layer2=replace(
            w11_c01_cfg.layer2,
            put_require_breadth_below_vwap=True,
        ),
    )
    w11_c05_cfg = replace(
        w11_c01_cfg,
        layer1=replace(
            w11_c01_cfg.layer1,
            min_put_iv_term_ratio=0.95,
            positive_gex_min_iv_term_ratio=1.00,
        ),
    )
    w11_c06_cfg = replace(
        w11_c02_cfg,
        layer3=replace(
            w11_c02_cfg.layer3,
            enforce_min_t1_room_on_profile_nodes=True,
        ),
    )
    w11_c07_cfg = replace(
        w11_c06_cfg,
        layer2=replace(
            w11_c06_cfg.layer2,
            include_orl15_in_call_setup_a=True,
        ),
    )
    w11_c08_cfg = replace(
        w11_c06_cfg,
        layer2=replace(
            w11_c06_cfg.layer2,
            put_require_breadth_below_vwap=True,
        ),
    )
    w11_c09_cfg = replace(
        w11_c08_cfg,
        layer2=replace(
            w11_c08_cfg.layer2,
            confirmation_symbol="XLK",
        ),
    )
    w11_c10_cfg = replace(
        w11_c06_cfg,
        risk=replace(
            w11_c06_cfg.risk,
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.0135,
            call_stop_risk_pct=0.0120,
            max_position_notional_pct=0.055,
        ),
    )
    w11_c11_cfg = replace(
        w11_c09_cfg,
        layer2=replace(
            w11_c09_cfg.layer2,
            include_orl15_in_call_setup_a=True,
        ),
        risk=replace(
            w11_c09_cfg.risk,
            sizing_mode="STOP_RISK_PCT",
            put_stop_risk_pct=0.0135,
            call_stop_risk_pct=0.0120,
            max_position_notional_pct=0.055,
        ),
    )

    candidates = (
        ShortDteCandidateSpec(
            candidate_id="W11_C00_spy_legacy_sma_control",
            complexity_rank=0,
            description="W10_C06 SPY-only legacy SMA control with Wave 11 defaults pinned",
            config=w11_c00_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W11_C01_spy_paired_sma_control",
            complexity_rank=1,
            description="W11_C00 + use_paired_daily_trend_on_single_primary=True",
            config=w11_c01_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W11_C02_spy_block_pos_gex",
            complexity_rank=2,
            description="W11_C01 + block_positive_gex_entries=True",
            config=w11_c02_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W11_C03_spy_pos_gex_iv_backwardation",
            complexity_rank=3,
            description="W11_C01 + positive_gex_min_iv_term_ratio=1.00",
            config=w11_c03_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W11_C04_spy_put_rsp_breadth",
            complexity_rank=4,
            description="W11_C01 + put_require_breadth_below_vwap=True",
            config=w11_c04_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W11_C05_spy_chain_term_ratio_095",
            complexity_rank=5,
            description=(
                "W11_C01 + min_put_iv_term_ratio=0.95 + positive_gex_min_iv_term_ratio=1.00"
            ),
            config=w11_c05_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W11_C06_spy_floored_profile_t1",
            complexity_rank=6,
            description="W11_C02 + enforce_min_t1_room_on_profile_nodes=True",
            config=w11_c06_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W11_C07_spy_orl15_call_a_reclaim",
            complexity_rank=7,
            description="W11_C06 + include_orl15_in_call_setup_a=True",
            config=w11_c07_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W11_C08_spy_neg_gex_put_breadth_t1",
            complexity_rank=8,
            description="W11_C06 + put_require_breadth_below_vwap=True",
            config=w11_c08_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W11_C09_spy_xlk_confirmation_stack",
            complexity_rank=9,
            description="W11_C08 + confirmation_symbol='XLK'",
            config=w11_c09_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W11_C10_spy_clean_stoprisk_cap55",
            complexity_rank=10,
            description="W11_C06 + STOP_RISK_PCT (put 1.35%/call 1.20%, cap 5.5%)",
            config=w11_c10_cfg,
        ),
        ShortDteCandidateSpec(
            candidate_id="W11_C11_spy_full_orthogonal_xlk_stoprisk",
            complexity_rank=11,
            description=(
                "W11_C09 + include_orl15_in_call_setup_a + STOP_RISK_PCT (1.35%/1.20%, cap 5.5%)"
            ),
            config=w11_c11_cfg,
        ),
    )
    return validate_unique_candidates(candidates)


def select_modal_consensus_candidate(
    folds_df: pd.DataFrame,
    candidates: Sequence[ShortDteCandidateSpec],
) -> tuple[ShortDteCandidateSpec, int]:
    """Select the modal WFA fold winner breaking ties by lower complexity then recency."""
    cand_tuple = validate_unique_candidates(candidates)
    if folds_df.empty:
        raise ValueError("folds_df must be non-empty")
    if "selected_candidate_id" not in folds_df.columns:
        raise ValueError("folds_df must contain 'selected_candidate_id' column")

    by_id = {c.candidate_id: c for c in cand_tuple}
    win_counts: dict[str, int] = defaultdict(int)
    latest_fold_won: dict[str, int] = {}
    selected_ids = [str(v) for v in folds_df["selected_candidate_id"].tolist()]
    fold_indices = (
        [int(v) for v in folds_df["fold_index"].tolist()]
        if "fold_index" in folds_df.columns
        else list(range(len(selected_ids)))
    )

    for cid, fold_num in zip(selected_ids, fold_indices, strict=True):
        if cid not in by_id:
            raise ValueError(f"Unknown selected_candidate_id '{cid}' in folds_df")
        win_counts[cid] += 1
        prev_latest = latest_fold_won.get(cid)
        if prev_latest is None or fold_num > prev_latest:
            latest_fold_won[cid] = fold_num

    winners = [by_id[cid] for cid in win_counts]
    winner = max(
        winners,
        key=lambda c: (
            win_counts[c.candidate_id],
            -c.complexity_rank,
            latest_fold_won[c.candidate_id],
        ),
    )
    return winner, win_counts[winner.candidate_id]


@dataclass(frozen=True)
class ShortDteWalkForwardConfig:
    """Configuration for disjoint quarterly walk-forward validation."""

    train_quarters: int = 1
    anchored: bool = True
    min_is_trades: int = 15
    min_is_trades_per_quarter: int | None = None
    use_modified_sharpe: bool = False
    defensive_fallback_when_eligible_negative: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.train_quarters, bool) or self.train_quarters < 1:
            raise ValueError(f"train_quarters must be int >= 1, got {self.train_quarters}")
        if isinstance(self.min_is_trades, bool) or self.min_is_trades < 0:
            raise ValueError(f"min_is_trades must be int >= 0, got {self.min_is_trades}")
        if self.min_is_trades_per_quarter is not None and (
            isinstance(self.min_is_trades_per_quarter, bool)
            or self.min_is_trades_per_quarter < 1
        ):
            raise ValueError(
                "min_is_trades_per_quarter must be int >= 1 when set, "
                f"got {self.min_is_trades_per_quarter}"
            )
        if not isinstance(self.defensive_fallback_when_eligible_negative, bool):
            raise ValueError(
                "defensive_fallback_when_eligible_negative must be a bool, "
                f"got {self.defensive_fallback_when_eligible_negative!r}"
            )


@dataclass(frozen=True)
class QuarterlyWfaFold:
    """Single walk-forward fold with strictly disjoint train and test quarters."""

    fold_index: int
    train_quarters: tuple[QuarterSlice, ...]
    test_quarter: QuarterSlice


def build_quarterly_wfa_folds(
    quarters: Sequence[QuarterSlice],
    wf_cfg: ShortDteWalkForwardConfig,
) -> tuple[QuarterlyWfaFold, ...]:
    """Build chronological disjoint WFA folds with ``step == 1 quarter == test``."""
    q_tuple = validate_disjoint_quarters(quarters)
    if wf_cfg.train_quarters >= len(q_tuple):
        raise ValueError(
            f"train_quarters ({wf_cfg.train_quarters}) must be < len(quarters) ({len(q_tuple)})"
        )
    folds: list[QuarterlyWfaFold] = []
    for test_idx in range(wf_cfg.train_quarters, len(q_tuple)):
        train_start = 0 if wf_cfg.anchored else (test_idx - wf_cfg.train_quarters)
        train_slice = q_tuple[train_start:test_idx]
        test_q = q_tuple[test_idx]
        if date.fromisoformat(train_slice[-1].end_date) >= date.fromisoformat(test_q.start_date):
            raise ValueError("Train and test quarters must be strictly disjoint")
        folds.append(
            QuarterlyWfaFold(
                fold_index=len(folds) + 1,
                train_quarters=train_slice,
                test_quarter=test_q,
            )
        )
    return tuple(folds)


def compute_modified_sharpe_from_daily_returns(daily_rets: np.ndarray) -> float:
    """Compute annualized Israelsen (2005) modified Sharpe from daily returns."""
    arr = np.asarray(daily_rets, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return 0.0
    std_ret = float(np.std(arr, ddof=1))
    if not math.isfinite(std_ret) or std_ret <= 0.0:
        return 0.0
    mean_ret = float(np.mean(arr))
    if not math.isfinite(mean_ret):
        return 0.0
    if mean_ret >= 0.0:
        return float(math.sqrt(252.0) * mean_ret / std_ret)
    return float(math.sqrt(252.0) * (mean_ret * std_ret))


def _round_score_sharpe(val: float, *, modified: bool) -> float:
    if not math.isfinite(val):
        return 0.0
    if modified and val < 0.0:
        return float(f"{val:.4g}")
    return round(val, 4)


def compute_one_lot_metrics(
    trades: Sequence[TradeRecord],
    session_dates: Sequence[str],
    account_equity: float,
) -> dict[str, float]:
    """Compute path-independent 1-lot net P&L, profit factor, daily Sharpe, and mean R."""
    if not trades:
        return {
            "one_lot_net_pnl": 0.0,
            "one_lot_pf": 0.0,
            "one_lot_sharpe": 0.0,
            "one_lot_mod_sharpe": 0.0,
            "mean_r": 0.0,
        }
    one_lot_pnls = np.array(
        [
            t.net_pnl / float(max(1, t.contracts if t.contracts is not None else 1))
            for t in trades
        ],
        dtype=float,
    )
    r_vals = np.array([t.r_multiple for t in trades], dtype=float)
    gross_wins = float(np.sum(one_lot_pnls[one_lot_pnls > 0.0]))
    gross_losses = float(np.abs(np.sum(one_lot_pnls[one_lot_pnls < 0.0])))
    if gross_losses > 0.0:
        pf = gross_wins / gross_losses
    elif gross_wins > 0.0:
        pf = float("inf")
    else:
        pf = 0.0

    daily_map: dict[str, float] = defaultdict(float)
    for t, pnl_1l in zip(trades, one_lot_pnls.tolist(), strict=True):
        daily_map[t.session_date] += pnl_1l
    sorted_dates = sorted(dict.fromkeys(str(d) for d in session_dates))
    if account_equity > 0.0 and len(sorted_dates) >= 2:
        daily_rets = np.array(
            [daily_map.get(d, 0.0) / account_equity for d in sorted_dates],
            dtype=float,
        )
        std_ret = float(np.std(daily_rets, ddof=1))
        sharpe = (
            float(math.sqrt(252.0) * float(np.mean(daily_rets)) / std_ret)
            if std_ret > 0.0
            else 0.0
        )
        mod_sharpe = compute_modified_sharpe_from_daily_returns(daily_rets)
    else:
        sharpe = 0.0
        mod_sharpe = 0.0

    return {
        "one_lot_net_pnl": float(np.sum(one_lot_pnls)),
        "one_lot_pf": float(pf),
        "one_lot_sharpe": sharpe,
        "one_lot_mod_sharpe": mod_sharpe,
        "mean_r": float(np.mean(r_vals)),
    }


@dataclass(frozen=True)
class QuarterCandidateEval:
    """Cached single-(candidate, quarter) evaluation result."""

    candidate_id: str
    complexity_rank: int
    quarter: QuarterSlice
    result: InstitutionalBacktestResult
    one_lot_metrics: dict[str, float]


def _validate_workers(workers: int) -> int:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be an int >= 1, got {workers!r}")
    return workers


def _evaluate_quarter_worker(
    quarter: QuarterSlice,
    candidates: tuple[ShortDteCandidateSpec, ...],
    bars_5m_slice: dict[str, pd.DataFrame],
    bars_1m_slice: dict[str, pd.DataFrame] | None,
    vix_5m_slice: pd.DataFrame | None,
    tick_1m_slice: pd.DataFrame | None,
    breadth_5m_slice: pd.DataFrame | None,
    chain_spec: tuple[Path, float | None, float, bool, bool] | None,
    show_progress: bool,
) -> list[QuarterCandidateEval]:
    """Windows-spawn-picklable worker evaluating all candidates for one ``QuarterSlice``."""
    worker_chain_port: OptionChainPort | None = None
    if chain_spec is not None:
        data_dir, max_staleness, min_valid_ratio, same_session_only, enable_mmap = chain_spec
        worker_chain_port = HistoricalChainFileAdapter(
            data_dir,
            max_staleness_minutes=max_staleness,
            min_valid_quote_ratio=min_valid_ratio,
            same_session_only=same_session_only,
            enable_mmap_cache=enable_mmap,
        )

    out: list[QuarterCandidateEval] = []
    n_cands = len(candidates)
    for idx, cand in enumerate(candidates, start=1):
        if show_progress:
            print(
                f"[wfa-short-dte] [{quarter.name}] ({idx}/{n_cands}) "
                f"{cand.candidate_id} ({quarter.start_date}..{quarter.end_date})"
            )
        runner = InstitutionalShortDteRunner(cand.config, chain_port=worker_chain_port)
        res = runner.run(
            bars_5m_slice,
            bars_1m_by_symbol=bars_1m_slice,
            vix_5m=vix_5m_slice,
            tick_1m=tick_1m_slice,
            breadth_5m=breadth_5m_slice,
            start_date=quarter.start_date,
            end_date=quarter.end_date,
            show_progress=False,
        )
        sess_dates = (
            [str(d) for d in res.portfolio.equity_curve["session_date"].tolist()]
            if not res.portfolio.equity_curve.empty
            else []
        )
        one_lot = compute_one_lot_metrics(
            res.portfolio.trades,
            sess_dates,
            cand.config.account_equity,
        )
        out.append(
            QuarterCandidateEval(
                candidate_id=cand.candidate_id,
                complexity_rank=cand.complexity_rank,
                quarter=quarter,
                result=res,
                one_lot_metrics=one_lot,
            )
        )

    if isinstance(worker_chain_port, HistoricalChainFileAdapter):
        worker_chain_port.clear_materialized_cache()
    gc.collect()
    return out


def _evaluate_quarter_sequential(
    q: QuarterSlice,
    cand_tuple: tuple[ShortDteCandidateSpec, ...],
    bars_5m_by_symbol: Mapping[str, pd.DataFrame],
    *,
    bars_1m_by_symbol: Mapping[str, pd.DataFrame] | None,
    vix_5m: pd.DataFrame | None,
    tick_1m: pd.DataFrame | None,
    breadth_5m: pd.DataFrame | None,
    chain_port: OptionChainPort | None,
    show_progress: bool,
    done_start: int,
    total: int,
) -> list[QuarterCandidateEval]:
    out: list[QuarterCandidateEval] = []
    done = done_start
    for cand in cand_tuple:
        done += 1
        if show_progress:
            print(
                f"[wfa-short-dte] ({done}/{total}) {cand.candidate_id} | "
                f"{q.name} ({q.start_date}..{q.end_date})"
            )
        runner = InstitutionalShortDteRunner(cand.config, chain_port=chain_port)
        res = runner.run(
            bars_5m_by_symbol,
            bars_1m_by_symbol=bars_1m_by_symbol,
            vix_5m=vix_5m,
            tick_1m=tick_1m,
            breadth_5m=breadth_5m,
            start_date=q.start_date,
            end_date=q.end_date,
            show_progress=False,
        )
        sess_dates = (
            [str(d) for d in res.portfolio.equity_curve["session_date"].tolist()]
            if not res.portfolio.equity_curve.empty
            else []
        )
        one_lot = compute_one_lot_metrics(
            res.portfolio.trades,
            sess_dates,
            cand.config.account_equity,
        )
        out.append(
            QuarterCandidateEval(
                candidate_id=cand.candidate_id,
                complexity_rank=cand.complexity_rank,
                quarter=q,
                result=res,
                one_lot_metrics=one_lot,
            )
        )
    if isinstance(chain_port, HistoricalChainFileAdapter):
        chain_port.clear_materialized_cache()
    gc.collect()
    return out


def evaluate_candidates_by_quarter(
    candidates: Sequence[ShortDteCandidateSpec],
    quarters: Sequence[QuarterSlice],
    bars_5m_by_symbol: Mapping[str, pd.DataFrame],
    *,
    bars_1m_by_symbol: Mapping[str, pd.DataFrame] | None = None,
    vix_5m: pd.DataFrame | None = None,
    tick_1m: pd.DataFrame | None = None,
    breadth_5m: pd.DataFrame | None = None,
    chain_port: OptionChainPort | None = None,
    chain_dir: Path | str | None = None,
    workers: int = 1,
    show_progress: bool = False,
) -> dict[tuple[str, str], QuarterCandidateEval]:
    """Evaluate every ``(candidate, quarter)`` pair once with hard ``end_date`` truncation."""
    validated_workers = _validate_workers(workers)
    cand_tuple = validate_unique_candidates(candidates)
    q_tuple = validate_disjoint_quarters(quarters)
    cand_jsons = [_serialize_config_for_rust(c.config) for c in cand_tuple]

    norm_bars_5m = {sym: _normalize_et_df(df) for sym, df in bars_5m_by_symbol.items()}
    norm_bars_1m = (
        {sym: _normalize_et_df(df) for sym, df in bars_1m_by_symbol.items()}
        if bars_1m_by_symbol is not None
        else None
    )
    norm_vix_5m = _normalize_et_df(vix_5m) if vix_5m is not None else None
    norm_tick_1m = _normalize_et_df(tick_1m) if tick_1m is not None else None
    norm_breadth_5m = _normalize_et_df(breadth_5m) if breadth_5m is not None else None

    all_syms = tuple(
        s
        for s in dict.fromkeys(
            [
                *(
                    sym.strip().upper()
                    for cand in cand_tuple
                    for sym in cand.config.primary_symbols
                    if sym and sym.strip()
                ),
                *(
                    cand.config.layer2.confirmation_symbol.strip().upper()
                    for cand in cand_tuple
                    if cand.config.layer2.confirmation_symbol
                ),
                "SPY",
                "QQQ",
                *(sym.strip().upper() for sym in norm_bars_5m if sym and sym.strip()),
            ]
        )
        if s
    )

    by_key: dict[tuple[str, str], QuarterCandidateEval] = {}
    if (
        InstitutionalShortDteRunner is _ORIG_INSTITUTIONAL_RUNNER
        and InstitutionalShortDteRunner.run is _ORIG_INSTITUTIONAL_RUNNER_RUN
    ):
        temp_hist_port: HistoricalChainFileAdapter | None = None
        rust_port: OptionChainPort | None = chain_port
        if chain_port is None and chain_dir is not None:
            temp_hist_port = HistoricalChainFileAdapter(Path(chain_dir))
            rust_port = temp_hist_port
        try:
            if can_use_rust_short_dte_kernel(rust_port, all_syms):
                universe = _build_rust_short_dte_universe(
                    norm_bars_5m,
                    norm_bars_1m,
                    norm_vix_5m,
                    norm_tick_1m,
                    norm_breadth_5m,
                    rust_port,
                    all_syms,
                )
                if universe is not None:
                    quarter_tuples = [
                        (
                            q.name,
                            _date_to_ymd(date.fromisoformat(q.start_date)),
                            _date_to_ymd(date.fromisoformat(q.end_date)),
                        )
                        for q in q_tuple
                    ]
                    try:
                        cells = run_short_dte_wfa_grid_fast(
                            universe,
                            quarter_tuples,
                            cand_jsons,
                            workers=validated_workers,
                        )
                    finally:
                        del universe
                    q_by_name = {q.name: q for q in q_tuple}
                    total_cells = len(cells)
                    for done_idx, (q_name, cand_idx, sim_out) in enumerate(cells, start=1):
                        cand = cand_tuple[cand_idx]
                        q = q_by_name[q_name]
                        if show_progress:
                            print(
                                f"[wfa-short-dte] ({done_idx}/{total_cells}) {cand.candidate_id} | "
                                f"{q.name} ({q.start_date}..{q.end_date})"
                            )
                        res = reconstruct_short_dte_result_from_rust(sim_out, cand.config)
                        sess_dates = (
                            [str(d) for d in res.portfolio.equity_curve["session_date"].tolist()]
                            if not res.portfolio.equity_curve.empty
                            else []
                        )
                        one_lot = compute_one_lot_metrics(
                            res.portfolio.trades,
                            sess_dates,
                            cand.config.account_equity,
                        )
                        by_key[(cand.candidate_id, q.name)] = QuarterCandidateEval(
                            candidate_id=cand.candidate_id,
                            complexity_rank=cand.complexity_rank,
                            quarter=q,
                            result=res,
                            one_lot_metrics=one_lot,
                        )
                    return {
                        (cand.candidate_id, q.name): by_key[(cand.candidate_id, q.name)]
                        for cand in cand_tuple
                        for q in q_tuple
                    }
        finally:
            if isinstance(rust_port, HistoricalChainFileAdapter):
                rust_port.clear_materialized_cache()
            if temp_hist_port is not None:
                for _st in temp_hist_port._store_cache.values():
                    _st.close_rust_store()
                temp_hist_port._store_cache.clear()
                del temp_hist_port
                gc.collect()

    use_parallel = validated_workers > 1 and len(q_tuple) > 1
    chain_spec: tuple[Path, float | None, float, bool, bool] | None = None
    if use_parallel:
        if isinstance(chain_port, HistoricalChainFileAdapter):
            for sym in all_syms:
                chain_port._get_store(sym)
            chain_port.clear_materialized_cache()
            chain_spec = (
                chain_port.data_dir,
                chain_port.max_staleness_minutes,
                chain_port.min_valid_quote_ratio,
                chain_port.same_session_only,
                chain_port.enable_mmap_cache,
            )
        elif chain_port is None and chain_dir is not None:
            warmup_port = HistoricalChainFileAdapter(Path(chain_dir))
            for sym in all_syms:
                warmup_port._get_store(sym)
            warmup_port.clear_materialized_cache()
            chain_spec = (
                warmup_port.data_dir,
                warmup_port.max_staleness_minutes,
                warmup_port.min_valid_quote_ratio,
                warmup_port.same_session_only,
                warmup_port.enable_mmap_cache,
            )
            del warmup_port
            gc.collect()
        elif chain_port is None and chain_dir is None:
            chain_spec = None
        else:
            # Custom non-file chain_port cannot be pickled across spawned workers.
            use_parallel = False

    if use_parallel:
        max_w = min(validated_workers, len(q_tuple))
        futures = []
        with ProcessPoolExecutor(max_workers=max_w) as executor:
            for q in q_tuple:
                end_dt = date.fromisoformat(q.end_date)
                b5_slice = {
                    sym: _truncate_df_end_date(df, end_dt)
                    for sym, df in norm_bars_5m.items()
                }
                b1_slice = (
                    {
                        sym: _truncate_df_end_date(df, end_dt)
                        for sym, df in norm_bars_1m.items()
                    }
                    if norm_bars_1m is not None
                    else None
                )
                v_slice = (
                    _truncate_df_end_date(norm_vix_5m, end_dt)
                    if norm_vix_5m is not None
                    else None
                )
                t_slice = (
                    _truncate_df_end_date(norm_tick_1m, end_dt)
                    if norm_tick_1m is not None
                    else None
                )
                br_slice = (
                    _truncate_df_end_date(norm_breadth_5m, end_dt)
                    if norm_breadth_5m is not None
                    else None
                )
                futures.append(
                    executor.submit(
                        _evaluate_quarter_worker,
                        q,
                        cand_tuple,
                        b5_slice,
                        b1_slice,
                        v_slice,
                        t_slice,
                        br_slice,
                        chain_spec,
                        show_progress,
                    )
                )
            for fut in futures:
                for ev in fut.result():
                    by_key[(ev.candidate_id, ev.quarter.name)] = ev
    else:
        effective_chain_port: OptionChainPort | None = (
            HistoricalChainFileAdapter(Path(chain_dir))
            if chain_port is None and chain_dir is not None
            else chain_port
        )
        total = len(cand_tuple) * len(q_tuple)
        done = 0
        for q in q_tuple:
            q_evals = _evaluate_quarter_sequential(
                q,
                cand_tuple,
                norm_bars_5m,
                bars_1m_by_symbol=norm_bars_1m,
                vix_5m=norm_vix_5m,
                tick_1m=norm_tick_1m,
                breadth_5m=norm_breadth_5m,
                chain_port=effective_chain_port,
                show_progress=show_progress,
                done_start=done,
                total=total,
            )
            done += len(cand_tuple)
            for ev in q_evals:
                by_key[(ev.candidate_id, ev.quarter.name)] = ev

    # Reassemble deterministically in canonical (candidate, quarter) order.
    cache: dict[tuple[str, str], QuarterCandidateEval] = {
        (cand.candidate_id, q.name): by_key[(cand.candidate_id, q.name)]
        for cand in cand_tuple
        for q in q_tuple
    }
    return cache


def stitch_quarter_evaluations(
    evals: Sequence[QuarterCandidateEval],
    *,
    account_equity: float,
) -> tuple[PortfolioResult, list[TradeTelemetryRecord], dict[str, float]]:
    """Stitch chronologically disjoint quarter evaluations into one portfolio result."""
    seen_dates: set[str] = set()
    all_dates: list[str] = []
    all_trades: list[TradeRecord] = []
    all_rejected: list[RejectedTradeRecord] = []
    all_telemetry: list[TradeTelemetryRecord] = []
    peak_conc = 0

    for ev in evals:
        eq_df = ev.result.portfolio.equity_curve
        q_dates = [str(d) for d in eq_df["session_date"].tolist()] if not eq_df.empty else []
        for d in q_dates:
            if d in seen_dates:
                raise ValueError(
                    f"Overlapping session_date '{d}' detected while stitching "
                    f"quarter '{ev.quarter.name}'"
                )
            seen_dates.add(d)
            all_dates.append(d)
        all_trades.extend(ev.result.portfolio.trades)
        all_rejected.extend(ev.result.portfolio.rejected_trades)
        all_telemetry.extend(ev.result.telemetry_records)
        peak_conc = max(peak_conc, ev.result.portfolio.summary.peak_concurrent_positions)

    stitched_port = compute_portfolio_analytics(
        all_trades,
        all_rejected,
        sorted(all_dates),
        PortfolioConfig(initial_capital=account_equity),
        peak_concurrent=peak_conc,
    )
    one_lot = compute_one_lot_metrics(all_trades, sorted(all_dates), account_equity)
    return stitched_port, all_telemetry, one_lot


def build_candidate_quarter_matrix(
    quarter_cache: Mapping[tuple[str, str], QuarterCandidateEval],
    candidates: Sequence[ShortDteCandidateSpec],
    quarters: Sequence[QuarterSlice],
) -> pd.DataFrame:
    """Flatten cached ``(candidate, quarter)`` evaluations into a tidy summary table."""
    rows: list[dict[str, Any]] = []
    for cand in candidates:
        for q in quarters:
            ev = quarter_cache[(cand.candidate_id, q.name)]
            s = ev.result.portfolio.summary
            rows.append(
                {
                    "candidate_id": cand.candidate_id,
                    "complexity_rank": cand.complexity_rank,
                    "quarter": q.name,
                    "start_date": q.start_date,
                    "end_date": q.end_date,
                    "trading_days": s.trading_days,
                    "trades": s.trades,
                    "rejected_trades": s.rejected_trades,
                    "win_rate_pct": s.win_rate_pct,
                    "profit_factor": s.profit_factor,
                    "net_pnl": s.net_pnl,
                    "sharpe_ratio": s.sharpe_ratio,
                    "max_drawdown_pct": s.max_drawdown_pct,
                    "one_lot_net_pnl": ev.one_lot_metrics["one_lot_net_pnl"],
                    "one_lot_pf": ev.one_lot_metrics["one_lot_pf"],
                    "one_lot_sharpe": ev.one_lot_metrics["one_lot_sharpe"],
                    "one_lot_mod_sharpe": ev.one_lot_metrics["one_lot_mod_sharpe"],
                    "mean_r": ev.one_lot_metrics["mean_r"],
                }
            )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class ShortDteWalkForwardResult:
    """Complete output bundle of a disjoint quarterly walk-forward run."""

    candidate_quarter_matrix: pd.DataFrame
    folds_df: pd.DataFrame
    stitched_oos: PortfolioResult
    stitched_oos_telemetry: list[TradeTelemetryRecord]
    oos_1lot_metrics: dict[str, float]


def run_short_dte_walk_forward(
    candidates: Sequence[ShortDteCandidateSpec],
    quarters: Sequence[QuarterSlice],
    wf_cfg: ShortDteWalkForwardConfig,
    bars_5m_by_symbol: Mapping[str, pd.DataFrame] | None = None,
    *,
    bars_1m_by_symbol: Mapping[str, pd.DataFrame] | None = None,
    vix_5m: pd.DataFrame | None = None,
    tick_1m: pd.DataFrame | None = None,
    breadth_5m: pd.DataFrame | None = None,
    chain_port: OptionChainPort | None = None,
    chain_dir: Path | str | None = None,
    workers: int = 1,
    quarter_cache: Mapping[tuple[str, str], QuarterCandidateEval] | None = None,
    show_progress: bool = False,
) -> ShortDteWalkForwardResult:
    """Run disjoint quarterly walk-forward selection and stitch strictly OOS folds."""
    validated_workers = _validate_workers(workers)
    cand_tuple = validate_unique_candidates(candidates)
    q_tuple = validate_disjoint_quarters(quarters)
    folds = build_quarterly_wfa_folds(q_tuple, wf_cfg)

    if quarter_cache is None:
        if bars_5m_by_symbol is None:
            raise ValueError("Either bars_5m_by_symbol or quarter_cache must be provided")
        cache = evaluate_candidates_by_quarter(
            cand_tuple,
            q_tuple,
            bars_5m_by_symbol,
            bars_1m_by_symbol=bars_1m_by_symbol,
            vix_5m=vix_5m,
            tick_1m=tick_1m,
            breadth_5m=breadth_5m,
            chain_port=chain_port,
            chain_dir=chain_dir,
            workers=validated_workers,
            show_progress=show_progress,
        )
    else:
        cache = quarter_cache

    account_equity = cand_tuple[0].config.account_equity
    matrix_df = build_candidate_quarter_matrix(cache, cand_tuple, q_tuple)

    fold_rows: list[dict[str, Any]] = []
    oos_evals: list[QuarterCandidateEval] = []

    for fold in folds:
        is_stats: list[
            tuple[
                ShortDteCandidateSpec,
                PortfolioResult,
                dict[str, float],
            ]
        ] = []
        for cand in cand_tuple:
            train_evs = [cache[(cand.candidate_id, q.name)] for q in fold.train_quarters]
            is_port, _is_tel, is_1l = stitch_quarter_evaluations(
                train_evs, account_equity=account_equity
            )
            is_stats.append((cand, is_port, is_1l))

        eff_min_trades = (
            min(
                wf_cfg.min_is_trades,
                wf_cfg.min_is_trades_per_quarter * len(fold.train_quarters),
            )
            if wf_cfg.min_is_trades_per_quarter is not None
            else wf_cfg.min_is_trades
        )
        eligible = [item for item in is_stats if item[1].summary.trades >= eff_min_trades]
        selection_mode = "min_is_trades"
        if (
            eligible
            and wf_cfg.defensive_fallback_when_eligible_negative
            and all(item[2]["one_lot_net_pnl"] <= 0.0 for item in eligible)
        ):
            pos_trades = [item for item in is_stats if item[1].summary.trades > 0]
            eligible = (
                pos_trades
                if any(item[2]["one_lot_net_pnl"] > 0.0 for item in pos_trades)
                else list(is_stats)
            )
            selection_mode = "defensive_negative_is_fallback"
        if not eligible:
            eligible = [item for item in is_stats if item[1].summary.trades > 0]
            selection_mode = "positive_trades_fallback"
        if not eligible:
            eligible = [is_stats[0]]
            selection_mode = "control_fallback"

        def _score_key(
            item: tuple[ShortDteCandidateSpec, PortfolioResult, dict[str, float]],
        ) -> tuple[float, float, int, float]:
            cand_i, port_i, one_l_i = item
            if wf_cfg.use_modified_sharpe:
                is_1l_sh = one_l_i["one_lot_mod_sharpe"]
                eq_df = port_i.equity_curve
                if not eq_df.empty and "daily_return" in eq_df.columns and len(eq_df) >= 2:
                    is_sh = compute_modified_sharpe_from_daily_returns(
                        eq_df["daily_return"].to_numpy(dtype=float)
                    )
                else:
                    is_sh = 0.0
            else:
                is_1l_sh = one_l_i["one_lot_sharpe"]
                is_sh = port_i.summary.sharpe_ratio
            is_1l_pnl = one_l_i["one_lot_net_pnl"]
            return (
                _round_score_sharpe(is_1l_sh, modified=wf_cfg.use_modified_sharpe),
                _round_score_sharpe(is_sh, modified=wf_cfg.use_modified_sharpe),
                -cand_i.complexity_rank,
                round(is_1l_pnl if math.isfinite(is_1l_pnl) else 0.0, 2),
            )

        best_cand, best_is_port, best_is_1l = max(eligible, key=_score_key)
        oos_ev = cache[(best_cand.candidate_id, fold.test_quarter.name)]
        oos_evals.append(oos_ev)
        oos_s = oos_ev.result.portfolio.summary
        is_s = best_is_port.summary

        fold_rows.append(
            {
                "fold_index": fold.fold_index,
                "train_quarters": ",".join(q.name for q in fold.train_quarters),
                "train_start": fold.train_quarters[0].start_date,
                "train_end": fold.train_quarters[-1].end_date,
                "test_quarter": fold.test_quarter.name,
                "test_start": fold.test_quarter.start_date,
                "test_end": fold.test_quarter.end_date,
                "selected_candidate_id": best_cand.candidate_id,
                "selected_complexity_rank": best_cand.complexity_rank,
                "selection_mode": selection_mode,
                "eff_min_trades": eff_min_trades,
                "is_trades": is_s.trades,
                "is_pf": is_s.profit_factor,
                "is_net_pnl": is_s.net_pnl,
                "is_sharpe": is_s.sharpe_ratio,
                "is_1lot_net_pnl": best_is_1l["one_lot_net_pnl"],
                "is_1lot_pf": best_is_1l["one_lot_pf"],
                "is_1lot_sharpe": best_is_1l["one_lot_sharpe"],
                "is_1lot_mod_sharpe": best_is_1l["one_lot_mod_sharpe"],
                "oos_trades": oos_s.trades,
                "oos_win_rate_pct": oos_s.win_rate_pct,
                "oos_pf": oos_s.profit_factor,
                "oos_net_pnl": oos_s.net_pnl,
                "oos_sharpe": oos_s.sharpe_ratio,
                "oos_max_dd_pct": oos_s.max_drawdown_pct,
                "oos_1lot_net_pnl": oos_ev.one_lot_metrics["one_lot_net_pnl"],
                "oos_1lot_pf": oos_ev.one_lot_metrics["one_lot_pf"],
                "oos_1lot_sharpe": oos_ev.one_lot_metrics["one_lot_sharpe"],
                "oos_1lot_mod_sharpe": oos_ev.one_lot_metrics["one_lot_mod_sharpe"],
                "oos_mean_r": oos_ev.one_lot_metrics["mean_r"],
            }
        )

    stitched_oos, stitched_tel, oos_1lot = stitch_quarter_evaluations(
        oos_evals, account_equity=account_equity
    )
    return ShortDteWalkForwardResult(
        candidate_quarter_matrix=matrix_df,
        folds_df=pd.DataFrame(fold_rows),
        stitched_oos=stitched_oos,
        stitched_oos_telemetry=stitched_tel,
        oos_1lot_metrics=oos_1lot,
    )
