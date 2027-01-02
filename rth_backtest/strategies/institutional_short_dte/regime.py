"""Layer 1 Regime & Range Gate Engine: GEX, Expected Move Cones, and Calendar/OpEx Gates."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Literal, cast

import numpy as np
import pandas as pd

from rth_backtest._rust_bridge import (
    RustCalendarGateIndexProtocol,
    get_rust_core,
    is_rust_enabled,
)
from rth_backtest.bar_store import ET_TZ
from rth_backtest.options.chain_store import OptionChainSnapshot, OptionContract
from rth_backtest.options.pricing import (
    TRADING_DAYS_PER_YEAR,
    add_trading_days,
    to_et_timestamp,
    trading_session_dte,
)
from rth_backtest.strategies.institutional_short_dte.config import (
    DailyTrendBias,
    InstitutionalOptionsConfig,
    Layer1Config,
)

GexRegimeLabel = Literal[
    "NEGATIVE_GEX",
    "POSITIVE_GEX",
    "NEGATIVE_GEX_PROXY",
    "POSITIVE_GEX_PROXY",
    "NEUTRAL_GEX_PROXY",
]
ReachabilityTier = Literal[
    "HIGH_PROBABILITY",
    "STANDARD_TARGET",
    "STRETCH_MOVE",
    "TAIL_TRAP",
]


@dataclass(frozen=True)
class StrikeGex:
    """Dealer gamma exposure summary at a single option strike."""

    strike: float
    call_gex: float
    put_gex: float
    net_gex: float
    call_oi: int
    put_oi: int


@dataclass(frozen=True)
class GexRegimeState:
    """Point-in-time GEX profile, option walls, zero-gamma flip, and regime sizing."""

    as_of_et: pd.Timestamp
    underlying: str
    spot_price: float
    per_strike: tuple[StrikeGex, ...]
    total_gex: float
    intraday_total_gex: float
    put_wall: float | None
    call_wall: float | None
    gamma_flip: float | None
    regime: GexRegimeLabel
    sizing_multiplier: float
    used_vix_proxy: bool
    intraday_put_wall: float | None = None
    intraday_call_wall: float | None = None
    intraday_max_pain: float | None = None


@dataclass(frozen=True)
class ExpectedMoveBand:
    """Symmetric Expected Move upper/lower band for one sigma multiplier."""

    sigma_mult: float
    dollars: float
    upper: float
    lower: float


@dataclass(frozen=True)
class ExpectedMoveEnvelope:
    """Options-implied Expected Move cone at a given trading-day horizon."""

    horizon_days: float
    prior_close: float
    iv_atm: float
    em_1sigma: float
    method: Literal["STRADDLE", "PARAMETRIC_IV"]
    bands: tuple[ExpectedMoveBand, ...]

    def band(self, sigma_mult: float) -> ExpectedMoveBand:
        """Look up the band matching ``sigma_mult``."""
        for b in self.bands:
            if math.isclose(b.sigma_mult, sigma_mult, rel_tol=1e-6, abs_tol=1e-6):
                return b
        raise KeyError(f"Expected move band sigma={sigma_mult} not computed")


@dataclass(frozen=True)
class ReachabilityVerdict:
    """Target reachability verdict against 1-sigma Expected Move."""

    z_score: float
    tier: ReachabilityTier
    passed: bool
    reason: str


@dataclass(frozen=True)
class CalendarGateState:
    """Macro catalyst and OpEx Pin Gate status at ``as_of_et``."""

    as_of_et: pd.Timestamp
    post_catalyst_observe_only: bool
    prohibit_overnight_0_2_dte: bool
    opex_pin_gate_active: bool
    min_allowed_expiration: date | None
    active_reasons: tuple[str, ...]


def _interpolate_gamma_flip(
    active_contracts: Sequence[OptionContract],
    spot_price: float,
    cfg: Layer1Config,
) -> float | None:
    """Evaluate total_gex(S) across [spot*0.95, spot*1.05] in $0.50 steps and interpolate S_flip."""
    if not active_contracts or spot_price <= 0.0 or cfg.gamma_flip_grid_step <= 0.0:
        return None

    low_s = max(0.5, spot_price * (1.0 - cfg.gamma_flip_span_pct))
    high_s = spot_price * (1.0 + cfg.gamma_flip_span_pct)
    step = cfg.gamma_flip_grid_step
    sign_conv = cfg.dealer_sign_convention

    grid_list: list[float] = []
    cur = low_s
    while cur <= high_s + 1e-9:
        grid_list.append(cur)
        cur += step
    if not grid_list:
        return None

    strikes_l: list[float] = []
    t_years_l: list[float] = []
    ivs_l: list[float] = []
    signed_oi_l: list[float] = []
    for c in active_contracts:
        if c.open_interest <= 0 or c.iv <= 1e-9:
            continue
        t_y = c.dte_trading / TRADING_DAYS_PER_YEAR
        if t_y <= 1e-9 and c.gamma > 0.0:
            t_y = (1.0 / 390.0) / TRADING_DAYS_PER_YEAR
        if t_y <= 1e-9:
            continue
        strikes_l.append(float(c.strike))
        t_years_l.append(float(t_y))
        ivs_l.append(float(c.iv))
        signed_oi_l.append((sign_conv if c.right == "C" else -sign_conv) * float(c.open_interest))

    if not strikes_l:
        return None

    s_vec = np.asarray(grid_list, dtype=float)[:, None]
    k_vec = np.asarray(strikes_l, dtype=float)[None, :]
    t_vec = np.asarray(t_years_l, dtype=float)[None, :]
    iv_vec = np.asarray(ivs_l, dtype=float)[None, :]
    signed_oi = np.asarray(signed_oi_l, dtype=float)[None, :]

    sqrt_t = np.sqrt(t_vec)
    vol_sqrt_t = iv_vec * sqrt_t
    d1 = (
        np.log(s_vec / k_vec)
        + (cfg.risk_free_rate - cfg.dividend_yield + 0.5 * iv_vec * iv_vec) * t_vec
    ) / vol_sqrt_t
    df_q = np.exp(-cfg.dividend_yield * t_vec)
    pdf_d1 = np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    gammas = (df_q * pdf_d1) / (s_vec * vol_sqrt_t)
    scale = 100.0 * (s_vec * s_vec) * 0.01
    gex_vals = np.sum(signed_oi * gammas * scale, axis=1).tolist()

    crossings: list[float] = []
    for idx, (s_val, g_val) in enumerate(zip(grid_list, gex_vals, strict=True)):
        if math.isclose(g_val, 0.0, abs_tol=1e-9):
            crossings.append(s_val)
            continue
        if idx == 0:
            continue
        prev_s = grid_list[idx - 1]
        prev_g = gex_vals[idx - 1]
        if (prev_g < 0.0 < g_val) or (prev_g > 0.0 > g_val):
            denom = g_val - prev_g
            if not math.isclose(denom, 0.0, abs_tol=1e-12):
                s_flip = prev_s - prev_g * (s_val - prev_s) / denom
                crossings.append(s_flip)

    if not crossings:
        return None
    return min(crossings, key=lambda x: abs(x - spot_price))


def _classify_vix_proxy(
    *,
    as_of_et: pd.Timestamp,
    underlying: str,
    spot_price: float,
    cfg: Layer1Config,
    vix_value: float | None,
) -> GexRegimeState:
    if vix_value is not None and math.isfinite(vix_value):
        if vix_value >= cfg.vix_negative_gex_threshold:
            regime: GexRegimeLabel = "NEGATIVE_GEX_PROXY"
            mult = 1.0
        elif vix_value < cfg.vix_positive_gex_threshold:
            regime = "POSITIVE_GEX_PROXY"
            mult = cfg.positive_gex_sizing_mult
        else:
            regime = "NEUTRAL_GEX_PROXY"
            mult = 1.0
    else:
        regime = "NEUTRAL_GEX_PROXY"
        mult = 1.0

    return GexRegimeState(
        as_of_et=as_of_et,
        underlying=underlying,
        spot_price=spot_price,
        per_strike=(),
        total_gex=0.0,
        intraday_total_gex=0.0,
        put_wall=None,
        call_wall=None,
        gamma_flip=None,
        regime=regime,
        sizing_multiplier=mult,
        used_vix_proxy=True,
    )


def compute_chain_iv_term_ratio(chain: OptionChainSnapshot) -> float | None:
    """Compute ATM implied volatility term ratio (front 1-2d [or 0d fallback] / back 5-10d)."""
    if (
        not chain.contracts
        or not math.isfinite(chain.spot_price)
        or chain.spot_price <= 0.0
    ):
        return None

    spot = float(chain.spot_price)
    as_of_d = to_et_timestamp(chain.as_of_et).date()
    dte_by_exp: dict[date, int] = {}
    valid: list[OptionContract] = []
    for c in chain.contracts:
        if not (
            math.isfinite(c.bid)
            and math.isfinite(c.ask)
            and math.isfinite(c.mid)
            and math.isfinite(c.iv)
            and math.isfinite(c.strike)
            and c.bid >= 0.0
            and c.ask >= c.bid
            and c.mid > 0.0
            and c.iv > 0.0
            and c.strike > 0.0
        ):
            continue
        if c.expiration not in dte_by_exp:
            dte_by_exp[c.expiration] = trading_session_dte(as_of_d, c.expiration)
        valid.append(c)
    if not valid:
        return None

    def _atm_avg_iv(exp_pool: Sequence[OptionContract]) -> float:
        best_strike = min(
            exp_pool,
            key=lambda c: (abs(c.strike - spot), c.strike),
        ).strike
        ivs = [c.iv for c in exp_pool if math.isclose(c.strike, best_strike, abs_tol=1e-4)]
        return sum(ivs) / float(len(ivs))

    front_pool = [c for c in valid if 1 <= dte_by_exp[c.expiration] <= 2]
    if not front_pool:
        front_pool = [c for c in valid if dte_by_exp[c.expiration] == 0]
    if not front_pool:
        return None
    front_exp = min(c.expiration for c in front_pool)
    front_exp_pool = [c for c in front_pool if c.expiration == front_exp]
    front_iv = _atm_avg_iv(front_exp_pool)

    back_pool = [c for c in valid if 5 <= dte_by_exp[c.expiration] <= 10]
    if not back_pool:
        return None
    back_exp = min(
        {c.expiration for c in back_pool},
        key=lambda exp: (abs(dte_by_exp[exp] - 7), exp),
    )
    back_exp_pool = [c for c in back_pool if c.expiration == back_exp]
    back_iv = _atm_avg_iv(back_exp_pool)

    if (
        math.isfinite(front_iv)
        and front_iv > 0.0
        and math.isfinite(back_iv)
        and back_iv > 0.0
    ):
        ratio = float(front_iv / back_iv)
        return ratio if math.isfinite(ratio) else None
    return None


def compute_gex_profile(
    chain: OptionChainSnapshot,
    *,
    config: Layer1Config | None = None,
    vix_value: float | None = None,
) -> GexRegimeState:
    """Compute per-strike GEX, Put/Call Walls, Zero-Gamma Flip, and regime sizing."""
    cfg = config or Layer1Config()
    as_of_et = to_et_timestamp(chain.as_of_et)
    spot = float(chain.spot_price)
    sym = chain.underlying.strip().upper()

    active = [
        c
        for c in chain.contracts
        if cfg.gex_dte_min <= c.dte_calendar <= cfg.gex_dte_max
    ]
    has_gamma_oi = any(c.open_interest > 0 and c.gamma > 0.0 for c in active)
    if not active or not has_gamma_oi or spot <= 0.0:
        return _classify_vix_proxy(
            as_of_et=as_of_et,
            underlying=sym,
            spot_price=spot,
            cfg=cfg,
            vix_value=vix_value,
        )

    scale = 100.0 * (spot * spot) * 0.01
    sign_conv = cfg.dealer_sign_convention
    strike_agg: dict[float, list[float | int]] = defaultdict(lambda: [0.0, 0.0, 0, 0])
    intraday_strike_agg: dict[float, list[float | int]] = defaultdict(lambda: [0.0, 0.0, 0, 0])
    intraday_total = 0.0
    as_of_d = as_of_et.date()

    for c in active:
        gex_contrib = c.gamma * float(c.open_interest) * scale
        strike_f = float(c.strike)
        bucket = strike_agg[strike_f]
        if c.right == "C":
            signed_val = sign_conv * gex_contrib
            bucket[0] = float(bucket[0]) + signed_val
            bucket[2] = int(bucket[2]) + int(c.open_interest)
        else:
            signed_val = -sign_conv * gex_contrib
            bucket[1] = float(bucket[1]) + signed_val
            bucket[3] = int(bucket[3]) + int(c.open_interest)

        if 0 <= trading_session_dte(as_of_d, c.expiration) <= cfg.gex_intraday_dte_max:
            intraday_total += signed_val
            i_bucket = intraday_strike_agg[strike_f]
            if c.right == "C":
                i_bucket[0] = float(i_bucket[0]) + signed_val
                i_bucket[2] = int(i_bucket[2]) + int(c.open_interest)
            else:
                i_bucket[1] = float(i_bucket[1]) + signed_val
                i_bucket[3] = int(i_bucket[3]) + int(c.open_interest)

    per_strike = tuple(
        StrikeGex(
            strike=strike,
            call_gex=float(vals[0]),
            put_gex=float(vals[1]),
            net_gex=float(vals[0]) + float(vals[1]),
            call_oi=int(vals[2]),
            put_oi=int(vals[3]),
        )
        for strike, vals in sorted(strike_agg.items())
    )
    intraday_per_strike = tuple(
        StrikeGex(
            strike=strike,
            call_gex=float(vals[0]),
            put_gex=float(vals[1]),
            net_gex=float(vals[0]) + float(vals[1]),
            call_oi=int(vals[2]),
            put_oi=int(vals[3]),
        )
        for strike, vals in sorted(intraday_strike_agg.items())
    )
    total_gex = sum(s.net_gex for s in per_strike)

    put_candidates = [s for s in per_strike if s.strike <= spot]
    put_wall: float | None = None
    if put_candidates:
        best_put = min(
            put_candidates,
            key=lambda s: (s.net_gex, -s.put_oi, abs(s.strike - spot)),
        )
        put_wall = best_put.strike

    call_candidates = [s for s in per_strike if s.strike >= spot]
    call_wall: float | None = None
    if call_candidates:
        best_call = max(
            call_candidates,
            key=lambda s: (s.net_gex, s.call_oi, -abs(s.strike - spot)),
        )
        call_wall = best_call.strike

    intra_put_cands = [s for s in intraday_per_strike if s.strike <= spot and s.put_oi > 0]
    intraday_put_wall: float | None = None
    if intra_put_cands:
        intraday_put_wall = min(
            intra_put_cands,
            key=lambda s: (s.net_gex, -s.put_oi, abs(s.strike - spot)),
        ).strike

    intra_call_cands = [s for s in intraday_per_strike if s.strike >= spot and s.call_oi > 0]
    intraday_call_wall: float | None = None
    if intra_call_cands:
        intraday_call_wall = max(
            intra_call_cands,
            key=lambda s: (s.net_gex, s.call_oi, -abs(s.strike - spot)),
        ).strike

    oi_strikes = [s for s in intraday_per_strike if (s.call_oi + s.put_oi) > 0]
    intraday_max_pain: float | None = None
    if len(oi_strikes) >= 3:
        k_arr = np.asarray([s.strike for s in oi_strikes], dtype=np.float64)
        c_oi = np.asarray([float(s.call_oi) for s in oi_strikes], dtype=np.float64)
        p_oi = np.asarray([float(s.put_oi) for s in oi_strikes], dtype=np.float64)
        diff = k_arr[:, None] - k_arr[None, :]
        pain = np.maximum(diff, 0.0) @ c_oi + np.maximum(-diff, 0.0) @ p_oi
        best_idx = min(
            range(len(oi_strikes)),
            key=lambda i: (float(pain[i]), abs(float(k_arr[i]) - spot)),
        )
        intraday_max_pain = float(k_arr[best_idx])

    gamma_flip = _interpolate_gamma_flip(active, spot, cfg)
    is_neg = spot < gamma_flip if gamma_flip is not None else total_gex < 0.0

    regime: GexRegimeLabel = "NEGATIVE_GEX" if is_neg else "POSITIVE_GEX"
    sizing_mult = 1.0 if is_neg else cfg.positive_gex_sizing_mult

    return GexRegimeState(
        as_of_et=as_of_et,
        underlying=sym,
        spot_price=spot,
        per_strike=per_strike,
        total_gex=total_gex,
        intraday_total_gex=intraday_total,
        put_wall=put_wall,
        call_wall=call_wall,
        gamma_flip=gamma_flip,
        regime=regime,
        sizing_multiplier=sizing_mult,
        used_vix_proxy=False,
        intraday_put_wall=intraday_put_wall,
        intraday_call_wall=intraday_call_wall,
        intraday_max_pain=intraday_max_pain,
    )


def compute_straddle_expected_move(
    atm_call_mid: float,
    atm_put_mid: float,
    *,
    factor: float = 0.85,
) -> float:
    """Compute live ATM straddle implied 1-sigma Expected Move: ``0.85 * (C + P)``."""
    if atm_call_mid < 0.0 or atm_put_mid < 0.0 or factor <= 0.0:
        raise ValueError("Straddle mids and factor must be non-negative (factor > 0)")
    return float(factor * (atm_call_mid + atm_put_mid))


def compute_parametric_expected_move(
    prior_close: float,
    iv_atm: float,
    horizon_days: float,
    *,
    sigma_mult: float = 1.0,
) -> float:
    """Compute parametric Expected Move: ``k * S_0 * IV_atm * sqrt(N / 252.0)``."""
    if prior_close <= 0.0 or iv_atm < 0.0 or horizon_days < 0.0 or sigma_mult < 0.0:
        raise ValueError("Expected move inputs must be non-negative (prior_close > 0)")
    return float(
        sigma_mult * prior_close * iv_atm * math.sqrt(horizon_days / TRADING_DAYS_PER_YEAR)
    )


def compute_expected_move_envelopes(
    prior_close: float,
    iv_atm: float,
    *,
    horizons: Sequence[float] | None = None,
    sigma_multipliers: Sequence[float] | None = None,
    atm_straddle_mid_by_horizon: dict[float, float] | None = None,
    config: Layer1Config | None = None,
) -> dict[float, ExpectedMoveEnvelope]:
    """Build Expected Move cones across target horizons ``N``."""
    cfg = config or Layer1Config()
    horizon_list = tuple(horizons) if horizons is not None else cfg.em_horizons_days
    mult_list = (
        tuple(sigma_multipliers) if sigma_multipliers is not None else cfg.em_sigma_multipliers
    )

    envelopes: dict[float, ExpectedMoveEnvelope] = {}
    for n_days in horizon_list:
        straddle_mid = (
            atm_straddle_mid_by_horizon.get(n_days)
            if atm_straddle_mid_by_horizon is not None
            else None
        )
        if straddle_mid is not None and straddle_mid > 0.0:
            em_1sigma = cfg.straddle_em_factor * float(straddle_mid)
            method: Literal["STRADDLE", "PARAMETRIC_IV"] = "STRADDLE"
        else:
            em_1sigma = compute_parametric_expected_move(
                prior_close, iv_atm, float(n_days), sigma_mult=1.0
            )
            method = "PARAMETRIC_IV"

        bands = tuple(
            ExpectedMoveBand(
                sigma_mult=float(k),
                dollars=float(k) * em_1sigma,
                upper=prior_close + float(k) * em_1sigma,
                lower=prior_close - float(k) * em_1sigma,
            )
            for k in mult_list
        )
        envelopes[float(n_days)] = ExpectedMoveEnvelope(
            horizon_days=float(n_days),
            prior_close=float(prior_close),
            iv_atm=float(iv_atm),
            em_1sigma=em_1sigma,
            method=method,
            bands=bands,
        )
    return envelopes


def evaluate_target_reachability(
    spot_price: float,
    target_price: float,
    em_1sigma: float,
    *,
    is_t1: bool = True,
    config: Layer1Config | None = None,
) -> ReachabilityVerdict:
    """Evaluate Section 2.2 ``z_score`` reachability gate against 1-sigma Expected Move."""
    cfg = config or Layer1Config()
    if em_1sigma <= 1e-12 or not math.isfinite(em_1sigma):
        return ReachabilityVerdict(
            z_score=float("inf"),
            tier="TAIL_TRAP",
            passed=False,
            reason="Non-positive Expected Move",
        )

    z = abs(float(target_price) - float(spot_price)) / float(em_1sigma)
    if z <= cfg.z_high_prob_max:
        return ReachabilityVerdict(
            z_score=z,
            tier="HIGH_PROBABILITY",
            passed=True,
            reason=f"z={z:.3f} <= {cfg.z_high_prob_max:.2f}",
        )
    if z <= cfg.z_standard_max:
        return ReachabilityVerdict(
            z_score=z,
            tier="STANDARD_TARGET",
            passed=True,
            reason=f"z={z:.3f} <= {cfg.z_standard_max:.2f}",
        )
    if z <= cfg.z_stretch_max:
        passed = not is_t1
        reason = (
            f"STRETCH_MOVE rejected for T1 (z={z:.3f})"
            if is_t1
            else f"STRETCH_MOVE allowed for T2/Runner (z={z:.3f})"
        )
        return ReachabilityVerdict(
            z_score=z,
            tier="STRETCH_MOVE",
            passed=passed,
            reason=reason,
        )
    return ReachabilityVerdict(
        z_score=z,
        tier="TAIL_TRAP",
        passed=False,
        reason=f"TAIL_TRAP hard reject (z={z:.3f} > {cfg.z_stretch_max:.2f})",
    )


def _parse_hhmmss(raw: str) -> time:
    parts = [int(p) for p in raw.strip().split(":")]
    return time(hour=parts[0], minute=parts[1], second=parts[2] if len(parts) > 2 else 0)


def _time_to_sec(t: time) -> int:
    return t.hour * 3600 + t.minute * 60 + t.second


_CalGateCacheKey = tuple[
    tuple[tuple[str, str, bool], ...],
    tuple[str, ...],
    str,
    str,
    str,
]
_CAL_GATE_CACHE_MAX = 64
_CAL_GATE_CACHE: dict[_CalGateCacheKey, RustCalendarGateIndexProtocol] = {}


def build_rust_calendar_gate_index(
    config: InstitutionalOptionsConfig,
) -> RustCalendarGateIndexProtocol | None:
    """Build a reusable Rust calendar-gate index for ``config``, or ``None`` if disabled."""
    core = get_rust_core()
    if core is None:
        return None
    l1 = config.layer1
    catalysts: list[tuple[int, bool, str]] = [
        (
            int(to_et_timestamp(cat.timestamp_et).as_unit("ns").value),
            bool(cat.block_overnight_holds),
            cat.name,
        )
        for cat in config.macro_catalysts_et
    ]
    opex_ords = [date.fromisoformat(s.strip()).toordinal() for s in config.opex_dates]
    pre_sec = _time_to_sec(_parse_hhmmss(l1.pre_catalyst_cutoff_et))
    post_sec = _time_to_sec(_parse_hhmmss(l1.post_catalyst_observe_end_et))
    opex_sec = _time_to_sec(_parse_hhmmss(l1.opex_thursday_cutoff_et))
    return core.RustCalendarGateIndex(catalysts, opex_ords, pre_sec, post_sec, opex_sec)


def evaluate_calendar_gates(
    as_of_et: pd.Timestamp | datetime | str,
    config: InstitutionalOptionsConfig,
) -> CalendarGateState:
    """Evaluate Section 2.3 Macro Catalyst and OpEx Pin Gates in ``America/New_York``."""
    ts_et = to_et_timestamp(as_of_et)
    l1 = config.layer1
    if is_rust_enabled():
        key: _CalGateCacheKey = (
            tuple(
                (c.name, c.timestamp_et, c.block_overnight_holds)
                for c in config.macro_catalysts_et
            ),
            tuple(config.opex_dates),
            l1.pre_catalyst_cutoff_et,
            l1.post_catalyst_observe_end_et,
            l1.opex_thursday_cutoff_et,
        )
        idx = _CAL_GATE_CACHE.get(key)
        if idx is None:
            idx = build_rust_calendar_gate_index(config)
            if idx is not None:
                if len(_CAL_GATE_CACHE) >= _CAL_GATE_CACHE_MAX:
                    _CAL_GATE_CACHE.pop(next(iter(_CAL_GATE_CACHE)))
                _CAL_GATE_CACHE[key] = idx
        if idx is not None:
            post_cat, prohib_ov, opex_pin, min_exp_ord, reasons_l = idx.evaluate_at_ns(
                int(ts_et.as_unit("ns").value)
            )
            return CalendarGateState(
                as_of_et=ts_et,
                post_catalyst_observe_only=post_cat,
                prohibit_overnight_0_2_dte=prohib_ov,
                opex_pin_gate_active=opex_pin,
                min_allowed_expiration=(
                    date.fromordinal(min_exp_ord) if min_exp_ord is not None else None
                ),
                active_reasons=tuple(reasons_l),
            )
    cur_date = ts_et.date()
    cur_time = ts_et.time()

    reasons: list[str] = []
    post_cat_observe = False
    prohibit_overnight = False

    pre_cutoff = _parse_hhmmss(l1.pre_catalyst_cutoff_et)
    post_observe_end = _parse_hhmmss(l1.post_catalyst_observe_end_et)
    opex_thu_cutoff = _parse_hhmmss(l1.opex_thursday_cutoff_et)

    next_rth_date = add_trading_days(cur_date, 1)
    next_rth_open_et = to_et_timestamp(datetime.combine(next_rth_date, time(9, 30, 0)))

    for cat in config.macro_catalysts_et:
        cat_ts = to_et_timestamp(cat.timestamp_et)
        cat_date = cat_ts.date()
        # Post-catalyst 08:30 ET settlement gate through 09:44:59 ET.
        if (
            cat_date == cur_date
            and cat_ts.time() <= time(9, 30, 0)
            and cur_time <= post_observe_end
        ):
            post_cat_observe = True
            reasons.append(f"POST_CATALYST_OBSERVE_ONLY({cat.name})")

        # Pre-catalyst overnight hold gate past 15:45 ET before an overnight/pre-open catalyst.
        if (
            cat.block_overnight_holds
            and ts_et < cat_ts <= next_rth_open_et
            and cur_time >= pre_cutoff
        ):
            prohibit_overnight = True
            reasons.append(f"PRE_CATALYST_OVERNIGHT_BLOCK({cat.name})")

    opex_pin_active = False
    min_allowed_exp: date | None = None
    for opex_str in config.opex_dates:
        opex_date = date.fromisoformat(opex_str.strip())
        thu_date = opex_date - timedelta(days=1)
        is_thu_after_cutoff = cur_date == thu_date and cur_time >= opex_thu_cutoff
        is_opex_friday = cur_date == opex_date
        if is_thu_after_cutoff or is_opex_friday:
            opex_pin_active = True
            rolled = add_trading_days(opex_date, 1)
            if min_allowed_exp is None or rolled > min_allowed_exp:
                min_allowed_exp = rolled
            reasons.append(f"OPEX_PIN_GATE(roll>={rolled.isoformat()})")

    return CalendarGateState(
        as_of_et=ts_et,
        post_catalyst_observe_only=post_cat_observe,
        prohibit_overnight_0_2_dte=prohibit_overnight,
        opex_pin_gate_active=opex_pin_active,
        min_allowed_expiration=min_allowed_exp,
        active_reasons=tuple(reasons),
    )


def compute_causal_daily_trend_regime(
    bars_5m: pd.DataFrame,
    *,
    fast_sessions: int = 20,
    slow_sessions: int = 50,
    fallback_bias: DailyTrendBias = "BEARISH",
) -> dict[str, DailyTrendBias]:
    """Compute strictly causal ``shift(1)`` daily SMA trend regime per ET session date."""
    fallback_codes: dict[str, int] = {"BEARISH": 0, "BULLISH": 1, "NEUTRAL": 2}
    if isinstance(fast_sessions, bool) or fast_sessions < 5:
        raise ValueError(f"fast_sessions must be int >= 5, got {fast_sessions}")
    if isinstance(slow_sessions, bool) or slow_sessions < fast_sessions:
        raise ValueError(
            f"slow_sessions ({slow_sessions}) must be int >= fast_sessions ({fast_sessions})"
        )
    if fallback_bias not in fallback_codes:
        raise ValueError(
            f"fallback_bias must be one of BEARISH, BULLISH, NEUTRAL, got '{fallback_bias}'"
        )
    if bars_5m.empty:
        return {}

    if isinstance(bars_5m.index, pd.DatetimeIndex):
        idx = bars_5m.index
    elif "timestamp" in bars_5m.columns:
        idx = pd.DatetimeIndex(pd.to_datetime(bars_5m["timestamp"], utc=True, errors="coerce"))
    else:
        raise ValueError("bars_5m must have a DatetimeIndex or 'timestamp' column")

    et_idx = idx.tz_localize(ET_TZ) if idx.tz is None else idx.tz_convert(ET_TZ)
    core = get_rust_core()
    if core is not None:
        valid_ts = np.asarray(et_idx.notna(), dtype=bool)
        if not bool(np.any(valid_ts)):
            return {}
        closes = bars_5m["close"].to_numpy(dtype=np.float64)
        if not bool(np.all(valid_ts)):
            et_idx = pd.DatetimeIndex(et_idx[valid_ts])
            closes = closes[valid_ts]
        ts_ns = np.ascontiguousarray(et_idx.tz_convert("UTC").as_unit("ns").asi8, dtype=np.int64)
        closes_c = np.ascontiguousarray(closes, dtype=np.float64)
        ords, code_bytes = core.compute_causal_daily_trend_fast(
            ts_ns,
            closes_c,
            int(fast_sessions),
            int(slow_sessions),
            fallback_codes[fallback_bias],
        )
        code_to_bias: tuple[DailyTrendBias, ...] = ("BEARISH", "BULLISH", "NEUTRAL")
        return {
            date.fromordinal(d).isoformat(): code_to_bias[c]
            for d, c in zip(ords, code_bytes, strict=True)
        }

    work = bars_5m.copy()
    work.index = et_idx
    if not et_idx.is_monotonic_increasing:
        work = work.sort_index()
        et_idx = pd.DatetimeIndex(work.index)

    et_times = et_idx.time
    rth_mask = (et_times >= time(9, 30, 0)) & (et_times < time(16, 0, 0))
    rth_df = cast(pd.DataFrame, work.loc[rth_mask])
    if rth_df.empty:
        return {}

    rth_dates = pd.DatetimeIndex(rth_df.index).strftime("%Y-%m-%d")
    daily_closes = cast(
        pd.Series,
        rth_df["close"].astype(float).groupby(rth_dates, sort=True).last(),
    )
    pdc = cast(pd.Series, daily_closes.shift(1))
    sma_fast = cast(
        pd.Series, pdc.rolling(fast_sessions, min_periods=min(fast_sessions, 10)).mean()
    )
    sma_slow = cast(
        pd.Series, pdc.rolling(slow_sessions, min_periods=min(slow_sessions, 20)).mean()
    )

    out: dict[str, DailyTrendBias] = {}
    for d_key in daily_closes.index:
        d_str = str(d_key)
        p_val = float(pdc.loc[d_key])
        f_val = float(sma_fast.loc[d_key])
        s_val = float(sma_slow.loc[d_key])
        if not (math.isfinite(p_val) and math.isfinite(f_val) and math.isfinite(s_val)):
            out[d_str] = fallback_bias
        elif p_val > f_val and f_val >= s_val:
            out[d_str] = "BULLISH"
        elif p_val < f_val and (f_val <= s_val or p_val < s_val):
            out[d_str] = "BEARISH"
        else:
            out[d_str] = "NEUTRAL"
    return out
