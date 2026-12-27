"""Calendar-aligned two-sleeve portfolio combiner with orthogonality and drawdown analytics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from rth_backtest.analytics import (
    EQUITY_CURVE_COLUMNS,
    PortfolioSummary,
    compute_kpis_from_frames,
    compute_modified_sharpe_from_daily_returns,
)
from rth_backtest.engine import validate_session_date_bounds

AlignmentMode = Literal["intersection", "union"]
ALIGNMENT_MODES: tuple[AlignmentMode, ...] = ("intersection", "union")

_DEFAULT_EQUITY_FILES: tuple[str, ...] = (
    "oos_anchored_equity_curve.csv",
    "oos_equity_curve.csv",
    "portfolio_equity_curve.csv",
)
_DEFAULT_TRADES_FILES: tuple[str, ...] = (
    "oos_anchored_trade_log.csv",
    "oos_trade_log.csv",
    "portfolio_trade_log.csv",
)


def _validate_iso_session_date(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a YYYY-MM-DD string, got {type(value).__name__}")
    s = value.strip()
    if len(s) != 10:
        raise ValueError(f"{label} must be formatted as YYYY-MM-DD, got '{value}'")
    norm = date.fromisoformat(s).isoformat()
    if norm != s:
        raise ValueError(f"{label} must be formatted as YYYY-MM-DD, got '{value}'")
    return norm


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Return finite sample Pearson correlation in [-1, 1], or 0.0 for degenerate series."""
    xa = np.asarray(x, dtype=float).ravel()
    ya = np.asarray(y, dtype=float).ravel()
    if len(xa) != len(ya) or len(xa) < 2:
        return 0.0
    mask = np.isfinite(xa) & np.isfinite(ya)
    xf = xa[mask]
    yf = ya[mask]
    if len(xf) < 2:
        return 0.0
    std_x = float(np.std(xf, ddof=1))
    std_y = float(np.std(yf, ddof=1))
    if not math.isfinite(std_x) or not math.isfinite(std_y):
        return 0.0
    if std_x <= 1e-15 or std_y <= 1e-15:
        return 0.0
    cov = float(np.sum((xf - np.mean(xf)) * (yf - np.mean(yf))) / (len(xf) - 1))
    corr = cov / (std_x * std_y)
    if not math.isfinite(corr):
        return 0.0
    return float(max(-1.0, min(1.0, corr)))


def _build_aligned_equity_frame(
    aligned_dates: list[str],
    pnl_map: dict[str, float],
    count_map: dict[str, int],
    initial_capital: float,
) -> pd.DataFrame:
    """Build a compounding daily equity curve strictly using previous-day equity in return."""
    rows: list[dict[str, float | int | str]] = []
    cum_pnl = 0.0
    equity = initial_capital
    peak_equity = initial_capital

    for d in aligned_dates:
        pnl = float(pnl_map.get(d, 0.0))
        prev_equity = equity
        cum_pnl += pnl
        equity = initial_capital + cum_pnl
        daily_ret = (pnl / prev_equity) if prev_equity > 0.0 else 0.0
        peak_equity = max(peak_equity, equity)
        dd_dollars = equity - peak_equity
        dd_pct = (dd_dollars / peak_equity) * 100.0 if peak_equity > 0.0 else 0.0
        rows.append(
            {
                "session_date": d,
                "daily_pnl": pnl,
                "daily_return": daily_ret,
                "trades_count": int(count_map.get(d, 0)),
                "equity": equity,
                "peak_equity": peak_equity,
                "drawdown_dollars": dd_dollars,
                "drawdown_pct": dd_pct,
            }
        )

    return pd.DataFrame(rows, columns=EQUITY_CURVE_COLUMNS)


def _extract_sleeve_maps(
    sleeve: SleeveSpec,
    filtered_trades: pd.DataFrame,
) -> tuple[set[str], dict[str, float], dict[str, int]]:
    """Extract validated session dates, daily PnL map, and daily trade count map."""
    if sleeve.equity_curve.empty:
        return set(), {}, {}

    trade_counts_from_log: dict[str, int] = {}
    if not filtered_trades.empty and "session_date" in filtered_trades.columns:
        for raw_d in filtered_trades["session_date"].tolist():
            d_str = str(raw_d).strip()
            if d_str:
                trade_counts_from_log[d_str] = trade_counts_from_log.get(d_str, 0) + 1

    has_trades_count = "trades_count" in sleeve.equity_curve.columns
    dates: set[str] = set()
    pnl_map: dict[str, float] = {}
    count_map: dict[str, int] = {}

    raw_dates = sleeve.equity_curve["session_date"].tolist()
    raw_pnls = sleeve.equity_curve["daily_pnl"].tolist()
    raw_counts = (
        sleeve.equity_curve["trades_count"].tolist()
        if has_trades_count
        else [None] * len(raw_dates)
    )

    for raw_d, raw_pnl, raw_cnt in zip(raw_dates, raw_pnls, raw_counts, strict=True):
        d_norm = _validate_iso_session_date(raw_d, f"{sleeve.name}.session_date")
        pnl_val = float(raw_pnl)
        dates.add(d_norm)
        pnl_map[d_norm] = pnl_val
        if has_trades_count:
            if raw_cnt is None or pd.isna(raw_cnt):
                count_map[d_norm] = 0
            else:
                cnt_f = float(raw_cnt)
                if not math.isfinite(cnt_f) or cnt_f < 0.0:
                    raise ValueError(
                        f"Invalid trades_count {raw_cnt!r} on '{d_norm}' in sleeve '{sleeve.name}'"
                    )
                count_map[d_norm] = int(cnt_f)
        elif trade_counts_from_log:
            count_map[d_norm] = trade_counts_from_log.get(d_norm, 0)
        else:
            count_map[d_norm] = 1 if abs(pnl_val) > 0.0 else 0

    return dates, pnl_map, count_map


def _filter_and_scale_trades(
    trades: pd.DataFrame,
    *,
    sleeve_name: str,
    weight: float,
    aligned_set: set[str],
) -> pd.DataFrame:
    """Filter trades to aligned dates, drop 0-weight rows, and scale dollar PnL columns."""
    if trades.empty:
        return pd.DataFrame()
    if weight == 0.0:
        return trades.iloc[0:0].copy()

    df = trades.copy()
    if "session_date" in df.columns:
        norm_dates = df["session_date"].astype(str).str.strip()
        df = df.loc[norm_dates.isin(aligned_set)].copy()
        if df.empty:
            return df

    if "net_pnl" in df.columns:
        raw_net = (
            pd.Series(pd.to_numeric(df["net_pnl"], errors="coerce"), index=df.index)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        df["unscaled_net_pnl"] = raw_net
        df["net_pnl"] = raw_net * weight
    if "gross_pnl" in df.columns:
        raw_gross = (
            pd.Series(pd.to_numeric(df["gross_pnl"], errors="coerce"), index=df.index)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        df["gross_pnl"] = raw_gross * weight
    if "commission" in df.columns:
        raw_comm = (
            pd.Series(pd.to_numeric(df["commission"], errors="coerce"), index=df.index)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        df["commission"] = raw_comm * weight

    df["sleeve"] = sleeve_name
    return df


def _normalize_combined_trades(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate sleeve trade frames and sanitize mixed-schema KPI columns."""
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        return pd.DataFrame()
    combined = pd.concat(non_empty, ignore_index=True)

    for num_col in ("r_multiple", "mfe_r", "mae_r"):
        if num_col in combined.columns:
            combined[num_col] = pd.Series(
                pd.to_numeric(combined[num_col], errors="coerce"), index=combined.index
            ).fillna(0.0)
    if "volume_capped" in combined.columns:
        combined["volume_capped"] = (
            pd.Series(combined["volume_capped"], index=combined.index).fillna(False).astype(bool)
        )
    if "session_date" in combined.columns:
        combined = combined.sort_values(
            by=["session_date", "sleeve"] if "sleeve" in combined.columns else ["session_date"],
            kind="mergesort",
        ).reset_index(drop=True)
    return combined


@dataclass(frozen=True)
class SleeveSpec:
    """Validated single-sleeve input bundle for two-sleeve portfolio combination."""

    name: str
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    initial_capital: float
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("SleeveSpec.name must be a non-empty string")
        if isinstance(self.initial_capital, bool) or not isinstance(
            self.initial_capital, (int, float)
        ):
            raise ValueError("SleeveSpec.initial_capital must be a finite number > 0")
        init_cap = float(self.initial_capital)
        if not math.isfinite(init_cap) or init_cap <= 0.0:
            raise ValueError("SleeveSpec.initial_capital must be a finite number > 0")
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)):
            raise ValueError("SleeveSpec.weight must be a finite number >= 0")
        w = float(self.weight)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError("SleeveSpec.weight must be a finite number >= 0")

        if not self.equity_curve.empty:
            missing = [
                col for col in ("session_date", "daily_pnl") if col not in self.equity_curve.columns
            ]
            if missing:
                raise ValueError(
                    f"Sleeve '{self.name}' equity_curve missing required columns: {missing}"
                )
            seen: set[str] = set()
            for raw_d, raw_pnl in zip(
                self.equity_curve["session_date"].tolist(),
                self.equity_curve["daily_pnl"].tolist(),
                strict=True,
            ):
                d_norm = _validate_iso_session_date(raw_d, f"{self.name}.session_date")
                if d_norm in seen:
                    raise ValueError(
                        f"Duplicate session_date '{d_norm}' in sleeve '{self.name}' equity_curve"
                    )
                seen.add(d_norm)
                pnl_val = float(raw_pnl)
                if not math.isfinite(pnl_val):
                    raise ValueError(
                        f"Non-finite daily_pnl on '{d_norm}' in sleeve '{self.name}'"
                    )
            if "trades_count" in self.equity_curve.columns:
                for raw_d, raw_cnt in zip(
                    self.equity_curve["session_date"].tolist(),
                    self.equity_curve["trades_count"].tolist(),
                    strict=True,
                ):
                    if raw_cnt is not None and pd.notna(raw_cnt):
                        cnt_f = float(raw_cnt)
                        if not math.isfinite(cnt_f) or cnt_f < 0.0:
                            d_norm = _validate_iso_session_date(raw_d, f"{self.name}.session_date")
                            raise ValueError(
                                f"Invalid trades_count {raw_cnt!r} on '{d_norm}' "
                                f"in sleeve '{self.name}'"
                            )


@dataclass(frozen=True)
class CombinedPortfolioResult:
    """Combined two-sleeve portfolio curves, KPIs, and orthogonality diagnostics."""

    alignment_mode: AlignmentMode
    session_dates: list[str]
    combined_initial_capital: float
    sleeve_a_name: str
    sleeve_b_name: str
    sleeve_a_weight: float
    sleeve_b_weight: float
    sleeve_a_summary: PortfolioSummary
    sleeve_b_summary: PortfolioSummary
    combined_summary: PortfolioSummary
    sleeve_a_mod_sharpe: float
    sleeve_b_mod_sharpe: float
    combined_mod_sharpe: float
    daily_return_corr: float
    daily_pnl_corr: float
    active_day_overlap_pct: float
    loss_day_coincidence_pct: float
    drawdown_reduction_pct: float
    sharpe_uplift_vs_weighted: float
    combined_equity_curve: pd.DataFrame
    combined_trades: pd.DataFrame

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize combination metadata, orthogonality KPIs, and summaries to JSON-safe dict."""
        return {
            "alignment_mode": self.alignment_mode,
            "start_date": self.session_dates[0] if self.session_dates else None,
            "end_date": self.session_dates[-1] if self.session_dates else None,
            "trading_days": len(self.session_dates),
            "combined_initial_capital": self.combined_initial_capital,
            "sleeve_a_name": self.sleeve_a_name,
            "sleeve_b_name": self.sleeve_b_name,
            "sleeve_a_weight": self.sleeve_a_weight,
            "sleeve_b_weight": self.sleeve_b_weight,
            "sleeve_a_mod_sharpe": self.sleeve_a_mod_sharpe,
            "sleeve_b_mod_sharpe": self.sleeve_b_mod_sharpe,
            "combined_mod_sharpe": self.combined_mod_sharpe,
            "daily_return_corr": self.daily_return_corr,
            "daily_pnl_corr": self.daily_pnl_corr,
            "active_day_overlap_pct": self.active_day_overlap_pct,
            "loss_day_coincidence_pct": self.loss_day_coincidence_pct,
            "drawdown_reduction_pct": self.drawdown_reduction_pct,
            "sharpe_uplift_vs_weighted": self.sharpe_uplift_vs_weighted,
            "sleeve_a_summary": self.sleeve_a_summary.to_json_dict(),
            "sleeve_b_summary": self.sleeve_b_summary.to_json_dict(),
            "combined_summary": self.combined_summary.to_json_dict(),
        }


def combine_portfolio_sleeves(
    sleeve_a: SleeveSpec,
    sleeve_b: SleeveSpec,
    *,
    alignment_mode: AlignmentMode = "intersection",
    start_date: str | None = None,
    end_date: str | None = None,
) -> CombinedPortfolioResult:
    """Align and combine two daily equity/trade sleeves with dollar-conserving compounding."""
    if alignment_mode not in ALIGNMENT_MODES:
        raise ValueError(
            f"Unsupported alignment_mode '{alignment_mode}'. Expected one of {ALIGNMENT_MODES}"
        )
    s_norm, e_norm = validate_session_date_bounds(start_date, end_date)

    w_a = float(sleeve_a.weight)
    w_b = float(sleeve_b.weight)
    if (w_a + w_b) <= 0.0:
        raise ValueError("At least one sleeve must have weight > 0")

    cap_a_scaled = w_a * float(sleeve_a.initial_capital)
    cap_b_scaled = w_b * float(sleeve_b.initial_capital)
    combined_initial_capital = cap_a_scaled + cap_b_scaled
    if combined_initial_capital <= 0.0 or not math.isfinite(combined_initial_capital):
        raise ValueError("combined_initial_capital must be finite and > 0")

    dates_a, raw_pnl_a, raw_cnt_a = _extract_sleeve_maps(sleeve_a, sleeve_a.trades)
    dates_b, raw_pnl_b, raw_cnt_b = _extract_sleeve_maps(sleeve_b, sleeve_b.trades)

    base_dates = (dates_a & dates_b) if alignment_mode == "intersection" else (dates_a | dates_b)
    aligned_dates = sorted(
        d
        for d in base_dates
        if (s_norm is None or d >= s_norm) and (e_norm is None or d <= e_norm)
    )
    if not aligned_dates:
        raise ValueError(
            f"No overlapping session_dates found for alignment_mode='{alignment_mode}' "
            f"within [{s_norm}, {e_norm}]"
        )
    aligned_set = set(aligned_dates)

    pnl_a_scaled: dict[str, float] = {
        d: (w_a * raw_pnl_a.get(d, 0.0) if w_a > 0.0 else 0.0) for d in aligned_dates
    }
    pnl_b_scaled: dict[str, float] = {
        d: (w_b * raw_pnl_b.get(d, 0.0) if w_b > 0.0 else 0.0) for d in aligned_dates
    }
    cnt_a_eff: dict[str, int] = {
        d: (raw_cnt_a.get(d, 0) if w_a > 0.0 else 0) for d in aligned_dates
    }
    cnt_b_eff: dict[str, int] = {
        d: (raw_cnt_b.get(d, 0) if w_b > 0.0 else 0) for d in aligned_dates
    }

    cap_a_eff = cap_a_scaled if w_a > 0.0 else float(sleeve_a.initial_capital)
    cap_b_eff = cap_b_scaled if w_b > 0.0 else float(sleeve_b.initial_capital)

    eq_a = _build_aligned_equity_frame(aligned_dates, pnl_a_scaled, cnt_a_eff, cap_a_eff)
    eq_b = _build_aligned_equity_frame(aligned_dates, pnl_b_scaled, cnt_b_eff, cap_b_eff)

    combined_pnl_map: dict[str, float] = {
        d: pnl_a_scaled[d] + pnl_b_scaled[d] for d in aligned_dates
    }
    combined_cnt_map: dict[str, int] = {
        d: cnt_a_eff[d] + cnt_b_eff[d] for d in aligned_dates
    }
    combined_eq = _build_aligned_equity_frame(
        aligned_dates, combined_pnl_map, combined_cnt_map, combined_initial_capital
    )
    combined_eq["sleeve_a_pnl"] = [pnl_a_scaled[d] for d in aligned_dates]
    combined_eq["sleeve_b_pnl"] = [pnl_b_scaled[d] for d in aligned_dates]

    trades_a = _filter_and_scale_trades(
        sleeve_a.trades, sleeve_name=sleeve_a.name, weight=w_a, aligned_set=aligned_set
    )
    trades_b = _filter_and_scale_trades(
        sleeve_b.trades, sleeve_name=sleeve_b.name, weight=w_b, aligned_set=aligned_set
    )
    combined_trades = _normalize_combined_trades([trades_a, trades_b])

    summary_a = compute_kpis_from_frames(eq_a, trades_a, initial_capital=cap_a_eff)
    summary_b = compute_kpis_from_frames(eq_b, trades_b, initial_capital=cap_b_eff)
    combined_summary = compute_kpis_from_frames(
        combined_eq, combined_trades, initial_capital=combined_initial_capital
    )

    ret_a_arr = eq_a["daily_return"].to_numpy(dtype=float)
    ret_b_arr = eq_b["daily_return"].to_numpy(dtype=float)
    ret_c_arr = combined_eq["daily_return"].to_numpy(dtype=float)
    pnl_a_arr = eq_a["daily_pnl"].to_numpy(dtype=float)
    pnl_b_arr = eq_b["daily_pnl"].to_numpy(dtype=float)
    cnt_a_arr = eq_a["trades_count"].to_numpy(dtype=float)
    cnt_b_arr = eq_b["trades_count"].to_numpy(dtype=float)

    sleeve_a_mod_sharpe = compute_modified_sharpe_from_daily_returns(ret_a_arr)
    sleeve_b_mod_sharpe = compute_modified_sharpe_from_daily_returns(ret_b_arr)
    combined_mod_sharpe = compute_modified_sharpe_from_daily_returns(ret_c_arr)

    daily_return_corr = _safe_corr(ret_a_arr, ret_b_arr)
    daily_pnl_corr = _safe_corr(pnl_a_arr, pnl_b_arr)
    active_day_overlap_pct = float(100.0 * np.mean((cnt_a_arr > 0) & (cnt_b_arr > 0)))
    loss_day_coincidence_pct = float(
        100.0 * np.mean((pnl_a_arr < 0.0) & (pnl_b_arr < 0.0))
    )

    weighted_dd = (
        cap_a_scaled * summary_a.max_drawdown_pct + cap_b_scaled * summary_b.max_drawdown_pct
    ) / combined_initial_capital
    drawdown_reduction_pct = (
        ((weighted_dd - combined_summary.max_drawdown_pct) / weighted_dd) * 100.0
        if weighted_dd > 0.0
        else 0.0
    )

    weighted_sharpe = (
        cap_a_scaled * summary_a.sharpe_ratio + cap_b_scaled * summary_b.sharpe_ratio
    ) / combined_initial_capital
    sharpe_uplift_vs_weighted = combined_summary.sharpe_ratio - weighted_sharpe

    return CombinedPortfolioResult(
        alignment_mode=alignment_mode,
        session_dates=aligned_dates,
        combined_initial_capital=combined_initial_capital,
        sleeve_a_name=sleeve_a.name,
        sleeve_b_name=sleeve_b.name,
        sleeve_a_weight=w_a,
        sleeve_b_weight=w_b,
        sleeve_a_summary=summary_a,
        sleeve_b_summary=summary_b,
        combined_summary=combined_summary,
        sleeve_a_mod_sharpe=sleeve_a_mod_sharpe,
        sleeve_b_mod_sharpe=sleeve_b_mod_sharpe,
        combined_mod_sharpe=combined_mod_sharpe,
        daily_return_corr=daily_return_corr,
        daily_pnl_corr=daily_pnl_corr,
        active_day_overlap_pct=active_day_overlap_pct,
        loss_day_coincidence_pct=loss_day_coincidence_pct,
        drawdown_reduction_pct=drawdown_reduction_pct,
        sharpe_uplift_vs_weighted=sharpe_uplift_vs_weighted,
        combined_equity_curve=combined_eq,
        combined_trades=combined_trades,
    )


def _read_csv_tolerating_empty(path: Path) -> pd.DataFrame:
    if path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def load_sleeve_from_dir(
    out_dir: Path,
    *,
    name: str,
    initial_capital: float,
    weight: float = 1.0,
    equity_file: str | None = None,
    trades_file: str | None = None,
) -> SleeveSpec:
    """Load a ``SleeveSpec`` from an output directory using explicit or priority filenames."""
    base_dir = Path(out_dir)
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Sleeve directory not found: {base_dir}")

    eq_path: Path | None = None
    if equity_file is not None:
        candidate = base_dir / equity_file
        if not candidate.is_file():
            raise FileNotFoundError(f"Equity curve file not found: {candidate}")
        eq_path = candidate
    else:
        for fname in _DEFAULT_EQUITY_FILES:
            candidate = base_dir / fname
            if candidate.is_file():
                eq_path = candidate
                break
        if eq_path is None:
            raise FileNotFoundError(
                f"No equity curve CSV found in {base_dir} "
                f"(checked: {', '.join(_DEFAULT_EQUITY_FILES)})"
            )

    tr_path: Path | None = None
    if trades_file is not None:
        candidate = base_dir / trades_file
        if not candidate.is_file():
            raise FileNotFoundError(f"Trade log file not found: {candidate}")
        tr_path = candidate
    else:
        if equity_file is not None and equity_file.endswith("_equity_curve.csv"):
            inferred = base_dir / f"{equity_file.removesuffix('_equity_curve.csv')}_trade_log.csv"
            if inferred.is_file():
                tr_path = inferred
        if tr_path is None:
            for fname in _DEFAULT_TRADES_FILES:
                candidate = base_dir / fname
                if candidate.is_file():
                    tr_path = candidate
                    break

    eq_df = _read_csv_tolerating_empty(eq_path)
    tr_df = _read_csv_tolerating_empty(tr_path) if tr_path is not None else pd.DataFrame()
    return SleeveSpec(
        name=name,
        equity_curve=eq_df,
        trades=tr_df,
        initial_capital=initial_capital,
        weight=weight,
    )
