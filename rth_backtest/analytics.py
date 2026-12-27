"""Canonical portfolio analytics, KPI summary, and artifact persistence bundle."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

VwapMode = Literal["off", "avoid_opposing", "strict_confluence"]
VWAP_MODES: tuple[VwapMode, ...] = ("off", "avoid_opposing", "strict_confluence")

EQUITY_CURVE_COLUMNS: list[str] = [
    "session_date",
    "daily_pnl",
    "daily_return",
    "trades_count",
    "equity",
    "peak_equity",
    "drawdown_dollars",
    "drawdown_pct",
]

PER_TICKER_COLUMNS: list[str] = [
    "symbol",
    "trades",
    "win_rate_pct",
    "avg_r",
    "profit_factor",
    "net_pnl",
    "volume_capped_trades",
]


@dataclass(frozen=True)
class PortfolioConfig:
    """Portfolio-level capital, risk, and concurrency constraints."""

    initial_capital: float = 20_000.0
    max_concurrent_positions: int = 5
    max_daily_trades: int = 10
    max_daily_loss_r: float = 3.0
    max_gross_leverage: float = 2.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-safe dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PortfolioConfig:
        """Construct ``PortfolioConfig`` from a mapping, using defaults for omitted keys."""
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def to_json(self) -> str:
        """Serialize configuration to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, payload: str) -> PortfolioConfig:
        """Deserialize configuration from a JSON string."""
        return cls.from_dict(json.loads(payload))


@dataclass
class TradeRecord:
    """Executed (or candidate) trade record with full attribution and risk telemetry."""

    symbol: str
    direction: Literal["long", "short"]
    session_date: str
    trigger_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    entry_fill_price: float
    stop_price: float
    risk_per_share: float
    atr14: float
    session_rvol: float
    bar_rvol: float
    vwap_dist_atr: float
    disp_atr: float
    shares: int
    risk_shares: int
    max_vol_shares: int
    volume_capped: bool
    planned_dollar_risk: float
    actual_dollar_risk: float
    gross_pnl: float
    commission: float
    net_pnl: float
    r_multiple: float
    mfe_r: float
    mae_r: float
    bars_held: int
    scale1_hit: bool
    scale2_hit: bool
    exit_reason: str
    entry_notional: float
    instrument: str = "equity"
    option_structure: str | None = None
    contracts: int | None = None
    dte: int | None = None
    entry_iv: float | None = None
    entry_delta: float | None = None
    long_strike: float | None = None
    short_strike: float | None = None
    entry_credit_debit: float | None = None  # Per-share signed fill (+debit paid, -credit received)
    max_risk: float | None = None


@dataclass
class RejectedTradeRecord:
    """Candidate trade rejected by portfolio-level constraints."""

    symbol: str
    direction: Literal["long", "short"]
    session_date: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    session_rvol: float
    vwap_dist_atr: float
    hypothetical_r: float
    hypothetical_net_pnl: float
    entry_notional: float
    reject_reason: str


@dataclass(frozen=True)
class PortfolioSummary:
    """Canonical typed portfolio KPI summary shared by engine, validation, and tearsheets."""

    trading_days: int = 0
    active_days_pct: float = 0.0
    trades: int = 0
    rejected_trades: int = 0
    volume_capped_trades: int = 0
    peak_concurrent_positions: int = 0
    win_rate_pct: float = 0.0
    avg_r: float = 0.0
    median_r: float = 0.0
    profit_factor: float = 0.0
    net_pnl: float = 0.0
    final_equity: float = 0.0
    total_return_pct: float = 0.0
    cagr_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown_dollars: float = 0.0
    max_drawdown_pct: float = 0.0
    max_drawdown_days: int = 0
    avg_mfe_r: float = 0.0
    avg_mae_r: float = 0.0

    def __getitem__(self, key: str) -> float | int:
        if key not in {f.name for f in fields(self)}:
            raise KeyError(key)
        return getattr(self, key)

    def to_dict(self) -> dict[str, float | int]:
        """Convert summary metrics to a plain dictionary."""
        return asdict(self)

    def to_json_dict(self) -> dict[str, float | int | str | None]:
        """Convert summary metrics to strict RFC-8259 JSON-compatible values."""
        out: dict[str, float | int | str | None] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, float) and math.isinf(val):
                out[f.name] = "Infinity" if val > 0 else "-Infinity"
            elif isinstance(val, float) and math.isnan(val):
                out[f.name] = None
            else:
                out[f.name] = val
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PortfolioSummary:
        """Rehydrate ``PortfolioSummary`` from a dictionary or parsed JSON object."""
        field_types = {f.name for f in fields(cls)}
        int_fields = {
            "trading_days",
            "trades",
            "rejected_trades",
            "volume_capped_trades",
            "peak_concurrent_positions",
            "max_drawdown_days",
        }
        kwargs: dict[str, Any] = {}
        for key, raw_val in data.items():
            if key not in field_types:
                continue
            if raw_val == "Infinity":
                kwargs[key] = float("inf")
            elif raw_val == "-Infinity":
                kwargs[key] = float("-inf")
            elif raw_val is None:
                kwargs[key] = 0 if key in int_fields else 0.0
            elif key in int_fields:
                kwargs[key] = int(raw_val)
            else:
                kwargs[key] = float(raw_val)
        return cls(**kwargs)


@dataclass
class PortfolioResult:
    """Complete portfolio backtest outputs and performance analytics."""

    trades: list[TradeRecord]
    rejected_trades: list[RejectedTradeRecord]
    equity_curve: pd.DataFrame
    summary: PortfolioSummary
    per_ticker: pd.DataFrame


def trades_to_dataframe(trades: Sequence[TradeRecord]) -> pd.DataFrame:
    """Convert a sequence of ``TradeRecord`` instances into a flat DataFrame."""
    if not trades:
        return pd.DataFrame(columns=[f.name for f in fields(TradeRecord)])
    return pd.DataFrame([asdict(t) for t in trades])


def _summarize_performance(
    *,
    initial_capital: float,
    final_equity: float,
    net_pnl: float,
    trading_days: int,
    active_days: int,
    daily_returns: np.ndarray,
    max_drawdown_dollars: float,
    max_drawdown_pct: float,
    max_drawdown_days: int,
    trade_pnls: np.ndarray,
    trade_rs: np.ndarray,
    mfe_rs: np.ndarray,
    mae_rs: np.ndarray,
    rejected_count: int,
    volume_capped_count: int,
    peak_concurrent: int,
) -> PortfolioSummary:
    """Single canonical KPI formula used by both live portfolio runs and CSV artifact loads."""
    n_trades = int(len(trade_pnls))
    active_days_pct = (active_days / trading_days) * 100.0 if trading_days > 0 else 0.0

    win_rate_pct = float(np.mean(trade_pnls > 0) * 100.0) if n_trades > 0 else 0.0
    avg_r = float(np.mean(trade_rs)) if n_trades > 0 and len(trade_rs) > 0 else 0.0
    median_r = float(np.median(trade_rs)) if n_trades > 0 and len(trade_rs) > 0 else 0.0
    avg_mfe_r = float(np.mean(mfe_rs)) if n_trades > 0 and len(mfe_rs) > 0 else 0.0
    avg_mae_r = float(np.mean(mae_rs)) if n_trades > 0 and len(mae_rs) > 0 else 0.0

    gross_wins = float(np.sum(trade_pnls[trade_pnls > 0])) if n_trades > 0 else 0.0
    gross_losses = float(np.abs(np.sum(trade_pnls[trade_pnls < 0]))) if n_trades > 0 else 0.0
    if gross_losses > 0:
        profit_factor = gross_wins / gross_losses
    elif gross_wins > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    total_return_pct = (
        ((final_equity / initial_capital) - 1.0) * 100.0 if initial_capital > 0 else 0.0
    )
    if trading_days > 0 and initial_capital > 0:
        if final_equity > 0:
            cagr_pct = ((final_equity / initial_capital) ** (252.0 / trading_days) - 1.0) * 100.0
        else:
            cagr_pct = -100.0
    else:
        cagr_pct = 0.0

    if trading_days >= 2 and len(daily_returns) >= 2:
        mean_ret = float(np.mean(daily_returns))
        std_ret = float(np.std(daily_returns, ddof=1))
        sharpe_ratio = math.sqrt(252.0) * mean_ret / std_ret if std_ret > 0 else 0.0
        downside = np.minimum(daily_returns, 0.0)
        tdd = float(np.sqrt(np.mean(downside**2)))
        sortino_ratio = math.sqrt(252.0) * mean_ret / tdd if tdd > 0 else 0.0
    else:
        sharpe_ratio = 0.0
        sortino_ratio = 0.0

    calmar_ratio = (cagr_pct / max_drawdown_pct) if max_drawdown_pct > 0 else 0.0

    return PortfolioSummary(
        trading_days=trading_days,
        active_days_pct=active_days_pct,
        trades=n_trades,
        rejected_trades=rejected_count,
        volume_capped_trades=volume_capped_count,
        peak_concurrent_positions=peak_concurrent,
        win_rate_pct=win_rate_pct,
        avg_r=avg_r,
        median_r=median_r,
        profit_factor=profit_factor,
        net_pnl=net_pnl,
        final_equity=final_equity,
        total_return_pct=total_return_pct,
        cagr_pct=cagr_pct,
        sharpe_ratio=sharpe_ratio,
        sortino_ratio=sortino_ratio,
        calmar_ratio=calmar_ratio,
        max_drawdown_dollars=max_drawdown_dollars,
        max_drawdown_pct=max_drawdown_pct,
        max_drawdown_days=max_drawdown_days,
        avg_mfe_r=avg_mfe_r,
        avg_mae_r=avg_mae_r,
    )


def compute_portfolio_analytics(
    accepted: Sequence[TradeRecord],
    rejected: Sequence[RejectedTradeRecord],
    session_dates: Sequence[str],
    p_cfg: PortfolioConfig | None = None,
    *,
    peak_concurrent: int = 0,
) -> PortfolioResult:
    """Build calendar-aligned daily equity curve, canonical KPI summary, and per-ticker table."""
    p_cfg = p_cfg or PortfolioConfig()
    sorted_dates = sorted(dict.fromkeys(str(d) for d in session_dates))

    daily_pnl_map: dict[str, float] = defaultdict(float)
    daily_count_map: dict[str, int] = defaultdict(int)
    for trade in accepted:
        daily_pnl_map[trade.session_date] += trade.net_pnl
        daily_count_map[trade.session_date] += 1

    eq_rows: list[dict[str, float | int | str]] = []
    equity = p_cfg.initial_capital
    peak_equity = p_cfg.initial_capital
    cur_dd_days = 0
    max_dd_days = 0

    for d in sorted_dates:
        pnl = daily_pnl_map.get(d, 0.0)
        prev_equity = equity
        equity += pnl
        daily_ret = (pnl / prev_equity) if prev_equity > 0 else 0.0
        peak_equity = max(peak_equity, equity)
        dd_dollars = equity - peak_equity
        dd_pct = (dd_dollars / peak_equity) * 100.0 if peak_equity > 0 else 0.0

        if equity < peak_equity:
            cur_dd_days += 1
            max_dd_days = max(max_dd_days, cur_dd_days)
        else:
            cur_dd_days = 0

        eq_rows.append(
            {
                "session_date": d,
                "daily_pnl": pnl,
                "daily_return": daily_ret,
                "trades_count": daily_count_map.get(d, 0),
                "equity": equity,
                "peak_equity": peak_equity,
                "drawdown_dollars": dd_dollars,
                "drawdown_pct": dd_pct,
            }
        )

    equity_df = (
        pd.DataFrame(eq_rows) if eq_rows else pd.DataFrame(columns=EQUITY_CURVE_COLUMNS)
    )

    trading_days = len(sorted_dates)
    active_days = sum(1 for d in sorted_dates if daily_count_map.get(d, 0) > 0)
    pnls = np.array([t.net_pnl for t in accepted], dtype=float)
    r_vals = np.array([t.r_multiple for t in accepted], dtype=float)
    mfe_vals = np.array([t.mfe_r for t in accepted], dtype=float)
    mae_vals = np.array([t.mae_r for t in accepted], dtype=float)
    net_pnl = float(np.sum(pnls)) if len(pnls) > 0 else 0.0
    final_equity = p_cfg.initial_capital + net_pnl
    daily_rets = (
        equity_df["daily_return"].to_numpy(dtype=float)
        if not equity_df.empty
        else np.array([], dtype=float)
    )
    max_dd_dollars = (
        float(np.abs(equity_df["drawdown_dollars"].min())) if not equity_df.empty else 0.0
    )
    max_dd_pct = float(np.abs(equity_df["drawdown_pct"].min())) if not equity_df.empty else 0.0

    summary = _summarize_performance(
        initial_capital=p_cfg.initial_capital,
        final_equity=final_equity,
        net_pnl=net_pnl,
        trading_days=trading_days,
        active_days=active_days,
        daily_returns=daily_rets,
        max_drawdown_dollars=max_dd_dollars,
        max_drawdown_pct=max_dd_pct,
        max_drawdown_days=max_dd_days,
        trade_pnls=pnls,
        trade_rs=r_vals,
        mfe_rs=mfe_vals,
        mae_rs=mae_vals,
        rejected_count=len(rejected),
        volume_capped_count=sum(1 for t in accepted if t.volume_capped),
        peak_concurrent=peak_concurrent,
    )

    ticker_rows: list[dict[str, float | int | str]] = []
    if accepted:
        by_sym: dict[str, list[TradeRecord]] = defaultdict(list)
        for t in accepted:
            by_sym[t.symbol].append(t)
        for sym in sorted(by_sym):
            grp = by_sym[sym]
            g_pnls = np.array([t.net_pnl for t in grp], dtype=float)
            g_r = np.array([t.r_multiple for t in grp], dtype=float)
            g_wins = float(np.sum(g_pnls[g_pnls > 0]))
            g_loss = float(np.abs(np.sum(g_pnls[g_pnls < 0])))
            pf = g_wins / g_loss if g_loss > 0 else (float("inf") if g_wins > 0 else 0.0)
            ticker_rows.append(
                {
                    "symbol": sym,
                    "trades": len(grp),
                    "win_rate_pct": float(np.mean(g_pnls > 0) * 100.0),
                    "avg_r": float(np.mean(g_r)),
                    "profit_factor": pf,
                    "net_pnl": float(np.sum(g_pnls)),
                    "volume_capped_trades": sum(1 for t in grp if t.volume_capped),
                }
            )
    per_ticker_df = pd.DataFrame(ticker_rows, columns=PER_TICKER_COLUMNS)

    return PortfolioResult(
        trades=list(accepted),
        rejected_trades=list(rejected),
        equity_curve=equity_df,
        summary=summary,
        per_ticker=per_ticker_df,
    )


def compute_kpis_from_frames(
    equity_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    *,
    initial_capital: float | None = None,
    rejected_count: int = 0,
    peak_concurrent: int = 0,
) -> PortfolioSummary:
    """Derive canonical ``PortfolioSummary`` directly from equity curve and trade DataFrames."""
    if not trade_df.empty and "net_pnl" in trade_df.columns:
        pnls = trade_df["net_pnl"].to_numpy(dtype=float)
        r_vals = (
            trade_df["r_multiple"].to_numpy(dtype=float)
            if "r_multiple" in trade_df.columns
            else np.zeros(len(trade_df), dtype=float)
        )
        mfe_vals = (
            trade_df["mfe_r"].to_numpy(dtype=float)
            if "mfe_r" in trade_df.columns
            else np.zeros(len(trade_df), dtype=float)
        )
        mae_vals = (
            trade_df["mae_r"].to_numpy(dtype=float)
            if "mae_r" in trade_df.columns
            else np.zeros(len(trade_df), dtype=float)
        )
        vol_capped = (
            int(np.sum(trade_df["volume_capped"].to_numpy(dtype=bool)))
            if "volume_capped" in trade_df.columns
            else 0
        )
    else:
        pnls = np.array([], dtype=float)
        r_vals = np.array([], dtype=float)
        mfe_vals = np.array([], dtype=float)
        mae_vals = np.array([], dtype=float)
        vol_capped = 0

    if equity_df.empty:
        init_cap = initial_capital if initial_capital is not None else 20_000.0
        net_pnl = float(np.sum(pnls)) if len(pnls) > 0 else 0.0
        return _summarize_performance(
            initial_capital=init_cap,
            final_equity=init_cap + net_pnl,
            net_pnl=net_pnl,
            trading_days=0,
            active_days=0,
            daily_returns=np.array([], dtype=float),
            max_drawdown_dollars=0.0,
            max_drawdown_pct=0.0,
            max_drawdown_days=0,
            trade_pnls=pnls,
            trade_rs=r_vals,
            mfe_rs=mfe_vals,
            mae_rs=mae_vals,
            rejected_count=rejected_count,
            volume_capped_count=vol_capped,
            peak_concurrent=peak_concurrent,
        )

    eq = equity_df["equity"].to_numpy(dtype=float)
    rets = equity_df["daily_return"].to_numpy(dtype=float)
    dd_dollars_series = (
        equity_df["drawdown_dollars"].to_numpy(dtype=float)
        if "drawdown_dollars" in equity_df.columns
        else np.zeros_like(eq)
    )
    dd_pct_series = equity_df["drawdown_pct"].to_numpy(dtype=float)
    peak_eq = equity_df["peak_equity"].to_numpy(dtype=float)

    if initial_capital is not None:
        init_cap = initial_capital
    elif "daily_pnl" in equity_df.columns and len(eq) > 0:
        init_cap = float(eq[0] - equity_df["daily_pnl"].iloc[0])
    else:
        init_cap = 20_000.0

    final_eq = float(eq[-1])
    net_pnl = final_eq - init_cap
    trading_days = len(eq)
    active_days = (
        int(np.sum(equity_df["trades_count"].to_numpy(dtype=float) > 0))
        if "trades_count" in equity_df.columns
        else 0
    )

    cur_streak = 0
    max_streak = 0
    for cur_e, pk_e in zip(eq, peak_eq, strict=True):
        if cur_e < pk_e:
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)
        else:
            cur_streak = 0

    return _summarize_performance(
        initial_capital=init_cap,
        final_equity=final_eq,
        net_pnl=net_pnl,
        trading_days=trading_days,
        active_days=active_days,
        daily_returns=rets,
        max_drawdown_dollars=float(np.abs(np.min(dd_dollars_series)))
        if len(dd_dollars_series) > 0
        else 0.0,
        max_drawdown_pct=float(np.abs(np.min(dd_pct_series)))
        if len(dd_pct_series) > 0
        else 0.0,
        max_drawdown_days=max_streak,
        trade_pnls=pnls,
        trade_rs=r_vals,
        mfe_rs=mfe_vals,
        mae_rs=mae_vals,
        rejected_count=rejected_count,
        volume_capped_count=vol_capped,
        peak_concurrent=peak_concurrent,
    )


def compute_modified_sharpe_from_daily_returns(daily_returns: np.ndarray) -> float:
    """Compute annualized Israelsen (2005) Modified Sharpe Ratio from daily returns."""
    raw = np.asarray(daily_returns, dtype=float).ravel()
    arr = raw[np.isfinite(raw)]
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


def pivot_sensitivity_grid(
    grid_df: pd.DataFrame,
    vwap_mode: VwapMode,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Pivot sensitivity grid for one ``vwap_mode`` into sorted ``(sharpe, avg_r)`` matrices."""
    if grid_df.empty or "vwap_mode" not in grid_df.columns:
        return None
    if "min_disp_atr" not in grid_df.columns or "min_session_rvol" not in grid_df.columns:
        return None
    sub = grid_df[grid_df["vwap_mode"] == vwap_mode]
    if sub.empty:
        return None

    piv_sharpe = sub.pivot_table(
        index="min_disp_atr",
        columns="min_session_rvol",
        values="sharpe_ratio",
        aggfunc="mean",
    ).sort_index()
    piv_sharpe = piv_sharpe.reindex(sorted(piv_sharpe.columns), axis=1)

    piv_avgr = sub.pivot_table(
        index="min_disp_atr",
        columns="min_session_rvol",
        values="avg_r",
        aggfunc="mean",
    ).sort_index()
    piv_avgr = piv_avgr.reindex(sorted(piv_avgr.columns), axis=1)
    return piv_sharpe, piv_avgr


def pivot_options_sensitivity_grid(
    grid_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Pivot an options sweep grid into sorted ``target_delta x dte_days`` matrices."""
    if grid_df.empty:
        return None
    if "target_delta" not in grid_df.columns or "dte_days" not in grid_df.columns:
        return None
    sub = grid_df.dropna(subset=["target_delta", "dte_days"])
    if sub.empty:
        return None
    if "instrument" in sub.columns and bool((sub["instrument"] == "equity").all()):
        return None
    if len(sub[["target_delta", "dte_days"]].drop_duplicates()) <= 1:
        return None

    piv_sharpe = sub.pivot_table(
        index="target_delta",
        columns="dte_days",
        values="sharpe_ratio",
        aggfunc="mean",
    ).sort_index()
    piv_sharpe = piv_sharpe.reindex(sorted(piv_sharpe.columns), axis=1)

    piv_avgr = sub.pivot_table(
        index="target_delta",
        columns="dte_days",
        values="avg_r",
        aggfunc="mean",
    ).sort_index()
    piv_avgr = piv_avgr.reindex(sorted(piv_avgr.columns), axis=1)
    return piv_sharpe, piv_avgr


def _read_optional_csv(path: Path) -> pd.DataFrame:
    """Load an optional CSV if present and non-empty, returning empty DataFrame otherwise."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return pd.DataFrame()


@dataclass
class BacktestArtifacts:
    """Canonical typed bundle of backtest, validation, and tearsheet artifact files."""

    TRADE_LOG_FILE = "portfolio_trade_log.csv"
    EQUITY_CURVE_FILE = "portfolio_equity_curve.csv"
    SUMMARY_FILE = "portfolio_summary.json"
    SENSITIVITY_GRID_FILE = "sensitivity_grid.csv"
    FRICTION_STRESS_FILE = "friction_stress_test.csv"
    WALK_FORWARD_FOLDS_FILE = "walk_forward_folds.csv"
    OOS_EQUITY_CURVE_FILE = "oos_equity_curve.csv"
    OOS_TRADE_LOG_FILE = "oos_trade_log.csv"
    AB_TELEMETRY_FILE = "ab_telemetry.csv"

    equity_curve: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=EQUITY_CURVE_COLUMNS)
    )
    trades: pd.DataFrame = field(default_factory=lambda: trades_to_dataframe([]))
    summary: PortfolioSummary | None = None
    per_ticker: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=PER_TICKER_COLUMNS)
    )
    sensitivity_grid: pd.DataFrame = field(default_factory=pd.DataFrame)
    friction_stress: pd.DataFrame = field(default_factory=pd.DataFrame)
    walk_forward_folds: pd.DataFrame = field(default_factory=pd.DataFrame)
    oos_equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    oos_trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    ab_telemetry: pd.DataFrame = field(default_factory=pd.DataFrame)

    def resolved_summary(self) -> PortfolioSummary:
        """Return explicit ``summary`` or derive it once from ``equity_curve`` and ``trades``."""
        if self.summary is not None:
            return self.summary
        return compute_kpis_from_frames(self.equity_curve, self.trades)

    @classmethod
    def from_portfolio_result(
        cls,
        result: PortfolioResult,
        *,
        sensitivity_grid: pd.DataFrame | None = None,
        friction_stress: pd.DataFrame | None = None,
        walk_forward_folds: pd.DataFrame | None = None,
        oos_result: PortfolioResult | None = None,
        ab_telemetry: pd.DataFrame | None = None,
    ) -> BacktestArtifacts:
        """Assemble a ``BacktestArtifacts`` bundle from in-memory simulation outputs."""
        return cls(
            equity_curve=result.equity_curve.copy(),
            trades=trades_to_dataframe(result.trades),
            summary=result.summary,
            per_ticker=result.per_ticker.copy(),
            sensitivity_grid=(
                sensitivity_grid.copy() if sensitivity_grid is not None else pd.DataFrame()
            ),
            friction_stress=(
                friction_stress.copy() if friction_stress is not None else pd.DataFrame()
            ),
            walk_forward_folds=(
                walk_forward_folds.copy() if walk_forward_folds is not None else pd.DataFrame()
            ),
            oos_equity_curve=(
                oos_result.equity_curve.copy() if oos_result is not None else pd.DataFrame()
            ),
            oos_trades=(
                trades_to_dataframe(oos_result.trades)
                if oos_result is not None
                else pd.DataFrame()
            ),
            ab_telemetry=(ab_telemetry.copy() if ab_telemetry is not None else pd.DataFrame()),
        )

    def save(self, out_dir: Path) -> Path:
        """Persist non-empty tables and canonical JSON summary into ``out_dir``."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self.trades.to_csv(out_dir / self.TRADE_LOG_FILE, index=False)
        self.equity_curve.to_csv(out_dir / self.EQUITY_CURVE_FILE, index=False)

        summary_obj = self.resolved_summary()
        (out_dir / self.SUMMARY_FILE).write_text(
            json.dumps(summary_obj.to_json_dict(), indent=2),
            encoding="utf-8",
        )

        optional_tables: tuple[tuple[str, pd.DataFrame], ...] = (
            (self.SENSITIVITY_GRID_FILE, self.sensitivity_grid),
            (self.FRICTION_STRESS_FILE, self.friction_stress),
            (self.WALK_FORWARD_FOLDS_FILE, self.walk_forward_folds),
            (self.OOS_EQUITY_CURVE_FILE, self.oos_equity_curve),
            (self.OOS_TRADE_LOG_FILE, self.oos_trades),
            (self.AB_TELEMETRY_FILE, self.ab_telemetry),
        )
        for filename, frame in optional_tables:
            if not frame.empty or (len(frame.columns) > 0 and filename == self.OOS_TRADE_LOG_FILE):
                frame.to_csv(out_dir / filename, index=False)

        return out_dir

    @classmethod
    def load(cls, out_dir: Path) -> BacktestArtifacts:
        """Load available CSV and JSON artifacts from ``out_dir``, tolerating absent files."""
        out_dir = Path(out_dir)
        eq_df = _read_optional_csv(out_dir / cls.EQUITY_CURVE_FILE)
        trade_df = _read_optional_csv(out_dir / cls.TRADE_LOG_FILE)
        summary_path = out_dir / cls.SUMMARY_FILE
        summary: PortfolioSummary | None = None
        if summary_path.exists() and summary_path.stat().st_size > 0:
            try:
                raw_summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
                if isinstance(raw_summary, Mapping):
                    summary = PortfolioSummary.from_dict(raw_summary)
            except (json.JSONDecodeError, OSError, TypeError, ValueError):
                summary = None
        if summary is None:
            summary = compute_kpis_from_frames(eq_df, trade_df)

        return cls(
            equity_curve=eq_df,
            trades=trade_df,
            summary=summary,
            sensitivity_grid=_read_optional_csv(out_dir / cls.SENSITIVITY_GRID_FILE),
            friction_stress=_read_optional_csv(out_dir / cls.FRICTION_STRESS_FILE),
            walk_forward_folds=_read_optional_csv(out_dir / cls.WALK_FORWARD_FOLDS_FILE),
            oos_equity_curve=_read_optional_csv(out_dir / cls.OOS_EQUITY_CURVE_FILE),
            oos_trades=_read_optional_csv(out_dir / cls.OOS_TRADE_LOG_FILE),
            ab_telemetry=_read_optional_csv(out_dir / cls.AB_TELEMETRY_FILE),
        )
