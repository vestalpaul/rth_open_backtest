"""Section 7 A/B Validation Telemetry, Persistence (JSON/CSV/SQLite), and Audit Engine."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from rth_backtest.strategies.institutional_short_dte.config import TelemetryConfig
from rth_backtest.strategies.institutional_short_dte.profile_and_execution import DriverTag
from rth_backtest.strategies.institutional_short_dte.signals import TradeDirection

ALLOWED_DRIVER_TAGS: tuple[DriverTag, ...] = (
    "AVWAP_LIQ_LVN",
    "AVWAP_LIQ_LVN_WALL_MAGNET",
    "FIB_ONLY",
    "INSIDE_HVN",
)
CALL_EFFICIENCY_WARNING_MSG = (
    "IV crush / Theta drag detected on calls — shift 1–2 strikes deeper ITM "
    "or route to Bull Call Debit Spreads."
)


@dataclass(frozen=True)
class TradeTelemetryRecord:
    """Exact Section 7.1 closed-trade telemetry schema."""

    trade_id: str
    symbol: str
    vehicle: str
    direction: TradeDirection
    setup_type: str
    driver_tag: DriverTag
    fib_confluence_flag: bool
    gex_regime: str
    dte_at_entry: int
    entry_timestamp_et: str
    exit_timestamp_et: str
    spot_entry: float
    spot_exit: float
    vix_entry: float
    vix_exit: float
    tick_at_entry: float
    rvol_5m_at_entry: float
    em_1d_dollars: float
    target_t1_em_multiple: float
    entry_delta: float
    entry_iv: float
    exit_iv: float
    entry_fill_mid: float
    weighted_exit_mid: float
    contracts: int
    realized_pnl_usd: float
    realized_pnl_pct: float
    risk_budget_usd: float
    r_multiple: float
    time_to_t1_minutes: float | None
    mae_pct: float
    mfe_pct: float
    exit_reason: str
    vega_theta_efficiency: float | None

    def __post_init__(self) -> None:
        if self.driver_tag not in ALLOWED_DRIVER_TAGS:
            raise ValueError(
                f"driver_tag must be one of {ALLOWED_DRIVER_TAGS}, got '{self.driver_tag}'"
            )
        if self.direction not in ("PUT", "CALL"):
            raise ValueError(f"direction must be 'PUT' or 'CALL', got '{self.direction}'")

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a plain JSON/SQLite-friendly dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TradeTelemetryRecord:
        """Rehydrate ``TradeTelemetryRecord`` from a mapping or SQLite/CSV row."""
        t1_raw = data.get("time_to_t1_minutes")
        vte_raw = data.get("vega_theta_efficiency")
        t1_val = float(t1_raw) if t1_raw is not None and pd.notna(t1_raw) else None
        vte_val = float(vte_raw) if vte_raw is not None and pd.notna(vte_raw) else None
        return cls(
            trade_id=str(data["trade_id"]),
            symbol=str(data["symbol"]),
            vehicle=str(data["vehicle"]),
            direction=cast(TradeDirection, str(data["direction"])),
            setup_type=str(data["setup_type"]),
            driver_tag=cast(DriverTag, str(data["driver_tag"])),
            fib_confluence_flag=bool(
                int(data["fib_confluence_flag"])
                if isinstance(data["fib_confluence_flag"], (int, float))
                else data["fib_confluence_flag"]
            ),
            gex_regime=str(data["gex_regime"]),
            dte_at_entry=int(data["dte_at_entry"]),
            entry_timestamp_et=str(data["entry_timestamp_et"]),
            exit_timestamp_et=str(data["exit_timestamp_et"]),
            spot_entry=float(data["spot_entry"]),
            spot_exit=float(data["spot_exit"]),
            vix_entry=float(data["vix_entry"]),
            vix_exit=float(data["vix_exit"]),
            tick_at_entry=float(data["tick_at_entry"]),
            rvol_5m_at_entry=float(data["rvol_5m_at_entry"]),
            em_1d_dollars=float(data["em_1d_dollars"]),
            target_t1_em_multiple=float(data["target_t1_em_multiple"]),
            entry_delta=float(data["entry_delta"]),
            entry_iv=float(data["entry_iv"]),
            exit_iv=float(data["exit_iv"]),
            entry_fill_mid=float(data["entry_fill_mid"]),
            weighted_exit_mid=float(data["weighted_exit_mid"]),
            contracts=int(data["contracts"]),
            realized_pnl_usd=float(data["realized_pnl_usd"]),
            realized_pnl_pct=float(data["realized_pnl_pct"]),
            risk_budget_usd=float(data["risk_budget_usd"]),
            r_multiple=float(data["r_multiple"]),
            time_to_t1_minutes=t1_val,
            mae_pct=float(data["mae_pct"]),
            mfe_pct=float(data["mfe_pct"]),
            exit_reason=str(data["exit_reason"]),
            vega_theta_efficiency=vte_val,
        )


@dataclass(frozen=True)
class ExpectancyStats:
    """Expectancy metrics for a cohort of closed trades."""

    trades: int
    win_rate: float
    avg_win_usd: float
    avg_loss_usd: float
    expectancy_usd: float
    avg_win_r: float
    avg_loss_r: float
    expectancy_r: float


@dataclass(frozen=True)
class CallEfficiencyAlert:
    """Rolling Vega/Theta efficiency diagnostic alert on winning Call trades."""

    triggered: bool
    rolling_avg_efficiency: float | None
    sample_count: int
    threshold: float
    warning_message: str | None


def compute_vega_theta_efficiency(
    *,
    direction: TradeDirection,
    entry_delta: float,
    spot_entry: float,
    spot_exit: float,
    contracts: int,
    realized_pnl_usd: float,
    contract_multiplier: int = 100,
) -> float | None:
    """Compute Section 7.2 ``Vega_Theta_Efficiency`` for favorable winning moves."""
    favorable_spot_move = (
        (spot_entry - spot_exit) if direction == "PUT" else (spot_exit - spot_entry)
    )
    if realized_pnl_usd <= 0.0 or favorable_spot_move <= 0.0 or contracts <= 0:
        return None
    theoretical_delta_pnl = (
        abs(entry_delta)
        * abs(spot_exit - spot_entry)
        * float(contract_multiplier)
        * float(contracts)
    )
    if theoretical_delta_pnl <= 1e-9:
        return None
    return float(realized_pnl_usd / theoretical_delta_pnl)


def compute_expectancy(records: Sequence[TradeTelemetryRecord]) -> ExpectancyStats:
    """Compute Section 7.2 Expectancy in USD and R-multiples."""
    n = len(records)
    if n == 0:
        return ExpectancyStats(
            trades=0,
            win_rate=0.0,
            avg_win_usd=0.0,
            avg_loss_usd=0.0,
            expectancy_usd=0.0,
            avg_win_r=0.0,
            avg_loss_r=0.0,
            expectancy_r=0.0,
        )

    wins = [r for r in records if r.realized_pnl_usd > 0.0]
    losses = [r for r in records if r.realized_pnl_usd <= 0.0]
    win_rate = float(len(wins)) / float(n)
    loss_rate = 1.0 - win_rate

    avg_win_usd = float(np.mean([r.realized_pnl_usd for r in wins])) if wins else 0.0
    avg_loss_usd = float(np.mean([abs(r.realized_pnl_usd) for r in losses])) if losses else 0.0
    exp_usd = (win_rate * avg_win_usd) - (loss_rate * avg_loss_usd)

    avg_win_r = float(np.mean([r.r_multiple for r in wins])) if wins else 0.0
    avg_loss_r = float(np.mean([abs(r.r_multiple) for r in losses])) if losses else 0.0
    exp_r = (win_rate * avg_win_r) - (loss_rate * avg_loss_r)

    return ExpectancyStats(
        trades=n,
        win_rate=win_rate,
        avg_win_usd=avg_win_usd,
        avg_loss_usd=avg_loss_usd,
        expectancy_usd=exp_usd,
        avg_win_r=avg_win_r,
        avg_loss_r=avg_loss_r,
        expectancy_r=exp_r,
    )


def evaluate_call_efficiency_alert(
    records: Sequence[TradeTelemetryRecord],
    *,
    config: TelemetryConfig | None = None,
) -> CallEfficiencyAlert:
    """Check rolling 10-trade Call ``Vega_Theta_Efficiency < 0.80`` diagnostic alert."""
    cfg = config or TelemetryConfig()
    eligible = [
        float(r.vega_theta_efficiency)
        for r in records
        if r.direction == "CALL"
        and r.realized_pnl_usd > 0.0
        and r.vega_theta_efficiency is not None
        and math.isfinite(r.vega_theta_efficiency)
    ]
    if not eligible:
        return CallEfficiencyAlert(
            triggered=False,
            rolling_avg_efficiency=None,
            sample_count=0,
            threshold=cfg.vega_theta_efficiency_alert_threshold,
            warning_message=None,
        )

    window_vals = eligible[-cfg.vega_theta_rolling_window :]
    rolling_avg = float(np.mean(window_vals))
    triggered = (
        len(window_vals) >= cfg.vega_theta_rolling_window
        and rolling_avg < cfg.vega_theta_efficiency_alert_threshold
    )
    return CallEfficiencyAlert(
        triggered=triggered,
        rolling_avg_efficiency=rolling_avg,
        sample_count=len(window_vals),
        threshold=cfg.vega_theta_efficiency_alert_threshold,
        warning_message=CALL_EFFICIENCY_WARNING_MSG if triggered else None,
    )


def records_to_dataframe(records: Sequence[TradeTelemetryRecord]) -> pd.DataFrame:
    """Convert telemetry records into a flat DataFrame preserving schema order."""
    cols = [f.name for f in fields(TradeTelemetryRecord)]
    if not records:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame([r.to_dict() for r in records], columns=cols)


def build_ab_comparison_table(records: Sequence[TradeTelemetryRecord]) -> pd.DataFrame:
    """Build Section 7.2 A/B comparison table across driver_tag cohorts."""
    cols = [
        "driver_tag",
        "trades",
        "win_rate",
        "expectancy_usd",
        "expectancy_r",
        "median_time_to_t1_minutes",
        "time_stop_exit_rate",
        "avg_mae_pct",
        "avg_mfe_pct",
        "avg_vega_theta_efficiency",
    ]
    if not records:
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, Any]] = []
    for tag in ALLOWED_DRIVER_TAGS:
        sub = [r for r in records if r.driver_tag == tag]
        if not sub:
            continue
        stats = compute_expectancy(sub)
        t1_times = [
            float(r.time_to_t1_minutes)
            for r in sub
            if r.time_to_t1_minutes is not None and math.isfinite(r.time_to_t1_minutes)
        ]
        time_stops = sum(1 for r in sub if "TIME_STOP" in r.exit_reason)
        vtes = [
            float(r.vega_theta_efficiency)
            for r in sub
            if r.vega_theta_efficiency is not None and math.isfinite(r.vega_theta_efficiency)
        ]
        rows.append(
            {
                "driver_tag": tag,
                "trades": stats.trades,
                "win_rate": stats.win_rate,
                "expectancy_usd": stats.expectancy_usd,
                "expectancy_r": stats.expectancy_r,
                "median_time_to_t1_minutes": float(np.median(t1_times)) if t1_times else np.nan,
                "time_stop_exit_rate": float(time_stops) / float(len(sub)),
                "avg_mae_pct": float(np.mean([r.mae_pct for r in sub])),
                "avg_mfe_pct": float(np.mean([r.mfe_pct for r in sub])),
                "avg_vega_theta_efficiency": float(np.mean(vtes)) if vtes else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=cols)


def build_direction_audit_table(records: Sequence[TradeTelemetryRecord]) -> pd.DataFrame:
    """Aggregate expectancy and Vega/Theta efficiency by direction (``PUT`` vs ``CALL``)."""
    cols: list[str] = [
        "direction",
        "trades",
        "win_rate",
        "expectancy_usd",
        "expectancy_r",
        "avg_vega_theta_efficiency",
    ]
    if not records:
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, Any]] = []
    dirs: tuple[Literal["PUT", "CALL"], ...] = ("PUT", "CALL")
    for direction in dirs:
        sub = [r for r in records if r.direction == direction]
        if not sub:
            continue
        stats = compute_expectancy(sub)
        vtes = [
            float(r.vega_theta_efficiency)
            for r in sub
            if r.vega_theta_efficiency is not None and math.isfinite(r.vega_theta_efficiency)
        ]
        rows.append(
            {
                "direction": direction,
                "trades": stats.trades,
                "win_rate": stats.win_rate,
                "expectancy_usd": stats.expectancy_usd,
                "expectancy_r": stats.expectancy_r,
                "avg_vega_theta_efficiency": float(np.mean(vtes)) if vtes else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=cols)


class TelemetryStore:
    """Persistence helpers for ``TradeTelemetryRecord`` across JSON, CSV, and SQLite."""

    TABLE_NAME = "trade_telemetry"

    @staticmethod
    def save_json(records: Sequence[TradeTelemetryRecord], path: Path | str) -> Path:
        """Write telemetry records to a JSON array file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = [r.to_dict() for r in records]
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @staticmethod
    def load_json(path: Path | str) -> list[TradeTelemetryRecord]:
        """Load telemetry records from a JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return [TradeTelemetryRecord.from_dict(cast(Mapping[str, Any], row)) for row in raw]

    @staticmethod
    def save_csv(records: Sequence[TradeTelemetryRecord], path: Path | str) -> Path:
        """Write telemetry records to a CSV file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        records_to_dataframe(records).to_csv(target, index=False)
        return target

    @staticmethod
    def load_csv(path: Path | str) -> list[TradeTelemetryRecord]:
        """Load telemetry records from a CSV file."""
        target = Path(path)
        if not target.exists() or target.stat().st_size == 0:
            return []
        df = pd.read_csv(target)
        return [
            TradeTelemetryRecord.from_dict(cast(Mapping[str, Any], row))
            for row in df.to_dict(orient="records")
        ]

    @classmethod
    def _ensure_sqlite_table(cls, conn: sqlite3.Connection) -> None:
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {cls.TABLE_NAME} (
                trade_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                vehicle TEXT NOT NULL,
                direction TEXT NOT NULL,
                setup_type TEXT NOT NULL,
                driver_tag TEXT NOT NULL,
                fib_confluence_flag INTEGER NOT NULL,
                gex_regime TEXT NOT NULL,
                dte_at_entry INTEGER NOT NULL,
                entry_timestamp_et TEXT NOT NULL,
                exit_timestamp_et TEXT NOT NULL,
                spot_entry REAL NOT NULL,
                spot_exit REAL NOT NULL,
                vix_entry REAL NOT NULL,
                vix_exit REAL NOT NULL,
                tick_at_entry REAL NOT NULL,
                rvol_5m_at_entry REAL NOT NULL,
                em_1d_dollars REAL NOT NULL,
                target_t1_em_multiple REAL NOT NULL,
                entry_delta REAL NOT NULL,
                entry_iv REAL NOT NULL,
                exit_iv REAL NOT NULL,
                entry_fill_mid REAL NOT NULL,
                weighted_exit_mid REAL NOT NULL,
                contracts INTEGER NOT NULL,
                realized_pnl_usd REAL NOT NULL,
                realized_pnl_pct REAL NOT NULL,
                risk_budget_usd REAL NOT NULL,
                r_multiple REAL NOT NULL,
                time_to_t1_minutes REAL,
                mae_pct REAL NOT NULL,
                mfe_pct REAL NOT NULL,
                exit_reason TEXT NOT NULL,
                vega_theta_efficiency REAL
            )
            """
        )

    @classmethod
    def save_sqlite(
        cls,
        records: Sequence[TradeTelemetryRecord],
        target: Path | str | sqlite3.Connection,
    ) -> None:
        """Persist telemetry records idempotently into SQLite (file path or Connection)."""
        owns_conn = not isinstance(target, sqlite3.Connection)
        if owns_conn:
            path_obj = Path(cast(Path | str, target))
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path_obj))
        else:
            conn = cast(sqlite3.Connection, target)

        try:
            cls._ensure_sqlite_table(conn)
            col_names = [f.name for f in fields(TradeTelemetryRecord)]
            placeholders = ", ".join("?" for _ in col_names)
            cols_sql = ", ".join(col_names)
            sql = (
                f"INSERT OR REPLACE INTO {cls.TABLE_NAME} "
                f"({cols_sql}) VALUES ({placeholders})"
            )
            rows = []
            for r in records:
                d = r.to_dict()
                d["fib_confluence_flag"] = int(r.fib_confluence_flag)
                rows.append(tuple(d[c] for c in col_names))
            conn.executemany(sql, rows)
            conn.commit()
        finally:
            if owns_conn:
                conn.close()

    @classmethod
    def load_sqlite(cls, target: Path | str | sqlite3.Connection) -> list[TradeTelemetryRecord]:
        """Read all telemetry records ordered chronologically from SQLite."""
        owns_conn = not isinstance(target, sqlite3.Connection)
        conn = (
            sqlite3.connect(str(target))
            if owns_conn
            else cast(sqlite3.Connection, target)
        )
        try:
            conn.row_factory = sqlite3.Row
            cls._ensure_sqlite_table(conn)
            cur = conn.execute(
                f"SELECT * FROM {cls.TABLE_NAME} ORDER BY entry_timestamp_et ASC"
            )
            return [TradeTelemetryRecord.from_dict(dict(row)) for row in cur.fetchall()]
        finally:
            if owns_conn:
                conn.close()
