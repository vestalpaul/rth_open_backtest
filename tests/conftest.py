"""Shared deterministic test data builders and fixtures for Phase 1 test suites."""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime, timedelta
from typing import Literal, cast

import numpy as np
import pandas as pd
import pytest

from rth_backtest.analytics import TradeRecord
from rth_backtest.bar_store import ET_TZ


def _should_disable_xdist_in_process(explicit_args: tuple[str, ...] | list[str]) -> bool:
    """Return True when pytest.main() runs in-process without an explicit -n flag."""
    basename = os.path.basename(sys.argv[0]).lower() if sys.argv else ""
    if basename in {"pytest", "pytest.exe", "__main__.py"}:
        return False
    return not any(
        a in {"-n", "--numprocesses"}
        or a.startswith("--numprocesses=")
        or (a.startswith("-n") and not a.startswith("--"))
        for a in explicit_args
    )


def pytest_load_initial_conftests(
    early_config: pytest.Config,
    parser: pytest.Parser,
    args: list[str],
) -> None:
    """Disable xdist worker spawning when pytest.main() runs in-process."""
    del parser
    if _should_disable_xdist_in_process(early_config.invocation_params.args):
        args.extend(["-n", "0"])


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Ensure programmatic pytest.main() stays in-process before xdist trylast setup."""
    if _should_disable_xdist_in_process(config.invocation_params.args):
        config.option.numprocesses = 0
        config.option.dist = "no"
        config.option.tx = []


def build_session_bars(
    session_date: str,
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    volumes: list[float],
    *,
    bar_minutes: int = 5,
    start_hour: int = 9,
    start_minute: int = 30,
) -> pd.DataFrame:
    """Construct a single-session RTH DataFrame at ``bar_minutes`` cadence."""
    base_dt = datetime.fromisoformat(
        f"{session_date}T{start_hour:02d}:{start_minute:02d}:00"
    ).replace(tzinfo=ET_TZ)
    timestamps = [
        (base_dt + timedelta(minutes=bar_minutes * idx)).astimezone(UTC)
        for idx in range(len(opens))
    ]
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        },
        index=pd.DatetimeIndex(timestamps, name="timestamp"),
    )


def generate_synthetic_rth_universe(
    n_days: int = 140,
    symbols: tuple[str, ...] = ("AAPL", "TSLA"),
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate deterministic multi-ticker 140-day 5m RTH OHLCV data with reversal setups."""
    rng = np.random.default_rng(seed)
    bdays = pd.bdate_range("2025-01-02", periods=n_days, freq="B")
    bars_per_day = 78  # 09:30 to 15:55 inclusive

    universe: dict[str, pd.DataFrame] = {}
    for sym_idx, symbol in enumerate(symbols):
        rows: list[pd.DataFrame] = []
        price = 150.0 + sym_idx * 75.0
        for d_idx, bday in enumerate(bdays):
            session_str = bday.strftime("%Y-%m-%d")
            day_open = price * (1.0 + rng.normal(0.0, 0.002))
            opens = np.zeros(bars_per_day, dtype=float)
            highs = np.zeros(bars_per_day, dtype=float)
            lows = np.zeros(bars_per_day, dtype=float)
            closes = np.zeros(bars_per_day, dtype=float)
            volumes = np.full(bars_per_day, 120_000.0, dtype=float)

            is_reversal_day = d_idx >= 20 and (d_idx % 3 == sym_idx % 2)
            is_long_setup = (d_idx + sym_idx) % 2 == 0

            cur = day_open
            for b in range(bars_per_day):
                if is_reversal_day and b == 0:
                    move = -0.0045 * day_open if is_long_setup else 0.0045 * day_open
                    o = day_open
                    c = day_open + move
                    h = max(o, c) + 0.001 * day_open
                    l_px = min(o, c) - 0.0015 * day_open
                    vol = 280_000.0
                elif is_reversal_day and b == 1:
                    o = cur
                    c = day_open + (0.0020 * day_open if is_long_setup else -0.0020 * day_open)
                    h = max(o, c) + 0.0010 * day_open
                    l_px = min(o, c) - 0.0005 * day_open
                    vol = 260_000.0
                elif is_reversal_day and 2 <= b <= 10:
                    drift = (0.0022 if is_long_setup else -0.0022) * day_open
                    if d_idx % 9 == 0:
                        drift = -drift * 1.4
                    o = cur
                    c = max(5.0, o + drift)
                    h = max(o, c) + 0.0012 * day_open
                    l_px = min(o, c) - 0.0012 * day_open
                    vol = 190_000.0
                else:
                    o = cur
                    step = rng.normal(0.0, 0.0012) * day_open
                    c = max(5.0, o + step)
                    wick_up = abs(rng.normal(0.0008, 0.0004)) * day_open
                    wick_dn = abs(rng.normal(0.0008, 0.0004)) * day_open
                    h = max(o, c) + wick_up
                    l_px = max(1.0, min(o, c) - wick_dn)
                    tod_factor = 1.6 if b < 6 else (1.3 if b > 70 else 0.9)
                    raw_vol = 100_000.0 * tod_factor * (1.0 + rng.normal(0.0, 0.1))
                    vol = float(max(20_000.0, raw_vol))

                opens[b] = round(o, 4)
                highs[b] = round(h, 4)
                lows[b] = round(l_px, 4)
                closes[b] = round(c, 4)
                volumes[b] = round(vol, 0)
                cur = closes[b]

            price = closes[-1]
            rows.append(
                build_session_bars(
                    session_str,
                    opens.tolist(),
                    highs.tolist(),
                    lows.tolist(),
                    closes.tolist(),
                    volumes.tolist(),
                )
            )

        universe[symbol] = pd.concat(rows).sort_index()
    return universe


def make_warmup_and_test_df(
    warmup_days: int = 20,
    morning_vol: float = 100_000.0,
    afternoon_vol: float = 100_000.0,
    *,
    bar_minutes: int = 5,
) -> tuple[pd.DataFrame, str]:
    """Create clean warmup days (100 -> 102 range) plus one target test date."""
    bdays = pd.bdate_range("2025-03-03", periods=warmup_days + 1, freq="B")
    bars_per_day = 390 // bar_minutes
    morning_cutoff_idx = 50 // bar_minutes
    frames: list[pd.DataFrame] = []
    for idx, bday in enumerate(bdays[:-1]):
        s_date = bday.strftime("%Y-%m-%d")
        base = 100.0 + (idx % 2) * 0.2
        opens = [base] * bars_per_day
        highs = [base + 2.0] * bars_per_day
        lows = [base - 2.0] * bars_per_day
        closes = [base + 0.5] * bars_per_day
        vols = [
            morning_vol if b <= morning_cutoff_idx else afternoon_vol
            for b in range(bars_per_day)
        ]
        frames.append(
            build_session_bars(
                s_date,
                opens,
                highs,
                lows,
                closes,
                vols,
                bar_minutes=bar_minutes,
            )
        )
    last_date = str(bdays.strftime("%Y-%m-%d")[-1])
    return pd.concat(frames).sort_index(), last_date


def make_trade_record(
    symbol: str,
    entry_iso: str,
    exit_iso: str,
    *,
    direction: Literal["long", "short"] = "long",
    session_date: str = "2025-05-01",
    session_rvol: float = 2.0,
    net_pnl: float = 100.0,
    planned_dollar_risk: float = 500.0,
    actual_dollar_risk: float = 500.0,
    entry_notional: float = 10_000.0,
    exit_reason: str = "eod_flatten",
) -> TradeRecord:
    """Create a synthetic ``TradeRecord`` for deterministic portfolio-constraint tests."""
    entry_ts = cast(pd.Timestamp, pd.Timestamp(entry_iso))
    exit_ts = cast(pd.Timestamp, pd.Timestamp(exit_iso))
    trig_ts = cast(pd.Timestamp, entry_ts - pd.Timedelta(minutes=5))
    r_mult = net_pnl / actual_dollar_risk if actual_dollar_risk > 0 else 0.0
    return TradeRecord(
        symbol=symbol,
        direction=direction,
        session_date=session_date,
        trigger_time=trig_ts,
        entry_time=entry_ts,
        exit_time=exit_ts,
        entry_price=100.0,
        entry_fill_price=100.05,
        stop_price=98.0 if direction == "long" else 102.0,
        risk_per_share=2.0,
        atr14=4.0,
        session_rvol=session_rvol,
        bar_rvol=2.0,
        vwap_dist_atr=0.2,
        disp_atr=0.4,
        shares=max(1, int(entry_notional // 100.0)),
        risk_shares=250,
        max_vol_shares=500,
        volume_capped=actual_dollar_risk < planned_dollar_risk,
        planned_dollar_risk=planned_dollar_risk,
        actual_dollar_risk=actual_dollar_risk,
        gross_pnl=net_pnl + 1.0,
        commission=1.0,
        net_pnl=net_pnl,
        r_multiple=r_mult,
        mfe_r=1.0,
        mae_r=0.2,
        bars_held=1,
        scale1_hit=False,
        scale2_hit=False,
        exit_reason=exit_reason,
        entry_notional=entry_notional,
    )
