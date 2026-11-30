"""Static high-DPI PNG and interactive self-contained HTML backtest tearsheets."""

from __future__ import annotations

import argparse
import html
import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.gridspec import GridSpec
from plotly.subplots import make_subplots

VWAP_ORDER = ("off", "avoid_opposing", "strict_confluence")


def _read_optional_csv(path: Path) -> pd.DataFrame:
    """Load a CSV if present and non-empty, returning an empty DataFrame otherwise."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _compute_kpis(eq_df: pd.DataFrame, trade_df: pd.DataFrame) -> dict[str, float | int]:
    """Derive summary KPIs from equity curve and trade log DataFrames."""
    if eq_df.empty:
        return {
            "net_pnl": 0.0,
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_dd_pct": 0.0,
            "max_dd_days": 0,
            "trades": len(trade_df),
            "win_rate_pct": 0.0,
            "avg_r": 0.0,
            "profit_factor": 0.0,
        }

    eq = eq_df["equity"].to_numpy(dtype=float)
    rets = eq_df["daily_return"].to_numpy(dtype=float)
    dd_pct_series = eq_df["drawdown_pct"].to_numpy(dtype=float)
    peak_eq = eq_df["peak_equity"].to_numpy(dtype=float)

    initial_cap = float(eq[0] - eq_df["daily_pnl"].iloc[0]) if len(eq) > 0 else 100_000.0
    final_eq = float(eq[-1])
    net_pnl = final_eq - initial_cap
    total_ret_pct = ((final_eq / initial_cap) - 1.0) * 100.0 if initial_cap > 0 else 0.0
    n_days = len(eq)
    if n_days > 0 and initial_cap > 0:
        if final_eq > 0:
            cagr_pct = ((final_eq / initial_cap) ** (252.0 / n_days) - 1.0) * 100.0
        else:
            cagr_pct = -100.0
    else:
        cagr_pct = 0.0

    if n_days >= 2:
        mean_r = float(np.mean(rets))
        std_r = float(np.std(rets, ddof=1))
        sharpe = math.sqrt(252.0) * mean_r / std_r if std_r > 0 else 0.0
        tdd = float(np.sqrt(np.mean(np.minimum(rets, 0.0) ** 2)))
        sortino = math.sqrt(252.0) * mean_r / tdd if tdd > 0 else 0.0
    else:
        sharpe = 0.0
        sortino = 0.0

    max_dd_pct = float(np.abs(np.min(dd_pct_series))) if len(dd_pct_series) > 0 else 0.0
    cur_streak = 0
    max_streak = 0
    for cur_e, pk_e in zip(eq, peak_eq, strict=True):
        if cur_e < pk_e:
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)
        else:
            cur_streak = 0

    n_trades = len(trade_df)
    if n_trades > 0 and "net_pnl" in trade_df.columns:
        pnls = trade_df["net_pnl"].to_numpy(dtype=float)
        r_vals = trade_df["r_multiple"].to_numpy(dtype=float)
        win_rate = float(np.mean(pnls > 0) * 100.0)
        avg_r = float(np.mean(r_vals))
        wins = float(np.sum(pnls[pnls > 0]))
        losses = float(np.abs(np.sum(pnls[pnls < 0])))
        pf = wins / losses if losses > 0 else (float("inf") if wins > 0 else 0.0)
    else:
        win_rate = 0.0
        avg_r = 0.0
        pf = 0.0

    return {
        "net_pnl": net_pnl,
        "total_return_pct": total_ret_pct,
        "cagr_pct": cagr_pct,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_dd_pct": max_dd_pct,
        "max_dd_days": max_streak,
        "trades": n_trades,
        "win_rate_pct": win_rate,
        "avg_r": avg_r,
        "profit_factor": pf,
    }


def render_png_tearsheet(
    out_dir: Path,
    eq_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    oos_eq_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    grid_df: pd.DataFrame,
) -> Path:
    """Render the 4-row static high-DPI PNG tearsheet."""
    out_path = out_dir / "backtest_tearsheet.png"
    fig = plt.figure(figsize=(15, 12), dpi=200, constrained_layout=True)
    gs = GridSpec(4, 6, figure=fig, height_ratios=[1.25, 0.9, 1.15, 1.0])

    kpis = _compute_kpis(eq_df, trade_df)

    # Row 1: Equity Curve (Baseline vs OOS) + OOS fold shading + KPI callout.
    ax_eq = fig.add_subplot(gs[0, :])
    if not eq_df.empty:
        dates = pd.to_datetime(eq_df["session_date"])
        ax_eq.plot(
            dates,
            eq_df["equity"],
            color="#1f77b4",
            linewidth=2.0,
            label="Baseline Equity ($)",
        )
        if not oos_eq_df.empty:
            oos_dates = pd.to_datetime(oos_eq_df["session_date"])
            ax_eq.plot(
                oos_dates,
                oos_eq_df["equity"],
                color="#d62728",
                linewidth=2.0,
                linestyle="--",
                label="Walk-Forward OOS Equity ($)",
            )
        if not folds_df.empty:
            for fold_pos, (_, row) in enumerate(folds_df.iterrows()):
                t_start = float(mdates.date2num(pd.to_datetime(str(row["test_start"]))))
                t_end = float(mdates.date2num(pd.to_datetime(str(row["test_end"]))))
                shade = "#ffe8cc" if fold_pos % 2 == 0 else "#e6f2ff"
                ax_eq.axvspan(t_start, t_end, color=shade, alpha=0.35, zorder=0)

        ax_eq.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax_eq.legend(loc="upper left", frameon=True)

    kpi_text = (
        f"Trades: {kpis['trades']}  |  Win Rate: {kpis['win_rate_pct']:.1f}%\n"
        f"Net P&L: ${kpis['net_pnl']:,.0f} ({kpis['total_return_pct']:.1f}%)\n"
        f"Sharpe: {kpis['sharpe_ratio']:.2f}  |  Sortino: {kpis['sortino_ratio']:.2f}\n"
        f"Avg R: {kpis['avg_r']:.2f}R  |  Max DD: {kpis['max_dd_pct']:.2f}%"
    )
    ax_eq.text(
        0.99,
        0.05,
        kpi_text,
        transform=ax_eq.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "#888",
        },
    )
    ax_eq.set_title("RTH Open Reversal — Portfolio Equity Curve", fontsize=12, fontweight="bold")
    ax_eq.set_ylabel("Equity ($)")
    ax_eq.grid(True, linestyle=":", alpha=0.5)

    # Row 2: Underwater Drawdown (%).
    ax_dd = fig.add_subplot(gs[1, :])
    if not eq_df.empty:
        dates = pd.to_datetime(eq_df["session_date"])
        dd_vals = eq_df["drawdown_pct"].to_numpy(dtype=float)
        ax_dd.fill_between(dates, dd_vals, 0.0, color="#d62728", alpha=0.25)
        ax_dd.plot(dates, dd_vals, color="#d62728", linewidth=1.3)
        trough_idx = int(np.argmin(dd_vals))
        trough_val = float(dd_vals[trough_idx])
        trough_date = dates.iloc[trough_idx]
        ax_dd.scatter([trough_date], [trough_val], color="#8b0000", s=35, zorder=5)
        ax_dd.annotate(
            f"Max DD: {trough_val:.2f}% ({kpis['max_dd_days']}d)",
            xy=(float(mdates.date2num(trough_date)), trough_val),
            xytext=(10, -14),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#8b0000",
        )
        ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_dd.set_title("Underwater Drawdown (%)", fontsize=11, fontweight="bold")
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.grid(True, linestyle=":", alpha=0.5)

    # Row 3: 3-panel Sensitivity Heatmap faceted by vwap_mode.
    if not grid_df.empty:
        sh_arr = grid_df["sharpe_ratio"].to_numpy(dtype=float)
        vmin = float(np.nanmin(sh_arr))
        vmax = float(np.nanmax(sh_arr))
    else:
        vmin = -1.0
        vmax = 2.0
    if math.isclose(vmin, vmax):
        vmin -= 0.5
        vmax += 0.5

    for panel_idx, mode in enumerate(VWAP_ORDER):
        ax_hm = fig.add_subplot(gs[2, panel_idx * 2 : (panel_idx + 1) * 2])
        sub = grid_df[grid_df["vwap_mode"] == mode] if not grid_df.empty else pd.DataFrame()
        if sub.empty:
            ax_hm.text(0.5, 0.5, "No grid data", ha="center", va="center")
            ax_hm.set_title(f"VWAP: {mode}", fontsize=10, fontweight="bold")
            continue

        piv_sharpe = sub.pivot(
            index="min_disp_atr",
            columns="min_session_rvol",
            values="sharpe_ratio",
        ).sort_index()
        piv_avgr = sub.pivot(
            index="min_disp_atr",
            columns="min_session_rvol",
            values="avg_r",
        ).sort_index()
        arr = piv_sharpe.to_numpy(dtype=float)
        avgr_arr = piv_avgr.to_numpy(dtype=float)
        im = ax_hm.imshow(arr, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")

        ax_hm.set_xticks(range(len(piv_sharpe.columns)))
        ax_hm.set_xticklabels([f"{float(c):.2f}" for c in piv_sharpe.columns], fontsize=8)
        ax_hm.set_yticks(range(len(piv_sharpe.index)))
        ax_hm.set_yticklabels([f"{float(r):.2f}" for r in piv_sharpe.index], fontsize=8)
        ax_hm.set_xlabel("min_session_rvol", fontsize=8.5)
        if panel_idx == 0:
            ax_hm.set_ylabel("min_disp_atr", fontsize=8.5)
        ax_hm.set_title(f"VWAP: {mode}", fontsize=10, fontweight="bold")

        for r_i in range(arr.shape[0]):
            for c_i in range(arr.shape[1]):
                sh_val = float(arr[r_i, c_i])
                ar_val = float(avgr_arr[r_i, c_i])
                ax_hm.text(
                    c_i,
                    r_i,
                    f"{sh_val:.2f}\n({ar_val:+.2f}R)",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black",
                )
        if panel_idx == 2:
            fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04, label="Sharpe")

    # Row 4 Left: Per-ticker Net P&L ($) horizontal bar chart.
    ax_sym = fig.add_subplot(gs[3, 0:3])
    if not trade_df.empty and "symbol" in trade_df.columns:
        sym_series = pd.Series(trade_df.groupby("symbol")["net_pnl"].sum(), dtype=float)
        sym_pnl = sym_series.sort_values(ascending=True)
        colors = ["#2ca02c" if v >= 0 else "#d62728" for v in sym_pnl.to_numpy(dtype=float)]
        ax_sym.barh(sym_pnl.index.tolist(), sym_pnl.to_numpy(dtype=float), color=colors, alpha=0.85)
        ax_sym.axvline(0.0, color="#333", linewidth=0.8)
    else:
        ax_sym.text(0.5, 0.5, "No trades", ha="center", va="center", transform=ax_sym.transAxes)
    ax_sym.set_title("Per-Ticker Net P&L ($)", fontsize=10.5, fontweight="bold")
    ax_sym.set_xlabel("Net P&L ($)")
    ax_sym.grid(True, axis="x", linestyle=":", alpha=0.5)

    # Row 4 Right: Exit reason counts with mean R-multiple labels.
    ax_exit = fig.add_subplot(gs[3, 3:6])
    if not trade_df.empty and "exit_reason" in trade_df.columns:
        exit_grp = (
            trade_df.groupby("exit_reason")
            .agg(count=("r_multiple", "count"), mean_r=("r_multiple", "mean"))
            .sort_values("count", ascending=True)
        )
        counts_arr = exit_grp["count"].to_numpy(dtype=float)
        mean_r_arr = exit_grp["mean_r"].to_numpy(dtype=float)
        bars = ax_exit.barh(
            exit_grp.index.tolist(),
            counts_arr,
            color="#4c78a8",
            alpha=0.85,
        )
        max_cnt = float(np.max(counts_arr)) if len(counts_arr) > 0 else 1.0
        ax_exit.set_xlim(0.0, max_cnt * 1.32)
        for bar, cnt_val, mr_val in zip(bars, counts_arr, mean_r_arr, strict=True):
            ax_exit.text(
                bar.get_width() + max_cnt * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{int(cnt_val)} ({float(mr_val):+.2f}R)",
                va="center",
                fontsize=8,
            )
    else:
        ax_exit.text(0.5, 0.5, "No trades", ha="center", va="center", transform=ax_exit.transAxes)
    ax_exit.set_title("Exit Reason Breakdown (Count & Mean R)", fontsize=10.5, fontweight="bold")
    ax_exit.set_xlabel("Trade Count")
    ax_exit.grid(True, axis="x", linestyle=":", alpha=0.5)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def render_html_report(
    out_dir: Path,
    eq_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    oos_eq_df: pd.DataFrame,
    grid_df: pd.DataFrame,
    stress_df: pd.DataFrame,
) -> Path:
    """Render a self-contained interactive Plotly HTML dashboard."""
    out_path = out_dir / "backtest_report.html"
    kpis = _compute_kpis(eq_df, trade_df)

    # 1. Synchronized Equity & Underwater Drawdown Figure.
    fig_eq = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
        subplot_titles=("Portfolio Equity Curve ($)", "Underwater Drawdown (%)"),
    )
    if not eq_df.empty:
        fig_eq.add_trace(
            go.Scatter(
                x=eq_df["session_date"],
                y=eq_df["equity"],
                mode="lines",
                name="Baseline Equity",
                line={"color": "#1f77b4", "width": 2.2},
            ),
            row=1,
            col=1,
        )
        if not oos_eq_df.empty:
            fig_eq.add_trace(
                go.Scatter(
                    x=oos_eq_df["session_date"],
                    y=oos_eq_df["equity"],
                    mode="lines",
                    name="Walk-Forward OOS Equity",
                    line={"color": "#d62728", "width": 2.0, "dash": "dash"},
                ),
                row=1,
                col=1,
            )
        fig_eq.add_trace(
            go.Scatter(
                x=eq_df["session_date"],
                y=eq_df["drawdown_pct"],
                mode="lines",
                fill="tozeroy",
                name="Drawdown %",
                line={"color": "#d62728", "width": 1.4},
                fillcolor="rgba(214,39,40,0.22)",
            ),
            row=2,
            col=1,
        )
    fig_eq.update_layout(height=540, template="plotly_white", hovermode="x unified")

    # 2. vwap_mode-switchable Sensitivity Heatmap.
    fig_hm = go.Figure()
    buttons: list[dict[str, object]] = []
    if not grid_df.empty:
        present_modes = [
            mode for mode in VWAP_ORDER if not grid_df[grid_df["vwap_mode"] == mode].empty
        ]
        n_present = len(present_modes)
        for trace_idx, mode in enumerate(present_modes):
            sub = grid_df[grid_df["vwap_mode"] == mode]
            piv_sh = sub.pivot(
                index="min_disp_atr",
                columns="min_session_rvol",
                values="sharpe_ratio",
            ).sort_index()
            piv_ar = sub.pivot(
                index="min_disp_atr",
                columns="min_session_rvol",
                values="avg_r",
            ).sort_index()
            piv_sh_arr = piv_sh.to_numpy(dtype=float)
            piv_ar_arr = piv_ar.to_numpy(dtype=float)
            text_grid = [
                [
                    f"Sharpe: {float(piv_sh_arr[r, c]):.2f}"
                    f"<br>Avg R: {float(piv_ar_arr[r, c]):+.2f}"
                    for c in range(piv_sh_arr.shape[1])
                ]
                for r in range(piv_sh_arr.shape[0])
            ]
            fig_hm.add_trace(
                go.Heatmap(
                    z=piv_sh_arr,
                    x=[f"{float(c):.2f}" for c in piv_sh.columns],
                    y=[f"{float(r):.2f}" for r in piv_sh.index],
                    colorscale="RdYlGn",
                    text=text_grid,
                    hoverinfo="text",
                    visible=(trace_idx == n_present - 1),
                    colorbar={"title": "Sharpe"},
                )
            )
            vis_mask = [i == trace_idx for i in range(n_present)]
            buttons.append(
                {
                    "label": f"vwap_mode = {mode}",
                    "method": "update",
                    "args": [{"visible": vis_mask}],
                }
            )
    if buttons:
        fig_hm.update_layout(
            updatemenus=[
                {
                    "type": "buttons",
                    "direction": "right",
                    "x": 0.0,
                    "y": 1.15,
                    "buttons": buttons,
                    "active": max(0, len(buttons) - 1),
                }
            ]
        )
    fig_hm.update_layout(
        title="Parameter Sensitivity Heatmap (Sharpe Ratio)",
        xaxis_title="min_session_rvol",
        yaxis_title="min_disp_atr",
        height=420,
        template="plotly_white",
    )

    # 3. Friction Stress-Test Comparison Bar Chart.
    fig_stress = go.Figure()
    if not stress_df.empty:
        fig_stress.add_trace(
            go.Bar(
                x=stress_df["multiplier"],
                y=stress_df["net_pnl"],
                name="Net P&L ($)",
                marker_color="#1f77b4",
                text=[f"${v:,.0f}<br>Sharpe {s:.2f}" for v, s in zip(
                    stress_df["net_pnl"], stress_df["sharpe_ratio"], strict=True
                )],
                textposition="auto",
            )
        )
    fig_stress.update_layout(
        title="Execution Friction Stress Test (1x / 2x / 3x Slippage)",
        xaxis_title="Slippage Multiplier",
        yaxis_title="Net P&L ($)",
        height=380,
        template="plotly_white",
    )

    # 4. Monthly Return % Heatmap.
    fig_monthly = go.Figure()
    if not eq_df.empty:
        m_df = eq_df.copy()
        m_dt = pd.to_datetime(m_df["session_date"])
        m_df["year"] = m_dt.dt.year
        m_df["month"] = m_dt.dt.month
        monthly_ret = (
            m_df.groupby(["year", "month"])["daily_return"]
            .apply(lambda s: float((np.prod(1.0 + s.to_numpy(dtype=float)) - 1.0) * 100.0))
            .unstack(fill_value=np.nan)
        )
        month_names = [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ]
        cols_present = [int(c) for c in monthly_ret.columns]
        fig_monthly.add_trace(
            go.Heatmap(
                z=monthly_ret.to_numpy(dtype=float),
                x=[month_names[c - 1] for c in cols_present],
                y=[str(y) for y in monthly_ret.index],
                colorscale="RdYlGn",
                zmid=0.0,
                colorbar={"title": "Return %"},
            )
        )
    fig_monthly.update_layout(
        title="Monthly Return (%) Heatmap",
        height=340,
        template="plotly_white",
    )

    # 5. R-Multiple Distribution Histogram.
    fig_r = go.Figure()
    if not trade_df.empty and "r_multiple" in trade_df.columns:
        fig_r.add_trace(
            go.Histogram(
                x=trade_df["r_multiple"],
                nbinsx=30,
                marker_color="#4c78a8",
                name="R-Multiple",
            )
        )
    fig_r.update_layout(
        title="Trade R-Multiple Distribution",
        xaxis_title="R-Multiple",
        yaxis_title="Count",
        height=360,
        template="plotly_white",
    )

    kpi_cards = [
        ("Net P&L", f"${kpis['net_pnl']:,.2f}"),
        ("Total Return", f"{kpis['total_return_pct']:.2f}%"),
        ("CAGR", f"{kpis['cagr_pct']:.2f}%"),
        ("Sharpe Ratio", f"{kpis['sharpe_ratio']:.2f}"),
        ("Sortino Ratio", f"{kpis['sortino_ratio']:.2f}"),
        ("Max Drawdown", f"{kpis['max_dd_pct']:.2f}% ({kpis['max_dd_days']}d)"),
        ("Trades", f"{kpis['trades']}"),
        ("Win Rate", f"{kpis['win_rate_pct']:.1f}%"),
        ("Avg R", f"{kpis['avg_r']:.3f}R"),
        ("Profit Factor", f"{kpis['profit_factor']:.2f}"),
    ]
    cards_html = "\n".join(
        f'<div class="kpi-card"><div class="kpi-label">{html.escape(lbl)}</div>'
        f'<div class="kpi-val">{html.escape(val)}</div></div>'
        for lbl, val in kpi_cards
    )

    eq_html = fig_eq.to_html(full_html=False, include_plotlyjs=True)
    hm_html = fig_hm.to_html(full_html=False, include_plotlyjs=False)
    stress_html = fig_stress.to_html(full_html=False, include_plotlyjs=False)
    monthly_html = fig_monthly.to_html(full_html=False, include_plotlyjs=False)
    r_html = fig_r.to_html(full_html=False, include_plotlyjs=False)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>RTH Open Reversal — Interactive Backtest Report</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    margin: 24px;
    background: #f8f9fa;
    color: #212529;
  }}
  h1 {{ margin-bottom: 6px; }}
  .subtitle {{ color: #6c757d; margin-bottom: 20px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 12px;
    margin-bottom: 24px;
  }}
  .kpi-card {{
    background: #ffffff;
    border: 1px solid #dee2e6;
    border-radius: 8px;
    padding: 12px 14px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
  }}
  .kpi-label {{
    font-size: 12px;
    color: #6c757d;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .panel {{
    background: #ffffff;
    border: 1px solid #dee2e6;
    border-radius: 8px;
    padding: 16px;
    margin-bottom: 20px;
  }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  @media (max-width: 1000px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
  <h1>9:30 AM RTH Open Reversal — Portfolio Backtest Report</h1>
  <div class="subtitle">
    Zero-Lookahead Execution Engine · Walk-Forward &amp; Friction Stress Analytics
  </div>
  <div class="kpi-grid">{cards_html}</div>
  <div class="panel">{eq_html}</div>
  <div class="two-col">
    <div class="panel">{hm_html}</div>
    <div class="panel">{stress_html}</div>
  </div>
  <div class="two-col">
    <div class="panel">{monthly_html}</div>
    <div class="panel">{r_html}</div>
  </div>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def generate_tearsheets(out_dir: Path) -> tuple[Path, Path]:
    """Load CSV artifacts from ``out_dir`` and generate PNG + HTML tearsheets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eq_df = _read_optional_csv(out_dir / "portfolio_equity_curve.csv")
    trade_df = _read_optional_csv(out_dir / "portfolio_trade_log.csv")
    oos_eq_df = _read_optional_csv(out_dir / "oos_equity_curve.csv")
    folds_df = _read_optional_csv(out_dir / "walk_forward_folds.csv")
    grid_df = _read_optional_csv(out_dir / "sensitivity_grid.csv")
    stress_df = _read_optional_csv(out_dir / "friction_stress_test.csv")

    png_path = render_png_tearsheet(
        out_dir=out_dir,
        eq_df=eq_df,
        trade_df=trade_df,
        oos_eq_df=oos_eq_df,
        folds_df=folds_df,
        grid_df=grid_df,
    )
    html_path = render_html_report(
        out_dir=out_dir,
        eq_df=eq_df,
        trade_df=trade_df,
        oos_eq_df=oos_eq_df,
        grid_df=grid_df,
        stress_df=stress_df,
    )
    return png_path, html_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for tearsheet generation."""
    parser = argparse.ArgumentParser(description="Generate PNG and HTML backtest tearsheets.")
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for generating PNG and HTML tearsheets."""
    args = parse_args(argv)
    png_path, html_path = generate_tearsheets(args.out_dir)
    print(f"Generated tearsheets: {png_path} and {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
