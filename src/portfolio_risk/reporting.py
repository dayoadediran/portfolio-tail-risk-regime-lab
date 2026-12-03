"""Publication-grade dark-theme executive charts for Portfolio Tail-Risk & Regime Lab."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "figure.facecolor": "#0F172A",
        "axes.facecolor": "#1E293B",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0",
        "text.color": "#F8FAFC",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#CBD5E1",
        "grid.color": "#334155",
        "grid.alpha": 0.45,
        "font.size": 10.2,
        "axes.titlesize": 12.2,
        "axes.titleweight": "bold",
    }
)


def plot_hmm_regimes_and_corr_flip(
    prices: pd.DataFrame,
    regime_df: pd.DataFrame,
    era_corr_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel chart: 3-State HMM Crisis Regimes over SPY & Stock-Bond Correlation Flip."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)

    # Panel A: SPY Log Growth + Shaded HMM Crisis Regimes
    ax = axes[0]
    common = prices.index.intersection(regime_df.index)
    spy_norm = prices.loc[common, "SPY"] / prices.loc[common, "SPY"].iloc[0]
    p_crisis = regime_df.loc[common, "p_crisis"]
    ax.plot(common, spy_norm, color="#38BDF8", linewidth=1.8, label="SPY Cumulative Growth ($1)")
    ax.set_yscale("log")
    ax.fill_between(
        common,
        spy_norm.min() * 0.9,
        spy_norm.max() * 1.15,
        where=p_crisis >= 0.5,
        color="#FB7185",
        alpha=0.28,
        label="HMM Crisis Regime (P ≥ 0.5)",
    )
    ax.set_ylabel("Growth of $1 (Log Scale)")
    ax.set_title("A. 3-State HMM Crisis Detection (2007–2026 Real Market)")
    ax.grid(True, linestyle="--")
    ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.8)

    # Panel B: Stock-Bond Correlation Flip Across Macro Eras
    ax2 = axes[1]
    labels = [s.split("_", 1)[1].replace("_", " ") for s in era_corr_df["macro_era"]]
    vals = era_corr_df["corr_spy_tlt"].to_numpy()
    colors = ["#34D399" if v < 0 else "#FB7185" for v in vals]
    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, vals, height=0.52, color=colors)
    ax2.axvline(0.0, color="#E2E8F0", linewidth=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.75, 0.55)
    ax2.set_xlabel("SPY vs TLT Daily Return Correlation")
    ax2.set_title("B. The 2022–24 Stock–Bond Correlation Regime Flip")
    ax2.grid(axis="x", linestyle="--")
    for b in bars:
        off = 0.025 if b.get_width() >= 0 else -0.03
        ha = "left" if b.get_width() >= 0 else "right"
        ax2.text(
            b.get_width() + off,
            b.get_y() + b.get_height() / 2,
            f"{b.get_width():+.3f}",
            va="center",
            ha=ha,
            fontweight="bold",
            fontsize=9,
        )

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_evt_copula_10m_stress(
    tail_summary: pd.DataFrame,
    reverse_stress: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel chart: 10M-Scenario Gaussian vs EVT-Copula CVaR & Reverse Stress Shock Profile."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)

    # Panel A: 99% Monthly CVaR Across 10M Simulated Scenarios
    ax = axes[0]
    engines = [s.split("_", 1)[1].replace("_", "\n") for s in tail_summary["engine"]]
    x = np.arange(len(engines))
    w = 0.26
    b1 = ax.bar(x - w, tail_summary["cvar99_6040_pct"], width=w, color="#FB7185", label="60/40 Benchmark")
    b2 = ax.bar(x, tail_summary["cvar99_hrp_pct"], width=w, color="#38BDF8", label="HRP")
    b3 = ax.bar(x + w, tail_summary["cvar99_regime_hrp_pct"], width=w, color="#34D399", label="Regime-Aware HRP")
    ax.set_xticks(x)
    ax.set_xticklabels(engines)
    max_y = float(tail_summary[["cvar99_6040_pct", "cvar99_hrp_pct", "cvar99_regime_hrp_pct"]].max().max())
    ax.set_ylim(0, max_y * 1.28)
    ax.set_ylabel("1-Month 99% Expected Shortfall / CVaR (%)")
    ax.set_title("A. 10M-Scenario Tail Risk: Gaussian vs EVT + Student-t Copula")
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.8)
    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}%", ha="center", fontsize=8.2, fontweight="bold")

    # Panel B: Reverse Stress Test (What Broke When 60/40 Lost > 15% in 1 Month?)
    ax2 = axes[1]
    crisis_row = reverse_stress[reverse_stress["engine"] == "3_Crisis_StudentT_EVT"]
    if len(crisis_row) == 0:
        crisis_row = reverse_stress.iloc[[-1]]
    r = crisis_row.iloc[0]
    assets = ["SPY\n(Equity)", "HYG\n(High Yield)", "60/40\nPortfolio", "Regime\nHRP", "TLT\n(20Y Bond)", "GLD\n(Gold)"]
    shocks = [
        r["avg_spy_shock_pct"],
        r["avg_hyg_shock_pct"],
        r["avg_6040_ret_pct"],
        r["avg_regime_hrp_ret_pct"],
        r["avg_tlt_shock_pct"],
        r["avg_gld_shock_pct"],
    ]
    cols = ["#FB7185", "#F59E0B", "#E11D48", "#34D399", "#38BDF8", "#FACC15"]
    bars2 = ax2.bar(assets, shocks, width=0.55, color=cols)
    ax2.axhline(0.0, color="#E2E8F0", linewidth=1.0)
    lo = min(min(shocks), -5.0)
    hi = max(max(shocks), 5.0)
    span = hi - lo
    ax2.set_ylim(lo - 0.18 * span, hi + 0.18 * span)
    ax2.set_ylabel("Mean 1-Month Return in Crash Scenarios (%)")
    ax2.set_title("B. Reverse Stress Test (Conditional on 60/40 Loss ≥ 15%)")
    ax2.grid(axis="y", linestyle="--")
    for b in bars2:
        off = 0.03 * span if b.get_height() >= 0 else -0.075 * span
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + off, f"{b.get_height():+.1f}%", ha="center", fontweight="bold", fontsize=8.8)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_walk_forward_backtest(
    port_rets: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel chart: 16-Year Walk-Forward Equity Curves & Underwater Drawdowns."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)
    palette = {
        "60_40": ("#94A3B8", "--", 1.8),
        "Markowitz_MVO": ("#F59E0B", ":", 1.8),
        "HRP": ("#38BDF8", "-", 2.2),
        "Min_CVaR": ("#A78BFA", "-.", 1.9),
        "Regime_HRP": ("#34D399", "-", 2.5),
    }

    # Panel A: Cumulative Wealth Growth ($1)
    ax = axes[0]
    for col, (c, ls, lw) in palette.items():
        wealth = (1.0 + port_rets[col]).cumprod()
        ax.plot(wealth.index, wealth, color=c, linestyle=ls, linewidth=lw, label=col.replace("_", " "))
    ax.set_ylabel("Portfolio Wealth ($1 Invested, Net of 10bps Costs)")
    ax.set_title("A. Walk-Forward Multi-Asset Wealth (Zero Look-Ahead)")
    ax.grid(True, linestyle="--")
    ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.5)

    # Panel B: Underwater Drawdown Curves
    ax2 = axes[1]
    for col in ["60_40", "Markowitz_MVO", "HRP", "Regime_HRP"]:
        c, ls, lw = palette[col]
        wealth = (1.0 + port_rets[col]).cumprod()
        dd = 100.0 * (wealth / wealth.cummax() - 1.0)
        ax2.plot(dd.index, dd, color=c, linestyle=ls, linewidth=lw, label=col.replace("_", " "))
    ax2.set_ylabel("Drawdown from Peak (%)")
    ax2.set_title("B. Drawdown Protection Across 2008, 2020 & 2022–24")
    ax2.grid(True, linestyle="--")
    ax2.legend(loc="lower right", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.5)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_basel_var_backtest(
    var_summary: pd.DataFrame,
    var_eval_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel chart: Basel III VaR Breach Comparison & COVID/2022 VaR Tracking."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.1), dpi=180)

    # Panel A: Realized Breach Rate vs 1.0% Target & Worst 250-Day Basel Year
    ax = axes[0]
    names = ["Parametric\nGaussian VaR", "Historical\nSim VaR", "EWMA-Filtered\nEVT-GPD VaR"]
    rates = var_summary["breach_rate_pct"].to_numpy()
    worst_yr = var_summary["worst_250d_breaches"].to_numpy()
    colors = ["#FB7185", "#F59E0B", "#34D399"]
    bars = ax.bar(names, rates, width=0.5, color=colors)
    ax.axhline(1.0, color="#FACC15", linestyle="--", linewidth=2.0, label="Basel 99% VaR Target (1.0%)")
    ax.set_ylim(0, max(float(rates.max()) * 1.35, 2.5))
    ax.set_ylabel("Realized Daily Breach Rate (%)")
    ax.set_title("A. Basel III 99% VaR Backtest (Full History)")
    ax.grid(axis="y", linestyle="--")
    ax.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155")
    for b, wy in zip(bars, worst_yr):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.08,
            f"{b.get_height():.2f}%\n(max {int(wy)}/yr)",
            ha="center",
            fontweight="bold",
            fontsize=8.8,
        )

    # Panel B: Zoom on 2020 COVID + 2022 Rate Shock VaR Envelope vs Realized Daily Loss
    ax2 = axes[1]
    sub = var_eval_df.loc["2020-01-01":"2023-06-30"]
    ax2.plot(sub.index, 100.0 * sub["loss"].clip(lower=0), color="#64748B", alpha=0.55, linewidth=0.9, label="Realized Daily Loss (%)")
    ax2.plot(sub.index, 100.0 * sub["var99_gaussian"], color="#FB7185", linestyle="--", linewidth=1.6, label="Gaussian 99% VaR")
    ax2.plot(sub.index, 100.0 * sub["var99_ewma_evt"], color="#34D399", linewidth=1.9, label="EWMA + EVT-GPD 99% VaR")
    ax2.set_ylabel("Daily Loss / 99% VaR Threshold (%)")
    ax2.set_title("B. Dynamic EVT-GPD VaR Adapts Faster Than Static Gaussian")
    ax2.grid(True, linestyle="--")
    ax2.legend(loc="upper right", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.4)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
