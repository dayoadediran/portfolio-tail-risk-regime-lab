"""Institutional Portfolio Optimization & Strictly Walk-Forward Out-of-Sample Backtest.

Implements five competing allocation engines with monthly rebalancing & 10 bps turnover costs:
1. Classic 60/40 Benchmark (60% SPY, 20% IEF, 20% TLT)
2. Markowitz Mean-Variance (MVO) (regularized long-only)
3. Hierarchical Risk Parity (HRP — Marcos Lopez de Prado, 2016)
4. Minimum-CVaR (95% Expected Shortfall) Optimization (Rockafellar-Uryasev)
5. Regime-Aware HRP + Tail Overlay (strictly causal online HMM crisis probabilities
   shifting smoothly between HRP and defensive Min-CVaR / Treasury / Gold ballast)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


def weights_60_40(assets: List[str]) -> np.ndarray:
    w = np.zeros(len(assets), dtype=float)
    for ticker, wt in [("SPY", 0.60), ("IEF", 0.20), ("TLT", 0.20)]:
        if ticker in assets:
            w[assets.index(ticker)] = wt
    return w / max(w.sum(), 1e-9)


def weights_mvo(returns_win: pd.DataFrame, max_weight: float = 0.35) -> np.ndarray:
    """Long-only Markowitz Mean-Variance (maximize Sharpe proxy with shrinkage)."""
    mu = returns_win.mean().to_numpy(dtype=float) * 252.0
    cov = returns_win.cov().to_numpy(dtype=float) * 252.0
    n = len(mu)
    cov_reg = cov + np.eye(n) * 0.002

    def neg_utility(w: np.ndarray) -> float:
        ret = float(w @ mu)
        var = float(w @ cov_reg @ w)
        return -(ret - 3.0 * var)

    w0 = np.full(n, 1.0 / n)
    bounds = [(0.0, max_weight)] * n
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(neg_utility, w0, method="SLSQP", bounds=bounds, constraints=cons)
    w = np.clip(res.x if res.success else w0, 0.0, 1.0)
    return w / max(w.sum(), 1e-9)


def _get_cluster_var(cov: np.ndarray, cluster_items: List[int]) -> float:
    sub_cov = cov[np.ix_(cluster_items, cluster_items)]
    inv_diag = 1.0 / np.maximum(np.diag(sub_cov), 1e-8)
    w = inv_diag / inv_diag.sum()
    return float(w @ sub_cov @ w)


def weights_hrp(returns_win: pd.DataFrame) -> np.ndarray:
    """Hierarchical Risk Parity (Lopez de Prado, 2016): clustering + recursive bisection."""
    cov = returns_win.cov().to_numpy(dtype=float)
    corr = returns_win.corr().to_numpy(dtype=float)
    corr = np.clip(corr, -1.0, 1.0)
    n = cov.shape[0]

    # Correlation distance matrix d_ij = sqrt(0.5 * (1 - rho_ij))
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method="ward")
    sort_ix = list(leaves_list(link))

    w = np.ones(n, dtype=float)
    clusters = [sort_ix]
    while clusters:
        next_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]
            var_l = _get_cluster_var(cov, left)
            var_r = _get_cluster_var(cov, right)
            alpha = 1.0 - var_l / max(var_l + var_r, 1e-12)
            w[left] *= alpha
            w[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    return w / max(w.sum(), 1e-9)


def weights_min_cvar(
    returns_win: pd.DataFrame,
    alpha: float = 0.05,
    max_weight: float = 0.35,
) -> np.ndarray:
    """Minimum-CVaR (Expected Shortfall at 95%) long-only portfolio optimization."""
    R = returns_win.to_numpy(dtype=float)
    T, n = R.shape

    def cvar_obj(w: np.ndarray) -> float:
        losses = -(R @ w)
        var_q = np.quantile(losses, 1.0 - alpha)
        tail = losses[losses >= var_q]
        cvar = float(tail.mean()) if len(tail) > 0 else float(var_q)
        # Small L2 weight penalty for smooth turnover stability
        return cvar + 0.0015 * float(np.sum(w ** 2))

    w0 = weights_hrp(returns_win)
    bounds = [(0.0, max_weight)] * n
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(cvar_obj, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 80})
    w = np.clip(res.x if res.success else w0, 0.0, 1.0)
    return w / max(w.sum(), 1e-9)


def weights_regime_aware_hrp(
    returns_win: pd.DataFrame,
    p_crisis: float,
    p_elevated: float,
    assets: List[str],
) -> np.ndarray:
    """Blend HRP growth allocation with defensive Min-CVaR + Gold/Treasury ballast using causal HMM."""
    w_hrp = weights_hrp(returns_win)
    w_cvar = weights_min_cvar(returns_win, alpha=0.05, max_weight=0.35)

    # Defensive ballast favors short/mid Treasuries + Gold (resilient even when long bonds sell off!)
    w_def = np.zeros(len(assets), dtype=float)
    for ticker, wt in [("IEF", 0.40), ("GLD", 0.35), ("LQD", 0.15), ("TLT", 0.10)]:
        if ticker in assets:
            w_def[assets.index(ticker)] = wt
    w_def = w_def / max(w_def.sum(), 1e-9)

    # Smooth regime tilt: higher causal crisis probability shifts weight from HRP -> Min-CVaR + Defensive
    stress_tilt = float(np.clip(0.85 * p_crisis + 0.25 * p_elevated, 0.0, 0.85))
    w = (1.0 - stress_tilt) * w_hrp + (0.60 * stress_tilt) * w_cvar + (0.40 * stress_tilt) * w_def
    return w / max(w.sum(), 1e-9)


def compute_portfolio_metrics(daily_ret: pd.Series, avg_annual_turnover: float) -> Dict[str, float]:
    """Compute institutional portfolio risk-return tear-sheet metrics."""
    r = daily_ret.dropna()
    n_years = len(r) / 252.0
    cum = (1.0 + r).cumprod()
    cagr = float(cum.iloc[-1] ** (1.0 / max(n_years, 1e-6)) - 1.0)
    ann_vol = float(r.std() * np.sqrt(252.0))
    sharpe = cagr / max(ann_vol, 1e-6)

    downside = r[r < 0.0]
    down_vol = float(downside.std() * np.sqrt(252.0)) if len(downside) > 0 else ann_vol
    sortino = cagr / max(down_vol, 1e-6)

    running_max = cum.cummax()
    dd = cum / running_max - 1.0
    max_dd = float(dd.min())
    calmar = cagr / max(abs(max_dd), 1e-6)

    var99 = float(-np.quantile(r, 0.01))
    cvar99 = float(-r[r <= -var99].mean())

    return {
        "cagr_pct": round(100.0 * cagr, 2),
        "ann_vol_pct": round(100.0 * ann_vol, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown_pct": round(100.0 * max_dd, 2),
        "calmar_ratio": round(calmar, 3),
        "daily_var99_pct": round(100.0 * var99, 2),
        "daily_cvar99_pct": round(100.0 * cvar99, 2),
        "annual_turnover_pct": round(100.0 * avg_annual_turnover, 1),
    }


def run_walk_forward_backtest(
    returns: pd.DataFrame,
    causal_regime_probs: pd.DataFrame,
    lookback_days: int = 252,
    tx_cost_bps: float = 10.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray]]:
    """Run strict monthly walk-forward backtest (zero look-ahead) with transaction costs."""
    common_idx = returns.index.intersection(causal_regime_probs.index)
    ret = returns.loc[common_idx]
    probs = causal_regime_probs.loc[common_idx]
    assets = list(ret.columns)

    strategies = ["60_40", "Markowitz_MVO", "HRP", "Min_CVaR", "Regime_HRP"]
    daily_returns_map: Dict[str, List[float]] = {s: [] for s in strategies}
    dates_out: List[pd.Timestamp] = []
    turnovers: Dict[str, List[float]] = {s: [] for s in strategies}
    prev_w: Dict[str, np.ndarray] = {s: np.full(len(assets), 1.0 / len(assets)) for s in strategies}
    curr_w: Dict[str, np.ndarray] = {s: prev_w[s].copy() for s in strategies}

    # Monthly rebalance dates (first trading day of each month after initial lookback)
    months = ret.index.to_period("M")
    last_month = None

    for i in range(lookback_days, len(ret)):
        dt = ret.index[i]
        m_now = months[i]
        is_rebal = (last_month is None) or (m_now != last_month)

        tx_deduction = {s: 0.0 for s in strategies}
        if is_rebal:
            last_month = m_now
            # Strictly historical window [i - lookback_days : i] (excludes day i!)
            win = ret.iloc[i - lookback_days : i]
            # Strictly causal regime probability from day i-1 (known before open of day i!)
            p_elev = float(probs["p_elevated"].iloc[i - 1])
            p_cris = float(probs["p_crisis"].iloc[i - 1])

            new_weights = {
                "60_40": weights_60_40(assets),
                "Markowitz_MVO": weights_mvo(win),
                "HRP": weights_hrp(win),
                "Min_CVaR": weights_min_cvar(win),
                "Regime_HRP": weights_regime_aware_hrp(win, p_cris, p_elev, assets),
            }
            for s in strategies:
                to = float(np.sum(np.abs(new_weights[s] - curr_w[s])))
                turnovers[s].append(to)
                tx_deduction[s] = to * (tx_cost_bps / 10_000.0)
                curr_w[s] = new_weights[s]

        r_today = ret.iloc[i].to_numpy(dtype=float)
        dates_out.append(dt)
        for s in strategies:
            port_r = float(curr_w[s] @ r_today) - tx_deduction[s]
            daily_returns_map[s].append(port_r)
            # Drift weights after daily return
            drifted = curr_w[s] * (1.0 + r_today)
            curr_w[s] = drifted / max(drifted.sum(), 1e-9)

    port_rets = pd.DataFrame(daily_returns_map, index=pd.DatetimeIndex(dates_out))

    summary_rows = []
    for s in strategies:
        ann_to = float(np.mean(turnovers[s]) * 12.0) if turnovers[s] else 0.0
        m = compute_portfolio_metrics(port_rets[s], ann_to)
        m["strategy"] = s
        summary_rows.append(m)

    cols_order = [
        "strategy",
        "cagr_pct",
        "ann_vol_pct",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown_pct",
        "calmar_ratio",
        "daily_var99_pct",
        "daily_cvar99_pct",
        "annual_turnover_pct",
    ]
    summary_df = pd.DataFrame(summary_rows)[cols_order]

    # Latest end-of-sample strategic weights for 10M-scenario stress cube
    final_weights = {
        "60_40": weights_60_40(assets),
        "HRP": weights_hrp(ret.iloc[-lookback_days:]),
        "Regime_HRP": weights_regime_aware_hrp(
            ret.iloc[-lookback_days:],
            float(probs["p_crisis"].iloc[-1]),
            float(probs["p_elevated"].iloc[-1]),
            assets,
        ),
    }
    return port_rets, summary_df, final_weights
