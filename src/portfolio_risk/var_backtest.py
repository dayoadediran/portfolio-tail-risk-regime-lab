"""Basel III / FRTB VaR & Expected Shortfall Backtesting (Kupiec POF & Christoffersen Tests).

Compares three daily 99% VaR risk models strictly walk-forward over 15+ years of real
portfolio returns (covering 2008 GFC, 2020 COVID crash, and 2022-2024 rate shock):
1. Parametric Gaussian VaR (rolling 252-day normal quantile — classic textbook risk model)
2. Historical Simulation VaR (rolling 252-day empirical 1% quantile)
3. EWMA-Volatility Filtered EVT-GPD VaR (dynamic volatility scaling + Generalized Pareto tail)

Audits every model on:
- Breach rate vs 1.0% target
- Kupiec POF (Unconditional Coverage) p-value
- Christoffersen Independence & Conditional Coverage p-values (catches clustered crisis breaches!)
- Basel Traffic Light Zone (Green / Yellow / Red)
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def kupiec_pof_test(breaches: np.ndarray, alpha: float = 0.01) -> Tuple[float, float]:
    """Kupiec (1995) Proportion of Failures likelihood ratio test."""
    n = len(breaches)
    x = int(np.sum(breaches))
    if x == 0 or x == n:
        return 0.0, 1.0 if x == 0 else 0.0
    p_hat = x / n
    lr = -2.0 * (
        (n - x) * np.log((1.0 - alpha) / (1.0 - p_hat)) + x * np.log(alpha / p_hat)
    )
    pval = float(1.0 - stats.chi2.cdf(max(lr, 0.0), df=1))
    return float(lr), pval


def christoffersen_independence_test(breaches: np.ndarray) -> Tuple[float, float]:
    """Christoffersen (1998) Markov independence test detecting clustered VaR breaches."""
    b = np.asarray(breaches, dtype=int)
    n00 = int(np.sum((b[:-1] == 0) & (b[1:] == 0)))
    n01 = int(np.sum((b[:-1] == 0) & (b[1:] == 1)))
    n10 = int(np.sum((b[:-1] == 1) & (b[1:] == 0)))
    n11 = int(np.sum((b[:-1] == 1) & (b[1:] == 1)))

    if n01 + n11 == 0 or n10 + n11 == 0 or n00 + n01 == 0:
        return 0.0, 1.0

    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def _safe_ll(k: int, m: int, p: float) -> float:
        p = float(np.clip(p, 1e-9, 1.0 - 1e-9))
        return k * np.log(p) + (m - k) * np.log(1.0 - p)

    ll_null = _safe_ll(n01 + n11, n00 + n01 + n10 + n11, pi)
    ll_alt = _safe_ll(n01, n00 + n01, pi0) + _safe_ll(n11, n10 + n11, pi1)
    lr = max(0.0, -2.0 * (ll_null - ll_alt))
    pval = float(1.0 - stats.chi2.cdf(lr, df=1))
    return float(lr), pval


def run_var_backtest_suite(
    port_returns: pd.Series,
    alpha: float = 0.01,
    window: int = 252,
    ewma_lambda: float = 0.94,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward 99% daily VaR comparison: Gaussian vs Historical vs EWMA-Filtered EVT-GPD."""
    r = port_returns.to_numpy(dtype=float)
    dates = port_returns.index
    n = len(r)
    z_alpha = float(stats.norm.ppf(alpha))  # -2.3263

    # Causal EWMA conditional volatility sigma_t (uses returns strictly up to t-1)
    sigma_ewma = np.empty(n, dtype=float)
    var_t = float(np.var(r[:window]))
    sigma_ewma[:window] = np.sqrt(var_t)
    for t in range(window, n):
        var_t = ewma_lambda * var_t + (1.0 - ewma_lambda) * (r[t - 1] ** 2)
        sigma_ewma[t] = np.sqrt(max(var_t, 1e-10))

    var_gauss = np.full(n, np.nan)
    var_hist = np.full(n, np.nan)
    var_evt = np.full(n, np.nan)

    # Refresh GPD standardized-residual tail quantile every 21 trading days (monthly)
    gpd_z_q99 = 2.65
    for t in range(window, n):
        win_r = r[t - window : t]
        mu_w = float(np.mean(win_r))
        sd_w = float(np.std(win_r, ddof=1))

        var_gauss[t] = -(mu_w + z_alpha * sd_w)
        var_hist[t] = float(-np.quantile(win_r, alpha))

        # Filtered Historical + EVT-GPD on standardized losses z_loss = -r / sigma_ewma
        if (t - window) % 21 == 0:
            z_losses = -r[max(0, t - 756) : t] / np.maximum(sigma_ewma[max(0, t - 756) : t], 1e-6)
            u_thr = float(np.quantile(z_losses, 0.92))
            exc = z_losses[z_losses > u_thr] - u_thr
            if len(exc) >= 15:
                try:
                    xi, _, beta = stats.genpareto.fit(exc, floc=0.0)
                    xi = float(np.clip(xi, -0.1, 0.35))
                    # Exact EVT-GPD quantile at probability 1 - alpha given tail prob 0.08
                    ratio = 0.08 / alpha
                    if abs(xi) > 1e-4:
                        gpd_z_q99 = u_thr + (beta / xi) * (ratio ** xi - 1.0)
                    else:
                        gpd_z_q99 = u_thr + beta * np.log(ratio)
                except Exception:
                    gpd_z_q99 = float(np.quantile(z_losses, 1.0 - alpha))
        var_evt[t] = gpd_z_q99 * sigma_ewma[t]

    eval_df = pd.DataFrame(
        {
            "date": dates[window:],
            "return": r[window:],
            "loss": -r[window:],
            "var99_gaussian": var_gauss[window:],
            "var99_historical": var_hist[window:],
            "var99_ewma_evt": var_evt[window:],
        }
    ).set_index("date")

    rows = []
    for label, col in [
        ("1_Parametric_Gaussian_VaR99", "var99_gaussian"),
        ("2_Historical_Sim_VaR99", "var99_historical"),
        ("3_EWMA_Filtered_EVT_GPD_VaR99", "var99_ewma_evt"),
    ]:
        breaches = (eval_df["loss"] > eval_df[col]).to_numpy(dtype=int)
        n_obs = len(breaches)
        n_br = int(breaches.sum())
        br_rate = 100.0 * n_br / n_obs
        lr_pof, p_pof = kupiec_pof_test(breaches, alpha=alpha)
        lr_ind, p_ind = christoffersen_independence_test(breaches)
        lr_cc = lr_pof + lr_ind
        p_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))

        # Max breaches in any single 250-day Basel rolling year (0-4 Green, 5-9 Yellow, 10+ Red)
        roll_250 = pd.Series(breaches).rolling(250).sum().max()
        max_yr_br = int(roll_250) if pd.notna(roll_250) else n_br
        zone = "GREEN" if max_yr_br <= 4 else ("YELLOW" if max_yr_br <= 9 else "RED")

        # Average excess loss given breach (tail severity missed)
        excess_on_breach = float((eval_df["loss"][breaches == 1] - eval_df[col][breaches == 1]).mean() * 100.0) if n_br > 0 else 0.0

        rows.append(
            {
                "var_model": label,
                "trading_days": n_obs,
                "breaches": n_br,
                "breach_rate_pct": round(br_rate, 2),
                "target_rate_pct": round(100.0 * alpha, 2),
                "kupiec_pof_pval": round(p_pof, 4),
                "christoffersen_ind_pval": round(p_ind, 4),
                "cond_coverage_pval": round(p_cc, 4),
                "worst_250d_breaches": max_yr_br,
                "basel_worst_year_zone": zone,
                "avg_breach_overshoot_pct": round(excess_on_breach, 2),
            }
        )

    return pd.DataFrame(rows), eval_df
