"""3-State Gaussian Hidden Markov Model (Baum-Welch EM + Causal Online Filtering).

Identifies latent macro-market volatility regimes (0=Calm, 1=Elevated/Stress, 2=Crisis)
from observable market & credit stress indicators without fragile C-extension dependencies.
Provides BOTH:
- Full-sample smoothed posteriors (for historical regime diagnostics & correlation analysis)
- Strictly causal filtered posteriors P(S_t = k | X_{1:t}) for zero-lookahead walk-forward trading
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from scipy.special import logsumexp


@dataclass
class GaussianHMMResult:
    n_states: int
    means: np.ndarray
    variances: np.ndarray
    transmat: np.ndarray
    startprob: np.ndarray
    filtered_probs: np.ndarray  # Strictly causal P(S_t | X_{1:t})
    smoothed_probs: np.ndarray  # Full-sample P(S_t | X_{1:T})
    states: np.ndarray
    log_likelihood: float


def _log_gaussian_diag(X: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """Compute log N(x_t | mu_k, diag(var_k)) for all t, k."""
    T, D = X.shape
    K = means.shape[0]
    log_prob = np.empty((T, K), dtype=float)
    for k in range(K):
        v = np.maximum(variances[k], 1e-4)
        diff = X - means[k]
        log_prob[:, k] = -0.5 * (
            D * np.log(2.0 * np.pi) + np.sum(np.log(v)) + np.sum((diff ** 2) / v, axis=1)
        )
    return log_prob


def fit_gaussian_hmm(
    X_raw: np.ndarray,
    n_states: int = 3,
    max_iter: int = 80,
    tol: float = 1e-4,
    vol_col_idx: int = 0,
    seed: int = 42,
) -> GaussianHMMResult:
    """Fit a diagonal-covariance Gaussian HMM via numerically stable log-space Baum-Welch EM."""
    X_raw = np.asarray(X_raw, dtype=float)
    mu_scale = X_raw.mean(axis=0)
    sd_scale = np.maximum(X_raw.std(axis=0), 1e-6)
    X = (X_raw - mu_scale) / sd_scale
    T, D = X.shape

    # Quantile-based deterministic initialization along primary volatility feature (vol_col_idx)
    q_edges = np.quantile(X[:, vol_col_idx], np.linspace(0.0, 1.0, n_states + 1))
    means = np.zeros((n_states, D), dtype=float)
    variances = np.ones((n_states, D), dtype=float)
    for k in range(n_states):
        mask = (X[:, vol_col_idx] >= q_edges[k]) & (
            X[:, vol_col_idx] <= q_edges[k + 1] if k == n_states - 1 else X[:, vol_col_idx] < q_edges[k + 1]
        )
        if mask.sum() > 5:
            means[k] = X[mask].mean(axis=0)
            variances[k] = np.maximum(X[mask].var(axis=0), 0.05)

    # Sticky regime transition prior (regimes persist for weeks/months)
    transmat = np.full((n_states, n_states), 0.03 / max(n_states - 1, 1), dtype=float)
    np.fill_diagonal(transmat, 0.97)
    startprob = np.full(n_states, 1.0 / n_states, dtype=float)

    prev_ll = -np.inf
    log_alpha = np.zeros((T, n_states), dtype=float)
    log_gamma = np.zeros((T, n_states), dtype=float)

    for _ in range(max_iter):
        log_B = _log_gaussian_diag(X, means, variances)
        log_A = np.log(np.maximum(transmat, 1e-12))
        log_pi = np.log(np.maximum(startprob, 1e-12))

        # Forward pass (log-space)
        log_alpha[0] = log_pi + log_B[0]
        for t in range(1, T):
            log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0) + log_B[t]

        ll = float(logsumexp(log_alpha[-1]))

        # Backward pass (log-space)
        log_beta = np.zeros((T, n_states), dtype=float)
        for t in range(T - 2, -1, -1):
            log_beta[t] = logsumexp(log_A + log_B[t + 1][None, :] + log_beta[t + 1][None, :], axis=1)

        # Smoothed posteriors gamma_t(k) = P(S_t = k | X_{1:T})
        log_gamma = log_alpha + log_beta
        log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
        gamma = np.exp(log_gamma)

        # Expected transitions xi_sum(i, j)
        xi_sum = np.zeros((n_states, n_states), dtype=float)
        for t in range(T - 1):
            log_xi_t = (
                log_alpha[t][:, None] + log_A + log_B[t + 1][None, :] + log_beta[t + 1][None, :]
            )
            log_xi_t -= logsumexp(log_xi_t)
            xi_sum += np.exp(log_xi_t)

        # M-step with mild Dirichlet / variance regularization for numerical stability
        startprob = np.maximum(gamma[0], 1e-6)
        startprob /= startprob.sum()

        transmat = xi_sum + 1e-3
        transmat /= transmat.sum(axis=1, keepdims=True)

        w_sum = np.maximum(gamma.sum(axis=0), 1e-4)
        for k in range(n_states):
            means[k] = (gamma[:, k][:, None] * X).sum(axis=0) / w_sum[k]
            diff = X - means[k]
            variances[k] = np.maximum(
                (gamma[:, k][:, None] * (diff ** 2)).sum(axis=0) / w_sum[k],
                0.04,
            )

        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    # Strictly causal filtered probabilities P(S_t = k | X_{1:t})
    log_filt = log_alpha - logsumexp(log_alpha, axis=1, keepdims=True)
    filtered_probs = np.exp(log_filt)
    smoothed_probs = np.exp(log_gamma)

    # Order states strictly from Calm (0) -> Elevated (1) -> Crisis (2) by vol_col_idx mean
    order = np.argsort(means[:, vol_col_idx])
    means = means[order]
    variances = variances[order]
    transmat = transmat[np.ix_(order, order)]
    startprob = startprob[order]
    filtered_probs = filtered_probs[:, order]
    smoothed_probs = smoothed_probs[:, order]
    states = np.argmax(smoothed_probs, axis=1)

    return GaussianHMMResult(
        n_states=n_states,
        means=means * sd_scale + mu_scale,
        variances=variances * (sd_scale ** 2),
        transmat=transmat,
        startprob=startprob,
        filtered_probs=filtered_probs,
        smoothed_probs=smoothed_probs,
        states=states,
        log_likelihood=round(float(prev_ll), 2),
    )


def build_macro_regime_features(returns: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Construct full-history (2007-2026) observable macro-market stress features for HMM."""
    spy = returns["SPY"]
    tlt = returns["TLT"]
    hyg = returns["HYG"]
    rv21 = spy.rolling(21).std() * np.sqrt(252.0) * 100.0
    hyg_rv21 = hyg.rolling(21).std() * np.sqrt(252.0) * 100.0
    sb_corr63 = spy.rolling(63).corr(tlt)
    vix = macro["vix"]

    feats = pd.DataFrame(
        {
            "spy_rv21_pct": rv21,
            "vix": vix,
            "hyg_rv21_pct": hyg_rv21,
            "spy_tlt_corr63": sb_corr63,
        },
        index=returns.index,
    ).dropna()
    return feats
