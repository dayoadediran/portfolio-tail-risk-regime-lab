"""Unit and mathematical invariant tests for Portfolio Tail-Risk & Macro Regime Lab."""

from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_risk.evt_copula import fit_evt_gpd_marginals, fit_student_t_copula, tail_dependence_student_t
from portfolio_risk.hmm_regimes import fit_gaussian_hmm
from portfolio_risk.portfolio_optimization import weights_hrp, weights_min_cvar, weights_mvo
from portfolio_risk.var_backtest import christoffersen_independence_test, kupiec_pof_test, run_var_backtest_suite


def test_hmm_separates_synthetic_volatility_regimes():
    rng = np.random.default_rng(42)
    calm = rng.normal([10.0, 14.0], [2.0, 2.0], size=(300, 2))
    crisis = rng.normal([38.0, 42.0], [6.0, 6.0], size=(150, 2))
    calm2 = rng.normal([11.0, 15.0], [2.0, 2.0], size=(250, 2))
    X = np.vstack([calm, crisis, calm2])

    res = fit_gaussian_hmm(X, n_states=2, vol_col_idx=0)
    assert res.means[1, 0] > res.means[0, 0] + 15.0
    assert np.allclose(res.filtered_probs.sum(axis=1), 1.0, atol=1e-5)
    assert res.states[320:430].mean() > 0.85


def test_portfolio_weights_valid_and_cvar_reduces_tail_risk():
    rng = np.random.default_rng(7)
    n_days = 600
    # 4 assets: high-vol fat-tailed equity vs calm bond
    r_eq1 = rng.standard_t(df=4, size=n_days) * 0.014
    r_eq2 = 0.7 * r_eq1 + rng.standard_t(df=4, size=n_days) * 0.010
    r_hy = 0.5 * r_eq1 + rng.standard_t(df=5, size=n_days) * 0.006
    r_bond = rng.normal(0.0001, 0.003, size=n_days)
    df = pd.DataFrame({"SPY": r_eq1, "QQQ": r_eq2, "HYG": r_hy, "IEF": r_bond})

    for fn in (weights_mvo, weights_hrp, weights_min_cvar):
        w = fn(df)
        assert np.isclose(w.sum(), 1.0, atol=1e-5)
        assert np.all(w >= -1e-9)

    w_hrp = weights_hrp(df)
    w_cvar = weights_min_cvar(df)
    # Defensive bond should receive larger weight than volatile equity under HRP & Min-CVaR
    assert w_hrp[3] > w_hrp[0]
    assert w_cvar[3] > w_cvar[0]


def test_student_t_copula_positive_tail_dependence():
    rng = np.random.default_rng(11)
    # Generate correlated heavy-tailed Student-t(df=4) draws
    L = np.linalg.cholesky([[1.0, 0.75, 0.65], [0.75, 1.0, 0.70], [0.65, 0.70, 1.0]])
    Z = rng.standard_normal((1200, 3)) @ L.T
    chi = rng.chisquare(4.0, size=(1200, 1))
    T = Z / np.sqrt(chi / 4.0) * 0.01
    df = pd.DataFrame(T, columns=["SPY", "TLT", "HYG"])

    cop = fit_student_t_copula(df, "Test_Crisis")
    assert cop.nu_df < 10.0
    assert cop.spy_hyg_tail_dep > 0.20
    assert tail_dependence_student_t(0.7, 4.0) > tail_dependence_student_t(0.7, 30.0)

    marginals = fit_evt_gpd_marginals(df)
    assert len(marginals) == 3
    q_low = marginals["SPY"].inverse_cdf(np.array([0.005]))[0]
    q_hi = marginals["SPY"].inverse_cdf(np.array([0.995]))[0]
    assert q_low < 0 < q_hi


def test_basel_var_kupiec_and_christoffersen():
    rng = np.random.default_rng(99)
    # 1% calibrated independent breaches -> high p-values
    good_breaches = rng.binomial(1, 0.01, size=1000)
    _, p_pof = kupiec_pof_test(good_breaches, alpha=0.01)
    assert p_pof > 0.05

    # Clustered breaches -> Christoffersen independence catches clustering!
    clustered = np.zeros(1000, dtype=int)
    clustered[200:215] = 1
    _, p_ind = christoffersen_independence_test(clustered)
    assert p_ind < 0.001

    # Walk-forward VaR suite executes cleanly on fat-tailed returns
    dates = pd.bdate_range("2018-01-01", periods=700)
    rets = pd.Series(rng.standard_t(df=4, size=700) * 0.01, index=dates)
    summary, eval_df = run_var_backtest_suite(rets, alpha=0.01, window=252)
    assert len(summary) == 3
    assert len(eval_df) == 700 - 252
