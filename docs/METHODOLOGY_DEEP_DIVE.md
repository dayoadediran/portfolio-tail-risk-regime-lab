# Methodology Deep Dive: Regimes, Fat Tails, Copulas & Walk-Forward Risk

This document lays out the intuition first and the exact math second for every model in `src/portfolio_risk/`.

---

## 1. 3-State Gaussian Hidden Markov Model (Baum-Welch EM + Causal Filtering)

### Plain-English Intuition
Markets do not live in one constant volatility bell curve. They jump between quiet expansion years, inflationary rate-stress regimes, and sudden liquidity panics—and stay stuck in each regime for weeks or months.

### Mathematical Setup (`hmm_regimes.py`)
We model observable daily macro-market state vectors $x_t = [\text{RV}_{21}(\text{SPY}),\; \text{VIX}_t,\; \text{HY\_OAS}_t,\; \text{Corr}_{63}(\text{SPY}, \text{TLT})]^\top$ as emissions from a 3-state Markov chain $S_t \in \{0, 1, 2\}$ with transition matrix $A_{ij} = P(S_t = j \mid S_{t-1} = i)$ and Gaussian emissions $\mathcal{N}(\mu_k, \text{diag}(\sigma_k^2))$, fitted via log-space Baum-Welch EM.

Critically, **walk-forward trading never uses smoothed posteriors** $P(S_t = k \mid x_{1:T})$ (which peek into the future). Every rebalance uses strictly causal **filtered probabilities** computed from the forward recursion up to day $t-1$:

$$\alpha_{t-1}(k) = P(S_{t-1} = k \mid x_{1:t-1})$$

---

## 2. Extreme Value Theory (EVT-GPD) & Regime-Specific Student-t Copulas

### Plain-English Intuition
Two separate bugs make standard Gaussian VaR dangerously optimistic in crashes:
1. **Thin marginals:** Real daily asset losses have fat power-law tails—a -8% equity day happens dozens of times more often than a normal bell curve predicts.
2. **Zero tail dependence:** Under a Gaussian copula, two assets with correlation $\rho < 1$ have **zero** asymptotic probability of crashing simultaneously ($\lambda_L = 0$). In a real panic, correlations spike toward 1 right when diversification is needed most.

### Peaks-Over-Threshold GPD + Student-t Copula (`evt_copula.py`)
1. **Marginals:** Below the 5th percentile loss threshold $u_j$ (top 5% worst daily losses $L_j = -r_j$), exceedances $y = L_j - u_j$ are fitted to a **Generalized Pareto Distribution (GPD)**:

   $$G_{\xi, \beta}(y) = 1 - \left(1 + \frac{\xi y}{\beta}\right)^{-1/\xi}$$

   where $\xi > 0$ captures heavy Pareto tails.
2. **Copula:** Pseudo-observations $U_{tj} = \text{rank}(r_{tj}) / (n+1)$ are mapped to a multivariate **Student-t Copula** $(R, \nu)$ separately for Calm and Crisis regimes via Spearman-to-elliptical rank correlation and profile maximum likelihood for degrees of freedom $\nu$. Lower-tail crash dependence between assets with correlation $\rho$ is:

   $$\lambda_L(\rho, \nu) = 2\, t_{\nu+1}\!\left(-\sqrt{\frac{(\nu + 1)(1 - \rho)}{1 + \rho}}\right) > 0$$

---

## 3. Hierarchical Risk Parity (HRP) & Minimum-CVaR Optimization

### Plain-English Intuition
Textbook Markowitz Mean-Variance (MVO) inverts a noisy sample covariance matrix—amplifying tiny estimation errors into extreme, unstable bets and high turnover.

- **HRP (López de Prado, 2016):** Clusters assets by correlation distance $d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$ using Ward hierarchical clustering, orders the covariance matrix quasi-diagonally, and allocates weights via recursive inverse-variance bisection—**no matrix inversion required**.
- **Minimum-CVaR (Expected Shortfall):** Minimizes average loss inside the worst 5% tail directly ($\text{CVaR}_{95}(w) = \mathbb{E}[L(w) \mid L(w) \ge \text{VaR}_{95}(w)]$) with mild L2 regularization for turnover control.
- **Regime-Aware HRP:** Uses strictly causal HMM crisis and elevated probabilities to blend HRP smoothly toward Min-CVaR plus short/mid-duration Treasury & Gold ballast (`IEF` + `GLD`), protecting capital even during inflationary rate shocks when long-duration bonds (`TLT`) sell off alongside stocks.

---

## 4. Basel III / FRTB VaR Backtesting (Kupiec POF & Christoffersen)

Every daily 99% VaR model (`Parametric Gaussian`, `Historical Simulation`, and `EWMA-Filtered EVT-GPD`) is audited strictly walk-forward via:
1. **Kupiec POF Test:** Tests whether realized breach rate $\hat{p} = x/n$ matches target $\alpha = 1\%$.
2. **Christoffersen Independence Test:** Tests whether breaches arrive independently or cluster consecutively during market panics (a classic failure mode of slow-moving rolling Gaussian VaR).
3. **Basel Traffic-Light Worst Year:** Maximum breaches in any rolling 250-day window (`0–4` Green, `5–9` Yellow, `10+` Red).
