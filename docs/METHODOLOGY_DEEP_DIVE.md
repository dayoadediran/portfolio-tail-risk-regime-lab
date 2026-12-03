# Methodology Guide: Plain English First, Exact Math Second

This guide explains the methods in `src/portfolio_risk/`, starting with plain-English intuition and followed by the formal math.

---

## 1. 3-State Gaussian Hidden Markov Model (Baum-Welch EM and Causal Filtering)

### Plain-English Idea
Markets move between quiet expansion periods, rate-stress periods, and sudden liquidity panics, staying in each state for weeks or months at a time.

### Formal Setup (`hmm_regimes.py`)
We model daily macro-market state vectors $x_t = [\text{RV}_{21}(\text{SPY}),\; \text{VIX}_t,\; \text{RV}_{21}(\text{HYG}),\; \text{Corr}_{63}(\text{SPY}, \text{TLT})]^\top$ as emissions from a 3-state Markov chain $S_t \in \{0, 1, 2\}$ with transition matrix $A_{ij} = P(S_t = j \mid S_{t-1} = i)$ and diagonal Gaussian emissions, fitted via log-space Baum-Welch EM.

Walk-forward portfolio rebalancing never uses full-sample smoothed posteriors. Every monthly rebalance uses strictly causal filtered probabilities computed up to day $t-1$:

$$\alpha_{t-1}(k) = P(S_{t-1} = k \mid x_{1:t-1})$$

---

## 2. Extreme Value Theory (EVT-GPD) and Student-t Copulas

### Plain-English Idea
Two separate weaknesses make normal bell-curve models miss real crashes: individual asset returns have fat tails, and correlations between risky assets jump together during panics.

### Formal Setup (`evt_copula.py`)
1. **Marginals:** Beyond the 95th percentile daily loss threshold $u_j$ (worst 5% of days), excess losses $y = L_j - u_j$ are fitted to a Generalized Pareto Distribution (GPD):

   $$G_{\xi, \beta}(y) = 1 - \left(1 + \frac{\xi y}{\beta}\right)^{-1/\xi}$$

2. **Copula:** Scaled ranks $U_{tj} = \text{rank}(r_{tj}) / (n+1)$ are fitted to a multivariate Student-t copula $(R, \nu)$ separately in Calm and Crisis regimes using Spearman rank correlation and profile maximum likelihood for degrees of freedom $\nu$. Lower-tail crash dependence between two assets with correlation $\rho$ is:

   $$\lambda_L(\rho, \nu) = 2\, t_{\nu+1}\!\left(-\sqrt{\frac{(\nu + 1)(1 - \rho)}{1 + \rho}}\right) > 0$$

---

## 3. Hierarchical Risk Parity (HRP) and Minimum-CVaR

### Plain-English Idea
Standard Markowitz optimization inverts a noisy sample covariance matrix, which turns small estimation errors into extreme weights and high turnover.

- **HRP (Lopez de Prado, 2016):** Clusters assets by correlation distance $d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$ using Ward clustering, orders assets by cluster similarity, and allocates weights by recursive inverse-variance bisection without matrix inversion.
- **Minimum-CVaR:** Directly minimizes average loss inside the worst 5% of historical days ($\text{CVaR}_{95}(w)$) with mild L2 regularization to control turnover.
- **Regime-Aware HRP:** Uses strictly causal HMM crisis and elevated probabilities to shift smoothly from HRP toward Min-CVaR plus mid-duration Treasury and Gold ballast (`IEF` and `GLD`).

---

## 4. Basel III Daily 99% VaR Backtesting

Every daily 99% VaR model (`Parametric Gaussian`, `Historical Simulation`, and `EWMA-Filtered EVT-GPD`) is audited walk-forward with:
1. **Kupiec POF Test:** Checks whether realized breach rate $\hat{p} = x/n$ matches target $\alpha = 1\%$.
2. **Christoffersen Independence Test:** Checks whether breaches occur independently or cluster together during panics.
3. **Basel Traffic-Light Worst Year:** Maximum breaches in any rolling 250-day window (`0 to 4` Green, `5 to 9` Yellow, `10+` Red).
