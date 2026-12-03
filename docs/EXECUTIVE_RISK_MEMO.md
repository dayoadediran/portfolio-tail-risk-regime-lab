# Investment and Market Risk Committee Memo

**To:** Chief Investment Officer, Chief Risk Officer, Head of Quantitative Risk  
**From:** Adedayo Adediran  
**Subject:** Moving from Gaussian VaR and Static 60/40 Assumptions to HMM Regimes, EVT-Copula Stress Testing, and Dynamic Tail Risk  

---

## Summary (3-minute read)

Across **4,943 real trading days (2007 to 2026)** covering 12 liquid ETFs and Federal Reserve macro data, plus a **10,000,000-scenario DuckDB EVT-Copula stress cube**, three practical risk issues stand out:
1. **Gaussian VaR fails Basel checks:** Parametric 99% VaR breached **2.17%** of days against the 1.0% target (Kupiec `p = 0.0000`), hitting a **Basel RED zone (17 breaches in one year)**.
2. **Normal models understate crash losses by more than 2x:** In crisis regimes, Student-t degrees of freedom drop from **11.06 to 5.64** and Equity to High-Yield crash dependence rises to **0.364** (vs `0.000` Gaussian). Crisis 1-month 99% CVaR for 60/40 is **17.06%**, compared to **7.96%** under Gaussian Normal.
3. **Bonds do not always hedge stocks:** `SPY` to `TLT` daily correlation averaged around **-0.40** from 2008 to 2021, then flipped positive (**+0.093**) during 2022 to 2024 rate hikes, driving a **-20.8%** 60/40 drawdown.

| Risk and Allocation Area | Common Legacy Approach | Recommended Approach | Result |
|---|---|---|---|
| **Daily 99% Market VaR (4,377 Real Days)** | Parametric Gaussian (2.17% breach rate, **RED**, 17/yr) | **EWMA-Filtered EVT-GPD VaR** | **1.17% breach rate** (Kupiec **Pass `p=0.285`**), **0.36%** avg overshoot (**-47%** vs Historical) |
| **1-Month Tail Risk Buffer (10M Cube)** | Gaussian Normal (7.96% CVaR99, 9.34% VaR99.9) | **Crisis Student-t Copula + GPD Tails** | Surfaces true **17.06% CVaR99** and **24.45% VaR99.9** (2.6x Gaussian) |
| **Crisis Drawdown Control (Walk-Forward)** | Static 60/40 (-19.5% GFC, -10.6% COVID, -28.0% max DD) | **Causal HMM Regime-Aware HRP** | **-1.3% GFC**, **-5.0% COVID**, **1.52% daily CVaR99** (**-47%** vs 60/40), beats vanilla HRP on Sharpe (0.674 vs 0.637) |
| **Turnover and Stability** | Unconstrained Markowitz MVO (497.9% turnover, 0.575 Sharpe) | **Hierarchical Risk Parity + Regime Overlay** | Cuts turnover by more than **55%** while raising Sharpe (0.674) and Sortino (0.903) |

---

## Practical Caveats for the Committee

- **Unlevered low-volatility portfolios lag in long bull markets:** Regime-HRP ran at **6.41% annualized volatility** vs **11.07%** for 60/40, so it trailed 60/40 on raw unlevered return (4.32% vs 8.63%) over the 2009 to 2026 US stock rally. Under a volatility-targeted mandate (for example 10% target vol), scaling Regime-HRP keeps the crash protection without giving up risk budget.
- **No daily VaR model eliminates sudden overnight gap-downs:** Even EWMA-EVT showed mild clustering (`Christoffersen p = 0.0003`) in the opening days of March 2020. Pair EWMA-EVT daily VaR with monthly **10M-scenario Crisis EVT-Copula Reverse Stress Tests** for capital planning.
