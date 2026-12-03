# Portfolio Tail Risk, Market Regimes and Reverse Stress Testing

Standard portfolio textbooks assume market returns follow a tidy bell curve and that government bonds always cushion stock losses. In actual crises like 2008, March 2020, and the 2022 inflation shock, both assumptions break down at the worst possible moment: rare crashes happen far more often than a bell curve predicts, risky assets fall together, and bonds can sell off alongside stocks.

This project investigates those failure points using **4,943 real daily trading sessions (`2007-04-12` to `2026-12-02`)** across **12 liquid ETFs** (US and international equities `SPY, QQQ, IWM, EFA, EEM`, Treasuries and corporate/high-yield bonds `TLT, IEF, LQD, HYG`, gold `GLD`, real estate `VNQ`, and commodities `DBC`) joined with Federal Reserve FRED daily macro series (`VIX` market fear index, 10-year and 2-year Treasury yields, and crude oil), paired with a **10,000,000-scenario monthly stress cube** fitted to that history and queried in DuckDB SQL.

---

## 1. Detecting market regimes and the 2022 stock-bond flip (real 2007 to 2026 ETFs)

Markets do not sit in one steady volatility environment. I fit a **3-state Hidden Markov Model (HMM, a statistical model that infers unobservable market states from daily volatility and correlation)** on equity volatility, high-yield bond volatility, VIX, and stock-bond correlation:
- **Calm (56.6% of days):** Average VIX **15.2**, S&P 500 (`SPY`) annualized volatility **10.3%**.
- **Elevated Stress (34.1% of days):** Average VIX **22.3**, `SPY` volatility **19.2%**.
- **Crisis / Panic (9.2% of days):** Average VIX **39.7**, `SPY` volatility **42.2%**, cleanly flagging 2008 to 2009, 2011 Euro debt, March 2020 COVID, and 2022 rate shocks.

Auditing how stocks (`SPY`) and long-term Treasuries (`TLT`) moved together across eras reveals why traditional 60/40 portfolios hurt so badly in 2022: from 2008 through 2021, daily stock-bond correlation stayed strongly negative (**-0.481** to **-0.386**), meaning bonds reliably rose when stocks fell. During the 2022 to 2024 inflation and rate-hike cycle, correlation flipped positive to **+0.093**, so both halves of a 60/40 portfolio dropped simultaneously (**-20.8%** drawdown in 2022).

<p align="center"><img src="outputs/charts/01_hmm_regimes_and_corr_flip.png" alt="3-State HMM Crisis Detection and 2022 to 2024 Stock-Bond Correlation Flip" width="740"></p>

---

## 2. Why bell-curve models miss crashes: 10M-scenario EVT-Copula reverse stress test (calibrated simulation)

A normal bell-curve model makes two dangerous shortcuts: it underestimates how extreme individual asset drops can get, and it assumes zero **tail dependence** (meaning assets stop crashing together at extreme lows). To measure the gap, I modeled each ETF's extreme 5% losses with **Extreme Value Theory (EVT, specifically the Generalized Pareto Distribution fitted to rare tail losses)** and linked the 12 assets using **Student-t copulas** (which capture simultaneous multi-asset crashes), then streamed **10,000,000 monthly scenarios** into Parquet for DuckDB queries:

- **Joint crash risk more than doubled during crises.** Moving from Calm days (2,765 sessions) to Crisis days (451 sessions), the fitted Student-t degrees of freedom dropped in half from **11.06** to **5.64** (heavier joint tails), and lower-tail crash dependence between stocks (`SPY`) and high-yield bonds (`HYG`) rose from **0.150** to **0.364** (compared to **0.000** under a normal bell curve).
- **Reverse stress testing a 15%+ monthly 60/40 drawdown.** A **reverse stress test** works backwards from a severe failure ("suppose 60/40 loses 15% or more in a single month") to inspect what caused it. Under Gaussian Normal, such a month appeared only **3 times in 3.33 million months**. Under Crisis Student-t + EVT, it happened **17,339 times** (average 60/40 loss **-20.5%**, driven by `SPY -37.2%` and `HYG -16.8%`, with simultaneous stock and bond losses in 14.3% of crashes). Inside those exact same 17,339 crash months, a **Regime-Aware Hierarchical Risk Parity** portfolio cut the average loss more than in half, from **-20.5%** to **-9.2%**.

<p align="center"><img src="outputs/charts/02_evt_copula_10m_reverse_stress.png" alt="10M-Scenario EVT-Copula Tail Risk and Reverse Stress Test" width="740"></p>

---

## 3. 18-year walk-forward portfolio backtest (real 2008 to 2026 daily returns, 10 bps cost)

Every month from 2008 to 2026, I rebalanced five portfolio rules strictly **walk-forward** (using only the prior 252 trading days and causal HMM crisis probabilities up to day `t - 1`, paying **10 basis points / 0.10%** trading cost on every dollar traded):
- **60/40 Benchmark:** 60% US stocks, 40% Treasuries.
- **Markowitz MVO (Mean-Variance Optimization):** Classic textbook optimizer that inverts historical covariance matrices.
- **HRP (Hierarchical Risk Parity):** Clusters correlated assets into a tree before allocating risk so noisy correlations do not cause wild weight swings.
- **Min-CVaR (95%):** Directly minimizes **Conditional Value-at-Risk (CVaR / Expected Shortfall, the average loss across the worst tail days)**.
- **Regime-Aware HRP:** Adds a causal HMM crisis overlay on top of HRP, shifting toward short-duration Treasuries (`IEF`) and Gold (`GLD`) when crisis probability spikes.

| Strategy (Real Walk-Forward, 10 bps Cost) | Annual Return (CAGR) | Ann. Volatility | Sharpe Ratio | Max Drawdown | Daily 99% CVaR | Annual Turnover | 2008 GFC | 2020 COVID | 2022 Rates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60/40 Benchmark | **8.63%** | 11.07% | **0.780** | -28.03% | 2.87% | 32.4% | -19.49% | -10.58% | -20.82% |
| Markowitz MVO | 7.22% | 12.55% | 0.575 | -22.70% | 2.99% | **497.9%** | -9.61% | -9.12% | -19.51% |
| HRP (Lopez de Prado) | 4.15% | 6.52% | 0.637 | -20.07% | 1.66% | 180.7% | -3.02% | -5.36% | -18.54% |
| Min-CVaR (95%) | 3.50% | **6.24%** | 0.561 | **-17.57%** | 1.61% | 184.8% | -2.14% | -5.21% | **-15.52%** |
| **Regime-Aware HRP** | 4.32% | 6.41% | 0.674 | -20.28% | **1.52%** | 210.1% | **-1.26%** | **-4.97%** | -18.08% |

**Honest tradeoff:** Over an 18-year US stock bull run, plain unlevered **60/40** delivered the highest total return (8.63%) and Sharpe (0.780), while Markowitz MVO showed why raw covariance inversion fails in practice (**498% annual turnover** and the highest volatility). **Regime-Aware HRP** improved on plain HRP across return, Sharpe, and tail risk, achieving the lowest daily 99% CVaR (**1.52%** vs **2.87%** for 60/40) and cutting 2008 GFC losses from **-19.5%** to **-1.3%**. Defensive risk-parity portfolios belong inside volatility-targeted or capital-constrained mandates rather than unlevered bull-market return contests.

<p align="center"><img src="outputs/charts/03_walk_forward_portfolio_backtest.png" alt="18-Year Walk-Forward Portfolio Wealth and Drawdowns" width="740"></p>

---

## 4. Basel III 99% daily VaR backtest (real 4,377 out-of-sample trading days)

Bank regulators require daily **99% Value-at-Risk (VaR, the one-day loss threshold that should only be breached 1% of trading days, or ~2.5 times per year)** models to pass formal backtests:
- **Kupiec POF test:** Checks whether the overall breach rate is close to 1.0%.
- **Christoffersen test:** Checks whether breaches cluster back-to-back during crashes.
- **Basel Traffic-Light Zones:** Over any 250-day year, 0 to 4 breaches is Green, 5 to 9 is Yellow, and **10+ is Red** (triggering mandatory capital penalties).

Testing three daily VaR engines walk-forward on 60/40 from 2009 to 2026:
- **Parametric Gaussian VaR failed badly:** It breached **2.17%** of days (95 breaches, Kupiec `p = 0.0000`) and suffered **17 breaches in a single 250-day year (RED zone)**.
- **Historical Simulation VaR** passed Kupiec (**1.26%**, `p = 0.1009`, worst year 9 breaches = YELLOW) but had high average loss overshoot on breach days (**0.68%**).
- **EWMA-Filtered EVT-GPD VaR** (combining **EWMA, an exponentially weighted moving average** volatility filter that reacts fast to new shocks, with fat-tailed EVT quantiles) passed Kupiec cleanly (**1.17%**, `p = 0.2845`, worst year **7 breaches** = YELLOW) and **cut average breach overshoot nearly in half to 0.36%**.
- **Honest limit:** Even EWMA-EVT showed brief clustering (`Christoffersen p = 0.0003`) across the first three sudden gap-down days of March 2020. Because backward-looking EWMA volatility (`lambda = 0.94`) takes 2 to 4 days to adjust after an abrupt market gap, no backward-looking daily VaR filter can prevent clustering on day one of a crash. That exact weakness is why Basel III moved from VaR alone to Expected Shortfall plus stressed calibration.

<p align="center"><img src="outputs/charts/04_basel_var_backtest.png" alt="Basel III 99% VaR Backtest: Gaussian vs Historical vs EWMA-EVT-GPD" width="740"></p>

---

## Deeper docs and how to run

- Executive risk memo: [docs/EXECUTIVE_RISK_MEMO.md](docs/EXECUTIVE_RISK_MEMO.md) | Math deep dive: [docs/METHODOLOGY_DEEP_DIVE.md](docs/METHODOLOGY_DEEP_DIVE.md)
- Interactive dashboard: [app/dashboard.py](app/dashboard.py) | SQL: `sql/risk_01..02.sql`

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_market_data.py   # 4,943 real daily ETF + FRED sessions
python scripts/run_pipeline.py           # HMM + 10M EVT-Copula cube + Backtest + VaR
pytest -v
```

*Personal portfolio project by Adedayo Adediran ([github.com/dayoadediran](https://github.com/dayoadediran)) | MIT License*
