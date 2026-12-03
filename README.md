# Portfolio Tail Risk, Market Regimes and Reverse Stress Testing

## Background
Many textbook investment and bank risk models rely on two comforting ideas: daily market swings follow a smooth bell curve, and government bonds always rise when stocks fall, protecting a classic **60/40 portfolio** (60% US stocks, 40% US Treasury bonds). During real market crises (the 2008 financial crisis, the March 2020 COVID sell-off, and the 2022 inflation spike), both ideas fail right when protection matters most: extreme drops happen far more often than a bell curve predicts, risky assets fall together, and rising interest rates can push both stocks and bonds down at the same time.

## Objective
This project studies how portfolio risk actually behaves during crises and answers four practical questions:
1. Can a statistical model spot when markets shift from calm periods into crisis periods in real time, and when did bonds stop protecting stocks?
2. How badly do standard bell-curve models underestimate severe monthly crashes, and what actually breaks inside a 15%+ monthly loss for a 60/40 portfolio?
3. How do five different portfolio allocation strategies hold up over 18 years of real trading after transaction costs?
4. Which daily bank risk model passes **Basel III** (international banking regulation) crash backtesting?

## Data used (real vs calibrated simulation)
- **Real market history:** **4,943 real daily trading sessions (`2007-04-12` to `2026-12-02`)** across **12 liquid Exchange-Traded Funds (ETFs, baskets of stocks, bonds, gold, real estate, and commodities)** (`SPY` S&P 500 stocks, `QQQ`, `IWM`, `EFA`, `EEM`, `TLT` long Treasuries, `IEF` medium Treasuries, `LQD` investment-grade corporate bonds, `HYG` high-yield "junk" corporate bonds, `GLD` gold, `VNQ` real estate, `DBC` commodities), joined with Federal Reserve **FRED** daily macro indicators (the **VIX** stock-market fear index, 10-year and 2-year Treasury yields, and crude oil). All regime tracking, portfolio backtests, and bank risk backtests use strictly real history with zero look-ahead.
- **Calibrated 10M-scenario stress cube:** Because 20 years of history only contains a handful of severe crashes, I fitted fat-tailed crash distributions to the real 2007 to 2026 returns and generated **10,000,000 simulated monthly scenarios** stored in Parquet so rare joint crashes can be queried in DuckDB SQL.

## Steps taken
1. **Downloaded and aligned ~20 years of multi-asset market and macro data:** Joined daily prices across 12 ETFs with FRED interest rates and VIX volatility.
2. **Detected market states and checked stock-bond correlation by era (real):** Fit a **3-state Hidden Markov Model (HMM, a model that groups market days into hidden Calm, Stress, and Crisis states based on volatility and correlation)** and tracked how stock-bond correlation changed from 2008 through 2026.
3. **Built a 10M-scenario crash simulator and ran a reverse stress test (calibrated):** Modeled extreme losses with **Extreme Value Theory (EVT, math built for rare extreme drops)** and linked assets with **Student-t copulas** (which allow multiple assets to crash together), then inspected every simulated month where the 60/40 portfolio lost 15% or more.
4. **Ran an 18-year monthly walk-forward portfolio backtest (real):** Rebalanced five portfolio rules each month using only past data and paying **10 basis points (0.10%)** in trading costs.
5. **Backtested three daily 99% Value-at-Risk models across 4,377 real trading days:** Checked which models stayed within Basel III banking breach limits.

---

## Key findings

### 1. Market regimes and the 2022 stock-bond flip (real 2007 to 2026 data)
- **Three clear market states:** The HMM separated **Calm** days (56.6% of days, average VIX **15.2**, S&P 500 `SPY` yearly volatility **10.3%**), **Elevated Stress** days (34.1%, VIX **22.3**, `SPY` vol **19.2%**), and **Crisis** days (9.2%, VIX **39.7**, `SPY` vol **42.2%**), cleanly flagging 2008, March 2020, and 2022.
- **Bonds stopped hedging stocks in 2022 to 2024:** **Correlation** runs from -1 (assets move opposite) to +1 (assets move together). From 2008 to 2021, daily correlation between US stocks (`SPY`) and long Treasuries (`TLT`) stayed firmly negative (**-0.481** to **-0.386**), cushioning crashes. During the 2022 to 2024 rate hikes, correlation flipped positive to **+0.093**, causing both halves of the 60/40 portfolio to fall together (**-20.8%** in 2022).

<p align="center"><img src="outputs/charts/01_hmm_regimes_and_corr_flip.png" alt="3-State HMM Crisis Detection and 2022 to 2024 Stock-Bond Correlation Flip" width="740"></p>

### 2. Why bell-curve models miss severe crashes (10M calibrated scenarios)
- **Joint crashes intensify in crises:** **Lower-tail crash dependence** measures the probability that two assets suffer an extreme crash on the exact same day. Moving from Calm to Crisis periods, lower-tail crash dependence between US stocks (`SPY`) and high-yield "junk" corporate bonds (`HYG`) more than doubled from **0.150 (15.0%)** to **0.364 (36.4%)**, whereas a normal bell curve assumes **0.000 (0%)**.
- **Reverse stress test (working backwards from a 15%+ monthly 60/40 loss):** A normal bell curve claimed a 15%+ monthly 60/40 loss happens only **3 times in 3.33 million months**. Under the Crisis EVT-Copula model, it happened **17,339 times** (average 60/40 loss **-20.5%**, driven by `SPY -37.2%` and `HYG -16.8%`). Inside those exact 17,339 crash months, a defensive **Regime-Aware Hierarchical Risk Parity** portfolio cut the average loss more than in half, to **-9.2%**.

<p align="center"><img src="outputs/charts/02_evt_copula_10m_reverse_stress.png" alt="10M-Scenario EVT-Copula Tail Risk and Reverse Stress Test" width="740"></p>

### 3. 18-year walk-forward portfolio comparison (real 2008 to 2026 returns, 10 bps cost)
I compared five rules: classic **60/40**, **Markowitz MVO** (the textbook risk-return optimizer), **HRP (Hierarchical Risk Parity, which groups correlated assets into a tree so weights stay stable)**, **Min-CVaR** (minimizes average worst-case losses), and **Regime-Aware HRP** (shifts toward medium Treasuries `IEF` and gold `GLD` whenever our live crisis indicator rises):

| Strategy (Real Walk-Forward, 10 bps Cost) | Yearly Return (CAGR) | Yearly Volatility | Sharpe (Return / Risk) | Worst Peak-to-Trough Drop | Daily Worst-1% Avg Loss (CVaR) | Yearly Turnover |
|---|---:|---:|---:|---:|---:|---:|
| 60/40 Benchmark | **8.63%** | 11.07% | **0.780** | -28.03% | 2.87% | 32.4% |
| Markowitz MVO | 7.22% | 12.55% | 0.575 | -22.70% | 2.99% | **497.9%** |
| HRP (Lopez de Prado) | 4.15% | 6.52% | 0.637 | -20.07% | 1.66% | 180.7% |
| Min-CVaR (95%) | 3.50% | **6.24%** | 0.561 | **-17.57%** | 1.61% | 184.8% |
| **Regime-Aware HRP** | 4.32% | 6.41% | 0.674 | -20.28% | **1.52%** | 210.1% |

- **Crisis-window drops (real):** In the **2008 crash**, 60/40 fell **-19.5%** vs **-1.3%** for Regime-Aware HRP. In **March 2020 COVID**, 60/40 fell **-10.6%** vs **-5.0%** for Regime-Aware HRP. In the **2022 rate shock**, 60/40 fell **-20.8%** vs **-15.5%** for Min-CVaR and **-18.1%** for Regime-Aware HRP.
- **Honest tradeoff:** Over a long 18-year US stock boom, plain **60/40** earned the highest yearly return (**8.63%**), while textbook Markowitz churned **498% annual turnover**. **Regime-Aware HRP** improved on plain HRP across return, Sharpe, and daily worst-1% loss (**1.52%** vs **2.87%** for 60/40), making it well suited for volatility-targeted or capital-constrained mandates rather than unlevered bull-market return contests.

<p align="center"><img src="outputs/charts/03_walk_forward_portfolio_backtest.png" alt="18-Year Walk-Forward Portfolio Wealth and Drawdowns" width="740"></p>

### 4. Basel III daily crash backtest (real 4,377 trading days)
Banks must compute daily **99% Value-at-Risk (VaR, a daily loss ceiling that actual losses should break only 1% of trading days, or ~2.5 times a year)**. Regulators check VaR with two formal statistical tests:
- **Kupiec test (breach-count check):** Tests whether the total share of limit breaks matches the 1.0% target (a p-value above 0.05 passes).
- **Christoffersen test (clustering check):** Tests whether breaks happen independently rather than bunching up back-to-back during crashes.
- **Basel Traffic-Light Zones:** Over any 250-day year, 0 to 4 breaks is Green, 5 to 9 is Yellow, and **10+ is Red** (triggering capital penalties).

Testing three daily VaR models on the 60/40 portfolio from 2009 to 2026:
- **Normal Bell-Curve VaR failed badly:** Broke **2.17%** of days (95 breaks; Kupiec `p = 0.0000`, Fail) and hit **17 breaks in one year (RED zone)**.
- **Historical VaR** passed Kupiec (`1.26%`, `p = 0.1009`, worst year 9 breaks = YELLOW) but had large average overshoots on break days (**0.68%**).
- **EWMA-EVT VaR** (combining a fast-reacting **EWMA** exponentially weighted volatility filter with fat-tailed EVT loss quantiles) passed Kupiec cleanly (**1.17%**, `p = 0.2845`, worst year **7 breaks** = YELLOW) and **cut average overshoot nearly in half to 0.36%**.
- **Honest limit:** Even EWMA-EVT showed brief clustering (`Christoffersen p = 0.0003`) across the first three abrupt gap-down days of March 2020, because any backward-looking volatility filter needs 2 to 4 days to catch up after a sudden shock. That is why bank regulators now pair VaR with **Expected Shortfall (average worst-day loss)** and stress testing.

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
