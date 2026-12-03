# Portfolio Tail Risk, Market Regimes and Reverse Stress Testing

A market and portfolio risk lab built on **4,943 real daily trading sessions (`2007-04-12` to `2026-12-02`)** across **12 liquid ETFs** (`SPY`, `QQQ`, `IWM`, `EFA`, `EEM`, `TLT`, `IEF`, `LQD`, `HYG`, `GLD`, `VNQ`, `DBC`) joined with Federal Reserve daily macro series (`VIX`, 10Y/2Y Treasury yields, crude oil), paired with a **10,000,000-scenario monthly EVT-Copula stress cube** queried in DuckDB.

## Three core desk findings

1. **Stocks and bonds stopped hedging each other in 2022 to 2024 (real daily ETFs).** A 3-state Hidden Markov Model cleanly separated Calm (56.6% of days, VIX 15.2), Elevated Stress (34.1%, VIX 22.3), and Crisis (9.2%, VIX 39.7). Daily `SPY` vs `TLT` correlation stayed strongly negative from 2008 to 2021 (**-0.481** to **-0.386**), then flipped positive to **+0.093** during the 2022 to 2024 rate hikes, causing both halves of 60/40 to fall together (**-20.8%** in 2022).
2. **Normal bell-curve risk models understate severe monthly crashes by more than 2x (10M simulated scenarios fitted to real 2007 to 2026 returns).** In crisis periods, Student-t degrees of freedom dropped from **11.06** to **5.64** and `SPY`/`HYG` lower-tail crash dependence rose from **0.150** to **0.364** (vs **0.000** under Gaussian Normal). Across 10M monthly scenarios in DuckDB, Gaussian Normal claimed a 15%+ monthly 60/40 loss happens only 3 times in 3.33M months, while Crisis Student-t + EVT produced **17,339** such months (average 60/40 loss **-20.5%** vs **-9.2%** for Regime-Aware HRP).
3. **Adaptive EWMA-EVT VaR passed Basel III coverage while Gaussian VaR failed badly (real 4,377 OOT days).** Parametric Gaussian 99% daily VaR breached **2.17%** of days (Kupiec `p = 0.0000`, **17 breaches** in its worst 250-day year = **RED zone**). EWMA-Filtered EVT-GPD VaR passed Kupiec coverage (**1.17%**, `p = 0.2845`, **7 breaches** worst year = YELLOW) and cut average breach overshoot nearly in half (**0.36%** vs **0.68%** Historical). *Honest limit:* EWMA-EVT still showed brief clustering (`Christoffersen p = 0.0003`) during the first three sudden gap-down days of March 2020 because backward-looking EWMA volatility takes 2 to 4 days to catch up, which is why regulators pair VaR with Expected Shortfall and stress tests.

## Charts

<p align="center"><img src="outputs/charts/01_hmm_regimes_and_corr_flip.png" alt="3-State HMM Crisis Detection and 2022 to 2024 Stock-Bond Correlation Flip" width="740"></p>
<p align="center"><img src="outputs/charts/02_evt_copula_10m_reverse_stress.png" alt="10M-Scenario EVT-Copula Tail Risk and Reverse Stress Test" width="740"></p>
<p align="center"><img src="outputs/charts/03_walk_forward_portfolio_backtest.png" alt="18-Year Walk-Forward Portfolio Wealth and Drawdowns" width="740"></p>
<p align="center"><img src="outputs/charts/04_basel_var_backtest.png" alt="Basel III 99% VaR Backtest: Gaussian vs Historical vs EWMA-EVT-GPD" width="740"></p>

## Walk-forward portfolio scoreboard (real 2008 to 2026 daily returns, 10 bps trading cost)

| Strategy (Monthly Walk-Forward, Zero Look-Ahead) | CAGR | Ann. Vol | Sharpe | Max Drawdown | Daily 99% CVaR | Annual Turnover | 2008 GFC | 2020 COVID | 2022 Rates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60/40 Benchmark | **8.63%** | 11.07% | **0.780** | -28.03% | 2.87% | 32.4% | -19.49% | -10.58% | -20.82% |
| Markowitz MVO | 7.22% | 12.55% | 0.575 | -22.70% | 2.99% | **497.9%** | -9.61% | -9.12% | -19.51% |
| HRP (Lopez de Prado) | 4.15% | 6.52% | 0.637 | -20.07% | 1.66% | 180.7% | -3.02% | -5.36% | -18.54% |
| Min-CVaR (95%) | 3.50% | **6.24%** | 0.561 | **-17.57%** | 1.61% | 184.8% | -2.14% | -5.21% | **-15.52%** |
| **Regime-Aware HRP** | 4.32% | 6.41% | 0.674 | -20.28% | **1.52%** | 210.1% | **-1.26%** | **-4.97%** | -18.08% |

*Honest tradeoff:* Over an 18-year US stock bull run, plain unlevered **60/40** delivered the highest total return (8.63%), while **Regime-Aware HRP** delivered the lowest daily tail risk (1.52% CVaR) and cut 2008 and 2020 crash drawdowns dramatically. Risk-parity overlays belong in volatility-targeted or capital-constrained mandates rather than unlevered bull-market return contests.

## Plain-English terms
- **HMM (Hidden Markov Model):** Detects hidden market states (Calm, Stress, Crisis) using only past volatility and correlation data.
- **EVT (Extreme Value Theory) & Student-t Copula:** Heavy-tailed math for modeling rare crashes and assets falling together at the same time.
- **Reverse stress test:** Working backwards from a big loss ("60/40 lost 15%+ in a month") to see which asset shocks caused it.
- **VaR & CVaR (Expected Shortfall):** 99% VaR is the loss exceeded only 1% of days; CVaR is the average loss on those worst 1% days.
- **HRP (Hierarchical Risk Parity):** Clusters correlated assets into a tree so weights do not blow up like classic Markowitz MVO.

## Docs and quick start
- Executive memo: [docs/EXECUTIVE_RISK_MEMO.md](docs/EXECUTIVE_RISK_MEMO.md) | Math deep dive: [docs/METHODOLOGY_DEEP_DIVE.md](docs/METHODOLOGY_DEEP_DIVE.md)
- Dashboard: [app/dashboard.py](app/dashboard.py) | SQL: `sql/risk_01..02.sql`

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_market_data.py   # 4,943 real daily ETF + FRED sessions
python scripts/run_pipeline.py           # HMM + 10M EVT-Copula cube + Backtest + VaR
pytest -v
```

*Author: Adedayo Adediran ([github.com/dayoadediran](https://github.com/dayoadediran)) | MIT License*
