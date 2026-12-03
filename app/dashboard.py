"""Interactive Streamlit Portfolio Tail-Risk, HMM Regime & Reverse Stress Lab.

Run locally with:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
TABLES_DIR = OUT_DIR / "tables"
CHARTS_DIR = OUT_DIR / "charts"

st.set_page_config(
    page_title="Portfolio Tail-Risk & Macro Regime Lab",
    page_icon="📈",
    layout="wide",
)

st.title("Regime-Switching Portfolio Tail-Risk & Reverse Stress Lab")
st.caption(
    "~20 Years Real Multi-Asset ETFs + Federal Reserve FRED Data | 3-State HMM Regimes | "
    "EVT + Student-t Copula 10M-Scenario Stress Cube | HRP & Min-CVaR Walk-Forward | Basel III VaR"
)

summary_path = OUT_DIR / "summary_metrics.json"
if not summary_path.exists():
    st.error("Run `python scripts/run_pipeline.py` first to generate outputs.")
    st.stop()

summary = json.loads(summary_path.read_text(encoding="utf-8"))
cols = st.columns(4)
cols[0].metric("Real Trading Days", f"{summary['real_market_days']:,}", f"{summary['date_start']}  to  {summary['date_end']}")
cols[1].metric("Stress Scenarios Queried", f"{summary['n_stress_scenarios']:,}", "DuckDB Parquet Cube")

bt = pd.DataFrame(summary["walk_forward_backtest"]).set_index("strategy")
cols[2].metric("Regime-HRP Sharpe", f"{bt.loc['Regime_HRP', 'sharpe_ratio']:.3f}", f"vs {bt.loc['60_40', 'sharpe_ratio']:.3f} (60/40)")
cols[3].metric("Regime-HRP Max Drawdown", f"{bt.loc['Regime_HRP', 'max_drawdown_pct']:.1f}%", f"vs {bt.loc['60_40', 'max_drawdown_pct']:.1f}% (60/40)")

t1, t2, t3, t4 = st.tabs(["1. HMM Regimes & Corr Flip", "2. 10M-Scenario EVT-Copula", "3. Walk-Forward Backtest", "4. Basel III VaR Backtest"])
with t1:
    st.image(str(CHARTS_DIR / "01_hmm_regimes_and_corr_flip.png"), use_container_width=True)
    st.dataframe(pd.read_csv(TABLES_DIR / "hmm_regime_summary.csv"), use_container_width=True)
    st.dataframe(pd.read_csv(TABLES_DIR / "sql_stock_bond_correlation_eras.csv"), use_container_width=True)

with t2:
    st.image(str(CHARTS_DIR / "02_evt_copula_10m_reverse_stress.png"), use_container_width=True)
    st.dataframe(pd.read_csv(TABLES_DIR / "stress_10m_tail_summary.csv"), use_container_width=True)
    st.dataframe(pd.read_csv(TABLES_DIR / "stress_10m_reverse_stress.csv"), use_container_width=True)

with t3:
    st.image(str(CHARTS_DIR / "03_walk_forward_portfolio_backtest.png"), use_container_width=True)
    st.dataframe(pd.read_csv(TABLES_DIR / "walk_forward_backtest_summary.csv"), use_container_width=True)
    st.dataframe(pd.read_csv(TABLES_DIR / "sql_historical_crisis_windows.csv"), use_container_width=True)

with t4:
    st.image(str(CHARTS_DIR / "04_basel_var_backtest.png"), use_container_width=True)
    st.dataframe(pd.read_csv(TABLES_DIR / "basel_var_backtest.csv"), use_container_width=True)
