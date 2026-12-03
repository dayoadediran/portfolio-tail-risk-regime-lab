"""End-to-end reproducible runner for the Portfolio Tail-Risk & Macro Regime Lab.

Executes on ~20 years of real daily multi-asset ETF + Federal Reserve FRED data:
1. 3-State Gaussian HMM Regime Detection (Calm / Elevated / Crisis) + Stock-Bond Flip SQL
2. Extreme Value Theory (GPD) marginals + Calm vs Crisis Student-t Copulas
3. 10,000,000-Scenario Out-of-Core DuckDB Parquet Stress Cube & Reverse Stress Test
4. Strictly Walk-Forward Out-of-Sample Portfolio Backtest (60/40, MVO, HRP, Min-CVaR, Regime-HRP)
5. Basel III / FRTB 99% VaR Backtesting (Kupiec POF & Christoffersen Independence)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_risk.evt_copula import (
    fit_evt_gpd_marginals,
    fit_student_t_copula,
    generate_10m_scenario_stress_cube,
)
from portfolio_risk.hmm_regimes import build_macro_regime_features, fit_gaussian_hmm
from portfolio_risk.portfolio_optimization import run_walk_forward_backtest
from portfolio_risk.reporting import (
    plot_basel_var_backtest,
    plot_evt_copula_10m_stress,
    plot_hmm_regimes_and_corr_flip,
    plot_walk_forward_backtest,
)
from portfolio_risk.var_backtest import run_var_backtest_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Portfolio Tail-Risk & Regime Lab pipeline.")
    parser.add_argument("--n-scenarios", type=int, default=10_000_000)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    proc_dir = ROOT / "data" / "processed"
    sql_dir = ROOT / "sql"
    out_dir = ROOT / "outputs"
    tables_dir = out_dir / "tables"
    charts_dir = out_dir / "charts"
    tables_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    prices = con.execute(f"SELECT * FROM read_parquet('{(proc_dir / 'market_prices.parquet').as_posix()}') ORDER BY date").df()
    returns = con.execute(f"SELECT * FROM read_parquet('{(proc_dir / 'market_returns.parquet').as_posix()}') ORDER BY date").df()
    macro = con.execute(f"SELECT * FROM read_parquet('{(proc_dir / 'fred_macro_daily.parquet').as_posix()}') ORDER BY date").df()
    con.close()

    prices["date"] = pd.to_datetime(prices["date"])
    returns["date"] = pd.to_datetime(returns["date"])
    macro["date"] = pd.to_datetime(macro["date"])
    prices = prices.set_index("date")
    returns = returns.set_index("date")
    macro = macro.set_index("date")

    print(f"[1/5] Loaded {len(returns):,} real trading days x {returns.shape[1]} ETFs ({returns.index.min().date()} -> {returns.index.max().date()})")

    # 1. 3-State Gaussian HMM Regime Detection
    print("[2/5] Fitting 3-State Gaussian HMM (Calm / Elevated / Crisis) & causal filtering...")
    regime_feats = build_macro_regime_features(returns, macro)
    hmm = fit_gaussian_hmm(regime_feats.to_numpy(dtype=float), n_states=3, vol_col_idx=0)

    regime_df = pd.DataFrame(
        {
            "state": hmm.states,
            "p_calm": hmm.filtered_probs[:, 0],
            "p_elevated": hmm.filtered_probs[:, 1],
            "p_crisis": hmm.filtered_probs[:, 2],
        },
        index=regime_feats.index,
    )
    regime_summary = pd.DataFrame(
        {
            "regime": ["0_Calm", "1_Elevated_Stress", "2_Crisis_Panic"],
            "share_of_days_pct": [round(100.0 * float((hmm.states == k).mean()), 1) for k in range(3)],
            "mean_spy_rv21_pct": np.round(hmm.means[:, 0], 2),
            "mean_vix": np.round(hmm.means[:, 1], 2),
            "mean_hyg_rv21_pct": np.round(hmm.means[:, 2], 2),
            "mean_spy_tlt_corr": np.round(hmm.means[:, 3], 3),
            "self_transition_prob": np.round(np.diag(hmm.transmat), 4),
        }
    )
    regime_summary.to_csv(tables_dir / "hmm_regime_summary.csv", index=False)
    print(regime_summary.to_string(index=False))

    # 2. Walk-Forward Multi-Asset Portfolio Optimization Backtest (10 bps tx cost)
    print("\n[3/5] Running strictly walk-forward out-of-sample backtest (60/40, MVO, HRP, Min-CVaR, Regime-HRP)...")
    port_rets, backtest_summary, final_weights = run_walk_forward_backtest(
        returns=returns,
        causal_regime_probs=regime_df[["p_calm", "p_elevated", "p_crisis"]],
        lookback_days=252,
        tx_cost_bps=10.0,
    )
    backtest_summary.to_csv(tables_dir / "walk_forward_backtest_summary.csv", index=False)
    print(backtest_summary.to_string(index=False))

    # Run DuckDB SQL Era Correlation Flip & Historical Crisis Window Audits
    con_sql = duckdb.connect(":memory:")
    con_sql.register("market_returns", returns.reset_index())
    con_sql.register("fred_macro", macro.reset_index())
    con_sql.register("portfolio_returns", port_rets.reset_index().rename(columns={"index": "date"}))
    crisis_windows_df = con_sql.execute((sql_dir / "risk_01_historical_crisis_windows.sql").read_text()).df()
    era_corr_df = con_sql.execute((sql_dir / "risk_02_stock_bond_correlation_flip.sql").read_text()).df()
    con_sql.close()
    crisis_windows_df.to_csv(tables_dir / "sql_historical_crisis_windows.csv", index=False)
    era_corr_df.to_csv(tables_dir / "sql_stock_bond_correlation_eras.csv", index=False)
    print("\n  -> Real Historical Crisis Windows (DuckDB SQL):")
    print(crisis_windows_df.to_string(index=False))
    print("\n  -> Real Stock-Bond Correlation Flip Across Eras (DuckDB SQL):")
    print(era_corr_df.to_string(index=False))

    # 3. Basel III / FRTB 99% VaR Backtest on 60/40 Benchmark (Kupiec + Christoffersen)
    print("\n[4/5] Running Basel III 99% VaR Backtests (Gaussian vs Historical vs EWMA-EVT-GPD)...")
    var_summary, var_eval_df = run_var_backtest_suite(port_rets["60_40"], alpha=0.01)
    var_summary.to_csv(tables_dir / "basel_var_backtest.csv", index=False)
    print(var_summary.to_string(index=False))

    # 4. EVT-GPD Marginals + Calm/Crisis Student-t Copulas + 10M-Scenario DuckDB Stress Cube
    print(f"\n[5/5] Fitting EVT-GPD + Regime Student-t Copulas & streaming {args.n_scenarios:,}-scenario stress cube...")
    ret_aligned = returns.loc[regime_df.index]
    marginals = fit_evt_gpd_marginals(ret_aligned, tail_prob=0.05)

    calm_slice = ret_aligned[regime_df["state"] == 0]
    crisis_slice = ret_aligned[regime_df["state"] == 2]
    calm_cop = fit_student_t_copula(calm_slice, "Calm_Regime")
    crisis_cop = fit_student_t_copula(crisis_slice, "Crisis_Regime")

    copula_summary = pd.DataFrame(
        [
            {
                "regime": calm_cop.regime_name,
                "n_days": len(calm_slice),
                "student_t_df_nu": calm_cop.nu_df,
                "avg_pairwise_corr": calm_cop.avg_pairwise_corr,
                "spy_tlt_corr": calm_cop.spy_tlt_corr,
                "spy_hyg_tail_dependence_lambda": calm_cop.spy_hyg_tail_dep,
            },
            {
                "regime": crisis_cop.regime_name,
                "n_days": len(crisis_slice),
                "student_t_df_nu": crisis_cop.nu_df,
                "avg_pairwise_corr": crisis_cop.avg_pairwise_corr,
                "spy_tlt_corr": crisis_cop.spy_tlt_corr,
                "spy_hyg_tail_dependence_lambda": crisis_cop.spy_hyg_tail_dep,
            },
        ]
    )
    copula_summary.to_csv(tables_dir / "evt_copula_regime_params.csv", index=False)
    print(copula_summary.to_string(index=False))

    stress_res = generate_10m_scenario_stress_cube(
        returns=ret_aligned,
        marginals=marginals,
        calm_copula=calm_cop,
        crisis_copula=crisis_cop,
        portfolio_weights=final_weights,
        parquet_path=proc_dir / "stress_scenarios_10m.parquet",
        n_scenarios_total=args.n_scenarios,
    )
    stress_res["tail_summary"].to_csv(tables_dir / "stress_10m_tail_summary.csv", index=False)
    stress_res["reverse_stress"].to_csv(tables_dir / "stress_10m_reverse_stress.csv", index=False)
    print("\n  -> 10M-Scenario Tail Risk Comparison (DuckDB Out-of-Core):")
    print(stress_res["tail_summary"].to_string(index=False))
    print("\n  -> Reverse Stress Test (Conditional on 60/40 Monthly Crash <= -15%):")
    print(stress_res["reverse_stress"].to_string(index=False))

    if not args.skip_plots:
        plot_hmm_regimes_and_corr_flip(
            prices, regime_df, era_corr_df, charts_dir / "01_hmm_regimes_and_corr_flip.png"
        )
        plot_evt_copula_10m_stress(
            stress_res["tail_summary"],
            stress_res["reverse_stress"],
            charts_dir / "02_evt_copula_10m_reverse_stress.png",
        )
        plot_walk_forward_backtest(port_rets, charts_dir / "03_walk_forward_portfolio_backtest.png")
        plot_basel_var_backtest(
            var_summary, var_eval_df, charts_dir / "04_basel_var_backtest.png"
        )

    summary = {
        "real_market_days": int(len(returns)),
        "date_start": str(returns.index.min().date()),
        "date_end": str(returns.index.max().date()),
        "n_assets": int(returns.shape[1]),
        "n_stress_scenarios": int(args.n_scenarios),
        "hmm_regimes": regime_summary.to_dict(orient="records"),
        "copula_params": copula_summary.to_dict(orient="records"),
        "walk_forward_backtest": backtest_summary.to_dict(orient="records"),
        "historical_crisis_windows": crisis_windows_df.to_dict(orient="records"),
        "stock_bond_eras": era_corr_df.to_dict(orient="records"),
        "basel_var_backtest": var_summary.to_dict(orient="records"),
        "stress_10m_tail": stress_res["tail_summary"].to_dict(orient="records"),
        "reverse_stress": stress_res["reverse_stress"].to_dict(orient="records"),
    }
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[complete] Saved all outputs to {out_dir}")


if __name__ == "__main__":
    main()
