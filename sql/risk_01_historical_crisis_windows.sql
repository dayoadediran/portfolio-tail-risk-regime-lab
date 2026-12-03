-- risk_01_historical_crisis_windows.sql
-- Evaluates real historical portfolio performance across major market crises (2008 GFC,
-- 2020 COVID Crash, 2022 Rate-Shock Stock/Bond Drawdown) using DuckDB analytical SQL.

WITH tagged AS (
    SELECT
        date,
        CASE
            WHEN date BETWEEN DATE '2008-09-01' AND DATE '2009-03-31' THEN '1_2008_GFC_Crash'
            WHEN date BETWEEN DATE '2020-02-19' AND DATE '2020-03-31' THEN '2_2020_COVID_Shock'
            WHEN date BETWEEN DATE '2022-01-03' AND DATE '2022-10-31' THEN '3_2022_Rate_Shock'
            WHEN date BETWEEN DATE '2023-01-01' AND DATE '2026-12-02' THEN '4_2023_2026_Higher_Rates'
            ELSE NULL
        END AS episode,
        "60_40" AS r_6040,
        Markowitz_MVO AS r_mvo,
        HRP AS r_hrp,
        Min_CVaR AS r_cvar,
        Regime_HRP AS r_regime
    FROM portfolio_returns
)
SELECT
    episode,
    COUNT(*) AS trading_days,
    ROUND(100.0 * (EXP(SUM(LN(1.0 + r_6040))) - 1.0), 2) AS cum_ret_6040_pct,
    ROUND(100.0 * (EXP(SUM(LN(1.0 + r_mvo))) - 1.0), 2) AS cum_ret_mvo_pct,
    ROUND(100.0 * (EXP(SUM(LN(1.0 + r_hrp))) - 1.0), 2) AS cum_ret_hrp_pct,
    ROUND(100.0 * (EXP(SUM(LN(1.0 + r_cvar))) - 1.0), 2) AS cum_ret_min_cvar_pct,
    ROUND(100.0 * (EXP(SUM(LN(1.0 + r_regime))) - 1.0), 2) AS cum_ret_regime_hrp_pct,
    ROUND(100.0 * STDDEV_SAMP(r_6040) * SQRT(252.0), 2) AS ann_vol_6040_pct,
    ROUND(100.0 * STDDEV_SAMP(r_regime) * SQRT(252.0), 2) AS ann_vol_regime_hrp_pct
FROM tagged
WHERE episode IS NOT NULL
GROUP BY episode
ORDER BY episode;
