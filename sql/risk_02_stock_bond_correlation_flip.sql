-- risk_02_stock_bond_correlation_flip.sql
-- Documents the structural 2022-2024 Stock-Bond correlation regime flip (SPY vs TLT)
-- alongside VIX and High-Yield credit spreads across multi-year eras.

WITH eras AS (
    SELECT
        r.date,
        CASE
            WHEN EXTRACT(YEAR FROM r.date) BETWEEN 2008 AND 2011 THEN '1_2008_2011_GFC_Euro'
            WHEN EXTRACT(YEAR FROM r.date) BETWEEN 2012 AND 2019 THEN '2_2012_2019_Low_Inflation_QE'
            WHEN EXTRACT(YEAR FROM r.date) BETWEEN 2020 AND 2021 THEN '3_2020_2021_COVID_Stimulus'
            WHEN EXTRACT(YEAR FROM r.date) BETWEEN 2022 AND 2024 THEN '4_2022_2024_Inflation_Rate_Hike'
            ELSE '5_2025_2026_Current'
        END AS macro_era,
        r.SPY,
        r.TLT,
        r.HYG,
        r.GLD,
        m.vix,
        m.curve_10s2s,
        m.ust_10y
    FROM market_returns r
    JOIN fred_macro m ON r.date = m.date
)
SELECT
    macro_era,
    COUNT(*) AS trading_days,
    ROUND(CORR(SPY, TLT), 3) AS corr_spy_tlt,
    ROUND(CORR(SPY, HYG), 3) AS corr_spy_hyg,
    ROUND(CORR(SPY, GLD), 3) AS corr_spy_gld,
    ROUND(AVG(vix), 2) AS avg_vix,
    ROUND(AVG(curve_10s2s), 2) AS avg_10s2s_spread_pct,
    ROUND(AVG(ust_10y), 2) AS avg_ust_10y_pct
FROM eras
GROUP BY macro_era
ORDER BY macro_era;
