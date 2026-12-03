"""Download ~20 years of daily multi-asset ETF prices (Yahoo public chart API) + FRED macro series.

Builds clean, aligned Parquet files:
- `data/processed/market_prices.parquet`: Daily adjusted closes for 12 institutional ETFs
- `data/processed/market_returns.parquet`: Daily log & simple returns aligned on common trading days
- `data/processed/fred_macro_daily.parquet`: Daily VIX, High-Yield OAS, IG OAS, 10Y/2Y yields & WTI

Usage:
    python scripts/download_market_data.py
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import pandas as pd

ETF_TICKERS = [
    "SPY",  # US Large-Cap Equity
    "QQQ",  # US Tech / Growth Equity
    "IWM",  # US Small-Cap Equity
    "EFA",  # Developed International Equity
    "EEM",  # Emerging Markets Equity
    "TLT",  # 20Y+ US Treasury Bonds
    "IEF",  # 7-10Y US Treasury Bonds
    "LQD",  # Investment-Grade Corporate Credit
    "HYG",  # High-Yield Corporate Credit
    "GLD",  # Gold
    "VNQ",  # US Real Estate (REITs)
    "DBC",  # Broad Commodities
]

FRED_DAILY_SERIES = {
    "VIXCLS": "vix",
    "BAMLH0A0HYM2": "hy_oas",
    "BAMLC0A0CM": "ig_oas",
    "DGS10": "ust_10y",
    "DGS2": "ust_2y",
    "T10Y2Y": "curve_10s2s",
    "DCOILWTICO": "wti_oil",
}


def fetch_yahoo_etf_daily(ticker: str) -> pd.Series:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=25y&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    res = payload["chart"]["result"][0]
    ts = res["timestamp"]
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose")
    if adj is None:
        adj = res["indicators"]["quote"][0]["close"]
    dates = pd.to_datetime(ts, unit="s").normalize()
    s = pd.Series(adj, index=dates, name=ticker, dtype="float64")
    s = s[~s.index.duplicated(keep="last")].dropna()
    return s


def fetch_fred_series(series_id: str, col_name: str, raw_dir: Path) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    dest = raw_dir / f"fred_{series_id.lower()}.csv"
    if not (dest.exists() and dest.stat().st_size > 1000):
        subprocess.run(["curl", "-fLsS", "--retry", "3", "--max-time", "30", "-o", str(dest), url], check=True)
    df = pd.read_csv(dest)
    dcol, vcol = df.columns[0], df.columns[1]
    dates = pd.to_datetime(df[dcol], errors="coerce").dt.normalize()
    vals = pd.to_numeric(df[vcol], errors="coerce")
    s = pd.Series(vals.values, index=dates, name=col_name).dropna()
    s = s[~s.index.duplicated(keep="last")]
    return s


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    print("[1/2] Fetching 12 institutional ETF daily histories...")
    price_cols = {}
    for t in ETF_TICKERS:
        s = fetch_yahoo_etf_daily(t)
        price_cols[t] = s
        print(f"  {t:4s}: {len(s):5,d} trading days ({s.index.min().date()} -> {s.index.max().date()})")
        time.sleep(0.15)

    prices = pd.DataFrame(price_cols).sort_index().dropna(how="any")
    returns = prices.pct_change().dropna(how="any")
    print(f"  -> Aligned multi-asset matrix: {len(returns):,} trading days x {returns.shape[1]} assets ({returns.index.min().date()} -> {returns.index.max().date()})")

    print("\n[2/2] Fetching 7 Federal Reserve FRED daily macro & credit series...")
    fred_cols = {}
    for sid, cname in FRED_DAILY_SERIES.items():
        s = fetch_fred_series(sid, cname, raw_dir)
        fred_cols[cname] = s
        print(f"  {sid:14s} ({cname:11s}): {len(s):5,d} obs ({s.index.min().date()} -> {s.index.max().date()})")

    macro = pd.DataFrame(fred_cols).sort_index().ffill()
    macro_aligned = macro.reindex(returns.index).ffill().bfill()

    prices_out = prices.reset_index().rename(columns={"index": "date"})
    returns_out = returns.reset_index().rename(columns={"index": "date"})
    macro_out = macro_aligned.reset_index().rename(columns={"index": "date"})

    prices_out.to_csv(raw_dir / "market_prices_aligned.csv", index=False)
    returns_out.to_csv(raw_dir / "market_returns_aligned.csv", index=False)
    macro_out.to_csv(raw_dir / "fred_macro_aligned.csv", index=False)

    # Save Parquet via DuckDB (avoids pyarrow dependency)
    import duckdb
    con = duckdb.connect(":memory:")
    con.register("prices_df", prices_out)
    con.register("returns_df", returns_out)
    con.register("macro_df", macro_out)
    con.execute(f"COPY prices_df TO '{(proc_dir / 'market_prices.parquet').as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
    con.execute(f"COPY returns_df TO '{(proc_dir / 'market_returns.parquet').as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
    con.execute(f"COPY macro_df TO '{(proc_dir / 'fred_macro_daily.parquet').as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
    con.close()
    print("\n[done] Saved aligned real multi-asset & FRED Parquet files.")


if __name__ == "__main__":
    main()
