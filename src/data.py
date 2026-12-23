"""Data pull (PLAN.md section 2). Every series is public: Yahoo Finance, FRED and Cboe.

`python -m src.data` downloads every series to data/raw/ and writes data/manifest.json (pull date, rows, dates and sha256
of each file) and tables/data_coverage.csv. Existing raw files are kept unless --refresh is given, because a new pull can
differ from the one the results were computed on.
"""
import hashlib
import json
import sys
from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

START = "1990-01-01"
RAW_DIR = Path("data/raw")
MANIFEST = Path("data/manifest.json")

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"


def pull_yahoo(ticker: str) -> pd.DataFrame:
    """Daily OHLC from Yahoo, as published (^GSPC is a price index, so there is nothing to adjust)."""
    df = yf.download(ticker, start=START, progress=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"Yahoo returned no data for {ticker}")
    df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    df.index = pd.to_datetime(df.index).rename("date")
    return df


def pull_fred(series_id: str) -> pd.Series:
    """One FRED series from the public CSV endpoint (no API key); FRED marks missing values with '.'."""
    resp = requests.get(FRED_URL, params={"id": series_id, "cosd": START}, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text), index_col=0, parse_dates=True, na_values=".")
    s = df.iloc[:, 0].astype(float).dropna()
    s.index = s.index.rename("date")
    return s.rename("close")


def pull_cboe(symbol: str) -> pd.Series:
    """Daily close of a Cboe volatility index from Cboe's public history file."""
    resp = requests.get(CBOE_URL.format(symbol), timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    s = pd.Series(df["CLOSE"].astype(float).values, index=pd.to_datetime(df["DATE"], format="%m/%d/%Y").rename("date"))
    return s[s.index >= START].dropna().rename("close")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


SERIES = {                                                   # name: (source, code, pull function)
    "gspc": ("Yahoo Finance", "^GSPC", pull_yahoo),
    "vix": ("FRED", "VIXCLS", pull_fred),
    "vix_cboe": ("Cboe", "VIX", pull_cboe),                  # only to cross-check FRED
}


def download_raw() -> dict:
    """Download every series to data/raw/ and return the manifest entries."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    entries = {}
    for name, (source, code, pull) in SERIES.items():
        path, data = RAW_DIR / f"{name}.parquet", pull(code)
        pd.DataFrame(data).to_parquet(path)
        entries[name] = {"source": source, "code": code, "file": str(path), "rows": len(data),
                         "first": str(data.index.min().date()), "last": str(data.index.max().date()),
                         "sha256": sha256(path)}
    return entries


def load(name: str) -> pd.DataFrame:
    """One cached raw file."""
    return pd.read_parquet(RAW_DIR / f"{name}.parquet")


def main() -> None:
    if any(RAW_DIR.glob("*.parquet")) and "--refresh" not in sys.argv:
        sys.exit("data/raw/ already holds a pull. Use --refresh to replace it.")
    entries = download_raw()
    MANIFEST.write_text(json.dumps({"pulled": date.today().isoformat(), "files": entries}, indent=1))
    coverage = pd.DataFrame(entries).T[["source", "code", "rows", "first", "last"]]
    Path("tables").mkdir(exist_ok=True)
    coverage.to_csv("tables/data_coverage.csv")
    print(coverage.to_string())


if __name__ == "__main__":
    main()
