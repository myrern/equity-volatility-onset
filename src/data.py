"""Data pull (PLAN.md section 2, BUILD_LOG step 2). Every series is public: Yahoo Finance, FRED and Cboe.

Run `python -m src.data` to download every raw file to data/raw/, write data/manifest.json (pull date, rows, first and
last date and sha256 of each file) and tables/data_coverage.csv. Nothing here looks at the target or at any result.
"""
import hashlib
import json
from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

START = "1990-01-01"
RAW_DIR = Path("data/raw")
MANIFEST = Path("data/manifest.json")
EVENTS = Path("data/events.csv")

INDEX = {"gspc": "^GSPC"}                                   # S&P 500 price index, OHLC as published
ETFS = {"spy": "SPY", **{t.lower(): t for t in ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]}}
FRED = {"vix": "VIXCLS", "vix3m": "VXVCLS"}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
CBOE = {"vix9d": "VIX9D", "vix_cboe": "VIX"}                 # VIX from Cboe only to cross-check the FRED series
CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"


def pull_yahoo(ticker: str, adjusted: bool) -> pd.DataFrame:
    """Daily OHLC from Yahoo. adjusted=True adjusts all four prices for dividends and splits (used for the ETFs);
    the index has no dividends, so it is kept as published."""
    df = yf.download(ticker, start=START, progress=False, auto_adjust=adjusted)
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


def download_raw() -> dict:
    """Download every series, save it under data/raw/ and return the manifest entries."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    entries = {}

    def save(name, frame, source, code):
        path = RAW_DIR / f"{name}.parquet"
        frame.to_parquet(path)
        entries[name] = {"source": source, "code": code, "file": str(path), "rows": int(len(frame)),
                         "first": str(frame.index.min().date()), "last": str(frame.index.max().date()),
                         "sha256": sha256(path)}

    for name, ticker in INDEX.items():
        save(name, pull_yahoo(ticker, adjusted=False), "Yahoo Finance", ticker)
    for name, ticker in ETFS.items():
        save(name, pull_yahoo(ticker, adjusted=True), "Yahoo Finance (adjusted)", ticker)
    for name, series_id in FRED.items():
        save(name, pull_fred(series_id).to_frame(), "FRED", series_id)
    for name, symbol in CBOE.items():
        save(name, pull_cboe(symbol).to_frame(), "Cboe", symbol)
    ev = pd.read_csv(EVENTS, parse_dates=["date"])
    entries["events"] = {"source": "Fed and BLS release calendars", "code": "fomc, cpi, payrolls", "file": str(EVENTS),
                         "rows": int(len(ev)), "first": str(ev.date.min().date()), "last": str(ev.date.max().date()),
                         "sha256": sha256(EVENTS)}
    return entries


def load(name: str) -> pd.DataFrame:
    """One cached raw file."""
    return pd.read_parquet(RAW_DIR / f"{name}.parquet")


def main() -> None:
    entries = download_raw()
    MANIFEST.write_text(json.dumps({"pulled": date.today().isoformat(), "files": entries}, indent=1))
    coverage = pd.DataFrame(entries).T[["source", "code", "rows", "first", "last"]]
    Path("tables").mkdir(exist_ok=True)
    coverage.to_csv("tables/data_coverage.csv")
    print(coverage.to_string())


if __name__ == "__main__":
    main()
