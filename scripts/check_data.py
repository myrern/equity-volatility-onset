"""Step 3: data checks and the daily dataset (rules fixed in advance; no target, feature set or model is computed).

Writes data/processed/daily.parquet (index OHLC and the VIX on the ^GSPC calendar), tables/data_checks.csv,
tables/extreme_days.csv and tables/hl_quality_by_year.csv. Run from the repo root: .venv/bin/python scripts/check_data.py
"""
import sys
from pathlib import Path

sys.path.append(".")
import numpy as np
import pandas as pd

from src.data import load

OUTSIDE_DROP = 0.005          # rule 2: close outside [low, high] by more than 0.5% (log) drops the row
FLAT_MAX, RATIO_LO, RATIO_HI = 0.01, 0.3, 2.0                    # rule 3 flags

checks = {}
idx = load("gspc").sort_index()

# 1. calendar
checks["index rows"] = len(idx)
checks["duplicate dates"] = int(idx.index.duplicated().sum())
checks["non-increasing dates"] = int((np.diff(idx.index.values).astype("int64") <= 0).sum())

# 2. index bars
checks["non-positive prices"] = int((idx[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
checks["high below low"] = int((idx.high < idx.low).sum())
breach = np.maximum(np.log(idx.close / idx.high), np.log(idx.low / idx.close)).clip(lower=0)
checks["close outside range (any)"] = int((breach > 0).sum())
drop = breach > OUTSIDE_DROP
checks["close outside range > 0.5% (dropped)"] = int(drop.sum())
checks["dropped dates"] = ", ".join(d.date().isoformat() for d in idx.index[drop]) or "none"
idx = idx[~drop]

# 3. high-low quality per year
r = np.log(idx.close).diff()
park = np.log(idx.high / idx.low) ** 2 / (4 * np.log(2))
hl = pd.DataFrame({"days": idx.close.groupby(idx.index.year).size(),
                   "flat bars": (idx.high == idx.low).groupby(idx.index.year).mean(),
                   "parkinson / close-to-close": park.groupby(idx.index.year).mean() / (r**2).groupby(idx.index.year).mean()})
hl["flagged"] = (hl["flat bars"] > FLAT_MAX) | (hl["parkinson / close-to-close"] < RATIO_LO) | (hl["parkinson / close-to-close"] > RATIO_HI)
checks["high-low years flagged"] = ", ".join(map(str, hl.index[hl.flagged])) or "none"

# 4. extreme days
ext = r.abs().nlargest(15)
extreme = pd.DataFrame({"log return": r.loc[ext.index], "close": idx.close.loc[ext.index]})
nxt = r.shift(-1)
spike = (r.abs() > 0.04) & ((r + nxt).abs() < 0.25 * r.abs())
checks["spike-reversal days (inspect only)"] = ", ".join(d.date().isoformat() for d in idx.index[spike]) or "none"

# 5. VIX
vix = load("vix")["close"].dropna()
cboe = load("vix_cboe")["close"].dropna()
common = vix.index.intersection(cboe.index)
checks["VIX FRED vs Cboe: common dates"] = len(common)
checks["VIX FRED vs Cboe: differences > 0.01"] = int(((vix.loc[common] - cboe.loc[common]).abs() > 0.01).sum())
extra = vix.index.difference(idx.index)
checks["VIX dates with no index row (not used)"] = len(extra)
checks["VIX dates with no index row: list"] = ", ".join(d.date().isoformat() for d in extra)
idx = idx[idx.index <= vix.index.max()]                  # no filling past FRED's last value
checks["index days after FRED's last VIX (dropped)"] = int((load("gspc").index > vix.index.max()).sum())
on_days = vix.reindex(idx.index)
checks["index days without a FRED VIX (forward-filled)"] = int(on_days.isna().sum())
checks["forward-filled dates"] = ", ".join(d.date().isoformat() for d in on_days.index[on_days.isna()]) or "none"
daily = idx.assign(vix=vix.reindex(vix.index.union(idx.index)).ffill().reindex(idx.index))
checks["daily rows"] = len(daily)
checks["daily first / last"] = f"{daily.index.min().date()} / {daily.index.max().date()}"
checks["daily missing values"] = int(daily.isna().sum().sum())

Path("data/processed").mkdir(parents=True, exist_ok=True)
daily.to_parquet("data/processed/daily.parquet")
Path("tables").mkdir(exist_ok=True)
pd.Series(checks, name="value").rename_axis("check").to_csv("tables/data_checks.csv")
extreme.to_csv("tables/extreme_days.csv")
hl.to_csv("tables/hl_quality_by_year.csv")

pd.set_option("display.width", 200, "display.max_colwidth", 400)
print(pd.Series(checks).to_string())
print("\nLargest absolute daily returns:\n", extreme.round(4).to_string())
print("\nHigh-low quality by year:\n", hl.round(3).to_string())
