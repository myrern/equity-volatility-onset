"""Step 3: data checks and the daily dataset. The rules were fixed before the data was inspected, and nothing here
looks at the target, the feature sets or a model. Run: python -m scripts.check_data

Writes data/processed/daily.parquet (index OHLC and the VIX on the index's trading days) and three tables.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load
from src.report import DAILY

MAX_BREACH = 0.005                      # a close more than 0.5% outside the day's high-low range drops the day
MAX_FLAT_SHARE = 0.01                   # a year is flagged if more days than this have high = low ...
RANGE_RATIO = (0.3, 2.0)                # ... or if range-based / close-to-close variance is outside these limits


def dates(index):
    return ", ".join(day.date().isoformat() for day in index) or "none"


def check_prices(prices):
    """Calendar and bar checks. Returns the prices without bad days, and the check results."""
    positions = prices.index.to_numpy()
    breach = np.maximum(np.log(prices.close / prices.high), np.log(prices.low / prices.close)).clip(lower=0)
    bad = breach > MAX_BREACH
    return prices[~bad], {
        "index rows": len(prices),
        "duplicate dates": prices.index.duplicated().sum(),
        "non-increasing dates": (positions[1:] <= positions[:-1]).sum(),
        "non-positive prices": (prices <= 0).any(axis=1).sum(),
        "high below low": (prices.high < prices.low).sum(),
        "close outside range (any)": (breach > 0).sum(),
        "close outside range > 0.5% (dropped)": bad.sum(),
        "dropped dates": dates(prices.index[bad]),
    }


def range_quality(prices):
    """Per year: is the high-low range usable as a volatility measure?"""
    year = prices.index.year
    range_var = np.log(prices.high / prices.low) ** 2 / (4 * np.log(2))
    squared_return = np.log(prices.close).diff() ** 2
    table = pd.DataFrame({
        "days": prices.groupby(year).size(),
        "flat bars": (prices.high == prices.low).groupby(year).mean(),
        "parkinson / close-to-close": range_var.groupby(year).mean() / squared_return.groupby(year).mean(),
    })
    table["flagged"] = ((table["flat bars"] > MAX_FLAT_SHARE)
                        | ~table["parkinson / close-to-close"].between(*RANGE_RATIO))
    return table


def extreme_days(prices):
    """The 15 largest moves, and big moves that mostly reversed the next day (checked by hand for bad quotes)."""
    r = np.log(prices.close).diff()
    largest = r.abs().nlargest(15).index
    reversed_next_day = (r.abs() > 0.04) & ((r + r.shift(-1)).abs() < 0.25 * r.abs())
    return pd.DataFrame({"log return": r[largest], "close": prices.close[largest]}), prices.index[reversed_next_day]


def add_vix(prices, vix, vix_cboe):
    """Join the VIX, filling gaps only with earlier values. Days after the last VIX value are dropped, not filled."""
    common = vix.index.intersection(vix_cboe.index)
    extra = vix.index.difference(prices.index)
    kept = prices[prices.index <= vix.index.max()]
    filled = kept.index.difference(vix.index)
    daily = kept.assign(vix=vix.reindex(vix.index.union(kept.index)).ffill().reindex(kept.index))
    return daily, {
        "VIX FRED vs Cboe: common dates": len(common),
        "VIX FRED vs Cboe: differences > 0.01": ((vix[common] - vix_cboe[common]).abs() > 0.01).sum(),
        "VIX dates with no index row (not used)": len(extra),
        "VIX dates with no index row: list": dates(extra),
        "index days after FRED's last VIX (dropped)": len(prices) - len(kept),
        "index days without a FRED VIX (forward-filled)": len(filled),
        "forward-filled dates": dates(filled),
        "daily rows": len(daily),
        "daily first / last": f"{daily.index.min().date()} / {daily.index.max().date()}",
        "daily missing values": daily.isna().sum().sum(),
    }


prices, price_checks = check_prices(load("gspc").sort_index())
quality = range_quality(prices)
extreme, reversals = extreme_days(prices)
daily, vix_checks = add_vix(prices, load("vix")["close"], load("vix_cboe")["close"])
checks = pd.Series({
    **price_checks,
    "high-low years flagged": ", ".join(map(str, quality.index[quality.flagged])) or "none",
    "spike-reversal days (inspect only)": dates(reversals),
    **vix_checks,
}, name="value")

Path(DAILY).parent.mkdir(parents=True, exist_ok=True)
daily.to_parquet(DAILY)
checks.rename_axis("check").to_csv("tables/data_checks.csv")
extreme.to_csv("tables/extreme_days.csv")
quality.to_csv("tables/hl_quality_by_year.csv")
print(checks.to_string(), extreme.round(4).to_string(), quality.round(3).to_string(), sep="\n\n")
