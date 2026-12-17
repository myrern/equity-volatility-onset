"""Step 4: target and episodes, descriptive only (no features, models or benchmarks).

Validation years (1998-2019) are reported per year with an episode list. The test period (2020 onward) is reported as
pooled counts only, which is all the PLAN §3 gate needs. Run: .venv/bin/python scripts/describe_target.py
"""
import sys
from pathlib import Path

sys.path.append(".")
import numpy as np
import pandas as pd

from src.target import H, cutoffs, episode_starts, forward_vol, onset_labels, realized_vol, train_rows_for_year

VALIDATION, TEST_FROM = range(1998, 2020), 2020
daily = pd.read_parquet("data/processed/daily.parquet")
close = daily["close"]
vol20, fwd = realized_vol(close), forward_vol(close, H)
last_year = int(daily.index.year.max())

rows, episodes, test = [], [], {"trading days": 0, "calm days": 0, "labelled calm days": 0, "onset days": 0, "episodes": 0}
for year in range(VALIDATION.start, last_year + 1):
    c_calm, c_high = cutoffs(vol20, fwd, train_rows_for_year(daily.index, year))
    in_year = daily.index.year == year
    y = onset_labels(vol20, fwd, c_calm, c_high)
    starts = episode_starts(vol20, c_calm) & in_year
    labelled = y[in_year].dropna()
    calm_days = int((vol20[in_year] < c_calm).sum())
    if year >= TEST_FROM:                                   # pooled counts only
        test["trading days"] += int(in_year.sum()); test["calm days"] += calm_days
        test["labelled calm days"] += len(labelled); test["onset days"] += int(labelled.sum())
        test["episodes"] += int(starts.sum())
        continue
    for e in daily.index[starts]:
        pos = daily.index.get_loc(e)
        before = y.iloc[pos - H:pos]
        episodes.append({"start": e.date().isoformat(), "year": year, "vol20 at start": vol20.iloc[pos],
                         "c_calm": c_calm, "onset day in the 10 days before": bool((before == 1).any())})
    rows.append({"year": year, "c_calm": c_calm, "c_high": c_high, "trading days": int(in_year.sum()),
                 "calm share": calm_days / in_year.sum(), "labelled calm days": len(labelled),
                 "onset days": int(labelled.sum()), "base rate": labelled.mean(), "episodes": int(starts.sum()),
                 "scored (>= 10 onset days)": bool(labelled.sum() >= 10)})

by_year = pd.DataFrame(rows).set_index("year")
eps = pd.DataFrame(episodes)
val = {"trading days": int(by_year["trading days"].sum()), "calm days": int((by_year["calm share"] * by_year["trading days"]).round().sum()),
       "labelled calm days": int(by_year["labelled calm days"].sum()), "onset days": int(by_year["onset days"].sum()),
       "episodes": int(by_year["episodes"].sum())}
summary = pd.DataFrame({"validation 1998-2019": val, f"test {TEST_FROM}-{last_year} (pooled)": test}).T
summary["calm share"] = summary["calm days"] / summary["trading days"]
summary["base rate"] = summary["onset days"] / summary["labelled calm days"]
summary["scored years"] = [int(by_year["scored (>= 10 onset days)"].sum()), np.nan]
gate = {"base rate within 3-15% (validation)": bool(0.03 <= summary.iloc[0]["base rate"] <= 0.15),
        "base rate within 3-15% (test)": bool(0.03 <= summary.iloc[1]["base rate"] <= 0.15),
        ">= 15 episodes in validation": bool(val["episodes"] >= 15), ">= 4 episodes in test": bool(test["episodes"] >= 4)}

Path("tables").mkdir(exist_ok=True)
by_year.to_csv("tables/target_by_year.csv")
eps.to_csv("tables/episodes_validation.csv", index=False)
summary.to_csv("tables/target_summary.csv")
pd.set_option("display.width", 200)
print(by_year.round(3).to_string(), "\n")
print(eps.round(3).to_string(index=False), "\n")
print(summary.round(3).to_string(), "\n")
print("episodes preceded by an onset-labelled calm day:", f"{eps['onset day in the 10 days before'].mean():.0%}")
print("gate:", gate)
