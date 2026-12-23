"""Step 4: target and episodes, descriptive only (no features, models or benchmarks). Run: python -m scripts.describe_target

Validation years are reported one by one with an episode list; the test period only as pooled counts, which is all the
gate in PLAN.md §3 needs.
"""
import pandas as pd

from src.target import H, MIN_ONSETS, cutoffs, episode_starts, forward_vol, onset_labels, realized_vol
from src.validation import VALIDATION, validation_folds, year_fold

daily = pd.read_parquet("data/processed/daily.parquet")
index, vol20, fwd = daily.index, realized_vol(daily.close), forward_vol(daily.close)


def describe(fold):
    """One row of counts for a year, and its episodes."""
    year, train_rows, val_rows = fold
    c_calm, c_high = cutoffs(vol20, fwd, train_rows)
    y = onset_labels(vol20, fwd, c_calm, c_high)
    labels, in_year = y.iloc[val_rows].dropna(), index.year == year
    starts = index[episode_starts(vol20, c_calm) & in_year]
    row = {"year": year, "c_calm": c_calm, "c_high": c_high, "trading days": in_year.sum(),
           "calm days": (vol20[in_year] < c_calm).sum(), "labelled calm days": len(labels), "onset days": int(labels.sum()),
           "base rate": labels.mean(), "episodes": len(starts), "scored": labels.sum() >= MIN_ONSETS}
    episodes = [{"start": e.date(), "vol20 at start": vol20[e], "c_calm": c_calm,
                 "onset day in the 10 days before": (y[:e].iloc[-H - 1:-1] == 1).any()} for e in starts]
    return row, episodes


def pool(rows):
    total = rows[["trading days", "calm days", "labelled calm days", "onset days", "episodes"]].sum()
    total["calm share"] = total["calm days"] / total["trading days"]
    total["base rate"] = total["onset days"] / total["labelled calm days"]
    return total


rows, episodes = zip(*[describe(fold) for fold in validation_folds(index)])
by_year = pd.DataFrame(rows).set_index("year")
episodes = pd.DataFrame([e for year in episodes for e in year])
test = pd.DataFrame([describe(year_fold(index, y))[0] for y in range(VALIDATION.stop, index.year.max() + 1)])
summary = pd.DataFrame({"validation": pool(by_year), "test (pooled counts only)": pool(test)}).T

by_year.to_csv("tables/target_by_year.csv")
episodes.to_csv("tables/episodes_validation.csv", index=False)
summary.to_csv("tables/target_summary.csv")
print(by_year.round(3).to_string(), episodes.round(3).to_string(index=False), summary.round(3).to_string(), sep="\n\n")
print("\nscored validation years:", by_year.scored.sum())
print("gate passed:", bool(summary["base rate"].between(0.03, 0.15).all() and summary["episodes"].ge([15, 4]).all()))
