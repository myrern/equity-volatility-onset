"""Steps 11-12: the single run on the test period with the locked design (PLAN.md, "Locked design").

python -m scripts.run_test --rehearse   same code on validation years 2013-2019; must reproduce the saved predictions
python -m scripts.run_test --confirm    the test period, once
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import lhar_walk_forward
from src.episodes import ALERT_SHARES, episode_table, top_alerts
from src.evaluation import compare, daily_cost, yearly_pr_auc
from src.models import boosting_model, logistic_model
from src.report import load_data, parallel_walk_forward, results_table
from src.validation import validation_folds, year_fold

DATA_SHA256 = "4a63a34bec83578d53db2ff5b20f5cba61628949de7f52bd44cb367bdb9e9be4"
RESULT = Path("tables/test_models.csv")
TEST_YEARS, REHEARSAL_YEARS = range(2020, 2027), range(2013, 2020)

STANDARD, SHRUNK = {"C": [0.01, 0.1, 1, 10, 100]}, {"C": [0.001, 0.01, 0.1, 1, 10]}
LOCKED_LOGISTIC = {"persistence": STANDARD, "VIX": STANDARD, "S": STANDARD, "S+A": STANDARD, "S+V": STANDARD, "S+V+A": SHRUNK}
LOCKED_BOOSTING = {"max_depth": [2, 3, 4], "max_iter": [25, 50, 100, 200, 400], "min_samples_leaf": [400, 200, 50]}
COMPARISONS = [("S+V+A", "S+V"), ("S+A", "S"), ("S+V+A", "VIX"), ("boosting S+V+A", "S+V+A")]
R_VALUES = (1, 2, 3, 5, 10)


def run_logistic(X, fwd, folds, names):
    return {name: parallel_walk_forward(X, fwd, name, folds, logistic_model, LOCKED_LOGISTIC[name])[0] for name in names}


def run_all(folds):
    """Out-of-fold predictions of every model in the locked design."""
    daily, X, fwd = load_data()
    oofs = run_logistic(X, fwd, folds, LOCKED_LOGISTIC)
    oofs["LHAR"] = lhar_walk_forward(daily, fwd, folds, template=oofs["VIX"])
    oofs["boosting S+V+A"], _ = parallel_walk_forward(X, fwd, "S+V+A", folds, boosting_model, LOCKED_BOOSTING)
    return oofs


def compare_all(oofs):
    return pd.DataFrame({f"{a} vs {b}": compare(oofs[a], oofs[b]) for a, b in COMPARISONS if {a, b} <= set(oofs)}).T


def result_tables(oofs, folds):
    """Every table of the test report."""
    _, X, fwd = load_data()
    _, X_lag, _ = load_data(vix_lag=1)
    lagged = run_logistic(X_lag, fwd, folds, ("VIX", "S+V", "S+V+A"))
    vol20, days = X["vol_20d"], oofs["VIX"]
    by_year = pd.DataFrame({name: yearly_pr_auc(oof) for name, oof in oofs.items()})
    counts = days.groupby("year").agg(calm_days=("y", "size"), onset_days=("y", "sum"), base_rate=("y", "mean"))
    costs = pd.DataFrame({name: {r: 100 * daily_cost(oof, r).mean() for r in R_VALUES} for name, oof in oofs.items()}).T
    episodes = pd.concat({(name, share): episode_table(oof, vol20, top_alerts(oof, share))
                          for name, oof in oofs.items() for share in ALERT_SHARES}, names=["model", "alert share"])
    return {"test_by_year": counts.join(by_year), "test_comparisons": compare_all(oofs),
            "test_comparisons_vix_lag": compare_all(lagged), "test_cost_by_r": costs, "test_episodes": episodes,
            "test_models": results_table(oofs, vol20)}


def rehearse(index):
    folds = [fold for fold in validation_folds(index) if fold[0] in REHEARSAL_YEARS]
    oofs = run_all(folds)
    for file in ("benchmarks", "logistic"):
        saved = pd.read_parquet(f"data/processed/oof_{file}.parquet")
        for name in saved.index.unique("model"):
            check(name, oofs[name], saved.loc[name])
    check("boosting S+V+A", oofs["boosting S+V+A"], pd.read_parquet("data/processed/oof_boosting.parquet"))
    print("result tables built:", {name: table.shape for name, table in result_tables(oofs, folds).items()})


def check(name, oof, saved):
    saved = saved[saved.year.isin(REHEARSAL_YEARS)]
    same = oof.index.equals(saved.index) and np.allclose(oof[["y", "p", "c_calm"]], saved[["y", "p", "c_calm"]], rtol=1e-9)
    print(f"{name:16s} reproduces the saved predictions: {same}")
    if not same:
        sys.exit("Rehearsal failed.")


def refuse_unless_ready():
    if "**Status: FINAL" not in Path("PLAN.md").read_text():
        sys.exit("PLAN.md is not FINAL.")
    if RESULT.exists():
        sys.exit("The test period has already been run.")


def run_test(index):
    folds = [year_fold(index, year) for year in TEST_YEARS]
    oofs = run_all(folds)
    pd.concat(oofs, names=["model"]).to_parquet("data/processed/oof_test.parquet")
    for name, table in result_tables(oofs, folds).items():
        table.to_csv(f"tables/{name}.csv")
        print(f"\n{name}\n{(table.T if name == 'test_models' else table).to_string()}")


if __name__ == "__main__":
    data = Path("data/processed/daily.parquet")
    if hashlib.sha256(data.read_bytes()).hexdigest() != DATA_SHA256:
        sys.exit("The data differs from the pinned file.")
    trading_days = pd.read_parquet(data).index
    if sys.argv[1:] == ["--rehearse"]:
        rehearse(trading_days)
    elif sys.argv[1:] == ["--confirm"]:
        refuse_unless_ready()
        run_test(trading_days)
    else:
        sys.exit(__doc__)
