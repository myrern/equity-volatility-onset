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
from src.models import boosting_model, logistic_model
from src.report import (
    BOOSTING,
    DAILY,
    comparison_table,
    cost_table,
    load_data,
    load_predictions,
    pr_auc_by_year,
    results_table,
    save_predictions,
    tune,
)
from src.validation import validation_folds, year_fold

DATA_SHA256 = "4a63a34bec83578d53db2ff5b20f5cba61628949de7f52bd44cb367bdb9e9be4"
RESULT = Path("tables/test_models.csv")
TEST_YEARS, REHEARSAL_YEARS = range(2020, 2027), range(2013, 2020)

# The grids as the edge rule left them after validation
STANDARD, SHRUNK = {"C": [0.01, 0.1, 1, 10, 100]}, {"C": [0.001, 0.01, 0.1, 1, 10]}
LOCKED_LOGISTIC = {"persistence": STANDARD, "VIX": STANDARD, "S": STANDARD, "S+A": STANDARD, "S+V": STANDARD,
                   "S+V+A": SHRUNK}
LOCKED_BOOSTING = {"max_depth": [2, 3, 4], "max_iter": [25, 50, 100, 200, 400], "min_samples_leaf": [400, 200, 50]}


def run_logistic(X, fwd, folds, names):
    return {name: tune(X, fwd, name, folds, logistic_model, LOCKED_LOGISTIC[name])[0] for name in names}


def run_all(folds):
    """Out-of-fold predictions of every model in the locked design."""
    daily, X, fwd = load_data()
    oofs = run_logistic(X, fwd, folds, LOCKED_LOGISTIC)
    oofs["LHAR"] = lhar_walk_forward(daily, fwd, folds, template=oofs["VIX"])
    oofs[BOOSTING], _ = tune(X, fwd, "S+V+A", folds, boosting_model, LOCKED_BOOSTING)
    return oofs


def result_tables(oofs, folds):
    """{file name: table} for the whole test report."""
    _, X, fwd = load_data()
    _, X_lagged, _ = load_data(vix_lag=1)
    lagged = run_logistic(X_lagged, fwd, folds, ("VIX", "S+V", "S+V+A"))
    vol20 = X["vol_20d"]
    counts = oofs["VIX"].groupby("year").agg(calm_days=("y", "size"), onset_days=("y", "sum"), base_rate=("y", "mean"))
    episodes = {(name, share): episode_table(oof, vol20, top_alerts(oof, share))
                for name, oof in oofs.items() for share in ALERT_SHARES}
    return {
        "test_by_year": counts.join(pr_auc_by_year(oofs)),
        "test_comparisons": comparison_table(oofs),
        "test_comparisons_vix_lag": comparison_table(lagged),
        "test_cost_by_r": cost_table(oofs),
        "test_episodes": pd.concat(episodes, names=["model", "alert share"]),
        "test_models": results_table(oofs, vol20),                      # saved last: its file blocks a second run
    }


def rehearse(index):
    """Run everything on validation years and compare with the predictions saved in steps 7 to 9."""
    folds = [fold for fold in validation_folds(index) if fold.year in REHEARSAL_YEARS]
    oofs = run_all(folds)
    columns = ["y", "p", "c_calm"]
    for name, saved in load_predictions("benchmarks", "logistic", "boosting").items():
        saved = saved[saved.year.isin(REHEARSAL_YEARS)]
        if not (oofs[name].index.equals(saved.index) and np.allclose(oofs[name][columns], saved[columns], rtol=1e-9)):
            sys.exit(f"Rehearsal failed: {name} does not reproduce the saved predictions.")
        print(f"{name:16s} reproduces the saved predictions")
    print("tables built:", ", ".join(result_tables(oofs, folds)))


def run_test(index):
    if "**Status: FINAL" not in Path("PLAN.md").read_text():
        sys.exit("PLAN.md is not FINAL.")
    if RESULT.exists():
        sys.exit("The test period has already been run.")
    folds = [year_fold(index, year) for year in TEST_YEARS]
    oofs = run_all(folds)
    save_predictions(oofs, "test")
    for name, table in result_tables(oofs, folds).items():
        table.to_csv(f"tables/{name}.csv")
        print(f"\n{name}\n{table.to_string()}")


if __name__ == "__main__":
    modes = {"--rehearse": rehearse, "--confirm": run_test}
    if len(sys.argv) != 2 or sys.argv[1] not in modes:
        sys.exit(__doc__)
    if hashlib.sha256(Path(DAILY).read_bytes()).hexdigest() != DATA_SHA256:
        sys.exit("The data differs from the pinned file.")
    modes[sys.argv[1]](pd.read_parquet(DAILY).index)
