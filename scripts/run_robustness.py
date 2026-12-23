"""Step 10: robustness checks on the validation years (PLAN.md §8-9). Run: python -m scripts.run_robustness"""
import pandas as pd
from joblib import Parallel, delayed

from src.evaluation import compare
from src.models import LOGISTIC_SPACE, logistic_model
from src.report import (
    COMPARISONS,
    COST_RATIOS,
    comparison_table,
    cost_table,
    load_data,
    load_predictions,
    results_table,
    show,
    tune_with_edge_rule,
)
from src.validation import validation_folds

PROBABILITY_BINS = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 1]


def previous_day_vix():
    """The models that use the VIX, retuned with the VIX of the day before."""
    _, X, fwd = load_data(vix_lag=1)
    folds = validation_folds(X.index)
    oofs = {name: tune_with_edge_rule(X, fwd, name, folds, logistic_model, LOGISTIC_SPACE)[0]
            for name in ("VIX", "S+V", "S+V+A")}
    return results_table(oofs, X["vol_20d"]), comparison_table(oofs)


def cost_savings(oofs):
    """The cost saving of every planned comparison, with its interval, at every cost ratio."""
    jobs = [(a, b, r) for a, b in COMPARISONS for r in COST_RATIOS]
    results = Parallel(n_jobs=-2)(delayed(compare)(oofs[a], oofs[b], r) for a, b, r in jobs)
    return pd.DataFrame([{"comparison": f"{a} vs {b}", "r": r,
                          **{key: result[key] for key in ("cost saving", "cost 2.5%", "cost 97.5%")}}
                         for (a, b, r), result in zip(jobs, results, strict=True)])


def calibration(oof):
    """Mean predicted probability against the actual onset rate, per bin of predicted probability."""
    bins = pd.cut(oof.p, PROBABILITY_BINS, include_lowest=True)
    return oof.groupby(bins, observed=True).agg(days=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))


oofs = load_predictions("benchmarks", "logistic", "boosting")
lag_table, lag_compared = previous_day_vix()
costs, savings = cost_table(oofs), cost_savings(oofs)
calibrated = pd.concat({name: calibration(oofs[name]) for name in ("VIX", "S+V", "S+V+A")}, names=["model", "p bin"])

lag_table.to_csv("tables/robustness_vix_lag.csv")
lag_compared.to_csv("tables/robustness_vix_lag_comparisons.csv")
costs.to_csv("tables/cost_by_r.csv")
savings.to_csv("tables/cost_savings_by_r.csv", index=False)
calibrated.to_csv("tables/calibration.csv")
show(lag_table.T, lag_compared.T, costs, savings, calibrated)
