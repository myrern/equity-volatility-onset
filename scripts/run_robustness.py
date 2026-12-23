"""Step 10: robustness checks on the validation years (PLAN.md §8-9). Run: python -m scripts.run_robustness"""
import pandas as pd
from joblib import Parallel, delayed

from src.evaluation import compare, daily_cost
from src.models import LOGISTIC_SPACE, logistic_model
from src.report import load_data, results_table, tuned_model
from src.validation import validation_folds

R_VALUES = (1, 2, 3, 5, 10)
BINS = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 1]

oofs = {}
for step in ("benchmarks", "logistic"):
    saved = pd.read_parquet(f"data/processed/oof_{step}.parquet")
    oofs |= {name: saved.loc[name] for name in saved.index.unique("model")}
oofs["boosting S+V+A"] = pd.read_parquet("data/processed/oof_boosting.parquet")
COMPARISONS = [("S+V+A", "S+V"), ("S+A", "S"), ("S+V+A", "VIX"), ("boosting S+V+A", "S+V+A")]

# 1. the VIX of the previous day
_, X, fwd = load_data(vix_lag=1)
lagged = {name: tuned_model(X, fwd, name, validation_folds(X.index), logistic_model, LOGISTIC_SPACE)[0]
          for name in ("VIX", "S+V", "S+V+A")}
lag_table = results_table(lagged, X["vol_20d"])
lag_compared = pd.DataFrame({f"{a} vs {b}": compare(lagged[a], lagged[b]) for a, b in COMPARISONS if {a, b} <= set(lagged)}).T

# 2. the cost ratio
costs = pd.DataFrame({name: {r: 100 * daily_cost(oof, r).mean() for r in R_VALUES} for name, oof in oofs.items()}).T
jobs = [(a, b, r) for a, b in COMPARISONS for r in R_VALUES]
results = Parallel(n_jobs=-2)(delayed(compare)(oofs[a], oofs[b], r) for a, b, r in jobs)
savings = pd.DataFrame([{"comparison": f"{a} vs {b}", "r": r, **{k: v for k, v in res.items() if k.startswith("cost")}}
                        for (a, b, r), res in zip(jobs, results)])

# 3. calibration
calibration = pd.concat({name: oof.groupby(pd.cut(oof.p, BINS, include_lowest=True), observed=True)
                         .agg(days=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
                         for name, oof in oofs.items() if name in ("VIX", "S+V", "S+V+A")}, names=["model", "p bin"])

for name, frame in {"robustness_vix_lag": lag_table, "robustness_vix_lag_comparisons": lag_compared,
                    "cost_by_r": costs, "calibration": calibration}.items():
    frame.to_csv(f"tables/{name}.csv")
savings.to_csv("tables/cost_savings_by_r.csv", index=False)
print(lag_table.T.astype(float).round(3).to_string(), lag_compared.T.to_string(), costs.round(1).to_string(),
      savings.round(2).to_string(index=False), calibration.round(3).to_string(), sep="\n\n")
