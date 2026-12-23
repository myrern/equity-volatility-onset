"""Step 8: the logistic ladder and the headline comparison on the validation years. Run: python -m scripts.run_logistic"""
import pandas as pd
from joblib import Parallel, delayed

from src.evaluation import compare, yearly_pr_auc
from src.features import FEATURE_SETS
from src.models import logistic_model
from src.report import load_data, results_table, tuned_logistic
from src.validation import validation_folds, walk_forward

COMPARISONS = [("S+V+A", "S+V"), ("S+A", "S"), ("S+V+A", "VIX")]          # the first is the headline (amendment 3)


def coefficients(X, fwd, feature_set, folds, C_by_year):
    """Standardised coefficients of each fold's final model, one row per year."""
    columns, rows = FEATURE_SETS[feature_set], {}
    for fold in folds:
        fitted = []

        def make_model(cols):
            fitted.append(logistic_model(cols, C=C_by_year[fold[0]]))
            return fitted[0]

        walk_forward(X, fwd, columns, make_model, [fold])
        logs, _, logistic = fitted[0].named_steps.values()
        names = [name.split("__")[1] for name in logs.get_feature_names_out()]
        rows[fold[0]] = dict(zip(names, logistic.coef_[0]))
    return pd.DataFrame(rows).T[columns]


daily, X, fwd = load_data()
folds = validation_folds(daily.index)
benchmarks = pd.read_parquet("data/processed/oof_benchmarks.parquet")
oofs, C_by_year = {"VIX": benchmarks.loc["VIX"]}, {}
LADDER = ("S", "S+A", "S+V", "S+V+A")
for name, result in zip(LADDER, Parallel(n_jobs=4)(delayed(tuned_logistic)(X, fwd, name, folds) for name in LADDER)):
    oofs[name], C_by_year[name] = result
    print(name, "C by year:", C_by_year[name])

table = results_table(oofs, X["vol_20d"]).drop(index="VIX")
by_year = pd.DataFrame({name: yearly_pr_auc(oof) for name, oof in oofs.items()})
compared = pd.DataFrame({f"{a} vs {b}": compare(oofs[a], oofs[b]) for a, b in COMPARISONS}).T
coef = coefficients(X, fwd, "S+V+A", folds, C_by_year["S+V+A"])

table.to_csv("tables/logistic.csv")
by_year.to_csv("tables/logistic_by_year.csv", index_label="year")
compared.to_csv("tables/logistic_comparisons.csv")
coef.to_csv("tables/logistic_coefficients.csv", index_label="year")
del oofs["VIX"]
pd.concat(oofs, names=["model"]).to_parquet("data/processed/oof_logistic.parquet")
share_positive = (coef > 0).mean().rename("share of folds > 0")
print(table.T.astype(float).round(3).to_string(), by_year.round(3).to_string(), compared.T.to_string(),
      coef.describe().T[["mean", "min", "max"]].join(share_positive).round(2).to_string(), sep="\n\n")
