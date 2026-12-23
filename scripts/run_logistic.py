"""Step 8: the four logistic models and the main comparison on the validation years.
Run: python -m scripts.run_logistic"""
import pandas as pd

from src.features import FEATURE_SETS
from src.models import LOGISTIC_SPACE, logistic_model
from src.report import (
    comparison_table,
    load_data,
    load_predictions,
    pr_auc_by_year,
    results_table,
    save_predictions,
    show,
    tune_with_edge_rule,
)
from src.validation import validation_folds, walk_forward

FULL_MODEL = "S+V+A"


def coefficients(X, fwd, columns, folds, chosen):
    """Standardised coefficients of the model fitted in each fold, one row per year."""
    rows = {}
    for fold in folds:
        model = logistic_model(columns, **chosen[fold.year])
        walk_forward(X, fwd, columns, lambda _: model, [fold])             # fits `model` on the fold's training rows
        names = model[0].get_feature_names_out()                           # e.g. "log__vix", "remainder__ret_1d"
        rows[fold.year] = {name.split("__")[1]: value for name, value in zip(names, model[-1].coef_[0], strict=True)}
    return pd.DataFrame(rows).T[columns].rename_axis("year")


daily, X, fwd = load_data()
folds = validation_folds(daily.index)

oofs, chosen = {}, {}
for name in ("S", "S+A", "S+V", FULL_MODEL):
    oofs[name], chosen[name] = tune_with_edge_rule(X, fwd, name, folds, logistic_model, LOGISTIC_SPACE)
save_predictions(oofs, "logistic")

with_vix = {"VIX": load_predictions("benchmarks")["VIX"], **oofs}
table = results_table(oofs, X["vol_20d"])
by_year = pr_auc_by_year(with_vix)
compared = comparison_table(with_vix)
coef = coefficients(X, fwd, FEATURE_SETS[FULL_MODEL], folds, chosen[FULL_MODEL])

table.to_csv("tables/logistic.csv")
by_year.to_csv("tables/logistic_by_year.csv")
compared.to_csv("tables/logistic_comparisons.csv")
coef.to_csv("tables/logistic_coefficients.csv")
show(table.T, by_year, compared.T, coef.agg(["mean", "min", "max"]).T)
