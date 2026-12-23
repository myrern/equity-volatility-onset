"""Step 9: gradient boosting against the logistic on the same features, validation years.
Run: python -m scripts.run_boosting"""
import pandas as pd

from src.models import BOOSTING_SPACE, boosting_model
from src.report import (
                        BOOSTING,
                        comparison_table,
                        load_data,
                        load_predictions,
                        pr_auc_by_year,
                        results_table,
                        save_predictions,
                        show,
                        tune_with_edge_rule,
)
from src.validation import validation_folds

_, X, fwd = load_data()
boosting, chosen = tune_with_edge_rule(X, fwd, "S+V+A", validation_folds(X.index), boosting_model, BOOSTING_SPACE)
save_predictions({BOOSTING: boosting}, "boosting")

oofs = {BOOSTING: boosting, "S+V+A": load_predictions("logistic")["S+V+A"]}
table, by_year, compared = results_table(oofs, X["vol_20d"]), pr_auc_by_year(oofs), comparison_table(oofs)
settings = pd.DataFrame(chosen).T.rename_axis("year")

table.to_csv("tables/boosting.csv")
by_year.to_csv("tables/boosting_by_year.csv")
compared.to_csv("tables/boosting_comparison.csv")
settings.to_csv("tables/boosting_settings.csv")
show(settings, table.T, by_year, compared.T)
