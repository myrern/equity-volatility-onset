"""Step 9: gradient boosting against the logistic on the same features, validation years. Run: python -m scripts.run_boosting"""
import pandas as pd

from src.evaluation import compare, yearly_pr_auc
from src.models import BOOSTING_SPACE, boosting_model
from src.report import load_data, results_table, tuned_model
from src.validation import validation_folds

_, X, fwd = load_data()
logistic = pd.read_parquet("data/processed/oof_logistic.parquet").loc["S+V+A"]
boosting, chosen = tuned_model(X, fwd, "S+V+A", validation_folds(X.index), boosting_model, BOOSTING_SPACE)

oofs = {"boosting S+V+A": boosting, "logistic S+V+A": logistic}
table = results_table(oofs, X["vol_20d"])
by_year = pd.DataFrame({name: yearly_pr_auc(oof) for name, oof in oofs.items()})
compared = pd.DataFrame({"boosting vs logistic": compare(boosting, logistic)}).T
settings = pd.DataFrame(chosen).T

table.to_csv("tables/boosting.csv")
by_year.to_csv("tables/boosting_by_year.csv", index_label="year")
compared.to_csv("tables/boosting_comparison.csv")
settings.to_csv("tables/boosting_settings.csv", index_label="year")
boosting.to_parquet("data/processed/oof_boosting.parquet")
print(settings.T.to_string(), table.T.astype(float).round(3).to_string(), by_year.round(3).to_string(),
      compared.T.to_string(), sep="\n\n")
