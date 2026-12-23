"""Step 7: benchmarks on the validation years. Run: python -m scripts.run_benchmarks"""
import pandas as pd

from src.benchmarks import lhar_walk_forward
from src.evaluation import yearly_pr_auc
from src.models import LOGISTIC_SPACE, logistic_model
from src.report import load_data, results_table, tuned_model
from src.validation import validation_folds

daily, X, fwd = load_data()
folds = validation_folds(daily.index)

oofs = {}
for name in ("persistence", "VIX"):
    oofs[name], chosen = tuned_model(X, fwd, name, folds, logistic_model, LOGISTIC_SPACE)
    print(name, "C by year:", {year: setting["C"] for year, setting in chosen.items()})
oofs["LHAR"] = lhar_walk_forward(daily, fwd, folds, template=oofs["VIX"])

NO_SKILL, days = "no skill (base rate)", oofs["VIX"]
by_year = pd.DataFrame({name: yearly_pr_auc(oof) for name, oof in oofs.items()})
by_year[NO_SKILL] = days.groupby("year").y.mean()
table = results_table(oofs, X["vol_20d"])
table.loc[NO_SKILL, ["PR-AUC mean", "PR-AUC pooled", "PR-AUC deep calm"]] = [
    by_year[NO_SKILL].mean(), days.y.mean(), days[days.deep_calm].y.mean()]

table.to_csv("tables/benchmarks.csv")
by_year.to_csv("tables/benchmarks_by_year.csv", index_label="year")
pd.concat(oofs, names=["model"]).to_parquet("data/processed/oof_benchmarks.parquet")
print(table.T.round(3).to_string(), by_year.round(3).to_string(), sep="\n\n")
