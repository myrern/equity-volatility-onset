"""Step 7: persistence, the VIX and LHAR on the validation years. Run: python -m scripts.run_benchmarks"""
from src.benchmarks import lhar_walk_forward
from src.models import LOGISTIC_SPACE, logistic_model
from src.report import load_data, pr_auc_by_year, results_table, save_predictions, show, tune_with_edge_rule
from src.validation import validation_folds

NO_SKILL = "no skill (base rate)"

daily, X, fwd = load_data()
folds = validation_folds(daily.index)

oofs = {}
for name in ("persistence", "VIX"):
    oofs[name], _ = tune_with_edge_rule(X, fwd, name, folds, logistic_model, LOGISTIC_SPACE)
oofs["LHAR"] = lhar_walk_forward(daily, fwd, folds, template=oofs["VIX"])
save_predictions(oofs, "benchmarks")

# A model without skill has a PR-AUC equal to the onset rate
days = oofs["VIX"]
by_year = pr_auc_by_year(oofs)
by_year[NO_SKILL] = days.groupby("year").y.mean()
table = results_table(oofs, X["vol_20d"])
table.loc[NO_SKILL, ["PR-AUC mean", "PR-AUC pooled", "PR-AUC deep calm"]] = [
    by_year[NO_SKILL].mean(), days.y.mean(), days[days.deep_calm].y.mean()]

table.to_csv("tables/benchmarks.csv")
by_year.to_csv("tables/benchmarks_by_year.csv")
show(table.T, by_year)
