"""What the run scripts share: loading, model tuning, the planned comparisons and the results tables."""
from collections import Counter

import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import ParameterGrid

from src.episodes import episode_summary
from src.evaluation import compare, daily_cost, summary, yearly_pr_auc
from src.features import FEATURE_SETS, build_features
from src.target import forward_vol
from src.validation import nested_walk_forward

DAILY = "data/processed/daily.parquet"
BOOSTING = "boosting S+V+A"
COMPARISONS = [("S+V+A", "S+V"), ("S+A", "S"), ("S+V+A", "VIX"), (BOOSTING, "S+V+A")]     # headline first (amendment 3)
COST_RATIOS = (1, 2, 3, 5, 10)


# --- data and saved predictions ---------------------------------------------------------------------------------------

def load_data(vix_lag=0):
    """(daily prices and VIX, features, forward volatility)."""
    daily = pd.read_parquet(DAILY)
    return daily, build_features(daily, vix_lag), forward_vol(daily["close"])


def save_predictions(oofs, step):
    pd.concat(oofs, names=["model"]).to_parquet(f"data/processed/oof_{step}.parquet")


def load_predictions(*steps):
    """{model: out-of-fold predictions} from one or more saved steps."""
    oofs = {}
    for step in steps:
        saved = pd.read_parquet(f"data/processed/oof_{step}.parquet")
        oofs |= {name: saved.loc[name] for name in saved.index.unique("model")}
    return oofs


# --- tuning -----------------------------------------------------------------------------------------------------------

def tune(X, fwd, feature_set, folds, make_model, space):
    """Nested walk-forward over every combination of values in `space`, one parallel job per fold. Returns the
    out-of-fold predictions and {year: chosen setting}."""
    grid = list(ParameterGrid(space))
    results = Parallel(n_jobs=-2)(
        delayed(nested_walk_forward)(X, fwd, FEATURE_SETS[feature_set], make_model, grid, [fold]) for fold in folds)
    return pd.concat([oof for oof, _ in results]), {year: s for _, chosen in results for year, s in chosen.items()}


def one_step_beyond(name, values, favourite):
    """`values` with one more step past `favourite` if that is the first or last value (edge rule, PLAN.md §6)."""
    if favourite not in (values[0], values[-1]):
        return values
    upwards = favourite == max(values)
    if name == "max_depth":
        extra = favourite + 1 if upwards else favourite - 1
    else:
        factor = 10 if name == "C" else 2
        extra = favourite * factor if upwards else type(favourite)(favourite / factor)
    return [extra, *values] if favourite == values[0] else [*values, extra]


def tune_with_edge_rule(X, fwd, feature_set, folds, make_model, space):
    """Like `tune`, but a hyperparameter whose most frequently chosen value is at the edge of its grid gets one more
    step in that direction, once."""
    oof, chosen = tune(X, fwd, feature_set, folds, make_model, space)
    extended = {}
    for name, values in space.items():
        favourite = Counter(setting[name] for setting in chosen.values()).most_common(1)[0][0]
        extended[name] = one_step_beyond(name, values, favourite)
    return (oof, chosen) if extended == space else tune(X, fwd, feature_set, folds, make_model, extended)


# --- tables: `oofs` is always {model: out-of-fold predictions} --------------------------------------------------------

def results_table(oofs, vol20):
    """One row per model with every metric."""
    return pd.DataFrame({name: {**summary(oof), **episode_summary(oof, vol20)} for name, oof in oofs.items()}).T


def pr_auc_by_year(oofs):
    return pd.DataFrame({name: yearly_pr_auc(oof) for name, oof in oofs.items()}).rename_axis("year")


def comparison_table(oofs):
    """The planned comparisons whose two models are both in `oofs`."""
    return pd.DataFrame({f"{a} vs {b}": compare(oofs[a], oofs[b]) for a, b in COMPARISONS if {a, b} <= set(oofs)}).T


def cost_table(oofs):
    """Cost per 100 days for each ratio of a missed onset to a false alarm."""
    costs = {name: {r: 100 * daily_cost(oof, r).mean() for r in COST_RATIOS} for name, oof in oofs.items()}
    return pd.DataFrame(costs).T


def show(*frames, digits=3):
    print(*[frame.round(digits).to_string() for frame in frames], sep="\n\n")
