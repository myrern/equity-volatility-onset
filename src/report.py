"""What the run scripts share: the data, tuned logistic models and the results table."""
from collections import Counter

import pandas as pd

from src.episodes import episode_summary
from src.evaluation import summary
from src.features import FEATURE_SETS, build_features
from src.models import LOGISTIC_GRID, logistic_model
from src.target import forward_vol
from src.validation import nested_walk_forward


def load_data(vix_lag=0):
    """(daily, features, forward volatility)."""
    daily = pd.read_parquet("data/processed/daily.parquet")
    return daily, build_features(daily, vix_lag), forward_vol(daily["close"])


def tuned_logistic(X, fwd, feature_set, folds):
    """Nested walk-forward for a logistic model, with the edge rule (PLAN.md §6): if the most frequently chosen C is at
    the edge of the grid, the grid gets one more step in that direction, once."""
    columns = FEATURE_SETS[feature_set]
    oof, chosen = nested_walk_forward(X, fwd, columns, logistic_model, LOGISTIC_GRID, folds)
    values = [setting["C"] for setting in LOGISTIC_GRID]
    favourite = Counter(setting["C"] for setting in chosen.values()).most_common(1)[0][0]
    if favourite in (values[0], values[-1]):
        extra = values[0] / 10 if favourite == values[0] else values[-1] * 10
        grid = [{"C": C} for C in sorted([*values, extra])]
        oof, chosen = nested_walk_forward(X, fwd, columns, logistic_model, grid, folds)
    return oof, {year: setting["C"] for year, setting in chosen.items()}


def results_table(oofs, vol20):
    """One row per model with every metric."""
    return pd.DataFrame({name: {**summary(oof), **episode_summary(oof, vol20)} for name, oof in oofs.items()}).T
