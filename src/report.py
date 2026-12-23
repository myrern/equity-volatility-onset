"""What the run scripts share: the data, model tuning and the results table."""
from collections import Counter

import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import ParameterGrid

from src.episodes import episode_summary
from src.evaluation import summary
from src.features import FEATURE_SETS, build_features
from src.target import forward_vol
from src.validation import nested_walk_forward


def load_data(vix_lag=0):
    """(daily, features, forward volatility)."""
    daily = pd.read_parquet("data/processed/daily.parquet")
    return daily, build_features(daily, vix_lag), forward_vol(daily["close"])


def one_step_beyond(name, values, favourite):
    """`values` with one more step past `favourite` if it is the first or last value (edge rule, PLAN.md §6)."""
    if favourite not in (values[0], values[-1]):
        return values
    upwards = favourite == max(values)
    if name == "max_depth":
        extra = favourite + 1 if upwards else favourite - 1
    else:
        factor = 10 if name == "C" else 2
        extra = favourite * factor if upwards else type(favourite)(favourite / factor)
    return [extra, *values] if favourite == values[0] else [*values, extra]


def parallel_walk_forward(X, fwd, feature_set, folds, make_model, space):
    """Nested walk-forward over every combination in `space`, one job per fold."""
    results = Parallel(n_jobs=-2)(
        delayed(nested_walk_forward)(X, fwd, FEATURE_SETS[feature_set], make_model, list(ParameterGrid(space)), [fold])
        for fold in folds)
    return pd.concat([oof for oof, _ in results]), {year: s for _, chosen in results for year, s in chosen.items()}


def tuned_model(X, fwd, feature_set, folds, make_model, space):
    """Nested walk-forward with the edge rule: each hyperparameter whose most frequently chosen value is at the edge of
    its grid gets one more step in that direction, once."""
    oof, chosen = parallel_walk_forward(X, fwd, feature_set, folds, make_model, space)
    favourites = {name: Counter(setting[name] for setting in chosen.values()).most_common(1)[0][0] for name in space}
    extended = {name: one_step_beyond(name, values, favourites[name]) for name, values in space.items()}
    if extended == space:
        return oof, chosen
    return parallel_walk_forward(X, fwd, feature_set, folds, make_model, extended)


def results_table(oofs, vol20):
    """One row per model with every metric."""
    return pd.DataFrame({name: {**summary(oof), **episode_summary(oof, vol20)} for name, oof in oofs.items()}).T
