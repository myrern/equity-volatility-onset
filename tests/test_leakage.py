"""Leakage tests: nothing after the training window may change a fold's predictions or its chosen setting."""
import numpy as np
import pandas as pd
import pytest

from src import validation
from src.features import FEATURE_SETS, build_features
from src.models import boosting_model, logistic_model
from src.report import one_step_beyond
from src.target import H, cutoffs, forward_vol
from src.validation import inner_folds, nested_walk_forward, walk_forward, year_fold


LOGISTIC_GRID = [{"C": C} for C in (0.01, 0.1, 1, 10)]
BOOSTING_GRID = [{"max_depth": 2, "max_iter": n, "min_samples_leaf": 200} for n in (50, 100)]


@pytest.fixture(scope="module")
def data(daily):
    return build_features(daily), forward_vol(daily.close)


def rewrite_future(daily, start):
    """The same prices up to row `start`, a different and wilder path after it."""
    changed = daily.copy()
    shock = np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.05, len(daily) - start)))
    changed.iloc[start:, :4] = changed.iloc[start:, :4].mul(shock, axis=0)
    changed.iloc[start:, 4] *= 3
    return changed


def test_folds_are_purged_and_stop_before_end(daily):
    index = daily.index
    for year in range(1993, 1998):
        _, train, val = year_fold(index, year, end="1997-07-01") if year == 1997 else year_fold(index, year)
        assert train[-1] + H == val[0] - 1                   # the last training label ends the day before the year
        assert (index[val].year == year).all()
    assert index[val[-1] + H] < pd.Timestamp("1997-07-01") <= index[val[-1] + H + 1]


@pytest.mark.parametrize("t", [100, 900, 2000])
def test_features_do_not_look_ahead(daily, t):
    pd.testing.assert_series_equal(build_features(daily.iloc[:t + 1]).iloc[-1], build_features(daily).iloc[t])


def test_features_match_their_definitions(daily):
    X = build_features(daily).dropna()
    assert (X.drawdown_60d <= 0).all() and X.down_share_20d.between(0, 1).all()
    r = np.log(daily.close).diff().iloc[481:501]
    assert np.isclose(X.down_share_20d.loc[r.index[-1]], (r[r < 0] ** 2).sum() / (r**2).sum())
    assert build_features(daily, vix_lag=1).vix.iloc[1:].tolist() == daily.vix.iloc[:-1].tolist()
    assert set(FEATURE_SETS["S+V+A"]) == set(X.columns)


@pytest.mark.parametrize("make_model, grid", [(logistic_model, LOGISTIC_GRID), (boosting_model, BOOSTING_GRID)])
def test_nested_walk_forward_ignores_the_future(daily, make_model, grid):
    """Prices are rewritten from the first day of the predicted year. Its first prediction uses that day's close, so the
    check compares the chosen setting and the cutoff, and the model's predictions on unchanged inputs."""
    fold = year_fold(daily.index, 1998)
    changed = rewrite_future(daily, fold[2][0])
    results = []
    for d in (daily, changed):
        X, fwd = build_features(d), forward_vol(d.close)
        fitted = []

        def spy(columns, **setting):
            fitted.append(make_model(columns, **setting))
            return fitted[-1]

        oof, chosen = nested_walk_forward(X, fwd, FEATURE_SETS["S+V+A"], spy, grid, [fold])
        probe = build_features(daily)[FEATURE_SETS["S+V+A"]].dropna()
        results.append((chosen, oof.c_calm.iloc[0], fitted[-1].predict_proba(probe)))
    assert results[0][0] == results[1][0] and results[0][1] == results[1][1]
    np.testing.assert_array_equal(results[0][2], results[1][2])


def test_the_check_above_would_catch_a_leak(data, monkeypatch):
    """Cutoffs that also see the predicted year must change the predictions."""
    X, fwd = data
    fold = year_fold(X.index, 1996)
    args = (X, fwd, FEATURE_SETS["S"], logistic_model, [fold])
    honest = walk_forward(*args)
    monkeypatch.setattr(validation, "cutoffs", lambda v, f, rows: cutoffs(v, f, np.append(rows, fold[2])))
    assert honest.c_calm.iloc[0] != walk_forward(*args).c_calm.iloc[0]


def test_inner_labels_never_use_the_outer_year(data):
    X, fwd = data
    folds = inner_folds(X, fwd, 1999)
    assert len(folds) == 3
    for year, train, val in folds:
        assert 1992 <= year < 1999 and train[-1] + H < val[0]
        assert X.index[val[-1] + H] < pd.Timestamp("1999-01-01")


def test_all_models_are_scored_on_the_same_calm_days(data):
    X, fwd = data
    folds = [year_fold(X.index, year) for year in (1996, 1997)]
    a, b = (walk_forward(X, fwd, FEATURE_SETS[s], logistic_model, folds) for s in ("persistence", "S+V+A"))
    pd.testing.assert_frame_equal(a.drop(columns="p"), b.drop(columns="p"))
    assert (X.vol_20d.loc[a.index] < a.c_calm).all()


def test_brier_breaks_the_tie_when_one_feature_makes_every_c_rank_alike(data):
    X, fwd = data
    _, chosen = nested_walk_forward(X, fwd, ["vol_20d"], logistic_model, LOGISTIC_GRID, [year_fold(X.index, 1998)])
    assert chosen[1998] != LOGISTIC_GRID[0]


def test_edge_rule_adds_one_step_on_the_right_side():
    assert one_step_beyond("C", [0.01, 0.1, 1, 10], 10) == [0.01, 0.1, 1, 10, 100]
    assert one_step_beyond("C", [0.01, 0.1, 1, 10], 0.01) == [0.001, 0.01, 0.1, 1, 10]
    assert one_step_beyond("C", [0.01, 0.1, 1, 10], 1) == [0.01, 0.1, 1, 10]
    assert one_step_beyond("max_iter", [50, 100, 200, 400], 50) == [25, 50, 100, 200, 400]
    assert one_step_beyond("max_depth", [2, 3], 2) == [1, 2, 3]
    assert one_step_beyond("min_samples_leaf", [200, 50], 200) == [400, 200, 50]          # descending order
    assert one_step_beyond("min_samples_leaf", [200, 50], 50) == [200, 50, 25]
