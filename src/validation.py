"""Purged expanding walk-forward on calm days, with nested hyperparameter selection (PLAN.md §6-7, amendments 2-3).

A fold is a calendar year. Its training rows end H trading days before the year starts, so no training label sees the
year being predicted. Cutoffs, scaling, hyperparameters and coefficients all come from the training rows.
"""
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from src.target import MIN_ONSETS, H, cutoffs, onset_labels

VALIDATION = range(1998, 2020)
TEST_START = "2020-01-01"
INNER_YEARS = 3          # inner validation years per outer fold
FIRST_INNER_YEAR = 1992  # leaves at least two years of training data


class Fold(NamedTuple):
    year: int
    train_rows: np.ndarray
    val_rows: np.ndarray


def year_fold(index, year, end=None):
    """The fold that predicts `year`. No validation label uses returns from the date `end` onward."""
    start, stop = index.searchsorted([pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)])
    if end is not None:
        stop = min(stop, index.searchsorted(pd.Timestamp(end)) - H)
    return Fold(year, np.arange(start - H), np.arange(start, stop))


def validation_folds(index):
    return [year_fold(index, year, end=TEST_START) for year in VALIDATION]


def inner_folds(X, fwd, outer_year):
    """The INNER_YEARS latest years before `outer_year` with at least MIN_ONSETS onset days. No inner label uses returns
    from the outer year."""
    chosen = []
    for year in range(outer_year - 1, FIRST_INNER_YEAR - 1, -1):
        fold = year_fold(X.index, year, end=f"{outer_year}-01-01")
        y = onset_labels(X["vol_20d"], fwd, *cutoffs(X["vol_20d"], fwd, fold.train_rows))
        if y.iloc[fold.val_rows].sum() >= MIN_ONSETS:
            chosen.append(fold)
        if len(chosen) == INNER_YEARS:
            break
    if not chosen:
        raise ValueError(f"no inner year with {MIN_ONSETS} onset days before {outer_year}")
    return chosen


def walk_forward(X, fwd, columns, make_model, folds):
    """Out-of-fold predictions: one row per calm day with a known label. `X` holds every feature and `columns` the ones
    the model uses, so all models share the same rows."""
    vol20, complete = X["vol_20d"], X.notna().all(axis=1)
    parts = []
    for year, train_rows, val_rows in folds:
        c_calm, c_high = cutoffs(vol20, fwd, train_rows)
        y = onset_labels(vol20, fwd, c_calm, c_high)
        usable = (y.notna() & complete).to_numpy()
        train, val = train_rows[usable[train_rows]], val_rows[usable[val_rows]]
        model = make_model(columns).fit(X[columns].iloc[train], y.iloc[train])
        parts.append(pd.DataFrame({"year": year, "y": y.iloc[val],
                                   "p": model.predict_proba(X[columns].iloc[val])[:, 1], "c_calm": c_calm,
                                   "deep_calm": vol20.iloc[val] < vol20.iloc[train_rows].median()}))
    return pd.concat(parts)


def inner_score(oof):
    """(mean yearly PR-AUC, minus mean yearly Brier score). Tuples compare left to right, so Brier only breaks ties;
    rounding stops floating-point noise from deciding."""
    years = [g for _, g in oof.groupby("year")]
    return (round(np.mean([average_precision_score(g.y, g.p) for g in years]), 10),
            -np.mean([brier_score_loss(g.y, g.p) for g in years]))


def nested_walk_forward(X, fwd, columns, make_model, grid, folds):
    """Walk-forward in which each fold picks its own setting on inner folds and refits it on all its training rows.
    Returns the out-of-fold predictions and {year: chosen setting}."""
    parts, chosen = [], {}
    for fold in folds:
        inner = inner_folds(X, fwd, fold.year)

        def score(setting):
            return inner_score(walk_forward(X, fwd, columns, lambda cols: make_model(cols, **setting), inner))

        best = max(grid, key=score)                          # the first setting in grid order wins an exact tie
        chosen[fold.year] = best
        parts.append(walk_forward(X, fwd, columns, lambda cols: make_model(cols, **best), [fold]))
    return pd.concat(parts), chosen
