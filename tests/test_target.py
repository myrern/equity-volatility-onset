"""Tests for the target definitions (run: python -m pytest -q tests)."""
import sys

sys.path.append(".")
import numpy as np
import pandas as pd

from src.target import episode_starts, onset_labels, train_rows_for_year


def test_episode_needs_twenty_calm_days_before():
    idx = pd.bdate_range("2020-01-01", periods=60)
    v = pd.Series(0.5, index=idx)
    v.iloc[25:30] = 2.0                 # crossing after 25 calm days: an episode
    v.iloc[35:38] = 2.0                 # crossing after only 5 calm days: not an episode
    v.iloc[58] = 2.0                    # crossing after 20 calm days exactly: an episode
    starts = episode_starts(v, c_calm=1.0)
    assert list(np.flatnonzero(starts)) == [25, 58]


def test_no_episode_in_the_first_twenty_rows():
    v = pd.Series([0.5] * 19 + [2.0] + [0.5] * 5, index=pd.bdate_range("2020-01-01", periods=25))
    assert not episode_starts(v, c_calm=1.0).any()


def test_labels_only_on_calm_days_with_known_future():
    idx = pd.bdate_range("2020-01-01", periods=4)
    vol20 = pd.Series([0.5, 2.0, 0.5, 0.5], index=idx)
    fwd = pd.Series([3.0, 3.0, 0.1, np.nan], index=idx)
    y = onset_labels(vol20, fwd, c_calm=1.0, c_high=1.0)
    assert y.iloc[0] == 1 and np.isnan(y.iloc[1]) and y.iloc[2] == 0 and np.isnan(y.iloc[3])


def test_training_rows_stop_ten_days_before_the_year():
    idx = pd.bdate_range("2018-06-01", "2020-06-30")
    rows = train_rows_for_year(idx, 2020)
    first_val = idx.searchsorted(pd.Timestamp("2020-01-01"))
    assert rows[-1] + 10 < first_val and rows[-1] + 10 == first_val - 1
