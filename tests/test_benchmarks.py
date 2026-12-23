import numpy as np
import pandas as pd

from src.benchmarks import lhar_inputs, lhar_walk_forward
from src.features import build_features
from src.models import logistic_model
from src.target import forward_vol
from src.validation import walk_forward, year_fold


def test_lhar_inputs_do_not_look_ahead(daily):
    pd.testing.assert_series_equal(lhar_inputs(daily.iloc[:901]).iloc[-1], lhar_inputs(daily).iloc[900])


def test_lhar_ignores_labels_after_training_and_reuses_the_template_days(daily):
    X, fwd, folds = build_features(daily), forward_vol(daily.close), [year_fold(daily.index, 1998)]
    template = walk_forward(X, fwd, ["vix"], logistic_model, folds)
    oof = lhar_walk_forward(daily, fwd, folds, template)
    future = fwd.copy()
    future.iloc[folds[0].val_rows[0]:] *= 5
    np.testing.assert_array_equal(oof.p, lhar_walk_forward(daily, future, folds, template).p)
    pd.testing.assert_frame_equal(oof.drop(columns="p"), template.drop(columns="p"))
    assert oof.p.between(0, 1).all()
