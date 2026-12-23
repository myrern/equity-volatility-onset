"""Model factories and their grids (PLAN.md §6, amendment 3). Each factory returns an unfitted scikit-learn estimator, so
all preprocessing is fitted on training rows only. Grids are in tie-breaking order, simplest setting first."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

LOG_COLUMNS = {"vol_20d", "parkinson_20d", "vix"}          # right-skewed volatility levels enter in logs

LOGISTIC_GRID = [{"C": C} for C in (0.01, 0.1, 1, 10)]
BOOSTING_GRID = list(ParameterGrid({"max_iter": [50, 100, 200, 400], "max_depth": [2, 3], "min_samples_leaf": [200, 50]}))


def logistic_model(columns, C=1.0):
    """Logs of the volatility levels, standardisation, L2-regularised logistic regression."""
    logs = ColumnTransformer([("log", FunctionTransformer(np.log, feature_names_out="one-to-one"),
                               [c for c in columns if c in LOG_COLUMNS])], remainder="passthrough")
    return make_pipeline(logs, StandardScaler(), LogisticRegression(C=C, max_iter=1000))


def boosting_model(columns, **params):
    """Gradient-boosted trees. No scaling or logs, since trees only compare values. The number of trees is a grid
    parameter: a random early-stopping hold-out would leak (neighbouring labels share 9 of 10 days), and a
    chronological one can contain no onsets."""
    return HistGradientBoostingClassifier(learning_rate=0.05, early_stopping=False, random_state=42, **params)
