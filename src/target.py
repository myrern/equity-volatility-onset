"""Target definitions (PLAN.md section 3): realized and forward volatility, per-fold cutoffs, calm days, onset labels
and episodes. Cutoffs always come from a fold's training rows only."""
import numpy as np
import pandas as pd

from src.validation import forward_vol

H = 10            # forward horizon in trading days (also the purge)
WINDOW = 20       # realized-volatility window
QUANTILE = 0.80   # cutoff percentile for both c_calm and c_high
CALM_RUN = 20     # an episode needs this many calm days in a row before it


def realized_vol(close, window=WINDOW):
    """Annualised realized volatility over the last `window` days, known at the close of t."""
    r = np.log(close).diff()
    return np.sqrt(252 * (r**2).rolling(window).mean())


def train_rows_for_year(index, year, horizon=H):
    """Training rows for the fold that predicts `year`: everything up to `horizon` trading days before 1 January,
    so every training label's forward window ends before the year starts."""
    start = index.searchsorted(pd.Timestamp(f"{year}-01-01"))
    return np.arange(0, start - horizon)


def cutoffs(vol20, fwd, train_rows, q=QUANTILE):
    """(c_calm, c_high): the q-th percentiles of 20-day and forward volatility over the training rows."""
    return float(vol20.iloc[train_rows].quantile(q)), float(fwd.iloc[train_rows].quantile(q))


def onset_labels(vol20, fwd, c_calm, c_high):
    """1/0 onset label on calm days (vol20 < c_calm) whose forward volatility is known; NaN on every other day."""
    calm = vol20 < c_calm
    return (fwd >= c_high).astype(float).where(calm & fwd.notna())


def episode_starts(vol20, c_calm, run=CALM_RUN):
    """True on a day where vol20 reaches c_calm after at least `run` consecutive days below it."""
    below = (vol20 < c_calm).astype(float)
    calm_before = below.shift(1).rolling(run).sum() == run
    return (vol20 >= c_calm) & calm_before
