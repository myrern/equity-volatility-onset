"""Target definitions (PLAN.md §3): realized and forward volatility, calm days, onset labels and episodes.

The cutoffs c_calm and c_high always come from a fold's training rows.
"""
import numpy as np

H = 10            # forward horizon in trading days, also the purge
WINDOW = 20       # realized-volatility window
QUANTILE = 0.80   # percentile that defines both cutoffs
CALM_RUN = 20     # calm days in a row required before an episode
MIN_ONSETS = 10   # a year needs this many onset days for its PR-AUC to be used


def realized_vol(close, window=WINDOW):
    """Annualised volatility over the last `window` days, known at the close of t."""
    r = np.log(close).diff()
    return np.sqrt(252 * (r**2).rolling(window).mean())


def forward_vol(close):
    """Annualised volatility over days t+1 to t+H; NaN for the last H days."""
    return realized_vol(close, H).shift(-H)


def cutoffs(vol20, fwd, train_rows):
    """(c_calm, c_high) from the training rows."""
    return vol20.iloc[train_rows].quantile(QUANTILE), fwd.iloc[train_rows].quantile(QUANTILE)


def onset_labels(vol20, fwd, c_calm, c_high):
    """1 or 0 on calm days with a known future; NaN on all other days."""
    return (fwd >= c_high).astype(float).where((vol20 < c_calm) & fwd.notna())


def episode_starts(vol20, c_calm):
    """True on days where vol20 reaches c_calm after at least CALM_RUN calm days in a row."""
    calm_days_before = (vol20 < c_calm).astype(int).shift(1).rolling(CALM_RUN).sum()
    return (vol20 >= c_calm) & (calm_days_before == CALM_RUN)
