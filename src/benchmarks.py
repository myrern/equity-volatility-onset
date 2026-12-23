"""LHAR benchmark (Corsi and Renò 2012; PLAN.md §5, amendment 4): a linear regression of log forward volatility on past
volatility and past negative returns over a day, a week and a month."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LinearRegression

from src.target import cutoffs, realized_vol


def lhar_inputs(daily):
    """Log volatility and negative mean return over 1, 5 and 22 days, all known at the close of t."""
    r = np.log(daily["close"]).diff()
    daily_vol = np.sqrt(252 / (4 * np.log(2))) * np.log(daily["high"] / daily["low"])      # Parkinson
    Z = pd.DataFrame({"log_vol_1": np.log(daily_vol)})
    for days in (5, 22):
        Z[f"log_vol_{days}"] = np.log(realized_vol(daily["close"], days))
    for days in (1, 5, 22):
        Z[f"neg_ret_{days}"] = r.rolling(days).mean().clip(upper=0)
    return Z


def lhar_walk_forward(daily, fwd, folds, template):
    """Out-of-fold probabilities P(forward volatility >= c_high), assuming normal errors in logs. `template` is another
    model's out-of-fold frame; its days and labels are reused, so the models are directly comparable."""
    Z, vol20, log_fwd = lhar_inputs(daily), realized_vol(daily["close"]), np.log(fwd)
    parts = []
    for year, train_rows, _ in folds:
        _, c_high = cutoffs(vol20, fwd, train_rows)
        train = train_rows[(Z.notna().all(axis=1) & fwd.notna()).to_numpy()[train_rows]]
        model = LinearRegression().fit(Z.iloc[train], log_fwd.iloc[train])
        sigma = np.std(log_fwd.iloc[train] - model.predict(Z.iloc[train]), ddof=Z.shape[1] + 1)
        scored = template[template.year == year]
        parts.append(scored.assign(p=norm.sf((np.log(c_high) - model.predict(Z.loc[scored.index])) / sigma)))
    return pd.concat(parts)
