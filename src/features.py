"""Features (PLAN.md §4, regrouped in amendment 3). Every feature at day t uses only data up to the close of t."""
import numpy as np
import pandas as pd

from src.target import realized_vol

SYMMETRIC = ["vol_20d", "vol_ratio", "parkinson_20d"]
ASYMMETRY = ["ret_1d", "ret_5d", "ret_20d", "worst_20d", "drawdown_60d", "down_share_20d"]
MARKET = ["vix", "vrp"]
FEATURE_SETS = {
    "persistence": ["vol_20d"],
    "VIX": ["vix"],
    "S": SYMMETRIC,
    "S+A": SYMMETRIC + ASYMMETRY,
    "S+V": SYMMETRIC + MARKET,
    "S+V+A": SYMMETRIC + MARKET + ASYMMETRY,
}


def build_features(daily, vix_lag=0):
    """All features from the daily frame (open, high, low, close, vix). vix_lag=1 uses the previous day's VIX, because
    the VIX closes 15 minutes after the index (robustness check, PLAN §9)."""
    close, vix = daily["close"], daily["vix"].shift(vix_lag)
    r = np.log(close).diff()
    range_var = np.log(daily["high"] / daily["low"]) ** 2 / (4 * np.log(2))        # Parkinson daily variance
    vol_20d = realized_vol(close)
    return pd.DataFrame({
        "vol_20d": vol_20d,
        "vol_ratio": realized_vol(close, 5) / vol_20d,
        "parkinson_20d": np.sqrt(252 * range_var.rolling(20).mean()),
        "ret_1d": r,
        "ret_5d": r.rolling(5).sum(),
        "ret_20d": r.rolling(20).sum(),
        "worst_20d": r.rolling(20).min(),
        "drawdown_60d": np.log(close / close.rolling(60).max()),                   # 0 at a 60-day high, else negative
        "down_share_20d": (r.clip(upper=0) ** 2).rolling(20).sum() / (r**2).rolling(20).sum(),
        "vix": vix,
        "vrp": (vix / 100) ** 2 - vol_20d**2,                                      # implied minus realized variance
    })
