"""Synthetic market data shared by the tests. No test touches the real data."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def daily():
    """Index-like OHLC and VIX, 1990-2000, switching between calm and turbulent stretches of 40 days."""
    rng, n = np.random.default_rng(0), 2800
    sigma = np.repeat(rng.choice([0.006, 0.018], size=n // 40 + 1, p=[0.75, 0.25]), 40)[:n]
    close = 100 * np.exp(np.cumsum(rng.standard_normal(n) * sigma))
    spread = np.exp(np.abs(rng.standard_normal(n)) * sigma)
    return pd.DataFrame({"open": close, "high": close * spread, "low": close / spread, "close": close,
                         "vix": 100 * np.sqrt(252) * pd.Series(sigma).rolling(10, min_periods=1).mean().to_numpy()},
                        index=pd.bdate_range("1990-01-01", periods=n))
