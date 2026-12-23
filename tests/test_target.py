import numpy as np
import pandas as pd

from src.target import H, episode_starts, forward_vol, onset_labels


def test_forward_vol_uses_exactly_the_next_h_days(daily):
    close, t = daily.close, 800
    expected = np.sqrt(252 * (np.log(close).diff().iloc[t + 1:t + H + 1] ** 2).mean())
    assert np.isclose(forward_vol(close).iloc[t], expected)
    assert forward_vol(close).iloc[-H:].isna().all() and forward_vol(close).iloc[-H - 1:-H].notna().all()


def test_labels_exist_only_on_calm_days_with_a_known_future():
    y = onset_labels(pd.Series([0.5, 2.0, 0.5, 0.5]), pd.Series([3.0, 3.0, 0.1, np.nan]), c_calm=1.0, c_high=1.0)
    np.testing.assert_array_equal(y, [1, np.nan, 0, np.nan])


def test_episode_needs_twenty_calm_days_before():
    v = pd.Series(0.5, index=range(60))
    v.iloc[10] = 2.0                    # only 10 days of history: no episode
    v.iloc[31:35] = 2.0                 # 20 calm days before: an episode, counted once
    v.iloc[40] = 2.0                    # 5 calm days before: no episode
    assert list(np.flatnonzero(episode_starts(v, c_calm=1.0))) == [31]
