import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import evaluation
from src.episodes import chance_detection, episode_table, top_alerts
from src.evaluation import block_weights, compare, daily_cost, weighted_pr_auc


def make_oof(p, y):
    index = pd.bdate_range("1998-01-01", periods=len(p))
    return pd.DataFrame({"year": index.year, "y": y, "p": p, "c_calm": 1.0, "deep_calm": True}, index=index)


def random_oof(signal, n=600):
    rng = np.random.default_rng(0)
    y = np.repeat(rng.random(n // 10) < 0.2, 10).astype(float)
    return make_oof(np.clip(0.2 + signal * (y - 0.2) + rng.normal(0, 0.1, n), 0, 1), y)


def test_weighted_pr_auc_matches_scikit_learn_with_ties_and_weights():
    rng = np.random.default_rng(0)
    y, p, w = (rng.random(500) < 0.2).astype(float), rng.random(500).round(1), rng.integers(0, 4, 500)
    assert np.isclose(weighted_pr_auc(y, p)(w), average_precision_score(y, p, sample_weight=w))


def test_block_weights_draw_n_days():
    w = next(block_weights(500))
    assert w.sum() == 500 and len(w) == 500


def test_daily_cost():
    oof = make_oof([0.3, 0.3, 0.1, 0.1], [1.0, 0.0, 1.0, 0.0])          # alert level at r = 3 is 0.25
    assert daily_cost(oof, r=3).tolist() == [0, 1, 3, 0]


def test_compare_detects_a_real_gain_and_not_a_tie(monkeypatch):
    monkeypatch.setattr(evaluation, "N_BOOT", 500)
    good, weak = random_oof(0.5), random_oof(0.02)
    assert compare(good, weak)["better"] and not compare(weak, good)["better"]
    same = compare(good, good)
    assert same["pooled PR-AUC diff"] == 0 and not same["better"]


def test_episode_detection_lead_and_chance():
    oof = make_oof(np.zeros(30), np.zeros(30))
    vol20 = pd.Series([0.5] * 30 + [2.0] * 5, index=pd.bdate_range("1998-01-01", periods=35))    # episode at row 30
    alerts = pd.Series(False, index=oof.index)
    alerts.iloc[[10, 24, 27]] = True                                     # row 10 is before the 10-day window
    table = episode_table(oof, vol20, alerts)
    assert len(table) == 1 and table.detected[0] and table.lead[0] == 6
    alerts.iloc[[24, 27]] = False
    assert not episode_table(oof, vol20, alerts).detected[0]
    assert np.isclose(chance_detection(oof, vol20, alerts), 10 / 30)      # one alert, ten of thirty shifts hit


def test_top_alerts_are_equally_many_even_with_ties():
    assert top_alerts(make_oof(np.zeros(50), np.zeros(50)), share=0.10).sum() == 5
