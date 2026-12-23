"""Metrics on calm days, the block bootstrap and the decision rule (PLAN.md §8, amendment 3).

`oof` is always a frame from src.validation: one row per calm day with year, y, p, c_calm and deep_calm.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from src.target import MIN_ONSETS

HEADLINE_R = 3
BLOCK, N_BOOT, SEED = 60, 10_000, 42


def yearly_pr_auc(oof):
    """PR-AUC of each year with at least MIN_ONSETS onset days."""
    return pd.Series({year: average_precision_score(g.y, g.p) for year, g in oof.groupby("year")
                      if g.y.sum() >= MIN_ONSETS})


def daily_cost(oof, r=HEADLINE_R):
    """Cost of each day when alerting at p >= 1/(1+r): 1 for a false alarm, r for a missed onset day."""
    alert = oof.p >= 1 / (1 + r)
    return (alert & (oof.y == 0)) * 1.0 + (~alert & (oof.y == 1)) * float(r)


def summary(oof):
    """Headline numbers of one model."""
    yearly, deep = yearly_pr_auc(oof), oof[oof.deep_calm]
    return {"PR-AUC mean": yearly.mean(), "SE": yearly.sem(), "PR-AUC pooled": average_precision_score(oof.y, oof.p),
            "PR-AUC deep calm": average_precision_score(deep.y, deep.p), "Brier": brier_score_loss(oof.y, oof.p),
            f"cost per 100 days, r={HEADLINE_R}": 100 * daily_cost(oof).mean()}


def block_weights(n):
    """Yield, for each bootstrap resample, how often each of the n days is drawn (moving blocks of BLOCK days, which
    keep the dependence between neighbouring days)."""
    rng = np.random.default_rng(SEED)
    for _ in range(N_BOOT):
        starts = rng.integers(0, n - BLOCK + 1, size=int(np.ceil(n / BLOCK)))
        days = (starts[:, None] + np.arange(BLOCK)).ravel()[:n]
        yield np.bincount(days, minlength=n)


def weighted_pr_auc(y, p):
    """Return f(weights) = PR-AUC with day weights. Same value as scikit-learn's average precision, but the sorting is
    done once, which makes thousands of resamples cheap."""
    order = np.argsort(-p, kind="stable")
    y_sorted, p_sorted = y[order], p[order]
    last_of_tie = np.flatnonzero(np.append(np.diff(p_sorted) != 0, True))

    def pr_auc(weights):
        w = weights[order]
        hits, alerts = np.cumsum(w * y_sorted)[last_of_tie], np.cumsum(w)[last_of_tie]
        precision = np.divide(hits, alerts, out=np.zeros(len(hits)), where=alerts > 0)
        return np.sum(np.diff(hits, prepend=0) * precision) / hits[-1] if hits[-1] else np.nan

    return pr_auc


def compare(candidate, reference, r=HEADLINE_R):
    """Candidate minus reference with 95% block-bootstrap intervals, and the three-part decision rule. `r` is the cost
    ratio of the cost saving; the rule itself does not use the cost."""
    assert candidate.index.equals(reference.index) and (candidate.y == reference.y).all(), "different days or labels"
    y, all_days = candidate.y.to_numpy(), np.ones(len(candidate))
    pr_auc_candidate = weighted_pr_auc(y, candidate.p.to_numpy())
    pr_auc_reference = weighted_pr_auc(y, reference.p.to_numpy())
    saving = (daily_cost(reference, r) - daily_cost(candidate, r)).to_numpy()

    def differences(weights):
        return pr_auc_candidate(weights) - pr_auc_reference(weights), 100 * (weights @ saving) / len(y)

    draws = [differences(weights) for weights in block_weights(len(y))]
    (pr_low, cost_low), (pr_high, cost_high) = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    pooled, cost_saving = differences(all_days)
    yearly = yearly_pr_auc(candidate) - yearly_pr_auc(reference)
    better = pooled > 0 and yearly.mean() > 0 and pr_low > 0 and (yearly > 0).mean() > 0.5
    return {"pooled PR-AUC diff": pooled, "pooled 2.5%": pr_low, "pooled 97.5%": pr_high,
            "mean PR-AUC diff": yearly.mean(), "years better": int((yearly > 0).sum()), "years": len(yearly),
            "cost saving": cost_saving, "cost 2.5%": cost_low, "cost 97.5%": cost_high, "better": bool(better)}
