"""Episode detection (PLAN.md §3, amendment 3): was there an alert in the H trading days before each volatility episode,
how early, and how often would the same alerts have hit by chance?"""
import numpy as np
import pandas as pd

from src.target import H, episode_starts

ALERT_SHARE = 0.10


def top_alerts(oof, share=ALERT_SHARE):
    """Alert on the `share` highest-scored days, so every model alerts on the same number of days."""
    alerts = np.zeros(len(oof), dtype=bool)
    alerts[np.argsort(-oof.p.to_numpy(), kind="stable")[:round(share * len(oof))]] = True
    return pd.Series(alerts, index=oof.index)


def episode_windows(oof, vol20):
    """{episode start: the H trading days before it}, using each year's own c_calm."""
    windows = {}
    for year, c_calm in oof.groupby("year").c_calm.first().items():
        for pos in np.flatnonzero(episode_starts(vol20, c_calm) & (vol20.index.year == year)):
            windows[vol20.index[pos]] = vol20.index[pos - H:pos]
    return windows


def episode_table(oof, vol20, alerts):
    """One row per episode: detected or not, and the lead in trading days from the first alert to the start."""
    rows = []
    for start, window in episode_windows(oof, vol20).items():
        fired = np.flatnonzero(alerts.reindex(window, fill_value=False))
        rows.append({"start": start, "detected": len(fired) > 0, "lead": H - fired[0] if len(fired) else np.nan})
    return pd.DataFrame(rows, columns=["start", "detected", "lead"])


def chance_detection(oof, vol20, alerts):
    """Mean detection rate over every circular shift of the alert series, which keeps its number and clustering."""
    a, n = alerts.to_numpy(), len(alerts)
    rates = []
    for window in episode_windows(oof, vol20).values():
        days = oof.index.get_indexer(window)
        days = days[days >= 0]
        rates.append(np.mean(np.any([a[(d - np.arange(n)) % n] for d in days], axis=0)))
    return float(np.mean(rates))


def episode_summary(oof, vol20):
    """Detection rate with its chance level, median lead, and false-alarm days per year."""
    alerts = top_alerts(oof)
    table = episode_table(oof, vol20, alerts)
    return {"episodes": len(table), "detection rate": table.detected.mean(),
            "chance": chance_detection(oof, vol20, alerts), "median lead": table.lead.median(),
            "false-alarm days per year": (alerts & (oof.y == 0)).sum() / oof.year.nunique()}
