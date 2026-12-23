"""Episode detection (PLAN.md §3, amendment 3): was there an alert in the H trading days before each volatility
episode, how early, and how often would the same alerts have hit by chance?"""
import numpy as np
import pandas as pd

from src.target import H, episode_starts

ALERT_SHARES = (0.10, 0.05)          # share of calm days with an alert; 5% added in amendment 5


def top_alerts(oof, share):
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
    """Per alert share: detection rate, its chance level, median lead, and false-alarm days per year."""
    out = {}
    for share in ALERT_SHARES:
        alerts = top_alerts(oof, share)
        table = episode_table(oof, vol20, alerts)
        out |= {
            f"detected ({share:.0%})": table.detected.mean(),
            f"chance ({share:.0%})": chance_detection(oof, vol20, alerts),
            f"median lead ({share:.0%})": table.lead.median(),
            f"false alarms per year ({share:.0%})": (alerts & (oof.y == 0)).sum() / oof.year.nunique(),
        }
    return out
