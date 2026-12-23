"""The two README figures, drawn from the saved tables and predictions. Run: python -m scripts.make_figures"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.episodes import episode_table, top_alerts
from src.report import DAILY, load_predictions
from src.target import realized_vol

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight"})


def comparisons():
    """Pooled PR-AUC differences with 95% intervals, validation beside test."""
    columns = ["pooled PR-AUC diff", "pooled 2.5%", "pooled 97.5%"]
    validation = pd.concat([pd.read_csv("tables/logistic_comparisons.csv", index_col=0),
                            pd.read_csv("tables/boosting_comparison.csv", index_col=0)])
    test = pd.read_csv("tables/test_comparisons.csv", index_col=0)
    labels = {"S+V+A vs S+V": "Main test: asymmetry added to\nvolatility and the VIX",
              "S+A vs S": "Asymmetry added to\nvolatility only",
              "S+V+A vs VIX": "Full logistic model\nvs the VIX alone",
              "boosting S+V+A vs S+V+A": "Boosting vs logistic,\nsame features"}
    periods = [("Validation 1998-2019", validation, BLUE, "o", 0.14), ("Test 2020-2026", test, ORANGE, "s", -0.14)]
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, source, color, marker, shift in periods:
        for row, key in enumerate(labels):
            value, low, high = source.loc[key, columns].astype(float)
            y = len(labels) - 1 - row + shift
            ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(value, y, marker, color=color, ms=8, mec="white", mew=1, label=name if row == 0 else None)
            ax.annotate(f"{value:+.3f}", (high, y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8.5)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(labels))[::-1], labels.values(), color=INK)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Difference in pooled PR-AUC, with 95% interval (right of zero: the first model is better)")
    ax.set_title("Asymmetry shows no clear gain once the VIX is included", loc="left", fontsize=12, pad=26)
    ax.legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(-0.01, 1.0), borderaxespad=0.2)
    fig.savefig("figures/comparisons.png")


def timeline():
    """20-day volatility and the full model's onset probability over the test period, with the episode starts."""
    daily = pd.read_parquet(DAILY)
    oof, vol20 = load_predictions("test")["S+V+A"], realized_vol(daily["close"])
    alerts = top_alerts(oof, 0.10)
    episodes, days = episode_table(oof, vol20, alerts), vol20.index[vol20.index >= oof.index[0]]
    cutoff = pd.Series(days.year, index=days).map(oof.groupby("year").c_calm.first())
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"hspace": 0.28})
    top.plot(days, 100 * vol20[days], color=BLUE, lw=1.5)
    top.plot(days, 100 * cutoff, color=MUTED, lw=1, ls="--")
    top.annotate("calm below this line", (days[len(days) // 2], 100 * cutoff.iloc[len(days) // 2]), xytext=(0, 5),
                 textcoords="offset points", color=MUTED, fontsize=8.5)
    top.set_ylim(0, 135)                                                     # room for the episode labels
    top.set_yticks(range(0, 101, 20))
    top.set_ylabel("%, annualised")
    top.set_title("20-day volatility of the S&P 500", loc="left", fontsize=10.5)
    bottom.plot(days, oof.p.reindex(days), color=BLUE, lw=1.2, label="Predicted probability (calm days only)")
    bottom.plot(oof.index[alerts], oof.p[alerts], "o", color=ORANGE, ms=3.5, label="Alert (10% highest days)")
    bottom.set_ylim(0, 1.12)
    bottom.set_ylabel("probability")
    bottom.set_title("Full logistic model: probability of a volatile next 10 days", loc="left", fontsize=10.5)
    bottom.legend(frameon=False, ncols=2, loc="upper left", bbox_to_anchor=(-0.01, -0.1), fontsize=9)
    next_starts = [*episodes.start[1:], days[-1]]
    for start, detected, following in zip(episodes.start, episodes.detected, next_starts, strict=True):
        left = (following - start).days < 120                               # no room on the right of the line
        for ax in (top, bottom):
            ax.axvline(start, color=MUTED, lw=0.8, alpha=0.6)
        top.annotate(f"{start:%b %Y}\n{'alerted' if detected else 'missed'}", (start, 1),
                     xycoords=("data", "axes fraction"), xytext=(-3 if left else 3, -2), textcoords="offset points",
                     va="top", ha="right" if left else "left", fontsize=8, color=INK)
    for ax in (top, bottom):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.margins(x=0.01)
        ax.tick_params(length=0)
    fig.suptitle(f"Test period: {episodes.detected.sum()} of {len(episodes)} volatility episodes had an alert in the "
                 "10 days before", x=0.125, y=0.98, ha="left", fontsize=12)
    fig.savefig("figures/test_timeline.png")


if __name__ == "__main__":
    comparisons()
    timeline()
