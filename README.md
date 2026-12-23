# Forecasting volatility onsets in US equities

At the close of a calm trading day, will the S&P 500 turn volatile over the next 10 trading days? Volatility is known to
rise more after falls than after gains. This project tests whether that asymmetry (signed returns, drawdown, the
downside share of variance) helps predict volatility onsets **beyond recent volatility and the VIX**, with logistic
regression and gradient boosting against persistence, the LHAR model and the VIX alone.

**Status (23 December 2026):** finished, including the single run on the test period (2020 to 2026). The design was written
down before the results; see [`PLAN.md`](PLAN.md), including its dated amendments.

## Answer

**Asymmetry adds no clear predictive gain beyond recent volatility and the VIX**, in validation or in the test period.
**Without the VIX it does help on the test period**, though the same gain was not clear in validation. This fits the view
that the VIX already contains most of that information. No model clearly beats the VIX alone.

![Differences in pooled PR-AUC with 95% intervals, validation and test](figures/comparisons.png)

## Method in brief

- **Data:** S&P 500 daily prices and the VIX, 1990 to 2026.
- **Calm day:** 20-day volatility below its 80th percentile so far. **Onset:** a calm day followed by 10 days with
  volatility above the 80th percentile. The median onset is a 1.6-fold jump.
- **Validation:** each year from 1998 to 2019 is predicted by models trained only on earlier data, with a 10-day gap and
  settings chosen inside the training data. 3,884 calm days, 426 onset days, 22 volatility episodes.
- **Main test:** the same logistic model with and without the asymmetry features, both including volatility and the VIX.
- **Rule for "better":** higher PR-AUC on average and pooled, a 95% bootstrap interval above zero for the pooled
  difference, and better in more than half of the scored years.

## Validation results

| Model | PR-AUC, yearly mean | PR-AUC, pooled | Cost per 100 days (r = 3) |
|---|---|---|---|
| No skill | 0.274 | 0.110 | |
| Persistence | 0.362 | 0.298 | 29.0 |
| LHAR | 0.489 | 0.442 | 24.7 |
| VIX only | 0.562 | 0.461 | 22.8 |
| Logistic: volatility | 0.516 | 0.466 | 25.1 |
| Logistic: volatility + asymmetry | 0.531 | 0.501 | 22.2 |
| Logistic: volatility + VIX | 0.577 | 0.509 | 23.7 |
| Logistic: volatility + VIX + asymmetry | 0.576 | 0.527 | 22.2 |
| Boosting: volatility + VIX + asymmetry | 0.540 | 0.477 | 22.2 |

| Comparison | Pooled PR-AUC difference (95% interval) | Years better | Passes |
|---|---|---|---|
| **Asymmetry on top of volatility and the VIX** | 0.019 (-0.022 to 0.060) | 8 of 14 | no |
| Asymmetry on top of volatility | 0.035 (-0.014 to 0.095) | 8 of 14 | no |
| Full logistic vs the VIX alone | 0.066 (-0.001 to 0.118) | 10 of 14 | no |
| Boosting vs logistic | -0.050 (-0.095 to 0.008) | 2 of 14 | no |

- **Asymmetry gives no clear ranking gain beyond volatility and the VIX.** A small effect cannot be ruled out with 14
  scored years.
- Asymmetry lowers the cost at some ratios of missed onsets to false alarms (2 and 3) but not at others (1, 5 and 10).
- A deeper drawdown raises the predicted risk in every yearly model. The downside share of variance does not help.
- With the previous day's VIX (the VIX closes 15 minutes after the index), the full logistic does beat the VIX alone:
  0.081 (0.014 to 0.135), 11 of 14 years. The main result is unchanged.
- **Disclosure:** the rule was changed from cost to PR-AUC before any model was run (amendment 3). The main comparison
  fails under both rules; "asymmetry on top of volatility" would have passed the original one.

## Test results (2020 to 2026, run once)

Every model is retrained each year on all earlier data. 1,330 calm days, 139 onset days, 7 volatility episodes; six years
have enough onset days for a yearly score.

| Model | PR-AUC, yearly mean | PR-AUC, pooled | Cost per 100 days (r = 3) |
|---|---|---|---|
| No skill | 0.198 | 0.105 | |
| Persistence | 0.240 | 0.159 | 34.7 |
| LHAR | 0.370 | 0.312 | 26.2 |
| VIX only | 0.392 | 0.322 | 25.9 |
| Logistic: volatility | 0.279 | 0.226 | 31.7 |
| Logistic: volatility + asymmetry | 0.382 | 0.284 | 28.2 |
| Logistic: volatility + VIX | 0.376 | 0.318 | 27.8 |
| Logistic: volatility + VIX + asymmetry | 0.413 | 0.344 | 26.4 |
| Boosting: volatility + VIX + asymmetry | 0.402 | 0.330 | 26.2 |

| Comparison | Pooled PR-AUC difference (95% interval) | Years better | Passes |
|---|---|---|---|
| **Asymmetry on top of volatility and the VIX** | 0.026 (-0.021 to 0.055) | 4 of 6 | no |
| Asymmetry on top of volatility | 0.058 (0.011 to 0.140) | 6 of 6 | yes |
| Full logistic vs the VIX alone | 0.022 (-0.037 to 0.074) | 3 of 6 | no |
| Boosting vs logistic | -0.014 (-0.095 to 0.053) | 3 of 6 | no |

- The validation finding that the full model beats the *previous day's* VIX did not hold up: 0.037 (-0.030 to 0.094).
- At a 10% alert level the full model flagged 5 of 7 episodes, the same as the VIX alone. It flagged the COVID crash only
  one day ahead, and every model missed the episode of November 2026.

![Volatility, predicted probability and alerts over the test period](figures/test_timeline.png)

Alerts mark the 10% highest-scored calm days of the whole test period, so this shows how well the model ranks days. It is
not a rule that could have been followed in real time.

## Limitations

- Few independent events: 22 episodes in validation and 7 in the test. A small gain from asymmetry could go undetected.
- The test period is not blind: its crises are well known, although no model was run on it before the design was locked.
- One market, daily data, and a cost ratio that is an assumption.

## Names used in the code and tables

| Name | Features |
|---|---|
| S | Volatility: 20-day volatility, 5-day / 20-day ratio, high-low range volatility |
| V | Market: the VIX, and implied minus realized variance |
| A | Asymmetry: returns over 1, 5 and 20 days, worst day of 20, drawdown from the 60-day high, downside share of variance |

`S+V+A` uses all three. The main comparison is `S+V+A vs S+V`. `r` is the cost of a missed onset relative to a false alarm.

## Project layout

| Path | Content |
|---|---|
| `PLAN.md` | The design written before the results, and its amendments. The final version is under "Locked design" |
| `src/target.py`, `src/features.py` | Calm days, onset labels and episodes; the features |
| `src/validation.py` | Yearly walk-forward with a 10-day gap and nested tuning |
| `src/models.py`, `src/benchmarks.py` | Logistic regression and boosting; LHAR |
| `src/evaluation.py`, `src/episodes.py` | Metrics, bootstrap intervals and the decision rule; episode detection |
| `src/data.py`, `src/report.py` | Data download; what the scripts share |
| `scripts/` | One script per step, in the order below |
| `tests/` | Look-ahead and scoring tests on synthetic data |
| `tables/`, `figures/` | Every result |

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data                  # public data (Yahoo Finance, FRED, Cboe) to data/raw/
python -m scripts.check_data        # data checks, writes data/processed/daily.parquet
python -m scripts.describe_target   # target and episode statistics
python -m scripts.run_benchmarks    # persistence, VIX, LHAR
python -m scripts.run_logistic      # the main comparison
python -m scripts.run_boosting
python -m scripts.run_robustness
python -m pytest -q
```

The test results in `tables/test_*.csv` come from one run, and `scripts/run_test.py` refuses to repeat it or to run on any
data file other than the original. The market data is not redistributed, so a fresh download can differ slightly from the
one used here (`data/manifest.json`). To run the test procedure on your own download, change `DATA_SHA256` in the script and
remove `tables/test_models.csv`; `python -m scripts.make_figures` then redraws the figures.
