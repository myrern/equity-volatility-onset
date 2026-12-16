# Forecasting volatility onsets in US equities: pre-declared plan

**Status: FROZEN 2026-12-15** (approved by the author; committed before any target, feature or model result was
computed). The plan now changes only through dated amendments at the bottom, each stating which results had been seen
when it was made. The test script refuses to run unless the status
is FINAL (set at step 11, after the model is locked).

## 1. Question

At the close of a **calm** trading day *t*, using only information available at that close, will the S&P 500 be in a
high-volatility state over the next 10 trading days?

1. **Onsets:** can onsets be predicted better than by persistence and by GARCH-type models?
2. **Asymmetric volatility** (main hypothesis): do signed returns, drawdown and the downside share of variance improve
   onset prediction? The term covers both the leverage effect (Black 1976, Christie 1982) and volatility feedback
   (Bekaert and Wu 2000). The study does not try to tell the two mechanisms apart.
3. **The market's own forecast:** does any model add information beyond the VIX?
4. **Generality** (phase 2): does the result hold for the nine original sector SPDR ETFs?

This is not a directional signal: the model predicts the size of future moves, not their sign.

## 2. Data

All series are public. Raw files are cached under `data/raw/`. The pull date, row count, first/last date and sha256
of every file are written to `data/manifest.json`, which is committed.

| Series | Source | Starts | Use |
|---|---|---|---|
| S&P 500 index OHLC (`^GSPC`) | Yahoo Finance | 1990-01-02 | Target, price features, trading calendar |
| SPY, adjusted close | Yahoo Finance | 1993-01-29 | Robustness (dividends included) |
| VIX close (`VIXCLS`) | FRED | 1990-01-02 | Features, benchmarks |
| VIX3M close (`VXVCLS`) | FRED | 2007-12-04 | Sensitivity only |
| VIX9D close | Cboe (`VIX9D_History.csv`) | 2011-01-04 | Sensitivity only |
| FOMC, CPI, payrolls dates | Fed and BLS calendars (copied from the earlier study) | 1994 | Event features |
| XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY | Yahoo Finance | 1998-12-22 | Phase 2 |

- The analysis calendar is the `^GSPC` trading days.
- Implied-volatility series are forward-filled across gaps only, never back-filled.
- Event dates are scheduled in advance, so knowing them at *t* is not look-ahead. The 2025 calendar has one CPI and one
  payrolls release fewer than usual (the October 2025 shutdown). The calendar is used as it stands.
- Known timing issue: the VIX closes at 16:15 ET, 15 minutes after the S&P 500. The main analysis uses the same-day
  close. A pre-declared robustness check lags the VIX one day (§9).

## 3. Target

- Daily log return of the index close: r_t = ln(C_t / C_{t-1}). The price index ignores dividends; SPY total-return
  closes are a robustness check.
- 20-day realized volatility: vol20_t = sqrt(252 · mean(r²) over days t-19..t).
- Forward volatility: fwd_t = sqrt(252/10 · Σ r²_{t+i}, i = 1..10).
- In each fold, from that fold's training rows only:
  - c_calm = 80th percentile of vol20;
  - c_high = 80th percentile of fwd.
- **Calm day:** vol20_t < c_calm.
- **Onset label** (calm days only): y_t = 1 if fwd_t ≥ c_high, else 0.
- **All models are trained and scored on calm days only.** Benchmarks that are fitted to every day (HAR, LHAR, GARCH)
  are still scored only on calm days.
- **Episode:** a day e where vol20 rises to ≥ c_calm after at least 20 consecutive trading days below c_calm. The cutoff
  is taken from the fold that scores e's year.
  - **Detected** if the model alerts on at least one of the 10 trading days before e.
  - **Lead** = the number of trading days from the first alert in that window to e.

These definitions match the earlier USD/NOK study, so results can be compared. Step 4 reports, before any modelling,
the share of calm days, the onset base rate and the episode list. If the base rate on calm days falls outside about
3–15%, or there are fewer than 15 episodes in validation or 4 in the test period, the target is amended
(dated, before modelling).

## 4. Features (fixed sets, no feature search)

All features use data up to and including the close of *t*. Volatility-type columns enter in logs and are standardised
inside the pipeline.

| Set | Features |
|---|---|
| **P** persistence | vol20 |
| **L** asymmetric volatility | P plus ret_1d, ret_5d, ret_20d (log returns); worst_20d = min r over the last 20 days; drawdown_60d = ln(C_t / max C over the last 60 days); down_share_20d = Σ r²·1[r<0] / Σ r² over 20 days (the downside semivariance share, after Patton and Sheppard 2015); vol_ratio = vol5 / vol20; parkinson_20d = sqrt(252 / (4 ln 2) · mean(ln(H/L)²)) over 20 days |
| **V** market | L plus VIX level and vrp = (VIX/100)² − vol20² |
| **E** events | V plus FOMC, CPI and payrolls within the next 10 business days. Trained and scored on rows from 1994 onward |
| T (sensitivity) | V plus VIX/VIX3M (folds from 2009) and VIX9D/VIX (folds from 2012) |

If step 3 shows the high-low data in `^GSPC` is unreliable for some period, parkinson_20d is removed from set L by an
amendment before modelling.

## 5. Benchmarks

Each benchmark is refitted in every fold on training rows only and turned into a probability of the onset label.

1. **Persistence:** score = vol20. Its cost uses a cutoff tuned on all earlier years' out-of-fold scores.
2. **VIX rule:** alert when VIX > 20 (the common practitioner band). For PR-AUC the score is the VIX level.
3. **VIX logistic:** logistic regression on log VIX. **This is the reference model that the challengers must beat.**
4. **HAR** (Corsi 2009): least squares of ln fwd on ln of daily, weekly (5-day) and monthly (22-day) realized volatility.
5. **LHAR** (Corsi and Renò 2012): HAR plus the daily, weekly and monthly averages of negative returns, min(r, 0).
6. **GJR-GARCH(1,1)** with Student-t errors (`arch`), fitted to training returns once per fold, then filtered forward with
   fixed parameters. The score is ln of the 10-day volatility forecast.

HAR, LHAR and GJR give a log-volatility forecast ŷ. It is mapped to a probability by
p = 1 − Φ((ln c_high − ŷ) / σ̂), where σ̂ is the residual standard deviation of ln fwd − ŷ on the training rows
(as in the earlier study).

## 6. Challenger models

| Model | Feature sets | Grid (chosen by nested CV) |
|---|---|---|
| Logistic regression, L2 | P, L, V, E | C ∈ {0.01, 0.1, 1, 10} |
| HistGradientBoosting | L, V | learning rate ∈ {0.03, 0.1} × max depth ∈ {2, 3, 4} × min leaf ∈ {50, 200} |

- **Boosting tree count:** chronological early stopping (last 20% of training rows, 10-row purge, budget 2,000 trees),
  then a refit on all rows.
- **Nested CV:** inside each outer fold, the inner folds are the last three years of that fold's training period, each
  predicted by a model trained on the years before it (same purge). The setting with the best mean inner PR-AUC is
  refitted on the full outer training set.
- **Edge rule:** if the most frequently chosen value sits at the edge of its grid, the grid is extended one step in that
  direction, once (C × 10 or ÷ 10; depth ± 1; min leaf × 2 or ÷ 2). The extension is logged.

## 7. Validation and test

- **Validation:** purged expanding walk-forward by calendar year, **1998 to 2019** (22 folds). Each fold trains on all
  rows from the start of the data to 10 trading days before 1 January of the validation year. A year is scored if it has
  at least 10 positive calm days; pooled metrics use all validation calm days.
- **Test:** 2020-01-01 to the last labelled day of the data pull. It is read once, by `scripts/read_test_set.py`. The
  script checks the data hash, refuses to run unless this file says FINAL, and refuses to run twice.
- **The test is a walk-forward, not a single frozen fit.** At each year end of the test period (2020, 2021, ...) the
  whole locked *procedure* is re-run on all data up to ten trading days before the next year: label cutoffs
  recomputed, nested CV re-selects the hyperparameters from the locked grid, and the model is refitted. The same applies
  to every benchmark. Each test year is therefore predicted exactly as each validation year was. What is locked is
  the procedure (features, model family, grid, rules), not one set of fitted parameters.
- Every model and benchmark is reported on the test set. Nothing is selected on the test set.

## 8. Metrics and decision

- **Primary:**
  - Onset PR-AUC on calm days: mean over scored years ± SE, and pooled.
  - Episode detection rate and median lead at a fixed alert budget: each model alerts on its top 10% of calm days, with
    the threshold set on earlier years' out-of-fold scores.
- **Secondary:**
  - Brier score and a calibration curve.
  - Cost per 100 calm days at **r = 3** (false alarm 1, missed onset day 3; alert when p ≥ 1/(1+r)), with r ∈ {1, 2, 3, 5, 10}
    as sensitivity. r = 3 is an illustrative assumption: a missed onset unhedged costs more than an unnecessary hedge.
    It matches the earlier study.
  - False-alarm days per year.
- **Uncertainty:** 60-day moving-block bootstrap of differences (10,000 resamples, seed 42).
- **Adoption rule** (against the VIX logistic): a challenger is adopted if
  (1) its mean and pooled PR-AUC are both higher;
  (2) its cost at r = 3 is lower, with a bootstrap interval of the saving that excludes zero;
  (3) it is better in more than half of the scored years.
  - If several challengers pass, the highest mean PR-AUC wins. A simpler model within one paired SE is preferred.
  - If none passes, the conclusion is that no model beats the VIX on onsets. The logistic V model is then carried to the
    test as the main challenger, and the VIX logistic stays the headline model.
  - The same rule is also reported against LHAR.

## 9. Robustness (all declared now, reported whatever the outcome)

- VIX lagged one trading day.
- SPY adjusted closes instead of `^GSPC` for the target and price features.
- 90th instead of 80th percentile for c_high.
- Term-structure set T on its shorter samples.
- The cost curve over r.

## 10. Declared expectations

- **RQ1:** challengers beat persistence and GJR-GARCH on onset PR-AUC. The margin is modest.
- **RQ2:** L beats P, mainly through returns and drawdown. down_share_20d adds little (the out-of-sample evidence for
  semivariance is mixed).
- **RQ3:** the gain over the VIX logistic is small, and probably does not pass the adoption rule. VIX/VIX3M adds
  little on calm days (inversion is a feature of stress peaks, not onsets). VIX9D/VIX may add a little.
  Event flags add a little.
- Boosting is close to the logistic.
- Most episodes are detected late or not at all. The median lead is short (under 5 days).
- **Phase 2:** results are similar across sectors and weakest for defensive sectors (XLP, XLU).

## 11. Phase 2: sector ETFs (design fixed now, run after the S&P 500 test read)

- Same target, with cutoffs per ETF.
- One pooled logistic model (feature set V, with the VIX as the market factor) with ETF dummies, against a pooled VIX
  logistic with ETF dummies.
- Validation 2004–2019; test from 2020, read once.

## 12. Known limitations (stated in advance)

- **The test period is not blind:** COVID (2020), 2022, August 2024 and April 2025 are well known. S&P 500 data for
  2014–2023 was also examined in earlier work, with a different model. The protection is that every choice here is
  fixed before any result.
- Realized volatility comes from daily closes, not intraday data.
- One market in phase 1. ETFs only in phase 2, with no single stocks, so there is no survivorship issue.

## 13. Related work

- Black (1976); Christie (1982): leverage effect.
- Bekaert and Wu (2000), *Review of Financial Studies*: volatility feedback dominates leverage.
- Corsi (2009): HAR. Corsi and Renò (2012), *Journal of Business and Economic Statistics*: LHAR, persistent leverage
  effect in S&P 500 volatility.
- Patton and Sheppard (2015), *Review of Economics and Statistics*: negative semivariance predicts future volatility.
  Later work finds the out-of-sample gain is not always significant.
- Glosten, Jagannathan and Runkle (1993): GJR-GARCH.
- Cboe on the VIX term structure: backwardation occurs less than 20% of the time since 2010.
- CFA Institute (2024): the VIX overestimated realized volatility by about 4 points on average since 1990, and lagged
  realized volatility in 2008.
- Carr, Wu and Zhang (2019): predicting the gap between realized volatility and the VIX.
- Recent ML work on S&P 500 volatility (Blake, Gandhi and Jakkula 2025; Kılıç 2025) forecasts the level of realized
  volatility. This study classifies onsets on calm days and measures lead time.

## Amendments

### Amendment 1 (2026-12-16): narrowed scope

**Seen when made:** only the data pull (row counts and date ranges, step 2). No return, volatility, target, feature or
model result had been computed. Reason: keep the study to one question and a short model ladder (a lesson from earlier
work, where breadth diluted the main result). This amendment overrides the sections above where they differ.

- **One question:** do asymmetric-volatility features predict S&P 500 volatility onsets beyond the VIX? §1 RQ1 (beating
  persistence) and RQ2 (L against P) remain as steps of the ladder; **RQ4 and §11 (sector ETFs) are removed.**
- **Challengers (§6):** logistic regression on P, L and V; HistGradientBoosting on V only. Removed: logistic on E,
  boosting on L. The boosting grid is unchanged.
- **Feature sets (§4):** P, L and V only. **Removed: E (events) and T (VIX3M, VIX9D).**
- **Benchmarks (§5):** persistence, LHAR and the VIX logistic (still the reference model). **Removed: the VIX > 20 rule,
  HAR and GJR-GARCH.** LHAR is mapped to a probability as described in §5.
- **Robustness (§9):** the VIX lagged one trading day, and the cost curve over r. **Removed: SPY instead of `^GSPC`, the
  90th-percentile cutoff, the set T.**
- **Data (§2):** only `^GSPC` OHLC and the VIX are used. The Cboe VIX is kept only to cross-check the FRED series in step
  3. SPY, the sector ETFs, VIX3M, VIX9D and the event calendar are removed from the pull.
- **Expectations (§10):** unchanged for the parts that remain.
