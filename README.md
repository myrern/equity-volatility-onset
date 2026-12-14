# Forecasting volatility onsets in US equities

At the close of a calm trading day, will the S&P 500 turn volatile over the next 10 trading days? This project tests
whether classical machine learning, with asymmetric-volatility features (signed returns, drawdown, downside
semivariance), can predict volatility onsets better than persistence, HAR/LHAR, GJR-GARCH and the VIX.

**Status:** in progress. The design is pre-declared in [`PLAN.md`](PLAN.md); progress is logged in
[`BUILD_LOG.md`](BUILD_LOG.md).

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.data          # downloads public data (Yahoo Finance, FRED, Cboe) to data/raw/
.venv/bin/python -m pytest -q tests
```
