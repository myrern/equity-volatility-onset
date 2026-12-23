# Forecasting volatility onsets in US equities

At the close of a calm trading day, will the S&P 500 turn volatile over the next 10 trading days? Volatility is known to
rise more after falls than after gains. This project tests whether that asymmetry (signed returns, drawdown, the
downside share of variance) helps predict volatility onsets **beyond recent volatility and the VIX**, with logistic
regression and gradient boosting against persistence, the LHAR model and the VIX alone.

**Status:** in progress. The design is pre-declared in [`PLAN.md`](PLAN.md).

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data                  # public data (Yahoo Finance, FRED, Cboe) to data/raw/
python -m scripts.check_data        # data checks, writes data/processed/daily.parquet
python -m scripts.describe_target   # target and episode statistics
python -m pytest -q
```
