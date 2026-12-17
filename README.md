# Live Volatility Forecasting with Online Model Selection

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

A serverless AWS pipeline that forecasts next-day S&P 500 volatility every weekday before
the open. Four standard forecasters each make a forecast, and online model-selection
methods (Hedge, Fixed-Share and a few controls) learn how to weight them. The forecasts are
scored once the close is published. Every forecast goes into an append-only log in S3
where each record stores the SHA-256 of the one before it, so editing a past record breaks
the chain.

## Run locally

Needs Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
python -m windsock.report                 # backtest -> results.md, docs/*.png
```
