# Live Volatility Forecasting with Online Model Selection

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

A serverless AWS pipeline that forecasts next-day S&P 500 volatility every weekday before
the open. Four standard forecasters each make a forecast, and online model-selection
methods (Hedge, Fixed-Share and a few controls) learn how to weight them. The forecasts are
scored once the close is published. Every forecast goes into an append-only log in S3
where each record stores the SHA-256 of the one before it, so editing a past record breaks
the chain.

## Results

Walk-forward backtest over the full FRED history. Each forecast only uses data up to the
previous trading day. QLIKE is `log(h) + r^2/h` and MSE is `(r^2 - h)^2`, where h is the
variance forecast and r the daily return in percent. Lower is better for both. The
interval is a 95% stationary block bootstrap CI for the difference in mean QLIKE against
the best single forecaster, picked in hindsight.

<!-- results:start -->
| Model | Mean QLIKE | Mean MSE | ΔQLIKE vs best fixed, 95% CI |
|---|---:|---:|---:|
| EWMA (λ = 0.94) | 1.0145 | 29.64 |  |
| GARCH(1,1) | 0.9736 | 25.64 | best fixed |
| 21-day rolling | 1.0632 | 31.72 |  |
| VIX-implied | 0.9754 | 27.70 |  |
| Hedge | 0.9699 | 27.72 | -0.0038 [-0.0528, +0.0422] |
| Fixed-Share | 0.9481 | 26.70 | -0.0255 [-0.0634, +0.0047] |
| Follow-the-leader | 1.0212 | 27.80 | +0.0475 [-0.0141, +0.1046] |
| Random switching | 0.9899 | 25.59 | +0.0162 [-0.0492, +0.0749] |
| Uniform average | 0.9492 | 27.60 | -0.0244 [-0.0542, +0.0024] |

2,259 forecast days, 2017-12-20 to 2026-12-16. Full tables in [results.md](results.md).
<!-- results:end -->

![Cumulative regret](docs/regret.png)

## Run locally

Needs Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
python -m windsock.report                 # backtest -> results.md, docs/*.png, this README's table
python -m windsock.pipeline --dir local-log   # run the live job against a local folder
```
