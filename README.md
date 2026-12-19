# Live Volatility Forecasting with Online Model Selection

**[Live dashboard →](https://7wn576b5lhjs7rsruim3xwm7jy0nlafj.lambda-url.us-east-2.on.aws/)**

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

A serverless AWS pipeline that forecasts next-day S&P 500 volatility every trading day before
the open. Four standard forecasters each make a forecast, and online model-selection
methods (Hedge, Fixed-Share and a few controls) learn how to weight them. The forecasts are
scored once the close is published. Every forecast goes into an append-only log in S3
where each record stores the SHA-256 of the one before it, so editing a past record breaks
the chain.

## Architecture

```mermaid
flowchart LR
    sched["EventBridge Scheduler<br/>weekdays 08:30 New York"] --> upd["Lambda container<br/>windsock-update"]
    ssm[("SSM Parameter Store<br/>/windsock/fred-api-key")] -. FRED key .-> upd
    fred["FRED API<br/>SP500 + VIXCLS"] --> upd
    upd -- "score yesterday,<br/>append today's record" --> s3[("S3, versioned<br/>windsock-&lt;account&gt;-&lt;region&gt;<br/>log/ hash-chained records<br/>dashboard/summary.json<br/>dashboard/backtest.json")]
    bt["Lambda container<br/>windsock-backtest<br/>run once before go-live"] -- "month-level figures" --> s3
    s3 --> dash["Lambda<br/>windsock-dashboard"]
    dash --> url(("Function URL<br/>public dashboard"))
    upd -. "Errors, Invocations" .-> cw["CloudWatch alarms"] --> sns["SNS windsock-alerts"] --> mail(["email"])
```

`windsock-update` runs each weekday morning. On an NYSE holiday it exits straight away,
which still counts as a successful run. Otherwise it reads the newest log record, which
holds the learners' state, pulls fresh closes and VIX from FRED, scores the pending forecast
against the realized return and updates the learners. Then it appends a record with the
forecasts for the next trading day. `windsock-dashboard` renders `dashboard/summary.json`
as one page with two tabs: the backtest's results, and the live forecasts since go-live.

Before the first live run there is no summary yet. `windsock-backtest` fills the gap: it
replays the history with the same code and writes only the Backtest tab's month-level
figures, through the last month end, to `dashboard/backtest.json`, along with the times of
the next scheduled runs. Until the summary exists the dashboard shows that backtest, and
the Live tab says when live testing starts. Its role can write that one key and nothing
else, so it can't touch the log.

## Results

Walk-forward backtest over the full FRED history. Each forecast uses returns up to the
previous trading day and the VIX close from two trading days back, which is what the 08:30
job has. QLIKE is `log(h) + r^2/h` and MSE is `(r^2 - h)^2`, where h is the
variance forecast and r the daily return in percent. Lower is better for both. The
interval is a 95% stationary block bootstrap CI for the difference in mean QLIKE against
the best single forecaster, picked in hindsight.

<!-- results:start -->
| Model | Mean QLIKE | Mean MSE | ΔQLIKE vs best fixed, 95% CI |
|---|---:|---:|---:|
| EWMA (λ = 0.94) | 1.0145 | 29.64 |  |
| GARCH(1,1) | 0.9736 | 25.64 | best fixed |
| 21-day rolling | 1.0632 | 31.72 |  |
| VIX-implied | 0.9913 | 27.68 |  |
| Hedge | 0.9773 | 27.81 | +0.0037 [-0.0397, +0.0425] |
| Fixed-Share | 0.9568 | 25.90 | -0.0168 [-0.0469, +0.0113] |
| Follow-the-leader | 0.9983 | 28.18 | +0.0246 [-0.0245, +0.0719] |
| Random switching | 0.9990 | 25.69 | +0.0253 [-0.0337, +0.0781] |
| Uniform average | 0.9540 | 27.51 | -0.0196 [-0.0487, +0.0054] |

2,259 forecast days, 2017-12-20 to 2026-12-16. Full tables in [results.md](results.md).
<!-- results:end -->

![Cumulative regret](docs/regret.png)

## How it works

- [data.py](src/windsock/data.py): FRED `SP500` and `VIXCLS`, with daily log returns from
  consecutive closes.
- [forecasters.py](src/windsock/forecasters.py): EWMA with lambda = 0.94, GARCH(1,1) refit
  daily with `arch`, a 21-day rolling variance, and VIX-implied variance (`VIX^2 / 252`) from the
  VIX close two trading days before the forecast day.
- [learners.py](src/windsock/learners.py): Hedge and Fixed-Share with eta = 0.1 and
  alpha = 0.01, both set before running the backtest. Uniform average, follow-the-leader
  and random switching (seed 7) are controls. The best fixed forecaster in hindsight is
  the benchmark.
- [walkforward.py](src/windsock/walkforward.py): the issue, score, learn loop. The
  backtest and the live job both use it.
- [evaluate.py](src/windsock/evaluate.py) and [report.py](src/windsock/report.py): QLIKE,
  MSE, cumulative regret, VIX regimes and the stationary block bootstrap.
- [pipeline.py](src/windsock/pipeline.py): the live job. If it missed days it catches up
  one day at a time. The first run (genesis) replays the full history.
- [nyse.py](src/windsock/nyse.py): the NYSE holiday calendar, used for forecast dates,
  holiday skips and the stale-data check.
- [ledger.py](src/windsock/ledger.py): one JSON record per trading day at
  `log/<date>.json`, each holding the SHA-256 of the previous record.
- [dashboard.py](src/windsock/dashboard.py): an HTML page with no dependencies, served
  from a Function URL.

The learners weight forecasters by QLIKE and combine them in precision space,
`h = 1 / sum(w_i / h_i)`. QLIKE is convex in 1/h, so the combined forecast's loss is at
most the weighted average of the forecasters' losses. That average is what the regret
bounds are about.

[tests/test_no_lookahead.py](tests/test_no_lookahead.py) checks for lookahead. It
overwrites every row from day *t* on with garbage, then requires every forecast and
learner weight for days up to *t* to come out identical. It does this for both the
backtest and the live pipeline. A planted off-by-one leak makes it fail.

Log records are written with S3 conditional puts (`If-None-Match: *`). The bucket policy
denies unconditional writes and all deletes under `log/`, and the bucket is versioned. If
a record is edited or removed anyway, the hash chain breaks from that point on. To check
the chain:

```bash
python -m windsock.ledger --bucket windsock-<account>-<region>
```

## Run locally

Needs Python 3.12. You don't need a FRED key locally. Without `FRED_API_KEY` set, the code
reads FRED's public CSV download of the same series. The deployed job always uses the API
key.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                                    # ~10 s
python -m windsock.report                 # backtest -> results.md, docs/*.png, this README's table
python -m windsock.pipeline --dir local-log   # run the live job against a local folder
```

## Deploy

Deploys run from GitHub Actions. The workflow signs in to AWS through OIDC, so no AWS keys
are stored in GitHub. Everything below is done in the AWS console and the GitHub web UI.

The stack is set up for us-east-2 (US East, Ohio), the Region of the project account it
runs in. Accounts made with AWS's project-based sign-up live in one Region that AWS picks,
and can't create resources in other Regions unless advanced features are turned on. The
console has no Region selector on those accounts, but a few pages can show another Region,
so check that the console says US East (Ohio) before steps 1 and 2. To deploy somewhere
else, change `AWS_REGION` in `.github/workflows/deploy.yml` and `region` in
`samconfig.toml` together, since `sam deploy` takes the Region from `samconfig.toml`.

1. Store the FRED API key. In Systems Manager, open Parameter Store and choose Create
   parameter. Name it `/windsock/fred-api-key`, keep the Standard tier, pick SecureString
   with the default `alias/aws/ssm` key, paste the key as the value and create it.
   CloudFormation can't create SecureStrings, which is why this step is manual.
2. Create the deploy role. In CloudFormation, choose Create stack with new resources,
   upload `deploy-role.yaml` and name the stack `windsock-github-deploy`. If the account
   already has a GitHub OIDC provider (`token.actions.githubusercontent.com` under IAM
   identity providers), set `CreateOidcProvider` to `false`. Tick the box acknowledging
   named IAM resources and create the stack. Project accounts only allow IAM roles for
   programmatic access, which is all this role is for: only the workflow assumes it.
3. In the GitHub repo, go to Settings > Secrets and variables > Actions. Under Secrets, add
   a repository secret `AWS_DEPLOY_ROLE_ARN` with the `RoleArn` output of the stack from
   step 2. Under Variables, add a repository variable `ALERT_EMAIL` (where alarm emails go).
4. Run the `deploy` workflow from the Actions tab, on `main`. It runs the tests, builds the
   image and deploys the `windsock` stack. The dashboard URL is printed at the end and is
   also the `DashboardUrl` output of the stack.
5. Confirm the SNS subscription email that arrives after the first deploy.
6. Run the `publish-backtest` workflow from the Actions tab, on `main`, so the dashboard
   shows the backtest before the first scheduled run. It takes a few minutes. Running it
   again in the same month gives the same figures, and once the log has started it does
   nothing.

The first scheduled run (08:30 New York time on the next trading day) writes the genesis
record. It replays the full history, so it takes 2-3 minutes; later runs take about 15 s.

The role in `deploy-role.yaml` can only be assumed from this repo's `main` branch. It can
manage the `windsock` stack and the resources in it, and invoke `windsock-backtest` for
the `publish-backtest` workflow, and nothing else. It can't invoke `windsock-update`, the
function that writes the log. Roles it creates
must carry the `windsock-boundary` permissions boundary, which limits them to the job's
own logs, bucket, FRED key parameter and functions.

GitHub's OIDC tokens name the repo by owner and repo ID as well as by name, and the trust
condition in `deploy-role.yaml` matches that. To deploy from a fork, change it to
`repo:<owner>@<owner id>/<repo>@<repo id>:ref:refs/heads/main`. The prefix is shown by
`gh api repos/<owner>/<repo>/actions/oidc/customization/sub`.

Two alarms send email through the SNS topic:

- `windsock-update-failed`: the job raised an error. Stale FRED data (more than 3
  trading days old) counts as an error. Holiday runs end normally.
- `windsock-update-not-running`: the job hasn't run for 4 days in a row.

Running costs are in or near the AWS free tier: one container run of about 15 s per
trading day, a few MB in S3, an ECR image of a few hundred MB and two alarms. Expect well
under $1 a month. The dashboard URL is public, so heavy traffic would add Lambda requests
at about $0.20 per million.

On a Free plan account, upgrade to the Paid plan before the Free plan ends (six months
after sign-up, or sooner if the credits run out). AWS closes Free plan accounts when the
plan ends, which stops the daily job. If the account has a spend limit, AWS blocks Lambda
invocations as spending nears it, which stops both the daily job and the dashboard.

To tear down, delete the `windsock` stack in CloudFormation. The data bucket is kept.
Log records can't be deleted while the bucket policy is in place, so to remove everything,
delete the bucket policy first, then empty and delete the bucket. Then empty the artifact
bucket and delete the `windsock-github-deploy` stack.

## Repository layout

```
src/windsock/     package (data, forecasters, learners, walk-forward, evaluation, pipeline, NYSE calendar, ledger, dashboard)
tests/            pytest suite, including the no-lookahead test
template.yaml     AWS SAM template (stack, bucket, functions, schedule, alarms)
deploy-role.yaml  CloudFormation for the GitHub deploy role, its boundary, artifact bucket and ECR repo
Dockerfile        container image for windsock-update and windsock-backtest
results.md        full backtest tables and plots (generated)
docs/             plots (generated)
.github/          CI on every push, manual deploy and publish-backtest workflows
```
