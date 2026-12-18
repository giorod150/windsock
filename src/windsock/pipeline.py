"""Daily job: score the newest forecast once its outcome is published, then issue the next.

Run it locally against a directory instead of S3: python -m windsock.pipeline --dir local-log
"""

import argparse
import datetime as dt
import json
import os
from zoneinfo import ZoneInfo

import pandas as pd

from . import dashboard, ledger, nyse
from .data import load_market_data
from .forecasters import FORECASTERS, VIX_LAG
from .learners import load_learners, save_learners
from .losses import mse, qlike
from .walkforward import WARMUP, history_before, issue, learn, replay

SUMMARY_KEY = "dashboard/summary.json"
MAX_DATA_AGE = 3  # trading days. Staler data fails the run so the CloudWatch alarm fires
NEW_YORK = ZoneInfo("America/New_York")
RUN_AT = dt.time(8, 30)  # New York time, as in the weekday schedule in template.yaml
CHARTED_WEIGHTS = ("hedge", "fixed_share")


def make_record(
    history: pd.DataFrame, learners: dict, scored: dict | None, backfill: bool, now: dt.datetime
) -> dict:
    """Forecasts for the next trading day after `history`, plus the state to continue from."""
    forecasts, weights = issue(history, learners)
    as_of = history.index[-1].date()
    return {
        "as_of": as_of.isoformat(),
        "target": nyse.next_trading_day(as_of).isoformat(),
        "issued_at": now.isoformat(timespec="seconds"),
        "backfill": backfill,
        "forecasts": forecasts,
        "vix_date": history["vix_date"].iloc[-VIX_LAG].date().isoformat(),
        "weights": {name: dict(zip(FORECASTERS, w.tolist())) for name, w in weights.items()},
        "learner_state": save_learners(learners),
        "scored": scored,
    }


def score(forecasts: dict, day: pd.Timestamp, ret: float) -> dict:
    r2 = ret**2
    return {
        "date": day.date().isoformat(),
        "ret": ret,
        "qlike": {model: float(qlike(r2, h)) for model, h in forecasts.items()},
        "mse": {model: float(mse(r2, h)) for model, h in forecasts.items()},
    }


def run(store, data: pd.DataFrame, now: dt.datetime) -> list[str]:
    """Bring the log up to date with `data`. Returns the keys of the records appended."""
    head = ledger.head(store)
    if head is None:
        return [genesis(store, data, now)]
    # the head record carries the learner state, so it and fresh data are all a run needs
    record = json.loads(head)
    learners = load_learners(record["learner_state"])
    new_days = data.index[data.index > pd.Timestamp(record["as_of"])]
    keys = []
    for day in new_days:
        t = data.index.get_loc(day)
        ret = float(data["ret"].iloc[t])
        learn(record["forecasts"], ret, learners)
        # When catching up on several days, every forecast but the last targets a day already
        # in `data`. Its outcome was known when it was issued, so it's marked as backfill.
        backfill = day != new_days[-1]
        record = make_record(
            history_before(data, t + 1),
            learners,
            score(record["forecasts"], day, ret),
            backfill,
            now,
        )
        keys.append(ledger.append(store, record)[0])
    sync_summary(store, now)
    return keys


def sync_summary(store, now: dt.datetime) -> None:
    """Bring dashboard/summary.json up to the log's head.

    The log is the source of truth, so this also repairs a summary left behind by a run that
    died between its two writes.
    """
    summary = json.loads(store.get(SUMMARY_KEY))
    keys = store.keys(ledger.PREFIX)
    # the summary's head, then anything newer
    pending = keys[keys.index(summary["head"]["key"]) :]
    if len(pending) < 2:
        return
    prev = json.loads(store.get(pending[0]))
    for key in pending[1:]:
        raw = store.get(key)
        cur = json.loads(raw)
        phase = "backfill" if prev["backfill"] else "live"
        add_day(
            summary,
            pd.Timestamp(cur["scored"]["date"]),
            prev["forecasts"],
            prev["weights"],
            cur["scored"],
            phase,
        )
        finish_summary(summary, cur, key, ledger.sha256(raw), now)
        prev = cur
    store.put(SUMMARY_KEY, json.dumps(summary).encode(), overwrite=True)


def backtest_summary(rp) -> dict:
    """A dashboard summary of every replayed day, before any live record exists."""
    summary = {
        "live_since": None,
        "records": 0,
        "days": {"date": [], "phase": [], "forecast": {}, "qlike": {}, "mse": {}, "weights": {}},
    }
    for day in rp.forecasts.index:
        forecasts = rp.forecasts.loc[day].to_dict()
        weights = {name: rp.weights[name].loc[day].to_dict() for name in CHARTED_WEIGHTS}
        scored = score(forecasts, day, float(rp.ret[day]))
        add_day(summary, day, forecasts, weights, scored, "backtest")
    return summary


def genesis(store, data: pd.DataFrame, now: dt.datetime, warmup: int = WARMUP) -> str:
    """Replay the full history, then write the first record and the dashboard summary."""
    rp = replay(data, warmup)
    summary = backtest_summary(rp)
    record = make_record(data, rp.learners, None, False, now)
    key, sha = ledger.append(store, record)
    summary["live_since"] = record["target"]
    finish_summary(summary, record, key, sha, now)
    store.put(SUMMARY_KEY, json.dumps(summary).encode(), overwrite=True)
    return key


def upcoming_runs(now: dt.datetime, n: int = 10) -> list[str]:
    """Start times of the next n scheduled runs that fall on NYSE trading days.

    The schedule fires every weekday and the job skips holidays, so these are the runs that
    issue forecasts.
    """
    day = now.astimezone(NEW_YORK).date()
    runs = []
    while len(runs) < n:
        at = dt.datetime.combine(day, RUN_AT, NEW_YORK)
        if at > now and nyse.is_trading_day(day):
            runs.append(at.isoformat())
        day += dt.timedelta(days=1)
    return runs


def publish_backtest(store, fetch, now: dt.datetime, warmup: int = WARMUP) -> dict:
    """Put the backtest on the dashboard before live testing starts.

    Replays the history the way genesis does and writes only the month-level figures the
    Backtest tab shows, to dashboard/backtest.json. The log is never touched. The figures stop
    at the last month end, so publishing again later in the month gives the same numbers.
    """
    if store.keys(ledger.PREFIX):
        return {"skipped": "live testing has started, so the dashboard reads the summary"}
    days = backtest_summary(replay(fetch(), warmup))["days"]
    ends = dashboard.month_ends(days["date"])
    if not ends:
        raise ValueError("the history doesn't reach a month end yet")
    stop = ends[-1] + 1
    figures = dashboard.backtest_figures(days, stop, days["date"][stop])
    figures["runs"] = upcoming_runs(now)
    figures["published_at"] = now.isoformat(timespec="seconds")
    store.put(dashboard.BACKTEST_KEY, json.dumps(figures).encode(), overwrite=True)
    result = {
        "published": dashboard.BACKTEST_KEY,
        "through": figures["last"],
        "first_run": figures["runs"][0],
    }
    print(json.dumps(result))
    return result


def add_day(
    summary: dict, day: pd.Timestamp, forecasts: dict, weights: dict, scored: dict, phase: str
) -> None:
    """Append one scored day (columnar, rounded) to the dashboard summary.

    The summary has no returns, but a day's forecast and loss give the size of that day's move,
    so it stays private like the log. The page only shows the losses at month ends.
    """
    days = summary["days"]
    days["date"].append(day.date().isoformat())
    days["phase"].append(phase)
    for model, h in forecasts.items():
        days["forecast"].setdefault(model, []).append(round(h, 6))
        days["qlike"].setdefault(model, []).append(round(scored["qlike"][model], 6))
        days["mse"].setdefault(model, []).append(round(scored["mse"][model], 6))
    for name in CHARTED_WEIGHTS:
        for forecaster in FORECASTERS:
            days["weights"].setdefault(name, {}).setdefault(forecaster, []).append(
                round(weights[name][forecaster], 4)
            )


def finish_summary(summary: dict, record: dict, key: str, sha: str, now: dt.datetime) -> None:
    summary["records"] += 1
    summary["head"] = {"key": key, "sha256": sha}
    summary["updated_at"] = now.isoformat(timespec="seconds")
    summary["latest"] = {
        k: record[k] for k in ("as_of", "target", "issued_at", "vix_date", "forecasts", "weights")
    }


def data_age(data: pd.DataFrame, now: dt.datetime) -> int:
    """Trading days between the newest observation and today in New York."""
    return nyse.trading_days_between(data.index[-1].date(), now.astimezone(NEW_YORK).date())


def daily_run(store, fetch, now: dt.datetime) -> dict:
    """One scheduled run. `fetch` returns the market data and is only called on trading days.

    On a market holiday there is nothing to score and nothing to forecast, so the run returns
    without touching the log. It still ends normally and counts as a run for the alarms.
    """
    today = now.astimezone(NEW_YORK).date()
    if not nyse.is_trading_day(today):
        result = {"skipped": f"{today} is not an NYSE trading day"}
        print(json.dumps(result))
        return result
    data = fetch()
    keys = run(store, data, now)
    result = {
        "appended": keys,
        "data_through": data.index[-1].date().isoformat(),
        "data_age_days": data_age(data, now),
    }
    print(json.dumps(result))
    if result["data_age_days"] > MAX_DATA_AGE:
        raise RuntimeError(
            f"stale data: newest FRED observation is {result['data_age_days']} trading days old"
        )
    return result


def fetch_fred() -> pd.DataFrame:
    import boto3

    param = boto3.client("ssm").get_parameter(
        Name=os.environ["FRED_KEY_PARAM"], WithDecryption=True
    )
    return load_market_data(param["Parameter"]["Value"])


def handler(event, context):
    """Lambda entry point, invoked by EventBridge Scheduler every weekday."""
    return daily_run(ledger.S3Store(os.environ["BUCKET"]), fetch_fred, dt.datetime.now(dt.UTC))


def backtest_handler(event, context):
    """Entry point of windsock-backtest, run by hand. Its role can't write anything under log/."""
    store = ledger.S3Store(os.environ["BUCKET"])
    return publish_backtest(store, fetch_fred, dt.datetime.now(dt.UTC))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the daily job against a local directory.")
    parser.add_argument("--dir", default="local-log")
    args = parser.parse_args()
    keys = run(
        ledger.LocalStore(args.dir),
        load_market_data(os.environ.get("FRED_API_KEY")),
        dt.datetime.now(dt.UTC),
    )
    print(f"appended {len(keys)} record(s): {keys}")
