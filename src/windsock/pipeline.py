"""Daily job: score the newest forecast once its outcome is published, then issue the next.

Run it locally against a directory instead of S3: python -m windsock.pipeline --dir local-log
"""

import argparse
import datetime as dt
import json
import os
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import ledger
from .data import load_market_data
from .forecasters import FORECASTERS
from .learners import load_learners, save_learners
from .losses import mse, qlike
from .walkforward import WARMUP, history_before, issue, learn, replay

MAX_DATA_AGE = 3  # business days. Staler data fails the run
NEW_YORK = ZoneInfo("America/New_York")


def make_record(
    history: pd.DataFrame, learners: dict, scored: dict | None, backfill: bool, now: dt.datetime
) -> dict:
    """Forecasts for the next trading day after `history`, plus the state to continue from."""
    forecasts, weights = issue(history, learners)
    as_of = history.index[-1].date()
    return {
        "as_of": as_of.isoformat(),
        "target": str(np.busday_offset(as_of, 1, roll="forward")),
        "issued_at": now.isoformat(timespec="seconds"),
        "backfill": backfill,
        "forecasts": forecasts,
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
    return keys


def genesis(store, data: pd.DataFrame, now: dt.datetime, warmup: int = WARMUP) -> str:
    """Replay the full history, then write the first record."""
    rp = replay(data, warmup)
    record = make_record(data, rp.learners, None, False, now)
    return ledger.append(store, record)[0]


def data_age(data: pd.DataFrame, now: dt.datetime) -> int:
    """Business days between the newest observation and today in New York."""
    return int(np.busday_count(data.index[-1].date(), now.astimezone(NEW_YORK).date()))


def handler(event, context):
    """Lambda entry point."""
    import boto3

    param = boto3.client("ssm").get_parameter(
        Name=os.environ["FRED_KEY_PARAM"], WithDecryption=True
    )
    data = load_market_data(param["Parameter"]["Value"])
    now = dt.datetime.now(dt.UTC)
    keys = run(ledger.S3Store(os.environ["BUCKET"]), data, now)
    result = {
        "appended": keys,
        "data_through": data.index[-1].date().isoformat(),
        "data_age_days": data_age(data, now),
    }
    print(json.dumps(result))
    if result["data_age_days"] > MAX_DATA_AGE:
        raise RuntimeError(
            f"stale data: newest FRED observation is {result['data_age_days']} business days old"
        )
    return result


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
