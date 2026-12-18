"""A forecast for day t may only use data through day t-1.

Overwrite every row from day k on with garbage, rerun the backtest and the live pipeline, and
check that every forecast and learner weight for days up to and including k comes out
identical. The last test plants an off-by-one leak to show the check catches it.
"""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from windsock import ledger, pipeline, walkforward
from windsock.walkforward import replay

WARMUP = 200  # shorter than production so the GARCH refits stay quick


def corrupt_from(data: pd.DataFrame, k: int) -> pd.DataFrame:
    bad = data.copy()
    rng = np.random.default_rng(99)
    m = len(bad) - k
    bad.iloc[k:, bad.columns.get_loc("ret")] = rng.normal(0, 25, m)
    bad.iloc[k:, bad.columns.get_loc("vix")] = rng.uniform(60, 150, m)
    bad.iloc[k:, bad.columns.get_loc("close")] = rng.uniform(1, 10, m)
    return bad


def moved_through(data: pd.DataFrame, k: int) -> list[str]:
    """Models whose forecasts or weights for days <= k change when rows >= k are corrupted."""
    day = data.index[k]
    clean = replay(data, WARMUP)
    dirty = replay(corrupt_from(data, k), WARMUP)
    moved = []
    for m in clean.forecasts:
        if not np.array_equal(clean.forecasts.loc[:day, m], dirty.forecasts.loc[:day, m]):
            moved.append(m)
    for m in clean.weights:
        if not np.array_equal(clean.weights[m].loc[:day], dirty.weights[m].loc[:day]):
            moved.append(f"{m} weights")
    return moved


@pytest.mark.parametrize("offset", [0, 25, 59])
def test_backtest_ignores_future_rows(market, offset):
    assert moved_through(market, WARMUP + offset) == []


def test_truncation_changes_nothing(market):
    k = WARMUP + 30
    full = replay(market, WARMUP)
    cut = replay(market.iloc[: k + 1], WARMUP)
    pd.testing.assert_frame_equal(full.forecasts.loc[: market.index[k]], cut.forecasts)


def test_vix_from_the_day_before_is_not_used(market):
    # the forecast for day k+1 sees returns through day k but VIX only through day k-1
    k = WARMUP + 25
    bad = market.copy()
    bad.iloc[k:, bad.columns.get_loc("vix")] = 99.0
    clean = replay(market, WARMUP).forecasts
    dirty = replay(bad, WARMUP).forecasts
    pd.testing.assert_frame_equal(
        clean.loc[: market.index[k + 1]], dirty.loc[: market.index[k + 1]]
    )
    assert clean.loc[market.index[k + 2], "vix"] != dirty.loc[market.index[k + 2], "vix"]


def test_live_pipeline_ignores_future_rows(market, tmp_path):
    now = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    k = WARMUP + 40  # first corrupted row
    logs = {}
    for name, data in {"clean": market, "dirty": corrupt_from(market, k)}.items():
        store = ledger.LocalStore(tmp_path / name)
        pipeline.genesis(store, data.iloc[: WARMUP + 20], now, warmup=WARMUP)
        for j in range(WARMUP + 21, len(data) + 1):
            pipeline.run(store, data.iloc[:j], now)
        logs[name] = [json.loads(store.get(key)) for key in store.keys(ledger.PREFIX)]
    first_dirty = market.index[k].date().isoformat()
    checked = 0
    for clean, dirty in zip(logs["clean"], logs["dirty"]):
        if clean["as_of"] < first_dirty:  # these records forecast day k or earlier
            assert clean["forecasts"] == dirty["forecasts"], clean["as_of"]
            assert clean["weights"] == dirty["weights"], clean["as_of"]
            checked += 1
    assert checked == k - WARMUP - 19


def test_planted_leak_is_caught(market, monkeypatch):
    # off by one: the forecasters also see row t
    monkeypatch.setattr(walkforward, "history_before", lambda data, t: data.iloc[: t + 1])
    moved = moved_through(market, WARMUP + 25)
    # VIX is lagged two days, so a one-row leak only reaches the return-based forecasters
    assert {"ewma", "garch", "rolling21", "hedge"} <= set(moved)
