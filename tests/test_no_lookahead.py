"""A forecast for day t may only use data through day t-1.

Overwrite every row from day k on with garbage, rerun the backtest, and check that every
forecast and learner weight for days up to and including k comes out identical. The last
test plants an off-by-one leak to show the check catches it.
"""

import numpy as np
import pandas as pd
import pytest

from windsock import walkforward
from windsock.forecasters import FORECASTERS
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


def test_planted_leak_is_caught(market, monkeypatch):
    # off by one: the forecasters also see row t
    monkeypatch.setattr(walkforward, "history_before", lambda data, t: data.iloc[: t + 1])
    moved = moved_through(market, WARMUP + 25)
    assert set(FORECASTERS) <= set(moved) and "hedge" in moved
