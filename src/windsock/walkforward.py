"""Walk-forward replay of the forecasters, one day at a time."""

from dataclasses import dataclass

import pandas as pd

from .forecasters import FORECASTERS

WARMUP = 252  # trading days of history before the first forecast


def history_before(data: pd.DataFrame, t: int) -> pd.DataFrame:
    """Rows before position t, which is everything known when forecasting day t.

    This is the one place the information boundary lives. tests/test_no_lookahead.py checks
    that nothing leaks past it.
    """
    return data.iloc[:t]


def issue(history: pd.DataFrame) -> dict:
    """{model: h} for the day after `history` ends."""
    return {name: forecaster(history) for name, forecaster in FORECASTERS.items()}


@dataclass
class Replay:
    forecasts: pd.DataFrame  # variance forecast per model, indexed by target day
    ret: pd.Series  # return on the target day, in percent
    vix: pd.Series  # VIX known at forecast time (the previous day's close)


def replay(data: pd.DataFrame, warmup: int = WARMUP) -> Replay:
    rows = []
    for t in range(warmup, len(data)):
        forecasts = issue(history_before(data, t))
        rows.append(forecasts)
    days = data.index[warmup:]
    return Replay(
        forecasts=pd.DataFrame(rows, index=days),
        ret=data["ret"].iloc[warmup:],
        vix=data["vix"].shift(1).iloc[warmup:],
    )
