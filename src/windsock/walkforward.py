"""Walk-forward replay of the issue-then-learn loop the live job runs once a day."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .forecasters import FORECASTERS
from .learners import Learner, combine, make_learners
from .losses import qlike

WARMUP = 252  # trading days of history before the first forecast


def history_before(data: pd.DataFrame, t: int) -> pd.DataFrame:
    """Rows before position t, which is everything known when forecasting day t.

    This is the one place the information boundary lives. tests/test_no_lookahead.py checks
    that nothing leaks past it.
    """
    return data.iloc[:t]


def issue(history: pd.DataFrame, learners: dict[str, Learner]) -> tuple[dict, dict]:
    """({model: h}, {learner: weights}) for the day after `history` ends.

    The forecast dict has the forecasters first, then the learners.
    """
    experts = {name: forecaster(history) for name, forecaster in FORECASTERS.items()}
    h = np.array(list(experts.values()))
    weights = {name: learner.weights() for name, learner in learners.items()}
    combined = {name: combine(w, h) for name, w in weights.items()}
    return {**experts, **combined}, weights


def learn(forecasts: dict, ret: float, learners: dict[str, Learner]) -> None:
    losses = qlike(ret**2, np.array([forecasts[name] for name in FORECASTERS]))
    for learner in learners.values():
        learner.update(losses)


@dataclass
class Replay:
    forecasts: pd.DataFrame  # variance forecast per model, indexed by target day
    weights: dict[str, pd.DataFrame]  # learner -> weights over forecasters, by target day
    ret: pd.Series  # return on the target day, in percent
    vix: pd.Series  # VIX known at forecast time (the previous day's close)
    learners: dict[str, Learner]  # state after learning the last day


def replay(data: pd.DataFrame, warmup: int = WARMUP) -> Replay:
    learners = make_learners(len(FORECASTERS))
    rows = []
    weight_rows = []
    for t in range(warmup, len(data)):
        forecasts, weights = issue(history_before(data, t), learners)
        learn(forecasts, float(data["ret"].iloc[t]), learners)
        rows.append(forecasts)
        weight_rows.append(weights)
    days = data.index[warmup:]
    weights = {
        name: pd.DataFrame([w[name] for w in weight_rows], index=days, columns=list(FORECASTERS))
        for name in learners
    }
    return Replay(
        forecasts=pd.DataFrame(rows, index=days),
        weights=weights,
        ret=data["ret"].iloc[warmup:],
        vix=data["vix"].shift(1).iloc[warmup:],
        learners=learners,
    )
