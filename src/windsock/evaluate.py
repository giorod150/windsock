"""Scoring for the backtest replay."""

import numpy as np
import pandas as pd

from .forecasters import FORECASTERS
from .walkforward import Replay

# regime is set by VIX at forecast time (previous close), so the split uses no future data
REGIMES = {"calm": (0, 20), "elevated": (20, 30), "high": (30, np.inf)}


def daily_losses(rp: Replay, loss) -> pd.DataFrame:
    """Loss per model per day, plus best_fixed, the forecaster with the lowest total loss.

    best_fixed is picked with hindsight, so it's only useful as a benchmark.
    """
    r2 = rp.ret.to_numpy()[:, None] ** 2
    losses = pd.DataFrame(
        loss(r2, rp.forecasts.to_numpy()), index=rp.forecasts.index, columns=rp.forecasts.columns
    )
    losses["best_fixed"] = losses[best_fixed_name(losses)]
    return losses


def best_fixed_name(losses: pd.DataFrame) -> str:
    return losses[list(FORECASTERS)].sum().idxmin()


def regime_masks(vix: pd.Series) -> dict[str, np.ndarray]:
    masks = {"all": np.ones(len(vix), dtype=bool)}
    for name, (lo, hi) in REGIMES.items():
        masks[name] = ((vix >= lo) & (vix < hi)).to_numpy()
    return masks


def mean_by_regime(losses: pd.DataFrame, masks: dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame({name: losses[mask].mean() for name, mask in masks.items()})


def regret(losses: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Each model's cumulative loss minus the best forecaster's cumulative loss as of that day."""
    cumulative = losses.cumsum()
    return cumulative[models].sub(cumulative[list(FORECASTERS)].min(axis=1), axis=0)
