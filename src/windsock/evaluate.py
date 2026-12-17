"""Scoring for the backtest replay."""

import numpy as np
import pandas as pd
from arch.bootstrap import optimal_block_length

from .forecasters import FORECASTERS
from .learners import Learner, combine
from .losses import qlike
from .walkforward import Replay

# regime is set by the VIX close the forecasts used (Replay.vix), so the split uses no future data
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


def stationary_bootstrap_indices(
    n: int, mean_block: float, reps: int, rng: np.random.Generator
) -> np.ndarray:
    """Politis and Romano (1994) stationary bootstrap.

    Each block starts at a uniform random index and has a geometric length with mean
    `mean_block`. Blocks wrap around the end of the sample.
    """
    t = np.arange(n)
    starts_block = rng.random((reps, n)) < 1.0 / mean_block
    starts_block[:, 0] = True
    # where the current block began
    block_begin = np.maximum.accumulate(np.where(starts_block, t, 0), axis=1)
    origin = np.take_along_axis(rng.integers(0, n, size=(reps, n)), block_begin, axis=1)
    return (origin + t - block_begin) % n


def bootstrap_ci(
    d: np.ndarray,
    masks: dict[str, np.ndarray],
    reps: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> dict:
    """(mean, lo, hi) of d in each regime, with percentile CIs from one shared set of resamples.

    Whole-sample paths are resampled and then split by regime, which keeps the serial
    dependence in d. The mean block length is the Politis-White (2004) automatic choice.
    """
    block = max(1.0, float(optimal_block_length(d)["stationary"].iloc[0]))
    idx = stationary_bootstrap_indices(len(d), block, reps, np.random.default_rng(seed))
    tail = (1 - level) / 2
    out = {}
    for name, mask in masks.items():
        # a resample can miss a small regime entirely (0/0), and nanquantile skips those
        with np.errstate(invalid="ignore", divide="ignore"):
            means = np.where(mask, d, 0.0)[idx].sum(axis=1) / mask[idx].sum(axis=1)
        lo, hi = np.nanquantile(means, [tail, 1 - tail])
        out[name] = (float(d[mask].mean()), float(lo), float(hi))
    return out


def rerun_learner(learner: Learner, rp: Replay) -> pd.Series:
    """Run `learner` over the replay's forecaster forecasts, for sensitivity checks."""
    h = rp.forecasts[list(FORECASTERS)].to_numpy()
    r2 = rp.ret.to_numpy() ** 2
    out = np.empty(len(h))
    for t in range(len(h)):
        out[t] = combine(learner.weights(), h[t])
        learner.update(qlike(r2[t], h[t]))
    return pd.Series(out, index=rp.forecasts.index)
