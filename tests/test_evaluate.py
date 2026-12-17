import numpy as np
import pytest

from conftest import simulate_market
from windsock.evaluate import (
    bootstrap_ci,
    daily_losses,
    regime_masks,
    regret,
    rerun_learner,
    stationary_bootstrap_indices,
)
from windsock.forecasters import FORECASTERS
from windsock.learners import Hedge
from windsock.losses import qlike
from windsock.walkforward import replay


def test_bootstrap_mean_block_length():
    idx = stationary_bootstrap_indices(5000, mean_block=10, reps=20, rng=np.random.default_rng(0))
    assert idx.shape == (20, 5000) and idx.min() >= 0 and idx.max() < 5000
    continues = np.diff(idx, axis=1) % 5000 == 1
    # a block continues with probability 1 - 1/mean_block
    assert 1 / (1 - continues.mean()) == pytest.approx(10, rel=0.05)


def test_bootstrap_ci_separates_noise_from_shift():
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(1500)
    masks = {"all": np.ones(1500, dtype=bool), "first_half": np.arange(1500) < 750}
    _, lo, hi = bootstrap_ci(noise, masks)["all"]
    assert lo < 0 < hi
    mean, lo, hi = bootstrap_ci(noise + 0.3, masks)["first_half"]
    assert 0 < lo < mean < hi


@pytest.fixture(scope="module")
def rp():
    return replay(simulate_market(300, seed=5), warmup=200)


def test_best_fixed_has_lowest_total_loss(rp):
    losses = daily_losses(rp, qlike)
    totals = losses[list(FORECASTERS)].sum()
    assert losses["best_fixed"].sum() == pytest.approx(totals.min())


def test_regret_vs_best_forecaster_so_far(rp):
    losses = daily_losses(rp, qlike)
    reg = regret(losses, ["hedge", *FORECASTERS])
    assert (reg[list(FORECASTERS)] >= -1e-12).all().all()
    assert reg[list(FORECASTERS)].min(axis=1).abs().max() < 1e-9


def test_regime_masks_partition_days(rp):
    masks = regime_masks(rp.vix)
    assert (masks["calm"].astype(int) + masks["elevated"] + masks["high"] == 1).all()


def test_rerun_learner_matches_replay(rp):
    np.testing.assert_allclose(
        rerun_learner(Hedge(len(FORECASTERS)), rp), rp.forecasts["hedge"], rtol=1e-12
    )
