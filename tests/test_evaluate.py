import pytest

from conftest import simulate_market
from windsock.evaluate import daily_losses, regret
from windsock.forecasters import FORECASTERS
from windsock.losses import qlike
from windsock.walkforward import replay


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
