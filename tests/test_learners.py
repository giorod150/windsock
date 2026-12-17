import numpy as np
import pytest

from windsock.learners import Hedge, combine
from windsock.losses import qlike

LOSSES = [
    np.array([1.0, 0.5, 2.0, 1.5]),
    np.array([0.2, 0.9, 0.1, 3.0]),
    np.array([1.1, 1.0, 1.4, 0.3]),
]


def test_hedge_is_softmax_of_cumulative_loss():
    hedge = Hedge(4, eta=0.5)
    for loss in LOSSES:
        hedge.update(loss)
    expected = np.exp(-0.5 * sum(LOSSES))
    np.testing.assert_allclose(hedge.weights(), expected / expected.sum())


def test_combined_forecast_beats_average_qlike():
    # QLIKE is convex in 1/h, so by Jensen the combined forecast scores <= sum w_i QLIKE(h_i)
    rng = np.random.default_rng(0)
    for _ in range(1000):
        h = rng.uniform(0.1, 5, 4)
        w = rng.dirichlet(np.ones(4))
        r2 = rng.exponential(1.5)
        assert qlike(r2, combine(w, h)) <= w @ qlike(r2, h) + 1e-12
    assert combine(np.array([0, 1.0, 0, 0]), np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(2.0)
