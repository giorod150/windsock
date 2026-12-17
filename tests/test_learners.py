import json

import numpy as np
import pytest

from windsock.learners import (
    FixedShare,
    FollowTheLeader,
    Hedge,
    RandomSwitch,
    Uniform,
    combine,
    load_learners,
    make_learners,
    save_learners,
)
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


def test_fixed_share_weight_floor():
    fs = FixedShare(4, eta=5.0, alpha=0.02)
    for _ in range(50):
        fs.update(np.array([0.0, 10.0, 10.0, 10.0]))
    w = fs.weights()
    assert w.sum() == pytest.approx(1.0)
    assert w.min() >= 0.02 / 4 - 1e-12
    assert np.argmax(w) == 0


def test_fixed_share_recovers_faster_than_hedge():
    hedge = Hedge(2, eta=0.5)
    fs = FixedShare(2, eta=0.5, alpha=0.05)
    for loss in [np.array([0.0, 1.0])] * 200 + [np.array([1.0, 0.0])] * 20:
        hedge.update(loss)
        fs.update(loss)
    assert fs.weights()[1] > 0.9 > hedge.weights()[1]


def test_ftl_and_uniform():
    ftl = FollowTheLeader(4)
    for loss in LOSSES:
        ftl.update(loss)
    assert ftl.weights().tolist() == [1, 0, 0, 0]  # cumulative losses 2.3, 2.4, 3.5, 4.8
    np.testing.assert_allclose(Uniform(4).weights(), 0.25)


def test_random_switch_seed_and_rate():
    learners = {
        "a": RandomSwitch(4, p=0.1, seed=1),
        "b": RandomSwitch(4, p=0.1, seed=1),
        "other": RandomSwitch(4, p=0.1, seed=2),
    }
    picks = {name: [] for name in learners}
    for _ in range(2000):
        for name, learner in learners.items():
            learner.update(np.zeros(4))
            picks[name].append(learner.current)
    assert picks["a"] == picks["b"] != picks["other"]
    changes = np.mean(np.diff(picks["a"]) != 0)
    assert 0.05 < changes < 0.1  # a redraw can land on the same forecaster: p * 3/4


def test_state_json_roundtrip():
    learners = make_learners(4)
    for loss in LOSSES[:2]:
        for learner in learners.values():
            learner.update(loss)
    restored = load_learners(json.loads(json.dumps(save_learners(learners))))
    for learner in [*learners.values(), *restored.values()]:
        learner.update(LOSSES[2])
    for name in learners:
        np.testing.assert_array_equal(learners[name].weights(), restored[name].weights())


def test_combined_forecast_beats_average_qlike():
    # QLIKE is convex in 1/h, so by Jensen the combined forecast scores <= sum w_i QLIKE(h_i)
    rng = np.random.default_rng(0)
    for _ in range(1000):
        h = rng.uniform(0.1, 5, 4)
        w = rng.dirichlet(np.ones(4))
        r2 = rng.exponential(1.5)
        assert qlike(r2, combine(w, h)) <= w @ qlike(r2, h) + 1e-12
    assert combine(np.array([0, 1.0, 0, 0]), np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(2.0)
