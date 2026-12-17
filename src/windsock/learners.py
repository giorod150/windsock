"""Online model selection over the forecasters."""

import numpy as np

ETA = 0.1  # sqrt(8 ln N / T) = 0.07 for N=4, T~2300, rounded; set before the backtest
ALPHA = 0.01  # Fixed-Share mixing rate: expect the best forecaster to change every ~100 days
SWITCH_PROB = 0.05  # RandomSwitch makes a new pick about once a month
SEED = 7


def combine(weights: np.ndarray, forecasts: np.ndarray) -> float:
    """Combine in precision space, h = 1 / sum(w_i / h_i).

    QLIKE is convex in 1/h, so by Jensen the combined forecast's QLIKE is at most the weighted
    average of the forecasters' QLIKE. That average is what the Hedge and Fixed-Share regret
    bounds control.
    """
    return float(1.0 / np.dot(weights, 1.0 / forecasts))


class Learner:
    """A weight vector over the forecasters.

    weights() is read each day before update() sees that day's losses, so day t's weights only
    depend on losses through t-1. State lives in plain attributes so it round-trips through JSON
    for the live log.
    """

    def weights(self) -> np.ndarray:
        raise NotImplementedError

    def update(self, losses: np.ndarray) -> None:
        raise NotImplementedError

    def state(self) -> dict:
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}

    @classmethod
    def from_state(cls, state: dict) -> "Learner":
        learner = cls.__new__(cls)
        learner.__dict__.update(
            {k: np.array(v) if isinstance(v, list) else v for k, v in state.items()}
        )
        return learner


class Hedge(Learner):
    """Exponential weights on cumulative loss, w_i proportional to exp(-eta * L_i)."""

    def __init__(self, n: int, eta: float = ETA):
        self.eta = eta
        self.cum_loss = np.zeros(n)

    def weights(self):
        w = np.exp(-self.eta * (self.cum_loss - self.cum_loss.min()))
        return w / w.sum()

    def update(self, losses):
        self.cum_loss = self.cum_loss + losses


class FixedShare(Learner):
    """Hedge step, then share out alpha of the mass evenly so a new leader can take over fast."""

    def __init__(self, n: int, eta: float = ETA, alpha: float = ALPHA):
        self.eta = eta
        self.alpha = alpha
        self.w = np.full(n, 1.0 / n)

    def weights(self):
        return self.w

    def update(self, losses):
        v = self.w * np.exp(-self.eta * (losses - losses.min()))
        v = v / v.sum()
        self.w = (1 - self.alpha) * v + self.alpha / len(v)


class Uniform(Learner):
    """Control: equal weights forever."""

    def __init__(self, n: int):
        self.n = n

    def weights(self):
        return np.full(self.n, 1.0 / self.n)

    def update(self, losses):
        pass


class FollowTheLeader(Learner):
    """Control: all weight on the forecaster with the lowest cumulative loss so far."""

    def __init__(self, n: int):
        self.cum_loss = np.zeros(n)

    def weights(self):
        return np.eye(len(self.cum_loss))[np.argmin(self.cum_loss)]

    def update(self, losses):
        self.cum_loss = self.cum_loss + losses


class RandomSwitch(Learner):
    """Control: each day, with probability p, switch to a uniformly random forecaster.

    Draws are seeded with (seed, step), so runs are reproducible and the live job only has to
    store the step count and the current pick.
    """

    def __init__(self, n: int, p: float = SWITCH_PROB, seed: int = SEED):
        self.n = n
        self.p = p
        self.seed = seed
        self.step = 0
        self.current = int(np.random.default_rng([seed, 0]).integers(n))

    def weights(self):
        return np.eye(self.n)[self.current]

    def update(self, losses):
        self.step += 1
        rng = np.random.default_rng([self.seed, self.step])
        if rng.random() < self.p:
            self.current = int(rng.integers(self.n))


LEARNERS = {
    "hedge": Hedge,
    "fixed_share": FixedShare,
    "uniform": Uniform,
    "ftl": FollowTheLeader,
    "random": RandomSwitch,
}


def make_learners(n: int) -> dict[str, Learner]:
    return {name: cls(n) for name, cls in LEARNERS.items()}


def save_learners(learners: dict[str, Learner]) -> dict:
    return {name: learner.state() for name, learner in learners.items()}


def load_learners(states: dict) -> dict[str, Learner]:
    return {name: LEARNERS[name].from_state(state) for name, state in states.items()}
