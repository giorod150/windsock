"""Online model selection over the forecasters."""

import numpy as np

ETA = 0.1  # sqrt(8 ln N / T) = 0.07 for N=4, T~2300, rounded; set before the backtest


def combine(weights: np.ndarray, forecasts: np.ndarray) -> float:
    """Combine in precision space, h = 1 / sum(w_i / h_i).

    QLIKE is convex in 1/h, so by Jensen the combined forecast's QLIKE is at most the weighted
    average of the forecasters' QLIKE. That average is what the Hedge regret bound controls.
    """
    return float(1.0 / np.dot(weights, 1.0 / forecasts))


class Learner:
    """A weight vector over the forecasters.

    weights() is read each day before update() sees that day's losses, so day t's weights only
    depend on losses through t-1.
    """

    def weights(self) -> np.ndarray:
        raise NotImplementedError

    def update(self, losses: np.ndarray) -> None:
        raise NotImplementedError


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
