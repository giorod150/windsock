"""Losses for a variance forecast h against the squared return r2."""

import numpy as np


def qlike(r2, h):
    """log(h) + r^2/h. Ranks forecasts correctly even though r^2 is a noisy variance proxy."""
    return np.log(h) + r2 / h


def mse(r2, h):
    return (r2 - h) ** 2
