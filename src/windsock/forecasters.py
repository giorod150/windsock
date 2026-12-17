"""One-day-ahead variance forecasters.

Each one takes history through day t-1 (columns ret, the log return in percent, and vix)
and returns a forecast of day t's variance in percent squared. All assume a zero daily mean.
"""

import numpy as np
import pandas as pd

LAMBDA = 0.94  # RiskMetrics decay
WINDOW = 21  # about a month of trading days


def ewma(history: pd.DataFrame) -> float:
    squared = history["ret"].to_numpy() ** 2
    h = squared[:WINDOW].mean()
    for r2 in squared[WINDOW:]:
        h = LAMBDA * h + (1 - LAMBDA) * r2
    return float(h)


def rolling(history: pd.DataFrame) -> float:
    return float(np.mean(history["ret"].to_numpy()[-WINDOW:] ** 2))


FORECASTERS = {"ewma": ewma, "rolling21": rolling}
