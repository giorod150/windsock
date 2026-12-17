"""One-day-ahead variance forecasters.

Each one takes history through day t-1 (columns ret, the log return in percent, and vix)
and returns a forecast of day t's variance in percent squared. All assume a zero daily mean.
"""

import numpy as np
import pandas as pd
from arch import arch_model

LAMBDA = 0.94  # RiskMetrics decay
WINDOW = 21  # about a month of trading days


def ewma(history: pd.DataFrame) -> float:
    squared = history["ret"].to_numpy() ** 2
    h = squared[:WINDOW].mean()
    for r2 in squared[WINDOW:]:
        h = LAMBDA * h + (1 - LAMBDA) * r2
    return float(h)


def garch(history: pd.DataFrame) -> float:
    """Refit on all of `history` at every call, with arch's default normal errors."""
    model = arch_model(history["ret"].to_numpy(), mean="Zero", vol="GARCH", p=1, q=1, rescale=False)
    fit = model.fit(disp="off")
    return float(fit.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])


def rolling(history: pd.DataFrame) -> float:
    return float(np.mean(history["ret"].to_numpy()[-WINDOW:] ** 2))


FORECASTERS = {"ewma": ewma, "garch": garch, "rolling21": rolling}
