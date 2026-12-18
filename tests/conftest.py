import numpy as np
import pandas as pd
import pytest

from windsock import nyse


def simulate_market(n: int, seed: int = 0) -> pd.DataFrame:
    """Same columns as the FRED frame, on NYSE trading days.

    GARCH(1,1) returns, and vix is the true vol plus noise.
    """
    rng = np.random.default_rng(seed)
    omega, alpha, beta = 0.03, 0.09, 0.89
    h = np.empty(n)
    ret = np.empty(n)
    h[0] = omega / (1 - alpha - beta)
    for t in range(n):
        if t:
            h[t] = omega + alpha * ret[t - 1] ** 2 + beta * h[t - 1]
        ret[t] = np.sqrt(h[t]) * rng.standard_normal()
    vix = np.sqrt(h * 252) * 1.15 * np.exp(0.1 * rng.standard_normal(n))
    days = pd.bdate_range("2020-01-02", periods=n, freq="C", holidays=nyse.HOLIDAYS)
    close = 3000 * np.exp(np.cumsum(ret) / 100)
    return pd.DataFrame({"close": close, "ret": ret, "vix": vix, "vix_date": days}, index=days)


@pytest.fixture
def market():
    return simulate_market(260)
