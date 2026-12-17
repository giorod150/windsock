import numpy as np
import pandas as pd
import pytest

from conftest import simulate_market
from windsock.data import market_frame
from windsock.forecasters import TRADING_DAYS, WINDOW, ewma, garch, rolling, vix_implied
from windsock.losses import mse, qlike


def test_ewma_matches_recursion():
    data = simulate_market(100)
    r2 = data["ret"].to_numpy() ** 2
    h = r2[:WINDOW].mean()
    for x in r2[WINDOW:]:
        h = 0.94 * h + 0.06 * x
    assert ewma(data) == pytest.approx(h, rel=1e-12)


def test_rolling_is_mean_square_of_last_21_days():
    data = simulate_market(100)
    assert rolling(data) == pytest.approx((data["ret"].iloc[-21:] ** 2).mean())


def test_vix_20_two_days_back_is_400_over_252():
    data = simulate_market(30)
    data.loc[data.index[-2], "vix"] = 20.0
    data.loc[data.index[-1], "vix"] = 99.0  # the previous day's close isn't used
    assert vix_implied(data) == pytest.approx(400 / TRADING_DAYS)


def test_garch_recovers_simulated_process():
    data = simulate_market(3000, seed=3)
    omega, alpha, beta = 0.03, 0.09, 0.89
    h = omega / (1 - alpha - beta)
    for r in data["ret"]:
        h = omega + alpha * r**2 + beta * h
    assert garch(data) == pytest.approx(h, rel=0.15)


def test_losses_minimized_at_realized_square():
    grid = np.linspace(0.1, 5, 491)
    assert grid[np.argmin(qlike(2.0, grid))] == pytest.approx(2.0)
    assert mse(2.0, 2.0) == 0


def test_market_frame_log_returns_and_vix_fill():
    days = pd.bdate_range("2024-01-01", periods=4)
    close = pd.Series([100.0, 101.0, 99.0, 99.0], index=days)
    vix = pd.Series([15.0, 16.0, 17.0], index=days[[0, 1, 3]])  # no print on day 3
    frame = market_frame(close, vix)
    assert list(frame.index) == list(days[1:])
    np.testing.assert_allclose(frame["ret"], 100 * np.log([1.01, 99 / 101, 1.0]))
    assert frame["vix"].tolist() == [16.0, 16.0, 17.0]  # day 3 carries day 2's value
    assert list(frame["vix_date"]) == list(days[[1, 1, 3]])
