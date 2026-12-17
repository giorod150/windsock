import pytest

from conftest import simulate_market
from windsock.forecasters import TRADING_DAYS, WINDOW, ewma, garch, rolling, vix_implied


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


def test_vix_20_is_400_over_252():
    data = simulate_market(30)
    data.loc[data.index[-1], "vix"] = 20.0
    assert vix_implied(data) == pytest.approx(400 / TRADING_DAYS)


def test_garch_recovers_simulated_process():
    data = simulate_market(3000, seed=3)
    omega, alpha, beta = 0.03, 0.09, 0.89
    h = omega / (1 - alpha - beta)
    for r in data["ret"]:
        h = omega + alpha * r**2 + beta * h
    assert garch(data) == pytest.approx(h, rel=0.15)
