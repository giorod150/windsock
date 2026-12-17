import datetime as dt

import pytest

from windsock import nyse


def test_2026_holidays():
    assert [d.isoformat() for d in nyse.HOLIDAYS.astype(dt.date) if d.year == 2026] == [
        "2026-01-01",
        "2026-01-19",
        "2026-02-16",
        "2026-04-03",
        "2026-05-25",
        "2026-06-19",
        "2026-07-03",
        "2026-09-07",
        "2026-11-26",
        "2026-12-25",
    ]


def test_odd_cases():
    assert nyse.is_trading_day(dt.date(2021, 12, 31))  # New Year's 2022 was a Saturday
    assert not nyse.is_trading_day(dt.date(2022, 6, 20))  # Juneteenth on a Sunday
    assert nyse.is_trading_day(dt.date(2021, 6, 18))  # Juneteenth only closes the market from 2022
    assert not nyse.is_trading_day(dt.date(2025, 1, 9))  # day of mourning


@pytest.mark.parametrize(
    "day, after",
    [
        ("2026-11-25", "2026-11-27"),  # Thanksgiving
        ("2026-12-24", "2026-12-28"),  # Christmas on a Friday
        ("2026-07-02", "2026-07-06"),  # July 4th on a Saturday, closed the Friday before
        ("2026-04-02", "2026-04-06"),  # Good Friday
        ("2026-12-18", "2026-12-21"),  # a plain weekend
        ("2026-12-16", "2026-12-17"),
        ("2027-12-23", "2027-12-27"),  # Christmas on a Saturday, closed the Friday before
        ("2026-11-26", "2026-11-27"),  # from a holiday
        ("2026-11-28", "2026-11-30"),  # from a Saturday
    ],
)
def test_next_trading_day(day, after):
    assert nyse.next_trading_day(dt.date.fromisoformat(day)) == dt.date.fromisoformat(after)
