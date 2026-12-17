"""NYSE trading days, for the forecast target, holiday skips and the stale-data check.

Holidays follow the exchange's rules: a Sunday holiday moves to Monday, a Saturday one to
Friday, except New Year's Day, which is not made up when it falls on a Saturday. Unscheduled
closures (national days of mourning, storms) have to be added to SPECIAL_CLOSURES by hand.
"""

import datetime as dt

import numpy as np
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

SPECIAL_CLOSURES = ["2018-12-05", "2025-01-09"]  # days of mourning for Presidents Bush and Carter


class NYSEHolidays(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


HOLIDAYS = np.union1d(
    NYSEHolidays().holidays("2000-01-01", "2050-12-31").values.astype("datetime64[D]"),
    np.array(SPECIAL_CLOSURES, dtype="datetime64[D]"),
)
CALENDAR = np.busdaycalendar(holidays=HOLIDAYS)


def is_trading_day(day: dt.date) -> bool:
    return bool(np.is_busday(day, busdaycal=CALENDAR))


def next_trading_day(day: dt.date) -> dt.date:
    """The first trading day after `day`."""
    return np.busday_offset(day, 1, roll="backward", busdaycal=CALENDAR).astype(dt.date)


def trading_days_between(start: dt.date, end: dt.date) -> int:
    """Trading days from `start` up to but not including `end`."""
    return int(np.busday_count(start, end, busdaycal=CALENDAR))
