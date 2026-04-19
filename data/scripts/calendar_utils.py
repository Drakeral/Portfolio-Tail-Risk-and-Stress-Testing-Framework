from __future__ import annotations

from calendar import SATURDAY
from datetime import date
from functools import cache, lru_cache
from typing import ClassVar

import pandas as pd
from pandas.tseries.holiday import (
    MO,
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMemorialDay,
    USThanksgivingDay,
    nearest_workday,
)
from pandas.tseries.offsets import CustomBusinessDay, DateOffset


def _new_years_day_observance(ts: pd.Timestamp) -> pd.Timestamp | None:
    if ts.weekday() == SATURDAY:
        return None
    return nearest_workday(ts)


class USEquityHolidayCalendar(AbstractHolidayCalendar):
    """NYSE-style daily holiday schedule for session validation."""

    rules: ClassVar[tuple[Holiday, ...]] = (
        Holiday("New Year's Day", month=1, day=1, observance=_new_years_day_observance),
        Holiday(
            "Martin Luther King Jr. Day",
            month=1,
            day=1,
            offset=DateOffset(weekday=MO(3)),
            start_date="1998-01-01",
        ),
        Holiday(
            "Presidents Day",
            month=2,
            day=1,
            offset=DateOffset(weekday=MO(3)),
        ),
        GoodFriday,
        USMemorialDay,
        Holiday(
            "Juneteenth National Independence Day",
            month=6,
            day=19,
            observance=nearest_workday,
            start_date="2022-01-01",
        ),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    )


EXTRAORDINARY_US_EQUITY_CLOSURES = frozenset(
    {
        date(1994, 4, 27),  # Richard Nixon funeral
        date(2001, 9, 11),  # 9/11 terrorist attacks
        date(2001, 9, 12),  # 9/11 terrorist attacks
        date(2001, 9, 13),  # 9/11 terrorist attacks
        date(2001, 9, 14),  # 9/11 terrorist attacks
        date(2004, 6, 11),  # Ronald Reagan funeral
        date(2007, 1, 2),  # Gerald Ford funeral
        date(2012, 10, 29),  # Hurricane Sandy
        date(2012, 10, 30),  # Hurricane Sandy
        date(2018, 12, 5),  # George H. W. Bush funeral
        date(2025, 1, 9),  # Jimmy Carter national day of mourning
    }
)


@lru_cache(maxsize=1)
def _us_equity_business_day() -> CustomBusinessDay:
    return CustomBusinessDay(calendar=USEquityHolidayCalendar())


@cache
def us_equity_sessions(start: date, end: date) -> tuple[date, ...]:
    if start > end:
        return ()

    session_index = pd.date_range(start=start, end=end, freq=_us_equity_business_day())
    sessions = [
        ts.date() for ts in session_index if ts.date() not in EXTRAORDINARY_US_EQUITY_CLOSURES
    ]
    return tuple(sessions)
