from __future__ import annotations

from datetime import date

import polars as pl

from calendar_utils import us_equity_sessions
from config import DEFAULT_CONFIG
from validate import _time_series_checks


def _sample_frame(dates: list[date]) -> pl.DataFrame:
    rows = []
    for idx, current_date in enumerate(dates, start=1):
        price = 100.0 + idx
        rows.append(
            {
                "date": current_date,
                "open": price,
                "high": price + 0.5,
                "low": price - 0.5,
                "close": price,
                "adj_close": price,
                "volume": 1_000_000 + idx,
                "dividends": 0.0,
                "stock_splits": 0.0,
                "capital_gains": 0.0,
                "repaired": False,
                "ticker": "SPY",
                "source": "yfinance",
            }
        )
    return pl.DataFrame(rows)


def _metrics(frame: pl.DataFrame) -> dict[str, object]:
    min_date = frame.select(pl.min("date")).item()
    max_date = frame.select(pl.max("date")).item()
    return {
        "ticker": "SPY",
        "raw_row_count": frame.height,
        "clean_row_count": frame.height,
        "exact_duplicates_removed": 0,
        "duplicate_key_rows_removed": 0,
        "raw_min_date": min_date,
        "raw_max_date": max_date,
    }


def test_us_equity_sessions_exclude_known_extraordinary_closures() -> None:
    ford_funeral_sessions = set(us_equity_sessions(date(2006, 12, 29), date(2007, 1, 3)))
    assert date(2007, 1, 2) not in ford_funeral_sessions

    sandy_sessions = set(us_equity_sessions(date(2012, 10, 26), date(2012, 10, 31)))
    assert date(2012, 10, 29) not in sandy_sessions
    assert date(2012, 10, 30) not in sandy_sessions

    post_911_sessions = set(us_equity_sessions(date(2001, 9, 10), date(2001, 9, 17)))
    assert date(2001, 9, 11) not in post_911_sessions
    assert date(2001, 9, 12) not in post_911_sessions
    assert date(2001, 9, 13) not in post_911_sessions
    assert date(2001, 9, 14) not in post_911_sessions

    carter_mourning_sessions = set(us_equity_sessions(date(2025, 1, 8), date(2025, 1, 10)))
    assert date(2025, 1, 9) not in carter_mourning_sessions


def test_us_equity_sessions_keep_year_end_friday_open_when_new_year_is_saturday() -> None:
    year_end_sessions = set(us_equity_sessions(date(2021, 12, 30), date(2022, 1, 3)))

    assert date(2021, 12, 31) in year_end_sessions


def test_time_series_checks_do_not_flag_exchange_closure_gap() -> None:
    frame = _sample_frame(
        [
            date(2006, 12, 29),
            date(2007, 1, 3),
            date(2007, 1, 4),
        ]
    )

    issues = _time_series_checks(frame, "SPY", _metrics(frame), DEFAULT_CONFIG)

    assert issues.is_empty()


def test_time_series_checks_flag_missing_session() -> None:
    frame = _sample_frame(
        [
            date(2007, 1, 3),
            date(2007, 1, 5),
        ]
    )

    issues = _time_series_checks(frame, "SPY", _metrics(frame), DEFAULT_CONFIG)

    assert issues.height == 1
    assert issues.get_column("issue_type").to_list() == ["timeseries_missing_session"]
    assert issues.get_column("severity").to_list() == ["ERROR"]
    assert issues.get_column("date").to_list() == [date(2007, 1, 4)]


def test_time_series_checks_flag_non_session_date() -> None:
    frame = _sample_frame(
        [
            date(2007, 1, 2),
            date(2007, 1, 3),
        ]
    )

    issues = _time_series_checks(frame, "SPY", _metrics(frame), DEFAULT_CONFIG)

    assert issues.height == 1
    assert issues.get_column("issue_type").to_list() == ["timeseries_non_session_date"]
    assert issues.get_column("severity").to_list() == ["ERROR"]
    assert issues.get_column("date").to_list() == [date(2007, 1, 2)]
