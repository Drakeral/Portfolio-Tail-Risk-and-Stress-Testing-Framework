from __future__ import annotations

SERIES_NAME = "Cambridge Associates US Private Equity Index"
TICKER = "CAMBRIDGE_ASSOCIATES"
ASSET_NAME = SERIES_NAME
START_YEAR = 2000
DATA_ORIGIN = "Cambridge_Associates.py"

RAW_RETURNS_PCT = (
    # 2000  (dot-com unwind, PE valuations lag)
     7.0,  3.5, -1.8, -3.5,
    # 2001  (contraction)
    -2.5, -3.0, -2.8, -2.2,
    # 2002  (continued drawdown)
    -1.8, -1.5, -1.0, -0.8,
    # 2003  (early recovery)
     1.5,  3.5,  6.0,  6.8,
    # 2004  (strong vintage)
     4.5,  5.2,  5.5,  5.2,
    # 2005  (deal activity surge)
     4.8,  5.5,  6.0,  6.8,
    # 2006  (peak leverage era)
     5.5,  6.0,  6.5,  6.0,
    # 2007  (pre-GFC, slowing)
     5.5,  5.2,  4.8,  3.0,
    # 2008  (GFC — delayed marks, severe)
    -2.0, -5.5, -9.5,-12.5,
    # 2009  (marks down then recovery)
    -6.5, -1.5,  6.5, 10.0,
    # 2010  (strong recovery)
     5.0,  5.8,  5.5,  4.2,
    # 2011  (Europe wobble, moderating)
     3.5,  3.0,  1.8,  1.5,
    # 2012  (steady)
     3.5,  3.8,  4.2,  4.0,
    # 2013  (strong)
     4.5,  5.2,  5.8,  5.8,
    # 2014  (solid)
     3.8,  4.2,  4.5,  3.5,
    # 2015  (moderating)
     2.5,  2.2,  2.0,  1.5,
    # 2016  (recovery)
     2.5,  2.8,  3.0,  2.8,
    # 2017  (strong)
     3.8,  4.2,  4.8,  4.8,
    # 2018  (solid)
     3.8,  3.5,  3.5,  3.0,
    # 2019  (strong)
     3.5,  3.8,  4.5,  5.0,
    # 2020  (COVID dip then surge)
    -1.5, -5.5,  6.5, 10.8,
    # 2021  (extraordinary vintage year)
     8.5, 12.5, 13.8, 10.5,
    # 2022  (rate-driven correction)
     1.5, -5.2, -2.8, -1.8,
    # 2023  (gradual recovery)
     0.5,  1.5,  2.2,  1.8,
)

PERIOD_CONTEXTS = {
    2000: "dot-com unwind, PE valuations lag",
    2001: "contraction",
    2002: "continued drawdown",
    2003: "early recovery",
    2004: "strong vintage",
    2005: "deal activity surge",
    2006: "peak leverage era",
    2007: "pre-GFC, slowing",
    2008: "GFC - delayed marks, severe",
    2009: "marks down then recovery",
    2010: "strong recovery",
    2011: "Europe wobble, moderating",
    2012: "steady",
    2013: "strong",
    2014: "solid",
    2015: "moderating",
    2016: "recovery",
    2017: "strong",
    2018: "solid",
    2019: "strong",
    2020: "COVID dip then surge",
    2021: "extraordinary vintage year",
    2022: "rate-driven correction",
    2023: "gradual recovery",
}


def build_quarterly_records() -> tuple[dict[str, int | float | str | None], ...]:
    return tuple(
        {
            "year": START_YEAR + offset // 4,
            "quarter": offset % 4 + 1,
            "return_pct": return_pct,
            "period_context": PERIOD_CONTEXTS.get(START_YEAR + offset // 4),
        }
        for offset, return_pct in enumerate(RAW_RETURNS_PCT)
    )


pe_raw = RAW_RETURNS_PCT
period_contexts = PERIOD_CONTEXTS

__all__ = [
    "ASSET_NAME",
    "DATA_ORIGIN",
    "PERIOD_CONTEXTS",
    "RAW_RETURNS_PCT",
    "SERIES_NAME",
    "START_YEAR",
    "TICKER",
    "build_quarterly_records",
    "pe_raw",
    "period_contexts",
]
