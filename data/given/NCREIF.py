from __future__ import annotations

SERIES_NAME = "NCREIF"
TICKER = "NCREIF"
ASSET_NAME = "NCREIF Property Index"
START_YEAR = 2000
DATA_ORIGIN = "NCREIF.py"

RAW_RETURNS_PCT = (
    # 2000
    3.20, 3.10, 3.00, 2.85,
    # 2001
    2.20, 1.80, 1.60, 1.55,
    # 2002
    1.65, 1.62, 1.60, 1.58,
    # 2003
    1.75, 1.88, 2.00, 2.15,
    # 2004
    2.90, 3.25, 3.55, 3.70,
    # 2005
    4.20, 4.55, 4.75, 4.95,
    # 2006
    3.90, 3.95, 4.00, 4.05,
    # 2007
    3.70, 3.80, 3.85, 3.90,
    # 2008  (GFC)
    3.00,  0.20, -2.50, -6.00,
    # 2009
   -5.50, -5.00, -3.50, -2.00,
    # 2010  (recovery)
    0.80,  2.90,  3.60,  4.00,
    # 2011
    3.20,  3.40,  3.55,  3.65,
    # 2012
    2.45,  2.52,  2.58,  2.62,
    # 2013
    2.52,  2.60,  2.68,  2.75,
    # 2014
    2.65,  2.75,  2.82,  2.90,
    # 2015
    2.95,  3.08,  3.15,  3.20,
    # 2016
    1.90,  1.95,  1.98,  2.00,
    # 2017
    1.65,  1.70,  1.72,  1.75,
    # 2018
    1.62,  1.65,  1.67,  1.68,
    # 2019
    1.58,  1.60,  1.62,  1.64,
    # 2020  (COVID)
    0.85, -1.00,  0.45,  0.95,
    # 2021  (post-COVID surge)
    2.10,  3.80,  5.20,  6.10,
    # 2022  (rate hikes)
    3.20,  2.00,  0.30, -1.80,
    # 2023
   -1.10, -0.85, -0.55, -0.35,
)

PERIOD_CONTEXTS = {
    2008: "GFC",
    2010: "recovery",
    2020: "COVID disruption",
    2021: "post-COVID surge",
    2022: "rate hikes",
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


ncreif_raw = RAW_RETURNS_PCT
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
    "ncreif_raw",
    "period_contexts",
]
