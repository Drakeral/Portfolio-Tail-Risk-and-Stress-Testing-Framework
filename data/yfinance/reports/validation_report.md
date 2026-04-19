# Validation Report

## Overview
- Purpose: reproducible daily ETF download, cleaning, and validation pipeline.
- Tickers downloaded: SPY, AGG
- Source used: `yfinance`
- Cadence used: `1d`
- Start used: `1993-01-01`
- End used (exclusive): `2026-04-19`

## Dataset Summary by Ticker
### AGG
- Raw rows: 5674
- Clean rows: 5674
- Date range: 2003-09-29 to 2026-04-17
- Columns available: date, open, high, low, close, adj_close, volume, dividends, stock_splits, capital_gains, repaired, ticker, source, downloaded_at_utc
- Total null count: 0
- Exact duplicates removed: 0
- Duplicate ticker-date rows removed: 0

### SPY
- Raw rows: 8361
- Clean rows: 8361
- Date range: 1993-01-29 to 2026-04-17
- Columns available: date, open, high, low, close, adj_close, volume, dividends, stock_splits, capital_gains, repaired, ticker, source, downloaded_at_utc
- Total null count: 0
- Exact duplicates removed: 0
- Duplicate ticker-date rows removed: 0

## validation_summary.parquet Table
| ticker | raw_row_count | clean_row_count | min_date | max_date | available_columns | null_count_total | exact_duplicates_removed | duplicate_key_rows_removed | error_count | warning_count | info_count | usable_for_return_analysis | usable_for_portfolio_construction | usable_for_basic_risk_analysis | final_verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AGG | 5674 | 5674 | 2003-09-29 | 2026-04-17 | date, open, high, low, close, adj_close, volume, dividends, stock_splits, capital_gains, repaired, ticker, source, downloaded_at_utc | 0 | 0 | 0 | 0 | 2 | 0 | True | True | True | PASS WITH WARNINGS |
| SPY | 8361 | 8361 | 1993-01-29 | 2026-04-17 | date, open, high, low, close, adj_close, volume, dividends, stock_splits, capital_gains, repaired, ticker, source, downloaded_at_utc | 0 | 0 | 0 | 0 | 11 | 0 | True | True | True | PASS WITH WARNINGS |

## Validation Results by Ticker
### AGG
- Structural issues: 0
- OHLC issues: 0
- Volume issues: 0
- Time-series issues: 2
- Return outliers: 0
- Corporate-action observations: 0
- Key findings:
- `WARNING` `timeseries_large_gap` on 2007-01-03: Calendar gap of 5 days between 2006-12-29 and 2007-01-03 exceeds the expected trading cadence.
- `WARNING` `timeseries_large_gap` on 2012-10-31: Calendar gap of 5 days between 2012-10-26 and 2012-10-31 exceeds the expected trading cadence.

### SPY
- Structural issues: 0
- OHLC issues: 0
- Volume issues: 0
- Time-series issues: 3
- Return outliers: 8
- Corporate-action observations: 0
- Key findings:
- `WARNING` `timeseries_large_gap` on 2001-09-17: Calendar gap of 7 days between 2001-09-10 and 2001-09-17 exceeds the expected trading cadence.
- `WARNING` `timeseries_large_gap` on 2007-01-03: Calendar gap of 5 days between 2006-12-29 and 2007-01-03 exceeds the expected trading cadence.
- `WARNING` `returns_adj_close_outlier` on 2008-10-13: Adjusted-close return exceeds the configured daily threshold.
- `WARNING` `returns_close_outlier` on 2008-10-13: Close return exceeds the configured daily threshold.
- `WARNING` `returns_adj_close_outlier` on 2008-10-28: Adjusted-close return exceeds the configured daily threshold.

## Severity Summary
### AGG
- ERROR: 0
- WARNING: 2
- INFO: 0

### SPY
- ERROR: 0
- WARNING: 11
- INFO: 0

## issues.parquet Table
| ticker | severity | issue_type | date | column | message | value |
| --- | --- | --- | --- | --- | --- | --- |
| AGG | WARNING | timeseries_large_gap | 2007-01-03 | date | Calendar gap of 5 days between 2006-12-29 and 2007-01-03 exceeds the expected trading cadence. | 5 |
| AGG | WARNING | timeseries_large_gap | 2012-10-31 | date | Calendar gap of 5 days between 2012-10-26 and 2012-10-31 exceeds the expected trading cadence. | 5 |
| SPY | WARNING | timeseries_large_gap | 2001-09-17 | date | Calendar gap of 7 days between 2001-09-10 and 2001-09-17 exceeds the expected trading cadence. | 7 |
| SPY | WARNING | timeseries_large_gap | 2007-01-03 | date | Calendar gap of 5 days between 2006-12-29 and 2007-01-03 exceeds the expected trading cadence. | 5 |
| SPY | WARNING | returns_adj_close_outlier | 2008-10-13 | adj_close | Adjusted-close return exceeds the configured daily threshold. | 0.14519689265227864 |
| SPY | WARNING | returns_close_outlier | 2008-10-13 | close | Close return exceeds the configured daily threshold. | 0.14519772287142474 |
| SPY | WARNING | returns_adj_close_outlier | 2008-10-28 | adj_close | Adjusted-close return exceeds the configured daily threshold. | 0.11685598607769743 |
| SPY | WARNING | returns_close_outlier | 2008-10-28 | close | Close return exceeds the configured daily threshold. | 0.11685533704112538 |
| SPY | WARNING | timeseries_large_gap | 2012-10-31 | date | Calendar gap of 5 days between 2012-10-26 and 2012-10-31 exceeds the expected trading cadence. | 5 |
| SPY | WARNING | returns_adj_close_outlier | 2020-03-16 | adj_close | Adjusted-close return exceeds the configured daily threshold. | -0.10942374872813909 |
| SPY | WARNING | returns_close_outlier | 2020-03-16 | close | Close return exceeds the configured daily threshold. | -0.10942373540494488 |
| SPY | WARNING | returns_adj_close_outlier | 2025-04-09 | adj_close | Adjusted-close return exceeds the configured daily threshold. | 0.1050193499563612 |
| SPY | WARNING | returns_close_outlier | 2025-04-09 | close | Close return exceeds the configured daily threshold. | 0.10501930183911301 |

## Final Verdict by Ticker
### AGG
- Verdict: PASS WITH WARNINGS
- Usable for return analysis: True
- Usable for portfolio construction: True
- Usable for basic risk analysis: True

### SPY
- Verdict: PASS WITH WARNINGS
- Usable for return analysis: True
- Usable for portfolio construction: True
- Usable for basic risk analysis: True

## Overall Conclusion
- The daily SPY and AGG datasets are suitable for downstream portfolio and risk analysis.
- Verdict mix: {'PASS WITH WARNINGS': 2}
- Main issues found: timeseries_large_gap (5), returns_adj_close_outlier (4), returns_close_outlier (4)
