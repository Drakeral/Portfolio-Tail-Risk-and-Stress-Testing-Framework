# Validation Report

## Overview
- Purpose: reproducible daily ETF download, cleaning, and validation pipeline.
- Tickers downloaded: SPY, AGG
- Source used: `yfinance`
- Cadence used: `1d`
- Start used: `1993-01-01`
- End used (exclusive): `2026-04-24`
- Price mode: `auto-adjusted OHLC`
- `auto_adjust`: `True`
- `close` semantics: adjusted close from yfinance's auto-adjusted daily OHLC series.
- `adj_close` semantics: set equal to `close` because yfinance omits vendor `Adj Close` in auto-adjust mode.

## Dataset Summary by Ticker
### AGG
- Raw rows: 5675
- Clean rows: 5675
- Date range: 2003-09-29 to 2026-04-20
- Columns available: date, open, high, low, close, adj_close, volume, dividends, stock_splits, capital_gains, repaired, ticker, source
- Total null count: 0
- Exact duplicates removed: 0
- Duplicate ticker-date rows removed: 0

### SPY
- Raw rows: 8362
- Clean rows: 8362
- Date range: 1993-01-29 to 2026-04-20
- Columns available: date, open, high, low, close, adj_close, volume, dividends, stock_splits, capital_gains, repaired, ticker, source
- Total null count: 0
- Exact duplicates removed: 0
- Duplicate ticker-date rows removed: 0

## validation_summary.parquet Table
| ticker | raw_row_count | clean_row_count | min_date | max_date | available_columns | null_count_total | exact_duplicates_removed | duplicate_key_rows_removed | error_count | warning_count | info_count | usable_for_return_analysis | usable_for_portfolio_construction | usable_for_basic_risk_analysis | final_verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AGG | 5675 | 5675 | 2003-09-29 | 2026-04-20 | date, open, high, low, close, adj_close, volume, dividends, stock_splits, capital_gains, repaired, ticker, source | 0 | 0 | 0 | 0 | 0 | 0 | True | True | True | PASS |
| SPY | 8362 | 8362 | 1993-01-29 | 2026-04-20 | date, open, high, low, close, adj_close, volume, dividends, stock_splits, capital_gains, repaired, ticker, source | 0 | 0 | 0 | 0 | 4 | 0 | True | True | True | PASS WITH WARNINGS |

## Validation Results by Ticker
### AGG
- Structural issues: 0
- OHLC issues: 0
- Volume issues: 0
- Time-series issues: 0
- Return outliers: 0
- Corporate-action observations: 0
- Key findings: none.

### SPY
- Structural issues: 0
- OHLC issues: 0
- Volume issues: 0
- Time-series issues: 0
- Return outliers: 4
- Corporate-action observations: 0
- Key findings:
- `WARNING` `returns_close_outlier` on 2008-10-13: Close return exceeds the configured daily threshold on auto-adjusted prices.
- `WARNING` `returns_close_outlier` on 2008-10-28: Close return exceeds the configured daily threshold on auto-adjusted prices.
- `WARNING` `returns_close_outlier` on 2020-03-16: Close return exceeds the configured daily threshold on auto-adjusted prices.
- `WARNING` `returns_close_outlier` on 2025-04-09: Close return exceeds the configured daily threshold on auto-adjusted prices.

## Severity Summary
### AGG
- ERROR: 0
- WARNING: 0
- INFO: 0

### SPY
- ERROR: 0
- WARNING: 4
- INFO: 0

## issues.parquet Table
| ticker | severity | issue_type | date | column | message | value |
| --- | --- | --- | --- | --- | --- | --- |
| SPY | WARNING | returns_close_outlier | 2008-10-13 | close | Close return exceeds the configured daily threshold on auto-adjusted prices. | 0.14519706325873027 |
| SPY | WARNING | returns_close_outlier | 2008-10-28 | close | Close return exceeds the configured daily threshold on auto-adjusted prices. | 0.11685573551433714 |
| SPY | WARNING | returns_close_outlier | 2020-03-16 | close | Close return exceeds the configured daily threshold on auto-adjusted prices. | -0.10942342423552387 |
| SPY | WARNING | returns_close_outlier | 2025-04-09 | close | Close return exceeds the configured daily threshold on auto-adjusted prices. | 0.10501922561130206 |

## Final Verdict by Ticker
### AGG
- Verdict: PASS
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
- Verdict mix: {'PASS': 1, 'PASS WITH WARNINGS': 1}
- Main issues found: returns_close_outlier (4)
