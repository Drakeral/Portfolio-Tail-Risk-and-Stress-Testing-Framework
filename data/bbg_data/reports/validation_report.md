# Bloomberg Data Validation Report

## Overview
- Purpose: validation of Bloomberg `date` and `adj_close` parquet datasets for CVaR analysis.
- Source folder: `data/bbg_data`
- Files validated: 7

## Dataset Summary
### AGG_div_Index
- Rows: 5681
- Date range: 2003-09-26 00:00:00 to 2026-04-27 00:00:00
- Columns: date, adj_close
- Total null count: 0
- Errors: 0
- Warnings: 0
- Verdict: PASS

### IWM_div_Index
- Rows: 6517
- Date range: 2000-05-26 00:00:00 to 2026-04-27 00:00:00
- Columns: date, adj_close
- Total null count: 0
- Errors: 0
- Warnings: 0
- Verdict: PASS

### IYR_div_Index
- Rows: 6497
- Date range: 2000-06-20 00:00:00 to 2026-04-27 00:00:00
- Columns: date, adj_close
- Total null count: 0
- Errors: 0
- Warnings: 1
- Verdict: PASS WITH WARNINGS

### PSP_div_Index
- Rows: 4906
- Date range: 2006-10-24 00:00:00 to 2026-04-27 00:00:00
- Columns: date, adj_close
- Total null count: 0
- Errors: 0
- Warnings: 0
- Verdict: PASS

### SPY_div_Index
- Rows: 8367
- Date range: 1993-01-29 00:00:00 to 2026-04-27 00:00:00
- Columns: date, adj_close
- Total null count: 0
- Errors: 0
- Warnings: 0
- Verdict: PASS

### VBMFX_cum_Index
- Rows: 8394
- Date range: 1993-01-04 00:00:00 to 2026-04-27 00:00:00
- Columns: date, adj_close
- Total null count: 0
- Errors: 0
- Warnings: 0
- Verdict: PASS

### VNQ_div_Index
- Rows: 5428
- Date range: 2004-09-29 00:00:00 to 2026-04-27 00:00:00
- Columns: date, adj_close
- Total null count: 0
- Errors: 0
- Warnings: 0
- Verdict: PASS

## Issues
- `WARNING` `return_outlier` in `IYR_div_Index` on 2008-12-01 00:00:00: Return exceeds 20%. Value: -0.20611206313550956

## Overall Conclusion
- Verdict mix: {'PASS': 6, 'PASS WITH WARNINGS': 1}