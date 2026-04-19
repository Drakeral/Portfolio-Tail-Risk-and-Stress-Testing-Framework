# FE5211-VaR
Estimate the 95% CVaR of a quarterly rebalanced 3-year portfolio of US equities (SPY), bonds (AGG), private equity (Cambridge Associates Index), and real estate (NCREIF Property Index), then decompose tail risk to identify its main drivers. Portfolio weights are 40%, 20%, 25%, and 15%, with expected returns of 6.0%, 4.5%, 9.5%, and 7.0%.

## For Developers

### Why `uv` and `ruff`?
- `uv` manages reproducible virtual environments and dependency syncing from `pyproject.toml`, so everyone uses the same packages and commands.
- `ruff` is a fast Python linter/formatter that catches style and quality issues early, keeping this repo consistent and easy to maintain.

### Setup instructions
Ensure you have `uv` installed in your dev env.
From the repository root, install and sync the development environment with `uv`:
```bash
uv sync -U
source .venv/bin/activate
```

## Data download/cleaning
Use `python data/scripts/run_pipeline.py --force` instead if you would like to force redownload of the data.
```bash
(fe5211-cvar) wtt@wtt FE5211-VaR % uv run python data/scripts/run_pipeline.py              
2026-04-19T09:06:41Z | INFO | yfinance_pipeline | orchestrate | ALL | Starting daily data pipeline for SPY, AGG.
2026-04-19T09:06:41Z | INFO | yfinance_pipeline | download | SPY | Downloading daily history from yfinance.
2026-04-19T09:06:42Z | INFO | yfinance_pipeline | download | SPY | Wrote raw parquet with 8361 daily rows to /Users/wtt/Desktop/FE5211-VaR/data/yfinance/raw/SPY.parquet.
2026-04-19T09:06:42Z | INFO | yfinance_pipeline | clean | SPY | Rebuilding clean parquet from raw daily data.
2026-04-19T09:06:42Z | INFO | yfinance_pipeline | clean | SPY | Wrote clean parquet with 8361 daily rows.
2026-04-19T09:06:42Z | INFO | yfinance_pipeline | download | AGG | Downloading daily history from yfinance.
2026-04-19T09:06:42Z | INFO | yfinance_pipeline | download | AGG | Wrote raw parquet with 5674 daily rows to /Users/wtt/Desktop/FE5211-VaR/data/yfinance/raw/AGG.parquet.
2026-04-19T09:06:42Z | INFO | yfinance_pipeline | clean | AGG | Rebuilding clean parquet from raw daily data.
2026-04-19T09:06:42Z | INFO | yfinance_pipeline | clean | AGG | Wrote clean parquet with 5674 daily rows.
2026-04-19T09:06:42Z | INFO | yfinance_pipeline | orchestrate | ALL | Pipeline complete. Wrote /Users/wtt/Desktop/FE5211-VaR/data/yfinance/reports/issues.parquet, /Users/wtt/Desktop/FE5211-VaR/data/yfinance/reports/validation_summary.parquet, and /Users/wtt/Desktop/FE5211-VaR/data/yfinance/reports/validation_report.md.
```