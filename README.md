# FE5211-VaR
Estimate the 95% CVaR of a quarterly rebalanced 3-year portfolio of US equities (SPY), bonds (AGG), private equity (Cambridge Associates Index), and real estate (NCREIF Property Index), then decompose tail risk to identify its main drivers. Portfolio weights are 40%, 20%, 25%, and 15%, with expected returns of 6.0%, 4.5%, 9.5%, and 7.0%.

## For Developers
[![CI](https://github.com/wilsonteng97/FE5211-VaR/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/wilsonteng97/FE5211-VaR/actions/workflows/ci.yml)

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

Price mode can be switched from the CLI:
- `uv run python data/scripts/run_pipeline.py --auto-adjust`
- `uv run python data/scripts/run_pipeline.py --no-auto-adjust`
- Add `--force` when you want to rewrite the cached raw and clean parquet outputs in the selected mode.

`close` and `adj_close` do not mean the same thing in every mode:
- With `--auto-adjust` (the current default), yfinance returns auto-adjusted OHLC data. In the clean dataset, `close` is already adjusted, and `adj_close` is set equal to `close` because yfinance omits a separate vendor `Adj Close` column in this mode.
- With `--no-auto-adjust`, yfinance returns raw OHLC plus vendor `Adj Close`. In the clean dataset, `close` is the raw vendor close and `adj_close` is the vendor adjusted close.

The validation report records the price mode and these column semantics in its Overview section so downstream analysis can see which interpretation applies.

```bash
(fe5211-cvar) wtt@wtt FE5211-VaR % uv run python data/scripts/run_pipeline.py --force --auto-adjust
2026-04-19T15:50:30Z | INFO | yfinance_pipeline | orchestrate | ALL | Starting daily data pipeline for SPY, AGG.
2026-04-19T15:50:30Z | INFO | yfinance_pipeline | download | SPY | Downloading daily history from yfinance.
2026-04-19T15:50:31Z | INFO | yfinance_pipeline | download | SPY | Wrote raw parquet with 8361 daily rows to /Users/wtt/Desktop/FE5211-VaR/data/yfinance/raw/SPY.parquet.
2026-04-19T15:50:31Z | INFO | yfinance_pipeline | clean | SPY | Rebuilding clean parquet from raw daily data.
2026-04-19T15:50:31Z | INFO | yfinance_pipeline | clean | SPY | Wrote clean parquet with 8361 daily rows.
2026-04-19T15:50:31Z | INFO | yfinance_pipeline | download | AGG | Downloading daily history from yfinance.
2026-04-19T15:50:32Z | INFO | yfinance_pipeline | download | AGG | Wrote raw parquet with 5674 daily rows to /Users/wtt/Desktop/FE5211-VaR/data/yfinance/raw/AGG.parquet.
2026-04-19T15:50:32Z | INFO | yfinance_pipeline | clean | AGG | Rebuilding clean parquet from raw daily data.
2026-04-19T15:50:32Z | INFO | yfinance_pipeline | clean | AGG | Wrote clean parquet with 5674 daily rows.
2026-04-19T15:50:32Z | INFO | yfinance_pipeline | orchestrate | ALL | Pipeline complete. Wrote /Users/wtt/Desktop/FE5211-VaR/data/yfinance/reports/issues.parquet, /Users/wtt/Desktop/FE5211-VaR/data/yfinance/reports/validation_summary.parquet, and /Users/wtt/Desktop/FE5211-VaR/data/yfinance/reports/validation_report.md.
```
