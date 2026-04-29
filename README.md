# Portfolio CVaR Project

[![CI](https://github.com/wilsonteng97/FE5211-VaR/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/wilsonteng97/FE5211-VaR/actions/workflows/ci.yml)

This repository estimates the portfolio's 95% VaR and 95% CVaR over a 3-year horizon for a quarterly rebalanced portfolio of:

| Asset Class | Symbol/Name | Weight | Expected Return | Data Source |
| --- | --- | --- | --- | --- |
| US Equities | SPY | 40% | 6.0% | yfinance |
| US Bonds | AGG | 20% | 4.5% | yfinance |
| US Private Equities | Cambridge Associates Index | 25% | 9.5% | given |
| US Real Estate | NCREIF Property Index | 15% | 7.0% | given |

# How to run?
This repository estimates the portfolio's 95% VaR and 95% CVaR over a 3-year horizon for a quarterly rebalanced portfolio of:

### Why `uv` and `ruff`?
- `uv` manages reproducible virtual environments and dependency syncing from `pyproject.toml`, so everyone uses the same packages and commands.
- `ruff` is a fast Python linter/formatter that catches style and quality issues early, keeping this repo consistent and easy to maintain.

### Setup

Install the project environment with `uv`:

```bash
uv sync -U
source .venv/bin/activate
```

### Data download/cleaning

Use `python data/scripts/run_pipeline.py --force` instead if you would like to force redownload of the data.
You can then run the workflow with either `uv` or the repository virtual environment:

Price mode can be switched from the CLI:
`uv run python data/scripts/run_pipeline.py --auto-adjust`
`uv run python data/scripts/run_pipeline.py --no-auto-adjust`
Add `--force` when you want to rewrite the cached raw and clean parquet outputs in the selected mode.

`close` and `adj_close` do not mean the same thing in every mode:
- With `--auto-adjust` (the current default), yfinance returns auto-adjusted OHLC data. In the clean dataset, `close` is already adjusted, and `adj_close` is set equal to `close` because yfinance omits a separate vendor `Adj Close` column in this mode.
- With `--no-auto-adjust`, yfinance returns raw OHLC plus vendor `Adj Close`. In the clean dataset, `close` is the raw vendor close and `adj_close` is the vendor adjusted close.
or

The validation report records the price mode and these column semantics in its Overview section so downstream analysis can see which interpretation applies.

### Parametric risk models

After the pipeline finishes, the consolidated parametric risk output is written to `data/final/parametric_models.parquet` and the markdown summary is written to `data/yfinance/reports/parametric_models.md`. The model suite covers Gaussian, Student-t, GARCH(1,1), and GJR-GARCH(1,1) VaR/CVaR estimates for the asset series and the quarterly rebalanced portfolio blend.

```bash
```
