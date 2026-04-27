# Quarterly Rebalanced CVaR Framework

This repository estimates and compares 3-year 95% VaR and CVaR / Expected Shortfall for a fixed-weight multi-asset portfolio rebalanced quarterly.

The root README is the project entry point. For framework internals, module responsibilities, model contracts, add-model steps, output schema, and failure modes, see [`src/README.md`](src/README.md).

## Portfolio

The default portfolio is:

| Asset | Weight | Expected return |
| --- | ---: | ---: |
| SPY / US Equities | 40% | 6.0% |
| AGG / US Bonds | 20% | 4.5% |
| Cambridge Associates US Private Equity Index | 25% | 9.5% |
| NCREIF Property Index | 15% | 7.0% |

## Data and Risk Measure

The aligned estimation sample is built from cleaned data under `data/final/`, which is treated as read-only. SPY and AGG are loaded from the dividend-adjusted public index files:

- `SPY_div_Index.parquet`
- `AGG_div_Index.parquet`

SPY and AGG daily dividend-adjusted index levels are converted to calendar quarter-end returns, then joined to the configured quarterly Cambridge and NCREIF return series.

The framework measures terminal 3-year portfolio loss after 12 quarterly rebalances:

```text
portfolio return per quarter = sum(weight_i * return_i)
terminal value = product(1 + portfolio return_t)
terminal loss = 1 - terminal value
```

Losses are positive when the portfolio loses value. The 95% CVaR is the mean loss among the worst 5% simulated scenarios.

## Framework Summary

The code under `src/` runs comparable VaR/CVaR models through one shared workflow: load config and data, fit selected models, simulate quarterly return paths, compute risk and attribution, write artifacts, then optionally rebuild comparisons.

Implemented model families:

- Parametric
    - multivariate normal
- Non-parametric
    - historical quarterly bootstrap
- Hybrid
    - EWMA-filtered historical bootstrap

Generated artifacts are written under `results/`. Per-model outputs include risk summaries, contribution tables, tail/loss samples, metadata, and figures. Cross-model comparison outputs live under `results/compare/`.

## Run

Install dependencies:

```bash
uv sync -U
```

Run all implemented models:

```bash
uv run python -m src.main --config configs/default.yaml --models all
```

Run one model:

```bash
uv run python -m src.main --config configs/default.yaml --models historical_quarterly_bootstrap
```

Rebuild comparisons from existing model outputs:

```bash
uv run python -m src.main --config configs/default.yaml --compare-only
```

Override scenario count and seed:

```bash
uv run python -m src.main --config configs/default.yaml --models all --n-scenarios 100000 --seed 42
```

## Testing

Run the focused test suite:

```bash
uv run python -m pytest
```

Run lint:

```bash
uv run python -m ruff check src tests
```
