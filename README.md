# Quarterly Rebalanced CVaR Framework

Estimates and compares 3-year 95% VaR and CVaR / Expected Shortfall for a fixed-weight multi-asset portfolio rebalanced quarterly. Twelve models across four methodology families run through a single shared workflow and produce comparable artifacts.

For framework internals, model contracts, add-model steps, output schema, and failure modes, see [`src/README.md`](src/README.md).

## Portfolio

| Asset | Weight | Expected return (annual) |
| --- | ---: | ---: |
| SPY / US Equities | 40% | 6.0% |
| AGG / US Bonds | 20% | 4.5% |
| Cambridge Associates US Private Equity Index | 25% | 9.5% |
| NCREIF Property Index | 15% | 7.0% |

## Data Sources

The framework supports two interchangeable data pipelines. Both produce the same `date` + `adj_close` daily index files consumed by the data loader.

### yfinance pipeline (`configs/default.yaml` → `data/final/`)

The default pipeline downloads SPY and AGG from Yahoo Finance via the `data/scripts/run_pipeline.py` orchestrator, validates and cleans the data, then materialises final parquets under `data/final/`. Private assets (Cambridge Associates PE, NCREIF Real Estate) are loaded from the static series in `data/given/` and unsmoothed via `data/smooth/`.

Proxy ETFs for the HMM regime model (PSP, VNQ, IWM, IYR) and the pre-AGG bond proxy (VBMFX) are also written to `data/final/`.

### Bloomberg pipeline (`configs/bbg.yaml` → `data/bbg_final/`)

Bloomberg total-return index parquets are stored under `data/bbg_data/` with the naming convention `<TICKER>_div_Index.parquet` (cumulative for VBMFX). These files carry only `date` and `adj_close` columns. They are processed into `data/bbg_final/` — with canonical filenames (`SPY.parquet`, `AGG.parquet`, etc.) and dates cast to `pl.Date` — so the data loader can read them without modification. Private assets are copied from `data/final/` unchanged.

To regenerate `data/bbg_final/`:

```python
import polars as pl
from pathlib import Path

mappings = {
    "SPY_div_Index.parquet":   "SPY.parquet",
    "AGG_div_Index.parquet":   "AGG.parquet",
    "VBMFX_cum_Index.parquet": "VBMFX.parquet",
    "IWM_div_Index.parquet":   "IWM.parquet",
    "IYR_div_Index.parquet":   "IYR.parquet",
    "PSP_div_Index.parquet":   "PSP.parquet",
    "VNQ_div_Index.parquet":   "VNQ.parquet",
}
for src, dst in mappings.items():
    pl.read_parquet(f"data/bbg_data/{src}") \
      .with_columns(pl.col("date").cast(pl.Date)) \
      .sort("date") \
      .write_parquet(f"data/bbg_final/{dst}")
```

Then copy the private asset parquets:

```bash
cp data/final/Cambridge_Associates*.parquet data/final/NCREIF*.parquet data/bbg_final/
```

## Risk Measure

The framework measures terminal 3-year portfolio loss after 12 quarterly rebalances:

```text
portfolio return per quarter = Σ(weight_i × return_i)
terminal value               = Π(1 + portfolio_return_t)  for t = 1..12
terminal loss                = 1 − terminal value
```

Losses are positive when the portfolio loses value. VaR₉₅ is the smallest loss in the worst 5% tail; CVaR₉₅ is the mean loss over that tail.

## Models

Twelve models are registered across four families:

| CLI name | Family | Description |
| --- | --- | --- |
| `gaussian` | `parametric` | Multivariate normal with forward-mean shift |
| `student_t` | `parametric` | Multivariate Student-t with fitted degrees of freedom |
| `parametric_garch` | `parametric` | GARCH(1,1) per asset, normal innovations |
| `parametric_gjr_garch` | `parametric` | GJR-GARCH(1,1) with leverage effect |
| `historical_quarterly_bootstrap` | `non_parametric` | IID quarterly block resample |
| `block_bootstrap` | `non_parametric` | Overlapping quarterly block bootstrap |
| `ewma_filtered_historical_bootstrap` | `hybrid` | EWMA volatility-filtered residual bootstrap |
| `gaussian_copula` | `hybrid` | Gaussian copula with empirical marginals |
| `copula_gaussian` | `hybrid` | Gaussian copula with normal marginals |
| `copula_clayton` | `hybrid` | Clayton copula (lower-tail dependence) with normal marginals |
| `copula_t` | `hybrid` | Student-t copula with normal marginals |
| `mc_hmm_regime` | `monte_carlo` | 3-state HMM regime-switching MC (Growth / Deflationary / Inflationary Crisis) |

## Installation

```bash
uv sync -U
```

## Run

Run all models with yfinance data (default):

```bash
uv run python -m src.main --config configs/default.yaml --models all
```

Run all models with Bloomberg data:

```bash
uv run python -m src.main --config configs/bbg.yaml --models all
```

Run a single model:

```bash
uv run python -m src.main --config configs/default.yaml --models mc_hmm_regime
```

Rebuild cross-model comparisons from existing outputs only:

```bash
uv run python -m src.main --config configs/default.yaml --compare-only
```

Override scenario count and seed:

```bash
uv run python -m src.main --config configs/default.yaml --models all --n-scenarios 100000 --seed 42
```

## Outputs

Per-model results are written to `results/<family>/<method>/` and include risk summary, contribution tables, tail scenario samples, metadata JSON, and figures. Cross-model comparisons are written to `results/compare/`. An interactive HTML report is generated at `results/interactive_var_cvar_report.html`.

## Testing and Linting

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format src tests
```

Test markers: `live` (deselected by default), `slow`, `integration`.
