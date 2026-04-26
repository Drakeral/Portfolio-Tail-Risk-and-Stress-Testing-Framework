# `src` Framework Guide

## Purpose

`src` runs comparable 3-year, quarterly rebalanced portfolio VaR/CVaR models.

**Core rule**: 
approach modules generate simulated quarterly asset-return paths. Core modules own config, data loading, validation, VaR/CVaR math, attribution, plots, metadata, and writes. Compare modules read standardized outputs.

Use same data, weights, horizon, confidence, expected returns, seed, output schema, VaR/CVaR math, and contribution math across models.

## Architecture

```text
src/
  main.py                         CLI; imports model modules so registration runs

  approaches/
    parametric/                   fitted distributions, copulas, param assumptions
    non_parametric/               empirical resampling
    hybrid/                       filters, regimes, shrinkage, transformed empirical samples

  core/
    types.py                      AppConfig, DataBundle, ModelResult, BaseRiskModel
    registry.py                   ModelSpec, register_model(), get_model(), model_output_dir()
    runner.py                     shared fit -> simulate -> report -> write flow
    config.py                     YAML -> AppConfig
    validation.py                 config, returns, weights validation
    data_loader.py                final parquet -> DataBundle
    reporting.py                  ModelResult assembly + metadata
    risk_metrics.py               loss-positive VaR/CVaR
    decomposition.py              VaR/CVaR asset contributions
    simulation.py                 rebalanced terminal-loss math
    output_writer.py              CSV/JSON/PNG writer
    plotting.py                   per-model plots + taxonomy tree
    expected_returns.py           annual/cumulative/quarterly conversion
    constants.py                  dynamic MODEL_OUTPUTS compatibility view

  compare/
    compare_models.py             comparison workflow
    comparison_tables.py          cross-model CSVs
    comparison_plots.py           cross-model PNGs
```

## Flow

```text
python -m src.main
  -> load AppConfig from YAML
  -> apply CLI overrides
  -> load aligned quarterly returns
  -> select registered ModelSpec(s)
  -> instantiate spec.model_cls
  -> model.fit(returns, expected_quarterly_returns, config)
  -> model.simulate(n_scenarios, horizon_quarters, rng)
  -> build ModelResult
  -> write results/<spec.family>/<spec.method>/
  -> optionally rebuild results/compare/
```

Do not bypass `run_risk_model()` for model-specific reporting or writes.

## Registered Models

| CLI name | Family | Method | File |
| --- | --- | --- | --- |
| `parametric_multivariate_normal` | `parametric` | `multivariate_normal` | `src/approaches/parametric/multivariate_normal.py` |
| `parametric_garch` | `parametric` | `garch` | `src/approaches/parametric/garch.py` |
| `parametric_gjr_garch` | `parametric` | `gjr_garch` | `src/approaches/parametric/gjr_garch.py` |
| `historical_quarterly_bootstrap` | `non_parametric` | `historical_bootstrap` | `src/approaches/non_parametric/historical_bootstrap.py` |
| `ewma_filtered_historical_bootstrap` | `hybrid` | `ewma_filtered_bootstrap` | `src/approaches/hybrid/ewma_filtered_bootstrap.py` |
| `gaussian_copula` | `hybrid` | `gaussian_copula` | `src/approaches/hybrid/gaussian_copula.py` |

Output dir = `results/<family>/<method>/`, derived from `ModelSpec`, not hardcoded constants.

## Model Contract

Every model subclasses `BaseRiskModel` from `src/core/types.py`.

Required class attrs:

```python
model_name = "unique_lower_snake_case_cli_name"
family = "parametric"  # "parametric" | "non_parametric" | "hybrid"
```

Required methods:

```python
def fit(
    self,
    returns: np.ndarray,  # shape T x N
    expected_quarterly_returns: np.ndarray,  # shape N
    config: AppConfig,
) -> Self: ...


def simulate(
    self,
    n_scenarios: int,  # S
    horizon_quarters: int,  # H
    rng: np.random.Generator,
) -> np.ndarray: ...  # shape S x H x N
```

`fit()` rules:

- Store fitted params on `self` with trailing underscore attrs, e.g. `mean_`.
- Store metadata on `self.metadata_`.
- Include `**metadata_for_model(config)`.
- Include `metadata_["key_assumption"]`; comparison tables read it.
- Use `expected_quarterly_returns` as forward mean unless the method explicitly needs another mean.
- Do not write files.

`simulate()` rules:

- Return quarterly asset returns, shape `S x H x N`.
- Asset order must match `config.portfolio.assets`.
- Values must be finite.
- Values must be `> -1.0`; clamp if needed: `np.maximum(draws, -0.999999)`.
- Use the provided `rng`; never create hidden RNGs.
- Raise `RuntimeError("Model must be fit before simulate().")` if unfitted.
- Do not compute VaR/CVaR, contributions, plots, tables, or metadata.

## Registry Contract

Register exactly once at file bottom:

```python
register_model(
    ModelClass.model_name,
    ModelClass,
    family=ModelClass.family,
    method="method_output_dir",
)
```

`ModelSpec` fields:

| Field | Meaning |
| --- | --- |
| `name` | CLI model name and stable model id |
| `family` | output family dir and comparison grouping |
| `method` | output method dir |
| `model_cls` | concrete `BaseRiskModel` subclass |
| `config_key` | config section name; defaults to `name` |

`src/main.py` must import each model module until auto-discovery exists:

```python
from src.approaches.parametric import student_t  # noqa: F401
```

Never edit `MODEL_OUTPUTS` for new models. Use:

```python
from src.core.registry import model_output_dir

output_dir = model_output_dir(results_dir, "parametric_student_t")
```

## Add Model

1. Pick folder by primary assumption:

| Folder | Use for |
| --- | --- |
| `src/approaches/parametric/` | assumed distributions, fitted params, copulas |
| `src/approaches/non_parametric/` | direct empirical resampling |
| `src/approaches/hybrid/` | filters, volatility scaling, regimes, shrinkage, transformed empirical samples |

2. Create one model file.

3. Implement minimal model:

```python
"""Student-t parametric CVaR model."""

from __future__ import annotations

from typing import Any, Self

import numpy as np

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel


class StudentTModel(BaseRiskModel):
    model_name = "parametric_student_t"
    family = "parametric"

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
    ) -> Self:
        self.mean_ = expected_quarterly_returns.astype(np.float64, copy=True)
        self.scale_ = returns.std(axis=0, ddof=1).astype(np.float64, copy=False)
        self.metadata_ = {
            **metadata_for_model(config),
            "key_assumption": "Replace with exact model assumption.",
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Model must be fit before simulate().")
        draws = rng.normal(
            loc=self.mean_,
            scale=self.scale_,
            size=(n_scenarios, horizon_quarters, self.mean_.size),
        )
        return np.maximum(draws, -0.999999).astype(np.float64, copy=False)


register_model(
    StudentTModel.model_name,
    StudentTModel,
    family=StudentTModel.family,
    method="student_t",
)
```

4. Add `src/main.py` import.

5. Add config only when new knobs are required:

- `src/core/types.py`: add config dataclass + `AppConfig` field.
- `src/core/config.py`: add `DEFAULT_CONFIG` value + YAML merge.
- `configs/default.yaml`: add YAML section.
- `src/core/validation.py`: validate values that can break math.

Prefer config key = `ModelSpec.config_key` = model name, e.g. `parametric_student_t`.

6. Add focused tests:

- `fit()` stores fitted params.
- `simulate()` before `fit()` raises `RuntimeError`.
- `simulate()` after `fit()` returns `S x H x N`.
- simulated values are finite and `> -1.0`.
- same seed gives same output.
- `list_models()` includes the model.
- `get_model_spec(model_name)` has expected `family`, `method`, `config_key`.
- `model_output_dir(results_dir, model_name)` resolves to `results/<family>/<method>/`.

7. Run checks:

```bash
uv run python -m pytest
uv run python -m ruff check src tests
uv run python -m src.main --config configs/default.yaml --models parametric_student_t --n-scenarios 1000 --no-compare
```

## Output Contract

Default per-model output:

```text
results/<family>/<method>/
  tables/risk_summary.csv
  tables/cvar_contributions.csv
  tables/var_contributions.csv
  tables/tail_scenarios.csv
  tables/loss_distribution.csv
  metadata/metadata.json
  figures/loss_distribution.png
  figures/cvar_contributions.png
  figures/var_contributions.png
  figures/tail_contribution_heatmap.png
```

Config flags can skip `tail_scenarios.csv` and figures. Core tables, loss distribution, and metadata are always written.

Comparison output:

```text
results/compare/tables/model_risk_summary.csv
results/compare/tables/model_contribution_summary.csv
results/compare/tables/model_var_contribution_summary.csv
results/compare/tables/model_assumptions.csv
results/compare/figures/cvar_by_model.png
results/compare/figures/var_by_model.png
results/compare/figures/contribution_by_model_grouped_bar.png
results/compare/figures/contribution_by_model_stacked_bar.png
results/compare/figures/var_contribution_by_model_grouped_bar.png
results/compare/figures/var_contribution_by_model_stacked_bar.png
results/compare/figures/loss_distribution_overlay.png
results/compare/figures/cvar_method_taxonomy_tree.png
```

## Risk Math

- Loss convention: positive loss is bad; larger loss is worse.
- `compute_path_losses()` compounds quarterly rebalanced portfolio returns.
- VaR/CVaR use the right tail of losses.
- Headline `VaR_95` = smallest loss inside the selected worst tail, not the interpolated quantile.
- `empirical_quantile_95` stores `np.quantile(losses, confidence)`.
- `CVaR_95` = mean loss over the selected worst tail.

## Common Failures

| Symptom | Cause |
| --- | --- |
| `Unknown model` | missing registration, missing `src/main.py` import, or typo |
| model absent from CLI `all` | module not imported in `src/main.py` |
| wrong output dir | wrong registered `family` or `method` |
| shape error | `simulate()` did not return `S x H x N` |
| compounding error | simulated return contains `<= -1.0` |
| non-reproducible run | model ignored provided `rng` |
| empty assumption table cell | missing `metadata_["key_assumption"]` |
| config load error | new config field missing from `AppConfig`, `DEFAULT_CONFIG`, YAML merge, or YAML |
