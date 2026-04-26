# `src` Framework Guide

## Outline

1. Mental model.
2. Design patterns used.
3. Module map.
4. Execution flow.
5. Model contract.
6. Add-model checklist.
7. Output contract.
8. Failure modes.

## Mental Model

`src` runs comparable 3-year, quarterly rebalanced portfolio VaR/CVaR models.

- Approach modules only generate simulated quarterly asset-return paths.
- Core modules own config, data loading, validation, risk math, attribution, plotting, metadata, and disk writes.
- Compare modules read standardized model outputs and build cross-model tables/figures.
- Loss convention: positive loss is bad; larger loss is worse.
- Reproducibility comes from YAML config plus CLI overrides.

Keep comparisons fair: same data, portfolio weights, horizon, confidence, expected returns, seed, output schema, VaR/CVaR math, and contribution math.

## Design Patterns Used

| Pattern | Where | Purpose | LLM coding rule |
| --- | --- | --- | --- |
| Strategy | `BaseRiskModel.fit()`, `BaseRiskModel.simulate()` | Swap VaR/CVaR methods behind one interface. | New model implements only model-specific path generation. |
| Registry/factory | `register_model()`, `get_model()`, `src/main.py` imports | Map CLI names to model classes. | Add import in `src/main.py`; add `register_model(...)` at file bottom. |
| Template workflow | `run_risk_model()` | Force same fit/simulate/report/write pipeline for every model. | Do not bypass runner for model-specific reporting. |
| DTO/value objects | Dataclasses in `src/core/types.py` | Carry config, data, tail risk, and results with stable field names. | Reuse existing dataclasses; avoid loose dicts for shared contracts. |
| Separation of concerns | `approaches/`, `core/`, `compare/` | Keep simulation logic separate from math, IO, plots, and comparison. | Do not write files or compute output tables inside approach modules. |
| Dependency injection | `run_risk_model(..., writer=...)` | Let tests/future flows swap artifact writer. | Pass writer explicitly when testing output behavior. |
| Functional core | `risk_metrics.py`, `simulation.py`, `decomposition.py` | Pure math is easy to test and reuse. | Put deterministic calculations in core fns, not model classes. |

## Module Map

```text
src/
  main.py                         CLI. Imports models so registration runs.

  core/
    config.py                     YAML -> AppConfig.
    validation.py                 Config/data/weight checks.
    data_loader.py                Final parquet -> DataBundle.
    types.py                      Dataclasses + BaseRiskModel.
    registry.py                   CLI name -> model class.
    runner.py                     Shared fit -> simulate -> report -> write flow.
    reporting.py                  ModelResult + metadata + expected returns.
    risk_metrics.py               Loss-positive VaR/CVaR.
    decomposition.py              VaR/CVaR asset contributions.
    simulation.py                 Rebalanced terminal-loss math.
    plotting.py                   Per-model plots + taxonomy tree.
    output_writer.py              CSV/JSON/PNG writer.
    constants.py                  model_name -> results folder.
    expected_returns.py           Annual/quarterly conversion.
    utils.py                      Small IO helpers.

  approaches/
    parametric/                   Distribution or fitted-parameter models.
    non_parametric/               Empirical resampling models.
    hybrid/                       Empirical data plus filters/transforms.

  compare/
    compare_models.py             Comparison workflow.
    comparison_tables.py          Cross-model CSVs.
    comparison_plots.py           Cross-model PNGs.
```

## Execution Flow

```text
python -m src.main
  -> load AppConfig from YAML
  -> apply CLI overrides
  -> load aligned quarterly returns
  -> select registered model(s)
  -> model.fit(returns, expected_quarterly_returns, config)
  -> model.simulate(n_scenarios, horizon_quarters, rng)
  -> build ModelResult
  -> write model artifacts
  -> optionally rebuild comparison artifacts
```

## Existing Models

| CLI `model_name` | Family | File | Output dir |
| --- | --- | --- | --- |
| `parametric_multivariate_normal` | `parametric` | `src/approaches/parametric/multivariate_normal.py` | `results/parametric/multivariate_normal/` |
| `historical_quarterly_bootstrap` | `non_parametric` | `src/approaches/non_parametric/historical_bootstrap.py` | `results/non_parametric/historical_bootstrap/` |
| `ewma_filtered_historical_bootstrap` | `hybrid` | `src/approaches/hybrid/ewma_filtered_bootstrap.py` | `results/hybrid/ewma_filtered_bootstrap/` |

## Model Contract

Every model must subclass `BaseRiskModel` from `src/core/types.py`.

Required class attrs:

```python
model_name = "unique_lower_snake_case_cli_name"
family = "parametric"  # or "non_parametric" or "hybrid"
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

`simulate()` rules:

- Return quarterly asset returns with shape `S x H x N`.
- Asset order must match `config.portfolio.assets`.
- Values must be finite.
- Values must be `> -1.0`; use `np.maximum(draws, -0.999999)` if needed.
- Use provided `rng`; never create a hidden RNG.
- Raise `RuntimeError("Model must be fit before simulate().")` if unfitted.
- Do not write files. `core/output_writer.py` owns disk output.

`fit()` rules:

- Store fitted params on `self` with trailing underscore attrs, e.g. `mean_`.
- Store metadata on `self.metadata_`.
- Include `**metadata_for_model(config)` and `"key_assumption"`.
- Use `expected_quarterly_returns` as forward mean unless method explicitly requires otherwise.

## Add-Model Checklist

1. Pick folder by main assumption.

| Folder | Use for |
| --- | --- |
| `src/approaches/parametric/` | Assumed distributions, fitted params, copulas. |
| `src/approaches/non_parametric/` | Direct empirical resampling. |
| `src/approaches/hybrid/` | Filters, volatility scaling, regimes, shrinkage, transformed empirical samples. |

2. Create one model file.

Example: `src/approaches/parametric/student_t.py`.

3. Implement this minimal shape.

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


register_model(StudentTModel.model_name, StudentTModel)
```

4. Import module in `src/main.py` so `register_model(...)` runs.

```python
from src.approaches.parametric import student_t  # noqa: F401
```

5. Add output mapping in `src/core/constants.py`.

```python
MODEL_OUTPUTS = {
    "parametric_student_t": ("parametric", "student_t"),
}
```

Left side equals `model_name`. Right side controls `results/<family>/<method>/`.

6. Add config only if new knobs are required.

Touch all relevant places:

- `src/core/types.py`: add config dataclass + `AppConfig` field.
- `src/core/config.py`: add `DEFAULT_CONFIG` value + YAML merge.
- `configs/default.yaml`: add YAML section.
- `src/core/validation.py`: validate values that can break math.

Prefer config field name matching `model_name`, e.g. `parametric_student_t`.

7. Add tests.

Minimum checks:

- `fit()` stores fitted params.
- `simulate()` before `fit()` raises `RuntimeError`.
- `simulate()` after `fit()` returns `S x H x N`.
- outputs are finite and `> -1.0`.
- same seed gives same stochastic output.
- model appears in `list_models()`.

8. Run checks.

```bash
uv run python -m pytest
uv run python -m ruff check src tests
uv run python -m src.main --config configs/default.yaml --models parametric_student_t --n-scenarios 1000 --no-compare
```

## Output Contract

Each model writes under:

```text
results/<family>/<method>/
```

Required per-model artifacts:

```text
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

Comparison artifacts live under:

```text
results/compare/tables/
results/compare/figures/
```

## Family Rules

`parametric/`:

- Fit parameters in `fit()`.
- Sample from assumed distribution in `simulate()`.
- Keep covariance/correlation matrices symmetric and numerically valid.
- Do not bootstrap historical rows directly.

`non_parametric/`:

- Resample empirical history.
- Preserve cross-asset dependence by sampling full return vectors unless independence is intentional.
- Do not make fitted distribution params the main method.

`hybrid/`:

- Put filtering/calibration in `fit()`.
- Put path generation in `simulate()`.
- Store filter params, valid rows, latest vol/regime state, and assumptions in `metadata_`.
- Do not change output schema for one model.

## Failure Modes

| Symptom | Likely cause |
| --- | --- |
| `Unknown model` | Missing `register_model(...)`, missing `src/main.py` import, or name typo. |
| Model absent from CLI `all` | Module not imported in `src/main.py`. |
| Missing output dir | Missing `MODEL_OUTPUTS` entry. |
| Shape error | `simulate()` did not return `S x H x N`. |
| Compounding error | Simulated return contains `<= -1.0`. |
| Non-reproducible run | Model ignored provided `rng`. |
| Empty assumptions in compare table | Missing `metadata_["key_assumption"]`. |
