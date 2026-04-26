from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.approaches.hybrid.ewma_filtered_bootstrap import EWMAFilteredBootstrapModel
from src.approaches.hybrid.gaussian_copula import GaussianCopulaModel
from src.approaches.non_parametric.historical_bootstrap import HistoricalBootstrapModel
from src.approaches.parametric.garch import GarchModel
from src.approaches.parametric.gjr_garch import GJRGarchModel
from src.approaches.parametric.multivariate_normal import MultivariateNormalModel
from src.compare.comparison_tables import load_model_risk_summaries
from src.core.constants import MODEL_OUTPUTS
from src.core.registry import (
    ModelSpec,
    get_model,
    get_model_spec,
    list_model_specs,
    list_models,
    model_output_dir,
    register_model,
    register_model_spec,
)
from src.core.types import BaseRiskModel


class DummyModel(BaseRiskModel):
    """Minimal risk model for registry tests."""

    model_name = "unit_test_dummy_model"
    family = "unit_test"

    def fit(self, returns, expected_quarterly_returns, config):
        """Return fitted dummy model."""
        return self

    def simulate(self, n_scenarios, horizon_quarters, rng):
        """Return deterministic zero paths."""
        return np.zeros((n_scenarios, horizon_quarters, 1), dtype=np.float64)


class OtherDummyModel(DummyModel):
    """Second dummy model for duplicate-name checks."""

    model_name = "unit_test_other_dummy_model"


def test_register_model_spec_exposes_spec_and_preserves_model_factory():
    spec = ModelSpec(
        name="unit_test_spec_model",
        family="unit_test_family",
        method="unit_test_method",
        model_cls=DummyModel,
    )

    register_model_spec(spec)

    assert get_model_spec(spec.name) == spec
    assert get_model_spec(spec.name).config_key == spec.name
    assert spec in list_model_specs()
    assert spec.name in list_models()
    model = get_model(spec.name)
    assert isinstance(model, DummyModel)
    assert model.model_name == spec.name
    assert model.family == spec.family


def test_register_model_rejects_duplicate_name_with_different_spec():
    register_model(
        "unit_test_duplicate_model",
        DummyModel,
        family="unit_test_family",
        method="first_method",
    )

    with pytest.raises(ValueError, match="unit_test_duplicate_model"):
        register_model(
            "unit_test_duplicate_model",
            OtherDummyModel,
            family="unit_test_family",
            method="second_method",
        )


def test_model_output_dir_uses_registered_spec(tmp_path):
    register_model(
        "unit_test_output_model",
        DummyModel,
        family="unit_test_family",
        method="unit_test_method",
    )

    assert model_output_dir(tmp_path, "unit_test_output_model") == (
        tmp_path / "unit_test_family" / "unit_test_method"
    )


def test_model_outputs_compatibility_view_is_derived_from_specs():
    register_model(
        "unit_test_compat_model",
        DummyModel,
        family="unit_test_compat_family",
        method="unit_test_compat_method",
    )

    assert MODEL_OUTPUTS["unit_test_compat_model"] == (
        "unit_test_compat_family",
        "unit_test_compat_method",
    )


@pytest.mark.parametrize(
    ("model_name", "family", "method", "model_cls"),
    [
        (
            "parametric_multivariate_normal",
            "parametric",
            "multivariate_normal",
            MultivariateNormalModel,
        ),
        (
            "parametric_garch",
            "parametric",
            "garch",
            GarchModel,
        ),
        (
            "parametric_gjr_garch",
            "parametric",
            "gjr_garch",
            GJRGarchModel,
        ),
        (
            "historical_quarterly_bootstrap",
            "non_parametric",
            "historical_bootstrap",
            HistoricalBootstrapModel,
        ),
        (
            "ewma_filtered_historical_bootstrap",
            "hybrid",
            "ewma_filtered_bootstrap",
            EWMAFilteredBootstrapModel,
        ),
        (
            "gaussian_copula",
            "hybrid",
            "gaussian_copula",
            GaussianCopulaModel,
        ),
    ],
)
def test_builtin_models_register_expected_specs(model_name, family, method, model_cls):
    spec = get_model_spec(model_name)

    assert spec.family == family
    assert spec.method == method
    assert spec.model_cls is model_cls
    assert spec.config_key == model_name


def test_comparison_loader_reads_available_outputs_through_registered_specs(tmp_path):
    model_name = "unit_test_compare_model"
    register_model(
        model_name,
        DummyModel,
        family="unit_test_compare_family",
        method="unit_test_compare_method",
    )
    tables_dir = Path(
        model_output_dir(tmp_path, model_name),
        "tables",
    )
    tables_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "model_name": [model_name],
            "VaR_95": [0.10],
            "CVaR_95": [0.15],
        }
    ).write_csv(tables_dir / "risk_summary.csv")

    summary = load_model_risk_summaries(tmp_path)

    assert summary.filter(pl.col("model_name") == model_name).height == 1
