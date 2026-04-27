"""Shared model execution workflow."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.core.output_writer import ModelOutputWriter
from src.core.reporting import build_model_result, quarterly_expected_returns

if TYPE_CHECKING:
    from pathlib import Path

    from src.core.types import AppConfig, BaseRiskModel, DataBundle, ModelResult


def run_risk_model(
    model: BaseRiskModel,
    data: DataBundle,
    config: AppConfig,
    output_dir: Path,
    *,
    writer: ModelOutputWriter | None = None,
) -> ModelResult:
    """Run fit, simulation, result assembly, and artifact writing for one model."""
    q_expected = quarterly_expected_returns(config)
    rng = np.random.default_rng(config.simulation.seed)
    model.fit(data.returns, q_expected, config, _data=data)
    paths = model.simulate(
        config.simulation.n_scenarios,
        config.portfolio.horizon_quarters,
        rng,
    )
    result = build_model_result(
        model_name=model.model_name,
        family=model.family,
        path_returns=paths,
        data=data,
        config=config,
        model_metadata=getattr(model, "metadata_", {}),
    )
    return (writer or ModelOutputWriter()).write(result, config, output_dir)
