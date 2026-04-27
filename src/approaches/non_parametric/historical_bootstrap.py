"""Historical quarterly vector bootstrap CVaR model."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel, DataBundle


class HistoricalBootstrapModel(BaseRiskModel):
    """Non-parametric bootstrap that samples whole quarterly cross-asset vectors."""

    model_name = "historical_quarterly_bootstrap"
    family = "non_parametric"

    def __init__(self) -> None:
        self.expected_quarterly_returns_: np.ndarray | None = None
        self.sample_matrix_: np.ndarray | None = None
        self.use_residual_bootstrap_: bool = True
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
        *,
        _data: DataBundle | None = None,
    ) -> HistoricalBootstrapModel:
        """Store raw or demeaned quarterly vectors for bootstrap simulation."""
        historical_mean = returns.mean(axis=0)
        self.use_residual_bootstrap_ = config.historical_quarterly_bootstrap.use_residual_bootstrap
        self.expected_quarterly_returns_ = expected_quarterly_returns.astype(np.float64, copy=True)
        self.sample_matrix_ = (
            returns - historical_mean if self.use_residual_bootstrap_ else returns.copy()
        )
        self.metadata_ = {
            **metadata_for_model(config),
            "sample_whole_vectors": config.historical_quarterly_bootstrap.sample_whole_vectors,
            "use_residual_bootstrap": self.use_residual_bootstrap_,
            "historical_quarterly_mean": historical_mean.tolist(),
            "key_assumption": (
                "Whole-vector quarterly residual bootstrap preserves empirical co-movement."
            ),
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample historical quarterly vectors with replacement."""
        if self.sample_matrix_ is None or self.expected_quarterly_returns_ is None:
            raise RuntimeError("Model must be fit before simulate().")
        indices = rng.integers(
            0,
            self.sample_matrix_.shape[0],
            size=(n_scenarios, horizon_quarters),
        )
        sampled = self.sample_matrix_[indices]
        if self.use_residual_bootstrap_:
            sampled = sampled + self.expected_quarterly_returns_
        return np.maximum(sampled, -0.999999).astype(np.float64, copy=False)


register_model(
    HistoricalBootstrapModel.model_name,
    HistoricalBootstrapModel,
    family=HistoricalBootstrapModel.family,
    method="historical_bootstrap",
)
