"""Parametric multivariate normal CVaR model."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel


class MultivariateNormalModel(BaseRiskModel):
    """Parametric baseline using multivariate normal quarterly return vectors."""

    model_name = "parametric_multivariate_normal"
    family = "parametric"

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.covariance_: np.ndarray | None = None
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
    ) -> MultivariateNormalModel:
        """Estimate sample covariance and use configured forward quarterly mean."""
        covariance = np.cov(returns, rowvar=False, ddof=1)
        covariance = 0.5 * (covariance + covariance.T)
        min_eigen_before = float(np.linalg.eigvalsh(covariance).min())
        diagonal_loading = 0.0
        jitter = config.parametric_multivariate_normal.covariance_jitter
        if min_eigen_before < jitter:
            diagonal_loading = jitter - min_eigen_before
            covariance = covariance + np.eye(covariance.shape[0]) * diagonal_loading
        min_eigen_after = float(np.linalg.eigvalsh(covariance).min())
        self.mean_ = expected_quarterly_returns.astype(np.float64, copy=True)
        self.covariance_ = covariance.astype(np.float64, copy=False)
        self.metadata_ = {
            **metadata_for_model(config),
            "covariance_estimator": config.parametric_multivariate_normal.covariance_estimator,
            "covariance_jitter": jitter,
            "min_eigen_before": min_eigen_before,
            "min_eigen_after": min_eigen_after,
            "diagonal_loading": diagonal_loading,
            "key_assumption": "IID multivariate normal quarterly returns with sample covariance.",
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw correlated quarterly returns from a multivariate normal distribution."""
        if self.mean_ is None or self.covariance_ is None:
            raise RuntimeError("Model must be fit before simulate().")
        draws = rng.multivariate_normal(
            self.mean_,
            self.covariance_,
            size=(n_scenarios, horizon_quarters),
            method="svd",
        )
        return np.maximum(draws, -0.999999).astype(np.float64, copy=False)


register_model(
    MultivariateNormalModel.model_name,
    MultivariateNormalModel,
    family=MultivariateNormalModel.family,
    method="multivariate_normal",
)
