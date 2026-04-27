"""Multivariate normal MC engine with Ledoit-Wolf shrinkage covariance."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel, DataBundle


class MultivariateNormalMCModel(BaseRiskModel):
    """Parametric MVN engine with Ledoit-Wolf shrinkage — MC variant.

    Identical maths to ``parametric_multivariate_normal`` but with LW shrinkage
    instead of sample covariance. Registered separately so it appears in
    MC engine comparisons and backtests.
    """

    model_name = "gaussian"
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
        *,
        _data: DataBundle | None = None,
    ) -> MultivariateNormalMCModel:
        cov = LedoitWolf().fit(returns).covariance_
        self.mean_ = expected_quarterly_returns.astype(np.float64, copy=True)
        self.covariance_ = cov.astype(np.float64, copy=False)
        self.metadata_ = {
            **metadata_for_model(config),
            "covariance_estimator": "ledoit_wolf",
            "key_assumption": "IID multivariate normal with Ledoit-Wolf shrinkage covariance.",
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if self.mean_ is None or self.covariance_ is None:
            raise RuntimeError("Model must be fit before simulate().")
        scenarios = rng.multivariate_normal(
            self.mean_,
            self.covariance_,
            size=(n_scenarios, horizon_quarters),
            check_valid="warn",
        )
        return np.maximum(scenarios, -0.999999).astype(np.float64, copy=False)


register_model("gaussian", MultivariateNormalMCModel, family="parametric", method="gaussian")
