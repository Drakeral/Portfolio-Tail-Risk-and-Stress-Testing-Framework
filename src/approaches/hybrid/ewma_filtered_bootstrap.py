"""EWMA-filtered historical bootstrap CVaR model."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel, DataBundle


class EWMAFilteredBootstrapModel(BaseRiskModel):
    """Semi-parametric bootstrap of EWMA-standardized residual vectors."""

    model_name = "ewma_filtered_historical_bootstrap"
    family = "hybrid"

    def __init__(self) -> None:
        self.standardized_residuals_: np.ndarray | None = None
        self.latest_sigma_: np.ndarray | None = None
        self.expected_quarterly_returns_: np.ndarray | None = None
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
        *,
        _data: DataBundle | None = None,
    ) -> EWMAFilteredBootstrapModel:
        """Fit per-asset EWMA volatility filters and standardized residuals."""
        lam = config.ewma_filtered_historical_bootstrap.lambda_vol
        min_periods = config.ewma_filtered_historical_bootstrap.min_periods
        if not 0.0 < lam < 1.0:
            raise ValueError("EWMA lambda_vol must be between 0 and 1.")
        if returns.shape[0] <= min_periods:
            raise ValueError("Not enough return history for EWMA min_periods.")

        historical_mean = returns.mean(axis=0)
        residuals = returns - historical_mean
        sigma2 = np.empty_like(residuals)
        initial_var = np.var(residuals[:min_periods], axis=0, ddof=1)
        initial_var = np.maximum(initial_var, 1.0e-12)
        sigma2[0] = initial_var
        for idx in range(1, residuals.shape[0]):
            sigma2[idx] = lam * sigma2[idx - 1] + (1.0 - lam) * residuals[idx - 1] ** 2
        sigma = np.sqrt(np.maximum(sigma2, 1.0e-12))
        standardized = residuals[min_periods:] / sigma[min_periods:]
        finite_mask = np.all(np.isfinite(standardized), axis=1)
        standardized = standardized[finite_mask]
        if standardized.size == 0:
            raise ValueError("EWMA filtering produced no valid standardized residuals.")

        self.standardized_residuals_ = standardized.astype(np.float64, copy=False)
        self.latest_sigma_ = sigma[-1].astype(np.float64, copy=True)
        self.expected_quarterly_returns_ = expected_quarterly_returns.astype(np.float64, copy=True)
        self.metadata_ = {
            **metadata_for_model(config),
            "lambda_vol": lam,
            "min_periods": min_periods,
            "valid_standardized_residual_rows": int(standardized.shape[0]),
            "latest_sigma": self.latest_sigma_.tolist(),
            "key_assumption": (
                "Whole-vector standardized residual bootstrap with latest EWMA vol rescaling."
            ),
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample standardized residual vectors and rescale by latest EWMA volatility."""
        if (
            self.standardized_residuals_ is None
            or self.latest_sigma_ is None
            or self.expected_quarterly_returns_ is None
        ):
            raise RuntimeError("Model must be fit before simulate().")
        indices = rng.integers(
            0,
            self.standardized_residuals_.shape[0],
            size=(n_scenarios, horizon_quarters),
        )
        sampled_z = self.standardized_residuals_[indices]
        simulated = self.expected_quarterly_returns_ + sampled_z * self.latest_sigma_
        return np.maximum(simulated, -0.999999).astype(np.float64, copy=False)


register_model(
    EWMAFilteredBootstrapModel.model_name,
    EWMAFilteredBootstrapModel,
    family=EWMAFilteredBootstrapModel.family,
    method="ewma_filtered_bootstrap",
)
