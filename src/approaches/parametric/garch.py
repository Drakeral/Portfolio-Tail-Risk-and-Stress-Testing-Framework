"""Parametric GARCH(1,1)-style CVaR model."""

from __future__ import annotations

from typing import Any, Self

import numpy as np

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel, DataBundle

OMEGA_FLOOR = 1.0e-10
MIN_VARIANCE = 1.0e-12
MAX_NEGATIVE_RETURN = -0.999999


class GarchModel(BaseRiskModel):
    """Parametric model with univariate GARCH volatility and correlated shocks."""

    model_name = "parametric_garch"
    family = "parametric"

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.omega_: np.ndarray | None = None
        self.alpha_: float = 0.08
        self.beta_: float = 0.88
        self.last_variance_: np.ndarray | None = None
        self.residual_correlation_: np.ndarray | None = None
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
        *,
        _data: DataBundle | None = None,
    ) -> Self:
        """Estimate simple GARCH-style parameters from quarterly returns."""
        ret_arr = np.asarray(returns, dtype=np.float64)
        historical_mean = ret_arr.mean(axis=0)
        residuals = ret_arr - historical_mean

        unconditional_variance = residuals.var(axis=0, ddof=1)
        unconditional_variance = np.maximum(unconditional_variance, MIN_VARIANCE)

        persistence = self.alpha_ + self.beta_
        self.omega_ = np.maximum(
            unconditional_variance * (1.0 - persistence),
            OMEGA_FLOOR,
        )

        variance_path = np.empty_like(residuals)
        variance_path[0] = unconditional_variance

        for idx in range(1, residuals.shape[0]):
            variance_path[idx] = (
                self.omega_
                + self.alpha_ * residuals[idx - 1] ** 2
                + self.beta_ * variance_path[idx - 1]
            )
            variance_path[idx] = np.maximum(variance_path[idx], MIN_VARIANCE)

        standardized = residuals / np.sqrt(variance_path)
        correlation = np.corrcoef(standardized, rowvar=False)
        correlation = np.nan_to_num(correlation, nan=0.0)
        correlation = 0.5 * (correlation + correlation.T)
        np.fill_diagonal(correlation, 1.0)

        min_eigen = float(np.linalg.eigvalsh(correlation).min())
        if min_eigen < MIN_VARIANCE:
            correlation += np.eye(correlation.shape[0]) * (MIN_VARIANCE - min_eigen)

        self.mean_ = expected_quarterly_returns.astype(np.float64, copy=True)
        self.last_variance_ = variance_path[-1].astype(np.float64, copy=True)
        self.residual_correlation_ = correlation.astype(np.float64, copy=False)

        self.metadata_ = {
            **metadata_for_model(config),
            "alpha": self.alpha_,
            "beta": self.beta_,
            "omega": self.omega_.tolist(),
            "last_variance": self.last_variance_.tolist(),
            "key_assumption": (
                "Univariate GARCH(1,1)-style volatility per asset with correlated "
                "standardized normal shocks."
            ),
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate correlated quarterly returns with time-varying volatility."""
        if (
            self.mean_ is None
            or self.omega_ is None
            or self.last_variance_ is None
            or self.residual_correlation_ is None
        ):
            raise RuntimeError("Model must be fit before simulate().")

        n_assets = self.mean_.size
        paths = np.empty((n_scenarios, horizon_quarters, n_assets), dtype=np.float64)
        variance = np.broadcast_to(
            self.last_variance_,
            (n_scenarios, n_assets),
        ).copy()

        shocks = rng.multivariate_normal(
            mean=np.zeros(n_assets),
            cov=self.residual_correlation_,
            size=(n_scenarios, horizon_quarters),
            method="svd",
        )

        for step in range(horizon_quarters):
            innovation = np.sqrt(np.maximum(variance, MIN_VARIANCE)) * shocks[:, step, :]
            paths[:, step, :] = self.mean_ + innovation

            variance = self.omega_ + self.alpha_ * innovation**2 + self.beta_ * variance
            variance = np.maximum(variance, MIN_VARIANCE)

        return np.maximum(paths, MAX_NEGATIVE_RETURN).astype(np.float64, copy=False)


register_model(
    GarchModel.model_name,
    GarchModel,
    family=GarchModel.family,
    method="garch",
)
