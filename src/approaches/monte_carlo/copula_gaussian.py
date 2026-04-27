"""Gaussian copula MC engine with Normal(assignment_mu, historical_sigma) marginals."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel, DataBundle

from ._copula_utils import back_transform, fit_normal_marginals, probability_integral_transform


class GaussianCopulaMCModel(BaseRiskModel):
    """Gaussian copula with parametric Normal marginals (assignment mu, historical sigma).

    Separates the linear dependence structure from marginal distributions.
    With Normal marginals, this is mathematically equivalent to the Gaussian MVN
    engine — it serves as a copula baseline and validates the PIT pipeline before
    comparing against t-copula and Clayton engines.

    Distinct from ``gaussian_copula`` (hybrid family) which uses empirical marginals.
    """

    model_name = "copula_gaussian"
    family = "parametric"

    def __init__(self) -> None:
        self.mu_: np.ndarray | None = None
        self.sigma_: np.ndarray | None = None
        self.chol_: np.ndarray | None = None
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
        *,
        _data: DataBundle | None = None,
    ) -> GaussianCopulaMCModel:
        mu, sigma = fit_normal_marginals(returns, expected_quarterly_returns)
        u_scores = probability_integral_transform(returns, mu, sigma)

        from scipy.stats import norm  # noqa: PLC0415

        z_hist = norm.ppf(u_scores)
        lw = LedoitWolf()
        lw.fit(z_hist)
        cov_z = lw.covariance_
        std_z = np.sqrt(np.diag(cov_z))
        corr = cov_z / np.outer(std_z, std_z)
        corr = (corr + corr.T) / 2.0
        np.fill_diagonal(corr, 1.0)

        self.mu_ = mu
        self.sigma_ = sigma
        self.chol_ = np.linalg.cholesky(corr)
        self.metadata_ = {
            **metadata_for_model(config),
            "copula": "gaussian",
            "marginals": "normal(assignment_mu, historical_sigma)",
            "key_assumption": "Gaussian copula with LW correlation; Normal marginals.",
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if self.mu_ is None or self.sigma_ is None or self.chol_ is None:
            raise RuntimeError("Model must be fit before simulate().")
        from scipy.stats import norm  # noqa: PLC0415

        d = self.mu_.size
        scenarios = np.empty((n_scenarios, horizon_quarters, d), dtype=np.float64)
        for q in range(horizon_quarters):
            z_sim = rng.standard_normal((n_scenarios, d)) @ self.chol_.T
            u_sim = np.clip(norm.cdf(z_sim), 1e-6, 1.0 - 1e-6)
            scenarios[:, q, :] = back_transform(u_sim, self.mu_, self.sigma_)
        return np.maximum(scenarios, -0.999999).astype(np.float64, copy=False)


register_model(
    "copula_gaussian",
    GaussianCopulaMCModel,
    family="parametric",
    method="copula_gaussian",
)
