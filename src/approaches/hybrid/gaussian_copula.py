"""Gaussian copula with empirical marginals CVaR model."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm
from sklearn.covariance import LedoitWolf

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel, DataBundle


class GaussianCopulaModel(BaseRiskModel):
    """Gaussian copula simulation with empirical (non-parametric) marginals.

    Separates the dependence structure from the marginal distributions:
    - Dependence: Gaussian copula calibrated via Ledoit-Wolf correlation matrix.
    - Marginals: empirical quantile function (preserves historical skew/kurtosis).

    This sits between ``parametric_multivariate_normal`` (forces normal marginals)
    and ``ewma_filtered_historical_bootstrap`` (fully non-parametric) in the
    parametric-non-parametric spectrum.
    """

    model_name = "gaussian_copula"
    family = "hybrid"

    def __init__(self) -> None:
        self.chol_: np.ndarray | None = None
        self.sorted_demeaned_: np.ndarray | None = None
        self.ppoints_: np.ndarray | None = None
        self.expected_quarterly_returns_: np.ndarray | None = None
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
        *,
        _data: DataBundle | None = None,
    ) -> GaussianCopulaModel:
        """Fit Ledoit-Wolf correlation matrix and store empirical marginal grids."""
        n_obs, _n_assets = returns.shape

        hist_std = returns.std(axis=0, ddof=1)
        hist_std = np.where(hist_std == 0, 1.0, hist_std)
        standardised = returns / hist_std

        lw_cov = LedoitWolf().fit(standardised).covariance_
        d_inv = np.diag(1.0 / np.sqrt(np.diag(lw_cov)))
        corr = d_inv @ lw_cov @ d_inv

        try:
            chol = np.linalg.cholesky(corr)
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(corr)
            eigvals = np.maximum(eigvals, 1e-8)
            corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
            chol = np.linalg.cholesky(corr)

        hist_mu = returns.mean(axis=0)
        demeaned = returns - hist_mu
        sorted_demeaned = np.sort(demeaned, axis=0)
        ppoints = (np.arange(1, n_obs + 1) - 0.5) / n_obs

        self.chol_ = chol
        self.sorted_demeaned_ = sorted_demeaned
        self.ppoints_ = ppoints
        self.expected_quarterly_returns_ = expected_quarterly_returns.astype(np.float64, copy=True)
        self.metadata_ = {
            **metadata_for_model(config),
            "covariance_estimator": "LedoitWolf (on standardised returns → correlation)",
            "marginals": "empirical quantile function (Hazen plotting positions)",
            "key_assumption": (
                "Gaussian rank correlation with empirical marginals; "
                "preserves per-asset skewness and kurtosis from history."
            ),
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw copula samples and invert through per-asset empirical quantile functions."""
        if (
            self.chol_ is None
            or self.sorted_demeaned_ is None
            or self.ppoints_ is None
            or self.expected_quarterly_returns_ is None
        ):
            raise RuntimeError("Model must be fit before simulate().")

        n_assets = self.chol_.shape[0]
        scenarios = np.empty((n_scenarios, horizon_quarters, n_assets), dtype=np.float64)

        for t in range(horizon_quarters):
            z_ind = rng.standard_normal(size=(n_scenarios, n_assets))
            z_corr = z_ind @ self.chol_.T
            u = norm.cdf(z_corr)
            for a in range(n_assets):
                sim_demeaned = np.interp(u[:, a], self.ppoints_, self.sorted_demeaned_[:, a])
                scenarios[:, t, a] = sim_demeaned + self.expected_quarterly_returns_[a]

        return np.maximum(scenarios, -0.999999).astype(np.float64, copy=False)


register_model(
    GaussianCopulaModel.model_name,
    GaussianCopulaModel,
    family=GaussianCopulaModel.family,
    method="gaussian_copula",
)
