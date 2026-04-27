"""t-copula MC engine with Normal marginals — symmetric tail dependence."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import multivariate_t
from scipy.stats import t as t_dist
from sklearn.covariance import LedoitWolf

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel, DataBundle

from ._copula_utils import back_transform, fit_normal_marginals, probability_integral_transform


def _lw_correlation(samples: np.ndarray) -> np.ndarray:
    lw = LedoitWolf()
    lw.fit(samples)
    cov = lw.covariance_
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)
    return corr


class TCopulaMCModel(BaseRiskModel):
    """t-copula with Normal(assignment_mu, historical_sigma) marginals.

    Introduces symmetric tail dependence: extreme losses and gains become
    more correlated than average-period correlations imply. The pairwise
    tail dependence coefficient increases as df decreases or correlation increases.
    Fitted df is estimated by profile MLE on the copula log-likelihood.
    """

    model_name = "copula_t"
    family = "parametric"

    def __init__(self) -> None:
        self.mu_: np.ndarray | None = None
        self.sigma_: np.ndarray | None = None
        self.corr_: np.ndarray | None = None
        self.df_: float | None = None
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
        *,
        _data: DataBundle | None = None,
    ) -> TCopulaMCModel:
        mu, sigma = fit_normal_marginals(returns, expected_quarterly_returns)
        u_scores = probability_integral_transform(returns, mu, sigma)
        _n, d = u_scores.shape

        def neg_loglik(df: float) -> float:
            t_scores = t_dist.ppf(u_scores, df=df)
            corr_cand = _lw_correlation(t_scores)
            ll_joint = float(
                multivariate_t(loc=np.zeros(d), shape=corr_cand, df=df).logpdf(t_scores).sum()
            )
            ll_margins = float(t_dist.logpdf(t_scores, df=df).sum())
            ll_copula = ll_joint - ll_margins
            return -ll_copula if np.isfinite(ll_copula) else 1e10

        result = minimize_scalar(neg_loglik, bounds=(2.5, 30.0), method="bounded")
        df_hat = float(result.x)
        corr_hat = _lw_correlation(t_dist.ppf(u_scores, df=df_hat))

        self.mu_ = mu
        self.sigma_ = sigma
        self.corr_ = corr_hat
        self.df_ = df_hat
        self.metadata_ = {
            **metadata_for_model(config),
            "copula": "t",
            "fitted_df": df_hat,
            "marginals": "normal(assignment_mu, historical_sigma)",
            "key_assumption": "t-copula with LW correlation and MLE df; Normal marginals.",
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if self.mu_ is None or self.sigma_ is None or self.corr_ is None or self.df_ is None:
            raise RuntimeError("Model must be fit before simulate().")
        df = self.df_
        chol = np.linalg.cholesky(self.corr_)
        d = self.mu_.size
        scenarios = np.empty((n_scenarios, horizon_quarters, d), dtype=np.float64)
        for q in range(horizon_quarters):
            z = rng.standard_normal((n_scenarios, d)) @ chol.T
            w = rng.chisquare(df, size=n_scenarios)
            t_sim = z * np.sqrt(df / w)[:, np.newaxis]
            u_sim = np.clip(t_dist.cdf(t_sim, df=df), 1e-6, 1.0 - 1e-6)
            scenarios[:, q, :] = back_transform(u_sim, self.mu_, self.sigma_)
        return np.maximum(scenarios, -0.999999).astype(np.float64, copy=False)


register_model("copula_t", TCopulaMCModel, family="parametric", method="copula_t")
