"""Clayton copula MC engine with Normal marginals — lower-tail dependence only."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import kendalltau

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel, DataBundle

from ._copula_utils import back_transform, fit_normal_marginals, probability_integral_transform


def _fit_clayton_theta(u_scores: np.ndarray) -> float:
    """Fit Clayton theta via Kendall's tau method of moments.

    tau = theta / (theta + 2)  =>  theta = 2*tau / (1 - tau).
    Uses the average pairwise tau. Clips to [0.05, 30].
    Lower-tail dependence coefficient: lambda_L = 2^{-1/theta}.
    """
    _n, d = u_scores.shape
    taus: list[float] = []
    for i in range(d):
        for j in range(i + 1, d):
            tau, _ = kendalltau(u_scores[:, i], u_scores[:, j])
            taus.append(float(tau))
    tau_avg = max(float(np.mean(taus)), 0.01)
    theta = 2.0 * tau_avg / (1.0 - tau_avg)
    return float(np.clip(theta, 0.05, 30.0))


class ClaytonCopulaMCModel(BaseRiskModel):
    """Clayton copula with Normal(assignment_mu, historical_sigma) marginals.

    Introduces lower-tail dependence only: assets crash together more severely
    than their average correlation implies, while upside moves are closer to
    independent. Simulated via the Gamma frailty algorithm:
      V ~ Gamma(1/theta, 1); E_i ~ Exp(1); U_i = (1 + E_i/V)^{-1/theta}.
    """

    model_name = "copula_clayton"
    family = "parametric"

    def __init__(self) -> None:
        self.mu_: np.ndarray | None = None
        self.sigma_: np.ndarray | None = None
        self.theta_: float | None = None
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
        *,
        _data: DataBundle | None = None,
    ) -> ClaytonCopulaMCModel:
        mu, sigma = fit_normal_marginals(returns, expected_quarterly_returns)
        u_hist = probability_integral_transform(returns, mu, sigma)
        theta = _fit_clayton_theta(u_hist)
        self.mu_ = mu
        self.sigma_ = sigma
        self.theta_ = theta
        self.metadata_ = {
            **metadata_for_model(config),
            "copula": "clayton",
            "fitted_theta": theta,
            "lower_tail_dependence": float(2.0 ** (-1.0 / theta)),
            "marginals": "normal(assignment_mu, historical_sigma)",
            "key_assumption": (
                "Clayton copula (lower-tail dependence only) with Normal marginals."
            ),
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if self.mu_ is None or self.sigma_ is None or self.theta_ is None:
            raise RuntimeError("Model must be fit before simulate().")
        theta = self.theta_
        d = self.mu_.size
        scenarios = np.empty((n_scenarios, horizon_quarters, d), dtype=np.float64)
        for q in range(horizon_quarters):
            frailty = rng.gamma(1.0 / theta, 1.0, size=n_scenarios)
            exp_draws = rng.exponential(1.0, size=(n_scenarios, d))
            u_sim = np.clip(
                (1.0 + exp_draws / frailty[:, np.newaxis]) ** (-1.0 / theta),
                1e-6,
                1.0 - 1e-6,
            )
            scenarios[:, q, :] = back_transform(u_sim, self.mu_, self.sigma_)
        return np.maximum(scenarios, -0.999999).astype(np.float64, copy=False)


register_model(
    "copula_clayton",
    ClaytonCopulaMCModel,
    family="parametric",
    method="copula_clayton",
)
