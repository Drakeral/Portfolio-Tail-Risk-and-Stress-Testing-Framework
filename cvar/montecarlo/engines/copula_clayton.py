from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau

from cvar.montecarlo.config import (
    ASSET_COLUMNS,
    DEFAULT_WEIGHTS,
    MonteCarloConfig,
    SimulationInputs,
)

from ._copula_utils import back_transform, fit_normal_marginals, probability_integral_transform


def _fit_clayton_theta(u_scores: np.ndarray) -> float:
    """Fit Clayton copula parameter theta via Kendall's tau method of moments.

    For the Clayton copula: tau = theta / (theta + 2), so theta = 2*tau / (1 - tau).
    Uses the average pairwise Kendall's tau across all asset pairs.
    Clips theta to [0.05, 30]; requires theta > 0 for lower-tail dependence.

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


def simulate_terminal_losses(
    inputs: SimulationInputs,
    config: MonteCarloConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Clayton copula with Normal(assignment_mu, historical_sigma) marginals.

    Introduces lower-tail dependence only: assets crash together more severely
    than their average correlations imply, while upside moves are closer to
    independent. This asymmetry (lambda_L > 0, lambda_U = 0) is empirically
    observed in equity and private-asset returns.

    Simulation uses the Gamma frailty algorithm for d-dimensional Clayton:
      1. frailty ~ Gamma(1/theta, 1)
      2. exp_draws_i ~ Exp(1) independently for i = 1, ..., d
      3. u_i = (1 + exp_draws_i / frailty)^{-1/theta}
    The resulting (u_1, ..., u_d) follow the d-variate Clayton copula.

    Returns (terminal_returns, losses, scenarios, fitted_theta).
    scenarios shape: (n_simulations, horizon_quarters, n_assets).
    """
    calibration = inputs.quarterly_panel.select(*ASSET_COLUMNS).to_numpy()
    mu, sigma = fit_normal_marginals(calibration)

    u_hist = probability_integral_transform(calibration, mu, sigma)
    theta = _fit_clayton_theta(u_hist)

    rng = np.random.default_rng(config.seed)
    weights = np.asarray([DEFAULT_WEIGHTS[col] for col in ASSET_COLUMNS], dtype=np.float64)
    n_sims = config.n_simulations
    h = config.horizon_quarters
    d = len(ASSET_COLUMNS)

    scenarios = np.empty((n_sims, h, d), dtype=np.float64)
    for q in range(h):
        frailty = rng.gamma(1.0 / theta, 1.0, size=n_sims)
        exp_draws = rng.exponential(1.0, size=(n_sims, d))
        u_sim = np.clip(
            (1.0 + exp_draws / frailty[:, np.newaxis]) ** (-1.0 / theta),
            1e-6,
            1.0 - 1e-6,
        )
        scenarios[:, q, :] = back_transform(u_sim, mu, sigma)

    quarterly_portfolio_returns = scenarios @ weights
    terminal_wealth = np.prod(1.0 + quarterly_portfolio_returns, axis=1)
    terminal_returns = terminal_wealth - 1.0
    losses = -terminal_returns
    return terminal_returns, losses, scenarios, theta
