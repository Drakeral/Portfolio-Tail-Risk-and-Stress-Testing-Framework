from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.covariance import LedoitWolf

from cvar.montecarlo.config import (
    ASSET_COLUMNS,
    DEFAULT_WEIGHTS,
    MonteCarloConfig,
    SimulationInputs,
)

from ._copula_utils import back_transform, fit_normal_marginals, probability_integral_transform


def simulate_terminal_losses(
    inputs: SimulationInputs,
    config: MonteCarloConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, None]:
    """Gaussian copula with Normal(assignment_mu, historical_sigma) marginals.

    Separates the dependence structure from the marginal distributions:
    1. Transform each asset's returns to Uniform(0,1) via the Normal CDF (PIT).
    2. Map uniforms to Normal scores via Phi^{-1}.
    3. Fit a LW-shrunk linear correlation matrix on the Normal scores.
    4. Simulate correlated Normal scores; map back through Phi and the
       Normal quantile function to return space.

    With Normal marginals this is equivalent to the Gaussian MVN engine and
    serves as a copula baseline — validates the PIT pipeline before using
    non-Gaussian copulas.

    Returns (terminal_returns, losses, scenarios, None).
    scenarios shape: (n_simulations, horizon_quarters, n_assets).
    """
    calibration = inputs.quarterly_panel.select(*ASSET_COLUMNS).to_numpy()
    mu, sigma = fit_normal_marginals(calibration)

    # Probability integral transform -> Normal copula scores
    u_scores = probability_integral_transform(calibration, mu, sigma)
    z_hist = norm.ppf(u_scores)  # (n, d)

    # LW-shrunk correlation matrix from Normal copula scores
    lw = LedoitWolf()
    lw.fit(z_hist)
    cov_z = lw.covariance_
    std_z = np.sqrt(np.diag(cov_z))
    corr = cov_z / np.outer(std_z, std_z)
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)

    rng = np.random.default_rng(config.seed)
    weights = np.asarray([DEFAULT_WEIGHTS[col] for col in ASSET_COLUMNS], dtype=np.float64)
    n_sims = config.n_simulations
    h = config.horizon_quarters
    d = len(ASSET_COLUMNS)

    chol = np.linalg.cholesky(corr)
    scenarios = np.empty((n_sims, h, d), dtype=np.float64)
    for q in range(h):
        z_sim = rng.standard_normal((n_sims, d)) @ chol.T
        u_sim = np.clip(norm.cdf(z_sim), 1e-6, 1.0 - 1e-6)
        scenarios[:, q, :] = back_transform(u_sim, mu, sigma)

    quarterly_portfolio_returns = scenarios @ weights
    terminal_wealth = np.prod(1.0 + quarterly_portfolio_returns, axis=1)
    terminal_returns = terminal_wealth - 1.0
    losses = -terminal_returns
    return terminal_returns, losses, scenarios, None
