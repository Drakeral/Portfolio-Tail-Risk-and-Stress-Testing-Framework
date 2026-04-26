from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.covariance import LedoitWolf

from cvar.montecarlo.config import (
    ASSET_COLUMNS,
    DEFAULT_WEIGHTS,
    EXPECTED_QUARTERLY_RETURNS,
    MonteCarloConfig,
    SimulationInputs,
)


def simulate_terminal_losses(
    inputs: SimulationInputs,
    config: MonteCarloConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, None]:
    """Simulate terminal losses using a Gaussian copula with empirical marginals.

    Separates the dependence structure (Gaussian copula) from the marginal
    distributions, estimated empirically from historical data.
    Returns (terminal_returns, losses, scenarios, None).
    scenarios shape: (n_simulations, horizon_quarters, n_assets).
    """
    calibration = inputs.quarterly_panel.select(*ASSET_COLUMNS).to_numpy()
    n_obs, n_assets = calibration.shape

    # Step 1: correlation matrix via Ledoit-Wolf on standardised returns
    hist_std = calibration.std(axis=0, ddof=1)
    hist_std = np.where(hist_std == 0, 1.0, hist_std)
    standardised = calibration / hist_std
    corr = LedoitWolf().fit(standardised).covariance_
    # Ensure diagonal is exactly 1 (LW on z-scores should give ~1 but clip for safety)
    d_inv = np.diag(1.0 / np.sqrt(np.diag(corr)))
    corr = d_inv @ corr @ d_inv

    # Step 2: Cholesky decomposition of the correlation matrix
    try:
        chol = np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        # Fall back to nearest PD matrix if small numerical issues arise
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-8)
        corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
        chol = np.linalg.cholesky(corr)

    # Assignment-specified quarterly drift and historical mean per asset
    assignment_mu = np.asarray(
        [EXPECTED_QUARTERLY_RETURNS[col] for col in ASSET_COLUMNS], dtype=np.float64
    )
    hist_mu = calibration.mean(axis=0)

    # Empirical marginal quantile grids (demeaned so we add drift separately)
    demeaned = calibration - hist_mu
    sorted_demeaned = np.sort(demeaned, axis=0)  # (n_obs, n_assets)
    # Plotting positions (Hazen): avoids 0 and 1 at the boundary
    ppoints = (np.arange(1, n_obs + 1) - 0.5) / n_obs  # (n_obs,)

    rng = np.random.default_rng(config.seed)
    n_sim = config.n_simulations
    horizon = config.horizon_quarters

    scenarios = np.empty((n_sim, horizon, n_assets), dtype=np.float64)

    for t in range(horizon):
        # Step 2: draw correlated standard normals
        z_ind = rng.standard_normal(size=(n_sim, n_assets))
        z_corr = z_ind @ chol.T  # (n_sim, n_assets)

        # Step 3: map to uniform scores
        u = norm.cdf(z_corr)  # (n_sim, n_assets)

        # Step 4: invert through empirical quantile function per asset
        for a in range(n_assets):
            simulated_demeaned = np.interp(u[:, a], ppoints, sorted_demeaned[:, a])
            # Step 5: replace historical mean with assignment drift
            scenarios[:, t, a] = simulated_demeaned + assignment_mu[a]

    weights = np.asarray([DEFAULT_WEIGHTS[col] for col in ASSET_COLUMNS], dtype=np.float64)
    quarterly_portfolio_returns = scenarios @ weights  # (n_sim, horizon)
    terminal_wealth = np.prod(1.0 + quarterly_portfolio_returns, axis=1)
    terminal_returns = terminal_wealth - 1.0
    losses = -terminal_returns
    return terminal_returns, losses, scenarios, None
