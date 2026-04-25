from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import multivariate_t
from sklearn.covariance import LedoitWolf

from cvar.montecarlo.config import (
    ASSET_COLUMNS,
    DEFAULT_WEIGHTS,
    EXPECTED_QUARTERLY_RETURNS,
    MonteCarloConfig,
    SimulationInputs,
)


def fit_degrees_of_freedom(calibration: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> float:
    """Fit degrees of freedom via profile MLE for a multivariate t-distribution.

    The scale matrix is adjusted at each candidate df so that Cov(X) = cov
    regardless of df, isolating the tail-shape effect of df from the spread.
    Returns df in [2.5, 30]; values near 30 are effectively normal.
    """
    def neg_loglik(df: float) -> float:
        shape = cov * (df - 2.0) / df
        return float(-multivariate_t(loc=mu, shape=shape, df=df).logpdf(calibration).sum())

    result = minimize_scalar(neg_loglik, bounds=(2.5, 30.0), method="bounded")
    return float(result.x)


def simulate_terminal_losses(
    inputs: SimulationInputs,
    config: MonteCarloConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate terminal losses using a multivariate Student-t distribution.

    Two improvements over the Gaussian engine:

    1. Ledoit-Wolf shrinkage reduces covariance estimation error — critical with
       ~95 quarterly observations and a 4x4 covariance matrix to estimate.

    2. Multivariate t-distribution with MLE-fitted degrees of freedom captures
       fat tails and negative skewness in return distributions, which directly
       widens the gap between VaR and CVaR versus the normal assumption.

    Scenarios are drawn using the standard representation
        T = μ + Z * sqrt(df / W),  Z ~ MVN(0, shape),  W ~ χ²(df)
    where shape = cov * (df-2)/df so that Cov(T) = cov.
    """
    calibration = inputs.quarterly_panel.select(*ASSET_COLUMNS).to_numpy()
    mu = np.asarray([EXPECTED_QUARTERLY_RETURNS[col] for col in ASSET_COLUMNS], dtype=np.float64)

    cov = LedoitWolf().fit(calibration).covariance_
    df = fit_degrees_of_freedom(calibration, mu, cov)
    # Scale matrix adjusted so Cov(T) = cov regardless of df.
    shape = cov * (df - 2.0) / df

    rng = np.random.default_rng(config.seed)
    d = len(ASSET_COLUMNS)

    # Z ~ MVN(0, shape): (n_simulations, horizon_quarters, d)
    z = rng.multivariate_normal(
        mean=np.zeros(d),
        cov=shape,
        size=(config.n_simulations, config.horizon_quarters),
        check_valid="warn",
    )
    # W ~ chi2(df): (n_simulations, horizon_quarters)
    w = rng.chisquare(df, size=(config.n_simulations, config.horizon_quarters))

    scenarios = mu + z * np.sqrt(df / w)[..., np.newaxis]

    weights = np.asarray([DEFAULT_WEIGHTS[col] for col in ASSET_COLUMNS], dtype=np.float64)
    quarterly_portfolio_returns = scenarios @ weights  # (n_simulations, horizon_quarters)
    terminal_wealth = np.prod(1.0 + quarterly_portfolio_returns, axis=1)
    terminal_returns = terminal_wealth - 1.0
    losses = -terminal_returns
    return terminal_returns, losses
