from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import multivariate_t
from scipy.stats import t as t_dist
from sklearn.covariance import LedoitWolf

from cvar.montecarlo.config import (
    ASSET_COLUMNS,
    DEFAULT_WEIGHTS,
    MonteCarloConfig,
    SimulationInputs,
)

from ._copula_utils import back_transform, fit_normal_marginals, probability_integral_transform


def _corr_from_lw(samples: np.ndarray) -> np.ndarray:
    """Return LW-shrunk correlation matrix from a sample matrix."""
    lw = LedoitWolf()
    lw.fit(samples)
    cov = lw.covariance_
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)
    return corr


def _fit_t_copula(u_scores: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit t-copula parameters (correlation matrix, degrees of freedom) by profile MLE.

    For each candidate df:
      1. Map uniforms to t-scores: t = t_df^{-1}(u).
      2. Estimate correlation via LW shrinkage on t-scores.
      3. Evaluate the t-copula log-likelihood:
           log c(u; corr, df) = log f_MVT(t; shape=corr) - sum_i log f_t(t_i; df)
         where shape=corr means the joint distribution uses the correlation matrix
         directly (marginals are standard t_df, consistent with Sklar's theorem).

    Lower df => heavier symmetric tail dependence. Returns (corr, df).
    """
    _n, d = u_scores.shape

    def neg_loglik(df: float) -> float:
        t_scores = t_dist.ppf(u_scores, df=df)
        corr_cand = _corr_from_lw(t_scores)
        ll_joint = float(
            multivariate_t(loc=np.zeros(d), shape=corr_cand, df=df).logpdf(t_scores).sum()
        )
        ll_margins = float(t_dist.logpdf(t_scores, df=df).sum())
        ll_copula = ll_joint - ll_margins
        return -ll_copula if np.isfinite(ll_copula) else 1e10

    result = minimize_scalar(neg_loglik, bounds=(2.5, 30.0), method="bounded")
    df_hat = float(result.x)

    t_hat = t_dist.ppf(u_scores, df=df_hat)
    corr_hat = _corr_from_lw(t_hat)
    return corr_hat, df_hat


def simulate_terminal_losses(
    inputs: SimulationInputs,
    config: MonteCarloConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """t-copula with Normal(assignment_mu, historical_sigma) marginals.

    Introduces symmetric tail dependence: extreme losses and gains become
    more correlated than average-period correlations imply. The pairwise
    tail dependence coefficient is:
      lambda = 2 * t_{df+1}(-sqrt((df+1)*(1-r)/(1+r)))
    increasing as df decreases or pairwise correlation r increases.

    Simulation per quarter:
      1. z ~ MVN(0, corr); w ~ chi2(df)
      2. t_sim = z * sqrt(df / w)   [MVT with shape=corr, marginals t_df]
      3. u_sim = t_df.cdf(t_sim)    [map back to uniforms]
      4. r_sim = mu + sigma * Phi^{-1}(u_sim)  [Normal return space]

    Returns (terminal_returns, losses, scenarios, fitted_df).
    scenarios shape: (n_simulations, horizon_quarters, n_assets).
    """
    calibration = inputs.quarterly_panel.select(*ASSET_COLUMNS).to_numpy()
    mu, sigma = fit_normal_marginals(calibration)

    u_scores = probability_integral_transform(calibration, mu, sigma)
    corr, df = _fit_t_copula(u_scores)

    rng = np.random.default_rng(config.seed)
    weights = np.asarray([DEFAULT_WEIGHTS[col] for col in ASSET_COLUMNS], dtype=np.float64)
    n_sims = config.n_simulations
    h = config.horizon_quarters
    d = len(ASSET_COLUMNS)

    chol = np.linalg.cholesky(corr)
    scenarios = np.empty((n_sims, h, d), dtype=np.float64)
    for q in range(h):
        z = rng.standard_normal((n_sims, d)) @ chol.T
        w = rng.chisquare(df, size=n_sims)
        t_sim = z * np.sqrt(df / w)[:, np.newaxis]
        u_sim = np.clip(t_dist.cdf(t_sim, df=df), 1e-6, 1.0 - 1e-6)
        scenarios[:, q, :] = back_transform(u_sim, mu, sigma)

    quarterly_portfolio_returns = scenarios @ weights
    terminal_wealth = np.prod(1.0 + quarterly_portfolio_returns, axis=1)
    terminal_returns = terminal_wealth - 1.0
    losses = -terminal_returns
    return terminal_returns, losses, scenarios, df
