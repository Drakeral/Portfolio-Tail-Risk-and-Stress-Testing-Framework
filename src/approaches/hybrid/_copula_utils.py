"""Shared Normal-marginal utilities for copula-based MC engines."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def fit_normal_marginals(
    returns: np.ndarray,
    expected_quarterly_returns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mu, sigma) for Normal marginals: assignment mu, historical sigma."""
    mu = expected_quarterly_returns.astype(np.float64, copy=True)
    sigma = returns.std(axis=0, ddof=1)
    sigma = np.where(sigma == 0, 1.0, sigma)
    return mu, sigma


def probability_integral_transform(
    returns: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Map returns to Uniform(0,1) via Normal(mu, sigma) marginal CDFs.

    Clips to (eps, 1-eps) to prevent inf in downstream inverse transforms.
    """
    z = (returns - mu) / sigma
    return np.clip(norm.cdf(z), 1e-6, 1.0 - 1e-6)


def back_transform(uniforms: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Invert Normal marginal CDFs: Uniform(0,1) -> returns."""
    return mu + sigma * norm.ppf(uniforms)
