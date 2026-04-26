from __future__ import annotations

import numpy as np
from scipy.stats import norm

from cvar.montecarlo.config import ASSET_COLUMNS, EXPECTED_QUARTERLY_RETURNS


def fit_normal_marginals(calibration: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (mu, sigma) for Normal marginals fitted to each asset.

    Assignment mu provides the drift; historical sigma captures return spread.
    Using assignment mu keeps the drift assumption consistent with all engines.
    """
    mu = np.asarray(
        [EXPECTED_QUARTERLY_RETURNS[col] for col in ASSET_COLUMNS], dtype=np.float64
    )
    sigma = calibration.std(axis=0, ddof=1)
    return mu, sigma


def probability_integral_transform(
    calibration: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Map returns to Uniform(0,1) via Normal(mu, sigma) marginal CDFs.

    Clips to (eps, 1-eps) to prevent inf in downstream inverse transforms.
    Returns array of shape (n, d).
    """
    z = (calibration - mu) / sigma
    return np.clip(norm.cdf(z), 1e-6, 1.0 - 1e-6)


def back_transform(
    uniforms: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Invert Normal marginal CDFs: Uniform(0,1) -> returns.

    uniforms: (..., d) with values in (0, 1).
    Returns same-shape array of simulated asset returns.
    """
    return mu + sigma * norm.ppf(uniforms)
