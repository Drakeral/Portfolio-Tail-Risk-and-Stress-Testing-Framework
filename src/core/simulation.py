"""Path simulation math for quarterly rebalanced portfolios."""

from __future__ import annotations

import numpy as np

PATH_RETURNS_NDIMS = 3


def compute_path_losses(
    path_returns: np.ndarray,
    weights: np.ndarray,
    initial_value: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute terminal loss from scenario path returns under quarterly rebalancing."""
    paths = np.asarray(path_returns, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if paths.ndim != PATH_RETURNS_NDIMS:
        raise ValueError("path_returns must have shape S x H x N.")
    if paths.shape[2] != w.size:
        raise ValueError("weights length must equal path_returns asset dimension.")
    if np.any(paths <= -1.0):
        raise ValueError("path returns contain values less than or equal to -100%.")

    portfolio_quarterly_returns = paths @ w
    terminal_values = initial_value * np.prod(1.0 + portfolio_quarterly_returns, axis=1)
    losses = initial_value - terminal_values
    return losses, terminal_values, portfolio_quarterly_returns


def summarize_losses(losses: np.ndarray) -> dict[str, float]:
    """Return summary statistics for a loss distribution."""
    values = np.asarray(losses, dtype=np.float64)
    return {
        "mean_loss": float(values.mean()),
        "median_loss": float(np.median(values)),
        "min_loss": float(values.min()),
        "max_loss": float(values.max()),
        "p05_loss": float(np.quantile(values, 0.05)),
        "p95_loss": float(np.quantile(values, 0.95)),
    }
