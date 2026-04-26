"""Loss-positive VaR and CVaR calculations."""

from __future__ import annotations

from math import ceil

import numpy as np

from src.core.types import TailRiskResult


def compute_var_cvar(losses: np.ndarray, confidence: float) -> TailRiskResult:
    """Compute loss-positive right-tail VaR/CVaR with stable top-tail selection."""
    loss_values = np.asarray(losses, dtype=np.float64)
    if loss_values.ndim != 1 or loss_values.size == 0:
        raise ValueError("losses must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(loss_values)):
        raise ValueError("losses must be finite.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1.")

    n = loss_values.size
    n_tail = max(1, ceil((1.0 - confidence) * n))
    tail_indices = np.argpartition(loss_values, n - n_tail)[n - n_tail :]
    tail_losses = loss_values[tail_indices]
    var = float(tail_losses.min())
    cvar = float(tail_losses.mean())
    empirical_quantile = float(np.quantile(loss_values, confidence))
    order = np.argsort(loss_values[tail_indices])[::-1]
    return TailRiskResult(
        var=var,
        cvar=cvar,
        empirical_quantile=empirical_quantile,
        tail_indices=tail_indices[order],
        n_tail=n_tail,
    )
