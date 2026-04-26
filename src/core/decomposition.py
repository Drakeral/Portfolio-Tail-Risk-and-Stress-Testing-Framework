"""CVaR contribution and sensitivity calculations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from src.core.risk_metrics import compute_var_cvar
from src.core.simulation import compute_path_losses

if TYPE_CHECKING:
    from collections.abc import Callable

ZERO_DENOMINATOR_TOLERANCE = 1.0e-15


def compute_scenario_asset_contributions(
    path_returns: np.ndarray,
    weights: np.ndarray,
    initial_value: float = 1.0,
) -> np.ndarray:
    """Compute exact additive loss contributions for all scenarios and assets."""
    paths = np.asarray(path_returns, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    portfolio_returns = paths @ weights
    pre_values = np.empty_like(portfolio_returns)
    pre_values[:, 0] = initial_value
    if paths.shape[1] > 1:
        pre_values[:, 1:] = initial_value * np.cumprod(1.0 + portfolio_returns[:, :-1], axis=1)
    return -np.einsum("sh,shn,n->sn", pre_values, paths, weights)


def _contribution_frame(
    contributions: np.ndarray,
    denominator: float,
    asset_names: tuple[str, ...],
    display_names: tuple[str, ...],
    weights: np.ndarray,
    expected_returns: np.ndarray,
) -> pl.DataFrame:
    denom = denominator if abs(denominator) > ZERO_DENOMINATOR_TOLERANCE else np.nan
    return pl.DataFrame(
        {
            "asset": list(asset_names),
            "display_name": list(display_names),
            "weight": weights,
            "expected_return": expected_returns,
            "contribution": contributions,
            "contribution_pct": contributions / denom,
        }
    )


def compute_tail_scenario_contributions(
    path_returns: np.ndarray,
    weights: np.ndarray,
    tail_indices: np.ndarray,
    cvar: float,
    asset_names: tuple[str, ...],
    display_names: tuple[str, ...],
    expected_returns: np.ndarray,
    initial_value: float = 1.0,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Average exact pathwise asset loss contributions over CVaR tail scenarios."""
    all_contributions = compute_scenario_asset_contributions(path_returns, weights, initial_value)
    tail_matrix = all_contributions[np.asarray(tail_indices, dtype=np.int64)]
    contributions = tail_matrix.mean(axis=0)
    return (
        _contribution_frame(
            contributions,
            cvar,
            asset_names,
            display_names,
            weights,
            expected_returns,
        ),
        tail_matrix,
    )


def compute_var_scenario_contributions(
    path_returns: np.ndarray,
    weights: np.ndarray,
    losses: np.ndarray,
    tail_indices: np.ndarray,
    var: float,
    asset_names: tuple[str, ...],
    display_names: tuple[str, ...],
    expected_returns: np.ndarray,
    initial_value: float = 1.0,
) -> pl.DataFrame:
    """Average exact asset loss contributions for scenario(s) at Tail-Cutoff VaR."""
    all_contributions = compute_scenario_asset_contributions(path_returns, weights, initial_value)
    loss_values = np.asarray(losses, dtype=np.float64)
    selected_tail = np.asarray(tail_indices, dtype=np.int64)
    cutoff_mask = np.isclose(loss_values[selected_tail], var)
    cutoff_indices = selected_tail[cutoff_mask]
    if cutoff_indices.size == 0:
        cutoff_indices = selected_tail[[int(np.argmin(np.abs(loss_values[selected_tail] - var)))]]
    contributions = all_contributions[cutoff_indices].mean(axis=0)
    return _contribution_frame(
        contributions,
        var,
        asset_names,
        display_names,
        weights,
        expected_returns,
    )


def assert_contribution_additivity(
    path_returns: np.ndarray,
    weights: np.ndarray,
    tolerance: float = 1.0e-10,
) -> None:
    """Validate that exact asset contributions sum to terminal loss."""
    losses, _, _ = compute_path_losses(path_returns, weights)
    contributions = compute_scenario_asset_contributions(path_returns, weights)
    np.testing.assert_allclose(contributions.sum(axis=1), losses, atol=tolerance)


def compute_euler_cvar_contributions(
    path_builder: Callable[[np.ndarray], np.ndarray],
    weights: np.ndarray,
    confidence: float,
    *,
    epsilon: float = 1.0e-4,
    mode: str = "cash_add",
) -> pl.DataFrame:
    """Compute finite-difference CVaR sensitivities to asset weights."""
    base_weights = np.asarray(weights, dtype=np.float64)
    base_paths = path_builder(base_weights)
    base_losses, _, _ = compute_path_losses(base_paths, base_weights)
    base_cvar = compute_var_cvar(base_losses, confidence).cvar
    rows = []
    for idx in range(base_weights.size):
        bumped = base_weights.copy()
        if mode == "cash_add":
            bumped[idx] += epsilon
        elif mode == "renormalize":
            bumped[idx] += epsilon
            bumped /= bumped.sum()
        else:
            raise ValueError("mode must be 'cash_add' or 'renormalize'.")
        bumped_paths = path_builder(bumped)
        bumped_losses, _, _ = compute_path_losses(bumped_paths, bumped)
        bumped_cvar = compute_var_cvar(bumped_losses, confidence).cvar
        marginal = (bumped_cvar - base_cvar) / epsilon
        rows.append(
            {
                "asset_index": idx,
                "mode": mode,
                "epsilon": epsilon,
                "base_cvar": base_cvar,
                "bumped_cvar": bumped_cvar,
                "marginal_cvar": marginal,
                "component_sensitivity": marginal * base_weights[idx],
            }
        )
    return pl.DataFrame(rows)
