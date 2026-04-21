from __future__ import annotations

import numpy as np

from src.simulation import leave_one_out_weights, simulate_rebalanced_portfolio


def test_component_losses_sum_to_terminal_loss_for_fully_invested_portfolio() -> None:
    asset_paths = np.array(
        [
            [[0.10, -0.05], [0.02, 0.01]],
            [[-0.08, 0.03], [0.04, -0.02]],
        ],
        dtype=np.float64,
    )
    weights = np.array([0.6, 0.4], dtype=np.float64)

    result = simulate_rebalanced_portfolio(asset_paths, weights, ("A", "B"))

    np.testing.assert_allclose(result.component_losses.sum(axis=1), result.terminal_loss)


def test_leave_one_out_weights_hold_removed_capital_in_cash() -> None:
    weights = np.array([0.4, 0.2, 0.25, 0.15], dtype=np.float64)

    adjusted = leave_one_out_weights(weights, 2)

    np.testing.assert_allclose(adjusted, np.array([0.4, 0.2, 0.0, 0.15]))
