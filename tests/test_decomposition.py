import numpy as np

from src.core.decomposition import (
    assert_contribution_additivity,
    compute_scenario_asset_contributions,
    compute_tail_scenario_contributions,
    compute_var_scenario_contributions,
)
from src.core.risk_metrics import compute_var_cvar
from src.core.simulation import compute_path_losses


def test_scenario_asset_contributions_add_to_terminal_losses():
    paths = np.array(
        [
            [[0.10, 0.00], [0.00, 0.05]],
            [[-0.20, -0.10], [0.10, 0.00]],
            [[0.00, 0.00], [0.00, 0.00]],
        ],
    )
    weights = np.array([0.60, 0.40])

    losses, _, _ = compute_path_losses(paths, weights)
    contributions = compute_scenario_asset_contributions(paths, weights)

    np.testing.assert_allclose(contributions.sum(axis=1), losses)
    assert_contribution_additivity(paths, weights)


def test_tail_contribution_tables_sum_to_selected_risk_measure():
    paths = np.array(
        [
            [[0.10, 0.00], [0.00, 0.05]],
            [[-0.20, -0.10], [0.10, 0.00]],
            [[0.00, 0.00], [0.00, 0.00]],
        ],
    )
    weights = np.array([0.60, 0.40])
    losses, _, _ = compute_path_losses(paths, weights)
    tail = compute_var_cvar(losses, confidence=0.80)
    asset_names = ("EQUITY", "BONDS")
    display_names = ("Equity", "Bonds")
    expected_returns = np.array([0.06, 0.04])

    cvar_frame, tail_matrix = compute_tail_scenario_contributions(
        paths,
        weights,
        tail.tail_indices,
        tail.cvar,
        asset_names,
        display_names,
        expected_returns,
    )
    var_frame = compute_var_scenario_contributions(
        paths,
        weights,
        losses,
        tail.tail_indices,
        tail.var,
        asset_names,
        display_names,
        expected_returns,
    )

    assert cvar_frame.get_column("asset").to_list() == list(asset_names)
    assert tail_matrix.shape == (1, 2)
    np.testing.assert_allclose(cvar_frame.get_column("contribution").sum(), tail.cvar)
    np.testing.assert_allclose(var_frame.get_column("contribution").sum(), tail.var)
