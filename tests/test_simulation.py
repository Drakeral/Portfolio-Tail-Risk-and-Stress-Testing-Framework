import numpy as np
import pytest

from src.core.simulation import compute_path_losses, summarize_losses


def test_compute_path_losses_compounds_quarterly_rebalanced_returns():
    paths = np.array(
        [
            [[0.10, 0.00], [0.00, 0.05]],
            [[-0.10, -0.20], [0.10, 0.00]],
        ],
    )
    weights = np.array([0.60, 0.40])

    losses, terminal_values, portfolio_returns = compute_path_losses(paths, weights)

    np.testing.assert_allclose(portfolio_returns, [[0.06, 0.02], [-0.14, 0.06]])
    np.testing.assert_allclose(terminal_values, [1.0812, 0.9116])
    np.testing.assert_allclose(losses, [-0.0812, 0.0884])


def test_compute_path_losses_rejects_impossible_asset_returns():
    paths = np.array([[[-1.0, 0.0]]])
    weights = np.array([0.50, 0.50])

    with pytest.raises(ValueError, match="-100%"):
        compute_path_losses(paths, weights)


def test_summarize_losses_reports_distribution_statistics():
    summary = summarize_losses(np.array([-2.0, 0.0, 2.0, 4.0]))

    assert summary["mean_loss"] == 1.0
    assert summary["median_loss"] == 1.0
    assert summary["min_loss"] == -2.0
    assert summary["max_loss"] == 4.0
    np.testing.assert_allclose(summary["p05_loss"], -1.7)
    np.testing.assert_allclose(summary["p95_loss"], 3.6999999999999993)
