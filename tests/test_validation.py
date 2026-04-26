import numpy as np
import pytest

from src.core.validation import validate_returns_matrix, validate_weights


def test_validate_weights_accepts_fully_invested_vector():
    validate_weights(np.array([0.40, 0.20, 0.25, 0.15]))


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        (np.array([[1.0]]), "one-dimensional"),
        (np.array([0.50, np.nan]), "finite"),
        (np.array([1.10, -0.10]), "non-negative"),
        (np.array([0.40, 0.40]), "sum to 1"),
    ],
)
def test_validate_weights_rejects_invalid_vectors(weights, match):
    with pytest.raises(ValueError, match=match):
        validate_weights(weights)


def test_validate_returns_matrix_accepts_aligned_history():
    returns = np.array(
        [
            [0.01, 0.02],
            [0.03, -0.01],
            [0.00, 0.01],
        ],
    )

    validate_returns_matrix(returns, np.array([0.60, 0.40]), horizon_quarters=2)


@pytest.mark.parametrize(
    ("returns", "weights", "horizon_quarters", "match"),
    [
        (np.array([0.01, 0.02]), np.array([1.0]), 1, "shape T x N"),
        (np.array([[0.01], [0.02]]), np.array([1.0]), 2, "at least"),
        (np.array([[0.01, 0.02], [0.03, 0.04]]), np.array([1.0]), 1, "weights length"),
        (np.array([[0.01], [np.nan]]), np.array([1.0]), 1, "non-finite"),
        (np.array([[0.01], [-1.0]]), np.array([1.0]), 1, "-100%"),
    ],
)
def test_validate_returns_matrix_rejects_invalid_inputs(
    returns,
    weights,
    horizon_quarters,
    match,
):
    with pytest.raises(ValueError, match=match):
        validate_returns_matrix(returns, weights, horizon_quarters)
