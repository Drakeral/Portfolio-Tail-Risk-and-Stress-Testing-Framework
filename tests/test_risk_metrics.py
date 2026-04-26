import numpy as np
import pytest

from src.core.risk_metrics import compute_var_cvar


def test_compute_var_cvar_uses_worst_top_tail_cutoff():
    losses = np.arange(10, dtype=np.float64)

    result = compute_var_cvar(losses, confidence=0.80)

    assert result.n_tail == 2
    assert result.var == 8.0
    assert result.tail_cutoff_var == 8.0
    assert result.cvar == 8.5
    assert result.terminal_loss_cvar == 8.5
    np.testing.assert_allclose(result.empirical_quantile, 7.2)
    np.testing.assert_array_equal(result.tail_indices, np.array([9, 8]))


@pytest.mark.parametrize(
    ("losses", "confidence", "match"),
    [
        (np.array([]), 0.95, "non-empty"),
        (np.array([[1.0, 2.0]]), 0.95, "one-dimensional"),
        (np.array([1.0, np.inf]), 0.95, "finite"),
        (np.array([1.0, 2.0]), 1.0, "between 0 and 1"),
    ],
)
def test_compute_var_cvar_rejects_invalid_inputs(losses, confidence, match):
    with pytest.raises(ValueError, match=match):
        compute_var_cvar(losses, confidence)
