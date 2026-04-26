import numpy as np
import pytest

from src.approaches.non_parametric.historical_bootstrap import HistoricalBootstrapModel
from src.approaches.parametric.multivariate_normal import MultivariateNormalModel
from src.core.config import DEFAULT_CONFIG


def test_historical_bootstrap_samples_whole_quarterly_vectors_after_fit():
    returns = np.array(
        [
            [0.01, 0.02],
            [0.03, -0.01],
            [-0.02, 0.04],
        ],
    )
    expected = np.array([0.005, 0.006])
    model = HistoricalBootstrapModel().fit(returns, expected, DEFAULT_CONFIG)

    paths = model.simulate(5, 3, np.random.default_rng(123))

    candidates = returns - returns.mean(axis=0) + expected
    flattened = paths.reshape(-1, returns.shape[1])
    matches = np.isclose(flattened[:, None, :], candidates[None, :, :]).all(axis=2)
    assert paths.shape == (5, 3, 2)
    assert matches.any(axis=1).all()


def test_models_reject_simulation_before_fit():
    rng = np.random.default_rng(123)

    with pytest.raises(RuntimeError, match="fit"):
        HistoricalBootstrapModel().simulate(1, 1, rng)
    with pytest.raises(RuntimeError, match="fit"):
        MultivariateNormalModel().simulate(1, 1, rng)


def test_multivariate_normal_fit_loads_singular_covariance_with_jitter():
    returns = np.array(
        [
            [0.01, 0.01],
            [0.02, 0.02],
            [0.03, 0.03],
            [0.04, 0.04],
        ],
    )
    expected = np.array([0.005, 0.006])
    model = MultivariateNormalModel().fit(returns, expected, DEFAULT_CONFIG)

    assert model.covariance_ is not None
    assert model.metadata_["diagonal_loading"] > 0.0
    assert np.linalg.eigvalsh(model.covariance_).min() >= 0.0
    paths = model.simulate(4, 2, np.random.default_rng(123))
    assert paths.shape == (4, 2, 2)
