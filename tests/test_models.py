import numpy as np
import pytest

from src.approaches.hybrid.gaussian_copula import GaussianCopulaModel
from src.approaches.non_parametric.historical_bootstrap import HistoricalBootstrapModel
from src.approaches.parametric.garch import GarchModel
from src.approaches.parametric.gjr_garch import GJRGarchModel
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
    with pytest.raises(RuntimeError, match="fit"):
        GaussianCopulaModel().simulate(1, 1, rng)
    with pytest.raises(RuntimeError, match="fit"):
        GarchModel().simulate(1, 1, rng)
    with pytest.raises(RuntimeError, match="fit"):
        GJRGarchModel().simulate(1, 1, rng)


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


def test_gaussian_copula_simulates_finite_reproducible_paths_after_fit():
    returns = np.array(
        [
            [0.01, 0.02, 0.03, 0.01],
            [0.03, -0.01, 0.04, 0.02],
            [-0.02, 0.04, 0.01, -0.01],
            [0.05, 0.01, -0.02, 0.03],
            [0.00, 0.03, 0.02, -0.02],
            [-0.01, 0.02, 0.05, 0.01],
        ],
    )
    expected = np.array([0.005, 0.006, 0.007, 0.004])
    model = GaussianCopulaModel().fit(returns, expected, DEFAULT_CONFIG)

    paths_a = model.simulate(5, 3, np.random.default_rng(123))
    paths_b = model.simulate(5, 3, np.random.default_rng(123))

    assert paths_a.shape == (5, 3, 4)
    assert np.isfinite(paths_a).all()
    assert (paths_a > -1.0).all()
    np.testing.assert_allclose(paths_a, paths_b)
    assert model.metadata_["key_assumption"]


@pytest.mark.parametrize("model_cls", [GarchModel, GJRGarchModel])
def test_garch_models_simulate_finite_reproducible_paths_after_fit(model_cls):
    returns = np.array(
        [
            [0.01, 0.02, 0.03, 0.01],
            [0.03, -0.01, 0.04, 0.02],
            [-0.02, 0.04, 0.01, -0.01],
            [0.05, 0.01, -0.02, 0.03],
            [0.00, 0.03, 0.02, -0.02],
            [-0.01, 0.02, 0.05, 0.01],
        ],
    )
    expected = np.array([0.005, 0.006, 0.007, 0.004])
    model = model_cls().fit(returns, expected, DEFAULT_CONFIG)

    paths_a = model.simulate(5, 3, np.random.default_rng(123))
    paths_b = model.simulate(5, 3, np.random.default_rng(123))

    assert paths_a.shape == (5, 3, 4)
    assert np.isfinite(paths_a).all()
    assert (paths_a > -1.0).all()
    np.testing.assert_allclose(paths_a, paths_b)
    assert model.metadata_["key_assumption"]
