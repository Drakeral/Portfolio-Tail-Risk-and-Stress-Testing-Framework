from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from cvar.montecarlo import MonteCarloConfig
from cvar.montecarlo.config import SimulationInputs
from cvar.montecarlo.engines import _ENGINES, simulate_terminal_losses


def _make_panel(n: int = 30) -> pl.DataFrame:
    quarter_ends = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
    dates: list[date] = []
    y, q = 2000, 1
    for _ in range(n):
        month, day = quarter_ends[q]
        dates.append(date(y, month, day))
        q = q % 4 + 1
        if q == 1:
            y += 1
    rng = np.random.default_rng(42)
    return pl.DataFrame(
        {
            "date": dates,
            "SPY": rng.normal(0.02, 0.05, n).tolist(),
            "AGG": rng.normal(0.005, 0.01, n).tolist(),
            "CAMBRIDGE_ASSOCIATES": rng.normal(0.03, 0.06, n).tolist(),
            "NCREIF": rng.normal(0.02, 0.02, n).tolist(),
        },
        schema={
            "date": pl.Date,
            "SPY": pl.Float64,
            "AGG": pl.Float64,
            "CAMBRIDGE_ASSOCIATES": pl.Float64,
            "NCREIF": pl.Float64,
        },
    )


def _fast_config(engine: str) -> MonteCarloConfig:
    return MonteCarloConfig(confidence=0.95, n_simulations=500, seed=7, engine=engine)


@pytest.mark.parametrize("engine", ["copula_gaussian", "copula_t", "copula_clayton"])
def test_output_shapes(engine: str) -> None:
    panel = _make_panel(25)
    inputs = SimulationInputs(quarterly_panel=panel)
    cfg = _fast_config(engine)
    tr, losses, scenarios, _ = simulate_terminal_losses(inputs, cfg)
    assert tr.shape == (500,)
    assert losses.shape == (500,)
    assert scenarios.shape == (500, cfg.horizon_quarters, 4)


@pytest.mark.parametrize("engine", ["copula_gaussian", "copula_t", "copula_clayton"])
def test_losses_equal_neg_returns(engine: str) -> None:
    panel = _make_panel(25)
    inputs = SimulationInputs(quarterly_panel=panel)
    tr, losses, _, _ = simulate_terminal_losses(inputs, _fast_config(engine))
    np.testing.assert_allclose(losses, -tr)


@pytest.mark.parametrize("engine", ["copula_gaussian", "copula_t", "copula_clayton"])
def test_losses_finite(engine: str) -> None:
    panel = _make_panel(25)
    inputs = SimulationInputs(quarterly_panel=panel)
    _, losses, _, _ = simulate_terminal_losses(inputs, _fast_config(engine))
    assert np.all(np.isfinite(losses))


def test_copula_gaussian_returns_none_fitted_param() -> None:
    panel = _make_panel(25)
    inputs = SimulationInputs(quarterly_panel=panel)
    _, _, _, fitted = simulate_terminal_losses(inputs, _fast_config("copula_gaussian"))
    assert fitted is None


def test_copula_t_fitted_df_in_range() -> None:
    panel = _make_panel(25)
    inputs = SimulationInputs(quarterly_panel=panel)
    _, _, _, fitted = simulate_terminal_losses(inputs, _fast_config("copula_t"))
    assert fitted is not None
    assert 2.5 <= fitted <= 30.0


def test_copula_clayton_fitted_theta_positive() -> None:
    panel = _make_panel(25)
    inputs = SimulationInputs(quarterly_panel=panel)
    _, _, _, theta = simulate_terminal_losses(inputs, _fast_config("copula_clayton"))
    assert theta is not None
    assert theta > 0.0


@pytest.mark.parametrize("engine", ["copula_gaussian", "copula_t", "copula_clayton"])
def test_deterministic_with_same_seed(engine: str) -> None:
    panel = _make_panel(25)
    inputs = SimulationInputs(quarterly_panel=panel)
    cfg = _fast_config(engine)
    _, l1, _, _ = simulate_terminal_losses(inputs, cfg)
    _, l2, _, _ = simulate_terminal_losses(inputs, cfg)
    np.testing.assert_array_equal(l1, l2)


def test_copula_engines_registered_in_dispatcher() -> None:
    for engine in ("copula_gaussian", "copula_t", "copula_clayton"):
        assert engine in _ENGINES, f"{engine} not registered in dispatcher"
