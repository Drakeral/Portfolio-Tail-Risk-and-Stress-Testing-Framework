from __future__ import annotations

import numpy as np

from cvar.montecarlo.config import (
    ASSET_COLUMNS,
    DEFAULT_WEIGHTS,
    EXPECTED_QUARTERLY_RETURNS,
    MonteCarloConfig,
    SimulationInputs,
)


def simulate_terminal_losses(
    inputs: SimulationInputs,
    config: MonteCarloConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate terminal returns and losses using quarterly multivariate normal draws."""
    calibration = inputs.quarterly_panel.select(*ASSET_COLUMNS).to_numpy()
    mu = np.asarray([EXPECTED_QUARTERLY_RETURNS[col] for col in ASSET_COLUMNS], dtype=np.float64)
    cov = np.cov(calibration, rowvar=False, ddof=1)

    rng = np.random.default_rng(config.seed)
    scenarios = rng.multivariate_normal(
        mean=mu,
        cov=cov,
        size=(config.n_simulations, config.horizon_quarters),
        check_valid="warn",
    )

    weights = np.asarray([DEFAULT_WEIGHTS[col] for col in ASSET_COLUMNS], dtype=np.float64)
    quarterly_portfolio_returns = np.tensordot(scenarios, weights, axes=([2], [0]))
    terminal_wealth = np.prod(1.0 + quarterly_portfolio_returns, axis=1)
    terminal_returns = terminal_wealth - 1.0
    losses = -terminal_returns
    return terminal_returns, losses
