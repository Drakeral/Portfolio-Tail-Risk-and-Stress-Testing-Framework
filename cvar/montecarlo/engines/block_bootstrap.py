from __future__ import annotations

import numpy as np

from cvar.montecarlo.config import (
    ASSET_COLUMNS,
    DEFAULT_WEIGHTS,
    EXPECTED_QUARTERLY_RETURNS,
    MonteCarloConfig,
    SimulationInputs,
)


def _stationary_block_bootstrap(
    calibration: np.ndarray,
    n_simulations: int,
    horizon_quarters: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Stationary block bootstrap (Politis & Romano 1994).

    Block lengths are geometrically distributed with mean `block_size`. At each
    step, a new block begins with probability 1/block_size; otherwise the sequence
    advances by one row (with circular wrap-around). This preserves stationarity
    while capturing serial dependence up to roughly `block_size` lags.

    Returns shape (n_simulations, horizon_quarters, n_assets).
    """
    n_rows = calibration.shape[0]
    p_new = 1.0 / block_size

    # Pre-sample new start positions and new-block flags for every (sim, time) cell.
    new_starts = rng.integers(0, n_rows, size=(n_simulations, horizon_quarters))
    start_new = rng.random(size=(n_simulations, horizon_quarters)) < p_new
    start_new[:, 0] = True  # always start with a fresh draw at t=0

    indices = np.empty((n_simulations, horizon_quarters), dtype=np.intp)
    current = new_starts[:, 0].copy()
    indices[:, 0] = current

    for t in range(1, horizon_quarters):
        current = np.where(start_new[:, t], new_starts[:, t], (current + 1) % n_rows)
        indices[:, t] = current

    return calibration[indices]


def simulate_terminal_losses(
    inputs: SimulationInputs,
    config: MonteCarloConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate terminal losses via a stationary block bootstrap on the quarterly panel.

    Sampling complete rows preserves the full four-asset joint distribution,
    including public-private correlations. The block structure captures serial
    dependence (autocorrelation) in private asset returns that an i.i.d. bootstrap
    would miss.

    With ~95 quarterly rows and block_size=4, the effective number of independent
    blocks is ~24 — a real limitation, but unavoidable given the data history.
    """
    if config.block_size < 1:
        raise ValueError("block_size must be at least 1.")

    calibration = inputs.quarterly_panel.select(*ASSET_COLUMNS).to_numpy()
    weights = np.asarray([DEFAULT_WEIGHTS[col] for col in ASSET_COLUMNS], dtype=np.float64)
    assignment_mu = np.asarray(
        [EXPECTED_QUARTERLY_RETURNS[col] for col in ASSET_COLUMNS], dtype=np.float64
    )

    # Recentered bootstrap: remove historical mean from each observation so the
    # bootstrap samples pure dependence/volatility structure, then add the
    # assignment-specified drift back to each simulated quarter.
    hist_mu = calibration.mean(axis=0)
    demeaned = calibration - hist_mu

    rng = np.random.default_rng(config.seed)
    scenarios = _stationary_block_bootstrap(
        demeaned,
        config.n_simulations,
        config.horizon_quarters,
        config.block_size,
        rng,
    )
    scenarios = scenarios + assignment_mu

    quarterly_portfolio_returns = scenarios @ weights  # (n_simulations, horizon_quarters)
    terminal_wealth = np.prod(1.0 + quarterly_portfolio_returns, axis=1)
    terminal_returns = terminal_wealth - 1.0
    losses = -terminal_returns
    return terminal_returns, losses
