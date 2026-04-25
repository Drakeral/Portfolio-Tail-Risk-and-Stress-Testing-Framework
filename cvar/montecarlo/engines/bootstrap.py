from __future__ import annotations

import numpy as np

from cvar.montecarlo.config import (
    ASSET_COLUMNS,
    DEFAULT_WEIGHTS,
    PRIVATE_ASSET_COLUMNS,
    PUBLIC_ASSET_COLUMNS,
    TRADING_DAYS_PER_QUARTER,
    MonteCarloConfig,
    SimulationInputs,
)


def simulate_terminal_losses(
    inputs: SimulationInputs,
    config: MonteCarloConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap quarterly returns from the empirical daily and quarterly distributions.

    Public assets (SPY, AGG): each simulated quarter is formed by drawing
    TRADING_DAYS_PER_QUARTER daily return pairs with replacement from the full
    daily history and compounding them. Sampling aligned pairs preserves the
    SPY-AGG daily correlation.

    Private assets (CAMBRIDGE_ASSOCIATES, NCREIF): each simulated quarter draws
    one aligned quarterly return pair from the historical panel with replacement,
    preserving their correlation.

    The public-private correlation is not preserved; this is the expected trade-off
    when the two groups have different data frequencies.
    """
    if inputs.public_daily_returns is None:
        raise ValueError(
            "Bootstrap engine requires public_daily_returns in SimulationInputs. "
            "Pass data_dir to run_monte_carlo_cvar."
        )

    daily = inputs.public_daily_returns  # (n_days, 2): [SPY, AGG]
    private = inputs.quarterly_panel.select(*PRIVATE_ASSET_COLUMNS).to_numpy()  # (n_q, 2)
    weights = np.asarray([DEFAULT_WEIGHTS[col] for col in ASSET_COLUMNS], dtype=np.float64)

    rng = np.random.default_rng(config.seed)
    n_daily = daily.shape[0]
    n_quarterly = private.shape[0]

    # Draw aligned daily index pairs: (n_simulations, horizon_quarters, TRADING_DAYS_PER_QUARTER)
    daily_idx = rng.integers(
        0,
        n_daily,
        size=(config.n_simulations, config.horizon_quarters, TRADING_DAYS_PER_QUARTER),
    )
    # Compound TRADING_DAYS_PER_QUARTER daily returns → quarterly: (n_sims, horizon_q, 2)
    public_quarterly = np.prod(1.0 + daily[daily_idx], axis=2) - 1.0

    # Draw aligned private quarterly index pairs: (n_simulations, horizon_quarters)
    quarterly_idx = rng.integers(
        0, n_quarterly, size=(config.n_simulations, config.horizon_quarters)
    )
    private_quarterly = private[quarterly_idx]  # (n_simulations, horizon_quarters, 2)

    scenarios = np.concatenate([public_quarterly, private_quarterly], axis=2)

    quarterly_portfolio_returns = scenarios @ weights  # (n_simulations, horizon_quarters)
    terminal_wealth = np.prod(1.0 + quarterly_portfolio_returns, axis=1)
    terminal_returns = terminal_wealth - 1.0
    losses = -terminal_returns
    return terminal_returns, losses


if ASSET_COLUMNS[:2] != PUBLIC_ASSET_COLUMNS or ASSET_COLUMNS[2:] != PRIVATE_ASSET_COLUMNS:
    msg = "PUBLIC_ASSET_COLUMNS/PRIVATE_ASSET_COLUMNS must partition ASSET_COLUMNS in order."
    raise ValueError(msg)
