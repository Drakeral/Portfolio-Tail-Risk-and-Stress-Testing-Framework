from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .config import MonteCarloConfig, SimulationInputs
from .engines import simulate_terminal_losses

if TYPE_CHECKING:
    import polars as pl


def cvar_confidence_interval(
    panel: pl.DataFrame,
    config: MonteCarloConfig,
    *,
    n_resamples: int = 200,
    ci_level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap confidence interval on the CVaR estimate via panel resampling.

    Addresses estimation uncertainty from the small calibration sample: resamples
    quarterly rows with replacement, reruns the engine on each resample, and returns
    the (lower, upper) percentile bounds on CVaR.

    Note: the engine is called directly (bypassing date validation) because resampled
    panels have duplicate dates that are meaningless for this purpose.
    """
    rng = np.random.default_rng(seed)
    n = panel.height
    cvar_samples: list[float] = []

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        resampled = panel[list(idx)]
        inputs = SimulationInputs(quarterly_panel=resampled)
        _tr, losses, _scenarios, _df = simulate_terminal_losses(inputs, config)
        var = float(np.quantile(losses, config.confidence))
        tail = losses[losses >= var]
        cvar_samples.append(float(tail.mean()) if tail.size > 0 else var)

    arr = np.array(cvar_samples)
    alpha = (1.0 - ci_level) / 2.0
    return float(np.quantile(arr, alpha)), float(np.quantile(arr, 1.0 - alpha))


def block_size_sensitivity(  # noqa: PLR0913
    panel: pl.DataFrame,
    *,
    block_sizes: list[int] | None = None,
    confidence: float = 0.95,
    horizon_quarters: int = 12,
    n_simulations: int = 50_000,
    seed: int = 5211,
) -> dict[int, float]:
    """CVaR under the block_bootstrap engine for each candidate block size.

    Returns {block_size: cvar} ordered by block_size. Use this to validate the
    default block_size=4 choice and assess sensitivity to the autocorrelation
    window assumption.
    """
    if block_sizes is None:
        block_sizes = [1, 2, 4, 6, 8, 12]

    results: dict[int, float] = {}
    for bs in block_sizes:
        cfg = MonteCarloConfig(
            confidence=confidence,
            horizon_quarters=horizon_quarters,
            n_simulations=n_simulations,
            seed=seed,
            engine="block_bootstrap",
            block_size=bs,
        )
        inputs = SimulationInputs(quarterly_panel=panel)
        _tr, losses, _scenarios, _df = simulate_terminal_losses(inputs, cfg)
        var = float(np.quantile(losses, confidence))
        tail = losses[losses >= var]
        results[bs] = float(tail.mean()) if tail.size > 0 else var

    return results
