"""Uncertainty quantification and sensitivity analysis for MC CVaR engines."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from src.core.registry import get_model
from src.core.reporting import quarterly_expected_returns
from src.core.risk_metrics import compute_var_cvar
from src.core.simulation import compute_path_losses

if TYPE_CHECKING:
    from src.core.types import AppConfig, DataBundle


def cvar_confidence_interval(
    data: DataBundle,
    model_name: str,
    config: AppConfig,
    *,
    n_resamples: int = 200,
    ci_level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap confidence interval on the CVaR estimate via panel resampling.

    Addresses estimation uncertainty from the small calibration sample: resamples
    quarterly rows with replacement, refits the model on each resample, and returns
    (lower, upper) percentile bounds on CVaR at the requested ci_level.
    """
    rng = np.random.default_rng(seed)
    n = data.returns.shape[0]
    weights = np.array([a.weight for a in config.portfolio.assets], dtype=np.float64)
    q_expected = quarterly_expected_returns(config)
    cvar_samples: list[float] = []

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        resampled = data.returns[idx]
        model = get_model(model_name)
        model.fit(resampled, q_expected, config)
        sim_rng = np.random.default_rng(int(rng.integers(0, 2**31)))
        n_q = config.portfolio.horizon_quarters
        paths = model.simulate(config.simulation.n_scenarios, n_q, sim_rng)
        losses, _, _ = compute_path_losses(paths, weights, config.portfolio.initial_value)
        cvar_samples.append(compute_var_cvar(losses, config.portfolio.confidence).cvar)

    arr = np.array(cvar_samples)
    alpha = (1.0 - ci_level) / 2.0
    return float(np.quantile(arr, alpha)), float(np.quantile(arr, 1.0 - alpha))


def block_size_sensitivity(
    data: DataBundle,
    config: AppConfig,
    *,
    block_sizes: list[int] | None = None,
) -> dict[int, float]:
    """CVaR under mc_block_bootstrap for each candidate block size.

    Returns {block_size: cvar} ordered by block_size. Use this to validate the
    default block_size=4 choice and assess sensitivity to the autocorrelation
    window assumption.
    """
    if block_sizes is None:
        block_sizes = [1, 2, 4, 6, 8, 12]

    weights = np.array([a.weight for a in config.portfolio.assets], dtype=np.float64)
    q_expected = quarterly_expected_returns(config)
    results: dict[int, float] = {}

    for bs in block_sizes:
        cfg = replace(config, monte_carlo=replace(config.monte_carlo, block_size=bs))
        model = get_model("mc_block_bootstrap")
        model.fit(data.returns, q_expected, cfg)
        rng = np.random.default_rng(cfg.simulation.seed)
        paths = model.simulate(
            cfg.simulation.n_scenarios, cfg.portfolio.horizon_quarters, rng
        )
        losses, _, _ = compute_path_losses(paths, weights, cfg.portfolio.initial_value)
        results[bs] = compute_var_cvar(losses, cfg.portfolio.confidence).cvar

    return results
