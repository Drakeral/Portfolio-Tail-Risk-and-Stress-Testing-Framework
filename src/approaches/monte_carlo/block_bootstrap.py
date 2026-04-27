"""Stationary block bootstrap MC engine (Politis & Romano 1994)."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel, DataBundle


class BlockBootstrapMCModel(BaseRiskModel):
    """Recentered stationary block bootstrap preserving cross-asset and serial dependence.

    Samples geometric-length blocks of demeaned historical quarterly return vectors,
    then adds the assignment-specified drift. This preserves the empirical joint
    distribution (including public-private correlations) and autocorrelation up to
    roughly block_size lags — relevant for appraisal-smoothed private assets.
    """

    model_name = "block_bootstrap"
    family = "non_parametric"

    def __init__(self) -> None:
        self.demeaned_: np.ndarray | None = None
        self.assignment_mu_: np.ndarray | None = None
        self.block_size_: int = 4
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
        *,
        _data: DataBundle | None = None,
    ) -> BlockBootstrapMCModel:
        hist_mu = returns.mean(axis=0)
        self.demeaned_ = (returns - hist_mu).astype(np.float64, copy=False)
        self.assignment_mu_ = expected_quarterly_returns.astype(np.float64, copy=True)
        self.block_size_ = config.monte_carlo.block_size
        self.metadata_ = {
            **metadata_for_model(config),
            "block_size": self.block_size_,
            "historical_mean": hist_mu.tolist(),
            "key_assumption": (
                "Stationary block bootstrap (Politis-Romano) with recentered assignment drift; "
                "preserves empirical joint distribution and serial dependence."
            ),
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if self.demeaned_ is None or self.assignment_mu_ is None:
            raise RuntimeError("Model must be fit before simulate().")
        n_rows = self.demeaned_.shape[0]
        p_new = 1.0 / self.block_size_

        new_starts = rng.integers(0, n_rows, size=(n_scenarios, horizon_quarters))
        start_new = rng.random(size=(n_scenarios, horizon_quarters)) < p_new
        start_new[:, 0] = True

        indices = np.empty((n_scenarios, horizon_quarters), dtype=np.intp)
        current = new_starts[:, 0].copy()
        indices[:, 0] = current
        for t in range(1, horizon_quarters):
            current = np.where(start_new[:, t], new_starts[:, t], (current + 1) % n_rows)
            indices[:, t] = current

        scenarios = self.demeaned_[indices] + self.assignment_mu_
        return np.maximum(scenarios, -0.999999).astype(np.float64, copy=False)


register_model(
    "block_bootstrap",
    BlockBootstrapMCModel,
    family="non_parametric",
    method="block_bootstrap",
)
