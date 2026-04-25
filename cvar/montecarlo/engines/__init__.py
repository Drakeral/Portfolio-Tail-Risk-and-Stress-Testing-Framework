from __future__ import annotations

from typing import TYPE_CHECKING

from .bootstrap import simulate_terminal_losses as _bootstrap
from .gaussian import simulate_terminal_losses as _gaussian

if TYPE_CHECKING:
    import numpy as np

    from cvar.montecarlo.config import MonteCarloConfig, SimulationInputs

_ENGINES = {
    "gaussian": _gaussian,
    "bootstrap": _bootstrap,
}


def simulate_terminal_losses(
    inputs: SimulationInputs,
    config: MonteCarloConfig,
) -> tuple[np.ndarray, np.ndarray]:
    engine_fn = _ENGINES.get(config.engine)
    if engine_fn is None:
        valid = ", ".join(f'"{k}"' for k in _ENGINES)
        msg = f"Unknown engine '{config.engine}'. Valid options: {valid}."
        raise ValueError(msg)
    return engine_fn(inputs, config)


__all__ = ["simulate_terminal_losses"]
