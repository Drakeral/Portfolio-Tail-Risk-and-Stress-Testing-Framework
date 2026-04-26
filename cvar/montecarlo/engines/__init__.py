from __future__ import annotations

from typing import TYPE_CHECKING

from .block_bootstrap import simulate_terminal_losses as _block_bootstrap
from .copula_clayton import simulate_terminal_losses as _copula_clayton
from .copula_gaussian import simulate_terminal_losses as _copula_gaussian
from .copula_t import simulate_terminal_losses as _copula_t
from .gaussian import simulate_terminal_losses as _gaussian
from .gaussian_copula import simulate_terminal_losses as _gaussian_copula
from .student_t import simulate_terminal_losses as _student_t

if TYPE_CHECKING:
    import numpy as np

    from cvar.montecarlo.config import MonteCarloConfig, SimulationInputs

_ENGINES = {
    "gaussian": _gaussian,
    "block_bootstrap": _block_bootstrap,
    "student_t": _student_t,
    "gaussian_copula": _gaussian_copula,
    "copula_gaussian": _copula_gaussian,
    "copula_t": _copula_t,
    "copula_clayton": _copula_clayton,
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
