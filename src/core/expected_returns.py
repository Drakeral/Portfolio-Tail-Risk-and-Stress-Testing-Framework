"""Expected return conversion helpers."""

from __future__ import annotations

import numpy as np


def convert_expected_returns_to_quarterly(
    expected_returns: np.ndarray,
    frequency: str,
) -> np.ndarray:
    """Convert configured expected returns into quarterly arithmetic means."""
    values = np.asarray(expected_returns, dtype=np.float64)
    if np.any(values <= -1.0):
        raise ValueError("expected returns must be greater than -100%.")
    if frequency == "quarterly":
        return values.copy()
    if frequency == "annual":
        return (1.0 + values) ** 0.25 - 1.0
    if frequency == "cumulative_3y":
        return (1.0 + values) ** (1.0 / 12.0) - 1.0
    message = f"Unsupported expected-return frequency: {frequency}"
    raise ValueError(message)
