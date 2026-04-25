from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import polars as pl

ASSET_COLUMNS = (
    "SPY",
    "AGG",
    "CAMBRIDGE_ASSOCIATES",
    "NCREIF",
)

MIN_CALIBRATION_ROWS = 2

DEFAULT_WEIGHTS = {
    "SPY": 0.40,
    "AGG": 0.20,
    "CAMBRIDGE_ASSOCIATES": 0.25,
    "NCREIF": 0.15,
}

# Assignment-specified annual expected returns.
EXPECTED_ANNUAL_RETURNS = {
    "SPY": 0.060,
    "AGG": 0.045,
    "CAMBRIDGE_ASSOCIATES": 0.095,
    "NCREIF": 0.070,
}

# Compounded to quarterly: (1 + r_annual)^(1/4) - 1.
# Used as the drift vector mu in all simulation engines; historical data
# calibrates only the covariance / dependence structure.
EXPECTED_QUARTERLY_RETURNS = {
    col: (1.0 + EXPECTED_ANNUAL_RETURNS[col]) ** 0.25 - 1.0
    for col in ASSET_COLUMNS
}

MONTECARLO_PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_REPORTS_DIR = MONTECARLO_PACKAGE_DIR.parent / "reports"


@dataclass(frozen=True, slots=True)
class MonteCarloConfig:
    """Simulation controls for Monte Carlo VaR/CVaR."""

    confidence: float = 0.95
    horizon_quarters: int = 12
    n_simulations: int = 50_000
    seed: int = 5211
    engine: str = "gaussian"
    # Mean block length for the stationary block bootstrap engine.
    # ~4 quarters (1 year) captures typical annual autocorrelation in private asset returns.
    block_size: int = 4


@dataclass(frozen=True, slots=True)
class OutputPaths:
    """Filesystem targets for panel, summary, and markdown report artifacts."""

    panel: Path
    summary: Path
    report: Path


@dataclass(slots=True)
class SimulationInputs:
    """Data bundle passed to all simulation engines."""

    quarterly_panel: pl.DataFrame
