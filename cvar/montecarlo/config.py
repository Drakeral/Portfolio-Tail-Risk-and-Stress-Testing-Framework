from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import polars as pl

ASSET_COLUMNS = (
    "SPY",
    "AGG",
    "CAMBRIDGE_ASSOCIATES",
    "NCREIF",
)
# Assets for which daily price data is available; must be a prefix of ASSET_COLUMNS.
PUBLIC_ASSET_COLUMNS = ("SPY", "AGG")
# Assets for which only quarterly return data is available.
PRIVATE_ASSET_COLUMNS = ("CAMBRIDGE_ASSOCIATES", "NCREIF")

MIN_CALIBRATION_ROWS = 2
TRADING_DAYS_PER_QUARTER = 63

DEFAULT_WEIGHTS = {
    "SPY": 0.40,
    "AGG": 0.20,
    "CAMBRIDGE_ASSOCIATES": 0.25,
    "NCREIF": 0.15,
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
    """Data bundle passed to all simulation engines.

    quarterly_panel: aligned quarterly returns for all four assets.
    public_daily_returns: aligned daily returns for PUBLIC_ASSET_COLUMNS (SPY, AGG),
        shape (n_days, 2). Required by the bootstrap engine; None for gaussian.
    """

    quarterly_panel: pl.DataFrame
    public_daily_returns: np.ndarray | None = None
