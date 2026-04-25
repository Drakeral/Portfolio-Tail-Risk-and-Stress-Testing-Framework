from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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

MONTECARLO_PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_REPORTS_DIR = MONTECARLO_PACKAGE_DIR.parent / "reports"


@dataclass(frozen=True, slots=True)
class MonteCarloConfig:
    """Simulation controls for Monte Carlo VaR/CVaR."""

    confidence: float = 0.95
    horizon_quarters: int = 12
    n_simulations: int = 50_000
    seed: int = 5211


@dataclass(frozen=True, slots=True)
class OutputPaths:
    """Filesystem targets for panel, summary, and markdown report artifacts."""

    panel: Path
    summary: Path
    report: Path
