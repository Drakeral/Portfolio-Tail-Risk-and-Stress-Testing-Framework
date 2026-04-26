"""BaseRiskModel wrappers for the six cvar.montecarlo simulation engines.

Each model delegates fit/simulate to the corresponding engine in
cvar.montecarlo.engines and loads its calibration data via
cvar.montecarlo.panel.build_quarterly_return_panel (which includes the
VBMFX proxy for AGG, giving 95 quarters vs the 81 from src data loader).

Asset column mapping (positional, same order in both frameworks):
  src name        cvar.montecarlo name
  SPY          -> SPY
  AGG          -> AGG
  PRIVATE_EQUITY  -> CAMBRIDGE_ASSOCIATES
  REAL_ESTATE  -> NCREIF
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from cvar.montecarlo.config import ASSET_COLUMNS
from cvar.montecarlo.panel import build_quarterly_return_panel
from src.core.registry import register_model
from src.core.runner import run_risk_model
from src.core.types import AppConfig, BaseRiskModel
from src.core.validation import validate_returns_matrix

if TYPE_CHECKING:
    from src.core.types import DataBundle, ModelResult


def _make_quarter_end_dates(n: int, start_year: int = 2000, start_quarter: int = 2) -> list[date]:
    ends = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
    dates: list[date] = []
    y, q = start_year, start_quarter
    for _ in range(n):
        m, d = ends[q]
        dates.append(date(y, m, d))
        q = q % 4 + 1
        if q == 1:
            y += 1
    return dates


def _panel_from_numpy(returns: np.ndarray) -> pl.DataFrame:
    """Convert (T, 4) numpy returns to a Polars panel with MC column names."""
    n = returns.shape[0]
    return pl.DataFrame(
        {"date": _make_quarter_end_dates(n), **{col: returns[:, i].tolist()
                                                for i, col in enumerate(ASSET_COLUMNS)}},
        schema={"date": pl.Date, **dict.fromkeys(ASSET_COLUMNS, pl.Float64)},
    )


class _BaseMCModel(BaseRiskModel):
    """Base class wrapping a cvar.montecarlo engine as a BaseRiskModel."""

    engine_name: str

    def __init__(self) -> None:
        self._panel: pl.DataFrame | None = None
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,  # noqa: ARG002
        config: AppConfig,  # noqa: ARG002
    ) -> _BaseMCModel:
        """Store calibration data as an internal Polars panel.

        The numpy `returns` matrix comes from the DataBundle built by `run()`,
        which uses build_quarterly_return_panel() (95 quarters with VBMFX proxy).
        The `expected_quarterly_returns` argument is unused — engines read
        assignment mu from cvar.montecarlo.config constants (same values).
        """
        self._panel = _panel_from_numpy(returns)
        self.metadata_ = {
            "engine": self.engine_name,
            "calibration_rows": returns.shape[0],
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Delegate to the corresponding cvar.montecarlo engine."""
        from cvar.montecarlo.config import MonteCarloConfig, SimulationInputs  # noqa: PLC0415
        from cvar.montecarlo.engines import simulate_terminal_losses  # noqa: PLC0415

        if self._panel is None:
            raise RuntimeError("Model must be fit before simulate().")

        mc_config = MonteCarloConfig(
            engine=self.engine_name,
            n_simulations=n_scenarios,
            horizon_quarters=horizon_quarters,
            seed=int(rng.integers(0, 2**31 - 1)),
            block_size=4,
        )
        inputs = SimulationInputs(quarterly_panel=self._panel)
        _tr, _losses, scenarios, fitted_param = simulate_terminal_losses(inputs, mc_config)
        if fitted_param is not None:
            self.metadata_["fitted_param"] = float(fitted_param)
        return np.maximum(scenarios, -0.999999).astype(np.float64, copy=False)

    def run(
        self,
        data: DataBundle,
        config: AppConfig,
        output_dir: Path,
    ) -> ModelResult:
        """Override to load 95-quarter panel (with VBMFX proxy) for the DataBundle.

        The DataBundle produced by src/core/data_loader.py only covers 81
        quarters (AGG ETF inception 2003). Reloading via build_quarterly_return_panel
        extends this to 95 quarters using VBMFX as an AGG proxy pre-2003.
        """
        from src.core.types import DataBundle as _DataBundle  # noqa: PLC0415

        final_dir = Path(config.project.data_dir)
        use_unsmoothed = config.project.private_asset_variant == "unsmoothed"
        panel = build_quarterly_return_panel(final_dir, use_unsmoothed_cambridge=use_unsmoothed)

        mc_returns = panel.select(*ASSET_COLUMNS).to_numpy().astype(np.float64)
        weights = np.array([a.weight for a in config.portfolio.assets], dtype=np.float64)
        validate_returns_matrix(mc_returns, weights, config.portfolio.horizon_quarters)

        mc_data = _DataBundle(
            asset_names=tuple(a.canonical_name for a in config.portfolio.assets),
            display_names=tuple(a.display_name for a in config.portfolio.assets),
            dates=panel.get_column("date").to_numpy(),
            returns=mc_returns,
            frame=panel,
            data_files=data.data_files,
            return_columns=data.return_columns,
        )
        return run_risk_model(self, mc_data, config, output_dir)


class MCGaussianModel(_BaseMCModel):
    """Multivariate normal MC engine with Ledoit-Wolf shrinkage covariance."""

    model_name = "mc_gaussian"
    family = "monte_carlo"
    engine_name = "gaussian"


class MCStudentTModel(_BaseMCModel):
    """Multivariate Student-t MC engine with MLE-fitted degrees of freedom."""

    model_name = "mc_student_t"
    family = "monte_carlo"
    engine_name = "student_t"


class MCBlockBootstrapModel(_BaseMCModel):
    """Stationary block bootstrap (Politis-Romano) with recentered assignment drift."""

    model_name = "mc_block_bootstrap"
    family = "monte_carlo"
    engine_name = "block_bootstrap"


class MCCopulaGaussianModel(_BaseMCModel):
    """Gaussian copula with Normal marginals — PIT pipeline baseline."""

    model_name = "mc_copula_gaussian"
    family = "monte_carlo"
    engine_name = "copula_gaussian"


class MCCopulaTModel(_BaseMCModel):
    """t-copula with Normal marginals — symmetric tail dependence."""

    model_name = "mc_copula_t"
    family = "monte_carlo"
    engine_name = "copula_t"


class MCCopulaClaytonModel(_BaseMCModel):
    """Clayton copula with Normal marginals — lower-tail dependence only."""

    model_name = "mc_copula_clayton"
    family = "monte_carlo"
    engine_name = "copula_clayton"


register_model(MCGaussianModel.model_name, MCGaussianModel)
register_model(MCStudentTModel.model_name, MCStudentTModel)
register_model(MCBlockBootstrapModel.model_name, MCBlockBootstrapModel)
register_model(MCCopulaGaussianModel.model_name, MCCopulaGaussianModel)
register_model(MCCopulaTModel.model_name, MCCopulaTModel)
register_model(MCCopulaClaytonModel.model_name, MCCopulaClaytonModel)
