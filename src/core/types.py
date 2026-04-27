"""Dataclasses and interfaces used by the risk models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    import polars as pl


@dataclass(frozen=True, slots=True)
class AssetConfig:
    """Configuration for one portfolio asset."""

    name: str
    display_name: str
    weight: float
    expected_return: float
    return_column: str | None = None

    @property
    def canonical_name(self) -> str:
        """Return the normalized asset key used in aligned panels."""
        return self.name.upper()


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    """Project path and data variant configuration."""

    name: str = "quarterly_rebalanced_cvar"
    data_dir: str = "data/final"
    results_dir: str = "results"
    private_asset_variant: str = "unsmoothed"


@dataclass(frozen=True, slots=True)
class PortfolioConfig:
    """Portfolio and horizon configuration."""

    initial_value: float
    horizon_quarters: int
    confidence: float
    rebalance_frequency: str
    assets: tuple[AssetConfig, ...]


@dataclass(frozen=True, slots=True)
class ExpectedReturnsConfig:
    """Expected-return interpretation configuration."""

    frequency: str = "annual"
    use_forward_mean: bool = True
    demean_historical_returns: bool = True


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Scenario simulation configuration."""

    n_scenarios: int = 10_000
    seed: int = 12_345
    batch_size: int = 25_000


@dataclass(frozen=True, slots=True)
class ParametricConfig:
    """Parametric multivariate normal model options."""

    covariance_estimator: str = "sample"
    covariance_jitter: float = 1.0e-10


@dataclass(frozen=True, slots=True)
class HistoricalBootstrapConfig:
    """Historical bootstrap model options."""

    sample_whole_vectors: bool = True
    use_residual_bootstrap: bool = True


@dataclass(frozen=True, slots=True)
class EWMABootstrapConfig:
    """EWMA-filtered historical bootstrap options."""

    lambda_vol: float = 0.90
    min_periods: int = 12
    use_residual_bootstrap: bool = True


@dataclass(frozen=True, slots=True)
class MonteCarloEngineConfig:
    """Monte Carlo engine options."""

    block_size: int = 4  # mean block length (quarters) for the block bootstrap engine


@dataclass(frozen=True, slots=True)
class OutputsConfig:
    """Output and plotting options."""

    save_loss_distribution_plot: bool = True
    save_contribution_plot: bool = True
    save_tail_scenario_table: bool = True
    max_tail_scenarios_to_save: int = 100
    save_heatmap: bool = True
    max_heatmap_scenarios: int = 25


@dataclass(frozen=True, slots=True)
class ReportingConfig:
    """Interactive report defaults."""

    confidence_grid: tuple[float, ...] = (
        0.90,
        0.91,
        0.92,
        0.93,
        0.94,
        0.95,
        0.96,
        0.97,
        0.98,
        0.99,
    )
    default_confidence: float = 0.95
    work_dir: str = "html_interactive"
    manifest_filename: str = "report_manifest.json"
    final_report_filename: str = "interactive_var_cvar_report.html"
    backtest_min_calibration_rows: int | None = None


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Top-level application configuration."""

    project: ProjectConfig
    portfolio: PortfolioConfig
    expected_returns: ExpectedReturnsConfig
    simulation: SimulationConfig
    parametric_multivariate_normal: ParametricConfig
    historical_quarterly_bootstrap: HistoricalBootstrapConfig
    ewma_filtered_historical_bootstrap: EWMABootstrapConfig
    outputs: OutputsConfig
    monte_carlo: MonteCarloEngineConfig = field(default_factory=MonteCarloEngineConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)


@dataclass(frozen=True, slots=True)
class DataBundle:
    """Aligned returns and metadata loaded from `data/final`."""

    asset_names: tuple[str, ...]
    display_names: tuple[str, ...]
    dates: np.ndarray
    returns: np.ndarray
    frame: pl.DataFrame
    data_files: dict[str, str]
    return_columns: dict[str, str]


@dataclass(frozen=True, slots=True)
class TailRiskResult:
    """VaR/CVaR result for a loss distribution."""

    var: float
    cvar: float
    empirical_quantile: float
    tail_indices: np.ndarray
    n_tail: int

    @property
    def tail_cutoff_var(self) -> float:
        """Smallest terminal loss inside the selected worst tail."""
        return self.var

    @property
    def terminal_loss_cvar(self) -> float:
        """Mean terminal loss over the selected worst tail."""
        return self.cvar


@dataclass(slots=True)
class ModelResult:
    """Complete in-memory result for one risk model."""

    model_name: str
    family: str
    losses: np.ndarray
    terminal_values: np.ndarray
    portfolio_quarterly_returns: np.ndarray
    var_95: float
    cvar_95: float
    empirical_var_95: float
    tail_indices: np.ndarray
    n_tail: int
    contributions: pl.DataFrame
    var_contributions: pl.DataFrame
    tail_scenarios: pl.DataFrame
    tail_contribution_matrix: np.ndarray
    scenario_asset_contributions: np.ndarray
    metadata: dict[str, Any]
    output_paths: dict[str, Path] = field(default_factory=dict)

    @property
    def tail_cutoff_var_95(self) -> float:
        """Domain alias for headline VaR_95."""
        return self.var_95

    @property
    def terminal_loss_cvar_95(self) -> float:
        """Domain alias for headline CVaR_95."""
        return self.cvar_95

    @property
    def empirical_quantile_95(self) -> float:
        """Domain alias for the interpolated empirical 95th percentile."""
        return self.empirical_var_95


class BaseRiskModel(ABC):
    """Strategy interface for CVaR risk models."""

    model_name: str
    family: str

    @abstractmethod
    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
    ) -> BaseRiskModel:
        """Fit model parameters to historical quarterly returns."""

    @abstractmethod
    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate path returns with shape `S x H x N`."""

    def run(
        self,
        data: DataBundle,
        config: AppConfig,
        output_dir: Path,
    ) -> ModelResult:
        """Run the full model workflow and save outputs."""
        from src.core.runner import run_risk_model  # noqa: PLC0415

        return run_risk_model(self, data, config, output_dir)
