"""YAML configuration loader and dataclass defaults."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import yaml

from src.core.types import (
    AppConfig,
    AssetConfig,
    EWMABootstrapConfig,
    ExpectedReturnsConfig,
    HistoricalBootstrapConfig,
    MonteCarloEngineConfig,
    OutputsConfig,
    ParametricConfig,
    PortfolioConfig,
    ProjectConfig,
    ReportingConfig,
    SimulationConfig,
)
from src.core.validation import validate_config


def _default_assets() -> tuple[AssetConfig, ...]:
    return (
        AssetConfig("SPY", "US Equities", 0.40, 0.060),
        AssetConfig("AGG", "US Bonds", 0.20, 0.045),
        AssetConfig("Private_Equity", "US Private Equity", 0.25, 0.095),
        AssetConfig("Real_Estate", "US Real Estate", 0.15, 0.070),
    )


DEFAULT_CONFIG = AppConfig(
    project=ProjectConfig(),
    portfolio=PortfolioConfig(
        initial_value=1.0,
        horizon_quarters=12,
        confidence=0.95,
        rebalance_frequency="quarterly",
        assets=_default_assets(),
    ),
    expected_returns=ExpectedReturnsConfig(),
    simulation=SimulationConfig(),
    parametric_multivariate_normal=ParametricConfig(),
    historical_quarterly_bootstrap=HistoricalBootstrapConfig(),
    ewma_filtered_historical_bootstrap=EWMABootstrapConfig(),
    outputs=OutputsConfig(),
    monte_carlo=MonteCarloEngineConfig(),
    reporting=ReportingConfig(),
)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        message = f"Config file does not exist: {path}"
        raise FileNotFoundError(message)
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        message = f"Config root must be a mapping: {path}"
        raise TypeError(message)
    return payload


def load_config(path: str | Path) -> AppConfig:
    """Load an `AppConfig` from YAML and validate it."""
    raw = _load_yaml(Path(path))
    project = ProjectConfig(**{**asdict(DEFAULT_CONFIG.project), **raw.get("project", {})})

    raw_portfolio = raw.get("portfolio", {})
    raw_assets = raw_portfolio.get("assets", None)
    assets = (
        tuple(AssetConfig(**asset) for asset in raw_assets)
        if raw_assets is not None
        else DEFAULT_CONFIG.portfolio.assets
    )
    portfolio_defaults = {
        key: value
        for key, value in asdict(DEFAULT_CONFIG.portfolio).items()
        if key != "assets"
    }
    portfolio = PortfolioConfig(
        **{**portfolio_defaults, **{k: v for k, v in raw_portfolio.items() if k != "assets"}},
        assets=assets,
    )

    raw_reporting = raw.get("reporting", {})
    reporting_grid = raw_reporting.get(
        "confidence_grid",
        DEFAULT_CONFIG.reporting.confidence_grid,
    )
    reporting = ReportingConfig(
        **{
            **asdict(DEFAULT_CONFIG.reporting),
            **raw_reporting,
            "confidence_grid": tuple(float(value) for value in reporting_grid),
        }
    )

    config = AppConfig(
        project=project,
        portfolio=portfolio,
        expected_returns=ExpectedReturnsConfig(
            **{**asdict(DEFAULT_CONFIG.expected_returns), **raw.get("expected_returns", {})}
        ),
        simulation=SimulationConfig(
            **{**asdict(DEFAULT_CONFIG.simulation), **raw.get("simulation", {})}
        ),
        parametric_multivariate_normal=ParametricConfig(
            **{
                **asdict(DEFAULT_CONFIG.parametric_multivariate_normal),
                **raw.get("parametric_multivariate_normal", {}),
            }
        ),
        historical_quarterly_bootstrap=HistoricalBootstrapConfig(
            **{
                **asdict(DEFAULT_CONFIG.historical_quarterly_bootstrap),
                **raw.get("historical_quarterly_bootstrap", {}),
            }
        ),
        ewma_filtered_historical_bootstrap=EWMABootstrapConfig(
            **{
                **asdict(DEFAULT_CONFIG.ewma_filtered_historical_bootstrap),
                **raw.get("ewma_filtered_historical_bootstrap", {}),
            }
        ),
        outputs=OutputsConfig(**{**asdict(DEFAULT_CONFIG.outputs), **raw.get("outputs", {})}),
        monte_carlo=MonteCarloEngineConfig(
            **{**asdict(DEFAULT_CONFIG.monte_carlo), **raw.get("monte_carlo", {})}
        ),
        reporting=reporting,
    )
    validate_config(config)
    return config


def with_cli_overrides(
    config: AppConfig,
    *,
    n_scenarios: int | None = None,
    seed: int | None = None,
) -> AppConfig:
    """Return a config with CLI overrides applied immutably."""
    simulation = config.simulation
    if n_scenarios is not None:
        simulation = replace(simulation, n_scenarios=n_scenarios)
    if seed is not None:
        simulation = replace(simulation, seed=seed)
    updated = replace(config, simulation=simulation)
    validate_config(updated)
    return updated
