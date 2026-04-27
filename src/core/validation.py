"""Input validation for config, returns, and portfolio vectors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.core.types import AppConfig

SUPPORTED_BATCH_SIZE = 25_000
RETURNS_MATRIX_NDIMS = 2


def _validate_supported_config_switches(config: AppConfig) -> None:
    if config.simulation.batch_size != SUPPORTED_BATCH_SIZE:
        raise ValueError("simulation.batch_size is reserved and only the default is supported.")
    if not config.expected_returns.use_forward_mean:
        raise ValueError("expected_returns.use_forward_mean=false is not supported.")
    if not config.expected_returns.demean_historical_returns:
        raise ValueError("expected_returns.demean_historical_returns=false is not supported.")
    if config.parametric_multivariate_normal.covariance_estimator != "sample":
        raise ValueError("parametric_multivariate_normal.covariance_estimator must be 'sample'.")
    if not config.historical_quarterly_bootstrap.sample_whole_vectors:
        raise ValueError(
            "historical_quarterly_bootstrap.sample_whole_vectors=false is not supported."
        )
    if not config.ewma_filtered_historical_bootstrap.use_residual_bootstrap:
        raise ValueError(
            "ewma_filtered_historical_bootstrap.use_residual_bootstrap=false is not supported."
        )


def _validate_reporting_config(config: AppConfig) -> None:
    if not config.reporting.confidence_grid:
        raise ValueError("reporting.confidence_grid must be non-empty.")
    if tuple(sorted(config.reporting.confidence_grid)) != config.reporting.confidence_grid:
        raise ValueError("reporting.confidence_grid must be sorted ascending.")
    if len(set(config.reporting.confidence_grid)) != len(config.reporting.confidence_grid):
        raise ValueError("reporting.confidence_grid must not contain duplicates.")
    if any(not 0.0 < confidence < 1.0 for confidence in config.reporting.confidence_grid):
        raise ValueError("reporting.confidence_grid values must be between 0 and 1.")
    if config.reporting.default_confidence not in config.reporting.confidence_grid:
        raise ValueError("reporting.default_confidence must be in reporting.confidence_grid.")
    if config.reporting.backtest_min_calibration_rows is not None and (
        config.reporting.backtest_min_calibration_rows < 1
    ):
        raise ValueError("reporting.backtest_min_calibration_rows must be positive.")
    if not config.reporting.work_dir:
        raise ValueError("reporting.work_dir must be non-empty.")
    if not config.reporting.final_report_filename:
        raise ValueError("reporting.final_report_filename must be non-empty.")
    if not config.reporting.manifest_filename:
        raise ValueError("reporting.manifest_filename must be non-empty.")


def validate_config(config: AppConfig) -> None:
    """Validate high-level configuration values."""
    if config.portfolio.rebalance_frequency != "quarterly":
        raise ValueError("Only quarterly rebalancing is supported.")
    if not 0.0 < config.portfolio.confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1.")
    if config.portfolio.horizon_quarters < 1:
        raise ValueError("horizon_quarters must be positive.")
    if config.simulation.n_scenarios < 1:
        raise ValueError("n_scenarios must be positive.")
    if config.simulation.batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if config.project.private_asset_variant not in {"reported", "unsmoothed"}:
        raise ValueError("project.private_asset_variant must be 'reported' or 'unsmoothed'.")
    if config.expected_returns.frequency not in {"annual", "cumulative_3y", "quarterly"}:
        raise ValueError("expected_returns.frequency is invalid.")
    if config.monte_carlo.block_size < 1:
        raise ValueError("monte_carlo.block_size must be at least 1.")
    _validate_reporting_config(config)
    _validate_supported_config_switches(config)
    weights = np.array([asset.weight for asset in config.portfolio.assets], dtype=np.float64)
    validate_weights(weights)


def validate_weights(weights: np.ndarray, tolerance: float = 1.0e-10) -> None:
    """Validate a fully invested target-weight vector."""
    if weights.ndim != 1:
        raise ValueError("weights must be one-dimensional.")
    if not np.all(np.isfinite(weights)):
        raise ValueError("weights must be finite.")
    if np.any(weights < 0.0):
        raise ValueError("weights must be non-negative.")
    if abs(float(weights.sum()) - 1.0) > tolerance:
        raise ValueError("weights must sum to 1.")


def validate_returns_matrix(
    returns: np.ndarray,
    weights: np.ndarray,
    horizon_quarters: int,
) -> None:
    """Validate aligned quarterly returns."""
    if returns.ndim != RETURNS_MATRIX_NDIMS:
        raise ValueError("returns matrix must have shape T x N.")
    if returns.shape[0] < horizon_quarters + 1:
        raise ValueError("returns history must contain at least horizon_quarters + 1 rows.")
    if returns.shape[1] != weights.size:
        raise ValueError("weights length must equal number of return columns.")
    if not np.all(np.isfinite(returns)):
        raise ValueError("returns matrix contains missing or non-finite values.")
    if np.any(returns <= -1.0):
        raise ValueError("returns contain impossible values less than or equal to -100%.")
    validate_weights(weights)
