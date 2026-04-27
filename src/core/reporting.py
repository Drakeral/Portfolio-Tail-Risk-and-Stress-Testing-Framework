"""Result assembly and artifact writing."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from src.core.decomposition import (
    compute_scenario_asset_contributions,
    compute_tail_scenario_contributions,
    compute_var_scenario_contributions,
)
from src.core.expected_returns import convert_expected_returns_to_quarterly
from src.core.risk_metrics import compute_var_cvar
from src.core.simulation import compute_path_losses, summarize_losses
from src.core.types import AppConfig, DataBundle, ModelResult
from src.core.utils import package_versions, to_plain_object, utc_timestamp

if TYPE_CHECKING:
    from pathlib import Path


def _weights(config: AppConfig) -> np.ndarray:
    return np.array([asset.weight for asset in config.portfolio.assets], dtype=np.float64)


def _configured_expected_returns(config: AppConfig) -> np.ndarray:
    return np.array([asset.expected_return for asset in config.portfolio.assets], dtype=np.float64)


def quarterly_expected_returns(config: AppConfig) -> np.ndarray:
    """Return configured expected returns converted to quarterly values."""
    return convert_expected_returns_to_quarterly(
        _configured_expected_returns(config),
        config.expected_returns.frequency,
    )


def _with_model_columns(frame: pl.DataFrame, model_name: str, family: str) -> pl.DataFrame:
    return frame.with_columns(
        pl.lit(model_name).alias("model_name"),
        pl.lit(family).alias("family"),
    ).select(
        "model_name",
        "family",
        "asset",
        "display_name",
        "weight",
        "expected_return",
        "contribution",
        "contribution_pct",
    )


def build_model_result(
    *,
    model_name: str,
    family: str,
    path_returns: np.ndarray,
    data: DataBundle,
    config: AppConfig,
    model_metadata: dict[str, Any],
) -> ModelResult:
    """Create a complete `ModelResult` from simulated path returns."""
    weights = _weights(config)
    losses, terminal_values, portfolio_quarterly_returns = compute_path_losses(
        path_returns,
        weights,
        config.portfolio.initial_value,
    )
    scenario_asset_contributions = compute_scenario_asset_contributions(
        path_returns,
        weights,
        config.portfolio.initial_value,
    )
    tail = compute_var_cvar(losses, config.portfolio.confidence)
    contributions, tail_matrix = compute_tail_scenario_contributions(
        path_returns,
        weights,
        tail.tail_indices,
        tail.cvar,
        data.asset_names,
        data.display_names,
        _configured_expected_returns(config),
        config.portfolio.initial_value,
    )
    var_contributions = compute_var_scenario_contributions(
        path_returns,
        weights,
        losses,
        tail.tail_indices,
        tail.var,
        data.asset_names,
        data.display_names,
        _configured_expected_returns(config),
        config.portfolio.initial_value,
    )
    contributions = _with_model_columns(contributions, model_name, family)
    var_contributions = _with_model_columns(var_contributions, model_name, family)
    tail_scenarios = build_tail_scenarios_table(
        losses,
        terminal_values,
        portfolio_quarterly_returns,
        tail.tail_indices,
        config.outputs.max_tail_scenarios_to_save,
    )
    metadata = {
        "model_name": model_name,
        "family": family,
        "seed": config.simulation.seed,
        "loss_convention": "loss_positive; larger positive values are worse losses",
        "var_convention": "headline VaR_95 is the smallest loss inside the selected top tail",
        "tail_cutoff_var_95": tail.var,
        "terminal_loss_cvar_95": tail.cvar,
        "empirical_quantile_95": tail.empirical_quantile,
        "private_asset_variant": config.project.private_asset_variant,
        "data_file_used": data.data_files,
        "asset_columns_used": data.return_columns,
        "created_timestamp": utc_timestamp(),
        "package_versions": package_versions(),
        "config_snapshot": to_plain_object(config),
        "model_metadata": model_metadata,
        "warnings": [],
    }
    return ModelResult(
        model_name=model_name,
        family=family,
        losses=losses,
        terminal_values=terminal_values,
        portfolio_quarterly_returns=portfolio_quarterly_returns,
        var_95=tail.var,
        cvar_95=tail.cvar,
        empirical_var_95=tail.empirical_quantile,
        tail_indices=tail.tail_indices,
        n_tail=tail.n_tail,
        contributions=contributions,
        var_contributions=var_contributions,
        tail_scenarios=tail_scenarios,
        tail_contribution_matrix=tail_matrix,
        scenario_asset_contributions=scenario_asset_contributions,
        metadata=metadata,
    )


def build_tail_scenarios_table(
    losses: np.ndarray,
    terminal_values: np.ndarray,
    portfolio_quarterly_returns: np.ndarray,
    tail_indices: np.ndarray,
    limit: int,
) -> pl.DataFrame:
    """Build a compact table of the worst selected tail scenarios."""
    selected = np.asarray(tail_indices, dtype=np.int64)[:limit]
    rows: list[dict[str, float | int]] = []
    for rank, scenario_id in enumerate(selected, start=1):
        row: dict[str, float | int] = {
            "scenario_id": int(scenario_id),
            "loss": float(losses[scenario_id]),
            "terminal_value": float(terminal_values[scenario_id]),
            "rank": rank,
        }
        for quarter_idx, value in enumerate(portfolio_quarterly_returns[scenario_id], start=1):
            row[f"portfolio_return_q{quarter_idx}"] = float(value)
        rows.append(row)
    return pl.DataFrame(rows)


def risk_summary_frame(result: ModelResult, config: AppConfig) -> pl.DataFrame:
    """Build the one-row model risk summary table."""
    stats = summarize_losses(result.losses)
    return pl.DataFrame(
        [
            {
                "model_name": result.model_name,
                "family": result.family,
                "confidence": config.portfolio.confidence,
                "horizon_quarters": config.portfolio.horizon_quarters,
                "n_scenarios": result.losses.size,
                "n_tail": result.n_tail,
                "VaR_95": result.var_95,
                "CVaR_95": result.cvar_95,
                "tail_cutoff_var_95": result.tail_cutoff_var_95,
                "terminal_loss_cvar_95": result.terminal_loss_cvar_95,
                **stats,
                "seed": config.simulation.seed,
                "empirical_quantile_95": result.empirical_quantile_95,
            }
        ]
    )


def save_model_outputs(result: ModelResult, config: AppConfig, output_dir: Path) -> ModelResult:
    """Compatibility wrapper around `ModelOutputWriter`."""
    from src.core.output_writer import ModelOutputWriter  # noqa: PLC0415

    return ModelOutputWriter().write(result, config, output_dir)


def metadata_for_model(config: AppConfig) -> dict[str, Any]:
    """Return common metadata fragments for model runs."""
    return {
        "horizon_quarters": config.portfolio.horizon_quarters,
        "confidence": config.portfolio.confidence,
        "n_scenarios": config.simulation.n_scenarios,
        "seed": config.simulation.seed,
        "expected_return_frequency": config.expected_returns.frequency,
        "portfolio": asdict(config.portfolio),
    }
