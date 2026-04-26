"""Artifact writing for completed model results."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from src.core.plotting import (
    save_contribution_plot,
    save_loss_distribution_plot,
    save_tail_heatmap,
)
from src.core.reporting import risk_summary_frame
from src.core.utils import ensure_dir, write_json

if TYPE_CHECKING:
    from pathlib import Path

    from src.core.types import AppConfig, ModelResult


class ModelOutputWriter:
    """Write model tables, figures, and metadata to disk."""

    def write(self, result: ModelResult, config: AppConfig, output_dir: Path) -> ModelResult:
        """Save tables, figures, and metadata for one model."""
        tables_dir = ensure_dir(output_dir / "tables")
        figures_dir = ensure_dir(output_dir / "figures")
        metadata_dir = ensure_dir(output_dir / "metadata")

        risk_path = tables_dir / "risk_summary.csv"
        contribution_path = tables_dir / "cvar_contributions.csv"
        var_contribution_path = tables_dir / "var_contributions.csv"
        tail_path = tables_dir / "tail_scenarios.csv"
        losses_path = tables_dir / "loss_distribution.csv"
        metadata_path = metadata_dir / "metadata.json"
        risk_summary_frame(result, config).write_csv(risk_path)
        result.contributions.write_csv(contribution_path)
        result.var_contributions.write_csv(var_contribution_path)
        if config.outputs.save_tail_scenario_table:
            result.tail_scenarios.write_csv(tail_path)
        loss_frame = pl.DataFrame(
            {"scenario_id": np.arange(result.losses.size), "loss": result.losses}
        )
        loss_frame.write_csv(losses_path)
        write_json(metadata_path, result.metadata)

        output_paths = {
            "risk_summary": risk_path,
            "cvar_contributions": contribution_path,
            "var_contributions": var_contribution_path,
            "tail_scenarios": tail_path,
            "loss_distribution": losses_path,
            "metadata": metadata_path,
        }
        if config.outputs.save_loss_distribution_plot:
            figure_path = figures_dir / "loss_distribution.png"
            save_loss_distribution_plot(
                result.losses,
                result.var_95,
                result.cvar_95,
                figure_path,
                f"{result.model_name}: 3-year loss distribution",
            )
            output_paths["loss_distribution_plot"] = figure_path
        if config.outputs.save_contribution_plot:
            cvar_figure_path = figures_dir / "cvar_contributions.png"
            save_contribution_plot(
                result.contributions,
                cvar_figure_path,
                f"{result.model_name}: CVaR asset contributions",
                risk_label="CVaR",
            )
            var_figure_path = figures_dir / "var_contributions.png"
            save_contribution_plot(
                result.var_contributions,
                var_figure_path,
                f"{result.model_name}: VaR asset contributions",
                risk_label="VaR",
            )
            output_paths["contribution_plot"] = cvar_figure_path
            output_paths["cvar_contribution_plot"] = cvar_figure_path
            output_paths["var_contribution_plot"] = var_figure_path
        if config.outputs.save_heatmap:
            figure_path = figures_dir / "tail_contribution_heatmap.png"
            save_tail_heatmap(
                result.tail_contribution_matrix,
                tuple(result.contributions.get_column("asset").to_list()),
                figure_path,
                f"{result.model_name}: worst 5% scenario contributions",
                config.outputs.max_heatmap_scenarios,
            )
            output_paths["tail_heatmap"] = figure_path
        result.output_paths = output_paths
        return result


def save_model_outputs(result: ModelResult, config: AppConfig, output_dir: Path) -> ModelResult:
    """Compatibility wrapper around `ModelOutputWriter`."""
    return ModelOutputWriter().write(result, config, output_dir)
