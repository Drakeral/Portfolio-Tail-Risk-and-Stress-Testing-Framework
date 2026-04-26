"""High-level comparison workflow."""

from __future__ import annotations

from pathlib import Path

from src.compare.comparison_plots import save_comparison_plots
from src.compare.comparison_tables import (
    load_model_contributions,
    load_model_risk_summaries,
    load_model_var_contributions,
    save_comparison_tables,
)


def run_comparisons(results_dir: str | Path) -> dict[str, Path]:
    """Read per-model outputs and save comparison tables and figures."""
    root = Path(results_dir)
    table_paths = save_comparison_tables(root)
    summary = load_model_risk_summaries(root)
    contributions = load_model_contributions(root)
    var_contributions = load_model_var_contributions(root)
    figure_paths = save_comparison_plots(root, summary, contributions, var_contributions)
    return {**table_paths, **figure_paths}
