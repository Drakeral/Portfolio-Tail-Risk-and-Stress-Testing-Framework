"""Comparison plotting functions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.core.constants import MODEL_OUTPUTS
from src.core.plotting import mirrored_loss_axis, save_taxonomy_tree
from src.core.utils import ensure_dir

if TYPE_CHECKING:
    from pathlib import Path


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _model_dir(results_dir: Path, model_name: str) -> Path:
    family_dir, method_dir = MODEL_OUTPUTS[model_name]
    return results_dir / family_dir / method_dir


@dataclass(frozen=True, slots=True)
class StackedContributionData:
    """Pure data needed to render a stacked contribution chart."""

    models: tuple[str, ...]
    assets: tuple[str, ...]
    display_names: dict[str, str]
    model_values: dict[str, np.ndarray]
    cumulative_min: float
    cumulative_max: float


def prepare_stacked_contribution_data(frame: pl.DataFrame) -> StackedContributionData:
    """Prepare model/asset contribution arrays without rendering."""
    models = tuple(frame.get_column("model_name").unique(maintain_order=True).to_list())
    assets = tuple(frame.get_column("asset").unique(maintain_order=True).to_list())
    if "display_name" in frame.columns:
        display_names = {
            row["asset"]: row.get("display_name", row["asset"])
            for row in frame.select(["asset", "display_name"])
            .unique(maintain_order=True)
            .to_dicts()
        }
    else:
        display_names = {asset: asset for asset in assets}

    model_values: dict[str, np.ndarray] = {}
    cumulative_min = 0.0
    cumulative_max = 0.0
    for model in models:
        values = np.array(
            [
                float(
                    frame.filter((pl.col("model_name") == model) & (pl.col("asset") == asset))
                    .get_column("contribution")
                    .item()
                )
                for asset in assets
            ],
            dtype=np.float64,
        )
        running = np.concatenate(([0.0], np.cumsum(values)))
        cumulative_min = min(cumulative_min, float(running.min()))
        cumulative_max = max(cumulative_max, float(running.max()))
        model_values[model] = values
    return StackedContributionData(
        models=models,
        assets=assets,
        display_names=display_names,
        model_values=model_values,
        cumulative_min=cumulative_min,
        cumulative_max=cumulative_max,
    )


def save_metric_bar(frame: pl.DataFrame, metric: str, path: Path, title: str) -> None:
    """Save a model comparison bar chart for one metric."""
    ensure_dir(path.parent)
    labels = frame.get_column("model_name").to_list()
    values = frame.get_column(metric).to_numpy()
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values, color=["#4C78A8", "#F58518", "#54A24B"][: len(labels)])
    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.yaxis.set_major_formatter(lambda x, _pos: _pct(x))
    ax.tick_params(axis="x", rotation=20)
    for bar, value in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value, _pct(value), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_grouped_contribution_plot(
    frame: pl.DataFrame,
    path: Path,
    *,
    risk_label: str = "CVaR",
) -> None:
    """Save grouped model-by-asset risk contribution bars."""
    ensure_dir(path.parent)
    models = frame.get_column("model_name").unique(maintain_order=True).to_list()
    assets = frame.get_column("asset").unique(maintain_order=True).to_list()
    if "display_name" in frame.columns:
        display_names = {
            row["asset"]: row.get("display_name", row["asset"])
            for row in frame.select(["asset", "display_name"])
            .unique(maintain_order=True)
            .to_dicts()
        }
    else:
        display_names = {asset: asset for asset in assets}

    x = np.arange(len(assets))
    width = 0.8 / max(len(models), 1)
    all_values: list[float] = []
    fig, ax = plt.subplots(figsize=(11, 5.8))
    for idx, model in enumerate(models):
        values = []
        for asset in assets:
            selected = frame.filter((pl.col("model_name") == model) & (pl.col("asset") == asset))
            values.append(
                float(selected.get_column("contribution").item()) if selected.height else 0.0
            )
        all_values.extend(values)
        bars = ax.bar(x + idx * width - 0.4 + width / 2, values, width=width, label=model)
        for bar, value in zip(bars, values, strict=True):
            if value == 0.0:
                label_y = 0.0
                vertical_alignment = "bottom"
            else:
                label_y = value
                vertical_alignment = "bottom" if value > 0.0 else "top"
            ax.annotate(
                _pct(value),
                xy=(bar.get_x() + bar.get_width() / 2, label_y),
                xytext=(0, 4 if value >= 0.0 else -4),
                textcoords="offset points",
                ha="center",
                va=vertical_alignment,
                fontsize=7.5,
                color="#333333",
                clip_on=False,
            )
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_title(f"{risk_label} contribution by model and asset")
    ax.set_ylabel(f"{risk_label} contribution")
    ax.set_xticks(x, [display_names.get(asset, asset) for asset in assets])
    ax.yaxis.set_major_formatter(lambda value, _pos: _pct(value))
    if all_values:
        min_value = min(*all_values, 0.0)
        max_value = max(*all_values, 0.0)
        span = max(max_value - min_value, 0.01)
        ax.set_ylim(min_value - span * 0.18, max_value + span * 0.22)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_stacked_contribution_plot(
    frame: pl.DataFrame,
    path: Path,
    *,
    risk_label: str = "CVaR",
) -> None:
    """Save cumulative model-by-asset risk contribution bars."""
    ensure_dir(path.parent)
    data = prepare_stacked_contribution_data(frame)

    fig, axes = plt.subplots(
        len(data.models),
        1,
        figsize=(11, max(5.0, 2.45 * len(data.models))),
        sharex=True,
        squeeze=False,
    )
    bar_height = 0.56
    label_offset = max((data.cumulative_max - data.cumulative_min) * 0.018, 0.006)
    colors = {"positive": "#9ADBC7", "negative": "#F0647C"}
    total_color = "#4C35AE"
    edge_color = "#2B1E9C"

    for ax, model in zip(axes[:, 0], data.models, strict=True):
        values = data.model_values[model]
        y_positions = np.arange(len(data.assets) + 1)
        cumulative = 0.0
        for y_pos, value in zip(y_positions[:-1], values, strict=True):
            next_cumulative = cumulative + value
            left = min(cumulative, next_cumulative)
            width = abs(value)
            color = colors["positive"] if value >= 0 else colors["negative"]
            ax.barh(
                y_pos,
                width,
                left=left,
                height=bar_height,
                color=color,
                edgecolor=edge_color,
                linewidth=0.8,
            )
            ax.vlines(
                [cumulative, next_cumulative],
                y_pos - bar_height / 2,
                y_pos + bar_height / 2,
                color=edge_color,
                linewidth=0.9,
            )
            label_x = (
                next_cumulative + label_offset if value >= 0 else next_cumulative - label_offset
            )
            ax.text(
                label_x,
                y_pos,
                _pct(value),
                ha="left" if value >= 0 else "right",
                va="center",
                fontsize=8,
                color=edge_color,
            )
            cumulative = next_cumulative
        total_y = y_positions[-1]
        ax.barh(
            total_y,
            abs(cumulative),
            left=min(0.0, cumulative),
            height=bar_height,
            color=total_color,
            edgecolor=edge_color,
            linewidth=0.8,
        )
        ax.text(
            cumulative + label_offset,
            total_y,
            _pct(cumulative),
            ha="left",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=edge_color,
        )
        ax.axvline(0.0, color="#9B8FD9", linestyle=":", linewidth=2)
        ax.set_title(model, loc="left", fontsize=10, fontweight="bold", color=edge_color)
        ax.set_yticks(
            y_positions,
            [data.display_names.get(asset, asset) for asset in data.assets]
            + [f"{risk_label} total"],
        )
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(lambda value, _pos: _pct(value))
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.6, alpha=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)

    padding = max((data.cumulative_max - data.cumulative_min) * 0.12, 0.02)
    axes[0, 0].set_xlim(data.cumulative_min - padding, data.cumulative_max + padding)
    axes[-1, 0].set_xlabel(f"{risk_label} contribution")
    fig.suptitle(f"Cumulative {risk_label} attribution by model")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_loss_overlay(results_dir: Path, path: Path) -> None:
    """Save overlaid loss distributions for available model outputs."""
    ensure_dir(path.parent)
    fig, ax = plt.subplots(figsize=(9, 5))
    for model_name in MODEL_OUTPUTS:
        loss_path = _model_dir(results_dir, model_name) / "tables" / "loss_distribution.csv"
        if not loss_path.exists():
            continue
        losses = pl.read_csv(loss_path).get_column("loss").to_numpy()
        mirrored_losses, _, _ = mirrored_loss_axis(losses, 0.0, 0.0)
        ax.hist(
            mirrored_losses,
            bins=50,
            density=True,
            histtype="step",
            linewidth=1.8,
            label=model_name,
        )
    ax.set_title("3-year loss distribution overlay")
    ax.set_xlabel("3-year portfolio return")
    ax.set_ylabel("Density")
    ax.xaxis.set_major_formatter(lambda value, _pos: _pct(value))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_comparison_plots(
    results_dir: Path,
    summary: pl.DataFrame,
    contributions: pl.DataFrame,
    var_contributions: pl.DataFrame | None = None,
) -> dict[str, Path]:
    """Save all comparison PNG figures."""
    figures_dir = ensure_dir(results_dir / "compare" / "figures")
    paths = {
        "cvar_by_model": figures_dir / "cvar_by_model.png",
        "var_by_model": figures_dir / "var_by_model.png",
        "contribution_grouped": figures_dir / "contribution_by_model_grouped_bar.png",
        "contribution_stacked": figures_dir / "contribution_by_model_stacked_bar.png",
        "var_contribution_grouped": figures_dir / "var_contribution_by_model_grouped_bar.png",
        "var_contribution_stacked": figures_dir / "var_contribution_by_model_stacked_bar.png",
        "loss_overlay": figures_dir / "loss_distribution_overlay.png",
        "taxonomy_tree": figures_dir / "cvar_method_taxonomy_tree.png",
    }
    if not summary.is_empty():
        save_metric_bar(summary, "CVaR_95", paths["cvar_by_model"], "95% CVaR by model")
        save_metric_bar(summary, "VaR_95", paths["var_by_model"], "95% VaR by model")
    if not contributions.is_empty():
        save_grouped_contribution_plot(
            contributions,
            paths["contribution_grouped"],
            risk_label="CVaR",
        )
        save_stacked_contribution_plot(
            contributions,
            paths["contribution_stacked"],
            risk_label="CVaR",
        )
    if var_contributions is not None and not var_contributions.is_empty():
        save_grouped_contribution_plot(
            var_contributions,
            paths["var_contribution_grouped"],
            risk_label="VaR",
        )
        save_stacked_contribution_plot(
            var_contributions,
            paths["var_contribution_stacked"],
            risk_label="VaR",
        )
    save_loss_overlay(results_dir, paths["loss_overlay"])
    save_taxonomy_tree(paths["taxonomy_tree"])
    return paths
