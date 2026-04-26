"""Matplotlib plotting helpers for model and comparison outputs."""

from __future__ import annotations

import ast
from pathlib import Path
import textwrap
from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.utils import ensure_dir

if TYPE_CHECKING:
    import polars as pl

APPROACH_FAMILY_ORDER = ("parametric", "non_parametric", "hybrid")


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _humanize_identifier(identifier: str) -> str:
    """Convert module/model identifiers into compact display labels."""
    words = identifier.replace("-", "_").split("_")
    acronyms = {"cvar", "ewma", "evt", "iid", "mvn", "var"}
    return " ".join(word.upper() if word in acronyms else word.capitalize() for word in words)


def _humanize_family(identifier: str) -> str:
    """Convert an approach family directory into a display label."""
    if identifier == "non_parametric":
        return "Non-parametric"
    return _humanize_identifier(identifier)


def _model_name_from_module(path: Path) -> str | None:
    """Return a model_name class attribute from an approach module, if present."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for statement in node.body:
            if (
                isinstance(statement, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "model_name"
                    for target in statement.targets
                )
                and isinstance(statement.value, ast.Constant)
                and isinstance(statement.value.value, str)
            ):
                return statement.value.value
    return None


def discover_approach_taxonomy(
    approaches_dir: Path | None = None,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Discover implemented approach families and model labels from src/approaches."""
    root = approaches_dir or Path(__file__).resolve().parents[1] / "approaches"
    if not root.exists():
        return ()

    families: list[tuple[str, tuple[str, ...], int]] = []
    for family_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        modules = sorted(
            path
            for path in family_dir.glob("*.py")
            if path.name != "__init__.py" and not path.name.startswith("_")
        )
        if not modules:
            continue
        labels = []
        for module in modules:
            model_identifier = _model_name_from_module(module) or module.stem
            family_prefix = f"{family_dir.name}_"
            if model_identifier.startswith(family_prefix):
                model_identifier = model_identifier.removeprefix(family_prefix)
            labels.append(_humanize_identifier(model_identifier))
        sort_index = (
            APPROACH_FAMILY_ORDER.index(family_dir.name)
            if family_dir.name in APPROACH_FAMILY_ORDER
            else len(APPROACH_FAMILY_ORDER)
        )
        families.append((_humanize_family(family_dir.name), tuple(labels), sort_index))

    return tuple(
        (name, labels) for name, labels, _ in sorted(families, key=lambda item: (item[2], item[0]))
    )


def mirrored_loss_axis(
    losses: np.ndarray,
    var_95: float,
    cvar_95: float,
) -> tuple[np.ndarray, float, float]:
    """Mirror positive-loss values so worse outcomes plot on the left."""
    return -np.asarray(losses, dtype=np.float64), -float(var_95), -float(cvar_95)


def save_loss_distribution_plot(
    losses: np.ndarray,
    var_95: float,
    cvar_95: float,
    path: Path,
    title: str,
) -> None:
    """Save a histogram of 3-year loss with VaR/CVaR reference lines."""
    ensure_dir(path.parent)
    mirrored_losses, var_marker, cvar_marker = mirrored_loss_axis(losses, var_95, cvar_95)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        mirrored_losses,
        bins=50,
        density=False,
        color="#4C78A8",
        alpha=0.72,
        edgecolor="white",
    )
    ax.axvline(var_marker, color="#E45756", linewidth=2, label=f"VaR 95 loss = {_pct(var_95)}")
    ax.axvline(cvar_marker, color="#B279A2", linewidth=2, label=f"CVaR 95 loss = {_pct(cvar_95)}")
    ax.set_title(title)
    ax.set_xlabel("3-year portfolio return")
    ax.set_ylabel("Scenario count")
    ax.xaxis.set_major_formatter(lambda x, _pos: _pct(x))
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_contribution_plot(
    contributions: pl.DataFrame,
    path: Path,
    title: str,
    *,
    risk_label: str = "CVaR",
) -> None:
    """Save a cumulative waterfall chart of asset risk contributions."""
    ensure_dir(path.parent)
    frame = contributions
    if "display_name" in frame.columns:
        labels = frame.get_column("display_name").to_list()
    else:
        labels = frame.get_column("asset").to_list()
    values = frame.get_column("contribution").to_numpy().astype(np.float64)
    running = np.concatenate(([0.0], np.cumsum(values)))
    cumulative_min = min(0.0, float(running.min()))
    cumulative_max = max(0.0, float(running.max()))
    total = float(values.sum())

    fig, ax = plt.subplots(figsize=(8.8, max(4.8, 0.7 * (len(labels) + 1))))
    y_positions = np.arange(len(labels) + 1)
    bar_height = 0.56
    label_offset = max((cumulative_max - cumulative_min) * 0.018, 0.006)
    colors = {"positive": "#9ADBC7", "negative": "#F0647C"}
    total_color = "#4C35AE"
    edge_color = "#2B1E9C"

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
        label_x = next_cumulative + label_offset if value >= 0 else next_cumulative - label_offset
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
        abs(total),
        left=min(0.0, total),
        height=bar_height,
        color=total_color,
        edgecolor=edge_color,
        linewidth=0.8,
    )
    ax.text(
        total + label_offset if total >= 0 else total - label_offset,
        total_y,
        _pct(total),
        ha="left" if total >= 0 else "right",
        va="center",
        fontsize=9,
        fontweight="bold",
        color=edge_color,
    )
    ax.axvline(0.0, color="#9B8FD9", linestyle=":", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel(f"{risk_label} contribution")
    ax.set_yticks(y_positions, [*labels, f"{risk_label} total"])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(lambda x, _pos: _pct(x))
    padding = max((cumulative_max - cumulative_min) * 0.12, 0.02)
    ax.set_xlim(cumulative_min - padding, cumulative_max + padding)
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.6, alpha=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_tail_heatmap(
    tail_contributions: np.ndarray,
    asset_names: tuple[str, ...],
    path: Path,
    title: str,
    max_rows: int,
) -> None:
    """Save a heatmap of worst-tail scenario asset loss contributions."""
    ensure_dir(path.parent)
    matrix = tail_contributions[:max_rows]
    if matrix.size == 0:
        return
    fig, ax = plt.subplots(figsize=(8, max(4, 0.32 * matrix.shape[0])))
    max_abs = max(float(np.max(np.abs(matrix))), 1.0e-6)
    image = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-max_abs, vmax=max_abs)
    ax.set_title(title)
    ax.set_xlabel("Asset")
    ax.set_ylabel("Tail rank")
    ax.set_xticks(range(len(asset_names)), asset_names, rotation=30, ha="right")
    ax.set_yticks(range(matrix.shape[0]), [str(idx + 1) for idx in range(matrix.shape[0])])
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, _pct(float(matrix[row, col])), ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, label="Asset loss contribution")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_taxonomy_tree(path: Path, *, approaches_dir: Path | None = None) -> None:
    """Save a conceptual CVaR method taxonomy tree from implemented approaches."""
    ensure_dir(path.parent)
    taxonomy = discover_approach_taxonomy(approaches_dir)
    max_children = max((len(children) for _, children in taxonomy), default=1)
    active_bottom_y = 0.40 if max_children == 1 else 0.18

    fig, ax = plt.subplots(figsize=(12.0, max(4.8, 4.1 + 0.65 * max_children)))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(max(0.0, active_bottom_y - 0.16), 1.0)
    ax.axis("off")

    root = (0.50, 0.89, "CVaR / Expected Shortfall\nimplemented approaches")
    category_y = 0.65
    child_top_y = 0.40
    child_bottom_y = 0.18

    def draw_node(
        x: float,
        y: float,
        text: str,
        *,
        face: str,
        fontsize: int = 10,
        fontweight: str = "normal",
    ) -> None:
        wrapped_text = "\n".join(textwrap.wrap(text, width=25, break_long_words=False))
        ax.text(
            x,
            y,
            wrapped_text,
            ha="center",
            va="center",
            multialignment="center",
            fontsize=fontsize,
            fontweight=fontweight,
            clip_on=False,
            bbox={
                "boxstyle": "round,pad=0.42",
                "facecolor": face,
                "edgecolor": "#666666",
                "linewidth": 1.0,
            },
        )

    draw_node(*root, face="#D9E2F3", fontsize=12, fontweight="bold")
    if not taxonomy:
        draw_node(0.50, 0.55, "No implemented approaches found", face="#F4CCCC", fontsize=10)
        fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
        return

    category_x_positions = np.linspace(0.18, 0.82, len(taxonomy))
    for category_x, (category, children) in zip(category_x_positions, taxonomy, strict=True):
        draw_node(category_x, category_y, category, face="#E8EEF7", fontsize=11, fontweight="bold")
        ax.plot([root[0], category_x], [0.83, category_y + 0.08], color="#555555", linewidth=1.1)

        if len(children) == 1:
            child_y_positions = [child_top_y]
        else:
            child_y_positions = np.linspace(child_top_y, child_bottom_y, len(children))
        for child_y, child in zip(child_y_positions, children, strict=True):
            ax.plot(
                [category_x, category_x],
                [category_y - 0.08, child_y + 0.07],
                color="#555555",
                linewidth=1.1,
            )
            draw_node(category_x, float(child_y), child, face="#D9EAD3", fontsize=10)

    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
