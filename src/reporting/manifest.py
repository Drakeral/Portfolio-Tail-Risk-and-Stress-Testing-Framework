"""Manifest assembly for the standalone interactive VaR/CVaR report."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.core.registry import get_model_spec
from src.core.risk_metrics import compute_var_cvar
from src.core.simulation import summarize_losses
from src.core.utils import ensure_dir, to_plain_object, utc_timestamp, write_json
from src.reporting.diagnostics import run_rolling_backtests
from src.reporting.html import render_report
from src.reporting.status import derive_status, ordered_leaderboard

REQUIRED_ARTIFACT_KEYS = (
    "risk_summary",
    "cvar_contributions",
    "var_contributions",
    "loss_distribution",
    "metadata",
)
FIGURE_LABELS = {
    "loss_distribution_plot": "Loss Distribution",
    "cvar_contribution_plot": "CVaR Contributions",
    "var_contribution_plot": "VaR Contributions",
    "tail_heatmap": "Tail Contribution Heatmap",
}
COMPARISON_FIGURE_LABELS = {
    "cvar_by_model.png": ("cvar_by_model", "95% CVaR By Model"),
    "var_by_model.png": ("var_by_model", "95% VaR By Model"),
    "contribution_by_model_grouped_bar.png": (
        "cvar_contribution_grouped",
        "95% CVaR Contribution By Model And Asset",
    ),
    "contribution_by_model_stacked_bar.png": (
        "cvar_contribution_stacked",
        "95% CVaR Cumulative Contribution By Model",
    ),
    "var_contribution_by_model_grouped_bar.png": (
        "var_contribution_grouped",
        "95% VaR Contribution By Model And Asset",
    ),
    "var_contribution_by_model_stacked_bar.png": (
        "var_contribution_stacked",
        "95% VaR Cumulative Contribution By Model",
    ),
    "loss_distribution_overlay.png": (
        "loss_distribution_overlay",
        "Loss Distribution Overlay",
    ),
    "cvar_method_taxonomy_tree.png": (
        "cvar_method_taxonomy_tree",
        "CVaR Method Taxonomy Tree",
    ),
}
HISTOGRAM_BINS = 60
ZERO_DENOMINATOR_TOLERANCE = 1.0e-15

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.types import AppConfig, DataBundle, ModelResult


class ReportArtifactError(RuntimeError):
    """Raised after warning HTML is written for missing required artifacts."""

    def __init__(self, message: str, html_path: Path, missing_artifacts: list[str]) -> None:
        super().__init__(message)
        self.html_path = html_path
        self.missing_artifacts = missing_artifacts


def _confidence_key(confidence: float) -> str:
    return f"{confidence:.2f}"


def _weights(config: AppConfig) -> np.ndarray:
    return np.array([asset.weight for asset in config.portfolio.assets], dtype=np.float64)


def _asset_rows(
    config: AppConfig,
    contributions: np.ndarray,
    denominator: float,
) -> list[dict[str, Any]]:
    denom = denominator if abs(denominator) > ZERO_DENOMINATOR_TOLERANCE else np.nan
    rows = []
    for asset, contribution in zip(config.portfolio.assets, contributions, strict=True):
        contribution_value = float(contribution)
        rows.append(
            {
                "asset": asset.canonical_name,
                "display_name": asset.display_name,
                "weight": float(asset.weight),
                "expected_return": float(asset.expected_return),
                "contribution": contribution_value,
                "contribution_pct": (
                    float(contribution_value / denom) if np.isfinite(denom) else None
                ),
            }
        )
    return rows


def _var_contribution_vector(
    result: ModelResult,
    tail_indices: np.ndarray,
    var: float,
) -> np.ndarray:
    selected_tail = np.asarray(tail_indices, dtype=np.int64)
    cutoff_mask = np.isclose(result.losses[selected_tail], var)
    cutoff_indices = selected_tail[cutoff_mask]
    if cutoff_indices.size == 0:
        closest = int(np.argmin(np.abs(result.losses[selected_tail] - var)))
        cutoff_indices = selected_tail[[closest]]
    return result.scenario_asset_contributions[cutoff_indices].mean(axis=0)


def _histogram(losses: np.ndarray) -> dict[str, Any]:
    counts, edges = np.histogram(losses, bins=HISTOGRAM_BINS)
    return {
        "bin_edges": [float(value) for value in edges],
        "counts": [int(value) for value in counts],
    }


def _data_uri(path: Path) -> str:
    return f"data:image/png;base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _figure_payload(result: ModelResult) -> list[dict[str, str]]:
    figures = []
    for key, label in FIGURE_LABELS.items():
        path = result.output_paths.get(key)
        if path is None:
            continue
        figure_path = Path(path)
        if figure_path.exists():
            figures.append(
                {
                    "key": key,
                    "label": label,
                    "path": figure_path.as_posix(),
                    "data_uri": _data_uri(figure_path),
                }
            )
    return figures


def _comparison_figure_payload(results_dir: Path) -> list[dict[str, str]]:
    figures_dir = results_dir / "compare" / "figures"
    figures = []
    for filename, (key, label) in COMPARISON_FIGURE_LABELS.items():
        figure_path = figures_dir / filename
        if figure_path.exists():
            figures.append(
                {
                    "key": key,
                    "label": label,
                    "path": figure_path.as_posix(),
                    "data_uri": _data_uri(figure_path),
                }
            )
    return figures


def _output_paths(result: ModelResult) -> dict[str, str]:
    return {key: Path(path).as_posix() for key, path in result.output_paths.items()}


def _grid_metrics(
    result: ModelResult,
    config: AppConfig,
    diagnostics_by_confidence: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    metrics = {}
    for confidence in config.reporting.confidence_grid:
        key = _confidence_key(confidence)
        tail = compute_var_cvar(result.losses, confidence)
        cvar_vector = result.scenario_asset_contributions[tail.tail_indices].mean(axis=0)
        var_vector = _var_contribution_vector(result, tail.tail_indices, tail.var)
        metrics[key] = {
            "confidence": float(confidence),
            "var": float(tail.var),
            "cvar": float(tail.cvar),
            "empirical_quantile": float(tail.empirical_quantile),
            "tail_count": int(tail.n_tail),
            "tail_excess_loss": float(tail.cvar - tail.var),
            "cvar_contributions": _asset_rows(config, cvar_vector, tail.cvar),
            "var_contributions": _asset_rows(config, var_vector, tail.var),
            "diagnostics": diagnostics_by_confidence.get(key, {}),
        }
    return metrics


def _missing_required_artifacts(results: Sequence[ModelResult]) -> list[str]:
    missing = []
    for result in results:
        for key in REQUIRED_ARTIFACT_KEYS:
            path = result.output_paths.get(key)
            if path is None or not Path(path).exists():
                missing.append(f"{result.model_name}: {key}")
    return missing


def _git_commit() -> str | None:
    try:
        head_path = Path(".git") / "HEAD"
        head = head_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if head.startswith("ref: "):
        ref = head.removeprefix("ref: ").strip()
        try:
            commit = (Path(".git") / ref).read_text(encoding="utf-8").strip()
        except OSError:
            return None
        return commit[:12] or None
    return head[:12] or None


def _portfolio_payload(config: AppConfig, data: DataBundle) -> dict[str, Any]:
    return {
        "initial_value": float(config.portfolio.initial_value),
        "horizon_quarters": int(config.portfolio.horizon_quarters),
        "rebalance_frequency": config.portfolio.rebalance_frequency,
        "private_asset_variant": config.project.private_asset_variant,
        "assets": [
            {
                "asset": asset.canonical_name,
                "display_name": asset.display_name,
                "weight": float(asset.weight),
                "expected_return": float(asset.expected_return),
                "return_column": data.return_columns.get(asset.canonical_name),
                "data_file": data.data_files.get(asset.canonical_name),
            }
            for asset in config.portfolio.assets
        ],
    }


def _recommendation(leaderboard: list[dict[str, Any]], confidence_key: str) -> dict[str, Any]:
    candidates = [row for row in leaderboard if row["status"] != "Missing"]
    if not candidates:
        return {
            "model_id": None,
            "text": f"At {int(float(confidence_key) * 100)}%, no model has complete evidence.",
        }
    top = candidates[0]
    if top["status"] == "Pass":
        prefix = "Select"
    elif top["status"] == "Watch":
        prefix = "Use with monitoring"
    else:
        prefix = "No valid model; least-bad failed model is"
    cal_gap = top.get("calibration_gap")
    pinball = top.get("mean_quantile_loss")
    residual = top.get("mean_tail_residual")
    positive_residual = max(0.0, residual) if residual is not None else None
    cal_str = f", calibration gap {cal_gap * 100:.2f}pp" if cal_gap is not None else ""
    pinball_str = f", pinball loss {pinball:.4f}" if pinball is not None else ""
    residual_str = (
        f", positive tail residual {positive_residual:.4f}"
        if positive_residual is not None
        else ""
    )
    viol_str = (
        f", violation rate {top['violation_rate'] * 100:.1f}%"
        f" vs {top['expected_violation_rate'] * 100:.1f}% expected"
        if top.get("violation_rate") is not None and top.get("expected_violation_rate") is not None
        else ""
    )
    return {
        "model_id": top["model_id"],
        "text": (
            f"{prefix} {top['model_id']} at {int(float(confidence_key) * 100)}%: "
            f"{top['status']} tier{viol_str}{cal_str}{pinball_str}{residual_str}."
        ),
    }


def _apply_statuses_and_rankings(manifest: dict[str, Any]) -> None:
    confidence_keys = [
        _confidence_key(value) for value in manifest["provenance"]["confidence_grid"]
    ]
    models = manifest["models"]
    manifest["leaderboard_by_confidence"] = {}
    manifest["recommendations_by_confidence"] = {}

    for confidence_key in confidence_keys:
        excesses = np.array(
            [
                model["metrics_by_confidence"][confidence_key]["tail_excess_loss"]
                for model in models
            ],
            dtype=np.float64,
        )
        median = float(np.median(excesses))
        scaled_mad = float(1.4826 * np.median(np.abs(excesses - median)))
        threshold = median + 2.0 * scaled_mad
        for model in models:
            metric = model["metrics_by_confidence"][confidence_key]
            tail_efficiency_watch = (
                metric["tail_excess_loss"] > threshold
                if scaled_mad > ZERO_DENOMINATOR_TOLERANCE
                else metric["tail_excess_loss"] > median
            )
            status = derive_status(metric["diagnostics"])
            metric["tail_efficiency_threshold"] = float(threshold)
            metric["tail_efficiency_watch"] = bool(tail_efficiency_watch)
            metric["status"] = status["status"]
            metric["status_reasons"] = status["reasons"]

        leaderboard = ordered_leaderboard(models, confidence_key)
        manifest["leaderboard_by_confidence"][confidence_key] = leaderboard
        manifest["recommendations_by_confidence"][confidence_key] = _recommendation(
            leaderboard,
            confidence_key,
        )
        ranks = {row["model_id"]: row["rank"] for row in leaderboard}
        for model in models:
            model["metrics_by_confidence"][confidence_key]["rank"] = ranks[model["model_id"]]


def build_report_manifest(
    model_results: Sequence[ModelResult],
    data: DataBundle,
    config: AppConfig,
    *,
    selected_model_names: Sequence[str],
    config_path: str | Path,
    command: Sequence[str],
    missing_artifacts: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a normalized manifest from completed model results."""
    if not model_results:
        raise ValueError("At least one model result is required for report generation.")

    diagnostics = run_rolling_backtests(selected_model_names, data, config)
    data_dates = [str(value) for value in data.dates]
    results_dir = Path(config.project.results_dir)
    manifest: dict[str, Any] = {
        "provenance": {
            "command": list(command),
            "config_path": Path(config_path).as_posix(),
            "timestamp": utc_timestamp(),
            "git_commit": _git_commit(),
            "model_list": list(selected_model_names),
            "data_window": {
                "start": data_dates[0],
                "end": data_dates[-1],
                "observations": int(data.returns.shape[0]),
            },
            "confidence_grid": [float(value) for value in config.reporting.confidence_grid],
            "default_confidence": float(config.reporting.default_confidence),
        },
        "portfolio": _portfolio_payload(config, data),
        "series": [{"id": "portfolio", "label": "Portfolio"}],
        "comparison_figures": _comparison_figure_payload(results_dir),
        "warnings": [
            {
                "level": "error",
                "message": f"Missing required artifact: {artifact}",
            }
            for artifact in missing_artifacts
        ],
        "models": [],
    }

    for result in model_results:
        spec = get_model_spec(result.model_name)
        model_diagnostics = diagnostics.get(result.model_name, {})
        manifest["models"].append(
            {
                "model_id": result.model_name,
                "family": result.family,
                "method": spec.method,
                "key_assumption": result.metadata.get("model_metadata", {}).get(
                    "key_assumption",
                    "Not recorded.",
                ),
                "output_paths": _output_paths(result),
                "figures": _figure_payload(result),
                "loss_summary": summarize_losses(result.losses),
                "loss_histogram": _histogram(result.losses),
                "warnings": result.metadata.get("warnings", []),
                "metrics_by_confidence": _grid_metrics(result, config, model_diagnostics),
            }
        )

    _apply_statuses_and_rankings(manifest)
    return to_plain_object(manifest)


def generate_interactive_report(
    model_results: Sequence[ModelResult],
    data: DataBundle,
    config: AppConfig,
    *,
    selected_model_names: Sequence[str],
    config_path: str | Path,
    command: Sequence[str],
) -> dict[str, Path]:
    """Write manifest JSON and standalone HTML report."""
    results_dir = Path(config.project.results_dir)
    work_dir = ensure_dir(results_dir / config.reporting.work_dir)
    manifest_path = work_dir / config.reporting.manifest_filename
    html_path = results_dir / config.reporting.final_report_filename
    missing_artifacts = _missing_required_artifacts(model_results)

    manifest = build_report_manifest(
        model_results,
        data,
        config,
        selected_model_names=selected_model_names,
        config_path=config_path,
        command=command,
        missing_artifacts=missing_artifacts,
    )
    write_json(manifest_path, manifest)
    html_path.write_text(render_report(manifest), encoding="utf-8")

    if missing_artifacts:
        message = (
            f"Interactive report warning written to {html_path}; "
            f"missing required artifacts: {missing_artifacts}"
        )
        raise ReportArtifactError(message, html_path, missing_artifacts)

    return {"manifest": manifest_path, "html": html_path}
