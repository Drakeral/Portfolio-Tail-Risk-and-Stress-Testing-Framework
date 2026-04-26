"""Comparison table assembly."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import polars as pl

from src.core.registry import list_model_specs, model_output_dir
from src.core.utils import ensure_dir


def _model_dir(results_dir: Path, model_name: str) -> Path:
    return model_output_dir(results_dir, model_name)


def _read_csv_if_exists(path: Path) -> pl.DataFrame | None:
    return pl.read_csv(path) if path.exists() else None


def _metadata_path(results_dir: Path, model_name: str) -> Path:
    return _model_dir(results_dir, model_name) / "metadata" / "metadata.json"


def _read_metadata_if_exists(results_dir: Path, model_name: str) -> dict[str, Any] | None:
    path = _metadata_path(results_dir, model_name)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _private_asset_variant(payload: dict[str, Any]) -> str | None:
    if payload.get("private_asset_variant") is not None:
        return payload.get("private_asset_variant")
    project = payload.get("config_snapshot", {}).get("project", {})
    return project.get("private_asset_variant")


def _horizon_quarters(payload: dict[str, Any]) -> int | None:
    model_metadata = payload.get("model_metadata", {})
    if model_metadata.get("horizon_quarters") is not None:
        return int(model_metadata["horizon_quarters"])
    portfolio = payload.get("config_snapshot", {}).get("portfolio", {})
    value = portfolio.get("horizon_quarters")
    return int(value) if value is not None else None


def _confidence(payload: dict[str, Any]) -> float | None:
    model_metadata = payload.get("model_metadata", {})
    if model_metadata.get("confidence") is not None:
        return float(model_metadata["confidence"])
    portfolio = payload.get("config_snapshot", {}).get("portfolio", {})
    value = portfolio.get("confidence")
    return float(value) if value is not None else None


def _portfolio_signature(payload: dict[str, Any]) -> str | None:
    portfolio = payload.get("config_snapshot", {}).get("portfolio")
    if portfolio is None:
        return None
    return json.dumps(portfolio, sort_keys=True)


@dataclass(frozen=True, slots=True)
class ComparisonSet:
    """Metadata-backed set of model outputs eligible for comparison."""

    results_dir: Path
    model_names: tuple[str, ...]
    metadata_by_model: dict[str, dict[str, Any]]

    @classmethod
    def from_results(cls, results_dir: Path) -> ComparisonSet:
        metadata_by_model = {
            spec.name: payload
            for spec in list_model_specs()
            if (payload := _read_metadata_if_exists(results_dir, spec.name)) is not None
        }
        return cls(
            results_dir=results_dir,
            model_names=tuple(metadata_by_model),
            metadata_by_model=metadata_by_model,
        )

    def validate(self) -> None:
        """Validate that model outputs represent one comparable model set."""
        variants = {
            variant
            for payload in self.metadata_by_model.values()
            if (variant := _private_asset_variant(payload)) is not None
        }
        if len(variants) > 1:
            message = (
                "Comparison outputs cannot mix Private Asset Return Variants: "
                f"{sorted(variants)}."
            )
            raise ValueError(message)

        horizons = {
            horizon
            for payload in self.metadata_by_model.values()
            if (horizon := _horizon_quarters(payload)) is not None
        }
        if len(horizons) > 1:
            message = f"Comparison outputs cannot mix horizon_quarters: {sorted(horizons)}."
            raise ValueError(message)

        confidences = {
            confidence
            for payload in self.metadata_by_model.values()
            if (confidence := _confidence(payload)) is not None
        }
        if len(confidences) > 1:
            message = f"Comparison outputs cannot mix confidence levels: {sorted(confidences)}."
            raise ValueError(message)

        portfolio_signatures = {
            signature
            for payload in self.metadata_by_model.values()
            if (signature := _portfolio_signature(payload)) is not None
        }
        if len(portfolio_signatures) > 1:
            raise ValueError("Comparison outputs cannot mix portfolio snapshots.")


def load_comparison_set(results_dir: str | Path) -> ComparisonSet:
    """Load metadata for model outputs under a results directory."""
    return ComparisonSet.from_results(Path(results_dir))


def _with_private_asset_variant(
    frame: pl.DataFrame,
    results_dir: Path,
    model_name: str,
) -> pl.DataFrame:
    payload = _read_metadata_if_exists(results_dir, model_name)
    variant = _private_asset_variant(payload) if payload is not None else None
    if variant is None or "private_asset_variant" in frame.columns:
        return frame
    return frame.with_columns(pl.lit(variant).alias("private_asset_variant"))


def _validate_single_private_asset_variant(results_dir: Path) -> None:
    ComparisonSet.from_results(results_dir).validate()


def _with_domain_risk_aliases(frame: pl.DataFrame) -> pl.DataFrame:
    updates = []
    if "VaR_95" in frame.columns and "tail_cutoff_var_95" not in frame.columns:
        updates.append(pl.col("VaR_95").alias("tail_cutoff_var_95"))
    if "CVaR_95" in frame.columns and "terminal_loss_cvar_95" not in frame.columns:
        updates.append(pl.col("CVaR_95").alias("terminal_loss_cvar_95"))
    return frame.with_columns(updates) if updates else frame


def load_model_risk_summaries(results_dir: Path) -> pl.DataFrame:
    """Load and combine per-model risk summaries."""
    frames = []
    for spec in list_model_specs():
        model_name = spec.name
        frame = _read_csv_if_exists(
            _model_dir(results_dir, model_name) / "tables" / "risk_summary.csv"
        )
        if frame is not None:
            frames.append(
                _with_domain_risk_aliases(
                    _with_private_asset_variant(frame, results_dir, model_name)
                )
            )
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")


def _load_model_contribution_table(results_dir: Path, filename: str) -> pl.DataFrame:
    frames = []
    for spec in list_model_specs():
        model_name = spec.name
        frame = _read_csv_if_exists(
            _model_dir(results_dir, model_name) / "tables" / filename
        )
        if frame is not None:
            frames.append(_with_private_asset_variant(frame, results_dir, model_name))
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")


def load_model_contributions(results_dir: Path) -> pl.DataFrame:
    """Load and combine per-model CVaR contribution tables."""
    return _load_model_contribution_table(results_dir, "cvar_contributions.csv")


def load_model_var_contributions(results_dir: Path) -> pl.DataFrame:
    """Load and combine per-model VaR contribution tables."""
    return _load_model_contribution_table(results_dir, "var_contributions.csv")


def load_model_assumptions(results_dir: Path) -> pl.DataFrame:
    """Load key model assumptions from metadata files."""
    rows: list[dict[str, Any]] = []
    for spec in list_model_specs():
        model_name = spec.name
        payload = _read_metadata_if_exists(results_dir, model_name)
        if payload is None:
            continue
        model_metadata = payload.get("model_metadata", {})
        rows.append(
            {
                "model_name": payload.get("model_name", model_name),
                "family": payload.get("family"),
                "private_asset_variant": _private_asset_variant(payload),
                "seed": payload.get("seed"),
                "expected_return_frequency": payload.get("config_snapshot", {})
                .get("expected_returns", {})
                .get("frequency"),
                "key_assumption": model_metadata.get("key_assumption"),
            }
        )
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def save_comparison_tables(results_dir: Path) -> dict[str, Path]:
    """Save comparison summary, contribution, and assumption tables."""
    comparison_set = ComparisonSet.from_results(results_dir)
    comparison_set.validate()
    compare_tables = ensure_dir(results_dir / "compare" / "tables")
    summaries = load_model_risk_summaries(results_dir)
    contributions = load_model_contributions(results_dir)
    var_contributions = load_model_var_contributions(results_dir)
    assumptions = load_model_assumptions(results_dir)

    summary_path = compare_tables / "model_risk_summary.csv"
    contribution_path = compare_tables / "model_contribution_summary.csv"
    var_contribution_path = compare_tables / "model_var_contribution_summary.csv"
    assumption_path = compare_tables / "model_assumptions.csv"
    if not summaries.is_empty():
        summaries.write_csv(summary_path)
    if not contributions.is_empty():
        contributions.write_csv(contribution_path)
    if not var_contributions.is_empty():
        var_contributions.write_csv(var_contribution_path)
    if not assumptions.is_empty():
        assumptions.write_csv(assumption_path)
    return {
        "model_risk_summary": summary_path,
        "model_contribution_summary": contribution_path,
        "model_var_contribution_summary": var_contribution_path,
        "model_assumptions": assumption_path,
    }
