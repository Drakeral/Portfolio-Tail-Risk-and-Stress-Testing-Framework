from __future__ import annotations

"""Parametric VaR/CVaR model suite for the FE5211 project."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable
import json
import logging
import math

import numpy as np
import polars as pl
from scipy.stats import norm, t

try:
    from arch import arch_model
except ModuleNotFoundError:  # pragma: no cover - guarded by project dependency install.
    arch_model = None

try:
    from config import PipelineConfig
    from io_utils import read_parquet, write_parquet_atomic
except ModuleNotFoundError:  # pragma: no cover - script/package dual import support.
    from data.scripts.config import PipelineConfig
    from data.scripts.io_utils import read_parquet, write_parquet_atomic

if TYPE_CHECKING:
    from collections.abc import Sequence


DEFAULT_CONFIDENCE_LEVELS = (0.95, 0.99)
DEFAULT_HORIZON_PERIODS = 12
PORTFOLIO_TICKER = "PORTFOLIO"
PORTFOLIO_NAME = "Quarterly Rebalanced Portfolio"
GARCH_SCALE = 100.0

PORTFOLIO_WEIGHTS = {
    "SPY": 0.40,
    "AGG": 0.20,
    "CAMBRIDGE_ASSOCIATES": 0.25,
    "NCREIF": 0.15,
}


@dataclass(frozen=True, slots=True)
class _SeriesSpec:
    label: str
    ticker: str
    path: Path
    series_type: str
    source: str


@dataclass(frozen=True, slots=True)
class _ModelSpec:
    model_name: str
    innovation_distribution: str
    runner: Callable[[pl.DataFrame, float, int], dict[str, object]]


def _log_extra(series_name: str, model_name: str) -> dict[str, str]:
    return {"stage": "parametric", "ticker": series_name, "model": model_name}


def _normalize_confidence_levels(confidence_levels: Sequence[float]) -> tuple[float, ...]:
    values = []
    for level in confidence_levels:
        confidence = float(level)
        if not 0.0 < confidence < 1.0:
            message = f"Confidence level must be in (0, 1), received {confidence}."
            raise ValueError(message)
        values.append(confidence)
    return tuple(dict.fromkeys(values))


def _tail_probability(confidence_level: float) -> float:
    return 1.0 - confidence_level


def _series_catalog(config: PipelineConfig) -> list[_SeriesSpec]:
    return [
        _SeriesSpec("SPY", "SPY", config.final_dir / "SPY.parquet", "asset", config.source_name),
        _SeriesSpec("AGG", "AGG", config.final_dir / "AGG.parquet", "asset", config.source_name),
        _SeriesSpec(
            "Cambridge Associates US Private Equity Index",
            "CAMBRIDGE_ASSOCIATES",
            config.cambridge_unsmoothed_final_path,
            "asset",
            "Cambridge_Associates.py",
        ),
        _SeriesSpec(
            "NCREIF Property Index",
            "NCREIF",
            config.final_dir / "NCREIF_unsmoothed.parquet",
            "asset",
            "NCREIF.py",
        ),
    ]


def _read_series_frame(spec: _SeriesSpec) -> pl.DataFrame:
    frame = read_parquet(spec.path)
    if frame.is_empty():
        message = f"{spec.label} input frame is empty."
        raise ValueError(message)

    if spec.ticker in {"SPY", "AGG"}:
        if "close" not in frame.columns:
            message = f"{spec.label} is missing close prices required for quarterly returns."
            raise ValueError(message)
        quarterly = (
            frame.sort("date")
            .with_columns(
                pl.col("date").dt.year().alias("year"),
                pl.col("date").dt.quarter().alias("quarter"),
            )
            .group_by(["year", "quarter"], maintain_order=True)
            .agg(
                pl.last("date").alias("date"),
                pl.last("close").cast(pl.Float64, strict=False).alias("quarter_end_close"),
            )
            .sort("date")
            .with_columns(
                (pl.col("quarter_end_close") / pl.col("quarter_end_close").shift(1) - 1.0)
                .alias("return_decimal")
            )
            .drop_nulls("return_decimal")
            .select(
                "date",
                pl.lit(spec.ticker).alias("ticker"),
                pl.lit(spec.label).alias("series_name"),
                pl.lit(spec.series_type).alias("series_type"),
                pl.lit(spec.source).alias("source"),
                pl.col("return_decimal"),
            )
        )
        return quarterly

    return_column = None
    for candidate in ("return_decimal", "unsmoothed_return_decimal", "reported_return_decimal"):
        if candidate in frame.columns:
            return_column = candidate
            break
    if return_column is None:
        message = (
            f"{spec.label} is missing a usable return column. Expected one of "
            "return_decimal, unsmoothed_return_decimal, or reported_return_decimal."
        )
        raise ValueError(message)

    return (
        frame.sort("date")
        .select(
            "date",
            pl.lit(spec.ticker).alias("ticker"),
            pl.lit(spec.label).alias("series_name"),
            pl.lit(spec.series_type).alias("series_type"),
            pl.lit(spec.source).alias("source"),
            pl.col(return_column).cast(pl.Float64, strict=False).alias("return_decimal"),
        )
        .drop_nulls("return_decimal")
    )


def _portfolio_return_frame(config: PipelineConfig) -> pl.DataFrame:
    frames = []
    for spec in _series_catalog(config):
        frame = _read_series_frame(spec).select("date", pl.col("return_decimal").alias(spec.ticker))
        frames.append(frame)

    joined = frames[0]
    for frame in frames[1:]:
        joined = joined.join(frame, on="date", how="inner")

    weighted_return = pl.sum_horizontal(
        [pl.col(ticker) * weight for ticker, weight in PORTFOLIO_WEIGHTS.items()]
    )
    return joined.select(
        "date",
        pl.lit(PORTFOLIO_TICKER).alias("ticker"),
        pl.lit(PORTFOLIO_NAME).alias("series_name"),
        pl.lit("portfolio").alias("series_type"),
        pl.lit("weighted quarterly rebalanced blend").alias("source"),
        weighted_return.alias("return_decimal"),
    )


def _analysis_frames(config: PipelineConfig) -> dict[str, pl.DataFrame]:
    frames = {spec.label: _read_series_frame(spec) for spec in _series_catalog(config)}
    frames[PORTFOLIO_NAME] = _portfolio_return_frame(config)
    return frames


def _series_to_array(frame: pl.DataFrame) -> np.ndarray:
    return frame.get_column("return_decimal").drop_nulls().to_numpy()


def _prepare_series(frame: pl.DataFrame) -> np.ndarray:
    values = _series_to_array(frame)
    if values.size < 8:
        message = "At least 8 observations are required for parametric risk models."
        raise ValueError(message)
    return values


def _normal_es_from_z(mean: float, sigma: float, tail_prob: float, z_score: float) -> float:
    if tail_prob <= 0.0:
        return mean
    return mean - sigma * norm.pdf(z_score) / tail_prob


def _student_t_es_standardized(df: float, tail_prob: float, z_score: float) -> float:
    if tail_prob <= 0.0:
        return 0.0
    if df <= 1.0:
        raise ValueError("Student-t expected shortfall requires degrees of freedom > 1.")
    return -((df + z_score**2) / (df - 1.0)) * t.pdf(z_score, df) / tail_prob


def _horizon_scale(mean: float, sigma: float, horizon_periods: int) -> tuple[float, float]:
    scale = math.sqrt(float(horizon_periods))
    return mean * horizon_periods, sigma * scale


def _base_record(
    frame: pl.DataFrame,
    model_name: str,
    innovation_distribution: str,
    confidence_level: float,
    horizon_periods: int,
) -> dict[str, object]:
    return {
        "ticker": frame.get_column("ticker").item(0),
        "series_name": frame.get_column("series_name").item(0),
        "series_type": frame.get_column("series_type").item(0),
        "source": frame.get_column("source").item(0),
        "model_name": model_name,
        "innovation_distribution": innovation_distribution,
        "confidence_level": confidence_level,
        "tail_probability": _tail_probability(confidence_level),
        "horizon_periods": horizon_periods,
        "observations": frame.height,
    }


def _success_record(
    base: dict[str, object],
    *,
    mean_return: float,
    volatility: float,
    var_return: float,
    cvar_return: float,
    degrees_of_freedom: float | None = None,
    forecast_volatility: float | None = None,
    garch_alpha: float | None = None,
    garch_beta: float | None = None,
    garch_gamma: float | None = None,
) -> dict[str, object]:
    record = dict(base)
    record.update(
        {
            "status": "ok",
            "error_message": None,
            "mean_return": mean_return,
            "volatility": volatility,
            "forecast_volatility": forecast_volatility,
            "degrees_of_freedom": degrees_of_freedom,
            "garch_alpha": garch_alpha,
            "garch_beta": garch_beta,
            "garch_gamma": garch_gamma,
            "var_return": var_return,
            "cvar_return": cvar_return,
            "var_loss": -var_return,
            "cvar_loss": -cvar_return,
        }
    )
    return record


def _failure_record(base: dict[str, object], error_message: str) -> dict[str, object]:
    record = dict(base)
    record.update(
        {
            "status": "failed",
            "error_message": error_message,
            "mean_return": None,
            "volatility": None,
            "forecast_volatility": None,
            "degrees_of_freedom": None,
            "garch_alpha": None,
            "garch_beta": None,
            "garch_gamma": None,
            "var_return": None,
            "cvar_return": None,
            "var_loss": None,
            "cvar_loss": None,
        }
    )
    return record


def _run_gaussian_model(
    frame: pl.DataFrame,
    confidence_level: float,
    horizon_periods: int,
) -> dict[str, object]:
    values = _prepare_series(frame)
    mean_return = float(values.mean())
    volatility = float(values.std(ddof=1))
    horizon_mean, horizon_sigma = _horizon_scale(mean_return, volatility, horizon_periods)
    tail_prob = _tail_probability(confidence_level)
    z_score = norm.ppf(tail_prob)
    var_return = horizon_mean + horizon_sigma * z_score
    cvar_return = _normal_es_from_z(horizon_mean, horizon_sigma, tail_prob, z_score)
    return _success_record(
        _base_record(frame, "Gaussian", "normal", confidence_level, horizon_periods),
        mean_return=mean_return,
        volatility=volatility,
        var_return=var_return,
        cvar_return=cvar_return,
    )


def _run_student_t_model(
    frame: pl.DataFrame,
    confidence_level: float,
    horizon_periods: int,
) -> dict[str, object]:
    values = _prepare_series(frame)
    sample_mean = float(values.mean())
    sample_volatility = float(values.std(ddof=1))
    df_hat, loc_hat, scale_hat = t.fit(values)
    if scale_hat <= 0.0:
        message = "Student-t fit returned a non-positive scale."
        raise ValueError(message)

    horizon_mean, horizon_sigma = _horizon_scale(loc_hat, scale_hat, horizon_periods)
    tail_prob = _tail_probability(confidence_level)
    z_score = t.ppf(tail_prob, df_hat)
    var_return = horizon_mean + horizon_sigma * z_score
    cvar_return = horizon_mean + horizon_sigma * _student_t_es_standardized(df_hat, tail_prob, z_score)
    return _success_record(
        _base_record(frame, "Student-t", "student-t", confidence_level, horizon_periods),
        mean_return=sample_mean,
        volatility=sample_volatility,
        degrees_of_freedom=float(df_hat),
        var_return=var_return,
        cvar_return=cvar_return,
    )


def _fit_arch_model(
    values: np.ndarray,
    *,
    asymmetric: bool,
) -> tuple[float, float, float, float, float | None]:
    if arch_model is None:
        raise ImportError("The arch package is required for GARCH models.")

    scaled = values * GARCH_SCALE
    model = arch_model(
        scaled,
        mean="Constant",
        vol="GARCH",
        p=1,
        o=1 if asymmetric else 0,
        q=1,
        dist="normal",
        rescale=False,
    )
    result = model.fit(disp="off", show_warning=False)
    forecast = result.forecast(horizon=1, reindex=False)
    forecast_volatility = float(np.sqrt(forecast.variance.values[-1, 0])) / GARCH_SCALE
    mean_return = float(result.params.get("mu", 0.0)) / GARCH_SCALE
    params = result.params
    garch_alpha = float(params.get("alpha[1]", np.nan))
    garch_beta = float(params.get("beta[1]", np.nan))
    garch_gamma = float(params.get("gamma[1]", np.nan)) if asymmetric else None
    return mean_return, forecast_volatility, garch_alpha, garch_beta, garch_gamma


def _run_garch_model(
    frame: pl.DataFrame,
    confidence_level: float,
    horizon_periods: int,
    *,
    asymmetric: bool,
) -> dict[str, object]:
    values = _prepare_series(frame)
    sample_mean = float(values.mean())
    sample_volatility = float(values.std(ddof=1))
    conditional_mean, forecast_volatility, garch_alpha, garch_beta, garch_gamma = _fit_arch_model(
        values,
        asymmetric=asymmetric,
    )
    horizon_mean, horizon_sigma = _horizon_scale(conditional_mean, forecast_volatility, horizon_periods)
    tail_prob = _tail_probability(confidence_level)
    z_score = norm.ppf(tail_prob)
    var_return = horizon_mean + horizon_sigma * z_score
    cvar_return = _normal_es_from_z(horizon_mean, horizon_sigma, tail_prob, z_score)
    model_name = "GJR-GARCH(1,1)" if asymmetric else "GARCH(1,1)"
    return _success_record(
        _base_record(frame, model_name, "normal", confidence_level, horizon_periods),
        mean_return=sample_mean,
        volatility=sample_volatility,
        forecast_volatility=forecast_volatility,
        garch_alpha=garch_alpha,
        garch_beta=garch_beta,
        garch_gamma=garch_gamma,
        var_return=var_return,
        cvar_return=cvar_return,
    )


def fit_parametric_models(
    frame: pl.DataFrame,
    *,
    confidence_levels: Sequence[float] = DEFAULT_CONFIDENCE_LEVELS,
    horizon_periods: int = DEFAULT_HORIZON_PERIODS,
) -> pl.DataFrame:
    """Fit Gaussian, Student-t, GARCH, and GJR-GARCH risk models to one return series."""
    confidence_values = _normalize_confidence_levels(confidence_levels)
    if frame.is_empty():
        raise ValueError("Cannot fit parametric models to an empty frame.")

    model_specs = (
        _ModelSpec("Gaussian", "normal", _run_gaussian_model),
        _ModelSpec("Student-t", "student-t", _run_student_t_model),
        _ModelSpec("GARCH(1,1)", "normal", lambda current_frame, level, horizon: _run_garch_model(current_frame, level, horizon, asymmetric=False)),
        _ModelSpec("GJR-GARCH(1,1)", "normal", lambda current_frame, level, horizon: _run_garch_model(current_frame, level, horizon, asymmetric=True)),
    )

    rows: list[dict[str, object]] = []
    for confidence_level in confidence_values:
        for model_spec in model_specs:
            try:
                rows.append(model_spec.runner(frame, confidence_level, horizon_periods))
            except Exception as exc:  # noqa: BLE001 - model fitting must not crash the suite.
                base = _base_record(
                    frame,
                    model_spec.model_name,
                    model_spec.innovation_distribution,
                    confidence_level,
                    horizon_periods,
                )
                rows.append(_failure_record(base, str(exc)))

    return pl.DataFrame(rows)


def _result_summary_table(results: pl.DataFrame) -> pl.DataFrame:
    return (
        results.sort(by=["series_name", "model_name", "confidence_level"])
        .select(
            "series_name",
            "series_type",
            "model_name",
            "innovation_distribution",
            "confidence_level",
            "horizon_periods",
            "observations",
            "mean_return",
            "volatility",
            "forecast_volatility",
            "degrees_of_freedom",
            "var_loss",
            "cvar_loss",
            "status",
            "error_message",
        )
    )


def _table_to_markdown(df: pl.DataFrame) -> list[str]:
    if df.is_empty():
        return ["_No rows._"]

    header = "| " + " | ".join(df.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows = []
    for row in df.iter_rows():
        values = []
        for value in row:
            if value is None:
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.6f}")
            elif isinstance(value, list):
                values.append(json.dumps(value))
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return [header, separator, *rows]


def _write_report(
    results: pl.DataFrame,
    config: PipelineConfig,
    confidence_levels: Sequence[float],
    horizon_periods: int,
) -> None:
    summary = _result_summary_table(results)
    lines = [
        "# Parametric Risk Models",
        "",
        "## Overview",
        "- Models included: Gaussian, Student-t, GARCH(1,1), GJR-GARCH(1,1).",
        f"- Confidence levels: {', '.join(f'{level:.0%}' for level in _normalize_confidence_levels(confidence_levels))}",
        f"- Horizon used: {horizon_periods} quarterly periods.",
        "- Input series: SPY, AGG, Cambridge Associates unsmoothed, NCREIF unsmoothed, and a weighted portfolio blend.",
        "",
        "## Results",
        *(_table_to_markdown(summary)),
        "",
        "## Notes",
        "- VaR and CVaR are reported as positive loss numbers alongside the corresponding return quantiles.",
        "- GARCH models use the `arch` package with a constant-mean specification and normal innovations.",
        "- Quarterly public-series returns are built from quarter-end closes to match the project's rebalancing cadence.",
    ]
    config.parametric_report_path.write_text("\n".join(lines), encoding="utf-8")


def materialize_parametric_models(
    config: PipelineConfig,
    logger: logging.Logger,
    *,
    confidence_levels: Sequence[float] = DEFAULT_CONFIDENCE_LEVELS,
    horizon_periods: int = DEFAULT_HORIZON_PERIODS,
) -> dict[str, Path]:
    """Build the full parametric risk table and write parquet plus markdown outputs."""
    series_frames = _analysis_frames(config)
    results: list[pl.DataFrame] = []

    for series_name, frame in series_frames.items():
        logger.info(
            "Fitting parametric models for %s.",
            series_name,
            extra=_log_extra(series_name, "suite"),
        )
        try:
            result = fit_parametric_models(
                frame,
                confidence_levels=confidence_levels,
                horizon_periods=horizon_periods,
            )
        except Exception as exc:  # noqa: BLE001 - one bad series should not abort the pipeline.
            logger.exception(
                "Parametric model suite failed for %s.",
                series_name,
                extra=_log_extra(series_name, "suite"),
            )
            result = pl.DataFrame(
                [
                    _failure_record(
                        _base_record(
                            frame,
                            "suite",
                            "unknown",
                            float(_normalize_confidence_levels(confidence_levels)[0]),
                            horizon_periods,
                        ),
                        str(exc),
                    )
                ]
            )
        results.append(result)

    combined = pl.concat(results, how="vertical_relaxed")
    write_parquet_atomic(combined, config.parametric_models_path)
    _write_report(combined, config, confidence_levels, horizon_periods)

    logger.info(
        "Wrote parametric model parquet to %s and report to %s.",
        config.parametric_models_path,
        config.parametric_report_path,
        extra=_log_extra("ALL", "suite"),
    )
    return {"parquet": config.parametric_models_path, "report": config.parametric_report_path}
