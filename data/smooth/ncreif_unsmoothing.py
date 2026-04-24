from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")

from matplotlib import dates as mdates
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import polars as pl

from data.scripts.io_utils import read_parquet, write_parquet_atomic

if TYPE_CHECKING:
    from pathlib import Path

    from data.scripts.config import PipelineConfig


NCREIF_REPORTED_FILENAME = "NCREIF.parquet"
FGW_METHOD_NAME = "Fisher-Geltner-Webb"
PERCENT_DECIMALS = 2
QUARTERLY_ANNUALIZATION_FACTOR = math.sqrt(4.0)
MIN_AUTOCORRELATION_OBSERVATIONS = 2
REPORT_COLUMNS = (
    "date",
    "ticker",
    "asset_name",
    "year",
    "quarter",
    "quarter_label",
    "reported_return_pct",
    "reported_return_decimal",
    "reported_return_lag1",
    "unsmoothed_return_pct",
    "unsmoothed_return_decimal",
    "alpha_hat",
    "intercept_hat",
    "method",
    "source_file",
    "data_origin",
    "period_context",
)


@dataclass(frozen=True, slots=True)
class _UnsmoothingResult:
    frame: pl.DataFrame
    alpha_hat: float
    intercept_hat: float
    annualized_vol_before: float
    annualized_vol_after: float
    quarterly_vol_before: float
    quarterly_vol_after: float
    vol_ratio: float
    lag1_autocorrelation_before: float
    lag1_autocorrelation_after: float


def _log_extra(ticker: str) -> dict[str, str]:
    return {"stage": "smooth", "ticker": ticker}


def _dataframe_to_markdown_table(df: pl.DataFrame) -> list[str]:
    if df.is_empty():
        return ["_No rows._"]

    header = "| " + " | ".join(df.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows = [
        "| " + " | ".join(str(value).replace("\n", " ") for value in row) + " |"
        for row in df.iter_rows()
    ]
    return [header, separator, *rows]


def _validate_reported_ncreif_frame(frame: pl.DataFrame) -> None:
    required_columns = {
        "date",
        "ticker",
        "asset_name",
        "year",
        "quarter",
        "quarter_label",
        "return_pct",
        "return_decimal",
        "data_origin",
        "period_context",
    }
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        message = f"NCREIF final parquet is missing required columns: {missing_columns}."
        raise ValueError(message)
    if frame.is_empty():
        raise ValueError("NCREIF final parquet is empty.")


def _lag1_autocorrelation(values: np.ndarray) -> float:
    if values.size < MIN_AUTOCORRELATION_OBSERVATIONS:
        raise ValueError("Lag-1 autocorrelation requires at least two observations.")
    return float(np.corrcoef(values[1:], values[:-1])[0, 1])


def _annualized_volatility(values: np.ndarray) -> float:
    return float(values.std(ddof=1) * QUARTERLY_ANNUALIZATION_FACTOR)


def _estimate_unsmoothed_frame(reported_frame: pl.DataFrame) -> _UnsmoothingResult:
    base_frame = (
        reported_frame.select(
            "date",
            "ticker",
            "asset_name",
            "year",
            "quarter",
            "quarter_label",
            pl.col("return_pct").alias("reported_return_pct"),
            pl.col("return_decimal").alias("reported_return_decimal"),
            "data_origin",
            "period_context",
        )
        .sort("date")
        .with_columns(pl.col("reported_return_decimal").shift(1).alias("reported_return_lag1"))
        .drop_nulls("reported_return_lag1")
    )

    reported_returns = base_frame.get_column("reported_return_decimal").to_numpy()
    lagged_returns = base_frame.get_column("reported_return_lag1").to_numpy()
    design_matrix = np.column_stack([np.ones_like(lagged_returns), lagged_returns])
    intercept_hat, alpha_hat = np.linalg.lstsq(
        design_matrix,
        reported_returns,
        rcond=None,
    )[0]
    denominator = 1.0 - alpha_hat
    if np.isclose(denominator, 0.0):
        raise ValueError(
            "FGW unsmoothing is undefined because 1 - alpha_hat is too close to zero."
        )

    unsmoothed_returns = (reported_returns - alpha_hat * lagged_returns) / denominator
    quarterly_vol_before = float(reported_returns.std(ddof=1))
    quarterly_vol_after = float(unsmoothed_returns.std(ddof=1))
    annualized_vol_before = _annualized_volatility(reported_returns)
    annualized_vol_after = _annualized_volatility(unsmoothed_returns)

    result_frame = (
        base_frame.with_columns(
            (pl.col("reported_return_decimal") * 100.0).alias("reported_return_pct"),
            pl.Series("unsmoothed_return_decimal", unsmoothed_returns),
        )
        .with_columns(
            (pl.col("unsmoothed_return_decimal") * 100.0).alias("unsmoothed_return_pct"),
            pl.lit(alpha_hat).alias("alpha_hat"),
            pl.lit(intercept_hat).alias("intercept_hat"),
            pl.lit(FGW_METHOD_NAME).alias("method"),
            pl.lit(NCREIF_REPORTED_FILENAME).alias("source_file"),
        )
        .select(*REPORT_COLUMNS)
    )

    return _UnsmoothingResult(
        frame=result_frame,
        alpha_hat=float(alpha_hat),
        intercept_hat=float(intercept_hat),
        annualized_vol_before=annualized_vol_before,
        annualized_vol_after=annualized_vol_after,
        quarterly_vol_before=quarterly_vol_before,
        quarterly_vol_after=quarterly_vol_after,
        vol_ratio=annualized_vol_after / annualized_vol_before,
        lag1_autocorrelation_before=_lag1_autocorrelation(reported_returns),
        lag1_autocorrelation_after=_lag1_autocorrelation(unsmoothed_returns),
    )


def _style_axes_for_percent(axis: plt.Axes, *, x_axis: bool = False) -> None:
    formatter = PercentFormatter(xmax=1.0, decimals=PERCENT_DECIMALS)
    if x_axis:
        axis.xaxis.set_major_formatter(formatter)
        return
    axis.yaxis.set_major_formatter(formatter)


def _style_date_axis(axis: plt.Axes) -> None:
    axis.xaxis.set_major_locator(mdates.YearLocator(base=2))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")


def _write_return_comparison_figure(frame: pl.DataFrame, output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(12, 5))
    axis.plot(
        frame.get_column("date").to_list(),
        frame.get_column("reported_return_decimal").to_numpy(),
        label="Reported / smoothed",
        linewidth=2.0,
        color="#1f77b4",
    )
    axis.plot(
        frame.get_column("date").to_list(),
        frame.get_column("unsmoothed_return_decimal").to_numpy(),
        label="FGW unsmoothed",
        linewidth=2.0,
        color="#d62728",
    )
    axis.axhline(0.0, linestyle="--", linewidth=1.0, color="#5b5b5b")
    axis.set_title("NCREIF Property Index Quarterly Returns")
    axis.set_xlabel("Quarter")
    axis.set_ylabel("Quarterly return")
    _style_axes_for_percent(axis)
    _style_date_axis(axis)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write_growth_of_one_figure(frame: pl.DataFrame, output_path: Path) -> None:
    plot_frame = frame.with_columns(
        (1.0 + pl.col("reported_return_decimal")).cum_prod().alias("reported_growth"),
        (1.0 + pl.col("unsmoothed_return_decimal")).cum_prod().alias("unsmoothed_growth"),
    )
    fig, axis = plt.subplots(figsize=(12, 5))
    axis.plot(
        plot_frame.get_column("date").to_list(),
        plot_frame.get_column("reported_growth").to_numpy(),
        label="Reported / smoothed",
        linewidth=2.0,
        color="#1f77b4",
    )
    axis.plot(
        plot_frame.get_column("date").to_list(),
        plot_frame.get_column("unsmoothed_growth").to_numpy(),
        label="FGW unsmoothed",
        linewidth=2.0,
        color="#d62728",
    )
    axis.set_title("Growth of $1 on the Aligned NCREIF Sample")
    axis.set_xlabel("Quarter")
    axis.set_ylabel("Cumulative wealth")
    _style_date_axis(axis)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write_distribution_figure(frame: pl.DataFrame, output_path: Path) -> None:
    reported = frame.get_column("reported_return_decimal").to_numpy()
    unsmoothed = frame.get_column("unsmoothed_return_decimal").to_numpy()
    bins = np.histogram_bin_edges(np.concatenate([reported, unsmoothed]), bins=20)

    fig, axis = plt.subplots(figsize=(10, 5))
    axis.hist(reported, bins=bins, density=True, alpha=0.65, label="Reported / smoothed")
    axis.hist(unsmoothed, bins=bins, density=True, alpha=0.65, label="FGW unsmoothed")
    axis.set_title("NCREIF Return Distribution Before and After FGW Unsmoothing")
    axis.set_xlabel("Quarterly return")
    axis.set_ylabel("Density")
    _style_axes_for_percent(axis, x_axis=True)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _metrics_table(result: _UnsmoothingResult) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "metric": [
                "method",
                "aligned_sample_rows",
                "alpha_hat",
                "intercept_hat",
                "quarterly_vol_before",
                "quarterly_vol_after",
                "annualised_vol_before",
                "annualised_vol_after",
                "vol_ratio_after_to_before",
                "lag1_autocorrelation_before",
                "lag1_autocorrelation_after",
            ],
            "value": [
                FGW_METHOD_NAME,
                str(result.frame.height),
                f"{result.alpha_hat:.12f}",
                f"{result.intercept_hat:.12f}",
                f"{result.quarterly_vol_before:.6%}",
                f"{result.quarterly_vol_after:.6%}",
                f"{result.annualized_vol_before:.6%}",
                f"{result.annualized_vol_after:.6%}",
                f"{result.vol_ratio:.6f}x",
                f"{result.lag1_autocorrelation_before:.6f}",
                f"{result.lag1_autocorrelation_after:.6f}",
            ],
        }
    )


def _figure_link(figure_path: Path, smooth_dir: Path) -> str:
    return str(figure_path.relative_to(smooth_dir))


def _write_unsmoothing_report(
    result: _UnsmoothingResult,
    config: PipelineConfig,
) -> None:
    smooth_dir = config.smooth_dir
    metrics_lines = _dataframe_to_markdown_table(_metrics_table(result))

    report_path = smooth_dir / "ncreif_unsmoothing_report.md"

    report_lines = [
        "# NCREIF FGW Unsmoothing",
        "",
        "## Summary",
        "NCREIF Property Index quarterly return series unsmoothed using "
        "Fisher-Geltner-Webb method.",
        "The aligned sample drops the first quarter because the FGW inversion "
        "requires the prior reported return.",
        "",
        "## Method",
        "Reported returns are modeled as:",
        "",
        "$$r_t^* = \\beta_0 + \\alpha r_{t-1}^* + \\varepsilon_t$$",
        "",
        "The unsmoothed series is then recovered with:",
        "",
        "$$r_t = \\frac{r_t^* - \\alpha r_{t-1}^*}{1 - \\alpha}$$",
        "",
        "## Metrics",
        *metrics_lines,
        "",
        "## Interpretation",
        (
            "NCREIF exhibits strong positive lag-1 autocorrelation (ACF = "
            f"{result.lag1_autocorrelation_before:.4f}), consistent with appraisal smoothing."
        ),
        (
            "FGW unsmoothing reduces that serial dependence (ACF → "
            f"{result.lag1_autocorrelation_after:.4f}) and increases measured volatility."
        ),
        (
            "Annualised volatility rises from "
            f"{result.annualized_vol_before:.2%} to {result.annualized_vol_after:.2%}, "
            f"a {result.vol_ratio:.2f}x increase."
        ),
        "",
        "## Figures",
        "### Quarterly Return Comparison",
        "![Return Comparison](figures/ncreif_return_comparison.png)",
        "",
        "### Growth of $1",
        "![Growth of One](figures/ncreif_growth_of_1.png)",
        "",
        "### Distribution Comparison",
        "![Distribution](figures/ncreif_distribution_comparison.png)",
    ]

    report_path.write_text("\n".join(report_lines))


def materialize_ncreif_unsmoothing(
    config: PipelineConfig,
    logger: logging.Logger | None = None,
) -> dict[str, Path]:
    """
    Materialize NCREIF unsmoothed returns and diagnostics.

    Reads NCREIF.parquet from data/final/, applies FGW unsmoothing,
    and writes NCREIF_unsmoothed.parquet to data/final/.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    logger.info("Materializing NCREIF unsmoothing report...", extra=_log_extra("NCREIF"))

    smooth_dir = config.smooth_dir
    final_dir = config.final_dir
    figures_dir = smooth_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Read reported NCREIF data
    reported_frame = read_parquet(final_dir / NCREIF_REPORTED_FILENAME)
    _validate_reported_ncreif_frame(reported_frame)

    # Estimate unsmoothed returns
    result = _estimate_unsmoothed_frame(reported_frame)

    logger.info(
        "NCREIF unsmoothing complete: alpha=%.6f, vol_ratio=%.2fx",
        result.alpha_hat,
        result.vol_ratio,
        extra=_log_extra("NCREIF"),
    )

    # Write unsmoothed parquet
    output_path = final_dir / "NCREIF_unsmoothed.parquet"
    write_parquet_atomic(result.frame, output_path)
    logger.info("Wrote %s", output_path, extra=_log_extra("NCREIF"))

    # Generate figures
    figure_paths = {}

    return_comparison_path = figures_dir / "ncreif_return_comparison.png"
    _write_return_comparison_figure(result.frame, return_comparison_path)
    figure_paths["return_comparison"] = return_comparison_path

    growth_of_one_path = figures_dir / "ncreif_growth_of_1.png"
    _write_growth_of_one_figure(result.frame, growth_of_one_path)
    figure_paths["growth_of_one"] = growth_of_one_path

    distribution_path = figures_dir / "ncreif_distribution_comparison.png"
    _write_distribution_figure(result.frame, distribution_path)
    figure_paths["distribution"] = distribution_path

    # Write report
    _write_unsmoothing_report(result, config)

    return figure_paths
