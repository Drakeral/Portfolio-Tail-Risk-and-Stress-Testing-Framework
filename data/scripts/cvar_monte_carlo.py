from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

try:
    from config import DEFAULT_CONFIG
    from io_utils import ensure_directories, setup_logging, write_parquet_atomic
except ModuleNotFoundError:
    from data.scripts.config import DEFAULT_CONFIG
    from data.scripts.io_utils import ensure_directories, setup_logging, write_parquet_atomic

if TYPE_CHECKING:
    import logging


ASSET_COLUMNS = (
    "SPY",
    "AGG",
    "CAMBRIDGE_ASSOCIATES",
    "NCREIF",
)
MIN_CALIBRATION_ROWS = 2
DEFAULT_WEIGHTS = {
    "SPY": 0.40,
    "AGG": 0.20,
    "CAMBRIDGE_ASSOCIATES": 0.25,
    "NCREIF": 0.15,
}


@dataclass(frozen=True, slots=True)
class MonteCarloConfig:
    """Simulation controls for Monte Carlo VaR/CVaR."""

    confidence: float = 0.95
    horizon_quarters: int = 12
    n_simulations: int = 50_000
    seed: int = 5211


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    """Summary risk metrics from a Monte Carlo run."""

    confidence: float
    horizon_quarters: int
    n_simulations: int
    seed: int
    calibration_rows: int
    var: float
    cvar: float
    tail_count: int
    mean_terminal_return: float
    terminal_return_std: float


@dataclass(frozen=True, slots=True)
class OutputPaths:
    """Filesystem targets for panel, summary, and markdown report artifacts."""

    panel: Path
    summary: Path
    report: Path


def _log_extra(stage: str) -> dict[str, str]:
    return {"stage": stage, "ticker": "PORTFOLIO"}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run quarterly Monte Carlo VaR/CVaR simulation.")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Tail probability threshold for VaR/CVaR on losses.",
    )
    parser.add_argument(
        "--horizon-quarters",
        type=int,
        default=12,
        help="Simulation horizon in quarters. Default 12 equals 3 years.",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=50_000,
        help="Number of Monte Carlo scenarios.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=5211,
        help="Random seed for deterministic scenario generation.",
    )
    parser.add_argument(
        "--use-smoothed-cambridge",
        action="store_true",
        help="Use Cambridge_Associates.parquet instead of the unsmoothed series.",
    )
    parser.add_argument(
        "--panel-output",
        type=Path,
        default=DEFAULT_CONFIG.reports_dir / "quarterly_return_panel.parquet",
        help="Output parquet path for the aligned quarterly return panel.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=DEFAULT_CONFIG.reports_dir / "cvar_monte_carlo_summary.parquet",
        help="Output parquet path for CVaR metrics.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=DEFAULT_CONFIG.reports_dir / "cvar_monte_carlo_report.md",
        help="Output markdown path for a human-readable summary.",
    )
    return parser.parse_args()


def _weights_vector() -> np.ndarray:
    return np.asarray([DEFAULT_WEIGHTS[column] for column in ASSET_COLUMNS], dtype=np.float64)


def _validate_model_inputs(panel: pl.DataFrame) -> None:
    expected_columns = ("date", *ASSET_COLUMNS)
    missing_columns = [column for column in expected_columns if column not in panel.columns]
    if missing_columns:
        message = f"Quarterly return panel is missing required columns: {missing_columns}."
        raise ValueError(message)

    if panel.is_empty():
        raise ValueError("Quarterly return panel is empty.")

    null_total = int(sum(panel.null_count().row(0)))
    if null_total > 0:
        message = f"Quarterly return panel contains {null_total} null values."
        raise ValueError(message)

    sorted_panel = panel.sort("date")
    if not sorted_panel.get_column("date").equals(panel.get_column("date")):
        raise ValueError("Quarterly return panel dates are not sorted in ascending order.")

    if panel.height < MIN_CALIBRATION_ROWS:
        message = "At least two quarterly observations are required for covariance estimation."
        raise ValueError(message)

    unique_dates = sorted_panel.get_column("date").n_unique()
    if unique_dates != sorted_panel.height:
        raise ValueError("Quarterly return panel contains duplicate dates.")


def _read_public_quarterly_returns(path: Path, ticker: str) -> pl.DataFrame:
    frame = pl.read_parquet(path)
    if "date" not in frame.columns:
        message = f"{path} is missing required 'date' column."
        raise ValueError(message)

    price_column = "adj_close" if "adj_close" in frame.columns else "close"
    if price_column not in frame.columns:
        message = f"{path} must contain either 'adj_close' or 'close'."
        raise ValueError(message)

    quarterly = (
        frame.select(
            pl.col("date").cast(pl.Date).alias("date"),
            pl.col(price_column).cast(pl.Float64, strict=False).alias("price"),
        )
        .drop_nulls(["date", "price"])
        .sort("date")
        .with_columns(
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.quarter().alias("quarter"),
        )
        .group_by("year", "quarter", maintain_order=True)
        .agg(
            pl.col("date").sort().last().alias("date"),
            pl.col("price").sort_by("date").last().alias("quarter_end_price"),
        )
        .sort("date")
        .with_columns(
            (pl.col("quarter_end_price") / pl.col("quarter_end_price").shift(1) - 1.0).alias(
                ticker
            )
        )
        .drop_nulls([ticker])
        .select("date", ticker)
    )
    if quarterly.is_empty():
        message = f"No quarterly returns could be derived from {path}."
        raise ValueError(message)
    return quarterly


def _read_private_quarterly_returns(path: Path, ticker: str) -> pl.DataFrame:
    frame = pl.read_parquet(path)
    required = {"date", "return_decimal"}
    missing = sorted(required - set(frame.columns))
    if missing:
        message = f"{path} is missing required columns: {missing}."
        raise ValueError(message)

    quarterly = frame.select(
        pl.col("date").cast(pl.Date).alias("date"),
        pl.col("return_decimal").cast(pl.Float64, strict=False).alias(ticker),
    ).drop_nulls(["date", ticker])
    if quarterly.is_empty():
        message = f"No private quarterly returns found in {path}."
        raise ValueError(message)
    return quarterly


def build_quarterly_return_panel(
    final_dir: Path,
    *,
    use_unsmoothed_cambridge: bool = True,
) -> pl.DataFrame:
    cambridge_file = (
        "Cambridge_Associates_unsmoothed.parquet"
        if use_unsmoothed_cambridge
        else "Cambridge_Associates.parquet"
    )

    paths = {
        "SPY": final_dir / "SPY.parquet",
        "AGG": final_dir / "AGG.parquet",
        "CAMBRIDGE_ASSOCIATES": final_dir / cambridge_file,
        "NCREIF": final_dir / "NCREIF.parquet",
    }
    missing_files = [str(path) for path in paths.values() if not path.exists()]
    if missing_files:
        message = f"Final dataset files are missing: {missing_files}."
        raise FileNotFoundError(message)

    panel = _read_public_quarterly_returns(paths["SPY"], "SPY")
    panel = panel.join(_read_public_quarterly_returns(paths["AGG"], "AGG"), on="date", how="inner")
    panel = panel.join(
        _read_private_quarterly_returns(paths["CAMBRIDGE_ASSOCIATES"], "CAMBRIDGE_ASSOCIATES"),
        on="date",
        how="inner",
    )
    panel = panel.join(
        _read_private_quarterly_returns(paths["NCREIF"], "NCREIF"),
        on="date",
        how="inner",
    ).sort("date")

    _validate_model_inputs(panel)
    return panel


def run_monte_carlo_cvar(
    panel: pl.DataFrame,
    config: MonteCarloConfig,
) -> tuple[MonteCarloResult, np.ndarray]:
    _validate_model_inputs(panel)

    if not (0.0 < config.confidence < 1.0):
        raise ValueError("confidence must be in (0, 1).")
    if config.horizon_quarters <= 0:
        raise ValueError("horizon_quarters must be positive.")
    if config.n_simulations <= 0:
        raise ValueError("n_simulations must be positive.")

    calibration = panel.select(*ASSET_COLUMNS).to_numpy()
    mu = calibration.mean(axis=0)
    cov = np.cov(calibration, rowvar=False, ddof=1)

    rng = np.random.default_rng(config.seed)
    scenarios = rng.multivariate_normal(
        mean=mu,
        cov=cov,
        size=(config.n_simulations, config.horizon_quarters),
        check_valid="warn",
    )

    weights = _weights_vector()
    quarterly_portfolio_returns = np.tensordot(scenarios, weights, axes=([2], [0]))
    terminal_wealth = np.prod(1.0 + quarterly_portfolio_returns, axis=1)
    terminal_returns = terminal_wealth - 1.0
    losses = -terminal_returns

    var = float(np.quantile(losses, config.confidence))
    tail_losses = losses[losses >= var]
    if tail_losses.size == 0:
        message = "No tail losses found for CVaR estimation; check simulation configuration."
        raise ValueError(message)
    cvar = float(tail_losses.mean())

    result = MonteCarloResult(
        confidence=config.confidence,
        horizon_quarters=config.horizon_quarters,
        n_simulations=config.n_simulations,
        seed=config.seed,
        calibration_rows=panel.height,
        var=var,
        cvar=cvar,
        tail_count=int(tail_losses.size),
        mean_terminal_return=float(terminal_returns.mean()),
        terminal_return_std=float(terminal_returns.std(ddof=1)),
    )
    return result, losses


def _result_to_frame(result: MonteCarloResult) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "as_of_utc": [datetime.now(UTC).replace(microsecond=0).isoformat()],
            "confidence": [result.confidence],
            "horizon_quarters": [result.horizon_quarters],
            "n_simulations": [result.n_simulations],
            "seed": [result.seed],
            "calibration_rows": [result.calibration_rows],
            "var_loss": [result.var],
            "cvar_loss": [result.cvar],
            "tail_count": [result.tail_count],
            "mean_terminal_return": [result.mean_terminal_return],
            "terminal_return_std": [result.terminal_return_std],
        }
    )


def write_cvar_report(
    report_path: Path,
    result: MonteCarloResult,
    panel: pl.DataFrame,
    *,
    use_unsmoothed_cambridge: bool,
) -> None:
    start_date = panel.get_column("date").min()
    end_date = panel.get_column("date").max()
    cambridge_mode = "unsmoothed" if use_unsmoothed_cambridge else "smoothed"

    lines = [
        "# Monte Carlo CVaR Report",
        "",
        "## Configuration",
        f"- Confidence level: {result.confidence:.2%}",
        f"- Horizon: {result.horizon_quarters} quarters",
        f"- Simulations: {result.n_simulations}",
        f"- Seed: {result.seed}",
        f"- Cambridge series mode: {cambridge_mode}",
        "- Portfolio weights: SPY=40%, AGG=20%, CAMBRIDGE_ASSOCIATES=25%, NCREIF=15%",
        "",
        "## Calibration Panel",
        f"- Rows used: {result.calibration_rows}",
        f"- Date range: {start_date} to {end_date}",
        f"- Columns: {', '.join(panel.columns)}",
        "",
        "## Risk Metrics (loss convention)",
        f"- VaR: {result.var:.6%}",
        f"- CVaR: {result.cvar:.6%}",
        f"- Tail count: {result.tail_count}",
        f"- Mean terminal return: {result.mean_terminal_return:.6%}",
        f"- Terminal return standard deviation: {result.terminal_return_std:.6%}",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(
    config: MonteCarloConfig,
    *,
    outputs: OutputPaths,
    use_unsmoothed_cambridge: bool,
    logger: logging.Logger,
) -> MonteCarloResult:
    panel = build_quarterly_return_panel(
        DEFAULT_CONFIG.final_dir,
        use_unsmoothed_cambridge=use_unsmoothed_cambridge,
    )
    write_parquet_atomic(panel, outputs.panel)

    result, _losses = run_monte_carlo_cvar(panel, config)
    summary_frame = _result_to_frame(result)
    write_parquet_atomic(summary_frame, outputs.summary)
    write_cvar_report(
        outputs.report,
        result,
        panel,
        use_unsmoothed_cambridge=use_unsmoothed_cambridge,
    )

    logger.info(
        (
            "Monte Carlo CVaR complete (VaR=%.6f, CVaR=%.6f, sims=%s, horizon_q=%s)."
        ),
        result.var,
        result.cvar,
        result.n_simulations,
        result.horizon_quarters,
        extra=_log_extra("cvar"),
    )
    return result


def main() -> int:
    args = _parse_args()
    ensure_directories(DEFAULT_CONFIG)
    logger = setup_logging(DEFAULT_CONFIG.log_path)

    simulation_config = MonteCarloConfig(
        confidence=args.confidence,
        horizon_quarters=args.horizon_quarters,
        n_simulations=args.simulations,
        seed=args.seed,
    )
    run_pipeline(
        simulation_config,
        outputs=OutputPaths(
            panel=args.panel_output,
            summary=args.summary_output,
            report=args.report_output,
        ),
        use_unsmoothed_cambridge=not args.use_smoothed_cambridge,
        logger=logger,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
