from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from .config import SimulationInputs
from .engines import simulate_terminal_losses
from .panel import load_aligned_daily_returns, validate_model_inputs

if TYPE_CHECKING:
    from pathlib import Path

    from .config import MonteCarloConfig


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    """Summary risk metrics from a Monte Carlo run."""

    confidence: float
    horizon_quarters: int
    n_simulations: int
    seed: int
    engine: str
    calibration_rows: int
    var: float
    cvar: float
    tail_count: int
    mean_terminal_return: float
    terminal_return_std: float


def _build_inputs(
    panel: pl.DataFrame,
    config: MonteCarloConfig,
    data_dir: Path | None,
) -> SimulationInputs:
    if config.engine == "bootstrap":
        if data_dir is None:
            raise ValueError(
                "data_dir is required when using the bootstrap engine. "
                "Pass the directory containing SPY.parquet and AGG.parquet."
            )
        return SimulationInputs(
            quarterly_panel=panel,
            public_daily_returns=load_aligned_daily_returns(data_dir),
        )
    return SimulationInputs(quarterly_panel=panel)


def run_monte_carlo_cvar(
    panel: pl.DataFrame,
    config: MonteCarloConfig,
    *,
    data_dir: Path | None = None,
) -> tuple[MonteCarloResult, np.ndarray]:
    """Run the Monte Carlo engine and return summary metrics plus simulated losses.

    data_dir: directory containing raw parquet files. Required when config.engine='bootstrap'.
    """
    validate_model_inputs(panel)

    if not (0.0 < config.confidence < 1.0):
        raise ValueError("confidence must be in (0, 1).")
    if config.horizon_quarters <= 0:
        raise ValueError("horizon_quarters must be positive.")
    if config.n_simulations <= 0:
        raise ValueError("n_simulations must be positive.")

    inputs = _build_inputs(panel, config, data_dir)
    terminal_returns, losses = simulate_terminal_losses(inputs, config)
    var = float(np.quantile(losses, config.confidence))
    tail_losses = losses[losses >= var]
    if tail_losses.size == 0:
        raise ValueError(
            "No tail losses found for CVaR estimation; check simulation configuration."
        )

    result = MonteCarloResult(
        confidence=config.confidence,
        horizon_quarters=config.horizon_quarters,
        n_simulations=config.n_simulations,
        seed=config.seed,
        engine=config.engine,
        calibration_rows=panel.height,
        var=var,
        cvar=float(tail_losses.mean()),
        tail_count=int(tail_losses.size),
        mean_terminal_return=float(terminal_returns.mean()),
        terminal_return_std=float(terminal_returns.std(ddof=1)),
    )
    return result, losses


def result_to_frame(result: MonteCarloResult) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "as_of_utc": [datetime.now(UTC).replace(microsecond=0).isoformat()],
            "confidence": [result.confidence],
            "horizon_quarters": [result.horizon_quarters],
            "n_simulations": [result.n_simulations],
            "seed": [result.seed],
            "engine": [result.engine],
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
        f"- Engine: {result.engine}",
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
