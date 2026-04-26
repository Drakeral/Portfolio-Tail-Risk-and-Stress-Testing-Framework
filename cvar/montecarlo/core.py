from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from .config import ASSET_COLUMNS, DEFAULT_WEIGHTS, SimulationInputs
from .engines import simulate_terminal_losses
from .panel import validate_model_inputs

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
    # Per-asset risk decomposition (Euler allocation, linear approximation).
    # marginal_cvar[i] = -E[sum_q r_{i,q} | loss > VaR]
    # component_cvar[i] = w_i * marginal_cvar[i]; sum == cvar (approx).
    marginal_cvar: tuple[float, ...]
    component_cvar: tuple[float, ...]
    # Degrees of freedom fitted by the student_t engine; None for other engines.
    fitted_df: float | None


def _compute_risk_decomposition(
    scenarios: np.ndarray,
    losses: np.ndarray,
    var: float,
    weights: np.ndarray,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Marginal and component CVaR via conditional expectation over tail scenarios.

    Uses a linear approximation: asset contribution ≈ w_i * sum_q r_{i,q}.
    Components sum to portfolio CVaR under this approximation (Euler's theorem).
    """
    tail = scenarios[losses >= var]  # (n_tail, horizon_q, n_assets)
    horizon_returns = tail.sum(axis=1)  # (n_tail, n_assets) — sum across quarters
    marginal = tuple(-float(v) for v in horizon_returns.mean(axis=0))
    component = tuple(float(w * m) for w, m in zip(weights, marginal, strict=False))
    return marginal, component


def run_monte_carlo_cvar(
    panel: pl.DataFrame,
    config: MonteCarloConfig,
) -> tuple[MonteCarloResult, np.ndarray]:
    """Run the Monte Carlo engine and return summary metrics plus simulated losses."""
    validate_model_inputs(panel)

    if not (0.0 < config.confidence < 1.0):
        raise ValueError("confidence must be in (0, 1).")
    if config.horizon_quarters <= 0:
        raise ValueError("horizon_quarters must be positive.")
    if config.n_simulations <= 0:
        raise ValueError("n_simulations must be positive.")

    inputs = SimulationInputs(quarterly_panel=panel)
    terminal_returns, losses, scenarios, fitted_df = simulate_terminal_losses(inputs, config)

    var = float(np.quantile(losses, config.confidence))
    tail_losses = losses[losses >= var]
    if tail_losses.size == 0:
        raise ValueError(
            "No tail losses found for CVaR estimation; check simulation configuration."
        )

    weights = np.asarray([DEFAULT_WEIGHTS[col] for col in ASSET_COLUMNS], dtype=np.float64)
    marginal_cvar, component_cvar = _compute_risk_decomposition(scenarios, losses, var, weights)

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
        marginal_cvar=marginal_cvar,
        component_cvar=component_cvar,
        fitted_df=fitted_df,
    )
    return result, losses


def result_to_frame(result: MonteCarloResult) -> pl.DataFrame:
    row: dict = {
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
        "fitted_df": [result.fitted_df],
    }
    for col, mc, cc in zip(  # noqa: B905
        ASSET_COLUMNS, result.marginal_cvar, result.component_cvar
    ):
        row[f"marginal_cvar_{col}"] = [mc]
        row[f"component_cvar_{col}"] = [cc]
    return pl.DataFrame(row)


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
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| Engine | {result.engine} |",
        f"| Confidence level | {result.confidence:.2%} |",
        f"| Horizon | {result.horizon_quarters} quarters |",
        f"| Simulations | {result.n_simulations:,} |",
        f"| Seed | {result.seed} |",
        f"| Cambridge series | {cambridge_mode} |",
        "| Portfolio weights | SPY=40%, AGG=20%, CAI=25%, NCREIF=15% |",
        "| Expected returns (p.a.) | SPY=6.0%, AGG=4.5%, CAI=9.5%, NCREIF=7.0% |",
        "| Drift | Assignment-specified μ; covariance from historical data |",
        "",
        "## Calibration Panel",
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| Rows used | {result.calibration_rows} |",
        f"| Date range | {start_date} to {end_date} |",
        f"| Columns | {', '.join(panel.columns)} |",
        *([
            "| AGG proxy | VBMFX (Vanguard Total Bond Market Index Fund) used for "
            f"{start_date} to 2003-09-30 — AGG ETF inception was Sep 2003; "
            "VBMFX tracks the same Bloomberg Barclays US Aggregate Index |",
        ] if str(start_date) < "2003-10-01" else []),
        "",
        "## Risk Metrics",
        "",
        "| Metric | Value |",
        "|--------|------:|",
        f"| VaR (95%) | {result.var:.4%} |",
        f"| CVaR (95%) | {result.cvar:.4%} |",
        f"| Tail scenarios | {result.tail_count:,} |",
        f"| Mean terminal return | {result.mean_terminal_return:.4%} |",
        f"| Terminal return std | {result.terminal_return_std:.4%} |",
    ]

    if result.fitted_df is not None:
        lines.append(f"| Fitted degrees of freedom | {result.fitted_df:.2f} |")

    display_name = {"CAMBRIDGE_ASSOCIATES": "CAI"}
    weights = {col: DEFAULT_WEIGHTS[col] for col in ASSET_COLUMNS}
    total_component = sum(result.component_cvar)
    lines += [
        "",
        "## Risk Decomposition (Component CVaR, linear approximation)",
        "",
        "| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |",
        "|-------|-------:|-------------:|---------------:|-----------:|",
    ]
    for col, mc, cc in zip(  # noqa: B905
        ASSET_COLUMNS, result.marginal_cvar, result.component_cvar
    ):
        pct = cc / total_component * 100 if total_component else 0.0
        label = display_name.get(col, col)
        lines.append(f"| {label} | {weights[col]:.0%} | {mc:.4%} | {cc:.4%} | {pct:.1f}% |")
    lines += [
        f"| **TOTAL** | **100%** | | **{total_component:.4%}** | **100.0%** |",
        "",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
