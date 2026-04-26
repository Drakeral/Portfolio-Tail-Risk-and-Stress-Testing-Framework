from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from data.scripts.config import DEFAULT_CONFIG
from data.scripts.io_utils import ensure_directories, setup_logging, write_parquet_atomic

from .backtest import compare_engines
from .config import DEFAULT_REPORTS_DIR, MonteCarloConfig, OutputPaths
from .core import (
    MonteCarloResult,
    result_to_frame,
    run_monte_carlo_cvar,
    write_combined_report,
    write_cvar_report,
)
from .panel import build_quarterly_return_panel

if TYPE_CHECKING:
    import logging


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
        "--engine",
        choices=[
            "gaussian",
            "block_bootstrap",
            "student_t",
            "copula_gaussian",
            "copula_t",
            "copula_clayton",
            "all",
        ],
        default="gaussian",
        help=(
            "Simulation engine. 'all' runs all six engines (three parametric + three"
            " copula) and writes a single consolidated comparison report."
        ),
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=4,
        help="Mean block length in quarters for the block_bootstrap engine (default: 4).",
    )
    parser.add_argument(
        "--use-smoothed-cambridge",
        action="store_true",
        help="Use Cambridge_Associates.parquet instead of the unsmoothed series.",
    )
    parser.add_argument(
        "--panel-output",
        type=Path,
        default=DEFAULT_REPORTS_DIR / "quarterly_return_panel.parquet",
        help="Output parquet path for the aligned quarterly return panel.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help=(
            "Output parquet path for CVaR metrics. "
            "Defaults to cvar_summary_{engine}.parquet in the reports directory."
        ),
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help=(
            "Output markdown path for a human-readable summary. "
            "Defaults to cvar_report_{engine}.md in the reports directory."
        ),
    )
    return parser.parse_args()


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

    summary_frame = result_to_frame(result)
    write_parquet_atomic(summary_frame, outputs.summary)
    write_cvar_report(
        outputs.report,
        result,
        panel,
        use_unsmoothed_cambridge=use_unsmoothed_cambridge,
    )

    logger.info(
        "Monte Carlo CVaR complete (VaR=%.6f, CVaR=%.6f, sims=%s, horizon_q=%s).",
        result.var,
        result.cvar,
        result.n_simulations,
        result.horizon_quarters,
        extra=_log_extra("cvar"),
    )
    return result


def run_all_engines_pipeline(
    config: MonteCarloConfig,
    *,
    report_path: Path,
    use_unsmoothed_cambridge: bool,
    logger: logging.Logger,
) -> None:
    """Run all three engines, backtest each, and write a single combined report."""
    panel = build_quarterly_return_panel(
        DEFAULT_CONFIG.final_dir,
        use_unsmoothed_cambridge=use_unsmoothed_cambridge,
    )
    write_parquet_atomic(panel, DEFAULT_REPORTS_DIR / "quarterly_return_panel.parquet")

    all_engines = [
        "gaussian",
        "student_t",
        "block_bootstrap",
        "copula_gaussian",
        "copula_t",
        "copula_clayton",
    ]
    results: dict[str, MonteCarloResult] = {}
    for engine in all_engines:
        eng_config = MonteCarloConfig(
            confidence=config.confidence,
            horizon_quarters=config.horizon_quarters,
            n_simulations=config.n_simulations,
            seed=config.seed,
            engine=engine,
            block_size=config.block_size,
        )
        result, _losses = run_monte_carlo_cvar(panel, eng_config)
        results[engine] = result
        write_parquet_atomic(
            result_to_frame(result),
            DEFAULT_REPORTS_DIR / f"cvar_summary_{engine}.parquet",
        )
        logger.info(
            "Engine %s: VaR=%.6f CVaR=%.6f",
            engine, result.var, result.cvar,
            extra=_log_extra("cvar"),
        )

    backtest_list = compare_engines(
        panel,
        engines=all_engines,
        confidence=config.confidence,
        n_simulations=min(config.n_simulations, 5_000),
        seed=config.seed,
        block_size=config.block_size,
    )
    backtests = {bt.engine: bt for bt in backtest_list}
    logger.info("Backtests complete.", extra=_log_extra("backtest"))

    write_combined_report(
        report_path,
        results,
        panel,
        backtests=backtests,
        use_unsmoothed_cambridge=use_unsmoothed_cambridge,
    )
    logger.info("Combined report written to %s.", report_path, extra=_log_extra("report"))


def main() -> int:
    args = _parse_args()
    ensure_directories(DEFAULT_CONFIG)
    logger = setup_logging(DEFAULT_CONFIG.log_path)

    engine = args.engine
    simulation_config = MonteCarloConfig(
        confidence=args.confidence,
        horizon_quarters=args.horizon_quarters,
        n_simulations=args.simulations,
        seed=args.seed,
        engine=engine if engine != "all" else "gaussian",
        block_size=args.block_size,
    )

    if engine == "all":
        run_all_engines_pipeline(
            simulation_config,
            report_path=args.report_output or DEFAULT_REPORTS_DIR / "cvar_report.md",
            use_unsmoothed_cambridge=not args.use_smoothed_cambridge,
            logger=logger,
        )
    else:
        run_pipeline(
            simulation_config,
            outputs=OutputPaths(
                panel=args.panel_output,
                summary=args.summary_output
                or DEFAULT_REPORTS_DIR / f"cvar_summary_{engine}.parquet",
                report=args.report_output or DEFAULT_REPORTS_DIR / f"cvar_report_{engine}.md",
            ),
            use_unsmoothed_cambridge=not args.use_smoothed_cambridge,
            logger=logger,
        )
    return 0
