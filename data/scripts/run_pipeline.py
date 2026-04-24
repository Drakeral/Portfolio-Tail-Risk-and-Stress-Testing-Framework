from __future__ import annotations

import argparse
from dataclasses import replace
from importlib import import_module
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import polars as pl

from clean import clean_ticker
from config import DEFAULT_CONFIG, PipelineConfig
from download import download_raw_ticker
from finalize import materialize_final_datasets
from io_utils import ensure_directories, setup_logging, write_parquet_atomic
from report import write_validation_report
from validate import (
    apply_issue_counts_to_summary,
    empty_issues_frame,
    empty_summary_frame,
    validate_cross_ticker_schema,
    validate_ticker,
)

if TYPE_CHECKING:
    import logging


def _materialize_cambridge_unsmoothing(
    config: PipelineConfig,
    logger: logging.Logger,
) -> dict[str, Path]:
    try:
        module = import_module("data.smooth")
    except ModuleNotFoundError:
        project_root = Path(__file__).resolve().parents[2]
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        module = import_module("data.smooth")

    return module.materialize_cambridge_unsmoothing(config, logger)

def _materialize_ncreif_unsmoothing(
    config: PipelineConfig,
    logger: logging.Logger,
) -> dict[str, Path]:
    """Materialize NCREIF unsmoothed returns using FGW method."""
    try:
        module = import_module("data.smooth")
    except ModuleNotFoundError:
        project_root = Path(__file__).resolve().parents[2]
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        module = import_module("data.smooth")

    return module.materialize_ncreif_unsmoothing(config, logger)

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the daily yfinance Polars pipeline.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and rebuild of raw and clean outputs.",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        help="Optional ticker override, e.g. --tickers SPY AGG.",
    )
    parser.add_argument(
        "--start",
        help="Optional inclusive start date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--end",
        help="Optional exclusive end date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--auto-adjust",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Toggle yfinance OHLC auto-adjustment. Use --auto-adjust for adjusted OHLC "
            "prices or --no-auto-adjust for raw OHLC plus vendor Adj Close."
        ),
    )
    return parser.parse_args()


def _build_config(args: argparse.Namespace) -> PipelineConfig:
    tickers = DEFAULT_CONFIG.tickers
    if args.tickers:
        tickers = tuple(dict.fromkeys(ticker.upper() for ticker in args.tickers))
    auto_adjust = DEFAULT_CONFIG.auto_adjust if args.auto_adjust is None else args.auto_adjust
    return replace(
        DEFAULT_CONFIG,
        tickers=tickers,
        start_date=args.start or DEFAULT_CONFIG.start_date,
        end_date=args.end or DEFAULT_CONFIG.end_date,
        auto_adjust=auto_adjust,
        force_redownload=DEFAULT_CONFIG.force_redownload or args.force,
    )


def _concat_frames(frames: list[pl.DataFrame], empty_frame: pl.DataFrame) -> pl.DataFrame:
    usable_frames = [frame for frame in frames if not frame.is_empty()]
    if not usable_frames:
        return empty_frame
    return pl.concat(usable_frames, how="vertical_relaxed")


def main() -> int:
    args = _parse_args()
    config = _build_config(args)
    ensure_directories(config)
    logger = setup_logging(config.log_path)
    logger.info(
        "Starting daily data pipeline for %s.",
        ", ".join(config.tickers),
        extra={"stage": "orchestrate", "ticker": "ALL"},
    )

    clean_frames: dict[str, pl.DataFrame] = {}
    issue_frames: list[pl.DataFrame] = []
    summary_frames: list[pl.DataFrame] = []

    for ticker in config.tickers:
        download_raw_ticker(
            ticker=ticker,
            config=config,
            logger=logger,
            force=args.force or config.force_redownload,
        )
        clean_df, metrics = clean_ticker(
            ticker=ticker,
            config=config,
            logger=logger,
            force=args.force or config.force_redownload,
        )
        ticker_issues, ticker_summary = validate_ticker(clean_df, metrics, config)
        clean_frames[ticker] = clean_df
        issue_frames.append(ticker_issues)
        summary_frames.append(ticker_summary)

    cross_schema_issues = validate_cross_ticker_schema(clean_frames, config)
    issue_frames.append(cross_schema_issues)

    all_issues = _concat_frames(issue_frames, empty_issues_frame()).sort(
        by=["ticker", "severity", "date", "issue_type"],
        descending=[False, False, False, False],
        nulls_last=True,
    )
    initial_summary = _concat_frames(summary_frames, empty_summary_frame()).sort("ticker")
    final_summary = apply_issue_counts_to_summary(initial_summary, all_issues)

    write_parquet_atomic(all_issues, config.issues_path)
    write_parquet_atomic(final_summary, config.validation_summary_path)
    write_validation_report(final_summary, all_issues, config.validation_report_path, config)
    materialize_final_datasets(config, logger)
    _materialize_cambridge_unsmoothing(config, logger)
    _materialize_ncreif_unsmoothing(config, logger)

    logger.info(
        (
            "Pipeline complete. Wrote %s, %s, %s, final datasets under %s, "
            "and unsmoothed private assets (Cambridge PE + NCREIF) under %s."
        ),
        config.issues_path,
        config.validation_summary_path,
        config.validation_report_path,
        config.final_dir,
        config.smooth_dir,
        extra={"stage": "orchestrate", "ticker": "ALL"},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
