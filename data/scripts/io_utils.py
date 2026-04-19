from __future__ import annotations

from datetime import UTC, datetime
import logging
from pathlib import Path
import re
import tempfile
import time
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from config import PipelineConfig


class UTCFormatter(logging.Formatter):
    """Logging formatter that emits UTC timestamps."""

    converter = time.gmtime


class ContextFilter(logging.Filter):
    """Ensure expected logging context keys are always present."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Populate missing contextual fields used by the log formatter."""
        if not hasattr(record, "ticker"):
            record.ticker = "-"
        if not hasattr(record, "stage"):
            record.stage = "-"
        return True


def ensure_directories(config: PipelineConfig) -> None:
    for directory in (
        config.data_root,
        config.yfinance_dir,
        config.raw_dir,
        config.clean_dir,
        config.reports_dir,
        config.logs_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def utc_now() -> datetime:
    return datetime.now(UTC)


def setup_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("yfinance_pipeline")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = UTCFormatter(
        "%(asctime)sZ | %(levelname)s | %(name)s | %(stage)s | %(ticker)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    context_filter = ContextFilter()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(context_filter)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(context_filter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.addFilter(context_filter)
    return logger


def read_parquet(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            suffix=".parquet",
            prefix=f".{path.stem}_",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
        df.write_parquet(tmp_path)
        tmp_path.replace(path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def snake_case(name: str) -> str:
    value = name.strip()
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    value = value.replace(".", "_").replace("-", "_")
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"[^0-9A-Za-z_]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_").lower()


def normalize_issue_value(expr: pl.Expr) -> pl.Expr:
    return (
        pl.when(expr.is_null())
        .then(pl.lit(None, dtype=pl.String))
        .otherwise(expr.cast(pl.String))
        .alias("value")
    )
