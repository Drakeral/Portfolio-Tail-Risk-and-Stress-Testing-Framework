from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from importlib import import_module
import logging
import sys
from typing import TYPE_CHECKING

import polars as pl

try:
    from io_utils import ensure_directories, read_parquet, setup_logging, write_parquet_atomic

    from config import DEFAULT_CONFIG, PROJECT_ROOT, PipelineConfig
except ModuleNotFoundError:
    from data.scripts.config import DEFAULT_CONFIG, PROJECT_ROOT, PipelineConfig
    from data.scripts.io_utils import (
        ensure_directories,
        read_parquet,
        setup_logging,
        write_parquet_atomic,
    )

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path
    from types import ModuleType


PUBLIC_ASSETS = ("SPY", "AGG")
PUBLIC_FINAL_COLUMNS = tuple(DEFAULT_CONFIG.expected_clean_dtypes)
PRIVATE_REQUIRED_EXPORTS = (
    "ASSET_NAME",
    "DATA_ORIGIN",
    "PERIOD_CONTEXTS",
    "RAW_RETURNS_PCT",
    "SERIES_NAME",
    "START_YEAR",
    "TICKER",
)
PRIVATE_FINAL_COLUMNS = (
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
)
QUARTER_END_BY_NUMBER = {
    1: (3, 31),
    2: (6, 30),
    3: (9, 30),
    4: (12, 31),
}


@dataclass(frozen=True, slots=True)
class PrivateAssetSpec:
    """Import and output metadata for a private-market series."""

    series_name: str
    module_name: str
    output_stem: str


@dataclass(frozen=True, slots=True)
class _PrivateModulePayload:
    series_name: str
    ticker: str
    asset_name: str
    start_year: int
    raw_returns_pct: tuple[float, ...]
    period_contexts: dict[int, str]
    data_origin: str


PRIVATE_ASSET_SPECS = (
    PrivateAssetSpec(
        series_name="NCREIF",
        module_name="data.given.NCREIF",
        output_stem="NCREIF",
    ),
    PrivateAssetSpec(
        series_name="Cambridge Associates US Private Equity Index",
        module_name="data.given.Cambridge_Associates",
        output_stem="Cambridge_Associates",
    ),
)


def _quarter_end_date(year: int, quarter: int) -> date:
    month, day = QUARTER_END_BY_NUMBER[quarter]
    return date(year, month, day)


def _log_extra(ticker: str) -> dict[str, str]:
    return {"stage": "finalize", "ticker": ticker}


def _optional_public_column_expr(frame: pl.DataFrame, column: str, dtype: pl.DataType) -> pl.Expr:
    if column in frame.columns:
        return pl.col(column).cast(dtype, strict=False).alias(column)
    return pl.lit(None, dtype=dtype).alias(column)


def _validate_public_asset_frame(frame: pl.DataFrame, ticker: str) -> None:
    if frame.is_empty():
        message = f"{ticker} final dataset is empty."
        raise ValueError(message)

    duplicated = frame.group_by("date").len().filter(pl.col("len") > 1)
    if duplicated.height > 0:
        message = f"{ticker} final dataset contains duplicate dates."
        raise ValueError(message)

    ticker_values = (
        frame.select(pl.col("ticker").drop_nulls().unique().sort()).get_column("ticker")
    )
    if ticker_values.to_list() != [ticker]:
        message = (
            f"{ticker} clean parquet contains inconsistent ticker values: "
            f"{ticker_values.to_list()}."
        )
        raise ValueError(message)

    null_dates = frame.select(pl.col("date").is_null().sum()).item()
    if null_dates:
        message = f"{ticker} final dataset contains null dates."
        raise ValueError(message)


def _normalize_public_asset_frame(ticker: str, config: PipelineConfig) -> pl.DataFrame:
    clean_path = config.clean_path(ticker)
    clean_df = read_parquet(clean_path)
    missing_required = [
        column for column in config.required_clean_columns if column not in clean_df.columns
    ]
    if missing_required:
        message = f"{ticker} clean parquet is missing required columns: {missing_required}."
        raise ValueError(message)

    normalized = (
        clean_df.select(
            [
                _optional_public_column_expr(clean_df, column, dtype)
                for column, dtype in config.expected_clean_dtypes.items()
            ]
        )
        .sort("date")
        .select(*PUBLIC_FINAL_COLUMNS)
    )
    _validate_public_asset_frame(normalized, ticker)
    return normalized


def _module_attr(module: ModuleType, attr_name: str) -> object:
    if not hasattr(module, attr_name):
        message = f"{module.__name__} is missing required export {attr_name}."
        raise AttributeError(message)
    return getattr(module, attr_name)


def _coerce_private_returns(
    module: ModuleType,
    raw_returns: Sequence[object],
) -> tuple[float, ...]:
    try:
        return tuple(float(value) for value in raw_returns)
    except (TypeError, ValueError) as exc:
        message = f"{module.__name__} exposes non-numeric return values."
        raise TypeError(message) from exc


def _coerce_period_contexts(
    module: ModuleType,
    raw_period_contexts: Mapping[object, object],
) -> dict[int, str]:
    try:
        return {int(year): str(context) for year, context in raw_period_contexts.items()}
    except (TypeError, ValueError) as exc:
        message = f"{module.__name__} exposes invalid period context keys or values."
        raise TypeError(message) from exc


def _load_private_module_payload(spec: PrivateAssetSpec) -> _PrivateModulePayload:
    module = import_module(spec.module_name)
    for attr_name in PRIVATE_REQUIRED_EXPORTS:
        _module_attr(module, attr_name)

    raw_returns = _coerce_private_returns(module, _module_attr(module, "RAW_RETURNS_PCT"))
    if not raw_returns:
        message = f"{spec.module_name} exposes an empty private-market return series."
        raise ValueError(message)
    if len(raw_returns) % 4 != 0:
        message = f"{spec.module_name} exposes {len(raw_returns)} returns, which is not quarterly."
        raise ValueError(message)

    payload = _PrivateModulePayload(
        series_name=str(_module_attr(module, "SERIES_NAME")),
        ticker=str(_module_attr(module, "TICKER")),
        asset_name=str(_module_attr(module, "ASSET_NAME")),
        start_year=int(_module_attr(module, "START_YEAR")),
        raw_returns_pct=raw_returns,
        period_contexts=_coerce_period_contexts(module, _module_attr(module, "PERIOD_CONTEXTS")),
        data_origin=str(_module_attr(module, "DATA_ORIGIN")),
    )
    if payload.series_name != spec.series_name:
        message = (
            f"{spec.module_name} series name {payload.series_name!r} does not match "
            f"the expected name {spec.series_name!r}."
        )
        raise ValueError(message)
    return payload


def build_private_asset_frame(spec: PrivateAssetSpec) -> pl.DataFrame:
    payload = _load_private_module_payload(spec)
    periods = range(len(payload.raw_returns_pct))
    years = [payload.start_year + offset // 4 for offset in periods]
    quarters = [offset % 4 + 1 for offset in periods]

    frame = pl.DataFrame(
        {
            "date": [
                _quarter_end_date(year, quarter)
                for year, quarter in zip(years, quarters, strict=True)
            ],
            "ticker": [payload.ticker] * len(payload.raw_returns_pct),
            "asset_name": [payload.asset_name] * len(payload.raw_returns_pct),
            "year": years,
            "quarter": quarters,
            "quarter_label": [
                f"{year}Q{quarter}"
                for year, quarter in zip(years, quarters, strict=True)
            ],
            "return_pct": list(payload.raw_returns_pct),
            "data_origin": [payload.data_origin] * len(payload.raw_returns_pct),
            "period_context": [payload.period_contexts.get(year) for year in years],
        },
        schema={
            "date": pl.Date,
            "ticker": pl.String,
            "asset_name": pl.String,
            "year": pl.Int64,
            "quarter": pl.Int64,
            "quarter_label": pl.String,
            "return_pct": pl.Float64,
            "data_origin": pl.String,
            "period_context": pl.String,
        },
    ).with_columns((pl.col("return_pct") / 100.0).alias("return_decimal"))

    return frame.select(*PRIVATE_FINAL_COLUMNS)


def _write_public_asset(
    ticker: str,
    config: PipelineConfig,
    logger: logging.Logger,
) -> Path:
    frame = _normalize_public_asset_frame(ticker, config)
    output_path = config.final_dir / f"{ticker}.parquet"
    write_parquet_atomic(frame, output_path)
    logger.info(
        "Wrote final public dataset with %s rows to %s.",
        frame.height,
        output_path,
        extra=_log_extra(ticker),
    )
    return output_path


def _write_private_asset(
    spec: PrivateAssetSpec,
    config: PipelineConfig,
    logger: logging.Logger,
) -> Path:
    frame = build_private_asset_frame(spec)
    output_path = config.final_dir / f"{spec.output_stem}.parquet"
    write_parquet_atomic(frame, output_path)
    logger.info(
        "Wrote final private dataset with %s rows to %s.",
        frame.height,
        output_path,
        extra=_log_extra(spec.output_stem),
    )
    return output_path


def materialize_final_datasets(
    config: PipelineConfig,
    logger: logging.Logger | None = None,
) -> dict[str, Path]:
    ensure_directories(config)
    resolved_logger = logger or logging.getLogger("finalize")

    outputs = {
        ticker: _write_public_asset(ticker, config, resolved_logger) for ticker in PUBLIC_ASSETS
    }
    for spec in PRIVATE_ASSET_SPECS:
        outputs[spec.series_name] = _write_private_asset(spec, config, resolved_logger)
    return outputs


def main() -> int:
    ensure_directories(DEFAULT_CONFIG)
    logger = setup_logging(DEFAULT_CONFIG.log_path)
    outputs = materialize_final_datasets(DEFAULT_CONFIG, logger)
    logger.info(
        "Materialized %s final datasets under %s.",
        len(outputs),
        DEFAULT_CONFIG.final_dir,
        extra=_log_extra("ALL"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
