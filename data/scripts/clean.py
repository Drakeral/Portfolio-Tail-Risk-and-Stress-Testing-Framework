from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from io_utils import read_parquet, snake_case, write_parquet_atomic

if TYPE_CHECKING:
    import logging

    from config import PipelineConfig

FINAL_COLUMNS = (
    "date",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
    "capital_gains",
    "repaired",
    "ticker",
    "source",
)

DATA_SCORE_COLUMNS = (
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
    "capital_gains",
    "repaired",
)


def _log_extra(ticker: str) -> dict[str, str]:
    return {"stage": "clean", "ticker": ticker}


def _date_expr(column: str, dtype: pl.DataType) -> pl.Expr:
    if dtype == pl.Date:
        return pl.col(column).cast(pl.Date)
    if isinstance(dtype, pl.Datetime):
        return pl.col(column).dt.date()
    if dtype == pl.String:
        return pl.col(column).str.to_date(strict=False)
    return pl.col(column).cast(pl.Date)


def _optional_expr(normalized: pl.DataFrame, column: str, dtype: pl.DataType) -> pl.Expr:
    if column in normalized.columns:
        return pl.col(column).cast(dtype, strict=False).alias(column)
    return pl.lit(None, dtype=dtype).alias(column)


def _adj_close_expr(normalized: pl.DataFrame) -> pl.Expr:
    if "adj_close" in normalized.columns:
        return pl.col("adj_close").cast(pl.Float64, strict=False).alias("adj_close")
    # yfinance omits "Adj Close" when auto_adjust=True, so "Close" is already adjusted.
    return pl.col("close").cast(pl.Float64, strict=False).alias("adj_close")


def _content_tiebreak_key_expr(columns: tuple[str, ...]) -> pl.Expr:
    return pl.concat_str(
        [
            pl.coalesce([pl.col(column).cast(pl.String), pl.lit("<null>")])
            for column in columns
        ],
        separator="|",
    ).alias("_content_tiebreak_key")


def _normalize_raw_columns(raw_df: pl.DataFrame) -> pl.DataFrame:
    rename_map = {column: snake_case(column) for column in raw_df.columns}
    normalized = raw_df.rename(rename_map)
    date_dtype = normalized.schema["date"]
    return normalized.select(
        _date_expr("date", date_dtype).alias("date"),
        pl.col("open").cast(pl.Float64, strict=False).alias("open"),
        pl.col("high").cast(pl.Float64, strict=False).alias("high"),
        pl.col("low").cast(pl.Float64, strict=False).alias("low"),
        pl.col("close").cast(pl.Float64, strict=False).alias("close"),
        _adj_close_expr(normalized),
        pl.col("volume").cast(pl.UInt64, strict=False).alias("volume"),
        _optional_expr(normalized, "dividends", pl.Float64),
        _optional_expr(normalized, "stock_splits", pl.Float64),
        _optional_expr(normalized, "capital_gains", pl.Float64),
        _optional_expr(normalized, "repaired", pl.Boolean),
        pl.col("ticker").cast(pl.String).alias("ticker"),
        pl.col("source").cast(pl.String).alias("source"),
    )


def _deduplicate_clean_frame(clean_df: pl.DataFrame) -> tuple[pl.DataFrame, int, int]:
    exact_deduplicated = clean_df.unique(maintain_order=True)
    exact_duplicates_removed = clean_df.height - exact_deduplicated.height

    ranked = exact_deduplicated.with_columns(
        pl.sum_horizontal(
            [pl.col(column).is_not_null().cast(pl.Int64) for column in DATA_SCORE_COLUMNS]
        ).alias("_non_null_score"),
        _content_tiebreak_key_expr(FINAL_COLUMNS),
    ).sort(
        by=["ticker", "date", "_non_null_score", "volume", "_content_tiebreak_key"],
        descending=[False, False, True, True, True],
        nulls_last=True,
    )
    resolved = (
        ranked.unique(subset=["ticker", "date"], keep="first", maintain_order=True)
        .drop("_non_null_score", "_content_tiebreak_key")
        .sort("date")
        .select(*FINAL_COLUMNS)
    )
    duplicate_key_rows_removed = exact_deduplicated.height - resolved.height
    return resolved, exact_duplicates_removed, duplicate_key_rows_removed


def clean_ticker(
    ticker: str,
    config: PipelineConfig,
    logger: logging.Logger,
    *,
    force: bool = False,
) -> tuple[pl.DataFrame, dict[str, object]]:
    raw_path = config.raw_path(ticker)
    clean_path = config.clean_path(ticker)
    extra = _log_extra(ticker)

    raw_df = read_parquet(raw_path)
    base_df = _normalize_raw_columns(raw_df).sort("date")
    raw_min_date = base_df.select(pl.min("date")).item()
    raw_max_date = base_df.select(pl.max("date")).item()
    candidate_clean_df, exact_duplicates_removed, duplicate_key_rows_removed = (
        _deduplicate_clean_frame(base_df)
    )

    should_rebuild = (
        force or not clean_path.exists() or raw_path.stat().st_mtime > clean_path.stat().st_mtime
    )
    if not should_rebuild:
        logger.info(
            "Skipping clean rebuild because the clean parquet is newer than the raw parquet.",
            extra=extra,
        )
        clean_df = read_parquet(clean_path)
        metrics = {
            "ticker": ticker,
            "raw_row_count": raw_df.height,
            "clean_row_count": clean_df.height,
            "exact_duplicates_removed": exact_duplicates_removed,
            "duplicate_key_rows_removed": duplicate_key_rows_removed,
            "raw_min_date": raw_min_date,
            "raw_max_date": raw_max_date,
            "clean_path": clean_path,
            "candidate_clean_row_count": candidate_clean_df.height,
        }
        return clean_df, metrics

    logger.info("Rebuilding clean parquet from raw daily data.", extra=extra)
    write_parquet_atomic(candidate_clean_df, clean_path)

    if exact_duplicates_removed > 0:
        logger.info(
            "Removed %s exact duplicate raw rows during cleaning.",
            exact_duplicates_removed,
            extra=extra,
        )
    if duplicate_key_rows_removed > 0:
        logger.info(
            "Resolved %s duplicate ticker-date rows deterministically.",
            duplicate_key_rows_removed,
            extra=extra,
        )

    logger.info(
        "Wrote clean parquet with %s daily rows.",
        candidate_clean_df.height,
        extra=extra,
    )
    metrics = {
        "ticker": ticker,
        "raw_row_count": raw_df.height,
        "clean_row_count": candidate_clean_df.height,
        "exact_duplicates_removed": exact_duplicates_removed,
        "duplicate_key_rows_removed": duplicate_key_rows_removed,
        "raw_min_date": raw_min_date,
        "raw_max_date": raw_max_date,
        "clean_path": clean_path,
        "candidate_clean_row_count": candidate_clean_df.height,
    }
    return candidate_clean_df, metrics
