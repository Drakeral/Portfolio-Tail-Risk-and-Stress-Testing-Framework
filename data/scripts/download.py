from __future__ import annotations

from typing import TYPE_CHECKING

from io_utils import read_parquet, utc_now, write_parquet_atomic
import polars as pl
import yfinance as yf

if TYPE_CHECKING:
    import logging
    from pathlib import Path

    from config import PipelineConfig

REQUIRED_RAW_COLUMNS = ("date", "Open", "High", "Low", "Close", "Adj Close", "Volume")
OPTIONAL_RAW_COLUMNS = ("Dividends", "Stock Splits", "Capital Gains", "Repaired?")


def _log_extra(ticker: str) -> dict[str, str]:
    return {"stage": "download", "ticker": ticker}


def _validate_raw_history_schema(df: pl.DataFrame, ticker: str) -> None:
    missing_columns = [column for column in REQUIRED_RAW_COLUMNS if column not in df.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        message = f"{ticker} history is missing required raw columns: {missing_text}"
        raise ValueError(message)


def _raw_row_count(path: Path) -> int:
    return read_parquet(path).height


def _download_daily_frame(ticker: str, config: PipelineConfig) -> pl.DataFrame:
    pdf = yf.download(
        tickers=ticker,
        start=config.start_date,
        end=config.resolved_end_date(),
        interval=config.interval,
        auto_adjust=False,
        actions=True,
        repair=True,
        progress=False,
        threads=False,
        multi_level_index=False,
    )
    if pdf.empty:
        message = f"No data returned for {ticker}"
        raise ValueError(message)

    pdf = pdf.reset_index()
    if "Date" in pdf.columns:
        pdf = pdf.rename(columns={"Date": "date"})
    elif "Datetime" in pdf.columns:
        pdf = pdf.rename(columns={"Datetime": "date"})

    raw_df = pl.from_pandas(pdf)
    _validate_raw_history_schema(raw_df, ticker)
    selected_columns = [
        *REQUIRED_RAW_COLUMNS,
        *[column for column in OPTIONAL_RAW_COLUMNS if column in raw_df.columns],
    ]
    return raw_df.select(selected_columns)


def download_raw_ticker(
    ticker: str,
    config: PipelineConfig,
    logger: logging.Logger,
    *,
    force: bool = False,
) -> dict[str, object]:
    raw_path = config.raw_path(ticker)
    extra = _log_extra(ticker)
    if raw_path.exists() and not force:
        row_count = _raw_row_count(raw_path)
        logger.info(
            "Skipping raw download because the cached parquet already exists.",
            extra=extra,
        )
        return {
            "ticker": ticker,
            "path": raw_path,
            "downloaded": False,
            "row_count": row_count,
        }

    logger.info("Downloading daily history from yfinance.", extra=extra)
    raw_history = _download_daily_frame(ticker, config)
    raw_df = raw_history.with_columns(
        pl.lit(ticker).alias("ticker"),
        pl.lit(config.source_name).alias("source"),
        pl.lit(utc_now()).alias("downloaded_at_utc"),
    )
    write_parquet_atomic(raw_df, raw_path)
    logger.info(
        "Wrote raw parquet with %s daily rows to %s.",
        raw_df.height,
        raw_path,
        extra=extra,
    )
    return {
        "ticker": ticker,
        "path": raw_path,
        "downloaded": True,
        "row_count": raw_df.height,
        "requested_start_date": config.start_date,
        "requested_end_date_exclusive": config.resolved_end_date(),
    }
