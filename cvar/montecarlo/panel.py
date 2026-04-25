from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from .config import ASSET_COLUMNS, MIN_CALIBRATION_ROWS, PUBLIC_ASSET_COLUMNS

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np


def validate_model_inputs(panel: pl.DataFrame) -> None:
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
    return_column = "return_decimal"
    if return_column not in frame.columns:
        if "unsmoothed_return_decimal" in frame.columns:
            return_column = "unsmoothed_return_decimal"
        elif "reported_return_decimal" in frame.columns:
            return_column = "reported_return_decimal"

    required = {"date", return_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        message = f"{path} is missing required columns: {missing}."
        raise ValueError(message)

    quarterly = frame.select(
        pl.col("date").cast(pl.Date).alias("date"),
        pl.col(return_column).cast(pl.Float64, strict=False).alias(ticker),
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

    validate_model_inputs(panel)
    return panel


def load_aligned_daily_returns(final_dir: Path) -> np.ndarray:
    """Load and align daily returns for public assets (SPY, AGG).

    Returns shape (n_days, 2) with columns ordered as PUBLIC_ASSET_COLUMNS.
    Dates are inner-joined so only days present in both series are included,
    preserving the SPY-AGG daily correlation for bootstrapping.
    """
    frames = []
    for ticker in PUBLIC_ASSET_COLUMNS:
        raw = pl.read_parquet(final_dir / f"{ticker}.parquet")
        price_col = "adj_close" if "adj_close" in raw.columns else "close"
        if price_col not in raw.columns:
            msg = f"{ticker}.parquet must contain 'adj_close' or 'close'."
            raise ValueError(msg)
        daily = (
            raw.select(
                pl.col("date").cast(pl.Date),
                pl.col(price_col).cast(pl.Float64, strict=False).alias("price"),
            )
            .drop_nulls()
            .sort("date")
            .with_columns(
                (pl.col("price") / pl.col("price").shift(1) - 1.0).alias(ticker)
            )
            .drop_nulls([ticker])
            .select("date", ticker)
        )
        frames.append(daily)

    aligned = frames[0]
    for frame in frames[1:]:
        aligned = aligned.join(frame, on="date", how="inner")

    return aligned.select(*PUBLIC_ASSET_COLUMNS).to_numpy()
