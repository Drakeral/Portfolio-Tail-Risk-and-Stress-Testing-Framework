"""Polars-based loading and alignment of final cleaned data."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.core.constants import QUARTER_END_DAY
from src.core.types import AppConfig, AssetConfig, DataBundle
from src.core.validation import validate_returns_matrix


def _canonical_asset_name(asset: AssetConfig) -> str:
    return asset.name.upper()


def _infer_file_for_asset(asset_name: str, data_dir: Path, private_asset_variant: str) -> Path:
    mapping = {
        "SPY": "SPY_div_Index.parquet",
        "AGG": "AGG_div_Index.parquet",
        "PRIVATE_EQUITY": (
            "Cambridge_Associates_unsmoothed.parquet"
            if private_asset_variant == "unsmoothed"
            else "Cambridge_Associates.parquet"
        ),
        "REAL_ESTATE": (
            "NCREIF_unsmoothed.parquet"
            if private_asset_variant == "unsmoothed"
            else "NCREIF.parquet"
        ),
    }
    try:
        return data_dir / mapping[asset_name]
    except KeyError as exc:
        message = f"Unsupported asset name: {asset_name}"
        raise ValueError(message) from exc


def discover_data_files(config: AppConfig) -> dict[str, Path]:
    """Discover configured final data files for all portfolio assets."""
    data_dir = Path(config.project.data_dir)
    files = {
        _canonical_asset_name(asset): _infer_file_for_asset(
            _canonical_asset_name(asset),
            data_dir,
            config.project.private_asset_variant,
        )
        for asset in config.portfolio.assets
    }
    missing = [path.as_posix() for path in files.values() if not path.exists()]
    if missing:
        message = f"Missing required final data files: {missing}"
        raise FileNotFoundError(message)
    return files


def _quarter_end_dates(years: list[int], quarters: list[int]) -> list[date]:
    return [
        date(year, *QUARTER_END_DAY[quarter])
        for year, quarter in zip(years, quarters, strict=True)
    ]


def _public_quarterly_returns(
    path: Path,
    asset_name: str,
    configured_column: str | None,
) -> pl.DataFrame:
    schema = pl.scan_parquet(path).collect_schema()
    price_column = configured_column or ("adj_close" if "adj_close" in schema.names() else "close")
    if price_column not in schema.names():
        message = f"{path} does not contain configured price column {price_column!r}."
        raise ValueError(message)

    quarter_prices = (
        pl.scan_parquet(path)
        .select("date", pl.col(price_column).cast(pl.Float64).alias("_price"))
        .sort("date")
        .with_columns(
            pl.col("date").dt.year().alias("_year"),
            pl.col("date").dt.quarter().alias("_quarter"),
        )
        .group_by("_year", "_quarter")
        .agg(pl.last("_price").alias("_price"))
        .sort("_year", "_quarter")
        .with_columns((pl.col("_price") / pl.col("_price").shift(1) - 1.0).alias(asset_name))
        .drop_nulls(asset_name)
        .collect()
    )
    canonical_dates = _quarter_end_dates(
        quarter_prices.get_column("_year").to_list(),
        quarter_prices.get_column("_quarter").to_list(),
    )
    return quarter_prices.with_columns(pl.Series("date", canonical_dates)).select(
        "date",
        asset_name,
    )


def _private_quarterly_returns(
    path: Path,
    asset_name: str,
    configured_column: str | None,
    private_asset_variant: str,
) -> pl.DataFrame:
    default_column = (
        "unsmoothed_return_decimal"
        if asset_name in {"PRIVATE_EQUITY", "REAL_ESTATE"}
        and private_asset_variant == "unsmoothed"
        else "return_decimal"
    )
    return_column = configured_column or default_column
    schema = pl.scan_parquet(path).collect_schema()
    if return_column not in schema.names():
        message = f"{path} does not contain configured return column {return_column!r}."
        raise ValueError(message)
    return (
        pl.scan_parquet(path)
        .select("date", pl.col(return_column).cast(pl.Float64).alias(asset_name))
        .collect()
    )


def load_returns_data(config: AppConfig) -> DataBundle:
    """Load and align quarterly returns from `data/final` into a NumPy matrix."""
    files = discover_data_files(config)
    frames: dict[str, pl.DataFrame] = {}
    return_columns: dict[str, str] = {}
    for asset in config.portfolio.assets:
        asset_name = _canonical_asset_name(asset)
        path = files[asset_name]
        if asset_name in {"SPY", "AGG"}:
            frames[asset_name] = _public_quarterly_returns(path, asset_name, asset.return_column)
            schema = pl.scan_parquet(path).collect_schema()
            return_columns[asset_name] = asset.return_column or (
                "adj_close" if "adj_close" in schema.names() else "close"
            )
        else:
            frames[asset_name] = _private_quarterly_returns(
                path,
                asset_name,
                asset.return_column,
                config.project.private_asset_variant,
            )
            return_columns[asset_name] = asset.return_column or (
                "unsmoothed_return_decimal"
                if asset_name in {"PRIVATE_EQUITY", "REAL_ESTATE"}
                and config.project.private_asset_variant == "unsmoothed"
                else "return_decimal"
            )

    asset_names = tuple(_canonical_asset_name(asset) for asset in config.portfolio.assets)
    aligned = frames[asset_names[0]]
    for asset_name in asset_names[1:]:
        aligned = aligned.join(frames[asset_name], on="date", how="inner")
    aligned = aligned.sort("date").drop_nulls()

    returns = aligned.select(asset_names).to_numpy().astype(np.float64, copy=False)
    weights = np.array([asset.weight for asset in config.portfolio.assets], dtype=np.float64)
    validate_returns_matrix(returns, weights, config.portfolio.horizon_quarters)
    return DataBundle(
        asset_names=asset_names,
        display_names=tuple(asset.display_name for asset in config.portfolio.assets),
        dates=aligned.get_column("date").to_numpy(),
        returns=returns,
        frame=aligned,
        data_files={asset: files[asset].as_posix() for asset in asset_names},
        return_columns=return_columns,
    )
