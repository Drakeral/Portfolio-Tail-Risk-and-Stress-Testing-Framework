"""Download liquid proxy ETFs into data/final/ with the same schema
produced by the main yfinance pipeline.

Proxies downloaded:
  PSP  – Invesco Listed Private Equity ETF (inception 2006-10-30)
  VNQ  – Vanguard Real Estate ETF (inception 2004-09-29)
  IWM  – iShares Russell 2000 ETF (inception 2000-05-22); pre-PSP PE proxy
  IYR  – iShares US Real Estate ETF (inception 2000-06-19); pre-VNQ RE proxy

These files are not processed through the full pipeline validation stack
because they are feature inputs only — not portfolio return series.
"""
from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
import yfinance as yf

PROXY_TICKERS: tuple[str, ...] = ("PSP", "VNQ", "IWM", "IYR")
_DEFAULT_START = "2000-01-01"
_SOURCE = "yfinance"


def _download_proxy(ticker: str, start: str) -> pl.DataFrame:
    """Download *ticker* via yfinance and return a frame matching the final/ schema."""
    pdf = yf.download(
        tickers=ticker,
        start=start,
        auto_adjust=True,
        actions=True,
        progress=False,
        multi_level_index=False,
    )
    if pdf is None or pdf.empty:
        raise ValueError(f"yfinance returned no data for {ticker!r}.")

    pdf = pdf.reset_index()

    # Normalise column names to the pipeline convention
    col_map = {
        "Date": "date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
        "Dividends": "dividends",
        "Stock Splits": "stock_splits",
        "Capital Gains": "capital_gains",
    }
    pdf = pdf.rename(columns={k: v for k, v in col_map.items() if k in pdf.columns})

    df = pl.from_pandas(pdf)

    # With auto_adjust=True the OHLC prices are already adjusted; close == adj_close.
    cast_exprs = [
        pl.col("date").cast(pl.Date),
        pl.col("close").cast(pl.Float64),
        pl.col("close").cast(pl.Float64).alias("adj_close"),
    ]
    for col in ("open", "high", "low", "dividends", "stock_splits", "capital_gains"):
        if col in df.columns:
            cast_exprs.append(pl.col(col).cast(pl.Float64))
    if "volume" in df.columns:
        cast_exprs.append(pl.col("volume").cast(pl.UInt64))

    df = df.with_columns(cast_exprs).with_columns(
        pl.lit(ticker).alias("ticker"),
        pl.lit(_SOURCE).alias("source"),
    )

    # Emit columns in the same order as the SPY/AGG final parquets
    ordered = [
        "date", "open", "high", "low", "close", "adj_close", "volume",
        "dividends", "stock_splits", "capital_gains", "ticker", "source",
    ]
    return df.select([c for c in ordered if c in df.columns]).sort("date")


def fetch_proxy_tickers(
    final_dir: Path,
    *,
    tickers: tuple[str, ...] = PROXY_TICKERS,
    start_date: str = _DEFAULT_START,
    force: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Path]:
    """Download proxy ETFs and write parquets to *final_dir*.

    Skips any ticker whose output file already exists unless *force=True*.

    Returns a mapping of ``ticker → output path``.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    output_paths: dict[str, Path] = {}
    for ticker in tickers:
        out_path = final_dir / f"{ticker}.parquet"
        if out_path.exists() and not force:
            logger.info("Proxy %s already present at %s; skipping.", ticker, out_path)
            output_paths[ticker] = out_path
            continue

        logger.info("Downloading proxy %s (start=%s).", ticker, start_date)
        df = _download_proxy(ticker, start_date)
        final_dir.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out_path)
        logger.info("Wrote %d rows to %s.", df.height, out_path)
        output_paths[ticker] = out_path

    return output_paths


if __name__ == "__main__":
    import logging
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    _logger = logging.getLogger(__name__)
    _final_dir = Path(__file__).resolve().parents[2] / "data" / "final"
    fetch_proxy_tickers(_final_dir, logger=_logger)
