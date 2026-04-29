from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"
SCRIPTS_DIR = DATA_ROOT / "scripts"
YFINANCE_DIR = DATA_ROOT / "yfinance"
RAW_DIR = YFINANCE_DIR / "raw"
CLEAN_DIR = YFINANCE_DIR / "clean"
REPORTS_DIR = YFINANCE_DIR / "reports"
LOGS_DIR = YFINANCE_DIR / "logs"
FINAL_DIR = DATA_ROOT / "final"
SMOOTH_DIR = DATA_ROOT / "smooth"


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Configuration for the daily yfinance data pipeline."""

    tickers: tuple[str, ...]
    start_date: str
    end_date: str | None
    interval: str
    auto_adjust: bool
    force_redownload: bool
    scripts_dir: Path
    data_root: Path
    yfinance_dir: Path
    raw_dir: Path
    clean_dir: Path
    reports_dir: Path
    logs_dir: Path
    final_dir: Path
    smooth_dir: Path
    required_clean_columns: tuple[str, ...]
    optional_clean_columns: tuple[str, ...]
    expected_cadence: str
    abs_return_warning: float
    abs_return_error: float
    adj_return_gap_warning: float
    adj_return_gap_error: float
    calendar_gap_warning_days: int
    calendar_gap_error_days: int
    repeated_close_run_warning: int
    repeated_close_run_error: int
    identical_ohlc_run_warning: int
    identical_ohlc_run_error: int
    zero_volume_run_warning: int
    zero_volume_run_error: int
    adjusted_price_ohlc_tolerance: float
    common_split_values: tuple[float, ...]
    source_name: str = "yfinance"
    expected_clean_dtypes: Mapping[str, pl.DataType] = field(
        default_factory=lambda: {
            "date": pl.Date,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "adj_close": pl.Float64,
            "volume": pl.UInt64,
            "dividends": pl.Float64,
            "stock_splits": pl.Float64,
            "capital_gains": pl.Float64,
            "repaired": pl.Boolean,
            "ticker": pl.String,
            "source": pl.String,
        }
    )

    def raw_path(self, ticker: str) -> Path:
        """Return the raw parquet path for a ticker."""
        return self.raw_dir / f"{ticker}.parquet"

    def clean_path(self, ticker: str) -> Path:
        """Return the cleaned parquet path for a ticker."""
        return self.clean_dir / f"{ticker}.parquet"

    def resolved_end_date(self) -> str:
        """Return the effective exclusive end date for downloads."""
        return self.end_date or datetime.now(UTC).date().isoformat()

    @property
    def validation_report_path(self) -> Path:
        """Return the markdown validation report path."""
        return self.reports_dir / "validation_report.md"

    @property
    def validation_summary_path(self) -> Path:
        """Return the validation summary parquet path."""
        return self.reports_dir / "validation_summary.parquet"

    @property
    def issues_path(self) -> Path:
        """Return the detailed issues parquet path."""
        return self.reports_dir / "issues.parquet"

    @property
    def log_path(self) -> Path:
        """Return the pipeline log file path."""
        return self.logs_dir / "pipeline.log"

    @property
    def smooth_figures_dir(self) -> Path:
        """Return the directory containing unsmoothing figures."""
        return self.smooth_dir / "figures"

    @property
    def smooth_report_path(self) -> Path:
        """Return the markdown report path for Cambridge unsmoothing."""
        return self.smooth_dir / "unsmooth.md"

    @property
    def cambridge_unsmoothed_final_path(self) -> Path:
        """Return the final parquet path for the unsmoothed Cambridge series."""
        return self.final_dir / "Cambridge_Associates_unsmoothed.parquet"

    @property
    def parametric_models_path(self) -> Path:
        """Return the consolidated parametric-model results parquet path."""
        return self.final_dir / "parametric_models.parquet"

    @property
    def parametric_report_path(self) -> Path:
        """Return the markdown report path for parametric model outputs."""
        return self.reports_dir / "parametric_models.md"


DEFAULT_CONFIG = PipelineConfig(
    tickers=("SPY", "AGG"),
    start_date="1993-01-01",
    end_date=None,
    interval="1d",
    auto_adjust=True,
    force_redownload=False,
    scripts_dir=SCRIPTS_DIR,
    data_root=DATA_ROOT,
    yfinance_dir=YFINANCE_DIR,
    raw_dir=RAW_DIR,
    clean_dir=CLEAN_DIR,
    reports_dir=REPORTS_DIR,
    logs_dir=LOGS_DIR,
    final_dir=FINAL_DIR,
    smooth_dir=SMOOTH_DIR,
    required_clean_columns=(
        "date",
        "open",
        "high",
        "low",
        "close",
        "ticker",
        "source",
    ),
    optional_clean_columns=(
        "adj_close",
        "volume",
        "dividends",
        "stock_splits",
        "capital_gains",
        "repaired",
    ),
    expected_cadence="1 trading day",
    abs_return_warning=0.10,
    abs_return_error=0.20,
    adj_return_gap_warning=0.02,
    adj_return_gap_error=0.05,
    calendar_gap_warning_days=4,
    calendar_gap_error_days=10,
    repeated_close_run_warning=5,
    repeated_close_run_error=10,
    identical_ohlc_run_warning=3,
    identical_ohlc_run_error=5,
    zero_volume_run_warning=2,
    zero_volume_run_error=5,
    adjusted_price_ohlc_tolerance=1e-12,
    common_split_values=(0.25, 0.5, 1.5, 2.0, 3.0, 4.0, 5.0, 10.0),
)
