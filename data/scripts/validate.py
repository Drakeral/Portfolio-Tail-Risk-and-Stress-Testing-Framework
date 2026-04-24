from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

import polars as pl

from calendar_utils import us_equity_sessions
from io_utils import normalize_issue_value

if TYPE_CHECKING:
    from config import PipelineConfig

ISSUES_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.String,
    "severity": pl.String,
    "issue_type": pl.String,
    "date": pl.Date,
    "column": pl.String,
    "message": pl.String,
    "value": pl.String,
}

SUMMARY_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.String,
    "raw_row_count": pl.Int64,
    "clean_row_count": pl.Int64,
    "min_date": pl.Date,
    "max_date": pl.Date,
    "available_columns": pl.List(pl.String),
    "null_count_total": pl.Int64,
    "exact_duplicates_removed": pl.Int64,
    "duplicate_key_rows_removed": pl.Int64,
    "error_count": pl.Int64,
    "warning_count": pl.Int64,
    "info_count": pl.Int64,
    "usable_for_return_analysis": pl.Boolean,
    "usable_for_portfolio_construction": pl.Boolean,
    "usable_for_basic_risk_analysis": pl.Boolean,
    "final_verdict": pl.String,
}

PRICE_COLUMNS = ("open", "high", "low", "close", "adj_close")


def empty_issues_frame() -> pl.DataFrame:
    return pl.DataFrame(schema=ISSUES_SCHEMA)


def empty_summary_frame() -> pl.DataFrame:
    return pl.DataFrame(schema=SUMMARY_SCHEMA)


def _concat_issue_frames(issue_frames: list[pl.DataFrame]) -> pl.DataFrame:
    frames = [frame for frame in issue_frames if not frame.is_empty()]
    if not frames:
        return empty_issues_frame()
    return pl.concat(frames, how="vertical_relaxed").cast(ISSUES_SCHEMA, strict=False).select(
        list(ISSUES_SCHEMA)
    )


def _scalar_issue(  # noqa: PLR0913
    ticker: str,
    severity: str,
    issue_type: str,
    message: str,
    *,
    column: str | None = None,
    date_value: date | None = None,
    value: object | None = None,
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ticker": [ticker],
            "severity": [severity],
            "issue_type": [issue_type],
            "date": [date_value],
            "column": [column],
            "message": [message],
            "value": [None if value is None else str(value)],
        },
        schema=ISSUES_SCHEMA,
    )


def _literal_or_expr(value: str | None | pl.Expr) -> pl.Expr:
    if isinstance(value, pl.Expr):
        return value
    return pl.lit(value, dtype=pl.String)


def _date_expr(value: str | pl.Expr | None) -> pl.Expr:
    if value is None:
        return pl.lit(None, dtype=pl.Date)
    if isinstance(value, pl.Expr):
        return value.cast(pl.Date)
    return pl.col(value).cast(pl.Date)


def _value_expr(value: pl.Expr | None) -> pl.Expr:
    if value is None:
        return normalize_issue_value(pl.lit(None, dtype=pl.String))
    return normalize_issue_value(value)


def _issue_frame(  # noqa: PLR0913
    frame: pl.DataFrame,
    *,
    ticker: str,
    severity: str | pl.Expr,
    issue_type: str | pl.Expr,
    message: str | pl.Expr,
    column: str | pl.Expr | None = None,
    value: pl.Expr | None = None,
    date_value: str | pl.Expr | None = "date",
) -> pl.DataFrame:
    if frame.is_empty():
        return empty_issues_frame()
    return frame.select(
        pl.lit(ticker).alias("ticker"),
        _literal_or_expr(severity).alias("severity"),
        _literal_or_expr(issue_type).alias("issue_type"),
        _date_expr(date_value).alias("date"),
        _literal_or_expr(column).alias("column"),
        _literal_or_expr(message).alias("message"),
        _value_expr(value),
    ).cast(ISSUES_SCHEMA, strict=False).select(list(ISSUES_SCHEMA))


def _date_diff_days_expr(column: str) -> pl.Expr:
    return pl.col(column).diff().dt.total_days().alias(f"{column}_diff_days")


def _severity_from_threshold(value_expr: pl.Expr, error_threshold: float) -> pl.Expr:
    return (
        pl.when(value_expr >= error_threshold)
        .then(pl.lit("ERROR"))
        .otherwise(pl.lit("WARNING"))
    )


def _ohlc_price_tolerance(config: PipelineConfig) -> float:
    if config.auto_adjust:
        return config.adjusted_price_ohlc_tolerance
    return 0.0


def _below_expr(left: str, right: str, tolerance: float) -> pl.Expr:
    return pl.col(left) < (pl.col(right) - tolerance)


def _above_expr(left: str, right: str, tolerance: float) -> pl.Expr:
    return pl.col(left) > (pl.col(right) + tolerance)


def _run_summary_for_close(clean_df: pl.DataFrame) -> pl.DataFrame:
    return (
        clean_df.sort("date")
        .with_columns(
            pl.col("close")
            .ne(pl.col("close").shift(1))
            .fill_null(value=True)
            .cum_sum()
            .alias("_run_id")
        )
        .group_by("_run_id", maintain_order=True)
        .agg(
            pl.first("date").alias("date"),
            pl.last("date").alias("end_date"),
            pl.first("close").alias("close"),
            pl.len().alias("run_length"),
        )
        .filter(pl.col("close").is_not_null())
    )


def _run_summary_for_identical_ohlc(clean_df: pl.DataFrame) -> pl.DataFrame:
    ohlc_key = pl.concat_str(
        [
            pl.col("open").cast(pl.String),
            pl.col("high").cast(pl.String),
            pl.col("low").cast(pl.String),
            pl.col("close").cast(pl.String),
        ],
        separator="|",
    )
    return (
        clean_df.sort("date")
        .with_columns(ohlc_key.alias("_ohlc_key"))
        .with_columns(
            pl.col("_ohlc_key")
            .ne(pl.col("_ohlc_key").shift(1))
            .fill_null(value=True)
            .cum_sum()
            .alias("_run_id")
        )
        .group_by("_run_id", maintain_order=True)
        .agg(
            pl.first("date").alias("date"),
            pl.last("date").alias("end_date"),
            pl.first("_ohlc_key").alias("_ohlc_key"),
            pl.len().alias("run_length"),
        )
        .filter(pl.col("_ohlc_key").is_not_null())
    )


def _run_summary_for_zero_volume(clean_df: pl.DataFrame) -> pl.DataFrame:
    return (
        clean_df.sort("date")
        .with_columns(
            pl.coalesce([(pl.col("volume") == 0), pl.lit(value=False)]).alias(
                "_is_zero_volume"
            )
        )
        .with_columns(
            pl.col("_is_zero_volume")
            .ne(pl.col("_is_zero_volume").shift(1))
            .fill_null(value=True)
            .cum_sum()
            .alias("_run_id")
        )
        .group_by("_run_id", maintain_order=True)
        .agg(
            pl.first("date").alias("date"),
            pl.last("date").alias("end_date"),
            pl.first("_is_zero_volume").alias("_is_zero_volume"),
            pl.len().alias("run_length"),
        )
        .filter(pl.col("_is_zero_volume"))
    )


def _build_returns_frame(clean_df: pl.DataFrame) -> pl.DataFrame:
    close_lag = pl.col("close").shift(1)
    adj_close_lag = pl.col("adj_close").shift(1)
    return clean_df.sort("date").with_columns(
        pl.when(close_lag.is_not_null() & (close_lag != 0))
        .then(pl.col("close") / close_lag - 1)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("close_return"),
        pl.when(adj_close_lag.is_not_null() & (adj_close_lag != 0))
        .then(pl.col("adj_close") / adj_close_lag - 1)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("adj_close_return"),
        pl.any_horizontal(
            (pl.col("dividends").is_not_null() & (pl.col("dividends") != 0)),
            (pl.col("stock_splits").is_not_null() & (pl.col("stock_splits") != 0)),
            (pl.col("capital_gains").is_not_null() & (pl.col("capital_gains") != 0)),
        ).alias("has_corporate_action"),
    )


def _structural_checks(
    clean_df: pl.DataFrame,
    ticker: str,
    config: PipelineConfig,
) -> pl.DataFrame:
    issues: list[pl.DataFrame] = []
    if clean_df.is_empty():
        issues.append(
            _scalar_issue(
                ticker,
                "ERROR",
                "structural_empty_dataset",
                "The cleaned dataset is empty.",
            )
        )

    missing_required_columns = [
        column for column in config.required_clean_columns if column not in clean_df.columns
    ]
    issues.extend(
        [
            _scalar_issue(
                ticker,
                "ERROR",
                "structural_missing_required_column",
                f"Required column '{column}' is missing from the cleaned dataset.",
                column=column,
            )
            for column in missing_required_columns
        ]
    )

    for column, expected_dtype in config.expected_clean_dtypes.items():
        actual_dtype = clean_df.schema.get(column)
        if actual_dtype is None:
            continue
        if actual_dtype != expected_dtype:
            issues.append(
                _scalar_issue(
                    ticker,
                    "ERROR",
                    "structural_dtype_mismatch",
                    f"Column '{column}' has dtype {actual_dtype}, expected {expected_dtype}.",
                    column=column,
                    value=actual_dtype,
                )
            )
    return _concat_issue_frames(issues)


def _key_integrity_checks(clean_df: pl.DataFrame, ticker: str) -> pl.DataFrame:
    sorted_df = clean_df.sort("date").with_columns(_date_diff_days_expr("date"))
    duplicate_keys = (
        clean_df.group_by(["ticker", "date"], maintain_order=True)
        .len()
        .filter(pl.col("len") > 1)
    )
    non_monotonic = sorted_df.filter(
        pl.col("date_diff_days").is_not_null() & (pl.col("date_diff_days") <= 0)
    )
    return _concat_issue_frames(
        [
            _issue_frame(
                clean_df.filter(pl.col("date").is_null()),
                ticker=ticker,
                severity="ERROR",
                issue_type="key_null_date",
                column="date",
                message="Null date detected in the cleaned dataset.",
                value=pl.lit(None, dtype=pl.String),
            ),
            _issue_frame(
                clean_df.filter(pl.col("ticker").is_null()),
                ticker=ticker,
                severity="ERROR",
                issue_type="key_null_ticker",
                column="ticker",
                message="Null ticker detected in the cleaned dataset.",
                value=pl.lit(None, dtype=pl.String),
            ),
            _issue_frame(
                duplicate_keys,
                ticker=ticker,
                severity="ERROR",
                issue_type="key_duplicate_ticker_date",
                column="date",
                message="Duplicate ticker-date key remains after cleaning.",
                value=pl.col("len"),
            ),
            _issue_frame(
                non_monotonic,
                ticker=ticker,
                severity="ERROR",
                issue_type="key_non_monotonic_dates",
                column="date",
                message="Dates are not strictly increasing after sorting.",
                value=pl.col("date_diff_days"),
            ),
        ]
    )


def _ohlc_checks(clean_df: pl.DataFrame, ticker: str, config: PipelineConfig) -> pl.DataFrame:
    tolerance = _ohlc_price_tolerance(config)
    issues: list[pl.DataFrame] = []
    for column in PRICE_COLUMNS:
        if column not in clean_df.columns:
            continue
        issues.append(
            _issue_frame(
                clean_df.filter(pl.col(column).is_not_null() & (pl.col(column) < 0)),
                ticker=ticker,
                severity="ERROR",
                issue_type="ohlc_negative_price",
                column=column,
                message=f"Negative value detected in '{column}'.",
                value=pl.col(column),
            )
        )

    issues.extend(
        [
            _issue_frame(
                clean_df.filter(
                    pl.all_horizontal(
                        pl.col("high").is_not_null(),
                        pl.col("low").is_not_null(),
                        _below_expr("high", "low", tolerance),
                    )
                ),
                ticker=ticker,
                severity="ERROR",
                issue_type="ohlc_high_below_low",
                column="high",
                message="High is below low.",
                value=pl.format("high={}, low={}", pl.col("high"), pl.col("low")),
            ),
            _issue_frame(
                clean_df.filter(
                    pl.all_horizontal(
                        pl.col("high").is_not_null(),
                        pl.col("open").is_not_null(),
                        _below_expr("high", "open", tolerance),
                    )
                ),
                ticker=ticker,
                severity="ERROR",
                issue_type="ohlc_high_below_open",
                column="high",
                message="High is below open.",
                value=pl.format("high={}, open={}", pl.col("high"), pl.col("open")),
            ),
            _issue_frame(
                clean_df.filter(
                    pl.all_horizontal(
                        pl.col("high").is_not_null(),
                        pl.col("close").is_not_null(),
                        _below_expr("high", "close", tolerance),
                    )
                ),
                ticker=ticker,
                severity="ERROR",
                issue_type="ohlc_high_below_close",
                column="high",
                message="High is below close.",
                value=pl.format("high={}, close={}", pl.col("high"), pl.col("close")),
            ),
            _issue_frame(
                clean_df.filter(
                    pl.all_horizontal(
                        pl.col("low").is_not_null(),
                        pl.col("open").is_not_null(),
                        _above_expr("low", "open", tolerance),
                    )
                ),
                ticker=ticker,
                severity="ERROR",
                issue_type="ohlc_low_above_open",
                column="low",
                message="Low is above open.",
                value=pl.format("low={}, open={}", pl.col("low"), pl.col("open")),
            ),
            _issue_frame(
                clean_df.filter(
                    pl.all_horizontal(
                        pl.col("low").is_not_null(),
                        pl.col("close").is_not_null(),
                        _above_expr("low", "close", tolerance),
                    )
                ),
                ticker=ticker,
                severity="ERROR",
                issue_type="ohlc_low_above_close",
                column="low",
                message="Low is above close.",
                value=pl.format("low={}, close={}", pl.col("low"), pl.col("close")),
            ),
        ]
    )
    return _concat_issue_frames(issues)


def _volume_checks(clean_df: pl.DataFrame, ticker: str, config: PipelineConfig) -> pl.DataFrame:
    zero_runs = _run_summary_for_zero_volume(clean_df).filter(
        pl.col("run_length") >= config.zero_volume_run_warning
    )
    return _concat_issue_frames(
        [
            _issue_frame(
                clean_df.filter(pl.col("volume").is_null()),
                ticker=ticker,
                severity="WARNING",
                issue_type="volume_missing",
                column="volume",
                message="Volume is missing.",
                value=pl.lit(None, dtype=pl.String),
            ),
            _issue_frame(
                clean_df.filter(pl.col("volume") == 0),
                ticker=ticker,
                severity="WARNING",
                issue_type="volume_zero",
                column="volume",
                message="Zero daily volume detected.",
                value=pl.col("volume"),
            ),
            _issue_frame(
                zero_runs,
                ticker=ticker,
                severity=pl.when(pl.col("run_length") >= config.zero_volume_run_error)
                .then(pl.lit("ERROR"))
                .otherwise(pl.lit("WARNING")),
                issue_type="volume_zero_run",
                column="volume",
                message=pl.format(
                    "Zero-volume run lasted {} consecutive trading days through {}.",
                    pl.col("run_length"),
                    pl.col("end_date").cast(pl.String),
                ),
                value=pl.col("run_length"),
            ),
        ]
    )


def _corporate_action_checks(
    clean_df: pl.DataFrame,
    ticker: str,
    config: PipelineConfig,
) -> pl.DataFrame:
    common_split_values = list(config.common_split_values)
    return _concat_issue_frames(
        [
            _issue_frame(
                clean_df.filter(pl.col("dividends").is_not_null() & (pl.col("dividends") < 0)),
                ticker=ticker,
                severity="ERROR",
                issue_type="corporate_negative_dividend",
                column="dividends",
                message="Negative dividend detected.",
                value=pl.col("dividends"),
            ),
            _issue_frame(
                clean_df.filter(
                    pl.col("capital_gains").is_not_null() & (pl.col("capital_gains") < 0)
                ),
                ticker=ticker,
                severity="ERROR",
                issue_type="corporate_negative_capital_gains",
                column="capital_gains",
                message="Negative capital gains distribution detected.",
                value=pl.col("capital_gains"),
            ),
            _issue_frame(
                clean_df.filter(
                    pl.col("stock_splits").is_not_null() & (pl.col("stock_splits") < 0)
                ),
                ticker=ticker,
                severity="ERROR",
                issue_type="corporate_invalid_stock_split",
                column="stock_splits",
                message="Negative stock split value detected.",
                value=pl.col("stock_splits"),
            ),
            _issue_frame(
                clean_df.filter(
                    pl.col("stock_splits").is_not_null()
                    & (pl.col("stock_splits") > 0)
                    & ~pl.col("stock_splits").is_in(common_split_values)
                ),
                ticker=ticker,
                severity="WARNING",
                issue_type="corporate_uncommon_stock_split",
                column="stock_splits",
                message="Stock split value is uncommon for daily ETF history.",
                value=pl.col("stock_splits"),
            ),
        ]
    )


def _time_series_checks(
    clean_df: pl.DataFrame,
    ticker: str,
    metrics: dict[str, object],
    config: PipelineConfig,
) -> pl.DataFrame:
    if clean_df.is_empty():
        return empty_issues_frame()

    sorted_df = clean_df.sort("date")
    repeated_close_runs = _run_summary_for_close(clean_df).filter(
        pl.col("run_length") >= config.repeated_close_run_warning
    )
    identical_ohlc_runs = _run_summary_for_identical_ohlc(clean_df).filter(
        pl.col("run_length") >= config.identical_ohlc_run_warning
    )

    issues: list[pl.DataFrame] = []

    min_date = sorted_df.select(pl.min("date")).item()
    max_date = sorted_df.select(pl.max("date")).item()
    expected_sessions = us_equity_sessions(min_date, max_date)
    observed_dates = set(sorted_df.get_column("date").to_list())

    missing_sessions = [session for session in expected_sessions if session not in observed_dates]
    issues.extend(
        [
            _scalar_issue(
                ticker,
                "ERROR",
                "timeseries_missing_session",
                "Expected US equity trading session is missing from the cleaned dataset.",
                column="date",
                date_value=missing_session,
            )
            for missing_session in missing_sessions
        ]
    )

    non_session_rows = sorted_df.filter(~pl.col("date").is_in(expected_sessions))
    issues.extend(
        [
            _scalar_issue(
                ticker,
                "ERROR",
                "timeseries_non_session_date",
                "Observed row falls on a date that is not a recognized US equity trading session.",
                column="date",
                date_value=row["date"],
            )
            for row in non_session_rows.select("date").iter_rows(named=True)
        ]
    )

    for row in repeated_close_runs.select("date", "end_date", "close", "run_length").iter_rows(
        named=True
    ):
        severity = (
            "ERROR"
            if int(row["run_length"]) >= config.repeated_close_run_error
            else "WARNING"
        )
        issues.append(
            _scalar_issue(
                ticker,
                severity,
                "timeseries_repeated_close_run",
                (
                    f"Close was unchanged for {row['run_length']} consecutive trading days "
                    f"through {row['end_date']}."
                ),
                column="close",
                date_value=row["date"],
                value=f"{row['run_length']} @ {row['close']}",
            )
        )

    for row in identical_ohlc_runs.select("date", "end_date", "run_length").iter_rows(named=True):
        severity = (
            "ERROR"
            if int(row["run_length"]) >= config.identical_ohlc_run_error
            else "WARNING"
        )
        issues.append(
            _scalar_issue(
                ticker,
                severity,
                "timeseries_identical_ohlc_run",
                (
                    f"OHLC values were identical for {row['run_length']} consecutive trading "
                    f"days through {row['end_date']}."
                ),
                column="open",
                date_value=row["date"],
                value=row["run_length"],
            )
        )

    raw_min_date = metrics.get("raw_min_date")
    raw_max_date = metrics.get("raw_max_date")
    if isinstance(raw_min_date, date) and min_date > raw_min_date:
        issues.append(
            _scalar_issue(
                ticker,
                "INFO",
                "timeseries_unexpected_start",
                "Cleaned dataset starts after the earliest available raw vendor trading day.",
                column="date",
                date_value=min_date,
                value=raw_min_date,
            )
        )
    if isinstance(raw_max_date, date) and max_date < raw_max_date:
        issues.append(
            _scalar_issue(
                ticker,
                "INFO",
                "timeseries_unexpected_end",
                "Cleaned dataset ends before the latest available raw vendor trading day.",
                column="date",
                date_value=max_date,
                value=raw_max_date,
            )
        )
    return _concat_issue_frames(issues)


def _return_checks(clean_df: pl.DataFrame, ticker: str, config: PipelineConfig) -> pl.DataFrame:
    returns_df = _build_returns_frame(clean_df)
    close_outliers = returns_df.filter(pl.col("close_return").abs() > config.abs_return_warning)
    close_jump_abs = pl.col("close_return").abs()
    if config.auto_adjust:
        return _concat_issue_frames(
            [
                _issue_frame(
                    close_outliers,
                    ticker=ticker,
                    severity=_severity_from_threshold(close_jump_abs, config.abs_return_error),
                    issue_type="returns_close_outlier",
                    column="close",
                    message=(
                        "Close return exceeds the configured daily threshold on "
                        "auto-adjusted prices."
                    ),
                    value=pl.col("close_return"),
                )
            ]
        )

    adj_outliers = returns_df.filter(pl.col("adj_close_return").abs() > config.abs_return_warning)
    close_adj_gap = returns_df.filter(
        pl.col("close_return").is_not_null()
        & pl.col("adj_close_return").is_not_null()
        & (
            (pl.col("close_return") - pl.col("adj_close_return")).abs()
            > config.adj_return_gap_warning
        )
    )

    adj_jump_abs = pl.col("adj_close_return").abs()
    gap_abs = (pl.col("close_return") - pl.col("adj_close_return")).abs()

    return _concat_issue_frames(
        [
            _issue_frame(
                close_outliers,
                ticker=ticker,
                severity=pl.when(
                    pl.col("has_corporate_action")
                    & (close_jump_abs > config.abs_return_error)
                )
                .then(pl.lit("WARNING"))
                .when(pl.col("has_corporate_action"))
                .then(pl.lit("INFO"))
                .when(close_jump_abs > config.abs_return_error)
                .then(pl.lit("ERROR"))
                .otherwise(pl.lit("WARNING")),
                issue_type=pl.when(pl.col("has_corporate_action"))
                .then(pl.lit("corporate_action_explained_jump"))
                .otherwise(pl.lit("returns_close_outlier")),
                column="close",
                message=pl.when(pl.col("has_corporate_action"))
                .then(
                    pl.lit(
                        "Close return exceeds the threshold but is likely explained by "
                        "dividends, splits, or capital-gains distributions."
                    )
                )
                .otherwise(pl.lit("Close return exceeds the configured daily threshold.")),
                value=pl.col("close_return"),
            ),
            _issue_frame(
                adj_outliers,
                ticker=ticker,
                severity=_severity_from_threshold(adj_jump_abs, config.abs_return_error),
                issue_type="returns_adj_close_outlier",
                column="adj_close",
                message="Adjusted-close return exceeds the configured daily threshold.",
                value=pl.col("adj_close_return"),
            ),
            _issue_frame(
                close_adj_gap,
                ticker=ticker,
                severity=pl.when(
                    pl.col("has_corporate_action")
                    & (gap_abs > config.adj_return_gap_error)
                )
                .then(pl.lit("WARNING"))
                .when(pl.col("has_corporate_action"))
                .then(pl.lit("INFO"))
                .when(gap_abs > config.adj_return_gap_error)
                .then(pl.lit("ERROR"))
                .otherwise(pl.lit("WARNING")),
                issue_type=pl.when(pl.col("has_corporate_action"))
                .then(pl.lit("corporate_action_close_adj_gap"))
                .otherwise(pl.lit("returns_close_adj_gap")),
                column="adj_close",
                message=pl.when(pl.col("has_corporate_action"))
                .then(
                    pl.lit(
                        "Close and adjusted-close returns diverge materially in a session "
                        "with a corporate action."
                    )
                )
                .otherwise(
                    pl.lit(
                        "Close and adjusted-close returns diverge materially without a "
                        "clear corporate-action explanation."
                    )
                ),
                value=pl.format(
                    "close_return={}, adj_close_return={}",
                    pl.col("close_return"),
                    pl.col("adj_close_return"),
                ),
            ),
        ]
    )


def _summary_row(
    clean_df: pl.DataFrame,
    ticker: str,
    metrics: dict[str, object],
    issues_df: pl.DataFrame,
) -> pl.DataFrame:
    null_count_total = 0 if clean_df.is_empty() else int(sum(clean_df.null_count().row(0)))
    min_date = None if clean_df.is_empty() else clean_df.select(pl.min("date")).item()
    max_date = None if clean_df.is_empty() else clean_df.select(pl.max("date")).item()

    error_types = set(
        issues_df.filter(pl.col("severity") == "ERROR").get_column("issue_type").to_list()
    )
    usable_for_return_analysis = not (
        clean_df.is_empty()
        or any(
            issue_type.startswith(("structural_", "key_", "cross_schema_"))
            for issue_type in error_types
        )
    )
    usable_for_portfolio_construction = usable_for_return_analysis and not any(
        issue_type.startswith(("ohlc_", "returns_", "timeseries_"))
        or issue_type
        in {
            "corporate_invalid_stock_split",
            "corporate_negative_dividend",
            "corporate_negative_capital_gains",
        }
        for issue_type in error_types
    )
    usable_for_basic_risk_analysis = usable_for_portfolio_construction

    error_count = issues_df.filter(pl.col("severity") == "ERROR").height
    warning_count = issues_df.filter(pl.col("severity") == "WARNING").height
    info_count = issues_df.filter(pl.col("severity") == "INFO").height
    if error_count > 0 or not all(
        (
            usable_for_return_analysis,
            usable_for_portfolio_construction,
            usable_for_basic_risk_analysis,
        )
    ):
        verdict = "FAIL"
    elif warning_count > 0:
        verdict = "PASS WITH WARNINGS"
    else:
        verdict = "PASS"

    return pl.DataFrame(
        {
            "ticker": [ticker],
            "raw_row_count": [int(metrics["raw_row_count"])],
            "clean_row_count": [int(metrics["clean_row_count"])],
            "min_date": [min_date],
            "max_date": [max_date],
            "available_columns": [clean_df.columns],
            "null_count_total": [null_count_total],
            "exact_duplicates_removed": [int(metrics["exact_duplicates_removed"])],
            "duplicate_key_rows_removed": [int(metrics["duplicate_key_rows_removed"])],
            "error_count": [error_count],
            "warning_count": [warning_count],
            "info_count": [info_count],
            "usable_for_return_analysis": [usable_for_return_analysis],
            "usable_for_portfolio_construction": [usable_for_portfolio_construction],
            "usable_for_basic_risk_analysis": [usable_for_basic_risk_analysis],
            "final_verdict": [verdict],
        },
        schema=SUMMARY_SCHEMA,
    )


def validate_ticker(
    clean_df: pl.DataFrame,
    metrics: dict[str, object],
    config: PipelineConfig,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    ticker = str(metrics["ticker"])
    issues = _concat_issue_frames(
        [
            _structural_checks(clean_df, ticker, config),
            _key_integrity_checks(clean_df, ticker),
            _ohlc_checks(clean_df, ticker, config),
            _volume_checks(clean_df, ticker, config),
            _corporate_action_checks(clean_df, ticker, config),
            _time_series_checks(clean_df, ticker, metrics, config),
            _return_checks(clean_df, ticker, config),
        ]
    )
    if metrics["exact_duplicates_removed"] > 0:
        issues = _concat_issue_frames(
            [
                issues,
                _scalar_issue(
                    ticker,
                    "INFO",
                    "clean_exact_duplicates_removed",
                    "Exact duplicate rows were removed during cleaning.",
                    value=metrics["exact_duplicates_removed"],
                ),
            ]
        )
    if metrics["duplicate_key_rows_removed"] > 0:
        issues = _concat_issue_frames(
            [
                issues,
                _scalar_issue(
                    ticker,
                    "INFO",
                    "clean_duplicate_keys_resolved",
                    "Duplicate ticker-date rows were resolved deterministically during cleaning.",
                    value=metrics["duplicate_key_rows_removed"],
                ),
            ]
        )

    summary = _summary_row(clean_df, ticker, metrics, issues)
    return issues, summary


def validate_cross_ticker_schema(
    clean_frames: dict[str, pl.DataFrame],
    config: PipelineConfig,
) -> pl.DataFrame:
    if not clean_frames:
        return empty_issues_frame()

    issues: list[pl.DataFrame] = []
    reference_ticker = next(iter(clean_frames))
    reference_schema = clean_frames[reference_ticker].schema
    reference_columns = clean_frames[reference_ticker].columns

    for ticker, frame in clean_frames.items():
        missing_columns = [
            column for column in config.required_clean_columns if column not in frame.columns
        ]
        issues.extend(
            [
                _scalar_issue(
                    ticker,
                    "ERROR",
                    "cross_schema_missing_required_column",
                    (
                        f"Ticker '{ticker}' is missing required column '{column}' relative "
                        "to the cross-ticker schema contract."
                    ),
                    column=column,
                )
                for column in missing_columns
            ]
        )
        if frame.columns != reference_columns:
            issues.append(
                _scalar_issue(
                    ticker,
                    "ERROR",
                    "cross_schema_column_order_mismatch",
                    (
                        f"Ticker '{ticker}' has a different cleaned column order than "
                        f"'{reference_ticker}'."
                    ),
                    value=frame.columns,
                )
            )
        mismatched_columns = [
            column
            for column in set(reference_schema).intersection(frame.schema)
            if reference_schema[column] != frame.schema[column]
        ]
        issues.extend(
            [
                _scalar_issue(
                    ticker,
                    "ERROR",
                    "cross_schema_dtype_mismatch",
                    (
                        f"Ticker '{ticker}' has dtype {frame.schema[column]} for "
                        f"'{column}', expected {reference_schema[column]} from "
                        f"'{reference_ticker}'."
                    ),
                    column=column,
                    value=frame.schema[column],
                )
                for column in mismatched_columns
            ]
        )
    return _concat_issue_frames(issues)


def apply_issue_counts_to_summary(
    summary_df: pl.DataFrame,
    issues_df: pl.DataFrame,
) -> pl.DataFrame:
    if summary_df.is_empty():
        return empty_summary_frame()

    rows: list[dict[str, object]] = []
    for row in summary_df.iter_rows(named=True):
        ticker = row["ticker"]
        ticker_issues = issues_df.filter(pl.col("ticker") == ticker)
        error_count = ticker_issues.filter(pl.col("severity") == "ERROR").height
        warning_count = ticker_issues.filter(pl.col("severity") == "WARNING").height
        info_count = ticker_issues.filter(pl.col("severity") == "INFO").height
        error_types = set(
            ticker_issues.filter(pl.col("severity") == "ERROR").get_column("issue_type").to_list()
        )

        usable_for_return_analysis = bool(row["usable_for_return_analysis"]) and not any(
            issue_type.startswith("cross_schema_") for issue_type in error_types
        )
        usable_for_portfolio_construction = bool(
            row["usable_for_portfolio_construction"]
        ) and usable_for_return_analysis
        usable_for_basic_risk_analysis = bool(
            row["usable_for_basic_risk_analysis"]
        ) and usable_for_portfolio_construction

        if error_count > 0 or not all(
            (
                usable_for_return_analysis,
                usable_for_portfolio_construction,
                usable_for_basic_risk_analysis,
            )
        ):
            final_verdict = "FAIL"
        elif warning_count > 0:
            final_verdict = "PASS WITH WARNINGS"
        else:
            final_verdict = "PASS"

        rows.append(
            {
                **row,
                "error_count": error_count,
                "warning_count": warning_count,
                "info_count": info_count,
                "usable_for_return_analysis": usable_for_return_analysis,
                "usable_for_portfolio_construction": usable_for_portfolio_construction,
                "usable_for_basic_risk_analysis": usable_for_basic_risk_analysis,
                "final_verdict": final_verdict,
            }
        )
    return pl.DataFrame(rows, schema=SUMMARY_SCHEMA).sort("ticker")
