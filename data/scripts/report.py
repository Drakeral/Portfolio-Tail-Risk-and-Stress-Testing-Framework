from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from pathlib import Path

    from config import PipelineConfig


def _issue_count(issues_df: pl.DataFrame, ticker: str, prefix: str) -> int:
    return issues_df.filter(
        (pl.col("ticker") == ticker) & pl.col("issue_type").str.starts_with(prefix)
    ).height


def _top_messages(issues_df: pl.DataFrame, ticker: str, limit: int = 5) -> list[str]:
    rows = (
        issues_df.filter(pl.col("ticker") == ticker)
        .sort(by=["severity", "date"], descending=[False, False], nulls_last=True)
        .head(limit)
        .iter_rows(named=True)
    )
    return [
        (
            f"- `{row['severity']}` `{row['issue_type']}`"
            f"{'' if row['date'] is None else f' on {row['date']}'}: {row['message']}"
        )
        for row in rows
    ]


def _format_table_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value).replace("\n", " ")


def _dataframe_to_markdown_table(df: pl.DataFrame) -> list[str]:
    if df.is_empty():
        return ["_No rows._"]

    columns = df.columns
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| "
        + " | ".join(_format_table_value(value) for value in row)
        + " |"
        for row in df.iter_rows()
    ]
    return [header, separator, *rows]


def _price_mode_lines(config: PipelineConfig) -> list[str]:
    if config.auto_adjust:
        return [
            "- Price mode: `auto-adjusted OHLC`",
            "- `auto_adjust`: `True`",
            (
                "- `close` semantics: adjusted close from yfinance's auto-adjusted "
                "daily OHLC series."
            ),
            (
                "- `adj_close` semantics: set equal to `close` because yfinance omits "
                "vendor `Adj Close` in auto-adjust mode."
            ),
        ]
    return [
        "- Price mode: `raw OHLC + adjusted close`",
        "- `auto_adjust`: `False`",
        "- `close` semantics: vendor raw close.",
        "- `adj_close` semantics: vendor `Adj Close`.",
    ]


def write_validation_report(
    summary_df: pl.DataFrame,
    issues_df: pl.DataFrame,
    output_path: Path,
    config: PipelineConfig,
) -> None:
    lines: list[str] = [
        "# Validation Report",
        "",
        "## Overview",
        "- Purpose: reproducible daily ETF download, cleaning, and validation pipeline.",
        f"- Tickers downloaded: {', '.join(config.tickers)}",
        f"- Source used: `{config.source_name}`",
        f"- Cadence used: `{config.interval}`",
        f"- Start used: `{config.start_date}`",
        f"- End used (exclusive): `{config.resolved_end_date()}`",
        *_price_mode_lines(config),
        "",
        "## Dataset Summary by Ticker",
    ]

    for row in summary_df.sort("ticker").iter_rows(named=True):
        lines.extend(
            [
                f"### {row['ticker']}",
                f"- Raw rows: {row['raw_row_count']}",
                f"- Clean rows: {row['clean_row_count']}",
                f"- Date range: {row['min_date']} to {row['max_date']}",
                f"- Columns available: {', '.join(row['available_columns'])}",
                f"- Total null count: {row['null_count_total']}",
                f"- Exact duplicates removed: {row['exact_duplicates_removed']}",
                f"- Duplicate ticker-date rows removed: {row['duplicate_key_rows_removed']}",
                "",
            ]
        )

    lines.extend(
        [
            "## validation_summary.parquet Table",
            *(
                _dataframe_to_markdown_table(
                    summary_df.sort("ticker").select(
                        "ticker",
                        "raw_row_count",
                        "clean_row_count",
                        "min_date",
                        "max_date",
                        "available_columns",
                        "null_count_total",
                        "exact_duplicates_removed",
                        "duplicate_key_rows_removed",
                        "error_count",
                        "warning_count",
                        "info_count",
                        "usable_for_return_analysis",
                        "usable_for_portfolio_construction",
                        "usable_for_basic_risk_analysis",
                        "final_verdict",
                    )
                )
            ),
            "",
        ]
    )

    lines.append("## Validation Results by Ticker")
    for row in summary_df.sort("ticker").iter_rows(named=True):
        ticker = row["ticker"]
        structural_issue_count = (
            _issue_count(issues_df, ticker, "structural_")
            + _issue_count(issues_df, ticker, "cross_schema_")
            + _issue_count(issues_df, ticker, "key_")
        )
        lines.extend(
            [
                f"### {ticker}",
                f"- Structural issues: {structural_issue_count}",
                f"- OHLC issues: {_issue_count(issues_df, ticker, 'ohlc_')}",
                f"- Volume issues: {_issue_count(issues_df, ticker, 'volume_')}",
                f"- Time-series issues: {_issue_count(issues_df, ticker, 'timeseries_')}",
                f"- Return outliers: {_issue_count(issues_df, ticker, 'returns_')}",
                (
                    "- Corporate-action observations: "
                    f"{_issue_count(issues_df, ticker, 'corporate_')}"
                ),
            ]
        )
        key_messages = _top_messages(issues_df, ticker)
        if key_messages:
            lines.append("- Key findings:")
            lines.extend(key_messages)
        else:
            lines.append("- Key findings: none.")
        lines.append("")

    lines.append("## Severity Summary")
    for row in summary_df.sort("ticker").iter_rows(named=True):
        lines.extend(
            [
                f"### {row['ticker']}",
                f"- ERROR: {row['error_count']}",
                f"- WARNING: {row['warning_count']}",
                f"- INFO: {row['info_count']}",
                "",
            ]
        )

    lines.extend(
        [
            "## issues.parquet Table",
            *(
                _dataframe_to_markdown_table(
                    issues_df.sort(
                        by=["ticker", "severity", "date", "issue_type"],
                        descending=[False, False, False, False],
                        nulls_last=True,
                    ).select(
                        "ticker",
                        "severity",
                        "issue_type",
                        "date",
                        "column",
                        "message",
                        "value",
                    )
                )
            ),
            "",
        ]
    )

    lines.append("## Final Verdict by Ticker")
    for row in summary_df.sort("ticker").iter_rows(named=True):
        lines.extend(
            [
                f"### {row['ticker']}",
                f"- Verdict: {row['final_verdict']}",
                f"- Usable for return analysis: {row['usable_for_return_analysis']}",
                f"- Usable for portfolio construction: {row['usable_for_portfolio_construction']}",
                f"- Usable for basic risk analysis: {row['usable_for_basic_risk_analysis']}",
                "",
            ]
        )

    verdicts = (
        summary_df.get_column("final_verdict").to_list()
        if not summary_df.is_empty()
        else []
    )
    verdict_counter = Counter(verdicts)
    major_issue_types = (
        issues_df.group_by("issue_type")
        .len()
        .sort("len", descending=True)
        .head(5)
        .iter_rows(named=True)
    )
    major_issues_text = ", ".join(
        f"{row['issue_type']} ({row['len']})" for row in major_issue_types
    ) or "none"

    overall_usable = (
        bool(
            summary_df.select(
                pl.all_horizontal(
                    pl.col("usable_for_return_analysis"),
                    pl.col("usable_for_portfolio_construction"),
                    pl.col("usable_for_basic_risk_analysis"),
                ).all()
            ).item()
        )
        if not summary_df.is_empty()
        else False
    )

    lines.extend(
        [
            "## Overall Conclusion",
            (
                "- The daily SPY and AGG datasets are suitable for downstream "
                "portfolio and risk analysis."
                if overall_usable
                else "- The daily SPY and AGG datasets are not fully suitable for downstream "
                "portfolio and risk analysis without addressing the flagged errors."
            ),
            f"- Verdict mix: {dict(verdict_counter)}",
            f"- Main issues found: {major_issues_text}",
            "",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")
