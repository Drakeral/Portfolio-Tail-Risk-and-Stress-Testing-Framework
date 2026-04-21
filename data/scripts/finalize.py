from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import json
import re
from typing import TYPE_CHECKING

from io_utils import read_parquet, write_parquet_atomic
import polars as pl

from config import DEFAULT_CONFIG, PROJECT_ROOT

if TYPE_CHECKING:
    import logging
    from pathlib import Path

    from config import PipelineConfig

PUBLIC_FINAL_TICKERS = ("SPY", "AGG")
QUARTERS_PER_YEAR = 4
QUARTER_END_DATES = {
    1: (3, 31),
    2: (6, 30),
    3: (9, 30),
    4: (12, 31),
}
SEPARATOR_PATTERN = re.compile(r"^-{3,}$")
YEAR_HEADER_PATTERN = re.compile(r"^(?P<year>\d{4})(?:\s*\((?P<context>[^)]+)\))?$")
NUMBER_PATTERN = re.compile(r"[-+]?\d+(?:\.\d+)?")


@dataclass(frozen=True, slots=True)
class PrivateAssetSpec:
    """Configuration describing one private-asset series embedded in the notebook."""

    notebook_variable: str
    ticker: str
    filename: str
    asset_class: str


@dataclass(slots=True)
class ParseState:
    """Mutable parser state while converting one notebook cell into quarterly rows."""

    current_year: int | None = None
    current_quarter: int = 0
    notebook_year_comment: str | None = None
    period_context: str | None = None


PRIVATE_ASSET_SPECS = (
    PrivateAssetSpec(
        notebook_variable="ncreif_raw",
        ticker="NCREIF",
        filename="NCREIF.parquet",
        asset_class="real_estate",
    ),
    PrivateAssetSpec(
        notebook_variable="pe_raw",
        ticker="Cambridge Associates US Private Equity Index",
        filename="Cambridge_Associates_US_Private_Equity_Index.parquet",
        asset_class="private_equity",
    ),
)
PRIVATE_FINAL_COLUMNS = (
    "date",
    "year",
    "quarter",
    "quarter_label",
    "return_pct",
    "return_decimal",
    "ticker",
    "asset_class",
    "frequency",
    "series_title",
    "series_measure_comment",
    "source",
    "source_comment",
    "key_annual_figures_comment",
    "data_origin",
    "notebook_variable",
    "notebook_header_comments",
    "notebook_year_comment",
    "period_context",
)


def _quarter_end_date(year: int, quarter: int) -> date:
    month, day = QUARTER_END_DATES[quarter]
    return date(year, month, day)


def _header_metadata(
    header_comments: list[str],
) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    series_title = header_comments[0] if header_comments else None
    source_comment = next(
        (comment for comment in header_comments if comment.startswith("Source:")),
        None,
    )
    series_measure_comment = next(
        (
            comment
            for comment in header_comments[1:]
            if not comment.startswith("Source:")
            and not comment.startswith("Key annual figures")
        ),
        None,
    )
    key_figures_index = next(
        (
            index
            for index, comment in enumerate(header_comments)
            if comment.startswith("Key annual figures")
        ),
        None,
    )
    key_annual_figures_comment = (
        " ".join(header_comments[key_figures_index:])
        if key_figures_index is not None
        else None
    )
    source = (
        source_comment.removeprefix("Source:").strip()
        if source_comment is not None
        else "Private_Asset_Returns.ipynb"
    )
    return series_title, series_measure_comment, source, source_comment, key_annual_figures_comment


def _load_notebook(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_code_cell_lines(notebook_path: Path, variable_name: str) -> list[str]:
    notebook = _load_notebook(notebook_path)
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source_lines = cell.get("source", [])
        if any(f"{variable_name} = [" in line for line in source_lines):
            return source_lines
    msg = f"Could not find {variable_name} in {notebook_path}."
    raise ValueError(msg)


def _append_header_comment(stripped_line: str, header_comments: list[str]) -> None:
    if not stripped_line.startswith("#"):
        return
    comment = stripped_line.removeprefix("#").strip()
    if comment and not SEPARATOR_PATTERN.fullmatch(comment):
        header_comments.append(comment)


def _parse_year_header(comment: str, ticker: str) -> tuple[int, str, str | None]:
    match = YEAR_HEADER_PATTERN.fullmatch(comment)
    if match is None:
        msg = f"Unexpected in-list comment for {ticker}: {comment}"
        raise ValueError(msg)
    return int(match.group("year")), comment, match.group("context")


def _build_quarter_rows(
    spec: PrivateAssetSpec,
    stripped_line: str,
    state: ParseState,
) -> tuple[list[dict[str, object]], int]:
    values = [float(value) for value in NUMBER_PATTERN.findall(stripped_line)]
    if state.current_year is None:
        msg = f"Encountered values before a year header for {spec.ticker}."
        raise ValueError(msg)

    rows: list[dict[str, object]] = []
    for value in values:
        state.current_quarter += 1
        if state.current_quarter > QUARTERS_PER_YEAR:
            msg = (
                f"Found more than four quarterly values for {spec.ticker} "
                f"in {state.current_year}."
            )
            raise ValueError(msg)
        rows.append(
            {
                "date": _quarter_end_date(state.current_year, state.current_quarter),
                "year": state.current_year,
                "quarter": state.current_quarter,
                "quarter_label": f"{state.current_year}Q{state.current_quarter}",
                "return_pct": value,
                "return_decimal": value / 100.0,
                "ticker": spec.ticker,
                "asset_class": spec.asset_class,
                "frequency": "quarterly",
                "notebook_year_comment": state.notebook_year_comment,
                "period_context": state.period_context,
            }
        )
    return rows, state.current_quarter


def _validate_quarterly_counts(frame: pl.DataFrame, spec: PrivateAssetSpec) -> None:
    yearly_counts = frame.group_by("year").len()
    invalid_years = yearly_counts.filter(pl.col("len") != QUARTERS_PER_YEAR)
    if invalid_years.is_empty():
        return
    msg = f"Expected four quarterly observations per year for {spec.ticker}."
    raise ValueError(msg)


def build_private_asset_frame(spec: PrivateAssetSpec, notebook_path: Path) -> pl.DataFrame:
    lines = _find_code_cell_lines(notebook_path, spec.notebook_variable)
    header_comments: list[str] = []
    rows: list[dict[str, object]] = []
    in_list = False
    state = ParseState()

    for raw_line in lines:
        stripped = raw_line.strip()
        if not in_list:
            _append_header_comment(stripped, header_comments)
            if f"{spec.notebook_variable} = [" in stripped:
                in_list = True
            continue

        if stripped in {"]", "],"}:
            break
        if not stripped:
            continue
        if stripped.startswith("#"):
            comment = stripped.removeprefix("#").strip()
            current_year, notebook_year_comment, period_context = _parse_year_header(
                comment,
                spec.ticker,
            )
            state.current_year = current_year
            state.current_quarter = 0
            state.notebook_year_comment = notebook_year_comment
            state.period_context = period_context
            continue

        quarter_rows, _ = _build_quarter_rows(
            spec,
            stripped,
            state,
        )
        rows.extend(quarter_rows)

    frame = pl.DataFrame(rows)
    if frame.is_empty():
        msg = f"No quarterly rows were parsed for {spec.ticker}."
        raise ValueError(msg)

    _validate_quarterly_counts(frame, spec)

    (
        series_title,
        series_measure_comment,
        source,
        source_comment,
        key_annual_figures_comment,
    ) = _header_metadata(header_comments)
    return frame.with_columns(
        pl.lit(series_title).alias("series_title"),
        pl.lit(series_measure_comment).alias("series_measure_comment"),
        pl.lit(source).alias("source"),
        pl.lit(source_comment).alias("source_comment"),
        pl.lit(key_annual_figures_comment).alias("key_annual_figures_comment"),
        pl.lit(notebook_path.name).alias("data_origin"),
        pl.lit(spec.notebook_variable).alias("notebook_variable"),
        pl.lit(header_comments).alias("notebook_header_comments"),
    ).select(*PRIVATE_FINAL_COLUMNS)


def _copy_public_final_dataset(
    ticker: str,
    config: PipelineConfig,
    logger: logging.Logger | None,
) -> Path:
    clean_path = config.clean_path(ticker)
    if not clean_path.exists():
        msg = f"Missing cleaned parquet for {ticker}: {clean_path}"
        raise FileNotFoundError(msg)

    final_path = config.final_dir / f"{ticker}.parquet"
    write_parquet_atomic(read_parquet(clean_path), final_path)
    if logger is not None:
        logger.info(
            "Wrote final parquet for %s to %s.",
            ticker,
            final_path,
            extra={"stage": "finalize", "ticker": ticker},
        )
    return final_path


def materialize_final_datasets(
    config: PipelineConfig,
    logger: logging.Logger | None = None,
) -> dict[str, Path]:
    outputs: dict[str, Path] = {}
    for ticker in PUBLIC_FINAL_TICKERS:
        outputs[ticker] = _copy_public_final_dataset(ticker, config, logger)

    notebook_path = PROJECT_ROOT / "Private_Asset_Returns.ipynb"
    for spec in PRIVATE_ASSET_SPECS:
        frame = build_private_asset_frame(spec, notebook_path)
        final_path = config.final_dir / spec.filename
        write_parquet_atomic(frame, final_path)
        outputs[spec.ticker] = final_path
        if logger is not None:
            logger.info(
                "Wrote final parquet for %s to %s.",
                spec.ticker,
                final_path,
                extra={"stage": "finalize", "ticker": spec.ticker},
            )
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Materialize the final asset parquet files under data/final.",
    )
    parser.parse_args()
    materialize_final_datasets(DEFAULT_CONFIG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
