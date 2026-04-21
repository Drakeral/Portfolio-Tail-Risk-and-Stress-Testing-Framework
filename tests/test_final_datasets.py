from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from finalize import PRIVATE_ASSET_SPECS, build_private_asset_frame, materialize_final_datasets
import polars as pl

from config import DEFAULT_CONFIG

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "Private_Asset_Returns.ipynb"


def test_build_private_asset_frame_preserves_ncreif_comments() -> None:
    spec = next(spec for spec in PRIVATE_ASSET_SPECS if spec.ticker == "NCREIF")

    frame = build_private_asset_frame(spec, NOTEBOOK_PATH)

    assert frame.height == 96
    assert frame.columns == [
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
    ]
    crisis_row = frame.filter((pl.col("year") == 2008) & (pl.col("quarter") == 4)).row(
        0,
        named=True,
    )
    assert crisis_row["return_pct"] == -6.0
    assert crisis_row["period_context"] == "GFC"
    assert crisis_row["source"] == "Approximated from NCREIF published data (ncreif.org)"
    assert crisis_row["notebook_header_comments"] == [
        "NCREIF NPI approximate quarterly total returns (%)",
        "Source: Approximated from NCREIF published data (ncreif.org)",
    ]


def test_build_private_asset_frame_preserves_cambridge_summary_comments() -> None:
    spec = next(
        spec
        for spec in PRIVATE_ASSET_SPECS
        if spec.ticker == "Cambridge Associates US Private Equity Index"
    )

    frame = build_private_asset_frame(spec, NOTEBOOK_PATH)

    assert frame.height == 96
    vintage_row = frame.filter((pl.col("year") == 2021) & (pl.col("quarter") == 2)).row(
        0,
        named=True,
    )
    assert vintage_row["return_pct"] == 12.5
    assert vintage_row["period_context"] == "extraordinary vintage year"
    assert (
        vintage_row["series_measure_comment"]
        == "Approximate quarterly pooled net returns (%)"
    )
    assert "2021≈+53%" in vintage_row["key_annual_figures_comment"]


def test_materialize_final_datasets_writes_all_four_assets(tmp_path: Path) -> None:
    override_config = replace(DEFAULT_CONFIG, final_dir=tmp_path)

    outputs = materialize_final_datasets(override_config)

    assert set(outputs) == {
        "SPY",
        "AGG",
        "NCREIF",
        "Cambridge Associates US Private Equity Index",
    }
    for path in outputs.values():
        assert path.exists()

    spy = pl.read_parquet(tmp_path / "SPY.parquet")
    agg = pl.read_parquet(tmp_path / "AGG.parquet")
    ncreif = pl.read_parquet(tmp_path / "NCREIF.parquet")
    cambridge = pl.read_parquet(tmp_path / "Cambridge_Associates_US_Private_Equity_Index.parquet")

    assert spy.height > 0
    assert agg.height > 0
    assert ncreif.height == 96
    assert cambridge.height == 96
