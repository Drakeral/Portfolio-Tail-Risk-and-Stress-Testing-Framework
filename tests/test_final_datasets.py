from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import TYPE_CHECKING

from finalize import (
    PRIVATE_ASSET_SPECS,
    PRIVATE_FINAL_COLUMNS,
    build_private_asset_frame,
    materialize_final_datasets,
)
import polars as pl

from config import DEFAULT_CONFIG
from src.config import DEFAULT_CONFIG as WORKFLOW_DEFAULT_CONFIG
from src.data_loader import _infer_asset_key, discover_asset_files, load_asset_frames
from src.preprocess import build_reported_quarterly_panel

if TYPE_CHECKING:
    from pathlib import Path


PUBLIC_FINAL_COLUMNS = list(DEFAULT_CONFIG.expected_clean_dtypes)


def test_build_private_asset_frame_builds_ncreif_from_given_module() -> None:
    spec = next(spec for spec in PRIVATE_ASSET_SPECS if spec.series_name == "NCREIF")

    frame = build_private_asset_frame(spec)

    assert frame.height == 96
    assert frame.columns == list(PRIVATE_FINAL_COLUMNS)
    crisis_row = frame.filter((pl.col("year") == 2008) & (pl.col("quarter") == 4)).row(
        0,
        named=True,
    )
    assert crisis_row["ticker"] == "NCREIF"
    assert crisis_row["asset_name"] == "NCREIF Property Index"
    assert crisis_row["return_pct"] == -6.0
    assert crisis_row["period_context"] == "GFC"
    assert crisis_row["data_origin"] == "NCREIF.py"


def test_build_private_asset_frame_builds_cambridge_from_given_module() -> None:
    spec = next(
        spec
        for spec in PRIVATE_ASSET_SPECS
        if spec.series_name == "Cambridge Associates US Private Equity Index"
    )

    frame = build_private_asset_frame(spec)

    assert frame.height == 96
    assert frame.columns == list(PRIVATE_FINAL_COLUMNS)
    vintage_row = frame.filter((pl.col("year") == 2021) & (pl.col("quarter") == 2)).row(
        0,
        named=True,
    )
    assert vintage_row["ticker"] == "CAMBRIDGE_ASSOCIATES"
    assert vintage_row["asset_name"] == "Cambridge Associates US Private Equity Index"
    assert vintage_row["return_pct"] == 12.5
    assert vintage_row["period_context"] == "extraordinary vintage year"
    assert vintage_row["data_origin"] == "Cambridge_Associates.py"


def test_materialize_final_datasets_writes_all_four_assets(tmp_path: Path) -> None:
    final_dir = tmp_path / "data" / "final"
    override_config = replace(DEFAULT_CONFIG, final_dir=final_dir)

    outputs = materialize_final_datasets(override_config)

    assert set(outputs) == {
        "SPY",
        "AGG",
        "NCREIF",
        "Cambridge Associates US Private Equity Index",
    }
    for path in outputs.values():
        assert path.exists()

    spy = pl.read_parquet(final_dir / "SPY.parquet")
    agg = pl.read_parquet(final_dir / "AGG.parquet")
    ncreif = pl.read_parquet(final_dir / "NCREIF.parquet")
    cambridge = pl.read_parquet(final_dir / "Cambridge_Associates.parquet")

    assert spy.height > 0
    assert agg.height > 0
    assert ncreif.height == 96
    assert cambridge.height == 96
    assert spy.columns == PUBLIC_FINAL_COLUMNS
    assert agg.columns == PUBLIC_FINAL_COLUMNS
    assert ncreif.columns == list(PRIVATE_FINAL_COLUMNS)
    assert cambridge.columns == list(PRIVATE_FINAL_COLUMNS)


def test_materialized_datasets_feed_src_workflow(tmp_path: Path) -> None:
    final_dir = tmp_path / "data" / "final"
    pipeline_config = replace(DEFAULT_CONFIG, final_dir=final_dir)
    materialize_final_datasets(pipeline_config)

    workflow_config = replace(WORKFLOW_DEFAULT_CONFIG, project_root=tmp_path)
    asset_files = discover_asset_files(workflow_config)
    asset_frames = load_asset_frames(asset_files)
    panel = build_reported_quarterly_panel(asset_frames, workflow_config)

    assert list(asset_files) == ["SPY", "AGG", "PRIVATE_EQUITY", "REAL_ESTATE"]
    assert panel.columns == ["date", "SPY", "AGG", "PRIVATE_EQUITY", "REAL_ESTATE"]
    assert panel.height > 0
    assert panel.get_column("date").min() == date(2003, 12, 31)
    assert panel.get_column("date").max() == date(2023, 12, 31)


def test_infer_asset_key_supports_cambridge_filename_with_underscores() -> None:
    assert _infer_asset_key("Cambridge_Associates") == "PRIVATE_EQUITY"
