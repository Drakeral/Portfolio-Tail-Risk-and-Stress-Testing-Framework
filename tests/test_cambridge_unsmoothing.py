from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date
import math

from config import DEFAULT_CONFIG
from finalize import materialize_final_datasets
import polars as pl
import run_pipeline

from data.smooth import materialize_cambridge_unsmoothing

EXPECTED_UNSMOOTHED_SCHEMA = {
    "date": pl.Date,
    "ticker": pl.String,
    "asset_name": pl.String,
    "year": pl.Int64,
    "quarter": pl.Int64,
    "quarter_label": pl.String,
    "reported_return_pct": pl.Float64,
    "reported_return_decimal": pl.Float64,
    "reported_return_lag1": pl.Float64,
    "unsmoothed_return_pct": pl.Float64,
    "unsmoothed_return_decimal": pl.Float64,
    "alpha_hat": pl.Float64,
    "intercept_hat": pl.Float64,
    "method": pl.String,
    "source_file": pl.String,
    "data_origin": pl.String,
    "period_context": pl.String,
}
EXPECTED_ALPHA = 0.7902986250128998
EXPECTED_ANNUALIZED_VOL_BEFORE = 0.0857551032764927
EXPECTED_ANNUALIZED_VOL_AFTER = 0.24862953421227282
EXPECTED_VOL_RATIO = 2.8992972396131145


def _build_temp_config(tmp_path) -> object:
    temp_root = tmp_path / "artifacts"
    return replace(
        DEFAULT_CONFIG,
        final_dir=temp_root / "data" / "final",
        smooth_dir=temp_root / "data" / "smooth",
        reports_dir=temp_root / "data" / "reports",
        logs_dir=temp_root / "data" / "logs",
    )


def test_materialize_cambridge_unsmoothing_writes_expected_outputs(tmp_path) -> None:
    config = _build_temp_config(tmp_path)
    materialize_final_datasets(config)

    outputs = materialize_cambridge_unsmoothing(config)

    assert set(outputs) == {
        "unsmoothed_parquet",
        "report",
        "return_comparison_figure",
        "growth_of_one_figure",
        "distribution_figure",
    }
    for path in outputs.values():
        assert path.exists()
        if path.suffix == ".png":
            assert path.stat().st_size > 0

    frame = pl.read_parquet(config.cambridge_unsmoothed_final_path)
    assert frame.height == 95
    assert frame.schema == EXPECTED_UNSMOOTHED_SCHEMA
    assert frame.get_column("date").min() == date(2000, 6, 30)
    assert frame.get_column("ticker").unique().to_list() == ["CAMBRIDGE_ASSOCIATES"]
    assert frame.get_column("method").unique().to_list() == ["Fisher-Geltner-Webb"]
    assert frame.get_column("source_file").unique().to_list() == ["Cambridge_Associates.parquet"]

    alpha_hat = frame.get_column("alpha_hat").item(0)
    annualized_vol_before = (
        frame.get_column("reported_return_decimal").to_numpy().std(ddof=1) * (4.0**0.5)
    )
    annualized_vol_after = (
        frame.get_column("unsmoothed_return_decimal").to_numpy().std(ddof=1) * (4.0**0.5)
    )

    assert math.isclose(alpha_hat, EXPECTED_ALPHA, rel_tol=0.0, abs_tol=1e-15)
    assert abs(annualized_vol_before - EXPECTED_ANNUALIZED_VOL_BEFORE) < 1e-12
    assert abs(annualized_vol_after - EXPECTED_ANNUALIZED_VOL_AFTER) < 1e-12
    assert abs((annualized_vol_after / annualized_vol_before) - EXPECTED_VOL_RATIO) < 1e-12

    report_text = config.smooth_report_path.read_text(encoding="utf-8")
    assert "Fisher-Geltner-Webb" in report_text
    assert "Annualised volatility rises" in report_text
    assert "figures/cambridge_return_comparison.png" in report_text
    assert "figures/cambridge_growth_of_1.png" in report_text
    assert "figures/cambridge_distribution_comparison.png" in report_text


def test_run_pipeline_materializes_cambridge_unsmoothing(tmp_path, monkeypatch) -> None:
    config = _build_temp_config(tmp_path)
    args = argparse.Namespace(
        force=False,
        tickers=None,
        start=None,
        end=None,
        auto_adjust=None,
    )

    monkeypatch.setattr(run_pipeline, "_parse_args", lambda: args)
    monkeypatch.setattr(run_pipeline, "_build_config", lambda parsed_args: config)

    exit_code = run_pipeline.main()

    assert exit_code == 0
    assert config.cambridge_unsmoothed_final_path.exists()
    assert config.smooth_report_path.exists()
    assert (config.smooth_figures_dir / "cambridge_return_comparison.png").exists()
    assert (config.smooth_figures_dir / "cambridge_growth_of_1.png").exists()
    assert (config.smooth_figures_dir / "cambridge_distribution_comparison.png").exists()
