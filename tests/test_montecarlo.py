from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cvar.montecarlo import (
    MonteCarloConfig,
    build_quarterly_return_panel,
    run_monte_carlo_cvar,
)


def _write_public_daily_prices(path, prices: list[tuple[date, float]]) -> None:
    frame = pl.DataFrame(
        {
            "date": [row[0] for row in prices],
            "adj_close": [row[1] for row in prices],
        },
        schema={"date": pl.Date, "adj_close": pl.Float64},
    )
    frame.write_parquet(path)


def _write_private_returns(path, returns: list[tuple[date, float]]) -> None:
    frame = pl.DataFrame(
        {
            "date": [row[0] for row in returns],
            "return_decimal": [row[1] for row in returns],
        },
        schema={"date": pl.Date, "return_decimal": pl.Float64},
    )
    frame.write_parquet(path)


def test_build_quarterly_return_panel_from_local_parquets(tmp_path) -> None:
    final_dir = tmp_path / "final"
    final_dir.mkdir(parents=True)

    _write_public_daily_prices(
        final_dir / "SPY.parquet",
        [
            (date(2020, 3, 31), 100.0),
            (date(2020, 6, 30), 110.0),
            (date(2020, 9, 30), 121.0),
        ],
    )
    _write_public_daily_prices(
        final_dir / "AGG.parquet",
        [
            (date(2020, 3, 31), 100.0),
            (date(2020, 6, 30), 102.0),
            (date(2020, 9, 30), 104.04),
        ],
    )
    _write_private_returns(
        final_dir / "Cambridge_Associates_unsmoothed.parquet",
        [
            (date(2020, 6, 30), 0.05),
            (date(2020, 9, 30), -0.01),
        ],
    )
    _write_private_returns(
        final_dir / "NCREIF.parquet",
        [
            (date(2020, 6, 30), 0.02),
            (date(2020, 9, 30), 0.01),
        ],
    )

    panel = build_quarterly_return_panel(final_dir, use_unsmoothed_cambridge=True)

    assert panel.columns == ["date", "SPY", "AGG", "CAMBRIDGE_ASSOCIATES", "NCREIF"]
    assert panel.height == 2
    assert panel.get_column("SPY").to_list() == pytest.approx([0.1, 0.1])
    assert panel.get_column("AGG").to_list() == pytest.approx([0.02, 0.02])


def test_run_monte_carlo_cvar_reproducible_with_seed() -> None:
    panel = pl.DataFrame(
        {
            "date": [
                date(2020, 6, 30),
                date(2020, 9, 30),
                date(2020, 12, 31),
                date(2021, 3, 31),
                date(2021, 6, 30),
                date(2021, 9, 30),
            ],
            "SPY": [0.04, -0.02, 0.03, 0.05, -0.01, 0.02],
            "AGG": [0.01, 0.0, 0.01, 0.015, -0.005, 0.008],
            "CAMBRIDGE_ASSOCIATES": [0.02, 0.01, 0.03, -0.015, 0.025, 0.018],
            "NCREIF": [0.015, 0.012, 0.01, 0.008, 0.006, 0.009],
        },
        schema={
            "date": pl.Date,
            "SPY": pl.Float64,
            "AGG": pl.Float64,
            "CAMBRIDGE_ASSOCIATES": pl.Float64,
            "NCREIF": pl.Float64,
        },
    )
    config = MonteCarloConfig(confidence=0.95, horizon_quarters=12, n_simulations=5000, seed=7)

    result_one, losses_one = run_monte_carlo_cvar(panel, config)
    result_two, losses_two = run_monte_carlo_cvar(panel, config)

    assert np.allclose(losses_one, losses_two)
    assert result_one.var == result_two.var
    assert result_one.cvar == result_two.cvar
    assert result_one.tail_count == result_two.tail_count


def test_run_monte_carlo_cvar_respects_tail_ordering() -> None:
    panel = pl.DataFrame(
        {
            "date": [
                date(2020, 6, 30),
                date(2020, 9, 30),
                date(2020, 12, 31),
                date(2021, 3, 31),
                date(2021, 6, 30),
                date(2021, 9, 30),
            ],
            "SPY": [0.06, -0.03, 0.01, 0.02, -0.01, 0.04],
            "AGG": [0.02, 0.01, -0.01, 0.0, 0.005, 0.01],
            "CAMBRIDGE_ASSOCIATES": [0.03, -0.01, 0.04, -0.02, 0.01, 0.02],
            "NCREIF": [0.01, 0.005, 0.0, 0.003, 0.004, 0.007],
        },
        schema={
            "date": pl.Date,
            "SPY": pl.Float64,
            "AGG": pl.Float64,
            "CAMBRIDGE_ASSOCIATES": pl.Float64,
            "NCREIF": pl.Float64,
        },
    )

    result, losses = run_monte_carlo_cvar(
        panel,
        MonteCarloConfig(confidence=0.95, horizon_quarters=12, n_simulations=10_000, seed=42),
    )

    assert np.isfinite(losses).all()
    assert np.isfinite(result.var)
    assert np.isfinite(result.cvar)
    assert result.cvar >= result.var
    assert result.tail_count > 0


def test_real_data_smoke_if_artifacts_exist() -> None:
    repo_final_dir = Path("/Users/rahulthaker/Desktop/FE5211-VaR/data/final")
    if not repo_final_dir.exists():
        pytest.skip("Local final dataset artifacts are not available.")

    required_paths = [
        repo_final_dir / "SPY.parquet",
        repo_final_dir / "AGG.parquet",
        repo_final_dir / "Cambridge_Associates_unsmoothed.parquet",
        repo_final_dir / "NCREIF.parquet",
    ]
    if not all(path.exists() for path in required_paths):
        pytest.skip("Local final dataset artifacts are incomplete.")

    panel = build_quarterly_return_panel(repo_final_dir, use_unsmoothed_cambridge=True)
    result, _losses = run_monte_carlo_cvar(
        panel,
        MonteCarloConfig(confidence=0.95, horizon_quarters=12, n_simulations=2000, seed=99),
    )

    assert panel.height > 0
    assert np.isfinite(result.var)
    assert np.isfinite(result.cvar)
