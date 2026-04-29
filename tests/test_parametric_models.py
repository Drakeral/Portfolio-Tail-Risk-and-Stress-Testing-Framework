from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from parametric_models import fit_parametric_models


def _quarter_end_date(year: int, quarter: int) -> date:
    return {
        1: date(year, 3, 31),
        2: date(year, 6, 30),
        3: date(year, 9, 30),
        4: date(year, 12, 31),
    }[quarter]


def _sample_frame() -> pl.DataFrame:
    rng = np.random.default_rng(42)
    values = rng.normal(loc=0.01, scale=0.03, size=120).tolist()
    dates = [
        _quarter_end_date(2000 + index // 4, index % 4 + 1)
        for index in range(len(values))
    ]
    return pl.DataFrame(
        {
            "date": dates,
            "ticker": ["TEST"] * len(values),
            "series_name": ["Synthetic Test Series"] * len(values),
            "series_type": ["asset"] * len(values),
            "source": ["test"] * len(values),
            "return_decimal": values,
        }
    )


def test_fit_parametric_models_returns_expected_schema() -> None:
    result = fit_parametric_models(_sample_frame(), confidence_levels=(0.95,), horizon_periods=12)

    assert result.height == 4
    assert set(result.get_column("model_name").to_list()) == {
        "Gaussian",
        "Student-t",
        "GARCH(1,1)",
        "GJR-GARCH(1,1)",
    }
    assert set(result.get_column("status").to_list()) == {"ok"}
    assert all(value >= 0 for value in result.get_column("var_loss").to_list())
    assert all(value >= 0 for value in result.get_column("cvar_loss").to_list())
    assert all(value is None for value in result.get_column("error_message").to_list())


def test_fit_parametric_models_rejects_invalid_confidence_level() -> None:
    try:
        fit_parametric_models(_sample_frame(), confidence_levels=(1.2,), horizon_periods=12)
    except ValueError as exc:
        assert "Confidence level" in str(exc)
    else:  # pragma: no cover - defensive.
        raise AssertionError("Expected invalid confidence level to raise ValueError.")
