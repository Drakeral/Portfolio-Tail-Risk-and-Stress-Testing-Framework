from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from cvar.montecarlo import (
    MonteCarloConfig,
    block_size_sensitivity,
    cvar_confidence_interval,
    run_monte_carlo_cvar,
)
from cvar.montecarlo.config import ASSET_COLUMNS


def _make_panel(n: int = 30) -> pl.DataFrame:
    quarter_ends = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
    dates: list[date] = []
    y, q = 2000, 1
    for _ in range(n):
        month, day = quarter_ends[q]
        dates.append(date(y, month, day))
        q = q % 4 + 1
        if q == 1:
            y += 1

    rng = np.random.default_rng(42)
    return pl.DataFrame(
        {
            "date": dates,
            "SPY": rng.normal(0.02, 0.05, n).tolist(),
            "AGG": rng.normal(0.005, 0.01, n).tolist(),
            "CAMBRIDGE_ASSOCIATES": rng.normal(0.03, 0.06, n).tolist(),
            "NCREIF": rng.normal(0.02, 0.02, n).tolist(),
        },
        schema={
            "date": pl.Date,
            "SPY": pl.Float64,
            "AGG": pl.Float64,
            "CAMBRIDGE_ASSOCIATES": pl.Float64,
            "NCREIF": pl.Float64,
        },
    )


# ---------------------------------------------------------------------------
# Marginal / component CVaR (via MonteCarloResult)
# ---------------------------------------------------------------------------

def test_marginal_cvar_length() -> None:
    panel = _make_panel()
    config = MonteCarloConfig(n_simulations=1000, seed=1)
    result, _ = run_monte_carlo_cvar(panel, config)
    assert len(result.marginal_cvar) == len(ASSET_COLUMNS)
    assert len(result.component_cvar) == len(ASSET_COLUMNS)


def test_component_cvar_sums_to_cvar() -> None:
    panel = _make_panel()
    config = MonteCarloConfig(n_simulations=5000, seed=1)
    result, _ = run_monte_carlo_cvar(panel, config)
    assert sum(result.component_cvar) == pytest.approx(result.cvar, rel=0.05)


def test_fitted_df_none_for_gaussian() -> None:
    panel = _make_panel()
    result, _ = run_monte_carlo_cvar(panel, MonteCarloConfig(n_simulations=500, seed=1, engine="gaussian"))
    assert result.fitted_df is None


def test_fitted_df_positive_for_student_t() -> None:
    panel = _make_panel()
    result, _ = run_monte_carlo_cvar(panel, MonteCarloConfig(n_simulations=500, seed=1, engine="student_t"))
    assert result.fitted_df is not None
    assert result.fitted_df > 2.0


# ---------------------------------------------------------------------------
# Bootstrap confidence interval
# ---------------------------------------------------------------------------

def test_ci_lower_less_than_upper() -> None:
    panel = _make_panel()
    config = MonteCarloConfig(n_simulations=500, seed=1)
    lo, hi = cvar_confidence_interval(panel, config, n_resamples=50, seed=0)
    assert lo < hi


def test_ci_contains_finite_bounds() -> None:
    panel = _make_panel()
    config = MonteCarloConfig(n_simulations=500, seed=1)
    lo, hi = cvar_confidence_interval(panel, config, n_resamples=50, seed=0)
    assert np.isfinite(lo)
    assert np.isfinite(hi)


# ---------------------------------------------------------------------------
# Block size sensitivity
# ---------------------------------------------------------------------------

def test_block_size_sensitivity_keys() -> None:
    panel = _make_panel()
    sizes = [1, 4, 8]
    result = block_size_sensitivity(panel, block_sizes=sizes, n_simulations=500)
    assert set(result.keys()) == set(sizes)


def test_block_size_sensitivity_values_finite() -> None:
    panel = _make_panel()
    result = block_size_sensitivity(panel, block_sizes=[1, 4], n_simulations=500)
    assert all(np.isfinite(v) for v in result.values())


def test_block_size_1_differs_from_8() -> None:
    panel = _make_panel()
    result = block_size_sensitivity(panel, block_sizes=[1, 8], n_simulations=2000)
    assert result[1] != result[8]
