from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from cvar.montecarlo import MonteCarloConfig
from cvar.montecarlo.backtest import BacktestResult, compare_engines, rolling_window_backtest


def _make_panel(n: int = 30) -> pl.DataFrame:
    """Synthetic quarterly return panel with n rows."""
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


def _fast_config(engine: str = "gaussian") -> MonteCarloConfig:
    return MonteCarloConfig(confidence=0.95, n_simulations=1000, seed=7, engine=engine)


def test_step_count() -> None:
    panel = _make_panel(25)
    result = rolling_window_backtest(panel, _fast_config(), min_calibration_rows=15)
    assert result.n_test == 10


def test_violation_rate_bounded() -> None:
    panel = _make_panel(25)
    result = rolling_window_backtest(panel, _fast_config(), min_calibration_rows=15)
    assert 0.0 <= result.violation_rate <= 1.0


def test_kupiec_p_value_in_range() -> None:
    panel = _make_panel(25)
    result = rolling_window_backtest(panel, _fast_config(), min_calibration_rows=15)
    assert 0.0 <= result.kupiec_p_value <= 1.0


def test_quantile_loss_non_negative() -> None:
    panel = _make_panel(25)
    result = rolling_window_backtest(panel, _fast_config(), min_calibration_rows=15)
    assert result.mean_quantile_loss >= 0.0


def test_series_lengths_match_n_test() -> None:
    panel = _make_panel(25)
    result = rolling_window_backtest(panel, _fast_config(), min_calibration_rows=15)
    assert len(result.predicted_var) == result.n_test
    assert len(result.predicted_es) == result.n_test
    assert len(result.actual_loss) == result.n_test


def test_predicted_var_positive() -> None:
    panel = _make_panel(25)
    result = rolling_window_backtest(panel, _fast_config(), min_calibration_rows=15)
    assert (result.predicted_var > 0).all()


def test_raises_when_min_cal_too_large() -> None:
    panel = _make_panel(10)
    with pytest.raises(ValueError, match="min_calibration_rows"):
        rolling_window_backtest(panel, _fast_config(), min_calibration_rows=10)


def test_all_three_engines_run() -> None:
    panel = _make_panel(25)
    for engine in ["gaussian", "block_bootstrap", "student_t"]:
        result = rolling_window_backtest(panel, _fast_config(engine), min_calibration_rows=15)
        assert isinstance(result, BacktestResult)
        assert result.engine == engine


def test_compare_engines_returns_all_three() -> None:
    panel = _make_panel(25)
    results = compare_engines(panel, n_simulations=500, min_calibration_rows=15)
    assert len(results) == 3
    assert {r.engine for r in results} == {"gaussian", "block_bootstrap", "student_t"}


def test_compare_engines_quantile_loss_finite() -> None:
    panel = _make_panel(25)
    results = compare_engines(panel, n_simulations=500, min_calibration_rows=15)
    assert all(np.isfinite(r.mean_quantile_loss) for r in results)


def test_christoffersen_p_value_in_range() -> None:
    panel = _make_panel(25)
    result = rolling_window_backtest(panel, _fast_config(), min_calibration_rows=15)
    assert 0.0 <= result.christoffersen_p_value <= 1.0


def test_cc_p_value_in_range() -> None:
    panel = _make_panel(25)
    result = rolling_window_backtest(panel, _fast_config(), min_calibration_rows=15)
    assert 0.0 <= result.cc_p_value <= 1.0


def test_cc_lr_equals_sum_of_components() -> None:
    panel = _make_panel(25)
    result = rolling_window_backtest(panel, _fast_config(), min_calibration_rows=15)
    assert abs(result.cc_lr - (result.kupiec_lr + result.christoffersen_lr)) < 1e-9


def test_predicted_es_ge_predicted_var() -> None:
    panel = _make_panel(25)
    result = rolling_window_backtest(panel, _fast_config(), min_calibration_rows=15)
    assert (result.predicted_es >= result.predicted_var - 1e-9).all()


def test_mcneil_frey_none_or_finite() -> None:
    panel = _make_panel(25)
    result = rolling_window_backtest(panel, _fast_config(), min_calibration_rows=15)
    if result.mcneil_frey_t_stat is not None:
        assert np.isfinite(result.mcneil_frey_t_stat)
        assert 0.0 <= result.mcneil_frey_p_value <= 1.0
    else:
        assert result.mcneil_frey_p_value is None
