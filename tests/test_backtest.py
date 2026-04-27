"""Tests for src.core.backtest rolling-window VaR/ES backtest."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import polars as pl
import pytest

from src.core.backtest import (
    BacktestResult,
    _christoffersen_ind,
    _kupiec_lr,
    compare_models,
    rolling_window_backtest,
)
from src.core.config import DEFAULT_CONFIG
from src.core.types import DataBundle


def _make_data(n: int = 30) -> DataBundle:
    """Synthetic DataBundle with n quarterly observations."""
    quarter_ends = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
    dates: list[date] = []
    y, q = 2000, 1
    for _ in range(n):
        m, d = quarter_ends[q]
        dates.append(date(y, m, d))
        q = q % 4 + 1
        if q == 1:
            y += 1

    rng = np.random.default_rng(42)
    returns = np.column_stack(
        [
            rng.normal(0.02, 0.05, n),
            rng.normal(0.005, 0.01, n),
            rng.normal(0.03, 0.06, n),
            rng.normal(0.02, 0.02, n),
        ]
    )
    asset_names = ("SPY", "AGG", "PRIVATE_EQUITY", "REAL_ESTATE")
    display_names = ("US Equities", "US Bonds", "US Private Equity", "US Real Estate")
    frame = pl.DataFrame(
        {"date": dates, **{name: returns[:, i].tolist() for i, name in enumerate(asset_names)}},
        schema={"date": pl.Date, **dict.fromkeys(asset_names, pl.Float64)},
    )
    np.array([0.40, 0.20, 0.25, 0.15])
    return DataBundle(
        asset_names=asset_names,
        display_names=display_names,
        dates=np.array(dates),
        returns=returns,
        frame=frame,
        data_files={},
        return_columns={},
    )


def _fast_config():
    return replace(DEFAULT_CONFIG, simulation=replace(DEFAULT_CONFIG.simulation, n_scenarios=500))


def test_step_count() -> None:
    result = rolling_window_backtest(
        _make_data(25), "gaussian", _fast_config(), min_calibration_rows=15
    )
    assert result.n_test == 10


def test_violation_rate_bounded() -> None:
    result = rolling_window_backtest(
        _make_data(25), "gaussian", _fast_config(), min_calibration_rows=15
    )
    assert 0.0 <= result.violation_rate <= 1.0


def test_series_lengths_match_n_test() -> None:
    result = rolling_window_backtest(
        _make_data(25), "gaussian", _fast_config(), min_calibration_rows=15
    )
    assert len(result.predicted_var) == result.n_test
    assert len(result.predicted_es) == result.n_test
    assert len(result.actual_loss) == result.n_test


def test_predicted_es_ge_predicted_var() -> None:
    result = rolling_window_backtest(
        _make_data(25), "gaussian", _fast_config(), min_calibration_rows=15
    )
    assert (result.predicted_es >= result.predicted_var - 1e-9).all()


def test_cc_lr_equals_sum_of_components() -> None:
    result = rolling_window_backtest(
        _make_data(25), "gaussian", _fast_config(), min_calibration_rows=15
    )
    assert abs(result.cc_lr - (result.kupiec_lr + result.christoffersen_lr)) < 1e-9


def test_kupiec_p_value_in_range() -> None:
    result = rolling_window_backtest(
        _make_data(25), "gaussian", _fast_config(), min_calibration_rows=15
    )
    assert 0.0 <= result.kupiec_p_value <= 1.0


def test_christoffersen_p_value_in_range() -> None:
    result = rolling_window_backtest(
        _make_data(25), "gaussian", _fast_config(), min_calibration_rows=15
    )
    assert 0.0 <= result.christoffersen_p_value <= 1.0


def test_mcneil_frey_none_or_finite() -> None:
    result = rolling_window_backtest(
        _make_data(25), "gaussian", _fast_config(), min_calibration_rows=15
    )
    if result.mcneil_frey_t_stat is not None:
        assert np.isfinite(result.mcneil_frey_t_stat)
        assert result.mcneil_frey_p_value is not None
        assert 0.0 <= result.mcneil_frey_p_value <= 1.0
    else:
        assert result.mcneil_frey_p_value is None


def test_quantile_loss_non_negative() -> None:
    result = rolling_window_backtest(
        _make_data(25), "gaussian", _fast_config(), min_calibration_rows=15
    )
    assert result.mean_quantile_loss >= 0.0


def test_raises_when_min_cal_too_large() -> None:
    with pytest.raises(ValueError, match="min_calibration_rows"):
        rolling_window_backtest(
            _make_data(10), "gaussian", _fast_config(), min_calibration_rows=10
        )


def test_all_mc_engines_run() -> None:
    data = _make_data(25)
    cfg = _fast_config()
    for name in ["gaussian", "student_t", "block_bootstrap"]:
        result = rolling_window_backtest(data, name, cfg, min_calibration_rows=15)
        assert isinstance(result, BacktestResult)
        assert result.model_name == name


def test_compare_models_returns_results() -> None:
    data = _make_data(25)
    cfg = _fast_config()
    results = compare_models(
        data,
        cfg,
        model_names=["gaussian", "block_bootstrap", "student_t"],
        min_calibration_rows=15,
    )
    assert len(results) == 3
    assert all(isinstance(r, BacktestResult) for r in results)


def test_kupiec_lr_helper() -> None:
    lr, p = _kupiec_lr(5, 100, 0.05)
    assert lr >= 0.0
    assert 0.0 <= p <= 1.0


def test_christoffersen_no_violations() -> None:
    lr, p = _christoffersen_ind(np.zeros(20, dtype=bool))
    assert lr == 0.0
    assert p == 1.0
