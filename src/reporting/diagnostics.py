"""Rolling backtest diagnostics for the interactive report."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import functools
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import stats
from tqdm import tqdm

from src.core.expected_returns import convert_expected_returns_to_quarterly
from src.core.registry import get_model
from src.core.risk_metrics import compute_var_cvar
from src.core.simulation import compute_path_losses

EPSILON = 1.0e-12
MIN_TRANSITION_OBSERVATIONS = 3
MIN_EXCEEDANCES_FOR_TAIL_TEST = 2

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.core.types import AppConfig, DataBundle


def _confidence_key(confidence: float) -> str:
    return f"{confidence:.2f}"


def _configured_expected_returns(config: AppConfig) -> np.ndarray:
    expected = np.array(
        [asset.expected_return for asset in config.portfolio.assets],
        dtype=np.float64,
    )
    return convert_expected_returns_to_quarterly(expected, config.expected_returns.frequency)


def _weights(config: AppConfig) -> np.ndarray:
    return np.array([asset.weight for asset in config.portfolio.assets], dtype=np.float64)


def _realized_horizon_loss(
    returns: np.ndarray,
    weights: np.ndarray,
    initial_value: float,
) -> float:
    portfolio_returns = returns @ weights
    terminal_value = initial_value * np.prod(1.0 + portfolio_returns)
    return float(initial_value - terminal_value)


def _binomial_log_likelihood(successes: int, observations: int, probability: float) -> float:
    probability = float(np.clip(probability, EPSILON, 1.0 - EPSILON))
    failures = observations - successes
    return failures * np.log1p(-probability) + successes * np.log(probability)


def kupiec_p_value(hits: np.ndarray, expected_probability: float) -> float | None:
    """Kupiec unconditional coverage test p-value."""
    observations = int(hits.size)
    if observations == 0:
        return None
    successes = int(hits.sum())
    observed_probability = successes / observations
    null_log_like = _binomial_log_likelihood(
        successes,
        observations,
        expected_probability,
    )
    alt_log_like = _binomial_log_likelihood(successes, observations, observed_probability)
    likelihood_ratio = max(0.0, -2.0 * (null_log_like - alt_log_like))
    return float(stats.chi2.sf(likelihood_ratio, df=1))


def christoffersen_independence_p_value(hits: np.ndarray) -> float | None:
    """Christoffersen independence test p-value for violation clustering."""
    if (
        hits.size < MIN_TRANSITION_OBSERVATIONS
        or hits.sum() < MIN_EXCEEDANCES_FOR_TAIL_TEST
        or (hits.size - hits.sum()) < MIN_EXCEEDANCES_FOR_TAIL_TEST
    ):
        return None

    previous = hits[:-1].astype(bool)
    current = hits[1:].astype(bool)
    n00 = int((~previous & ~current).sum())
    n01 = int((~previous & current).sum())
    n10 = int((previous & ~current).sum())
    n11 = int((previous & current).sum())
    if (n00 + n01) == 0 or (n10 + n11) == 0:
        return None

    pi01 = n01 / (n00 + n01)
    pi11 = n11 / (n10 + n11)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    independent_log_like = _binomial_log_likelihood(n01 + n11, n00 + n01 + n10 + n11, pi)
    markov_log_like = _binomial_log_likelihood(n01, n00 + n01, pi01)
    markov_log_like += _binomial_log_likelihood(n11, n10 + n11, pi11)
    likelihood_ratio = max(0.0, -2.0 * (independent_log_like - markov_log_like))
    return float(stats.chi2.sf(likelihood_ratio, df=1))


def cvar_exceedance_residual_p_value(residuals: np.ndarray) -> float | None:
    """One-sided McNeil-Frey style test that exceedance residual mean is not positive."""
    values = np.asarray(residuals, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < MIN_EXCEEDANCES_FOR_TAIL_TEST:
        return None
    std = float(values.std(ddof=1))
    mean = float(values.mean())
    if std <= EPSILON:
        return 0.0 if mean > 0.0 else 1.0
    statistic = mean / (std / np.sqrt(values.size))
    return float(stats.t.sf(statistic, df=values.size - 1))


def _mean_quantile_loss(
    actual: np.ndarray,
    predicted: np.ndarray,
    confidence: float,
) -> float | None:
    """Pinball (quantile) loss — proper scoring rule. Lower is better."""
    if actual.size == 0:
        return None
    u = actual - predicted
    return float((u * (confidence - (u < 0).astype(float))).mean())


def summarize_backtest_series(
    hits: np.ndarray,
    tail_residuals: np.ndarray,
    *,
    expected_probability: float,
    actual_losses: np.ndarray | None = None,
    predicted_vars: np.ndarray | None = None,
    confidence: float | None = None,
) -> dict[str, Any]:
    """Summarize p-values and counts for one confidence level."""
    observations = int(hits.size)
    exceedances = int(hits.sum())
    violation_rate = float(exceedances / observations) if observations else None
    calibration_gap = (
        float(abs(violation_rate - expected_probability)) if violation_rate is not None else None
    )
    mean_ql: float | None = None
    if (
        actual_losses is not None
        and predicted_vars is not None
        and confidence is not None
        and actual_losses.size > 0
    ):
        mean_ql = _mean_quantile_loss(actual_losses, predicted_vars, confidence)
    return {
        "n_backtest": observations,
        "n_exceedances": exceedances,
        "violation_rate": violation_rate,
        "expected_violation_rate": float(expected_probability),
        "calibration_gap": calibration_gap,
        "coverage_p_value": kupiec_p_value(hits, expected_probability),
        "independence_p_value": christoffersen_independence_p_value(hits),
        "tail_loss_p_value": cvar_exceedance_residual_p_value(tail_residuals),
        "mean_tail_residual": (float(tail_residuals.mean()) if tail_residuals.size > 0 else None),
        "mean_quantile_loss": mean_ql,
    }


def missing_diagnostics(
    confidence_grid: Sequence[float],
    reason: str,
) -> dict[str, dict[str, Any]]:
    """Build missing diagnostic records for all confidence levels."""
    return {
        _confidence_key(confidence): {
            "n_backtest": 0,
            "n_exceedances": 0,
            "violation_rate": None,
            "expected_violation_rate": float(1.0 - confidence),
            "calibration_gap": None,
            "coverage_p_value": None,
            "independence_p_value": None,
            "tail_loss_p_value": None,
            "mean_tail_residual": None,
            "mean_quantile_loss": None,
            "missing_reason": reason,
        }
        for confidence in confidence_grid
    }


def _backtest_one_model(
    model_name: str,
    model_index: int,
    data: DataBundle,
    config: AppConfig,
    min_calibration: int,
    backtest_horizon: int,
    returns: np.ndarray,
    weights: np.ndarray,
    expected_returns: np.ndarray,
    confidence_grid: Sequence[float],
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Run rolling backtests for a single model across all time windows."""
    hits_by_confidence: dict[str, list[bool]] = {
        _confidence_key(confidence): [] for confidence in confidence_grid
    }
    residuals_by_confidence: dict[str, list[float]] = {
        _confidence_key(confidence): [] for confidence in confidence_grid
    }
    predicted_vars_by_confidence: dict[str, list[float]] = {
        _confidence_key(confidence): [] for confidence in confidence_grid
    }
    actual_losses_series: list[float] = []
    model_failed_reason: str | None = None

    for start in range(min_calibration, returns.shape[0] - backtest_horizon + 1):
        try:
            model = get_model(model_name)
            data_slice = dataclasses.replace(
                data,
                dates=data.dates[:start],
                returns=data.returns[:start],
                frame=data.frame.slice(0, start),
            )
            model.fit(returns[:start], expected_returns, config, _data=data_slice)
            rng = np.random.default_rng(config.simulation.seed + model_index * 1_000_003 + start)
            paths = model.simulate(
                config.simulation.n_scenarios,
                backtest_horizon,
                rng,
            )
            simulated_losses, _, _ = compute_path_losses(
                paths,
                weights,
                config.portfolio.initial_value,
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            model_failed_reason = f"Backtest failed: {exc}"
            continue

        actual_loss = _realized_horizon_loss(
            returns[start : start + backtest_horizon],
            weights,
            config.portfolio.initial_value,
        )
        actual_losses_series.append(actual_loss)
        for confidence in confidence_grid:
            key = _confidence_key(confidence)
            tail = compute_var_cvar(simulated_losses, confidence)
            hit = actual_loss > tail.var
            hits_by_confidence[key].append(bool(hit))
            predicted_vars_by_confidence[key].append(float(tail.var))
            if hit:
                residuals_by_confidence[key].append(float(actual_loss - tail.cvar))

    if not actual_losses_series:
        reason = model_failed_reason or "No backtest windows completed."
        return model_name, missing_diagnostics(confidence_grid, reason)

    al = np.array(actual_losses_series, dtype=np.float64)
    model_diag = {
        _confidence_key(confidence): summarize_backtest_series(
            np.array(hits_by_confidence[_confidence_key(confidence)], dtype=bool),
            np.array(residuals_by_confidence[_confidence_key(confidence)], dtype=np.float64),
            expected_probability=1.0 - confidence,
            actual_losses=al,
            predicted_vars=np.array(
                predicted_vars_by_confidence[_confidence_key(confidence)], dtype=np.float64
            ),
            confidence=confidence,
        )
        for confidence in confidence_grid
    }
    return model_name, model_diag


def run_rolling_backtests(
    model_names: Sequence[str],
    data: DataBundle,
    config: AppConfig,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Run 1-quarter-ahead expanding-window backtests for each model and confidence level.

    Always uses a 1-period-ahead design regardless of portfolio horizon: fit on
    returns[:t], simulate one quarter, compare predicted VaR against the actual
    next-quarter portfolio loss. This ensures non-overlapping, independent
    observations and valid coverage/independence statistics.
    """
    backtest_horizon = 1
    portfolio_horizon = config.portfolio.horizon_quarters
    min_calibration = config.reporting.backtest_min_calibration_rows or max(
        24, 2 * portfolio_horizon
    )
    returns = np.asarray(data.returns, dtype=np.float64)
    weights = _weights(config)
    expected_returns = _configured_expected_returns(config)
    confidence_grid = config.reporting.confidence_grid

    if returns.shape[0] < min_calibration + backtest_horizon:
        reason = "Insufficient return history for rolling backtest."
        return {name: missing_diagnostics(confidence_grid, reason) for name in model_names}

    worker_fn = functools.partial(
        _backtest_one_model,
        data=data,
        config=config,
        min_calibration=min_calibration,
        backtest_horizon=backtest_horizon,
        returns=returns,
        weights=weights,
        expected_returns=expected_returns,
        confidence_grid=confidence_grid,
    )

    diagnostics: dict[str, dict[str, dict[str, Any]]] = {}
    print(f"Generating rolling backtests for {len(model_names)} models...")
    with concurrent.futures.ProcessPoolExecutor() as executor:
        futures = {
            executor.submit(worker_fn, model_name, idx): model_name
            for idx, model_name in enumerate(model_names)
        }

        for future in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc="Backtesting",
            unit="model",
        ):
            model_name, model_diag = future.result()
            diagnostics[model_name] = model_diag

    return diagnostics
