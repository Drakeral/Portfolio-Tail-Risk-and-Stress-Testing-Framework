from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import chi2

from .config import ASSET_COLUMNS, DEFAULT_WEIGHTS, MonteCarloConfig, SimulationInputs
from .engines import simulate_terminal_losses
from .panel import validate_model_inputs

if TYPE_CHECKING:
    import polars as pl


@dataclass(frozen=True)
class BacktestResult:
    """Walk-forward 1-quarter-ahead backtest summary for one engine.

    Attributes
    ----------
    engine:
        Engine name.
    confidence:
        VaR confidence level used (e.g. 0.95).
    n_test:
        Number of out-of-sample quarters evaluated.
    n_violations:
        Quarters where actual portfolio loss exceeded predicted VaR.
    violation_rate:
        n_violations / n_test. Should be close to 1 - confidence.
    expected_rate:
        1 - confidence (the target violation rate).
    kupiec_lr:
        Kupiec (1995) likelihood-ratio statistic. Distributed chi²(1) under H₀.
    kupiec_p_value:
        p-value for the Kupiec test. Low value → reject H₀ (miscalibrated).
        Interpret cautiously: power is low with < 40 test observations.
    mean_quantile_loss:
        Mean pinball loss — a proper scoring rule for quantile forecasts.
        Lower is better; use this to rank engines when violation counts are similar.
    predicted_var:
        Per-step predicted VaR (length n_test).
    actual_loss:
        Per-step realised portfolio loss (length n_test).
    """

    engine: str
    confidence: float
    n_test: int
    n_violations: int
    violation_rate: float
    expected_rate: float
    kupiec_lr: float
    kupiec_p_value: float
    mean_quantile_loss: float
    predicted_var: np.ndarray
    actual_loss: np.ndarray


def _kupiec_lr(n_violations: int, n_test: int, expected_rate: float) -> tuple[float, float]:
    """Kupiec (1995) unconditional coverage likelihood-ratio test.

    H₀: true violation probability = expected_rate.
    Returns (lr_statistic, p_value). Uses the 0·log(0)=0 convention.
    """
    n, n_total, p = n_violations, n_test, expected_rate
    p_hat = n / n_total

    def _xlogx(count: int, prob: float) -> float:
        return count * np.log(prob) if count > 0 and prob > 0 else 0.0

    null_ll = _xlogx(n, p) + _xlogx(n_total - n, 1.0 - p)
    alt_ll = _xlogx(n, p_hat) + _xlogx(n_total - n, 1.0 - p_hat)
    lr = float(-2.0 * (null_ll - alt_ll))
    p_value = float(1.0 - chi2.cdf(max(lr, 0.0), df=1))
    return lr, p_value


def _mean_quantile_loss(
    actual: np.ndarray, predicted: np.ndarray, confidence: float
) -> float:
    """Mean pinball (tick) loss — proper scoring rule for quantile forecasts.

    rho_c(y, q) = (y - q) * (c - 1{y < q})

    Always non-negative; lower means the predicted quantile is closer to the
    empirical distribution. Enables engine ranking even when violation counts
    are identical.
    """
    u = actual - predicted
    return float((u * (confidence - (u < 0).astype(float))).mean())


def rolling_window_backtest(
    panel: pl.DataFrame,
    config: MonteCarloConfig,
    *,
    min_calibration_rows: int = 20,
) -> BacktestResult:
    """Walk-forward 1-quarter-ahead VaR backtest.

    For each step t = min_calibration_rows ... len(panel) - 1:
      1. Calibrate the engine on the first t rows.
      2. Simulate 1-quarter portfolio losses and record the predicted VaR.
      3. Compute the actual portfolio loss from the returns in row t.
      4. Flag a violation if actual loss > predicted VaR.

    The backtest always uses horizon_quarters=1 regardless of what is set in
    config — multi-period outcomes cannot be observed at quarterly frequency
    within the available history.
    """
    validate_model_inputs(panel)
    n = panel.height
    if min_calibration_rows >= n:
        msg = (
            f"min_calibration_rows ({min_calibration_rows}) must be "
            f"less than panel height ({n})."
        )
        raise ValueError(msg)

    weights = np.asarray([DEFAULT_WEIGHTS[col] for col in ASSET_COLUMNS], dtype=np.float64)

    # Override horizon to 1 for step-ahead prediction; keep all other settings.
    step_config = MonteCarloConfig(
        confidence=config.confidence,
        horizon_quarters=1,
        n_simulations=config.n_simulations,
        seed=config.seed,
        engine=config.engine,
        block_size=config.block_size,
    )

    rows = panel.to_dicts()
    predicted_vars: list[float] = []
    actual_losses: list[float] = []

    for t in range(min_calibration_rows, n):
        calibration = panel.slice(0, t)
        inputs = SimulationInputs(quarterly_panel=calibration)
        _tr, losses, _scenarios, _df = simulate_terminal_losses(inputs, step_config)
        predicted_vars.append(float(np.quantile(losses, step_config.confidence)))

        row_returns = np.array([rows[t][col] for col in ASSET_COLUMNS])
        actual_losses.append(float(-(weights @ row_returns)))

    pv = np.array(predicted_vars)
    al = np.array(actual_losses)
    violations = al > pv

    n_test = len(al)
    n_violations = int(violations.sum())
    expected_rate = 1.0 - config.confidence
    lr, p_value = _kupiec_lr(n_violations, n_test, expected_rate)

    return BacktestResult(
        engine=config.engine,
        confidence=config.confidence,
        n_test=n_test,
        n_violations=n_violations,
        violation_rate=n_violations / n_test,
        expected_rate=expected_rate,
        kupiec_lr=lr,
        kupiec_p_value=p_value,
        mean_quantile_loss=_mean_quantile_loss(al, pv, config.confidence),
        predicted_var=pv,
        actual_loss=al,
    )


def compare_engines(  # noqa: PLR0913
    panel: pl.DataFrame,
    *,
    engines: list[str] | None = None,
    confidence: float = 0.95,
    n_simulations: int = 10_000,
    seed: int = 5211,
    block_size: int = 4,
    min_calibration_rows: int = 20,
) -> list[BacktestResult]:
    """Run rolling_window_backtest for each engine and return results in order."""
    if engines is None:
        engines = ["gaussian", "block_bootstrap", "student_t"]
    results = []
    for engine in engines:
        cfg = MonteCarloConfig(
            confidence=confidence,
            horizon_quarters=1,
            n_simulations=n_simulations,
            seed=seed,
            engine=engine,
            block_size=block_size,
        )
        results.append(
            rolling_window_backtest(panel, cfg, min_calibration_rows=min_calibration_rows)
        )
    return results
