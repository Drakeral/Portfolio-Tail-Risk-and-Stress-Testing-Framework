from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import chi2
from scipy.stats import t as t_dist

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
        Kupiec (1995) unconditional coverage LR statistic. chi²(1) under H₀.
    kupiec_p_value:
        p-value for Kupiec test. Higher is better (p < 0.05 → reject H₀).
        Interpret cautiously: power is low with < 40 test observations.
    christoffersen_lr:
        Christoffersen (1998) independence LR statistic. chi²(1) under H₀.
        Tests whether violations cluster in time; complements Kupiec.
    christoffersen_p_value:
        p-value for the independence test. Higher is better.
    cc_lr:
        Conditional coverage LR = kupiec_lr + christoffersen_lr. chi²(2) under H₀.
        Joint test of correct level and no temporal clustering.
    cc_p_value:
        p-value for the conditional coverage test.
    mcneil_frey_t_stat:
        McNeil & Frey (2000) t-statistic on exceedance residuals.
        Tests H0: E[actual_loss - predicted_ES | violation] = 0.
        None when fewer than 3 violations (insufficient power).
    mcneil_frey_p_value:
        Two-sided p-value for the McNeil-Frey test. None when N/A.
    mean_quantile_loss:
        Mean pinball loss — proper scoring rule for quantile forecasts.
        Lower is better; use this to rank engines when violation counts match.
    predicted_var:
        Per-step predicted VaR (length n_test).
    predicted_es:
        Per-step predicted ES/CVaR (length n_test).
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
    christoffersen_lr: float
    christoffersen_p_value: float
    cc_lr: float
    cc_p_value: float
    mcneil_frey_t_stat: float | None
    mcneil_frey_p_value: float | None
    mean_quantile_loss: float
    predicted_var: np.ndarray
    predicted_es: np.ndarray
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


def _christoffersen_ind(violations: np.ndarray) -> tuple[float, float]:
    """Christoffersen (1998) independence test for VaR violation clustering.

    Builds a first-order Markov transition matrix of the violation indicator and
    tests H₀: the transition probabilities are equal (i.e. independent of history).
    LR statistic distributed chi²(1) under H₀.
    """
    v = violations.astype(int)
    n_00 = int(((v[:-1] == 0) & (v[1:] == 0)).sum())
    n_01 = int(((v[:-1] == 0) & (v[1:] == 1)).sum())
    n_10 = int(((v[:-1] == 1) & (v[1:] == 0)).sum())
    n_11 = int(((v[:-1] == 1) & (v[1:] == 1)).sum())

    total = n_00 + n_01 + n_10 + n_11
    n_v = n_01 + n_11
    if total == 0 or n_v in (0, total):
        return 0.0, 1.0

    pi = n_v / total
    pi_01 = n_01 / (n_00 + n_01) if (n_00 + n_01) > 0 else 0.0
    pi_11 = n_11 / (n_10 + n_11) if (n_10 + n_11) > 0 else 0.0

    def _xlogx(count: int, prob: float) -> float:
        return count * np.log(prob) if count > 0 and 0 < prob < 1 else 0.0

    null_ll = _xlogx(n_00 + n_10, 1.0 - pi) + _xlogx(n_01 + n_11, pi)
    alt_ll = (
        _xlogx(n_00, 1.0 - pi_01)
        + _xlogx(n_01, pi_01)
        + _xlogx(n_10, 1.0 - pi_11)
        + _xlogx(n_11, pi_11)
    )
    lr = float(-2.0 * (null_ll - alt_ll))
    p_value = float(1.0 - chi2.cdf(max(lr, 0.0), df=1))
    return lr, p_value


def _mcneil_frey_es_test(
    actual_loss: np.ndarray,
    predicted_es: np.ndarray,
    violations: np.ndarray,
) -> tuple[float | None, float | None]:
    """McNeil & Frey (2000) ES test via exceedance residuals.

    Tests H0: E[actual_loss - predicted_ES | violation] = 0.
    A positive mean residual means the model underestimates tail losses.
    Returns (t_stat, p_value), or (None, None) when fewer than 3 violations.
    """
    n_v = int(violations.sum())
    if n_v < 3:  # noqa: PLR2004
        return None, None
    residuals = actual_loss[violations] - predicted_es[violations]
    mean_r = float(residuals.mean())
    std_r = float(residuals.std(ddof=1))
    if std_r == 0.0:
        return None, None
    t_stat = mean_r / (std_r / np.sqrt(n_v))
    p_value = float(2.0 * (1.0 - t_dist.cdf(abs(t_stat), df=n_v - 1)))
    return float(t_stat), p_value


def _mean_quantile_loss(
    actual: np.ndarray, predicted: np.ndarray, confidence: float
) -> float:
    """Mean pinball (tick) loss — proper scoring rule for quantile forecasts.

    rho_c(y, q) = (y - q) * (c - 1{y < q})

    Always non-negative; lower means the predicted quantile is closer to the
    empirical distribution. Enables engine ranking even when violation counts are similar.
    """
    u = actual - predicted
    return float((u * (confidence - (u < 0).astype(float))).mean())


def rolling_window_backtest(
    panel: pl.DataFrame,
    config: MonteCarloConfig,
    *,
    min_calibration_rows: int = 20,
) -> BacktestResult:
    """Walk-forward 1-quarter-ahead VaR/ES backtest.

    For each step t = min_calibration_rows ... len(panel) - 1:
      1. Calibrate the engine on the first t rows.
      2. Simulate 1-quarter portfolio losses; record predicted VaR and ES.
      3. Compute the actual portfolio loss from the returns in row t.
      4. Flag a violation if actual loss > predicted VaR.

    Runs Kupiec, Christoffersen independence, conditional coverage (joint),
    and McNeil-Frey ES tests on the resulting violation series.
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
    predicted_ess: list[float] = []
    actual_losses: list[float] = []

    for t in range(min_calibration_rows, n):
        calibration = panel.slice(0, t)
        inputs = SimulationInputs(quarterly_panel=calibration)
        _tr, losses, _scenarios, _df = simulate_terminal_losses(inputs, step_config)
        pv_t = float(np.quantile(losses, step_config.confidence))
        predicted_vars.append(pv_t)
        tail = losses[losses >= pv_t]
        predicted_ess.append(float(tail.mean()) if tail.size > 0 else pv_t)

        row_returns = np.array([rows[t][col] for col in ASSET_COLUMNS])
        actual_losses.append(float(-(weights @ row_returns)))

    pv = np.array(predicted_vars)
    pe = np.array(predicted_ess)
    al = np.array(actual_losses)
    violations = al > pv

    n_test = len(al)
    n_violations = int(violations.sum())
    expected_rate = 1.0 - config.confidence
    kup_lr, kup_p = _kupiec_lr(n_violations, n_test, expected_rate)
    chr_lr, chr_p = _christoffersen_ind(violations)
    cc_lr = kup_lr + chr_lr
    cc_p = float(1.0 - chi2.cdf(max(cc_lr, 0.0), df=2))
    mf_t, mf_p = _mcneil_frey_es_test(al, pe, violations)

    return BacktestResult(
        engine=config.engine,
        confidence=config.confidence,
        n_test=n_test,
        n_violations=n_violations,
        violation_rate=n_violations / n_test,
        expected_rate=expected_rate,
        kupiec_lr=kup_lr,
        kupiec_p_value=kup_p,
        christoffersen_lr=chr_lr,
        christoffersen_p_value=chr_p,
        cc_lr=cc_lr,
        cc_p_value=cc_p,
        mcneil_frey_t_stat=mf_t,
        mcneil_frey_p_value=mf_p,
        mean_quantile_loss=_mean_quantile_loss(al, pv, config.confidence),
        predicted_var=pv,
        predicted_es=pe,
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
