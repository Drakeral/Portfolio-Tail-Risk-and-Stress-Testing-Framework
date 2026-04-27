"""Walk-forward rolling-window VaR/ES backtest for BaseRiskModel engines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import chi2
from scipy.stats import t as t_dist

from src.core.registry import get_model
from src.core.reporting import quarterly_expected_returns
from src.core.risk_metrics import compute_var_cvar
from src.core.simulation import compute_path_losses

if TYPE_CHECKING:
    from src.core.types import AppConfig, DataBundle

_MC_ENGINE_NAMES = (
    "mc_gaussian",
    "mc_student_t",
    "mc_block_bootstrap",
    "mc_copula_gaussian",
    "mc_copula_t",
    "mc_copula_clayton",
)


@dataclass(frozen=True)
class BacktestResult:
    """Walk-forward 1-quarter-ahead backtest summary for one model.

    Attributes
    ----------
    model_name:
        Registered model name (e.g. 'mc_gaussian').
    confidence:
        VaR confidence level used (e.g. 0.95).
    n_test:
        Number of out-of-sample quarters evaluated.
    n_violations:
        Quarters where actual portfolio loss exceeded predicted VaR.
    violation_rate:
        n_violations / n_test. Target: 1 - confidence.
    expected_rate:
        1 - confidence (the calibrated target violation rate).
    kupiec_lr:
        Kupiec (1995) unconditional coverage LR. chi²(1) under H0.
    kupiec_p_value:
        p-value: high means violation rate consistent with model.
    christoffersen_lr:
        Christoffersen (1998) independence LR. chi²(1) under H0.
        Tests whether violations cluster in time.
    christoffersen_p_value:
        p-value: high means no clustering of violations.
    cc_lr:
        Conditional coverage LR = kupiec + christoffersen. chi²(2) under H0.
    cc_p_value:
        p-value for the joint test.
    mcneil_frey_t_stat:
        McNeil & Frey (2000) t-stat on exceedance residuals.
        H0: E[actual_loss - predicted_ES | violation] = 0.
        None when fewer than 3 violations.
    mcneil_frey_p_value:
        Two-sided p-value for McNeil-Frey. None when N/A.
    mean_quantile_loss:
        Mean pinball loss — proper scoring rule. Lower is better.
    predicted_var, predicted_es, actual_loss:
        Per-step arrays of length n_test.
    """

    model_name: str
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


# ── statistical test helpers ──────────────────────────────────────────────────

def _kupiec_lr(n_violations: int, n_test: int, expected_rate: float) -> tuple[float, float]:
    n, p = n_violations, expected_rate
    p_hat = n / n_test

    def _xlogx(count: int, prob: float) -> float:
        return count * np.log(prob) if count > 0 and prob > 0 else 0.0

    null_ll = _xlogx(n, p) + _xlogx(n_test - n, 1.0 - p)
    alt_ll = _xlogx(n, p_hat) + _xlogx(n_test - n, 1.0 - p_hat)
    lr = float(-2.0 * (null_ll - alt_ll))
    return lr, float(1.0 - chi2.cdf(max(lr, 0.0), df=1))


def _christoffersen_ind(violations: np.ndarray) -> tuple[float, float]:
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
        _xlogx(n_00, 1.0 - pi_01) + _xlogx(n_01, pi_01)
        + _xlogx(n_10, 1.0 - pi_11) + _xlogx(n_11, pi_11)
    )
    lr = float(-2.0 * (null_ll - alt_ll))
    return lr, float(1.0 - chi2.cdf(max(lr, 0.0), df=1))


def _mcneil_frey(
    actual: np.ndarray,
    predicted_es: np.ndarray,
    violations: np.ndarray,
) -> tuple[float | None, float | None]:
    n_v = int(violations.sum())
    if n_v < 3:  # noqa: PLR2004
        return None, None
    residuals = actual[violations] - predicted_es[violations]
    mean_r, std_r = float(residuals.mean()), float(residuals.std(ddof=1))
    if std_r == 0.0:
        return None, None
    t_stat = mean_r / (std_r / np.sqrt(n_v))
    return float(t_stat), float(2.0 * (1.0 - t_dist.cdf(abs(t_stat), df=n_v - 1)))


def _mean_quantile_loss(actual: np.ndarray, predicted: np.ndarray, confidence: float) -> float:
    u = actual - predicted
    return float((u * (confidence - (u < 0).astype(float))).mean())


# ── main backtest function ────────────────────────────────────────────────────

def rolling_window_backtest(
    data: DataBundle,
    model_name: str,
    config: AppConfig,
    *,
    min_calibration_rows: int = 20,
) -> BacktestResult:
    """Walk-forward 1-quarter-ahead VaR/ES backtest for a registered model.

    At each step t from min_calibration_rows to len(data):
      1. Fit the model on data.returns[:t].
      2. Simulate 1-quarter scenarios; record predicted VaR and ES.
      3. Compute the actual portfolio loss from data.returns[t].
      4. Flag a violation when actual_loss > predicted_var.

    Runs Kupiec, Christoffersen independence, conditional coverage,
    and McNeil-Frey ES tests on the resulting violation series.
    """
    returns = data.returns
    n = returns.shape[0]
    if min_calibration_rows >= n:
        msg = (
            f"min_calibration_rows ({min_calibration_rows}) must be "
            f"less than data length ({n})."
        )
        raise ValueError(msg)

    weights = np.array([a.weight for a in config.portfolio.assets], dtype=np.float64)
    q_expected = quarterly_expected_returns(config)
    rng = np.random.default_rng(config.simulation.seed)
    confidence = config.portfolio.confidence

    predicted_vars: list[float] = []
    predicted_ess: list[float] = []
    actual_losses: list[float] = []

    for t in range(min_calibration_rows, n):
        model = get_model(model_name)
        model.fit(returns[:t], q_expected, config)
        paths = model.simulate(config.simulation.n_scenarios, 1, rng)
        losses, _, _ = compute_path_losses(paths, weights, config.portfolio.initial_value)
        tail_t = compute_var_cvar(losses, confidence)
        predicted_vars.append(tail_t.var)
        predicted_ess.append(tail_t.cvar)
        actual_loss = float(-(returns[t] @ weights))
        actual_losses.append(actual_loss)

    pv = np.array(predicted_vars)
    pe = np.array(predicted_ess)
    al = np.array(actual_losses)
    violations = al > pv

    n_test = len(al)
    n_violations = int(violations.sum())
    expected_rate = 1.0 - confidence

    kup_lr, kup_p = _kupiec_lr(n_violations, n_test, expected_rate)
    chr_lr, chr_p = _christoffersen_ind(violations)
    cc_lr = kup_lr + chr_lr
    cc_p = float(1.0 - chi2.cdf(max(cc_lr, 0.0), df=2))
    mf_t, mf_p = _mcneil_frey(al, pe, violations)

    return BacktestResult(
        model_name=model_name,
        confidence=confidence,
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
        mean_quantile_loss=_mean_quantile_loss(al, pv, confidence),
        predicted_var=pv,
        predicted_es=pe,
        actual_loss=al,
    )


def compare_models(
    data: DataBundle,
    config: AppConfig,
    *,
    model_names: list[str] | None = None,
    min_calibration_rows: int = 20,
) -> list[BacktestResult]:
    """Run rolling_window_backtest for each model and return results in order."""
    names = model_names if model_names is not None else list(_MC_ENGINE_NAMES)
    return [
        rolling_window_backtest(data, name, config, min_calibration_rows=min_calibration_rows)
        for name in names
    ]
