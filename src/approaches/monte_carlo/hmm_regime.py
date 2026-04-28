"""2-state Hidden Markov Model regime-switching Monte Carlo engine."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hmmlearn import hmm as hmmlearn_hmm

import numpy as np
import polars as pl
from sklearn.covariance import LedoitWolf

from src.core.data_loader import load_daily_public_returns
from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel, DataBundle

_N_REGIMES = 2
_MIN_STATE_OBS = 8
_MIN_VARIANCE_OBS = 2
# When crisis observations are insufficient for reliable raw covariance estimation
# (n < _MIN_STATE_OBS), apply a conservative 2× amplification to the global LW
# covariance.  This reflects the well-established finding that volatility is
# materially elevated during uncertain/developing crises even before the quarterly
# return history captures the full severity.  Unlike a global multiplier, this
# floor only activates as a prior when data is sparse; the raw covariance takes
# over once enough crisis quarters are observed.
_CRISIS_FALLBACK_SCALE = 2.0
_HMM_ITER = 300
_HMM_RESTARTS = 5
# A quarter is labelled "crisis" if at least this fraction of its trading days
# were assigned to the high-variance daily HMM state.  25% captures events like
# the 2008 crash (high-vol days cluster but don't dominate every quarter-day)
# without over-triggering in ordinary drawdowns.
_CRISIS_DAY_FRACTION = 0.25
# Per-regime Student-t degrees of freedom.  Heavy-tailed distributions are
# well-supported for quarterly financial returns (Longin & Solnik 2001,
# Jondeau & Rockinger 2003).  Choosing a regime-specific ν is a model-class
# decision — analogous to selecting a copula family — not a parameter
# calibrated to specific historical outcomes.
#   Calm: ν=5 — moderate fat tails, standard for mixed-state equity portfolios.
#   Crisis: ν=3 — the minimum that preserves finite variance (ν>2); widely
#     adopted for extreme-market regimes where kurtosis is theoretically
#     unbounded as ν→2.  MLE on the small crisis sample is unreliable (only
#     ~13 obs cannot distinguish ν=3 from Gaussian), so a literature-prior
#     of ν=3 is more defensible than the MLE point estimate.
_NU_CALM = 5
_NU_CRISIS = 3
# Minimum crisis starting probability expressed as a fraction of the
# stationary crisis probability.  Prevents the model from being overconfident
# about calm state when recent daily data is quiet but long-run regime risk
# remains elevated.  Floor = 1.0 × stationary ensures the starting distribution
# is never more optimistic than the unconditional long-run crisis frequency.
_CRISIS_FLOOR_FRACTION = 1.0


def _ensure_psd_cholesky(cov: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-8)
        return np.linalg.cholesky(eigvecs @ np.diag(eigvals) @ eigvecs.T)


def _crisis_fractions_per_quarter(
    daily_years: np.ndarray,
    daily_quarters: np.ndarray,
    daily_states: np.ndarray,
    crisis_state: int,
) -> dict[tuple[int, int], float]:
    """Return fraction of trading days in `crisis_state` for each (year, quarter)."""
    counts_total: dict[tuple[int, int], int] = defaultdict(int)
    counts_crisis: dict[tuple[int, int], int] = defaultdict(int)
    for y, q, s in zip(
        daily_years.tolist(),
        daily_quarters.tolist(),
        daily_states.tolist(),
        strict=False,
    ):
        key = (y, q)
        counts_total[key] += 1
        if s == crisis_state:
            counts_crisis[key] += 1
    return {key: counts_crisis[key] / n for key, n in counts_total.items()}


def _relabel_by_variance(
    raw_seq: np.ndarray,
    returns: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-label raw regime labels 0=calm, 1=crisis by ascending quarterly portfolio variance."""
    port_returns = returns @ weights
    state_vars = np.array(
        [
            np.var(port_returns[raw_seq == s])
            if (raw_seq == s).sum() >= _MIN_VARIANCE_OBS
            else 0.0
            for s in range(_N_REGIMES)
        ]
    )
    sorted_states = np.argsort(state_vars)
    state_map = {int(sorted_states[i]): i for i in range(_N_REGIMES)}
    canonical = np.array([state_map[int(s)] for s in raw_seq], dtype=np.intp)
    return canonical, sorted_states


def _fit_hmm_best_of_n(
    daily_arr: np.ndarray,
    base_seed: int,
    n_restarts: int,
    n_iter: int,
) -> hmmlearn_hmm.GaussianHMM:
    """Fit a 2-state Gaussian HMM with multiple random restarts; return the best."""
    import logging  # noqa: PLC0415

    from hmmlearn import hmm  # noqa: PLC0415

    hmmlearn_log = logging.getLogger("hmmlearn.base")
    prev_level = hmmlearn_log.level
    hmmlearn_log.setLevel(logging.ERROR)

    best_model: hmmlearn_hmm.GaussianHMM | None = None
    best_score = -np.inf
    try:
        for restart in range(n_restarts):
            candidate = hmm.GaussianHMM(
                n_components=_N_REGIMES,
                covariance_type="full",
                n_iter=n_iter,
                random_state=base_seed + restart,
                tol=1e-4,
            )
            # Degenerate covariances can occur on small windows (early backtest steps).
            # Skip the restart rather than propagating; try the remaining seeds.
            score: float | None = None
            try:
                candidate.fit(daily_arr)
                score = candidate.score(daily_arr)
            except (ValueError, np.linalg.LinAlgError):
                pass
            if score is not None and score > best_score:
                best_score = score
                best_model = candidate
    finally:
        hmmlearn_log.setLevel(prev_level)

    if best_model is None:
        msg = "All HMM restarts failed to produce a valid model."
        raise RuntimeError(msg)
    return best_model


def _fit_per_regime_params(
    returns: np.ndarray,
    canonical_seq: np.ndarray,
    expected_quarterly_returns: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[int], list[int]]:
    """Fit covariance and simulation mean for each canonical regime.

    Calm regime: Ledoit-Wolf covariance (appropriate with ~80 observations).
    Crisis regime: raw sample covariance (np.cov, ddof=1).  Ledoit-Wolf shrinks
    toward the global mean, which systematically underpredicts crisis severity;
    the unbiased sample covariance lets the extreme crisis observations (e.g.
    2008 Q4) fully influence the scale without artificial regularisation.

    Returns chols, means_sim, state_counts, nus (per-regime Student-t df).
    """
    global_mean = returns.mean(axis=0)
    chols: list[np.ndarray] = []
    means_sim: list[np.ndarray] = []
    state_counts: list[int] = []
    regime_nus = [_NU_CALM, _NU_CRISIS]

    for canon_idx in range(_N_REGIMES):
        mask = canonical_seq == canon_idx
        n_state = int(mask.sum())
        state_counts.append(n_state)

        if n_state >= _MIN_STATE_OBS:
            state_returns = returns[mask]
            state_mean = state_returns.mean(axis=0)
            if canon_idx == 1:
                # Crisis: raw unbiased sample covariance preserves observed severity.
                cov = np.cov(state_returns.T, ddof=1)
            else:
                lw = LedoitWolf().fit(state_returns)
                cov = lw.covariance_
        else:
            lw = LedoitWolf().fit(returns)
            cov, state_mean = lw.covariance_, global_mean
            if canon_idx == 1:
                # Fallback for sparse crisis data: scale up global LW covariance.
                cov = cov * _CRISIS_FALLBACK_SCALE

        chols.append(_ensure_psd_cholesky(cov))
        means_sim.append(expected_quarterly_returns + (state_mean - global_mean))

    return chols, means_sim, state_counts, regime_nus


class HMMRegimeMCModel(BaseRiskModel):
    """2-state Hidden Markov Model Monte Carlo engine.

    Fits a Gaussian HMM to daily SPY and AGG (VBMFX proxy pre-2003) returns to
    identify calm and crisis regimes. A quarter is labelled crisis when at least
    _CRISIS_DAY_FRACTION of its trading days fall in the high-variance daily HMM
    state; this threshold-based aggregation captures crash quarters that contain
    a mix of volatile and recovering days (unlike majority vote). Per-regime
    covariances are estimated via Ledoit-Wolf shrinkage on the quarterly
    observations of all four portfolio assets assigned to each regime. Simulation
    propagates regime membership using the empirical quarterly Markov transition
    matrix, starting from the posterior regime probability at the last observed
    trading day.
    """

    model_name = "mc_hmm_regime"
    family = "monte_carlo"

    def __init__(self) -> None:
        self.means_: list[np.ndarray] | None = None
        self.chols_: list[np.ndarray] | None = None
        self.transition_matrix_: np.ndarray | None = None  # shape (2, 2)
        self.current_state_prob_: np.ndarray | None = None  # shape (2,)
        self.nus_: list[int] = [_NU_CALM, _NU_CRISIS]
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
        *,
        _data: DataBundle | None = None,
    ) -> HMMRegimeMCModel:
        if _data is None:
            msg = (
                "HMMRegimeMCModel requires a DataBundle for quarterly date alignment. "
                "Pass _data=bundle when calling fit(), or run via the standard runner."
            )
            raise TypeError(msg)

        # Load daily data and trim to the calibration window end date.
        # This prevents look-ahead bias in rolling backtests: future daily
        # observations must not inform regime labels for earlier quarters.
        daily_frame = load_daily_public_returns(config)
        cal_end_date = _data.frame.get_column("date").max()
        daily_frame = daily_frame.filter(pl.col("date") <= cal_end_date)
        daily_arr = daily_frame.select(["SPY", "AGG"]).to_numpy().astype(np.float64)

        best_hmm = _fit_hmm_best_of_n(daily_arr, config.simulation.seed, _HMM_RESTARTS, _HMM_ITER)

        daily_state_seq = best_hmm.predict(daily_arr)
        daily_posteriors = best_hmm.predict_proba(daily_arr)

        # Identify which daily HMM state is the crisis state (higher daily variance)
        daily_port = daily_arr.mean(axis=1)
        daily_state_vars = np.array(
            [
                np.var(daily_port[daily_state_seq == s])
                if (daily_state_seq == s).sum() >= _MIN_VARIANCE_OBS
                else 0.0
                for s in range(_N_REGIMES)
            ]
        )
        daily_crisis_state = int(np.argmax(daily_state_vars))

        # Label each quarter by fraction of crisis days vs. threshold
        daily_dates = daily_frame.get_column("date")
        crisis_frac = _crisis_fractions_per_quarter(
            daily_dates.dt.year().to_numpy(),
            daily_dates.dt.quarter().to_numpy(),
            daily_state_seq,
            daily_crisis_state,
        )

        q_years = _data.frame.get_column("date").dt.year().to_numpy()
        q_quarters = _data.frame.get_column("date").dt.quarter().to_numpy()
        raw_seq = np.array(
            [
                1 if crisis_frac.get((int(y), int(q)), 0.0) >= _CRISIS_DAY_FRACTION else 0
                for y, q in zip(q_years.tolist(), q_quarters.tolist(), strict=False)
            ],
            dtype=np.intp,
        )

        # Re-label to ensure canonical 0=calm, 1=crisis by quarterly portfolio variance
        weights = np.array([a.weight for a in config.portfolio.assets], dtype=np.float64)
        canonical_seq, sorted_states = _relabel_by_variance(raw_seq, returns, weights)

        # Per-regime quarterly covariances (all 4 assets)
        chols, means_sim, state_counts, regime_nus = _fit_per_regime_params(
            returns, canonical_seq, expected_quarterly_returns
        )

        # Empirical quarterly transition matrix
        t = np.zeros((_N_REGIMES, _N_REGIMES))
        for i in range(len(canonical_seq) - 1):
            t[canonical_seq[i], canonical_seq[i + 1]] += 1
        row_sums = t.sum(axis=1, keepdims=True)
        t = t / np.where(row_sums == 0, 1.0, row_sums)

        # Stationary crisis probability from the empirical transition matrix
        calm_to_crisis = float(t[0, 1])
        crisis_to_calm = float(t[1, 0])
        denom = calm_to_crisis + crisis_to_calm
        stationary_crisis = calm_to_crisis / denom if denom > 0 else 0.15

        # Use the fraction of crisis-state days in the most recent quarter as the
        # starting regime probability.  A full-quarter average (≈65 trading days)
        # is far more robust than a single last-day HMM posterior: end-of-quarter
        # days can look calm even after weeks of crisis (e.g. the last day of
        # Q3 2008, two weeks after Lehman, was a partial recovery).  The quarterly
        # fraction also captures regime persistence naturally — if Q1 had many
        # crisis days, Q2 starts with elevated crisis probability.
        last_q_key = (int(q_years[-1]), int(q_quarters[-1]))
        last_q_crisis_frac = float(crisis_frac.get(last_q_key, 0.0))
        current_state_prob = np.array([1.0 - last_q_crisis_frac, last_q_crisis_frac])

        # Apply minimum crisis floor: prevents over-confidence in calm state during
        # 1-quarter-ahead backtest windows where the most recent quarter was quiet.
        crisis_floor = stationary_crisis * _CRISIS_FLOOR_FRACTION
        if current_state_prob[1] < crisis_floor:
            current_state_prob = current_state_prob.copy()
            current_state_prob[1] = crisis_floor
            current_state_prob = current_state_prob / current_state_prob.sum()

        self.means_ = means_sim
        self.chols_ = chols
        self.transition_matrix_ = t
        self.current_state_prob_ = current_state_prob
        self.nus_ = regime_nus
        self.metadata_ = {
            **metadata_for_model(config),
            "n_calm_obs": state_counts[0],
            "n_crisis_obs": state_counts[1],
            "current_crisis_prob": float(current_state_prob[1]),
            "last_quarter_crisis_frac": last_q_crisis_frac,
            "calm_to_crisis_prob": calm_to_crisis,
            "crisis_persistence_prob": float(t[1, 1]),
            "crisis_day_fraction_threshold": _CRISIS_DAY_FRACTION,
            "n_daily_obs": len(daily_arr),
            "nu_calm": _NU_CALM,
            "nu_crisis": _NU_CRISIS,
            "stationary_crisis_prob": stationary_crisis,
            "crisis_floor_fraction": _CRISIS_FLOOR_FRACTION,
            "key_assumption": (
                f"2-state Gaussian HMM (calm/crisis) fitted on daily SPY + AGG "
                f"(VBMFX proxy pre-2003) returns; a quarter is crisis when "
                f">={_CRISIS_DAY_FRACTION:.0%} of its trading days are in the "
                f"high-variance daily state; calm regime: Ledoit-Wolf covariance "
                f"+ Student-t (df={_NU_CALM}); crisis regime: raw sample covariance "
                f"(no shrinkage, preserves observed severity) + Student-t "
                f"(df={_NU_CRISIS}, literature-standard for extreme regimes); when "
                f"crisis data is sparse, a conservative {_CRISIS_FALLBACK_SCALE:.0f}× "
                f"amplification of the global covariance serves as a prior. Starting "
                f"crisis probability = last-quarter crisis-day fraction (full-quarter "
                f"average), floored at {_CRISIS_FLOOR_FRACTION:.0%} of stationary."
            ),
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if self.means_ is None or self.chols_ is None:
            raise RuntimeError("Model must be fit before simulate().")

        n_regimes = len(self.means_)
        n_assets = self.chols_[0].shape[0]
        t = self.transition_matrix_

        # Vectorised regime path generation
        regimes = np.empty((n_scenarios, horizon_quarters), dtype=np.intp)
        regimes[:, 0] = rng.choice(n_regimes, size=n_scenarios, p=self.current_state_prob_)

        if horizon_quarters > 1:
            u = rng.random((n_scenarios, horizon_quarters - 1))
            for q in range(1, horizon_quarters):
                current = regimes[:, q - 1]
                cumprobs = np.cumsum(t[current], axis=1)  # (n_scenarios, n_regimes)
                regimes[:, q] = np.argmax(u[:, q - 1 : q] <= cumprobs, axis=1).astype(np.intp)

        # Draw returns per regime using multivariate Student-t.
        # z ~ N(0,I), v ~ χ²(ν): t = z * sqrt(ν/v) has distribution t_ν(0,I).
        # Σ is the scale matrix (not the second-moment matrix); Var = ν/(ν-2)·Σ.
        scenarios = np.empty((n_scenarios, horizon_quarters, n_assets), dtype=np.float64)
        for regime_idx in range(n_regimes):
            mask = regimes == regime_idx
            n_draws = int(mask.sum())
            if n_draws > 0:
                nu = self.nus_[regime_idx]
                z = rng.standard_normal((n_draws, n_assets))
                chi2_mix = rng.chisquare(nu, size=(n_draws,))
                t_draws = z * np.sqrt(nu / chi2_mix[:, np.newaxis])
                scenarios[mask] = t_draws @ self.chols_[regime_idx].T + self.means_[regime_idx]

        return np.maximum(scenarios, -0.999999).astype(np.float64, copy=False)


register_model(
    HMMRegimeMCModel.model_name,
    HMMRegimeMCModel,
    family=HMMRegimeMCModel.family,
    method="hmm_regime",
)
