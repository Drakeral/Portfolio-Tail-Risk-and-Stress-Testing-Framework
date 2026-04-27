"""2-state Hidden Markov Model regime-switching Monte Carlo engine."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel

_N_REGIMES = 2
_MIN_STATE_OBS = 8   # minimum observations per state to fit a reliable LW covariance
_MIN_VARIANCE_OBS = 2
_HMM_ITER = 300


def _ensure_psd_cholesky(cov: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-8)
        return np.linalg.cholesky(eigvecs @ np.diag(eigvals) @ eigvecs.T)


class HMMRegimeMCModel(BaseRiskModel):
    """2-state Hidden Markov Model Monte Carlo engine.

    Fits a Gaussian HMM to quarterly returns to identify calm and crisis
    regimes. Per-regime covariances are estimated via Ledoit-Wolf shrinkage
    on the Viterbi-assigned observations. Simulation propagates regime
    membership forward using the learned Markov transition matrix, starting
    from the posterior regime probability at the last observed quarter.

    This directly addresses violation clustering (Christoffersen) caused by
    crises: once the model detects a crisis regime, subsequent quarters draw
    from crisis-calibrated parameters, raising VaR and reducing consecutive
    exceedances.
    """

    model_name = "mc_hmm_regime"
    family = "monte_carlo"

    def __init__(self) -> None:
        self.means_: list[np.ndarray] | None = None        # [calm_mean, crisis_mean]
        self.chols_: list[np.ndarray] | None = None        # [calm_chol, crisis_chol]
        self.transition_matrix_: np.ndarray | None = None  # shape (2, 2), rows sum to 1
        self.current_state_prob_: np.ndarray | None = None # P(calm), P(crisis) at last obs
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
    ) -> HMMRegimeMCModel:
        import warnings  # noqa: PLC0415

        from hmmlearn import hmm  # noqa: PLC0415

        weights = np.array([a.weight for a in config.portfolio.assets], dtype=np.float64)

        # Fit 2-state Gaussian HMM via Baum-Welch EM
        # Convergence warnings are expected on short windows; suppress them
        model = hmm.GaussianHMM(
            n_components=_N_REGIMES,
            covariance_type="full",
            n_iter=_HMM_ITER,
            random_state=config.simulation.seed,
            tol=1e-5,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(returns)

        # Viterbi hard assignments and forward-backward posteriors
        state_seq = model.predict(returns)
        state_posteriors = model.predict_proba(returns)

        # Identify which HMM state is the crisis regime (higher portfolio variance)
        port_returns = returns @ weights
        state_vars = np.array([
            np.var(port_returns[state_seq == s])
            if (state_seq == s).sum() >= _MIN_VARIANCE_OBS else 0.0
            for s in range(_N_REGIMES)
        ])
        crisis_hmm = int(np.argmax(state_vars))
        calm_hmm = 1 - crisis_hmm

        global_mean = returns.mean(axis=0)

        # Per-state LW covariance and simulation mean
        chols: list[np.ndarray] = [None, None]  # type: ignore[list-item]
        means_sim: list[np.ndarray] = [None, None]  # type: ignore[list-item]
        state_counts: list[int] = [0, 0]

        for out_idx, hmm_idx in enumerate([calm_hmm, crisis_hmm]):
            mask = state_seq == hmm_idx
            n_state = int(mask.sum())
            state_counts[out_idx] = n_state

            if n_state >= _MIN_STATE_OBS:
                state_returns = returns[mask]
                lw = LedoitWolf()
                lw.fit(state_returns)
                cov = lw.covariance_
                state_mean = state_returns.mean(axis=0)
            else:
                # Too few observations — fall back to global LW covariance
                lw = LedoitWolf()
                lw.fit(returns)
                cov = lw.covariance_
                state_mean = global_mean

            chols[out_idx] = _ensure_psd_cholesky(cov)
            # Simulation mean: forward-looking expected return offset by regime deviation
            means_sim[out_idx] = expected_quarterly_returns + (state_mean - global_mean)

        # Transition matrix reordered to [calm=0, crisis=1]
        t_raw = model.transmat_
        order = [calm_hmm, crisis_hmm]
        t = t_raw[np.ix_(order, order)]

        # Current regime posterior from the last observation (reordered)
        last_posterior = state_posteriors[-1]
        current_state_prob = np.array([last_posterior[calm_hmm], last_posterior[crisis_hmm]])

        self.means_ = means_sim
        self.chols_ = chols
        self.transition_matrix_ = t
        self.current_state_prob_ = current_state_prob
        self.metadata_ = {
            **metadata_for_model(config),
            "n_calm_obs": state_counts[0],
            "n_crisis_obs": state_counts[1],
            "current_crisis_prob": float(current_state_prob[1]),
            "calm_to_crisis_prob": float(t[0, 1]),
            "crisis_persistence_prob": float(t[1, 1]),
            "key_assumption": (
                "2-state Gaussian HMM (calm/crisis) with LW per-regime covariance. "
                "Simulation propagates regime via learned Markov chain; "
                "once a crisis is detected, subsequent quarters draw from "
                "crisis-calibrated parameters."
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

        n_assets = self.chols_[0].shape[0]
        t = self.transition_matrix_

        # --- vectorised regime path generation ---
        # regimes[s, q] ∈ {0=calm, 1=crisis}
        regimes = np.empty((n_scenarios, horizon_quarters), dtype=np.intp)
        regimes[:, 0] = rng.choice(_N_REGIMES, size=n_scenarios, p=self.current_state_prob_)

        if horizon_quarters > 1:
            # Pre-draw uniform samples for all transitions at once
            u = rng.random((n_scenarios, horizon_quarters - 1))
            for q in range(1, horizon_quarters):
                # Probability of transitioning to crisis given current regime
                p_crisis_next = np.where(
                    regimes[:, q - 1] == 0, t[0, 1], t[1, 1]
                )
                regimes[:, q] = (u[:, q - 1] < p_crisis_next).astype(np.intp)

        # --- draw returns per regime (vectorised over scenarios x quarters) ---
        scenarios = np.empty((n_scenarios, horizon_quarters, n_assets), dtype=np.float64)
        for regime_idx in range(_N_REGIMES):
            mask = regimes == regime_idx          # (n_scenarios, horizon_quarters)
            n_draws = int(mask.sum())
            if n_draws > 0:
                z = rng.standard_normal((n_draws, n_assets))
                scenarios[mask] = z @ self.chols_[regime_idx].T + self.means_[regime_idx]

        return np.maximum(scenarios, -0.999999).astype(np.float64, copy=False)


register_model(
    HMMRegimeMCModel.model_name,
    HMMRegimeMCModel,
    family=HMMRegimeMCModel.family,
    method="hmm_regime",
)
