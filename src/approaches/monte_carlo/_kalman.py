"""Mixed-frequency Kalman filter for latent daily private-asset log-returns.

State Space Model
-----------------
State s_t = [pe_t, re_t, cp_t, cr_t]  (4-dimensional)

  pe_t – latent daily PE log-return
  re_t – latent daily RE log-return
  cp_t – cumulative PE log-return inside the current quarter (resets each quarter)
  cr_t – cumulative RE log-return inside the current quarter

Transition (every trading day)
-------------------------------
  pe_t = b_pe · psp_t + w_pe_t          (proxy-driven; no AR persistence)
  re_t = b_re · vnq_t + w_re_t
  cp_t = cp_{t-1} + pe_t                (within-quarter running sum)
  cr_t = cr_{t-1} + re_t

  w_t ~ N(0, Q_t),  Q_t = G @ Q_base_t @ G'

  F = [[0, 0, 0, 0],    B = [[b_pe, 0   ],    G = [[1, 0],
       [0, 0, 0, 0],         [0,   b_re ],         [0, 1],
       [1, 0, 1, 0],         [b_pe, 0   ],         [1, 0],
       [0, 1, 0, 1]]         [0,   b_re ]]          [0, 1]]

  pe_t and cp_t share the same noise w_pe; re_t and cr_t share w_re.
  G encodes this: Q_full = G @ Q_base @ G' is rank-2 (4x4, singular).

Measurement (quarter-end dates only)
--------------------------------------
  y_q = H @ s_{T_q} + v_q,   H = [[0,0,1,0],[0,0,0,1]]
  y_q = log(1 + unsmoothed_quarterly_return)  for Cambridge PE and NCREIF RE
  v_q ~ N(0, R)   (appraisal measurement noise)

Quarter reset
-------------
At the first trading day of each new quarter, cp and cr are set to zero and
their rows/columns in P are zeroed — reflecting perfect knowledge that the
within-quarter accumulator starts from zero.

HMM-linked process noise
------------------------
Q_base_t is scaled by the canonical HMM regime on day t:
  Growth (0):              Q_base
  Deflationary crisis (1): q_crisis_scale × Q_base
  Inflationary crisis (2): q_crisis_scale × Q_base

Entry point: :func:`build_kalman_filter`
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from src.approaches.monte_carlo._proxy_data import ProxyPanel, load_proxy_panel

# ── State indices ─────────────────────────────────────────────────────────────
_IPE = 0   # latent daily PE log-return
_IRE = 1   # latent daily RE log-return
_ICP = 2   # cumulative PE log-return within quarter
_ICR = 3   # cumulative RE log-return within quarter

_N_STATE = 4
_N_OBS   = 2
_LOG2PI  = np.log(2.0 * np.pi)


# ── Dataclasses ───────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class KalmanParams:
    """Parameters for the mixed-frequency Kalman filter.

    Attributes
    ----------
    b_pe : float
        Proxy loading for PE (TLS Liquidity Beta from the IWM→PSP splice).
    b_re : float
        Proxy loading for RE (TLS Liquidity Beta from the IYR→VNQ splice).
    q_growth : ndarray, shape (2, 2)
        Base process-noise covariance in the Growth regime (daily scale).
    q_crisis : ndarray, shape (2, 2)
        Process-noise covariance in Crisis regimes (daily scale).
        Typically q_crisis = q_crisis_scale × q_growth.
    r_matrix : ndarray, shape (2, 2)
        Quarterly measurement-noise covariance.
    """

    b_pe: float
    b_re: float
    q_growth: np.ndarray
    q_crisis: np.ndarray
    r_matrix: np.ndarray


@dataclass(frozen=True, slots=True)
class KalmanResult:
    """Output of :func:`run_mixed_frequency_kalman`.

    Attributes
    ----------
    dates : ndarray, shape (T,)
        Daily dates aligned with proxy_panel.daily.
    pe_filtered : ndarray, shape (T,)
        Filtered posterior mean of the latent daily PE log-return (state[0]).
    re_filtered : ndarray, shape (T,)
        Filtered posterior mean of the latent daily RE log-return (state[1]).
    pe_variance : ndarray, shape (T,)
        Filtered posterior variance P[0, 0] for PE.
    re_variance : ndarray, shape (T,)
        Filtered posterior variance P[1, 1] for RE.
    log_likelihood : float
        Summed log p(y_q | y_{1:q-1}) over all quarterly observations.
    params : KalmanParams
        Parameters used for the run.
    """

    dates: np.ndarray
    pe_filtered: np.ndarray
    re_filtered: np.ndarray
    pe_variance: np.ndarray
    re_variance: np.ndarray
    log_likelihood: float
    params: KalmanParams


# ── System matrices ───────────────────────────────────────────────────────────

def _build_system_matrices(
    params: KalmanParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct the fixed system matrices (F, B, H, G).

    Returns
    -------
    F : (4, 4) state-transition matrix
    B : (4, 2) control-input matrix  [psp_log_ret, vnq_log_ret] → state
    H : (2, 4) measurement matrix    selects [cp, cr]
    G : (4, 2) noise-loading matrix  maps 2-D base noise into 4-D state
    """
    b = params.b_pe
    r = params.b_re

    F = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
    ])

    B = np.array([
        [b,   0.0],
        [0.0, r  ],
        [b,   0.0],
        [0.0, r  ],
    ])

    H = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])

    # pe and cp share the same noise draw; re and cr share theirs.
    G = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [0.0, 1.0],
    ])

    return F, B, H, G


def _expand_q(q_base: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Expand a 2×2 base noise matrix to the full 4×4 via G: Q_full = G @ Q_base @ G'."""
    return G @ q_base @ G.T


# ── Parameter estimation ──────────────────────────────────────────────────────

def estimate_params(
    proxy_panel: ProxyPanel,
    quarterly_pe_log_ret: np.ndarray,
    quarterly_re_log_ret: np.ndarray,
    *,
    q_crisis_scale: float = 3.0,
    r_fraction: float = 0.10,
) -> KalmanParams:
    """Estimate Kalman filter parameters from empirical moments.

    Process noise Q
    ~~~~~~~~~~~~~~~
    Approximated as the unexplained daily variance of the private series:
      q_pe_daily = Var(quarterly_pe) / 65    (÷ avg trading days per quarter)
    Q_crisis = q_crisis_scale × Q_growth to encode elevated regime uncertainty.

    Measurement noise R
    ~~~~~~~~~~~~~~~~~~~
    R = r_fraction × Var(quarterly) per asset, reflecting residual appraisal
    noise beyond what the FGW de-smoothing step removed.

    Proxy loadings
    ~~~~~~~~~~~~~~
    Taken directly from the TLS Liquidity Betas stored in the ProxyPanel.
    """
    q_pe = float(np.var(quarterly_pe_log_ret, ddof=1)) / 65.0
    q_re = float(np.var(quarterly_re_log_ret, ddof=1)) / 65.0
    q_growth = np.diag([q_pe, q_re])
    q_crisis = q_growth * q_crisis_scale

    r_pe = r_fraction * float(np.var(quarterly_pe_log_ret, ddof=1))
    r_re = r_fraction * float(np.var(quarterly_re_log_ret, ddof=1))

    return KalmanParams(
        b_pe=proxy_panel.pe_splice.tls_beta,
        b_re=proxy_panel.re_splice.tls_beta,
        q_growth=q_growth,
        q_crisis=q_crisis,
        r_matrix=np.diag([r_pe, r_re]),
    )


# ── Core filter ───────────────────────────────────────────────────────────────

def run_mixed_frequency_kalman(
    proxy_panel: ProxyPanel,
    quarterly_pe: pl.DataFrame,
    quarterly_re: pl.DataFrame,
    daily_hmm_states: np.ndarray,
    params: KalmanParams,
) -> KalmanResult:
    """Run the mixed-frequency Kalman filter.

    Parameters
    ----------
    proxy_panel : ProxyPanel
        Daily feature panel; provides ``psp_log_ret`` and ``vnq_log_ret``
        as control inputs and ``date`` for quarter identification.
    quarterly_pe : pl.DataFrame
        Cambridge PE unsmoothed returns.  Must have ``date`` (Date) and
        ``unsmoothed_return_decimal`` columns.
    quarterly_re : pl.DataFrame
        NCREIF RE unsmoothed returns.  Same schema as ``quarterly_pe``.
    daily_hmm_states : np.ndarray, shape (T,)
        Canonical HMM regime per day (0 = Growth, 1 = Deflationary,
        2 = Inflationary).  Must be aligned to ``proxy_panel.daily``.
    params : KalmanParams
        Filter parameters.

    Returns
    -------
    KalmanResult
    """
    daily  = proxy_panel.daily
    T      = daily.height

    if len(daily_hmm_states) != T:
        raise ValueError(
            f"daily_hmm_states length {len(daily_hmm_states)} "
            f"does not match proxy panel length {T}."
        )

    # ── Daily arrays ─────────────────────────────────────────────────────────
    psp         = daily.get_column("psp_log_ret").to_numpy()
    vnq         = daily.get_column("vnq_log_ret").to_numpy()
    daily_years = daily.get_column("date").dt.year().to_numpy()
    daily_qtrs  = daily.get_column("date").dt.quarter().to_numpy()
    dates       = daily.get_column("date").to_numpy()

    # ── Quarterly measurement lookup: (year, quarter) → [pe_log_ret, re_log_ret] ──
    pe_yrs = quarterly_pe.get_column("date").dt.year().to_list()
    pe_qts = quarterly_pe.get_column("date").dt.quarter().to_list()
    pe_ret = np.log1p(quarterly_pe.get_column("unsmoothed_return_decimal").to_numpy())

    re_yrs = quarterly_re.get_column("date").dt.year().to_list()
    re_qts = quarterly_re.get_column("date").dt.quarter().to_list()
    re_ret = np.log1p(quarterly_re.get_column("unsmoothed_return_decimal").to_numpy())

    pe_lookup: dict[tuple[int, int], float] = {
        (int(y), int(q)): float(r)
        for y, q, r in zip(pe_yrs, pe_qts, pe_ret.tolist(), strict=False)
    }
    re_lookup: dict[tuple[int, int], float] = {
        (int(y), int(q)): float(r)
        for y, q, r in zip(re_yrs, re_qts, re_ret.tolist(), strict=False)
    }

    # ── System matrices ───────────────────────────────────────────────────────
    F, B, H, G   = _build_system_matrices(params)
    Q_growth_4   = _expand_q(params.q_growth, G)
    Q_crisis_4   = _expand_q(params.q_crisis, G)
    R            = params.r_matrix
    I4           = np.eye(_N_STATE)

    # ── State and covariance initialisation ───────────────────────────────────
    x = np.zeros(_N_STATE)
    P = np.eye(_N_STATE) * 1e-3   # diffuse but not singular

    # ── Output buffers ────────────────────────────────────────────────────────
    pe_filtered = np.empty(T)
    re_filtered = np.empty(T)
    pe_variance = np.empty(T)
    re_variance = np.empty(T)
    log_lik     = 0.0

    prev_qtr_id: tuple[int, int] | None = None

    for t in range(T):
        qtr_id = (int(daily_years[t]), int(daily_qtrs[t]))

        # ── Quarter-start reset ───────────────────────────────────────────────
        # At the first trading day of each new quarter, cp and cr are known to
        # be zero (accumulation starts fresh).  Zero their P rows/cols to
        # reflect this certainty; the next predict step will rebuild them.
        if qtr_id != prev_qtr_id:
            x[_ICP] = 0.0
            x[_ICR] = 0.0
            P[_ICP, :] = 0.0;  P[:, _ICP] = 0.0
            P[_ICR, :] = 0.0;  P[:, _ICR] = 0.0
            prev_qtr_id = qtr_id

        # ── Predict step ──────────────────────────────────────────────────────
        u_t = np.array([psp[t], vnq[t]])
        Q_t = Q_crisis_4 if daily_hmm_states[t] in (1, 2) else Q_growth_4
        x_pred = F @ x + B @ u_t
        P_pred = F @ P @ F.T + Q_t

        # ── Measurement update (last trading day of each quarter only) ─────────
        is_last_in_qtr = (
            t == T - 1
            or (int(daily_years[t + 1]), int(daily_qtrs[t + 1])) != qtr_id
        )
        pe_obs = pe_lookup.get(qtr_id)
        re_obs = re_lookup.get(qtr_id)

        if is_last_in_qtr and pe_obs is not None and re_obs is not None:
            y   = np.array([pe_obs, re_obs])
            inn = y - H @ x_pred                                     # (2,) innovation
            S   = H @ P_pred @ H.T + R                              # (2, 2) innovation cov
            K   = P_pred @ H.T @ np.linalg.solve(S, np.eye(_N_OBS)) # (4, 2) Kalman gain

            # Joseph-form update: numerically stable even with near-singular P
            IKH = I4 - K @ H
            x   = x_pred + K @ inn
            P   = IKH @ P_pred @ IKH.T + K @ R @ K.T

            # Log-likelihood contribution: log N(inn; 0, S)
            sign, logdet = np.linalg.slogdet(S)
            if sign > 0:
                log_lik -= 0.5 * (
                    logdet
                    + float(inn @ np.linalg.solve(S, inn))
                    + _N_OBS * _LOG2PI
                )
        else:
            x = x_pred
            P = P_pred

        pe_filtered[t] = x[_IPE]
        re_filtered[t] = x[_IRE]
        pe_variance[t] = max(P[_IPE, _IPE], 0.0)
        re_variance[t] = max(P[_IRE, _IRE], 0.0)

    return KalmanResult(
        dates=dates,
        pe_filtered=pe_filtered,
        re_filtered=re_filtered,
        pe_variance=pe_variance,
        re_variance=re_variance,
        log_likelihood=log_lik,
        params=params,
    )


# ── High-level entry point ────────────────────────────────────────────────────

def build_kalman_filter(
    final_dir: Path,
    proxy_panel: ProxyPanel,
    daily_hmm_states: np.ndarray,
    *,
    q_crisis_scale: float = 3.0,
    r_fraction: float = 0.10,
    params: KalmanParams | None = None,
) -> KalmanResult:
    """Load private-asset data and run the mixed-frequency Kalman filter.

    This is the intended call-site from the HMM model.  It handles data
    loading and parameter estimation so the caller only needs to provide
    the final-data directory, the proxy panel already in memory, and the
    daily canonical HMM state sequence.

    Parameters
    ----------
    final_dir : Path
        ``data/final/`` directory.  Must contain
        ``Cambridge_Associates_unsmoothed.parquet`` and
        ``NCREIF_unsmoothed.parquet``.
    proxy_panel : ProxyPanel
        Already-loaded panel (avoids re-downloading proxies).
    daily_hmm_states : np.ndarray, shape (T,)
        Canonical HMM regime per day from the fitted 3-state model.
    q_crisis_scale : float
        Multiplier applied to Q_growth during Crisis regimes.  Default 3.
    r_fraction : float
        Measurement noise = r_fraction × quarterly return variance.
    params : KalmanParams or None
        Pre-built parameters.  Estimated from data when None.

    Returns
    -------
    KalmanResult
    """
    final_dir = Path(final_dir)

    quarterly_pe = pl.read_parquet(
        final_dir / "Cambridge_Associates_unsmoothed.parquet"
    )
    quarterly_re = pl.read_parquet(
        final_dir / "NCREIF_unsmoothed.parquet"
    )

    if params is None:
        pe_lr = np.log1p(quarterly_pe.get_column("unsmoothed_return_decimal").to_numpy())
        re_lr = np.log1p(quarterly_re.get_column("unsmoothed_return_decimal").to_numpy())
        params = estimate_params(
            proxy_panel, pe_lr, re_lr,
            q_crisis_scale=q_crisis_scale,
            r_fraction=r_fraction,
        )

    return run_mixed_frequency_kalman(
        proxy_panel, quarterly_pe, quarterly_re, daily_hmm_states, params
    )
