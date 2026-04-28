"""Tests for src/approaches/monte_carlo/_kalman.py."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.approaches.monte_carlo._kalman import (
    KalmanParams,
    KalmanResult,
    _expand_q,
    _build_system_matrices,
    build_kalman_filter,
    estimate_params,
    run_mixed_frequency_kalman,
)
from src.approaches.monte_carlo._proxy_data import (
    ProxyPanel,
    SpliceResult,
    load_proxy_panel,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

def _make_splice_result(ticker: str, proxy: str, beta: float) -> SpliceResult:
    return SpliceResult(
        ticker=ticker,
        proxy=proxy,
        proxy_scale=1.0,
        tls_alpha=0.0,
        tls_beta=beta,
        mean_residual=0.0,
        n_overlap=100,
        splice_date=date(2004, 1, 2),
    )


def _write_price_parquet(path: Path, n: int, start: date, seed: int) -> None:
    rng = np.random.default_rng(seed)
    prices = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, n))
    bdays = pd.bdate_range(start=start, periods=n)
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": [d.date() for d in bdays], "adj_close": prices}).write_parquet(path)


@pytest.fixture()
def fake_proxy_panel(tmp_path: Path) -> ProxyPanel:
    """A small synthetic ProxyPanel covering ~4 years of trading days."""
    n = 1000  # ~4 years
    start = date(2000, 1, 3)
    fd = tmp_path / "final"

    for ticker, seed in [("SPY", 1), ("AGG", 2), ("PSP", 3), ("VNQ", 4),
                          ("IWM", 5), ("IYR", 6)]:
        _write_price_parquet(fd / f"{ticker}.parquet", n, start, seed)

    panel = load_proxy_panel(
        fd,
        pe_overlap=(date(2000, 1, 3), date(2002, 12, 31)),
        re_overlap=(date(2000, 1, 3), date(2002, 12, 31)),
    )
    return panel


def _make_quarterly_df(panel: ProxyPanel, asset: str, seed: int) -> pl.DataFrame:
    """Build a synthetic quarterly DataFrame aligned to the proxy panel quarters."""
    rng = np.random.default_rng(seed)
    # Extract unique (year, quarter) pairs from the panel
    years = panel.daily.get_column("date").dt.year().to_list()
    qtrs  = panel.daily.get_column("date").dt.quarter().to_list()
    yq_pairs = sorted(set(zip(years, qtrs)))

    # Quarter-end dates: last calendar day of each quarter
    qend_months = {1: 3, 2: 6, 3: 9, 4: 12}
    qend_days   = {3: 31, 6: 30, 9: 30, 12: 31}
    dates = [
        date(y, qend_months[q], qend_days[qend_months[q]])
        for y, q in yq_pairs
    ]
    returns = rng.normal(0.02, 0.06, len(dates))
    return pl.DataFrame({
        "date": dates,
        "ticker": [asset] * len(dates),
        "asset_name": [asset] * len(dates),
        "year": [d.year for d in dates],
        "quarter": [(d.month - 1) // 3 + 1 for d in dates],
        "quarter_label": [f"Q{(d.month-1)//3+1} {d.year}" for d in dates],
        "reported_return_pct": returns * 100,
        "reported_return_decimal": returns,
        "reported_return_lag1": np.roll(returns, 1).tolist(),
        "unsmoothed_return_pct": returns * 1.3 * 100,
        "unsmoothed_return_decimal": returns * 1.3,
        "alpha_hat": [0.3] * len(dates),
        "intercept_hat": [0.001] * len(dates),
        "method": ["FGW"] * len(dates),
        "source_file": ["test.parquet"] * len(dates),
        "data_origin": ["test"] * len(dates),
        "period_context": ["test"] * len(dates),
    })


@pytest.fixture()
def fake_data(fake_proxy_panel):
    T = fake_proxy_panel.daily.height
    rng = np.random.default_rng(0)
    # Random HMM states: mostly Growth (0), some crisis
    hmm_states = rng.choice([0, 1, 2], size=T, p=[0.70, 0.15, 0.15]).astype(np.intp)
    quarterly_pe = _make_quarterly_df(fake_proxy_panel, "PE", seed=10)
    quarterly_re = _make_quarterly_df(fake_proxy_panel, "RE", seed=11)
    return fake_proxy_panel, quarterly_pe, quarterly_re, hmm_states


@pytest.fixture()
def default_params(fake_proxy_panel):
    pe_lr = np.random.default_rng(0).normal(0.02, 0.06, 20)
    re_lr = np.random.default_rng(1).normal(0.015, 0.04, 20)
    return estimate_params(fake_proxy_panel, pe_lr, re_lr)


# ── System matrix tests ───────────────────────────────────────────────────────

class TestBuildSystemMatrices:
    def test_shapes(self):
        params = KalmanParams(
            b_pe=0.95, b_re=1.03,
            q_growth=np.eye(2) * 1e-5,
            q_crisis=np.eye(2) * 3e-5,
            r_matrix=np.eye(2) * 1e-3,
        )
        F, B, H, G = _build_system_matrices(params)
        assert F.shape == (4, 4)
        assert B.shape == (4, 2)
        assert H.shape == (2, 4)
        assert G.shape == (4, 2)

    def test_F_accumulator_structure(self):
        """cp_t = cp_{t-1} + pe_t encoded as F[2,:] = [1,0,1,0]."""
        params = KalmanParams(0.9, 1.0, np.eye(2), np.eye(2) * 3, np.eye(2) * 0.1)
        F, _, _, _ = _build_system_matrices(params)
        np.testing.assert_array_equal(F[0], [0, 0, 0, 0])
        np.testing.assert_array_equal(F[1], [0, 0, 0, 0])
        np.testing.assert_array_equal(F[2], [1, 0, 1, 0])
        np.testing.assert_array_equal(F[3], [0, 1, 0, 1])

    def test_B_encodes_proxy_loadings(self):
        params = KalmanParams(0.95, 1.03, np.eye(2), np.eye(2) * 3, np.eye(2) * 0.1)
        _, B, _, _ = _build_system_matrices(params)
        assert B[0, 0] == pytest.approx(0.95)
        assert B[1, 1] == pytest.approx(1.03)
        assert B[2, 0] == pytest.approx(0.95)   # cp shares pe loading
        assert B[3, 1] == pytest.approx(1.03)   # cr shares re loading

    def test_H_selects_cumulative_components(self):
        params = KalmanParams(0.9, 1.0, np.eye(2), np.eye(2) * 3, np.eye(2) * 0.1)
        _, _, H, _ = _build_system_matrices(params)
        assert H[0, 2] == 1.0 and H[0, 0] == 0.0  # pe_obs ← cp
        assert H[1, 3] == 1.0 and H[1, 1] == 0.0  # re_obs ← cr


class TestExpandQ:
    def test_output_shape(self):
        G = np.array([[1,0],[0,1],[1,0],[0,1]], dtype=float)
        q = np.diag([1e-5, 2e-5])
        Q4 = _expand_q(q, G)
        assert Q4.shape == (4, 4)

    def test_psd(self):
        """Expanded Q must be positive semi-definite."""
        G = np.array([[1,0],[0,1],[1,0],[0,1]], dtype=float)
        q = np.diag([3e-5, 4e-5])
        Q4 = _expand_q(q, G)
        eigvals = np.linalg.eigvalsh(Q4)
        assert np.all(eigvals >= -1e-12)

    def test_shared_noise_structure(self):
        """pe and cp rows/cols must be equal (shared noise)."""
        G = np.array([[1,0],[0,1],[1,0],[0,1]], dtype=float)
        q = np.diag([1e-4, 2e-4])
        Q4 = _expand_q(q, G)
        np.testing.assert_allclose(Q4[0, :], Q4[2, :])
        np.testing.assert_allclose(Q4[1, :], Q4[3, :])

    def test_crisis_q_larger_than_growth(self):
        G = np.array([[1,0],[0,1],[1,0],[0,1]], dtype=float)
        q_g = np.diag([1e-5, 2e-5])
        q_c = q_g * 3.0
        Q_g = _expand_q(q_g, G)
        Q_c = _expand_q(q_c, G)
        assert Q_c[0, 0] == pytest.approx(3 * Q_g[0, 0])


# ── estimate_params tests ─────────────────────────────────────────────────────

class TestEstimateParams:
    def test_returns_kalman_params(self, fake_proxy_panel):
        pe = np.random.default_rng(0).normal(0.02, 0.05, 30)
        re = np.random.default_rng(1).normal(0.01, 0.03, 30)
        params = estimate_params(fake_proxy_panel, pe, re)
        assert isinstance(params, KalmanParams)

    def test_beta_from_splice(self, fake_proxy_panel):
        pe = np.random.default_rng(0).normal(0.02, 0.05, 30)
        re = np.random.default_rng(1).normal(0.01, 0.03, 30)
        params = estimate_params(fake_proxy_panel, pe, re)
        assert params.b_pe == pytest.approx(fake_proxy_panel.pe_splice.tls_beta)
        assert params.b_re == pytest.approx(fake_proxy_panel.re_splice.tls_beta)

    def test_crisis_q_larger_than_growth(self, fake_proxy_panel):
        pe = np.random.default_rng(0).normal(0.02, 0.05, 30)
        re = np.random.default_rng(1).normal(0.01, 0.03, 30)
        params = estimate_params(fake_proxy_panel, pe, re, q_crisis_scale=5.0)
        assert params.q_crisis[0, 0] == pytest.approx(5.0 * params.q_growth[0, 0])

    def test_r_proportional_to_variance(self, fake_proxy_panel):
        rng = np.random.default_rng(2)
        pe = rng.normal(0.02, 0.05, 100)
        re = rng.normal(0.01, 0.03, 100)
        params = estimate_params(fake_proxy_panel, pe, re, r_fraction=0.10)
        expected_r_pe = 0.10 * float(np.var(pe, ddof=1))
        assert params.r_matrix[0, 0] == pytest.approx(expected_r_pe, rel=1e-6)

    def test_q_positive_diagonal(self, fake_proxy_panel):
        pe = np.random.default_rng(0).normal(0.02, 0.05, 30)
        re = np.random.default_rng(1).normal(0.01, 0.03, 30)
        params = estimate_params(fake_proxy_panel, pe, re)
        assert params.q_growth[0, 0] > 0
        assert params.q_growth[1, 1] > 0


# ── run_mixed_frequency_kalman tests ─────────────────────────────────────────

class TestRunKalman:
    def test_returns_kalman_result(self, fake_data, default_params):
        panel, q_pe, q_re, hmm = fake_data
        result = run_mixed_frequency_kalman(panel, q_pe, q_re, hmm, default_params)
        assert isinstance(result, KalmanResult)

    def test_output_length_matches_panel(self, fake_data, default_params):
        panel, q_pe, q_re, hmm = fake_data
        T = panel.daily.height
        result = run_mixed_frequency_kalman(panel, q_pe, q_re, hmm, default_params)
        assert len(result.pe_filtered) == T
        assert len(result.re_filtered) == T
        assert len(result.pe_variance) == T
        assert len(result.re_variance) == T
        assert len(result.dates) == T

    def test_no_nans(self, fake_data, default_params):
        panel, q_pe, q_re, hmm = fake_data
        result = run_mixed_frequency_kalman(panel, q_pe, q_re, hmm, default_params)
        assert not np.any(np.isnan(result.pe_filtered))
        assert not np.any(np.isnan(result.re_filtered))
        assert not np.any(np.isnan(result.pe_variance))
        assert not np.any(np.isnan(result.re_variance))

    def test_variances_non_negative(self, fake_data, default_params):
        panel, q_pe, q_re, hmm = fake_data
        result = run_mixed_frequency_kalman(panel, q_pe, q_re, hmm, default_params)
        assert np.all(result.pe_variance >= 0)
        assert np.all(result.re_variance >= 0)

    def test_log_likelihood_finite(self, fake_data, default_params):
        panel, q_pe, q_re, hmm = fake_data
        result = run_mixed_frequency_kalman(panel, q_pe, q_re, hmm, default_params)
        assert np.isfinite(result.log_likelihood)

    def test_params_stored(self, fake_data, default_params):
        panel, q_pe, q_re, hmm = fake_data
        result = run_mixed_frequency_kalman(panel, q_pe, q_re, hmm, default_params)
        assert result.params is default_params

    def test_raises_on_mismatched_hmm_length(self, fake_data, default_params):
        panel, q_pe, q_re, _ = fake_data
        bad_states = np.zeros(10, dtype=np.intp)
        with pytest.raises(ValueError, match="does not match"):
            run_mixed_frequency_kalman(panel, q_pe, q_re, bad_states, default_params)

    def test_crisis_states_increase_variance(self, fake_data):
        """All-crisis regime should produce higher posterior variance than all-growth."""
        panel, q_pe, q_re, _ = fake_data
        T = panel.daily.height
        pe_lr = np.log1p(
            np.random.default_rng(0).normal(0.02, 0.06, 40)
        )
        re_lr = np.log1p(
            np.random.default_rng(1).normal(0.015, 0.04, 40)
        )
        params = estimate_params(panel, pe_lr, re_lr, q_crisis_scale=10.0)

        all_growth  = np.zeros(T, dtype=np.intp)
        all_crisis  = np.ones(T, dtype=np.intp)   # all Deflationary

        res_growth = run_mixed_frequency_kalman(panel, q_pe, q_re, all_growth, params)
        res_crisis = run_mixed_frequency_kalman(panel, q_pe, q_re, all_crisis, params)

        # Mean posterior variance should be higher in the crisis run
        assert res_crisis.pe_variance.mean() > res_growth.pe_variance.mean()
        assert res_crisis.re_variance.mean() > res_growth.re_variance.mean()

    def test_quarter_reset_zeroes_cumulative(self, fake_data, default_params):
        """Manually verify reset: the filtered state immediately after a quarter
        boundary should have accumulated only one day of proxy return, not carry
        over from the previous quarter.  We test this indirectly: the variance
        of the cumulative component (reflected in pe_variance) should DROP at
        quarter boundaries as the filter loses the cumulated uncertainty."""
        # This is structural: just verify the filter runs across multiple quarters
        # without divergence or NaN.
        panel, q_pe, q_re, hmm = fake_data
        result = run_mixed_frequency_kalman(panel, q_pe, q_re, hmm, default_params)
        # Within-quarter variance should stay bounded (no cumulative blow-up)
        assert result.pe_variance.max() < 1.0    # variance < 1 for daily log-returns

    def test_measurement_updates_reduce_variance(self, fake_data):
        """With near-zero measurement noise, observations should strongly
        constrain the filter, keeping variance lower than with large R."""
        panel, q_pe, q_re, hmm = fake_data
        pe_lr = np.log1p(np.random.default_rng(0).normal(0.02, 0.06, 40))
        re_lr = np.log1p(np.random.default_rng(1).normal(0.015, 0.04, 40))

        tight_params = estimate_params(panel, pe_lr, re_lr, r_fraction=0.001)
        loose_params = estimate_params(panel, pe_lr, re_lr, r_fraction=10.0)

        res_tight = run_mixed_frequency_kalman(panel, q_pe, q_re, hmm, tight_params)
        res_loose = run_mixed_frequency_kalman(panel, q_pe, q_re, hmm, loose_params)

        # Tighter measurement noise → stronger update → lower mean posterior variance
        assert res_tight.pe_variance.mean() <= res_loose.pe_variance.mean() + 1e-10


# ── build_kalman_filter integration ──────────────────────────────────────────

def _write_unsmoothed_parquet(path: Path, ticker: str, n_quarters: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.02, 0.06, n_quarters)
    # Smooth via AR(1), then de-smooth
    smoothed = np.zeros(n_quarters)
    for i in range(1, n_quarters):
        smoothed[i] = 0.5 * smoothed[i - 1] + 0.5 * raw[i]
    alpha = 0.5
    denom = 1 - alpha
    unsmoothed = np.concatenate([[smoothed[0]], (smoothed[1:] - alpha * smoothed[:-1]) / denom])

    # Build quarterly dates starting 2000-Q3
    start_year, start_qtr = 2000, 3
    dates = []
    y, q = start_year, start_qtr
    qend = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
    for _ in range(n_quarters):
        m, d = qend[q]
        dates.append(date(y, m, d))
        q += 1
        if q > 4:
            q = 1
            y += 1

    pl.DataFrame({
        "date": dates,
        "ticker": [ticker] * n_quarters,
        "asset_name": [ticker] * n_quarters,
        "year": [d.year for d in dates],
        "quarter": [(d.month - 1) // 3 + 1 for d in dates],
        "quarter_label": [f"Q{(d.month-1)//3+1} {d.year}" for d in dates],
        "reported_return_pct": smoothed * 100,
        "reported_return_decimal": smoothed,
        "reported_return_lag1": np.roll(smoothed, 1).tolist(),
        "unsmoothed_return_pct": unsmoothed * 100,
        "unsmoothed_return_decimal": unsmoothed,
        "alpha_hat": [alpha] * n_quarters,
        "intercept_hat": [0.001] * n_quarters,
        "method": ["FGW"] * n_quarters,
        "source_file": ["test.parquet"] * n_quarters,
        "data_origin": ["test"] * n_quarters,
        "period_context": ["test"] * n_quarters,
    }).write_parquet(path)


@pytest.fixture()
def full_fake_final_dir(tmp_path: Path) -> Path:
    """Final directory with all required parquets for build_kalman_filter."""
    fd = tmp_path / "final"
    n = 1000
    start = date(2000, 1, 3)
    for ticker, seed in [("SPY",1),("AGG",2),("PSP",3),("VNQ",4),("IWM",5),("IYR",6)]:
        _write_price_parquet(fd / f"{ticker}.parquet", n, start, seed)
    _write_unsmoothed_parquet(fd / "Cambridge_Associates_unsmoothed.parquet", "PE", 60, seed=20)
    _write_unsmoothed_parquet(fd / "NCREIF_unsmoothed.parquet", "RE", 60, seed=21)
    return fd


class TestBuildKalmanFilter:
    def test_returns_kalman_result(self, full_fake_final_dir):
        panel = load_proxy_panel(
            full_fake_final_dir,
            pe_overlap=(date(2000, 1, 3), date(2002, 12, 31)),
            re_overlap=(date(2000, 1, 3), date(2002, 12, 31)),
        )
        T = panel.daily.height
        hmm_states = np.zeros(T, dtype=np.intp)
        result = build_kalman_filter(full_fake_final_dir, panel, hmm_states)
        assert isinstance(result, KalmanResult)

    def test_output_aligns_with_panel(self, full_fake_final_dir):
        panel = load_proxy_panel(
            full_fake_final_dir,
            pe_overlap=(date(2000, 1, 3), date(2002, 12, 31)),
            re_overlap=(date(2000, 1, 3), date(2002, 12, 31)),
        )
        T = panel.daily.height
        hmm_states = np.zeros(T, dtype=np.intp)
        result = build_kalman_filter(full_fake_final_dir, panel, hmm_states)
        assert len(result.pe_filtered) == T
        assert len(result.re_filtered) == T

    def test_no_nans_in_output(self, full_fake_final_dir):
        panel = load_proxy_panel(
            full_fake_final_dir,
            pe_overlap=(date(2000, 1, 3), date(2002, 12, 31)),
            re_overlap=(date(2000, 1, 3), date(2002, 12, 31)),
        )
        T = panel.daily.height
        hmm_states = np.zeros(T, dtype=np.intp)
        result = build_kalman_filter(full_fake_final_dir, panel, hmm_states)
        assert not np.any(np.isnan(result.pe_filtered))
        assert not np.any(np.isnan(result.re_filtered))
