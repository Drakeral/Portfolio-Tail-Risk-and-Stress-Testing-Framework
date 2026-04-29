"""Tests for src/approaches/monte_carlo/_proxy_data.py."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.approaches.monte_carlo._proxy_data import (
    _MIN_OVERLAP_ROWS,
    ProxyPanel,
    SpliceResult,
    _mean_rev_corrections,
    _rolling_corr,
    _splice,
    load_proxy_panel,
    tls_regression,
)

if TYPE_CHECKING:
    from pathlib import Path

# ── TLS regression ────────────────────────────────────────────────────────────


class TestTLSRegression:
    """Tests for the tls_regression() function."""

    def test_perfect_linear_relationship(self):
        """When y = 2x + 1 exactly (no noise), TLS should recover (alpha=1, beta=2)."""
        x = np.linspace(-1, 1, 100)
        y = 2.0 * x + 1.0
        alpha, beta = tls_regression(x, y)
        assert abs(alpha - 1.0) < 1e-6
        assert abs(beta - 2.0) < 1e-6

    def test_noisy_linear_relationship(self):
        """TLS slope should be within reasonable range for noisy linear data."""
        rng = np.random.default_rng(42)
        x = rng.normal(0, 0.01, 300)
        y = 1.35 * x + rng.normal(0, 0.002, 300)
        _alpha, beta = tls_regression(x, y)
        assert 1.1 < beta < 1.6, f"beta={beta} out of expected range [1.1, 1.6]"

    def test_tls_slope_larger_than_ols_for_x_noise(self):
        """TLS slope ≥ OLS slope when x has measurement error (Frisch 1934)."""
        rng = np.random.default_rng(7)
        true_x = rng.normal(0, 0.01, 200)
        y = 1.5 * true_x + rng.normal(0, 0.001, 200)
        x_noisy = true_x + rng.normal(0, 0.005, 200)  # observed x with error

        _, tls_beta = tls_regression(x_noisy, y)
        # OLS via numpy
        ols_mat = np.column_stack([np.ones(200), x_noisy])
        _, ols_beta = np.linalg.lstsq(ols_mat, y, rcond=None)[0]
        # TLS should correct for attenuation bias → larger slope
        assert tls_beta >= ols_beta - 1e-6

    def test_returns_floats(self):
        """TLS should return Python floats."""
        x = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
        y = np.array([0.015, -0.025, 0.04, -0.005, 0.022])
        alpha, beta = tls_regression(x, y)
        assert isinstance(alpha, float)
        assert isinstance(beta, float)

    def test_raises_on_single_observation(self):
        """Fewer than 2 observations should raise ValueError."""
        with pytest.raises(ValueError, match="at least 2"):
            tls_regression(np.array([0.01]), np.array([0.01]))


# ── Mean-reversion correction ─────────────────────────────────────────────────


class TestMeanRevCorrections:
    """Tests for _mean_rev_corrections()."""

    def test_last_element_equals_bias(self):
        """Last element of corrections equals the bias exactly."""
        bias = 0.005
        corr = _mean_rev_corrections(50, bias, halflife=21)
        assert abs(corr[-1] - bias) < 1e-12

    def test_monotonically_increasing(self):
        """Correction should increase as we approach the splice (toward index n-1)."""
        corr = _mean_rev_corrections(100, bias=0.003, halflife=21)
        assert np.all(np.diff(corr) >= 0)

    def test_first_element_near_zero_for_long_history(self):
        """200 trading days back with halflife=21 should be essentially 0."""
        corr = _mean_rev_corrections(200, bias=0.01, halflife=21)
        assert corr[0] < 1e-4

    def test_negative_bias_gives_negative_corrections(self):
        """Negative bias produces all-negative corrections."""
        corr = _mean_rev_corrections(30, bias=-0.002, halflife=10)
        assert np.all(corr <= 0)

    def test_halflife_at_correct_position(self):
        """At distance == halflife from splice, correction ≈ bias / 2."""
        halflife = 21
        n = halflife + 1  # index 0 = 21 days before splice
        corr = _mean_rev_corrections(n, bias=1.0, halflife=halflife)
        assert abs(corr[0] - 0.5) < 0.01


# ── _splice ──────────────────────────────────────────────────────────────────


def _make_price_series(n: int, start: date, seed: int, col: str) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    prices = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, n))
    bdays = pd.bdate_range(start=start, periods=n)
    # Skip first price (no prior), compute log returns from pairs
    log_rets = np.log(prices[1:] / prices[:-1])
    return pl.DataFrame(
        {
            "date": [d.date() for d in bdays[1:]],
            col: log_rets,
        }
    )


class TestSplice:
    """Verify splice mechanics with synthetic data.

    Proxy covers 2001-01-02 → ~2006 (1300 days).
    Actual covers 2003-01-02 → ~2005 (500 days).
    Overlap window used: 2003-01-02 - 2004-12-31 (~500 common trading days).
    """

    _OVERLAP = (date(2003, 1, 2), date(2004, 12, 31))

    @pytest.fixture
    def proxy_and_actual(self):
        """Return synthetic proxy and actual DataFrames for splice tests."""
        # 1300 trading days from 2001-01-02 → covers well past 2004-12-31
        proxy_lr = _make_price_series(1300, date(2001, 1, 2), seed=1, col="proxy_lr")
        # 500 trading days from 2003-01-02 → overlap with proxy in 2003-2004
        actual_lr = _make_price_series(500, date(2003, 1, 2), seed=2, col="actual_lr")
        return proxy_lr, actual_lr

    def test_no_duplicated_dates(self, proxy_and_actual):
        """Spliced series should have no duplicate dates."""
        proxy_lr, actual_lr = proxy_and_actual
        spliced, _ = _splice(
            proxy_lr,
            actual_lr,
            "proxy_lr",
            "actual_lr",
            1.0,
            *self._OVERLAP,
            halflife=21,
        )
        assert spliced.get_column("date").n_unique() == spliced.height

    def test_sorted_by_date(self, proxy_and_actual):
        """Spliced series should be sorted ascending by date."""
        proxy_lr, actual_lr = proxy_and_actual
        spliced, _ = _splice(
            proxy_lr,
            actual_lr,
            "proxy_lr",
            "actual_lr",
            1.0,
            *self._OVERLAP,
            halflife=21,
        )
        dates = spliced.get_column("date").to_numpy()
        assert np.all(dates[1:] >= dates[:-1])

    def test_actual_rows_unchanged_post_splice(self, proxy_and_actual):
        """Post-splice rows must exactly match the actual ETF returns."""
        proxy_lr, actual_lr = proxy_and_actual
        spliced, meta = _splice(
            proxy_lr,
            actual_lr,
            "proxy_lr",
            "actual_lr",
            1.0,
            *self._OVERLAP,
            halflife=21,
        )
        post = spliced.filter(pl.col("date") >= meta.splice_date)
        expected = actual_lr.filter(pl.col("date") >= meta.splice_date)
        np.testing.assert_allclose(
            post.get_column("actual_lr").to_numpy(),
            expected.get_column("actual_lr").to_numpy(),
        )

    def test_splice_result_metadata(self, proxy_and_actual):
        """SpliceResult should carry correct metadata."""
        proxy_lr, actual_lr = proxy_and_actual
        _, meta = _splice(
            proxy_lr,
            actual_lr,
            "proxy_lr",
            "actual_lr",
            1.35,
            *self._OVERLAP,
            halflife=21,
        )
        assert isinstance(meta, SpliceResult)
        assert meta.proxy_scale == 1.35
        assert meta.n_overlap >= _MIN_OVERLAP_ROWS
        assert isinstance(meta.tls_alpha, float)
        assert isinstance(meta.tls_beta, float)

    def test_raises_on_insufficient_overlap(self, proxy_and_actual):
        """Too-short overlap window should raise ValueError."""
        proxy_lr, actual_lr = proxy_and_actual
        with pytest.raises(ValueError, match="TLS overlap"):
            _splice(
                proxy_lr,
                actual_lr,
                "proxy_lr",
                "actual_lr",
                1.0,
                date(2003, 1, 2),
                date(2003, 1, 15),  # ~10 trading days
                halflife=21,
            )

    def test_pre_splice_no_nulls(self, proxy_and_actual):
        """Pre-splice synthetic rows should contain no nulls."""
        proxy_lr, actual_lr = proxy_and_actual
        spliced, meta = _splice(
            proxy_lr,
            actual_lr,
            "proxy_lr",
            "actual_lr",
            1.0,
            *self._OVERLAP,
            halflife=21,
        )
        pre = spliced.filter(pl.col("date") < meta.splice_date)
        assert pre.get_column("actual_lr").null_count() == 0


# ── Rolling correlation ───────────────────────────────────────────────────────


class TestRollingCorr:
    """Tests for _rolling_corr()."""

    def test_output_column_present(self):
        """Output DataFrame should contain the named correlation column."""
        dates = pd.bdate_range(start=date(2020, 1, 2), periods=30)
        rng = np.random.default_rng(0)
        df = pl.DataFrame(
            {
                "date": [d.date() for d in dates],
                "x": rng.normal(size=30),
                "y": rng.normal(size=30),
            }
        )
        out = _rolling_corr(df, "x", "y", window=10, out_col="corr")
        assert "corr" in out.columns

    def test_values_in_range(self):
        """Rolling correlation values should be in [-1, 1]."""
        dates = pd.bdate_range(start=date(2020, 1, 2), periods=60)
        rng = np.random.default_rng(1)
        x = rng.normal(size=60)
        y = x + rng.normal(scale=0.2, size=60)
        df = pl.DataFrame({"date": [d.date() for d in dates], "x": x, "y": y})
        out = _rolling_corr(df, "x", "y", window=21, out_col="corr")
        valid = out.get_column("corr").drop_nulls().to_numpy()
        valid = valid[~np.isnan(valid)]
        assert np.all(valid >= -1.0 - 1e-9)
        assert np.all(valid <= 1.0 + 1e-9)


# ── load_proxy_panel integration ─────────────────────────────────────────────


def _write_price_parquet(path: Path, n: int, start: date, seed: int) -> None:
    rng = np.random.default_rng(seed)
    prices = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, n))
    bdays = pd.bdate_range(start=start, periods=n)
    df = pl.DataFrame(
        {
            "date": [d.date() for d in bdays],
            "adj_close": prices,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


@pytest.fixture
def fake_final_dir(tmp_path: Path) -> Path:
    """Synthetic final/ with SPY, AGG, PSP, VNQ, IWM, IYR parquets."""
    final = tmp_path / "final"
    n_long = 1200  # ~5 years of trading days (2000-2005)
    n_psp = 500  # PSP: shorter history (post-2006)
    n_vnq = 700  # VNQ: medium history (post-2004)

    # SPY and AGG cover the full period (~2000+)
    _write_price_parquet(final / "SPY.parquet", n_long, date(2000, 1, 3), seed=1)
    _write_price_parquet(final / "AGG.parquet", n_long, date(2000, 1, 3), seed=2)

    # Proxies cover full period
    _write_price_parquet(final / "IWM.parquet", n_long, date(2000, 1, 3), seed=3)
    _write_price_parquet(final / "IYR.parquet", n_long, date(2000, 1, 3), seed=4)

    # Actual ETFs with shorter history (start later so there's a real pre-splice gap)
    _write_price_parquet(final / "PSP.parquet", n_psp, date(2004, 1, 2), seed=5)
    _write_price_parquet(final / "VNQ.parquet", n_vnq, date(2002, 7, 1), seed=6)

    return final


class TestLoadProxyPanel:
    """Integration tests for load_proxy_panel()."""

    # Adjust overlap dates to match fake data ranges
    _pe_overlap = (date(2004, 1, 2), date(2005, 12, 31))
    _re_overlap = (date(2002, 7, 1), date(2004, 6, 30))

    def test_returns_proxy_panel(self, fake_final_dir):
        """load_proxy_panel should return a ProxyPanel instance."""
        panel = load_proxy_panel(
            fake_final_dir,
            pe_overlap=self._pe_overlap,
            re_overlap=self._re_overlap,
        )
        assert isinstance(panel, ProxyPanel)

    def test_daily_has_required_columns(self, fake_final_dir):
        """Daily DataFrame should have all required feature columns."""
        panel = load_proxy_panel(
            fake_final_dir,
            pe_overlap=self._pe_overlap,
            re_overlap=self._re_overlap,
        )
        for col in (
            "date",
            "spy_log_ret",
            "agg_log_ret",
            "psp_log_ret",
            "vnq_log_ret",
            "spy_agg_corr_21d",
        ):
            assert col in panel.daily.columns, f"Missing column: {col}"

    def test_no_nulls_after_warmup(self, fake_final_dir):
        """No nulls should remain after the rolling-correlation warm-up."""
        panel = load_proxy_panel(
            fake_final_dir,
            pe_overlap=self._pe_overlap,
            re_overlap=self._re_overlap,
        )
        feature_cols = [
            "spy_log_ret",
            "agg_log_ret",
            "psp_log_ret",
            "vnq_log_ret",
            "spy_agg_corr_21d",
        ]
        null_counts = panel.daily.select(feature_cols).null_count().row(0)
        assert all(n == 0 for n in null_counts)

    def test_sorted_by_date(self, fake_final_dir):
        """Panel dates should be sorted ascending."""
        panel = load_proxy_panel(
            fake_final_dir,
            pe_overlap=self._pe_overlap,
            re_overlap=self._re_overlap,
        )
        dates = panel.daily.get_column("date").to_numpy()
        assert np.all(dates[1:] >= dates[:-1])

    def test_splice_metadata_present(self, fake_final_dir):
        """pe_splice and re_splice should carry correct metadata."""
        panel = load_proxy_panel(
            fake_final_dir,
            pe_overlap=self._pe_overlap,
            re_overlap=self._re_overlap,
        )
        assert panel.pe_splice.ticker == "PSP"
        assert panel.pe_splice.proxy == "IWM"
        assert panel.pe_splice.proxy_scale == 1.35
        assert panel.re_splice.ticker == "VNQ"
        assert panel.re_splice.proxy == "IYR"

    def test_end_date_trims_panel(self, fake_final_dir):
        """end_date parameter should trim the panel to that date."""
        cut = date(2003, 12, 31)
        panel = load_proxy_panel(
            fake_final_dir,
            pe_overlap=self._pe_overlap,
            re_overlap=self._re_overlap,
            end_date=cut,
        )
        assert panel.daily.get_column("date").max() <= cut

    def test_correlation_in_valid_range(self, fake_final_dir):
        """Rolling SPY-AGG correlation should stay in [-1, 1]."""
        panel = load_proxy_panel(
            fake_final_dir,
            pe_overlap=self._pe_overlap,
            re_overlap=self._re_overlap,
        )
        corr = panel.daily.get_column("spy_agg_corr_21d").to_numpy()
        assert np.all(corr >= -1.0 - 1e-9)
        assert np.all(corr <= 1.0 + 1e-9)

    def test_psp_has_pre_splice_rows(self, fake_final_dir):
        """Panel should include pre-splice PSP rows from the IWM proxy."""
        panel = load_proxy_panel(
            fake_final_dir,
            pe_overlap=self._pe_overlap,
            re_overlap=self._re_overlap,
        )
        splice_date = panel.pe_splice.splice_date
        pre_rows = panel.daily.filter(pl.col("date") < splice_date).height
        assert pre_rows > 0, "Panel should include pre-splice PSP rows from IWM proxy"
