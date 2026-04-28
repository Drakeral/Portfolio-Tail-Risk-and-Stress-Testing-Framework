"""Proxy data loading and splicing for the HMM regime model.

Builds a continuous daily log-return panel covering ~2000-present by
back-filling short-history ETFs with liquid proxies calibrated via Total
Least Squares (TLS):

  PSP (Private Equity, inception 2006-10-30)
    <- IWM x 1.35 pre-inception, TLS-calibrated on the 2006-10-30-2008-12-31
      overlap period.  The overlap includes the GFC onset, which provides the
      most informative variation for estimating the illiquidity premium
      (Liquidity Beta).

  VNQ (Real Estate, inception 2004-09-29)
    <- IYR pre-inception (direct RE proxy; no initial scaling), TLS-calibrated
      on the 2004-09-29-2009-12-31 overlap period.

At each splice date a mean-reversion correction is applied to the pre-splice
synthetic series: the correction equals the mean overlap residual at the
transition and decays exponentially backwards with a 21-day half-life.  This
prevents a level jump in expected returns at the splice point.

AGG is extended back to 2000 using VBMFX (Vanguard Total Bond Market) as a
pre-2003 proxy, consistent with the main data-loader used elsewhere.

Entry point: :func:`load_proxy_panel`.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

# ── Default calibration constants ────────────────────────────────────────────

_PE_PROXY_SCALE: float = 1.35
_PE_OVERLAP: tuple[date, date] = (date(2006, 10, 30), date(2008, 12, 31))
_RE_OVERLAP: tuple[date, date] = (date(2004, 9, 29), date(2009, 12, 31))
_ROLLING_CORR_WINDOW: int = 21
_MEAN_REV_HALFLIFE: int = 21   # trading days
_MIN_OVERLAP_ROWS: int = 20
_MIN_TLS_OBS: int = 2


# ── Dataclasses ──────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class SpliceResult:
    """TLS calibration metadata for one spliced ETF series.

    Attributes
    ----------
    ticker : str
        Actual ETF (e.g. ``"PSP"``).
    proxy : str
        Pre-inception proxy ETF (e.g. ``"IWM"``).
    proxy_scale : float
        Multiplicative scaling applied to proxy returns before TLS.
    tls_alpha : float
        TLS intercept: ``E[actual] - tls_beta x E[scaled_proxy]``.
    tls_beta : float
        TLS slope — the *Liquidity Beta*.
    mean_residual : float
        Mean overlap residual (actual - TLS-predicted); used as the
        mean-reversion target at the splice date.
    n_overlap : int
        Number of trading days in the TLS calibration window.
    splice_date : date
        First date on which actual ETF returns are used.
    """

    ticker: str
    proxy: str
    proxy_scale: float
    tls_alpha: float
    tls_beta: float
    mean_residual: float
    n_overlap: int
    splice_date: date


@dataclass(frozen=True, slots=True)
class ProxyPanel:
    """Continuous daily feature panel for HMM input.

    Attributes
    ----------
    daily : pl.DataFrame
        Sorted by date, no nulls.  Columns:

        * ``date``
        * ``spy_log_ret``, ``agg_log_ret`` — public market log returns
        * ``psp_log_ret`` — spliced PE proxy (IWM pre-2006, PSP post)
        * ``vnq_log_ret`` — spliced RE proxy (IYR pre-2004, VNQ post)
        * ``spy_agg_corr_21d`` — 21-day rolling SPY-AGG Pearson correlation

        The panel begins once the rolling-correlation window fills
        (21 trading days into the aligned history).
    pe_splice : SpliceResult
        TLS metadata for the PSP ← IWM splice.
    re_splice : SpliceResult
        TLS metadata for the VNQ ← IYR splice.
    """

    daily: pl.DataFrame
    pe_splice: SpliceResult
    re_splice: SpliceResult


# ── Internal helpers ─────────────────────────────────────────────────────────

def _daily_log_returns(path: Path, out_col: str) -> pl.DataFrame:
    """Return ``[date, out_col]`` daily log returns from a final/ parquet."""
    schema = pl.scan_parquet(path).collect_schema()
    price_col = "adj_close" if "adj_close" in schema.names() else "close"
    return (
        pl.scan_parquet(path)
        .select("date", pl.col(price_col).cast(pl.Float64).alias("_px"))
        .sort("date")
        .with_columns((pl.col("_px") / pl.col("_px").shift(1)).log().alias(out_col))
        .drop_nulls(out_col)
        .select("date", out_col)
        .collect()
    )


def _extend_agg_with_vbmfx(agg_lr: pl.DataFrame, final_dir: Path) -> pl.DataFrame:
    """Prepend VBMFX pre-AGG rows (same logic as the main data-loader)."""
    vbmfx_path = final_dir / "VBMFX.parquet"
    if not vbmfx_path.exists():
        return agg_lr
    vbmfx_lr = _daily_log_returns(vbmfx_path, "agg_log_ret")
    agg_start = agg_lr.get_column("date").min()
    pre = vbmfx_lr.filter(pl.col("date") < agg_start)
    if pre.is_empty():
        return agg_lr
    return pl.concat([pre, agg_lr]).sort("date")


def tls_regression(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Total Least Squares y = alpha + beta*x via SVD.  Returns ``(alpha, beta)``.

    Minimises the sum of squared orthogonal distances from observations to
    the fitted line, treating both *x* and *y* as error-contaminated
    measurements.  This is appropriate when both the proxy and the target
    contain measurement error (illiquidity, tracking error, etc.).

    Falls back to OLS if the minimum-variance singular vector is degenerate.
    """
    if x.size < _MIN_TLS_OBS:
        raise ValueError("TLS requires at least 2 observations.")
    x_c = x - x.mean()
    y_c = y - y.mean()
    xy_mat = np.column_stack([x_c, y_c])      # (n, 2)
    _, _, vt = np.linalg.svd(xy_mat, full_matrices=False)
    v = vt[-1]                                # minimum-variance direction
    if np.isclose(abs(v[1]), 0.0, atol=1e-10):
        # Degenerate: proxy and target nearly orthogonal → fall back to OLS
        cov = np.cov(x_c, y_c, ddof=1)
        beta = float(cov[0, 1] / x_c.var(ddof=1)) if x_c.var(ddof=1) > 0 else 1.0
    else:
        beta = float(-v[0] / v[1])
    alpha = float(y.mean() - beta * x.mean())
    return alpha, beta


def _mean_rev_corrections(n: int, bias: float, halflife: int) -> np.ndarray:
    """Return an array of length *n* of exponentially decaying corrections.

    ``corrections[n-1]`` (closest to the splice) equals *bias*; the value
    decays backward with the given *halflife* in trading days.
    """
    lam = np.log(2.0) / max(halflife, 1)
    # distance from splice: n-1 for index 0, 0 for index n-1
    distances = np.arange(n - 1, -1, -1, dtype=float)
    return bias * np.exp(-lam * distances)


def _splice(
    proxy_lr: pl.DataFrame,
    actual_lr: pl.DataFrame,
    proxy_col: str,
    actual_col: str,
    proxy_scale: float,
    overlap_start: date,
    overlap_end: date,
    halflife: int,
) -> tuple[pl.DataFrame, SpliceResult]:
    """Build a continuous spliced series and return its calibration metadata.

    Algorithm
    ---------
    1. Scale proxy returns by *proxy_scale* (e.g. x 1.35 for IWM).
    2. Run TLS on the overlap window ``[overlap_start, overlap_end]`` to
       obtain intercept alpha, Liquidity Beta beta.
    3. Compute mean overlap residual (mean-reversion bias target).
    4. For every pre-splice proxy row:
           synthetic = alpha + beta x (proxy x proxy_scale)
                       + mean_rev_correction(t)
       where ``mean_rev_correction`` decays exponentially to zero going
       backward from the splice date.
    5. Concatenate synthetic pre-splice rows + actual post-splice rows.
    """
    scaled = proxy_lr.with_columns((pl.col(proxy_col) * proxy_scale).alias(proxy_col))

    # ── TLS calibration on overlap ───────────────────────────────────────
    overlap = (
        scaled
        .join(actual_lr, on="date", how="inner")
        .filter(
            (pl.col("date") >= overlap_start) & (pl.col("date") <= overlap_end)
        )
        .sort("date")
        .drop_nulls()
    )
    if overlap.height < _MIN_OVERLAP_ROWS:
        msg = (
            f"TLS overlap {overlap_start}-{overlap_end} produced only "
            f"{overlap.height} rows (need ≥ {_MIN_OVERLAP_ROWS})."
        )
        raise ValueError(
            msg
        )

    x_ov = overlap.get_column(proxy_col).to_numpy()
    y_ov = overlap.get_column(actual_col).to_numpy()
    alpha, beta = tls_regression(x_ov, y_ov)

    predicted_ov = alpha + beta * x_ov
    mean_residual = float((y_ov - predicted_ov).mean())

    # ── Build pre-splice synthetic series ────────────────────────────────
    splice_date = actual_lr.get_column("date").min()
    pre = scaled.filter(pl.col("date") < splice_date).sort("date")

    if pre.is_empty():
        result = SpliceResult(
            ticker=proxy_col.removesuffix("_log_ret").replace(proxy_col, actual_col).upper(),
            proxy=proxy_col.removesuffix("_log_ret").upper(),
            proxy_scale=proxy_scale,
            tls_alpha=alpha,
            tls_beta=beta,
            mean_residual=mean_residual,
            n_overlap=overlap.height,
            splice_date=splice_date,
        )
        return actual_lr, result

    x_pre = pre.get_column(proxy_col).to_numpy()
    synthetic = alpha + beta * x_pre + _mean_rev_corrections(len(x_pre), mean_residual, halflife)

    pre_df = pre.select("date").with_columns(
        pl.Series(actual_col, synthetic, dtype=pl.Float64)
    )

    spliced = pl.concat([pre_df, actual_lr]).sort("date")
    result = SpliceResult(
        ticker=actual_col.removesuffix("_log_ret").upper(),
        proxy=proxy_col.removesuffix("_log_ret").upper(),
        proxy_scale=proxy_scale,
        tls_alpha=alpha,
        tls_beta=beta,
        mean_residual=mean_residual,
        n_overlap=overlap.height,
        splice_date=splice_date,
    )
    return spliced, result


def _rolling_corr(
    df: pl.DataFrame,
    col_a: str,
    col_b: str,
    window: int,
    out_col: str,
) -> pl.DataFrame:
    """Add a rolling Pearson correlation column.  Uses pandas for reliability."""
    pdf = df.select("date", col_a, col_b).to_pandas().set_index("date")
    values = pdf[col_a].rolling(window=window).corr(pdf[col_b]).to_numpy()
    return df.with_columns(pl.Series(out_col, values, dtype=pl.Float64))


# ── Public API ───────────────────────────────────────────────────────────────

def load_proxy_panel(
    final_dir: Path,
    *,
    pe_overlap: tuple[date, date] = _PE_OVERLAP,
    re_overlap: tuple[date, date] = _RE_OVERLAP,
    pe_proxy_scale: float = _PE_PROXY_SCALE,
    rolling_corr_window: int = _ROLLING_CORR_WINDOW,
    mean_rev_halflife: int = _MEAN_REV_HALFLIFE,
    end_date: date | None = None,
) -> ProxyPanel:
    """Load, splice, and align a continuous daily feature panel.

    Reads ``SPY``, ``AGG`` (+ ``VBMFX`` pre-2003 extension), ``PSP``,
    ``VNQ``, ``IWM``, and ``IYR`` from *final_dir*, then:

    * splices IWM → PSP and IYR → VNQ using TLS-calibrated Liquidity Betas,
    * inner-joins all four series on common trading days,
    * appends a 21-day rolling SPY-AGG Pearson correlation column,
    * drops warm-up rows (first ``rolling_corr_window - 1`` dates).

    Parameters
    ----------
    final_dir:
        ``data/final/`` directory containing all required parquets.
    pe_overlap:
        ``(start, end)`` calibration window for the PSP ← IWM TLS.
    re_overlap:
        ``(start, end)`` calibration window for the VNQ ← IYR TLS.
    pe_proxy_scale:
        Initial scaling applied to IWM log returns before TLS (default 1.35).
    rolling_corr_window:
        Look-back in trading days for the SPY-AGG rolling correlation.
    mean_rev_halflife:
        Half-life in trading days for the splice mean-reversion correction.
    end_date:
        If given, the panel is trimmed to ``date ≤ end_date`` before
        returning (useful for rolling backtests to prevent look-ahead).

    Returns
    -------
    ProxyPanel
    """
    final_dir = Path(final_dir)

    # ── Load daily log returns ────────────────────────────────────────────
    spy_lr = _daily_log_returns(final_dir / "SPY.parquet", "spy_log_ret")
    agg_lr = _extend_agg_with_vbmfx(
        _daily_log_returns(final_dir / "AGG.parquet", "agg_log_ret"), final_dir
    )
    psp_lr = _daily_log_returns(final_dir / "PSP.parquet", "psp_log_ret")
    vnq_lr = _daily_log_returns(final_dir / "VNQ.parquet", "vnq_log_ret")
    iwm_lr = _daily_log_returns(final_dir / "IWM.parquet", "iwm_log_ret")
    iyr_lr = _daily_log_returns(final_dir / "IYR.parquet", "iyr_log_ret")

    # ── Splice PE: IWM x 1.35 -> PSP ─────────────────────────────────────
    psp_spliced, pe_splice = _splice(
        proxy_lr=iwm_lr,
        actual_lr=psp_lr,
        proxy_col="iwm_log_ret",
        actual_col="psp_log_ret",
        proxy_scale=pe_proxy_scale,
        overlap_start=pe_overlap[0],
        overlap_end=pe_overlap[1],
        halflife=mean_rev_halflife,
    )

    # ── Splice RE: IYR → VNQ (no initial scaling) ────────────────────────
    vnq_spliced, re_splice = _splice(
        proxy_lr=iyr_lr,
        actual_lr=vnq_lr,
        proxy_col="iyr_log_ret",
        actual_col="vnq_log_ret",
        proxy_scale=1.0,
        overlap_start=re_overlap[0],
        overlap_end=re_overlap[1],
        halflife=mean_rev_halflife,
    )

    # ── Align on common trading days ─────────────────────────────────────
    panel = (
        spy_lr
        .join(agg_lr, on="date", how="inner")
        .join(psp_spliced, on="date", how="inner")
        .join(vnq_spliced, on="date", how="inner")
        .sort("date")
        .drop_nulls()
    )

    if end_date is not None:
        panel = panel.filter(pl.col("date") <= end_date)

    # ── 21-day rolling SPY-AGG correlation ───────────────────────────────
    panel = _rolling_corr(
        panel, "spy_log_ret", "agg_log_ret", rolling_corr_window, "spy_agg_corr_21d"
    )
    # pandas rolling returns float NaN for warm-up rows; convert NaN → null then drop
    panel = (
        panel
        .with_columns(pl.col("spy_agg_corr_21d").fill_nan(None))
        .drop_nulls("spy_agg_corr_21d")
    )

    return ProxyPanel(daily=panel, pe_splice=pe_splice, re_splice=re_splice)
