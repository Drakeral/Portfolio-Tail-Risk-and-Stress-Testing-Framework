"""Figure 1 — Regime-Annotated Cumulative Returns with SPY-AGG Rolling Correlation.

Produces a two-panel publication-quality chart:
  Top    — Cumulative returns of the actual 4-asset portfolio
            (40% SPY, 20% AGG, 25% Cambridge PE, 15% NCREIF RE), 2000 Q1 - 2023 Q4,
            background shaded by HMM quarterly regime.
  Bottom — 21-day rolling SPY-AGG Pearson correlation (daily).

Regime shading colours:
  Growth              — light green
  Deflationary Crisis — light blue  (flight-to-quality; GFC 2008, COVID 2020)
  Inflationary Crisis — light red   (sell-everything; 2022 rate shock)

Output: scripts/output/fig1_regime_cumulative_returns.png
"""

from __future__ import annotations

import datetime
from pathlib import Path
import sys

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import polars as pl

# ── repo root on sys.path ─────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.approaches.monte_carlo._proxy_data import load_proxy_panel
from src.approaches.monte_carlo.hmm_regime import (
    _N_REGIMES,
    _fit_hmm_best_of_n,
    _plurality_state_per_quarter,
    _relabel_three_states,
    _smooth_short_runs,
)

# ── constants ─────────────────────────────────────────────────────────────────

WEIGHTS = np.array([0.40, 0.20, 0.25, 0.15])   # SPY, AGG, PE, RE
SEED = 12345
HMM_RESTARTS = 5
HMM_ITER = 300
START_DATE = "2000-01-01"
DATA_DIR = ROOT / "data" / "final"
OUTPUT_PATH = ROOT / "scripts" / "output" / "fig1_regime_cumulative_returns.png"

# Regime colours: 0=Growth, 1=Deflationary, 2=Inflationary
REGIME_COLORS = {
    0: "#C8E6C9",   # light green  — Growth
    1: "#BBDEFB",   # light blue   — Deflationary Crisis
    2: "#FFCDD2",   # light red    — Inflationary Crisis
}

# Academic style
FONT_FAMILY = "sans-serif"
AXIS_LABEL_SIZE = 11
TICK_SIZE = 9
LEGEND_SIZE = 9
ANNOTATION_SIZE = 8.5
LINE_COLOR = "#1a1a2e"
CORR_COLOR = "#2c5f8a"
ZERO_LINE_COLOR = "#888888"
DPI = 300
_CONV_WEIGHT_MIN = 0.5  # minimum fraction of valid samples for smoothed correlation

# Crisis event annotations: (label, event-date, x-offset-days, y-text)
CRISIS_ANNOTATIONS = [
    ("GFC\n(Sep 2008)",    datetime.date(2008, 9, 15),   380,  1.40),
    ("COVID\n(Mar 2020)",  datetime.date(2020, 3, 16),  -700,  2.70),
    ("Rate Shock\n(2022)", datetime.date(2022, 1,  3),   420,  3.90),
]


# ── data loading ──────────────────────────────────────────────────────────────


def _quarterly_returns_spy_agg() -> pl.DataFrame:
    """Aggregate daily SPY/AGG prices to quarterly simple returns."""
    spy_daily = (
        pl.read_parquet(DATA_DIR / "SPY.parquet")
        .select("date", pl.col("adj_close").alias("spy_px"))
        .sort("date")
        .filter(pl.col("date") >= pl.lit(START_DATE).str.to_date())
    )
    agg_daily = (
        pl.read_parquet(DATA_DIR / "AGG.parquet")
        .select("date", pl.col("adj_close").alias("agg_px"))
        .sort("date")
    )
    vbmfx_daily = (
        pl.read_parquet(DATA_DIR / "VBMFX.parquet")
        .select("date", pl.col("adj_close").alias("agg_px"))
        .sort("date")
    )
    agg_start = agg_daily["date"].min()
    agg_ext = (
        pl.concat([vbmfx_daily.filter(pl.col("date") < agg_start), agg_daily])
        .sort("date")
        .filter(pl.col("date") >= pl.lit(START_DATE).str.to_date())
    )

    daily = spy_daily.join(agg_ext, on="date", how="inner").sort("date")
    daily = daily.with_columns([
        pl.col("date").dt.year().alias("year"),
        pl.col("date").dt.quarter().alias("quarter"),
    ])

    # Quarter-end price = last observation in each quarter
    q_prices = (
        daily.group_by(["year", "quarter"])
        .agg([
            pl.col("spy_px").last().alias("spy_end"),
            pl.col("agg_px").last().alias("agg_end"),
            pl.col("date").last().alias("date"),
        ])
        .sort(["year", "quarter"])
    )
    spy_end = q_prices["spy_end"].to_numpy()
    agg_end = q_prices["agg_end"].to_numpy()
    spy_ret = np.concatenate([[np.nan], np.diff(spy_end) / spy_end[:-1]])
    agg_ret = np.concatenate([[np.nan], np.diff(agg_end) / agg_end[:-1]])

    return q_prices.with_columns([
        pl.Series("spy_ret", spy_ret),
        pl.Series("agg_ret", agg_ret),
    ])


def _load_quarterly_portfolio() -> tuple[np.ndarray, list[datetime.date]]:
    """Return (quarterly portfolio returns array, list of quarter-end dates)."""
    spy_agg = _quarterly_returns_spy_agg()

    pe = (
        pl.read_parquet(DATA_DIR / "Cambridge_Associates.parquet")
        .select(
            pl.col("date"),
            pl.col("year").cast(pl.Int32),
            pl.col("quarter").cast(pl.Int32),
            pl.col("return_decimal").alias("pe_ret"),
        )
    )
    re = (
        pl.read_parquet(DATA_DIR / "NCREIF.parquet")
        .select(
            pl.col("year").cast(pl.Int32),
            pl.col("quarter").cast(pl.Int32),
            pl.col("return_decimal").alias("re_ret"),
        )
    )

    joined = (
        spy_agg
        .with_columns([
            pl.col("year").cast(pl.Int32),
            pl.col("quarter").cast(pl.Int32),
        ])
        .join(pe.select(["year", "quarter", "pe_ret"]), on=["year", "quarter"], how="inner")
        .join(re, on=["year", "quarter"], how="inner")
        .filter(
            pl.col("spy_ret").is_not_null() & ~pl.col("spy_ret").is_nan()
            & pl.col("agg_ret").is_not_null() & ~pl.col("agg_ret").is_nan()
            & pl.col("pe_ret").is_not_null() & ~pl.col("pe_ret").is_nan()
            & pl.col("re_ret").is_not_null() & ~pl.col("re_ret").is_nan()
        )
        .sort(["year", "quarter"])
    )

    spy_r  = joined["spy_ret"].to_numpy()
    agg_r  = joined["agg_ret"].to_numpy()
    pe_r   = joined["pe_ret"].to_numpy()
    re_r   = joined["re_ret"].to_numpy()
    port_r = WEIGHTS[0]*spy_r + WEIGHTS[1]*agg_r + WEIGHTS[2]*pe_r + WEIGHTS[3]*re_r

    dates = joined["date"].to_list()
    # Prepend a base-period row: index rebased to 1.0 one quarter before data starts.
    # Step chart with where="post" then shows the value EARNED during each quarter.
    cum = np.concatenate([[1.0], np.cumprod(1.0 + port_r)])
    # Insert a synthetic start date one quarter before the first observation
    first = dates[0]
    m0 = first.month - 3
    y0 = first.year if m0 > 0 else first.year - 1
    m0 = m0 if m0 > 0 else m0 + 12
    start_date = datetime.date(y0, m0, 1)
    dates = [start_date, *dates]

    return cum, dates, port_r


def _load_daily_spy_agg() -> pl.DataFrame:
    """Daily SPY + AGG prices for rolling correlation, from 2000."""
    spy = (
        pl.read_parquet(DATA_DIR / "SPY.parquet")
        .select("date", pl.col("adj_close").alias("spy_px"))
        .sort("date")
        .filter(pl.col("date") >= pl.lit(START_DATE).str.to_date())
    )
    agg = (
        pl.read_parquet(DATA_DIR / "AGG.parquet")
        .select("date", pl.col("adj_close").alias("agg_px"))
        .sort("date")
    )
    vbmfx = (
        pl.read_parquet(DATA_DIR / "VBMFX.parquet")
        .select("date", pl.col("adj_close").alias("agg_px"))
        .sort("date")
    )
    agg_start = agg["date"].min()
    agg_ext = (
        pl.concat([vbmfx.filter(pl.col("date") < agg_start), agg])
        .sort("date")
        .filter(pl.col("date") >= pl.lit(START_DATE).str.to_date())
    )
    return spy.join(agg_ext, on="date", how="inner").sort("date")


def _rolling_corr(x: np.ndarray, y: np.ndarray, window: int = 21) -> np.ndarray:
    corr = np.full(len(x), np.nan)
    for i in range(window - 1, len(x)):
        xi = x[i - window + 1 : i + 1]
        yi = y[i - window + 1 : i + 1]
        if xi.std() > 0 and yi.std() > 0:
            corr[i] = float(np.corrcoef(xi, yi)[0, 1])
    return corr


# ── HMM regime fitting ────────────────────────────────────────────────────────


def _fit_regimes(
    q_dates: list[datetime.date],
) -> tuple[dict[tuple[int, int], int], np.ndarray]:
    """Return ({(year,quarter): regime}, daily_regime_array_for_correlation_panel)."""
    cal_end = max(d for d in q_dates if d is not None)
    proxy_panel = load_proxy_panel(DATA_DIR, end_date=cal_end)
    daily_frame = proxy_panel.daily
    feature_cols = ["spy_log_ret", "agg_log_ret", "psp_log_ret", "vnq_log_ret", "spy_agg_corr_21d"]
    daily_arr  = daily_frame.select(feature_cols).to_numpy().astype(np.float64)
    daily_corr = daily_frame["spy_agg_corr_21d"].to_numpy()
    daily_years  = daily_frame["date"].dt.year().to_numpy()
    daily_quarts = daily_frame["date"].dt.quarter().to_numpy()

    best_hmm = _fit_hmm_best_of_n(daily_arr, SEED, HMM_RESTARTS, HMM_ITER)
    raw_states = best_hmm.predict(daily_arr)

    plurality = _plurality_state_per_quarter(daily_years, daily_quarts, raw_states, _N_REGIMES)

    spy_log = daily_frame["spy_log_ret"].to_numpy()
    agg_log = daily_frame["agg_log_ret"].to_numpy()
    q_w = WEIGHTS[:2] / WEIGHTS[:2].sum()   # SPY/AGG only for labelling

    qkeys = sorted(set(zip(daily_years.tolist(), daily_quarts.tolist(), strict=False)))
    q_rets, raw_list = [], []
    for y, q in qkeys:
        mask = (daily_years == y) & (daily_quarts == q)
        q_rets.append([float(np.exp(spy_log[mask].sum()) - 1.0),
                       float(np.exp(agg_log[mask].sum()) - 1.0)])
        raw_list.append(plurality.get((y, q), 0))

    canonical_seq, _ = _relabel_three_states(
        np.array(raw_list, dtype=np.intp),
        np.array(q_rets),
        q_w,
        raw_states,
        daily_corr,
    )
    canonical_seq = _smooth_short_runs(canonical_seq)

    yq_regime = dict(zip(qkeys, canonical_seq.tolist(), strict=False))

    # Daily regime array for the correlation sub-panel
    daily_dates = daily_frame["date"].to_list()
    daily_regime = np.array(
        [yq_regime.get((d.year, (d.month - 1) // 3 + 1), 0) for d in daily_dates],
        dtype=np.intp,
    )
    return yq_regime, daily_regime, daily_dates


# ── plotting helpers ──────────────────────────────────────────────────────────


def _shade_regimes_dates(
    ax: plt.Axes,
    dates: list[datetime.date],
    regimes: np.ndarray,
    alpha: float = 0.45,
) -> None:
    """Shade contiguous regime blocks by calendar date."""
    n = len(regimes)
    i = 0
    while i < n:
        r = int(regimes[i])
        j = i + 1
        while j < n and int(regimes[j]) == r:
            j += 1
        ax.axvspan(
            mdates.date2num(dates[i]),
            mdates.date2num(dates[min(j, n - 1)]),
            facecolor=REGIME_COLORS[r],
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )
        i = j


def _shade_regimes_quarterly(
    ax: plt.Axes,
    q_dates: list[datetime.date],
    q_regimes: np.ndarray,
    alpha: float = 0.45,
) -> None:
    """Shade quarterly regime blocks; each block spans one full quarter."""
    n = len(q_regimes)
    i = 0
    while i < n:
        r = int(q_regimes[i])
        j = i + 1
        while j < n and int(q_regimes[j]) == r:
            j += 1
        ax.axvspan(
            mdates.date2num(q_dates[i]),
            mdates.date2num(q_dates[min(j, n - 1)]),
            facecolor=REGIME_COLORS[r],
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )
        i = j


# ── main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    print("Loading quarterly portfolio data...")
    cum_ret, q_dates, _port_ret_q = _load_quarterly_portfolio()

    print("Loading daily SPY/AGG for rolling correlation...")
    daily = _load_daily_spy_agg()
    daily_dates = daily["date"].to_list()
    spy_px = daily["spy_px"].to_numpy()
    agg_px = daily["agg_px"].to_numpy()
    spy_ret_d = np.concatenate([[np.nan], np.diff(spy_px) / spy_px[:-1]])
    agg_ret_d = np.concatenate([[np.nan], np.diff(agg_px) / agg_px[:-1]])
    rolling_corr = _rolling_corr(spy_ret_d, agg_ret_d, window=21)

    print("Fitting HMM (this may take ~60 s)...")
    yq_regime, daily_regime_arr, hmm_daily_dates = _fit_regimes(q_dates)

    # Quarterly regime array aligned to portfolio quarters
    q_regimes = np.array(
        [yq_regime.get((d.year, (d.month - 1) // 3 + 1), 0) for d in q_dates],
        dtype=np.intp,
    )

    # Daily regime array aligned to our correlation panel dates
    regime_lookup = dict(zip(hmm_daily_dates, daily_regime_arr.tolist(), strict=False))
    daily_regime_corr = np.array(
        [regime_lookup.get(d, 0) for d in daily_dates], dtype=np.intp
    )

    # ── figure layout ─────────────────────────────────────────────────────────
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.which": "major",
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "grid.color": "#aaaaaa",
        "xtick.direction": "out",
        "ytick.direction": "out",
    })

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1,
        figsize=(13, 8),
        gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.08},
        sharex=False,
    )

    # x limits: portfolio quarters determine top panel; full daily series for bottom
    q_date_nums = np.array([mdates.date2num(d) for d in q_dates])
    d_date_nums = np.array([mdates.date2num(d) for d in daily_dates])

    # ── TOP PANEL — quarterly cumulative returns ───────────────────────────────
    _shade_regimes_quarterly(ax_top, q_dates, q_regimes, alpha=0.5)

    ax_top.step(q_date_nums, cum_ret, where="post",
                color=LINE_COLOR, linewidth=1.5, zorder=3)

    shared_xmin = q_date_nums[0]
    shared_xmax = q_date_nums[-1]
    ax_top.set_xlim(shared_xmin, shared_xmax)
    ax_top.set_ylabel("Portfolio Value (rebased to 1.0)", fontsize=AXIS_LABEL_SIZE)
    ax_top.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}x"))
    ax_top.tick_params(axis="both", labelsize=TICK_SIZE)

    # Crisis event annotations
    cum_lookup = dict(zip(q_dates, cum_ret.tolist(), strict=False))
    for label, target_date, x_offset_days, y_text in CRISIS_ANNOTATIONS:
        closest = min(q_dates, key=lambda d: abs((d - target_date).days))
        y_val = cum_lookup.get(closest, 1.0)
        x_event = mdates.date2num(closest)
        ax_top.annotate(
            label,
            xy=(x_event, y_val),
            xytext=(x_event + x_offset_days, y_text),
            fontsize=ANNOTATION_SIZE,
            color="#333333",
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#777777",
                "lw": 0.9,
                "connectionstyle": "arc3,rad=0.15",
            },
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white",
                  "edgecolor": "#cccccc", "alpha": 0.9, "linewidth": 0.7},
            zorder=6,
        )

    # Legend patches for regimes
    legend_patches = [
        mpatches.Patch(facecolor=REGIME_COLORS[0], alpha=0.7, edgecolor="none",
                       label="Growth (low vol, uncorrelated assets)"),
        mpatches.Patch(facecolor=REGIME_COLORS[1], alpha=0.7, edgecolor="none",
                       label="Deflationary Crisis (high vol, negative SPY-AGG corr)"),
        mpatches.Patch(facecolor=REGIME_COLORS[2], alpha=0.7, edgecolor="none",
                       label="Inflationary Crisis (high vol, positive SPY-AGG corr)"),
    ]
    ax_top.legend(
        handles=legend_patches,
        loc="upper left",
        fontsize=LEGEND_SIZE,
        framealpha=0.88,
        edgecolor="#cccccc",
    )

    # ── BOTTOM PANEL — rolling SPY-AGG correlation ────────────────────────────
    _shade_regimes_dates(ax_bot, daily_dates, daily_regime_corr, alpha=0.45)

    # 63-day smoothed trend
    smooth_window = 63
    corr_smoothed = np.full_like(rolling_corr, np.nan)
    valid = ~np.isnan(rolling_corr)
    if valid.sum() > smooth_window:
        raw_filled = rolling_corr.copy()
        raw_filled[~valid] = 0.0
        kernel = np.ones(smooth_window) / smooth_window
        raw_conv = np.convolve(raw_filled, kernel, mode="same")
        weight_conv = np.convolve(valid.astype(float), kernel, mode="same")
        with np.errstate(invalid="ignore"):
            corr_smoothed = np.where(
                weight_conv > _CONV_WEIGHT_MIN, raw_conv / weight_conv, np.nan
            )

    ax_bot.plot(d_date_nums, rolling_corr, color=CORR_COLOR,
                linewidth=0.55, alpha=0.3, zorder=3)
    ax_bot.plot(d_date_nums, corr_smoothed, color=CORR_COLOR,
                linewidth=1.7, alpha=0.92, zorder=4, label="63-day smoothed")
    ax_bot.axhline(0, color=ZERO_LINE_COLOR, linewidth=0.8, linestyle="--", zorder=2)
    ax_bot.fill_between(
        d_date_nums, corr_smoothed, 0,
        where=(~np.isnan(corr_smoothed)) & (corr_smoothed < 0),
        interpolate=True, color="#1565C0", alpha=0.18, zorder=1,
    )
    ax_bot.fill_between(
        d_date_nums, corr_smoothed, 0,
        where=(~np.isnan(corr_smoothed)) & (corr_smoothed >= 0),
        interpolate=True, color="#c0392b", alpha=0.14, zorder=1,
    )
    ax_bot.set_xlim(shared_xmin, shared_xmax)
    ax_bot.set_ylabel("SPY-AGG\n21-day Corr.", fontsize=AXIS_LABEL_SIZE - 1)
    ax_bot.set_ylim(-1.05, 1.05)
    ax_bot.yaxis.set_major_locator(mticker.MultipleLocator(0.5))
    ax_bot.tick_params(axis="both", labelsize=TICK_SIZE)
    ax_bot.legend(
        loc="lower right", fontsize=LEGEND_SIZE - 1,
        framealpha=0.85, edgecolor="#cccccc", handlelength=1.5,
    )

    # ── shared x-axis formatting (apply to both panels) ───────────────────────
    for ax in (ax_top, ax_bot):
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, ha="center")
    ax_bot.set_xlabel("Year", fontsize=AXIS_LABEL_SIZE)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=DPI, bbox_inches="tight", facecolor="white")
    print(f"Saved → {OUTPUT_PATH}")
    plt.close(fig)


if __name__ == "__main__":
    main()
