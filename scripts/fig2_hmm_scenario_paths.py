"""Figure 2 — HMM Regime-Switching Monte Carlo: Scenario Paths + Terminal Distribution.

Produces a two-panel publication-quality chart:
  Left/centre — Monte Carlo spaghetti plot: portfolio wealth paths (Q0-Q12),
                grey translucent background paths, 3 bold coloured paths that
                show a regime break (good start → crisis drop).
  Right margin — Vertical density of terminal wealth at Q12; bottom 5% shaded
                to mark the 95% VaR threshold.

Output: scripts/output/fig2_hmm_scenario_paths.png
"""

from __future__ import annotations

from pathlib import Path
import sys

from matplotlib import gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.approaches.monte_carlo.hmm_regime import HMMRegimeMCModel
from src.core.config import load_config
from src.core.data_loader import load_returns_data
from src.core.reporting import quarterly_expected_returns

# ── Constants ─────────────────────────────────────────────────────────────────

N_SCENARIOS = 3000
HORIZON = 12
SEED = 12345
CONFIG_PATH = ROOT / "configs" / "default.yaml"
OUTPUT_PATH = ROOT / "scripts" / "output" / "fig2_hmm_scenario_paths.png"

FONT_FAMILY = "sans-serif"
DPI = 300
AXIS_LABEL_SIZE = 11
TICK_SIZE = 9
LEGEND_SIZE = 9

GREY_COLOR = "#aaaaaa"
GREY_ALPHA = 0.04
HIGHLIGHT_COLORS = ["#c0392b", "#e67e22", "#8e44ad"]
VAR_COLOR = "#c0392b"
DENSITY_COLOR = "#2c5f8a"


# ── Simulation with regime tracking ──────────────────────────────────────────


def _simulate_with_regimes(
    model: HMMRegimeMCModel,
    n_scenarios: int,
    horizon: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate returns and regime sequences.

    Returns
    -------
    returns   : (S, H, N) float64  — quarterly returns per asset
    regimes   : (S, H)   int       — regime index per quarter
    """
    n_regimes = len(model.means_)
    n_assets = model.chols_[0].shape[0]
    t = model.transition_matrix_

    regimes = np.empty((n_scenarios, horizon), dtype=np.intp)
    regimes[:, 0] = rng.choice(n_regimes, size=n_scenarios, p=model.current_state_prob_)
    if horizon > 1:
        u = rng.random((n_scenarios, horizon - 1))
        for q in range(1, horizon):
            current = regimes[:, q - 1]
            cumprobs = np.cumsum(t[current], axis=1)
            regimes[:, q] = np.argmax(u[:, q - 1 : q] <= cumprobs, axis=1).astype(np.intp)

    scenarios = np.empty((n_scenarios, horizon, n_assets), dtype=np.float64)
    for regime_idx in range(n_regimes):
        mask = regimes == regime_idx
        n_draws = int(mask.sum())
        if n_draws > 0:
            nu = model.nus_[regime_idx]
            z = rng.standard_normal((n_draws, n_assets))
            chi2_mix = rng.chisquare(nu, size=(n_draws,))
            t_draws = z * np.sqrt(nu / chi2_mix[:, np.newaxis])
            adj_factor = np.sqrt((nu - 2.0) / nu) if regime_idx == 0 else 1.0
            chol_scaled = model.chols_[regime_idx] * adj_factor
            scenarios[mask] = t_draws @ chol_scaled.T + model.means_[regime_idx]

    return np.maximum(scenarios, -0.999999).astype(np.float64, copy=False), regimes


def _portfolio_wealth(returns: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Convert SxHxN returns to Sx(H+1) portfolio wealth paths (rebased to 1.0)."""
    port_r = (returns * weights[np.newaxis, np.newaxis, :]).sum(axis=2)  # SxH
    wealth = np.ones((returns.shape[0], returns.shape[1] + 1))
    wealth[:, 1:] = np.cumprod(1.0 + port_r, axis=1)
    return wealth


def _pick_regime_break_paths(
    wealth: np.ndarray,
    regimes: np.ndarray,
    n_pick: int = 3,
) -> list[int]:
    """Return indices of n_pick paths that best illustrate a regime break.

    Criteria: path is in the top 40% of wealth at the midpoint quarter,
    ends in the bottom 15% of terminal wealth, and has at least one
    transition into a crisis regime (1 or 2) in the second half.
    """
    mid = wealth.shape[1] // 2
    mid_wealth = wealth[:, mid]
    terminal = wealth[:, -1]

    mid_hi = mid_wealth >= np.percentile(mid_wealth, 60)
    term_lo = terminal <= np.percentile(terminal, 15)
    has_crisis = (regimes[:, mid - 1 :] >= 1).any(axis=1)

    candidates = np.where(mid_hi & term_lo & has_crisis)[0]
    if len(candidates) < n_pick:
        # Relax: any path in top half mid + bottom 20% terminal
        candidates = np.where(
            (mid_wealth >= np.percentile(mid_wealth, 50))
            & (terminal <= np.percentile(terminal, 20))
        )[0]

    if len(candidates) == 0:
        return list(np.argsort(terminal)[:n_pick])

    # Among candidates sort by (mid_wealth - terminal) — most dramatic fall first
    drama = mid_wealth[candidates] - terminal[candidates]
    top = candidates[np.argsort(drama)[::-1][:n_pick]]
    return top.tolist()


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    print("Loading config and data...")
    config = load_config(CONFIG_PATH)
    data = load_returns_data(config)
    q_expected = quarterly_expected_returns(config)
    weights = np.array([a.weight for a in config.portfolio.assets])

    print("Fitting HMM model (may take ~60 s)...")
    model = HMMRegimeMCModel()
    model.fit(data.returns, q_expected, config, _data=data)

    print(f"Simulating {N_SCENARIOS} scenarios...")
    rng = np.random.default_rng(SEED)
    returns, regimes = _simulate_with_regimes(model, N_SCENARIOS, HORIZON, rng)
    wealth = _portfolio_wealth(returns, weights)

    terminal = wealth[:, -1]
    var_95_threshold = np.percentile(terminal, 5)
    quarters = np.arange(HORIZON + 1)

    highlight_idx = _pick_regime_break_paths(wealth, regimes, n_pick=3)
    tw = terminal[highlight_idx].round(3)
    print(f"Highlight paths: {highlight_idx}  (terminal wealth: {tw})")

    # ── Layout ────────────────────────────────────────────────────────────────
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.which": "major",
        "grid.alpha": 0.2,
        "grid.linewidth": 0.5,
        "grid.color": "#aaaaaa",
        "xtick.direction": "out",
        "ytick.direction": "out",
    })

    fig = plt.figure(figsize=(13, 7))
    gs = gridspec.GridSpec(
        1, 2,
        width_ratios=[5, 1],
        wspace=0.04,
    )
    ax_main = fig.add_subplot(gs[0])
    ax_hist = fig.add_subplot(gs[1])

    # ── Spaghetti paths ───────────────────────────────────────────────────────
    # Draw all grey paths first
    for i in range(N_SCENARIOS):
        if i not in highlight_idx:
            ax_main.plot(quarters, wealth[i], color=GREY_COLOR,
                         linewidth=0.4, alpha=GREY_ALPHA, zorder=1)

    # Overlay highlighted paths
    for rank, idx in enumerate(highlight_idx):
        color = HIGHLIGHT_COLORS[rank]
        path = wealth[idx]
        # Find where the regime first turns crisis in the second half
        crisis_start = None
        for q in range(HORIZON // 2, HORIZON):
            if regimes[idx, q] >= 1:
                crisis_start = q
                break

        ax_main.plot(quarters, path, color=color,
                     linewidth=2.0, alpha=0.92, zorder=4,
                     label=f"Scenario {rank + 1}: regime break")

        # Mark the regime-break quarter with a dot
        if crisis_start is not None:
            ax_main.scatter(
                crisis_start, path[crisis_start],
                s=40, color=color, zorder=5, edgecolors="white", linewidths=0.8,
            )

    # VaR line at terminal wealth (horizontal guide)
    ax_main.axhline(var_95_threshold, color=VAR_COLOR, linewidth=1.0,
                    linestyle="--", alpha=0.6, zorder=3,
                    label=f"95% VaR threshold ({var_95_threshold:.2f}x)")

    ax_main.set_xlim(0, HORIZON)
    ax_main.set_ylim(bottom=0)
    ax_main.set_xlabel("Quarter", fontsize=AXIS_LABEL_SIZE)
    ax_main.set_ylabel("Portfolio Value (rebased to 1.0)", fontsize=AXIS_LABEL_SIZE)
    ax_main.xaxis.set_major_locator(mticker.MultipleLocator(2))
    ax_main.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}x"))
    ax_main.tick_params(axis="both", labelsize=TICK_SIZE)
    ax_main.legend(loc="upper left", fontsize=LEGEND_SIZE,
                   framealpha=0.88, edgecolor="#cccccc")

    # ── Terminal density histogram ────────────────────────────────────────────
    y_min, y_max = ax_main.get_ylim()

    # KDE over terminal wealth
    kde = gaussian_kde(terminal, bw_method=0.15)
    y_grid = np.linspace(max(0, terminal.min() * 0.95), terminal.max() * 1.02, 400)
    density = kde(y_grid)
    density /= density.max()   # normalise to [0,1] for width scaling

    # Full density — fill rightward
    ax_hist.fill_betweenx(y_grid, 0, density,
                           color=DENSITY_COLOR, alpha=0.35, zorder=2)
    ax_hist.plot(density, y_grid, color=DENSITY_COLOR, linewidth=1.2, zorder=3)

    # Bottom 5% fill
    tail_mask = y_grid <= var_95_threshold
    if tail_mask.any():
        ax_hist.fill_betweenx(
            y_grid[tail_mask], 0, density[tail_mask],
            color=VAR_COLOR, alpha=0.7, zorder=4,
            label="Bottom 5% (95% VaR)",
        )

    # Mark threshold line
    ax_hist.axhline(var_95_threshold, color=VAR_COLOR,
                    linewidth=1.0, linestyle="--", alpha=0.8, zorder=5)

    ax_hist.set_ylim(y_min, y_max)
    ax_hist.set_xlim(left=0)
    ax_hist.set_xlabel("Density", fontsize=TICK_SIZE)
    ax_hist.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}x"))
    ax_hist.tick_params(axis="both", labelsize=TICK_SIZE)
    ax_hist.yaxis.set_label_position("right")
    ax_hist.yaxis.tick_right()
    ax_hist.spines["left"].set_visible(False)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.grid(visible=False)
    ax_hist.legend(loc="upper right", fontsize=LEGEND_SIZE - 1,
                   framealpha=0.88, edgecolor="#cccccc")

    # Shared y-axis label on the right
    ax_hist.set_ylabel("Terminal Portfolio Value", fontsize=AXIS_LABEL_SIZE,
                        rotation=270, labelpad=14)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=DPI, bbox_inches="tight", facecolor="white")
    print(f"Saved → {OUTPUT_PATH}")
    plt.close(fig)


if __name__ == "__main__":
    main()
