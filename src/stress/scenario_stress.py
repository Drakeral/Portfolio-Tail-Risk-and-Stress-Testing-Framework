"""Historical data-driven stress-test scenarios for the CVaR portfolio."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.core.config import load_config
from src.core.simulation import compute_path_losses
from src.core.utils import ensure_dir


DATA_DIR = Path("data/final")
OUTPUT_DIR = Path("results/stress")


@dataclass(frozen=True)
class StressScenario:
    name: str
    display_name: str
    shocks: dict[str, float]
    description: str


def _read_price_return_file(path: Path, asset_name: str) -> pl.DataFrame:
    frame = pl.read_parquet(path)

    price_col = (
        "total_return_index"
        if "total_return_index" in frame.columns
        else "adj_close"
        if "adj_close" in frame.columns
        else None
    )

    if price_col is None:
        raise ValueError(f"{path} needs total_return_index or adj_close column.")

    return (
        frame.select(
            pl.col("date").cast(pl.Date).alias("date"),
            pl.col(price_col).cast(pl.Float64).alias("price"),
        )
        .drop_nulls()
        .sort("date")
        .with_columns(
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.quarter().alias("quarter"),
        )
        .group_by("year", "quarter")
        .agg(pl.col("price").sort_by("date").last().alias("quarter_end_price"))
        .sort("year", "quarter")
        .with_columns(
            (pl.col("quarter_end_price") / pl.col("quarter_end_price").shift(1) - 1.0).alias(
                asset_name
            )
        )
        .drop_nulls(asset_name)
        .with_columns(
            (
                pl.col("year").cast(pl.String)
                + pl.when(pl.col("quarter") == 1).then(pl.lit("-03-31"))
                .when(pl.col("quarter") == 2).then(pl.lit("-06-30"))
                .when(pl.col("quarter") == 3).then(pl.lit("-09-30"))
                .otherwise(pl.lit("-12-31"))
            )
            .str.to_date()
            .alias("date")
        )
        .select("date", asset_name)
    )


def _read_quarterly_return_file(path: Path, asset_name: str) -> pl.DataFrame:
    frame = pl.read_parquet(path)

    preferred_cols = [
        "return_decimal",
        "reported_return_decimal",
        "unsmoothed_return_decimal",
        "adj_close",
    ]
    return_col = next((col for col in preferred_cols if col in frame.columns), None)

    if return_col is None:
        raise ValueError(f"{path} needs one of {preferred_cols}.")

    if return_col == "adj_close":
        return (
            frame.select(
                pl.col("date").cast(pl.Date).alias("date"),
                pl.col("adj_close").cast(pl.Float64).alias("price"),
            )
            .drop_nulls()
            .sort("date")
            .with_columns((pl.col("price") / pl.col("price").shift(1) - 1.0).alias(asset_name))
            .drop_nulls(asset_name)
            .select("date", asset_name)
        )

    return (
        frame.select(
            pl.col("date").cast(pl.Date).alias("date"),
            pl.col(return_col).cast(pl.Float64).alias(asset_name),
        )
        .drop_nulls()
        .sort("date")
    )


def build_historical_return_panel() -> pl.DataFrame:
    spy = _read_price_return_file(DATA_DIR / "SPY_div_Index.parquet", "SPY")
    agg = _read_price_return_file(DATA_DIR / "AGG_div_Index.parquet", "AGG")
    private_equity = _read_quarterly_return_file(
        DATA_DIR / "Cambridge_Associates.parquet",
        "PRIVATE_EQUITY",
    )
    real_estate = _read_quarterly_return_file(
        DATA_DIR / "NCREIF.parquet",
        "REAL_ESTATE",
    )

    panel = (
        spy.join(agg, on="date", how="inner")
        .join(private_equity, on="date", how="inner")
        .join(real_estate, on="date", how="inner")
        .sort("date")
        .drop_nulls()
    )

    if panel.is_empty():
        raise ValueError("Historical stress panel is empty after date alignment.")

    return panel


def _weights(config) -> np.ndarray:
    return np.array([asset.weight for asset in config.portfolio.assets], dtype=np.float64)


def _asset_names(config) -> tuple[str, ...]:
    return tuple(asset.name.upper() for asset in config.portfolio.assets)


def _display_names(config) -> dict[str, str]:
    return {asset.name.upper(): asset.display_name for asset in config.portfolio.assets}


def _portfolio_return_expr(asset_names: tuple[str, ...], weights: np.ndarray) -> pl.Expr:
    expr = None
    for asset, weight in zip(asset_names, weights, strict=True):
        term = pl.col(asset) * float(weight)
        expr = term if expr is None else expr + term
    return expr.alias("portfolio_return")


def build_historical_scenarios(
    config_path: str | Path = "configs/default.yaml",
) -> tuple[list[StressScenario], pl.DataFrame]:
    config = load_config(config_path)
    weights = _weights(config)
    asset_names = _asset_names(config)
    display_names = _display_names(config)

    panel = build_historical_return_panel()
    panel_with_portfolio = panel.with_columns(_portfolio_return_expr(asset_names, weights))

    scenarios: list[StressScenario] = []

    worst_portfolio_row = panel_with_portfolio.sort("portfolio_return").head(1).to_dicts()[0]
    scenarios.append(
        StressScenario(
            name="worst_historical_portfolio_quarter",
            display_name="Worst Historical Portfolio Quarter",
            shocks={asset: float(worst_portfolio_row[asset]) for asset in asset_names},
            description=f"Worst aligned portfolio quarter observed on {worst_portfolio_row['date']}.",
        )
    )

    for asset in asset_names:
        row = panel.sort(asset).head(1).to_dicts()[0]
        scenarios.append(
            StressScenario(
                name=f"worst_historical_{asset.lower()}_quarter",
                display_name=f"Worst Historical {display_names.get(asset, asset)} Quarter",
                shocks={asset: float(row[asset])},
                description=f"Worst observed quarter for {display_names.get(asset, asset)} on {row['date']}.",
            )
        )

    return scenarios, panel


def build_stress_path(
    scenario: StressScenario,
    asset_names: tuple[str, ...],
    horizon_quarters: int,
) -> np.ndarray:
    path = np.zeros((1, horizon_quarters, len(asset_names)), dtype=np.float64)

    for asset, shock in scenario.shocks.items():
        if asset not in asset_names:
            raise ValueError(f"Unknown asset in scenario {scenario.name}: {asset}")
        path[0, 0, asset_names.index(asset)] = shock

    return np.maximum(path, -0.999999)


def run_stress_tests(config_path: str | Path = "configs/default.yaml") -> pl.DataFrame:
    config = load_config(config_path)
    weights = _weights(config)
    asset_names = _asset_names(config)
    display_names = _display_names(config)

    scenarios, panel = build_historical_scenarios(config_path)

    rows = []

    for scenario in scenarios:
        path = build_stress_path(
            scenario=scenario,
            asset_names=asset_names,
            horizon_quarters=config.portfolio.horizon_quarters,
        )

        losses, terminal_values, portfolio_quarterly_returns = compute_path_losses(
            path,
            weights,
            config.portfolio.initial_value,
        )

        row = {
            "scenario": scenario.name,
            "scenario_label": scenario.display_name,
            "description": scenario.description,
            "portfolio_loss": float(losses[0]),
            "terminal_value": float(terminal_values[0]),
            "portfolio_return_q1": float(portfolio_quarterly_returns[0, 0]),
            "sample_start": panel["date"].min(),
            "sample_end": panel["date"].max(),
            "quarters_used": panel.height,
        }

        for asset, weight in zip(asset_names, weights, strict=True):
            shock = scenario.shocks.get(asset, 0.0)
            row[f"{asset}_shock"] = shock
            row[f"{asset}_loss_contribution"] = -shock * float(weight)

        rows.append(row)

    return pl.DataFrame(rows)


def save_stress_chart(frame: pl.DataFrame, output_dir: Path) -> Path:
    path = output_dir / "historical_stress_losses.png"

    df = frame.select("scenario_label", "portfolio_loss").to_pandas()
    df = df.sort_values("portfolio_loss", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(df["scenario_label"], df["portfolio_loss"])
    ax.set_title("Historical Stress Scenario Portfolio Losses")
    ax.set_xlabel("Portfolio loss")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.1%}")

    for i, value in enumerate(df["portfolio_loss"]):
        ax.text(value, i, f" {value:.1%}", va="center")

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)

    return path


def save_stress_report(frame: pl.DataFrame, output_dir: Path) -> Path:
    path = output_dir / "historical_stress_report.md"

    worst = frame.sort("portfolio_loss", descending=True).head(1).to_dicts()[0]

    lines = [
        "# Historical Stress Test Report",
        "",
        "## Overview",
        "",
        "This report summarizes historical stress scenarios constructed from the worst observed quarterly returns in the available dataset.",
        "",
        f"- Sample period: {worst['sample_start']} to {worst['sample_end']}",
        f"- Quarters used: {worst['quarters_used']}",
        "",
        "## Key Result",
        "",
        f"The largest stress loss is **{worst['portfolio_loss']:.2%}**, under the scenario:",
        "",
        f"**{worst['scenario_label']}**",
        "",
        worst["description"],
        "",
        "## Scenario Summary",
        "",
        "| Scenario | Portfolio Loss | Terminal Value |",
        "|---|---:|---:|",
    ]

    for row in frame.sort("portfolio_loss", descending=True).to_dicts():
        lines.append(
            f"| {row['scenario_label']} | {row['portfolio_loss']:.2%} | {row['terminal_value']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The historical stress test provides a data-driven benchmark for downside risk. "
            "Unlike arbitrary shock assumptions, these scenarios are calibrated from actual observed quarterly returns.",
            "",
            "The worst historical portfolio quarter reflects realized cross-asset co-movement. "
            "This makes it useful as a qualitative comparison against model-based 95% CVaR estimates.",
            "",
            "If the historical stress loss exceeds model-based CVaR, it may indicate that the model underestimates extreme downside risk. "
            "If model-based CVaR exceeds the historical stress loss, the model is more conservative than the worst observed historical quarter.",
            "",
            "## Limitation",
            "",
            "This is a one-quarter historical stress applied within the three-year portfolio framework. "
            "It does not represent a full three-year crisis path and is limited by the available historical sample.",
        ]
    )

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def save_stress_tests(
    config_path: str | Path = "configs/default.yaml",
    output_dir: str | Path = OUTPUT_DIR,
) -> dict[str, Path]:
    output_dir = ensure_dir(Path(output_dir))
    frame = run_stress_tests(config_path)

    csv_path = output_dir / "historical_stress_summary.csv"
    frame.write_csv(csv_path)

    chart_path = save_stress_chart(frame, output_dir)
    report_path = save_stress_report(frame, output_dir)

    return {
        "summary_csv": csv_path,
        "chart_png": chart_path,
        "report_md": report_path,
    }


if __name__ == "__main__":
    paths = save_stress_tests()
    for name, path in paths.items():
        print(f"{name}: {path}")