"""Historical stress testing for the CVaR portfolio."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.core.config import load_config
from src.core.simulation import compute_path_losses
from src.core.utils import ensure_dir

if TYPE_CHECKING:
    from src.core.types import AppConfig

DATA_DIR = Path("data/final")
OUTPUT_DIR = Path("results/stress")

Q1, Q2, Q3 = 1, 2, 3


def get_asset_names(config: AppConfig) -> tuple[str, ...]:
    return tuple(asset.name.upper() for asset in config.portfolio.assets)


def get_weights(config: AppConfig) -> np.ndarray:
    return np.array(
        [asset.weight for asset in config.portfolio.assets],
        dtype=np.float64,
    )


def read_public_asset(path: Path, asset_name: str) -> pl.DataFrame:
    df = pl.read_parquet(path)

    price_col = (
        "total_return_index"
        if "total_return_index" in df.columns
        else "adj_close"
    )

    return (
        df.select(
            pl.col("date").cast(pl.Date),
            pl.col(price_col).cast(pl.Float64).alias("price"),
        )
        .drop_nulls()
        .sort("date")
        .with_columns(
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.quarter().alias("quarter"),
        )
        .group_by("year", "quarter")
        .agg(
            pl.col("price")
            .sort_by("date")
            .last()
            .alias("quarter_end_price")
        )
        .sort("year", "quarter")
        .with_columns(
            (
                pl.col("quarter_end_price")
                / pl.col("quarter_end_price").shift(1)
                - 1
            ).alias(asset_name)
        )
        .drop_nulls(asset_name)
        .with_columns(
            (
                pl.col("year").cast(pl.String)
                + pl.when(pl.col("quarter") == Q1)
                .then(pl.lit("-03-31"))
                .when(pl.col("quarter") == Q2)
                .then(pl.lit("-06-30"))
                .when(pl.col("quarter") == Q3)
                .then(pl.lit("-09-30"))
                .otherwise(pl.lit("-12-31"))
            )
            .str.to_date()
            .alias("date")
        )
        .select("date", asset_name)
    )


def read_private_asset(path: Path, asset_name: str) -> pl.DataFrame:
    df = pl.read_parquet(path)

    return (
        df.select(
            pl.col("date").cast(pl.Date),
            pl.col("return_decimal").cast(pl.Float64).alias(asset_name),
        )
        .drop_nulls()
        .sort("date")
    )


def build_panel() -> pl.DataFrame:
    spy = read_public_asset(DATA_DIR / "SPY_div_Index.parquet", "SPY")
    agg = read_public_asset(DATA_DIR / "AGG_div_Index.parquet", "AGG")
    pe = read_private_asset(
        DATA_DIR / "Cambridge_Associates.parquet",
        "PRIVATE_EQUITY",
    )
    re = read_private_asset(
        DATA_DIR / "NCREIF.parquet",
        "REAL_ESTATE",
    )

    panel = (
        spy.join(agg, on="date", how="inner")
        .join(pe, on="date", how="inner")
        .join(re, on="date", how="inner")
        .sort("date")
        .drop_nulls()
    )

    if panel.is_empty():
        msg = "Historical stress panel is empty."
        raise ValueError(msg)

    return panel


def portfolio_expr(
    asset_names: tuple[str, ...],
    weights: np.ndarray,
) -> pl.Expr:
    expr = pl.lit(0.0)

    for asset, weight in zip(asset_names, weights, strict=True):
        expr += pl.col(asset) * float(weight)

    return expr.alias("portfolio_return")


def build_scenarios(
    panel: pl.DataFrame,
    asset_names: tuple[str, ...],
    weights: np.ndarray,
) -> list[dict]:
    panel = panel.with_columns(portfolio_expr(asset_names, weights))

    scenarios = []

    worst = panel.sort("portfolio_return").head(1).to_dicts()[0]

    scenarios.append(
        {
            "scenario": "worst_portfolio_quarter",
            "scenario_label": "Worst Portfolio Quarter",
            "description": f"Worst portfolio quarter on {worst['date']}",
            "shocks": {
                asset: float(worst[asset]) for asset in asset_names
            },
        }
    )

    for asset in asset_names:
        row = panel.sort(asset).head(1).to_dicts()[0]

        scenarios.append(
            {
                "scenario": f"worst_{asset.lower()}",
                "scenario_label": f"Worst {asset} Quarter",
                "description": f"Worst {asset} quarter on {row['date']}",
                "shocks": {asset: float(row[asset])},
            }
        )

    return scenarios


def scenario_to_path(
    shocks: dict[str, float],
    asset_names: tuple[str, ...],
    horizon: int,
) -> np.ndarray:
    path = np.zeros((1, horizon, len(asset_names)))

    for asset, shock in shocks.items():
        path[0, 0, asset_names.index(asset)] = shock

    return np.maximum(path, -0.999999)


def run_stress_tests(
    config_path: str | Path = "configs/default.yaml",
) -> pl.DataFrame:
    config = load_config(config_path)

    asset_names = get_asset_names(config)
    weights = get_weights(config)
    panel = build_panel()
    scenarios = build_scenarios(panel, asset_names, weights)

    rows = []

    for s in scenarios:
        path = scenario_to_path(
            s["shocks"],
            asset_names,
            config.portfolio.horizon_quarters,
        )

        losses, terminal, returns = compute_path_losses(
            path,
            weights,
            config.portfolio.initial_value,
        )

        row = {
            "scenario": s["scenario"],
            "label": s["scenario_label"],
            "description": s["description"],
            "portfolio_loss": float(losses[0]),
            "terminal_value": float(terminal[0]),
            "q1_return": float(returns[0, 0]),
            "sample_start": panel["date"].min(),
            "sample_end": panel["date"].max(),
            "quarters_used": panel.height,
        }

        # add shocks + contributions
        for asset, weight in zip(asset_names, weights, strict=True):
            shock = s["shocks"].get(asset, 0.0)
            row[f"{asset}_shock"] = shock
            row[f"{asset}_contribution"] = -shock * float(weight)

        rows.append(row)

    return pl.DataFrame(rows)
def save_report(df: pl.DataFrame, out: Path) -> Path:
    path = out / "stress_report.md"

    worst = df.sort("portfolio_loss", descending=True).head(1).to_dicts()[0]

    lines = [
        "# Stress Test Summary",
        "",
        "## Key Result",
        "",
        f"Worst loss: **{worst['portfolio_loss']:.2%}**",
        f"Scenario: **{worst['label']}**",
        "",
        "## Scenarios",
        "",
        "| Scenario | Loss |",
        "|---|---|",
    ]

    lines.extend(
        [
            f"| {row['label']} | {row['portfolio_loss']:.2%} |"
            for row in df.to_dicts()
        ]
    )

    path.write_text("\n".join(lines))
    return path

def save_chart(df: pl.DataFrame, out: Path) -> Path:
    path = out / "stress_chart.png"

    pdf = df.to_pandas().sort_values("portfolio_loss")

    fig, ax = plt.subplots()
    ax.barh(pdf["label"], pdf["portfolio_loss"])
    ax.set_title("Stress Scenario Losses")
    ax.set_xlabel("Loss")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

    return path


def main() -> None:
    out = ensure_dir(OUTPUT_DIR)

    df = run_stress_tests()
    csv = out / "stress_results.csv"

    df.write_csv(csv)
    chart = save_chart(df, out)

    report = save_report(df, out)

    print("Saved:")
    print(csv)
    print(chart)
    print(report)


if __name__ == "__main__":
    main()
