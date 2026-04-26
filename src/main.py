"""CLI entrypoint for quarterly rebalanced 3-year CVaR comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.approaches.hybrid import ewma_filtered_bootstrap, gaussian_copula  # noqa: F401
from src.approaches.non_parametric import historical_bootstrap  # noqa: F401
from src.approaches.parametric import (
    garch,  # noqa: F401
    gjr_garch,  # noqa: F401
    multivariate_normal,  # noqa: F401
)
from src.compare.compare_models import run_comparisons
from src.core.config import load_config, with_cli_overrides
from src.core.constants import MODEL_OUTPUTS
from src.core.data_loader import load_returns_data
from src.core.registry import get_model, list_models
from src.core.runner import run_risk_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help="Model names to run, or 'all'.",
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Only rebuild comparison outputs.",
    )
    parser.add_argument(
        "--no-compare",
        action="store_true",
        help="Skip comparison outputs after models.",
    )
    parser.add_argument("--n-scenarios", type=int, default=None, help="Override scenario count.")
    parser.add_argument("--seed", type=int, default=None, help="Override RNG seed.")
    return parser.parse_args()


def _selected_models(raw_models: list[str]) -> tuple[str, ...]:
    if "all" in raw_models:
        return list_models()
    unknown = sorted(set(raw_models) - set(list_models()))
    if unknown:
        message = f"Unknown models: {unknown}. Known models: {list_models()}"
        raise KeyError(message)
    return tuple(raw_models)


def _output_dir(results_dir: Path, model_name: str) -> Path:
    family_dir, method_dir = MODEL_OUTPUTS[model_name]
    return results_dir / family_dir / method_dir


def main() -> int:
    """Run selected models and comparison outputs."""
    args = _parse_args()
    config = with_cli_overrides(
        load_config(args.config),
        n_scenarios=args.n_scenarios,
        seed=args.seed,
    )
    results_dir = Path(config.project.results_dir)

    if args.compare_only:
        paths = run_comparisons(results_dir)
        print(f"Comparison outputs refreshed: {len(paths)} artifacts")
        return 0

    data = load_returns_data(config)
    model_names = _selected_models(args.models)
    print(
        f"Loaded {data.returns.shape[0]} quarterly observations for "
        f"{', '.join(data.asset_names)}."
    )
    for model_name in model_names:
        model = get_model(model_name)
        result = run_risk_model(model, data, config, _output_dir(results_dir, model_name))
        print(
            f"{model_name}: VaR_95={result.var_95:.4f}, "
            f"CVaR_95={result.cvar_95:.4f}, n_tail={result.n_tail}"
        )

    if not args.no_compare:
        paths = run_comparisons(results_dir)
        print(f"Comparison outputs refreshed: {len(paths)} artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
