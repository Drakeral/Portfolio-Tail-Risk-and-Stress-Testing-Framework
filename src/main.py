"""CLI entrypoint for quarterly rebalanced 3-year CVaR comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from src.approaches.hybrid import ewma_filtered_bootstrap, gaussian_copula  # noqa: F401
from src.approaches.monte_carlo import (  # noqa: F401
    block_bootstrap,
    copula_clayton,
    copula_gaussian,
    copula_t,
    gaussian,
    student_t,
)
from src.approaches.non_parametric import historical_bootstrap  # noqa: F401
from src.approaches.parametric import (
    garch,  # noqa: F401
    gjr_garch,  # noqa: F401
    multivariate_normal,  # noqa: F401
)
from src.compare.compare_models import run_comparisons
from src.core.config import load_config, with_cli_overrides
from src.core.data_loader import load_returns_data
from src.core.registry import get_model, list_models, model_output_dir
from src.core.runner import run_risk_model
from src.reporting import ReportArtifactError, generate_interactive_report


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
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip the interactive HTML report for --models all.",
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
    report_enabled = "all" in args.models and not args.no_report
    model_results = []
    print(
        f"Loaded {data.returns.shape[0]} quarterly observations for "
        f"{', '.join(data.asset_names)}."
    )
    for model_name in model_names:
        model = get_model(model_name)
        result = run_risk_model(model, data, config, model_output_dir(results_dir, model_name))
        model_results.append(result)
        print(
            f"{model_name}: VaR_95={result.var_95:.4f}, "
            f"CVaR_95={result.cvar_95:.4f}, n_tail={result.n_tail}"
        )

    if not args.no_compare:
        paths = run_comparisons(results_dir)
        print(f"Comparison outputs refreshed: {len(paths)} artifacts")
    if report_enabled:
        try:
            paths = generate_interactive_report(
                model_results,
                data,
                config,
                selected_model_names=model_names,
                config_path=args.config,
                command=sys.argv,
            )
        except ReportArtifactError as exc:
            print(exc)
            return 1
        print(f"Interactive report written: {paths['html']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
