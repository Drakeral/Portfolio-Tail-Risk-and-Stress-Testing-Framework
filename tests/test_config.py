from dataclasses import replace

import pytest

from src.core.config import DEFAULT_CONFIG, load_config, with_cli_overrides
from src.core.validation import validate_config


def test_load_config_merges_yaml_over_defaults(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
project:
  results_dir: custom-results
simulation:
  n_scenarios: 123
  seed: 9
portfolio:
  confidence: 0.90
  assets:
    - name: SPY
      display_name: Equity
      weight: 0.70
      expected_return: 0.06
    - name: AGG
      display_name: Bonds
      weight: 0.30
      expected_return: 0.04
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.project.results_dir == "custom-results"
    assert config.simulation.n_scenarios == 123
    assert config.simulation.seed == 9
    assert config.portfolio.confidence == 0.90
    assert config.portfolio.horizon_quarters == DEFAULT_CONFIG.portfolio.horizon_quarters
    assert tuple(asset.canonical_name for asset in config.portfolio.assets) == ("SPY", "AGG")


def test_with_cli_overrides_returns_new_valid_config():
    updated = with_cli_overrides(DEFAULT_CONFIG, n_scenarios=777, seed=42)

    assert updated.simulation.n_scenarios == 777
    assert updated.simulation.seed == 42
    assert DEFAULT_CONFIG.simulation.n_scenarios != 777
    assert DEFAULT_CONFIG.simulation.seed != 42


def test_validate_config_rejects_non_quarterly_rebalancing():
    portfolio = replace(DEFAULT_CONFIG.portfolio, rebalance_frequency="monthly")
    config = replace(DEFAULT_CONFIG, portfolio=portfolio)

    with pytest.raises(ValueError, match="quarterly"):
        validate_config(config)
