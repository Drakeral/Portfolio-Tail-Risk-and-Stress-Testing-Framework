from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "data" / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# Import all model modules to trigger register_model() side-effects.
import src.approaches.hybrid.ewma_filtered_bootstrap  # noqa: E402
import src.approaches.hybrid.gaussian_copula  # noqa: E402
import src.approaches.monte_carlo.block_bootstrap  # noqa: E402
import src.approaches.monte_carlo.copula_clayton  # noqa: E402
import src.approaches.monte_carlo.copula_gaussian  # noqa: E402
import src.approaches.monte_carlo.copula_t  # noqa: E402
import src.approaches.monte_carlo.gaussian  # noqa: E402
import src.approaches.monte_carlo.student_t  # noqa: E402
import src.approaches.non_parametric.historical_bootstrap  # noqa: E402
import src.approaches.parametric.garch  # noqa: E402
import src.approaches.parametric.gjr_garch  # noqa: E402
import src.approaches.parametric.multivariate_normal  # noqa: E402, F401
