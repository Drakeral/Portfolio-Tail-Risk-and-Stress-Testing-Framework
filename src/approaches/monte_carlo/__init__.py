"""Monte Carlo CVaR engines — imports trigger register_model() for each engine."""

from src.approaches.monte_carlo import (  # noqa: F401
    block_bootstrap,
    copula_clayton,
    copula_gaussian,
    copula_t,
    gaussian,
    student_t,
)
