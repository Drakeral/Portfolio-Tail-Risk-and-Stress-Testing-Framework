"""Shared constants for the CVaR framework."""

MODEL_OUTPUTS = {
    "parametric_multivariate_normal": ("parametric", "multivariate_normal"),
    "historical_quarterly_bootstrap": ("non_parametric", "historical_bootstrap"),
    "ewma_filtered_historical_bootstrap": ("hybrid", "ewma_filtered_bootstrap"),
    "mc_gaussian": ("monte_carlo", "gaussian"),
    "mc_student_t": ("monte_carlo", "student_t"),
    "mc_block_bootstrap": ("monte_carlo", "block_bootstrap"),
    "mc_copula_gaussian": ("monte_carlo", "copula_gaussian"),
    "mc_copula_t": ("monte_carlo", "copula_t"),
    "mc_copula_clayton": ("monte_carlo", "copula_clayton"),
}

QUARTER_END_DAY = {
    1: (3, 31),
    2: (6, 30),
    3: (9, 30),
    4: (12, 31),
}
