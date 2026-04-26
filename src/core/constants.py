"""Shared constants for the CVaR framework."""

MODEL_OUTPUTS = {
    "parametric_multivariate_normal": ("parametric", "multivariate_normal"),
    "historical_quarterly_bootstrap": ("non_parametric", "historical_bootstrap"),
    "ewma_filtered_historical_bootstrap": ("hybrid", "ewma_filtered_bootstrap"),
    "parametric_garch": ("parametric", "garch"),
    "parametric_gjr_garch": ("parametric", "gjr_garch"),
    "gaussian_copula": ("hybrid", "gaussian_copula")
}

QUARTER_END_DAY = {
    1: (3, 31),
    2: (6, 30),
    3: (9, 30),
    4: (12, 31),
}
