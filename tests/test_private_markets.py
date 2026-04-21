from __future__ import annotations

import numpy as np

from src.private_markets import estimate_smoothing_parameter, fisher_geltner_webb_unsmooth
from src.utils import lag1_autocorrelation


def test_unsmoothing_reduces_autocorrelation_and_raises_volatility() -> None:
    rng = np.random.default_rng(5211)
    economic_returns = rng.normal(loc=0.02, scale=0.08, size=80)

    smoothing = 0.70
    reported = np.empty_like(economic_returns)
    reported[0] = economic_returns[0]
    for idx in range(1, economic_returns.size):
        reported[idx] = smoothing * reported[idx - 1] + (1.0 - smoothing) * economic_returns[idx]

    estimate = estimate_smoothing_parameter(reported)
    unsmoothed = fisher_geltner_webb_unsmooth(reported, estimate)

    assert 0.0 <= estimate.applied_phi < 1.0
    assert lag1_autocorrelation(unsmoothed) < lag1_autocorrelation(reported)
    assert unsmoothed.std(ddof=1) > reported.std(ddof=1)

