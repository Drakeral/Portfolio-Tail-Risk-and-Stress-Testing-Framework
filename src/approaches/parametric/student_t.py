"""Multivariate Student-t MC engine with Ledoit-Wolf covariance and MLE degrees of freedom."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import multivariate_t
from sklearn.covariance import LedoitWolf

from src.core.registry import register_model
from src.core.reporting import metadata_for_model
from src.core.types import AppConfig, BaseRiskModel, DataBundle


class StudentTMCModel(BaseRiskModel):
    """Multivariate Student-t engine — heavier tails than MVN via MLE-fitted df.

    Uses profile MLE over df in [2.5, 30] with LW-shrunk covariance fixed.
    df values near 2.5 imply very fat tails; df near 30 is essentially normal.
    """

    model_name = "student_t"
    family = "parametric"

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.covariance_: np.ndarray | None = None
        self.df_: float | None = None
        self.metadata_: dict[str, Any] = {}

    def fit(
        self,
        returns: np.ndarray,
        expected_quarterly_returns: np.ndarray,
        config: AppConfig,
        *,
        _data: DataBundle | None = None,
    ) -> StudentTMCModel:
        cov = LedoitWolf().fit(returns).covariance_
        mu = expected_quarterly_returns.astype(np.float64, copy=True)

        def neg_loglik(df: float) -> float:
            shape = cov * (df - 2.0) / df
            return float(-multivariate_t(loc=mu, shape=shape, df=df).logpdf(returns).sum())

        result = minimize_scalar(neg_loglik, bounds=(2.5, 30.0), method="bounded")
        df = float(result.x)

        self.mean_ = mu
        self.covariance_ = cov.astype(np.float64, copy=False)
        self.df_ = df
        self.metadata_ = {
            **metadata_for_model(config),
            "fitted_df": df,
            "covariance_estimator": "ledoit_wolf",
            "key_assumption": "Multivariate Student-t with LW covariance and MLE df.",
        }
        return self

    def simulate(
        self,
        n_scenarios: int,
        horizon_quarters: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if self.mean_ is None or self.covariance_ is None or self.df_ is None:
            raise RuntimeError("Model must be fit before simulate().")
        d = self.mean_.size
        df = self.df_
        shape = self.covariance_ * (df - 2.0) / df
        z = rng.multivariate_normal(np.zeros(d), shape, size=(n_scenarios, horizon_quarters))
        w = rng.chisquare(df, size=(n_scenarios, horizon_quarters))
        scenarios = self.mean_ + z * np.sqrt(df / w)[..., np.newaxis]
        return np.maximum(scenarios, -0.999999).astype(np.float64, copy=False)


register_model("student_t", StudentTMCModel, family="parametric", method="student_t")
