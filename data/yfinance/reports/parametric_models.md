# Parametric Risk Models

## Overview
- Models included: Gaussian, Student-t, GARCH(1,1), GJR-GARCH(1,1).
- Confidence levels: 95%
- Horizon used: 12 quarterly periods.
- Input series: SPY, AGG, Cambridge Associates unsmoothed, NCREIF unsmoothed, and a weighted portfolio blend.

## Results
| series_name | series_type | model_name | innovation_distribution | confidence_level | horizon_periods | observations | mean_return | volatility | forecast_volatility | degrees_of_freedom | var_loss | cvar_loss | status | error_message |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AGG | asset | GARCH(1,1) | normal | 0.950000 | 12 | 91 | 0.007790 | 0.022797 | 0.020583 |  | 0.012934 | 0.042728 | ok |  |
| AGG | asset | GJR-GARCH(1,1) | normal | 0.950000 | 12 | 91 | 0.007790 | 0.022797 | 0.020703 |  | 0.019163 | 0.049130 | ok |  |
| AGG | asset | Gaussian | normal | 0.950000 | 12 | 91 | 0.007790 | 0.022797 |  |  | 0.036420 | 0.069419 | ok |  |
| AGG | asset | Student-t | student-t | 0.950000 | 12 | 91 | 0.007790 | 0.022797 |  | 5.794596 | 0.025092 | 0.075815 | ok |  |
| Cambridge Associates US Private Equity Index | asset | GARCH(1,1) | normal | 0.950000 | 12 | 95 | 0.026285 | 0.124315 | 0.046367 |  | -0.043175 | 0.023941 | ok |  |
| Cambridge Associates US Private Equity Index | asset | GJR-GARCH(1,1) | normal | 0.950000 | 12 | 95 | 0.026285 | 0.124315 | 0.045738 |  | -0.056664 | 0.009542 | ok |  |
| Cambridge Associates US Private Equity Index | asset | Gaussian | normal | 0.950000 | 12 | 95 | 0.026285 | 0.124315 |  |  | 0.392924 | 0.572870 | ok |  |
| Cambridge Associates US Private Equity Index | asset | Student-t | student-t | 0.950000 | 12 | 95 | 0.026285 | 0.124315 |  | 1.431881 | 0.172699 | 1.657424 | ok |  |
| NCREIF Property Index | asset | GARCH(1,1) | normal | 0.950000 | 12 | 95 | 0.016247 | 0.098066 | 0.029726 |  | -0.048468 | -0.005440 | ok |  |
| NCREIF Property Index | asset | GJR-GARCH(1,1) | normal | 0.950000 | 12 | 95 | 0.016247 | 0.098066 | 0.029727 |  | -0.048431 | -0.005401 | ok |  |
| NCREIF Property Index | asset | Gaussian | normal | 0.950000 | 12 | 95 | 0.016247 | 0.098066 |  |  | 0.363813 | 0.505764 | ok |  |
| NCREIF Property Index | asset | Student-t | student-t | 0.950000 | 12 | 95 |  |  |  |  |  |  | failed | Student-t expected shortfall requires degrees of freedom > 1. |
| Quarterly Rebalanced Portfolio | portfolio | GARCH(1,1) | normal | 0.950000 | 12 | 58 | 0.017848 | 0.074801 | 0.064459 |  | 0.168944 | 0.262248 | ok |  |
| Quarterly Rebalanced Portfolio | portfolio | GJR-GARCH(1,1) | normal | 0.950000 | 12 | 58 | 0.017848 | 0.074801 | 0.073791 |  | 0.234937 | 0.341751 | ok |  |
| Quarterly Rebalanced Portfolio | portfolio | Gaussian | normal | 0.950000 | 12 | 58 | 0.017848 | 0.074801 |  |  | 0.212031 | 0.320305 | ok |  |
| Quarterly Rebalanced Portfolio | portfolio | Student-t | student-t | 0.950000 | 12 | 58 | 0.017848 | 0.074801 |  | 1.406200 | 0.066862 | 1.111208 | ok |  |
| SPY | asset | GARCH(1,1) | normal | 0.950000 | 12 | 133 | 0.028636 | 0.079268 | 0.069176 |  | 0.045308 | 0.145440 | ok |  |
| SPY | asset | GJR-GARCH(1,1) | normal | 0.950000 | 12 | 133 | 0.028636 | 0.079268 | 0.067431 |  | 0.063639 | 0.161246 | ok |  |
| SPY | asset | Gaussian | normal | 0.950000 | 12 | 133 | 0.028636 | 0.079268 |  |  | 0.108032 | 0.222773 | ok |  |
| SPY | asset | Student-t | student-t | 0.950000 | 12 | 133 | 0.028636 | 0.079268 |  | 4.792551 | 0.012926 | 0.209006 | ok |  |

## Notes
- VaR and CVaR are reported as positive loss numbers alongside the corresponding return quantiles.
- GARCH models use the `arch` package with a constant-mean specification and normal innovations.
- Quarterly public-series returns are built from quarter-end closes to match the project's rebalancing cadence.