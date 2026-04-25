# Monte Carlo CVaR Report

## Configuration
- Engine: student_t
- Confidence level: 95.00%
- Horizon: 12 quarters
- Simulations: 50000
- Seed: 5211
- Cambridge series mode: unsmoothed
- Portfolio weights: SPY=40%, AGG=20%, CAMBRIDGE_ASSOCIATES=25%, NCREIF=15%
- Expected returns (p.a.): SPY=6.0%, AGG=4.5%, CAMBRIDGE_ASSOCIATES=9.5%, NCREIF=7.0%
- Drift: assignment-specified mu; covariance calibrated from historical data

## Calibration Panel
- Rows used: 58
- Date range: 2003-12-31 to 2023-06-30
- Columns: date, SPY, AGG, CAMBRIDGE_ASSOCIATES, NCREIF

## Risk Metrics (loss convention)
- VaR: 14.015059%
- CVaR: 27.343352%
- Tail count: 2500
- Mean terminal return: 21.474906%
- Terminal return standard deviation: 25.130140%
- Fitted degrees of freedom: 2.88

## Risk Decomposition (Component CVaR, linear approximation)
Asset                       Weight  Marginal CVaR  Component CVaR   % Total
---------------------------------------------------------------------------------
SPY                               40%        35.2088%         14.0835%        56.6%
AGG                               20%        -9.9625%         -1.9925%        -8.0%
CAMBRIDGE_ASSOCIATES              25%        62.0098%         15.5024%        62.3%
NCREIF                            15%       -18.1589%         -2.7238%       -11.0%
TOTAL                            100%                         24.8696%       100.0%
