# Monte Carlo CVaR Report

## Configuration
- Engine: gaussian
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
- VaR: 15.837111%
- CVaR: 22.961374%
- Tail count: 2500
- Mean terminal return: 21.334300%
- Terminal return standard deviation: 25.363678%

## Risk Decomposition (Component CVaR, linear approximation)
Asset                       Weight  Marginal CVaR  Component CVaR   % Total
---------------------------------------------------------------------------------
SPY                               40%        34.3761%         13.7504%        57.5%
AGG                               20%       -10.1730%         -2.0346%        -8.5%
CAMBRIDGE_ASSOCIATES              25%        59.6365%         14.9091%        62.3%
NCREIF                            15%       -17.9633%         -2.6945%       -11.3%
TOTAL                            100%                         23.9305%       100.0%
