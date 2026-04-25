# Monte Carlo CVaR Report

## Configuration
- Engine: block_bootstrap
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
- VaR: 23.913603%
- CVaR: 32.562837%
- Tail count: 2500
- Mean terminal return: 22.087622%
- Terminal return standard deviation: 28.681348%

## Risk Decomposition (Component CVaR, linear approximation)
Asset                       Weight  Marginal CVaR  Component CVaR   % Total
---------------------------------------------------------------------------------
SPY                               40%        47.1616%         18.8646%        52.0%
AGG                               20%       -11.0793%         -2.2159%        -6.1%
CAMBRIDGE_ASSOCIATES              25%        83.5228%         20.8807%        57.5%
NCREIF                            15%        -8.2886%         -1.2433%        -3.4%
TOTAL                            100%                         36.2862%       100.0%
