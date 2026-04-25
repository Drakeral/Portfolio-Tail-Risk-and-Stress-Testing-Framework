# Monte Carlo CVaR Report

## Configuration

| Parameter | Value |
|-----------|-------|
| Engine | gaussian |
| Confidence level | 95.00% |
| Horizon | 12 quarters |
| Simulations | 50,000 |
| Seed | 5211 |
| Cambridge series | unsmoothed |
| Portfolio weights | SPY=40%, AGG=20%, CAI=25%, NCREIF=15% |
| Expected returns (p.a.) | SPY=6.0%, AGG=4.5%, CAI=9.5%, NCREIF=7.0% |
| Drift | Assignment-specified μ; covariance from historical data |

## Calibration Panel

| Parameter | Value |
|-----------|-------|
| Rows used | 58 |
| Date range | 2003-12-31 to 2023-06-30 |
| Columns | date, SPY, AGG, CAMBRIDGE_ASSOCIATES, NCREIF |

## Risk Metrics

| Metric | Value |
|--------|------:|
| VaR (95%) | 15.8371% |
| CVaR (95%) | 22.9614% |
| Tail scenarios | 2,500 |
| Mean terminal return | 21.3343% |
| Terminal return std | 25.3637% |

## Risk Decomposition (Component CVaR, linear approximation)

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 34.3761% | 13.7504% | 57.5% |
| AGG | 20% | -10.1730% | -2.0346% | -8.5% |
| CAI | 25% | 59.6365% | 14.9091% | 62.3% |
| NCREIF | 15% | -17.9633% | -2.6945% | -11.3% |
| **TOTAL** | **100%** | | **23.9305%** | **100.0%** |
