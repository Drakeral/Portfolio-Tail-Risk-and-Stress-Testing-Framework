# Monte Carlo CVaR Report

## Configuration

| Parameter | Value |
|-----------|-------|
| Engine | block_bootstrap |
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
| Rows used | 81 |
| Date range | 2003-12-31 to 2023-12-31 |
| Columns | date, SPY, AGG, CAMBRIDGE_ASSOCIATES, NCREIF |

## Risk Metrics

| Metric | Value |
|--------|------:|
| VaR (95%) | 21.7624% |
| CVaR (95%) | 30.1878% |
| Tail scenarios | 2,500 |
| Mean terminal return | 22.0351% |
| Terminal return std | 24.7282% |

## Risk Decomposition (Component CVaR, linear approximation)

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 44.1818% | 17.6727% | 53.8% |
| AGG | 20% | -12.9698% | -2.5940% | -7.9% |
| CAI | 25% | 75.7094% | 18.9274% | 57.6% |
| NCREIF | 15% | -7.5561% | -1.1334% | -3.4% |
| **TOTAL** | **100%** | | **32.8727%** | **100.0%** |
