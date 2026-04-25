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
| Rows used | 81 |
| Date range | 2003-12-31 to 2023-12-31 |
| Columns | date, SPY, AGG, CAMBRIDGE_ASSOCIATES, NCREIF |

## Risk Metrics

| Metric | Value |
|--------|------:|
| VaR (95%) | 11.7039% |
| CVaR (95%) | 18.2750% |
| Tail scenarios | 2,500 |
| Mean terminal return | 21.3617% |
| Terminal return std | 22.2062% |

## Risk Decomposition (Component CVaR, linear approximation)

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 29.8217% | 11.9287% | 64.2% |
| AGG | 20% | -9.7311% | -1.9462% | -10.5% |
| CAI | 25% | 45.1822% | 11.2956% | 60.8% |
| NCREIF | 15% | -17.9537% | -2.6931% | -14.5% |
| **TOTAL** | **100%** | | **18.5850%** | **100.0%** |
