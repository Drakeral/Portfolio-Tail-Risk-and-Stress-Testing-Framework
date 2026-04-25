# Monte Carlo CVaR Report

## Configuration

| Parameter | Value |
|-----------|-------|
| Engine | student_t |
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
| VaR (95%) | 10.6966% |
| CVaR (95%) | 22.1719% |
| Tail scenarios | 2,500 |
| Mean terminal return | 21.3495% |
| Terminal return std | 22.7314% |
| Fitted degrees of freedom | 3.01 |

## Risk Decomposition (Component CVaR, linear approximation)

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 31.7227% | 12.6891% | 62.8% |
| AGG | 20% | -8.1764% | -1.6353% | -8.1% |
| CAI | 25% | 47.2854% | 11.8213% | 58.5% |
| NCREIF | 15% | -17.7538% | -2.6631% | -13.2% |
| **TOTAL** | **100%** | | **20.2121%** | **100.0%** |
