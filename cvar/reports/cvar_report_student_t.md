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
| Rows used | 58 |
| Date range | 2003-12-31 to 2023-06-30 |
| Columns | date, SPY, AGG, CAMBRIDGE_ASSOCIATES, NCREIF |

## Risk Metrics

| Metric | Value |
|--------|------:|
| VaR (95%) | 14.0151% |
| CVaR (95%) | 27.3434% |
| Tail scenarios | 2,500 |
| Mean terminal return | 21.4749% |
| Terminal return std | 25.1301% |
| Fitted degrees of freedom | 2.88 |

## Risk Decomposition (Component CVaR, linear approximation)

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 35.2088% | 14.0835% | 56.6% |
| AGG | 20% | -9.9625% | -1.9925% | -8.0% |
| CAI | 25% | 62.0098% | 15.5024% | 62.3% |
| NCREIF | 15% | -18.1589% | -2.7238% | -11.0% |
| **TOTAL** | **100%** | | **24.8696%** | **100.0%** |
