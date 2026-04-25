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
| Rows used | 58 |
| Date range | 2003-12-31 to 2023-06-30 |
| Columns | date, SPY, AGG, CAMBRIDGE_ASSOCIATES, NCREIF |

## Risk Metrics

| Metric | Value |
|--------|------:|
| VaR (95%) | 23.9136% |
| CVaR (95%) | 32.5628% |
| Tail scenarios | 2,500 |
| Mean terminal return | 22.0876% |
| Terminal return std | 28.6813% |

## Risk Decomposition (Component CVaR, linear approximation)

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 47.1616% | 18.8646% | 52.0% |
| AGG | 20% | -11.0793% | -2.2159% | -6.1% |
| CAI | 25% | 83.5228% | 20.8807% | 57.5% |
| NCREIF | 15% | -8.2886% | -1.2433% | -3.4% |
| **TOTAL** | **100%** | | **36.2862%** | **100.0%** |
