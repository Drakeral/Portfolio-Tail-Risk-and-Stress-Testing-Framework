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
| Rows used | 95 |
| Date range | 2000-06-30 to 2023-12-31 |
| Columns | date, SPY, AGG, CAMBRIDGE_ASSOCIATES, NCREIF |
| AGG proxy | VBMFX (Vanguard Total Bond Market Index Fund) used for 2000-06-30 to 2003-09-30 — AGG ETF inception was Sep 2003; VBMFX tracks the same Bloomberg Barclays US Aggregate Index |

## Risk Metrics

| Metric | Value |
|--------|------:|
| VaR (95%) | 11.2963% |
| CVaR (95%) | 22.2303% |
| Tail scenarios | 2,500 |
| Mean terminal return | 21.4206% |
| Terminal return std | 22.4481% |
| Fitted degrees of freedom | 3.22 |

## Risk Decomposition (Component CVaR, linear approximation)

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 35.4293% | 14.1717% | 69.5% |
| AGG | 20% | -11.7220% | -2.3444% | -11.5% |
| CAI | 25% | 45.3124% | 11.3281% | 55.5% |
| NCREIF | 15% | -18.3906% | -2.7586% | -13.5% |
| **TOTAL** | **100%** | | **20.3969%** | **100.0%** |
