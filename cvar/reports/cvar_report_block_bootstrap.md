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
| Rows used | 95 |
| Date range | 2000-06-30 to 2023-12-31 |
| Columns | date, SPY, AGG, CAMBRIDGE_ASSOCIATES, NCREIF |
| AGG proxy | VBMFX (Vanguard Total Bond Market Index Fund) used for 2000-06-30 to 2003-09-30 — AGG ETF inception was Sep 2003; VBMFX tracks the same Bloomberg Barclays US Aggregate Index |

## Risk Metrics

| Metric | Value |
|--------|------:|
| VaR (95%) | 20.8746% |
| CVaR (95%) | 28.9346% |
| Tail scenarios | 2,500 |
| Mean terminal return | 22.3338% |
| Terminal return std | 26.1538% |

## Risk Decomposition (Component CVaR, linear approximation)

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 43.8901% | 17.5561% | 55.7% |
| AGG | 20% | -14.2653% | -2.8531% | -9.0% |
| CAI | 25% | 72.9161% | 18.2290% | 57.8% |
| NCREIF | 15% | -9.2842% | -1.3926% | -4.4% |
| **TOTAL** | **100%** | | **31.5394%** | **100.0%** |
