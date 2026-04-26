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
| Rows used | 95 |
| Date range | 2000-06-30 to 2023-12-31 |
| Columns | date, SPY, AGG, CAMBRIDGE_ASSOCIATES, NCREIF |
| AGG proxy | VBMFX (Vanguard Total Bond Market Index Fund) used for 2000-06-30 to 2003-09-30 — AGG ETF inception was Sep 2003; VBMFX tracks the same Bloomberg Barclays US Aggregate Index |

## Risk Metrics

| Metric | Value |
|--------|------:|
| VaR (95%) | 11.6116% |
| CVaR (95%) | 18.2051% |
| Tail scenarios | 2,500 |
| Mean terminal return | 21.3676% |
| Terminal return std | 22.1640% |

## Risk Decomposition (Component CVaR, linear approximation)

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 32.6193% | 13.0477% | 70.5% |
| AGG | 20% | -11.5399% | -2.3080% | -12.5% |
| CAI | 25% | 42.1955% | 10.5489% | 57.0% |
| NCREIF | 15% | -18.5467% | -2.7820% | -15.0% |
| **TOTAL** | **100%** | | **18.5066%** | **100.0%** |
