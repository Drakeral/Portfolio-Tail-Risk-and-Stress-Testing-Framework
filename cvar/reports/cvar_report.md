# Monte Carlo CVaR Report

## Configuration

| Parameter | Value |
|-----------|-------|
| Engines | Gaussian, Student-t, Block Bootstrap |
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

| Metric | Gaussian | Student-t | Block Bootstrap |
|--------|:---:|:---:|:---:|
| **VaR (95%)** | 11.6116% | 11.2963% | 20.8746% |
| **CVaR (95%)** | 18.2051% | 22.2303% | 28.9346% |
| Mean terminal return | 21.3676% | 21.4206% | 22.3338% |
| Terminal return std | 22.1640% | 22.4481% | 26.1538% |
| Fitted df (Student-t) | — | 3.22 | — |

## Risk Decomposition

### Gaussian

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 32.6193% | 13.0477% | 70.5% |
| AGG | 20% | -11.5399% | -2.3080% | -12.5% |
| CAI | 25% | 42.1955% | 10.5489% | 57.0% |
| NCREIF | 15% | -18.5467% | -2.7820% | -15.0% |
| **TOTAL** | **100%** | | **18.5066%** | **100.0%** |

### Student-t

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 35.4293% | 14.1717% | 69.5% |
| AGG | 20% | -11.7220% | -2.3444% | -11.5% |
| CAI | 25% | 45.3124% | 11.3281% | 55.5% |
| NCREIF | 15% | -18.3906% | -2.7586% | -13.5% |
| **TOTAL** | **100%** | | **20.3969%** | **100.0%** |

### Block Bootstrap

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 43.8901% | 17.5561% | 55.7% |
| AGG | 20% | -14.2653% | -2.8531% | -9.0% |
| CAI | 25% | 72.9161% | 18.2290% | 57.8% |
| NCREIF | 15% | -9.2842% | -1.3926% | -4.4% |
| **TOTAL** | **100%** | | **31.5394%** | **100.0%** |

## Backtesting

> Walk-forward 1-quarter-ahead backtest. p-values > 0.05 indicate the engine is not rejected at the 5% level (higher is better for all p-value rows).

### Results

| Test | Gaussian | Student-t | Block Bootstrap |
|------|:---:|:---:|:---:|
| Test quarters | 75 | 75 | 75 |
| Expected violations | 3.8 | 3.8 | 3.8 |
| Actual violations | 7 | 7 | 7 |
| Violation rate | 9.33% | 9.33% | 9.33% |
| Kupiec LR | 2.3887 | 2.3887 | 2.3887 |
| Kupiec p-value | 0.1222 | 0.1222 | 0.1222 |
| Christoffersen (ind) LR | 12.2693 | 12.2693 | 12.2693 |
| Christoffersen p-value | 0.0005 | 0.0005 | 0.0005 |
| Cond. coverage LR | 14.6580 | 14.6580 | 14.6580 |
| Cond. coverage p-value | 0.0007 | 0.0007 | 0.0007 |
| McNeil-Frey t-stat | 3.4655 | 3.0980 | 2.9829 |
| McNeil-Frey p-value | 0.0134 | 0.0212 | 0.0245 |
| Mean quantile loss | 0.009204 | 0.009435 | 0.008998 |

### Engine Ranking (by mean quantile loss)

| Rank | Engine | Quantile Loss | Kupiec p | Cond. Coverage p |
|------|--------|:-------------:|:--------:|:----------------:|
| 1 | Block Bootstrap | 0.008998 | 0.1222 | 0.0007 |
| 2 | Gaussian | 0.009204 | 0.1222 | 0.0007 |
| 3 | Student-t | 0.009435 | 0.1222 | 0.0007 |
