# Monte Carlo CVaR Report

## Configuration

| Parameter | Value |
|-----------|-------|
| Engines | Gaussian, Student-t, Block Bootstrap, Copula (Gaussian), Copula (t), Copula (Clayton) |
| Confidence level | 95.00% |
| Horizon | 12 quarters |
| Simulations | 50,000 |
| Seed | 5211 |
| Cambridge series | unsmoothed |
| Portfolio weights | SPY=40%, AGG=20%, CAI=25%, NCREIF=15% |
| Expected returns (p.a.) | SPY=6.0%, AGG=4.5%, CAI=9.5%, NCREIF=7.0% |
| Drift | Assignment-specified mu (forward-looking); covariance from historical data |

## Calibration Panel

| Parameter | Value |
|-----------|-------|
| Rows used | 95 |
| Date range | 2000-06-30 to 2023-12-31 |
| Columns | date, SPY, AGG, CAMBRIDGE_ASSOCIATES, NCREIF |
| AGG proxy | VBMFX (Vanguard Total Bond Market Index Fund) used for 2000-06-30 to 2003-09-30 — AGG ETF inception was Sep 2003; VBMFX tracks the same Bloomberg Barclays US Aggregate Index |

## Risk Metrics

### Parametric Engines

| Metric | Gaussian | Student-t | Block Bootstrap |
|--------|:---:|:---:|:---:|
| **VaR (95%)** | 11.6116% | 11.2963% | 20.8746% |
| **CVaR (95%)** | 18.2051% | 22.2303% | 28.9346% |
| Mean terminal return | 21.3676% | 21.4206% | 22.3338% |
| Terminal return std | 22.1640% | 22.4481% | 26.1538% |
| Engine param | — | 3.22 (df) | — |

### Copula Engines

| Metric | Copula (Gaussian) | Copula (t) | Copula (Clayton) |
|--------|:---:|:---:|:---:|
| **VaR (95%)** | 7.5867% | 7.5425% | 8.5747% |
| **CVaR (95%)** | 13.3680% | 13.5617% | 14.6711% |
| Mean terminal return | 21.6471% | 21.5694% | 21.4589% |
| Terminal return std | 19.3835% | 19.2125% | 19.8594% |
| Engine param | — | 6.29 (nu) | 0.05 (theta) |

## Risk Decomposition

### Parametric Engines

#### Gaussian

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 32.6193% | 13.0477% | 70.5% |
| AGG | 20% | -11.5399% | -2.3080% | -12.5% |
| CAI | 25% | 42.1955% | 10.5489% | 57.0% |
| NCREIF | 15% | -18.5467% | -2.7820% | -15.0% |
| **TOTAL** | **100%** | | **18.5066%** | **100.0%** |

#### Student-t

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 35.4293% | 14.1717% | 69.5% |
| AGG | 20% | -11.7220% | -2.3444% | -11.5% |
| CAI | 25% | 45.3124% | 11.3281% | 55.5% |
| NCREIF | 15% | -18.3906% | -2.7586% | -13.5% |
| **TOTAL** | **100%** | | **20.3969%** | **100.0%** |

#### Block Bootstrap

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 43.8901% | 17.5561% | 55.7% |
| AGG | 20% | -14.2653% | -2.8531% | -9.0% |
| CAI | 25% | 72.9161% | 18.2290% | 57.8% |
| NCREIF | 15% | -9.2842% | -1.3926% | -4.4% |
| **TOTAL** | **100%** | | **31.5394%** | **100.0%** |

### Copula Engines

#### Copula (Gaussian)

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 26.7858% | 10.7143% | 81.2% |
| AGG | 20% | -11.2794% | -2.2559% | -17.1% |
| CAI | 25% | 30.5606% | 7.6401% | 57.9% |
| NCREIF | 15% | -19.3390% | -2.9008% | -22.0% |
| **TOTAL** | **100%** | | **13.1977%** | **100.0%** |

#### Copula (t)

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 26.2137% | 10.4855% | 78.5% |
| AGG | 20% | -11.6978% | -2.3396% | -17.5% |
| CAI | 25% | 32.4289% | 8.1072% | 60.7% |
| NCREIF | 15% | -19.3120% | -2.8968% | -21.7% |
| **TOTAL** | **100%** | | **13.3563%** | **100.0%** |

#### Copula (Clayton)

| Asset | Weight | Marginal CVaR | Component CVaR | % of Total |
|-------|-------:|-------------:|---------------:|-----------:|
| SPY | 40% | 27.2640% | 10.9056% | 74.9% |
| AGG | 20% | -10.7232% | -2.1446% | -14.7% |
| CAI | 25% | 34.2621% | 8.5655% | 58.8% |
| NCREIF | 15% | -18.4042% | -2.7606% | -19.0% |
| **TOTAL** | **100%** | | **14.5659%** | **100.0%** |

## Backtesting

> Walk-forward 1-quarter-ahead backtest. p-values > 0.05 indicate the engine is not rejected at the 5% level (higher is better for all p-value rows).

### Parametric Engines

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

### Copula Engines

| Test | Copula (Gaussian) | Copula (t) | Copula (Clayton) |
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
| McNeil-Frey t-stat | 3.8106 | 3.7937 | 3.6471 |
| McNeil-Frey p-value | 0.0089 | 0.0090 | 0.0107 |
| Mean quantile loss | 0.009355 | 0.009383 | 0.009332 |

### Cross-Engine Ranking (by mean quantile loss)

| Rank | Engine | Group | Quantile Loss | Kupiec p | Cond. Coverage p |
|------|--------|-------|:-------------:|:--------:|:----------------:|
| 1 | Block Bootstrap | Parametric Engines | 0.008998 | 0.1222 | 0.0007 |
| 2 | Gaussian | Parametric Engines | 0.009204 | 0.1222 | 0.0007 |
| 3 | Copula (Clayton) | Copula Engines | 0.009332 | 0.1222 | 0.0007 |
| 4 | Copula (Gaussian) | Copula Engines | 0.009355 | 0.1222 | 0.0007 |
| 5 | Copula (t) | Copula Engines | 0.009383 | 0.1222 | 0.0007 |
| 6 | Student-t | Parametric Engines | 0.009435 | 0.1222 | 0.0007 |
