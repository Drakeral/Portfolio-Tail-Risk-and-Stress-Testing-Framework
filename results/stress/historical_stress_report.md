# Historical Stress Test Report

## Overview

This report summarizes historical stress scenarios constructed from the worst observed quarterly returns in the available dataset.

- Sample period: 2008-06-30 to 2023-12-31
- Quarters used: 63

## Key Result

The largest stress loss is **11.17%**, under the scenario:

**Worst Historical Portfolio Quarter**

Worst aligned portfolio quarter observed on 2008-12-31.

## Scenario Summary

| Scenario | Portfolio Loss | Terminal Value |
|---|---:|---:|
| Worst Historical Portfolio Quarter | 11.17% | 88.83% |
| Worst Historical US Equities Quarter | 8.63% | 91.37% |
| Worst Historical US Private Equity Quarter | 3.12% | 96.88% |
| Worst Historical US Bonds Quarter | 1.17% | 98.83% |
| Worst Historical US Real Estate Quarter | 0.90% | 99.10% |

## Interpretation

The historical stress test provides a data-driven benchmark for downside risk. Unlike arbitrary shock assumptions, these scenarios are calibrated from actual observed quarterly returns.

The worst historical portfolio quarter reflects realized cross-asset co-movement. This makes it useful as a qualitative comparison against model-based 95% CVaR estimates.

If the historical stress loss exceeds model-based CVaR, it may indicate that the model underestimates extreme downside risk. If model-based CVaR exceeds the historical stress loss, the model is more conservative than the worst observed historical quarter.

## Limitation

This is a one-quarter historical stress applied within the three-year portfolio framework. It does not represent a full three-year crisis path and is limited by the available historical sample.