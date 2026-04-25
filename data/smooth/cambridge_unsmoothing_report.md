# Cambridge Associates US Private Equity Index FGW Unsmoothing

## Summary
Cambridge Associates US Private Equity Index quarterly return series unsmoothed using Fisher-Geltner-Webb method.
The aligned sample drops the first quarter because the FGW inversion requires the prior reported return.

## Method
Reported returns are modeled as:

$$r_t^* = \beta_0 + \alpha r_{t-1}^* + \varepsilon_t$$

The unsmoothed series is then recovered with:

$$r_t = \frac{r_t^* - \alpha r_{t-1}^*}{1 - \alpha}$$

## Metrics
| metric | value |
| --- | --- |
| method | Fisher-Geltner-Webb |
| aligned_sample_rows | 95 |
| alpha_hat | 0.790298625013 |
| intercept_hat | 0.005511897625 |
| quarterly_vol_before | 4.287755% |
| quarterly_vol_after | 12.431477% |
| annualised_vol_before | 8.575510% |
| annualised_vol_after | 24.862953% |
| vol_ratio_after_to_before | 2.899297x |
| lag1_autocorrelation_before | 0.796366 |
| lag1_autocorrelation_after | 0.393063 |

## Interpretation
Cambridge Associates US Private Equity Index exhibits strong positive lag-1 autocorrelation (ACF = 0.7964), consistent with appraisal smoothing.
FGW unsmoothing reduces that serial dependence (ACF → 0.3931) and increases measured volatility.
Annualised volatility rises from 8.58% to 24.86%, a 2.90x increase.

## Figures
### Quarterly Return Comparison
![Return Comparison](figures/cambridge_return_comparison.png)

### Growth of $1
![Growth of One](figures/cambridge_growth_of_1.png)

### Distribution Comparison
![Distribution](figures/cambridge_distribution_comparison.png)