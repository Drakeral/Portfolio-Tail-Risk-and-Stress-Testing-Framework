# NCREIF Property Index FGW Unsmoothing

## Summary
NCREIF Property Index quarterly return series unsmoothed using Fisher-Geltner-Webb method.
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
| alpha_hat | 0.905500191111 |
| intercept_hat | 0.001535311403 |
| quarterly_vol_before | 2.138010% |
| quarterly_vol_after | 9.806587% |
| annualised_vol_before | 4.276020% |
| annualised_vol_after | 19.613174% |
| vol_ratio_after_to_before | 4.586783x |
| lag1_autocorrelation_before | 0.900874 |
| lag1_autocorrelation_after | 0.540834 |

## Interpretation
NCREIF Property Index exhibits strong positive lag-1 autocorrelation (ACF = 0.9009), consistent with appraisal smoothing.
FGW unsmoothing reduces that serial dependence (ACF → 0.5408) and increases measured volatility.
Annualised volatility rises from 4.28% to 19.61%, a 4.59x increase.

## Figures
### Quarterly Return Comparison
![Return Comparison](figures/ncreif_return_comparison.png)

### Growth of $1
![Growth of One](figures/ncreif_growth_of_1.png)

### Distribution Comparison
![Distribution](figures/ncreif_distribution_comparison.png)