# Model Comparison

| Model | Size MB | Train time s | Predict ms | Train R2 % | Val R2 % | Gap pp | Val RMSE | Eligible | Status |
|---|---|---|---|---|---|---|---|---|---|
| Ridge Regression | 0.0044 | 0.0378 | 6.5543 | 76.12 | 75.99 | 0.13 | 5.9682 | Yes | champion |
| KNN | 2.2932 | 0.0328 | 10.2744 | 60.04 | 54.48 | 5.55 | 8.2191 | No | rejected_r2_gap_>=5.0pp |
| Decision Tree | 0.0094 | 0.0896 | 9.3487 | 41.04 | 36.15 | 4.9 | 9.7346 | Yes | eligible_but_below_r2_tolerance |
| Random Forest | 17.1841 | 5.5634 | 67.1345 | 76.14 | 61.81 | 14.33 | 7.5286 | No | rejected_r2_gap_>=5.0pp |
| Gradient Boosting | 0.1579 | 1.0001 | 8.3712 | 76.23 | 74.09 | 2.15 | 6.2014 | Yes | eligible_but_below_r2_tolerance |
| Hist Gradient Boosting | 0.3655 | 0.6824 | 14.2042 | 78.22 | 73.19 | 5.02 | 6.3074 | No | rejected_r2_gap_>=5.0pp |

**Champion:** Ridge Regression
