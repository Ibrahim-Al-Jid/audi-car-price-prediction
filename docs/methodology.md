# Methodology

## Problem
Regression: predict `price` (GBP) of a used Audi from `model`, `year`, `mileage`, `tax`, `mpg`, `engineSize`, `fuelType`, `transmission`.

## Data cleaning
| Step | Rows | Why |
| --- | ---: | --- |
| Raw file | 10,668 | |
| Exact duplicates removed | 103 | Duplicates in both train and test inflate scores |
| Engine size 0 removed | 52 | Impossible for a combustion-engine car |
| Clean | 10,513 | |

Text columns are stripped of leading spaces (`" A1"` becomes `"A1"`). Outliers are kept: expensive cars such as the R8 (median about GBP 111,000) are real, and a price model must handle them.

## Features
- `age` = 2020 minus `year` (the newest car in the data is from 2020). The raw `year` column is dropped to avoid duplicating it.
- Numeric: `age`, `mileage`, `tax`, `mpg`, `engineSize`, standardized.
- Categorical: `model`, `transmission`, `fuelType`, one-hot encoded (unknown categories ignored).

## Validation design
- 80/20 train/test split, `random_state=42`, done before any fitting.
- The scaler and encoder live inside a `Pipeline` wrapped in `TransformedTargetRegressor`, so each cross-validation fold fits them on its own training part only.
- The target is modelled as `log1p(price)` and converted back with `expm1`, so all metrics are in pounds.
- 5-fold cross-validation on the training set to compare models.
- Randomized search (3-fold CV, training set only) for random forest and histogram gradient boosting. Tuning gave no meaningful gain for the random forest (same settings won) and a small MAE gain for gradient boosting.
- The test set is scored once at the end.

## Metrics
MAE (average error in GBP), RMSE (penalizes large misses), R², and MAPE (average percentage error). A baseline that always predicts the median price shows what "no learning" scores.

## What was wrong in the first version
1. IQR outlier removal on every numeric column including `price`, `year` and `tax` deleted 4,533 of 10,668 rows (42%, duplicates included) and capped price near GBP 47,000.
2. Scaling was applied after the split, so the training data was never scaled.
3. All metrics were on log(price): not interpretable, no baseline, one split only.
4. Duplicates were dropped but impossible engine sizes (0) were kept.

The notebook (section 8) measures the cost of problem 1: trained on trimmed data, a random forest reaches R² 0.68 and RMSE GBP 6,905 on the honest test set, versus R² 0.957 and RMSE GBP 2,517 when trained on all clean data.

## Reproduce
`python src/audi_price.py` rewrites `results/`. Results can differ slightly between scikit-learn versions (the run here used 1.7.2).
