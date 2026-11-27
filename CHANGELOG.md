# Changelog

**English** | [العربية](CHANGELOG.ar.md)

All notable changes to this repository, newest first.

## 2026-11-27 overhaul

A full review of the project. Each item below was checked against the code and data in this repository.

### What was wrong

- IQR outlier trimming deleted 42% of the rows, including every expensive car, so the test set was easy and the score looked better than reality.
- The scaler was fitted outside a Pipeline, leaking test data into training.
- Errors were not reported in pounds.
- Duplicate rows and rows with zero engine size were left in.

### What was fixed

- Scaler and encoding moved inside a scikit-learn Pipeline.
- Honest evaluation in GBP: tuned gradient boosting MAE 1,568, MAPE 6.9%, versus a median-price baseline.
- Old-trim demo: R2 0.68 on the full market, against 0.957 for the corrected model.
- Duplicates removed and zero-engine rows dropped.

### What was removed

- IQR trimming of the data.
- Duplicate rows and zero-engine rows.

### What was added

- Five models compared with cross-validation on a held-out test set.
- src/audi_price.py, requirements.txt, docs/methodology.md, saved results.
- English and Arabic README with a language switch, social preview.

## Original version

Initial version (2026-02-22): a README, a notebook and the dataset.
