# Audi Used-Car Price Prediction

**English** | [العربية](README.ar.md)

Predict the asking price (in GBP) of a used Audi from its model, age, mileage, road tax, fuel economy, engine size, fuel type and transmission. The project compares five regression models with cross-validation and reports honest errors in pounds.

![Predicted vs actual price](results/predicted_vs_actual.png)

## Results

Held-out test set (2,103 cars, never used for training or tuning):

| Model | MAE (GBP) | RMSE (GBP) | R² | MAPE |
| --- | ---: | ---: | ---: | ---: |
| Random forest | 1,633 | 2,517 | 0.957 | 7.4% |
| Gradient boosting (tuned) | 1,568 | 2,691 | 0.951 | 6.9% |
| Decision tree | 2,022 | 2,998 | 0.940 | 9.4% |
| Gradient boosting (default) | 1,713 | 3,065 | 0.937 | 7.4% |
| Ridge regression | 2,107 | 3,075 | 0.937 | 9.3% |
| Baseline (always the median price) | 8,341 | 12,600 | -0.066 | 39.6% |

- A typical prediction is off by about GBP 1,600 (about 7%). Guessing the median price is off by about GBP 8,300.
- Price is driven mainly by car age, engine size and fuel economy, then mileage and model.
- The model is least accurate (in pounds) on the pricier Q7, A7 and A8.
- The first version of this project deleted 42% of the rows with IQR outlier trimming, including every expensive car. That model scores MAE 1,371 on its own easy test set, but on the full market its R² drops to 0.68. See section 8 of the notebook.

Cross-validation results are in [`results/cv_results.csv`](results/cv_results.csv) and test results in [`results/test_results.csv`](results/test_results.csv).

## Method in short

1. Clean: remove 103 duplicate rows and 52 cars with an engine size of 0, strip spaces from text values. No outlier removal.
2. Split 80/20 first. Scaling and one-hot encoding sit inside a scikit-learn `Pipeline`, so nothing leaks from the test set.
3. Predict `log(price)` and convert back to pounds (price is right-skewed).
4. Compare models with 5-fold cross-validation, tune the forest and gradient boosting with randomized search, then score once on the test set.

More detail: [docs/methodology.md](docs/methodology.md).

## Dataset

[`data/audi.csv`](data/audi.csv): 10,668 listings of used Audis (model year up to 2020) with `model`, `year`, `price`, `transmission`, `mileage`, `fuelType`, `tax`, `mpg` and `engineSize`. Source: the original repository did not record it. The columns match the public "100,000 UK Used Car Data set" on Kaggle (Audi file), which is most likely where it came from.

## Project structure

```
audi-car-price-prediction/
├── data/audi.csv
├── notebooks/01_audi_price_prediction.ipynb   # executed, outputs included
├── src/audi_price.py                          # reusable pipeline, runs end to end
├── results/                                   # metrics and figure
├── docs/methodology.md
├── requirements.txt
└── README.md / README.ar.md
```

## Run it

```bash
git clone https://github.com/Ibrahim-Al-Jid/audi-car-price-prediction.git
cd audi-car-price-prediction
pip install -r requirements.txt
python src/audi_price.py          # about 1 minute, rewrites results/
jupyter notebook notebooks/01_audi_price_prediction.ipynb
```

## Limits and next steps

- One snapshot of the market (cars up to 2020), no trim level, options or condition, and few rows for rare high-end models. Re-train on current data before using it for real pricing.
- Next: trim and condition features, target encoding for `model`, quantile regression for price ranges, a small Streamlit app.

## Author

Built by [Ibrahim Hamdy](https://github.com/Ibrahim-Al-Jid). [Zeinab Ahmed](https://github.com/ZeinbAhmed21) is a collaborator on this repository.

Part of my machine learning projects, see [Machine-Learning-Portfolio](https://github.com/Ibrahim-Al-Jid/Machine-Learning-Portfolio).

Released under the [MIT License](LICENSE).
