"""Audi used-car price prediction: reusable pipeline.

Run from the repository root:
    python src/audi_price.py

It cleans the data, compares several regression models with cross-validation,
tunes the best candidates, evaluates once on a held-out test set and writes
metrics and figures to results/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "audi.csv"
CAT = ["model", "transmission", "fuelType"]
NUM = ["year", "mileage", "tax", "mpg", "engineSize"]
TARGET = "price"


def load_and_clean(path=DATA):
    """Load the CSV and fix real data problems. Returns (clean_df, report dict)."""
    raw = pd.read_csv(path)
    df = raw.copy()
    for c in CAT:
        df[c] = df[c].str.strip()
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates()
    # An engine size of 0 is impossible for a car with a combustion engine.
    n_zero_engine = int((df["engineSize"] == 0).sum())
    df = df[df["engineSize"] > 0].reset_index(drop=True)
    report = {
        "raw_rows": len(raw),
        "duplicates_removed": n_dup,
        "zero_engine_removed": n_zero_engine,
        "clean_rows": len(df),
    }
    return df, report


def add_features(df):
    """Car age is easier for a model (and a human) to read than the raw year."""
    out = df.copy()
    out["age"] = out["year"].max() - out["year"]
    return out


def make_preprocessor(num=None):
    num = num or ["age", "mileage", "tax", "mpg", "engineSize"]
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])


def wrap(estimator):
    """Preprocessing + model, predicting log(price) and returning pounds.

    Fitting inside one Pipeline means the scaler and encoder only ever learn
    from training folds, so there is no leakage into validation or test data.
    """
    pipe = Pipeline([("prep", make_preprocessor()), ("model", estimator)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def candidates():
    return {
        "Baseline (median price)": wrap(DummyRegressor(strategy="median")),
        "Ridge regression": wrap(Ridge(alpha=1.0)),
        "Decision tree": wrap(DecisionTreeRegressor(random_state=SEED)),
        "Random forest": wrap(RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)),
        "Gradient boosting": wrap(HistGradientBoostingRegressor(random_state=SEED)),
    }


def score(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "MAPE_%": float(np.mean(np.abs(y_true - y_pred) / y_true) * 100),
    }


def split(df):
    X = add_features(df).drop(columns=[TARGET, "year"])
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=SEED)


def cross_validate_all(X_train, y_train, folds=5):
    kf = KFold(folds, shuffle=True, random_state=SEED)
    rows = []
    for name, est in candidates().items():
        cv = cross_validate(est, X_train, y_train, cv=kf, n_jobs=1,
                            scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"))
        rows.append({
            "Model": name,
            "CV MAE": -cv["test_neg_mean_absolute_error"].mean(),
            "CV RMSE": -cv["test_neg_root_mean_squared_error"].mean(),
            "CV R2": cv["test_r2"].mean(),
            "CV R2 std": cv["test_r2"].std(),
        })
    return pd.DataFrame(rows).sort_values("CV RMSE").reset_index(drop=True)


def tune_models(X_train, y_train, n_iter=10):
    kf = KFold(3, shuffle=True, random_state=SEED)
    spaces = {
        "Random forest (tuned)": (
            wrap(RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)),
            {"regressor__model__max_depth": [None, 15, 25],
             "regressor__model__min_samples_leaf": [1, 2, 4],
             "regressor__model__max_features": [1.0, 0.5]}, 4),
        "Gradient boosting (tuned)": (
            wrap(HistGradientBoostingRegressor(random_state=SEED)),
            {"regressor__model__max_iter": [200, 400, 600],
             "regressor__model__learning_rate": [0.03, 0.05, 0.1],
             "regressor__model__max_depth": [None, 6, 10],
             "regressor__model__min_samples_leaf": [10, 20, 40],
             "regressor__model__l2_regularization": [0.0, 1.0]}, n_iter),
    }
    best = {}
    for name, (est, grid, n) in spaces.items():
        rs = RandomizedSearchCV(est, grid, n_iter=n, cv=kf, random_state=SEED,
                                scoring="neg_root_mean_squared_error", n_jobs=1)
        rs.fit(X_train, y_train)
        best[name] = rs
    return best


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df, report = load_and_clean()
    print("Cleaning:", report)
    X_train, X_test, y_train, y_test = split(df)

    cv = cross_validate_all(X_train, y_train)
    print(cv.round(3).to_string(index=False))
    cv.round(4).to_csv(out / "cv_results.csv", index=False)

    tuned = tune_models(X_train, y_train)
    test_rows = []
    fitted = {}
    for name, est in candidates().items():
        est.fit(X_train, y_train)
        fitted[name] = est
    for name, rs in tuned.items():
        fitted[name] = rs.best_estimator_
        print(name, rs.best_params_)
    for name, est in fitted.items():
        test_rows.append({"Model": name, **score(y_test, est.predict(X_test))})
    test = pd.DataFrame(test_rows).sort_values("RMSE").reset_index(drop=True)
    print(test.round(3).to_string(index=False))
    test.round(4).to_csv(out / "test_results.csv", index=False)

    best_name = test.iloc[0]["Model"]
    pred = fitted[best_name].predict(X_test)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, pred, s=8, alpha=0.4)
    lim = [0, max(y_test.max(), pred.max())]
    ax.plot(lim, lim, "r--")
    ax.set(xlabel="Actual price (GBP)", ylabel="Predicted price (GBP)", title=f"{best_name}: predicted vs actual")
    fig.tight_layout()
    fig.savefig(out / "predicted_vs_actual.png", dpi=130)


if __name__ == "__main__":
    main()
