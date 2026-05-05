"""
AgriYield — Step 1: Train, Compare & Select Best Model
=======================================================
- Loads training_data.csv
- Splits into train/test (test_size=0.2, random_state=42)
- Trains multiple regressors under MLflow experiment "agriyield-yield-tons"
- Logs params, metrics (MAE, RMSE, R2, MAPE), and tags to MLflow
- Picks best model by lowest MAE
- Saves best model → models/best_model.pkl
- Writes results   → results/step1_s1.json
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
RESULTS_PATH = os.path.join(BASE_DIR, "results", "step1_s1.json")

# ── enforced constants ───────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2


def mean_absolute_percentage_error(y_true, y_pred):
    """Compute MAPE, guarding against division by zero."""
    y_true = np.array(y_true, dtype=np.float64)
    y_pred = np.array(y_pred, dtype=np.float64)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def get_models():
    """Return a dict of model_name → (model_instance, hyperparams_dict)."""
    return {
        "LinearRegression": (
            LinearRegression(),
            {},
        ),
        "Ridge": (
            Ridge(alpha=1.0, random_state=RANDOM_STATE),
            {"alpha": 1.0, "random_state": RANDOM_STATE},
        ),
        "Lasso": (
            Lasso(alpha=0.1, random_state=RANDOM_STATE),
            {"alpha": 0.1, "random_state": RANDOM_STATE},
        ),
        "DecisionTreeRegressor": (
            DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE),
            {"max_depth": 5, "random_state": RANDOM_STATE},
        ),
        "RandomForestRegressor": (
            RandomForestRegressor(
                n_estimators=100, max_depth=10, random_state=RANDOM_STATE
            ),
            {"n_estimators": 100, "max_depth": 10, "random_state": RANDOM_STATE},
        ),
        "GradientBoostingRegressor": (
            GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=RANDOM_STATE,
            ),
            {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 5,
                "random_state": RANDOM_STATE,
            },
        ),
    }


def main():
    # ── 1. load data ─────────────────────────────────────────────────────────
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows from {DATA_PATH}")
    print(f"Columns: {list(df.columns)}\n")

    X = df.drop(columns=["yield_tons"])
    y = df["yield_tons"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}\n")

    # ── 2. MLflow experiment ─────────────────────────────────────────────────
    mlflow.set_experiment("agriyield-yield-tons")

    models = get_models()
    results_list = []
    best_model_name = None
    best_mae = float("inf")
    best_model_obj = None

    # ── 3. train & evaluate each model ───────────────────────────────────────
    for name, (model, params) in models.items():
        with mlflow.start_run(run_name=name):
            # train
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # compute metrics
            mae = mean_absolute_error(y_test, y_pred)
            rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
            r2 = r2_score(y_test, y_pred)
            mape = mean_absolute_percentage_error(y_test, y_pred)

            # log to MLflow
            mlflow.log_params(params)
            mlflow.log_metrics(
                {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4), "mape": round(mape, 4)}
            )
            mlflow.set_tag("priority", "high")

            print(f"[{name}]  MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}  MAPE={mape:.2f}%")

            # collect for JSON
            results_list.append(
                {
                    "model_name": name,
                    "params": {k: str(v) for k, v in params.items()},
                    "metrics": {
                        "mae": round(mae, 4),
                        "rmse": round(rmse, 4),
                        "r2": round(r2, 4),
                        "mape": round(mape, 4),
                    },
                }
            )

            # track best
            if mae < best_mae:
                best_mae = mae
                best_model_name = name
                best_model_obj = model

    # ── 4. save best model ───────────────────────────────────────────────────
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(best_model_obj, MODEL_PATH)
    print(f"\n>> Best model: {best_model_name} (MAE={best_mae:.4f})")
    print(f"   Saved -> {MODEL_PATH}")

    # ── 5. save results JSON ─────────────────────────────────────────────────
    output = {
        "experiment_name": "agriyield-yield-tons",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "best_model": best_model_name,
        "best_mae": round(best_mae, 4),
        "models": results_list,
    }

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"   Results -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
