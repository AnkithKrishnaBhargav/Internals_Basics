"""
AgriYield - Step 4: Champion vs Challenger (Retrain & Compare)
===============================================================
1. Load training_data.csv + new_data.csv, concat
2. Split with test_size=0.2, random_state=42
3. Load champion model (best_model.pkl)
4. Train a new model (same type as champion)
5. Evaluate both on the SAME test set
6. Promote challenger if it has lower RMSE, else keep champion
7. Save results → results/step4_s8.json
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# ── paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
NEW_PATH = os.path.join(BASE_DIR, "data", "new_data.csv")
CHAMPION_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
RESULTS_PATH = os.path.join(BASE_DIR, "results", "step4_s8.json")

# ── enforced constants ───────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2


def main():
    # ── 1. load & combine ────────────────────────────────────────────────────
    train_df = pd.read_csv(TRAIN_PATH)
    new_df = pd.read_csv(NEW_PATH)
    df_combined = pd.concat([train_df, new_df], ignore_index=True)

    print(f"Training rows : {len(train_df)}")
    print(f"New data rows : {len(new_df)}")
    print(f"Combined rows : {len(df_combined)}\n")

    # ── 2. split SAME WAY ────────────────────────────────────────────────────
    X = df_combined.drop(columns=["yield_tons"])
    y = df_combined["yield_tons"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}\n")

    # ── 3. load champion model ───────────────────────────────────────────────
    champion = joblib.load(CHAMPION_PATH)
    champion_type = type(champion).__name__
    print(f"Champion model type: {champion_type}")

    # ── 4. evaluate champion on combined test set ────────────────────────────
    y_pred_champion = champion.predict(X_test)
    champion_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_champion)))
    print(f"Champion RMSE : {champion_rmse:.4f}")

    # ── 5. train new model (same type as champion) ───────────────────────────
    #    Create a fresh instance of the same class
    challenger = type(champion)()
    challenger.fit(X_train, y_train)

    y_pred_challenger = challenger.predict(X_test)
    retrained_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_challenger)))
    print(f"Retrained RMSE: {retrained_rmse:.4f}")

    # ── 6. compute improvement & decide ──────────────────────────────────────
    improvement = champion_rmse - retrained_rmse
    print(f"\nImprovement   : {improvement:.4f}  (champion_rmse - retrained_rmse)")

    if improvement > 0:
        action = "promoted"
        joblib.dump(challenger, CHAMPION_PATH)
        print(f"\n>> Challenger PROMOTED (lower RMSE by {improvement:.4f})")
        print(f"   New model saved -> {CHAMPION_PATH}")
    else:
        action = "kept_champion"
        print(f"\n>> Champion KEPT (challenger did not improve)")

    # ── 7. save results ──────────────────────────────────────────────────────
    output = {
        "combined_samples": len(df_combined),
        "train_size": len(X_train),
        "test_size_count": len(X_test),
        "test_size_ratio": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "champion_model_type": champion_type,
        "champion_rmse": round(champion_rmse, 4),
        "retrained_rmse": round(retrained_rmse, 4),
        "improvement": round(improvement, 4),
        "action": action,
    }

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"   Results saved -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
