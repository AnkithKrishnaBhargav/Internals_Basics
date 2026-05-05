"""
AgriYield - Step 3: Data Drift Detection
==========================================
Compares training-time feature distributions against live prediction logs.
Generates ALERT if absolute shift exceeds defined thresholds.
"""

import json
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
LOG_PATH = os.path.join(BASE_DIR, "logs", "predictions.jsonl")
RESULTS_PATH = os.path.join(BASE_DIR, "results", "step3_s5.json")

# ── thresholds ───────────────────────────────────────────────────────────────
THRESHOLD_RAINFALL = 282.15
THRESHOLD_FIELD = 5.31


def load_live_logs(path):
    """Read predictions.jsonl → DataFrame of input fields."""
    entries = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                entry = json.loads(line)
                entries.append(entry["input"])
    return pd.DataFrame(entries)


def main():
    # ── 1. load data ─────────────────────────────────────────────────────────
    train_df = pd.read_csv(TRAIN_PATH)
    live_df = load_live_logs(LOG_PATH)

    print(f"Training rows : {len(train_df)}")
    print(f"Live log rows : {len(live_df)}\n")

    # ── 2. compute means ─────────────────────────────────────────────────────
    train_mean_rainfall = float(train_df["rainfall_mm"].mean())
    live_mean_rainfall = float(live_df["rainfall_mm"].mean())

    train_mean_field = float(train_df["field_hectares"].mean())
    live_mean_field = float(live_df["field_hectares"].mean())

    print(f"train_mean_rainfall : {train_mean_rainfall:.4f}")
    print(f"live_mean_rainfall  : {live_mean_rainfall:.4f}")
    print(f"train_mean_field    : {train_mean_field:.4f}")
    print(f"live_mean_field     : {live_mean_field:.4f}\n")

    # ── 3. compute shift ─────────────────────────────────────────────────────
    shift_rainfall = abs(train_mean_rainfall - live_mean_rainfall)
    shift_field = abs(train_mean_field - live_mean_field)

    print(f"shift_rainfall      : {shift_rainfall:.4f}  (threshold: {THRESHOLD_RAINFALL})")
    print(f"shift_field         : {shift_field:.4f}  (threshold: {THRESHOLD_FIELD})\n")

    # ── 4. generate alerts ───────────────────────────────────────────────────
    alerts = []

    if shift_rainfall > THRESHOLD_RAINFALL:
        alerts.append({
            "feature": "rainfall_mm",
            "status": "ALERT",
            "train_mean": round(train_mean_rainfall, 4),
            "live_mean": round(live_mean_rainfall, 4),
            "shift": round(shift_rainfall, 4),
            "threshold": THRESHOLD_RAINFALL,
        })
        print(">> ALERT: rainfall_mm drift detected!")
    else:
        print("   OK: rainfall_mm within threshold")

    if shift_field > THRESHOLD_FIELD:
        alerts.append({
            "feature": "field_hectares",
            "status": "ALERT",
            "train_mean": round(train_mean_field, 4),
            "live_mean": round(live_mean_field, 4),
            "shift": round(shift_field, 4),
            "threshold": THRESHOLD_FIELD,
        })
        print(">> ALERT: field_hectares drift detected!")
    else:
        print("   OK: field_hectares within threshold")

    # ── 5. build & save result ───────────────────────────────────────────────
    output = {
        "training_samples": len(train_df),
        "live_samples": len(live_df),
        "features": {
            "rainfall_mm": {
                "train_mean": round(train_mean_rainfall, 4),
                "live_mean": round(live_mean_rainfall, 4),
                "shift": round(shift_rainfall, 4),
                "threshold": THRESHOLD_RAINFALL,
                "alert": shift_rainfall > THRESHOLD_RAINFALL,
            },
            "field_hectares": {
                "train_mean": round(train_mean_field, 4),
                "live_mean": round(live_mean_field, 4),
                "shift": round(shift_field, 4),
                "threshold": THRESHOLD_FIELD,
                "alert": shift_field > THRESHOLD_FIELD,
            },
        },
        "alerts": alerts,
        "total_alerts": len(alerts),
    }

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nTotal alerts: {len(alerts)}")
    print(f"Results saved -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
