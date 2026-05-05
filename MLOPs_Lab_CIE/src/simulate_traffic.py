"""
AgriYield - Send 50 requests to /score endpoint.
  - 35 from training distribution (normal)
  - 15 from new_data.csv (drifted)
"""

import os
import random
import pandas as pd
import requests

random.seed(42)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
NEW_PATH = os.path.join(BASE_DIR, "data", "new_data.csv")
URL = "http://localhost:9000/score"


def row_to_payload(row):
    """
    Extract fields directly since the CSV schema now matches the API.
    """
    return {
        "rainfall_mm": float(row["rainfall_mm"]),
        "fertilizer_kg": float(row["fertilizer_kg"]),
        "field_hectares": float(row["field_hectares"]),
        "soil_quality": int(row["soil_quality"]),
    }


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    new_df = pd.read_csv(NEW_PATH)

    # ── 35 samples from training distribution ────────────────────────────
    train_sample = train_df.sample(n=35, replace=True, random_state=42).reset_index(drop=True)
    train_payloads = [row_to_payload(row) for _, row in train_sample.iterrows()]

    # ── 15 samples from new_data (drifted) ───────────────────────────────
    #    new_data has 10 rows → sample with replacement to get 15
    new_sample = new_df.sample(n=15, replace=True, random_state=42).reset_index(drop=True)
    new_payloads = [row_to_payload(row) for _, row in new_sample.iterrows()]

    # ── combine and shuffle ──────────────────────────────────────────────
    all_payloads = (
        [("train", p) for p in train_payloads]
        + [("drifted", p) for p in new_payloads]
    )
    random.shuffle(all_payloads)

    print(f"Sending {len(all_payloads)} requests to {URL}\n")
    success = 0
    fail = 0

    for i, (source, payload) in enumerate(all_payloads, 1):
        try:
            resp = requests.post(URL, json=payload)
            pred = resp.json().get("predicted_yield_tons", "N/A")
            status = resp.status_code
            print(f"[{i:02d}/{len(all_payloads)}] {source:>7}  status={status}  yield={pred}")
            success += 1
        except Exception as e:
            print(f"[{i:02d}/{len(all_payloads)}] {source:>7}  ERROR: {e}")
            fail += 1

    print(f"\nDone: {success} OK, {fail} failed  (35 train + 15 drifted)")


if __name__ == "__main__":
    main()
