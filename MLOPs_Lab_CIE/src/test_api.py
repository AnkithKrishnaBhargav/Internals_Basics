"""
AgriYield - Step 2: Test the FastAPI endpoints & save results.
"""

import json
import os
import requests

BASE_URL = "http://127.0.0.1:9000"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(BASE_DIR, "results", "step2_s4.json")

# ── 1. GET /status ───────────────────────────────────────────────────────────
print("=== GET /status ===")
resp_status = requests.get(f"{BASE_URL}/status")
print(f"Status {resp_status.status_code}: {resp_status.json()}\n")

# ── 2. POST /score with test input ──────────────────────────────────────────
test_input = {
    "rainfall_mm": 739.5,
    "fertilizer_kg": 207.7,
    "field_hectares": 7.8,
    "soil_quality": 3,
}

print("=== POST /score ===")
print(f"Input: {json.dumps(test_input, indent=2)}")
resp_score = requests.post(f"{BASE_URL}/score", json=test_input)
print(f"Status {resp_score.status_code}: {json.dumps(resp_score.json(), indent=2)}\n")

# ── 3. Save result to results/step2_s4.json ─────────────────────────────────
output = {
    "status_endpoint": {
        "url": f"{BASE_URL}/status",
        "method": "GET",
        "response": resp_status.json(),
    },
    "score_endpoint": {
        "url": f"{BASE_URL}/score",
        "method": "POST",
        "request": test_input,
        "response": resp_score.json(),
    },
}

os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
with open(RESULTS_PATH, "w") as f:
    json.dump(output, f, indent=2)

print(f"Results saved -> {RESULTS_PATH}")
