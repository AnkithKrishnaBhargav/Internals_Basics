"""
AgriYield - Step 2: FastAPI Serving Layer
==========================================
Loads the best model from models/best_model.pkl and exposes:
  GET  /status  → health check
  POST /score   → predict yield_tons from validated input
"""

import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ── paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
LOG_PATH = os.path.join(BASE_DIR, "logs", "predictions.jsonl")

# ── load model at startup ────────────────────────────────────────────────────
model = joblib.load(MODEL_PATH)

# ── FastAPI app ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="AgriYield yield_tons API",
    description="Predict agricultural yield (tons) from field parameters.",
    version="1.0.0",
)


# ── Pydantic schema ─────────────────────────────────────────────────────────
class YieldInput(BaseModel):
    """Input schema with validation ranges.  Out-of-range → HTTP 422."""

    rainfall_mm: float = Field(..., ge=200, le=1200, description="Annual rainfall in mm")
    fertilizer_kg: float = Field(..., ge=50, le=300, description="Fertilizer applied in kg")
    field_hectares: float = Field(..., ge=1, le=20, description="Field area in hectares")
    soil_quality: int = Field(..., ge=1, le=5, description="Soil quality rating (1-5)")


class YieldOutput(BaseModel):
    """Prediction response."""

    predicted_yield_tons: float
    input_received: dict


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/status")
def status():
    """Health-check endpoint."""
    return {"alive": True, "service": "AgriYield yield_tons API"}


@app.post("/score", response_model=YieldOutput)
def score(data: YieldInput):
    """Validate input, predict yield_tons, and log."""
    # Convert input to DataFrame for the model
    features = pd.DataFrame([data.model_dump()])
    prediction = float(model.predict(features)[0])

    result = YieldOutput(
        predicted_yield_tons=round(prediction, 4),
        input_received=data.model_dump(),
    )

    # ── append log entry to logs/predictions.jsonl ───────────────────────
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input": data.model_dump(),
        "prediction": result.predicted_yield_tons,
    }
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return result
