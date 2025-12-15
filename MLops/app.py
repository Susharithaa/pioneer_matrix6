"""
app.py

FastAPI inference endpoint for the packaged sklearn Pipeline.
Run:
  uvicorn app:app --reload --host 0.0.0.0 --port 8000

POST /predict
{
  "records": [
    {
      "latitude": 40.7,
      "longitude": -74.0,
      "minimum_nights": 2,
      "number_of_reviews": 10,
      "reviews_per_month": 0.3,
      "calculated_host_listings_count": 1,
      "availability_365": 120,
      "neighbourhood_group": "Manhattan",
      "neighbourhood": "Harlem",
      "room_type": "Private room"
    }
  ]
}
"""
from __future__ import annotations

import json
import os
from typing import List, Dict, Any

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.joblib")
SCHEMA_PATH = os.path.join(ARTIFACTS_DIR, "schema.json")

app = FastAPI(title="NYC Airbnb Price Predictor")

model = joblib.load(MODEL_PATH)
with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    schema = json.load(f)

FEATURES = schema["numeric"] + schema["categorical"]


class PredictRequest(BaseModel):
    records: List[Dict[str, Any]] = Field(..., description="List of feature dicts (one per listing)")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    X = pd.DataFrame(req.records)

    missing = [c for c in FEATURES if c not in X.columns]
    if missing:
        return {"error": f"Missing features: {missing}", "expected_features": FEATURES}

    X = X[FEATURES]
    preds = model.predict(X).tolist()
    return {"predictions": preds}
