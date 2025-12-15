"""
nyc_airbnb_flow.py

End-to-End MLOps demo (9 stages) on NYC Airbnb-style tabular data.
Dataset file expected at: data/NYC.xlsx  (you can change via --data_path)

Stages covered:
1) Business Problem & Data Understanding
2) Data Engineering Pipeline
3) EDA & Experimentation
4) Model Development & Training
5) Model Validation & Testing
6) Model Packaging & Containerization (artifact packaging; optional Docker)
7) Model Deployment (FastAPI)
8) Monitoring & Drift Detection
9) Continuous Retraining Trigger
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
import pandas as pd

from metaflow import FlowSpec, step, Parameter, current

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor
import joblib


DEFAULT_NUMERIC = [
    "latitude", "longitude", "minimum_nights", "number_of_reviews",
    "reviews_per_month", "calculated_host_listings_count", "availability_365"
]
DEFAULT_CATEGORICAL = ["neighbourhood_group", "neighbourhood", "room_type"]
TARGET = "price"

@dataclass
class TrainConfig:
    test_size: float = 0.2
    random_state: int = 42
    drift_threshold: float = 0.30  # share of features flagged as drifted triggers retrain


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def build_preprocess(numeric: List[str], categorical: List[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])


class NYCAirbnbPriceFlow(FlowSpec):
    data_path = Parameter("data_path", default="data/NYC.xlsx", help="Path to NYC.xlsx")
    artifacts_dir = Parameter("artifacts_dir", default="artifacts", help="Where to write artifacts")
    test_size = Parameter("test_size", default=0.2, type=float)
    random_state = Parameter("random_state", default=42, type=int)
    drift_threshold = Parameter("drift_threshold", default=0.30, type=float)

    @step
    def start(self):
        """
        Stage 1: Business Problem & Data Understanding
        Goal: predict nightly price from listing attributes.
        """
        self.config = TrainConfig(
            test_size=self.test_size,
            random_state=self.random_state,
            drift_threshold=self.drift_threshold,
        )
        self.target = TARGET
        self.numeric = DEFAULT_NUMERIC
        self.categorical = DEFAULT_CATEGORICAL
        self.next(self.ingest)

    @step
    def ingest(self):
        """
        Stage 2: Data Engineering Pipeline (ingest + basic cleaning)
        """
        df = pd.read_excel(self.data_path)
        # Basic cleaning
        df = df.dropna(subset=[self.target]).copy()
        df[self.target] = pd.to_numeric(df[self.target], errors="coerce")
        df = df.dropna(subset=[self.target]).copy()
        # Remove extreme outliers for demo stability (optional)
        df = df[df[self.target].between(0, df[self.target].quantile(0.99))].copy()

        self.df_shape = df.shape
        self.df_head = df.head(5).to_dict(orient="records")

        self.df = df
        self.next(self.eda)

    @step
    def eda(self):
        """
        Stage 3: EDA & Experimentation (lightweight summaries)
        """
        df = self.df
        self.summary = {
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "target_describe": df[self.target].describe().to_dict(),
            "missing_by_col": df.isna().sum().to_dict(),
            "room_type_counts": df["room_type"].value_counts().to_dict(),
            "neighbourhood_group_counts": df["neighbourhood_group"].value_counts().to_dict(),
        }
        self.next(self.train)

    @step
    def train(self):
        """
        Stage 4: Model Development & Training
        Uses a sklearn Pipeline (preprocess + model) so inference matches training.
        """
        df = self.df
        X = df[self.numeric + self.categorical].copy()
        y = df[self.target].copy()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.config.test_size,
            random_state=self.config.random_state
        )

        preprocess = build_preprocess(self.numeric, self.categorical)
        model = GradientBoostingRegressor(random_state=self.config.random_state)

        pipe = Pipeline([
            ("preprocess", preprocess),
            ("model", model),
        ])

        pipe.fit(X_train, y_train)

        self.X_train = X_train
        self.X_test = X_test
        self.y_test = y_test
        self.model = pipe
        self.next(self.validate)

    @step
    def validate(self):
        """
        Stage 5: Model Validation & Testing
        """
        preds = self.model.predict(self.X_test)
        self.metrics = {
            "mae": float(mean_absolute_error(self.y_test, preds)),
            "r2": float(r2_score(self.y_test, preds)),
        }
        # Save a "reference" dataset for drift monitoring (features only)
        self.reference_df = self.X_train.copy()
        self.current_df = self.X_test.copy()
        self.next(self.package)

    @step
    def package(self):
        """
        Stage 6: Model Packaging & Containerization
        Writes artifacts (model + schema + reference data).
        """
        _ensure_dir(self.artifacts_dir)

        model_path = os.path.join(self.artifacts_dir, "model.joblib")
        joblib.dump(self.model, model_path)

        schema = {
            "target": self.target,
            "numeric": self.numeric,
            "categorical": self.categorical,
        }
        schema_path = os.path.join(self.artifacts_dir, "schema.json")
        with open(schema_path, "w", encoding="utf-8") as f:
            json.dump(schema, f, indent=2)

        ref_path = os.path.join(self.artifacts_dir, "reference.parquet")
        cur_path = os.path.join(self.artifacts_dir, "current.parquet")
        self.reference_df.to_parquet(ref_path, index=False)
        self.current_df.to_parquet(cur_path, index=False)

        self.model_path = model_path
        self.schema_path = schema_path
        self.ref_path = ref_path
        self.cur_path = cur_path

        self.next(self.deploy)

    @step
    def deploy(self):
        """
        Stage 7: Model Deployment (FastAPI)
        Code lives in app.py; this step just records how to run it.
        """
        self.deploy_instructions = {
            "run": "uvicorn app:app --reload --host 0.0.0.0 --port 8000",
            "endpoint": "POST /predict  {\"records\": [{...features...}]}",
        }
        self.next(self.monitor)

    @step
    def monitor(self):
        """
        Stage 8: Monitoring & Drift Detection
        Generates drift_report.html using scripts/generate_drift_report.py.
        """
        # Run drift generation script (local execution)
        from scripts.generate_drift_report import generate_report

        out_html = os.path.join(self.artifacts_dir, "drift_report.html")
        drift = generate_report(
            reference_path=self.ref_path,
            current_path=self.cur_path,
            schema_path=self.schema_path,
            out_html=out_html
        )
        self.drift_results = drift
        self.drift_report_path = out_html
        self.next(self.retrain_decision)

    @step
    def retrain_decision(self):
        """
        Stage 9: Continuous Retraining Trigger
        Simple rule: if share of drifted features exceeds threshold => trigger.
        """
        drifted = int(self.drift_results["drifted_features"])
        total = int(self.drift_results["total_features"])
        share = float(drifted) / max(total, 1)

        self.retrain_triggered = bool(share >= self.config.drift_threshold)
        self.drift_share = share
        self.next(self.end)

    @step
    def end(self):
        pass


if __name__ == "__main__":
    NYCAirbnbPriceFlow()
