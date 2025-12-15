# NYC Airbnb Nightly Price Prediction — End-to-End MLOps (Metaflow)

This repo demonstrates a **9-stage MLOps pipeline** using **Metaflow** on an NYC Airbnb-style dataset (`NYC.xlsx`) to **predict nightly price** (`price`).

## Dataset
Place your dataset at: `data/NYC.xlsx`

Expected columns include:
- numeric: latitude, longitude, minimum_nights, number_of_reviews, reviews_per_month, calculated_host_listings_count, availability_365
- categorical: neighbourhood_group, neighbourhood, room_type
- target: price

---

## Deliverables
- `nyc_airbnb_flow.py` — complete Metaflow flow (all 9 stages)
- `notebooks/run_inspection.ipynb` — run inspection + “cards” guidance (Metaflow UI)
- `artifacts/drift_report.html` + `app.py` — drift report + FastAPI inference endpoint
- This `README.md` — explanation of all 9 stages (+ spots to add screenshots)

---

## Quickstart

### 1) Create env + install deps
```bash
python -m venv .venv
source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

### 2) Put dataset in place
```bash
mkdir -p data
cp /path/to/NYC.xlsx data/NYC.xlsx
```

### 3) Run the Metaflow pipeline
```bash
python nyc_airbnb_flow.py run
```

### 4) Inspect runs (Metaflow UI)
If you have the Metaflow UI available:
```bash
python nyc_airbnb_flow.py show
python nyc_airbnb_flow.py status
```

You can also use the notebook: `notebooks/run_inspection.ipynb`

### 5) Start FastAPI server
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### 6) Test inference
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d @scripts/sample_request.json
```

### 7) Drift report
The pipeline generates:
- `artifacts/reference.parquet`
- `artifacts/current.parquet`
- `artifacts/drift_report.html`

You can regenerate drift manually:
```bash
python -c "from scripts.generate_drift_report import generate_report; generate_report('artifacts/reference.parquet','artifacts/current.parquet','artifacts/schema.json','artifacts/drift_report.html')"
```

---

## The 9 Stages

### 1. Business Problem & Data Understanding
Goal: predict `price` to support pricing recommendations / revenue optimization.

**Screenshot placeholder:** (Metaflow step graph / run summary)

### 2. Data Engineering Pipeline
- Load `NYC.xlsx`
- Drop missing target
- Light outlier filtering on top 1% prices (demo stability)

**Screenshot placeholder:** (data head / schema)

### 3. EDA & Experimentation
- target distribution summary
- missing values
- value counts for key categoricals

**Screenshot placeholder:** (EDA output)

### 4. Model Development & Training
- sklearn `Pipeline(preprocess -> GradientBoostingRegressor)`
- consistent preprocessing for train + inference

### 5. Model Validation & Testing
Metrics:
- MAE
- R²

**Screenshot placeholder:** (metrics)

### 6. Model Packaging & Containerization
Artifacts written to `artifacts/`:
- `model.joblib`
- `schema.json`
- `reference.parquet`
- `current.parquet`

(Optional) Add a Dockerfile if you want full containerization.

### 7. Model Deployment (FastAPI)
`app.py` exposes:
- `GET /health`
- `POST /predict`

### 8. Monitoring & Drift Detection
`artifacts/drift_report.html` generated via `scripts/generate_drift_report.py`

### 9. Continuous Retraining Trigger
Simple policy:
- trigger retraining if drifted features share >= `--drift_threshold` (default 0.30)

---

## Notes / Customization
- To change features/target, edit `DEFAULT_NUMERIC`, `DEFAULT_CATEGORICAL`, `TARGET` in `nyc_airbnb_flow.py`.
- To tune drift sensitivity, adjust thresholds in `scripts/generate_drift_report.py` or pass `--drift_threshold` to the flow.

