"""Tests for churnguard-ml-platform. Model-dependent tests SKIP when the
model files are absent (they are added at deploy time — see DEPLOY-BRIEF.md);
everything else (health, validation, SQLite CRUD, dashboard, CSV upload)
runs with no model at all. Run:  python -m pytest -v
"""
import io
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as app_module  # noqa: E402

# Isolate SQLite per test run.
os.environ["DATABASE_PATH"] = str(Path(__file__).parent / "test.db")
app_module.DATABASE_PATH = Path(os.environ["DATABASE_PATH"])
if app_module.DATABASE_PATH.exists():
    app_module.DATABASE_PATH.unlink()

client = TestClient(app_module.app)

# First row of the IBM Telco dataset (customer 7590-VHVEG), as documented in
# the original ChurnGuard test suite — a real public-dataset row.
SAMPLE = {
    "tenure": 1, "MonthlyCharges": 29.85, "TotalCharges": 29.85, "SeniorCitizen": 0,
    "gender": "Female", "Partner": "Yes", "Dependents": "No", "PhoneService": "No",
    "MultipleLines": "No phone service", "InternetService": "DSL", "OnlineSecurity": "No",
    "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
}
HIGH_RISK = {**SAMPLE, "tenure": 2, "MonthlyCharges": 89.1, "TotalCharges": 178.2,
             "InternetService": "Fiber optic", "OnlineSecurity": "No",
             "TechSupport": "No", "PaymentMethod": "Electronic check"}
MODEL_PRESENT = app_module._model is not None


def test_health_reports_model_status():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_loaded"] is MODEL_PRESENT
    assert r.json()["database"] == "sqlite"


def test_model_info_matches_metrics_file_or_503():
    r = client.get("/model-info")
    if not MODEL_PRESENT:
        assert r.status_code == 503
        return
    assert r.status_code == 200
    body = r.json()
    assert body["model_name"] == "GradientBoostingClassifier"
    # Exact measured values from the 29 Nov 2026 train run — never re-typed
    # loosely; they must match model/metrics.json.
    assert body["metrics"] == {"accuracy": 0.8062, "precision": 0.6735,
                               "recall": 0.5241, "f1": 0.5895, "roc_auc": 0.8433}
    assert body["n_samples"] == 7043 and body["test_size"] == 1409
    assert len(body["features"]) == 19
    assert "recall" in body["limitations"].lower() or "0.5241" in body["limitations"]


@pytest.mark.skipif(not MODEL_PRESENT, reason="model files not present in this checkout")
def test_predict_schema_and_ranges():
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_level"] in ("low", "medium", "high")
    assert isinstance(body["top_factors"], list)
    assert "NOT SHAP" in body["top_factors_method"]


@pytest.mark.skipif(not MODEL_PRESENT, reason="model files not present in this checkout")
def test_predict_high_risk_scores_higher():
    low = client.post("/predict", json=SAMPLE).json()
    high = client.post("/predict", json=HIGH_RISK).json()
    assert high["churn_probability"] > low["churn_probability"]


@pytest.mark.skipif(not MODEL_PRESENT, reason="model files not present in this checkout")
def test_predict_batch_length_matches():
    r = client.post("/predict-batch", json={"customers": [SAMPLE, HIGH_RISK, SAMPLE]})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 3


def test_predict_invalid_input_422_or_503():
    # Without a model, Pydantic validation still runs first: bad enum -> 422.
    bad = {**SAMPLE, "Contract": "Five year"}
    assert client.post("/predict", json=bad).status_code == 422
    missing = {k: v for k, v in SAMPLE.items() if k != "tenure"}
    assert client.post("/predict", json=missing).status_code == 422
    assert client.post("/predict-batch", json={"customers": []}).status_code == 422


def test_predict_without_model_is_503_not_invented():
    if MODEL_PRESENT:
        pytest.skip("model present — 503 path not exercised here")
    assert client.post("/predict", json=SAMPLE).status_code == 503


@pytest.mark.skipif(not MODEL_PRESENT, reason="model files not present in this checkout")
def test_api_prediction_matches_direct_model_call():
    """Same input via API and via the loaded model object must agree exactly."""
    import pandas as pd

    api = client.post("/predict", json=SAMPLE).json()["churn_probability"]
    direct = round(float(app_module._model.predict_proba(pd.DataFrame([SAMPLE]))[0][1]), 4)
    assert api == direct


def test_customer_crud_and_dashboard_sqlite():
    payload = {"name": "Demo Customer", "email": "demo@example.com", "company": "Demo Co", **SAMPLE}
    r = client.post("/api/customers", json=payload)
    assert r.status_code == 201
    cid = r.json()["id"]
    assert client.get("/api/customers").json()["count"] >= 1
    d = client.get("/api/dashboard").json()
    assert d["total_customers"] >= 1
    assert d["risk_distribution"]["unscored"] >= 1
    # Scoring a stored customer: 503 without model, real prediction with it.
    r = client.post(f"/api/customers/{cid}/predict")
    assert r.status_code in (200, 503)
    assert client.post("/api/customers/999999/predict").status_code == 404


def test_csv_upload_validates_per_row():
    header = "name,email,company,tenure,MonthlyCharges,TotalCharges,SeniorCitizen,gender,Partner,Dependents,PhoneService,MultipleLines,InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,Contract,PaperlessBilling,PaymentMethod\n"
    good = "Alice,a@example.com,Demo,1,29.85,29.85,0,Female,Yes,No,No,No phone service,DSL,No,Yes,No,No,No,No,Month-to-month,Yes,Electronic check\n"
    bad = "Bob,b@example.com,Demo,1,29.85,29.85,0,Female,Yes,No,No,No phone service,DSL,No,Yes,No,No,No,No,Five year,Yes,Electronic check\n"
    files = {"file": ("customers.csv", io.BytesIO((header + good + bad).encode()), "text/csv")}
    r = client.post("/api/upload", files=files)
    assert r.status_code == 201
    body = r.json()
    assert body["imported"] == 1
    assert len(body["errors"]) == 1 and body["errors"][0]["row"] == 3
    bad_ext = {"file": ("x.txt", io.BytesIO(b"hi"), "text/plain")}
    assert client.post("/api/upload", files=bad_ext).status_code == 400
