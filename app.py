# ChurnGuard ML Platform — single-service FastAPI app (fresh code for this variant)
#
# Serves the REAL trained GradientBoosting churn model (IBM Telco, 7,043 rows)
# when the model files are present in ./model/ (see README / DEPLOY-BRIEF).
# If the model files are absent, /health reports model_loaded=false and
# /predict returns 503 — it never invents a score.
# Storage is SQLite (stdlib sqlite3, file at DATABASE_PATH, default
# ./data/churnguard.db). No MongoDB, no external keys, no paid services.
# No auth in this portfolio variant: demo data only, never real customer data.
"""ChurnGuard ML Platform — FastAPI + scikit-learn + SQLite, one Render service."""

import csv
import io
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "churn_model.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"
STATS_PATH = BASE_DIR / "model" / "reference_stats.json"
DATABASE_PATH = Path(os.environ.get("DATABASE_PATH", BASE_DIR / "data" / "churnguard.db"))
STATIC_DIR = BASE_DIR / "static"

TOP_FACTORS_METHOD = (
    "heuristic: global feature importance x normalised deviation from the "
    "non-churned customers' mean (test set). NOT SHAP."
)
RISK_THRESHOLDS = {"low_max": 0.35, "medium_max": 0.65}
# Measured metrics (29 Nov 2026, original ChurnGuard train run) — shown ONLY
# as the documented values in model/metrics.json; this dict is NOT used to
# serve /model-info. /model-info reads metrics.json so the numbers shown
# always come from the model file actually present.
DOCUMENTED_METRICS = {
    "accuracy": 0.8062, "precision": 0.6735, "recall": 0.5241,
    "f1": 0.5895, "roc_auc": 0.8433, "model_name": "GradientBoostingClassifier",
    "n_samples": 7043, "train_size": 5634, "test_size": 1409,
}

app = FastAPI(title="ChurnGuard ML Platform", version="2.0.0",
              description="Customer churn prediction — real GradientBoosting model, FastAPI, SQLite.")

_model = None
_metrics: dict = {}
_stats: dict = {}


def load_artifacts() -> None:
    global _model, _metrics, _stats
    if MODEL_PATH.exists():
        try:
            _model = joblib.load(MODEL_PATH)
        except Exception:
            _model = None
    if METRICS_PATH.exists():
        try:
            _metrics = json.loads(METRICS_PATH.read_text())
        except Exception:
            _metrics = {}
    if STATS_PATH.exists():
        try:
            _stats = json.loads(STATS_PATH.read_text())
        except Exception:
            _stats = {}


load_artifacts()


# ------------------------------------------------------------------ inputs
class CustomerFeatures(BaseModel):
    tenure: int = Field(ge=0, le=200)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)
    SeniorCitizen: int = Field(ge=0, le=1)
    gender: Literal["Male", "Female"]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]


class CustomerIn(CustomerFeatures):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=3, max_length=160)
    company: str = Field(default="", max_length=120)


class BatchRequest(BaseModel):
    customers: List[CustomerFeatures] = Field(min_length=1, max_length=500)


# ------------------------------------------------------------------ sqlite
def get_db() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS customers (
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, email TEXT NOT NULL,
        company TEXT DEFAULT '', tenure INTEGER NOT NULL, monthly_charges REAL NOT NULL,
        total_charges REAL NOT NULL, senior_citizen INTEGER NOT NULL, gender TEXT NOT NULL,
        partner TEXT NOT NULL, dependents TEXT NOT NULL, phone_service TEXT NOT NULL,
        multiple_lines TEXT NOT NULL, internet_service TEXT NOT NULL,
        online_security TEXT NOT NULL, online_backup TEXT NOT NULL,
        device_protection TEXT NOT NULL, tech_support TEXT NOT NULL,
        streaming_tv TEXT NOT NULL, streaming_movies TEXT NOT NULL,
        contract TEXT NOT NULL, paperless_billing TEXT NOT NULL,
        payment_method TEXT NOT NULL, created_at TEXT NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id INTEGER,
        churn_probability REAL NOT NULL, risk_level TEXT NOT NULL,
        top_factors TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL)""")
    conn.commit()
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _customer_row_to_features(row: sqlite3.Row) -> dict:
    return {
        "tenure": row["tenure"], "MonthlyCharges": row["monthly_charges"],
        "TotalCharges": row["total_charges"], "SeniorCitizen": row["senior_citizen"],
        "gender": row["gender"], "Partner": row["partner"], "Dependents": row["dependents"],
        "PhoneService": row["phone_service"], "MultipleLines": row["multiple_lines"],
        "InternetService": row["internet_service"], "OnlineSecurity": row["online_security"],
        "OnlineBackup": row["online_backup"], "DeviceProtection": row["device_protection"],
        "TechSupport": row["tech_support"], "StreamingTV": row["streaming_tv"],
        "StreamingMovies": row["streaming_movies"], "Contract": row["contract"],
        "PaperlessBilling": row["paperless_billing"], "PaymentMethod": row["payment_method"],
    }


def _customer_to_dict(row: sqlite3.Row, latest: Optional[dict] = None) -> dict:
    d = dict(row)
    d["features"] = _customer_row_to_features(row)
    if latest is not None:
        d["latest_prediction"] = latest
    return d


# ------------------------------------------------------------------ model
def risk_level(p: float) -> str:
    if p < RISK_THRESHOLDS["low_max"]:
        return "low"
    if p <= RISK_THRESHOLDS["medium_max"]:
        return "medium"
    return "high"


def top_factors(customer: CustomerFeatures, n: int = 3) -> list:
    """Heuristic drivers only (see TOP_FACTORS_METHOD). Returns [] if the
    reference stats file is absent — never fabricates an explanation."""
    if not _stats or _model is None:
        return []
    try:
        import pandas as pd

        row = pd.DataFrame([customer.model_dump()])
        encoded = _model.named_steps["preprocessor"].transform(row)
        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()
        x = np.asarray(encoded[0], dtype=float)
        importances = np.asarray(_stats["importances"], dtype=float)
        means = np.asarray(_stats["non_churn_mean"], dtype=float)
        stds = np.asarray(_stats["non_churn_std"], dtype=float)
        stds = np.where(stds < 1e-6, 1.0, stds)
        contributions = importances * np.abs(x - means) / stds
        order = np.argsort(contributions)[::-1][:n]
        raw = customer.model_dump()
        out = []
        for idx in order:
            if contributions[idx] <= 0:
                continue
            enc_name = _stats["encoded_features"][int(idx)]
            readable = enc_name.split("__", 1)[-1]
            if enc_name.startswith("cat__"):
                value = int(round(float(x[int(idx)])))
            else:
                base = readable.split("_")[0]
                value = raw.get(base, raw.get(readable))
            out.append({"feature": readable,
                        "contribution": round(float(contributions[idx]), 4),
                        "value": value})
        return out
    except Exception:
        return []


def predict_one(customer: CustomerFeatures) -> dict:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded — add model/churn_model.joblib")
    import pandas as pd

    row = pd.DataFrame([customer.model_dump()])
    proba = float(_model.predict_proba(row)[0][1])
    return {"churn_probability": round(proba, 4), "risk_level": risk_level(proba),
            "top_factors": top_factors(customer),
            "top_factors_method": TOP_FACTORS_METHOD}


def _store_prediction(conn: sqlite3.Connection, customer_id: Optional[int], pred: dict) -> None:
    conn.execute(
        "INSERT INTO predictions (customer_id, churn_probability, risk_level, top_factors, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (customer_id, pred["churn_probability"], pred["risk_level"],
         json.dumps(pred["top_factors"]), _now()))
    conn.commit()


# ------------------------------------------------------------------ routes
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None,
            "model_name": _metrics.get("model_name"),
            "database": "sqlite", "database_path": str(DATABASE_PATH)}


@app.get("/model-info")
def model_info():
    if not _metrics:
        raise HTTPException(status_code=503, detail="Metrics not available — add model/metrics.json")
    return {"model_name": _metrics.get("model_name"),
            "metrics": {k: _metrics.get(k) for k in ("accuracy", "precision", "recall", "f1", "roc_auc")},
            "trained_on": _metrics.get("trained_on"), "n_samples": _metrics.get("n_samples"),
            "train_size": _metrics.get("train_size"), "test_size": _metrics.get("test_size"),
            "features": _metrics.get("features"), "comparison": _metrics.get("comparison"),
            "risk_thresholds": RISK_THRESHOLDS, "top_factors_method": TOP_FACTORS_METHOD,
            "limitations": "Recall is 0.5241 — about half of real churners are missed. "
                           "Precision 0.6735 means roughly a third of high-risk flags are false alarms. "
                           "Trained on telecom customers; transfer to other customer bases is approximate."}


@app.post("/predict")
def predict(customer: CustomerFeatures):
    return predict_one(customer)


@app.post("/predict-batch")
def predict_batch(payload: BatchRequest):
    return {"predictions": [predict_one(c) for c in payload.customers]}


@app.post("/api/customers", status_code=201)
def create_customer(payload: CustomerIn):
    conn = get_db()
    feats = payload.model_dump()
    cur = conn.execute(
        """INSERT INTO customers (name, email, company, tenure, monthly_charges, total_charges,
        senior_citizen, gender, partner, dependents, phone_service, multiple_lines,
        internet_service, online_security, online_backup, device_protection, tech_support,
        streaming_tv, streaming_movies, contract, paperless_billing, payment_method, created_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (feats["name"], feats["email"], feats["company"], feats["tenure"],
         feats["MonthlyCharges"], feats["TotalCharges"], feats["SeniorCitizen"],
         feats["gender"], feats["Partner"], feats["Dependents"], feats["PhoneService"],
         feats["MultipleLines"], feats["InternetService"], feats["OnlineSecurity"],
         feats["OnlineBackup"], feats["DeviceProtection"], feats["TechSupport"],
         feats["StreamingTV"], feats["StreamingMovies"], feats["Contract"],
         feats["PaperlessBilling"], feats["PaymentMethod"], _now()))
    conn.commit()
    row = conn.execute("SELECT * FROM customers WHERE id=?", (cur.lastrowid,)).fetchone()
    conn.close()
    return _customer_to_dict(row)


@app.get("/api/customers")
def list_customers(risk: Optional[str] = None, search: Optional[str] = None,
                   limit: int = 50, offset: int = 0):
    conn = get_db()
    rows = conn.execute("SELECT * FROM customers ORDER BY id DESC LIMIT ? OFFSET ?",
                        (limit, offset)).fetchall()
    out = []
    for row in rows:
        latest = conn.execute(
            "SELECT churn_probability, risk_level FROM predictions WHERE customer_id=? "
            "ORDER BY id DESC LIMIT 1", (row["id"],)).fetchone()
        latest_d = dict(latest) if latest else None
        if risk and (not latest_d or latest_d["risk_level"] != risk):
            continue
        if search and search.lower() not in (row["name"] + row["email"]).lower():
            continue
        out.append(_customer_to_dict(row, latest_d))
    conn.close()
    return {"customers": out, "count": len(out)}


@app.post("/api/customers/{customer_id}/predict")
def predict_customer(customer_id: int):
    conn = get_db()
    row = conn.execute("SELECT * FROM customers WHERE id=?", (customer_id,)).fetchone()
    if row is None:
        conn.close()
        raise HTTPException(status_code=404, detail="Customer not found")
    pred = predict_one(CustomerFeatures(**_customer_row_to_features(row)))
    _store_prediction(conn, customer_id, pred)
    conn.close()
    return {**pred, "customer_id": customer_id}


@app.get("/api/dashboard")
def dashboard():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) c FROM customers").fetchone()["c"]
    preds = conn.execute(
        """SELECT p.* FROM predictions p JOIN
           (SELECT customer_id, MAX(id) m FROM predictions GROUP BY customer_id) t
           ON p.id = t.m""").fetchall()
    dist = {"low": 0, "medium": 0, "high": 0, "unscored": total - len(preds)}
    probs = []
    high_ids = []
    for p in preds:
        dist[p["risk_level"]] = dist.get(p["risk_level"], 0) + 1
        probs.append(p["churn_probability"])
        if p["risk_level"] == "high":
            high_ids.append(p["customer_id"])
    revenue = 0.0
    if high_ids:
        q = ",".join("?" * len(high_ids))
        revenue = conn.execute(
            f"SELECT COALESCE(SUM(monthly_charges),0) s FROM customers WHERE id IN ({q})",
            high_ids).fetchone()["s"]
    top = conn.execute(
        """SELECT c.id, c.name, c.email, c.monthly_charges, p.churn_probability, p.risk_level
           FROM predictions p JOIN customers c ON c.id = p.customer_id
           ORDER BY p.churn_probability DESC LIMIT 5""").fetchall()
    conn.close()
    return {"total_customers": total,
            "avg_churn_risk": round(sum(probs) / len(probs), 4) if probs else None,
            "revenue_at_risk": round(float(revenue), 2),
            "high_risk_count": dist["high"],
            "risk_distribution": dist,
            "top_risk_customers": [dict(r) for r in top]}


@app.get("/api/sample.csv")
def sample_csv():
    path = BASE_DIR / "data" / "sample_customers.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample CSV not found")
    return FileResponse(path, media_type="text/csv", filename="sample_customers.csv")


@app.post("/api/upload", status_code=201)
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted")
    text = (await file.read()).decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    required = {"name", "email", "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen",
                "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
                "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
                "PaperlessBilling", "PaymentMethod"}
    if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
        raise HTTPException(status_code=400,
                            detail=f"CSV must contain columns: {sorted(required)}")
    conn = get_db()
    imported, predicted, errors = 0, 0, []
    for i, raw in enumerate(reader, start=2):
        try:
            payload = CustomerIn(
                name=raw.get("name", "").strip(), email=raw.get("email", "").strip(),
                company=(raw.get("company") or "").strip(),
                tenure=int(raw["tenure"]), MonthlyCharges=float(raw["MonthlyCharges"]),
                TotalCharges=float(raw["TotalCharges"]),
                SeniorCitizen=int(raw["SeniorCitizen"]), gender=raw["gender"],
                Partner=raw["Partner"], Dependents=raw["Dependents"],
                PhoneService=raw["PhoneService"], MultipleLines=raw["MultipleLines"],
                InternetService=raw["InternetService"], OnlineSecurity=raw["OnlineSecurity"],
                OnlineBackup=raw["OnlineBackup"], DeviceProtection=raw["DeviceProtection"],
                TechSupport=raw["TechSupport"], StreamingTV=raw["StreamingTV"],
                StreamingMovies=raw["StreamingMovies"], Contract=raw["Contract"],
                PaperlessBilling=raw["PaperlessBilling"], PaymentMethod=raw["PaymentMethod"])
        except Exception as exc:
            errors.append({"row": i, "error": str(exc)})
            continue
        feats = payload.model_dump()
        cur = conn.execute(
            """INSERT INTO customers (name, email, company, tenure, monthly_charges,
            total_charges, senior_citizen, gender, partner, dependents, phone_service,
            multiple_lines, internet_service, online_security, online_backup,
            device_protection, tech_support, streaming_tv, streaming_movies, contract,
            paperless_billing, payment_method, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (feats["name"], feats["email"], feats["company"], feats["tenure"],
             feats["MonthlyCharges"], feats["TotalCharges"], feats["SeniorCitizen"],
             feats["gender"], feats["Partner"], feats["Dependents"], feats["PhoneService"],
             feats["MultipleLines"], feats["InternetService"], feats["OnlineSecurity"],
             feats["OnlineBackup"], feats["DeviceProtection"], feats["TechSupport"],
             feats["StreamingTV"], feats["StreamingMovies"], feats["Contract"],
             feats["PaperlessBilling"], feats["PaymentMethod"], _now()))
        conn.commit()
        imported += 1
        if _model is not None:
            try:
                pred = predict_one(CustomerFeatures(**{k: feats[k] for k in CustomerFeatures.model_fields}))
                _store_prediction(conn, cur.lastrowid, pred)
                predicted += 1
            except Exception:
                pass
    conn.close()
    return {"imported": imported, "predicted": predicted, "errors": errors,
            "ml_available": _model is not None}


# Static single-page UI (served last so API routes win)
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
