"""Retrain the ChurnGuard model from the public IBM Telco dataset.

Fresh training script for this variant (written for churnguard-ml-platform).
Downloads the CSV from IBM, trains RandomForest + GradientBoosting on a
held-out split, keeps the better F1, and writes:
  model/churn_model.joblib, model/metrics.json, model/reference_stats.json
Run:  python train.py
The committed model in the original ChurnGuard repo was produced the same
way on 29 Nov 2026 (GradientBoosting won, F1 0.5895); re-running here should
reproduce similar — not identical — metrics, because library versions and
the train/test split seed are the only things that can shift them. If you
re-run, update README metrics ONLY to the new measured values in metrics.json.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
BASE = Path(__file__).resolve().parent
FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "gender",
            "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]


def build(model):
    numeric = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    categorical = [f for f in FEATURES if f not in numeric]
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("preprocessor", pre), ("model", model)])


def score(model, X_test, y_test):
    p = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {"accuracy": round(float(accuracy_score(y_test, p)), 4),
            "precision": round(float(precision_score(y_test, p, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, p, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, p, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4)}


def main():
    df = pd.read_csv(DATA_URL)
    print(f"rows={len(df)} churn_rate={float((df['Churn'] == 'Yes').mean()):.4f}")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # 11 blanks -> NaN
    X, y = df[FEATURES], (df["Churn"] == "Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    candidates = {
        "RandomForestClassifier": build(RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
        "GradientBoostingClassifier": build(GradientBoostingClassifier(random_state=42)),
    }
    results, fitted = {}, {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        results[name] = score(pipe, X_test, y_test)
        print(name, results[name])
    winner = max(results, key=lambda k: results[k]["f1"])
    print("winner:", winner)
    (BASE / "model").mkdir(exist_ok=True)
    joblib.dump(fitted[winner], BASE / "model" / "churn_model.joblib")
    metrics = {"model_name": winner,
               "trained_on": "IBM Telco Customer Churn (public dataset, 7,043 rows)",
               "n_samples": int(len(df)), "train_size": int(len(X_train)),
               "test_size": int(len(X_test)), "features": FEATURES,
               "comparison": results, **results[winner]}
    (BASE / "model" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    # Reference stats for the heuristic top-factors explanation.
    enc = fitted[winner].named_steps["preprocessor"].transform(X_test)
    if hasattr(enc, "toarray"):
        enc = enc.toarray()
    enc = np.asarray(enc, dtype=float)
    non_churn = enc[y_test.to_numpy() == 0]
    model = fitted[winner].named_steps["model"]
    importances = getattr(model, "feature_importances_", np.zeros(enc.shape[1]))
    names = list(fitted[winner].named_steps["preprocessor"].get_feature_names_out())
    stats = {"importances": [float(v) for v in importances],
             "non_churn_mean": [float(v) for v in non_churn.mean(axis=0)],
             "non_churn_std": [float(v) for v in non_churn.std(axis=0)],
             "encoded_features": names}
    (BASE / "model" / "reference_stats.json").write_text(json.dumps(stats, indent=2))
    print("saved model/, metrics.json, reference_stats.json")


if __name__ == "__main__":
    main()
