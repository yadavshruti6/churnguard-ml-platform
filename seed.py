"""Seed demo customers into the SQLite database (manual only, never auto-runs).
Usage:  python seed.py [--count N]
Reads data/sample_customers.csv, inserts the rows, and scores them if the
model files are present. Safe to re-run only after deleting data/churnguard.db
first — re-running otherwise adds duplicate customers.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as app_module  # noqa: E402
from app import CustomerFeatures, CustomerIn, _store_prediction, get_db, predict_one  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=5)
    args = ap.parse_args()
    path = Path(__file__).resolve().parent / "data" / "sample_customers.csv"
    conn = get_db()
    n = scored = 0
    with path.open(newline="") as f:
        for raw in list(csv.DictReader(f))[: args.count]:
            payload = CustomerIn(
                name=raw["name"], email=raw["email"], company=raw.get("company", ""),
                tenure=int(raw["tenure"]), MonthlyCharges=float(raw["MonthlyCharges"]),
                TotalCharges=float(raw["TotalCharges"]), SeniorCitizen=int(raw["SeniorCitizen"]),
                gender=raw["gender"], Partner=raw["Partner"], Dependents=raw["Dependents"],
                PhoneService=raw["PhoneService"], MultipleLines=raw["MultipleLines"],
                InternetService=raw["InternetService"], OnlineSecurity=raw["OnlineSecurity"],
                OnlineBackup=raw["OnlineBackup"], DeviceProtection=raw["DeviceProtection"],
                TechSupport=raw["TechSupport"], StreamingTV=raw["StreamingTV"],
                StreamingMovies=raw["StreamingMovies"], Contract=raw["Contract"],
                PaperlessBilling=raw["PaperlessBilling"], PaymentMethod=raw["PaymentMethod"])
            feats = payload.model_dump()
            cur = conn.execute(
                """INSERT INTO customers (name, email, company, tenure, monthly_charges,
                total_charges, senior_citizen, gender, partner, dependents, phone_service,
                multiple_lines, internet_service, online_security, online_backup,
                device_protection, tech_support, streaming_tv, streaming_movies, contract,
                paperless_billing, payment_method, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,datetime('now'))""",
                (feats["name"], feats["email"], feats["company"], feats["tenure"],
                 feats["MonthlyCharges"], feats["TotalCharges"], feats["SeniorCitizen"],
                 feats["gender"], feats["Partner"], feats["Dependents"], feats["PhoneService"],
                 feats["MultipleLines"], feats["InternetService"], feats["OnlineSecurity"],
                 feats["OnlineBackup"], feats["DeviceProtection"], feats["TechSupport"],
                 feats["StreamingTV"], feats["StreamingMovies"], feats["Contract"],
                 feats["PaperlessBilling"], feats["PaymentMethod"]))
            conn.commit()
            n += 1
            if app_module._model is not None:
                pred = predict_one(CustomerFeatures(**{k: feats[k] for k in CustomerFeatures.model_fields}))
                _store_prediction(conn, cur.lastrowid, pred)
                scored += 1
    conn.close()
    print(f"seeded {n} customers, scored {scored} (model_loaded={app_module._model is not None})")


if __name__ == "__main__":
    main()
