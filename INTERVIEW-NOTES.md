# INTERVIEW-NOTES — ChurnGuard ML Platform

What Shruti must be able to explain about this project in a Galaxy (or any) AI/ML interview. Read this before the interview; every claim below is true of the deployed code — do not claim anything beyond it.

## 1. The one-line pitch

"ChurnGuard ML Platform predicts which telecom customers will churn, so a retention team can act before they leave. It is a real GradientBoosting model served by FastAPI with a SQLite store and a live web UI, deployed as one free Render service."

## 2. Dataset

- **IBM Telco Customer Churn** — 7,043 rows × 21 columns, public dataset from IBM.
- Target: `Churn` (Yes/No). Churn rate **26.54%** — imbalanced, which is why recall matters.
- `TotalCharges` had **11 blank values** (new customers, tenure 0) — coerced to NaN and median-imputed inside the pipeline, not dropped, not filled with 0.
- Demo names/emails are synthetic labels; the public dataset has no names or emails.

## 3. Model choice — and the comparison (know this table)

| Metric | GradientBoosting (chosen) | RandomForest |
|---|---|---|
| Accuracy | 0.8062 | 0.7615 |
| Precision | 0.6735 | 0.5436 |
| Recall | 0.5241 | 0.6337 |
| F1 | 0.5895 | 0.5852 |
| ROC-AUC | 0.8433 | 0.8201 |

- Both models were trained on the **same held-out test split** (train 5,634 / test 1,409, stratified, `random_state=42`) and the **better F1 won**. GradientBoosting won on F1 by a hair (0.5895 vs 0.5852) even though RandomForest had better recall.
- **Why F1, not accuracy?** Accuracy is misleading on imbalanced data (a model that always says "no churn" would score ~73%). F1 balances precision and recall.
- **Preprocessing is inside the pipeline** (`ColumnTransformer`: median imputation for numerics, one-hot encoding for categoricals) — fitted on train only, so nothing from the test set leaks in. The saved `.joblib` is the whole pipeline, so serving needs no separate preprocessing code.
- If asked "why not XGBoost / LightGBM / a neural net?": tabular data of this size (7k rows, 19 features) is exactly where gradient boosting shines; a neural net would add complexity for no measured gain, and no gain was measured — say that, don't invent one.

## 4. The honest limits — say these before the interviewer finds them

- **Recall 0.5241:** about half of real churners are missed. This is a prioritisation tool, not a guarantee.
- **Precision 0.6735:** roughly a third of high-risk flags are false alarms.
- **Transfer:** trained on telecom customers; probabilities transfer to other customer bases only approximately.
- **Top factors are NOT SHAP:** they are a heuristic (global feature importance × how far this customer deviates from the non-churn mean). Say "heuristic explanation, not Shapley values" — interviewers respect that honesty.
- **What would improve recall?** Threshold tuning (lower the 0.65 high-risk cut), class weighting / resampling, or more features (usage behaviour over time). These are ideas, not things already done — label them as next steps.

## 5. FastAPI serving

- The model is loaded **once at boot** (`joblib.load`), not per request.
- `POST /predict` validates with **Pydantic** (19 fields, enums for contract/payment/Internet service, ranges for tenure/charges) — invalid input returns **422**; if the model file is missing it returns **503, never a fake score**.
- `POST /predict-batch` scores up to 500 customers in one call.
- `/model-info` reads `metrics.json` at runtime, so the numbers shown always come from the model file actually deployed.
- A test (`test_api_prediction_matches_direct_model_call`) checks that the API returns **exactly** the same probability as calling the loaded model directly — in the original project this was verified live (0.7115 for the high-risk profile, exact match).

## 6. SQLite vs MongoDB trade-off (the key design decision of this variant)

- **Original ChurnGuard:** MongoDB (Atlas) + Express + React — three services, needs an Atlas sign-in, which blocked deployment.
- **This variant:** SQLite + FastAPI-only + static page — one process, one free Render service, zero external accounts.
- **What you gain:** deployability, simplicity, ₹0 cost, no network dependency for the database.
- **What you lose:** (a) **no auth** in this variant — the original had JWT login with roles; this one is demo-data only, never put real customer data in it. (b) **Ephemeral storage** — Render free has no persistent disk, so customers/predictions reset on redeploy/restart; the model is unaffected because it is a committed file. (c) SQLite is single-writer — fine for a demo, not for concurrent production writes.
- **If asked "when would you go back to MongoDB/Postgres?"**: when you need multiple users with auth, concurrent writes, or durable data across deploys — i.e. exactly what the original project already implements.

## 7. Deployment

- One Render **free** web service, `render.yaml` declares build (`pip install -r requirements.txt`) and start (`uvicorn app:app --host 0.0.0.0 --port $PORT`), health check `/health`.
- Render free **sleeps after inactivity** — first load is slow; say so if the demo lags.
- The model files (`churn_model.joblib` 144 KB, `metrics.json`, `reference_stats.json`) are committed in `model/` — small enough for GitHub web upload.

## 8. Files you should be able to walk through

- `app.py` — model loading, Pydantic schemas, SQLite tables, all endpoints, CSV upload.
- `train.py` — download → split → train both models → pick better F1 → save model + metrics + reference stats.
- `static/index.html` — the UI: predict form, metrics table, CSV upload, dashboard, customer list.
- `tests/test_app.py` — health, validation (422), 503-without-model, SQLite CRUD, per-row CSV errors, API-vs-model exact match.

## 9. Galaxy JD mapping (say this if asked "why this project for this role?")

Python ✓ · scikit-learn ✓ · predictive modelling ✓ · FastAPI model serving ✓ · model evaluation (accuracy/precision/recall/F1/ROC-AUC + honest limits) ✓ · SQL (SQLite) ✓ · model deployment on Render + Git/CI-ready structure ✓. LLMs / LangChain / agents are **not** in this project — the other two Galaxy projects cover those; do not claim them here.
