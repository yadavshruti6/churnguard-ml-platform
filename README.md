# ChurnGuard ML Platform

A deployment-ready, single-service customer churn prediction platform: a **real trained GradientBoosting model** (IBM Telco Customer Churn, 7,043 rows) served by **FastAPI**, with a **SQLite** database and a live interactive single-page UI — all in **one free Render web service**. No MongoDB, no external API key, no paid service.

Built by **Shruti Yadav** — B.Tech ECE, IIIT Kota (Class of 2027) · [GitHub](https://github.com/yadavshruti6) · [LinkedIn](https://www.linkedin.com/in/shruti-yadav-57108a2a3/) · shrutiyadav7861@gmail.com

> **Source:** this is a deployment-ready variant of Shruti's own original project,
> [ChurnGuard](https://github.com/yadavshruti6/ChurnGuard) (MIT, © 2026 Shruti Yadav).
> The original is a full-stack SaaS (React + Express + MongoDB + FastAPI ML service, 41/41 tests
> passing locally, 29 Nov 2026). This variant keeps its real trained model and FastAPI serving,
> and replaces MongoDB + the separate Express/React stack with SQLite + a single-page UI so it
> deploys as **one Render free service with zero external sign-ins** — the MongoDB Atlas sign-in
> that blocks the original's deployment is not needed here.
> **Original authorship is Shruti's own; nothing here claims anyone else's work.**

## What it does

- **Single-customer prediction** — fill in the 19 telco features, get a churn probability, a risk level (low < 0.35, medium 0.35–0.65, high > 0.65) and the top churn drivers.
- **Batch prediction** — `POST /predict-batch` scores up to 500 customers in one call.
- **CSV upload** — upload customers, rows are validated per row (errors reported per row, valid rows still import) and auto-scored. Sample CSV downloadable in the UI (`GET /api/sample.csv`).
- **Customer store (SQLite)** — create/list/search customers, score a stored customer, see its latest prediction.
- **Dashboard** — total customers, average churn risk, revenue at risk (Σ monthly charges of high-risk customers), risk distribution, top high-risk customers — all computed from stored data, never hardcoded.
- **Model evaluation visible in the UI** — the measured metrics table, loaded from `model/metrics.json` at runtime.
- **Honest failure mode** — if the model files are absent, `/health` reports `model_loaded: false` and `/predict` returns **503**. It never invents a score.

## Tech stack

| Layer | Technology |
|---|---|
| ML | Python 3.12, scikit-learn (GradientBoostingClassifier), pandas, joblib |
| API | FastAPI + Pydantic v2, Uvicorn |
| Storage | SQLite (Python stdlib `sqlite3`, file at `DATABASE_PATH`, default `data/churnguard.db`) |
| UI | Single static HTML/CSS/JS page (`static/index.html`, no build step, no Node) |
| Tests | pytest + FastAPI TestClient |
| Deploy | Render free web service (`render.yaml`), Python 3.12 |

## Architecture

```text
Browser (single-page UI, static/index.html)
        │  fetch() — same origin, no CORS config needed
        ▼
FastAPI app (app.py, one process)
  ├─ /predict, /predict-batch, /model-info, /health
  ├─ /api/customers, /api/customers/{id}/predict, /api/dashboard
  ├─ /api/upload (CSV), /api/sample.csv
  ├─ model/churn_model.joblib  (loaded once at boot)
  └─ SQLite data/churnguard.db (customers + predictions)
```

**What changed vs the original ChurnGuard, and why:**
1. **MongoDB → SQLite.** The original needs a MongoDB Atlas sign-in (blocked). SQLite needs no account, no network service, and Render free has no managed database — the whole app is one process. Trade-off, stated plainly: on Render free the filesystem is ephemeral, so stored customers/predictions reset on redeploy/restart. This is a demo/portfolio deployment; the model itself is unaffected.
2. **Express + React → FastAPI-only + static page.** One service instead of three, no Node build, no CORS/JWT plumbing. Trade-off: **no login/auth in this variant** (the original had JWT auth with roles). Do not put real customer data in it; demo data only.
3. **Kept identical:** the model file, `metrics.json`, `reference_stats.json`, the 19-feature API contract, the risk thresholds, the heuristic top-factors method (labelled NOT SHAP), and every measured metric.

## The ML model — real, trained, honest

- **Dataset:** IBM Telco Customer Churn — 7,043 rows × 21 columns, source: <https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv>. Churn rate 26.54%. `TotalCharges` had 11 blank values, median-imputed in the pipeline.
- **Training** (`train.py`): one-hot encoding + median imputation, then **RandomForestClassifier and GradientBoostingClassifier trained and compared on a held-out test split; the better F1 wins**. The winner is saved to `model/churn_model.joblib` with metrics in `model/metrics.json`.
- **Winner: GradientBoostingClassifier** (test set n = 1,409; train n = 5,634):

| Metric | GradientBoosting (winner) | RandomForest |
|---|---|---|
| Accuracy | **0.8062** | 0.7615 |
| Precision | **0.6735** | 0.5436 |
| Recall | **0.5241** | 0.6337 |
| F1 | **0.5895** | 0.5852 |
| ROC-AUC | **0.8433** | 0.8201 |

- **Features (19):** `tenure, MonthlyCharges, TotalCharges, SeniorCitizen, gender, Partner, Dependents, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod`.
- **Limitations (honest):** recall is 0.5241 — about half of real churners are missed, so this is a prioritisation tool, not a guarantee; precision 0.6735 means roughly a third of "high-risk" flags are false alarms. The model was trained on telecom customers, so its probabilities transfer to other customer bases only approximately. Top factors are a heuristic explanation (importance × deviation), **not SHAP values**.
- **Verified in the original (29 Nov 2026):** the same high-risk profile scored **0.7115 / high** both directly on the ML service and through the backend — exact match. Batch profiles matched exactly (0.0334 and 0.1819). Seeded demo data: 40 customers → 40 predictions, 4 high-risk, revenue at risk ₹332.65. Those numbers are from the original's integration run; re-verify them on the live deployment (see `TEST-REPORT.md` — the cross-check test in this repo, `test_api_prediction_matches_direct_model_call`, does exactly this check and must be run once the model files are in place).

## Setup (local)

### Prerequisites

- Python 3.12

### 1. Add the model files (required for predictions)

This tree ships **without** `model/churn_model.joblib`, `model/metrics.json` and `model/reference_stats.json` (see `model/README.md` for why). Add them one of two ways:

- **Option A (recommended):** copy the 3 files from the original repo, `ml-service/model/` — <https://github.com/yadavshruti6/ChurnGuard> — into `model/`.
- **Option B:** regenerate them — `python train.py` (downloads the IBM CSV, trains both models, saves the winner; takes a few minutes).

Without them the app still starts and serves the UI, `/health`, customers and the dashboard — but `/predict` returns 503 and `/model-info` returns 503. That is by design.

### 2. Install & run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # PORT=8000, DATABASE_PATH=data/churnguard.db
uvicorn app:app --host 0.0.0.0 --port 8000
# check: curl http://localhost:8000/health
#        curl http://localhost:8000/model-info
# UI:    http://localhost:8000/
```

Seed demo data (manual only, never auto-runs):

```bash
python seed.py              # inserts data/sample_customers.csv (5 rows) and scores them if the model is present
```

### 3. Test

```bash
python -m pytest -v
```

Model-dependent tests **skip** when the model files are absent; everything else runs. With the model present, all tests run including the API-vs-direct-model exact-match check. See `TEST-REPORT.md` for the honest status of local testing.

## API reference

Base URL: `/` (same origin as the UI). No auth in this variant.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | `{status, model_loaded, model_name, database: "sqlite"}` |
| GET | `/model-info` | Model name, metrics, comparison, features, thresholds, limitations. 503 without metrics file |
| POST | `/predict` | One feature object → `{churn_probability, risk_level, top_factors[], top_factors_method}`. Invalid input → 422; no model → 503 |
| POST | `/predict-batch` | `{"customers": [...]}` (1–500) → `{"predictions": [...]}` |
| POST | `/api/customers` | Create a customer (19 features + `name, email, company`). 201 |
| GET | `/api/customers` | List (`search`, `risk` filter, `limit`, `offset`) |
| POST | `/api/customers/{id}/predict` | Score a stored customer, store the prediction. 404 if missing |
| GET | `/api/dashboard` | Totals, avg risk, revenue at risk, risk distribution, top-risk customers |
| POST | `/api/upload` | Multipart CSV (`file` field) → `{imported, predicted, errors[]}`. Non-CSV → 400 |
| GET | `/api/sample.csv` | Sample CSV (5 rows) |

## Deployment

One Render **free** web service — see `DEPLOY-BRIEF.md` for the exact click-by-click steps (repo creation, file-upload batches, service setup, env vars, live-test checklist). Build: `pip install -r requirements.txt`. Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`. Health check: `/health`. No env vars are secrets; `DATABASE_PATH=data/churnguard.db` is the only one needed.

**Known deployment limits (do not hide these in an interview):** Render free sleeps after inactivity (first load is slow); the SQLite file is ephemeral (stored data resets on redeploy/restart); no auth — demo data only.

## Demo data

- The sample CSV's first two rows use the feature values documented in the original ChurnGuard test suite (first IBM Telco row, customer 7590-VHVEG, and its high-risk variant). The remaining three rows are synthetic telco-shaped demo rows. Names/emails are synthetic labels — the public dataset contains no names or emails.
- All demo customers are labelled demo data in the UI footer; the dataset is the public IBM Telco Customer Churn dataset.

## Project structure

```text
churnguard-ml-platform/
├── app.py                  # FastAPI app: model serving + SQLite API + static UI
├── train.py                # retrain RF vs GB from the IBM CSV, save model + metrics
├── seed.py                 # manual demo-data seed (5 sample customers)
├── requirements.txt        # pinned deps (same pins as the original ml-service)
├── render.yaml             # Render free web service definition
├── .env.example            # PORT, DATABASE_PATH (no secrets needed)
├── static/index.html       # single-page UI (predict, CSV upload, dashboard, metrics)
├── data/sample_customers.csv
├── model/                  # ADD churn_model.joblib + metrics.json + reference_stats.json here
├── tests/test_app.py       # pytest: health, validation, SQLite, CSV, model checks
├── README.md               # this file
├── DEPLOY-BRIEF.md         # exact steps for the deploying (browser) agent
├── INTERVIEW-NOTES.md      # what Shruti must be able to explain
├── TEST-REPORT.md          # what was / was not tested locally, honestly
└── docs/
    ├── EVALUATION.md       # option A vs B comparison and the choice
    └── demo-video-script.md
```

## License

MIT — © 2026 Shruti Yadav. See `LICENSE`. Original source: <https://github.com/yadavshruti6/ChurnGuard> (MIT).
