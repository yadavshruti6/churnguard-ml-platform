# DEPLOY-BRIEF — ChurnGuard ML Platform (for the browser agent)

Execute exactly these steps. Do **not** claim a live URL until the live-test checklist at the end passes.

## 0. What you are deploying

- **Project:** `churnguard-ml-platform` — single-service FastAPI + scikit-learn + SQLite app.
- **Source tree (local, ready to upload):** `~/workspace/galaxy-ai-ml-projects/churnguard-ml-platform/`
- **Base / original repo:** https://github.com/yadavshruti6/ChurnGuard (MIT, Shruti's own repo) — used ONLY as the source of the 3 model files. Do not modify the original repo.
- **MongoDB Atlas situation (honest):** NOT needed. This variant uses SQLite (`data/churnguard.db`, created automatically). No Atlas sign-in, no external database, no API key. The only cost is Render free tier — ₹0.

## 1. Create the GitHub repo

- **Name:** `churnguard-ml-platform`
- **Visibility:** Public
- **Description:** `Customer churn prediction platform — real GradientBoosting model (IBM Telco, 7,043 rows) served by FastAPI with a SQLite store and a live single-page UI. One Render free service, no external DB or keys.`
- **Topics:** `machine-learning` `fastapi` `scikit-learn` `churn-prediction` `python` `sqlite` `render` `ml-deployment`
- **Do NOT** initialise with a README / .gitignore / license (the tree already contains them — initialise empty, or replace the generated ones with the uploaded files).

## 2. Upload the tree via GitHub web UI (batches of ≤ 18 files)

Total files to upload: **22** (listed below, 2 batches). Upload in this order so the model files land before the first test run.

### Batch 1 — app + config (11 files)
1. `app.py`
2. `train.py`
3. `seed.py`
4. `requirements.txt`
5. `render.yaml`
6. `.env.example`
7. `.gitignore`
8. `LICENSE`
9. `README.md`
10. `DEPLOY-BRIEF.md`
11. `INTERVIEW-NOTES.md`

### Batch 2 — UI, data, tests, docs, model files (11 files)
12. `TEST-REPORT.md`
13. `static/index.html`
14. `data/sample_customers.csv`
15. `data/.gitkeep`
16. `model/README.md`
17. `tests/test_app.py`
18. `docs/EVALUATION.md`
19. `docs/demo-video-script.md`
20. `model/churn_model.joblib` — **from the original repo** (see §3; 144 KB)
21. `model/metrics.json` — **from the original repo** (see §3)
22. `model/reference_stats.json` — **from the original repo** (see §3)

> Note: that is 22 files if the 3 model files are counted; the tree on disk has 19 files + the 3 model files = 22. If the web UI rejects a batch, split Batch 2 into two halves (12–17, then 18–22). Do **not** upload `.venv/`, `__pycache__/`, `*.db` or `.env` — none are in the tree.

## 3. Add the 3 model files (REQUIRED — predictions will 503 without them)

- Go to https://github.com/yadavshruti6/ChurnGuard → folder `ml-service/model/` → download these 3 files:
  - `churn_model.joblib` (~144 KB)
  - `metrics.json` (~1.1 KB) — must contain accuracy 0.8062, precision 0.6735, recall 0.5241, F1 0.5895, ROC-AUC 0.8433
  - `reference_stats.json` (~4.8 KB)
- Upload them into the new repo under `model/` (same filenames).
- **Do NOT re-type or edit metrics.json.** If its numbers differ from the README table, STOP and report the discrepancy — do not "fix" the README to match a different file.
- Alternative if the download fails: clone the original repo locally, run `python train.py` from this project's root (it downloads the IBM CSV and retrains; the winner should again be GradientBoosting — if it is not, report the new measured metrics and update the README table to the new `metrics.json` values only).

## 4. Render service setup

- Render dashboard → **New + → Web Service** → **Build and deploy from a Git repository** → select `yadavshruti6/churnguard-ml-platform`.
- **Name:** `churnguard-ml-platform`
- **Region:** Singapore (closest to India) — or Frankfurt if Singapore is unavailable.
- **Branch:** `main`
- **Runtime:** Python 3
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
- **Plan:** **Free** (verify $0 before creating — do not select any paid plan, disk, or database).
- **Environment variables:** `DATABASE_PATH` = `data/churnguard.db` ; `PYTHON_VERSION` = `3.12.0`
  - (`render.yaml` in the repo already declares all of this — if Render offers "deploy from render.yaml / Blueprint", use that instead and verify the same values.)
- **Health Check Path:** `/health`
- Deploy and wait for "Live". Render free cold start can take 1–3 minutes on first load — that is normal.

## 5. Live-test checklist (all must pass before reporting the URL as live)

Run from a terminal / curl, replacing `https://<your-render-url>`:

1. `curl https://<url>/health` → `{"status":"ok","model_loaded":true,...}` — if `model_loaded` is false, the model files are missing; stop and fix §3.
2. `curl https://<url>/model-info` → `model_name: "GradientBoostingClassifier"`, accuracy 0.8062, recall 0.5241, n_samples 7043, test_size 1409.
3. `curl -X POST https://<url>/predict -H "Content-Type: application/json" -d '{"tenure":1,"MonthlyCharges":29.85,"TotalCharges":29.85,"SeniorCitizen":0,"gender":"Female","Partner":"Yes","Dependents":"No","PhoneService":"No","MultipleLines":"No phone service","InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check"}'` → 200, `0.0 <= churn_probability <= 1.0`, `risk_level` in low/medium/high.
4. Same payload with `"Contract":"Five year"` → **422** (validation works live).
5. Open `https://<url>/` in a browser → UI loads, model-metrics table shows the 5 measured metrics, "Fill sample customer" → Predict shows a probability + risk pill.
6. In the UI, download the sample CSV, upload it → message says `Imported 5, predicted 5, errors: 0`; dashboard cards update (Total customers 5, Top-risk table populated).
7. `curl https://<url>/api/dashboard` → `total_customers` 5 (or more if re-seeded).
8. Record the exact live URL and the time each check passed. **Do not report the URL as "live" if any check fails.**

## 6. After deployment

- Update `TEST-REPORT.md` in the repo with the live-test results (URL, date/time, pass/fail per check).
- Do **not** add a live URL to the README until the checklist above passes.
- Known live limits to tell Shruti: Render free sleeps after inactivity (slow first load); SQLite data resets on redeploy/restart; no login/auth — demo data only.
