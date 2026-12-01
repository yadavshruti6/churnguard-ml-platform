# Evaluation — Option A vs Option B

Decision date: 1 Dec 2026. Decision: **Option A — Shruti's own ChurnGuard repo.**

## Option A — her own ChurnGuard (yadavshruti6/ChurnGuard, MIT)

- **Source:** https://github.com/yadavshruti6/ChurnGuard — Shruti's own repo, MIT licence (© 2026 Shruti Yadav). No attribution problem, no authorship question.
- **Model:** REAL, trained, measured — GradientBoosting on IBM Telco (7,043 rows), accuracy 0.8062, ROC-AUC 0.8433, recall 0.5241, F1 0.5895, with a RandomForest comparison (F1 0.5852). Metrics read from `ml-service/model/metrics.json`; the `.joblib` is 144 KB.
- **Serving:** FastAPI ML service already built (`/health`, `/model-info`, `/predict`, `/predict-batch`), Pydantic validation, 8/8 pytest passing in the original.
- **Whole project:** full-stack SaaS, 41/41 tests passing locally 29 Nov 2026, verified end-to-end (single-predict exact match 0.7115, batch exact match, CSV upload, dashboard reconciliation).
- **Weakness:** deployment blocked on a MongoDB Atlas sign-in (her step); three services (React + Express + FastAPI + MongoDB) is heavy for one free Render service.
- **Fix in this variant:** keep the real model + FastAPI, replace MongoDB with SQLite and Express/React with a static single-page UI → one Render free service, zero external sign-ins.

## Option B — an existing open-source churn project

- **Searched:** "open source scikit-learn churn prediction FastAPI MIT license GitHub" (web search, 1 Dec 2026).
- **Candidates found:** muthukamalan/customer-churn-prediction (MLOps stack: MLflow + PostgreSQL + MinIO + Prometheus/Grafana — far too heavy for Render free); aiagent2025startup-creator/customerchrunprediction (LightGBM + MLflow, licence not verified in the search result); an Orange-Telecom churn project (RandomForest, ROC-AUC 0.905, FastAPI + Streamlit, 24 pytest tests — interesting, but a different dataset/schema and its licence was not verified).
- **Why B loses:** (1) no candidate was verified as MIT/Apache-2.0/BSD with a runnable, small, FastAPI-ready trained model in the time available — verifying licence + cloning + auditing a stranger's repo would take longer than adapting Shruti's own verified project; (2) any B project would be someone else's work that Shruti must then explain as "customised", which is weaker in an interview than her own flagship project; (3) B's models would need re-verification of metrics from scratch, while A's metrics are already measured and documented; (4) B does not solve the deployment problem better than A — the heavy MLOps candidates are worse on Render free.
- **What B would have offered:** a fresh dataset/model story. Not enough to outweigh A.

## Scoring (1–5, interview value + deployability)

| Criterion | A (ChurnGuard) | B (best open-source found) |
|---|---|---|
| Real trained model, measured metrics | 5 | 3 (unverified) |
| Deployability on Render free, ₹0 | 5 (after SQLite variant) | 2 (MLflow/Postgres stacks) |
| Interview explainability (her own work) | 5 | 2 |
| Licence / attribution safety | 5 (her own MIT repo) | 3 (unverified) |
| Time to a working deployable tree | 5 | 2 |
| **Total** | **25** | **12** |

## Choice

**Option A, as `churnguard-ml-platform`.** The variant keeps the real model, the FastAPI contract and the measured metrics exactly, and changes only the deployment shape (SQLite + static UI + one service) plus a fresh `train.py` so the model can be regenerated from the public dataset. No metric was improved or re-typed; `/model-info` reads `metrics.json` at runtime.
