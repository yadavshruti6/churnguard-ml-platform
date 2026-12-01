# Demo video script — ChurnGuard ML Platform (2–4 minutes)

Captions on throughout. Record the deployed Render URL in a browser; keep the
cursor slow and readable. Total target: ~3 minutes.

## 0:00–0:20 — Hook + what this is (show the homepage)

> "This is ChurnGuard ML Platform — a customer churn prediction app I built.
> It uses a real machine-learning model I trained on seven thousand telecom
> customers, served by a FastAPI backend, with all the data stored in SQLite —
> and it runs as a single free service on Render, with no external database
> and no API keys."

[On screen: homepage, header + dashboard cards.]

## 0:20–1:00 — The model, honestly (show the metrics table)

> "The model is a GradientBoosting classifier, trained on the public IBM Telco
> Customer Churn dataset — seven thousand and forty-three rows. I trained two
> models, RandomForest and GradientBoosting, on the same held-out test set, and
> picked the better F1 score. GradientBoosting won: accuracy eighty point six
> percent, ROC-AUC zero point eight four, F1 zero point five nine."

[Scroll to the Model evaluation panel; point at each metric.]

> "And I'm honest about the limit: recall is zero point five two, so about
> half of real churners are missed. This is a prioritisation tool, not a
> guarantee — and the top churn drivers are a heuristic explanation, not SHAP."

## 1:00–2:00 — Live prediction (fill the sample, predict)

> "Let me score a customer live. I'll fill in the sample customer — one month
> tenure, month-to-month contract, fibre internet, no tech support — and hit
> Predict."

[Click "Fill sample customer", then "Predict churn risk". Wait for the result.]

> "The model gives a churn probability and a risk level — low, medium or high —
> plus the top drivers behind that score. The same input scored through the
> API returns exactly the same number — I test that, so the UI can never
> disagree with the model."

[Show the result card: probability, risk pill, top factors.]

## 2:00–2:45 — Batch CSV upload + dashboard (show the workflow)

> "For a whole customer base, I upload a CSV. Invalid rows are reported per
> row, and the valid rows still import and get scored automatically."

[Download the sample CSV, then upload it; show "Imported 5, predicted 5, errors: 0".]

> "The dashboard updates from the stored data: total customers, average churn
> risk, revenue at risk — that's the monthly charges of the high-risk
> customers added up — and the highest-risk customers to act on first."

[Show the dashboard cards and top-risk table updating.]

## 2:45–3:10 — Architecture in one breath (show /model-info or the README)

> "Under the hood it's one Python service: FastAPI serves the scikit-learn
> model, SQLite stores customers and predictions, and the UI is a single
> static page. I chose SQLite over MongoDB deliberately for this deployment —
> it removes the external database entirely, so the whole thing runs on
> Render's free tier. The trade-off is that stored data resets on redeploy,
> and there's no login in this demo variant — so it's demo data only."

[Optional: open `https://<url>/model-info` in a tab to show the raw JSON.]

## 3:10–3:20 — Close

> "ChurnGuard ML Platform — a real trained model, honest metrics, and a
> deployment that costs nothing to run. Thanks for watching."

[End on the dashboard.]

---

## Recording checklist

- [ ] Use the live Render URL (not localhost) — confirm `/health` says `model_loaded: true` first.
- [ ] Upload the sample CSV before recording so the dashboard is populated; or record the upload live as scripted.
- [ ] Captions: enable auto-captions and check the numbers (0.8062, 0.5241, 0.8433) are captioned correctly.
- [ ] Keep it under 4 minutes; if it runs long, cut the architecture section, never the live prediction.
