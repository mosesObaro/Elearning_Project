# E-Learning Early-Warning Dashboard

Static prototype dashboard for an MSc project predicting OULAD students at risk
of failing or withdrawing. Deployed as a static site — no server required.

- `frontend/dashboard_interactive.html` — the dashboard UI (Chart.js), fetches
  its data from `backend/data/*.json`.
- `backend/export_dashboard_data.py` — export script (run against the parent
  modelling project's saved models + feature tables) that generates the JSON
  in `backend/data/`. Not runnable standalone from this repo — it expects the
  full project's `features_day30.parquet`, `features_day90.parquet`,
  `model_tuned_day30.joblib`, `model_multiclass_day30.joblib`, and `OULAD/`
  data one level up.
- `backend/data/` — the generated static snapshot the dashboard reads: cohort
  aggregates, engagement stats, predictions from both models (tuned LightGBM
  binary, Random Forest 4-class), global feature importance, and a stratified
  10-student profile sample.

Models: binary at-risk classifier = tuned LightGBM; multi-class outcome
classifier (Pass/Fail/Withdrawn/Distinction) = Random Forest. Dataset: OULAD
(Open University Learning Analytics Dataset).
