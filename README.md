# E-Learning Student Early-Warning System (EWS) — Unified Monorepo

[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)]()
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)]()

A data-driven machine learning research implementation and interactive decision-support system designed to predict students **at risk of course failure or early withdrawal** at day 30 of an academic term, enabling proactive pedagogical intervention.

Built and benchmarked against the [Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open_dataset), with architectural support for cross-institutional transfer to partner university learning management systems.

---

## 1. System Architecture & Monorepo Layout

This repository consolidates the machine learning training pipeline, empirical dissertation evaluation engine, and web-based decision-support dashboard into a unified architecture:

```
Elearning_Project/
├── OULAD/                       # Core dataset definitions (6 metadata CSVs tracked; 433MB studentVle.csv gitignored)
├── data/                        # Leak-free Apache Parquet feature stores (~7.9 MB total)
│   ├── features_day20.parquet   # Day-20 early observation horizon
│   ├── features_day30.parquet   # Day-30 primary intervention window (32,593 students, 43 features)
│   ├── features_day40.parquet   # Day-40 horizon
│   ├── features_day60.parquet   # Day-60 mid-term horizon
│   └── features_day90.parquet   # Day-90 late horizon
├── models/                      # Production serialized model artifacts
│   ├── model_tuned_day30.joblib       # Calibrated LightGBM binary at-risk pipeline (threshold = 0.385)
│   └── model_multiclass_day30.joblib  # Multi-class Random Forest pipeline (Pass, Fail, Withdrawn)
├── dashboard/                   # Interactive Early Warning System Dashboard
│   ├── frontend/
│   │   └── dashboard_interactive.html # Self-contained interactive UI (Search, Risk Tiers, SHAP Explainers)
│   ├── data/                    # Exported static JSON feeds consumed by frontend
│   │   ├── cohort_overview.json
│   │   ├── model_predictions.json
│   │   ├── feature_importance.json
│   │   └── students/            # Student profiles with per-feature SHAP waterfall values
│   ├── export_dashboard_data.py # Batch scoring & SHAP generation script
│   └── run_dashboard.py         # One-click local web server with CORS support (port 8000)
├── src/                         # Core ML pipeline modules
│   ├── features.py              # Memory-safe feature engineering & leak-free feature extraction
│   └── modeling.py              # Split logic, ColumnTransformer, imblearn SMOTE pipeline, bootstrap CIs
├── scripts/
│   └── generate_chapter4_tables.py # End-to-end generator for Chapter 4 empirical tables (CSV & Markdown)
├── tests/                       # Automated regression & leakage audit test suite (Table 4.18)
│   ├── test_leakage.py          # Asserts zero administrative leakage & correlation ceilings
│   └── test_features.py         # Asserts demographic coverage and valid 3-class target construction
├── reports/
│   └── chapter4_tables/         # Generated empirical evaluation tables (Tables 4.1 – 4.12)
├── requirements.txt             # Unified Python dependencies
└── README.md                    # Project documentation
```

---

## 2. Research Methodology & Empirical Alignment

The codebase has undergone formal remediation to strictly adhere to the methodology documented in Chapters 1–4:

1. **Elimination of Target Leakage**: 
   - Removed administrative unregistration timestamps (`unregistered_by_cutoff` and `date_unregistration <= cutoff_day`), ensuring the model diagnoses genuine student disengagement rather than trivial post-hoc record updates.
   - Retained strict temporal cutoffs across all assessments, clickstreams, and registrations.
2. **Pedagogical 3-Class Target Specification**:
   - Mapped final student outcomes into **Pass** (including Distinction, 47.2%), **Fail** (21.6%), and **Withdrawn** (31.2%).
   - Preserves distinction between failure (academic difficulty requiring tutoring) and withdrawal (attrition requiring pastoral intervention).
3. **Rigorous Resampling (SMOTE)**:
   - Integrated synthetic minority oversampling via `imblearn.pipeline.Pipeline`, executed strictly **inside training folds** during 5-fold cross-validation and prior to holdout evaluation to avoid information leakage.
4. **Cross-Institutional Transferability**:
   - Engineered relative engagement features (`vle_clicks_rel_cohort` and `vle_clicks_per_active_day`) that benchmark activity against cohort medians, enabling seamless generalization when transferring models from OULAD to partner university data.

---

## 3. Quick Start & Installation

### Step 1: Environment Setup
Clone the repository and initialize the Python 3.10 virtual environment:

```bash
git clone https://github.com/mosesObaro/Elearning_Project.git
cd Elearning_Project

python3.10 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Run Verification & Leakage Tests
Verify that all data stores and pipelines are clean and leak-free (supports **Table 4.18** in Chapter 4):

```bash
pytest tests/ -v
```

### Step 3: Generate Chapter 4 Empirical Tables
Generate the full set of empirical tables (Tables 4.1 through 4.12) in both `.csv` and `.md` formats, and serialize the production models:

```bash
python scripts/generate_chapter4_tables.py
```
Generated tables are saved to `reports/chapter4_tables/`:
- **Table 4.1**: Class distribution before and after SMOTE resampling.
- **Table 4.2**: Overall model performance on the held-out test set (2014J), with and without SMOTE.
- **Table 4.3**: Effect of SMOTE on model performance (percentage-point change).
- **Table 4.4**: Five-fold stratified cross-validation results (mean ± SD).
- **Table 4.5**: Per-class performance of the selected model (Random Forest + SMOTE).
- **Table 4.6**: Confusion matrix for Random Forest on the held-out test set.
- **Table 4.7**: Demographic fairness and subgroup bias analysis across Gender, Age, Disability, and Education.
- **Table 4.8**: Temporal evaluation results across observation horizons (Days 20, 30, 40, 60, and 90).
- **Table 4.9**: Global feature importance rankings and pedagogical interpretations.
- **Table 4.10**: Multi-criteria model selection scoring matrix.
- **Table 4.11**: SHAP global feature impact analysis (mean |SHAP| values).
- **Table 4.12**: Computational benchmark across candidate models.

### Step 4: Refresh Dashboard Data & Launch
Export fresh predictions, student risk profiles, and SHAP values, then launch the local dashboard server:

```bash
# Export latest predictions and student profiles to dashboard/data/
python dashboard/export_dashboard_data.py

# Start local server with CORS support
python dashboard/run_dashboard.py
```
Open your browser and navigate to:
```
http://localhost:8000/dashboard/frontend/dashboard_interactive.html
```

---

## 4. Empirical Evaluation Summary (Held-Out 2014J Test Cohort)

- **Selected Multi-Class Model**: Random Forest with SMOTE resampling achieves balanced macro-F1 across all three outcomes, with particularly strong recall on at-risk students (`Fail` and `Withdrawn`).
- **Selected Binary Model**: Calibrated LightGBM operating at decision threshold `0.385` delivers ~84% recall at ~70% precision for proactive tutor intervention.
- **Observation Horizon Trade-Off**: Day 30 offers the optimal pedagogical window, capturing 85%+ of predictive signal while providing institutional tutors with 60+ days of intervention runway before summative module assessments.

---

## 5. License & Citation

This project is licensed under the MIT License. The underlying OULAD dataset is made available by the Open University under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.
