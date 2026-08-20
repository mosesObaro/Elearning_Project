# E-Learning Insight Analysis — Student Early-Warning System

A data-driven system that uses machine learning to predict which students are **at risk of
failing or withdrawing**, early enough for staff to intervene. Built on the
[OULAD](https://analyse.kmi.open.ac.uk/open_dataset) (Open University Learning Analytics Dataset).

## What it does

Using **only the first 30 days** of each course (engagement clickstream, early assessments,
registration behaviour, and demographics), the model produces a **risk score** and a
**flag** for every student, plus a **SHAP explanation** of *why* each student was flagged.

| Aspect | Choice |
|---|---|
| Target | Binary `at_risk` = 1 if `final_result` ∈ {Fail, Withdrawn}; also a 4-class variant (Pass/Fail/Withdrawn/Distinction) |
| Horizon | Early warning — data observable by **course day 30** only (day 20/40/60/90 also explored) |
| Split | Time-based: train 2013B/2013J/2014B → test **2014J** (future cohort) |
| Models | **Binary**: tuned LightGBM (selected after benchmarking 6 algorithms in notebook 06). **4-class**: Random Forest (significantly best on multi-class; see Model selection below) |
| Trust | SHAP per-student explanations + demographic fairness audit |

### Headline results (held-out 2014J cohort, 11,260 students)

| Experiment | Model | Key metric |
|---|---|---|
| Binary, **day-30** | LightGBM | ROC-AUC 0.837 · PR-AUC 0.869 · **84% recall** @70% precision |
| Binary, **day-90** | LightGBM | ROC-AUC **0.902** · PR-AUC 0.923 · **93% recall** @70% precision |
| Day-90 vs day-30 | paired bootstrap | ΔROC-AUC +0.065, 95% CI [0.060, 0.070] — **significant** |
| Tuning (day-30) | LightGBM | 0.836 → **0.838** ROC-AUC, +0.002 CI [0.0004, 0.0036] — significant |
| **4-class** (day-30) | **Random Forest** | macro-F1 0.520 · macro OvR ROC-AUC 0.803; Withdrawn best (F1 0.714, precision 0.909) |
| **Horizon sweep** 20/40/60 | binary (LightGBM) | ROC-AUC 0.804 / 0.854 / 0.878 · recall@70% prec 77% / 87% / 90% |
| **Horizon sweep** 20/40/60 | 4-class (Random Forest) | macro-F1 0.471 / 0.548 / 0.586 · balanced acc 0.471 / 0.556 / 0.598 |
| **Model comparison** 20/40/60 | 6 algorithms, both tasks | Ensembles statistically tied on binary; **Random Forest significantly best on multi-class** |

### Model selection

Notebook 06 benchmarks six algorithms (majority baseline, Logistic Regression, Decision Tree,
Random Forest, XGBoost, LightGBM) across three horizons and both task framings, with paired
bootstrap significance tests:

* **Binary** — Random Forest is significantly best at day 20; by day 40–60 Random Forest,
  XGBoost and LightGBM are **statistically indistinguishable**. XGBoost and LightGBM never differ
  significantly. Logistic Regression trails the best ensemble by only 0.004–0.008 ROC-AUC, so the
  problem is close to linearly separable and a fully transparent model remains viable.
* **Multi-class** — **Random Forest is significantly the best** (vs LightGBM at all three
  horizons; vs XGBoost at day 40 and 60), and ~2.5× cheaper to train. Notebooks 04 and 05
  therefore use Random Forest for the four-class model.
* Hyper-parameters tuned for the binary task (notebook 03) **degrade** multi-class performance,
  so they are deliberately not transferred.

The day-90 model is more accurate but flags students with **~60 fewer days** of intervention
lead time — the core early-warning trade-off, quantified in notebook 02.

## Project layout

```
e-learning/
├── OULAD/                       # raw dataset (7 CSVs; studentVle.csv not tracked, see below)
├── architecture/                # system architecture diagram (.drawio source + .png/.svg)
├── src/
│   ├── features.py             # feature pipeline, horizon = a parameter (memory-safe)
│   └── modeling.py             # shared split / preprocessing / bootstrap-CI helpers
├── build_01_baseline.py …      # one builder script per notebook (regenerate on demand)
├── 01_baseline.ipynb           # binary day-30: EDA → models → eval → SHAP → fairness
├── 02_horizon.ipynb            # day-30 vs day-90, bootstrap CIs + paired significance test
├── 03_tuning.ipynb             # LightGBM tuning, time-aware GroupKFold CV
├── 04_multiclass.ipynb         # 4-class outcome model, reuses tuned params
├── 05_horizon_sweep.ipynb      # binary + 4-class swept over day 20/40/60 (30/90 as context)
├── 06_model_comparison.ipynb   # 6 algorithms × day 20/40/60 × both tasks, with significance tests
├── best_params_day30.json      # tuned LightGBM hyperparameters, consumed by notebook 04
├── results_*.csv               # tabulated outputs from notebooks 05/06 (sweep + comparison)
├── features_day*.parquet       # cached feature tables — NOT tracked, regenerate via src/features.py
├── model_*.joblib              # saved models — NOT tracked (283MB RF exceeds GitHub's limit anyway);
│                                # regenerate by running notebooks 01/03/04 in order
├── dashboard/                  # separate repo — static prototype dashboard, deployed to Netlify
├── requirements.txt
└── README.md
```

Each notebook is self-contained and maps to a dissertation section. Regenerate any notebook
with its `build_*.py` script, then execute with `jupyter nbconvert --execute`.

**Not in this repo, and why:** `features_day*.parquet` and `model_*.joblib` are build outputs —
regenerate them by running the notebooks (see below) rather than committing binaries that go
stale the moment the pipeline changes. `OULAD/studentVle.csv` (450MB+ clickstream) exceeds
GitHub's 100MB file limit; download it from the [official OULAD
page](https://analyse.kmi.open.ac.uk/open_dataset) and place it at `OULAD/studentVle.csv` — the
other 6 (small) OULAD CSVs are tracked as-is. OULAD is published for open research reuse; cite the
dataset via the link above if you build on this work.

## Setup & run

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Windows
# source .venv/bin/activate on macOS/Linux

# 1. build the feature table from the raw CSVs (streams the 450 MB clickstream file)
.venv/Scripts/python src/features.py OULAD

# 1b. (optional) build the longer-horizon table for notebook 02
.venv/Scripts/python src/features.py OULAD 90

# 2. open the analysis notebooks (kernel: "Python (e-learning)")
.venv/Scripts/python -m jupyter lab 01_baseline.ipynb
```

Run the notebooks in order `01 → 02 → 03 → 04` (03 writes the tuned params that 04 reads).
To re-run one headless:

```bash
.venv/Scripts/python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=elearning 01_baseline.ipynb
```

## Scoring new students

```python
import joblib, pandas as pd

# binary at-risk score (tuned LightGBM; selected model — see notebook 06)
art = joblib.load("model_tuned_day30.joblib")
scores = art["model"].predict_proba(new_df[art["features"]])[:, 1]
flags  = (scores >= 0.385).astype(int)   # operating point: ~70% precision, ~84% recall (notebook 03)

# 4-class outcome (Random Forest — Pass / Fail / Withdrawn / Distinction)
mc = joblib.load("model_multiclass_day30.joblib")
proba = mc["model"].predict_proba(new_df[mc["features"]])
predicted = pd.Series(mc["classes"])[proba.argmax(axis=1)].values
```

`new_df` must contain the same columns as `art["features"]` / `mc["features"]` — i.e. run
`src/features.py` over the new students' raw data at the same `cutoff_day` (30) first.

## Dashboard

`dashboard/` is a separate repo (own git history, deployed independently to Netlify) — a static
prototype advisor dashboard driven by a JSON snapshot exported from the two selected models
(`dashboard/backend/export_dashboard_data.py`). See its own README for details.

## Next steps

1. Isotonic **calibration** for surfaced probabilities.
2. Two-stage design: day-30 screen + day-90 re-score, trading the day-90 model's higher accuracy
   against its ~60-fewer-days intervention lead time (quantified in notebook 02).
3. Intervention **feedback loop** — capture whether flagged students who received an intervention
   actually improved, to validate real-world impact beyond offline metrics.
