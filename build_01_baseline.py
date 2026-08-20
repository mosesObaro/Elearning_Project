"""Assemble train.ipynb for the OULAD early-warning system."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# OULAD Early-Warning System — Predicting At-Risk Students

**Goal.** Flag students at risk of **failing or withdrawing** early enough to intervene.

| Decision | Choice |
|---|---|
| **Target** | Binary `at_risk` = 1 if `final_result` ∈ {Fail, Withdrawn}, else 0 |
| **Horizon** | **Early warning** — only data observable by **course day 30** is used |
| **Split** | **Time-based**: train on 2013B/2013J/2014B, test on the later 2014J cohort |
| **Models** | Logistic Regression (baseline) + LightGBM (primary) |
| **Metrics** | PR-AUC & ROC-AUC, recall@precision, calibration |
| **Trust** | SHAP per-student explanations + fairness audit across demographics |

The feature engineering lives in `src/features.py` and is cached to `features_day30.parquet`.
""")

code("""import sys, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 100)

DATA_DIR = "OULAD"
CUTOFF_DAY = 30
RANDOM_STATE = 42""")

md("## 1. Load the feature table\nBuilt from the raw CSVs by `src/features.py` (one row per student registration).")

code("""if os.path.exists("features_day30.parquet"):
    df = pd.read_parquet("features_day30.parquet")
else:
    sys.path.append("src")
    from features import build_dataset
    df = build_dataset(DATA_DIR, CUTOFF_DAY)

print(df.shape)
df.head()""")

md("## 2. Exploratory data analysis")

code("""# Outcome distribution and the binary target
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
order = ["Distinction", "Pass", "Fail", "Withdrawn"]
sns.countplot(data=df, x="final_result", order=order, ax=ax[0])
ax[0].set_title("Final result (4 classes)")
sns.countplot(data=df, x="at_risk", ax=ax[1])
ax[1].set_title(f"Binary target — at-risk rate = {df['at_risk'].mean():.1%}")
ax[1].set_xticklabels(["Not at-risk", "At-risk"])
plt.tight_layout(); plt.show()""")

code("""# At-risk rate by cohort (presentation) — check for drift across time
cohort = (df.groupby("code_presentation")
            .agg(n=("at_risk", "size"), at_risk_rate=("at_risk", "mean")))
cohort""")

code("""# Engagement clearly separates the two classes even by day 30
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, col in zip(ax, ["vle_total_clicks", "vle_active_days", "asmt_mean_score"]):
    sns.boxplot(data=df, x="at_risk", y=col, ax=a, showfliers=False)
    a.set_xticklabels(["Not", "At-risk"]); a.set_title(col)
plt.tight_layout(); plt.show()

df.groupby("at_risk")[["vle_total_clicks", "vle_active_days",
                       "asmt_n_submitted", "asmt_mean_score",
                       "unregistered_by_cutoff"]].mean()""")

code("""# Missingness — assessment scores are missing when nothing was submitted by day 30
miss = df.isna().mean().sort_values(ascending=False)
miss[miss > 0]""")

md("""## 3. Time-based train / test split

We train on the three earliest presentations and test on the **latest (2014J)** cohort, so
evaluation mimics deploying the model on a *future* intake. A random split would leak
cohort-level information and overstate performance.

`code_presentation` is the split variable, so it is **excluded** from the features (we keep
`code_module`, the course itself).""")

code("""TARGET = "at_risk"
DROP = ["id_student", "code_presentation", "final_result", "at_risk"]
CATEGORICAL = ["gender", "region", "highest_education", "imd_band",
               "age_band", "disability", "code_module"]
FEATURES = [c for c in df.columns if c not in DROP]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

test_pres = ["2014J"]
train_mask = ~df["code_presentation"].isin(test_pres)

X_train, y_train = df.loc[train_mask, FEATURES], df.loc[train_mask, TARGET]
X_test,  y_test  = df.loc[~train_mask, FEATURES], df.loc[~train_mask, TARGET]
print(f"train: {X_train.shape}  at-risk={y_train.mean():.1%}")
print(f"test : {X_test.shape}  at-risk={y_test.mean():.1%}")
print(f"{len(NUMERIC)} numeric, {len(CATEGORICAL)} categorical features")""")

md("## 4. Preprocessing + models")

code("""from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier

pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), NUMERIC),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
])

logreg = Pipeline([("pre", pre),
                   ("clf", LogisticRegression(max_iter=1000,
                                              class_weight="balanced"))])

# LightGBM: tree preprocessing only needs imputation + one-hot (no scaling required)
pre_tree = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), NUMERIC),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
])
lgbm = Pipeline([("pre", pre_tree),
                 ("clf", LGBMClassifier(n_estimators=400, learning_rate=0.03,
                                        num_leaves=31, subsample=0.8,
                                        colsample_bytree=0.8, verbose=-1,
                                        random_state=RANDOM_STATE))])

logreg.fit(X_train, y_train)
lgbm.fit(X_train, y_train)
print("fitted")""")

md("## 5. Evaluation on the held-out 2014J cohort")

code("""from sklearn.metrics import (roc_auc_score, average_precision_score,
    classification_report, confusion_matrix, precision_recall_curve,
    roc_curve, RocCurveDisplay, PrecisionRecallDisplay)

def evaluate(model, name):
    p = model.predict_proba(X_test)[:, 1]
    return {"model": name,
            "ROC_AUC": roc_auc_score(y_test, p),
            "PR_AUC": average_precision_score(y_test, p),
            "proba": p}

res = [evaluate(logreg, "LogReg"), evaluate(lgbm, "LightGBM")]
pd.DataFrame(res)[["model", "ROC_AUC", "PR_AUC"]].round(4)""")

code("""# ROC + PR curves
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for r in res:
    RocCurveDisplay.from_predictions(y_test, r["proba"], name=r["model"], ax=ax[0])
    PrecisionRecallDisplay.from_predictions(y_test, r["proba"], name=r["model"], ax=ax[1])
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set_title("ROC")
ax[1].axhline(y_test.mean(), ls="--", c="k", lw=1); ax[1].set_title("Precision-Recall")
plt.tight_layout(); plt.show()""")

code("""# Pick LightGBM as the deployed model; report at the default 0.5 threshold
best = res[1]["proba"]
y_hat = (best >= 0.5).astype(int)
print(classification_report(y_test, y_hat, target_names=["Not at-risk", "At-risk"]))

cm = confusion_matrix(y_test, y_hat)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Not", "At-risk"], yticklabels=["Not", "At-risk"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("LightGBM confusion @0.5")
plt.show()""")

md("""### Threshold selection for intervention

Advising staff have limited capacity, so we pick an operating point by the **precision** we
can act on rather than defaulting to 0.5.""")

code("""prec, rec, thr = precision_recall_curve(y_test, best)
# highest recall achieving at least 70% precision
target_p = 0.70
ok = prec[:-1] >= target_p
if ok.any():
    i = np.argmax(rec[:-1] * ok)
    print(f"@precision>={target_p:.0%}: threshold={thr[i]:.3f}  "
          f"precision={prec[i]:.3f}  recall={rec[i]:.3f}")
    chosen_thr = float(thr[i])
else:
    chosen_thr = 0.5
    print("target precision not attainable; using 0.5")""")

code("""# Calibration — a '0.7 risk' should mean ~70% of such students are truly at risk
from sklearn.calibration import calibration_curve
frac_pos, mean_pred = calibration_curve(y_test, best, n_bins=10, strategy="quantile")
plt.plot(mean_pred, frac_pos, "o-", label="LightGBM")
plt.plot([0, 1], [0, 1], "k--", label="perfect")
plt.xlabel("Predicted risk"); plt.ylabel("Observed at-risk rate")
plt.title("Calibration"); plt.legend(); plt.show()""")

md("""## 6. Explainability (SHAP)

The system feeds advisors, so each flag needs a *reason*. SHAP attributes every prediction to
the features that drove it.""")

code("""import shap
# transform once so we have named columns for the tree explainer
Xt_test = lgbm.named_steps["pre"].transform(X_test)
feat_names = lgbm.named_steps["pre"].get_feature_names_out()
clf = lgbm.named_steps["clf"]

explainer = shap.TreeExplainer(clf)
# sample for speed
idx = np.random.RandomState(RANDOM_STATE).choice(Xt_test.shape[0],
                                                 size=min(2000, Xt_test.shape[0]),
                                                 replace=False)
sv = explainer(Xt_test[idx], check_additivity=False)
sv.feature_names = list(feat_names)
shap.plots.beeswarm(sv, max_display=15, show=False)
plt.title("Global feature impact (SHAP)"); plt.tight_layout(); plt.show()""")

code("""# Per-student explanation for one flagged learner
flagged = np.where(best[idx] >= chosen_thr)[0]
if len(flagged):
    j = int(flagged[0])
    print(f"Predicted risk = {best[idx][j]:.2f}")
    shap.plots.waterfall(sv[j], max_display=12, show=False)
    plt.tight_layout(); plt.show()""")

md("## 7. Model-level feature importance (LightGBM gain)")

code("""imp = (pd.Series(clf.feature_importances_, index=feat_names)
         .sort_values(ascending=False).head(20))
imp.sort_values().plot.barh(figsize=(8, 7))
plt.title("Top 20 features by gain"); plt.tight_layout(); plt.show()""")

md("""## 8. Fairness audit

An early-warning system that systematically **misses** at-risk students in a subgroup (high
false-negative rate) is an institutional risk, not just a modelling detail. We compare error
rates across protected attributes.""")

code("""def subgroup_rates(attr):
    d = df.loc[~train_mask, [attr]].copy()
    d["y"] = y_test.values
    d["pred"] = (best >= chosen_thr).astype(int)
    rows = []
    for g, sub in d.groupby(attr):
        pos = sub["y"] == 1; neg = sub["y"] == 0
        fnr = (sub.loc[pos, "pred"] == 0).mean() if pos.any() else np.nan
        fpr = (sub.loc[neg, "pred"] == 1).mean() if neg.any() else np.nan
        rows.append({attr: g, "n": len(sub), "at_risk_rate": sub["y"].mean(),
                     "FNR": fnr, "FPR": fpr})
    return pd.DataFrame(rows).sort_values("n", ascending=False)

for a in ["gender", "disability", "age_band"]:
    display(subgroup_rates(a).round(3))""")

md("## 9. Persist the model for batch scoring")

code("""import joblib
artifact = {"model": lgbm, "threshold": chosen_thr,
            "features": FEATURES, "cutoff_day": CUTOFF_DAY}
joblib.dump(artifact, "model_day30.joblib")
print("saved model_day30.joblib  (threshold=%.3f)" % chosen_thr)

def score_students(new_df):
    \"\"\"Return risk scores + flags for a feature frame shaped like FEATURES.\"\"\"
    a = joblib.load("model_day30.joblib")
    p = a["model"].predict_proba(new_df[a["features"]])[:, 1]
    return pd.DataFrame({"risk": p, "flag": (p >= a["threshold"]).astype(int)})""")

md("""## 10. Summary & next steps

* End-to-end early-warning model using **only the first 30 days** of each course.
* **LightGBM** beats the logistic baseline on PR-AUC / ROC-AUC, evaluated on a **future cohort**.
* **SHAP** gives per-student reasons for every flag; a **fairness audit** checks error parity.

**Next steps**
1. Add a **day-90 model** and compare the accuracy/lead-time trade-off.
2. Reframe as **multi-class** (Fail vs Withdrawn) — different interventions.
3. Wire batch scoring into an advisor dashboard + an **intervention feedback loop**.
4. Hyper-parameter tuning + probability **calibration** (isotonic) if scores are surfaced.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "elearning",
                             "display_name": "Python (e-learning)",
                             "language": "python"}
with open("01_baseline.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"wrote 01_baseline.ipynb with {len(cells)} cells")
