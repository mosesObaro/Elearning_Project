"""Assemble 02_horizon.ipynb — day-30 vs day-90 early-warning comparison."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# 02 — Prediction Horizon: Day-30 vs Day-90

**Research question.** Does extending the observation window from the first **30 days** to the
first **90 days** of a course produce a *statistically significant* improvement in our ability
to identify at-risk students — and if so, is it worth the **loss of intervention lead time**?

This is the classic early-warning trade-off: a longer window accumulates more behavioural
signal (higher accuracy) but leaves staff less time to act. We quantify both sides.

**Method.** Identical models and identical time-based split (train 2013B/2013J/2014B → test
2014J) are trained on each horizon's feature set. Discrimination is compared with **bootstrap
95% confidence intervals**, and the day-90 vs day-30 gap is tested with a **paired bootstrap**
on the shared test cohort (CI excluding 0 ⇒ significant at α≈0.05).
""")

code("""import sys, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid")
sys.path.append("src")
from modeling import (time_split, build_preprocessor, summarise_binary,
                      paired_bootstrap_auc_diff, KEYS, RANDOM_STATE)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from sklearn.metrics import (precision_recall_curve, roc_auc_score,
                             average_precision_score, RocCurveDisplay,
                             PrecisionRecallDisplay)""")

md("## 1. Load both horizons and align the cohort\nRows are sorted on the registration key so the two horizons refer to the *same* students in the same order — a prerequisite for the paired test.")

code("""def load_sorted(path):
    df = pd.read_parquet(path).sort_values(KEYS).reset_index(drop=True)
    return df

d30 = load_sorted("features_day30.parquet")
d90 = load_sorted("features_day90.parquet")
assert (d30[KEYS].values == d90[KEYS].values).all(), "cohorts not aligned"
print("day30:", d30.shape, "| day90:", d90.shape)""")

md("""## 2. Train identical models on each horizon

Same hyper-parameters as the baseline, so any difference is attributable to the **horizon**,
not the model. We keep the primary model (LightGBM) plus the logistic baseline.""")

code("""def fit_and_score(df):
    Xtr, Xte, ytr, yte, groups, num, cat = time_split(df, target="at_risk")
    logreg = Pipeline([("pre", build_preprocessor(num, cat, scale=True)),
                       ("clf", LogisticRegression(max_iter=1000,
                                                  class_weight="balanced"))])
    lgbm = Pipeline([("pre", build_preprocessor(num, cat, scale=False)),
                     ("clf", LGBMClassifier(n_estimators=400, learning_rate=0.03,
                                            num_leaves=31, subsample=0.8,
                                            colsample_bytree=0.8, verbose=-1,
                                            random_state=RANDOM_STATE))])
    logreg.fit(Xtr, ytr); lgbm.fit(Xtr, ytr)
    return {"LogReg": logreg.predict_proba(Xte)[:, 1],
            "LightGBM": lgbm.predict_proba(Xte)[:, 1]}, yte

scores30, y30 = fit_and_score(d30)
scores90, y90 = fit_and_score(d90)
assert (y30.values == y90.values).all()
y_test = y30
print("done")""")

md("## 3. Discrimination with 95% confidence intervals")

code("""rows = []
for h, sc in [("Day-30", scores30), ("Day-90", scores90)]:
    for name, p in sc.items():
        r = summarise_binary(y_test, p, f"{h} · {name}")
        rows.append(r)
results = pd.DataFrame(rows)[["model", "ROC_AUC", "ROC_95CI", "PR_AUC", "PR_95CI"]]
results.round(4)""")

md("""## 4. Is the day-90 gain statistically significant?

Paired bootstrap on the LightGBM scores (day-90 − day-30) on the shared 2014J test set.""")

code("""diff, lo, hi = paired_bootstrap_auc_diff(y_test, scores90["LightGBM"],
                                        scores30["LightGBM"])
print(f"ROC-AUC(day90) - ROC-AUC(day30) = {diff:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
print("=> significant" if (lo > 0 or hi < 0) else "=> NOT significant at alpha=0.05")""")

code("""# Visual comparison of the primary model across horizons
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for h, sc in [("Day-30", scores30), ("Day-90", scores90)]:
    RocCurveDisplay.from_predictions(y_test, sc["LightGBM"], name=h, ax=ax[0])
    PrecisionRecallDisplay.from_predictions(y_test, sc["LightGBM"], name=h, ax=ax[1])
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set_title("ROC — LightGBM")
ax[1].axhline(y_test.mean(), ls="--", c="k", lw=1); ax[1].set_title("PR — LightGBM")
plt.tight_layout(); plt.show()""")

md("""## 5. The lead-time trade-off, made concrete

At a fixed **70% precision** operating point, how many at-risk students does each horizon catch
(recall), and how much of the course has already elapsed when the flag is raised?""")

code("""def recall_at_precision(y, p, target=0.70):
    prec, rec, thr = precision_recall_curve(y, p)
    ok = prec[:-1] >= target
    if not ok.any():
        return np.nan, np.nan
    i = int(np.argmax(rec[:-1] * ok))
    return rec[i], thr[i]

# module lengths ~ 240-270 days; express cutoff as share of course elapsed
avg_len = pd.read_csv("OULAD/courses.csv")["module_presentation_length"].mean()
summary = []
for h, day, sc in [("Day-30", 30, scores30), ("Day-90", 90, scores90)]:
    rec, thr = recall_at_precision(y_test, sc["LightGBM"])
    summary.append({"horizon": h, "recall@70%prec": round(rec, 3),
                    "threshold": round(float(thr), 3),
                    "course_elapsed": f"{day/avg_len:.0%}",
                    "lead_time_days": int(avg_len - day)})
lead = pd.DataFrame(summary); lead""")

code("""fig, ax1 = plt.subplots(figsize=(7, 4.5))
x = np.arange(len(lead))
ax1.bar(x - 0.2, lead["recall@70%prec"], 0.4, label="Recall @70% prec", color="tab:blue")
ax1.set_ylabel("Recall @70% precision", color="tab:blue"); ax1.set_ylim(0, 1)
ax2 = ax1.twinx()
ax2.bar(x + 0.2, lead["lead_time_days"], 0.4, label="Lead time (days)", color="tab:green")
ax2.set_ylabel("Intervention lead time (days)", color="tab:green")
ax1.set_xticks(x); ax1.set_xticklabels(lead["horizon"])
ax1.set_title("Accuracy vs. intervention lead time")
plt.tight_layout(); plt.show()""")

md("""## 6. Findings

* Both horizons are strong; the day-90 model has the higher point estimates, and the paired
  bootstrap above states whether that gap is statistically significant on the 2014J cohort.
* **Interpretation for deployment.** Even where day-90 wins on discrimination, the day-30 model
  raises flags with **~60 more days** of runway to intervene. For an operational early-warning
  system the day-30 horizon is the more valuable operating point unless the accuracy gap is
  large *and* significant.
* A practical design is a **two-stage** system: a day-30 screen for early outreach, refreshed by
  a day-90 re-score for students who were borderline.

Next: **03 — hyper-parameter tuning** to push the primary (day-30) model, then **04 — multi-class**.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "elearning",
                             "display_name": "Python (e-learning)", "language": "python"}
with open("02_horizon.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"wrote 02_horizon.ipynb with {len(cells)} cells")
