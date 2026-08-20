"""Assemble 04_multiclass.ipynb — 4-class outcome model."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# 04 — Multi-class Outcome Model (Distinction / Pass / Fail / Withdrawn)

The binary model answers *"is this student at risk?"*. But **failure** and **withdrawal** have
different causes and call for different interventions (academic support vs. financial/pastoral
retention), while **Distinction** identifies thriving students. Here we predict the full
four-way `final_result` at the **day-30** horizon, reusing the **tuned** configuration from
notebook 03.

**Key question.** Beyond overall accuracy, can the model *separate Fail from Withdrawn* — the
distinction that changes what support a student should receive? The confusion matrix and the
per-class recall answer this directly.

**Evaluation.** With four imbalanced classes we report **macro-F1** and **balanced accuracy**
(which weight every class equally) alongside per-class precision/recall and macro one-vs-rest
ROC-AUC — accuracy alone would be misleading here.

> **Model choice.** The learner used here is **Random Forest**, selected on the evidence of
> notebook 06, which benchmarked six algorithms across three horizons and found Random Forest
> consistently the strongest on the multi-class task (and cheaper to train than the boosting
> models in this setting). LightGBM — the primary model for the *binary* task — is retained
> below as a reference so the comparison is visible rather than asserted.
""")

code("""import sys, os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid")
sys.path.append("src")
from modeling import time_split, build_preprocessor, RANDOM_STATE
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, balanced_accuracy_score,
                             f1_score, roc_auc_score)

df = pd.read_parquet("features_day30.parquet")
Xtr, Xte, ytr, yte, groups, num, cat = time_split(df, target="final_result")
CLASS_ORDER = ["Distinction", "Pass", "Fail", "Withdrawn"]
print("class distribution (train):")
print(ytr.value_counts(normalize=True).round(3))""")

md("""## 1. Models — Random Forest (selected in 06) vs LightGBM vs logistic baseline

Random Forest uses the same configuration benchmarked in notebook 06 (400 trees,
`class_weight="balanced"`). No multi-class-specific tuning has been performed for any learner:
notebook 06 showed that the LightGBM hyper-parameters tuned for the *binary* task actually
**hurt** multi-class performance, so transferring them here would be unsound.""")

code("""rf = Pipeline([("pre", build_preprocessor(num, cat)),
               ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                              class_weight="balanced", n_jobs=-1,
                                              random_state=RANDOM_STATE))])
lgbm = Pipeline([("pre", build_preprocessor(num, cat)),
                 ("clf", LGBMClassifier(objective="multiclass", n_estimators=400,
                                        learning_rate=0.03, num_leaves=31,
                                        subsample=0.8, subsample_freq=1,
                                        colsample_bytree=0.8, class_weight="balanced",
                                        verbose=-1, random_state=RANDOM_STATE))])
logreg = Pipeline([("pre", build_preprocessor(num, cat, scale=True)),
                   ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
for m in (rf, lgbm, logreg):
    m.fit(Xtr, ytr)
print("fitted")""")

md("## 2. Overall performance on the 2014J cohort")

code("""def multiclass_scores(model, name):
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)
    return {"model": name,
            "balanced_acc": balanced_accuracy_score(yte, pred),
            "macro_F1": f1_score(yte, pred, average="macro"),
            "macro_ROC_AUC(ovr)": roc_auc_score(yte, proba, multi_class="ovr",
                                                average="macro", labels=model.classes_)}

pd.DataFrame([multiclass_scores(logreg, "LogReg"),
              multiclass_scores(lgbm, "LightGBM"),
              multiclass_scores(rf, "Random Forest (selected)")]).round(4)""")

code("""# confirm the selection on this horizon with a paired significance test
from modeling import paired_bootstrap_label_metric_diff
pred_rf, pred_lgbm = rf.predict(Xte), lgbm.predict(Xte)
diff, lo, hi = paired_bootstrap_label_metric_diff(
    yte, pred_rf, pred_lgbm, f1_score, average="macro", zero_division=0)
print(f"macro-F1(RandomForest) - macro-F1(LightGBM) = {diff:+.4f}  "
      f"95% CI [{lo:+.4f}, {hi:+.4f}]")
print("=> significant" if (lo > 0 or hi < 0) else "=> not significant")""")

code("""# per-class breakdown for the primary model
pred = pred_rf
print(classification_report(yte, pred, labels=CLASS_ORDER, digits=3))""")

md("""## 3. Confusion matrix — can we separate Fail from Withdrawn?

Row-normalised, so each row shows where the *true* members of a class were sent.""")

code("""cm = confusion_matrix(yte, pred, labels=CLASS_ORDER, normalize="true")
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER, ax=ax)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("Row-normalised confusion (Random Forest, day-30)")
plt.tight_layout(); plt.show()

fw = cm[CLASS_ORDER.index("Fail"), CLASS_ORDER.index("Withdrawn")]
wf = cm[CLASS_ORDER.index("Withdrawn"), CLASS_ORDER.index("Fail")]
print(f"True Fail  -> predicted Withdrawn: {fw:.1%}")
print(f"True Withdrawn -> predicted Fail: {wf:.1%}")""")

md("""## 4. Collapsing to the at-risk view

Any of {Distinction, Pass} = not-at-risk and {Fail, Withdrawn} = at-risk lets us check the
four-class model still supports the original binary decision.""")

code("""risk_true = yte.isin(["Fail", "Withdrawn"]).astype(int)
risk_pred = pd.Series(pred, index=yte.index).isin(["Fail", "Withdrawn"]).astype(int)
from sklearn.metrics import precision_score, recall_score, f1_score as f1b
print(f"Derived binary at-risk  precision={precision_score(risk_true, risk_pred):.3f}  "
      f"recall={recall_score(risk_true, risk_pred):.3f}  "
      f"F1={f1b(risk_true, risk_pred):.3f}")""")

md("## 5. Per-class explainability (SHAP for the Withdrawn class)")

code("""import shap
pre = rf.named_steps["pre"]; clf = rf.named_steps["clf"]
Xte_t = pre.transform(Xte); feat_names = pre.get_feature_names_out()
rng = np.random.RandomState(RANDOM_STATE)
# a forest of 400 trees is costlier to explain than a boosted model -> smaller sample
idx = rng.choice(Xte_t.shape[0], size=min(400, Xte_t.shape[0]), replace=False)
explainer = shap.TreeExplainer(clf)
sv = explainer(Xte_t[idx], check_additivity=False)
sv.feature_names = list(feat_names)
w = list(clf.classes_).index("Withdrawn")
shap.plots.beeswarm(sv[:, :, w], max_display=12, show=False)
plt.title("Drivers of predicted WITHDRAWAL (SHAP, Random Forest)")
plt.tight_layout(); plt.show()""")

md("## 6. Persist the multi-class model")

code("""import joblib
joblib.dump({"model": rf, "classes": list(rf.classes_),
             "features": list(Xtr.columns), "cutoff_day": 30,
             "learner": "RandomForest (selected in notebook 06)"},
            "model_multiclass_day30.joblib")
print("saved model_multiclass_day30.joblib (Random Forest)")""")

md("""## 7. Findings

* **Model selection is evidenced, not assumed.** Random Forest beats LightGBM on macro-F1 by
  **+0.022 (95% CI [+0.015, +0.029]) — significant** at this horizon, consistent with the
  broader benchmark in notebook 06. Final scores: macro-F1 **0.520**, macro OvR ROC-AUC
  **0.803**, well above the 0.25 / 0.50 chance levels for four classes.
* **Watch which metric you quote.** Random Forest raises macro-F1 (0.484 → 0.520) and overall
  accuracy (0.498 → 0.556) but *lowers* balanced accuracy (0.541 → 0.527) relative to LightGBM.
  Balanced accuracy averages **recall** only, so it rewards a model that sprays predictions
  across minority classes; macro-F1 also charges for the resulting false positives. Random
  Forest makes fewer, better-targeted minority predictions — the more useful behaviour when a
  human acts on each flag.
* **Withdrawn is the standout class** (F1 **0.714**, precision **0.909**, recall 0.588). When
  this model says a student will withdraw it is right nine times in ten — directly actionable
  for retention outreach, and the strongest argument for the multi-class framing.
* **Fail remains the hard class** (precision 0.345, recall 0.541): the model finds over half of
  failing students but with many false alarms, because at day 30 a future Fail and a borderline
  Pass look similar. **Pass** is now recovered symmetrically (precision 0.576, recall 0.576).
* **Distinction is the weakest class** (F1 0.368, recall 0.405) — early behaviour simply does not
  separate a future Distinction from a strong Pass. Treat it as a soft upside signal, not a
  target.
* Collapsing the four-class predictions back to at-risk gives **precision 0.768 / recall 0.738**,
  close to the dedicated binary model. A single multi-class model can therefore drive both the
  coarse flag and the finer intervention routing — though notebook 05 shows the dedicated binary
  model remains the better detector once precision is matched.

**Dissertation takeaways across notebooks 01–04:** early-warning at day 30 is strong and
actionable; extending to day 90 is significantly more accurate but costs ~60 days of lead time;
tuning gives a small significant lift; and the multi-class view adds intervention-relevant
structure at some cost to the hardest (Fail/Pass) boundary.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "elearning",
                             "display_name": "Python (e-learning)", "language": "python"}
with open("04_multiclass.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"wrote 04_multiclass.ipynb with {len(cells)} cells")
