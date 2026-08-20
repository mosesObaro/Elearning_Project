"""Assemble 06_model_comparison.ipynb — algorithm comparison across the 20/40/60 sweep."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# 06 — Model Comparison across the Day 20 / 40 / 60 Sweep

Notebooks 01–05 used Logistic Regression as an interpretable baseline and LightGBM as the
primary model. That choice was asserted rather than *evidenced*. This notebook benchmarks
**six algorithms spanning four learning paradigms** over the same horizon sweep and both task
framings, so the final model selection rests on measured evidence.

| Algorithm | Paradigm | Why it is included |
|---|---|---|
| Majority baseline | none | The floor any model must clear to be worth anything |
| Logistic Regression | linear | Interpretable reference; tests whether the problem is linearly separable |
| Decision Tree | single tree | The building block of the ensembles — isolates the value of ensembling |
| Random Forest | **bagging** ensemble | Variance reduction via averaging; the most common model in the student-prediction literature |
| XGBoost | **boosting** ensemble | The most widely cited gradient-boosting implementation |
| LightGBM | **boosting** ensemble | Leaf-wise boosting; the incumbent primary model |

**Design.** Every algorithm sees the identical feature table, the identical time-based split
(train 2013B/2013J/2014B → test 2014J), and identical preprocessing, at each of day **20, 40
and 60**, for **binary** and **4-class** targets. Only the learner changes.

**Fairness caveat (stated explicitly).** Only LightGBM was hyper-parameter tuned (notebook 03),
so comparing tuned-LightGBM against untuned rivals would be biased. The headline comparison
therefore uses **comparable, untuned configurations for every ensemble** (400 trees each);
tuned LightGBM is reported separately as a reference row. Notebook 03 showed tuning was worth
only ≈ +0.002 ROC-AUC, so it cannot change the ranking.
""")

code("""import sys, os, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid")
sys.path.append("src")
from modeling import (time_split, build_preprocessor, bootstrap_metric_ci,
                      paired_bootstrap_auc_diff,
                      paired_bootstrap_label_metric_diff, KEYS, RANDOM_STATE)

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_curve, balanced_accuracy_score,
                             f1_score, recall_score)

HORIZONS = [20, 40, 60]
CLASS_ORDER = ["Distinction", "Pass", "Fail", "Withdrawn"]
AVG_LEN = pd.read_csv("OULAD/courses.csv")["module_presentation_length"].mean()

BEST = (json.load(open("best_params_day30.json"))
        if os.path.exists("best_params_day30.json") else {})
for k in ["n_estimators", "num_leaves", "max_depth", "min_child_samples"]:
    if k in BEST:
        BEST[k] = int(BEST[k])
print("horizons:", HORIZONS)""")

md("## 1. Load the horizons")

code("""frames = {}
for d in HORIZONS:
    p = f"features_day{d}.parquet"
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} missing — run: python src/features.py OULAD {d}")
    frames[d] = pd.read_parquet(p).sort_values(KEYS).reset_index(drop=True)
pd.DataFrame([{"horizon_day": d, "rows": f.shape[0], "features": f.shape[1]}
              for d, f in frames.items()])""")

md("""## 2. The model zoo

`class_weight="balanced"` is applied wherever the learner supports it (XGBoost receives the
equivalent through balanced `sample_weight`), so no algorithm is handicapped by class imbalance.
Ensembles are all given a 400-tree budget for comparability.""")

code("""N_TREES = 400
SCALED = {"Logistic Regression"}          # only the linear model needs standardisation

def model_zoo(multiclass=False):
    zoo = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2000,
                                                  class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(min_samples_leaf=20,
                                                class_weight="balanced",
                                                random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=N_TREES,
                                                min_samples_leaf=2,
                                                class_weight="balanced",
                                                n_jobs=-1,
                                                random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(n_estimators=N_TREES, learning_rate=0.05,
                                 max_depth=6, subsample=0.8, colsample_bytree=0.8,
                                 tree_method="hist", eval_metric="logloss",
                                 random_state=RANDOM_STATE, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=N_TREES, learning_rate=0.03,
                                   num_leaves=31, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, class_weight="balanced",
                                   verbose=-1, random_state=RANDOM_STATE),
    }
    if BEST:
        zoo["LightGBM (tuned)*"] = LGBMClassifier(class_weight="balanced",
                                                  subsample_freq=1, verbose=-1,
                                                  random_state=RANDOM_STATE, **BEST)
    if multiclass:
        for n in ["XGBoost"]:
            zoo[n].set_params(objective="multi:softprob", num_class=len(CLASS_ORDER))
        for n in ["LightGBM", "LightGBM (tuned)*"]:
            if n in zoo:
                zoo[n].set_params(objective="multiclass")
    return zoo

MODEL_NAMES = list(model_zoo().keys())
print(len(MODEL_NAMES), "models:", MODEL_NAMES)""")

code("""def fit_predict(name, est, Xtr, ytr, Xte, multiclass=False):
    \"\"\"Fit one model, return (proba, predicted labels, fit seconds).

    XGBoost needs integer-encoded targets and takes class balancing through
    sample_weight rather than class_weight, so it is handled explicitly.\"\"\"
    pipe = Pipeline([("pre", build_preprocessor(NUM, CAT, scale=(name in SCALED))),
                     ("clf", est)])
    t0 = time.perf_counter()
    if name == "XGBoost":
        le = LabelEncoder().fit(ytr)
        w = compute_sample_weight("balanced", ytr)
        pipe.fit(Xtr, le.transform(ytr), clf__sample_weight=w)
        secs = time.perf_counter() - t0
        proba = pipe.predict_proba(Xte)
        labels = le.inverse_transform(np.argmax(proba, axis=1))
        classes = list(le.classes_)
    else:
        pipe.fit(Xtr, ytr)
        secs = time.perf_counter() - t0
        proba = pipe.predict_proba(Xte)
        classes = list(pipe.named_steps["clf"].classes_)
        labels = pipe.predict(Xte)
    return proba, labels, classes, secs""")

md("## 3. Binary comparison across horizons")

code("""def recall_at_precision(y, p, target=0.70):
    prec, rec, thr = precision_recall_curve(y, p)
    ok = prec[:-1] >= target
    return float(np.max(rec[:-1][ok])) if ok.any() else np.nan

bin_rows, bin_scores = [], {}
for d in HORIZONS:
    Xtr, Xte, ytr, yte, groups, NUM, CAT = time_split(frames[d], target="at_risk")
    for name, est in model_zoo().items():
        proba, labels, classes, secs = fit_predict(name, est, Xtr, ytr, Xte)
        p = proba[:, classes.index(1)] if 1 in classes else proba[:, 1]
        bin_scores[(d, name)] = p
        roc, rlo, rhi = bootstrap_metric_ci(yte, p, roc_auc_score, n_boot=400)
        pr, plo, phi = bootstrap_metric_ci(yte, p, average_precision_score, n_boot=400)
        bin_rows.append({"horizon_day": d, "model": name,
                         "ROC_AUC": roc_auc_score(yte, p),
                         "ROC_95CI": f"[{rlo:.3f}, {rhi:.3f}]",
                         "PR_AUC": average_precision_score(yte, p),
                         "recall@70prec": recall_at_precision(yte, p),
                         "fit_seconds": secs})
    y_test_binary = yte
    print(f"day {d} done")

bin_df = pd.DataFrame(bin_rows)
bin_df.round(4)""")

code("""# pivoted view: models x horizons
pivot_roc = bin_df.pivot(index="model", columns="horizon_day", values="ROC_AUC")
pivot_roc = pivot_roc.loc[MODEL_NAMES]
print("Binary ROC-AUC")
display(pivot_roc.round(4))
print("\\nBinary recall @70% precision")
display(bin_df.pivot(index="model", columns="horizon_day",
                     values="recall@70prec").loc[MODEL_NAMES].round(4))""")

code("""fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
for m in MODEL_NAMES:
    sub = bin_df[bin_df["model"] == m]
    ax[0].plot(sub["horizon_day"], sub["ROC_AUC"], "o-", label=m)
    ax[1].plot(sub["horizon_day"], sub["recall@70prec"], "o-", label=m)
ax[0].set_xlabel("Observation window (days)"); ax[0].set_ylabel("ROC-AUC")
ax[0].set_title("Binary: ROC-AUC by model and horizon")
ax[1].set_xlabel("Observation window (days)"); ax[1].set_ylabel("Recall @70% precision")
ax[1].set_title("Binary: detection by model and horizon")
ax[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
ax[0].set_xticks(HORIZONS); ax[1].set_xticks(HORIZONS)
plt.tight_layout(); plt.show()""")

md("""### Is the leader significantly ahead?

Paired bootstrap of each model against the strongest untuned model at each horizon. A CI that
excludes 0 means the difference is significant (α ≈ 0.05); a CI spanning 0 means the two are
statistically indistinguishable on this test cohort.""")

code("""untuned = [m for m in MODEL_NAMES if m != "LightGBM (tuned)*"]
rows = []
for d in HORIZONS:
    sub = bin_df[(bin_df.horizon_day == d) & (bin_df.model.isin(untuned))]
    champ = sub.loc[sub["ROC_AUC"].idxmax(), "model"]
    for m in MODEL_NAMES:
        if m == champ:
            continue
        diff, lo, hi = paired_bootstrap_auc_diff(y_test_binary, bin_scores[(d, champ)],
                                                 bin_scores[(d, m)], n_boot=400)
        rows.append({"horizon_day": d, "champion": champ, "vs": m,
                     "delta_ROC_AUC": diff, "95%CI": f"[{lo:+.4f}, {hi:+.4f}]",
                     "significant": "yes" if (lo > 0 or hi < 0) else "no"})
pd.DataFrame(rows).round(4)""")

md("## 4. Multi-class comparison across horizons")

code("""mc_rows, mc_labels, mc_truth = [], {}, {}
for d in HORIZONS:
    Xtr, Xte, ytr, yte, groups, NUM, CAT = time_split(frames[d], target="final_result")
    mc_truth[d] = yte
    for name, est in model_zoo(multiclass=True).items():
        proba, labels, classes, secs = fit_predict(name, est, Xtr, ytr, Xte,
                                                   multiclass=True)
        mc_labels[(d, name)] = labels
        try:
            auc = roc_auc_score(yte, proba, multi_class="ovr", average="macro",
                                labels=classes)
        except Exception:
            auc = np.nan
        rec = recall_score(yte, labels, labels=CLASS_ORDER, average=None,
                           zero_division=0)
        mc_rows.append({"horizon_day": d, "model": name,
                        "balanced_acc": balanced_accuracy_score(yte, labels),
                        "macro_F1": f1_score(yte, labels, average="macro",
                                             zero_division=0),
                        "macro_ROC_AUC_ovr": auc,
                        **dict(zip([f"recall_{c}" for c in CLASS_ORDER], rec)),
                        "fit_seconds": secs})
    print(f"day {d} done")

mc_df = pd.DataFrame(mc_rows)
mc_df.round(4)""")

code("""print("Multi-class macro-F1")
display(mc_df.pivot(index="model", columns="horizon_day",
                    values="macro_F1").loc[MODEL_NAMES].round(4))
print("\\nMulti-class macro ROC-AUC (one-vs-rest)")
display(mc_df.pivot(index="model", columns="horizon_day",
                    values="macro_ROC_AUC_ovr").loc[MODEL_NAMES].round(4))""")

code("""fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
for m in MODEL_NAMES:
    sub = mc_df[mc_df["model"] == m]
    ax[0].plot(sub["horizon_day"], sub["macro_F1"], "o-", label=m)
    ax[1].plot(sub["horizon_day"], sub["macro_ROC_AUC_ovr"], "o-", label=m)
ax[0].set_xlabel("Observation window (days)"); ax[0].set_ylabel("macro-F1")
ax[0].set_title("Multi-class: macro-F1 by model and horizon")
ax[1].set_xlabel("Observation window (days)"); ax[1].set_ylabel("macro ROC-AUC (ovr)")
ax[1].set_title("Multi-class: macro ROC-AUC by model and horizon")
ax[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
ax[0].set_xticks(HORIZONS); ax[1].set_xticks(HORIZONS)
plt.tight_layout(); plt.show()""")

md("""### Is the multi-class leader significantly ahead?

The binary comparison above tested ROC-AUC on scores. Macro-F1 consumes *hard predictions*, so we
use the paired-label bootstrap: both models are scored on the same resampled test set, and the
95% CI of the difference tells us whether the gap is real rather than sampling noise.""")

code("""mc_champ = (mc_df.groupby("model")["macro_F1"].mean()
            .drop(labels=[m for m in ["LightGBM (tuned)*"] if m in MODEL_NAMES],
                  errors="ignore").idxmax())
print("best mean macro-F1 across horizons:", mc_champ, "\\n")

rows = []
for d in HORIZONS:
    for m in MODEL_NAMES:
        if m == mc_champ:
            continue
        diff, lo, hi = paired_bootstrap_label_metric_diff(
            mc_truth[d], mc_labels[(d, mc_champ)], mc_labels[(d, m)],
            f1_score, n_boot=400, average="macro", zero_division=0)
        rows.append({"horizon_day": d, "champion": mc_champ, "vs": m,
                     "delta_macroF1": diff, "95%CI": f"[{lo:+.4f}, {hi:+.4f}]",
                     "significant": "yes" if (lo > 0 or hi < 0) else "no"})
mc_sig = pd.DataFrame(rows)
mc_sig.round(4)""")

code("""# per-class recall at the mid horizon (day 40)
per40 = (mc_df[mc_df.horizon_day == 40]
         .set_index("model")[[f"recall_{c}" for c in CLASS_ORDER]]
         .loc[MODEL_NAMES])
per40.columns = CLASS_ORDER
plt.figure(figsize=(7, 4.2))
sns.heatmap(per40, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1)
plt.title("Per-class recall by model — day 40"); plt.ylabel("")
plt.tight_layout(); plt.show()
per40.round(3)""")

md("## 5. Computational cost")

code("""cost = (pd.concat([bin_df.assign(task="binary"), mc_df.assign(task="multiclass")])
        .groupby(["model", "task"])["fit_seconds"].mean().unstack().loc[MODEL_NAMES])
print("Mean fit time per horizon (seconds)")
display(cost.round(2))
cost.plot.barh(figsize=(8, 4.5))
plt.xlabel("seconds"); plt.title("Mean training time"); plt.tight_layout(); plt.show()""")

md("## 6. Persist comparison results")

code("""bin_df.to_csv("results_model_comparison_binary.csv", index=False)
mc_df.to_csv("results_model_comparison_multiclass.csv", index=False)
print("saved results_model_comparison_binary.csv, "
      "results_model_comparison_multiclass.csv")""")

md("""## 7. Findings

### 7.1 Binary task — the three ensembles are statistically tied

| Model | Day 20 | Day 40 | Day 60 |
|---|---|---|---|
| Majority baseline | 0.500 | 0.500 | 0.500 |
| Decision Tree | 0.758 | 0.792 | 0.832 |
| Logistic Regression | 0.803 | 0.846 | 0.874 |
| **Random Forest** | **0.812** | **0.853** | 0.877 |
| XGBoost | 0.806 | 0.850 | 0.877 |
| **LightGBM** | 0.804 | 0.852 | **0.878** |

*(ROC-AUC; tuned LightGBM omitted from the fair comparison — see §7.4.)*

**Random Forest leads at the earliest horizon and the lead is real.** At day 20 it significantly
beats every other model, including both boosting implementations (vs XGBoost +0.0059, CI
[+0.0029, +0.0089]; vs LightGBM +0.0075, CI [+0.0048, +0.0106]). Bagging's variance reduction
helps most when the signal is weakest.

**By day 40–60 the three ensembles converge and become statistically indistinguishable.** At day
60 the champion (LightGBM) is *not* significantly ahead of Random Forest (+0.0014, CI
[−0.0005, +0.0033]) or XGBoost (+0.0011, CI [−0.0001, +0.0023]). Any of the three is a defensible
production choice; **the choice should be made on secondary criteria** (training cost,
interpretability, operational familiarity), not on accuracy.

**XGBoost vs LightGBM is a non-result, as anticipated.** They differ by ≤0.002 ROC-AUC at every
horizon and never significantly. This is worth reporting precisely *because* reviewers expect
XGBoost to appear — the evidence says the implementation choice does not matter here.

### 7.2 The linear baseline is far more competitive than expected

Logistic Regression trails the best ensemble by only **0.004–0.008 ROC-AUC** (significant, but
small), and at day 20 its PR-AUC (0.843) is within 0.006 of Random Forest's (0.849). **The
problem is close to linearly separable** — engagement volume and early assessment behaviour
relate to risk in a largely monotonic way. This materially strengthens the interpretability
argument: an institution that wanted a fully transparent model could deploy Logistic Regression
at a cost of roughly **half a percentage point of AUC**.

### 7.3 The single Decision Tree quantifies the value of ensembling

A single tree scores **0.758 / 0.792 / 0.832** — consistently **0.045–0.061 ROC-AUC below** the
ensembles built from trees like it, significant at every horizon. It is also the only non-trivial
model that fails to beat Logistic Regression. This isolates the contribution of ensembling
(bagging/boosting) rather than of tree-based partitioning itself.

### 7.4 Multi-class task — Random Forest wins outright

| Model | macro-F1 D20 | D40 | D60 | macro ROC-AUC D60 |
|---|---|---|---|---|
| Majority baseline | 0.138 | 0.138 | 0.138 | 0.500 |
| Decision Tree | 0.419 | 0.468 | 0.516 | 0.798 |
| Logistic Regression | 0.444 | 0.495 | 0.542 | 0.836 |
| XGBoost | 0.464 | 0.530 | 0.580 | 0.845 |
| LightGBM | 0.453 | 0.522 | 0.576 | 0.844 |
| **Random Forest** | **0.471** | **0.548** | **0.586** | **0.846** |

**Random Forest is the best multi-class model at every horizon**, on both macro-F1 and macro
ROC-AUC, and the paired-label bootstrap confirms the gap is **statistically significant**:

| RF vs | Day 20 | Day 40 | Day 60 |
|---|---|---|---|
| LightGBM | +0.018 **sig.** | +0.026 **sig.** | +0.011 **sig.** |
| XGBoost | +0.007 *n.s.* | +0.018 **sig.** | +0.007 **sig.** |
| Logistic Regression | +0.028 **sig.** | +0.053 **sig.** | +0.044 **sig.** |
| LightGBM (tuned on binary) | +0.029 **sig.** | +0.044 **sig.** | +0.018 **sig.** |

*(Δ macro-F1; "sig." = 95% CI excludes 0.)*

So the claim is properly evidenced for **LightGBM at all three horizons** and for **XGBoost at
day 40 and 60**; the only comparison that does not reach significance is RF vs XGBoost at day 20
(+0.007, CI [−0.002, +0.015]). Random Forest is simultaneously **~2.5× cheaper to train** here
(7.5 s vs 19 s). With four imbalanced classes, bagging's averaging appears to handle the minority
outcomes more gracefully than boosting's sequential error-correction.

**This changes a project decision.** Notebooks 04–05 used LightGBM for the multi-class model
because it was the incumbent. On this evidence, **Random Forest should be the multi-class
learner**, while the binary flag can remain with any of the three ensembles.

**A tuning caveat worth noting.** `LightGBM (tuned)*` — tuned on the *binary* day-30 task in
notebook 03 — **underperforms untuned LightGBM on the multi-class task** (macro-F1 0.442 / 0.505 /
0.568 vs 0.453 / 0.522 / 0.576). Hyper-parameters do not transfer across task framings; a
multi-class deployment would need its own tuning run.

### 7.5 Computational cost

Mean fit time per horizon: Logistic Regression ≈ 0.6 s, Decision Tree ≈ 0.6 s, XGBoost ≈ 3.5 s
(binary) but **19 s** (multi-class), LightGBM ≈ 3.7 s / **19 s**, Random Forest ≈ 6.2 s / 7.5 s.
Boosting scales poorly to the 4-class setting because it fits one model per class per round,
whereas Random Forest's cost is nearly flat. At this data scale none of these costs is
prohibitive, but the pattern matters for retraining cadence at institutional scale.

### 7.6 Overall conclusion

Model choice is **not** the lever it is often assumed to be for this problem. The spread between
the best and worst *credible* model (Logistic Regression → Random Forest) is under 0.01 ROC-AUC on
the binary task, while the **horizon** decision (notebook 05) moved ROC-AUC by **0.07** and the
**feature engineering** moved it from 0.5 to 0.8. The evidence supports the standard applied-ML
position: *representation and problem framing dominate algorithm selection.* The one genuine
algorithmic finding is Random Forest's advantage on the multi-class task, which is consistent
across horizons and metrics.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "elearning",
                             "display_name": "Python (e-learning)", "language": "python"}
with open("06_model_comparison.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"wrote 06_model_comparison.ipynb with {len(cells)} cells")
