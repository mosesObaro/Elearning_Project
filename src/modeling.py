"""
Shared modelling utilities for the OULAD early-warning notebooks.

Centralising the split, preprocessing and evaluation logic keeps every notebook
consistent and the methodology auditable (important for reproducibility).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

RANDOM_STATE = 42
TEST_PRESENTATIONS = ["2014J"]     # latest cohort -> held-out "future" test set

# categorical inputs (code_presentation is the split variable, so it is excluded)
CATEGORICAL = ["gender", "region", "highest_education", "imd_band",
               "age_band", "disability", "code_module"]
DROP = ["id_student", "code_presentation", "final_result", "outcome_3class", "at_risk"]

KEYS = ["code_module", "code_presentation", "id_student"]


# ---------------------------------------------------------------------------
# feature bookkeeping
# ---------------------------------------------------------------------------
def feature_lists(df: pd.DataFrame):
    """Return (features, numeric, categorical) present in *df*."""
    features = [c for c in df.columns if c not in DROP]
    categorical = [c for c in CATEGORICAL if c in features]
    numeric = [c for c in features if c not in categorical]
    return features, numeric, categorical


def time_split(df: pd.DataFrame, target: str = "at_risk",
               test_pres=TEST_PRESENTATIONS):
    """Chronological split: earlier presentations train, latest cohort tests.

    Also returns the presentation label per training row, to be used as the
    grouping variable for time-aware (GroupKFold) cross-validation during tuning.
    """
    features, numeric, categorical = feature_lists(df)
    test_mask = df["code_presentation"].isin(test_pres)

    X_train = df.loc[~test_mask, features].reset_index(drop=True)
    y_train = df.loc[~test_mask, target].reset_index(drop=True)
    X_test = df.loc[test_mask, features].reset_index(drop=True)
    y_test = df.loc[test_mask, target].reset_index(drop=True)
    groups = df.loc[~test_mask, "code_presentation"].reset_index(drop=True).to_numpy()
    return X_train, X_test, y_train, y_test, groups, numeric, categorical


def build_preprocessor(numeric, categorical, scale: bool = False) -> ColumnTransformer:
    """Median-impute numerics (+ optional scaling for linear models), most-
    frequent-impute + one-hot encode categoricals. `handle_unknown='ignore'`
    so cohorts/levels unseen in training don't break inference."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]),
         categorical),
    ])


def build_pipeline(model, numeric, categorical, scale: bool = False,
                   resampling: str = "none", random_state: int = RANDOM_STATE):
    """Construct an imblearn Pipeline ensuring SMOTE runs strictly inside training folds."""
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE

    pre = build_preprocessor(numeric, categorical, scale=scale)
    steps = [("pre", pre)]
    if resampling.lower() == "smote":
        steps.append(("smote", SMOTE(random_state=random_state)))
    steps.append(("clf", model))
    return ImbPipeline(steps)


def evaluate_cv(pipe, X, y, cv: int = 5, is_multiclass: bool = False, groups=None):
    """5-fold Stratified (or StratifiedGroup) Cross-Validation computing mean ± SD."""
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=cv)
        splits = splitter.split(X, y, groups)
    else:
        splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
        splits = splitter.split(X, y)

    accs, precs, recs, f1s, wf1s, aucs, pr_aucs = [], [], [], [], [], [], []

    for train_idx, val_idx in splits:
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_val)
        probs = pipe.predict_proba(X_val)

        accs.append(accuracy_score(y_val, preds))
        avg_mode = "macro" if is_multiclass else "binary"
        precs.append(precision_score(y_val, preds, average=avg_mode, zero_division=0))
        recs.append(recall_score(y_val, preds, average=avg_mode, zero_division=0))
        f1s.append(f1_score(y_val, preds, average=avg_mode, zero_division=0))
        wf1s.append(f1_score(y_val, preds, average="weighted", zero_division=0))

        if is_multiclass:
            try:
                aucs.append(roc_auc_score(y_val, probs, multi_class="ovr", average="macro"))
            except Exception:
                aucs.append(np.nan)
        else:
            aucs.append(roc_auc_score(y_val, probs[:, 1]))
            pr_aucs.append(average_precision_score(y_val, probs[:, 1]))

    out = {
        "Accuracy": f"{np.mean(accs):.3f} ± {np.std(accs):.3f}",
        "Precision": f"{np.mean(precs):.3f} ± {np.std(precs):.3f}",
        "Recall": f"{np.mean(recs):.3f} ± {np.std(recs):.3f}",
        "F1": f"{np.mean(f1s):.3f} ± {np.std(f1s):.3f}",
        "Weighted F1": f"{np.mean(wf1s):.3f} ± {np.std(wf1s):.3f}",
        "ROC-AUC": f"{np.nanmean(aucs):.3f} ± {np.nanstd(aucs):.3f}",
        "acc_mean": float(np.mean(accs)),
        "f1_mean": float(np.mean(f1s)),
        "wf1_mean": float(np.mean(wf1s)),
        "auc_mean": float(np.nanmean(aucs)),
        "fold_f1s": [float(v) for v in f1s],
        "fold_aucs": [float(v) for v in aucs],
    }
    if not is_multiclass:
        out["PR-AUC"] = f"{np.mean(pr_aucs):.3f} ± {np.std(pr_aucs):.3f}"
        out["pr_auc_mean"] = float(np.mean(pr_aucs))
    return out


def evaluate_holdout(pipe, X_tr, y_tr, X_te, y_te, is_multiclass: bool = False, target_names: list = None):
    """Evaluate pipeline on held-out test cohort (2014J) for Chapter 4 Tables 4.2 & 4.5."""
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                                 roc_auc_score, average_precision_score, confusion_matrix,
                                 classification_report)

    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_te)
    probs = pipe.predict_proba(X_te)

    avg_mode = "macro" if is_multiclass else "binary"
    acc = accuracy_score(y_te, preds)
    prec = precision_score(y_te, preds, average=avg_mode, zero_division=0)
    rec = recall_score(y_te, preds, average=avg_mode, zero_division=0)
    f1 = f1_score(y_te, preds, average=avg_mode, zero_division=0)
    wf1 = f1_score(y_te, preds, average="weighted", zero_division=0)

    if is_multiclass:
        try:
            auc = roc_auc_score(y_te, probs, multi_class="ovr", average="macro")
        except Exception:
            auc = np.nan
        pr_auc = np.nan
    else:
        auc = roc_auc_score(y_te, probs[:, 1])
        pr_auc = average_precision_score(y_te, probs[:, 1])

    cm = confusion_matrix(y_te, preds)
    if target_names is not None:
        report = classification_report(y_te, preds, target_names=target_names, output_dict=True, zero_division=0)
    else:
        report = classification_report(y_te, preds, output_dict=True, zero_division=0)

    out = {
        "Accuracy": round(acc, 3),
        "Precision": round(prec, 3),
        "Recall": round(rec, 3),
        "F1": round(f1, 3),
        "Weighted F1": round(wf1, 3),
        "ROC-AUC": round(auc, 3),
        "confusion_matrix": cm,
        "classification_report": report,
        "preds": preds,
        "probs": probs
    }
    if not is_multiclass:
        out["PR-AUC"] = round(pr_auc, 3)
    return out


def audit_student_overlap(df: pd.DataFrame, test_pres=TEST_PRESENTATIONS) -> dict:
    """Quantify student-level overlap between historical training presentations and held-out test cohort."""
    test_mask = df["code_presentation"].isin(test_pres)
    train_ids = set(df.loc[~test_mask, "id_student"])
    test_df = df.loc[test_mask].reset_index(drop=True)
    test_ids = set(test_df["id_student"])
    overlap_ids = train_ids & test_ids
    returning_mask = test_df["id_student"].isin(overlap_ids).to_numpy()
    return {
        "train_rows": int((~test_mask).sum()),
        "test_rows": int(test_mask.sum()),
        "train_unique_students": len(train_ids),
        "test_unique_students": len(test_ids),
        "overlapping_students": len(overlap_ids),
        "overlapping_student_pct": round(len(overlap_ids) / max(1, len(test_ids)) * 100, 2),
        "returning_test_rows": int(returning_mask.sum()),
        "unseen_test_rows": int((~returning_mask).sum()),
        "returning_mask": returning_mask,
    }


# ---------------------------------------------------------------------------
# evaluation with uncertainty (bootstrap confidence intervals)
# ---------------------------------------------------------------------------
def bootstrap_metric_ci(y_true, y_score, metric=roc_auc_score,
                        n_boot: int = 1000, seed: int = RANDOM_STATE):
    """Percentile bootstrap 95% CI for a ranking metric on one test set."""
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        stats.append(metric(y_true[idx], y_score[idx]))
    return float(np.mean(stats)), float(np.percentile(stats, 2.5)), \
        float(np.percentile(stats, 97.5))


def paired_bootstrap_auc_diff(y_true, score_a, score_b,
                              n_boot: int = 1000, seed: int = RANDOM_STATE):
    """Paired bootstrap CI for ROC-AUC(a) - ROC-AUC(b) on a shared test set.

    If the 95% CI excludes 0, the difference is significant at ~alpha=0.05.
    """
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    a, b = np.asarray(score_a), np.asarray(score_b)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y_true[idx], a[idx]) -
                     roc_auc_score(y_true[idx], b[idx]))
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), \
        float(np.percentile(diffs, 97.5))


def paired_bootstrap_label_metric_diff(y_true, pred_a, pred_b, metric,
                                       n_boot: int = 400,
                                       seed: int = RANDOM_STATE, **metric_kw):
    """Paired bootstrap CI for metric(a) - metric(b) on *predicted labels*.

    Counterpart to `paired_bootstrap_auc_diff` for metrics that consume hard
    predictions rather than scores (macro-F1, balanced accuracy, ...). Both
    models are evaluated on the *same* resample, so the comparison is paired.
    A 95% CI excluding 0 indicates significance at ~alpha=0.05.
    """
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    a, b = np.asarray(pred_a), np.asarray(pred_b)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(metric(y_true[idx], a[idx], **metric_kw) -
                     metric(y_true[idx], b[idx], **metric_kw))
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), \
        float(np.percentile(diffs, 97.5))


def summarise_binary(y_true, y_score, label: str) -> dict:
    roc, roc_lo, roc_hi = bootstrap_metric_ci(y_true, y_score, roc_auc_score)
    pr, pr_lo, pr_hi = bootstrap_metric_ci(y_true, y_score, average_precision_score)
    return {"model": label,
            "ROC_AUC": roc_auc_score(y_true, y_score),
            "ROC_95CI": f"[{roc_lo:.3f}, {roc_hi:.3f}]",
            "PR_AUC": average_precision_score(y_true, y_score),
            "PR_95CI": f"[{pr_lo:.3f}, {pr_hi:.3f}]"}
