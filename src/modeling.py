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
DROP = ["id_student", "code_presentation", "final_result", "at_risk"]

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
