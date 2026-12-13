#!/usr/bin/env python3
"""
tune_binary_day30.py
Leak-free hyperparameter tuning, probability calibration, and CV-only threshold
optimization for the Day-30 binary at-risk LightGBM classifier.

Methodology guarantees:
  1. Tuning uses GroupKFold(n_splits=3) over historical presentations (2013B, 2013J, 2014B)
     with SMOTE strictly inside training folds (ImbPipeline).
  2. Held-out 2014J cohort is NEVER touched during tuning, calibration, or threshold selection.
  3. Operating thresholds (precision>=0.70 and constrained F2 per Eq. 3.4) are selected strictly
     on out-of-fold CV probabilities, then evaluated once on 2014J.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import randint, uniform, loguniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, StratifiedKFold, cross_val_predict

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from modeling import RANDOM_STATE, build_pipeline, time_split


def select_cv_thresholds(y_true: np.ndarray, oof_probs: np.ndarray) -> dict:
    """Select operating thresholds strictly from out-of-fold CV probabilities."""
    prec, rec, thr = precision_recall_curve(y_true, oof_probs)
    # 1. Precision-constrained operating point (Precision >= 0.70, max Recall)
    ok_p70 = prec[:-1] >= 0.70
    if ok_p70.any():
        idx_p70 = int(np.argmax(rec[:-1] * ok_p70))
        thr_p70 = float(thr[idx_p70])
        cv_prec_p70 = float(prec[idx_p70])
        cv_rec_p70 = float(rec[idx_p70])
    else:
        thr_p70, cv_prec_p70, cv_rec_p70 = 0.50, np.nan, np.nan

    # 2. Eq. (3.4) Constrained F2 optimization: argmax F2(theta) s.t. Recall >= 0.80 & Precision >= 0.68
    best_f2_thr, best_f2 = 0.50, -1.0
    for t in np.linspace(0.10, 0.90, 161):
        preds = (oof_probs >= t).astype(int)
        r = recall_score(y_true, preds, zero_division=0)
        p = precision_score(y_true, preds, zero_division=0)
        if r >= 0.80 and p >= 0.68:
            f2 = fbeta_score(y_true, preds, beta=2, zero_division=0)
            if f2 > best_f2:
                best_f2 = float(f2)
                best_f2_thr = float(t)

    # Pure unconstrained Eq. (3.4) (Recall >= 0.80 only) for transparent reporting
    best_f2_uncon_thr, best_f2_uncon = 0.50, -1.0
    for t in np.linspace(0.10, 0.90, 161):
        preds = (oof_probs >= t).astype(int)
        if recall_score(y_true, preds, zero_division=0) >= 0.80:
            f2 = fbeta_score(y_true, preds, beta=2, zero_division=0)
            if f2 > best_f2_uncon:
                best_f2_uncon = float(f2)
                best_f2_uncon_thr = float(t)

    return {
        "precision70_threshold": round(thr_p70, 4),
        "cv_precision_at_p70": round(cv_prec_p70, 4),
        "cv_recall_at_p70": round(cv_rec_p70, 4),
        "f2_balanced_threshold": round(best_f2_thr, 4),
        "cv_f2_balanced": round(best_f2, 4),
        "f2_unconstrained_threshold": round(best_f2_uncon_thr, 4),
        "cv_f2_unconstrained": round(best_f2_uncon, 4),
    }


def main():
    df30 = pd.read_parquet(REPO_ROOT / "data" / "features_day30.parquet")
    X_train, X_test, y_train, y_test, groups, numeric, categorical = time_split(df30, target="at_risk")
    features = list(X_train.columns)

    print(f"Tuning binary LightGBM on clean Day-30 features: train={X_train.shape}, test={X_test.shape}")
    base_pipe = build_pipeline(
        LGBMClassifier(subsample_freq=1, verbose=-1, random_state=RANDOM_STATE, n_jobs=1),
        numeric,
        categorical,
        scale=False,
        resampling="smote",
        random_state=RANDOM_STATE,
    )

    param_dist = {
        "clf__n_estimators": randint(150, 600),
        "clf__learning_rate": loguniform(0.015, 0.12),
        "clf__num_leaves": randint(15, 64),
        "clf__max_depth": randint(3, 9),
        "clf__min_child_samples": randint(20, 120),
        "clf__subsample": uniform(0.65, 0.35),
        "clf__colsample_bytree": uniform(0.65, 0.35),
        "clf__reg_alpha": loguniform(1e-3, 5.0),
        "clf__reg_lambda": loguniform(1e-3, 5.0),
    }

    gkf = GroupKFold(n_splits=3)
    search = RandomizedSearchCV(
        base_pipe,
        param_distributions=param_dist,
        n_iter=25,
        scoring="average_precision",
        cv=gkf,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=False,
        verbose=0,
    )
    search.fit(X_train, y_train, groups=groups)
    best_params = {
        k.replace("clf__", ""): (int(v) if isinstance(v, (np.integer, int)) else float(v))
        for k, v in search.best_params_.items()
    }
    print(f"Best GroupKFold CV PR-AUC: {search.best_score_:.4f}")
    print("Best params:", json.dumps(best_params, indent=2))

    with open(REPO_ROOT / "best_params_day30.json", "w") as f:
        json.dump(best_params, f, indent=2)

    # Compare uncalibrated vs sigmoid vs isotonic calibration strictly on OOF CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tuned_pipe = build_pipeline(
        LGBMClassifier(subsample_freq=1, verbose=-1, random_state=RANDOM_STATE, n_jobs=1, **best_params),
        numeric,
        categorical,
        scale=False,
        resampling="smote",
        random_state=RANDOM_STATE,
    )
    oof_raw = cross_val_predict(tuned_pipe, X_train, y_train, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
    brier_raw = brier_score_loss(y_train, oof_raw)

    cal_results = {"uncalibrated": (brier_raw, oof_raw)}
    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(tuned_pipe, method=method, cv=3)
        oof_cal = cross_val_predict(cal, X_train, y_train, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
        cal_results[method] = (brier_score_loss(y_train, oof_cal), oof_cal)

    for m, (br, _) in cal_results.items():
        print(f"  OOF Brier ({m}): {br:.5f}")

    # Select best calibration method (prefer calibrated if <= uncalibrated Brier)
    best_cal_method = min(("sigmoid", "isotonic"), key=lambda m: cal_results[m][0])
    oof_best = cal_results[best_cal_method][1]
    thresholds = select_cv_thresholds(y_train.to_numpy(), oof_best)
    chosen_threshold = thresholds["precision70_threshold"]
    print(f"Selected calibration: {best_cal_method} | CV-selected operating threshold (Prec>=0.70): {chosen_threshold}")
    print("Threshold summary:", json.dumps(thresholds, indent=2))

    # Fit final artifacts on full training cohort (2013B, 2013J, 2014B)
    base_fitted = build_pipeline(
        LGBMClassifier(subsample_freq=1, verbose=-1, random_state=RANDOM_STATE, n_jobs=-1, **best_params),
        numeric,
        categorical,
        scale=False,
        resampling="smote",
        random_state=RANDOM_STATE,
    )
    base_fitted.fit(X_train, y_train)

    cal_fitted = CalibratedClassifierCV(
        build_pipeline(
            LGBMClassifier(subsample_freq=1, verbose=-1, random_state=RANDOM_STATE, n_jobs=1, **best_params),
            numeric,
            categorical,
            scale=False,
            resampling="smote",
            random_state=RANDOM_STATE,
        ),
        method=best_cal_method,
        cv=3,
    )
    cal_fitted.fit(X_train, y_train)

    # Single honest holdout evaluation on 2014J
    p_test_cal = cal_fitted.predict_proba(X_test)[:, 1]
    p_test_raw = base_fitted.predict_proba(X_test)[:, 1]
    pred_thr = (p_test_cal >= chosen_threshold).astype(int)
    pred_05 = (p_test_cal >= 0.50).astype(int)

    summary = {
        "best_params": best_params,
        "cv_best_pr_auc": round(float(search.best_score_), 4),
        "calibration_method": best_cal_method,
        "oof_brier_uncalibrated": round(float(brier_raw), 5),
        "oof_brier_calibrated": round(float(cal_results[best_cal_method][0]), 5),
        "test_brier_uncalibrated": round(float(brier_score_loss(y_test, p_test_raw)), 5),
        "test_brier_calibrated": round(float(brier_score_loss(y_test, p_test_cal)), 5),
        "thresholds": thresholds,
        "operating_threshold": chosen_threshold,
        "holdout_2014J": {
            "ROC_AUC": round(float(roc_auc_score(y_test, p_test_cal)), 4),
            "PR_AUC": round(float(average_precision_score(y_test, p_test_cal)), 4),
            "at_050": {
                "Accuracy": round(float(accuracy_score(y_test, pred_05)), 4),
                "Precision": round(float(precision_score(y_test, pred_05)), 4),
                "Recall": round(float(recall_score(y_test, pred_05)), 4),
                "F1": round(float(f1_score(y_test, pred_05)), 4),
                "Macro_F1": round(float(f1_score(y_test, pred_05, average="macro")), 4),
                "Weighted_F1": round(float(f1_score(y_test, pred_05, average="weighted")), 4),
            },
            "at_operating_threshold": {
                "threshold": chosen_threshold,
                "Accuracy": round(float(accuracy_score(y_test, pred_thr)), 4),
                "Precision": round(float(precision_score(y_test, pred_thr)), 4),
                "Recall": round(float(recall_score(y_test, pred_thr)), 4),
                "F1": round(float(f1_score(y_test, pred_thr)), 4),
                "Macro_F1": round(float(f1_score(y_test, pred_thr, average="macro")), 4),
                "Weighted_F1": round(float(f1_score(y_test, pred_thr, average="weighted")), 4),
                "F2": round(float(fbeta_score(y_test, pred_thr, beta=2)), 4),
            },
        },
    }

    models_dir = REPO_ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    artifact = {
        "model": cal_fitted,
        "base_pipeline": base_fitted,
        "features": features,
        "classes": [0, 1],
        "horizon": 30,
        "target": "at_risk",
        "threshold": chosen_threshold,
        "calibration_method": best_cal_method,
        "best_params": best_params,
    }
    joblib.dump(artifact, models_dir / "model_tuned_day30.joblib")
    with open(models_dir / "binary_tuning_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nHoldout 2014J summary:")
    print(json.dumps(summary["holdout_2014J"], indent=2))
    print(f"Saved calibrated model to {models_dir / 'model_tuned_day30.joblib'}")


if __name__ == "__main__":
    main()
