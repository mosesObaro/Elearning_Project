"""
Export script for the E-Learning EWS dashboard prototype (static-JSON data source).

Reads the project's existing feature tables + saved models and writes one JSON
file per dashboard section into data/. The dashboard/frontend HTML fetches
these files directly -- no server involved.

This is deliberately kept as a plain "run once, produce files" script (not a
Flask app) so it can later be gutted into API route handlers for a live
version: the load/score/shape logic below maps 1:1 onto what future routes
would do per-request.

Usage (from repo root, using the project venv):
    .venv/Scripts/python.exe dashboard/backend/export_dashboard_data.py
"""
from __future__ import annotations

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OULAD_DIR = os.path.join(ROOT, "OULAD")
OUT_DIR = os.path.join(os.path.dirname(__file__), "data")
STUDENTS_DIR = os.path.join(OUT_DIR, "students")

RANDOM_STATE = 42
# Selected operating threshold for the binary model (see 03_tuning.ipynb):
# ~70% precision / ~84% recall on the held-out 2014J cohort.
BINARY_OPERATING_THRESHOLD = 0.385
N_PROFILE_STUDENTS = 10
N_TABLE_PER_TIER = 25

# Cleans ColumnTransformer output names ("num__foo", "cat__bar_Value") for display.
FEATURE_LABELS = {
    "num_of_prev_attempts": "Number of previous attempts",
    "studied_credits": "Credits studied this presentation",
    "reg_date": "Registration date (days before/after start)",
    "registered_late": "Registered after course start",
    "unregistered_by_cutoff": "Unregistered before day 30",
    "asmt_n_submitted": "Assessments submitted by day 30",
    "asmt_mean_score": "Mean assessment score so far",
    "asmt_min_score": "Lowest assessment score so far",
    "asmt_mean_days_early": "Average days submitted before deadline",
    "asmt_any_late": "Any late submission",
    "asmt_any_banked": "Any banked (reused) submission",
    "vle_total_clicks": "Total VLE clicks (day 0-30)",
    "vle_active_days": "Distinct active days on VLE",
    "vle_distinct_sites": "Distinct VLE resources visited",
    "vle_distinct_activities": "Distinct VLE activity types used",
    "vle_prestart_clicks": "Clicks before course start",
    "vle_clicks_week1": "Week 1 clicks", "vle_clicks_week2": "Week 2 clicks",
    "vle_clicks_week3": "Week 3 clicks", "vle_clicks_week4": "Week 4 clicks",
    "vle_clicks_last7": "Clicks in the last 7 days",
    "vle_active_days_last7": "Active days in the last 7 days",
    "vle_click_trend": "Click trend (rising/falling)",
    "vle_clicks_forumng": "Discussion forum clicks",
    "vle_clicks_homepage": "Homepage clicks",
    "vle_clicks_oucontent": "Course content clicks",
    "vle_clicks_quiz": "Quiz clicks",
    "vle_clicks_resource": "Resource file clicks",
    "vle_clicks_subpage": "Subpage clicks",
    "vle_clicks_url": "External link clicks",
    "gender": "Gender", "region": "Region", "highest_education": "Prior education",
    "imd_band": "Deprivation band (IMD)", "age_band": "Age band",
    "disability": "Disability status", "code_module": "Module",
}

# Rule-of-thumb plain-English cards for the Feature Importance page. Keyed by
# feature-name substring so it survives minor SHAP ranking reshuffles.
INTERPRETATION_LIBRARY = [
    ("vle_clicks_week1", "vle_clicks_week2", "vle_total_clicks",
     "Initial VLE Interaction Volume",
     "Students with low click counts in the first weeks of the module carry a "
     "substantially higher baseline probability of withdrawal or failure."),
    ("asmt_any_late", "asmt_mean_days_early", "asmt_n_submitted",
     "Assignment Submission Timeliness",
     "Submitting the first continuous assessment (TMA1) late or missing it "
     "entirely is one of the strongest single predictors of a poor outcome."),
    ("vle_clicks_forumng",
     "Forum Activity & Peer Engagement",
     "Active participation in module discussion forums (reading and posting) "
     "correlates with stronger academic performance."),
    ("asmt_mean_score", "asmt_min_score",
     "Early Assessment Performance",
     "Low scores on the earliest assessments are a direct signal that a "
     "student is struggling with the material, independent of engagement."),
    ("unregistered_by_cutoff", "registered_late",
     "Registration Timing",
     "Late registration and early unregistration are strong administrative "
     "signals of disengagement risk."),
    ("num_of_prev_attempts",
     "Prior Attempts at the Module",
     "Students repeating a module carry different risk patterns than "
     "first-time takers."),
]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_models():
    bin_path = os.path.join(ROOT, "models", "model_tuned_day30.joblib")
    if not os.path.exists(bin_path):
        bin_path = os.path.join(ROOT, "model_tuned_day30.joblib")
    mc_path = os.path.join(ROOT, "models", "model_multiclass_day30.joblib")
    if not os.path.exists(mc_path):
        mc_path = os.path.join(ROOT, "model_multiclass_day30.joblib")
    binary = joblib.load(bin_path)
    multiclass = joblib.load(mc_path)
    return binary, multiclass


def load_features():
    p30 = os.path.join(ROOT, "data", "features_day30.parquet")
    if not os.path.exists(p30):
        p30 = os.path.join(ROOT, "features_day30.parquet")
    p90 = os.path.join(ROOT, "data", "features_day90.parquet")
    if not os.path.exists(p90):
        p90 = os.path.join(ROOT, "features_day90.parquet")
    day30 = pd.read_parquet(p30)
    day90 = pd.read_parquet(p90)
    return day30, day90


def score_all(df: pd.DataFrame, binary: dict, multiclass: dict) -> pd.DataFrame:
    Xb = df[binary["features"]]
    Xm = df[multiclass["features"]]
    risk_score = binary["model"].predict_proba(Xb)[:, 1]
    mc_proba = multiclass["model"].predict_proba(Xm)
    mc_classes = multiclass["classes"]
    mc_pred = np.array(mc_classes)[mc_proba.argmax(axis=1)]

    out = df[["code_module", "code_presentation", "id_student", "gender",
              "age_band", "highest_education", "disability",
              "num_of_prev_attempts", "final_result"]].copy()
    out["risk_score"] = risk_score
    out["risk_tier"] = pd.cut(risk_score, bins=[-1, 0.40, 0.70, 2],
                              labels=["low", "med", "high"])
    out["mc_predicted"] = mc_pred
    for i, c in enumerate(mc_classes):
        out[f"mc_prob_{c.lower()}"] = mc_proba[:, i]

    # RF binary at-risk view, for a like-for-like comparison with the LightGBM
    # binary model: collapse the 4-class probabilities onto the same at_risk
    # definition (Fail or Withdrawn) rather than training a separate model.
    rf_risk_score = out["mc_prob_fail"] + out["mc_prob_withdrawn"]
    out["rf_risk_score"] = rf_risk_score
    out["rf_risk_tier"] = pd.cut(rf_risk_score, bins=[-1, 0.40, 0.70, 2],
                                 labels=["low", "med", "high"])

    # weekly-average clicks/wk over the day-30 window -> engagement bucket
    wk_cols = [c for c in df.columns if c.startswith("vle_clicks_week")]
    avg_wk_clicks = df[wk_cols].mean(axis=1)
    out["avg_weekly_clicks"] = avg_wk_clicks
    q = avg_wk_clicks.quantile([0.25, 0.5, 0.75])
    def bucket(v):
        if v <= q[0.25]:
            return "Very Low"
        if v <= q[0.5]:
            return "Low"
        if v <= q[0.75]:
            return "Moderate"
        return "High"
    out["engagement_level"] = avg_wk_clicks.apply(bucket)
    return out


# ---------------------------------------------------------------------------
# Section 1: Course Overview
# ---------------------------------------------------------------------------
def build_cohort(day30: pd.DataFrame, scored: pd.DataFrame) -> dict:
    n = len(day30)
    
    # 4-class counts (Pass, Withdrawn, Fail, Distinction)
    c4_labels = ["Pass", "Withdrawn", "Fail", "Distinction"]
    c4_counts = [int(day30["final_result"].value_counts().get(c, 0)) for c in c4_labels]
    c4_pct = [round(v / n * 100, 1) for v in c4_counts]

    # 3-class counts (Distinction merged into Pass)
    res_3c = day30["final_result"].replace({"Distinction": "Pass"})
    c3_labels = ["Pass (incl. Distinction)", "Withdrawn", "Fail"]
    c3_counts = [int(res_3c.value_counts().get("Pass", 0)),
                 int(res_3c.value_counts().get("Withdrawn", 0)),
                 int(res_3c.value_counts().get("Fail", 0))]
    c3_pct = [round(v / n * 100, 1) for v in c3_counts]

    # 2-class counts (Safe vs At-Risk)
    res_2c = day30["final_result"].replace({
        "Pass": "Safe / Pass",
        "Distinction": "Safe / Pass",
        "Withdrawn": "At-Risk",
        "Fail": "At-Risk"
    })
    c2_labels = ["Safe / Pass", "At-Risk (Fail + Withdrawn)"]
    c2_counts = [int(res_2c.value_counts().get("Safe / Pass", 0)),
                 int(res_2c.value_counts().get("At-Risk", 0))]
    c2_pct = [round(v / n * 100, 1) for v in c2_counts]

    pass_rate = (day30["final_result"].value_counts().get("Pass", 0) + 
                 day30["final_result"].value_counts().get("Distinction", 0)) / n * 100
    withdrawal_rate = day30["final_result"].value_counts().get("Withdrawn", 0) / n * 100

    assess = pd.read_csv(os.path.join(OULAD_DIR, "studentAssessment.csv"), na_values=["?"])
    avg_score = float(assess["score"].mean())

    def outcome_breakdown(col: str, bands: list, labels: list = None) -> dict:
        demo = (day30.groupby([col, "final_result"], observed=True)
                .size().unstack(fill_value=0))
        return {
            "bands": labels or bands,
            # Legacy default
            "pass": [int((demo.loc[b, "Pass"] if "Pass" in demo.columns else 0) + 
                         (demo.loc[b, "Distinction"] if "Distinction" in demo.columns else 0)) if b in demo.index else 0
                     for b in bands],
            "withdrawal": [int(demo.loc[b, "Withdrawn"]) if (b in demo.index and "Withdrawn" in demo.columns) else 0
                          for b in bands],
            "fail": [int(demo.loc[b, "Fail"]) if (b in demo.index and "Fail" in demo.columns) else 0
                    for b in bands],
            # 4-class
            "class4": {
                "Pass": [int(demo.loc[b, "Pass"]) if (b in demo.index and "Pass" in demo.columns) else 0 for b in bands],
                "Distinction": [int(demo.loc[b, "Distinction"]) if (b in demo.index and "Distinction" in demo.columns) else 0 for b in bands],
                "Withdrawn": [int(demo.loc[b, "Withdrawn"]) if (b in demo.index and "Withdrawn" in demo.columns) else 0 for b in bands],
                "Fail": [int(demo.loc[b, "Fail"]) if (b in demo.index and "Fail" in demo.columns) else 0 for b in bands],
            },
            # 3-class
            "class3": {
                "Pass (incl. Distinction)": [int((demo.loc[b, "Pass"] if "Pass" in demo.columns else 0) + 
                                                 (demo.loc[b, "Distinction"] if "Distinction" in demo.columns else 0)) if b in demo.index else 0 for b in bands],
                "Withdrawn": [int(demo.loc[b, "Withdrawn"]) if (b in demo.index and "Withdrawn" in demo.columns) else 0 for b in bands],
                "Fail": [int(demo.loc[b, "Fail"]) if (b in demo.index and "Fail" in demo.columns) else 0 for b in bands],
            },
            # 2-class
            "class2": {
                "Safe / Pass": [int((demo.loc[b, "Pass"] if "Pass" in demo.columns else 0) + 
                                    (demo.loc[b, "Distinction"] if "Distinction" in demo.columns else 0)) if b in demo.index else 0 for b in bands],
                "At-Risk (Fail + Withdrawn)": [int((demo.loc[b, "Fail"] if "Fail" in demo.columns else 0) + 
                                                   (demo.loc[b, "Withdrawn"] if "Withdrawn" in demo.columns else 0)) if b in demo.index else 0 for b in bands],
            }
        }

    demographics = {
        "by_age": outcome_breakdown("age_band", ["0-35", "35-55", "55<="]),
        "by_gender": outcome_breakdown("gender", ["F", "M"], labels=["Female", "Male"]),
    }

    return {
        "total_enrolled": int(n),
        "pass_rate": round(pass_rate, 1),
        "withdrawal_rate": round(withdrawal_rate, 1),
        "avg_assessment_score": round(avg_score, 1),
        "outcomes_framing": {
            "3class": {
                "labels": c3_labels,
                "percentages": c3_pct,
                "counts": c3_counts
            },
            "2class": {
                "labels": c2_labels,
                "percentages": c2_pct,
                "counts": c2_counts
            },
            "4class": {
                "labels": c4_labels,
                "percentages": c4_pct,
                "counts": c4_counts
            },
        },
        "outcomes": {
            "labels": c3_labels,
            "percentages": c3_pct,
            "counts": c3_counts,
        },
        "demographics": demographics,
    }


# ---------------------------------------------------------------------------
# Section 2: Engagement Analytics
# ---------------------------------------------------------------------------
def build_engagement(day90: pd.DataFrame) -> dict:
    n_weeks = 12
    wk_cols = [f"vle_clicks_week{i}" for i in range(1, n_weeks + 1)]
    weekly_avg = day90[wk_cols].mean().round(1)

    activity_cols = ["vle_clicks_forumng", "vle_clicks_oucontent", "vle_clicks_quiz",
                     "vle_clicks_homepage", "vle_clicks_resource",
                     "vle_clicks_subpage", "vle_clicks_url"]
    activity_totals = day90[activity_cols].sum()
    activity_share = (activity_totals / activity_totals.sum() * 100).round(1)

    weekly = day90[wk_cols].to_numpy()
    last_active_week = np.zeros(len(day90), dtype=int)
    zero_streak = np.zeros(len(day90), dtype=int)
    for i in range(len(day90)):
        row = weekly[i]
        nonzero = np.nonzero(row)[0]
        last_active_week[i] = int(nonzero[-1] + 1) if len(nonzero) else 0
        zero_streak[i] = n_weeks - last_active_week[i]

    total_clicks = day90["vle_total_clicks"]
    quintile = pd.qcut(total_clicks.rank(method="first"), 5,
                       labels=["Q1 (Lowest 20%)", "Q2 (Low 20%)", "Q3 (Mid 20%)",
                               "Q4 (High 20%)", "Q5 (Highest 20%)"])

    alerts = day90.assign(
        last_active_week=last_active_week, zero_streak=zero_streak,
        quintile=quintile,
    )
    alerts = alerts[alerts["zero_streak"] >= 2].copy()
    alerts["status"] = np.where(alerts["zero_streak"] >= 3, "Critical Drop-off",
                                "Action Required")
    alerts = alerts.sort_values(["zero_streak", "vle_total_clicks"],
                                ascending=[False, True]).head(15)

    disengagement = [
        {
            "student_id": int(r.id_student),
            "module": r.code_module,
            "zero_weeks": int(r.zero_streak),
            "last_active_week": int(r.last_active_week),
            "quintile": str(r.quintile),
            "status": r.status,
        }
        for r in alerts.itertuples()
    ]

    return {
        "weekly_trend": {
            "labels": [f"W{i}" for i in range(1, n_weeks + 1)],
            "avg_clicks": [float(v) for v in weekly_avg.values],
        },
        "vle_resource_share": {
            "labels": [c.replace("vle_clicks_", "") for c in activity_cols],
            "percentages": [float(v) for v in activity_share.values],
        },
        "disengagement_alerts": disengagement,
    }


# ---------------------------------------------------------------------------
# Section 3: Predictive Insights
# ---------------------------------------------------------------------------
def build_predictions(scored: pd.DataFrame) -> dict:
    rng = np.random.RandomState(RANDOM_STATE)

    rows = []
    for tier in ["high", "med", "low"]:
        pool = scored[scored["risk_tier"] == tier]
        take = min(N_TABLE_PER_TIER, len(pool))
        sample = pool.sample(take, random_state=rng)
        rows.append(sample)
    table = pd.concat(rows).sort_values("risk_score", ascending=False)

    bins = [0, 20, 40, 60, 80, 100]
    hist, _ = np.histogram(scored["risk_score"] * 100, bins=bins)
    rf_hist, _ = np.histogram(scored["rf_risk_score"] * 100, bins=bins)

    mc_counts = scored["mc_predicted"].value_counts()
    mc_3c = scored["mc_predicted"].replace({"Distinction": "Pass (incl. Distinction)", "Pass": "Pass (incl. Distinction)"}).value_counts()
    mc_2c = scored["mc_predicted"].replace({"Pass": "Safe / Pass", "Distinction": "Safe / Pass", "Fail": "At-Risk (Fail + Withdrawn)", "Withdrawn": "At-Risk (Fail + Withdrawn)"}).value_counts()

    table_records = []
    for r in table.itertuples():
        actual_4c = str(r.final_result)
        actual_3c = "Pass (incl. Distinction)" if actual_4c in ("Pass", "Distinction") else actual_4c
        actual_2c = "Safe / Pass" if actual_4c in ("Pass", "Distinction") else "At-Risk (Fail + Withdrawn)"

        pred_4c = str(r.mc_predicted)
        pred_3c = "Pass (incl. Distinction)" if pred_4c in ("Pass", "Distinction") else pred_4c
        pred_2c = "Safe / Pass" if pred_4c in ("Pass", "Distinction") else "At-Risk (Fail + Withdrawn)"

        table_records.append({
            "student_id": int(r.id_student),
            "module": r.code_module,
            "final_result": r.final_result,
            "final_result_4class": actual_4c,
            "final_result_3class": actual_3c,
            "final_result_2class": actual_2c,
            "predicted_4class": pred_4c,
            "predicted_3class": pred_3c,
            "predicted_2class": pred_2c,
            "risk_score": round(float(r.risk_score), 3),
            "risk_tier": str(r.risk_tier),
            "rf_risk_score": round(float(r.rf_risk_score), 3),
            "rf_risk_tier": str(r.rf_risk_tier),
            "mc_predicted": r.mc_predicted,
            "mc_probabilities": {
                "fail": round(float(getattr(r, "mc_prob_fail", 0.0)), 3),
                "pass": round(float(getattr(r, "mc_prob_pass", 0.0)), 3),
                "withdrawn": round(float(getattr(r, "mc_prob_withdrawn", 0.0)), 3),
                "distinction": round(float(getattr(r, "mc_prob_distinction", 0.0)), 3),
            },
            "engagement_level": r.engagement_level,
            "avg_weekly_clicks": round(float(r.avg_weekly_clicks), 1),
        })

    return {
        "operating_threshold": BINARY_OPERATING_THRESHOLD,
        "risk_spread": {
            "labels": ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"],
            "counts": [int(v) for v in hist],
        },
        "rf_risk_spread": {
            "labels": ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"],
            "counts": [int(v) for v in rf_hist],
        },
        "mc_distribution": {
            "labels": list(mc_counts.index),
            "counts": [int(v) for v in mc_counts.values],
        },
        "mc_distribution_framing": {
            "4class": {
                "labels": list(mc_counts.index),
                "counts": [int(v) for v in mc_counts.values],
            },
            "3class": {
                "labels": list(mc_3c.index),
                "counts": [int(v) for v in mc_3c.values],
            },
            "2class": {
                "labels": list(mc_2c.index),
                "counts": [int(v) for v in mc_2c.values],
            }
        },
        "students": table_records,
    }


# ---------------------------------------------------------------------------
# Section 4: Feature Importance
# ---------------------------------------------------------------------------
def clean_feature_name(raw: str) -> str:
    name = raw.split("__", 1)[-1]
    for base, label in FEATURE_LABELS.items():
        if name == base or name.startswith(base + "_"):
            suffix = name[len(base):].lstrip("_")
            return f"{label}: {suffix}" if suffix else label
    return name


def top_shap_binary(binary: dict, X: pd.DataFrame, sample_n: int = 400, top_k: int = 15):
    pre = binary["model"].named_steps["pre"]
    clf = binary["model"].named_steps["clf"]
    sample = X.sample(min(sample_n, len(X)), random_state=RANDOM_STATE)
    Xt = pre.transform(sample)
    feat_names = pre.get_feature_names_out()
    explainer = shap.TreeExplainer(clf)
    sv = explainer(Xt, check_additivity=False)
    mean_abs = np.abs(sv.values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    raw_names = [feat_names[i].split("__", 1)[-1] for i in order]
    labels = [clean_feature_name(feat_names[i]) for i in order]
    values = [float(mean_abs[i]) for i in order]
    return raw_names, labels, values


def top_impurity_multiclass(multiclass: dict, top_k: int = 15):
    pre = multiclass["model"].named_steps["pre"]
    clf = multiclass["model"].named_steps["clf"]
    feat_names = pre.get_feature_names_out()
    importances = clf.feature_importances_
    order = np.argsort(importances)[::-1][:top_k]
    return [(clean_feature_name(feat_names[i]), float(importances[i])) for i in order]


def build_feature_importance(binary: dict, multiclass: dict, day30: pd.DataFrame) -> dict:
    Xb = day30[binary["features"]]
    raw_names, binary_labels, binary_values = top_shap_binary(binary, Xb)
    multiclass_top = top_impurity_multiclass(multiclass)

    top_raw_names = " ".join(raw_names).lower()
    cards = []
    for entry in INTERPRETATION_LIBRARY:
        *keys, title, text = entry
        if any(k in top_raw_names for k in keys):
            cards.append({"title": title, "text": text})
        if len(cards) >= 3:
            break

    return {
        "binary": {
            "model_name": "LightGBM (tuned, binary at-risk)",
            "metric": "Mean |SHAP value|",
            "labels": binary_labels,
            "values": binary_values,
        },
        "multiclass": {
            "model_name": "Random Forest (4-class outcome)",
            "metric": "Mean decrease in impurity",
            "labels": [n for n, _ in multiclass_top],
            "values": [v for _, v in multiclass_top],
        },
        "interpretation_cards": cards,
    }


# ---------------------------------------------------------------------------
# Section 5: Student Profile
# ---------------------------------------------------------------------------
def stratified_student_sample(scored: pd.DataFrame, n: int = N_PROFILE_STUDENTS):
    rng = np.random.RandomState(RANDOM_STATE)
    per_tier = {"high": 4, "med": 3, "low": 3}
    picks = []
    for tier, k in per_tier.items():
        pool = scored[scored["risk_tier"] == tier]
        picks.append(pool.sample(min(k, len(pool)), random_state=rng))
    return pd.concat(picks).reset_index(drop=True)


def local_shap_for_students(binary: dict, day30: pd.DataFrame, student_rows: pd.DataFrame,
                            top_k: int = 5):
    """Per-student top SHAP contributors for the binary risk score."""
    keys = ["code_module", "code_presentation", "id_student"]
    idx = day30.set_index(keys).index
    wanted = student_rows.set_index(keys).index
    mask = idx.isin(wanted)
    subset = day30[mask]

    pre = binary["model"].named_steps["pre"]
    clf = binary["model"].named_steps["clf"]
    Xt = pre.transform(subset[binary["features"]])
    feat_names = pre.get_feature_names_out()
    explainer = shap.TreeExplainer(clf)
    sv = explainer(Xt, check_additivity=False)

    out = {}
    for row_i, (_, row) in enumerate(subset.iterrows()):
        vals = sv.values[row_i]
        order = np.argsort(np.abs(vals))[::-1][:top_k]
        out[int(row["id_student"])] = [
            {"feature": clean_feature_name(feat_names[j]),
             "impact": float(vals[j]),
             "direction": "increases risk" if vals[j] > 0 else "decreases risk"}
            for j in order
        ]
    return out


def assessment_timeline_for_student(student_id: int, module: str, presentation: str,
                                    assess: pd.DataFrame, meta: pd.DataFrame) -> list:
    module_assess = meta[(meta["code_module"] == module) &
                         (meta["code_presentation"] == presentation) &
                         (meta["assessment_type"].isin(["TMA", "CMA", "Exam"]))]
    merged = module_assess.merge(assess, on="id_assessment", how="left")

    cohort_median = (merged.groupby("id_assessment")["score"].median())
    student_rows = merged[merged["id_student"] == student_id].sort_values("date")

    timeline = []
    for r in student_rows.itertuples():
        week = int(r.date // 7 + 1) if pd.notna(r.date) else None
        timeline.append({
            "assessment_type": r.assessment_type,
            "week": week,
            "student_score": None if pd.isna(r.score) else float(r.score),
            "cohort_median_score": None if pd.isna(cohort_median.get(r.id_assessment))
                                   else float(cohort_median.get(r.id_assessment)),
            "is_late": bool(pd.notna(r.date_submitted) and pd.notna(r.date)
                            and r.date_submitted > r.date),
        })
    return timeline


def make_interventions(risk_tier: str, engagement_level: str, timeline: list) -> list:
    recs = []
    if engagement_level in ("Very Low", "Low"):
        recs.append({
            "text": "Schedule 1-on-1 academic counseling to address low VLE engagement.",
            "recommended": True,
        })
    late_or_low = [t for t in timeline if t["student_score"] is not None
                   and t["cohort_median_score"] is not None
                   and t["student_score"] < t["cohort_median_score"] - 15]
    if late_or_low:
        worst = min(late_or_low, key=lambda t: t["student_score"])
        recs.append({
            "text": (f"Review {worst['assessment_type']} feedback: student scored "
                     f"{worst['student_score']:.0f}% vs cohort median "
                     f"{worst['cohort_median_score']:.0f}%."),
            "recommended": True,
        })
    if any(t["is_late"] for t in timeline):
        recs.append({
            "text": "Follow up on late assessment submissions before the next deadline.",
            "recommended": True,
        })
    recs.append({
        "text": "Assign to a peer study group for the next assessment.",
        "recommended": risk_tier in ("high", "med"),
    })
    return recs


def build_student_profiles(binary: dict, day30: pd.DataFrame, day90: pd.DataFrame,
                           scored: pd.DataFrame):
    sample = stratified_student_sample(scored)
    shap_lookup = local_shap_for_students(binary, day30, sample)

    assess = pd.read_csv(os.path.join(OULAD_DIR, "studentAssessment.csv"), na_values=["?"])
    meta = pd.read_csv(os.path.join(OULAD_DIR, "assessments.csv"), na_values=["?"])

    day90_keys = day90.set_index(["code_module", "code_presentation", "id_student"])
    wk8_cols = [f"vle_clicks_week{i}" for i in range(1, 9)]
    cohort_avg_wk = day90[wk8_cols].mean()

    index_entries = []
    for r in sample.itertuples():
        sid = int(r.id_student)
        key = (r.code_module, r.code_presentation, sid)
        d90_row = day90_keys.loc[key] if key in day90_keys.index else None
        student_wk = ([float(d90_row[c]) for c in wk8_cols] if d90_row is not None
                      else [0.0] * 8)

        timeline = assessment_timeline_for_student(sid, r.code_module, r.code_presentation,
                                                    assess, meta)

        actual_4c = str(r.final_result)
        actual_3c = "Pass (incl. Distinction)" if actual_4c in ("Pass", "Distinction") else actual_4c
        actual_2c = "Safe / Pass" if actual_4c in ("Pass", "Distinction") else "At-Risk (Fail + Withdrawn)"

        pred_4c = str(r.mc_predicted)
        pred_3c = "Pass (incl. Distinction)" if pred_4c in ("Pass", "Distinction") else pred_4c
        pred_2c = "Safe / Pass" if pred_4c in ("Pass", "Distinction") else "At-Risk (Fail + Withdrawn)"

        profile = {
            "student_id": sid,
            "module": r.code_module,
            "presentation": r.code_presentation,
            "gender": r.gender,
            "age_band": r.age_band,
            "highest_education": r.highest_education,
            "disability": r.disability,
            "num_of_prev_attempts": int(r.num_of_prev_attempts),
            "final_result": r.final_result,
            "final_result_4class": actual_4c,
            "final_result_3class": actual_3c,
            "final_result_2class": actual_2c,
            "predicted_4class": pred_4c,
            "predicted_3class": pred_3c,
            "predicted_2class": pred_2c,
            "risk_score": round(float(r.risk_score), 3),
            "risk_tier": str(r.risk_tier),
            "rf_risk_score": round(float(r.rf_risk_score), 3),
            "rf_risk_tier": str(r.rf_risk_tier),
            "mc_predicted": r.mc_predicted,
            "engagement_level": r.engagement_level,
            "weekly_trajectory": {
                "weeks": list(range(1, 9)),
                "student_clicks": student_wk,
                "cohort_avg_clicks": [round(float(cohort_avg_wk[c]), 1) for c in wk8_cols],
            },
            "assessment_timeline": timeline,
            "top_shap_factors": shap_lookup.get(sid, []),
        }
        profile["interventions"] = make_interventions(
            profile["risk_tier"], profile["engagement_level"], timeline)

        with open(os.path.join(STUDENTS_DIR, f"{sid}.json"), "w") as f:
            json.dump(profile, f, indent=2)

        index_entries.append({
            "student_id": sid, "module": r.code_module,
            "risk_tier": str(r.risk_tier), "risk_score": round(float(r.risk_score), 3),
            "final_result": r.final_result,
            "final_result_4class": actual_4c,
            "final_result_3class": actual_3c,
            "final_result_2class": actual_2c,
        })

    with open(os.path.join(STUDENTS_DIR, "index.json"), "w") as f:
        json.dump(index_entries, f, indent=2)

    return index_entries


# ---------------------------------------------------------------------------
def main():
    os.makedirs(STUDENTS_DIR, exist_ok=True)

    log("Loading models + features...")
    binary, multiclass = load_models()
    day30, day90 = load_features()

    log("Scoring cohort with both models...")
    scored = score_all(day30, binary, multiclass)

    log("Building cohort.json...")
    with open(os.path.join(OUT_DIR, "cohort.json"), "w") as f:
        json.dump(build_cohort(day30, scored), f, indent=2)

    log("Building engagement.json...")
    with open(os.path.join(OUT_DIR, "engagement.json"), "w") as f:
        json.dump(build_engagement(day90), f, indent=2)

    log("Building predictions.json...")
    with open(os.path.join(OUT_DIR, "predictions.json"), "w") as f:
        json.dump(build_predictions(scored), f, indent=2)

    log("Building feature_importance.json (SHAP for binary, impurity for RF)...")
    with open(os.path.join(OUT_DIR, "feature_importance.json"), "w") as f:
        json.dump(build_feature_importance(binary, multiclass, day30), f, indent=2)

    log(f"Building {N_PROFILE_STUDENTS} student profile files...")
    entries = build_student_profiles(binary, day30, day90, scored)
    for e in entries:
        log(f"  {e['student_id']}  tier={e['risk_tier']}  actual={e['final_result']}")

    log("Done. Output written to", OUT_DIR)


if __name__ == "__main__":
    sys.exit(main())
