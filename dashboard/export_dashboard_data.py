"""
Export script for the E-Learning EWS dashboard (remediated, leak-free static JSON data source).

Key audit guarantees implemented:
  1. Held-Out Evaluation Integrity: Predictive scoring (predictions.json, students/*.json,
     feature_importance.json) runs STRICTLY on the held-out 2014J test cohort (N = 11,260),
     eliminating in-sample training predictions from the dashboard.
  2. Strict Day-30 Temporal Isolation: Student assessment timelines and weekly click trajectories
     are filtered strictly to t <= 30 (TMA/CMA due & submitted <= Day 30; Weeks 1-4 clicks).
     No post-Day-30 assessments or final Exam scores leak into profiles or interventions.
  3. Exact Risk-Tier Boundaries: Uses right=False intervals: Low [0, 0.40), Medium [0.40, 0.70),
     High [0.70, 1.0], plus explicit alert_flag from the CV-tuned operating_threshold.
  4. Genuine TreeSHAP & SHAP-Driven Prescriptive Engine: Computes exact additive TreeSHAP
     (check_additivity=True) for BOTH binary calibrated LightGBM (via base_pipeline) and
     3-class SMOTE Random Forest, and programmatically links positive local SHAP drivers
     to Table 3.3 pedagogical interventions, channels, and urgency SLAs.
  5. Clean Export Directory: Purges stale student JSON files before writing fresh profiles.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

DASHBOARD_DIR = Path(__file__).resolve().parent
ROOT = DASHBOARD_DIR.parent
OULAD_DIR = ROOT / "OULAD"
OUT_DIR = DASHBOARD_DIR / "data"
STUDENTS_DIR = OUT_DIR / "students"

RANDOM_STATE = 42
CUTOFF_DAY = 30
EVAL_PRESENTATION = "2014J"
N_PROFILE_STUDENTS = 15
N_TABLE_PER_TIER = 25

FEATURE_LABELS = {
    "num_of_prev_attempts": "Number of previous attempts",
    "studied_credits": "Credits studied this presentation",
    "reg_date": "Registration date (days before/after start)",
    "registered_late": "Registered after course start",
    "asmt_n_submitted": "Assessments submitted by day 30",
    "asmt_mean_score": "Mean assessment score (day 0-30)",
    "asmt_min_score": "Lowest assessment score (day 0-30)",
    "asmt_mean_days_early": "Average days submitted before deadline",
    "asmt_any_late": "Any late submission (day 0-30)",
    "asmt_any_banked": "Any banked (reused) submission",
    "vle_total_clicks": "Total VLE clicks (day 0-30)",
    "vle_active_days": "Distinct active days on VLE",
    "vle_distinct_sites": "Distinct VLE resources visited",
    "vle_distinct_activities": "Distinct VLE activity types used",
    "vle_prestart_clicks": "Clicks before course start",
    "vle_clicks_week1": "Week 1 clicks",
    "vle_clicks_week2": "Week 2 clicks",
    "vle_clicks_week3": "Week 3 clicks",
    "vle_clicks_week4": "Week 4 clicks",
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
    "vle_clicks_rel_cohort": "Relative VLE clicks vs cohort mean",
    "vle_clicks_per_active_day": "VLE clicks per active day",
    "gender": "Gender",
    "region": "Region",
    "highest_education": "Prior education",
    "imd_band": "Deprivation band (IMD)",
    "age_band": "Age band",
    "disability": "Disability status",
    "code_module": "Module",
}

INTERPRETATION_LIBRARY = [
    ("vle_clicks_rel_cohort", "vle_clicks_week4", "vle_clicks_last7", "vle_total_clicks",
     "Relative & Recent VLE Engagement",
     "Students whose click volume lags behind their module cohort mean or drops during Week 4 carry a substantially higher probability of failure or withdrawal."),
    ("asmt_n_submitted", "asmt_any_late", "asmt_mean_days_early",
     "Early Assessment Submission Timeliness",
     "Missing or submitting the first continuous assessments (TMA/CMA due by Day 30) late is one of the strongest early behavioral signals of disengagement."),
    ("asmt_mean_score", "asmt_min_score",
     "Early Assessment Mastery",
     "Low early coursework scores directly diagnose academic comprehension struggle independent of portal login frequency."),
    ("vle_clicks_forumng", "vle_active_days",
     "Study Regularity & Peer Interaction",
     "Consistent active study days and discussion forum participation reflect stronger academic and social integration."),
    ("num_of_prev_attempts", "studied_credits", "highest_education",
     "Prior Preparation & Credit Load",
     "Heavy credit loads, repeated module attempts, and non-standard prior qualifications elevate baseline support needs."),
]


def log(*a):
    print(*a, flush=True)


def load_models():
    bin_path = ROOT / "models" / "model_tuned_day30.joblib"
    mc_path = ROOT / "models" / "model_multiclass_day30.joblib"
    binary = joblib.load(bin_path)
    multiclass = joblib.load(mc_path)
    return binary, multiclass


def load_features():
    day30 = pd.read_parquet(ROOT / "data" / "features_day30.parquet")
    day90 = pd.read_parquet(ROOT / "data" / "features_day90.parquet")
    return day30, day90


def clean_feature_name(raw: str) -> str:
    name = raw.split("__", 1)[-1]
    # Exact match first so vle_active_days_last7 does not match vle_active_days prefix
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    for base, label in sorted(FEATURE_LABELS.items(), key=lambda kv: len(kv[0]), reverse=True):
        if name.startswith(base + "_"):
            suffix = name[len(base) + 1:]
            return f"{label}: {suffix}"
    return name


def base_feature_key(raw: str) -> str:
    return raw.split("__", 1)[-1]


def score_holdout(df_eval: pd.DataFrame, binary: dict, multiclass: dict) -> pd.DataFrame:
    """Score strictly the held-out 2014J cohort using exact right=False tier cutoffs."""
    Xb = df_eval[binary["features"]]
    Xm = df_eval[multiclass["features"]]
    risk_score = binary["model"].predict_proba(Xb)[:, 1]
    mc_proba = multiclass["model"].predict_proba(Xm)
    mc_classes = multiclass["classes"]
    mc_pred = np.array(mc_classes)[mc_proba.argmax(axis=1)]
    op_thr = float(binary.get("threshold", 0.385))

    out = df_eval[[
        "code_module", "code_presentation", "id_student", "gender",
        "age_band", "highest_education", "disability",
        "num_of_prev_attempts", "final_result", "outcome_3class",
    ]].copy()
    out["risk_score"] = risk_score
    out["alert_flag"] = risk_score >= op_thr
    # Exact right=False boundaries: Low [0, 0.40), Med [0.40, 0.70), High [0.70, 1.0]
    out["risk_tier"] = pd.cut(
        risk_score, bins=[0.0, 0.40, 0.70, 1.01], right=False, labels=["low", "med", "high"]
    )
    out["mc_predicted"] = mc_pred
    for i, c in enumerate(mc_classes):
        out[f"mc_prob_{c.lower()}"] = mc_proba[:, i]

    rf_risk_score = out["mc_prob_fail"] + out["mc_prob_withdrawn"]
    out["rf_risk_score"] = rf_risk_score
    out["rf_risk_tier"] = pd.cut(
        rf_risk_score, bins=[0.0, 0.40, 0.70, 1.01], right=False, labels=["low", "med", "high"]
    )

    wk_cols = [f"vle_clicks_week{i}" for i in range(1, 5)]
    avg_wk_clicks = df_eval[wk_cols].mean(axis=1)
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
# Section 1: Course Overview (Descriptive Historical Cohort + Held-Out Count)
# ---------------------------------------------------------------------------
def build_cohort(day30: pd.DataFrame, eval_count: int) -> dict:
    n = len(day30)
    c4_labels = ["Pass", "Withdrawn", "Fail", "Distinction"]
    vc4 = day30["final_result"].value_counts()
    c4_counts = [int(vc4.get(c, 0)) for c in c4_labels]
    c4_pct = [round(v / n * 100, 1) for v in c4_counts]

    res_3c = day30["final_result"].replace({"Distinction": "Pass"})
    vc3 = res_3c.value_counts()
    c3_labels = ["Pass (incl. Distinction)", "Withdrawn", "Fail"]
    c3_counts = [int(vc3.get("Pass", 0)), int(vc3.get("Withdrawn", 0)), int(vc3.get("Fail", 0))]
    c3_pct = [round(v / n * 100, 1) for v in c3_counts]

    c2_labels = ["Safe / Pass", "At-Risk (Fail + Withdrawn)"]
    c2_counts = [c3_counts[0], c3_counts[1] + c3_counts[2]]
    c2_pct = [round(v / n * 100, 1) for v in c2_counts]

    pass_rate = c3_counts[0] / n * 100
    withdrawal_rate = c3_counts[1] / n * 100

    assess = pd.read_csv(OULAD_DIR / "studentAssessment.csv", na_values=["?"])
    meta = pd.read_csv(OULAD_DIR / "assessments.csv", na_values=["?"])
    merged = assess.merge(meta, on="id_assessment", how="left")
    day30_asmt = merged[
        merged["assessment_type"].isin(["TMA", "CMA"])
        & (merged["date"] <= CUTOFF_DAY)
        & (merged["date_submitted"] <= CUTOFF_DAY)
    ]
    avg_score_day30 = float(day30_asmt["score"].mean())
    avg_score_full = float(assess["score"].mean())

    def outcome_breakdown(col: str, bands: list, labels: list | None = None) -> dict:
        demo = day30.groupby([col, "final_result"], observed=True).size().unstack(fill_value=0)

        def g(b, c):
            return int(demo.loc[b, c]) if (b in demo.index and c in demo.columns) else 0

        return {
            "bands": labels or bands,
            "pass": [g(b, "Pass") + g(b, "Distinction") for b in bands],
            "withdrawal": [g(b, "Withdrawn") for b in bands],
            "fail": [g(b, "Fail") for b in bands],
            "class4": {
                "Pass": [g(b, "Pass") for b in bands],
                "Distinction": [g(b, "Distinction") for b in bands],
                "Withdrawn": [g(b, "Withdrawn") for b in bands],
                "Fail": [g(b, "Fail") for b in bands],
            },
            "class3": {
                "Pass (incl. Distinction)": [g(b, "Pass") + g(b, "Distinction") for b in bands],
                "Withdrawn": [g(b, "Withdrawn") for b in bands],
                "Fail": [g(b, "Fail") for b in bands],
            },
            "class2": {
                "Safe / Pass": [g(b, "Pass") + g(b, "Distinction") for b in bands],
                "At-Risk (Fail + Withdrawn)": [g(b, "Fail") + g(b, "Withdrawn") for b in bands],
            },
        }

    return {
        "total_enrolled": int(n),
        "eval_cohort": EVAL_PRESENTATION,
        "eval_enrolled": int(eval_count),
        "pass_rate": round(pass_rate, 1),
        "withdrawal_rate": round(withdrawal_rate, 1),
        "avg_assessment_score": round(avg_score_day30, 1),
        "avg_assessment_score_full_term": round(avg_score_full, 1),
        "outcomes_framing": {
            "3class": {"labels": c3_labels, "percentages": c3_pct, "counts": c3_counts},
            "2class": {"labels": c2_labels, "percentages": c2_pct, "counts": c2_counts},
            "4class": {"labels": c4_labels, "percentages": c4_pct, "counts": c4_counts},
        },
        "outcomes": {"labels": c3_labels, "percentages": c3_pct, "counts": c3_counts},
        "demographics": {
            "by_age": outcome_breakdown("age_band", ["0-35", "35-55", "55<="]),
            "by_gender": outcome_breakdown("gender", ["F", "M"], labels=["Female", "Male"]),
        },
    }


# ---------------------------------------------------------------------------
# Section 2: Engagement Analytics (Held-Out 2014J Cohort, Day-30 & Day-90 Context)
# ---------------------------------------------------------------------------
def build_engagement(day30_eval: pd.DataFrame) -> dict:
    """Strictly Day-30 engagement analytics on held-out 2014J cohort (Weeks 1-4)."""
    n_weeks = 4
    wk_cols = [f"vle_clicks_week{i}" for i in range(1, n_weeks + 1)]
    weekly_avg = day30_eval[wk_cols].mean().round(1)

    activity_cols = [
        "vle_clicks_forumng", "vle_clicks_oucontent", "vle_clicks_quiz",
        "vle_clicks_homepage", "vle_clicks_resource",
        "vle_clicks_subpage", "vle_clicks_url",
    ]
    activity_totals = day30_eval[activity_cols].sum()
    activity_share = (activity_totals / max(1, activity_totals.sum()) * 100).round(1)

    weekly = day30_eval[wk_cols].to_numpy()
    last_active_week = np.zeros(len(day30_eval), dtype=int)
    zero_streak = np.zeros(len(day30_eval), dtype=int)
    for i in range(len(day30_eval)):
        nz = np.nonzero(weekly[i])[0]
        last_active_week[i] = int(nz[-1] + 1) if len(nz) else 0
        zero_streak[i] = n_weeks - last_active_week[i]

    total_clicks = day30_eval["vle_total_clicks"]
    quintile = pd.qcut(
        total_clicks.rank(method="first"),
        5,
        labels=["Q1 (Lowest 20%)", "Q2 (Low 20%)", "Q3 (Mid 20%)", "Q4 (High 20%)", "Q5 (Highest 20%)"],
    )

    alerts = day30_eval.assign(
        last_active_week=last_active_week, zero_streak=zero_streak, quintile=quintile
    )
    alerts = alerts[alerts["zero_streak"] >= 2].copy()
    alerts["status"] = np.where(alerts["zero_streak"] >= 3, "Critical Drop-off", "Action Required")
    alerts = alerts.sort_values(
        ["zero_streak", "vle_total_clicks", "id_student"], ascending=[False, True, True]
    ).drop_duplicates(subset=["code_module", "code_presentation", "id_student"]).head(15)

    disengagement = [
        {
            "student_id": int(r.id_student),
            "module": r.code_module,
            "presentation": r.code_presentation,
            "zero_weeks": int(r.zero_streak),
            "last_active_week": int(r.last_active_week),
            "quintile": str(r.quintile),
            "status": r.status,
        }
        for r in alerts.itertuples()
    ]

    return {
        "cohort": EVAL_PRESENTATION,
        "horizon_days": CUTOFF_DAY,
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
# Section 3: Predictive Insights (Strictly Held-Out 2014J Cohort)
# ---------------------------------------------------------------------------
def build_predictions(scored: pd.DataFrame, operating_threshold: float) -> dict:
    rng = np.random.RandomState(RANDOM_STATE)
    rows = []
    for tier in ["high", "med", "low"]:
        pool = scored[scored["risk_tier"] == tier]
        take = min(N_TABLE_PER_TIER, len(pool))
        rows.append(pool.sample(take, random_state=rng))
    table = pd.concat(rows).sort_values("risk_score", ascending=False)

    # Tier-aligned risk spread bins: [0-20, 20-40) Low; [40-55, 55-70) Med; [70-85, 85-100] High
    bin_edges = [0, 20, 40, 55, 70, 85, 100.01]
    bin_labels = ["0-20%", "20-40%", "40-55%", "55-70%", "70-85%", "85-100%"]
    hist, _ = np.histogram(scored["risk_score"] * 100, bins=bin_edges)
    rf_hist, _ = np.histogram(scored["rf_risk_score"] * 100, bins=bin_edges)

    mc_counts = scored["mc_predicted"].value_counts()
    mc_3c = scored["mc_predicted"].replace({"Pass": "Pass (incl. Distinction)"}).value_counts()
    mc_2c = scored["mc_predicted"].replace({
        "Pass": "Safe / Pass",
        "Fail": "At-Risk (Fail + Withdrawn)",
        "Withdrawn": "At-Risk (Fail + Withdrawn)",
    }).value_counts()

    table_records = []
    for r in table.itertuples():
        actual_4c = str(r.final_result)
        actual_3c = "Pass (incl. Distinction)" if actual_4c in ("Pass", "Distinction") else actual_4c
        actual_2c = "Safe / Pass" if actual_4c in ("Pass", "Distinction") else "At-Risk (Fail + Withdrawn)"

        pred_3c = "Pass (incl. Distinction)" if r.mc_predicted == "Pass" else str(r.mc_predicted)
        pred_2c = "At-Risk (Fail + Withdrawn)" if r.alert_flag else "Safe / Pass"

        table_records.append({
            "student_id": int(r.id_student),
            "module": r.code_module,
            "presentation": r.code_presentation,
            "final_result": r.final_result,
            "final_result_4class": actual_4c,
            "final_result_3class": actual_3c,
            "final_result_2class": actual_2c,
            "predicted_3class": pred_3c,
            "predicted_2class": pred_2c,
            "risk_score": round(float(r.risk_score), 3),
            "risk_tier": str(r.risk_tier),
            "alert_flag": bool(r.alert_flag),
            "rf_risk_score": round(float(r.rf_risk_score), 3),
            "rf_risk_tier": str(r.rf_risk_tier),
            "mc_predicted": str(r.mc_predicted),
            "mc_probabilities": {
                "fail": round(float(getattr(r, "mc_prob_fail", 0.0)), 3),
                "pass": round(float(getattr(r, "mc_prob_pass", 0.0)), 3),
                "withdrawn": round(float(getattr(r, "mc_prob_withdrawn", 0.0)), 3),
            },
            "engagement_level": r.engagement_level,
            "avg_weekly_clicks": round(float(r.avg_weekly_clicks), 1),
        })

    return {
        "eval_cohort": EVAL_PRESENTATION,
        "eval_total": int(len(scored)),
        "operating_threshold": round(float(operating_threshold), 4),
        "risk_spread": {"labels": bin_labels, "counts": [int(v) for v in hist]},
        "rf_risk_spread": {"labels": bin_labels, "counts": [int(v) for v in rf_hist]},
        "mc_distribution": {"labels": list(mc_counts.index), "counts": [int(v) for v in mc_counts.values]},
        "mc_distribution_framing": {
            "3class": {"labels": list(mc_3c.index), "counts": [int(v) for v in mc_3c.values]},
            "2class": {"labels": list(mc_2c.index), "counts": [int(v) for v in mc_2c.values]},
        },
        "students": table_records,
    }


# ---------------------------------------------------------------------------
# Section 4: Feature Importance (Exact TreeSHAP on Both Models, Held-Out 2014J)
# ---------------------------------------------------------------------------
def top_shap_binary(binary: dict, X_eval: pd.DataFrame, sample_n: int = 500, top_k: int = 15):
    base_pipe = binary.get("base_pipeline", binary["model"])
    pre = base_pipe.named_steps["pre"]
    clf = base_pipe.named_steps["clf"]
    sample = X_eval.sample(min(sample_n, len(X_eval)), random_state=RANDOM_STATE)
    Xt = pre.transform(sample)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    feat_names = pre.get_feature_names_out()
    explainer = shap.TreeExplainer(clf)
    sv = explainer(Xt, check_additivity=True)
    mean_abs = np.abs(sv.values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    raw_names = [base_feature_key(feat_names[i]) for i in order]
    labels = [clean_feature_name(feat_names[i]) for i in order]
    values = [round(float(mean_abs[i]), 5) for i in order]
    return raw_names, labels, values


def top_shap_multiclass(multiclass: dict, X_eval: pd.DataFrame, sample_n: int = 300, top_k: int = 15):
    pre = multiclass["model"].named_steps["pre"]
    clf = multiclass["model"].named_steps["clf"]
    sample = X_eval.sample(min(sample_n, len(X_eval)), random_state=RANDOM_STATE)
    Xt = pre.transform(sample)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    feat_names = pre.get_feature_names_out()
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(Xt, check_additivity=True)
    sv_arr = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    mean_abs = np.abs(sv_arr).mean(axis=(0, 2))
    order = np.argsort(mean_abs)[::-1][:top_k]
    labels = [clean_feature_name(feat_names[i]) for i in order]
    values = [round(float(mean_abs[i]), 5) for i in order]
    return labels, values


def build_feature_importance(binary: dict, multiclass: dict, day30_eval: pd.DataFrame) -> dict:
    Xb = day30_eval[binary["features"]]
    Xm = day30_eval[multiclass["features"]]
    raw_names, binary_labels, binary_values = top_shap_binary(binary, Xb)
    mc_labels, mc_values = top_shap_multiclass(multiclass, Xm)

    top_raw_str = " ".join(raw_names).lower()
    cards = []
    for entry in INTERPRETATION_LIBRARY:
        *keys, title, text = entry
        if any(k in top_raw_str for k in keys):
            cards.append({"title": title, "text": text})
        if len(cards) >= 4:
            break

    cal_label = binary.get("calibration_method", "calibrated")
    return {
        "eval_cohort": EVAL_PRESENTATION,
        "binary": {
            "model_name": f"LightGBM (tuned + {cal_label}, binary at-risk)",
            "metric": "Mean |SHAP value| (log-odds)",
            "labels": binary_labels,
            "values": binary_values,
        },
        "multiclass": {
            "model_name": "Random Forest (3-class outcome, SMOTE)",
            "metric": "Mean |SHAP value| (3-class probability)",
            "labels": mc_labels,
            "values": mc_values,
        },
        "interpretation_cards": cards,
    }


# ---------------------------------------------------------------------------
# Section 5: Student Profile (Strict Held-Out 2014J, Day-30 Only, SHAP-Linked)
# ---------------------------------------------------------------------------
def stratified_student_sample(scored: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.RandomState(RANDOM_STATE)
    per_tier = {"high": 6, "med": 5, "low": 4}
    picks = []
    for tier, k in per_tier.items():
        pool = scored[scored["risk_tier"] == tier]
        picks.append(pool.sample(min(k, len(pool)), random_state=rng))
    # Guarantee unique (code_module, code_presentation, id_student)
    return pd.concat(picks).drop_duplicates(subset=["id_student"]).reset_index(drop=True)


def local_shap_for_students(binary: dict, day30_eval: pd.DataFrame, student_rows: pd.DataFrame, top_k: int = 8):
    """Exact per-student TreeSHAP keyed by (code_module, code_presentation, id_student)."""
    keys = ["code_module", "code_presentation", "id_student"]
    merged = student_rows[keys].merge(day30_eval, on=keys, how="left")

    base_pipe = binary.get("base_pipeline", binary["model"])
    pre = base_pipe.named_steps["pre"]
    clf = base_pipe.named_steps["clf"]
    Xt = pre.transform(merged[binary["features"]])
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    feat_names = pre.get_feature_names_out()
    explainer = shap.TreeExplainer(clf)
    sv = explainer(Xt, check_additivity=True)

    out = {}
    for row_i, (_, row) in enumerate(merged.iterrows()):
        vals = sv.values[row_i]
        base_val = float(sv.base_values[row_i])
        order = np.argsort(np.abs(vals))[::-1][:top_k]
        key = (row["code_module"], row["code_presentation"], int(row["id_student"]))
        out[key] = {
            "base_value": round(base_val, 4),
            "factors": [
                {
                    "raw_feature": base_feature_key(feat_names[j]),
                    "feature": clean_feature_name(feat_names[j]),
                    "impact": round(float(vals[j]), 4),
                    "direction": "increases risk" if vals[j] > 0 else "decreases risk",
                }
                for j in order
            ],
        }
    return out


def assessment_timeline_day30(
    student_id: int, module: str, presentation: str, assess: pd.DataFrame, meta: pd.DataFrame
) -> list:
    """Strictly Day-30 observable assessments: TMA/CMA due <= Day 30 AND submitted <= Day 30."""
    mod_meta = meta[
        (meta["code_module"] == module)
        & (meta["code_presentation"] == presentation)
        & (meta["assessment_type"].isin(["TMA", "CMA"]))
        & (meta["date"] <= CUTOFF_DAY)
    ]
    if mod_meta.empty:
        return []
    merged = mod_meta.merge(assess, on="id_assessment", how="left")
    merged = merged[merged["date_submitted"].isna() | (merged["date_submitted"] <= CUTOFF_DAY)]
    cohort_median = merged.groupby("id_assessment")["score"].median()
    student_rows = merged[merged["id_student"] == student_id].sort_values("date")

    timeline = []
    for r in student_rows.itertuples():
        week = int(r.date // 7 + 1) if pd.notna(r.date) else None
        med = cohort_median.get(r.id_assessment)
        timeline.append({
            "assessment_type": r.assessment_type,
            "week": week,
            "due_day": int(r.date) if pd.notna(r.date) else None,
            "student_score": None if pd.isna(r.score) else float(r.score),
            "cohort_median_score": None if pd.isna(med) else float(med),
            "is_late": bool(pd.notna(r.date_submitted) and pd.notna(r.date) and r.date_submitted > r.date),
        })
    return timeline


def make_shap_interventions(
    risk_tier: str, risk_score: float, shap_factors: list[dict], day30_row: pd.Series
) -> list[dict]:
    """Programmatic Table 3.3 Prescriptive Intervention Engine driven by local TreeSHAP drivers."""
    recs: list[dict] = []
    used_categories: set[str] = set()
    high_urg = risk_tier == "high" or risk_score >= 0.70

    # Filter positive (risk-increasing) SHAP drivers in descending order of attribution magnitude
    pos_drivers = [f for f in shap_factors if f["impact"] > 0.02]
    pos_drivers.sort(key=lambda f: f["impact"], reverse=True)

    for drv in pos_drivers:
        raw = drv["raw_feature"]
        lbl = drv["feature"]
        imp = drv["impact"]

        if raw == "asmt_n_submitted" and "asmt_missing" not in used_categories:
            used_categories.add("asmt_missing")
            n_sub = int(day30_row.get("asmt_n_submitted", 0))
            recs.append({
                "trigger_feature": lbl,
                "shap_impact": imp,
                "text": (
                    f"Immediate advisor outreach regarding missing Day-30 coursework "
                    f"({n_sub} assessment(s) submitted); conduct withdrawal/welfare check and extension review."
                ),
                "channel": "Direct Outreach (Phone / Advisor Meeting)" if high_urg else "Email + Advisor Check-In",
                "urgency": "24-48 Hours" if high_urg else "3-5 Days",
                "recommended": True,
            })
        elif raw in ("asmt_mean_score", "asmt_min_score") and "asmt_score" not in used_categories:
            used_categories.add("asmt_score")
            sc = day30_row.get("asmt_mean_score", np.nan)
            sc_txt = f" (Day-30 mean: {sc:.1f}%)" if pd.notna(sc) else ""
            recs.append({
                "trigger_feature": lbl,
                "shap_impact": imp,
                "text": (
                    f"Refer to Departmental Academic Skills / Tutoring Clinic and schedule 1-on-1 "
                    f"formative feedback review{sc_txt}."
                ),
                "channel": "Email + Tutor Referral",
                "urgency": "3-5 Days" if high_urg else "Within 7 Days",
                "recommended": True,
            })
        elif raw in ("asmt_mean_days_early", "asmt_any_late") and "asmt_late" not in used_categories:
            used_categories.add("asmt_late")
            recs.append({
                "trigger_feature": lbl,
                "shap_impact": imp,
                "text": "Provide structured milestone pacing plan and deadline check-in prior to the next TMA/CMA.",
                "channel": "Email + LMS Reminder",
                "urgency": "3-5 Days",
                "recommended": True,
            })
        elif raw == "vle_clicks_forumng" and "forum" not in used_categories:
            used_categories.add("forum")
            recs.append({
                "trigger_feature": lbl,
                "shap_impact": imp,
                "text": "Invite student to structured peer study group and moderated module discussion threads.",
                "channel": "LMS Notification + Peer Group",
                "urgency": "Within 7 Days",
                "recommended": True,
            })
        elif raw == "vle_clicks_quiz" and "quiz" not in used_categories:
            used_categories.add("quiz")
            recs.append({
                "trigger_feature": lbl,
                "shap_impact": imp,
                "text": "Assign low-stakes formative self-assessment quizzes and weekly virtual office hours.",
                "channel": "Weekly Digest / LMS",
                "urgency": "Within 7 Days",
                "recommended": True,
            })
        elif (
            raw.startswith("vle_")
            and "vle_engagement" not in used_categories
        ):
            used_categories.add("vle_engagement")
            rel = day30_row.get("vle_clicks_rel_cohort", np.nan)
            rel_txt = f" ({rel:.2f}x cohort mean)" if pd.notna(rel) else ""
            recs.append({
                "trigger_feature": lbl,
                "shap_impact": imp,
                "text": (
                    f"Initiate LMS re-engagement check-in and digital accessibility audit to address "
                    f"below-cohort portal activity{rel_txt}."
                ),
                "channel": "Direct Outreach / LMS Alert" if high_urg else "LMS Notification",
                "urgency": "24-48 Hours" if high_urg else "Within 5 Days",
                "recommended": True,
            })
        elif raw in ("reg_date", "registered_late") and "late_reg" not in used_categories:
            used_categories.add("late_reg")
            recs.append({
                "trigger_feature": lbl,
                "shap_impact": imp,
                "text": "Deliver late-entrant onboarding pack and Week 1-4 catch-up study checklist.",
                "channel": "Email + Onboarding Guide",
                "urgency": "3-5 Days",
                "recommended": True,
            })
        elif (
            raw.startswith(("highest_education", "num_of_prev_attempts", "studied_credits", "disability", "imd_band"))
            and "contextual" not in used_categories
        ):
            used_categories.add("contextual")
            recs.append({
                "trigger_feature": lbl,
                "shap_impact": imp,
                "text": "Conduct pastoral & credit-load advising review with targeted foundational bridge resources.",
                "channel": "Academic Advisor Consultation",
                "urgency": "3-5 Days" if high_urg else "Within 7 Days",
                "recommended": risk_tier in ("high", "med"),
            })

        if len(recs) >= 4:
            break

    # Low-risk commendation path (Table 3.3 Low Tier)
    if risk_tier == "low" and not recs:
        top_prot = min(shap_factors, key=lambda f: f["impact"]) if shap_factors else None
        recs.append({
            "trigger_feature": top_prot["feature"] if top_prot else "Sustained Day-30 Engagement",
            "shap_impact": top_prot["impact"] if top_prot else 0.0,
            "text": "Send positive progress commendation and invite to peer tutoring / study leadership programme.",
            "channel": "Automated Accolade / Email",
            "urgency": "End of Month",
            "recommended": True,
        })
    elif risk_tier in ("high", "med") and len(recs) < 2:
        top_drv = pos_drivers[0] if pos_drivers else None
        recs.append({
            "trigger_feature": top_drv["feature"] if top_drv else "Composite Risk Tier",
            "shap_impact": top_drv["impact"] if top_drv else 0.0,
            "text": "Assign student to structured peer study group and schedule Day-45 follow-up review.",
            "channel": "Peer Support / Advisor Portal",
            "urgency": "Within 7 Days",
            "recommended": True,
        })

    return recs


def build_student_profiles(binary: dict, day30_eval: pd.DataFrame, scored: pd.DataFrame):
    # Purge stale JSONs first so orphaned pre-remediation profiles cannot persist
    STUDENTS_DIR.mkdir(parents=True, exist_ok=True)
    for old_file in glob.glob(str(STUDENTS_DIR / "*.json")):
        os.remove(old_file)

    sample = stratified_student_sample(scored)
    shap_lookup = local_shap_for_students(binary, day30_eval, sample, top_k=8)

    assess = pd.read_csv(OULAD_DIR / "studentAssessment.csv", na_values=["?"])
    meta = pd.read_csv(OULAD_DIR / "assessments.csv", na_values=["?"])

    keys = ["code_module", "code_presentation", "id_student"]
    day30_indexed = day30_eval.set_index(keys)
    wk4_cols = [f"vle_clicks_week{i}" for i in range(1, 5)]
    cohort_avg_wk = day30_eval[wk4_cols].mean()

    index_entries = []
    for r in sample.itertuples():
        sid = int(r.id_student)
        key = (r.code_module, r.code_presentation, sid)
        d30_row = day30_indexed.loc[key]
        if isinstance(d30_row, pd.DataFrame):
            d30_row = d30_row.iloc[0]

        student_wk = [float(d30_row[c]) for c in wk4_cols]
        timeline = assessment_timeline_day30(sid, r.code_module, r.code_presentation, assess, meta)
        shap_pack = shap_lookup.get(key, {"base_value": 0.0, "factors": []})

        actual_4c = str(r.final_result)
        actual_3c = "Pass (incl. Distinction)" if actual_4c in ("Pass", "Distinction") else actual_4c
        actual_2c = "Safe / Pass" if actual_4c in ("Pass", "Distinction") else "At-Risk (Fail + Withdrawn)"

        pred_3c = "Pass (incl. Distinction)" if r.mc_predicted == "Pass" else str(r.mc_predicted)
        pred_2c = "At-Risk (Fail + Withdrawn)" if r.alert_flag else "Safe / Pass"

        interventions = make_shap_interventions(
            str(r.risk_tier), float(r.risk_score), shap_pack["factors"], d30_row
        )

        profile = {
            "student_id": sid,
            "module": r.code_module,
            "presentation": r.code_presentation,
            "split": "held_out_test",
            "horizon_days": CUTOFF_DAY,
            "gender": r.gender,
            "age_band": r.age_band,
            "highest_education": r.highest_education,
            "disability": r.disability,
            "num_of_prev_attempts": int(r.num_of_prev_attempts),
            "final_result": actual_4c,
            "final_result_4class": actual_4c,
            "final_result_3class": actual_3c,
            "final_result_2class": actual_2c,
            "predicted_3class": pred_3c,
            "predicted_2class": pred_2c,
            "risk_score": round(float(r.risk_score), 3),
            "risk_tier": str(r.risk_tier),
            "alert_flag": bool(r.alert_flag),
            "rf_risk_score": round(float(r.rf_risk_score), 3),
            "rf_risk_tier": str(r.rf_risk_tier),
            "mc_predicted": str(r.mc_predicted),
            "engagement_level": r.engagement_level,
            "weekly_trajectory": {
                "weeks": [1, 2, 3, 4],
                "student_clicks": student_wk,
                "cohort_avg_clicks": [round(float(cohort_avg_wk[c]), 1) for c in wk4_cols],
            },
            "assessment_timeline": timeline,
            "shap_base_value": shap_pack["base_value"],
            "top_shap_factors": shap_pack["factors"],
            "interventions": interventions,
        }

        with open(STUDENTS_DIR / f"{sid}.json", "w") as f:
            json.dump(profile, f, indent=2)

        index_entries.append({
            "student_id": sid,
            "module": r.code_module,
            "presentation": r.code_presentation,
            "risk_tier": str(r.risk_tier),
            "risk_score": round(float(r.risk_score), 3),
            "alert_flag": bool(r.alert_flag),
            "final_result": actual_4c,
            "final_result_4class": actual_4c,
            "final_result_3class": actual_3c,
            "final_result_2class": actual_2c,
        })

    with open(STUDENTS_DIR / "index.json", "w") as f:
        json.dump(index_entries, f, indent=2)

    return index_entries


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STUDENTS_DIR.mkdir(parents=True, exist_ok=True)

    log("Loading production models + clean Day-30 features...")
    binary, multiclass = load_models()
    day30, _ = load_features()
    day30_eval = day30[day30["code_presentation"] == EVAL_PRESENTATION].reset_index(drop=True)
    op_thr = float(binary.get("threshold", 0.385))
    log(f"Full cohort: {len(day30)} | Held-out {EVAL_PRESENTATION} cohort: {len(day30_eval)} | threshold={op_thr:.4f}")

    log("Scoring held-out 2014J cohort with calibrated LightGBM + 3-class SMOTE RF...")
    scored = score_holdout(day30_eval, binary, multiclass)

    log("Building cohort.json...")
    with open(OUT_DIR / "cohort.json", "w") as f:
        json.dump(build_cohort(day30, len(day30_eval)), f, indent=2)

    log("Building engagement.json (Day-30, held-out 2014J)...")
    with open(OUT_DIR / "engagement.json", "w") as f:
        json.dump(build_engagement(day30_eval), f, indent=2)

    log("Building predictions.json (held-out 2014J)...")
    with open(OUT_DIR / "predictions.json", "w") as f:
        json.dump(build_predictions(scored, op_thr), f, indent=2)

    log("Building feature_importance.json (exact TreeSHAP for BOTH binary LGBM & 3-class RF)...")
    with open(OUT_DIR / "feature_importance.json", "w") as f:
        json.dump(build_feature_importance(binary, multiclass, day30_eval), f, indent=2)

    log(f"Building {N_PROFILE_STUDENTS} leak-free held-out student profiles with SHAP-driven interventions...")
    entries = build_student_profiles(binary, day30_eval, scored)
    for e in entries:
        log(f"  {e['student_id']} ({e['presentation']}/{e['module']}) tier={e['risk_tier']} score={e['risk_score']} actual={e['final_result']}")

    log("Done. Clean outputs written to", OUT_DIR)


if __name__ == "__main__":
    sys.exit(main())
