"""
Feature-engineering pipeline for the OULAD student early-warning system.

Unit of analysis: one student registration = (code_module, code_presentation, id_student).

Design decisions (see README):
  * Target       : binary "at_risk" = 1 if final_result in {Fail, Withdrawn} else 0.
  * Horizon      : EARLY WARNING. Only information observable by `cutoff_day`
                   (default 30) is used, so the model is actionable while there is
                   still time to intervene.
  * No leakage   : every feature below is computable from data timestamped on or
                   before `cutoff_day`. `final_result` is never used as an input.

The big table (studentVle.csv, ~450 MB) is streamed in chunks and filtered to
`date <= cutoff_day` before aggregation, so peak memory stays small.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

# ---- course-day windows used for the early-warning horizon -------------------
CUTOFF_DAY = 30          # only use activity with date <= CUTOFF_DAY
LAST_N_DAYS = 7          # "recent" window ending at the cutoff


def _week_bins(cutoff_day: int) -> list[tuple[int, int]]:
    """Consecutive 7-day course-week windows spanning [0, cutoff_day].

    The final window absorbs any remainder and is inclusive of `cutoff_day`, so
    cutoff_day=30 -> 4 weeks [(0,6),(7,13),(14,20),(21,30)] and cutoff_day=90 -> 12 weeks.
    This guarantees vle_prestart_clicks + sum(vle_clicks_week*) == vle_total_clicks.
    """
    n_weeks = max(1, cutoff_day // 7)
    bins = []
    for i in range(n_weeks):
        lo = 7 * i
        hi = 7 * (i + 1) - 1 if i < n_weeks - 1 else cutoff_day
        bins.append((lo, hi))
    return bins


def _read_csv(data_dir: str, name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(os.path.join(data_dir, name), na_values=["?"], **kw)


# ---------------------------------------------------------------------------
# 1. Clickstream (VLE) features  -- streamed to stay memory-safe
# ---------------------------------------------------------------------------
def build_vle_features(data_dir: str, cutoff_day: int = CUTOFF_DAY,
                       chunksize: int = 2_000_000) -> pd.DataFrame:
    """Aggregate engagement from studentVle.csv using only date <= cutoff_day."""
    keys = ["code_module", "code_presentation", "id_student"]
    path = os.path.join(data_dir, "studentVle.csv")

    parts = []
    dtypes = {"id_student": "int32", "id_site": "int32",
              "date": "int16", "sum_click": "int16"}
    for chunk in pd.read_csv(path, dtype=dtypes, chunksize=chunksize):
        parts.append(chunk[chunk["date"] <= cutoff_day])
    vle = pd.concat(parts, ignore_index=True)
    del parts

    # attach activity_type (small lookup table)
    vle_meta = _read_csv(data_dir, "vle.csv",
                         usecols=["id_site", "code_module",
                                  "code_presentation", "activity_type"])
    vle = vle.merge(vle_meta, on=["id_site", "code_module", "code_presentation"],
                    how="left")

    # ---- core aggregates ----------------------------------------------------
    g = vle.groupby(keys, observed=True)
    feat = g.agg(
        vle_total_clicks=("sum_click", "sum"),
        vle_active_days=("date", "nunique"),
        vle_distinct_sites=("id_site", "nunique"),
        vle_distinct_activities=("activity_type", "nunique"),
    )

    # ---- pre-course engagement (date < 0) -----------------------------------
    pre = (vle[vle["date"] < 0].groupby(keys, observed=True)["sum_click"]
           .sum().rename("vle_prestart_clicks"))
    feat = feat.join(pre)

    # ---- per-week click volume (scales with the horizon) --------------------
    for i, (lo, hi) in enumerate(_week_bins(cutoff_day), start=1):
        wk = (vle[(vle["date"] >= lo) & (vle["date"] <= hi)]
              .groupby(keys, observed=True)["sum_click"].sum()
              .rename(f"vle_clicks_week{i}"))
        feat = feat.join(wk)

    # ---- recent window (last N days before cutoff) --------------------------
    recent = vle[vle["date"] > cutoff_day - LAST_N_DAYS]
    rec = recent.groupby(keys, observed=True).agg(
        vle_clicks_last7=("sum_click", "sum"),
        vle_active_days_last7=("date", "nunique"),
    )
    feat = feat.join(rec)

    # ---- engagement trend: slope of daily clicks over [0, cutoff] -----------
    daily = (vle[vle["date"] >= 0].groupby(keys + ["date"], observed=True)
             ["sum_click"].sum().reset_index())
    slope = (daily.groupby(keys, observed=True)
             .apply(_daily_slope, include_groups=False)
             .rename("vle_click_trend"))
    feat = feat.join(slope)

    # ---- clicks on a few high-signal activity types -------------------------
    key_activities = ["forumng", "quiz", "oucontent", "resource",
                      "subpage", "homepage", "url"]
    act = vle[vle["activity_type"].isin(key_activities)]
    act_piv = (act.groupby(keys + ["activity_type"], observed=True)["sum_click"]
               .sum().unstack(fill_value=0))
    act_piv.columns = [f"vle_clicks_{c}" for c in act_piv.columns]
    feat = feat.join(act_piv)

    return feat.reset_index()


def _daily_slope(df: pd.DataFrame) -> float:
    """OLS slope of sum_click vs course-day; 0 if <2 active days."""
    if len(df) < 2:
        return 0.0
    x = df["date"].to_numpy(dtype=float)
    y = df["sum_click"].to_numpy(dtype=float)
    x = x - x.mean()
    denom = (x * x).sum()
    if denom == 0:
        return 0.0
    return float((x * (y - y.mean())).sum() / denom)


# ---------------------------------------------------------------------------
# 2. Assessment features  -- only assessments due & submitted by the cutoff
# ---------------------------------------------------------------------------
def build_assessment_features(data_dir: str,
                              cutoff_day: int = CUTOFF_DAY) -> pd.DataFrame:
    keys = ["code_module", "code_presentation", "id_student"]

    assess = _read_csv(data_dir, "assessments.csv")
    sa = _read_csv(data_dir, "studentAssessment.csv")
    sa = sa.merge(assess, on="id_assessment", how="left")

    # keep TMA/CMA due on/before cutoff and actually submitted on/before cutoff
    sa = sa[sa["assessment_type"].isin(["TMA", "CMA"])]
    sa = sa[(sa["date"] <= cutoff_day) & (sa["date_submitted"] <= cutoff_day)]
    sa["days_early"] = sa["date"] - sa["date_submitted"]   # +ve = early
    sa["is_late"] = (sa["days_early"] < 0).astype("int8")

    g = sa.groupby(keys, observed=True)
    feat = g.agg(
        asmt_n_submitted=("id_assessment", "nunique"),
        asmt_mean_score=("score", "mean"),
        asmt_min_score=("score", "min"),
        asmt_mean_days_early=("days_early", "mean"),
        asmt_any_late=("is_late", "max"),
        asmt_any_banked=("is_banked", "max"),
    )
    return feat.reset_index()


# ---------------------------------------------------------------------------
# 3. Registration features
# ---------------------------------------------------------------------------
def build_registration_features(data_dir: str,
                                cutoff_day: int = CUTOFF_DAY) -> pd.DataFrame:
    reg = _read_csv(data_dir, "studentRegistration.csv")
    # Strict temporal cutoff: registration timestamps after cutoff_day are not observable yet
    obs_reg = reg["date_registration"].where(reg["date_registration"] <= cutoff_day, np.nan)
    reg["reg_date"] = obs_reg
    reg["registered_late"] = ((obs_reg > 0) & obs_reg.notna()).astype("int8")
    # Note: unregistered_by_cutoff removed to eliminate administrative withdrawal leakage (Implementation Review §2.3)
    cols = ["code_module", "code_presentation", "id_student",
            "reg_date", "registered_late"]
    return reg[cols]


# ---------------------------------------------------------------------------
# 4. Assemble the modelling table
# ---------------------------------------------------------------------------
DEMOGRAPHIC_COLS = [
    "gender", "region", "highest_education", "imd_band", "age_band",
    "num_of_prev_attempts", "studied_credits", "disability",
    "code_module", "code_presentation",
]


def build_dataset(data_dir: str, cutoff_day: int = CUTOFF_DAY) -> pd.DataFrame:
    """Return one row per student registration with features + target."""
    keys = ["code_module", "code_presentation", "id_student"]

    info = _read_csv(data_dir, "studentInfo.csv")
    info["at_risk"] = info["final_result"].isin(["Fail", "Withdrawn"]).astype("int8")
    # 3-class target mapping for Chapter 4 Tables 4.1, 4.5, 4.6 (Distinction merged into Pass)
    info["outcome_3class"] = info["final_result"].replace({"Distinction": "Pass"})

    df = info[keys + DEMOGRAPHIC_COLS[:-2] + ["final_result", "outcome_3class", "at_risk"]].copy()

    df = df.merge(build_registration_features(data_dir, cutoff_day), on=keys, how="left")
    df = df.merge(build_assessment_features(data_dir, cutoff_day), on=keys, how="left")
    df = df.merge(build_vle_features(data_dir, cutoff_day), on=keys, how="left")

    # students with zero VLE rows before cutoff -> genuine 0 engagement
    vle_cols = [c for c in df.columns if c.startswith("vle_")]
    df[vle_cols] = df[vle_cols].fillna(0)
    # no assessment submitted by cutoff -> count 0; scores stay NaN (unknown)
    df["asmt_n_submitted"] = df["asmt_n_submitted"].fillna(0)
    for c in ["asmt_any_late", "asmt_any_banked"]:
        df[c] = df[c].fillna(0)

    # Relative / transferable engagement features (scale-invariant for university cross-validation)
    cohort_mean_clicks = df.groupby(["code_module", "code_presentation"])["vle_total_clicks"].transform("mean")
    df["vle_clicks_rel_cohort"] = np.where(cohort_mean_clicks > 0, (df["vle_total_clicks"] / cohort_mean_clicks).round(4), 1.0)
    df["vle_clicks_per_active_day"] = np.where(df["vle_active_days"] > 0, (df["vle_total_clicks"] / df["vle_active_days"]).round(2), 0.0)

    return df


if __name__ == "__main__":
    import sys
    dd = sys.argv[1] if len(sys.argv) > 1 else "OULAD"
    cutoff = int(sys.argv[2]) if len(sys.argv) > 2 else CUTOFF_DAY
    out = build_dataset(dd, cutoff)
    
    # Save both to root and data/ directory for maximum compatibility
    os.makedirs("data", exist_ok=True)
    out.to_parquet(f"data/features_day{cutoff}.parquet", index=False)
    out.to_parquet(f"features_day{cutoff}.parquet", index=False)
    
    print(f"cutoff_day: {cutoff} | shape: {out.shape}")
    print(f"at_risk rate: {round(out['at_risk'].mean(), 4)}")
    print("3-class distribution:\n", out["outcome_3class"].value_counts(normalize=True).round(3))
    print("4-class distribution:\n", out["final_result"].value_counts(normalize=True).round(3))
    print(f"saved data/features_day{cutoff}.parquet and features_day{cutoff}.parquet")
