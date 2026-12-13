"""
test_dashboard_export.py
Automated verification tests for the exported dashboard JSON feeds:
  - Held-out 2014J cohort isolation (zero in-sample training profiles)
  - Strict Day-30 temporal isolation in student timelines (no Week > 5 or Exam rows)
  - Zero legacy leakage keys ("Unregistered")
  - Exact risk-tier boundary alignment (right=False: <0.40, 0.40-0.699, >=0.70)
  - Programmatic SHAP-to-intervention linkage
"""
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "dashboard" / "data"
STUDENTS_DIR = DATA_DIR / "students"


def test_core_json_files_exist():
    for name in ("cohort.json", "engagement.json", "predictions.json", "feature_importance.json"):
        assert (DATA_DIR / name).exists(), f"Missing dashboard export: {name}"
    assert (STUDENTS_DIR / "index.json").exists()


def test_predictions_strictly_held_out_2014J():
    with open(DATA_DIR / "predictions.json") as f:
        pred = json.load(f)
    assert pred["eval_cohort"] == "2014J"
    assert pred["eval_total"] == 11260
    assert sum(pred["risk_spread"]["counts"]) == 11260
    assert sum(pred["rf_risk_spread"]["counts"]) == 11260
    for s in pred["students"]:
        assert s["presentation"] == "2014J", f"Training row leaked into predictions table: {s}"
        score = s["risk_score"]
        tier = s["risk_tier"]
        if score >= 0.70:
            assert tier == "high"
        elif score >= 0.40:
            assert tier == "med"
        else:
            assert tier == "low"


def test_student_profiles_no_leakage_and_shap_linked():
    with open(STUDENTS_DIR / "index.json") as f:
        idx = json.load(f)
    indexed_ids = {str(x["student_id"]) for x in idx}
    json_files = [p for p in STUDENTS_DIR.glob("*.json") if p.name != "index.json"]
    # No orphaned student files
    assert {p.stem for p in json_files} == indexed_ids, "Orphaned student JSON files detected!"

    for p in json_files:
        raw_text = p.read_text()
        assert "Unregistered" not in raw_text, f"Leaky feature string found in {p.name}"
        d = json.loads(raw_text)
        assert d["presentation"] == "2014J", f"Training student {p.name} leaked into profiles!"
        assert d["weekly_trajectory"]["weeks"] == [1, 2, 3, 4], f"Non-Day-30 weeks in {p.name}"
        for asmt in d["assessment_timeline"]:
            assert asmt["assessment_type"] != "Exam", f"Final Exam leaked into Day-30 profile {p.name}"
            if asmt["due_day"] is not None:
                assert asmt["due_day"] <= 30, f"Post-Day-30 assessment due_day={asmt['due_day']} in {p.name}"
        assert "shap_base_value" in d
        assert len(d["top_shap_factors"]) > 0
        assert len(d["interventions"]) > 0
        for rec in d["interventions"]:
            assert "trigger_feature" in rec and rec["trigger_feature"], f"Unlinked intervention in {p.name}"
            assert "channel" in rec and "urgency" in rec


def test_feature_importance_clean_and_3class_labeled():
    with open(DATA_DIR / "feature_importance.json") as f:
        fi = json.load(f)
    assert "Unregistered" not in json.dumps(fi)
    assert "3-class" in fi["multiclass"]["model_name"]
    assert "SHAP" in fi["multiclass"]["metric"]
    assert "vle_clicks_rel_cohort" not in fi["binary"]["labels"], "Raw snake_case feature leaked into UI labels"
