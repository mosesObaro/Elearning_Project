"""
test_leakage.py
Strict, non-vacuous automated tests asserting that temporal and target leakage
are prevented across all feature-engineering and horizon dataset-assembly routines.
Supports Table 4.18 (Quality & Testing Audit) in Chapter 4.
"""
from pathlib import Path
import sys
import pytest
import pandas as pd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OULAD_DIR = REPO_ROOT / "OULAD"
DATA_DIR = REPO_ROOT / "data"

sys.path.insert(0, str(REPO_ROOT / "src"))
from features import build_registration_features, build_assessment_features, _week_bins, CUTOFF_DAY


def test_unregistered_by_cutoff_omitted():
    """Assert that date_unregistration is never leaked as a feature."""
    assert OULAD_DIR.exists(), f"OULAD directory missing at {OULAD_DIR}"
    reg_df = build_registration_features(str(OULAD_DIR), cutoff_day=CUTOFF_DAY)
    assert "unregistered_by_cutoff" not in reg_df.columns, (
        "Leakage detected: unregistered_by_cutoff must not be present in feature set!"
    )
    assert "date_unregistration" not in reg_df.columns, (
        "Leakage detected: raw date_unregistration must not be present in feature set!"
    )


def test_no_post_cutoff_registration_dates():
    """Assert that reg_date strictly respects cutoff_day (no future registration timestamps)."""
    assert OULAD_DIR.exists(), f"OULAD directory missing at {OULAD_DIR}"
    reg_df = build_registration_features(str(OULAD_DIR), cutoff_day=CUTOFF_DAY)
    valid_reg = reg_df["reg_date"].dropna()
    assert len(valid_reg) > 0
    assert (valid_reg <= CUTOFF_DAY).all(), (
        f"Temporal leakage detected: max reg_date={valid_reg.max()} exceeds cutoff_day={CUTOFF_DAY}"
    )


def test_no_assessment_risk_score_leakage():
    """Assert that target-leaking assessment_risk_score is completely absent."""
    assert OULAD_DIR.exists(), f"OULAD directory missing at {OULAD_DIR}"
    asmt_df = build_assessment_features(str(OULAD_DIR), cutoff_day=CUTOFF_DAY)
    assert "assessment_risk_score" not in asmt_df.columns, (
        "Fatal leakage detected: assessment_risk_score must not exist in features!"
    )


def test_week_bins_include_cutoff_day():
    """Assert that week bins cover [0, cutoff_day] inclusively and sum to total post-start clicks."""
    bins = _week_bins(CUTOFF_DAY)
    assert bins[0][0] == 0
    assert bins[-1][1] == CUTOFF_DAY

    parquet_path = DATA_DIR / f"features_day{CUTOFF_DAY}.parquet"
    assert parquet_path.exists(), f"Missing parquet: {parquet_path}"
    df = pd.read_parquet(parquet_path)
    wk_cols = [c for c in df.columns if c.startswith("vle_clicks_week")]
    reconstructed = df["vle_prestart_clicks"] + df[wk_cols].sum(axis=1)
    assert np.allclose(reconstructed, df["vle_total_clicks"]), (
        "Week bin mismatch: vle_prestart_clicks + sum(vle_clicks_week*) != vle_total_clicks"
    )


@pytest.mark.parametrize("horizon", [20, 30, 40, 60, 90])
def test_all_horizons_leak_free(horizon):
    """Assert every horizon Parquet omits leaky columns and respects reg_date <= horizon."""
    parquet_path = DATA_DIR / f"features_day{horizon}.parquet"
    assert parquet_path.exists(), f"Missing horizon parquet: {parquet_path}"
    df = pd.read_parquet(parquet_path)
    assert len(df) == 32593
    for forbidden in ("unregistered_by_cutoff", "date_unregistration", "assessment_risk_score"):
        assert forbidden not in df.columns, f"Forbidden column {forbidden} in day{horizon}"
    valid_reg = df["reg_date"].dropna()
    assert (valid_reg <= horizon).all(), f"reg_date > {horizon} found in features_day{horizon}.parquet"


def test_feature_correlation_ceiling():
    """Assert that no input feature correlates above 0.85 with the binary target."""
    parquet_path = DATA_DIR / "features_day30.parquet"
    assert parquet_path.exists(), f"Missing parquet: {parquet_path}"
    df = pd.read_parquet(parquet_path)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr = df[numeric_cols].corrwith(df["at_risk"]).abs()
    corr = corr.drop(["at_risk", "id_student"], errors="ignore")
    high_corr = corr[corr > 0.85]
    assert len(high_corr) == 0, f"High feature correlation detected: {high_corr.to_dict()}"
