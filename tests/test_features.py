"""
test_features.py
Non-vacuous unit and integration tests for OULAD feature engineering.
Supports Table 4.18 (Quality & Testing Audit) in Chapter 4.
"""
from pathlib import Path
import sys
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

sys.path.insert(0, str(REPO_ROOT / "src"))
from modeling import feature_lists


def test_demographic_columns_present():
    """Assert that all expected demographic columns exist in Day-30 Parquet."""
    parquet_path = DATA_DIR / "features_day30.parquet"
    assert parquet_path.exists(), f"Missing parquet: {parquet_path}"
    df = pd.read_parquet(parquet_path)
    expected_demographics = ["gender", "region", "highest_education", "imd_band", "age_band", "disability"]
    for col in expected_demographics:
        assert col in df.columns, f"Missing demographic column: {col}"


def test_target_columns_valid():
    """Assert that binary at_risk and 3-class outcome_3class targets are properly constructed."""
    parquet_path = DATA_DIR / "features_day30.parquet"
    assert parquet_path.exists(), f"Missing parquet: {parquet_path}"
    df = pd.read_parquet(parquet_path)
    assert "at_risk" in df.columns
    assert "outcome_3class" in df.columns
    assert set(df["at_risk"].unique()) == {0, 1}
    assert set(df["outcome_3class"].unique()) == {"Pass", "Fail", "Withdrawn"}


def test_day30_feature_dimensionality():
    """Assert Day-30 Parquet contains exactly 38 predictive features (43 total columns)."""
    parquet_path = DATA_DIR / "features_day30.parquet"
    assert parquet_path.exists(), f"Missing parquet: {parquet_path}"
    df = pd.read_parquet(parquet_path)
    feats, num, cat = feature_lists(df)
    assert df.shape == (32593, 43)
    assert len(feats) == 38
    assert len(cat) == 7
    assert len(num) == 31
