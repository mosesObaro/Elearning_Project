"""
test_leakage.py
Rigorous automated tests asserting that data leakage is prevented across
all feature-engineering and dataset-assembly routines.
Supports Table 4.18 (Quality & Testing Audit) in Chapter 4.
"""
import os
import sys
import pytest
import pandas as pd
import numpy as np

# Add src to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from features import build_registration_features, build_assessment_features, CUTOFF_DAY

def test_unregistered_by_cutoff_omitted():
    """Assert that date_unregistration is never leaked as a feature (Implementation Review §2.3)."""
    data_dir = 'OULAD'
    if os.path.exists(data_dir):
        reg_df = build_registration_features(data_dir, cutoff_day=30)
        assert 'unregistered_by_cutoff' not in reg_df.columns, (
            'Leakage detected: unregistered_by_cutoff must not be present in feature set!'
        )
        assert 'date_unregistration' not in reg_df.columns, (
            'Leakage detected: raw date_unregistration must not be present in feature set!'
        )

def test_no_assessment_risk_score_leakage():
    """Assert that target-leaking assessment_risk_score is completely absent."""
    data_dir = 'OULAD'
    if os.path.exists(data_dir):
        asmt_df = build_assessment_features(data_dir, cutoff_day=30)
        assert 'assessment_risk_score' not in asmt_df.columns, (
            'Fatal leakage detected: assessment_risk_score must not exist in features!'
        )

def test_feature_correlation_ceiling():
    """Assert that no input feature correlates above 0.85 with the target."""
    parquet_path = 'data/features_day30.parquet'
    if not os.path.exists(parquet_path):
        parquet_path = 'features_day30.parquet'
    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr = df[numeric_cols].corrwith(df['at_risk']).abs()
        corr = corr.drop(['at_risk'], errors='ignore')
        high_corr = corr[corr > 0.85]
        assert len(high_corr) == 0, f'High feature correlation detected: {high_corr.to_dict()}'
