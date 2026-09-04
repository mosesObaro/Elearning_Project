"""
test_features.py
Unit and integration tests for OULAD feature engineering.
Supports Table 4.18 (Quality & Testing Audit) in Chapter 4.
"""
import os
import sys
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from features import build_registration_features, build_assessment_features, build_dataset

def test_demographic_columns_present():
    """Assert that all expected demographic columns exist."""
    parquet_path = 'data/features_day30.parquet' if os.path.exists('data/features_day30.parquet') else 'features_day30.parquet'
    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
    else:
        df = build_dataset('OULAD', cutoff_day=30)
    expected_demographics = ['gender', 'region', 'highest_education', 'imd_band', 'age_band', 'disability']
    for col in expected_demographics:
        assert col in df.columns, f'Missing demographic column: {col}'

def test_target_columns_valid():
    """Assert that binary at_risk and 3-class outcome_3class targets are properly constructed."""
    parquet_path = 'data/features_day30.parquet' if os.path.exists('data/features_day30.parquet') else 'features_day30.parquet'
    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
    else:
        df = build_dataset('OULAD', cutoff_day=30)
    assert 'at_risk' in df.columns
    assert 'outcome_3class' in df.columns
    assert set(df['at_risk'].unique()).issubset({0, 1})
    assert set(df['outcome_3class'].unique()).issubset({'Pass', 'Fail', 'Withdrawn'})
