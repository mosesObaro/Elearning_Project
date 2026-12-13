"""
test_sus.py
Unit tests verifying Brooke (1996) System Usability Scale (Eq. 3.9) scoring math,
reverse-scoring of even items, bounds validation, sub-scales, and Bangor grading.
"""
from pathlib import Path
import sys
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from compute_sus import bangor_grade, score_sus_response, score_sus_subscales, summarize_sus_dataframe


def test_sus_exact_extremes_and_midpoint():
    # Optimal responses: odd=5, even=1 -> 100.0
    assert score_sus_response([5, 1, 5, 1, 5, 1, 5, 1, 5, 1]) == 100.0
    # Worst responses: odd=1, even=5 -> 0.0
    assert score_sus_response([1, 5, 1, 5, 1, 5, 1, 5, 1, 5]) == 0.0
    # All neutral (3) -> 50.0
    assert score_sus_response([3] * 10) == 50.0
    # All 5s -> odd contributes 5*4=20, even contributes 5*0=0 -> 2.5*20 = 50.0
    assert score_sus_response([5] * 10) == 50.0
    # All 1s -> odd contributes 0, even contributes 20 -> 50.0
    assert score_sus_response([1] * 10) == 50.0


def test_sus_validation_errors():
    with pytest.raises(ValueError):
        score_sus_response([3] * 9)
    with pytest.raises(ValueError):
        score_sus_response([0, 3, 3, 3, 3, 3, 3, 3, 3, 3])
    with pytest.raises(ValueError):
        score_sus_response([6, 3, 3, 3, 3, 3, 3, 3, 3, 3])


def test_sus_subscales_and_summary():
    sub = score_sus_subscales([5, 1, 4, 2, 5, 2, 4, 2, 4, 1])
    # contrib: [4, 4, 3, 3, 4, 3, 3, 3, 3, 4] -> sum=34 -> 85.0
    assert sub["sus_score"] == 85.0
    # usable (8 items): sum = 4+4+3+4+3+3+3+3 = 27 -> *3.125 = 84.38
    assert sub["usability_subscore"] == 84.38
    # learnable (Q4=3, Q10=4): sum = 7 -> *12.5 = 87.5
    assert sub["learnability_subscore"] == 87.5

    df = pd.DataFrame(
        [[5, 1, 4, 2, 5, 2, 4, 2, 4, 1], [4, 2, 4, 2, 4, 2, 4, 2, 4, 2]],
        columns=[f"Q{i}" for i in range(1, 11)],
    )
    summary = summarize_sus_dataframe(df)
    assert summary["n_participants"] == 2
    assert summary["mean_sus"] == 80.0
    assert summary["bangor_grade"] == "B"
    assert bangor_grade(81.4)[0] == "A"
