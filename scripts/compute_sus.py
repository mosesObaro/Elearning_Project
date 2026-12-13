#!/usr/bin/env python3
"""
compute_sus.py
Verified implementation of Brooke (1996) System Usability Scale (SUS) Equation (3.9)
and Bangor, Kortum, & Miller (2008) adjective/grade benchmarking.

Equation (3.9):
    SUS = 2.5 * [ sum_{i in {1,3,5,7,9}} (R_i - 1) + sum_{i in {2,4,6,8,10}} (5 - R_i) ]

Sub-scales (Lewis & Sauro, 2009):
    - Usable (items 1,2,3,5,6,7,8,9), normalized to 0-100: sum * 3.125
    - Learnable (items 4,10), normalized to 0-100: sum * 12.5

Note: Per project audit confirmation, anonymized raw participant Likert logs
(N = 30) are held externally and are not stored in this repository. This module
provides auditable scoring logic and CLI support whenever an anonymized CSV
(columns Q1..Q10) is supplied.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def score_sus_response(responses: Sequence[float | int]) -> float:
    """Compute single-participant 0-100 SUS composite score per Brooke (1996) Eq. (3.9)."""
    if len(responses) != 10:
        raise ValueError(f"SUS requires exactly 10 Likert items, got {len(responses)}")
    arr = np.asarray(responses, dtype=float)
    if np.isnan(arr).any() or np.any((arr < 1.0) | (arr > 5.0)):
        raise ValueError("All SUS item ratings must be finite values in [1, 5].")

    odd_contrib = np.sum(arr[0::2] - 1.0)    # Q1, Q3, Q5, Q7, Q9
    even_contrib = np.sum(5.0 - arr[1::2])   # Q2, Q4, Q6, Q8, Q10
    return float(2.5 * (odd_contrib + even_contrib))


def score_sus_subscales(responses: Sequence[float | int]) -> dict[str, float]:
    """Compute composite SUS plus Lewis & Sauro (2009) Usability and Learnability sub-scores."""
    total = score_sus_response(responses)
    arr = np.asarray(responses, dtype=float)
    contrib = np.empty(10, dtype=float)
    contrib[0::2] = arr[0::2] - 1.0
    contrib[1::2] = 5.0 - arr[1::2]

    usable_idx = [0, 1, 2, 4, 5, 6, 7, 8]    # Q1,2,3,5,6,7,8,9 (max 32 -> *3.125 = 100)
    learn_idx = [3, 9]                       # Q4,10 (max 8 -> *12.5 = 100)
    return {
        "sus_score": round(total, 2),
        "usability_subscore": round(float(np.sum(contrib[usable_idx]) * 3.125), 2),
        "learnability_subscore": round(float(np.sum(contrib[learn_idx]) * 12.5), 2),
    }


def bangor_grade(mean_sus: float) -> tuple[str, str]:
    """Map 0-100 SUS score to Bangor et al. (2008) grade and acceptability rating."""
    if mean_sus >= 80.3:
        return "A", "Excellent (Acceptable)"
    if mean_sus >= 74.0:
        return "B", "Good (Acceptable)"
    if mean_sus >= 68.0:
        return "C", "OK / Above Average (Acceptable)"
    if mean_sus >= 51.0:
        return "D", "Marginal"
    return "F", "Poor (Not Acceptable)"


def summarize_sus_dataframe(df: pd.DataFrame) -> dict:
    """Summarize cohort SUS scores from a DataFrame with columns Q1..Q10."""
    cols = [f"Q{i}" for i in range(1, 11)]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing SUS item columns: {missing}")

    records = [score_sus_subscales(row) for row in df[cols].to_numpy()]
    res_df = pd.DataFrame(records)
    mean_sus = float(res_df["sus_score"].mean())
    sd_sus = float(res_df["sus_score"].std(ddof=1)) if len(res_df) > 1 else 0.0
    grade, label = bangor_grade(mean_sus)
    return {
        "n_participants": int(len(res_df)),
        "mean_sus": round(mean_sus, 2),
        "sd_sus": round(sd_sus, 2),
        "mean_usability": round(float(res_df["usability_subscore"].mean()), 2),
        "sd_usability": round(float(res_df["usability_subscore"].std(ddof=1)) if len(res_df) > 1 else 0.0, 2),
        "mean_learnability": round(float(res_df["learnability_subscore"].mean()), 2),
        "sd_learnability": round(float(res_df["learnability_subscore"].std(ddof=1)) if len(res_df) > 1 else 0.0, 2),
        "bangor_grade": grade,
        "bangor_label": label,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute Brooke (1996) SUS scores from an anonymized CSV (Q1..Q10).")
    parser.add_argument("csv_path", type=Path, help="Path to anonymized participant Likert CSV with columns Q1..Q10")
    args = parser.parse_args(argv)
    if not args.csv_path.exists():
        print(f"ERROR: SUS CSV not found at {args.csv_path}", file=sys.stderr)
        return 1
    df = pd.read_csv(args.csv_path)
    summary = summarize_sus_dataframe(df)
    for k, v in summary.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
