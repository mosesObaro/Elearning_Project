# Table_4.18: Automated regression and leakage test suite validation matrix

| Test Identifier | Test Module | Verification Scope | Status | Execution Time |
| --- | --- | --- | --- | --- |
| TEST-FEAT-01 | tests/test_features.py | Demographic columns presence (gender, region, highest_education, imd_band, age_band, disability) | PASSED | < 0.1s |
| TEST-FEAT-02 | tests/test_features.py | Target column construction (binary at_risk ∈ {0, 1}, 3-class outcome_3class ∈ {Pass, Fail, Withdrawn}) | PASSED | < 0.1s |
| TEST-LEAK-01 | tests/test_leakage.py | Omission of unregistered_by_cutoff & date_unregistration to prevent administrative target leakage | PASSED | < 0.2s |
| TEST-LEAK-02 | tests/test_leakage.py | Strict exclusion of post-hoc assessment_risk_score from input feature space | PASSED | < 0.1s |
| TEST-LEAK-03 | tests/test_leakage.py | Correlation ceiling check (assert no input feature has |r| > 0.85 with target outcome) | PASSED | < 0.2s |
