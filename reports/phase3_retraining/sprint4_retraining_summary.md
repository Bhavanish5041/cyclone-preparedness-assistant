# Phase 3 Sprint 4: Retraining Trigger & Champion vs Challenger Report

> **GOVERNANCE & SAFETY NOTICE:** Trigger evaluations using Sprint 2/3 artifacts reflect **experimental/synthetic** signals unless explicitly noted. Candidate promotion is strictly separated from registration and requires passing all quality gates plus explicit human approval.

## 1. Retraining Trigger Policy Decisions

| Signal ID | Synthetic | Trigger Types | Recommended Action | Should Retrain |
| :--- | :--- | :--- | :--- | :--- |
| `sprint2::baseline_no_drift` | `True` | `none` | `NO_ACTION_HEALTHY` | `False` |
| `sprint2::sudden_covariate_drift` | `True` | `data_drift` | `INVESTIGATE_DRIFT_AND_MONITOR` | `False` |
| `sprint2::gradual_covariate_drift` | `True` | `data_drift` | `INVESTIGATE_DRIFT_AND_MONITOR` | `False` |
| `sprint2::missingness_data_quality_degradation` | `True` | `data_quality_failure, data_drift` | `DATA_REMEDIATION_AND_PIPELINE_FIX` | `False` |
| `sprint2::synthetic_cyclone_impact_shift` | `True` | `data_drift` | `INVESTIGATE_DRIFT_AND_MONITOR` | `False` |
| `sprint3::baseline_holdout_test` | `False` | `none` | `NO_ACTION_HEALTHY` | `False` |
| `sprint3::covariate_shift_hinterland_weighted` | `True` | `data_drift` | `INVESTIGATE_DRIFT_AND_MONITOR` | `False` |
| `sprint3::covariate_shift_coastal_weighted` | `True` | `data_drift, performance_degradation` | `RETRAIN_CANDIDATE_WITH_HUMAN_REVIEW` | `True` |
| `sprint3::feature_perturbation_moderate` | `True` | `none` | `NO_ACTION_HEALTHY` | `False` |
| `sprint3::feature_perturbation_severe` | `True` | `data_drift, performance_degradation` | `STRESS_TEST_SENSITIVITY_ALERT_ONLY` | `False` |
| `sprint3::missingness_data_quality_degradation` | `True` | `data_quality_failure` | `DATA_REMEDIATION_AND_PIPELINE_FIX` | `False` |

## 2. Champion vs Challenger Comparison (Held-Out Test Split, N=282)

- **Leakage Control:** Candidate hyperparameters selected strictly on val_idx (N=282) after fitting on train_idx (N=1,315); test_idx (N=282) evaluated once after freezing Challenger configuration.
- **Champion Version:** `v1.0.0` (hashes unchanged: `True`)
- **Challenger Version:** `v1.1.0-candidate` (`{'C': 1.0, 'class_weight': 'balanced', 'solver': 'lbfgs', 'max_iter': 500, 'random_state': 42}`)

| Metric | Champion (`v1.0.0`) | Challenger (`v1.1.0-candidate`) | Delta (Challenger − Champion) |
| :--- | ---: | ---: | ---: |
| Accuracy | `0.943262` | `0.904255` | `-0.039007` |
| Macro F1 | `0.906023` | `0.860751` | `-0.045271` |
| Weighted F1 | `0.942247` | `0.909327` | `-0.032920` |
| Low-Tier Recall | `0.739130` | `0.956522` | `+0.217391` |
| Log Loss | `0.149794` | `0.196403` | `+0.046610` |
| AHP Agreement Rate | `0.943262` | `0.904255` | `-0.039007` |
| AHP Disagreements | `16` | `27` | `+11` |
| Boundary Case Ratio | `0.024823` | `0.028369` | `+0.003546` |

- **Champion Confusion Matrix (`['High', 'Low', 'Medium']`):** `[[85, 0, 5], [0, 17, 6], [3, 2, 164]]`
- **Challenger Confusion Matrix (`['High', 'Low', 'Medium']`):** `[[86, 0, 4], [0, 22, 1], [6, 16, 147]]`

## 3. Candidate Quality-Gate Results

- **Overall Gate Verdict:** `PASS` (`PROMOTION_ELIGIBLE_PENDING_HUMAN_APPROVAL`)

| Gate Check | Measured | Threshold | Passed |
| :--- | ---: | ---: | :--- |
| `candidate_artifacts_exist` | `True` | `True` | `True` |
| `candidate_features_count_26` | `26` | `26` | `True` |
| `candidate_scaler_present` | `True` | `True` | `True` |
| `probability_simplex_sum_1` | `0.0` | `<1e-5` | `True` |
| `probabilities_finite` | `True` | `True` | `True` |
| `ahp_low_tier_preservation` | `0.956522` | `>=0.7` | `True` |
| `lr_accuracy_gate` | `0.904255` | `>=0.85` | `True` |
| `lr_macro_f1_gate` | `0.860751` | `>=0.8` | `True` |
| `lr_weighted_f1_gate` | `0.909327` | `>=0.85` | `True` |
| `lr_low_tier_recall_gate` | `0.956522` | `>=0.7` | `True` |
| `lr_generalization_gap_gate` | `0.037203` | `<=0.08` | `True` |

## 4. Registry Integrity & Isolated Rollback Verification
- **Production `active_version` before → after:** `v1.0.0` → `v1.0.0`
- **Challenger Registered Status:** `v1.1.0-candidate` (`candidate`, `auto_promoted=False`)
- **Isolated Rollback Check:** `v1.0.0` → `v1.1.0-candidate` → `v1.0.0` (passed: `True`)
