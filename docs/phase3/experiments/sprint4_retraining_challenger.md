# Phase 3 Sprint 4 Report: Retraining Trigger & Champion vs Challenger

**Experiment ID:** `EXP-P3-S4`  
**Generated (UTC):** `2026-11-27T20:11:44.424045+00:00`  
**Status:** Completed  
**Artifacts:** [retraining_trigger_report.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/retraining_trigger_report.json) | [champion_challenger_comparison.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/champion_challenger_comparison.json) | [candidate_quality_gate_report.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/candidate_quality_gate_report.json) | [sprint4_retraining_summary.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/sprint4_retraining_summary.md)

> **GOVERNANCE & SAFETY NOTICE:** Sprint 2 and Sprint 3 trigger signals are experimental/synthetic evidence unless explicitly marked as unmodified baseline data. Challenger `v1.1.0-candidate` is registered strictly as a `candidate`; Champion `v1.0.0` remains untouched in `models/` (`active_version="v1.0.0"`), and no automatic promotion occurred.

---

## 1. Retraining Trigger Policy Engine

Implemented in [retraining_trigger.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/retraining_trigger.py) (`RetrainingPolicyEngine` + `MonitoringSignalInput`), decoupled from Sprint 2/3 files via optional adapter helpers (`signals_from_sprint2_report`, `signals_from_sprint3_report`). Thresholds reuse [model_quality_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json) (`accuracy_min=0.85`, `macro_f1_min=0.80`, `weighted_f1_min=0.85`, `low_tier_recall_min=0.70`) and [model_quality.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/model_quality.py) (`drift_share_threshold=0.33`, `psi_alert_threshold=0.25`, `boundary_case_ratio_alert=0.15`).

| Signal ID | Synthetic | Trigger Types | Recommended Action | Should Retrain | Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sprint2::baseline_no_drift` | `True` | `none` | `NO_ACTION_HEALTHY` | `False` | `0/26` drifted, schema valid |
| `sprint2::sudden_covariate_drift` | `True` | `data_drift` | `INVESTIGATE_DRIFT_AND_MONITOR` | `False` | Drift alone (`46.15%`) without label degradation |
| `sprint2::gradual_covariate_drift` | `True` | `data_drift` | `INVESTIGATE_DRIFT_AND_MONITOR` | `False` | Drift alone (`42.31%`) without label degradation |
| `sprint2::missingness_data_quality_degradation` | `True` | `data_quality_failure, data_drift` | `DATA_REMEDIATION_AND_PIPELINE_FIX` | `False` | `514` nulls (`schema_valid=False`); never retrain on corrupted inputs |
| `sprint2::synthetic_cyclone_impact_shift` | `True` | `data_drift` | `INVESTIGATE_DRIFT_AND_MONITOR` | `False` | Drift alone (`53.85%`) without label evaluation |
| `sprint3::baseline_holdout_test` | `False` | `none` | `NO_ACTION_HEALTHY` | `False` | All quality gates satisfied (`acc=0.9433`, `low_rec=0.7391`) |
| `sprint3::covariate_shift_hinterland_weighted` | `True` | `data_drift` | `INVESTIGATE_DRIFT_AND_MONITOR` | `False` | `61.54%` drift, but valid-label gates still pass (`low_rec=0.8214`) |
| `sprint3::covariate_shift_coastal_weighted` | `True` | `data_drift, performance_degradation` | `RETRAIN_CANDIDATE_WITH_HUMAN_REVIEW` | **`True`** | `73.08%` drift + valid-label `low_tier_recall=0.6154 < 0.70` |
| `sprint3::feature_perturbation_moderate` | `True` | `none` | `NO_ACTION_HEALTHY` | `False` | `30.77%` drift (<33%), gates still above minimums |
| `sprint3::feature_perturbation_severe` | `True` | `data_drift, performance_degradation` | `STRESS_TEST_SENSITIVITY_ALERT_ONLY` | `False` | `synthetic_fixed_labels` sensitivity drop—not real label shift |
| `sprint3::missingness_data_quality_degradation` | `True` | `data_quality_failure` | `DATA_REMEDIATION_AND_PIPELINE_FIX` | `False` | `107/282` rejected (`37.94%`); remediate pipeline first |

---

## 2. Controlled Challenger Training & Leakage Prevention

Implemented in [champion_challenger.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/champion_challenger.py) (`seed=42`):
1. **Disjoint Split Audit:** Verified `train` (`N=1,315`), `val` (`N=282`), and `test` (`N=282`) are strictly pairwise disjoint (`1,315 + 282 + 282 = 1,879`).
2. **Validation-Only Selection:** Evaluated 6 `RobustScaler + LogisticRegression` configurations (`C in {0.5, 1.0, 2.0}`, `class_weight in {None, "balanced"}`) fitted exclusively on `train` and scored solely on `val`. Winner frozen before touching `test`: `{'C': 1.0, 'class_weight': 'balanced', 'solver': 'lbfgs', 'max_iter': 500, 'random_state': 42}` (`val_accuracy=0.925532`, `val_macro_f1=0.917058`, `val_low_tier_recall=1.000000`, `val_generalization_gap=0.019104`).
3. **Staged Artifacts:** Saved solely under [models/candidates/v1.1.0-candidate/](file:///home/bhavanish/cyclone-preparedness-assistant/models/candidates/v1.1.0-candidate/logistic_regression_metadata.json) (`logistic_regression_tier.joblib`, `label_encoder.joblib`, `logistic_regression_metadata.json`).

---

## 3. Paired Evaluation Results (Held-Out Test Split, N=282)

| Metric | Champion (`v1.0.0`) | Challenger (`v1.1.0-candidate`) | Delta (Challenger − Champion) |
| :--- | ---: | ---: | ---: |
| Accuracy | `0.943262` | `0.904255` | `-0.039007` |
| Macro F1 | `0.906023` | `0.860751` | `-0.045271` |
| Weighted F1 | `0.942247` | `0.909327` | `-0.032920` |
| **Low-Tier Recall** | `0.739130` (`17/23`) | **`0.956522` (`22/23`)** | **`+0.217391`** |
| Log Loss | `0.149794` | `0.196403` | `+0.046610` |
| Brier (High / Low / Medium) | `0.023614 / 0.021356 / 0.044966` | `0.024501 / 0.039066 / 0.063568` | `+0.000887 / +0.017710 / +0.018602` |
| AHP Agreement Rate | `0.943262` | `0.904255` | `-0.039007` |
| AHP Disagreements | `16` | `27` | `+11` |
| Boundary Case Ratio | `0.024823` (`7`) | `0.028369` (`8`) | `+0.003546` |
| Valid / Total Coverage | `282 / 282` (`100%`) | `282 / 282` (`100%`) | `0` |

- **Champion Confusion Matrix (`['High', 'Low', 'Medium']`):** `[[85, 0, 5], [0, 17, 6], [3, 2, 164]]`
- **Challenger Confusion Matrix (`['High', 'Low', 'Medium']`):** `[[86, 0, 4], [0, 22, 1], [6, 16, 147]]`
- **Trade-Off Analysis:** Balanced class weighting reduces missed `Low`-tier villages from `6` to `1` (`+21.74%` Low recall), while shifting `16` `Medium` villages into `Low` (`+11` AHP disagreements, `-3.90%` accuracy, `+0.0466` log loss). Human governance review is therefore essential before any promotion decision.

---

## 4. Candidate Quality Gates, Registry Integrity & Rollback Verification

- **Candidate Quality Gates:** **PASS** (`11/11` checks passed: artifact existence, 26 features, scaler present, probability simplex `0.0 < 1e-5`, finite probabilities, AHP Low preservation `0.956522 >= 0.70`, `lr_accuracy_gate=0.904255 >= 0.85`, `lr_macro_f1_gate=0.860751 >= 0.80`, `lr_weighted_f1_gate=0.909327 >= 0.85`, `lr_low_tier_recall_gate=0.956522 >= 0.70`, `lr_generalization_gap_gate=0.037203 <= 0.08`). Verdict: `PROMOTION_ELIGIBLE_PENDING_HUMAN_APPROVAL` (`auto_promotion_permitted=False`).
- **Champion Integrity:** `active_version` remained `v1.0.0` before and after; all three SHA256 hashes in `models/` remained identical (`logistic_regression_tier.joblib`: `c7a4a48b...`, `label_encoder.joblib`: `c2288fc0...`, `logistic_regression_metadata.json`: `9d331ac7...`).
- **Candidate Registry Validation:** `v1.1.0-candidate` registered with `status="candidate"` and all 3 SHA256 artifact checks `VALID`.
- **Isolated Rollback Verification:** On a temporary isolated registry copy, `v1.0.0` → `v1.1.0-candidate` → `v1.0.0` succeeded (`rollback_succeeded=True`) without mutating `models/model_registry.json`.

---

## 5. Tests & Verification

- Workflow execution: `.venv/bin/python scripts/run_phase3_retraining_workflow.py --seed 42` → exited `0`.
- Targeted pytest run: `.venv/bin/pytest tests/test_phase3_retraining_and_challenger.py tests/test_local_model_registry.py tests/test_model_reproduction.py tests/test_model_quality_gates.py -v` → **33 passed** (`5` in [test_phase3_retraining_and_challenger.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_phase3_retraining_and_challenger.py), `6` in [test_local_model_registry.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_local_model_registry.py), `8` in [test_model_reproduction.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_model_reproduction.py), `14` in [test_model_quality_gates.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_model_quality_gates.py)).
- Lint check (`flake8 --select=E9,F63,F7,F82`) → exited `0`.
