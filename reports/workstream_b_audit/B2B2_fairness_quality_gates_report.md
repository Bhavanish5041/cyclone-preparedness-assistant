# Workstream B2B2 — Fairness-Aware Model Quality Gates Report (Shadow Mode)

**Date:** 2026-12-02  
**Branch:** `integration/phase3-monitoring`  
**Git HEAD:** `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6` (`62c070d`)  
**Mode:** Strictly **SHADOW MODE** (`shadow_mode=True`, `promotion_blocking=False`) — evaluates and reports validation-split fairness checks across pipelines without blocking promotions, modifying predictions, altering datasets/models, or activating `QualityGateRunner` promotion failure.

---

## 1. Architecture & Reused B2B1 Foundations

- **Fairness Gates Engine:** [fairness_gates.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/evaluation/fairness_gates.py)
- **CLI Runner:** [run_fairness_shadow_gates.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/run_fairness_shadow_gates.py)
- **Structured Output Artifact:** [b2b2_fairness_shadow_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/b2b2_fairness_shadow_gates.json)
- **Test Suite:** [test_fairness_quality_gates.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_fairness_quality_gates.py)

All subgroup metrics, 95% confidence intervals, ordinal mappings (`Low=0 < Medium=1 < High=2`), missing-label handling (`MISSING`), and sample-size classifications (`EMPTY`, `INSUFFICIENT_VERY_SMALL`, `SMALL_SAMPLE_WARNING`, `RELIABLE`) are imported directly from B2B1's [fairness.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/evaluation/fairness.py) with zero duplicated calculation code.

---

## 2. Classifier-Specific Gate Definitions & Threshold Rationale

### 2.1 Why Legacy `inter_district_mae_gap_max: 5.0` Is Not Reused
[model_quality_gates.json#L22](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json#L22) contains `"inter_district_mae_gap_max": 5.0`, which has zero callers anywhere in code and corresponds to a `0–100` continuous `preparedness_score` regressor. On a discrete 3-class surrogate under `Low=0 < Medium=1 < High=2`, ordinal MAE cannot exceed `2.0`, so `5.0` would never fail any possible model (`vacuously true`). B2B2 replaces it in shadow mode with the 7 classifier-native gates below.

### 2.2 Gate Specification & Provisional Thresholds (`FairnessGateThresholds`)

| # | Gate Name | Measured Quantity | Provisional Shadow Threshold | Min Support Eligibility | Rationale & Limitations |
|---|---|---|---|---|---|
| 1 | `inter_district_accuracy_gap` | `max(acc) - min(acc)` across eligible districts | `<= 0.08` *(provisional 8pp)* | Districts with `N >= 30` (`>= 2` districts) | Adopted from B2B1 proposal as a non-blocking shadow diagnostic. **Limitation:** Validation district counts (`DK=57`, `Udupi=43`) have `±8–12 pp` 95% Wilson CI widths, so an 8pp point-estimate cutoff is not yet statistically or operationally validated. |
| 2 | `inter_district_macro_f1_gap` | `max(macro_f1_present) - min(macro_f1_present)` | `<= 0.10` | Districts with `N >= 30` (`>= 2` districts) | Evaluates unweighted F1 across **present ground-truth classes** so districts structurally lacking `Low` units (`Udupi=0`) are not artificially penalized by 3-class denominator averaging. **Limitation:** Sensitive when a present class has tiny support (e.g., `Udupi Medium val n=11`). |
| 3 | `district_low_tier_recall_floor` | `min(Low recall)` across qualifying districts | `>= 0.70` | Districts with `Low support >= 20` (`>= 1` district) | Aligns with global `low_tier_recall_min: 0.70` ([model_quality_gates.json#L20](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json#L20)) at district granularity so high overall accuracy cannot mask weak detection of critical communities. **Limitation:** Flags `requires_explicit_human_review=True` whenever other districts lack `Low` support. |
| 4 | `inter_district_low_recall_gap` | `max(Low recall) - min(Low recall)` | `<= 0.15` | `>= 2` districts with `Low support >= 20` | Bounds critical sensitivity disparities only where `>= 2` districts have meaningful `Low` samples. **Limitation:** Structural `Low` scarcity in DK/Udupi triggers `INSUFFICIENT_DATA`. |
| 5 | `inter_district_ordinal_mae_gap` | `max(ord_mae) - min(ord_mae)` & `max_district ord_mae` | `gap <= 0.10` and `max <= 0.20` tiers | Districts with `N >= 30` (`>= 2` districts) | Classifier-native `[0, 2]` ordinal analog of MAE disparity plus an absolute per-district ceiling (`<= 0.20`, meaning `<= 1` tier error per `5` villages). |
| 6 | `district_mean_signed_ordinal_error` | `mean(y_pred_ord - y_true_ord)` across eligible districts | `[-0.15, +0.10]` tiers | Districts with `N >= 30` (`>= 1` district) | Asymmetric safety-first bound: tighter `+0.10` ceiling against **upward overprediction** (false optimism / under-estimating vulnerability) than `-0.15` conservative underprediction. |
| 7 | `district_x_vulnerability_tier_representation` | Share of expected `District × Tier` cells with `N >= 20` | `100%` of cells `>= 20` | Expected `(district, vulnerability_tier)` cells | Audits intersectional sample adequacy across all `3 × 5 = 15` `District × CVI vulnerability_tier` cells (and reports `3 × 3 = 9` `District × preparedness_tier` counts). **Limitation:** Never treats missing/empty intersections as `PASS`. |

---

## 3. Insufficient-Data Policy (Semantic Separation)

Each gate distinguishes three non-interchangeable states:
1. **`PASS` / `FAIL` (Measured Result):** Returned only when minimum sample thresholds (`N >= 30` per district, `Low support >= 20`, or all expected intersection cells `>= 20`) are satisfied on valid non-missing subgroup labels.
2. **Zero Support (`support == 0`):** A district with `0` ground-truth `Low` villages (`Udupi` in all splits) has `Low recall = None` (`ZERO_SUPPORT`). It is **never** cast to `0.0` (which would fabricate a poor recall failure) and **never** ignored to claim parity `PASS`.
3. **Missing Subgroup Data (`MISSING` / Null Column / `N < threshold`):** Missing (`NaN`/`None`/blank) subgroup rows are labeled `MISSING`, excluded from eligible district parity calculations, and trigger `requires_explicit_human_review = True`. If fewer than `2` named districts qualify (or expected intersection coverage is `< 100%`), the gate returns **`INSUFFICIENT_DATA`** requiring explicit human review before any promotion decision relying on that dimension.

---

## 4. Validation-Only Shadow Evaluation Evidence (`N=282`)

Per evaluation integrity rules, **shadow gates evaluate strictly on the frozen validation split (`val`, `N=282`)** after `assert_disjoint_splits` verifies `train (1,315) / val (282) / test (282)` separation (`test` remains isolated as untouched final evaluation).

### 4.1 Champion (`v1.0.0`) vs. Challenger (`v1.1.0-candidate`) Validation Shadow Results

| Shadow Gate | Champion `v1.0.0` (`val`, `N=282`) | Challenger `v1.1.0-candidate` (`val`, `N=282`) | Sample Counts (`val`) |
|---|---|---|---|
| `inter_district_accuracy_gap` (`<= 0.08`) | **`FAIL`** (`0.1346`; DK `0.8421`, Udupi `0.9767`, UK `0.9615`) | **`PASS`** (`0.0763`; DK `0.8772`, Udupi `0.9535`, UK `0.9341`) | `DK=57, Udupi=43, UK=182` |
| `inter_district_macro_f1_gap` (`<= 0.10`) | **`PASS`** (`0.0773`) | **`PASS`** (`0.0198`) | `DK=57, Udupi=43, UK=182` |
| `district_low_tier_recall_floor` (`>= 0.70`) | **`PASS`** (`0.8636`, `19/22` UK) *(review flagged for DK/Udupi)* | **`PASS`** (`1.0000`, `22/22` UK) *(review flagged for DK/Udupi)* | `Low`: `UK=22, DK=1, Udupi=0` |
| `inter_district_low_recall_gap` (`<= 0.15`) | **`INSUFFICIENT_DATA`** (`N/A`) | **`INSUFFICIENT_DATA`** (`N/A`) | Only `1` district `>= 20` |
| `inter_district_ordinal_mae_gap` (`<= 0.10 / max 0.20`) | **`FAIL`** (`gap=0.1346`, `max=0.1579`) | **`PASS`** (`gap=0.0763`, `max=0.1228`) | `DK=57, Udupi=43, UK=182` |
| `district_mean_signed_ordinal_error` (`[-0.15, +0.10]`) | **`PASS`** (`+0.0233`, span `[-0.0175, +0.0233]`) | **`PASS`** (`+0.0465`, span `[-0.0220, +0.0465]`) | `DK=57, Udupi=43, UK=182` |
| `district_x_vulnerability_tier_representation` (`N >= 20`) | **`INSUFFICIENT_DATA`** (`2/15 = 0.1333` cells) | **`INSUFFICIENT_DATA`** (`2/15 = 0.1333` cells) | `2` reliable, `13` empty/small |
| **Overall Shadow Decision (`promotion_blocking=False`)** | **`FAIL`** (`SHADOW_FAIL_REVIEW_RECOMMENDED`: `3 PASS, 2 FAIL, 2 INSUFFICIENT_DATA`) | **`INSUFFICIENT_DATA`** (`SHADOW_INSUFFICIENT_DATA_REVIEW_REQUIRED`: `5 PASS, 0 FAIL, 2 INSUFFICIENT_DATA`) | Non-blocking |

- **Observation:** Evaluating validation-only shadow gates immediately surfaces why Champion `v1.0.0` shows a `13.46 pp` validation gap (`Dakshina Kannada=0.8421` vs `Udupi=0.9767`), while balanced Challenger `v1.1.0-candidate` narrows every validation disparity gate (`0` failures), still honestly reporting `INSUFFICIENT_DATA` on cross-district `Low` recall parity and intersections.

---

## 5. Pipeline & Gate Integration Details

1. **`ModelQualityPipeline` ([model_quality_pipeline.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/evaluation/model_quality_pipeline.py)):**
   - Added `_evaluate_fairness_shadow_gates()` executing `evaluate_validation_shadow_fairness()` on the validation split and attaching `"fairness_shadow_gates"` to `model_quality_report.json` + a dedicated Section 5 table in `model_quality_summary.md`.
   - `quality_gates` and `pipeline_status` remain completely unaffected (`PASSED`, non-blocking).
2. **`QualityGateRunner` ([quality_checks.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/quality_checks.py)):**
   - Added `run_fairness_shadow_checks()` populating `results["fairness_shadow"]`, `"fairness_shadow_gates"` inside `readiness_report`, and Section 2 in its Markdown summary **without calling `record_check` against `self.all_passed`**, preserving `PROMOTION_ELIGIBLE` status.
3. **Champion/Challenger Workflow ([champion_challenger.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/champion_challenger.py)):**
   - Extended `evaluate_candidate_quality_gates(..., val_df_with_metadata=None)` to attach validation-only `"fairness_shadow_gates"` (and explicitly return `INSUFFICIENT_DATA` rather than falling back to `X_test` if validation metadata is omitted).
   - `run_champion_challenger_workflow()` computes paired validation-only shadow fairness reports for both `"champion"` and `"challenger"` with zero impact on candidate registry promotion eligibility (`auto_promoted=False`).

---

## 6. Test Verification Results

Ran the 12-file fairness, quality gate, champion-challenger, registry, degradation, decision-engine, and inference suite cleanly after final edits:

- Command: `.venv/bin/pytest -v -W ignore tests/test_fairness_quality_gates.py tests/test_fairness_evaluation.py tests/test_model_quality_gates.py tests/test_phase3_retraining_and_challenger.py tests/test_model_quality.py tests/test_model_integrity_and_safeguards.py tests/test_local_model_registry.py tests/test_phase3_performance_degradation.py tests/test_data_consistency_phase4_4_1.py tests/test_decision_engine.py tests/test_decision_support.py tests/test_api_model_inference.py`
- **Result:** **`155 passed in 118.50s`** (`0 failed`, `0 skipped`), including all **`10`** tests in [test_fairness_quality_gates.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_fairness_quality_gates.py) covering:
  - `PASS` and `FAIL` outcomes across all numeric gates (including conservative negative bias `< -0.15`).
  - `INSUFFICIENT_DATA` and explicit human review triggers on missing columns, zero-support `Low` classes, and small groups (`N < 30`).
  - Missing (`NaN`) subgroup values excluded from parity gating while retaining explicit counts.
  - Deterministic repeated runs and strict validation/test split isolation (`X_test` never used if `val_df_with_metadata` omitted).
  - Non-blocking integration with `QualityGateRunner`, `ModelQualityPipeline`, `evaluate_candidate_quality_gates`, and `run_champion_challenger_workflow`.

---

## 7. Recommendations for Eventual Gate Enforcement

Before transitioning selected fairness gates from shadow mode to promotion-blocking enforcement in a future stage:
1. **Replace Point-Estimate Gap Cutoffs on `N ~ 43–59` Slices with Statistical Stability Criteria:** Because Dakshina Kannada (`n=57`) exhibits `~±10 pp` binomial variance between `val` (`0.8421`) and `test` (`0.9322`), evaluate future blocking parity via stratified K-fold validation (`train+val`, preserving held-out `test`) or 95% Wilson CI overlap rather than an unadjusted single-split `<= 0.08` cutoff.
2. **Require Explicit Governance Waiver Semantics for Structural `INSUFFICIENT_DATA`:** Keep `inter_district_low_recall_gap` and `district_x_vulnerability_tier_representation` as **human-sign-off gates (`INSUFFICIENT_DATA` $\rightarrow$ governance review)** rather than auto-failing models for real regional scarcity of `Low`-tier villages in Udupi/Dakshina Kannada.
3. **Retire `inter_district_mae_gap_max: 5.0` from `configs/model_quality_gates.json`:** Replace the unused key cleanly alongside explicit shadow vs enforced flags when gate enforcement is authorized.
