# Phase 3 Sprint 3 Report: Controlled Model Performance Degradation Experiment

**Experiment ID:** `EXP-P3-S3`  
**Generated (UTC):** `2026-11-27T19:56:26.553148+00:00`  
**Status:** Completed  
**Artifacts:** [degradation_experiment_results.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_degradation/degradation_experiment_results.json) | [degradation_experiment_report.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_degradation/degradation_experiment_report.md) | [degradation_comparison.png](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_degradation/degradation_comparison.png)

> **METHODOLOGY & LIMITATIONS NOTICE:** Baseline and covariate-shift scenarios evaluate **unmodified** held-out records with verified deterministic AHP labels. Feature-perturbation scenarios hold reference AHP labels fixed while perturbing inputs to test surrogate sensitivity—they are **SYNTHETIC robustness tests** and do **NOT** represent real cyclone impacts, causal outcomes, or live hazard forecasts.

---

## 1. Model, Dataset & Evaluation Methodology

- **Model Evaluated:** `village-preparedness-classifier` (`v1.0.0`, `RobustScaler + Multinomial LogisticRegression`), loaded via `load_registered_model("village-preparedness-classifier:v1.0.0")` ([load_registered_model.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/load_registered_model.py)).
- **Evaluation Split:** `split_indices["test"]` ($N=282$; class counts: `High=90`, `Medium=169`, `Low=23`) of [modelling_dataset.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet).
- **Drift Reference Split:** `split_indices["train"]` ($N=1,315$) compared via `compute_data_drift()` ([model_quality.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/model_quality.py)).
- **Reproducibility Seed:** `42`.
- **Pipeline Validation & No Silent Imputation:** Every batch is validated at batch level via `FeatureSchemaValidator` and row-by-row via `RegisteredModelContainer.validate_and_align_input()`. Invalid rows are rejected rather than imputed or silently dropped.
- **Exact Definition of Effective Coverage Accuracy:**
  $$\text{Effective Coverage Accuracy} = \frac{\text{Correct Predictions on Valid Rows}}{\text{Total Input Samples }(N=282)}$$
  When `rejected_invalid_samples == 0`, effective coverage accuracy equals valid-subset accuracy. When rows are rejected due to missing values, effective coverage accuracy penalizes unserved records so data-quality outages cannot be disguised by high accuracy on surviving rows.

---

## 2. Scenario Results Summary (`seed=42`)

| Scenario ID | Valid / Total | Rejected (%) | Drift Share | Accuracy | Eff. Cov. Acc | Macro F1 | Weighted F1 | Low Recall | Log Loss | Boundary % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_holdout_test` | 282 / 282 | 0 (0.0%) | 0.0% | `0.943262` | `0.943262` | `0.906023` | `0.942247` | `0.739130` | `0.149794` | 2.48% (`7`) |
| `covariate_shift_hinterland_weighted` | 282 / 282 | 0 (0.0%) | 61.54% | `0.936170` | `0.936170` | `0.906941` | `0.935860` | `0.821429` | `0.148428` | 2.48% (`7`) |
| `covariate_shift_coastal_weighted` | 282 / 282 | 0 (0.0%) | 73.08% | `0.932624` | `0.932624` | `0.875934` | `0.931880` | `0.615385` | `0.199366` | 3.19% (`9`) |
| `feature_perturbation_moderate` *(SYNTHETIC)* | 282 / 282 | 0 (0.0%) | 30.77% | `0.890071` | `0.890071` | `0.851594` | `0.891302` | `0.869565` | `0.250070` | 6.03% (`17`) |
| `feature_perturbation_severe` *(SYNTHETIC)* | 282 / 282 | 0 (0.0%) | 50.00% | `0.397163` | `0.397163` | `0.317817` | `0.360106` | `1.000000` | `3.143858` | 4.61% (`13`) |
| `missingness_data_quality_degradation` | 175 / 282 | 107 (37.94%) | 0.0% | `0.954286` | **`0.592199`** | `0.940177` | `0.954109` | `0.875000` | `0.120589` | 2.86% (`5`) |

---

## 3. Deltas Relative to Baseline

| Scenario ID | Δ Accuracy | Δ Eff. Cov. Acc | Δ Macro F1 | Δ Weighted F1 | Δ Low Recall | Δ Log Loss | Δ Boundary Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_holdout_test` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.000000` |
| `covariate_shift_hinterland_weighted` | `-0.007092` | `-0.007092` | `+0.000918` | `-0.006387` | `+0.082298` | `-0.001366` | `0.000000` |
| `covariate_shift_coastal_weighted` | `-0.010638` | `-0.010638` | `-0.030089` | `-0.010367` | `-0.123746` | `+0.049572` | `+0.007092` |
| `feature_perturbation_moderate` *(SYNTHETIC)* | `-0.053191` | `-0.053191` | `-0.054429` | `-0.050945` | `+0.130435` | `+0.100276` | `+0.035461` |
| `feature_perturbation_severe` *(SYNTHETIC)* | `-0.546099` | `-0.546099` | `-0.588206` | `-0.582140` | `+0.260870` | `+2.994064` | `+0.021277` |
| `missingness_data_quality_degradation` | `+0.011023` | **`-0.351064`** | `+0.034154` | `+0.011862` | `+0.135870` | `-0.029205` | `+0.003749` |

---

## 4. Per-Scenario Confusion Matrices, Per-Tier Metrics & Brier Scores

Label order in all confusion matrices is `['High', 'Low', 'Medium']` (rows = true AHP tier, columns = predicted tier):

1. **`baseline_holdout_test` (Exact match to [logistic_regression_metadata.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json)):**
   - **Per-Tier (`P / R / F1 / n`):** High `0.9659 / 0.9444 / 0.9551 (90)`, Low `0.8947 / 0.7391 / 0.8095 (23)`, Medium `0.9371 / 0.9704 / 0.9535 (169)`.
   - **Confusion Matrix:** `[[85, 0, 5], [0, 17, 6], [3, 2, 164]]`.
   - **Brier Scores:** High `0.023614`, Low `0.021356`, Medium `0.044966`.
   - **AHP Agreement Rate:** `0.943262`.

2. **`covariate_shift_hinterland_weighted` (5x weight when `dist_coast_km >= 15` or `road_connectivity_score <= 2.0`):**
   - **Per-Tier:** High `0.9538 / 0.9118 / 0.9323 (68)`, Low `0.8519 / 0.8214 / 0.8364 (28)`, Medium `0.9421 / 0.9624 / 0.9521 (186)`.
   - **Confusion Matrix:** `[[62, 0, 6], [0, 23, 5], [3, 4, 179]]`.
   - **Brier Scores:** High `0.023177`, Low `0.021414`, Medium `0.044583`.
   - **AHP Agreement Rate:** `0.936170`.

3. **`covariate_shift_coastal_weighted` (5x weight when `dist_coast_km < 15`):**
   - **Per-Tier:** High `0.9759 / 0.9419 / 0.9586 (172)`, Low `1.0000 / 0.6154 / 0.7619 (13)`, Medium `0.8611 / 0.9588 / 0.9073 (97)`.
   - **Confusion Matrix:** `[[162, 0, 10], [0, 8, 5], [4, 0, 93]]`.
   - **Brier Scores:** High `0.043841`, Low `0.013781`, Medium `0.057613`.
   - **AHP Agreement Rate:** `0.932624`.

4. **`feature_perturbation_moderate` *(SYNTHETIC, Fixed Labels)*:**
   - **Per-Tier:** High `1.0000 / 0.8000 / 0.8889 (90)`, Low `0.6667 / 0.8696 / 0.7547 (23)`, Medium `0.8833 / 0.9408 / 0.9112 (169)`.
   - **Confusion Matrix:** `[[72, 0, 18], [0, 20, 3], [0, 10, 159]]`.
   - **Brier Scores:** High `0.046904`, Low `0.029798`, Medium `0.076689`.
   - **AHP Agreement Rate:** `0.890071`.

5. **`feature_perturbation_severe` *(SYNTHETIC, Fixed Labels)*:**
   - **Per-Tier:** High `1.0000 / 0.0556 / 0.1053 (90)`, Low `0.2130 / 1.0000 / 0.3511 (23)`, Medium `0.4970 / 0.4970 / 0.4970 (169)`.
   - **Confusion Matrix:** `[[5, 0, 85], [0, 23, 0], [0, 85, 84]]`.
   - **Brier Scores:** High `0.286100`, Low `0.231522`, Medium `0.514798`.
   - **AHP Agreement Rate:** `0.397163`.

6. **`missingness_data_quality_degradation` (Valid Subset `N=175`, Rejected `107`):**
   - **Injected Null Counts:** `elevation_mean: 18`, `avg_household_size: 24`, `road_connectivity_score: 31`, `drinking_water_score: 16`, `n_gauges_20km: 24`, `monitoring_coverage: 26`.
   - **Per-Tier (Valid Subset):** High `0.9649 / 0.9483 / 0.9565 (58)`, Low `0.9333 / 0.8750 / 0.9032 (16)`, Medium `0.9515 / 0.9703 / 0.9608 (101)`.
   - **Confusion Matrix (Valid Subset):** `[[55, 0, 3], [0, 14, 2], [2, 1, 98]]`.
   - **Brier Scores (Valid Subset):** High `0.022433`, Low `0.013049`, Medium `0.035475`.
   - **AHP Agreement Rate (Valid Subset):** `0.954286`.

---

## 5. Key Observations & Limitations

1. **Drift vs Performance Decoupling:** High covariate drift (`61.54%`–`73.08%`) with valid unmodified labels produced only small changes in overall accuracy (`-0.0071` to `-0.0106`), demonstrating that distributional drift alone does not prove overall accuracy collapse.
2. **Subgroup Minority-Class Sensitivity:** Under `covariate_shift_coastal_weighted`, `Low`-tier recall fell by `-0.1237` (to `0.6154`) and log loss increased (`+0.0496`). However, the held-out test split contains only `23` `Low`-tier villages (all in Uttara Kannada, with only `2` within `dist_coast_km < 15`), so coastal `Low`-tier recall (`n=13` resampled) carries high sampling variance.
3. **Fixed-Label Feature Perturbation Caveat:** In `feature_perturbation_moderate` and `feature_perturbation_severe`, features shift downward (worse roads, shelters, hospitals, higher CVI) while original AHP labels stay fixed. The model behaves conservatively (shifting `High→Medium` and `Medium→Low`, driving `Low` recall to `1.0000` at precision `0.2130`). This measures input sensitivity, not real-world capacity change.
4. **Why Coverage Monitoring Matters:** In `missingness_data_quality_degradation`, batch validation fails (`batch_schema_valid=False`) and `37.94%` of records (`107/282`) are rejected. Reporting only valid-subset accuracy (`0.9543`, `+0.0110` above baseline) would hide a severe operational outage (`effective_coverage_accuracy=0.5922`, `-0.3511`).

---

## 6. Verification & Tests

- Runner execution: `.venv/bin/python scripts/run_phase3_degradation_experiment.py --seed 42` → exited `0`.
- Tests: `.venv/bin/pytest tests/test_phase3_performance_degradation.py tests/test_model_quality.py -v` → **33 passed** (`4` in [test_phase3_performance_degradation.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_phase3_performance_degradation.py), `29` in [test_model_quality.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_model_quality.py)).
- Lint: `flake8` syntax/undefined checks on Sprint 3 files → exited `0`.
