# Phase 3 Sprint 2 Report: Synthetic Production Drift Simulation & Monitoring

**Experiment ID:** `EXP-P3-S2`  
**Generated (UTC):** `2026-11-27T19:51:26.139472+00:00`  
**Status:** Completed  
**Master Artifacts:** [drift_simulation_summary.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/drift_simulation_summary.json) | [drift_simulation_report.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/drift_simulation_report.md)

> **SYNTHETIC DATA NOTICE:** All comparison batches in this experiment are reproducibly generated **SYNTHETIC** simulations created solely to exercise distributional drift and data-quality monitoring. They do **NOT** represent actual observed village surveys, live cyclone impacts, physical hazard forecasts, or predictive performance degradation.

---

## 1. Objective & Scope

Validate the repository's existing drift and data-quality monitoring stack ([model_quality.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/model_quality.py)) across five configurable, reproducible synthetic production scenarios over the canonical 26-feature schema.

---

## 2. Reference Dataset, Schema & Configuration

- **Reference Dataset:** `split_indices["train"]` (`N=1,315`) from [modelling_dataset.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet), defined in [logistic_regression_metadata.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json).
- **Simulated Batch Size:** `N=500` records per scenario.
- **Reproducibility Seed:** `42` (per-scenario deterministic RNG derived as `base_seed + idx * 1009`).
- **Canonical Feature Schema (26 features in strict fit order):** `dist_coast_km`, `elevation_mean`, `avg_household_size`, `sc_share`, `st_share`, `vulnerable_pop_share`, `road_connectivity_score`, `drinking_water_score`, `n_hc_10km`, `n_phc_chc_10km`, `n_gauges_20km`, `n_shelters_10km`, `cvi_physical`, `cvi_social`, `has_pucca_road`, `has_major_district_road`, `bus_connectivity`, `log1p_population`, `log1p_pop_density_sqkm`, `log1p_dist_nearest_shelter_km`, `log1p_dist_nearest_hospital_km`, `coastal_risk_score`, `evacuation_sufficiency`, `vulnerability_exposure`, `infra_composite`, `monitoring_coverage`.
- **Statistical & Monitoring Methods Reused:**
  - `FeatureSchemaValidator` (strict 26-feature presence, fit order, dtype, `NaN`, and `±Inf` checks).
  - `ModelQualityMonitor.run_monitoring_cycle()` + `compute_data_drift()` (two-sample Kolmogorov-Smirnov test at $\alpha = 0.05$, first Wasserstein distance, dataset drift alert at `drift_share >= 0.33`).
  - `compute_psi()` (10-quantile-bin Population Stability Index).
  - `EvidentlyReportGenerator` (Evidently AI `0.7.23`, `DataQualityPreset` and `DataDriftPreset`), supported outside pytest via the pandas 3.x compatibility alias in [src/monitoring/__init__.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/__init__.py).

---

## 3. Scenario Definitions

| Scenario ID | Category | Changed Features | Mechanism |
| :--- | :--- | ---: | :--- |
| `baseline_no_drift` | `baseline` | 0 | Uniform bootstrap resampling (`N=500`) from reference training split; no perturbation or nulls. |
| `sudden_covariate_drift` | `covariate_drift` | 12 | Abrupt shift toward dense, low-elevation, high-exposure coastal settlements (`dist_coast_km * 0.35`, `elevation_mean * 0.40`, `coastal_risk_score +0.35`, `cvi_physical +8.5`, `cvi_social +5.0`, `vulnerable_pop_share +0.18`, `sc_share +0.08`, `vulnerability_exposure +0.22`, `log1p_population +1.1`, `log1p_pop_density_sqkm +1.2`, `log1p_dist_nearest_shelter_km +0.65`, `log1p_dist_nearest_hospital_km +0.55` + small noise, clipped). |
| `gradual_covariate_drift` | `gradual_drift` | 11 | Row-wise linear ramp $\alpha \in [0, 1]$ across ordered batch degrading `road_connectivity_score`, `drinking_water_score`, `n_hc_10km`, `n_phc_chc_10km`, `n_gauges_20km`, `n_shelters_10km`, `bus_connectivity`, `infra_composite`, `monitoring_coverage` while increasing shelter/hospital log-distances. |
| `missingness_data_quality_degradation` | `data_quality` | 8 | Injects `NaN`s at 12%–20% rates into 6 columns (`elevation_mean`, `avg_household_size`, `road_connectivity_score`, `drinking_water_score`, `n_gauges_20km`, `monitoring_coverage`) + additive `N(0, 0.45*std)` noise on `dist_coast_km` and `cvi_physical`. |
| `synthetic_cyclone_impact_shift` *(SYNTHETIC)* | `synthetic_stress_shift` | 14 | Hypothetical post-disruption stress shift: flips binary road/bus indicators `1→0` (40%–60%), reduces connectivity/water/infra/monitoring/gauges/shelters/evacuation sufficiency, and increases shelter/hospital distances, `cvi_physical (+6.5)`, and `vulnerability_exposure (+0.18)`. |

---

## 4. Per-Scenario Results

### 4.1 Native Statistical Engine & Schema Validation (`seed=42`, `N=500` vs `N=1,315`)

| Scenario ID | Schema Valid | Null Cells | Native Drifted Features | Drift Share | Dataset Drift ($\ge 0.33$) | Max PSI | Mean PSI |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `baseline_no_drift` | `True` | 0 | 0 / 26 | 0.00% (`0.0`) | `False` | 0.036222 | 0.016853 |
| `sudden_covariate_drift` | `True` | 0 | 12 / 26 | 46.15% (`0.4615`) | `True` | 13.043876 | 2.549674 |
| `gradual_covariate_drift` | `True` | 0 | 11 / 26 | 42.31% (`0.4231`) | `True` | 1.631673 | 0.258641 |
| `missingness_data_quality_degradation` | `False` | 514 | 2 / 26 | 7.69% (`0.0769`) | `False` | 1.452664 | 0.077425 |
| `synthetic_cyclone_impact_shift` *(SYNTHETIC)* | `True` | 0 | 14 / 26 | 53.85% (`0.5385`) | `True` | 12.705363 | 1.936826 |

### 4.2 Gradual Window Progression & Missingness Breakdown
- **`gradual_covariate_drift` Ordered Windows:**
  - `t1` (`N=167`): `9/26` drifted (`drift_share=0.3462`, `dataset_drift_detected=True`)
  - `t2` (`N=167`): `10/26` drifted (`drift_share=0.3846`, `dataset_drift_detected=True`)
  - `t3` (`N=166`): `11/26` drifted (`drift_share=0.4231`, `dataset_drift_detected=True`)
- **`missingness_data_quality_degradation` Null Counts (`514` total null cells):**
  `elevation_mean: 89`, `avg_household_size: 81`, `road_connectivity_score: 66`, `drinking_water_score: 61`, `n_gauges_20km: 102`, `monitoring_coverage: 115`.

### 4.3 Top Shifted Features per Scenario (Native KS / Wasserstein / PSI)
- **`baseline_no_drift`:** `dist_coast_km` (KS `0.0609`, $p=0.1293$, PSI `0.024171`), `elevation_mean` (KS `0.0608`, $p=0.1306$, PSI `0.027224`), `coastal_risk_score` (KS `0.0606`, $p=0.1329$, PSI `0.018068`). All $p > 0.05$.
- **`sudden_covariate_drift`:** `coastal_risk_score` (KS `0.8123`, $p=3.85\times 10^{-244}$, Wasserstein `0.3369`, PSI `13.043876`), `cvi_social` (KS `0.8004`, PSI `11.014015`), `vulnerable_pop_share` (KS `0.7064`, PSI `8.415574`), `cvi_physical` (KS `0.6684`, PSI `8.05818`), `log1p_dist_nearest_hospital_km` (KS `0.5929`, PSI `0.573324`).
- **`gradual_covariate_drift`:** `infra_composite` (KS `0.4510`, Wasserstein `0.1143`, PSI `1.202194`), `log1p_dist_nearest_hospital_km` (KS `0.4357`, PSI `0.300009`), `drinking_water_score` (KS `0.4319`, PSI `0.983746`), `monitoring_coverage` (KS `0.4069`, PSI `0.931477`), `road_connectivity_score` (KS `0.4028`, PSI `1.631673`).
- **`missingness_data_quality_degradation`:** `cvi_physical` (KS `0.2339`, $p=7.01\times 10^{-18}$, PSI `1.452664`), `dist_coast_km` (KS `0.1037`, $p=7.53\times 10^{-4}$, PSI `0.186102`).
- **`synthetic_cyclone_impact_shift`:** `road_connectivity_score` (KS `0.7878`, Wasserstein `1.0458`, PSI `12.705363`), `monitoring_coverage` (KS `0.7348`, PSI `7.485248`), `infra_composite` (KS `0.7209`, PSI `7.727748`), `cvi_physical` (KS `0.6684`, PSI `8.278295`), `log1p_dist_nearest_hospital_km` (KS `0.6529`, PSI `0.752664`).

### 4.4 Evidently AI Suite Summary (`0.7.23`)

| Scenario ID | DataQuality Rows / Missing | Evidently Drifted Columns | Share | Evidently `dataset_drift` (0.50 preset) | HTML & JSON Artifacts |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `baseline_no_drift` | 500 rows / 0 missing | 2 / 26 | 7.69% (`0.0769`) | `False` | [data_quality.html](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/scenarios/baseline_no_drift/evidently/baseline_no_drift_data_quality.html), [feature_drift.html](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/scenarios/baseline_no_drift/evidently/baseline_no_drift_feature_drift.html) |
| `sudden_covariate_drift` | 500 rows / 0 missing | 12 / 26 | 46.15% (`0.4615`) | `False` | [data_quality.html](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/scenarios/sudden_covariate_drift/evidently/sudden_covariate_drift_data_quality.html), [feature_drift.html](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/scenarios/sudden_covariate_drift/evidently/sudden_covariate_drift_feature_drift.html) |
| `gradual_covariate_drift` | 500 rows / 0 missing | 10 / 26 | 38.46% (`0.3846`) | `False` | [data_quality.html](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/scenarios/gradual_covariate_drift/evidently/gradual_covariate_drift_data_quality.html), [feature_drift.html](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/scenarios/gradual_covariate_drift/evidently/gradual_covariate_drift_feature_drift.html) |
| `missingness_data_quality_degradation` | 500 rows / 514 missing | 2 / 26 | 7.69% (`0.0769`) | `False` | [data_quality.html](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/scenarios/missingness_data_quality_degradation/evidently/missingness_data_quality_degradation_data_quality.html), [feature_drift.html](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/scenarios/missingness_data_quality_degradation/evidently/missingness_data_quality_degradation_feature_drift.html) |
| `synthetic_cyclone_impact_shift` | 500 rows / 0 missing | 14 / 26 | 53.85% (`0.5385`) | `True` | [data_quality.html](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/scenarios/synthetic_cyclone_impact_shift/evidently/synthetic_cyclone_impact_shift_data_quality.html), [feature_drift.html](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/scenarios/synthetic_cyclone_impact_shift/evidently/synthetic_cyclone_impact_shift_feature_drift.html) |

*(Matching `.json` files and per-scenario `<scenario_id>_report.json` files are co-located under `reports/phase3_drift_simulation/scenarios/`.)*

---

## 5. Interpretation & Limitations

- **Zero False Alarms on Baseline:** Native KS tests flag `0/26` features on `baseline_no_drift` (`max_psi=0.036222`), and Evidently remains below drift thresholds (`2/26`, `dataset_drift=False`).
- **Threshold Sensitivity (`0.33` vs `0.50`):** Native `compute_data_drift()` triggers dataset drift at `>= 33%` (`sudden_covariate_drift` 46.15%, `gradual_covariate_drift` 42.31%, `synthetic_cyclone_impact_shift` 53.85%), whereas Evidently's default `DataDriftPreset()` sets `dataset_drift=True` at `>= 50%` (`53.85%`).
- **Data-Quality Isolation:** `missingness_data_quality_degradation` is caught immediately by `FeatureSchemaValidator` (`schema_valid=False`, `514` null cells) and Evidently `DataQualityPreset`, confirming why schema checks must remain active before drift or inference.
- **Limitations:** Synthetic batches model distributional perturbations only; they do not represent real post-cyclone field surveys and do not establish model accuracy degradation on their own (addressed in Sprint 3).

---

## 6. Verification & Tests

- Runner execution: `.venv/bin/python scripts/run_phase3_drift_simulation.py --seed 42 --n-samples 500` → exited `0`.
- Tests: `.venv/bin/pytest tests/test_phase3_synthetic_drift.py tests/test_model_quality_monitoring.py -v` → **29 passed** (`5` in [test_phase3_synthetic_drift.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_phase3_synthetic_drift.py), `24` in [test_model_quality_monitoring.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_model_quality_monitoring.py)).
- Lint: `flake8` syntax/undefined checks on Sprint 2 files → exited `0`.
