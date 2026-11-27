# Phase 3 Sprint 3: Controlled Model Performance Degradation Report

> **METHODOLOGY & LIMITATIONS NOTICE:** CONTROLLED ROBUSTNESS & DEGRADATION EXPERIMENT: Baseline and covariate-shift scenarios use unmodified held-out records with verified AHP-derived preparedness tier labels. Feature-perturbation scenarios hold reference AHP labels fixed while perturbing inputs to test surrogate sensitivity; they are SYNTHETIC robustness tests and do NOT represent real cyclone impacts, causal outcomes, or live hazard forecasts.

## 1. Experimental Setup & Methodology
- **Generated (UTC):** `2026-11-27T19:56:26.553148+00:00`
- **Model Evaluated:** `village-preparedness-classifier` (Version `v1.0.0`)
- **Dataset & Split:** `/home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet` — `split_70_15_15 held-out test split` (`N=282`)
- **Reproducibility Seed:** `42`
- **Canonical Features:** `26 features` (strict order validated via `FeatureSchemaValidator`)
- **Class Labels:** `['High', 'Low', 'Medium']` (AHP-derived preparedness capacity tiers)

## 2. Scenario Comparison Table

| Scenario | Category | Valid / Total | Rejected | Drift Share | Accuracy | Eff. Cov. Acc | Macro F1 | Low Recall | Log Loss | Boundary % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_holdout_test` | baseline | 282/282 | 0 (0.0%) | 0.0% | 0.9433 | 0.9433 | 0.9060 | 0.7391 | 0.1498 | 2.5% |
| `covariate_shift_hinterland_weighted` | covariate_shift_valid_labels | 282/282 | 0 (0.0%) | 61.5% | 0.9362 | 0.9362 | 0.9069 | 0.8214 | 0.1484 | 2.5% |
| `covariate_shift_coastal_weighted` | covariate_shift_valid_labels | 282/282 | 0 (0.0%) | 73.1% | 0.9326 | 0.9326 | 0.8759 | 0.6154 | 0.1994 | 3.2% |
| `feature_perturbation_moderate` | feature_perturbation_robustness | 282/282 | 0 (0.0%) | 30.8% | 0.8901 | 0.8901 | 0.8516 | 0.8696 | 0.2501 | 6.0% |
| `feature_perturbation_severe` | feature_perturbation_robustness | 282/282 | 0 (0.0%) | 50.0% | 0.3972 | 0.3972 | 0.3178 | 1.0000 | 3.1439 | 4.6% |
| `missingness_data_quality_degradation` | data_quality_degradation | 175/282 | 107 (37.9%) | 0.0% | 0.9543 | 0.5922 | 0.9402 | 0.8750 | 0.1206 | 2.9% |

## 3. Metric Deltas Relative to Baseline

| Scenario | Δ Accuracy | Δ Eff. Cov. Acc | Δ Macro F1 | Δ Low Recall | Δ Log Loss | Δ Boundary Share |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_holdout_test` | `0.0000` (ref) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0%` |
| `covariate_shift_hinterland_weighted` | -0.0071 | -0.0071 | +0.0009 | +0.0823 | -0.0014 | +0.0% |
| `covariate_shift_coastal_weighted` | -0.0106 | -0.0106 | -0.0301 | -0.1237 | +0.0496 | +0.7% |
| `feature_perturbation_moderate` | -0.0532 | -0.0532 | -0.0544 | +0.1304 | +0.1003 | +3.5% |
| `feature_perturbation_severe` | -0.5461 | -0.5461 | -0.5882 | +0.2609 | +2.9941 | +2.1% |
| `missingness_data_quality_degradation` | +0.0110 | -0.3511 | +0.0342 | +0.1359 | -0.0292 | +0.4% |

## 4. Per-Scenario Details, Confusion Matrices & Limitations

### Baseline (Unmodified Held-Out Test Split)
- **Scenario ID:** `baseline_holdout_test` | **Synthetic Perturbation:** `False`
- **Label Semantics:** Exact deterministic AHP tiers on unmodified held-out test split (N=282).
- **Perturbation / Sampling:** None. Uses canonical 26 features in strict fit order.
- **Batch Schema Valid:** `True` | **Evaluated:** `282/282` | **Rejected:** `0`
- **Per-Tier Metrics:** High: P=0.966/R=0.944/F1=0.955 (n=90), Low: P=0.895/R=0.739/F1=0.810 (n=23), Medium: P=0.937/R=0.970/F1=0.953 (n=169)
- **AHP Agreement Rate:** `0.9433` | **Confusion Matrix (`['High', 'Low', 'Medium']`):** `[[85, 0, 5], [0, 17, 6], [3, 2, 164]]`
- **Brier Scores:** High=0.0236, Low=0.0214, Medium=0.0450 | **Log Loss:** `0.1498`

### Covariate Shift — Inland / Lower-Connectivity Subpopulation (Valid Labels)
- **Scenario ID:** `covariate_shift_hinterland_weighted` | **Synthetic Perturbation:** `False`
- **Label Semantics:** Exact unmodified (X, y) pairs with genuine deterministic AHP labels (importance-weighted).
- **Perturbation / Sampling:** Shifts P(X) via weighted resampling of real held-out units without altering features or labels.
- **Batch Schema Valid:** `True` | **Evaluated:** `282/282` | **Rejected:** `0`
- **Per-Tier Metrics:** High: P=0.954/R=0.912/F1=0.932 (n=68), Low: P=0.852/R=0.821/F1=0.836 (n=28), Medium: P=0.942/R=0.962/F1=0.952 (n=186)
- **AHP Agreement Rate:** `0.9362` | **Confusion Matrix (`['High', 'Low', 'Medium']`):** `[[62, 0, 6], [0, 23, 5], [3, 4, 179]]`
- **Brier Scores:** High=0.0232, Low=0.0214, Medium=0.0446 | **Log Loss:** `0.1484`

### Covariate Shift — High Coastal Proximity Subpopulation (Valid Labels)
- **Scenario ID:** `covariate_shift_coastal_weighted` | **Synthetic Perturbation:** `False`
- **Label Semantics:** Exact unmodified (X, y) pairs with genuine deterministic AHP labels (importance-weighted).
- **Perturbation / Sampling:** Shifts P(X) toward coastal corridor units; note lower Low-tier support in coastal strata.
- **Batch Schema Valid:** `True` | **Evaluated:** `282/282` | **Rejected:** `0`
- **Per-Tier Metrics:** High: P=0.976/R=0.942/F1=0.959 (n=172), Low: P=1.000/R=0.615/F1=0.762 (n=13), Medium: P=0.861/R=0.959/F1=0.907 (n=97)
- **AHP Agreement Rate:** `0.9326` | **Confusion Matrix (`['High', 'Low', 'Medium']`):** `[[162, 0, 10], [0, 8, 5], [4, 0, 93]]`
- **Brier Scores:** High=0.0438, Low=0.0138, Medium=0.0576 | **Log Loss:** `0.1994`

### Feature Perturbation — Moderate Noise & Connectivity Stress (SYNTHETIC, Fixed Labels)
- **Scenario ID:** `feature_perturbation_moderate` | **Synthetic Perturbation:** `True`
- **Label Semantics:** Reference AHP labels held fixed while features are perturbed. Measures surrogate sensitivity under input perturbation, NOT real-world cyclone outcomes.
- **Perturbation / Sampling:** Additive noise N(0, 0.5*std) on cvi_physical, cvi_social, vulnerability_exposure, log1p_dist_nearest_hospital_km, log1p_dist_nearest_shelter_km; -0.5 on road_connectivity_score and infra_composite (-0.12); 20% flip 1->0 on bus_connectivity and has_pucca_road.
- **Batch Schema Valid:** `True` | **Evaluated:** `282/282` | **Rejected:** `0`
- **Per-Tier Metrics:** High: P=1.000/R=0.800/F1=0.889 (n=90), Low: P=0.667/R=0.870/F1=0.755 (n=23), Medium: P=0.883/R=0.941/F1=0.911 (n=169)
- **AHP Agreement Rate:** `0.8901` | **Confusion Matrix (`['High', 'Low', 'Medium']`):** `[[72, 0, 18], [0, 20, 3], [0, 10, 159]]`
- **Brier Scores:** High=0.0469, Low=0.0298, Medium=0.0767 | **Log Loss:** `0.2501`

### Feature Perturbation — Severe Infrastructure & Access Shift (SYNTHETIC, Fixed Labels)
- **Scenario ID:** `feature_perturbation_severe` | **Synthetic Perturbation:** `True`
- **Label Semantics:** Reference AHP labels held fixed while features undergo severe synthetic shift. Synthetic stress test only; does NOT represent real cyclone observations.
- **Perturbation / Sampling:** Flips 1->0 on has_pucca_road (40%), has_major_district_road (45%), bus_connectivity (60%); shifts road_connectivity_score (-1.2), infra_composite (-0.28), monitoring_coverage (-0.26), log1p_dist_nearest_shelter_km (+0.85), log1p_dist_nearest_hospital_km (+0.75), cvi_physical (+6.5), and vulnerability_exposure (+0.18), clipped to domain bounds.
- **Batch Schema Valid:** `True` | **Evaluated:** `282/282` | **Rejected:** `0`
- **Per-Tier Metrics:** High: P=1.000/R=0.056/F1=0.105 (n=90), Low: P=0.213/R=1.000/F1=0.351 (n=23), Medium: P=0.497/R=0.497/F1=0.497 (n=169)
- **AHP Agreement Rate:** `0.3972` | **Confusion Matrix (`['High', 'Low', 'Medium']`):** `[[5, 0, 85], [0, 23, 0], [0, 85, 84]]`
- **Brier Scores:** High=0.2861, Low=0.2315, Medium=0.5148 | **Log Loss:** `3.1439`

### Missingness & Data-Quality Degradation (Strict Rejection, No Imputation)
- **Scenario ID:** `missingness_data_quality_degradation` | **Synthetic Perturbation:** `True`
- **Label Semantics:** Exact reference AHP labels on surviving non-corrupted rows; corrupted rows are strictly rejected by schema validation and reported as pipeline failures (no silent imputation).
- **Perturbation / Sampling:** Injects 8% NaNs into elevation_mean, avg_household_size, road_connectivity_score, drinking_water_score, n_gauges_20km, and monitoring_coverage. Rejected rows are NOT imputed.
- **Batch Schema Valid:** `False` | **Evaluated:** `175/282` | **Rejected:** `107`
- **Injected Null Counts:** `{'elevation_mean': 18, 'avg_household_size': 24, 'road_connectivity_score': 31, 'drinking_water_score': 16, 'n_gauges_20km': 24, 'monitoring_coverage': 26}`
- **Per-Tier Metrics:** High: P=0.965/R=0.948/F1=0.957 (n=58), Low: P=0.933/R=0.875/F1=0.903 (n=16), Medium: P=0.951/R=0.970/F1=0.961 (n=101)
- **AHP Agreement Rate:** `0.9543` | **Confusion Matrix (`['High', 'Low', 'Medium']`):** `[[55, 0, 3], [0, 14, 2], [2, 1, 98]]`
- **Brier Scores:** High=0.0224, Low=0.0130, Medium=0.0355 | **Log Loss:** `0.1206`

## 5. Visual Comparison
Generated chart: `degradation_comparison.png`
