# Phase 3 Sprint 2: Synthetic Production Drift Simulation Report

> **SYNTHETIC DATA NOTICE:** SYNTHETIC EXPERIMENT DATA ONLY: All comparison batches in this report are reproducibly generated synthetic simulations used to validate distributional drift and data-quality monitoring. They do NOT represent actual observed village surveys, live cyclone impacts, physical hazard forecasts, or predictive performance degradation.

## 1. Experiment Configuration
- **Generated (UTC):** `2026-11-27T19:51:26.139472+00:00`
- **Reproducibility Seed:** `42`
- **Reference Split:** Training split (`N=1315`)
- **Simulated Batch Size:** `N=500` per scenario
- **Canonical Schema:** `26 features` (strict fit order verified)
- **Evidently AI:** `0.7.23` (installed: `True`)

## 2. Scenario Comparison Overview

| Scenario ID | Category | Schema Valid | Missing Cells | Drifted Features | Drift Share | Dataset Drift | Max PSI |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `baseline_no_drift` | baseline | `True` | 0 | 0/26 | 0.0% | `False` | 0.0362 |
| `sudden_covariate_drift` | covariate_drift | `True` | 0 | 12/26 | 46.2% | `True` | 13.0439 |
| `gradual_covariate_drift` | gradual_drift | `True` | 0 | 11/26 | 42.3% | `True` | 1.6317 |
| `missingness_data_quality_degradation` | data_quality | `False` | 514 | 2/26 | 7.7% | `False` | 1.4527 |
| `synthetic_cyclone_impact_shift` | synthetic_stress_shift | `True` | 0 | 14/26 | 53.8% | `True` | 12.7054 |

## 3. Detailed Per-Scenario Findings

### Baseline Production Traffic (SYNTHETIC — No Significant Drift)
- **Scenario ID:** `baseline_no_drift` (Seed: `42`, `N=500` vs ref `N=1315`)
- **Changed Features (0):** _None_
- **Mechanism:** Uniform bootstrap resampling with replacement (N=sample_count) from reference split.
- **Domain Rationale:** Verifies nominal operating conditions and confirms the drift monitor does not raise false-positive dataset drift alerts when production matches training.
- **Dataset Drift Detected:** `False` (0/26 features, share `0.0%`)

| Top Shifted Feature | KS Stat | p-value | Wasserstein | PSI | Drifted |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `dist_coast_km` | 0.0609 | 1.29e-01 | 2.0835 | 0.0242 | `False` |
| `elevation_mean` | 0.0608 | 1.31e-01 | 14.3910 | 0.0272 | `False` |
| `coastal_risk_score` | 0.0606 | 1.33e-01 | 0.0272 | 0.0181 | `False` |
| `log1p_dist_nearest_shelter_km` | 0.0602 | 1.37e-01 | 0.0827 | 0.0240 | `False` |
| `vulnerable_pop_share` | 0.0535 | 2.41e-01 | 0.0088 | 0.0362 | `False` |

- **Evidently Artifacts:** data_quality: `baseline_no_drift_data_quality.html`, feature_drift: `baseline_no_drift_feature_drift.html`

### Sudden Covariate Drift — High-Exposure Coastal & Demographic Shift (SYNTHETIC)
- **Scenario ID:** `sudden_covariate_drift` (Seed: `42`, `N=500` vs ref `N=1315`)
- **Changed Features (12):** `dist_coast_km`, `elevation_mean`, `sc_share`, `vulnerable_pop_share`, `cvi_physical`, `cvi_social`, `log1p_population`, `log1p_pop_density_sqkm`, `log1p_dist_nearest_shelter_km`, `log1p_dist_nearest_hospital_km`, `coastal_risk_score`, `vulnerability_exposure`
- **Mechanism:** Scales dist_coast_km (x0.35) and elevation_mean (x0.40) downward; shifts coastal_risk_score (+0.35), cvi_physical (+8.5), cvi_social (+5.0), vulnerable_pop_share (+0.18), sc_share (+0.08), vulnerability_exposure (+0.22), log1p_population (+1.1), log1p_pop_density_sqkm (+1.2), log1p_dist_nearest_shelter_km (+0.65), and log1p_dist_nearest_hospital_km (+0.55) with small zero-mean Gaussian jitter, clipped to domain bounds.
- **Domain Rationale:** Models an abrupt regional intake shift (e.g., querying only coastal taluks rather than all Coastal Karnataka revenue units), shifting 12/26 features (>33% dataset drift threshold).
- **Dataset Drift Detected:** `True` (12/26 features, share `46.2%`)

| Top Shifted Feature | KS Stat | p-value | Wasserstein | PSI | Drifted |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `coastal_risk_score` | 0.8123 | 3.85e-244 | 0.3369 | 13.0439 | `True` |
| `cvi_social` | 0.8004 | 1.50e-235 | 4.7749 | 11.0140 | `True` |
| `vulnerable_pop_share` | 0.7064 | 9.14e-176 | 0.1780 | 8.4156 | `True` |
| `cvi_physical` | 0.6684 | 3.05e-155 | 7.4312 | 8.0582 | `True` |
| `log1p_dist_nearest_hospital_km` | 0.5929 | 2.17e-119 | 0.5927 | 0.5733 | `True` |

- **Evidently Artifacts:** data_quality: `sudden_covariate_drift_data_quality.html`, feature_drift: `sudden_covariate_drift_feature_drift.html`

### Gradual Covariate Drift — Progressive Infrastructure & Accessibility Shift (SYNTHETIC)
- **Scenario ID:** `gradual_covariate_drift` (Seed: `42`, `N=500` vs ref `N=1315`)
- **Changed Features (11):** `road_connectivity_score`, `drinking_water_score`, `n_hc_10km`, `n_phc_chc_10km`, `n_gauges_20km`, `n_shelters_10km`, `bus_connectivity`, `log1p_dist_nearest_shelter_km`, `log1p_dist_nearest_hospital_km`, `infra_composite`, `monitoring_coverage`
- **Mechanism:** Applies row-wise linear ramp alpha in [0, 1] across the ordered batch: increases log1p_dist_nearest_shelter_km (+0.95*alpha) and log1p_dist_nearest_hospital_km (+0.85*alpha); reduces road_connectivity_score (-1.1*alpha), drinking_water_score (-0.35*alpha), n_hc_10km (* (1 - 0.55*alpha)), n_phc_chc_10km (* (1 - 0.50*alpha)), n_gauges_20km (* (1 - 0.45*alpha)), n_shelters_10km (Bernoulli thinning up to 70%*alpha), bus_connectivity (Bernoulli flip 1->0 up to 55%*alpha), infra_composite (-0.30*alpha), and monitoring_coverage (-0.22*alpha), clipped to domain bounds.
- **Domain Rationale:** Models slow multi-quarter divergence as incoming regional updates reflect underserved hinterland/sub-district coverage, verifiable across early vs mid vs late batch windows.
- **Dataset Drift Detected:** `True` (11/26 features, share `42.3%`)
- **Gradual Window Progression:** t1: 9/26 (34.6%), t2: 10/26 (38.5%), t3: 11/26 (42.3%)

| Top Shifted Feature | KS Stat | p-value | Wasserstein | PSI | Drifted |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `infra_composite` | 0.4510 | 4.36e-67 | 0.1143 | 1.2022 | `True` |
| `log1p_dist_nearest_hospital_km` | 0.4357 | 1.79e-62 | 0.4408 | 0.3000 | `True` |
| `drinking_water_score` | 0.4319 | 2.26e-61 | 0.1350 | 0.9837 | `True` |
| `monitoring_coverage` | 0.4069 | 2.78e-54 | 0.1191 | 0.9315 | `True` |
| `road_connectivity_score` | 0.4028 | 3.52e-53 | 0.4462 | 1.6317 | `True` |

- **Evidently Artifacts:** data_quality: `gradual_covariate_drift_data_quality.html`, feature_drift: `gradual_covariate_drift_feature_drift.html`

### Missingness & Data-Quality Degradation (SYNTHETIC)
- **Scenario ID:** `missingness_data_quality_degradation` (Seed: `42`, `N=500` vs ref `N=1315`)
- **Changed Features (8):** `elevation_mean`, `avg_household_size`, `road_connectivity_score`, `drinking_water_score`, `n_gauges_20km`, `monitoring_coverage`, `dist_coast_km`, `cvi_physical`
- **Mechanism:** Injects NaN values at 12%-20% rates into elevation_mean (18%), avg_household_size (15%), road_connectivity_score (12%), drinking_water_score (12%), n_gauges_20km (20%), and monitoring_coverage (20%), plus additive noise N(0, 0.45*std) on dist_coast_km and cvi_physical.
- **Domain Rationale:** Tests strict FeatureSchemaValidator gating (zero-tolerance for nulls) and Evidently DataQualityPreset missing-value auditing before any downstream inference occurs.
- **Dataset Drift Detected:** `False` (2/26 features, share `7.7%`)
- **Data Quality Issues:** Schema invalid — null counts: `{'elevation_mean': 89, 'avg_household_size': 81, 'road_connectivity_score': 66, 'drinking_water_score': 61, 'n_gauges_20km': 102, 'monitoring_coverage': 115}`

| Top Shifted Feature | KS Stat | p-value | Wasserstein | PSI | Drifted |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `cvi_physical` | 0.2339 | 7.01e-18 | 1.8369 | 1.4527 | `True` |
| `dist_coast_km` | 0.1037 | 7.53e-04 | 2.7866 | 0.1861 | `True` |
| `log1p_dist_nearest_shelter_km` | 0.0663 | 7.87e-02 | 0.0941 | 0.0321 | `False` |
| `coastal_risk_score` | 0.0658 | 8.25e-02 | 0.0109 | 0.0214 | `False` |
| `vulnerability_exposure` | 0.0654 | 8.57e-02 | 0.0125 | 0.0273 | `False` |

- **Evidently Artifacts:** data_quality: `missingness_data_quality_degradation_data_quality.html`, feature_drift: `missingness_data_quality_degradation_feature_drift.html`

### Cyclone-Impact-Inspired Distribution Shift (SYNTHETIC — NOT REAL CYCLONE DATA)
- **Scenario ID:** `synthetic_cyclone_impact_shift` (Seed: `42`, `N=500` vs ref `N=1315`)
- **Changed Features (14):** `has_pucca_road`, `has_major_district_road`, `bus_connectivity`, `road_connectivity_score`, `drinking_water_score`, `n_shelters_10km`, `n_gauges_20km`, `cvi_physical`, `log1p_dist_nearest_shelter_km`, `log1p_dist_nearest_hospital_km`, `evacuation_sufficiency`, `vulnerability_exposure`, `infra_composite`, `monitoring_coverage`
- **Mechanism:** SYNTHETIC perturbation: flips binary transport indicators 1->0 (pucca road 40%, major road 45%, bus 60%); reduces road_connectivity_score (-1.2), drinking_water_score (-0.28), infra_composite (-0.28), monitoring_coverage (-0.26), n_gauges_20km (*0.55), evacuation_sufficiency (*0.35), and n_shelters_10km (60% zeroed); increases log1p_dist_nearest_shelter_km (+0.85), log1p_dist_nearest_hospital_km (+0.75), cvi_physical (+6.5), and vulnerability_exposure (+0.18), clipped to valid domain bounds.
- **Domain Rationale:** Exercises multi-feature binary + continuous distribution shift detection under severe correlated infrastructure/accessibility stress without altering AHP ground-truth rules.
- **Dataset Drift Detected:** `True` (14/26 features, share `53.8%`)

| Top Shifted Feature | KS Stat | p-value | Wasserstein | PSI | Drifted |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `road_connectivity_score` | 0.7878 | 1.13e-226 | 1.0458 | 12.7054 | `True` |
| `monitoring_coverage` | 0.7348 | 2.16e-192 | 0.2559 | 7.4852 | `True` |
| `infra_composite` | 0.7209 | 4.16e-184 | 0.2529 | 7.7277 | `True` |
| `cvi_physical` | 0.6684 | 3.05e-155 | 6.7188 | 8.2783 | `True` |
| `log1p_dist_nearest_hospital_km` | 0.6529 | 2.50e-147 | 0.7524 | 0.7527 | `True` |

- **Evidently Artifacts:** data_quality: `synthetic_cyclone_impact_shift_data_quality.html`, feature_drift: `synthetic_cyclone_impact_shift_feature_drift.html`
