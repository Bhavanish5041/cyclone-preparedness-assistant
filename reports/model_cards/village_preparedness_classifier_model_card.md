# Model Card — `village-preparedness-classifier` (`v1.0.0`)

**Model Card Version:** 1.0.0 (`2026-12-02`)  
**Registry Identifier:** `village-preparedness-classifier`  
**Active Production Version:** `v1.0.0` (Champion; candidate challenger `v1.1.0-candidate` staged separately, non-active)  
**Owner / Framework:** Cyclone Preparedness Assistant · `scikit-learn` (`Pipeline`: `RobustScaler` + multinomial `LogisticRegression`, `max_iter=500`, `random_state=42`)

---

## 1. Model Identity, Artifacts & Checksums

| Artifact | Path | Size (Bytes) | SHA-256 |
|---|---|---:|---|
| Serialized Pipeline | [`models/logistic_regression_tier.joblib`](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_tier.joblib) | `3,089` | `c7a4a48beeb326b328c59115b331542038cba3323a2c08e0eceba7f67888e67e` |
| Label Encoder | [`models/label_encoder.joblib`](file:///home/bhavanish/cyclone-preparedness-assistant/models/label_encoder.joblib) | `495` | `c2288fc0d244631bb1e8b126706b2aac52bc48dbae0b9972b5abb8b0ce51e105` |
| Model Metadata | [`models/logistic_regression_metadata.json`](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json) | `26,096` | `9d331ac7714b42621b355db657d827eb498bb33f8ad211ca5b493abea55869da` |

- **Registered vs. Deployed Runtime Check:** `api/main.py` defaults to `village-preparedness-classifier:v1.0.0`. `docker-compose.yml:40` defaults `WANDB_MODEL_ARTIFACT` to `village-preparedness-classifier:v0`; in offline mode `load_registered_model()` verifies and loads the exact `v1.0.0` production binaries on disk while stamping `artifact_version="v0"` on runtime metrics (`cyclone_model_info`).
- **Staged Candidate (Not Active):** `v1.1.0-candidate` (`models/candidates/v1.1.0-candidate/logistic_regression_tier.joblib`, SHA-256 `a8d4227426fff13e579eda260f3c084181975249e80b9393b3d672af5a0f38b4`, `class_weight="balanced"`) remains staged pending governance approval.

---

## 2. Intended Use & Out-of-Scope Use

- **Intended Use:** Empirical surrogate classifier approximating the deterministic 3-class Analytical Hierarchy Process (AHP) `preparedness_tier` (`High`, `Medium`, `Low`) to flag boundary-case communities (`probability_margin < 0.10` or `max_class_probability < 0.60`) for manual administrative review alongside deterministic AHP priority bands.
- **Strict Operational Precedence Rule:** Authoritative AHP scores (`preparedness_score`) and domain-deficit priority bands (`BAND_1_CRITICAL` to `BAND_4_ADEQUATE`, plus `BAND_UNVERIFIED`) always govern emergency allocation. Whenever AHP is `"Low"`, the surrogate classifier **never** downgrades priority (`api/routers/models.py#L167-L172`).
- **Out-of-Scope Use:**
  - **NOT** a physical cyclone hazard, storm-surge inundation, rainfall, wind-speed, or human casualty forecast.
  - **NOT** an autonomous life-safety dispatch trigger bypassing deterministic AHP/domain deficit rules.
  - **NOT** validated outside coastal Karnataka Census 2011 baselines (`Dakshina Kannada`, `Udupi`, `Uttara Kannada`) or on uncalibrated raw-probability threshold tuning (`output_schema.type = "surrogate_tier_probabilities"`, no calibration curve verification performed).

---

## 3. Training Dataset, Features & Preprocessing

- **Training Dataset & Provenance:** [`data/processed/modelling_dataset.parquet`](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet) (`1,879` rows × `33` columns, SHA-256 `aeb50f941e2f5a944eec9269df9a01685e4f885bdbd6ba72f97f575b6e06fa69`), derived from `master_village_preparedness.parquet` (`1,879 × 49`, SHA-256 `d1b0631b...`, historical upstream script external).
- **Splits (`make_70_15_15_splits`, `random_state=42`, stratified):** `train = 1,315` (`70%`), `val = 282` (`15%`), `test = 282` (`15%`), strictly disjoint.
- **Preprocessing (`RobustScaler`) & Exact 26 Features:**
  - Base (`17`): `dist_coast_km`, `elevation_mean`, `avg_household_size`, `sc_share`, `st_share`, `vulnerable_pop_share`, `road_connectivity_score`, `drinking_water_score`, `n_hc_10km`, `n_phc_chc_10km`, `n_gauges_20km`, `n_shelters_10km`, `cvi_physical`, `cvi_social`, `has_pucca_road`, `has_major_district_road`, `bus_connectivity`.
  - Engineered (`9`, reproduced via `engineer_inference_features()`): `log1p_population`, `log1p_pop_density_sqkm`, `log1p_dist_nearest_shelter_km`, `log1p_dist_nearest_hospital_km`, `coastal_risk_score`, `evacuation_sufficiency`, `vulnerability_exposure`, `infra_composite`, `monitoring_coverage`.
  - Pipeline transforms raw features in strict 26-column order with `RobustScaler(quantile_range=[25.0, 75.0])` prior to multinomial `LogisticRegression`. No missing or non-finite inputs are permitted (`NaN`/`Inf` fail fast with HTTP 422 / `BAND_UNVERIFIED` fallback).

---

## 4. Overall Evaluation Metrics (`test`, `N=282`)

| Split / Class | Accuracy | Macro F1 | Weighted F1 | `Low` Recall | AHP Concordance |
|---|---:|---:|---:|---:|---:|
| **Train (`N=1,315`)** | `0.9589` | `0.9352` | `0.9587` | — | — |
| **Val (`N=282`)** | `0.9397` | `0.9340` | `0.9395` | — | — |
| **Held-Out Test (`N=282`)** | **`0.9433`** `[0.9098, 0.9648]` | **`0.9060`** | **`0.9422`** | **`0.7391`** (`17/23`) | **`0.9537`** *(registry)* |

- Per-class test performance (`test`): `High` (`N=90`, P=`0.9659`, R=`0.9444`, F1=`0.9551`), `Medium` (`N=169`, P=`0.9371`, R=`0.9704`, F1=`0.9535`), `Low` (`N=23`, P=`0.8947`, R=`0.7391`, F1=`0.8095`). Zero two-step `Low <-> High` misclassifications (`confusion_matrix` `[[85,0,5],[0,17,6],[3,2,164]]` in High/Low/Medium order).

---

## 5. Fairness, Subgroup Performance & Geographic Limitations (B2B1 / B2B2 / B2B3R)

- **Held-Out Test (`N=282`) Districts (`N >= 30`):** `Dakshina Kannada` (`N=59`, acc=`0.9322`, ord MAE=`0.0678`, bias=`0.0000`), `Udupi` (`N=31`, acc=`0.9677`, ord MAE=`0.0323`, bias=`-0.0323`), `Uttara Kannada` (`N=192`, acc=`0.9427`, ord MAE=`0.0573`, bias=`+0.0156`).
- **Validation Split (`N=282`) Disparity Signal:** `Dakshina Kannada` (`N=57`) accuracy drops to `0.8421` (`[0.7264, 0.9146]`) vs `Udupi` `0.9767` and `Uttara Kannada` `0.9615`, failing two validation-only **shadow-mode** parity checks (`inter_district_accuracy_gap=0.1346 > 0.08`, `inter_district_ordinal_mae_gap=0.1346 > 0.10`). Shadow gates remain non-blocking (`promotion_blocking=False`).
- **Safety-Critical Upward Overprediction on `Low` Units (`test`):** `6 / 23` (`26.1%`) true `Low` units are predicted `Medium` (mean signed error `+0.2609`), and **`100%` (`23/23`) of test `Low` units (`98.71%`, `153/155` dataset-wide) reside in `Uttara Kannada`**. Cross-district `Low`-tier recall parity is structurally `INSUFFICIENT_DATA` (`Udupi Low=0`, `DK test Low=0`).
- **Geographic Coverage & `unit_type` Note:** Although all `1,879` units (including `1,257` Uttara Kannada units) receive classifier predictions and deterministic AHP bands, `unit_type` is unrecorded (`"UNKNOWN"`) across all `1,257` Uttara Kannada units in `unified_village_preparedness_v2.parquet`.

---

## 6. Known Failure Modes & Explanation Limitations

- **Failure Modes:** (1) `Low -> Medium` false optimism on borderline rural communities (`Preparedness Score ~38–39`, e.g. `Talekeri`, `Kitre`), mitigated only when `area_id` triggers the API AHP precedence guard (raw `features`-only API requests lack `area_id` AHP lookup); (2) finite-sample variance on `N ~ 31–59` district slices; (3) sensitivity to missing/unengineered raw columns; (4) static Census 2011 baselines with no online live drift detection (`UNAVAILABLE_NOT_IMPLEMENTED`).
- **Explainability Limitations (`shap.LinearExplainer`):**
  - Attributions operate strictly in **Robust-scaled log-odds margin space** (`max_abs_margin_error = 7.11e-15` on `test`), NOT directly in probability or `0–100` AHP score units.
  - Assumes independent feature perturbations across correlated infrastructure/exposure composite indices (`road_connectivity_score`, `infra_composite`, `monitoring_coverage`).
  - Does **not** explain deterministic fallback rules (`BAND_UNVERIFIED`, `UNASSIGNED_OUT_OF_STUDY_AREA`), which have separate rule explanations with `shap_values_generated=False`.
