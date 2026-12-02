# B5 — Explainability & Responsible AI Report

**Workstream:** B5 — Explainability and Responsible AI  
**System:** Cyclone Preparedness Assistant  
**Assessment Date:** 2026-12-02  
**Branch / HEAD:** `integration/phase3-monitoring` @ `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6`

---

## 1. Executive Summary

Workstream B5 implements model-grounded global and local SHAP explanations for the registered Logistic Regression preparedness-tier surrogate (`village-preparedness-classifier`), strict non-SHAP explanations for deterministic fallback and incomplete-input routes, formal Model Cards for both tabular ML models, and an integrated Responsible AI synthesis combining verified B2B1/B2B2 fairness, B2B3R geographic coverage, B2B4 provenance, B3 privacy, and B4 monitoring findings. Zero models were retrained or modified, and inference outputs remain completely unchanged.

---

## 2. Production vs. Registered Model Inspection (Section 1)

| Component | Registered Registry Spec (`models/model_registry.json`) | Active Runtime Paths | Verified Equivalence & Distinctions |
|---|---|---|---|
| **Surrogate Classifier** | `village-preparedness-classifier` (`v1.0.0`): `RobustScaler` + multinomial `LogisticRegression` (`26` features, classes `['High', 'Low', 'Medium']`, binary SHA-256 `c7a4a48b...`) | `api/main.py:85` (`:v1.0.0`), `api/routers/models.py` (`/api/models/predict`), `api/routers/legacy_v1.py` (`/api/v1/model/predict`), `DecisionSupportService` (batch probabilities parquet) | **Exact same binary weights & `RobustScaler` pipeline (`test` acc `0.9433`).** Note: `docker-compose.yml:40` defaults `WANDB_MODEL_ARTIFACT` to `:v0`, which offline `load_registered_model()` resolves locally to the verified `v1.0.0` files while tagging runtime `artifact_version="v0"`. |
| **Candidate Challenger** | `v1.1.0-candidate` (`class_weight="balanced"`, SHA-256 `a8d42274...`) | **Inactive** (staged candidate only; never served in runtime inference) | Explicitly excluded from production inference. |
| **Vulnerability Clustering** | `coastal-vulnerability-kmeans` (`v1.0.0`): `StandardScaler` + `KMeans(k=4)` (`4` dimensions, SHA-256 `9926203b...`) | Materialized into `coastal_vulnerability_archetypes.parquet` & `unified_village_preparedness_v2.parquet` (`622` DK+Udupi assigned) | Covers `33.10%` (`622/1,879`); `1,257` Uttara Kannada units remain `UNASSIGNED_OUT_OF_STUDY_AREA`. |
| **Conversational Intent** | `qwen-orchestration-llm` (`0.5b-instruct` Ollama) active; `cyclonelm-intent-classifier` (`v0.8.0`) `retired` | `ToolCallingOrchestrator` -> 7 deterministic domain tools | Strict deterministic tool evidence gating. |

---

## 3. Global & Local SHAP Explainability Verification (Sections 2 & 3)

Implemented in [`src/explainability/shap_explainer.py`](file:///home/bhavanish/cyclone-preparedness-assistant/src/explainability/shap_explainer.py) (`PreparednessExplainer`) and generated deterministically by [`scripts/generate_b5_explainability_artifacts.py`](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/generate_b5_explainability_artifacts.py):

- **Explainer & Background:** `shap.LinearExplainer` (`shap==0.54.1`) with full deterministic `shap.maskers.Independent` background over the canonical training split (`train`, `N=1,315`) transformed via the pipeline's `RobustScaler` in strict 26-feature canonical order.
- **Additive Mathematical Consistency (Log-Odds Margin Space):**
  - Held-out `test` split (`N=282`): **`max_abs_margin_error = 7.11e-15`**, **`max_abs_probability_error = 8.88e-16`**.
  - Validation `val` split (`N=282`): **`max_abs_margin_error = 1.42e-14`**.
- **Top 8 Global Test Feature Importance (`mean(|SHAP|)` across 3 classes, [`global_shap_summary.json`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/explainability/global_shap_summary.json)):**
  1. `road_connectivity_score` (`1.0115`)
  2. `infra_composite` (`0.7976`)
  3. `log1p_population` (`0.7883`)
  4. `monitoring_coverage` (`0.7855`)
  5. `drinking_water_score` (`0.5980`)
  6. `n_hc_10km` (`0.5401`)
  7. `n_shelters_10km` (`0.4847`)
  8. `log1p_dist_nearest_hospital_km` (`0.4631`)
- **Representative Local Village Explanations ([`local_and_fallback_examples.json`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/explainability/local_and_fallback_examples.json)):**
  - **High Prediction (`Narimogru`, Dakshina Kannada):** `pred=High` (`0.6084`), `ahp=Medium (58.28)`, `additive_error=8.88e-16`; strongest upward driver `monitoring_coverage (+2.1198)`, strongest negative driver `n_shelters_10km (-0.4440)`.
  - **Safety-Critical Upward Overprediction (`Talekeri`, Uttara Kannada):** `pred=Medium` (`0.8205`, `Low=0.1795`), `ahp=Low (38.94)`, `additive_error=0.00e+00`; explains why surrogate `Medium` logits exceeded `Low` (`log1p_population=+0.4534`, `coastal_risk_score=-0.2599`) while deterministic AHP precedence enforces `BAND_1_CRITICAL`.
  - **Low Prediction (`Hullaramane`, Uttara Kannada):** `pred=Low` (`0.999964`), `ahp=Low (23.12)`, `additive_error=0.00e+00`; top `Low` driver `road_connectivity_score (+4.2319)`, counteracted slightly by `sc_share (-0.4596)`.
  - **Boundary Case (`Kitre`, Uttara Kannada):** `pred=Medium` (`0.5497`, `Low=0.4503`, margin `< 0.10`), `ahp=Low (39.14)`, `additive_error=8.88e-16`.

---

## 4. Deterministic Fallback & Missing-Input Explanations (Section 4)

Implemented in [`src/explainability/fallback_explainer.py`](file:///home/bhavanish/cyclone-preparedness-assistant/src/explainability/fallback_explainer.py) (`explain_fallback_decision()`):
- **Zero Fabricated SHAP Values:** Strictly enforces `shap_values_generated: false`, `shap_contributions: null`, and `is_fallback_decision: true`.
- **Two Audited Paths:**
  1. *Out-of-Study-Area K-Means Fallback (e.g., `Bappalgundi`, Uttara Kannada, `BAND_1_CRITICAL`):* Reports `NOT_APPLICABLE_KMEANS_OUT_OF_STUDY_AREA_DETERMINISTIC_FALLBACK` and explains exact deterministic rule triggers (`dist_coast_km < 5.0`, `score_shelters < 20.0`, `score_medical < 35.0`) via `src/integration/decision_matrix.py`.
  2. *Incomplete / Invalid Critical Inputs:* Identifies exact missing or non-finite inputs across both 26-feature and AHP fallback schemas (`BAND_UNVERIFIED`, `ADV_DATA_INCOMPLETE`), explicitly documenting why ML prediction and SHAP were withheld.

---

## 5. Integrated Responsible AI Synthesis (B2B1 / B2B2 / B2B3R / Model Cards)

1. **District & Tier Disparity Findings (B2B1):**
   - Held-out test accuracy (`N=282`) is `0.9433` overall (`Dakshina Kannada=0.9322`, `Udupi=0.9677`, `Uttara Kannada=0.9427`), with macro F1 `0.9060`, **but `Low`-tier recall drops to `0.7391` (`17/23`)** with `6/23` (`26.1%`) `Low` units misclassified upward as `Medium` (`mean signed ordinal bias = +0.2609`).
   - On validation (`N=282`), Dakshina Kannada accuracy falls to `0.8421` (`N=57`, CI `[0.7264, 0.9146]`) vs `Udupi=0.9767` (`13.46 pp` gap), attributable to `±10 pp` binomial sampling variance at `N~43–59` boundary cases.
2. **Small-Sample & Geographic Representation Limits (B2B1 / B2B3R):**
   - **Zero/Near-Zero `Low` Units Outside Uttara Kannada:** `98.71%` (`153/155`) of all `Low` units (`100%` of `test` `Low` units, `23/23`) reside in `Uttara Kannada`. Inter-district `Low`-recall parity cannot be computed statistically for DK/Udupi (`INSUFFICIENT_DATA`). Similarly, `13/15` `District x CVI vulnerability_tier` intersection cells and `TOWN` (`N=6`) fall below the `N=30` reliability threshold.
   - **Unassigned K-Means Population & Missing `unit_type`:** `1,257` Uttara Kannada units (`66.90%`) are unassigned by K-Means (`UNASSIGNED_OUT_OF_STUDY_AREA`) and carry `unit_type = "UNKNOWN"` (`NaN` preserved transparently rather than coerced to `"VILLAGE"`).
3. **Shadow-Mode Fairness Gates (B2B2):**
   - All 7 classifier-native fairness gates run strictly in **shadow mode (`shadow_mode=True`, `promotion_blocking=False`)** on the validation split (`Champion v1.0.0`: `3 PASS, 2 FAIL, 2 INSUFFICIENT_DATA`; `v1.1.0-candidate`: `5 PASS, 0 FAIL, 2 INSUFFICIENT_DATA`). Unadjusted single-split point cutoffs (`0.08` on `N~50`) are explicitly flagged not ready for automated blocking without multi-fold / CI criteria and human waiver rules for `INSUFFICIENT_DATA`.
4. **Known Uncertainty & Privacy/Monitoring Boundaries (B3 / B4):**
   - All model explanations operate on public Census 2011 / facility data (`0` PII exposed). Live feature drift, live prediction drift, and delayed post-cyclone ground-truth outcome feedback remain `UNAVAILABLE_NOT_IMPLEMENTED`.

---

## 6. Model Cards & Governance Outputs Created

- [`reports/model_cards/village_preparedness_classifier_model_card.md`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/model_cards/village_preparedness_classifier_model_card.md)
- [`reports/model_cards/coastal_vulnerability_kmeans_model_card.md`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/model_cards/coastal_vulnerability_kmeans_model_card.md)
- [`reports/explainability/global_shap_summary.json`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/explainability/global_shap_summary.json)
- [`reports/explainability/local_and_fallback_examples.json`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/explainability/local_and_fallback_examples.json)
- [`reports/explainability/model_inspection_summary.json`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/explainability/model_inspection_summary.json)
- [`reports/workstream_b_audit/B5_explainability_responsible_ai_report.md`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B5_explainability_responsible_ai_report.md)
