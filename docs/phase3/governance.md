# Phase 3 Model Governance, Safety Mandates & Versioning Policy

This document consolidates the **enforced scientific invariants** already implemented in `cyclone-preparedness-assistant` together with **proposed Phase 3 operational policies** for drift monitoring, retraining, promotion, rollback, and auditability. No formal institutional sign-off is claimed for proposed policies.

---

## 1. Intended Use & Scope

- **Operational Domain:** Offline spatial decision-support across `1,879` revenue villages and Census towns in Coastal Karnataka (`Dakshina Kannada`: `369`, `Udupi`: `253`, `Uttara Kannada`: `1,257`), built on Census 2011 demographics, MoHFW healthcare facility registries, and Natural Earth coastline baselines.
- **Primary Model Roles:**
  1. **Deterministic AHP / MCDA & 4-Tier Priority Bands:** Authoritative baseline for emergency preparedness scoring (`0–100`) and operational allocation (`BAND_1_CRITICAL` to `BAND_4_ADEQUATE`).
  2. **Surrogate Classifier (`village-preparedness-classifier`):** Multinomial Logistic Regression (`RobustScaler + LogisticRegression`) trained on 26 canonical features to approximate AHP preparedness tiers (`High`, `Medium`, `Low`) for **boundary-case ambiguity detection** (`margin < 0.10` or `max_prob < 0.60`).
  3. **Unsupervised Clustering (`coastal-vulnerability-kmeans`):** Descriptive `k=4` archetypes across `622` Dakshina Kannada and Udupi units (`1,257` Uttara Kannada units deliberately unassigned and handled via deterministic fallback).
  4. **Conversational Assistant (`qwen2.5:0.5b-instruct`):** Local tool-grounded synthesis backed by 7 deterministic tools, refusal gating, and `audit_and_guard_answer()`.

---

## 2. Non-Negotiable Scientific & Safety Invariants (Enforced in Code)

1. **AHP Authority & Non-Downgrading Mandate:** Deterministic AHP scores and priority bands maintain absolute operational precedence. Machine learning surrogate predictions **must never** downgrade an authoritative AHP `Low` preparedness classification (enforced in [models.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/models.py#L166-L173), [legacy_v1.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/legacy_v1.py#L420-L430), and tested in [test_model_quality_gates.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_model_quality_gates.py#L119-L131)).
2. **Surrogate Scope Boundary:** The Logistic Regression model approximates AHP-derived preparedness capacity tiers—it is **not** a physical cyclone-hazard, storm-surge, wind-speed, or casualty prediction model.
3. **Descriptive Clustering Boundary:** K-Means vulnerability archetypes are descriptive structural groupings, **not** disaster impact predictions ([model_quality_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json#L51)).
4. **Probability Calibration Caveat:** Model softmax probabilities are not automatically calibrated ([model_quality_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json#L24)); calibration metrics (Brier score, log loss) must be evaluated explicitly, as done in Sprint 3.
5. **Zero Fabricated Live Telemetry:** The platform and assistant must never fabricate live information about road blockages, shelter occupancy, medical supplies, staffing, or real-time weather forecasts (`refusal_precision=1.0`, `refusal_recall=1.0`, `unsupported_claim_frequency=0.0` in [MODEL_QUALITY_GATES.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/MODEL_QUALITY_GATES.md)).
6. **Low-Tier Vulnerability Sensitivity:** Because held-out `Low`-tier recall is `0.7391` (`17/23` correct, `6` misclassified as `Medium` in [model_card.md](file:///home/bhavanish/cyclone-preparedness-assistant/models/render_artifact/model_card.md#L27)), villages with AHP `Low` tier or elevated `Low` probability require priority human review.

---

## 3. Model Limitations & Experimental Disclaimers

- **Static Baseline Vintage:** Features derive from 2011 Census and historical facility directories; post-2011 infrastructure changes require ground verification by District Disaster Management Authorities (DDMAs).
- **Small Minority-Class Test Support:** The stratified held-out test split ($N=282$) contains only `23` `Low`-tier villages (all in Uttara Kannada; only `2` within `15 km` of the coast), causing higher variance in subgroup `Low`-tier recall estimates.
- **Synthetic Experiment Limitations:**
  - Sprint 2 drift batches are **synthetic simulations** created to test statistical detectors (`KS`, `Wasserstein`, `PSI`, Evidently), not observed field traffic or real cyclone events.
  - Sprint 3 feature-perturbation scenarios hold reference AHP labels fixed and measure **input sensitivity**, not real-world disaster outcomes.
  - **Drift $\neq$ Performance Degradation:** Sprint 2 and Sprint 3 empirically confirm that high covariate drift (e.g., `61.54%` drifted features in hinterland-weighted sampling) can occur with minimal overall accuracy loss (`-0.0071`), whereas targeted minority-class recall (`Low` recall `-0.1237` under coastal-weighted shift) or missing-data rejections (`37.94%` rejected) can degrade operational safety independently of headline accuracy.

---

## 4. Data Quality & Strict Validation Policy (Enforced)

- `FeatureSchemaValidator` ([model_quality.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/model_quality.py#L285-L394)), `engineer_inference_features()` ([inference_features.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/features/inference_features.py)), and `RegisteredModelContainer.validate_and_align_input()` ([load_registered_model.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/load_registered_model.py#L93-L145)) enforce strict 26-feature ordering, numeric dtypes, and **zero tolerance for `NaN` or `±Inf` values**.
- **No Silent Imputation:** Corrupted or incomplete records must be rejected explicitly with HTTP `422` (`validation_error` in Prometheus) rather than silently imputed or dropped to inflate apparent model accuracy.
- **Coverage Monitoring:** Evaluation reports must pair valid-subset accuracy with `effective_coverage_accuracy` (`correct_valid / total_samples`) and `rejection_rate`.

---

## 5. Versioning Principles (Partially Implemented; Why Versioning Is Necessary)

Explicit model versioning—currently implemented via [load_registered_model.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/load_registered_model.py) (requiring explicit `:version`/`:alias` tags) and [local_registry.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/registry/local_registry.py)—is mandatory for safety-critical decision support because:

1. **Deterministic Reproducibility & Attribution:** Every prediction response (`model_version`) and monitoring report links outputs to an immutable artifact bundle (`logistic_regression_tier.joblib`, `label_encoder.joblib`, `logistic_regression_metadata.json`).
2. **Cryptographic Integrity:** SHA256 checksums in [model_registry.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json) prevent silent tampering or unverified binary loading.
3. **AHP Safety Regression Prevention:** A newly trained surrogate cannot replace `v1.0.0` unless it clears `low_tier_recall >= 0.70`, `accuracy >= 0.85`, `macro_f1 >= 0.80`, and AHP invariance gates ([model_quality_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json)).
4. **Rapid Rollback:** If a promoted challenger exhibits unexpected minority-class degradation or calibration drift in production, operators can revert to the prior `validated`/`production` version with a recorded audit reason.

---

## 6. Implemented Sprint 4 Policy Engine & Proposed Phase 3 Operational Policies

> [!NOTE]
> Trigger evaluation (`RetrainingPolicyEngine`), validation-selected Challenger staging, and candidate quality-gate enforcement are **implemented** in [retraining_trigger.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/retraining_trigger.py) and [champion_challenger.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/champion_challenger.py). Automated production scheduling, persistent prediction/governance audit logs, and UI approval workflows remain **proposed** for Sprints 5–6.

### 6.1 Monitoring Policy Principles (Proposed for Live Traffic)
- Monitor both **distributional drift** (KS `drift_share`, `PSI`, Evidently) and **operational coverage/quality** (schema `rejection_rate`, boundary-case rate, AHP disagreement rate, and `Low`-tier recall whenever verified AHP labels are available).
- Separate data-quality alerts (`schema_valid == False` or `rejection_rate > 0`) from statistical covariate-drift alerts (`drift_share >= 0.33` or `PSI >= 0.25`).

### 6.2 Retraining Policy Rules (Implemented in `RetrainingPolicyEngine`)
- **Drift alone does not trigger retraining or promotion** (`INVESTIGATE_DRIFT_AND_MONITOR` when drift occurs without valid-label performance loss).
- **Data-quality failures block retraining** (`DATA_REMEDIATION_AND_PIPELINE_FIX` when `schema_valid == False` or `rejected_samples > 0`).
- **Synthetic fixed-label stress drops do not trigger retraining** (`STRESS_TEST_SENSITIVITY_ALERT_ONLY`).
- **Valid-label gate breaches recommend human-reviewed Challenger retraining** (`RETRAIN_CANDIDATE_WITH_HUMAN_REVIEW`, `auto_promote_permitted=False`, `human_approval_required=True`) when valid-label metrics breach [model_quality_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json) (`low_tier_recall < 0.70`, `accuracy < 0.85`, `macro_f1 < 0.80`, or `weighted_f1 < 0.85`).
- Newly trained models enter [model_registry.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json) strictly as `candidate` artifacts without altering `active_version`.

### 6.3 Proposed Human Approval, Promotion & Rollback Principles
- **Promotion Gate:** A `candidate` must pass all 8 dimensions of `QualityGateRunner` (`exit code 0`), Champion-vs-Challenger comparison checks (especially non-inferior `Low`-tier recall and calibration), and **explicit human operator review** before promotion to `production`.
- **Rollback Principle:** Any post-promotion drop in `Low`-tier recall, unexpected spike in boundary ambiguity/AHP disagreements, or artifact checksum failure triggers human-approved rollback via `LocalModelRegistry.rollback_model()` to the last `validated` production version.

### 6.4 Proposed Auditability Requirements
- **Request Traceability (Implemented):** Every HTTP request carries `X-Request-ID` correlated across structured JSON logs (`request_id`, `method`, `path`, `status_code`, `duration_ms`).
- **Persistent Audit Trail (Proposed for Sprint 5):** Record append-only audit entries for (a) model predictions (`request_id`, `timestamp_utc`, `model_artifact_version`, `predicted_tier`, `ahp_tier`, `is_boundary_case`, `ahp_precedence_applied` without sensitive PII), and (b) registry lifecycle events (`registered_candidate`, `promoted`, `rollback`, `author`, `note`, gate report reference).
- **Missing Model Card (Proposed for Sprint 5):** Publish a dedicated model card for `coastal-vulnerability-kmeans` alongside [model_card.md](file:///home/bhavanish/cyclone-preparedness-assistant/models/render_artifact/model_card.md) and [cyclonelm_model_card.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/cyclonelm_model_card.md).
- **SLM Evaluation & Governance Extension:** See [slm_monitoring_and_governance.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/slm_monitoring_and_governance.md) for dedicated `qwen2.5:0.5b-instruct` operational telemetry, offline benchmark boundaries (`PENDING_HUMAN_REVIEW` vs deterministic/heuristic checks), privacy-preserving usage drift rules, and W&B `cyclone-intel-slm-evaluation` synchronization policy.
