# CYCLONE INTEL — Phase 3 Historical Capstone Summary (Sprints 1–4)

> [!IMPORTANT]
> **Historical Scope & Authoritative Reference:** This document summarizes Phase 3 engineering milestones across **Sprints 1–4** (plus Stage 1 baselines and subsequent SLM evaluation Stages M, N, and O), reconciled against verified repository evidence. Subsequent Workstreams **B1–B7** expanded the platform with dataset provenance, checksum enforcement, fairness evaluation/shadow gates, geographic coverage remediation, privacy/RBAC, Grafana dashboards/alert verification, SHAP explainability, canonical model cards, and Blue-Green/A-B lifecycle controls.
>
> **[`B7_final_acceptance_report.md`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B7_final_acceptance_report.md) is the authoritative final acceptance report** for current repository and operational status.

- **Project:** CYCLONE INTEL (`cyclone-preparedness-assistant`)
- **Geographic Scope:** `1,879` Revenue Villages & Census Towns across Coastal Karnataka (`Dakshina Kannada: 369`, `Udupi: 253`, `Uttara Kannada: 1,257`)
- **Dataset Partition (`seed=42`):** Disjoint Stratified Split — Train (`1,315`), Validation (`282`), Held-Out Test (`282`)

---

## 1. Historical Sprints 1–4 Executive Summary

Phase 3 transitioned **CYCLONE INTEL** from an offline spatial decision-support prototype into an observable, drift-aware, governance-enforced MLOps platform across four foundational sprints and Stage 1 baseline persistence:

1. **Sprint 1 (`EXP-P3-S1`) — End-to-End Request Observability:** Structured single-line JSON logging with async-safe `X-Request-ID` correlation ([request_id.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/middleware/request_id.py)) and cardinality-bounded Prometheus `/metrics` instrumentation on `POST /api/models/predict` and `POST /api/v1/model/predict` ([sprint1_observability.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint1_observability.md)).
2. **Sprint 2 (`EXP-P3-S2`) — Synthetic Drift Simulation:** Dual-engine Evidently AI (`0.7.23`) and native SciPy (`KS`, `Wasserstein`, `PSI`) monitoring evaluated across five reproducible **synthetic** batches (`N=500` vs `N=1,315` reference) ([sprint2_drift_simulation.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint2_drift_simulation.md)).
3. **Sprint 3 (`EXP-P3-S3`) — Controlled Sensitivity & Degradation Benchmarks:** Six perturbation, covariate-shift, and missingness scenarios on `test` (`N=282`) demonstrating that covariate drift does not equal uniform accuracy loss—and empirically validating mandatory AHP operational precedence ([sprint3_performance_degradation.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint3_performance_degradation.md)).
4. **Sprint 4 (`EXP-P3-S4`) — Retraining Policy & Champion–Challenger Gating:** Automated evaluation via `RetrainingPolicyEngine` across 11 signals and leakage-free 11-gate validation of Challenger `v1.1.0-candidate` (`class_weight="balanced"`) against Champion `v1.0.0` ([sprint4_retraining_challenger.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint4_retraining_challenger.md)).
5. **Stage 1 (`EXP-P3-DRIFT-1`) — Baseline Reference Persistence:** Reproducible reference feature summaries and 10-bin PSI histograms persisted under `models/baselines/` for the `N=1,315` classifier training split and `N=622` K-Means population ([baseline_reference_statistics.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/baseline_reference_statistics.md)).
6. **React MLOps Control Plane & Hardened CycloneLM Assistant:** Six-tab MLOps dashboard ([MlopsView.tsx](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/components/mlops/MlopsView.tsx)) and hardened `qwen2.5:0.5b-instruct` deterministic tool routing, PC11/SHRID disambiguation, and read-only cached gazetteer indexing ([argument_extractor.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/assistant/tools/argument_extractor.py)).

---

## 2. Model Inventory & Enforced Safety Invariants

| Component | Identifier | Role & Scope | Enforced Safety Invariant |
|---|---|---|---|
| **Authoritative Scoring** | Deterministic AHP / MCDA | Scores (`0–100`), 3 preparedness tiers (`High`, `Medium`, `Low`), & 4 priority bands (`BAND_1_CRITICAL`–`BAND_4_ADEQUATE`, plus `BAND_UNVERIFIED` for missing/non-finite critical inputs) across `1,879` units. | **Absolute Operational Precedence:** ML surrogates can never downgrade an authoritative AHP `Low` preparedness classification ([models.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/models.py#L166-L173)). |
| **Surrogate Classifier** | `village-preparedness-classifier` (`v1.0.0`) | `RobustScaler + LogisticRegression` on 26 canonical features (`High`, `Low`, `Medium`) for boundary-case ambiguity detection (`margin < 0.10` or `max_prob < 0.60`). | Approximates AHP tiers only; not a physical cyclone-hazard predictor. `Low`-tier recall (`73.91%`, `17/23`) requires DDMA human review ([model card](file:///home/bhavanish/cyclone-preparedness-assistant/reports/model_cards/village_preparedness_classifier_model_card.md)). |
| **Unsupervised Clustering** | `coastal-vulnerability-kmeans` (`v1.0.0`) | Descriptive `k=4` archetypes across `622` Dakshina Kannada (`369`) & Udupi (`253`) units (`1,257` Uttara Kannada units carry `UNASSIGNED_OUT_OF_STUDY_AREA` and `unit_type="UNKNOWN"`). | Descriptive structural grouping only ([model_quality_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json#L51)); never used for disaster impact prediction ([model card](file:///home/bhavanish/cyclone-preparedness-assistant/reports/model_cards/coastal_vulnerability_kmeans_model_card.md)). |
| **Conversational SLM** | `qwen2.5:0.5b-instruct` (`qwen-orchestration-llm:0.5b-instruct`) | Local Ollama assistant backed by 7 deterministic tools, `RefusalGate`, and `audit_and_guard_answer()`. | Zero fabricated live telemetry (`100%` refusal recall/precision on curated 60-case v1 benchmark; `60.0%` refusal recall / `100.0%` precision on Stage N `N=65` held-out audit); deterministic AHP preservation. |

---

## 3. Drift Monitoring & Controlled Degradation Findings (Sprints 2–3)

- **Synthetic Drift Simulation (`EXP-P3-S2`):** Across 5 synthetic batches (`seed=42`, `N=500`), `baseline_no_drift` triggered `0/26` native KS flags (`max PSI=0.036222`), `sudden_covariate_drift` flagged `12/26` (`46.15%`, `max PSI=13.043876`), `gradual_covariate_drift` flagged `11/26` (`42.31%`), `missingness_data_quality_degradation` caught `514` null cells via `FeatureSchemaValidator` (`schema_valid=False`), and `synthetic_cyclone_impact_shift` flagged `14/26` (`53.85%`, Evidently `dataset_drift=True`). *(Note: These are synthetic offline experiments; live tabular feature/prediction drift remains `UNAVAILABLE_NOT_IMPLEMENTED`.)*
- **Drift $\neq$ Uniform Accuracy Loss (`EXP-P3-S3`):** Hinterland-weighted covariate shift triggered `61.54%` drifted features with minimal overall accuracy change (`-0.007092`, `0.943262` $\rightarrow$ `0.936170`), whereas coastal-weighted shift (`73.08%` drift) degraded minority `Low`-tier recall by `-0.123746` (`0.739130` $\rightarrow$ `0.615385`, support `13`).
- **Severe Synthetic Perturbation Shock (`EXP-P3-S3`):** Surrogate accuracy degraded from `94.33%` (`0.943262`) baseline to `39.72%` (`0.397163`) under severe synthetic perturbation, empirically validating the **AHP Operational Supremacy** rule ([governance.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/governance.md)).
- **Strict Schema & Missingness Gate (`HTTP 422`):** Zero tolerance for `NaN`/`±Inf` values without silent imputation. In Sprint 3 missingness testing, **`37.94%`** (`107/282`) of corrupted inputs were explicitly rejected while preserving **`95.43%`** (`0.954286`) valid-subset accuracy—yet reducing `effective_coverage_accuracy` to **`59.22%`** (`0.592199`, `-0.351064` vs baseline).

---

## 4. Champion vs. Challenger Paired Evaluation (`EXP-P3-S4`, `N=282` Held-Out Test)

To address Champion `v1.0.0`'s `73.91%` `Low`-tier recall limitation without data leakage, `v1.1.0-candidate` (`C=1.0`, `class_weight="balanced"`) was selected strictly on the `N=282` validation split (`val_accuracy=0.9255`, `val_low_tier_recall=1.0000`) and evaluated once on the disjoint `N=282` test split:

| Metric (`N=282` Test Split) | Champion (`v1.0.0`) | Challenger (`v1.1.0-candidate`) | Delta ($\Delta$) | Governance Interpretation |
|---|---:|---:|---:|---|
| **Overall Accuracy** | **94.33%** (`0.943262`) | **90.43%** (`0.904255`) | `-3.90%` (`-0.039007`) | Above `>= 85.0%` gate; precision trade-off for minority sensitivity |
| **Low-Tier Recall (Critical)** | **73.91%** (`17/23`) | **95.65%** (`22/23`) | **+21.74%** (`+0.217391`) | Reduces missed `Low` villages on test from `6` to `1` |
| **Macro F1 / Weighted F1** | `0.9060` / `0.9422` | `0.8608` / `0.9093` | `-0.0453` / `-0.0329` | Clears `>= 0.80` Macro F1 and `>= 0.85` Weighted F1 gates |
| **Log Loss** | `0.1498` | `0.1964` | `+0.0466` | Higher probability dispersion due to balanced class weighting |
| **AHP Agreement Rate** | `94.33%` (`16` diff) | `90.43%` (`27` diff) | `-3.90%` (`+11` diff) | Challenger shifts `16` `Medium` units to conservative `Low` flags |
| **Boundary-Case Ratio** | `2.48%` (`7/282`) | `2.84%` (`8/282`) | `+0.35%` | Stable ambiguity rate |
| **11 Quality Gates & Registry** | Active Production | **11/11 PASS** (`candidate`) | — | `PROMOTION_ELIGIBLE_PENDING_HUMAN_APPROVAL` (`auto_promotion_permitted: false`) |

- **Registry & Isolated Rollback Verification (Sprint 4):** SHA-256 checksums for `v1.0.0` remained untouched, and an isolated registry copy verified metadata rollback (`v1.0.0 -> v1.1.0-candidate -> v1.0.0`) ([champion_challenger_comparison.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/champion_challenger_comparison.json)). *(See Section 6 for subsequent B2B2 shadow fairness and B6 checksum-verified rollback/Blue-Green controls.)*

---

## 5. SLM Orchestration & Evaluation Results (Baseline, Stage M v2, Stage N Held-Out & Stage O)

Orchestrator routing and safety guardrails were hardened across SLM Sprints 1–3 (`src/assistant/llm/orchestrator.py`), including deterministic 7-tool routing, PC11/SHRID entity disambiguation, and read-only cached gazetteer indexing via `_ImmutableGazetteerIndex` ([argument_extractor.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/assistant/tools/argument_extractor.py)).

The following verified offline evaluation runs exist in the repository (`qwen2.5:0.5b-instruct`, `Q4_K_M`, Ollama `0.40.2`, `temperature=0.0`; note that `reports/slm_evaluation/sprint4_live_benchmark_comparison.md` does not exist):

| Evaluation Run | Dataset & Scope | End-to-End System Pass Rate | Autonomous SLM Tool Pass Rate | Raw Intent Accuracy | Refusal Recall / Precision | Fallback Rate | Mean / P95 Latency (ms) | Source Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline (`slm_eval_20261127T210453Z`)** | `v1.0.0` (`N=60` curated) | `63.3%` audited (`38/60`; `44/60` raw) | `47.4%` | `57.5%` | `100.0%` / `100.0%` | `25.0%` | `6708.88` / `16796.52` | [latest_evaluation.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/slm_evaluation/latest_evaluation.md) |
| **Stage M v2 (`slm_eval_20261202T053324Z`)** | `v1.0.0` (`N=60` curated) | `100.0%` (`60/60`, `+36.7 pp`) | `81.6%` (`+34.2 pp`) | `82.5%` (`+25.0 pp`) | `100.0%` / `100.0%` | `0.0%` | `4155.18` / `7840.4` | [stage_m_v2 comparison](file:///home/bhavanish/cyclone-preparedness-assistant/reports/slm_evaluation_stage_m_v2/sprint4_live_benchmark_comparison.md) |
| **Stage N Held-Out (`slm_eval_20261202T054406Z`)** | `heldout-v1.0.0` (`N=65` unseen) | `76.9%` (`50/65`) | `51.2%` | `63.6%` | `60.0%` / `100.0%` | `0.0%` | `7230.57` / `18527.77` | [stage_n evaluation](file:///home/bhavanish/cyclone-preparedness-assistant/reports/slm_stage_n_generalization/latest_evaluation.md) |

- **Comparability & Generalization Notes:**
  - Stage M v2 carries a `CHANGED_SYSTEM_OR_CONFIG` warning relative to the November baseline because `prompt_bundle_hash` changed (`ad8a3518d39a -> 3b59c8ccbb1c`) alongside orchestrator commits (`201e007 -> c5b6784`), achieving `100.0%` tool selection, argument extraction, disambiguation, and AHP preservation on the `N=60` benchmark with `18.4%` deterministic intent rescue.
  - On unseen phrasing in **Stage N (`N=65`)**, system pass rate was `76.9%` (`50/65`), autonomous SLM pass rate was `51.2%`, deterministic rescue was `20.9%`, raw JSON validity was `96.8%`, AHP preservation was `80.0%`, and refusal recall dropped to `60.0%`.
  - **Stage O Root-Cause Audit** ([slm_stage_o_audit/README.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/slm_stage_o_audit/README.md)) diagnosed all `15` Stage N failures (`HO-002..HO-058` across spurious `needs_clarification=True`, multi-intent overwrites, `limit`/lookup regex gaps, `RefusalGate` temporal/word-order omissions, prompt example leakage, and nested-object JSON) with minimal fix proposals preserved read-only.

---

## 6. Historical Sprint 1–4 Baseline vs. Current B1–B7 Platform Status

While Sprints 1–4 established observability, synthetic drift/degradation benchmarks, Challenger staging, and the 6-tab React MLOps view, subsequent Workstreams **B1–B7** delivered the following verified capabilities (documented authoritatively in [`B7_final_acceptance_report.md`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B7_final_acceptance_report.md)):

| Capability Area | Status at Historical Sprint 4 Closure | Current Status under Workstreams B1–B7 (Authoritative) | Authoritative Reference |
|---|---|---|---|
| **Data Provenance & Registry Integrity** | Local registry SHA-256 checks; historical `1410` / `80/10/10` registry metadata discrepancy noted in Stage 1 | 14-dataset provenance manifest (`14/14` valid), isolated pipeline reproduction CLI, reconciled registry metadata (`1879`, `70/15/15`), and `9/9` active artifacts `VALID` across local, W&B cache, candidate, and live Ollama `/api/tags` digests | [`B2B4B1`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2B4B1_registry_metadata_remediation.md), [`B2B4B2`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2B4B2_checksum_enforcement_report.md), [`B2B4B3`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2B4B3_dataset_provenance_report.md) |
| **Fairness & Geographic Coverage** | Not yet stratified by district/demographics; missingness of `unit_type` in Uttara Kannada unaddressed | Stratified fairness framework (`95%` Wilson & bootstrap CIs), 7 non-blocking validation shadow fairness gates (`v1.1.0-candidate`: `5 PASS, 0 FAIL, 2 INSUFFICIENT_DATA`), explicit `unit_type="UNKNOWN"` across `1,257` UK rows, `BAND_UNVERIFIED` / `ADV_DATA_INCOMPLETE`, and `cyclone_geo_*` gauges | [`B2B1`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2B1_fairness_evaluation_report.md), [`B2B2`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2B2_fairness_quality_gates_report.md), [`B2B3R`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2B3R_geographic_coverage_remediation.md) |
| **Privacy, RBAC & Compliance** | IP/query stripping in `RequestIDMiddleware` and W&B uploads | `PrivacySanitizingFilter` (`Query='...'`, tokens, emails, phones), 4-role fail-closed RBAC on `/api/privacy/*` and SLM eval trigger, allowlisted retention (`configs/privacy_policy.json`), GDPR Art. 11 non-PII DSR workflow, PIA, and GDPR/CCPA readiness matrix | [`B3_gdpr_ccpa_readiness.md`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B3_gdpr_ccpa_readiness.md), [`B3_privacy_impact_assessment.md`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B3_privacy_impact_assessment.md) |
| **Monitoring, Grafana & Alerts** | Prometheus scrape config only; Grafana listed as Planned | Live `cyclone-prometheus` (`up`) + `cyclone-grafana` running, `5` alert rules verified via `promtool test rules`, `MODEL_INFERENCE_ERRORS_TOTAL` zero-init fix, Grafana Row `id=105` Panels `17`–`19` added in JSON (awaiting maintenance reload); live tabular drift explicitly `UNAVAILABLE_NOT_IMPLEMENTED` | [`B1B`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B1B_recovery_report.md), [`B4`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B4_monitoring_observability_report.md) |
| **Explainability & Model Cards** | Classifier card in `models/render_artifact/`; K-Means model card planned | Deterministic `shap.LinearExplainer` (`max_abs_margin_error = 7.11e-15` on `test N=282`), zero-SHAP fallback explanations, and canonical Model Cards for both classifier and K-Means | [`B5`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B5_explainability_responsible_ai_report.md), [`reports/model_cards/`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/model_cards/village_preparedness_classifier_model_card.md) |
| **Deployment, A/B & Rollback** | Isolated registry metadata rollback in Sprint 4 | Blue-Green Compose/Nginx (`docker-compose.blue-green.yml`), `BlueGreenReleaseController` (`--simulate` verified), gated `ABExperimentManager`, promotion gating, and checksum-verified `rollback_to_verified_champion()` implemented & tested locally; live stack remains single-slot awaiting maintenance window; `v1.1.0-candidate` remains inactive `candidate` | [`B6`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B6_production_deployment_experimentation.md), [`B7`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B7_final_acceptance_report.md) |

---

## 7. Governance & Platform Navigation

- **Authoritative Final Acceptance:** [`B7_final_acceptance_report.md`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B7_final_acceptance_report.md)
- **Platform Architecture & Operations:** [`MLOPS_PLATFORM_OVERVIEW.md`](file:///home/bhavanish/cyclone-preparedness-assistant/docs/MLOPS_PLATFORM_OVERVIEW.md) & [`OPERATIONS_RUNBOOK.md`](file:///home/bhavanish/cyclone-preparedness-assistant/docs/OPERATIONS_RUNBOOK.md)
- **Canonical Model Cards:** [`village_preparedness_classifier_model_card.md`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/model_cards/village_preparedness_classifier_model_card.md) & [`coastal_vulnerability_kmeans_model_card.md`](file:///home/bhavanish/cyclone-preparedness-assistant/reports/model_cards/coastal_vulnerability_kmeans_model_card.md)
- **Governance & Policy Charter:** [`docs/phase3/governance.md`](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/governance.md)
- **Phase 3 Experiment Log & Reports:** [`experiment_log.md`](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiment_log.md) & [`slm_monitoring_and_governance.md`](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/slm_monitoring_and_governance.md)
- **Registry & Quality Gates:** [`model_registry.json`](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json) & [`model_quality_gates.json`](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json)
