# Workstream B — B0: MLOps, Governance and Production Capability Audit

**Audit Date:** 2026-12-02  
**Branch:** `integration/phase3-monitoring`  
**Git HEAD:** `62c070d` (`fix(slm): recover autonomous intent routing and validate explicit archetype IDs`)  
**Audit Mode:** Strictly read-only inspection of source code, configuration, tests, documentation, artifacts, and live container/endpoint state (no source, config, workflow, or container mutations performed).

> **Note on Pre-Existing Working Tree State:** Prior to this audit, the working tree already contained unstaged modifications in `reports/model_quality_report.json`, `reports/model_quality_summary.md`, `src/assistant/llm/orchestrator.py`, `tests/test_slm_sprint2_routing.py`, and untracked SLM evaluation directories (`reports/slm_evaluation_stage_*`, `reports/slm_stage_*`). None of those files were modified during this audit.

---

## 1. Executive Summary

The `cyclone-preparedness-assistant` repository has a **strong analytical governance core and substantial Phase 3 MLOps foundations in code**, particularly around deterministic AHP operational precedence, strict 26-feature input schema validation, offline synthetic drift/degradation experimentation, Champion-vs-Challenger staging, local SHA-256 model registry verification, and structured JSON logging + Prometheus instrumentation in the FastAPI source tree.

However, **significant gaps exist between repository source/documentation and production readiness**:

1. **Production Deployment Drift (`/metrics` 404 Root Cause):** The live `cyclone-api` Docker container (`cyclone-assistant-api:latest`, built `2026-11-11T02:37:58Z`, `Up 41 hours`) is running a **pre-Phase-3 image** that lacks `GET /metrics` and `GET /api/mlops/*` (both return HTTP `404 {"detail":"Not Found"}` on port `8000`). Consequently, `cyclone-prometheus` (`prom/prometheus:latest`) is actively failing scrapes against `http://api:8000/metrics` (`health: "down"`, `server returned HTTP status 404 Not Found`), `cyclone-grafana` is not running in Docker Compose, and `nginx` on port `80` has no `/metrics` rule (falling through to React SPA HTML `200`).
2. **No Live Data/Model Drift or Ground-Truth Feedback Loop:** All Evidently AI and KS/Wasserstein/PSI drift reports are offline historical (`train` vs `test`) or synthetic simulations (`src/monitoring/synthetic_drift.py`). Live online feature drift, live prediction drift, and post-cyclone ground-truth label ingestion are explicitly marked `UNAVAILABLE_NOT_IMPLEMENTED` in `src/monitoring/mlops_dashboard.py`.
3. **Critical Unimplemented Governance & Compliance Controls:**
   - **Data Bias & Fairness:** `configs/model_quality_gates.json` defines `inter_district_mae_gap_max: 5.0`, yet `src/models/quality_checks.py` never evaluates it. No district-level or demographic subgroup (`sc_share`, `st_share`) performance evaluation or fairness metric exists, even though **100% (23/23)** of held-out `Low`-tier test units and **98.7% (153/155)** of total `Low`-tier units reside in **Uttara Kannada**, while K-Means clustering excludes Uttara Kannada entirely (`1,257` units unassigned).
   - **Explainable AI (XAI):** Global/local ML explainability (SHAP, LIME, permutation importance on the production classifier, or Logistic Regression coefficient inspection) is **not implemented** in runtime inference or APIs. Only deterministic AHP domain sub-scores (`score_medical`, `score_shelters`, `score_infrastructure`, `score_early_warning`, `score_socioeconomic`), rule-eligibility strings, and offline Random Forest MDI plots in `notebooks/02_Baseline_Models.ipynb` exist.
   - **Responsible AI & Privacy (GDPR/CCPA):** No authentication, RBAC, API keys, consent management, data-subject request workflows (DSAR export/erasure), automated retention/deletion jobs, or formal Data Protection Impact Assessment (DPIA) / privacy risk assessment exist. Privacy protections are currently limited to **non-collection/non-logging safeguards** (aggregate Census 2011 data, no PII fields in datasets, IP/query stripping in logs and W&B uploads). **Legal GDPR/CCPA compliance is NOT achieved.**
   - **Audit Trail & Model Cards:** Append-only prediction/governance audit logs and a K-Means model card are documented as planned (`docs/phase3/README.md`, `docs/phase3/governance.md`) but not implemented.
   - **A/B Testing & Blue-Green Deployment:** Neither A/B traffic splitting nor blue-green deployment exists; `scripts/deploy_production.py` performs in-place container recreation (`docker compose up -d --no-deps`) with pre-cutover state capture and automatic rollback on healthcheck failure.
   - **Documentation Drift:** Multiple docs (`README.md`, `docs/CI_CD_ARCHITECTURE.md`, `docs/phase3/README.md`, `docs/phase3/monitoring_architecture.md`) contradict actual workflows and code (e.g., claiming 10 CI stages with `pip-audit`/`npm audit` when `.github/workflows/ci-cd.yml` has 6 jobs without them; claiming calibrated probabilities and `/explain` + `/matrix` endpoints that do not exist; claiming Grafana is "Planned" even though `monitoring/grafana/` and `docker-compose.yml` Grafana service definitions already exist on `HEAD`).

---

## 2. Capability-by-Capability Status

Status taxonomy used throughout this audit:
- **Fully implemented and tested**: Implemented in production/pipeline code, wired end-to-end, and covered by passing/relevant automated tests or verified execution.
- **Partially implemented**: Core code or partial coverage exists, but key runtime wiring, coverage, or lifecycle integration is incomplete.
- **Documented but not implemented**: Described in README, architecture docs, or config files, but absent from executable code or runtime.
- **Not implemented**: Absent from both code and configuration.
- **Implemented but not adequately validated**: Code exists and runs, but lacks sufficient statistical/subgroup validation, calibration verification, or live environment verification.

### 2.1 Data Governance

| Capability | Status | Summary Finding |
|---|---|---|
| Dataset inventory and provenance | **Fully implemented and tested** | `src/data/provenance.py` and `src/data/inventory.py` catalog all 20 raw files with SHA-256 digests, licenses, source orgs, temporal coverage, and limitations into `reports/data_manifest.json` / `.csv` and `reports/data_inventory.md`. |
| Data lineage | **Partially implemented** | `data/raw/` $\rightarrow$ `data/interim/` $\rightarrow$ `data/processed/coastal_*` lineage is coded (`src/data/census.py`, `src/data/healthcare.py`, `src/geo/boundaries.py`, `src/features/*`). **Gap:** `data/processed/modelling_dataset.parquet` (1,879 rows, 33 cols) has **no generation script in this repo** (inherited from an external teammate repo `cyclone-preparedness` / `01_EDA.ipynb` per `src/models/train_and_serialize_logistic_model.py` and `src/features/inference_features.py`). |
| Data quality validation | **Partially implemented** | `FeatureSchemaValidator` (`src/monitoring/model_quality.py`), `RegisteredModelContainer.validate_and_align_input()` (`src/models/load_registered_model.py`), `validate_coordinates()` (`src/data/healthcare.py`), and `QualityGateRunner.run_data_quality_checks()` (`src/models/quality_checks.py`) enforce zero-null/zero-Inf 26-feature inference schemas and coordinate bounds. **Gap:** No general-purpose ETL contract framework (e.g., Pandera/Great Expectations) or `unified_village_preparedness_v2.parquet` continuous schema drift check at API startup. |
| Missing values and anomalies | **Fully implemented and tested** | `literacy_rate` (59.8% missing in DK) excluded (`reports/coastal_exposure_and_feature_audit_report.md`); zero-tolerance null/Inf rejection at inference (`422` HTTP error) tested in `tests/test_api_model_inference.py`, `tests/test_phase3_performance_degradation.py`, and `tests/test_phase3_synthetic_drift.py`. |
| Data versioning and reproducibility | **Partially implemented** | Git LFS tracks core Parquet files (`6` verified via `PAR1` magic bytes in `tests/` and `manual-deploy.yml`), `BaselineArtifact` records dataset SHA-256 (`models/baselines/*.json`), and 70/15/15 split indices are deterministic (`random_state=42`). **Gap:** No DVC or dataset version registry; raw 1.3 GB files in `data/raw/` are gitignored without automated acquisition; `models/model_registry.json` `v1.0.0` erroneously states `samples_total: 1410` and `80/10/10` split instead of `1,879` and `70/15/15` (documented as a known discrepancy in `docs/phase3/baseline_reference_statistics.md`). |
| Data retention and deletion procedures | **Not implemented** | No retention schedules, TTL policies, archival/purge scripts, or deletion workflows exist for logs (`logs/`), monitoring reports (`reports/model_monitoring/`), Prometheus TSDB (`prometheus_data`), W&B runs (`wandb/`), or evaluation runs (`reports/slm_evaluation/`). |

### 2.2 Data Bias and Fairness

| Capability | Status | Summary Finding |
|---|---|---|
| Geographic representation and sampling bias | **Implemented but not adequately validated** | Skew is documented in `docs/DECISION_SUPPORT_ENGINE.md` and `docs/phase3/governance.md` (`Uttara Kannada: 1,257` [66.9%], `Dakshina Kannada: 369` [19.6%], `Udupi: 253` [13.5%]; `153/155` Low-tier units are in Uttara Kannada; `100%` [23/23] of test `Low` units are in Uttara Kannada). K-Means (`coastal-vulnerability-kmeans`) covers only DK & Udupi (`622` units), leaving Uttara Kannada (`1,257` units) unassigned. No statistical bias remediation or stratified geographic error audit is implemented. |
| Vulnerability assessment bias | **Implemented but not adequately validated** | `sc_st_ratio` / `sc_share` / `st_share` are directly weighted into demographic vulnerability (`src/features/prioritization.py`) and LR classification without disparate-impact or sensitivity bias testing; `2011` Census vintage (15+ years old) and exclusion of private hospitals (`reports/risk_assessment_report.md`) introduce structural urban/rural measurement bias. |
| Fairness across districts and community groups | **Documented but not implemented** | `configs/model_quality_gates.json` specifies `"inter_district_mae_gap_max": 5.0`, **but this threshold is never checked in `src/models/quality_checks.py` or anywhere else in `src/`**. No demographic parity, equalized odds, or per-district recall parity checks exist. |
| Subgroup performance evaluation | **Partially implemented** | `src/evaluation/performance_degradation.py` evaluates importance-weighted hinterland (`dist_coast_km >= 15` or `road_connectivity_score <= 2.0`) and coastal (`dist_coast_km < 15`) subsets, revealing `Low`-tier recall drops by `-0.1237` under coastal-weighted shift (`docs/phase3/governance.md`). **Gap:** No district-stratified (`DK` vs `Udupi` vs `UK`), `unit_type`-stratified (`VILLAGE` vs `TOWN`), or `sc_share`/`st_share` subgroup classification/calibration metrics exist. |
| Fairness metrics and limitations | **Not implemented** | No fairness metrics library or calculation (demographic parity difference, equal opportunity difference, false negative rate disparity across districts/vulnerable populations) is implemented. |
| Bias monitoring tools and reports | **Not implemented** | No automated bias monitoring report, CI gate, or Evidently/Fairlearn fairness slice exists. |

### 2.3 Explainable AI (XAI)

| Capability | Status | Summary Finding |
|---|---|---|
| AHP-based score explanations | **Fully implemented and tested** | Deterministic 5-domain AHP decomposition (`score_medical`, `score_shelters`, `score_infrastructure`, `score_early_warning`, `score_socioeconomic`), priority band criteria, and 18 deterministic advisory eligibility rules (`eligibility_rule` + `supporting_evidence`) are exposed in `src/integration/decision_matrix.py`, `ExplainPreparednessAssessmentTool` (`src/assistant/tools/decision.py`), and `GET /api/communities/{id}`. |
| Feature importance | **Partially implemented** | Offline Random Forest MDI (`feature_importances_`) is plotted in `src/models/generate_models_notebook.py` (`notebooks/02_Baseline_Models.ipynb`, `fig_16_feature_importance.png`; `permutation_importance` is imported on line 57 but unused). **Gap:** Zero feature-importance or Logistic Regression coefficient (`coef_`) inspection exists for the production `village-preparedness-classifier` in `src/`, `api/`, or `frontend/`. |
| SHAP or other explainability implementations | **Not implemented** | Zero references to `shap` or `lime` exist in `requirements.txt`, `docker/requirements-api.txt`, `src/`, `api/`, or `scripts/`. |
| Model prediction explanations | **Partially implemented** | `POST /api/models/predict` returns class probabilities, `confidence_score`, `is_boundary_case` (`margin < 0.10` or `top_p < 0.60`), `ahp_agreement`, and `operational_precedence_note` (`api/routers/models.py`), **but provides zero per-prediction feature attributions** explaining *why* the LR model predicted `Low`/`Medium`/`High` or disagreed with AHP. |
| Explanation consistency and limitations | **Implemented but not adequately validated** | `audit_and_guard_answer()` (`src/assistant/llm/orchestrator.py`) enforces numeric AHP score/band preservation in SLM prose, and `SCIENTIFIC_PRECEDENCE_MANDATE` warns against hazard conflation. **Gap:** No local fidelity, monotonicity, or counterfactual consistency checks exist for ML explanations. |

### 2.4 Responsible AI and Privacy

| Capability | Status | Summary Finding |
|---|---|---|
| Responsible AI safeguards | **Partially implemented** | Strong scientific safeguards: AHP absolute precedence & non-downgrading of AHP `Low` (`api/routers/models.py`, `src/models/quality_checks.py`), `RefusalGate` blocking live weather/bed/shelter telemetry (`src/assistant/safety/refusal_gate.py`), `audit_and_guard_answer()` anti-hallucination guard, and explicit disclaimers across schemas. **Gap:** No adversarial prompt-injection evaluation beyond 2 benchmark queries (`SLM-059..060`), and `Low`-tier recall on held-out test is `0.7391` (`6/23` Low villages misclassified as Medium). |
| Human oversight | **Partially implemented** | Boundary cases (`margin < 0.10` or `max_prob < 0.60`) flag manual review; `RetrainingPolicyEngine` sets `auto_promote_permitted=False` and `human_approval_required=True`; `manual-deploy.yml` requires `CONFIRM-DEPLOY` + GitHub environment approval; UI registry is read-only. **Gap:** No UI/API workflow for DDMA operators to record human review decisions, overrides, or ground-truth sign-off. |
| Model limitations and intended use | **Fully implemented and tested** | Documented in `models/render_artifact/model_card.md`, `models/render_artifact/intended_use_and_limitations.md`, `docs/cyclonelm_model_card.md`, `docs/phase3/governance.md`, and `configs/model_quality_gates.json`. **Gap:** Dedicated model card for `coastal-vulnerability-kmeans` is missing (noted in `docs/phase3/governance.md` L82), and README still misstates probabilities as "calibrated". |
| GDPR requirements | **Not implemented** | No lawful-basis registry, consent/notice mechanism, DSAR (access/rectification/erasure/portability) API or SOP, DPIA, processor/W&B data-transfer agreement documentation, or automated data retention/deletion. (Mitigated partially by absence of personal/individual records in Census 2011 aggregate datasets and privacy-stripping in logs/telemetry, which **does not** equate to GDPR compliance.) |
| CCPA requirements | **Not implemented** | No CCPA privacy notice, "Do Not Sell or Share" / opt-out mechanism, or consumer deletion/access workflow exists. |
| Data minimization, retention, deletion and access controls | **Partially implemented** | **Minimization (Implemented):** `RequestIDMiddleware` omits client IPs, query strings, headers, and feature payloads (`api/middleware/request_id.py`); Prometheus labels use bounded allowlists (`src/monitoring/prometheus_metrics.py`, `src/monitoring/slm_telemetry.py`); `src/tracking/slm_wandb.py` strips raw user queries/answers. **Access Controls & Retention/Deletion (Not Implemented):** FastAPI endpoints (`/api/*`, `/api/mlops/*`, `/api/assistant/chat`, `/api/models/predict`, `POST /api/mlops/slm/evaluations/run`) have **zero authentication/authorization (no JWT/API key/RBAC)**; CORS allows `*.trycloudflare.com` and `ALLOWED_ORIGINS`; no retention/deletion automation exists. |
| Privacy risk assessment | **Documented but not implemented** | `reports/risk_assessment_report.md` covers data, GIS, modeling, and credential-leakage risks (`.env`/`.netrc`), **but contains no privacy risk assessment, PII threat model, DPIA, or chat-input privacy risk analysis** (e.g., if a user types personal info into `/api/assistant/chat`, `local` evaluation reports or Ollama runtime logs may temporarily process it). |

### 2.5 MLOps Monitoring & `/metrics` 404 Investigation

| Capability | Status | Summary Finding |
|---|---|---|
| Existing Prometheus configuration | **Implemented but not adequately validated** | Code in `api/main.py` (`@app.get("/metrics")`, `prometheus_metrics_middleware`), `src/monitoring/prometheus_metrics.py`, `src/monitoring/slm_telemetry.py`, `monitoring/prometheus/prometheus.yml`, and `monitoring/prometheus/alerts.yml` is complete and unit-tested (`tests/test_prometheus_observability.py`, `tests/test_slm_telemetry.py`). **Runtime Failure:** Live `cyclone-prometheus` (`prom/prometheus:latest`) reports target `http://api:8000/metrics` as **`DOWN` (`HTTP 404 Not Found`)** due to stale running `cyclone-api` image (`2026-11-11`). |
| Grafana dashboards and alerts | **Partially implemented** | `docker-compose.yml` defines `grafana` (`grafana/grafana:13.3.1`), `monitoring/grafana/provisioning/` defines immutable datasources/dashboards, and `monitoring/grafana/dashboards/cyclone_mlops.json` defines 21 panels across LIVE, SLM, and SYNTHETIC rows. **Gaps:** (1) `cyclone-grafana` container is **not running** (`docker ps` shows only 5 containers); (2) `docker-compose.yml` requires `GRAFANA_ADMIN_PASSWORD` which is missing from `.env`/`.env.example`; (3) `alerts.yml` lacks Alertmanager configuration and intentionally omits `EvidentlyDatasetDriftDetected` (`alerts.yml` L91-103). |
| Evidently AI availability or integration | **Partially implemented** | `evidently==0.7.23` is pinned in `pyproject.toml`, `requirements.txt`, and `docker/requirements-api.txt`, and `EvidentlyReportGenerator` (`src/monitoring/model_quality.py`) generates 4 HTML/JSON presets (`DataQualityPreset`, `DataDriftPreset`, `TargetDriftPreset`, `ClassificationPreset`) in offline scripts (`scripts/run_model_monitoring.py`, `scripts/run_phase3_drift_simulation.py`). **Gap:** Not wired into live API traffic or scheduled batch jobs. |
| Data drift detection | **Partially implemented** | Native KS + Wasserstein + PSI (`compute_data_drift`, `compute_psi`) and Evidently drift are implemented and tested for **offline/synthetic batches** (`src/monitoring/synthetic_drift.py`, Stage 1 `models/baselines/*.json`). **Gap:** Online/windowed live feature drift on `POST /api/models/predict` traffic is **not implemented** (`unavailable_capabilities.live_feature_drift` in `src/monitoring/mlops_dashboard.py`). |
| Model drift detection | **Partially implemented** | Offline `compute_prediction_drift()` (`src/monitoring/model_quality.py`), Sprint 3 degradation evaluation (`src/evaluation/performance_degradation.py`), and bounded SLM usage JS-divergence (`src/monitoring/slm_drift.py`) exist. **Gap:** Windowed live tabular prediction drift against Stage 1 baselines is **not implemented** (`unavailable_capabilities.live_prediction_drift`). |
| Ground-truth feedback | **Not implemented** | No API, storage, or delayed label reconciliation pipeline exists (`unavailable_capabilities.ground_truth_label_feedback` in `src/monitoring/mlops_dashboard.py` L578-583). |
| Synthetic versus live monitoring provenance | **Fully implemented and tested** | Strict separation enforced via `PROVENANCE` tags (`LIVE`, `REGISTRY`, `BASELINE_REFERENCE`, `EXPERIMENT`, `SYNTHETIC`, `UNAVAILABLE`) in `api/routers/mlops.py`, `src/monitoring/mlops_dashboard.py`, `src/monitoring/prometheus_metrics.py` (`provenance="synthetic_experiment"` label on synthetic drift gauges), and `monitoring/grafana/dashboards/cyclone_mlops.json`. |
| Monitoring coverage and gaps | **Partially implemented** | Covers HTTP latency/5xx, tabular inference counters/tiers/boundary cases/AHP disagreements, SLM routing/fallback/tokens, and offline synthetic drift. **Gaps:** No live feature/prediction drift, no ground-truth feedback, no K-Means runtime monitoring, no Alertmanager notifications, no persistent inference/governance audit log, and live Prometheus scraping is currently broken (`404`). |

#### Root-Cause Investigation: Existing `/metrics` `404` Issue

Direct read-only inspection of the repository, running Docker containers, and HTTP endpoints reveals a **three-part deployment & routing cause**:

1. **Primary Root Cause — Stale Running `cyclone-api` Container Image (Pre-Phase 3):**
   - `docker ps` and `docker inspect cyclone-api` show `cyclone-api` is running `cyclone-assistant-api:latest` (`sha256:d4479245eeb13a29ac664fe2823256827619ed99d91dac67436c57b105e601b6`), built **`2026-11-11T02:37:58Z`** and created **`2026-11-11T02:46:55Z`** (well before Phase 3 commits `00a4149`, `c5b6784`, and `62c070d`).
   - Probing `http://127.0.0.1:8000/metrics` returns **`404 {"detail":"Not Found"}`**, `http://127.0.0.1:8000/api/mlops/overview` returns **`404`**, and `http://127.0.0.1:8000/health` returns the pre-Phase-3 minimal payload `{"status":"healthy","total_units":1879,"version":"2.0.0"}` (lacking `dataset_loaded`, `model_loaded`, `model_artifact_version`).
   - Meanwhile, `cyclone-prometheus` (`prom/prometheus:latest`, `Up 41 hours`) scrapes `http://api:8000/metrics` every 10s per `monitoring/prometheus/prometheus.yml` and reports `health: "down"`, `lastError: "server returned HTTP status 404 Not Found"`.
   - In the current repository `HEAD` (`62c070d`), `api/main.py` **does** define `@app.get("/metrics", include_in_schema=False)` (lines 231–238), returning `get_metrics_response()`, which is verified by `tests/test_prometheus_observability.py`.
2. **Secondary Finding — Nginx Reverse Proxy Behavior on Port `80`:**
   - Neither `deployment/nginx/nginx.container.conf` nor `deployment/nginx/nginx.conf` defines a `location /metrics` block.
   - As a result, `curl http://127.0.0.1:80/metrics` returns `HTTP 200` with **`index.html` (the React SPA fallback)** via `location / { try_files $uri $uri/ /index.html; }` instead of proxying or explicitly blocking `/metrics` (`403`/`404`). Prometheus scrapes `api:8000` directly on the Docker bridge network (`cyclone-net`), so Nginx does not block Prometheus—**however**, external/proxy checks hit SPA HTML, and `/metrics` should remain internal-only (explicit `404`/`403` on public Nginx port `80` while exposed on internal `api:8000/metrics`).
3. **Tertiary Drift — `WANDB_MODEL_ARTIFACT` Default Mismatch Risk:**
   - `api/main.py` line 78 defaults `WANDB_MODEL_ARTIFACT` to `"village-preparedness-classifier:v1.0.0"`, while `.env`, `.env.example`, `Dockerfile.api`, and `docker-compose.yml` set `WANDB_MODEL_ARTIFACT=village-preparedness-classifier:v0`. Both caches are seeded in `Dockerfile.api` lines 49–59, but the inconsistency creates fragility if `.env` is omitted outside Docker.

### 2.6 Model Governance

| Capability | Status | Summary Finding |
|---|---|---|
| Model registry | **Fully implemented and tested** | `LocalModelRegistry` (`src/models/registry/local_registry.py`) + `models/model_registry.json` + `scripts/model_registry_cli.py` + `GET /api/models/registry`, `GET /api/mlops/registry`. Supports SHA-256 checksum verification (`validate_artifacts`), candidate staging (`v1.1.0-candidate`), promotion, and rollback with `history[]` audit entries. Dual W&B Model Registry support in `src/models/load_registered_model.py` and `scripts/register_model_wandb.py`. **Gap:** `v1.0.0` registry provenance has stale `samples_total: 1410` / `80/10/10` metadata (`docs/phase3/baseline_reference_statistics.md` L36-40). |
| Model cards | **Partially implemented** | Model cards exist for `village-preparedness-classifier` (`models/render_artifact/model_card.md`, `intended_use_and_limitations.md`) and `CycloneLM` (`docs/cyclonelm_model_card.md`). **Gap:** No model card exists for `coastal-vulnerability-kmeans` (documented gap in `docs/phase3/governance.md` L82) or for the production `qwen2.5:0.5b-instruct` assistant integration. |
| Model versioning | **Fully implemented and tested** | Explicit version pinning required by `load_registered_model()` (blocks unpinned `latest`); `v1.0.0` Champion (`models/`) and `v1.1.0-candidate` Challenger (`models/candidates/v1.1.0-candidate/`) are isolated; SLM prompt/config hashing implemented in `src/evaluation/slm_versioning.py`. |
| Experiment tracking | **Fully implemented and tested** | W&B tracking in `src/tracking/wandb_logger.py`, `src/tracking/slm_wandb.py`, `scripts/run_wandb_tracking.py`, `scripts/evaluate_kmeans_wandb.py`, plus local JSON/MD manifests (`reports/experiment_tracking_report.md`, `reports/phase3_*`, `docs/phase3/experiment_log.md`). |
| Model evaluation reports | **Partially implemented** | `QualityGateRunner` (`src/models/quality_checks.py`), `ModelQualityPipeline` (`src/evaluation/model_quality_pipeline.py`), Sprint 2/3/4 reports (`reports/phase3_*`), and SLM benchmarks (`reports/slm_evaluation/`) exist. **Gaps:** No subgroup/district fairness evaluation; `reports/model_quality_gate_report.json` is stale (`2026-11-13`); `README.md` and `tests/test_model_quality_gates.py` need continuous alignment with `configs/model_quality_gates.json`. |
| Model approval and promotion procedures | **Partially implemented** | `RetrainingPolicyEngine` (`src/models/retraining_trigger.py`) and `champion_challenger.py` enforce `auto_promote_permitted=False`, `human_approval_required=True`, and 8-dimension quality gates (`configs/model_quality_gates.json`), with CLI promotion (`scripts/model_registry_cli.py promote`). **Gap:** No formal sign-off workflow/RBAC/ticket linkage in UI or persistent governance audit log (`docs/phase3/governance.md` L81). |
| Rollback support | **Partially implemented** | `LocalModelRegistry.rollback_model()` and `scripts/model_registry_cli.py rollback` update `models/model_registry.json`, **but do NOT swap or restore the physical binary files in `models/` (`logistic_regression_tier.joblib`, `label_encoder.joblib`, `logistic_regression_metadata.json`)**, because `v1.0.0` points directly to `models/*.joblib` while candidates live in `models/candidates/<ver>/` and `api/main.py` loads via `WANDB_MODEL_ARTIFACT` cache! Thus, promoting a candidate would overwrite or diverge from `models/` unless artifacts are versioned in separate directories and container env `WANDB_MODEL_ARTIFACT` is updated. |

### 2.7 Production Deployment

| Capability | Status | Summary Finding |
|---|---|---|
| Current Docker deployment architecture | **Partially implemented** | Multi-service `docker-compose.yml` defines `frontend` (Nginx Alpine + React SPA), `api` (FastAPI on `:8000`), `dashboard` (Streamlit on `:8501`), `prometheus` (`:9090`), and `grafana` (`:3000`). **Live Reality:** `docker ps` shows `cyclone-frontend`, `cyclone-api` (stale Nov 11 image), `cyclone-dashboard`, `cyclone-prometheus` (`api` target DOWN), and standalone `cyclone-nginx` (`nginx:alpine`), while `cyclone-grafana` is absent. Host Ollama (`:11434`) and Cloudflare Quick Tunnel run outside Docker. |
| CI/CD workflow | **Implemented but not adequately validated** | `.github/workflows/ci-cd.yml` runs 6 jobs (Lint/Compile, Unit/Model tests, Smoke tests, Quality Gates, API/Swagger tests, Docker build & GHCR push on `master`/`main`). **Gaps:** (1) Runs only on `master`/`main` (not `integration/phase3-monitoring`); (2) Does **not** run `test_prometheus_observability.py`, `test_mlops_dashboard_api.py`, `test_slm_*`, `test_baseline_reference.py`, `test_phase3_*`, `vitest`, `pip-audit`, or `npm audit` despite `docs/CI_CD_ARCHITECTURE.md` claiming 10 stages with those checks; (3) `manual-deploy.yml` has `AUTO_CD_ENABLED` gating, `CONFIRM-DEPLOY`, LFS hydration check, SHA-tag enforcement, and self-hosted runner execution. |
| Production deployment protocol | **Fully implemented and tested** | `scripts/deploy_production.py` implements process locking (`DeploymentLock`), immutable tag enforcement (`sha-<hex>` / `vX.Y.Z`, rejecting `latest`), preflight checks, rollback baseline capture (`~/.local/state/cyclone-intel-deploy`), dependency-ordered cutover (`api` first, then dependents), health probes, and isolated `--simulate` mode (`docker-compose.test.yml`). |
| A/B testing | **Not implemented** | No traffic splitting, variant routing headers/cookies, shadow inference, or comparative live outcome tracking exists in Nginx or FastAPI. |
| Blue-green deployment | **Not implemented** | `deploy_production.py` performs in-place container replacement (`docker compose up -d --no-deps`) on fixed container names (`cyclone-api`, `cyclone-frontend`, `cyclone-dashboard`). Zero blue/green dual-stack or upstream weight switching exists. |
| Model rollback and recovery | **Partially implemented** | Container-level rollback (`execute_rollback` in `scripts/deploy_production.py`) and host systemd fallback (`scripts/rollback_to_host.sh`) exist. Model-level registry rollback (`LocalModelRegistry.rollback_model`) only edits `model_registry.json` metadata and does not manage multi-version physical artifact switching in `api/main.py` without container rebuild/env change. |
| Health checks and readiness checks | **Fully implemented and tested** | `GET /health`, `GET /ready`, `GET /api/health`, `GET /api/health/ready` (`api/main.py`, `api/routers/health.py`) check dataset, model load, and Ollama reachability (`503` on `/api/health/ready` if dataset/model unready; note `/ready` at root returns `200` even if `ready: false`). Docker Compose healthchecks exist for all 5 services. |
| Secrets and access management | **Partially implemented** | **Secrets:** `.env` gitignored; `SecretMaskingFilter` in `deploy_production.py`; `WANDB_API_KEY` empty in `.env` (uses `.netrc`); `docker-compose.yml` fails fast if `GRAFANA_ADMIN_PASSWORD` is missing/default. **Access Management Gaps:** Zero API authentication/RBAC on all FastAPI routes (including `POST /api/mlops/slm/evaluations/run` which triggers compute jobs!); Grafana password not configured in `.env`; Cloudflare Quick Tunnel (`*.trycloudflare.com`) exposes port `80` publicly without Zero-Trust Access/auth. |
| Deployment failure recovery | **Partially implemented** | Automated container rollback on `compose up` or healthcheck failure (`deploy_production.py`), `--simulate-failure` test path, and `scripts/rollback_to_host.sh` exist. **Gap:** Stale running container drift (`cyclone-api` from Nov 11) shows no automated drift/version reconciliation alert when running container SHA differs from expected branch/master SHA. |

### 2.8 Existing Documentation Inventory

| Document Path | Scope | Reusable Content | Gaps / Inaccuracies vs Code |
|---|---|---|---|
| `README.md` | Project overview & architecture | High-level narrative, dataset overview | Claims calibrated probabilities, feature importances, `/explain` & `/matrix` endpoints, `src/api/`, and Streamlit-only UI (stale vs `api/main.py` + React SPA). |
| `docs/phase3/README.md` | Phase 3 status & navigation | Official Phase 3 requirements, Sprint 1–4 links | Lists Grafana & MLOps UI as "Planned" even though both are now implemented in `HEAD` (`62c070d`). |
| `docs/phase3/monitoring_architecture.md` | Monitoring & MLOps architecture | Detailed Sprint 1–4 pipeline specs, Mermaid diagram | Marks Grafana & React MLOps UI as "Planned" (stale vs `HEAD`); accurately notes persistent audit trail is planned. |
| `docs/phase3/governance.md` | Model governance & safety mandates | Strong reusable scientific invariants, data-quality policy, Sprint 4 retraining policy, proposed audit trail & K-Means card | Correctly distinguishes implemented vs proposed; lacks privacy/GDPR/CCPA, bias/fairness gates, and physical artifact promotion mechanics. |
| `docs/phase3/baseline_reference_statistics.md` | Stage 1 baseline reference stats | Reusable specification of `models/baselines/*.json` & `model_registry.json` `1410` vs `1879` discrepancy | Accurate and current. |
| `docs/phase3/slm_monitoring_and_governance.md` | SLM monitoring & W&B governance | Reusable SLM telemetry, prompt hashing, usage drift, and privacy safeguards | Accurate for Sprint 1–3 SLM instrumentation. |
| `docs/phase3/experiment_log.md` & `docs/phase3/experiments/sprint[1-4]_*.md` | Sprint 1–4 experiment records | Reusable empirical evidence, test commands, and limitations | Covers synthetic/offline experiments only; Sprint 5/6 not logged yet. |
| `docs/MODEL_QUALITY_GATES.md` | Quality gate thresholds | Reusable acceptance table for assistant & surrogate invariants | Lists `ModelQualityPipeline` metrics (`130` test cases) but omits K-Means gates and `inter_district_mae_gap_max` from `configs/model_quality_gates.json`. |
| `docs/mlops_architecture.md` | Production MLOps & registry guide | Reusable CLI reference and system topology | References older topology (pre-Grafana, pre-Sprint 4/5). |
| `docs/CI_CD_ARCHITECTURE.md` & `docs/GITHUB_ACTIONS_CI_CD.md` | CI/CD pipeline design | Reusable CD guardrails, `AUTO_CD_ENABLED`, runner isolation rules | Claims 10 CI stages (`pip-audit`, `npm audit`, Vitest, `test_e2e_regression.py`) that are **not** in `.github/workflows/ci-cd.yml` (which has 6 jobs). |
| `docs/DEPLOYMENT_RUNBOOK.md`, `docs/self_hosted_deployment.md`, `docs/server_operations.md`, `docs/cloudflare_tunnel_setup.md` | Deployment & tunnel ops | Reusable runbook commands, rollback steps, security boundaries | Pre-Grafana; `DEPLOYMENT_RUNBOOK.md` still mentions `latest` in one example (`L109`) despite `manual-deploy.yml` forbidding `latest`. |
| `docs/DECISION_SUPPORT_ENGINE.md` | AHP, priority bands & UK fallback | Reusable reconciled 1,879-unit district counts & 18-rule spec | Accurate; references legacy `src/api/` path in diagram. |
| `reports/data_inventory.md` & `reports/risk_assessment_report.md` | Raw data & risk register | Reusable raw file audit, temporal/GIS/data risks | No privacy/DPIA, no fairness/subgroup bias risk mitigations, no production API auth risk. |
| `reports/experiment_tracking_report.md` | Phase 2 W&B tracking | Reusable clustering & sensitivity W&B run ledger | Historical Phase 2 snapshot. |
| `models/render_artifact/model_card.md` & `intended_use_and_limitations.md` | Classifier model card | Reusable template & Low-tier recall caveat | Missing K-Means model card; missing subgroup/district performance table. |
| `docs/cyclonelm_*.md` | CycloneLM research docs | Reusable model card template (`cyclonelm_model_card.md`) | Research SLM (paused per Workstream B directive). |

---

## 3. Evidence and Exact File References

### 3.1 Data Governance
- **Provenance & Inventory:** `src/data/provenance.py` (`KNOWN_PROVENANCE`), `src/data/inventory.py` (`compute_sha256`, `detect_duplicates`, `inspect_csv`, `inspect_excel`, `inspect_zip`, `inspect_shapefile`), `reports/data_manifest.json`, `reports/data_manifest.csv`, `reports/data_inventory.md`.
- **ETL & Validation:** `src/data/census.py` (`extract_coastal_villages_dchb`, `extract_coastal_towns_dchb`, `enrich_with_udupi_pca`, `validate_spatial_boundary_join`, `CENSUS_VINTAGE_NOTE`), `src/data/healthcare.py` (`validate_coordinates`, `process_coastal_healthcare`, `DATA_DISCLAIMER`), `src/geo/boundaries.py`.
- **Unresolved Lineage / Discrepancy:** `src/models/train_and_serialize_logistic_model.py` (`L4: cyclone-preparedness/data/processed/modelling_dataset.parquet`), `src/features/inference_features.py` (`L86`), `models/model_registry.json` (`L50-54` claiming `1410` / `80/10/10` vs `1879` / `70/15/15`), `docs/phase3/baseline_reference_statistics.md` (`L36-40`).

### 3.2 Data Bias and Fairness
- **Unused Fairness Gate:** `configs/model_quality_gates.json` (`L22: "inter_district_mae_gap_max": 5.0`) — absent from `src/models/quality_checks.py`.
- **Geographic & Class Skew Observed Directly in `data/processed/modelling_dataset.parquet` (`N=1,879`):**
  - `Uttara Kannada`: `1,257` units (`Low: 153`, `Medium: 897`, `High: 207`)
  - `Dakshina Kannada`: `369` units (`Low: 2`, `Medium: 168`, `High: 199`)
  - `Udupi`: `253` units (`Low: 0`, `Medium: 63`, `High: 190`)
  - Held-out test split (`split_indices["test"]`, `N=282`): `Uttara Kannada: 192`, `Dakshina Kannada: 59`, `Udupi: 31`; **`Low`-tier test samples = `23/23` (100%) in Uttara Kannada**.
- **Clustering Exclusion:** `src/models/clustering.py`, `src/integration/decision_matrix.py` (`L6-7`, `N=622` assigned DK/Udupi, `N=1,257` unassigned UK), `docs/DECISION_SUPPORT_ENGINE.md` (`L74-80`).
- **Demographic Vulnerability Weighting:** `src/features/prioritization.py` (`compute_demographic_vulnerability_dimension` using `sc_st_ratio`).
- **Subpopulation Covariate Shift Tests:** `src/evaluation/performance_degradation.py` (`DEGRADATION_SCENARIOS["covariate_shift_hinterland_weighted"]`, `["covariate_shift_coastal_weighted"]`).

### 3.3 Explainable AI
- **AHP & Rule Explainability:** `src/integration/decision_matrix.py` (`compute_priority_bands_and_ranking`, `evaluate_unit_advisories`, `build_unit_evaluation`), `src/assistant/tools/decision.py` (`ExplainPreparednessAssessmentTool`, `GetInterventionRecommendationsTool`), `api/routers/communities.py` (`get_community_detail`).
- **Surrogate Prediction Output (No Feature Attributions):** `api/routers/models.py` (`predict_model_tier`), `src/models/load_registered_model.py` (`RegisteredModelContainer.predict_detailed`).
- **Offline RF Feature Importance Only:** `src/models/generate_models_notebook.py` (`L57` imports `permutation_importance`; `L492-534` plots RandomForest `feature_importances_` to `notebooks/fig_16_feature_importance.png`).

### 3.4 Responsible AI and Privacy
- **Safety Guardrails:** `src/assistant/safety/refusal_gate.py` (`RefusalGate`), `src/assistant/llm/orchestrator.py` (`audit_and_guard_answer`), `api/routers/models.py` (`OPERATIONAL_PRECEDENCE_NOTE`, `L166-172`).
- **Privacy Minimization in Telemetry/Logs:** `api/middleware/request_id.py` (`RequestIDMiddleware`, `StructuredJsonFormatter`), `src/monitoring/prometheus_metrics.py` (`ALLOWED_*` allowlists, `get_normalized_endpoint`), `src/monitoring/slm_telemetry.py` (`ALLOWED_*` allowlists), `src/tracking/slm_wandb.py` (`_sanitize_run_for_wandb`).
- **Missing Access Control:** `api/main.py` (no auth middleware/dependencies), `api/routers/slm.py` (`POST /api/mlops/slm/evaluations/run` unauthenticated), `deployment/nginx/nginx.container.conf` (proxies `/api/` without auth; blocks `/ollama`, `/api/generate`, `/api/tags`, `/api/pull`).

### 3.5 MLOps Monitoring & `/metrics` 404
- **API & Middleware:** `api/main.py` (`L185-204` `prometheus_metrics_middleware`, `L231-238` `@app.get("/metrics")`), `api/routers/mlops.py`, `api/routers/slm.py`.
- **Monitoring Modules:** `src/monitoring/prometheus_metrics.py`, `src/monitoring/slm_telemetry.py`, `src/monitoring/slm_health.py`, `src/monitoring/slm_drift.py`, `src/monitoring/model_quality.py` (`FeatureSchemaValidator`, `ModelQualityEvaluator`, `compute_data_drift`, `compute_psi`, `compute_prediction_drift`, `EvidentlyReportGenerator`), `src/monitoring/baseline_reference.py`, `src/monitoring/synthetic_drift.py`, `src/monitoring/mlops_dashboard.py` (`L564-584` `unavailable_capabilities`).
- **Prometheus & Grafana Configs:** `monitoring/prometheus/prometheus.yml` (`targets: ["api:8000"]`, `metrics_path: "/metrics"`), `monitoring/prometheus/alerts.yml`, `monitoring/grafana/dashboards/cyclone_mlops.json`, `monitoring/grafana/provisioning/dashboards/dashboard.yml`, `monitoring/grafana/provisioning/datasources/datasource.yml`.
- **Live Runtime Evidence Observed (Read-Only):**
  - `docker ps`: running `cyclone-frontend`, `cyclone-api` (`ImageCreated=2026-11-11T02:37:58Z`), `cyclone-dashboard`, `cyclone-prometheus`, `cyclone-nginx` (no `cyclone-grafana`).
  - `curl http://127.0.0.1:8000/metrics` $\rightarrow$ `404 {"detail":"Not Found"}`.
  - `curl http://127.0.0.1:8000/api/mlops/overview` $\rightarrow$ `404 {"detail":"Not Found"}`.
  - `curl http://127.0.0.1:80/metrics` $\rightarrow$ `200` (React SPA HTML fallback from `deployment/nginx/nginx.container.conf`).
  - `curl http://127.0.0.1:9090/api/v1/targets` $\rightarrow$ `cyclone-assistant-api` `health: "down"`, `lastError: "server returned HTTP status 404 Not Found"`.

### 3.6 Model Governance
- **Registry & CLI:** `src/models/registry/local_registry.py` (`LocalModelRegistry`), `models/model_registry.json`, `scripts/model_registry_cli.py`, `src/models/load_registered_model.py` (`load_registered_model`, `build_artifact_staging_package`), `scripts/register_model_wandb.py`.
- **Quality Gates & Retraining:** `configs/model_quality_gates.json`, `src/models/quality_checks.py` (`QualityGateRunner`), `src/models/retraining_trigger.py` (`RetrainingPolicyEngine`), `src/models/champion_challenger.py`, `src/evaluation/model_quality_pipeline.py`.
- **Reports:** `reports/model_quality_gate_report.json` (`2026-11-13`), `reports/model_quality_report.json` (`2026-12-02`), `reports/phase3_retraining/champion_challenger_comparison.json`, `reports/phase3_retraining/retraining_trigger_report.json`.

### 3.7 Production Deployment
- **Containers & Compose:** `Dockerfile.api`, `Dockerfile.frontend`, `Dockerfile.dashboard`, `Dockerfile.render`, `docker-compose.yml`, `docker-compose.test.yml`, `docker-compose.local.yml`, `deployment/nginx/nginx.conf`, `deployment/nginx/nginx.container.conf`.
- **Workflows & Scripts:** `.github/workflows/ci-cd.yml` (6 jobs), `.github/workflows/manual-deploy.yml`, `scripts/deploy_production.py`, `scripts/validate_deployment.py`, `scripts/rollback_to_host.sh`.

---

## 4. Existing Infrastructure That Can Be Reused

1. **Deterministic Decision & Safety Core (`src/integration/decision_matrix.py`, `src/assistant/safety/refusal_gate.py`):** 18-rule eligibility engine, null-safe 4-band ranking, AHP non-downgrading invariants, and `RefusalGate` can remain the authoritative operational guardrail without rewrite.
2. **Schema & Artifact Verification (`src/monitoring/model_quality.py`, `src/models/load_registered_model.py`, `src/models/registry/local_registry.py`):** `FeatureSchemaValidator`, `RegisteredModelContainer`, and SHA-256 verification in `LocalModelRegistry` are well-structured and ready for reuse in online drift/audit middleware and versioned artifact loading.
3. **Stage 1 Baselines & Drift Math (`src/monitoring/baseline_reference.py`, `models/baselines/*.json`):** Persisted 10-bin PSI histograms (`bin_edges`, `counts`, `proportions`), numeric/categorical summaries, and `compute_psi`/`compute_data_drift` + `EvidentlyReportGenerator` can directly power **real online windowed drift detection** without touching training data in production containers.
4. **Telemetry & Provenance Envelope (`src/monitoring/prometheus_metrics.py`, `src/monitoring/slm_telemetry.py`, `src/monitoring/mlops_dashboard.py`, `api/middleware/request_id.py`):** Bounded-cardinality Prometheus registry, `RequestIDMiddleware` (`X-Request-ID`, `StructuredJsonFormatter`), and strict `LIVE`/`SYNTHETIC`/`BASELINE_REFERENCE`/`UNAVAILABLE` provenance separation can be extended directly with live drift gauges and persistent audit sinks.
5. **Grafana & Prometheus Stack (`monitoring/prometheus/`, `monitoring/grafana/`, `docker-compose.yml`):** Datasource/dashboard provisioning and 21-panel `cyclone_mlops.json` already exist and just need container deployment + `GRAFANA_ADMIN_PASSWORD` configuration + live drift panels.
6. **Quality Gate & Retraining Policy Frameworks (`configs/model_quality_gates.json`, `src/models/quality_checks.py`, `src/models/retraining_trigger.py`, `src/models/champion_challenger.py`):** Clean extensibility hooks for adding subgroup fairness gates, calibration checks, and XAI coefficient/SHAP checks.
7. **CD Engine (`scripts/deploy_production.py`, `.github/workflows/manual-deploy.yml`):** Immutable `sha-` tag gating, LFS hydration checks, rollback state tracking, and `--simulate` testing can be reused once `ci-cd.yml` is expanded and physical model directory versioning is added.

---

## 5. Missing Capabilities (Prioritized)

### P0 — Critical Blockers (Production Integrity, Security & Safety)
1. **Redeploy / Sync Production Stack & Fix `/metrics` 404 + Grafana Startup:** Rebuild/redeploy `cyclone-api` and `cyclone-frontend` from current verified code, configure `GRAFANA_ADMIN_PASSWORD`, start `cyclone-grafana`, verify `cyclone-prometheus` target `UP`, and explicitly return `404`/`403` on public Nginx port `80` for `/metrics` (removing React SPA `200` fallthrough).
2. **API Authentication, Authorization & Rate-Limit Hardening:** Add API key/JWT/RBAC protection for sensitive/mutating/admin endpoints (`POST /api/mlops/slm/evaluations/run`, `/api/mlops/*`, `/api/models/*`, `/docs` in production) and Cloudflare Zero-Trust / reverse-proxy access controls.
3. **Persistent Append-Only Prediction & Governance Audit Trail:** Structured JSONL/SQLite append-only audit log recording `request_id`, `timestamp_utc`, `model_version`, `predicted_tier`, `ahp_tier`, `is_boundary_case`, `ahp_precedence_applied`, and registry `promote`/`rollback` events (zero PII).
4. **Subgroup Fairness & Geographic Bias Evaluation + Enforce `inter_district_mae_gap_max`:** Implement district-stratified (`DK`, `Udupi`, `UK`), `unit_type`-stratified, and demographic (`sc_share`, `st_share`) accuracy, `Low`-tier recall, FNR disparity, and calibration checks inside `QualityGateRunner`, plus reconcile `Uttara Kannada` exclusion bias in documentation/API.
5. **Real-World Privacy Risk Assessment, Retention & Deletion Controls:** Produce a formal DPIA / privacy risk assessment covering chatbot inputs, logs, W&B, and TSDB; implement log/report retention & purge automation and DSAR/deletion SOPs (and explicitly document non-applicability/scope boundaries for GDPR/CCPA rather than implying compliance).

### P1 — High-Priority MLOps & Explainability
6. **Live Windowed Data & Prediction Drift Detection:** Buffer anonymized bounded feature summaries / prediction distributions in `POST /api/models/predict` (sliding window or periodic batch job) and compare against `models/baselines/village-preparedness-classifier_v1.0.0_baseline.json` using `compute_psi` / KS / Evidently, exposing `origin="live"` Prometheus gauges (distinct from `synthetic_experiment`) and re-enabling `EvidentlyDatasetDriftDetected` alert in `alerts.yml`.
7. **Explainable AI (XAI) for Surrogate & Clustering Models:** Expose exact Logistic Regression standardized coefficients (`coef_` $\times$ scaled feature contributions) and/or SHAP (`LinearExplainer`) per-prediction attributions in `POST /api/models/predict` and `frontend/` + global feature importance + K-Means distance-to-centroid explanations.
8. **Probability Calibration Evaluation & Correction:** Implement Expected Calibration Error (ECE), reliability curves, and Brier score gates in `QualityGateRunner`, and evaluate isotonic/Platt calibration if needed (or remove false "calibrated" claims from `README.md` / schemas).
9. **K-Means Model Card & Registry Metadata Remediation:** Author `models/coastal_kmeans_model_card.md` and fix the `v1.0.0` `samples_total: 1410` / `80/10/10` provenance discrepancy in `models/model_registry.json` (plus align `WANDB_MODEL_ARTIFACT` defaults across `api/main.py` and `.env`).
10. **CI/CD & Test Coverage Alignment:** Expand `.github/workflows/ci-cd.yml` to run Phase 3 tests (`test_prometheus_observability.py`, `test_structured_logging.py`, `test_baseline_reference.py`, `test_mlops_dashboard_api.py`, `test_phase3_*`), frontend `vitest` + `tsc`, and `pip-audit`/`npm audit` (matching `docs/CI_CD_ARCHITECTURE.md`).

### P2 — Medium-Term Production Maturity
11. **Ground-Truth & DDMA Human-Review Feedback Loop:** Authenticated endpoint + storage for DDMA operators to submit field-verified preparedness tiers / post-cyclone outcomes and boundary-case adjudication decisions, feeding delayed performance monitoring.
12. **Physical Multi-Version Artifact Layout & True Model Rollback:** Store each registered version in `models/versions/<version>/` so `LocalModelRegistry.promote_model()` / `rollback_model()` switches live artifacts atomically or via config without manual file copying.
13. **A/B / Canary Routing & Blue-Green Deployment Support:** Nginx/FastAPI weighted canary or shadow-scoring (`champion` vs `v1.1.0-candidate`) and dual-port blue-green cutover in `scripts/deploy_production.py`.
14. **Data Lineage Reconstruction & ETL Contract Tests:** Reconstruct or document the exact `modelling_dataset.parquet` generation script and add Pandera schema contracts for `data/processed/*.parquet`.
15. **Alertmanager Notification Routing:** Configure Prometheus Alertmanager (Slack/email/webhook) for `HighApiErrorRate`, `SurrogateModelUnloaded`, `SLMHighFallbackRate`, and live drift alerts.

---

## 6. Dependencies and Risks

| Risk / Dependency | Impact | Mitigation / Prerequisite |
|---|---|---|
| **Stale Production Containers vs `HEAD` (`62c070d`)** | Prometheus target is `DOWN` (`404`), MLOps UI endpoints return `404`, and running API does not match tested code. | Rebuild/redeploy `api`, `frontend`, and `grafana` via controlled CD after merging `integration/phase3-monitoring` to `master` (or local compose validation). |
| **Extreme Minority-Class & Geographic Skew (`153/155` Low in UK; `23/23` test Low in UK)** | Aggregate accuracy (`94.33%`) masks geographic concentration; fairness metrics on `Low` tier in DK (`n=2` total, `0` in test) and Udupi (`n=0`) have zero test support. | Report district-stratified metrics with explicit sample-size (`n`) warnings and evaluate `preparedness_score` MAE/tier concordance across all 3 districts. |
| **Unauthenticated Mutating/Compute Endpoints (`POST /api/mlops/slm/evaluations/run`)** | Public Cloudflare Tunnel exposure allows any external caller to trigger CPU-bound benchmark runs or enumerate internal MLOps state. | Put API/admin/MLOps routes behind bearer auth or Cloudflare Access before exposing Phase 3 endpoints externally. |
| **`1,536 MB` API Container Memory Limit (`docker-compose.yml`)** | Adding heavy live Evidently HTML generation or KernelSHAP inside the `api` container could trigger OOM (`exit 137`). | Use lightweight `LinearExplainer` / exact linear log-odds contributions (`O(26)` flops) for online XAI and run Evidently HTML generation in scheduled batch/async jobs with memory limits. |
| **`modelling_dataset.parquet` Upstream Provenance Gap** | Cannot regenerate `modelling_dataset.parquet` end-to-end from `data/raw/` inside this repo alone. | Audit/port the `01_EDA.ipynb` feature pipeline into `src/features/` or formally archive its provenance manifest. |
| **Documentation vs Implementation Drift** | Reviewers/auditors relying on `README.md` or `docs/CI_CD_ARCHITECTURE.md` will observe false claims (`calibrated`, `10 CI stages`, `Grafana Planned`). | Synchronize docs as part of every Workstream B phase acceptance gate. |

---

## 7. Recommended Implementation Order

Execute Workstream B in five tightly scoped, verifiable phases (with `B1` resolving immediate live observability and security exposure before building higher-level governance):

1. **Phase B1 — Observability Recovery, Container Parity & Security Hardening (Immediate)**
   - Fix Nginx `/metrics` public exposure (return `404`/`403` on port `80` while keeping `api:8000/metrics` scrapeable internally).
   - Configure `GRAFANA_ADMIN_PASSWORD` handling, validate `cyclone-api` + `cyclone-prometheus` + `cyclone-grafana` stack parity with `HEAD` (`62c070d`), and unify `WANDB_MODEL_ARTIFACT` defaults.
   - Add API authentication/RBAC for admin/MLOps trigger endpoints (`POST /api/mlops/slm/evaluations/run`) and security-harden CORS/docs exposure.
   - Reconcile `README.md` and `docs/CI_CD_ARCHITECTURE.md` inaccuracies and align `.github/workflows/ci-cd.yml` with Phase 3 tests + dependency audits.

2. **Phase B2 — Responsible AI, Privacy Controls & Persistent Audit Trail**
   - Implement append-only JSONL/SQLite prediction and registry lifecycle audit trail (`X-Request-ID`, `model_version`, `ahp_precedence_applied`, zero PII).
   - Implement automated retention/purge policies for logs, monitoring reports, and evaluation artifacts.
   - Author formal Privacy Risk Assessment / DPIA (explicitly scoping aggregate Census data vs live assistant query handling and GDPR/CCPA boundaries) + K-Means model card (`coastal-vulnerability-kmeans`) + fix `model_registry.json` `v1.0.0` provenance metadata.

3. **Phase B3 — Bias, Fairness, Calibration & Explainable AI (XAI)**
   - Implement district-level (`DK`, `Udupi`, `UK`), `unit_type`, and demographic (`sc_share`, `st_share`) subgroup fairness & error-gap checks (`inter_district_mae_gap_max`, per-district recall/concordance) in `src/models/quality_checks.py`.
   - Add calibration diagnostics (ECE, reliability bins, Brier score gates).
   - Implement lightweight, exact Logistic Regression per-prediction feature contributions (`LinearExplainer` / standardized `coef_ * x_scaled`) + global feature importances and K-Means centroid-distance explanations in `POST /api/models/predict` and the React UI.

4. **Phase B4 — Live Drift Detection, Ground-Truth Feedback & Alerting**
   - Implement live windowed feature drift and prediction drift monitoring (`origin="live"`) comparing incoming inference batches against `models/baselines/village-preparedness-classifier_v1.0.0_baseline.json`.
   - Re-enable `EvidentlyDatasetDriftDetected` alert scoped strictly to `origin="live"` and add Alertmanager routing.
   - Build authenticated DDMA ground-truth / human-review feedback endpoint and delayed performance tracking.

5. **Phase B5 — Advanced Model Lifecycle & Deployment Resilience (Blue-Green / Canary)**
   - Refactor model storage into immutable versioned directories (`models/versions/<version>/`) so `LocalModelRegistry.promote_model` / `rollback_model` switch physical artifacts cleanly.
   - Add shadow/canary scoring (`champion` vs `v1.1.0-candidate`) and blue-green deployment cutover support in `scripts/deploy_production.py` + `deployment/nginx/`.

---

## 8. Acceptance Criteria for Each Phase

| Phase | Mandatory Acceptance Criteria |
|---|---|
| **B1: Observability & Security** | 1. `GET http://api:8000/metrics` returns `200` (`text/plain`) and Prometheus target `cyclone-assistant-api` is `UP` (`health="up"`).<br>2. `GET http://<nginx>:80/metrics` returns `404` or `403` (never SPA HTML `200`).<br>3. `cyclone-grafana` is `healthy`, authenticated (`GF_AUTH_ANONYMOUS_ENABLED=false`), and renders live `cyclone_mlops.json` panels.<br>4. Unauthenticated `POST /api/mlops/slm/evaluations/run` returns `401`/`403`.<br>5. CI runs Phase 3 observability/MLOps/SLM tests, `vitest`, `pip-audit`, and `npm audit` and passes.<br>6. `docs/CI_CD_ARCHITECTURE.md` and `README.md` match implemented endpoints and jobs 100%. |
| **B2: Responsible AI, Privacy & Audit Trail** | 1. Every `POST /api/models/predict` and registry `promote`/`rollback` writes an immutable, schema-validated JSONL/SQLite audit entry with `request_id` and zero PII.<br>2. Retention/cleanup CLI or scheduled job enforces configurable TTL on logs/reports with unit tests.<br>3. Published Privacy Risk Assessment / DPIA explicitly documents GDPR/CCPA applicability, data flows, and residual risks without false compliance claims.<br>4. `coastal-vulnerability-kmeans` model card published and `model_registry.json` `v1.0.0` provenance reconciled (`1,879` rows, `70/15/15`). |
| **B3: Bias, Fairness, Calibration & XAI** | 1. `QualityGateRunner` enforces `inter_district_mae_gap_max` and generates district/demographic subgroup evaluation metrics (`DK`, `Udupi`, `UK`, `VILLAGE`/`TOWN`, `sc_share`/`st_share` quartiles) in `reports/model_quality_gate_report.json`.<br>2. ECE and Brier calibration gates implemented and verified.<br>3. `POST /api/models/predict` returns top-k per-prediction feature attributions verified against exact log-odds additivity (`sum(attributions) + intercept == logit`).<br>4. React UI displays per-prediction explanations, global feature importance, and subgroup fairness summary alongside AHP precedence notice. |
| **B4: Live Drift, Ground-Truth & Alerting** | 1. Live `POST /api/models/predict` requests populate bounded sliding-window drift calculations against Stage 1 baselines (`models/baselines/*.json`) without exceeding `1,536 MiB` container RAM.<br>2. `/metrics` and `/api/mlops/summary` expose `origin="live"` drift gauges cleanly separated from `provenance="synthetic_experiment"`.<br>3. `EvidentlyDatasetDriftDetected` alert fires only on `origin="live"` drift, never on startup synthetic reports.<br>4. Authenticated feedback endpoint stores verified DDMA labels/adjudications and computes delayed accuracy/Low-tier recall when `N >= min_sample`. |
| **B5: Lifecycle, Canary & Blue-Green** | 1. `LocalModelRegistry.promote_model()` and `rollback_model()` atomically switch active physical model bundles under `models/versions/` with zero downtime and SHA-256 verification.<br>2. Shadow/canary inference logs Champion vs Challenger agreement and latency delta without altering authoritative AHP or primary API response.<br>3. `deploy_production.py` supports blue-green container cutover with automated smoke verification and sub-minute rollback tested in `--simulate`. |

---

## 9. Read-Only Audit Integrity Verification

- **Branch:** `integration/phase3-monitoring`
- **Git HEAD:** `62c070d` (unchanged)
- **Safeguards Respected:** No source files, tests, workflows, or configurations modified; no packages installed; no Docker containers started or stopped; Cloudflare tunnel untouched; nothing staged, committed, pushed, merged, rebased, or deployed; `AUTO_CD_ENABLED`, `.github/workflows/manual-deploy.yml`, and previous benchmark reports untouched.
