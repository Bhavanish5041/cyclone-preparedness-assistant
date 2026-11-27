# Phase 3 Monitoring & MLOps Architecture

This document describes the **currently implemented** monitoring, logging, drift-detection, evaluation, and registry architecture in `cyclone-preparedness-assistant`, and clearly separates implemented components from planned Phase 3 extensions.

---

## 1. Component Relationship Overview

```mermaid
flowchart LR
    Client["Client / Frontend / Test"] -->|"HTTP + optional X-Request-ID"| ReqMW["RequestIDMiddleware\n(api/middleware/request_id.py)"]
    ReqMW -->|"ContextVars: request_id, method, path"| PromMW["prometheus_metrics_middleware\n(api/main.py)"]
    PromMW -->|"Route dispatch"| Predict["POST /api/models/predict\n(api/routers/models.py)\n& /api/v1/model/predict"]
    Predict -->|"26-feature validation"| FeatEng["engineer_inference_features()\n(src/features/inference_features.py)"]
    FeatEng -->|"Predict & boundary check"| Model["RegisteredModelContainer\n(src/models/load_registered_model.py)"]
    Predict -->|"AHP precedence check"| AHP["DecisionSupportService\n(AHP Ground Truth)"]
    Predict -->|"record_inference_success / error"| PromMetrics["prometheus_metrics.py\n(/metrics exposition)"]
    ReqMW -->|"Single-line JSON stdout"| JSONLogs["StructuredJsonFormatter\n(timestamp, request_id, duration_ms)"]

    PromMetrics -->|"Scraped every 10s"| PromServer["Prometheus TSDB\n(docker-compose.yml :9090)"]

    TrainData["modelling_dataset.parquet\n(Train N=1,315 / Test N=282)"] --> DriftGen["SyntheticDriftGenerator\n(src/monitoring/synthetic_drift.py)"]
    DriftGen -->|"5 scenarios (N=500)"| QualityMon["ModelQualityMonitor + Evidently\n(src/monitoring/model_quality.py)"]
    QualityMon -->|"JSON, MD & Evidently HTML"| Sprint2Out["reports/phase3_drift_simulation/"]

    TrainData --> DegExp["Performance Degradation Runner\n(src/evaluation/performance_degradation.py)"]
    Model --> DegExp
    DegExp -->|"JSON, MD & PNG"| Sprint3Out["reports/phase3_degradation/"]

    Registry["LocalModelRegistry\n(models/model_registry.json)"] -->|"SHA256 check"| Model
    QualityGates["QualityGateRunner\n(configs/model_quality_gates.json)"] -->|"CI Job 4 gates"| Registry

    Sprint2Out -->|"Signal adapters"| Trigger["RetrainingPolicyEngine\n(src/models/retraining_trigger.py)"]
    Sprint3Out -->|"Signal adapters"| Trigger
    Trigger -->|"Human-reviewed trigger"| Challenger["Champion vs Challenger\n(src/models/champion_challenger.py)"]
    TrainData -->|"Train/Val/Test splits"| Challenger
    QualityGates -->|"Candidate gate check"| Challenger
    Challenger -->|"Register candidate + SHA256"| Registry
    Challenger -->|"Comparison & gate JSON/MD"| Sprint4Out["reports/phase3_retraining/"]

    PromServer -.->|"Planned"| Grafana["Grafana Dashboards (Planned)"]
    PromServer -.->|"Planned"| MLOpsUI["React MLOps View (Planned)"]
    Sprint4Out -.->|"Planned"| MLOpsUI
    Predict -.->|"Planned"| AuditLog["Persistent Audit Trail (Planned)"]
```

Solid lines represent **implemented and verified** components; dashed lines represent **planned** Phase 3 work.

---

## 2. Implemented Runtime Observability (Sprint 1)

### 2.1 Request Lifecycle & `X-Request-ID` Correlation
1. Incoming HTTP requests enter `RequestIDMiddleware` in [request_id.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/middleware/request_id.py).
2. If the request carries an `X-Request-ID` header, that identifier is preserved; otherwise a unique `req_<12-hex-chars>` ID is generated.
3. The middleware sets `request.state.request_id` and binds `request_id_ctx`, `request_method_ctx`, and `request_path_ctx` (`contextvars.ContextVar`), resetting all three tokens in a `finally` block so async tasks never leak context.
4. `X-Request-ID` and `X-Process-Time` headers are returned on every HTTP response.

### 2.2 Structured JSON Logging
- `configure_structured_logging()` in [request_id.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/middleware/request_id.py) is invoked at startup in [main.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/main.py) and attaches `StructuredJsonFormatter` to standard stream handlers.
- Every log record emits single-line JSON containing `timestamp` (UTC ISO-8601), `level`, `logger`, `message`, plus `request_id`, `method`, `path`, `status_code`, `duration_ms`, and `error_type` when available.
- **Privacy & Safety Boundary:** Logs exclude client IP addresses, query strings, request headers, request feature payloads, and raw exception strings.

### 2.3 Prometheus Instrumentation
- **HTTP Layer:** `prometheus_metrics_middleware` in [main.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/main.py) calls `get_normalized_endpoint()` and `record_http_request()`, emitting `cyclone_http_requests_total` and `cyclone_http_request_duration_seconds` with bounded route-template labels (`endpoint="/models/predict"`, never dynamic village IDs).
- **Startup Model Gauges:** Lifespan initialization sets `cyclone_model_loaded` and `cyclone_model_info{artifact_name, artifact_version}`.
- **Primary & Legacy Inference Endpoints:** Both `POST /api/models/predict` ([models.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/models.py)) and `POST /api/v1/model/predict` ([legacy_v1.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/legacy_v1.py)) call `record_inference_success()` and `record_inference_error()`.
  - Success records: `cyclone_model_inference_requests_total{status="success"}`, `cyclone_model_inference_duration_seconds`, `cyclone_model_predictions_tier_total`, `cyclone_model_boundary_cases_total`, and `cyclone_model_ahp_disagreements_total`.
  - Errors record bounded `error_type` values (`model_unavailable`, `validation_error`, `not_found`, `runtime_error`, `other`).
- **Scrape Target:** Exposed at `GET /metrics` and scraped every `10s` by `prometheus` (`prom/prometheus:latest`) configured in [prometheus.yml](file:///home/bhavanish/cyclone-preparedness-assistant/monitoring/prometheus/prometheus.yml) and [docker-compose.yml](file:///home/bhavanish/cyclone-preparedness-assistant/docker-compose.yml).

---

## 3. Implemented Offline & Experimental Pipelines (Phase 2 + Sprints 2–3)

### 3.1 Core Monitoring Engine (`src/monitoring/model_quality.py`)
- `FeatureSchemaValidator`: Enforces exact 26-feature presence, strict fit ordering, numeric dtypes, zero `NaN`s, and zero `±Inf` values.
- `ModelQualityEvaluator`: Computes accuracy, macro/weighted precision/recall/F1, per-class metrics, confusion matrix, Brier scores, multinomial log loss, boundary-case count/ratio (`margin < 0.10` or `max_prob < 0.60`), and AHP agreement rate.
- `compute_data_drift` & `compute_psi`: Two-sample Kolmogorov-Smirnov ($\alpha = 0.05$), first Wasserstein distance, and quantile-binned Population Stability Index (`PSI`), flagging dataset drift when `drift_share >= 0.33`.
- `EvidentlyReportGenerator`: Produces HTML and JSON reports using Evidently `0.7.23` (`DataQualityPreset`, `DataDriftPreset`, `TargetDriftPreset`, `ClassificationPreset`), supported outside pytest by the pandas 3.x compatibility shim in [src/monitoring/__init__.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/__init__.py).

### 3.2 Synthetic Production Drift Pipeline (Sprint 2)
- Implemented in [synthetic_drift.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/synthetic_drift.py) and [run_phase3_drift_simulation.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/run_phase3_drift_simulation.py).
- Compares $N=1,315$ training reference rows against $N=500$ reproducible synthetic batches across 5 scenarios (`seed=42`).
- When `ModelQualityMonitor.run_monitoring_cycle()` flags `schema_validation.is_valid == False` (e.g., injected `NaN`s), it skips internal drift computation; the Sprint 2 runner supplements this by calling `compute_data_drift()` on non-null entries and running Evidently `DataQualityPreset` + `DataDriftPreset` so both missingness counts and distributional stats are reported.

### 3.3 Performance Degradation Pipeline (Sprint 3)
- Implemented in [performance_degradation.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/evaluation/performance_degradation.py) and [run_phase3_degradation_experiment.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/run_phase3_degradation_experiment.py).
- Evaluates `village-preparedness-classifier:v1.0.0` on the labelled held-out test split ($N=282$) across 6 scenarios (`seed=42`).
- Uses row-level `RegisteredModelContainer.validate_and_align_input()` so invalid rows are strictly rejected rather than silently imputed, computing both valid-subset metrics and `effective_coverage_accuracy`.

### 3.4 Retraining Trigger & Champion vs Challenger Pipeline (Sprint 4)
- **Policy Engine:** [retraining_trigger.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/retraining_trigger.py) evaluates `MonitoringSignalInput` payloads independently of report files (with Sprint 2/3 JSON adapters) and outputs structured `RetrainingDecision` recommendations distinguishing `data_quality_failure`, `data_drift`, `prediction_drift`, and `performance_degradation`.
- **Champion vs Challenger:** [champion_challenger.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/champion_challenger.py) trains candidates strictly on `train_idx`, selects hyperparameters only on `val_idx`, evaluates Champion (`v1.0.0`) vs Challenger (`v1.1.0-candidate`) on `val` and `test`, runs candidate quality gates against [model_quality_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json), stages artifacts in `models/candidates/<version>/`, and registers candidates in `LocalModelRegistry` without altering `active_version`.

---

## 4. Model Registry & Quality Gates (Existing Phase 2 + Sprint 4 Extensions)

- **Local Model Registry:** [local_registry.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/registry/local_registry.py) manages [model_registry.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json) with SHA256 verification (both active production and candidate versions via optional `version` argument), `register_candidate()` (auto-hashing artifact files), `promote_model()`, `rollback_model()`, and lifecycle `history[]` entries; exposed via `GET /api/models/registry` and `GET /api/models/registry/{model_id}` in [models.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/models.py) and [model_registry_cli.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/model_registry_cli.py).
- **Versioned Loading:** [load_registered_model.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/load_registered_model.py) requires an explicit version/alias tag (blocking unpinned `latest` retrieval) and verifies SHA256 digests when loading production artifacts.
- **Quality Gates:** [quality_checks.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/quality_checks.py) checks thresholds in [model_quality_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json) across 8 operational dimensions in CI Job 4 ([ci-cd.yml](file:///home/bhavanish/cyclone-preparedness-assistant/.github/workflows/ci-cd.yml)).

---

## 5. Planned Phase 3 Components (Not Yet Implemented)

1. **Prometheus Drift & Quality Gauges:** Exposing drift share, PSI, and schema-rejection rate via `/metrics`.
2. **Grafana Dashboards:** Adding a Grafana service and provisioned JSON dashboards alongside Prometheus in [docker-compose.yml](file:///home/bhavanish/cyclone-preparedness-assistant/docker-compose.yml).
3. **Persistent Audit Trail & K-Means Model Card:** Writing append-only prediction/governance audit logs and publishing a dedicated K-Means model card.
4. **Frontend MLOps View:** Surfacing drift reports, degradation curves, Champion vs Challenger comparisons, registry history, and governance status in [App.tsx](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/App.tsx).
