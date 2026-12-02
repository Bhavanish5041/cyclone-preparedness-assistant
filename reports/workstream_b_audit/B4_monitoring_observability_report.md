# B4 — Monitoring & Observability Completion Report

**Workstream:** B4 — Monitoring and Observability Completion  
**System:** Cyclone Preparedness Assistant  
**Assessment Date:** 2026-12-02  
**Live Stack Checked (Read-Only):** `cyclone-api` (`127.0.0.1:8000`), `cyclone-prometheus` (`127.0.0.1:9090`), `cyclone-grafana` (`127.0.0.1:3000`), `cyclone-dashboard`, `cyclone-frontend`, `cyclone-nginx`.

---

## 1. Executive Summary

We inspected and verified the live Prometheus scrape topology, `/metrics` exposition, all Grafana dashboard panels, all five Prometheus alert rules, Evidently/SciPy/PSI monitoring capabilities, and B2B3R geographic coverage metrics without restarting containers or triggering live production alerts.

Key conclusions:
1. **Prometheus target & alerting engine are healthy (`up`):** `cyclone-assistant-api` (`api:8000/metrics`) is scraped every `10s`, exposing `54` Prometheus series (`445` sample lines on the running container), with all 5 rules in [`monitoring/prometheus/alerts.yml`](file:///home/bhavanish/cyclone-preparedness-assistant/monitoring/prometheus/alerts.yml) passing `promtool check config` / `promtool check rules` and safe firing/recovery tests via `promtool test rules` ([`monitoring/prometheus/alerts.test.yml`](file:///home/bhavanish/cyclone-preparedness-assistant/monitoring/prometheus/alerts.test.yml)).
2. **Container image skew identified (preserved per constraints):** The live `cyclone-api` container (`Created=2026-12-02T06:35:33Z`) runs pre-B2B3R code (`has_geo=False`) and defaults `WANDB_MODEL_ARTIFACT` to `:v0` (`docker-compose.yml:40`). Current repository code (verified via in-process `TestClient(app)`) exposes B2B3R `cyclone_geo_coverage_*` / `cyclone_decision_*` collectors and `artifact_version="v1.0.0"`.
3. **Two verified monitoring defects fixed:**
   - Pre-initialized bounded `ALLOWED_ERROR_TYPES` zero-series on `MODEL_INFERENCE_ERRORS_TOTAL` in [`src/monitoring/prometheus_metrics.py`](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/prometheus_metrics.py) to eliminate the empty `series=0` dropout on Grafana Panel `id=8` target `[1]`.
   - Added B2B3R row `id=105` and Panels `17`–`19` to [`monitoring/grafana/dashboards/cyclone_mlops.json`](file:///home/bhavanish/cyclone-preparedness-assistant/monitoring/grafana/dashboards/cyclone_mlops.json) so K-Means study-area coverage %, district/status breakdown, fallback rates, and incomplete-data rates are visible alongside runtime telemetry.
4. **Live feature drift, prediction drift, and ground-truth accuracy remain `UNAVAILABLE_NOT_IMPLEMENTED`** for tabular models (`Logistic Regression` / `K-Means`) and are honestly disclosed across API, Grafana, and deferred alert rules rather than conflated with synthetic experiments.

---

## 2. Prometheus Configuration & Scrape Verification (Tasks 1 & 2)

- **Config file:** [`monitoring/prometheus/prometheus.yml`](file:///home/bhavanish/cyclone-preparedness-assistant/monitoring/prometheus/prometheus.yml) (`global.scrape_interval=15s`, `evaluation_interval=15s`, `rule_files=["/etc/prometheus/alerts.yml"]`).
- **Configured scrape job:** `cyclone-assistant-api` targeting `api:8000` (`/metrics`, `10s` scrape interval, labels `environment="production"`, `service="cyclone-api"`, `system="cyclone-decision-support"`).
- **Live target state (`http://127.0.0.1:9090/api/v1/targets`):** `health=up`, `lastError=""`.
- **`/metrics` emission classification (live container vs workspace):**
  - **Actively updated live counters/histograms/gauges:** `cyclone_http_requests_total`, `cyclone_http_request_duration_seconds`, `cyclone_model_inference_requests_total`, `cyclone_model_inference_duration_seconds`, `cyclone_model_inference_errors_total`, `cyclone_model_predictions_tier_total`, `cyclone_model_boundary_cases_total`, `cyclone_model_ahp_disagreements_total`, `cyclone_model_loaded`, `cyclone_model_info`, `cyclone_slm_*`, `cyclone_assistant_stage_duration_seconds`.
  - **Loaded at startup from offline artifact:** `cyclone_synthetic_drift_report_loaded` (`1.0`), `cyclone_synthetic_drift_share_ratio` (5 scenarios), `cyclone_synthetic_dataset_drift_detected` (5 scenarios).
  - **Workspace-only pending container rebuild (B2B3R):** `cyclone_geo_coverage_total_units` (`1879.0`), `cyclone_geo_coverage_assigned_units` (`622.0`), `cyclone_geo_coverage_unassigned_units` (`1257.0`), `cyclone_geo_coverage_percentage` (`33.1027`), `cyclone_geo_coverage_units_by_status`, `cyclone_decision_fallback_assessments_total`, `cyclone_decision_incomplete_data_assessments_total`.
  - **Sparse / on-demand SLM evaluation gauges:** `cyclone_slm_evaluation_status` and `cyclone_slm_evaluation_accuracy` emit `# TYPE` headers on `/metrics` with zero samples until an in-process SLM evaluation completes via `set_slm_evaluation_gauges()`.

---

## 3. Grafana Dashboard Audit (Tasks 3, 4 & 9)

Inspected [`monitoring/grafana/dashboards/cyclone_mlops.json`](file:///home/bhavanish/cyclone-preparedness-assistant/monitoring/grafana/dashboards/cyclone_mlops.json) (originally **21 panel objects**: 5 `row` headers `100`–`104` + 15 PromQL panels `1`–`15` + 1 Markdown text panel `16`; mounted read-only in `cyclone-grafana` with matching SHA-256 `5684b6b2...` prior to B4 additions):

| Panel ID(s) | Type / Row | Provenance | Live PromQL Audit Status & Findings |
| :--- | :--- | :--- | :--- |
| `id=100`, `1`–`5` | Header & Runtime Stats | **LIVE** | All 5 query live Prometheus (`cyclone_model_loaded=1`, `cyclone_model_info=1` (`v0` in Compose container vs `v1.0.0` in code), HTTP throughput `~0.21 req/s`, HTTP 5xx ratio `0`, firing alerts `0`). |
| `id=101`, `6`–`9` | API Latency, Errors & Tiers | **LIVE** | `id=6` (`13` endpoint series), `id=7` (HTTP p95 `~23.5ms`; model inference p95 `'NaN'` when zero `/predict` calls in 5m), **`id=8` target[1] returned `series=0` (fixed in B4 via zero-init)**, `id=9` (`High=1`, `Medium=0`, `Low=0`). |
| `id=102`, `10`–`12` | Local SLM Telemetry | **LIVE** | `id=10` (throughput by outcome), `id=11` (`series=0` until `>= 5` assistant turns in 5m — intentional anti-noise guard), `id=12` (`'NaN'` when zero SLM inference in 5m). |
| `id=105`, `17`–`19` | Geographic Coverage & Fallback (**Added in B4**) | **LIVE** | Surfaces `cyclone_geo_coverage_percentage`, `cyclone_geo_coverage_units_by_status`, `cyclone_decision_fallback_assessments_total`, and `cyclone_decision_incomplete_data_assessments_total` with `"Pending API image update"` `noValue` note until `cyclone-api` image is rebuilt. |
| `id=103`, `13`–`15` | Sprint 2 Drift Simulations | **SYNTHETIC** | Clearly titled `OFFLINE/SYNTHETIC:` and filtered with `provenance="synthetic_experiment"`. Evaluates 5 synthetic scenarios (`0` to `0.4615` share ratio); excluded from alert rules. |
| `id=104`, `16` | Markdown Governance Notice | **UNAVAILABLE** / **BASELINE_REFERENCE** | Explicitly documents `UNAVAILABLE_NOT_IMPLEMENTED` for online feature/prediction drift and directs operators to `GET /api/mlops/summary` for Stage 1 `BASELINE_REFERENCE` artifacts. |

### Provenance Separation Summary Across API & Dashboards
- **LIVE:** Runtime API metrics, SLM counters, health probes (`/health`, `/api/mlops/infrastructure`), and `src/monitoring/slm_drift.py` (when `>= 20` turns observed).
- **SYNTHETIC:** `cyclone_synthetic_*` collectors & `/api/mlops/summary -> synthetic_drift_simulation` (Sprint 2 offline drift batches).
- **REGISTRY:** `GET /api/mlops/registry` & `champion` block (`models/model_registry.json`, SHA-256 verified).
- **BASELINE_REFERENCE:** `models/baselines/village-preparedness-classifier_v1.0.0_baseline.json` (`N=1,315` train split, 26 features) and `models/baselines/coastal-vulnerability-kmeans_v1.0.0_baseline.json` (`N=622`, 4 features), surfaced via `GET /api/mlops/summary`.
- **UNAVAILABLE:** `live_feature_drift`, `live_prediction_drift`, `ground_truth_label_feedback` (`UNAVAILABLE_NOT_IMPLEMENTED`).

---

## 4. Prometheus Alert Rule Audit & Safe Firing/Recovery Testing (Tasks 5 & 6)

All 5 rules in [`monitoring/prometheus/alerts.yml`](file:///home/bhavanish/cyclone-preparedness-assistant/monitoring/prometheus/alerts.yml) (`HighApiErrorRate`, `ModelInferenceErrorsDetected`, `HighInferenceLatencyP95`, `SurrogateModelUnloaded`, `SLMHighFallbackRate`) were tested using Prometheus `promtool test rules` inside `cyclone-prometheus` (in-memory rule unit testing with **zero mutation to production TSDB or live alert state**):

| Alert Rule | Firing Condition & Guard | Isolated `promtool test rules` Result | Operational Notes |
| :--- | :--- | :--- | :--- |
| `HighApiErrorRate` | `5xx / clamp_min(total, 1) > 0.05` for `1m` | **PASS** (fires at `2m30s`, recovers at `12m0s`) | Uses `clamp_min(..., 1)` denominator floor (`1 req/s`): avoids divide-by-zero noise, but very low-traffic `< 0.05 req/s` 5xx rates stay below threshold even at high percentage. |
| `ModelInferenceErrorsDetected` | `increase(...{error_type=~"runtime_error\|model_unavailable\|other"}[5m]) > 0` for `1m` | **PASS** (fires on `runtime_error` at `1m30s`, ignores client `not_found`/`validation_error`, recovers at `7m30s`) | Client `404`/`422` errors intentionally excluded. |
| `HighInferenceLatencyP95` | Model p95 `> 0.5s` for `2m` | **PASS** (fires at `2m30s`, recovers at `9m0s`) | Threshold `500ms`. |
| `SurrogateModelUnloaded` | `cyclone_model_loaded == 0` for `1m` | **PASS** (fires at `1m15s`, recovers at `2m30s`) | Critical availability guard. |
| `SLMHighFallbackRate` | Fallback ratio `> 20%` AND `>= 5` turns in `5m` for `2m` | **PASS** (suppressed at `30s` with `< 5` turns, fires at `3m30s`, recovers at `11m0s`) | Small-sample noise guard verified. |
| *Deferred:* `EvidentlyDatasetDriftDetected` | Commented out in `alerts.yml:91-103` | Intentionally disabled | Prevents false alerts from offline synthetic reports until live feature drift exists. |

---

## 5. Evidently / KS / PSI & Geographic Coverage Monitoring (Tasks 7 & 8)

- **Tabular Monitoring (`src/monitoring/model_quality.py`, `scripts/run_model_monitoring.py`, `src/monitoring/baseline_reference.py`):**
  - Evidently AI (`0.7.23`), SciPy KS + Wasserstein, PSI (`10` quantile bins), and classification quality reports exist and run **strictly offline/batch** (`reports/model_monitoring/`, last run `2026-11-11` over historical `train N=1,315` vs `test N=282`; Sprint 2 synthetic simulations in `reports/phase3_drift_simulation/`).
  - Stage 1 reference baselines (`models/baselines/*_v1.0.0_baseline.json`) exist and load via `/api/mlops/summary`.
  - **Unsupported Live Capabilities:** Live online feature drift buffering across `/api/models/predict`, windowed live prediction drift vs baselines, and delayed ground-truth post-cyclone outcome feedback are **not implemented** (`UNAVAILABLE_NOT_IMPLEMENTED`).
- **SLM Usage Drift (`src/monitoring/slm_drift.py`):** Supports live bounded Jensen-Shannon divergence over query categories and tool-routing counts once `N >= 20` turns occur (`INSUFFICIENT_LIVE_SAMPLES` guard when `< 20`).
- **Geographic Coverage & Fallback (`B2B3R`):** In-process code emits exact counts (`total=1879`, `assigned=622`, `unassigned=1257`, `coverage_percentage=33.1027`, Dakshina Kannada `369/0`, Udupi `253/0`, Uttara Kannada `0/1257`) plus fallback & incomplete-data counters, now also graphed in Grafana Row `id=105`.

---

## 6. Remaining Limitations & Recommendations

1. **Pending Container Rebuild (Post-Workstream Maintenance):** Running containers `cyclone-api` (image `2026-12-02T06:35:33Z`) and `cyclone-grafana` (needs dashboard reload or container restart to pick up updated `cyclone_mlops.json` panels `17`–`19` when maintenance window permits; preserved running per B4 constraints). Also align `docker-compose.yml:40` `WANDB_MODEL_ARTIFACT` default `:v0` vs `:v1.0.0` if desired after verifying W&B registry aliasing.
2. **Infrastructure Telemetry Scope:** Only `api:8000` is scraped by Prometheus (`nginx`, `frontend`, `dashboard`, `grafana`, `ollama` lack exporters, and no Alertmanager routing is configured).
3. **Future Live Drift Phase:** Online windowed aggregation of incoming `/api/models/predict` feature vectors against `models/baselines/` is the prerequisite before enabling live drift gauges and `EvidentlyDatasetDriftDetected`.

---

## 7. Verification Summary

- **`promtool check config` & `promtool check rules`**: Passed (`5` rules valid).
- **`promtool test rules` ([`monitoring/prometheus/alerts.test.yml`](file:///home/bhavanish/cyclone-preparedness-assistant/monitoring/prometheus/alerts.test.yml))**: `SUCCESS` across all 5 rules (firing, recovery, and exclusion guards).
- **Automated Pytest Verification** ([`tests/test_monitoring_b4_completion.py`](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_monitoring_b4_completion.py) + observability, SLM telemetry, dashboard API, baseline, monitoring, geographic coverage, privacy, and routing suites): executed post-edit; see final summary report.
