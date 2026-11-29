# CYCLONE INTEL — Phase 3: MLOps Monitoring, Drift, Versioning & Governance

Phase 3 operationalizes production observability, distributional drift monitoring, robustness/degradation evaluation, multi-version model governance, and an MLOps control-plane view on top of the Phase 2 decision-intelligence stack for Coastal Karnataka (`1,879` administrative units across Dakshina Kannada, Udupi, and Uttara Kannada).

---

## 1. Official Phase 3 Requirements

1. **Induce Data/Model Drift and demonstrate detection and monitoring.**
2. **Demonstrate model versioning and explain why it is necessary.**
3. **Complete the dashboard covering the MLOps pipeline.**
4. **Implement and justify appropriate governance.**

---

## 2. Current Sprint Progress

| Sprint | Scope | Status | Key Evidence / Artifacts |
| :--- | :--- | :--- | :--- |
| **Sprint 1** | **Observability Foundation:** Structured JSON logging with `X-Request-ID` correlation + Prometheus inference metrics on primary `POST /api/models/predict` | **Completed** | [request_id.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/middleware/request_id.py), [models.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/models.py), [sprint1_observability.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint1_observability.md) |
| **Sprint 2** | **Synthetic Production Drift Simulation & Monitoring:** 5 reproducible scenarios evaluated with native KS/Wasserstein/PSI + Evidently AI | **Completed** | [synthetic_drift.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/synthetic_drift.py), [drift_simulation_summary.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/drift_simulation_summary.json), [sprint2_drift_simulation.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint2_drift_simulation.md) |
| **Sprint 3** | **Controlled Performance Degradation Experiments:** 6 evaluation scenarios measuring accuracy, F1, Low-tier recall, calibration, and strict missing-data rejection | **Completed** | [performance_degradation.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/evaluation/performance_degradation.py), [degradation_experiment_results.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_degradation/degradation_experiment_results.json), [sprint3_performance_degradation.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint3_performance_degradation.md) |
| **Sprint 4** | **Retraining Trigger & Champion vs Challenger:** Policy-driven trigger engine, validation-selected Challenger (`v1.1.0-candidate`), paired evaluation, quality gates, and candidate registry staging | **Completed** | [retraining_trigger.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/retraining_trigger.py), [champion_challenger.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/champion_challenger.py), [champion_challenger_comparison.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/champion_challenger_comparison.json), [sprint4_retraining_challenger.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint4_retraining_challenger.md) |
| **Sprint 5+** | **Planned Remaining Sprints:** Persistent inference/governance audit trail, K-Means model card, Grafana provisioning, and MLOps UI view | **Planned** | See Section 5 below |

---

## 3. Implementation Status Matrix (Completed vs Partial vs Planned)

- **Completed:**
  - Request ID middleware (`X-Request-ID`, `X-Process-Time`) and structured JSON logging ([request_id.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/middleware/request_id.py), [main.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/main.py)).
  - Prometheus HTTP and inference counters/histograms/gauges on both `/api/models/predict` and `/api/v1/model/predict` ([prometheus_metrics.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/prometheus_metrics.py), [models.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/models.py), [legacy_v1.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/legacy_v1.py)).
  - Dual statistical + Evidently AI drift/quality monitoring ([model_quality.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/model_quality.py)).
  - Reproducible synthetic drift simulation across 5 scenarios ([synthetic_drift.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/synthetic_drift.py)).
  - Controlled performance degradation & strict rejection experiment across 6 scenarios ([performance_degradation.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/evaluation/performance_degradation.py)).
  - Retraining trigger policy engine (`RetrainingPolicyEngine`), validation-only Challenger selection (`v1.1.0-candidate`), paired Champion vs Challenger evaluation, candidate quality-gate verification, and SHA256-verified candidate registration ([retraining_trigger.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/retraining_trigger.py), [champion_challenger.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/champion_challenger.py)).
- **Partially Completed (Phase 2 Foundations Present, Phase 3 Extensions Remaining):**
  - **Model Versioning & Registry:** [local_registry.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/registry/local_registry.py), [model_registry.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json), [model_registry_cli.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/model_registry_cli.py), and `GET /api/models/registry` support SHA256 validation (including candidate versions), candidate registration, promotion, and rollback. `village-preparedness-classifier` now tracks two versions (`v1.0.0` `production` Champion and `v1.1.0-candidate` `candidate`), while `coastal-vulnerability-kmeans` and `qwen-orchestration-llm` hold single versions.
  - **Governance & Model Cards:** [model_card.md](file:///home/bhavanish/cyclone-preparedness-assistant/models/render_artifact/model_card.md), [intended_use_and_limitations.md](file:///home/bhavanish/cyclone-preparedness-assistant/models/render_artifact/intended_use_and_limitations.md), [cyclonelm_model_card.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/cyclonelm_model_card.md), [model_quality_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json), and AHP safety precedence exist alongside the Sprint 4 trigger/promotion safeguards in [governance.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/governance.md); a K-Means model card and persistent inference/lifecycle audit log remain planned.
  - **Prometheus Infrastructure:** Container & scrape configuration exist in [docker-compose.yml](file:///home/bhavanish/cyclone-preparedness-assistant/docker-compose.yml) and [prometheus.yml](file:///home/bhavanish/cyclone-preparedness-assistant/monitoring/prometheus/prometheus.yml), without drift/retraining gauges or a Grafana service yet.
- **Planned (Not Yet Implemented):**
  - Persistent append-only JSONL/SQLite audit trail for inference and governance decisions.
  - K-Means model card.
  - Grafana provisioning and a dedicated MLOps Monitoring & Registry view in the React dashboard ([App.tsx](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/App.tsx)).

---

## 4. Phase 3 Documentation & Artifact Navigation

### Documentation
- [Experiment Log](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiment_log.md) — Chronological record of Sprints 1–3 and template for future sprints.
- [Monitoring Architecture](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/monitoring_architecture.md) — End-to-end request, logging, Prometheus, drift, evaluation, and registry architecture.
- [Governance & Operational Policy](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/governance.md) — Intended use, AHP supremacy invariants, data-quality mandates, and proposed retraining/promotion/rollback principles.
- [Sprint 1 Report: Observability Foundation](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint1_observability.md)
- [Sprint 2 Report: Synthetic Production Drift Simulation](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint2_drift_simulation.md)
- [Sprint 3 Report: Controlled Performance Degradation Experiment](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint3_performance_degradation.md)
- [Sprint 4 Report: Retraining Trigger & Champion vs Challenger](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint4_retraining_challenger.md)
- [SLM Monitoring, Evaluation & Governance (`qwen2.5:0.5b-instruct`)](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/slm_monitoring_and_governance.md) — Dedicated local SLM Prometheus telemetry, Ollama health checks, 60-query benchmark, W&B project `cyclone-intel-slm-evaluation`, prompt hashing, usage drift, and MLOps dashboard integration.

### Experiment Runners, Reports & Tests
- **Sprint 2 Runner & Reports:**
  - Script: [run_phase3_drift_simulation.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/run_phase3_drift_simulation.py)
  - Master JSON: [drift_simulation_summary.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/drift_simulation_summary.json)
  - Markdown Summary: [drift_simulation_report.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/drift_simulation_report.md)
  - Per-Scenario JSON & Evidently HTML/JSON: `reports/phase3_drift_simulation/scenarios/<scenario_id>_report.json` and `reports/phase3_drift_simulation/scenarios/<scenario_id>/evidently/`
- **Sprint 3 Runner & Reports:**
  - Script: [run_phase3_degradation_experiment.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/run_phase3_degradation_experiment.py)
  - JSON Results: [degradation_experiment_results.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_degradation/degradation_experiment_results.json)
  - Markdown Summary: [degradation_experiment_report.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_degradation/degradation_experiment_report.md)
  - Comparison Chart: [degradation_comparison.png](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_degradation/degradation_comparison.png)
- **Sprint 4 Runner & Reports:**
  - Script: [run_phase3_retraining_workflow.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/run_phase3_retraining_workflow.py)
  - Trigger Report: [retraining_trigger_report.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/retraining_trigger_report.json)
  - Champion vs Challenger Comparison: [champion_challenger_comparison.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/champion_challenger_comparison.json)
  - Candidate Quality Gates: [candidate_quality_gate_report.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/candidate_quality_gate_report.json)
  - Markdown Summary: [sprint4_retraining_summary.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/sprint4_retraining_summary.md)
- **Focused Test Suites:**
  - [test_prometheus_observability.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_prometheus_observability.py)
  - [test_structured_logging.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_structured_logging.py)
  - [test_phase3_synthetic_drift.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_phase3_synthetic_drift.py)
  - [test_phase3_performance_degradation.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_phase3_performance_degradation.py)
  - [test_phase3_retraining_and_challenger.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_phase3_retraining_and_challenger.py)

---

## 5. Planned Remaining Sprints

1. **Sprint 5 — Persistent Audit Trail & Governance Artifacts:** Add append-only structured audit logging for predictions and lifecycle events, plus a K-Means model card.
2. **Sprint 6 — MLOps Dashboard & Grafana Integration:** Provision Grafana dashboards over Prometheus metrics and add an MLOps Monitoring/Registry/Governance view to the frontend and API.
