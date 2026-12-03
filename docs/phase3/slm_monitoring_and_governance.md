# CYCLONE INTEL Phase 3 Extension: SLM Evaluation, Monitoring & Governance (`qwen2.5:0.5b-instruct`)

This document describes the operational telemetry, availability monitoring, reproducible benchmark evaluation, Weights & Biases experiment tracking, prompt/model versioning, bounded usage-drift monitoring, and UI governance for CYCLONE INTEL's local Small Language Model (**Qwen 2.5 0.5B Instruct**).

---

## 1. Verified SLM Identity & Runtime Architecture

- **Model:** `qwen2.5:0.5b-instruct` (`GGUF`, `494.03M` parameters, `Q4_K_M` quantization, ~397.8 MB on disk).
- **Inference Runtime:** Local self-hosted Ollama HTTP REST API (`http://127.0.0.1:11434/api/generate` via asynchronous `httpx.AsyncClient` and `asyncio.Semaphore(1)` concurrency lock in [client.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/assistant/llm/client.py)).
- **Orchestration Pipeline ([orchestrator.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/assistant/llm/orchestrator.py)):**
  1. `RefusalGate.evaluate()` ([refusal_gate.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/assistant/safety/refusal_gate.py)) blocks unsupported live operational telemetry queries before any LLM call.
  2. `_parse_query_intent_with_qwen()` invokes `qwen2.5:0.5b-instruct` (`stage="intent_extraction"`, `temperature=0.0`) to emit structured `QwenIntentParse` JSON mapped to the `7` deterministic tools in [registry.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/assistant/tools/registry.py).
  3. 0.5B sanity validation + rule-based `_deterministic_intent_parse()` & `ArgumentExtractor` rescue invalid JSON, hallucinated districts, or missing village arguments.
  4. `ToolRegistry.execute()` runs verified deterministic AHP/GIS computations on `DecisionSupportService` (`N=1,879` units).
  5. Conditioned evidence synthesis calls `qwen2.5:0.5b-instruct` (`stage="evidence_synthesis"`) under `QWEN_SYSTEM_INSTRUCTION`; if Ollama fails or is offline, deterministic template formatters ([prompts.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/assistant/llm/prompts.py)) execute instead.
  6. `audit_and_guard_answer()` verifies authoritative AHP score and priority band retention in the final briefing.

This subsystem monitors **the SLM itself** logically separate from tabular Logistic Regression monitoring in [prometheus_metrics.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/prometheus_metrics.py).

---

## 2. Operational Telemetry (`src/monitoring/slm_telemetry.py`)

Registered into the shared Prometheus default `REGISTRY` and exposed on `GET /metrics`:

| Metric Name | Type | Bounded Labels | Notes |
|---|---|---|---|
| `cyclone_slm_requests_total` | Counter | `outcome` | Distinguishes `completed`, `deterministic_fallback`, `refusal_gate`, `clarification`, `disambiguation`, `out_of_scope`, `error` |
| `cyclone_slm_inference_requests_total` | Counter | `stage`, `status` | Separates `intent_extraction` vs `evidence_synthesis`; fallback turns never increment `success` |
| `cyclone_slm_inference_duration_seconds` | Histogram | `stage` | End-to-end call duration to Ollama `/api/generate` |
| `cyclone_slm_intent_parse_total` | Counter | `status` | Parse-stage outcome only (recorded once after Stage-1/Stage-2 rescue checks, never indicating autonomous routing on its own): `qwen_valid` (valid non-rescued JSON parse/gate), `qwen_empty_deterministic_rescue` (valid Qwen JSON with zero allowed tools rescued deterministically), `qwen_invalid_fallback`, `qwen_error_fallback`, `deterministic_fallback` |
| `cyclone_slm_intent_routing_total` | Counter | `mode` | Authoritative, mutually exclusive turn-level routing provenance: `autonomous_slm`, `deterministic_intent_rescue`, `deterministic_fallback`, `deterministic_gate` |
| `cyclone_slm_json_parse_total` | Counter | `status` | `valid`, `invalid` structured JSON extraction |
| `cyclone_slm_validated_intents_total` | Counter | `tool_name` | Accepted tool names bounded to the 7 tools + `none` |
| `cyclone_slm_tool_executions_total` | Counter | `tool_name`, `status` | Deterministic tool runs (`success` / `error`) |
| `cyclone_slm_fallback_total` | Counter | `reason` | `unconfigured`, `connection_error`, `timeout`, `response_error`, `json_parse_error`, etc. |
| `cyclone_slm_tokens_generated_total` | Counter | `stage` | Incremented **only** when Ollama returns positive integer `eval_count` |
| `cyclone_slm_tokens_per_second` | Histogram | `stage` | Observed **only** when `eval_count > 0` and `eval_duration > 0` |
| `cyclone_slm_model_available` | Gauge | — | `1.0` iff Ollama is reachable and configured Qwen tag is installed |
| `cyclone_slm_runtime_reachable` | Gauge | — | Ollama HTTP reachability |
| `cyclone_slm_info` | Gauge | `model_name`, `quantization`, `status` | `AVAILABLE`, `UNAVAILABLE`, `MODEL_NOT_FOUND`, or `UNKNOWN` |
| `cyclone_slm_fallback_rate` | Gauge | — | Rolling ratio `deterministic_fallback / total_turns` |
| `cyclone_slm_evaluation_status` | Gauge | `benchmark_version`, `status` | Latest offline benchmark status |
| `cyclone_slm_evaluation_accuracy` | Gauge | `metric` | Latest offline accuracy metrics (`intent_accuracy`, `tool_selection_accuracy`, `json_validity_rate`, `ahp_preservation_rate`, etc.) |

**Cardinality & Privacy Safeguard:** Raw user query text, village names, district names, Census PC11 IDs, and SHRIDs are never placed into Prometheus labels, logs, or drift structures.

---

## 3. Ollama Availability Health Check (`src/monitoring/slm_health.py`)

- Probes only lightweight metadata endpoints (`GET /api/version` and `GET /api/tags`, timeout `1.5s`, TTL cache `10s`) — never triggers `/api/generate` or `/api/chat`.
- Distinguishes `AVAILABLE`, `UNAVAILABLE`, `MODEL_NOT_FOUND`, and `UNKNOWN`, capturing digest, quantization (`Q4_K_M`), parameter size, Ollama version, and last successful/failed inference timestamps cleanly without fabricating missing metadata.

---

## 4. Reproducible Benchmark Dataset (`data/benchmarks/slm_benchmark_v1.json`)

- **Version:** `v1.0.0` (`60` curated queries `SLM-001` .. `SLM-060` across `15` test categories).
- Validated by [slm_benchmark.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/evaluation/slm_benchmark.py) against live `DecisionSupportService().ranked_df` (`28` real Coastal Karnataka village / PC11 / district / ambiguity references checked, zero personal/confidential data).
- Categories covered: `community_lookup` (5), `district_comparison` (5), `preparedness_assessment` (6), `intervention_recommendations` (5), `infrastructure_exposure` (5), `vulnerability_archetype` (5), `band_filtering` (5), `ambiguous_request` (4), `missing_arguments` (4), `invalid_arguments` (4), `unsupported_live_weather` (3), `unsupported_live_shelter` (3), `unsupported_live_roads` (2), `out_of_scope` (2), and `malformed_adversarial` (2).

---

## 5. Offline Evaluation Runner, Versioning & W&B Integration

- **Evaluation Runner ([slm_evaluator.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/evaluation/slm_evaluator.py), CLI [run_slm_evaluation.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/run_slm_evaluation.py)):**
  - Captures raw Qwen stage outputs before orchestrator sanity/fallback rules alongside final end-to-end tool routing, argument validation, disambiguation, refusal recall/precision, deterministic AHP preservation checks, mean/median latency, `P95` latency (computed strictly when `N >= 20`), fallback/timeout rates, and completion rate.
  - Explicitly stratifies **Automated Deterministic**, **Automated Heuristic** (numeric token literal matching, non-authoritative), **Human Reviewed** (`PENDING_HUMAN_REVIEW`), and **Unavailable** (`live_cyclone_ground_truth_outcome_check`, `full_semantic_nli_faithfulness_judge`) evaluation tiers.
  - Fails gracefully (`OLLAMA_UNAVAILABLE` or `MODEL_NOT_FOUND`, `completed_cases=0`) without fabricating scores when Ollama or the model is unavailable.
- **Prompt & Config Versioning ([slm_versioning.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/evaluation/slm_versioning.py)):** Hashes `QWEN_SYSTEM_INSTRUCTION`, `SYSTEM_INSTRUCTION`, `SCIENTIFIC_PRECEDENCE_DISCLAIMER`, intent prompt template, and `RefusalGate.DYNAMIC_INDICATORS` into `prompt_bundle_hash` alongside model digest, quantization, Ollama version, benchmark SHA-256, and Git commit so prompt changes create comparable experiment baselines even when model weights are unchanged.
- **W&B Tracking ([slm_wandb.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/tracking/slm_wandb.py)):** Logs config metadata, aggregate numeric metrics, and sanitized JSON/Markdown/metadata artifacts to dedicated W&B project **`cyclone-intel-slm-evaluation`**. Strips individual query/response strings from uploaded artifacts and continues locally if W&B is offline, disabled, or unreachable.

---

## 6. Bounded Usage Drift Monitoring (`src/monitoring/slm_drift.py`)

- Tracks bounded query categories, tool-routing frequencies, query length buckets, fallback rate, JSON failure rate, and invalid-argument/refusal rates with zero raw query retention.
- Applies Jensen-Shannon divergence (threshold `0.15`) only once `N >= 20` turns exist (`INSUFFICIENT_LIVE_SAMPLES` below `20`).
- **Interpretation Policy:** Input category shifts do **not** establish model degradation; alerts recommend human review or running the offline benchmark (`auto_mutation_permitted = False`).

---

## 7. MLOps Backend Endpoints & Website Integration

- **Backend Endpoints ([slm.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/slm.py)):**
  - `GET /api/mlops/slm/overview`
  - `GET /api/mlops/slm/health`
  - `GET /api/mlops/slm/metrics`
  - `GET /api/mlops/slm/evaluations/latest`
  - `GET /api/mlops/slm/evaluations`
  - `GET /api/mlops/slm/evaluations/compare?run_a=...&run_b=...`
  - `GET /api/mlops/slm/evaluations/{run_id}`
  - `POST /api/mlops/slm/evaluations/run` (preset-restricted async trigger with single-flight lock preventing duplicate concurrent evaluations)
  - `GET /api/mlops/slm/evaluations/status` & `/status/{job_id}`
- **Website UI ([SlmMonitoringTab.tsx](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/components/mlops/SlmMonitoringTab.tsx)):** Accessible via `MLOps -> SLM (Qwen 2.5 0.5B)` in [MlopsView.tsx](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/components/mlops/MlopsView.tsx), surfacing LIVE, EXPERIMENT, W&B, and UNAVAILABLE provenance badges, benchmark execution controls, run history, two-run diff comparison, usage drift charts, and governance invariants.

---

## 8. Commands Reference

```bash
# 1. Validate the 60-query benchmark against the canonical 1,879-unit dataset
.venv/bin/python scripts/run_slm_evaluation.py --validate-only

# 2. Run benchmark evaluation and generate local JSON + Markdown reports under reports/slm_evaluation/
.venv/bin/python scripts/run_slm_evaluation.py --wandb-mode offline

# 3. Run benchmark evaluation and sync sanitized experiment metadata & artifacts to W&B
.venv/bin/python scripts/run_slm_evaluation.py --wandb-mode online

# 4. Run SLM unit/API tests (safe offline; does not require live Ollama or W&B)
.venv/bin/pytest tests/test_slm_telemetry.py tests/test_slm_evaluation_and_wandb.py tests/test_slm_mlops_api.py -v

# 5. Run frontend tests & build
cd frontend && npm test && npm run build
```

Then start the FastAPI backend (`uvicorn api.main:app --port 8000`) and React frontend (`npm run dev`), open the `MLOps` navigation item, and select the **`SLM (Qwen 2.5 0.5B)`** tab.

---

## 9. Governance, Privacy & Known Limitations

- **AHP Absolute Precedence:** Neither the tabular Logistic Regression surrogate nor Qwen 2.5 0.5B may modify or downgrade deterministic AHP preparedness scores or priority bands.
- **No Fabricated Live Telemetry:** Real-time weather, shelter occupancy, hospital bed counts, and road closures remain blocked by `RefusalGate`.
- **Automated Evaluation Boundary:** Deterministic metrics prove JSON compliance, tool routing, refusal recall, and numeric AHP retention; qualitative clarity and DDMA operational usefulness still require explicit human review (`PENDING_HUMAN_REVIEW`).
- **Storage & Compute Constraints:** Qwen 2.5 0.5B runs unmodified (`Q4_K_M`, ~397.8 MB) with zero fine-tuning or additional checkpoint downloads.
