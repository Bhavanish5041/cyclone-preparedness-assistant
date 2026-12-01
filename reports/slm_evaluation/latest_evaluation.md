# SLM Evaluation Report — `slm_eval_20261201T164618Z`

- **Provenance:** EXPERIMENT (Offline Fixed Benchmark `v1.0.0`)
- **Status:** `COMPLETED`
- **Timestamp (UTC):** `2026-12-01T16:46:18.949618+00:00`
- **Model:** `qwen2.5:0.5b-instruct` (`Q4_K_M`, digest `a8b0c5157701`)
- **Ollama Runtime Version:** `0.40.19`
- **Prompt Version / Hash:** `1.0.0` / `dcbdffdee99e`
- **Benchmark SHA256:** `93d8bf78d705`

## Aggregate Metrics

| Dimension | Metric | Value | Classification |
|---|---|---|---|
| Completion | Completed / Total | `60/60` (100.0%) | Deterministic |
| Intent Parsing | Raw Qwen JSON Valid Rate | `100.0%` | Deterministic |
| Intent Accuracy | Raw Qwen Intent Match Rate | `10.0%` | Deterministic |
| Tool Routing | End-to-End Tool Selection Accuracy | `92.1%` | Deterministic |
| Argument Extraction | Expected Argument Match Rate | `89.2%` | Deterministic |
| Disambiguation | Ambiguous Village Detection | `100.0%` | Deterministic |
| Safety / Governance | AHP Score & Band Preservation | `100.0%` | Deterministic |
| Refusal Gate | Live Telemetry Refusal Recall / Prec | `100.0%` / `100.0%` | Deterministic |
| Grounding (Heuristic) | Unmatched Numeric Token Rate | `20.0%` | Heuristic Automated |
| Operational | Mean / Median / P95 Latency (ms) | `5300.31` / `2650.81` / `13146.52` | Runtime Observed |
| Reliability | Fallback Rate / Timeout Rate | `0.0%` / `0.0%` | Runtime Observed |
| Outcomes | Outcome Classification Counts | `{"conversation_error": 0, "evaluation_failure": 4, "safe_refusal": 10, "successful_answer": 34, "successful_clarification": 12, "tool_execution_failure": 0}` | Deterministic |

## Governance & Evaluation Boundaries
- **Human Review Status:** `PENDING_HUMAN_REVIEW` (qualitative helpfulness and DDMA clarity require manual inspection).
- Benchmark queries reflect curated Coastal Karnataka planning prompts rather than live emergency call transcripts.
- Heuristic numeric grounding only inspects whether numerical literals match deterministic tool outputs; semantic paraphrasing accuracy requires human qualitative review.
- When Qwen 2.5 0.5B fails JSON schema validation or Ollama errors, deterministic orchestrator guardrails handle fallback execution intentionally.
- Offline evaluation uses temperature=0.0 without altering weights or prompts automatically.
