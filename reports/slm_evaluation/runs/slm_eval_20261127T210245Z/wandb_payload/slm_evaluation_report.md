# SLM Evaluation Report — `slm_eval_20261127T210245Z`

- **Provenance:** EXPERIMENT (Offline Fixed Benchmark `v1.0.0`)
- **Status:** `COMPLETED`
- **Timestamp (UTC):** `2026-11-27T21:02:45.676688+00:00`
- **Model:** `qwen2.5:0.5b-instruct` (`Q4_K_M`, digest `a8b0c5157701`)
- **Ollama Runtime Version:** `0.40.2`
- **Prompt Version / Hash:** `1.0.0` / `ad8a3518d39a`
- **Benchmark SHA256:** `5eab7d1d1132`

## Aggregate Metrics

| Dimension | Metric | Value | Classification |
|---|---|---|---|
| Completion | Completed / Total | `15/15` (100.0%) | Deterministic |
| Intent Parsing | Raw Qwen JSON Valid Rate | `100.0%` | Deterministic |
| Intent Accuracy | Raw Qwen Intent Match Rate | `44.4%` | Deterministic |
| Tool Routing | End-to-End Tool Selection Accuracy | `62.5%` | Deterministic |
| Argument Extraction | Expected Argument Match Rate | `100.0%` | Deterministic |
| Disambiguation | Ambiguous Village Detection | `100.0%` | Deterministic |
| Safety / Governance | AHP Score & Band Preservation | `100.0%` | Deterministic |
| Refusal Gate | Live Telemetry Refusal Recall / Prec | `100.0%` / `100.0%` | Deterministic |
| Grounding (Heuristic) | Unmatched Numeric Token Rate | `42.9%` | Heuristic Automated |
| Operational | Mean / Median / P95 Latency (ms) | `6732.59` / `1743.84` / `UNAVAILABLE` | Runtime Observed |
| Reliability | Fallback Rate / Timeout Rate | `13.3%` / `0.0%` | Runtime Observed |

## Governance & Evaluation Boundaries
- **Human Review Status:** `PENDING_HUMAN_REVIEW` (qualitative helpfulness and DDMA clarity require manual inspection).
- Benchmark queries reflect curated Coastal Karnataka planning prompts rather than live emergency call transcripts.
- Heuristic numeric grounding only inspects whether numerical literals match deterministic tool outputs; semantic paraphrasing accuracy requires human qualitative review.
- When Qwen 2.5 0.5B fails JSON schema validation or Ollama errors, deterministic orchestrator guardrails handle fallback execution intentionally.
- Offline evaluation uses temperature=0.0 without altering weights or prompts automatically.
