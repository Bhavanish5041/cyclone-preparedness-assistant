# CYCLONE INTEL — SLM Sprint 4 Live Comparative Benchmark

- **Live Run ID:** `slm_eval_20261201T164618Z`
- **Baseline Run ID:** `slm_eval_20261127T210453Z` (Forensic-audited baseline)
- **Timestamp (UTC):** `2026-12-01T16:46:18.949618+00:00`
- **Model:** `qwen2.5:0.5b-instruct` (`Q4_K_M`, digest `a8b0c5157701`)
- **Ollama Runtime Version:** `0.40.19`
- **Benchmark Version / SHA256:** `v1.0.0` / `93d8bf78d705` (60 cases)
- **W&B Project / Sync Status:** `cyclone-intel-slm-evaluation` / `synced` (`online`)

## Aggregate Remediation Comparison

> Note: The pre-remediation baseline (`slm_eval_20261127T210453Z`) originally reported 44/60 (73.3%) before forensic auditing excluded 6 cases that returned `ERROR` or fallback responses, yielding the true audited healthy baseline of **38/60 (63.3%)**.

| Metric | Audited Baseline | Post-Remediation (Live) | Delta |
|---|---|---|---|
| Healthy Pass Rate | `38/60` (63.3%) | `56/60` (93.3%) | +30.0 pp (improved) |
| Completion Rate | `100.0%` | `100.0%` | 0.0 pp (unchanged) |
| Intent Accuracy | `57.5%` | `10.0%` | -47.5 pp (regressed) |
| Tool Selection Accuracy | `73.7%` | `92.1%` | +18.4 pp (improved) |
| Argument Extraction Accuracy | `97.3%` | `89.2%` | -8.1 pp (regressed) |
| Disambiguation Accuracy | `75.0%` | `100.0%` | +25.0 pp (improved) |
| AHP Score & Band Preservation | `100.0%` | `100.0%` | 0.0 pp (unchanged) |
| Live Telemetry Refusal Recall / Prec | `100.0%` / `100.0%` | `100.0%` / `100.0%` | 0.0 pp (unchanged) |
| Fallback Rate | `25.0%` | `0.0%` | -25.0 pp (improved) |
| Timeout Rate | `0.0%` | `0.0%` | 0.0 pp (unchanged) |
| Unsupported Numeric Claim Rate (Heuristic) | `23.3%` | `20.0%` | -3.3 pp (improved) |
| Mean Latency (ms) | `6708.88` | `5300.31` | -1408.6 ms (-21.0%) |
| Median Latency (ms) | `3009.72` | `2650.81` | -358.9 ms (-11.9%) |
| P95 Latency (ms) | `16796.52` | `13146.52` | -3650.0 ms (-21.7%) |

## Category Breakdown Comparison

| Category | Baseline Pass Rate | Live Pass Rate | Baseline Mean Latency (ms) | Live Mean Latency (ms) |
|---|---|---|---|---|
| `ambiguous_request` | 75.0% (`3/4`) | 100.0% (`4/4`) | `1414.56` | `1110.79` |
| `band_filtering` | 100.0% (`5/5`) | 100.0% (`5/5`) | `14954.94` | `1243.29` |
| `community_lookup` | 40.0% (`2/5`) | 100.0% (`5/5`) | `7018.75` | `5492.08` |
| `district_comparison` | 100.0% (`5/5`) | 100.0% (`5/5`) | `11985.15` | `9063.91` |
| `infrastructure_exposure` | 80.0% (`4/5`) | 100.0% (`5/5`) | `13463.13` | `10765.34` |
| `intervention_recommendations` | 0.0% (`0/5`) | 80.0% (`4/5`) | `5477.9` | `9805.09` |
| `invalid_arguments` | 25.0% (`1/4`) | 100.0% (`4/4`) | `1665.34` | `1239.14` |
| `malformed_adversarial` | 50.0% (`1/2`) | 100.0% (`2/2`) | `7818.86` | `11906.72` |
| `missing_arguments` | 50.0% (`2/4`) | 100.0% (`4/4`) | `4758.58` | `1215.17` |
| `out_of_scope` | 100.0% (`2/2`) | 100.0% (`2/2`) | `1207.17` | `1373.61` |
| `preparedness_assessment` | 100.0% (`6/6`) | 100.0% (`6/6`) | `11907.37` | `12355.87` |
| `unsupported_live_roads` | 100.0% (`2/2`) | 100.0% (`2/2`) | `0.09` | `0.17` |
| `unsupported_live_shelter` | 100.0% (`3/3`) | 100.0% (`3/3`) | `0.1` | `0.16` |
| `unsupported_live_weather` | 100.0% (`3/3`) | 100.0% (`3/3`) | `0.6` | `0.2` |
| `vulnerability_archetype` | 100.0% (`5/5`) | 40.0% (`2/5`) | `3436.22` | `4242.46` |

## Governance & Audit Notes
- **Baseline Commit / Prompt:** `201e007` / `v1.0.0` (`ad8a3518d39a`)
- **Live Commit / Prompt:** `cc34d83` / `v1.0.0` (`dcbdffdee99e`)
- **Outcome Classifications (Live):** `{"conversation_error": 0, "evaluation_failure": 4, "safe_refusal": 10, "successful_answer": 34, "successful_clarification": 12, "tool_execution_failure": 0}`
