"""Dedicated Prometheus Telemetry & Operational Tracking for Local SLM (Qwen 2.5 0.5B).

Logically separate from tabular Logistic Regression classifier monitoring in
`src/monitoring/prometheus_metrics.py`, while registering into the shared
Prometheus default `REGISTRY` so `/metrics` serves both pipelines cleanly.

Strict Cardinality & Privacy Safeguards:
- Bounded label vocabularies only (`stage`, `status`, `outcome`, `tool_name`, `reason`, `category`).
- Never logs or labels raw user query strings, village names, district names, PC11 IDs, or SHRIDs.
- Deterministic fallbacks and refusal-gate responses NEVER count as successful SLM inferences.
- Token throughput is recorded strictly when Ollama supplies real integer `eval_count` and
  positive `eval_duration` values; otherwise omitted rather than fabricated.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import logging
import threading
from typing import Any, Deque, Dict, Iterator, List, Optional, Set

from prometheus_client import Counter, Gauge, Histogram, REGISTRY

logger = logging.getLogger("slm_telemetry")

# ------------------------------------------------------------------------------
# Bounded Label Vocabularies
# ------------------------------------------------------------------------------

ALLOWED_SLM_STAGES: Set[str] = {
    "intent_extraction",
    "evidence_synthesis",
    "chat",
    "generate",
    "other",
}

ALLOWED_PIPELINE_STAGES: Set[str] = {
    "intent_extraction",
    "tool_execution",
    "evidence_preparation",
    "synthesis",
    "total_request",
}

ALLOWED_SLM_INFERENCE_STATUSES: Set[str] = {
    "success",
    "timeout",
    "unavailable",
    "response_error",
    "error",
}

ALLOWED_SLM_OUTCOMES: Set[str] = {
    "completed",
    "deterministic_fallback",
    "refusal_gate",
    "clarification",
    "disambiguation",
    "out_of_scope",
    "error",
}

ALLOWED_INTENT_PARSE_STATUSES: Set[str] = {
    "qwen_valid",
    "qwen_empty_deterministic_rescue",
    "qwen_invalid_fallback",
    "qwen_error_fallback",
    "deterministic_fallback",
}
ALLOWED_ROUTING_MODES: Set[str] = {
    "autonomous_slm",
    "deterministic_intent_rescue",
    "deterministic_fallback",
    "deterministic_gate",
    "other",
}

ALLOWED_JSON_PARSE_STATUSES: Set[str] = {"valid", "invalid"}

ALLOWED_TOOL_NAMES: Set[str] = {
    "lookup_community",
    "analyze_infrastructure_and_exposure",
    "explain_preparedness_assessment",
    "get_intervention_recommendations",
    "compare_districts",
    "filter_and_rank_communities",
    "explain_vulnerability_archetype",
    "none",
    "other",
}

ALLOWED_FALLBACK_REASONS: Set[str] = {
    "unconfigured",
    "connection_error",
    "timeout",
    "response_error",
    "json_parse_error",
    "intent_parse_error",
    "synthesis_error",
    "empty_evidence",
    "other",
}

ALLOWED_AVAILABILITY_STATUSES: Set[str] = {
    "AVAILABLE",
    "UNAVAILABLE",
    "MODEL_NOT_FOUND",
    "UNKNOWN",
}

ALLOWED_QUERY_CATEGORIES: Set[str] = {
    "community_lookup",
    "preparedness_assessment",
    "infrastructure_exposure",
    "intervention_advisory",
    "district_comparison",
    "band_filtering",
    "vulnerability_archetype",
    "live_telemetry_refusal",
    "out_of_scope_or_clarification",
    "ambiguous_or_missing_args",
    "other",
}

ALLOWED_LENGTH_BUCKETS: Set[str] = {"short_le_40", "medium_41_120", "long_gt_120"}

# ------------------------------------------------------------------------------
# ContextVar Stage Binding (prevents mock-signature breakage on OllamaClient)
# ------------------------------------------------------------------------------

_slm_stage_ctx: ContextVar[str] = ContextVar("cyclone_slm_stage", default="generate")


@contextmanager
def slm_stage_context(stage: str) -> Iterator[None]:
    """Bind the active SLM inference stage ('intent_extraction' or 'evidence_synthesis')."""
    token = _slm_stage_ctx.set(sanitize_stage(stage))
    try:
        yield
    finally:
        _slm_stage_ctx.reset(token)


def get_current_slm_stage() -> str:
    """Return the active SLM inference stage in the current async task."""
    return sanitize_stage(_slm_stage_ctx.get())


# ------------------------------------------------------------------------------
# Prometheus Metric Definitions
# ------------------------------------------------------------------------------

SLM_REQUESTS_TOTAL = Counter(
    "cyclone_slm_requests_total",
    "Total assistant chat turns categorized by final resolution outcome",
    ["outcome"],
)

SLM_INFERENCE_REQUESTS_TOTAL = Counter(
    "cyclone_slm_inference_requests_total",
    "Total SLM runtime inference calls partitioned by pipeline stage and status",
    ["stage", "status"],
)

SLM_INFERENCE_DURATION_SECONDS = Histogram(
    "cyclone_slm_inference_duration_seconds",
    "SLM inference execution latency in seconds by pipeline stage",
    ["stage"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0),
)

SLM_PIPELINE_STAGE_DURATION_SECONDS = Histogram(
    "cyclone_assistant_stage_duration_seconds",
    "End-to-end assistant pipeline latency in seconds by bounded execution stage",
    ["stage"],
    buckets=(0.001, 0.005, 0.025, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0),
)

SLM_INTENT_PARSE_TOTAL = Counter(
    "cyclone_slm_intent_parse_total",
    "Structured intent parsing outcomes separating Qwen JSON success from deterministic fallback",
    ["status"],
)

SLM_INTENT_ROUTING_TOTAL = Counter(
    "cyclone_slm_intent_routing_total",
    "Assistant turn routing provenance separating autonomous SLM routing, deterministic rescue, fallback, and gate",
    ["mode"],
)

SLM_JSON_PARSE_TOTAL = Counter(
    "cyclone_slm_json_parse_total",
    "Structured JSON parse validation results for Qwen intent extraction responses",
    ["status"],
)

SLM_VALIDATED_INTENTS_TOTAL = Counter(
    "cyclone_slm_validated_intents_total",
    "Count of validated tool intents accepted after guardrails by bounded tool name",
    ["tool_name"],
)

SLM_TOOL_EXECUTIONS_TOTAL = Counter(
    "cyclone_slm_tool_executions_total",
    "Deterministic assistant tool executions partitioned by bounded tool name and status",
    ["tool_name", "status"],
)

SLM_FALLBACK_TOTAL = Counter(
    "cyclone_slm_fallback_total",
    "Count of deterministic fallback activations partitioned by bounded failure reason",
    ["reason"],
)

SLM_TOKENS_GENERATED_TOTAL = Counter(
    "cyclone_slm_tokens_generated_total",
    "Total generated tokens reported natively by Ollama eval_count (omitted when unmeasured)",
    ["stage"],
)

SLM_TOKENS_PER_SECOND = Histogram(
    "cyclone_slm_tokens_per_second",
    "Measured Ollama generation tokens/sec derived from real eval_count and eval_duration",
    ["stage"],
    buckets=(2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 100.0, 150.0, 250.0),
)

SLM_MODEL_AVAILABLE = Gauge(
    "cyclone_slm_model_available",
    "Configured local SLM availability (1.0 = installed and reachable via Ollama, 0.0 = otherwise)",
)

SLM_RUNTIME_REACHABLE = Gauge(
    "cyclone_slm_runtime_reachable",
    "Ollama daemon HTTP reachability (1.0 = reachable, 0.0 = unreachable)",
)

SLM_INFO = Gauge(
    "cyclone_slm_info",
    "Active SLM runtime metadata with bounded model, quantization, and status labels",
    ["model_name", "quantization", "status"],
)

SLM_FALLBACK_RATE = Gauge(
    "cyclone_slm_fallback_rate",
    "Observed assistant turn deterministic fallback ratio (0.0 to 1.0) since process startup",
)

SLM_EVALUATION_STATUS = Gauge(
    "cyclone_slm_evaluation_status",
    "Latest offline SLM benchmark evaluation run status",
    ["benchmark_version", "status"],
)

SLM_EVALUATION_ACCURACY = Gauge(
    "cyclone_slm_evaluation_accuracy",
    "Aggregate accuracy metrics from the latest offline SLM benchmark run",
    ["metric"],
)

SLM_MODEL_AVAILABLE.set(0.0)
SLM_RUNTIME_REACHABLE.set(0.0)
SLM_FALLBACK_RATE.set(0.0)


# ------------------------------------------------------------------------------
# Label Sanitizers
# ------------------------------------------------------------------------------

def sanitize_stage(stage: Optional[str]) -> str:
    s = str(stage or "other").strip().lower()
    return s if s in ALLOWED_SLM_STAGES else "other"


def sanitize_inference_status(status: Optional[str]) -> str:
    s = str(status or "error").strip().lower()
    return s if s in ALLOWED_SLM_INFERENCE_STATUSES else "error"


def sanitize_outcome(outcome: Optional[str]) -> str:
    s = str(outcome or "error").strip().lower()
    return s if s in ALLOWED_SLM_OUTCOMES else "error"


def sanitize_tool_name(tool_name: Optional[str]) -> str:
    s = str(tool_name or "none").strip().lower()
    return s if s in ALLOWED_TOOL_NAMES else "other"


def sanitize_fallback_reason(reason: Optional[str]) -> str:
    s = str(reason or "other").strip().lower()
    return s if s in ALLOWED_FALLBACK_REASONS else "other"


def sanitize_availability_status(status: Optional[str]) -> str:
    s = str(status or "UNKNOWN").strip().upper()
    return s if s in ALLOWED_AVAILABILITY_STATUSES else "UNKNOWN"


def sanitize_query_category(category: Optional[str]) -> str:
    s = str(category or "other").strip().lower()
    return s if s in ALLOWED_QUERY_CATEGORIES else "other"


def classify_length_bucket(text_len: int) -> str:
    if text_len <= 40:
        return "short_le_40"
    if text_len <= 120:
        return "medium_41_120"
    return "long_gt_120"


# ------------------------------------------------------------------------------
# Thread-Safe Runtime State (Timestamps, Bounded Distributions, No Raw Text)
# ------------------------------------------------------------------------------

_state_lock = threading.Lock()
_runtime_state: Dict[str, Any] = {
    "last_successful_inference_utc": None,
    "last_failed_inference_utc": None,
    "last_failure_reason": None,
    "last_model_identity": "qwen2.5:0.5b-instruct",
    "assistant_turns_total": 0,
    "fallback_turns_total": 0,
    "validated_intents_total": 0,
    "token_samples_observed": 0,
    "last_tokens_per_second": None,
    "recent_events": deque(maxlen=50),  # bounded events, zero raw query text
    "query_category_counts": {},
    "query_length_bucket_counts": {},
    "tool_routing_counts": {},
    "invalid_argument_turns": 0,
    "refusal_turns": 0,
    "json_parse_failures_total": 0,
    "json_parse_attempts_total": 0,
}


def reset_slm_runtime_state() -> None:
    """Reset in-memory timestamps & bounded usage buffers (primarily for isolated tests)."""
    with _state_lock:
        _runtime_state["last_successful_inference_utc"] = None
        _runtime_state["last_failed_inference_utc"] = None
        _runtime_state["last_failure_reason"] = None
        _runtime_state["assistant_turns_total"] = 0
        _runtime_state["fallback_turns_total"] = 0
        _runtime_state["validated_intents_total"] = 0
        _runtime_state["token_samples_observed"] = 0
        _runtime_state["last_tokens_per_second"] = None
        _runtime_state["recent_events"] = deque(maxlen=50)
        _runtime_state["query_category_counts"] = {}
        _runtime_state["query_length_bucket_counts"] = {}
        _runtime_state["tool_routing_counts"] = {}
        _runtime_state["invalid_argument_turns"] = 0
        _runtime_state["refusal_turns"] = 0
        _runtime_state["json_parse_failures_total"] = 0
        _runtime_state["json_parse_attempts_total"] = 0


def infer_bounded_query_category(
    outcome: str,
    tools_executed: List[str],
    qwen_intents: Optional[List[str]] = None,
) -> str:
    """Derive a strictly bounded coarse query category without storing raw query text."""
    safe_out = sanitize_outcome(outcome)
    if safe_out == "refusal_gate":
        return "live_telemetry_refusal"
    if safe_out in ("clarification", "disambiguation"):
        return "ambiguous_or_missing_args"
    if safe_out == "out_of_scope":
        return "out_of_scope_or_clarification"

    ordered = [t for t in (tools_executed or []) if t] or [t for t in (qwen_intents or []) if t]
    for candidate in (
        "compare_districts",
        "filter_and_rank_communities",
        "explain_vulnerability_archetype",
        "analyze_infrastructure_and_exposure",
        "explain_preparedness_assessment",
        "get_intervention_recommendations",
        "lookup_community",
    ):
        if candidate in ordered:
            return {
                "compare_districts": "district_comparison",
                "filter_and_rank_communities": "band_filtering",
                "explain_vulnerability_archetype": "vulnerability_archetype",
                "analyze_infrastructure_and_exposure": "infrastructure_exposure",
                "explain_preparedness_assessment": "preparedness_assessment",
                "get_intervention_recommendations": "intervention_advisory",
                "lookup_community": "community_lookup",
            }[candidate]
    return "other"


# ------------------------------------------------------------------------------
# Telemetry Recording Functions
# ------------------------------------------------------------------------------

def record_slm_inference(
    stage: str,
    status: str,
    duration_seconds: float,
    model_name: Optional[str] = None,
    eval_count: Optional[int] = None,
    eval_duration_ns: Optional[int] = None,
) -> None:
    """Record a single SLM runtime call (intent_extraction, evidence_synthesis, chat, generate)."""
    safe_stage = sanitize_stage(stage)
    safe_status = sanitize_inference_status(status)
    dur = max(0.0, float(duration_seconds))

    SLM_INFERENCE_REQUESTS_TOTAL.labels(stage=safe_stage, status=safe_status).inc()
    SLM_INFERENCE_DURATION_SECONDS.labels(stage=safe_stage).observe(dur)

    now_utc = datetime.now(timezone.utc).isoformat()
    measured_tps: Optional[float] = None
    if (
        safe_status == "success"
        and isinstance(eval_count, int)
        and eval_count > 0
        and isinstance(eval_duration_ns, int)
        and eval_duration_ns > 0
    ):
        measured_tps = round(float(eval_count) / (float(eval_duration_ns) / 1e9), 2)
        SLM_TOKENS_GENERATED_TOTAL.labels(stage=safe_stage).inc(eval_count)
        SLM_TOKENS_PER_SECOND.labels(stage=safe_stage).observe(measured_tps)

    with _state_lock:
        if model_name:
            _runtime_state["last_model_identity"] = str(model_name)[:80]
        if safe_status == "success":
            _runtime_state["last_successful_inference_utc"] = now_utc
            if measured_tps is not None:
                _runtime_state["token_samples_observed"] += 1
                _runtime_state["last_tokens_per_second"] = measured_tps
        else:
            _runtime_state["last_failed_inference_utc"] = now_utc
            _runtime_state["last_failure_reason"] = safe_status

        events: Deque[Dict[str, Any]] = _runtime_state["recent_events"]
        events.append(
            {
                "timestamp_utc": now_utc,
                "stage": safe_stage,
                "status": safe_status,
                "latency_ms": round(dur * 1000.0, 2),
                "tokens_per_sec": measured_tps,
            }
        )


def record_pipeline_stage_latencies(stage_latencies_ms: Dict[str, float]) -> None:
    """Observe per-stage assistant pipeline latencies cleanly without affecting SLM inference counters."""
    stage_alias = {
        "intent_extraction_ms": "intent_extraction",
        "tool_execution_ms": "tool_execution",
        "evidence_preparation_ms": "evidence_preparation",
        "synthesis_ms": "synthesis",
        "total_ms": "total_request",
    }
    for key, ms_val in (stage_latencies_ms or {}).items():
        bound_stage = stage_alias.get(key, key if key in ALLOWED_PIPELINE_STAGES else None)
        if bound_stage is None or not isinstance(ms_val, (int, float)):
            continue
        SLM_PIPELINE_STAGE_DURATION_SECONDS.labels(stage=bound_stage).observe(max(0.0, float(ms_val) / 1000.0))


def record_json_parse_result(valid: bool) -> None:
    """Record structured JSON parsing validity for Qwen intent extraction output."""
    status = "valid" if valid else "invalid"
    SLM_JSON_PARSE_TOTAL.labels(status=status).inc()
    with _state_lock:
        _runtime_state["json_parse_attempts_total"] += 1
        if not valid:
            _runtime_state["json_parse_failures_total"] += 1


def record_intent_parse_outcome(status: str, validated_tools: Optional[List[str]] = None) -> None:
    """Record Stage-1/Stage-2 intent parse outcome (parse-stage status, not end-to-end routing autonomy).

    `qwen_valid` means Qwen emitted schema-valid JSON without triggering empty-intent rescue or fallback;
    downstream validation/disambiguation gates or synthesis fallback may still govern turn-level routing
    in `cyclone_slm_intent_routing_total{mode=...}`.
    """
    safe = status if status in ALLOWED_INTENT_PARSE_STATUSES else "qwen_error_fallback"
    SLM_INTENT_PARSE_TOTAL.labels(status=safe).inc()
    tools = validated_tools or []
    with _state_lock:
        if tools:
            _runtime_state["validated_intents_total"] += len(tools)
            for t in tools:
                SLM_VALIDATED_INTENTS_TOTAL.labels(tool_name=sanitize_tool_name(t)).inc()
        else:
            SLM_VALIDATED_INTENTS_TOTAL.labels(tool_name="none").inc()


def record_intent_routing_mode(mode: str) -> None:
    """Record explicit assistant routing provenance without mixing rescue with autonomous SLM success."""
    safe_mode = str(mode or "other").strip().lower()
    if safe_mode not in ALLOWED_ROUTING_MODES:
        safe_mode = "other"
    SLM_INTENT_ROUTING_TOTAL.labels(mode=safe_mode).inc()


def record_tool_execution(tool_name: str, success: bool) -> None:
    """Record deterministic tool execution cleanly with bounded tool name."""
    safe_tool = sanitize_tool_name(tool_name)
    SLM_TOOL_EXECUTIONS_TOTAL.labels(
        tool_name=safe_tool,
        status="success" if success else "error",
    ).inc()
    with _state_lock:
        routing = _runtime_state["tool_routing_counts"]
        routing[safe_tool] = routing.get(safe_tool, 0) + 1


def record_fallback_activation(reason: str) -> None:
    """Record deterministic fallback activation with bounded failure reason."""
    safe_reason = sanitize_fallback_reason(reason)
    SLM_FALLBACK_TOTAL.labels(reason=safe_reason).inc()


def record_assistant_turn(
    outcome: str,
    query_length: int,
    tools_executed: List[str],
    qwen_intents: Optional[List[str]] = None,
    invalid_argument: bool = False,
) -> None:
    """Record aggregate turn outcome and privacy-preserving usage signals."""
    safe_outcome = sanitize_outcome(outcome)
    SLM_REQUESTS_TOTAL.labels(outcome=safe_outcome).inc()

    category = infer_bounded_query_category(safe_outcome, tools_executed, qwen_intents)
    len_bucket = classify_length_bucket(int(query_length))

    with _state_lock:
        _runtime_state["assistant_turns_total"] += 1
        if safe_outcome == "deterministic_fallback":
            _runtime_state["fallback_turns_total"] += 1
        if safe_outcome == "refusal_gate":
            _runtime_state["refusal_turns"] += 1
        if invalid_argument:
            _runtime_state["invalid_argument_turns"] += 1

        total = _runtime_state["assistant_turns_total"]
        fb = _runtime_state["fallback_turns_total"]
        SLM_FALLBACK_RATE.set(round(fb / total, 6) if total > 0 else 0.0)

        cats = _runtime_state["query_category_counts"]
        cats[category] = cats.get(category, 0) + 1

        lb = _runtime_state["query_length_bucket_counts"]
        lb[len_bucket] = lb.get(len_bucket, 0) + 1

        if not tools_executed:
            routing = _runtime_state["tool_routing_counts"]
            routing["none"] = routing.get("none", 0) + 1


def set_slm_availability_gauges(
    reachable: bool,
    model_available: bool,
    status: str,
    model_name: str = "qwen2.5:0.5b-instruct",
    quantization: str = "unknown",
) -> None:
    """Update Prometheus availability gauges for the configured SLM runtime."""
    safe_status = sanitize_availability_status(status)
    safe_model = str(model_name or "unknown").strip()[:64] or "unknown"
    safe_quant = str(quantization or "unknown").strip()[:32] or "unknown"

    SLM_RUNTIME_REACHABLE.set(1.0 if reachable else 0.0)
    SLM_MODEL_AVAILABLE.set(1.0 if model_available else 0.0)

    for candidate_status in ALLOWED_AVAILABILITY_STATUSES:
        SLM_INFO.labels(
            model_name=safe_model,
            quantization=safe_quant,
            status=candidate_status,
        ).set(1.0 if candidate_status == safe_status else 0.0)


def set_slm_evaluation_gauges(
    benchmark_version: str,
    status: str,
    metrics: Dict[str, Optional[float]],
) -> None:
    """Update Prometheus gauges reflecting latest offline benchmark run state."""
    safe_ver = str(benchmark_version or "v1.0.0")[:32]
    safe_st = str(status or "UNKNOWN")[:32]
    SLM_EVALUATION_STATUS.labels(benchmark_version=safe_ver, status=safe_st).set(1.0)
    for k in (
        "intent_accuracy",
        "tool_selection_accuracy",
        "argument_extraction_accuracy",
        "json_validity_rate",
        "ahp_preservation_rate",
        "refusal_recall",
        "completion_rate",
    ):
        val = metrics.get(k)
        if val is not None:
            SLM_EVALUATION_ACCURACY.labels(metric=k).set(float(val))


# ------------------------------------------------------------------------------
# Live Prometheus Snapshot Extractor
# ------------------------------------------------------------------------------

def get_slm_prometheus_snapshot() -> Dict[str, Any]:
    """Read live SLM counters/histograms/gauges from default Prometheus REGISTRY without mutation."""
    outcomes: Dict[str, int] = {}
    inf_by_stage: Dict[str, Dict[str, int]] = {}
    lat_count_by_stage: Dict[str, float] = {}
    lat_sum_by_stage: Dict[str, float] = {}
    pipe_count_by_stage: Dict[str, float] = {}
    pipe_sum_by_stage: Dict[str, float] = {}
    intent_parse_counts: Dict[str, int] = {}
    routing_mode_counts: Dict[str, int] = {}
    json_parse_counts: Dict[str, int] = {}
    tool_exec_counts: Dict[str, Dict[str, int]] = {}
    validated_intents: Dict[str, int] = {}
    fallback_reasons: Dict[str, int] = {}
    tokens_generated: Dict[str, int] = {}

    model_available = False
    runtime_reachable = False
    fallback_rate_gauge = 0.0

    for family in REGISTRY.collect():
        for sample in family.samples:
            sname = sample.name
            labels = sample.labels
            val = float(sample.value)

            if sname == "cyclone_slm_requests_total":
                out = labels.get("outcome", "other")
                outcomes[out] = outcomes.get(out, 0) + int(val)
            elif sname == "cyclone_slm_inference_requests_total":
                stg = labels.get("stage", "other")
                st = labels.get("status", "error")
                bucket = inf_by_stage.setdefault(stg, {"success": 0, "failed": 0, "timeout": 0, "unavailable": 0})
                if st == "success":
                    bucket["success"] += int(val)
                else:
                    bucket["failed"] += int(val)
                    if st == "timeout":
                        bucket["timeout"] += int(val)
                    elif st == "unavailable":
                        bucket["unavailable"] += int(val)
            elif sname == "cyclone_slm_inference_duration_seconds_count":
                stg = labels.get("stage", "other")
                lat_count_by_stage[stg] = lat_count_by_stage.get(stg, 0.0) + val
            elif sname == "cyclone_slm_inference_duration_seconds_sum":
                stg = labels.get("stage", "other")
                lat_sum_by_stage[stg] = lat_sum_by_stage.get(stg, 0.0) + val
            elif sname == "cyclone_assistant_stage_duration_seconds_count":
                stg = labels.get("stage", "other")
                pipe_count_by_stage[stg] = pipe_count_by_stage.get(stg, 0.0) + val
            elif sname == "cyclone_assistant_stage_duration_seconds_sum":
                stg = labels.get("stage", "other")
                pipe_sum_by_stage[stg] = pipe_sum_by_stage.get(stg, 0.0) + val
            elif sname == "cyclone_slm_intent_parse_total":
                st = labels.get("status", "other")
                intent_parse_counts[st] = intent_parse_counts.get(st, 0) + int(val)
            elif sname == "cyclone_slm_intent_routing_total":
                rm = labels.get("mode", "other")
                routing_mode_counts[rm] = routing_mode_counts.get(rm, 0) + int(val)
            elif sname == "cyclone_slm_json_parse_total":
                st = labels.get("status", "valid")
                json_parse_counts[st] = json_parse_counts.get(st, 0) + int(val)
            elif sname == "cyclone_slm_tool_executions_total":
                tn = labels.get("tool_name", "other")
                st = labels.get("status", "success")
                tb = tool_exec_counts.setdefault(tn, {"success": 0, "error": 0})
                tb[st] = tb.get(st, 0) + int(val)
            elif sname == "cyclone_slm_validated_intents_total":
                tn = labels.get("tool_name", "none")
                validated_intents[tn] = validated_intents.get(tn, 0) + int(val)
            elif sname == "cyclone_slm_fallback_total":
                r = labels.get("reason", "other")
                fallback_reasons[r] = fallback_reasons.get(r, 0) + int(val)
            elif sname == "cyclone_slm_tokens_generated_total":
                stg = labels.get("stage", "other")
                tokens_generated[stg] = tokens_generated.get(stg, 0) + int(val)
            elif sname == "cyclone_slm_model_available":
                model_available = val >= 1.0
            elif sname == "cyclone_slm_runtime_reachable":
                runtime_reachable = val >= 1.0
            elif sname == "cyclone_slm_fallback_rate":
                fallback_rate_gauge = val

    total_inf_success = sum(b["success"] for b in inf_by_stage.values())
    total_inf_failed = sum(b["failed"] for b in inf_by_stage.values())
    total_inf_timeout = sum(b["timeout"] for b in inf_by_stage.values())
    total_inf_unavail = sum(b["unavailable"] for b in inf_by_stage.values())
    total_inf = total_inf_success + total_inf_failed

    total_lat_cnt = sum(lat_count_by_stage.values())
    total_lat_sum = sum(lat_sum_by_stage.values())
    avg_lat_by_stage = {
        stg: round((lat_sum_by_stage[stg] / cnt) * 1000.0, 2) if cnt > 0 else None
        for stg, cnt in lat_count_by_stage.items()
    }

    total_turns = sum(outcomes.values())
    fb_turns = outcomes.get("deterministic_fallback", 0)
    json_total = json_parse_counts.get("valid", 0) + json_parse_counts.get("invalid", 0)

    with _state_lock:
        rt_copy = {
            "last_successful_inference_utc": _runtime_state["last_successful_inference_utc"],
            "last_failed_inference_utc": _runtime_state["last_failed_inference_utc"],
            "last_failure_reason": _runtime_state["last_failure_reason"],
            "last_model_identity": _runtime_state["last_model_identity"],
            "validated_intents_total": _runtime_state["validated_intents_total"],
            "token_samples_observed": _runtime_state["token_samples_observed"],
            "last_tokens_per_second": _runtime_state["last_tokens_per_second"],
            "recent_events": list(_runtime_state["recent_events"])[-15:],
            "query_category_counts": dict(_runtime_state["query_category_counts"]),
            "query_length_bucket_counts": dict(_runtime_state["query_length_bucket_counts"]),
            "tool_routing_counts": dict(_runtime_state["tool_routing_counts"]),
            "invalid_argument_turns": _runtime_state["invalid_argument_turns"],
            "refusal_turns": _runtime_state["refusal_turns"],
        }

    return {
        "source": "in_process_prometheus_slm_registry",
        "model_available_gauge": model_available,
        "runtime_reachable_gauge": runtime_reachable,
        "assistant_requests": {
            "total": total_turns,
            "outcomes": outcomes,
            "deterministic_fallback_count": fb_turns,
            "fallback_rate": round(fb_turns / total_turns, 4) if total_turns > 0 else round(fallback_rate_gauge, 4),
        },
        "slm_inference": {
            "requests_total": total_inf,
            "success_count": total_inf_success,
            "failed_count": total_inf_failed,
            "timeout_count": total_inf_timeout,
            "unavailable_count": total_inf_unavail,
            "avg_latency_ms": round((total_lat_sum / total_lat_cnt) * 1000.0, 2) if total_lat_cnt > 0 else None,
            "by_stage": {
                stg: {
                    **counts,
                    "avg_latency_ms": avg_lat_by_stage.get(stg),
                }
                for stg, counts in inf_by_stage.items()
            },
            "tokens_generated_total": sum(tokens_generated.values()) if tokens_generated else None,
            "last_tokens_per_second": rt_copy["last_tokens_per_second"] if rt_copy["token_samples_observed"] > 0 else None,
            "tokens_measured": rt_copy["token_samples_observed"] > 0,
        },
        "parsing_and_routing": {
            "intent_parse": intent_parse_counts,
            "routing_modes": routing_mode_counts,
            "json_parse": json_parse_counts,
            "json_valid_rate": round(json_parse_counts.get("valid", 0) / json_total, 4) if json_total > 0 else None,
            "validated_intents_total": rt_copy["validated_intents_total"],
            "validated_intents_by_tool": validated_intents,
            "tool_executions": tool_exec_counts,
            "fallback_reasons": fallback_reasons,
        },
        "runtime_state": rt_copy,
        "pipeline_stage_latencies_ms": {
            stg: {
                "count": int(pipe_count_by_stage.get(stg, 0)),
                "avg_latency_ms": round((pipe_sum_by_stage[stg] / pipe_count_by_stage[stg]) * 1000.0, 2),
            }
            for stg in sorted(pipe_count_by_stage.keys())
            if pipe_count_by_stage[stg] > 0
        },
        "has_live_traffic": total_turns > 0 or total_inf > 0,
    }
