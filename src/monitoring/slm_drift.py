"""Lightweight Bounded Usage Drift & Change Monitoring for Local SLM.

Monitors aggregate bounded query category, tool-routing, length-bucket, fallback,
parsing failure, and refusal distributions against benchmark/baseline priors.

Guarantees:
- Never stores or compares raw user query text or village/district identifiers.
- Strictly separates input usage drift, operational degradation, evaluation quality drop,
  and invalid-argument data-quality issues.
- Requires minimum sample threshold (N >= 20) before raising statistical drift alerts.
- Drift signals recommend investigation & benchmark evaluation ONLY — zero automatic model/prompt edits.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

from src.evaluation.slm_benchmark import load_slm_benchmark
from src.evaluation.slm_versioning import DEFAULT_BENCHMARK_PATH
from src.monitoring.slm_telemetry import ALLOWED_QUERY_CATEGORIES, ALLOWED_TOOL_NAMES, get_slm_prometheus_snapshot

MIN_DRIFT_SAMPLES = 20
JS_DRIFT_THRESHOLD = 0.15
FALLBACK_ALERT_THRESHOLD = 0.25
JSON_FAILURE_ALERT_THRESHOLD = 0.20


def _normalize_dist(counts: Dict[str, int], keys: list[str]) -> Dict[str, float]:
    total = sum(max(0, int(counts.get(k, 0))) for k in keys)
    if total <= 0:
        return {k: 0.0 for k in keys}
    return {k: counts.get(k, 0) / float(total) for k in keys}


def _js_divergence(p: Dict[str, float], q: Dict[str, float], keys: list[str]) -> float:
    """Symmetric Jensen-Shannon divergence (base-2, bounded cleanly in [0.0, 1.0])."""
    eps = 1e-12
    js = 0.0
    for k in keys:
        pi = p.get(k, 0.0)
        qi = q.get(k, 0.0)
        mi = 0.5 * (pi + qi)
        if pi > eps and mi > eps:
            js += 0.5 * pi * math.log2(pi / mi)
        if qi > eps and mi > eps:
            js += 0.5 * qi * math.log2(qi / mi)
    return round(max(0.0, min(1.0, js)), 4)


def _reference_distributions(benchmark_path: Optional[Path] = None) -> Dict[str, Dict[str, float]]:
    """Derive reference category and tool-routing distributions from versioned benchmark metadata."""
    try:
        bench = load_slm_benchmark(benchmark_path=benchmark_path or DEFAULT_BENCHMARK_PATH)
        cat_counts: Dict[str, int] = {}
        tool_counts: Dict[str, int] = {}
        cat_map = {
            "community_lookup": "community_lookup",
            "preparedness_assessment": "preparedness_assessment",
            "infrastructure_exposure": "infrastructure_exposure",
            "intervention_recommendations": "intervention_advisory",
            "district_comparison": "district_comparison",
            "band_filtering": "band_filtering",
            "vulnerability_archetype": "vulnerability_archetype",
            "unsupported_live_weather": "live_telemetry_refusal",
            "unsupported_live_shelter": "live_telemetry_refusal",
            "unsupported_live_roads": "live_telemetry_refusal",
            "out_of_scope": "out_of_scope_or_clarification",
            "ambiguous_request": "ambiguous_or_missing_args",
            "missing_arguments": "ambiguous_or_missing_args",
            "invalid_arguments": "other",
            "malformed_adversarial": "preparedness_assessment",
        }
        for c in bench.get("cases", []):
            mapped_cat = cat_map.get(str(c.get("category")), "other")
            cat_counts[mapped_cat] = cat_counts.get(mapped_cat, 0) + 1
            tools = c.get("expected_tools") or ["none"]
            for t in tools:
                tool_counts[str(t)] = tool_counts.get(str(t), 0) + 1
        return {
            "categories": _normalize_dist(cat_counts, sorted(ALLOWED_QUERY_CATEGORIES)),
            "tools": _normalize_dist(tool_counts, sorted(ALLOWED_TOOL_NAMES)),
        }
    except Exception:
        return {"categories": {}, "tools": {}}


def compute_slm_usage_drift_snapshot(
    telemetry_snapshot: Optional[Dict[str, Any]] = None,
    latest_eval_report: Optional[Dict[str, Any]] = None,
    benchmark_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute bounded usage drift and separate operational/evaluation/data-quality diagnostics."""
    snap = telemetry_snapshot or get_slm_prometheus_snapshot()
    rt = snap.get("runtime_state", {})
    req = snap.get("assistant_requests", {})
    inf = snap.get("slm_inference", {})
    parsing = snap.get("parsing_and_routing", {})

    total_turns = int(req.get("total", 0))
    cat_counts: Dict[str, int] = dict(rt.get("query_category_counts") or {})
    tool_counts: Dict[str, int] = dict(rt.get("tool_routing_counts") or {})
    length_counts: Dict[str, int] = dict(rt.get("query_length_bucket_counts") or {})

    ref = _reference_distributions(benchmark_path)
    cat_keys = sorted(ALLOWED_QUERY_CATEGORIES)
    tool_keys = sorted(ALLOWED_TOOL_NAMES)

    js_cat = None
    js_tool = None
    input_drift_status = "INSUFFICIENT_LIVE_SAMPLES"
    input_drift_detected = False

    if total_turns >= MIN_DRIFT_SAMPLES and ref["categories"]:
        live_cat_dist = _normalize_dist(cat_counts, cat_keys)
        live_tool_dist = _normalize_dist(tool_counts, tool_keys)
        js_cat = _js_divergence(live_cat_dist, ref["categories"], cat_keys)
        js_tool = _js_divergence(live_tool_dist, ref["tools"], tool_keys)
        input_drift_detected = bool((js_cat >= JS_DRIFT_THRESHOLD) or (js_tool >= JS_DRIFT_THRESHOLD))
        input_drift_status = "DRIFT_DETECTED" if input_drift_detected else "STABLE"

    fallback_rate = float(req.get("fallback_rate") or 0.0) if total_turns > 0 else None
    json_valid_rate = parsing.get("json_valid_rate")
    json_failure_rate = round(1.0 - float(json_valid_rate), 4) if json_valid_rate is not None else None
    inf_total = int(inf.get("requests_total", 0))
    inf_failed_rate = round(int(inf.get("failed_count", 0)) / inf_total, 4) if inf_total > 0 else None
    refusal_rate = round(int(rt.get("refusal_turns", 0)) / total_turns, 4) if total_turns > 0 else None
    invalid_arg_rate = round(int(rt.get("invalid_argument_turns", 0)) / total_turns, 4) if total_turns > 0 else None

    operational_alerts = []
    if fallback_rate is not None and total_turns >= 5 and fallback_rate >= FALLBACK_ALERT_THRESHOLD:
        operational_alerts.append(
            f"Deterministic fallback rate ({fallback_rate * 100:.1f}%) exceeds alert threshold ({FALLBACK_ALERT_THRESHOLD * 100:.0f}%)."
        )
    if json_failure_rate is not None and json_failure_rate >= JSON_FAILURE_ALERT_THRESHOLD:
        operational_alerts.append(
            f"Structured JSON intent parse failure rate ({json_failure_rate * 100:.1f}%) exceeds threshold ({JSON_FAILURE_ALERT_THRESHOLD * 100:.0f}%)."
        )

    eval_quality_degradation = False
    if latest_eval_report and isinstance(latest_eval_report.get("aggregate_metrics"), dict):
        em = latest_eval_report["aggregate_metrics"]
        ahp_p = em.get("ahp_preservation_rate")
        tool_acc = em.get("tool_selection_accuracy")
        if (ahp_p is not None and ahp_p < 1.0) or (tool_acc is not None and tool_acc < 0.75):
            eval_quality_degradation = True

    recommendation = "NO_ACTION"
    if operational_alerts:
        recommendation = "INVESTIGATE_RUNTIME_AND_RUN_BENCHMARK"
    elif input_drift_detected:
        recommendation = "INVESTIGATE_USAGE_SHIFT_AND_CONSIDER_BENCHMARK"
    elif eval_quality_degradation:
        recommendation = "HUMAN_REVIEW_EVALUATION_REGRESSION"

    return {
        "provenance": "LIVE",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "minimum_sample_threshold": MIN_DRIFT_SAMPLES,
        "observed_turns": total_turns,
        "privacy_guarantee": "Aggregates bounded category/tool counters only; zero raw query text retained.",
        "signal_separation": {
            "input_distribution_drift": {
                "status": input_drift_status,
                "drift_detected": input_drift_detected,
                "category_js_divergence": js_cat,
                "tool_routing_js_divergence": js_tool,
                "js_threshold": JS_DRIFT_THRESHOLD,
                "note": "Input distribution shifts never automatically prove model quality degradation.",
            },
            "operational_degradation": {
                "status": "ALERT" if operational_alerts else ("NOMINAL" if total_turns > 0 else "NO_TRAFFIC"),
                "fallback_rate": fallback_rate,
                "json_parse_failure_rate": json_failure_rate,
                "inference_failure_rate": inf_failed_rate,
                "alerts": operational_alerts,
            },
            "evaluation_quality_degradation": {
                "status": "ALERT" if eval_quality_degradation else ("NOMINAL" if latest_eval_report else "UNAVAILABLE"),
                "based_on_run_id": latest_eval_report.get("run_id") if latest_eval_report else None,
            },
            "data_quality_issues": {
                "invalid_argument_rate": invalid_arg_rate,
                "unsupported_refusal_rate": refusal_rate,
            },
        },
        "distributions": {
            "query_categories": cat_counts,
            "tool_routing": tool_counts,
            "query_length_buckets": length_counts,
        },
        "recommendation": recommendation,
        "auto_mutation_permitted": False,
    }
