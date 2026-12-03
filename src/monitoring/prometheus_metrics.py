"""Prometheus metrics and operational observability for Cyclone Preparedness Assistant.

Provides production-grade Prometheus instrumentation for:
- HTTP request counts, status codes, and latency distributions.
- Model inference execution rates, latencies, and error classifications.
- Empirical preparedness-tier prediction distribution tracking (High, Medium, Low).
- Boundary case detection tracking (is_boundary_case=true/false).
- AHP deterministic baseline vs ML empirical surrogate agreement/discordance tracking.
- Model availability gauges and active model artifact metadata.

Cardinality & Security Safeguards:
- Strictly bounded labels: endpoints are parameterized route templates (e.g. /api/v1/units/{identifier}),
  never dynamic IDs, village names, SHRID, or raw input payloads.
- Status codes are bounded string integers.
- Tiers are bounded to ['High', 'Medium', 'Low', 'unknown'].
- Agreement status is bounded to ['FULL_AGREEMENT', 'BORDERLINE_DISAGREEMENT', 'NONE'].
- No sensitive, user-identifying, or spatial coordinate information is exposed.
"""

import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi import Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    REGISTRY,
    generate_latest,
)

logger = logging.getLogger("prometheus_metrics")

# Cardinality boundary sets
ALLOWED_METHODS: Set[str] = {"GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"}
ALLOWED_TIERS: Set[str] = {"High", "Medium", "Low", "unknown"}
ALLOWED_ERROR_TYPES: Set[str] = {
    "validation_error",
    "not_found",
    "runtime_error",
    "model_unavailable",
    "other",
}
ALLOWED_AGREEMENT_STATUSES: Set[str] = {
    "FULL_AGREEMENT",
    "BORDERLINE_DISAGREEMENT",
    "NONE",
}
ALLOWED_SYNTHETIC_DRIFT_SCENARIOS: Set[str] = {
    "baseline_no_drift",
    "sudden_covariate_drift",
    "gradual_covariate_drift",
    "missingness_data_quality_degradation",
    "synthetic_cyclone_impact_shift",
    "other",
}
ALLOWED_DRIFT_PROVENANCES: Set[str] = {"synthetic_experiment", "synthetic_induced"}
ALLOWED_EXPERIMENT_EVALUATION_STATUSES: Set[str] = {
    "EVALUATED",
    "INSUFFICIENT_SAMPLES",
    "other",
}
ALLOWED_EXPERIMENT_FAILURE_REASONS: Set[str] = {
    "dependency_unavailable",
    "validation_error",
    "storage_error",
    "unexpected_error",
    "other",
}
SYNTHETIC_INDUCED_DRIFT_PROVENANCE = "synthetic_induced"
ALLOWED_DRIFT_REFRESH_ERROR_REASONS: Set[str] = {
    "file_not_found",
    "json_decode_error",
    "invalid_schema",
    "io_error",
    "other",
}
ALLOWED_DISTRICTS: Set[str] = {
    "Dakshina Kannada",
    "Udupi",
    "Uttara Kannada",
    "other",
}
ALLOWED_ASSIGNMENT_STATUSES: Set[str] = {
    "ASSIGNED",
    "UNASSIGNED_OUT_OF_STUDY_AREA",
    "other",
}
ALLOWED_FALLBACK_REASONS: Set[str] = {
    "out_of_study_area",
    "other",
}
ALLOWED_INCOMPLETE_DATA_STAGES: Set[str] = {
    "advisory_evaluation",
    "priority_band_ranking",
    "other",
}
SYNTHETIC_DRIFT_PROVENANCE = "synthetic_experiment"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Static standard route paths for zero-overhead resolution
KNOWN_STATIC_PATHS: Set[str] = {
    "/",
    "/health",
    "/metrics",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/api/v1/model/health",
    "/api/v1/model/predict",
    "/api/v1/units/search",
    "/api/v1/prioritization/evaluate",
    "/api/v1/prioritization/scenarios",
    "/api/v1/prioritization/compare",
    "/api/v1/archetypes/catalog",
    "/api/v1/regional/summary",
}

# ------------------------------------------------------------------------------
# Metric Definitions (Registered in default REGISTRY)
# ------------------------------------------------------------------------------

HTTP_REQUESTS_TOTAL = Counter(
    "cyclone_http_requests_total",
    "Total count of HTTP requests processed by method, endpoint, and status code",
    ["method", "endpoint", "status_code"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "cyclone_http_request_duration_seconds",
    "HTTP request latency in seconds by method and endpoint",
    ["method", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

MODEL_INFERENCE_REQUESTS_TOTAL = Counter(
    "cyclone_model_inference_requests_total",
    "Total count of model inference requests by execution status",
    ["status"],
)

MODEL_INFERENCE_DURATION_SECONDS = Histogram(
    "cyclone_model_inference_duration_seconds",
    "Model inference latency in seconds by active artifact version",
    ["model_version"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

MODEL_INFERENCE_ERRORS_TOTAL = Counter(
    "cyclone_model_inference_errors_total",
    "Total count of model inference errors by category",
    ["error_type"],
)

MODEL_PREDICTIONS_TIER_TOTAL = Counter(
    "cyclone_model_predictions_tier_total",
    "Distribution of predicted preparedness capacity tiers",
    ["tier"],
)

MODEL_BOUNDARY_CASES_TOTAL = Counter(
    "cyclone_model_boundary_cases_total",
    "Count of detected borderline/boundary cases by predicted tier",
    ["tier"],
)

MODEL_AHP_DISAGREEMENTS_TOTAL = Counter(
    "cyclone_model_ahp_disagreements_total",
    "Comparison of deterministic AHP baseline tier vs ML empirical surrogate tier",
    ["agreement_status", "ahp_tier", "predicted_tier"],
)

MODEL_LOADED = Gauge(
    "cyclone_model_loaded",
    "Indicates if the ML model is currently loaded in memory (1.0 = loaded, 0.0 = not loaded)",
)

MODEL_INFO = Gauge(
    "cyclone_model_info",
    "Active registered model artifact metadata and version",
    ["artifact_name", "artifact_version"],
)

SYNTHETIC_DRIFT_SHARE_RATIO = Gauge(
    "cyclone_synthetic_drift_share_ratio",
    (
        "Offline synthetic drift simulation feature drift share ratio (0.0 to 1.0); "
        "NOT live production telemetry"
    ),
    ["scenario", "provenance"],
)

SYNTHETIC_DATASET_DRIFT_DETECTED = Gauge(
    "cyclone_synthetic_dataset_drift_detected",
    (
        "Offline synthetic drift simulation dataset-drift flag (1.0 = detected, 0.0 = stable); "
        "NOT live production drift"
    ),
    ["scenario", "provenance"],
)

SYNTHETIC_DRIFT_REPORT_LOADED = Gauge(
    "cyclone_synthetic_drift_report_loaded",
    "Whether offline synthetic drift simulation summary was loaded cleanly (1.0 = loaded, 0.0 = unavailable/error)",
)

SYNTHETIC_DRIFT_REPORT_REFRESH_ERRORS_TOTAL = Counter(
    "cyclone_synthetic_drift_report_refresh_errors_total",
    "Count of errors encountered while explicitly refreshing offline synthetic drift summary reports",
    ["reason"],
)

SYNTHETIC_DRIFT_EXPERIMENT_RUNS_TOTAL = Counter(
    "cyclone_synthetic_drift_experiment_runs_total",
    (
        "Total completed controlled synthetic drift experiments by bounded scenario, provenance, "
        "and statistical evaluation status; NOT live production traffic"
    ),
    ["scenario", "provenance", "evaluation_status"],
)

SYNTHETIC_DRIFT_EXPERIMENT_FAILURES_TOTAL = Counter(
    "cyclone_synthetic_drift_experiment_failures_total",
    (
        "Total failed controlled synthetic drift experiment executions by bounded scenario, "
        "provenance, and sanitized failure reason; distinct from detected drift"
    ),
    ["scenario", "provenance", "reason"],
)

SYNTHETIC_DRIFT_DETECTED = Gauge(
    "cyclone_synthetic_drift_detected",
    (
        "Latest controlled synthetic drift experiment statistical drift flag "
        "(1.0 = drift detected, 0.0 = no dataset drift); NOT live production drift"
    ),
    ["scenario", "provenance"],
)

SYNTHETIC_DRIFTED_FEATURES = Gauge(
    "cyclone_synthetic_drifted_features",
    (
        "Drifted feature count in latest controlled synthetic drift experiment; "
        "NOT live production telemetry"
    ),
    ["scenario", "provenance"],
)

SYNTHETIC_DATA_QUALITY_DEGRADED = Gauge(
    "cyclone_synthetic_data_quality_degraded",
    (
        "Latest controlled synthetic drift experiment schema/data-quality degradation flag "
        "(1.0 = schema validation failed, 0.0 = schema passed); independent of statistical drift"
    ),
    ["scenario", "provenance"],
)

GEO_COVERAGE_TOTAL_UNITS = Gauge(
    "cyclone_geo_coverage_total_units",
    "Total geographic administrative units loaded in the decision support dataset",
)

GEO_COVERAGE_ASSIGNED_UNITS = Gauge(
    "cyclone_geo_coverage_assigned_units",
    "Geographic units assigned to K-Means vulnerability archetypes within the two-district study area",
)

GEO_COVERAGE_UNASSIGNED_UNITS = Gauge(
    "cyclone_geo_coverage_unassigned_units",
    "Geographic units outside the two-district K-Means study area evaluated via deterministic fallback",
)

GEO_COVERAGE_PERCENTAGE = Gauge(
    "cyclone_geo_coverage_percentage",
    "Percentage of total geographic units covered by K-Means archetype assignment (0-100)",
)

GEO_COVERAGE_UNITS_BY_STATUS = Gauge(
    "cyclone_geo_coverage_units_by_status",
    "Geographic unit counts by bounded district and K-Means assignment status (study-area scope, not drift)",
    ["district", "assignment_status"],
)

DECISION_FALLBACK_ASSESSMENTS_TOTAL = Counter(
    "cyclone_decision_fallback_assessments_total",
    "Total deterministic fallback decision assessments for K-Means unassigned units",
    ["reason"],
)

DECISION_INCOMPLETE_DATA_ASSESSMENTS_TOTAL = Counter(
    "cyclone_decision_incomplete_data_assessments_total",
    "Total decision assessments encountering missing or invalid critical indicators",
    ["stage"],
)

# Initialize default gauge and label states cleanly in memory (never read report files on import)
MODEL_LOADED.set(0.0)
SYNTHETIC_DRIFT_REPORT_LOADED.set(0.0)
GEO_COVERAGE_TOTAL_UNITS.set(0.0)
GEO_COVERAGE_ASSIGNED_UNITS.set(0.0)
GEO_COVERAGE_UNASSIGNED_UNITS.set(0.0)
GEO_COVERAGE_PERCENTAGE.set(0.0)
for _tier in ("High", "Medium", "Low"):
    MODEL_PREDICTIONS_TIER_TOTAL.labels(tier=_tier).inc(0)
for _err_type in ("runtime_error", "model_unavailable", "other", "validation_error", "not_found"):
    MODEL_INFERENCE_ERRORS_TOTAL.labels(error_type=_err_type).inc(0)
DECISION_FALLBACK_ASSESSMENTS_TOTAL.labels(reason="out_of_study_area").inc(0)
DECISION_INCOMPLETE_DATA_ASSESSMENTS_TOTAL.labels(stage="advisory_evaluation").inc(0)
DECISION_INCOMPLETE_DATA_ASSESSMENTS_TOTAL.labels(stage="priority_band_ranking").inc(0)
for _synth_scenario in sorted(ALLOWED_SYNTHETIC_DRIFT_SCENARIOS):
    for _synth_eval_status in sorted(ALLOWED_EXPERIMENT_EVALUATION_STATUSES):
        SYNTHETIC_DRIFT_EXPERIMENT_RUNS_TOTAL.labels(
            scenario=_synth_scenario,
            provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
            evaluation_status=_synth_eval_status,
        ).inc(0)
    for _synth_reason in sorted(ALLOWED_EXPERIMENT_FAILURE_REASONS):
        SYNTHETIC_DRIFT_EXPERIMENT_FAILURES_TOTAL.labels(
            scenario=_synth_scenario,
            provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
            reason=_synth_reason,
        ).inc(0)


# ------------------------------------------------------------------------------
# Label Sanitization and Cardinality Protection
# ------------------------------------------------------------------------------

def get_normalized_endpoint(request: Request) -> str:
    """Extract bounded route template path from FastAPI request.

    Guarantees that high-cardinality values (e.g. Census IDs, village names, SHRID)
    are NEVER used as Prometheus labels.
    """
    path = request.url.path

    # Check known static paths first
    if path in KNOWN_STATIC_PATHS:
        return path

    # Check route template matched by Starlette router
    route = request.scope.get("route")
    if route and hasattr(route, "path"):
        return route.path

    # Parameterized fallback checks
    if path.startswith("/api/v1/units/") and path != "/api/v1/units/search":
        return "/api/v1/units/{identifier}"

    return "unmatched"


def sanitize_method(method: str) -> str:
    """Ensure HTTP method is within bounded standard set."""
    m = method.upper()
    return m if m in ALLOWED_METHODS else "OTHER"


def sanitize_tier(tier: Optional[str]) -> str:
    """Ensure preparedness tier is within bounded standard set."""
    if not tier:
        return "unknown"
    t = str(tier).capitalize()
    return t if t in ALLOWED_TIERS else "unknown"


def sanitize_error_type(error_type: str) -> str:
    """Ensure error classification is within bounded standard set."""
    e = str(error_type).lower()
    return e if e in ALLOWED_ERROR_TYPES else "other"


def sanitize_agreement_status(status: Optional[str]) -> str:
    """Ensure agreement status is within bounded set."""
    if not status:
        return "NONE"
    s = str(status).upper()
    return s if s in ALLOWED_AGREEMENT_STATUSES else "NONE"


def sanitize_drift_scenario(scenario: Optional[str]) -> str:
    """Constrain synthetic drift scenario labels to the bounded scenario vocabulary."""
    if not scenario:
        return "other"
    s = str(scenario).strip().lower()
    return s if s in ALLOWED_SYNTHETIC_DRIFT_SCENARIOS else "other"


def sanitize_drift_refresh_error_reason(reason: Optional[str]) -> str:
    """Ensure synthetic drift report refresh error reasons stay bounded."""
    if not reason:
        return "other"
    r = str(reason).strip().lower()
    return r if r in ALLOWED_DRIFT_REFRESH_ERROR_REASONS else "other"


def sanitize_experiment_evaluation_status(evaluation_status: Optional[str]) -> str:
    """Ensure synthetic drift experiment evaluation status stays bounded."""
    if not evaluation_status:
        return "other"
    s = str(evaluation_status).strip().upper()
    return s if s in ALLOWED_EXPERIMENT_EVALUATION_STATUSES else "other"


def sanitize_experiment_failure_reason(reason: Optional[str]) -> str:
    """Ensure synthetic drift experiment execution failure reason stays bounded."""
    if not reason:
        return "other"
    r = str(reason).strip().lower()
    return r if r in ALLOWED_EXPERIMENT_FAILURE_REASONS else "other"


def sanitize_district(district: Optional[str]) -> str:
    """Ensure district label stays bounded to known study-area districts or 'other'."""
    if not district:
        return "other"
    d_clean = str(district).strip()
    for allowed in ("Dakshina Kannada", "Udupi", "Uttara Kannada"):
        if d_clean.lower() == allowed.lower():
            return allowed
    return "other"


def sanitize_assignment_status(assignment_status: Optional[str]) -> str:
    """Ensure K-Means assignment status label stays within bounded vocabulary."""
    if not assignment_status:
        return "other"
    s_clean = str(assignment_status).strip().upper()
    return s_clean if s_clean in ALLOWED_ASSIGNMENT_STATUSES else "other"


def sanitize_fallback_reason(reason: Optional[str]) -> str:
    """Ensure deterministic fallback assessment reason label stays bounded."""
    if not reason:
        return "other"
    r_clean = str(reason).strip().lower()
    return r_clean if r_clean in ALLOWED_FALLBACK_REASONS else "other"


def sanitize_incomplete_data_stage(stage: Optional[str]) -> str:
    """Ensure incomplete-data assessment stage label stays bounded."""
    if not stage:
        return "other"
    s_clean = str(stage).strip().lower()
    return s_clean if s_clean in ALLOWED_INCOMPLETE_DATA_STAGES else "other"


# ------------------------------------------------------------------------------
# Operational Recording Functions
# ------------------------------------------------------------------------------

def record_http_request(
    method: str,
    endpoint: str,
    status_code: int,
    duration_seconds: float = 0.0,
    duration: Optional[float] = None,
) -> None:
    """Record HTTP request completion metric and latency."""
    safe_method = sanitize_method(method)
    safe_status = str(status_code)
    dur = duration if duration is not None else duration_seconds
    HTTP_REQUESTS_TOTAL.labels(
        method=safe_method,
        endpoint=endpoint,
        status_code=safe_status,
    ).inc()
    HTTP_REQUEST_DURATION_SECONDS.labels(
        method=safe_method,
        endpoint=endpoint,
    ).observe(dur)


def record_inference_success(
    duration_seconds: float,
    predicted_tier: str,
    is_boundary: bool,
    model_version: str = "v0",
    ahp_tier: Optional[str] = None,
    agreement_status: Optional[str] = None,
) -> None:
    """Record successful model inference execution, distribution, and agreement."""
    safe_pred = sanitize_tier(predicted_tier)
    safe_version = str(model_version).strip() or "v0"

    # Inference count & duration
    MODEL_INFERENCE_REQUESTS_TOTAL.labels(status="success").inc()
    MODEL_INFERENCE_DURATION_SECONDS.labels(model_version=safe_version).observe(duration_seconds)

    # Prediction tier distribution
    MODEL_PREDICTIONS_TIER_TOTAL.labels(tier=safe_pred).inc()

    # Boundary case detection
    if is_boundary:
        MODEL_BOUNDARY_CASES_TOTAL.labels(tier=safe_pred).inc()

    # AHP comparison agreement
    if ahp_tier is not None:
        safe_ahp = sanitize_tier(ahp_tier)
        safe_agreement = sanitize_agreement_status(agreement_status)
        MODEL_AHP_DISAGREEMENTS_TOTAL.labels(
            agreement_status=safe_agreement,
            ahp_tier=safe_ahp,
            predicted_tier=safe_pred,
        ).inc()


def record_inference_error(error_type: str) -> None:
    """Record model inference failure classified by bounded error type."""
    safe_err = sanitize_error_type(error_type)
    MODEL_INFERENCE_REQUESTS_TOTAL.labels(status="error").inc()
    MODEL_INFERENCE_ERRORS_TOTAL.labels(error_type=safe_err).inc()


def set_model_status(
    loaded: bool,
    artifact_name: Optional[str] = None,
    artifact_version: Optional[str] = None,
) -> None:
    """Update model availability gauge and active artifact version metadata."""
    if loaded:
        MODEL_LOADED.set(1.0)
        if artifact_name and artifact_version:
            MODEL_INFO.labels(
                artifact_name=str(artifact_name),
                artifact_version=str(artifact_version),
            ).set(1.0)
    else:
        MODEL_LOADED.set(0.0)


def set_geographic_coverage_metrics(df: Any) -> Dict[str, Any]:
    """Update geographic K-Means coverage gauges from the unified dataset without treating scope as drift."""
    total_units = int(len(df)) if df is not None else 0
    assigned_units = 0
    unassigned_units = 0

    # Reset canonical bounded series before recomputing counts
    for d in ("Dakshina Kannada", "Udupi", "Uttara Kannada"):
        for st in ("ASSIGNED", "UNASSIGNED_OUT_OF_STUDY_AREA"):
            GEO_COVERAGE_UNITS_BY_STATUS.labels(district=d, assignment_status=st).set(0.0)

    if total_units > 0 and hasattr(df, "columns"):
        if "cluster_assignment_status" in df.columns:
            status_series = df["cluster_assignment_status"].fillna("other").astype(str).str.strip().str.upper()
            assigned_mask = status_series == "ASSIGNED"
        elif "vulnerability_archetype_id" in df.columns:
            assigned_mask = df["vulnerability_archetype_id"].notna()
            status_series = assigned_mask.map(lambda is_a: "ASSIGNED" if is_a else "UNASSIGNED_OUT_OF_STUDY_AREA")
        else:
            assigned_mask = None
            status_series = None

        if assigned_mask is not None:
            assigned_units = int(assigned_mask.sum())
            unassigned_units = int(total_units - assigned_units)

        if "district_name" in df.columns and status_series is not None:
            grouped: Dict[Tuple[str, str], int] = {}
            for d_raw, s_raw in zip(df["district_name"].tolist(), status_series.tolist()):
                d_label = sanitize_district(None if d_raw is None else str(d_raw))
                s_label = sanitize_assignment_status(s_raw)
                key = (d_label, s_label)
                grouped[key] = grouped.get(key, 0) + 1
            for (d_label, s_label), cnt in grouped.items():
                GEO_COVERAGE_UNITS_BY_STATUS.labels(
                    district=d_label,
                    assignment_status=s_label,
                ).set(float(cnt))

    coverage_pct = round((assigned_units / total_units) * 100.0, 4) if total_units > 0 else 0.0
    GEO_COVERAGE_TOTAL_UNITS.set(float(total_units))
    GEO_COVERAGE_ASSIGNED_UNITS.set(float(assigned_units))
    GEO_COVERAGE_UNASSIGNED_UNITS.set(float(unassigned_units))
    GEO_COVERAGE_PERCENTAGE.set(float(coverage_pct))

    return {
        "total_units": total_units,
        "assigned_units": assigned_units,
        "unassigned_units": unassigned_units,
        "coverage_percentage": coverage_pct,
    }


def record_fallback_assessment(reason: str = "out_of_study_area") -> None:
    """Increment deterministic fallback assessment counter with bounded reason label."""
    DECISION_FALLBACK_ASSESSMENTS_TOTAL.labels(
        reason=sanitize_fallback_reason(reason),
    ).inc()


def record_incomplete_data_assessment(stage: str = "advisory_evaluation", count: int = 1) -> None:
    """Increment incomplete-data assessment counter with bounded stage label."""
    if count > 0:
        DECISION_INCOMPLETE_DATA_ASSESSMENTS_TOTAL.labels(
            stage=sanitize_incomplete_data_stage(stage),
        ).inc(count)


def get_default_synthetic_drift_summary_path() -> Path:
    """Resolve the offline Sprint 2 synthetic drift summary report path."""
    reports_root = Path(os.environ.get("CYCLONE_REPORTS_DIR", _PROJECT_ROOT / "reports"))
    return reports_root / "phase3_drift_simulation" / "drift_simulation_summary.json"


def _record_synthetic_drift_refresh_failure(
    reason: str,
    summary_path: Path,
    detail: str,
) -> Dict[str, Any]:
    """Mark synthetic drift report gauges unavailable and record an observable failure reason."""
    safe_reason = sanitize_drift_refresh_error_reason(reason)
    SYNTHETIC_DRIFT_REPORT_LOADED.set(0.0)
    SYNTHETIC_DRIFT_REPORT_REFRESH_ERRORS_TOTAL.labels(reason=safe_reason).inc()
    logger.warning(
        "Synthetic drift gauge refresh failed (%s) for %s: %s",
        safe_reason,
        summary_path,
        detail,
    )
    return {
        "loaded": False,
        "provenance": "SYNTHETIC",
        "status": "UNAVAILABLE",
        "reason": safe_reason,
        "report_path": str(summary_path),
        "scenarios_updated": 0,
    }


def _parse_synthetic_drift_scenarios(payload: Any) -> Tuple[Optional[List[Tuple[str, float, float]]], Optional[str]]:
    """Validate synthetic drift report JSON and extract bounded (scenario, drift_share, drift_flag) tuples."""
    if not isinstance(payload, dict):
        return None, "Report JSON root must be an object."

    exp_meta = payload.get("experiment_metadata")
    if isinstance(exp_meta, dict) and exp_meta.get("is_synthetic") is False:
        return None, "Non-synthetic experiment metadata cannot populate synthetic drift gauges."

    scenarios = payload.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        return None, "Report JSON must include a non-empty 'scenarios' list."

    parsed: List[Tuple[str, float, float]] = []
    for item in scenarios:
        if not isinstance(item, dict):
            return None, "Each scenario entry must be a JSON object."
        if item.get("is_synthetic") is False:
            return None, "Non-synthetic scenario entry rejected by synthetic drift loader."

        raw_name = item.get("scenario_id") or item.get("scenario_name") or item.get("scenario")
        if not isinstance(raw_name, str) or not raw_name.strip():
            return None, "Scenario entry missing valid scenario identifier."

        ds = item.get("drift_summary") if isinstance(item.get("drift_summary"), dict) else item
        drift_share = ds.get("drift_share")
        drift_flag = ds.get("dataset_drift_detected")

        if isinstance(drift_share, bool) or not isinstance(drift_share, (int, float)):
            return None, f"Scenario '{raw_name}' has invalid numeric drift_share."
        share_val = float(drift_share)
        if not math.isfinite(share_val) or not (0.0 <= share_val <= 1.0):
            return None, f"Scenario '{raw_name}' drift_share={share_val} is outside [0.0, 1.0]."
        if not isinstance(drift_flag, bool):
            return None, f"Scenario '{raw_name}' has non-boolean dataset_drift_detected."

        parsed.append((sanitize_drift_scenario(raw_name), share_val, 1.0 if drift_flag else 0.0))

    return parsed, None


def _clear_synthetic_induced_scenario_gauges(scenario_label: str) -> None:
    """Remove stale synthetic_induced scenario gauges so failed runs never leave misleading values."""
    for gauge in (
        SYNTHETIC_DRIFT_DETECTED,
        SYNTHETIC_DRIFT_SHARE_RATIO,
        SYNTHETIC_DRIFTED_FEATURES,
        SYNTHETIC_DATA_QUALITY_DEGRADED,
    ):
        try:
            gauge.remove(scenario_label, SYNTHETIC_INDUCED_DRIFT_PROVENANCE)
        except KeyError:
            pass


def record_synthetic_drift_experiment_success(report: Dict[str, Any]) -> None:
    """Update controlled synthetic drift experiment metrics from a completed Stage B report."""
    scenario_label = sanitize_drift_scenario(report.get("scenario_name"))
    eval_status = sanitize_experiment_evaluation_status(report.get("evaluation_status"))

    drift_detected = 1.0 if bool(report.get("dataset_drift_detected")) else 0.0
    raw_share = float(report.get("drift_share", 0.0))
    share_val = min(1.0, max(0.0, raw_share)) if math.isfinite(raw_share) else 0.0
    raw_drifted_count = int(report.get("drifted_feature_count", 0))
    drifted_count = float(max(0, raw_drifted_count))
    dq_degraded = 1.0 if bool(report.get("data_quality_degradation_detected")) else 0.0

    SYNTHETIC_DRIFT_EXPERIMENT_RUNS_TOTAL.labels(
        scenario=scenario_label,
        provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
        evaluation_status=eval_status,
    ).inc()
    SYNTHETIC_DRIFT_DETECTED.labels(
        scenario=scenario_label,
        provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
    ).set(drift_detected)
    SYNTHETIC_DRIFT_SHARE_RATIO.labels(
        scenario=scenario_label,
        provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
    ).set(share_val)
    SYNTHETIC_DRIFTED_FEATURES.labels(
        scenario=scenario_label,
        provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
    ).set(drifted_count)
    SYNTHETIC_DATA_QUALITY_DEGRADED.labels(
        scenario=scenario_label,
        provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
    ).set(dq_degraded)


def record_synthetic_drift_experiment_failure(
    scenario: Optional[str],
    reason: str = "unexpected_error",
) -> None:
    """Record controlled experiment execution failure and clear stale gauges for that scenario."""
    scenario_label = sanitize_drift_scenario(scenario)
    reason_label = sanitize_experiment_failure_reason(reason)

    _clear_synthetic_induced_scenario_gauges(scenario_label)
    SYNTHETIC_DRIFT_EXPERIMENT_FAILURES_TOTAL.labels(
        scenario=scenario_label,
        provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
        reason=reason_label,
    ).inc()


def refresh_synthetic_drift_gauges_from_reports(
    summary_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Explicitly load offline Sprint 2 synthetic drift summary metrics into Prometheus gauges.

    Strictly separated from live production monitoring: metrics carry synthetic-only
    collector names and `provenance="synthetic_experiment"`, and are never loaded on
    module import. Missing or malformed reports fail softly with observable logging
    and counter increments rather than silent suppression.
    """
    target_path = Path(summary_path) if summary_path is not None else get_default_synthetic_drift_summary_path()

    if not target_path.is_file():
        return _record_synthetic_drift_refresh_failure(
            "file_not_found",
            target_path,
            "Synthetic drift simulation summary file does not exist.",
        )

    try:
        with open(target_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except json.JSONDecodeError as exc:
        return _record_synthetic_drift_refresh_failure("json_decode_error", target_path, str(exc))
    except OSError as exc:
        return _record_synthetic_drift_refresh_failure("io_error", target_path, str(exc))

    parsed, err_detail = _parse_synthetic_drift_scenarios(payload)
    if parsed is None:
        return _record_synthetic_drift_refresh_failure(
            "invalid_schema",
            target_path,
            err_detail or "Malformed synthetic drift schema.",
        )

    for scenario_label, share_val, detected_val in parsed:
        SYNTHETIC_DRIFT_SHARE_RATIO.labels(
            scenario=scenario_label,
            provenance=SYNTHETIC_DRIFT_PROVENANCE,
        ).set(share_val)
        SYNTHETIC_DATASET_DRIFT_DETECTED.labels(
            scenario=scenario_label,
            provenance=SYNTHETIC_DRIFT_PROVENANCE,
        ).set(detected_val)

    SYNTHETIC_DRIFT_REPORT_LOADED.set(1.0)
    return {
        "loaded": True,
        "provenance": "SYNTHETIC",
        "status": "LOADED",
        "reason": None,
        "report_path": str(target_path),
        "scenarios_updated": len(parsed),
    }


def get_metrics_response() -> Response:
    """Expose registered Prometheus metrics in standard exposition format."""
    data = generate_latest(REGISTRY)
    return Response(
        content=data,
        media_type=CONTENT_TYPE_LATEST,
    )


def _collect_synthetic_drift_snapshot() -> Dict[str, Any]:
    """Read synthetic drift gauges and error counters from REGISTRY without side effects."""
    synthetic_report_loaded = False
    synthetic_scenarios: Dict[str, Dict[str, Any]] = {}
    synthetic_refresh_errors: Dict[str, int] = {}

    for family in REGISTRY.collect():
        for sample in family.samples:
            sname = sample.name
            labels = sample.labels
            val = float(sample.value)
            if sname == "cyclone_synthetic_drift_report_loaded":
                synthetic_report_loaded = val >= 1.0
            elif sname in (
                "cyclone_synthetic_drift_share_ratio",
                "cyclone_synthetic_dataset_drift_detected",
            ):
                if labels.get("provenance", SYNTHETIC_DRIFT_PROVENANCE) != SYNTHETIC_DRIFT_PROVENANCE:
                    continue
                sc_name = labels.get("scenario", "other")
                entry = synthetic_scenarios.setdefault(
                    sc_name,
                    {"provenance": labels.get("provenance", SYNTHETIC_DRIFT_PROVENANCE)},
                )
                if sname == "cyclone_synthetic_drift_share_ratio":
                    entry["drift_share"] = val
                else:
                    entry["dataset_drift_detected"] = val >= 1.0
            elif sname == "cyclone_synthetic_drift_report_refresh_errors_total":
                reason = labels.get("reason", "other")
                synthetic_refresh_errors[reason] = int(val)

    return {
        "provenance": "SYNTHETIC",
        "report_loaded": synthetic_report_loaded,
        "scenarios": synthetic_scenarios,
        "refresh_errors_by_reason": synthetic_refresh_errors,
    }


def _collect_geographic_coverage_snapshot() -> Dict[str, Any]:
    """Read geographic coverage gauges and fallback/incomplete counters from REGISTRY."""
    total_units = 0
    assigned_units = 0
    unassigned_units = 0
    coverage_pct = 0.0
    fallback_by_reason: Dict[str, int] = {}
    incomplete_by_stage: Dict[str, int] = {}

    for family in REGISTRY.collect():
        for sample in family.samples:
            sname = sample.name
            labels = sample.labels
            val = float(sample.value)
            if sname == "cyclone_geo_coverage_total_units":
                total_units = int(val)
            elif sname == "cyclone_geo_coverage_assigned_units":
                assigned_units = int(val)
            elif sname == "cyclone_geo_coverage_unassigned_units":
                unassigned_units = int(val)
            elif sname == "cyclone_geo_coverage_percentage":
                coverage_pct = round(val, 4)
            elif sname == "cyclone_decision_fallback_assessments_total":
                r = labels.get("reason", "other")
                fallback_by_reason[r] = int(val)
            elif sname == "cyclone_decision_incomplete_data_assessments_total":
                st = labels.get("stage", "other")
                incomplete_by_stage[st] = int(val)

    return {
        "total_units": total_units,
        "assigned_units": assigned_units,
        "unassigned_units": unassigned_units,
        "coverage_percentage": coverage_pct,
        "fallback_assessments_total": sum(fallback_by_reason.values()),
        "fallback_assessments_by_reason": fallback_by_reason,
        "incomplete_data_assessments_total": sum(incomplete_by_stage.values()),
        "incomplete_data_assessments_by_stage": incomplete_by_stage,
        "study_area_scope_note": (
            "Unassigned Uttara Kannada units reflect the intentional two-district K-Means study-area "
            "restriction (Dakshina Kannada & Udupi), NOT model drift or model failure."
        ),
    }


def _accumulate_tier_and_status_sample(
    sname: str,
    labels: Dict[str, str],
    val: float,
    state: Dict[str, Any],
) -> None:
    """Accumulate inference distribution, error, and model-status sample counters."""
    counter_map = {
        "cyclone_model_predictions_tier_total": ("tier_counts", "tier", "unknown"),
        "cyclone_model_boundary_cases_total": ("boundary_counts", "tier", "unknown"),
        "cyclone_model_inference_errors_total": ("error_counts", "error_type", "other"),
        "cyclone_model_ahp_disagreements_total": ("ahp_agreements", "agreement_status", "NONE"),
    }
    if sname in counter_map:
        bucket_key, label_key, default_val = counter_map[sname]
        bucket = state[bucket_key]
        k = labels.get(label_key, default_val)
        bucket[k] = bucket.get(k, 0.0) + val
    elif sname == "cyclone_model_loaded":
        state["model_loaded"] = val >= 1.0
    elif sname == "cyclone_model_info" and val >= 1.0:
        state["model_info"] = {
            "artifact_name": labels.get("artifact_name", ""),
            "artifact_version": labels.get("artifact_version", ""),
        }


def get_prometheus_snapshot() -> Dict[str, Any]:
    """Collect a structured snapshot of live in-process Prometheus metrics without altering REGISTRY."""
    http_total = 0.0
    http_4xx = 0.0
    http_5xx = 0.0
    http_by_endpoint: Dict[str, float] = {}
    http_lat_count = 0.0
    http_lat_sum = 0.0
    inf_success = 0.0
    inf_error = 0.0
    inf_lat_count = 0.0
    inf_lat_sum = 0.0

    state: Dict[str, Any] = {
        "tier_counts": {},
        "boundary_counts": {},
        "error_counts": {},
        "ahp_agreements": {},
        "model_loaded": False,
        "model_info": None,
    }

    for family in REGISTRY.collect():
        for sample in family.samples:
            sname = sample.name
            labels = sample.labels
            val = float(sample.value)

            if sname == "cyclone_http_requests_total":
                http_total += val
                sc = labels.get("status_code", "")
                http_4xx += val if sc.startswith("4") else 0.0
                http_5xx += val if sc.startswith("5") else 0.0
                ep = labels.get("endpoint", "unknown")
                http_by_endpoint[ep] = http_by_endpoint.get(ep, 0.0) + val
            elif sname == "cyclone_http_request_duration_seconds_count":
                http_lat_count += val
            elif sname == "cyclone_http_request_duration_seconds_sum":
                http_lat_sum += val
            elif sname == "cyclone_model_inference_requests_total":
                inf_success += val if labels.get("status") == "success" else 0.0
                inf_error += val if labels.get("status") == "error" else 0.0
            elif sname == "cyclone_model_inference_duration_seconds_count":
                inf_lat_count += val
            elif sname == "cyclone_model_inference_duration_seconds_sum":
                inf_lat_sum += val
            else:
                _accumulate_tier_and_status_sample(sname, labels, val, state)

    inf_total = inf_success + inf_error
    http_err_total = http_4xx + http_5xx

    return {
        "source": "in_process_prometheus_registry",
        "model_loaded": state["model_loaded"],
        "model_info": state["model_info"],
        "http": {
            "requests_total": int(http_total),
            "client_errors_4xx": int(http_4xx),
            "server_errors_5xx": int(http_5xx),
            "error_rate": round(http_err_total / http_total, 6) if http_total > 0 else None,
            "avg_latency_ms": round((http_lat_sum / http_lat_count) * 1000.0, 3) if http_lat_count > 0 else None,
            "top_endpoints": dict(sorted(http_by_endpoint.items(), key=lambda kv: kv[1], reverse=True)[:10]),
        },
        "inference": {
            "requests_total": int(inf_total),
            "success_count": int(inf_success),
            "error_count": int(inf_error),
            "error_rate": round(inf_error / inf_total, 6) if inf_total > 0 else None,
            "avg_latency_ms": round((inf_lat_sum / inf_lat_count) * 1000.0, 3) if inf_lat_count > 0 else None,
            "predictions_by_tier": {k: int(v) for k, v in state["tier_counts"].items()},
            "boundary_cases_by_tier": {k: int(v) for k, v in state["boundary_counts"].items()},
            "errors_by_type": {k: int(v) for k, v in state["error_counts"].items()},
            "ahp_agreement_counts": {k: int(v) for k, v in state["ahp_agreements"].items()},
        },
        "synthetic_drift": _collect_synthetic_drift_snapshot(),
        "geographic_coverage": _collect_geographic_coverage_snapshot(),
        "live_drift": {
            "provenance": "UNAVAILABLE",
            "available": False,
            "status": "UNAVAILABLE_NOT_IMPLEMENTED",
            "reason": (
                "Live production feature/prediction drift monitoring is not yet implemented; "
                "synthetic simulation reports are never exposed as live drift."
            ),
        },
        "has_live_http_traffic": http_total > 0,
        "has_live_inference_traffic": inf_total > 0,
    }
