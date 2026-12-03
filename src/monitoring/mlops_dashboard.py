"""Read-only MLOps Dashboard Data Aggregator (Phase 3 Sprint 5).

Aggregates strictly from:
- Explicit allowlisted Phase 3 experiment report files under `reports/phase3_*`.
- Local Git-compatible Model Registry (`models/model_registry.json`).
- Live in-process Prometheus registry (`get_prometheus_snapshot()`).

Never accepts arbitrary filesystem paths, never mutates registry or model state,
and reports unavailable reports honestly (`available=False`) without fabricating metrics.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.models.registry.local_registry import DEFAULT_REGISTRY_PATH, LocalModelRegistry
from src.monitoring.baseline_reference import (
    ClassifierBaselineArtifact,
    DEFAULT_CLASSIFIER_BASELINE_PATH,
    DEFAULT_KMEANS_BASELINE_PATH,
    KMeansBaselineArtifact,
)
from src.monitoring.prometheus_metrics import get_prometheus_snapshot

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_ROOT = Path(os.environ.get("CYCLONE_REPORTS_DIR", PROJECT_ROOT / "reports"))

ALLOWLISTED_REPORT_PATHS: Dict[str, Path] = {
    "sprint2_drift": REPORTS_ROOT / "phase3_drift_simulation" / "drift_simulation_summary.json",
    "sprint3_degradation": REPORTS_ROOT / "phase3_degradation" / "degradation_experiment_results.json",
    "sprint4_trigger": REPORTS_ROOT / "phase3_retraining" / "retraining_trigger_report.json",
    "sprint4_comparison": REPORTS_ROOT / "phase3_retraining" / "champion_challenger_comparison.json",
    "sprint4_gates": REPORTS_ROOT / "phase3_retraining" / "candidate_quality_gate_report.json",
}


def _read_allowlisted_report(
    key: str,
    report_paths: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Load an allowlisted JSON report safely, returning an explicit unavailable envelope if absent."""
    paths = report_paths or ALLOWLISTED_REPORT_PATHS
    path = paths[key]
    if not path.is_file():
        return {
            "available": False,
            "status": "UNAVAILABLE",
            "report_path": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else path.name,
            "reason": f"Report artifact not found at {path.name}. Run the corresponding Phase 3 script to generate it.",
            "data": None,
        }
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return {
            "available": True,
            "status": "AVAILABLE",
            "report_path": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else path.name,
            "reason": None,
            "data": payload,
        }
    except Exception as exc:
        return {
            "available": False,
            "status": "UNAVAILABLE",
            "report_path": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else path.name,
            "reason": f"Failed to parse report JSON ({type(exc).__name__}).",
            "data": None,
        }


def get_mlops_registry_snapshot(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    """Read all registered models, all versions, and per-version SHA256 artifact checks (read-only)."""
    reg_path = registry_path or DEFAULT_REGISTRY_PATH
    if not reg_path.is_file():
        return {
            "available": False,
            "provenance": "REGISTRY",
            "reason": f"Model registry manifest not found at {reg_path.name}.",
            "models": [],
            "all_active_verified": False,
        }

    reg = LocalModelRegistry(reg_path)
    models_out: List[Dict[str, Any]] = []
    all_active_valid = True

    for model_id, model_info in reg.data.get("models", {}).items():
        active_ver = model_info.get("active_version")
        versions_out: List[Dict[str, Any]] = []
        for ver_id, ver_data in model_info.get("versions", {}).items():
            val_checks = reg.validate_artifacts(model_id=model_id, version=ver_id)
            from src.monitoring.slm_health import are_registry_checks_release_valid
            all_ver_valid = are_registry_checks_release_valid(val_checks)
            if ver_id == active_ver and not all_ver_valid:
                all_active_valid = False

            versions_out.append(
                {
                    "version": ver_id,
                    "status": ver_data.get("status"),
                    "is_active_production": ver_id == active_ver,
                    "framework": ver_data.get("framework"),
                    "evaluation_date_utc": ver_data.get("evaluation_date_utc") or ver_data.get("registered_at_utc"),
                    "quality_gate_status": ver_data.get("quality_gate_status"),
                    "evaluation_metrics": ver_data.get("evaluation_metrics", {}),
                    "provenance": ver_data.get("provenance", {}),
                    "methodology_note": ver_data.get("methodology_note"),
                    "artifact_validation_status": "ALL_VALID" if all_ver_valid else "CHECK_FAILED",
                    "artifact_checks": val_checks,
                    "history": ver_data.get("history", []),
                }
            )

        models_out.append(
            {
                "model_identifier": model_id,
                "model_family": model_info.get("model_family"),
                "purpose": model_info.get("purpose"),
                "active_version": active_ver,
                "total_versions": len(versions_out),
                "versions": versions_out,
            }
        )

    return {
        "available": True,
        "provenance": "REGISTRY",
        "registry_version": reg.data.get("registry_version", "1.0.0"),
        "updated_at_utc": reg.data.get("updated_at_utc"),
        "all_active_verified": all_active_valid,
        "models": models_out,
    }


def get_mlops_experiments_snapshot(
    report_paths: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Return structured Sprint 2, Sprint 3, and Sprint 4 experiment report payloads."""
    s2 = _read_allowlisted_report("sprint2_drift", report_paths)
    s3 = _read_allowlisted_report("sprint3_degradation", report_paths)
    s4_trig = _read_allowlisted_report("sprint4_trigger", report_paths)
    s4_comp = _read_allowlisted_report("sprint4_comparison", report_paths)
    s4_gates = _read_allowlisted_report("sprint4_gates", report_paths)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sprint2_drift": s2,
        "sprint3_degradation": s3,
        "sprint4_retraining_trigger": s4_trig,
        "sprint4_champion_challenger": s4_comp,
        "sprint4_candidate_gates": s4_gates,
    }


def get_mlops_overview_snapshot(
    api_health: Dict[str, Any],
    registry_path: Optional[Path] = None,
    report_paths: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Compile an executive MLOps overview distinguishing LIVE, REGISTRY, EXPERIMENT, SYNTHETIC, and UNAVAILABLE sources."""
    prom = get_prometheus_snapshot()
    reg = get_mlops_registry_snapshot(registry_path)
    exps = get_mlops_experiments_snapshot(report_paths)

    classifier_info = next(
        (m for m in reg.get("models", []) if m["model_identifier"] == "village-preparedness-classifier"),
        None,
    )
    champion_version = classifier_info["active_version"] if classifier_info else None
    candidates = [
        {"version": v["version"], "status": v["status"], "quality_gate_status": v.get("quality_gate_status"), "artifact_validation_status": v["artifact_validation_status"]}
        for v in (classifier_info["versions"] if classifier_info else [])
        if v["status"] == "candidate"
    ]

    s2_data = exps["sprint2_drift"]["data"]
    s3_data = exps["sprint3_degradation"]["data"]
    s4_trig = exps["sprint4_retraining_trigger"]["data"]
    s4_comp = exps["sprint4_champion_challenger"]["data"]
    s4_gates = exps["sprint4_candidate_gates"]["data"]

    # Derive factual summaries strictly from loaded reports
    drift_summary = None
    if s2_data:
        scenarios = s2_data.get("scenarios", [])
        drifted = [s["scenario_id"] for s in scenarios if s.get("drift_summary", {}).get("dataset_drift_detected")]
        drift_summary = {
            "available": True,
            "provenance": "SYNTHETIC",
            "generated_at_utc": s2_data.get("experiment_metadata", {}).get("generated_at_utc"),
            "scenarios_count": len(scenarios),
            "dataset_drift_alert_count": len(drifted),
            "drifted_scenarios": drifted,
        }

    dq_summary = None
    if s3_data:
        miss = next((s for s in s3_data.get("scenarios", []) if s["scenario_id"] == "missingness_data_quality_degradation"), None)
        base = next((s for s in s3_data.get("scenarios", []) if s["scenario_id"] == "baseline_holdout_test"), None)
        dq_summary = {
            "available": True,
            "provenance": "EXPERIMENT",
            "generated_at_utc": s3_data.get("experiment_metadata", {}).get("generated_at_utc"),
            "baseline_schema_valid": base["schema_validation"]["batch_schema_valid"] if base else None,
            "baseline_coverage": base["sample_counts"]["effective_coverage_accuracy"] if base else None,
            "missingness_rejected_samples": miss["sample_counts"]["rejected_invalid_samples"] if miss else None,
            "missingness_total_samples": miss["sample_counts"]["total_samples"] if miss else None,
            "missingness_rejection_rate": miss["sample_counts"]["rejection_rate"] if miss else None,
            "missingness_effective_coverage_accuracy": miss["sample_counts"]["effective_coverage_accuracy"] if miss else None,
        }

    trigger_summary = None
    if s4_trig:
        decs = s4_trig.get("decisions", [])
        retrain_recs = [d for d in decs if d.get("should_retrain")]
        trigger_summary = {
            "available": True,
            "provenance": "EXPERIMENT",
            "timestamp_utc": s4_trig.get("timestamp_utc"),
            "signals_evaluated": s4_trig.get("signals_evaluated", len(decs)),
            "retrain_recommended_count": s4_trig.get("retrain_recommended_count", len(retrain_recs)),
            "retrain_recommended_signals": [d["signal_id"] for d in retrain_recs],
            "auto_promote_permitted": False,
            "human_approval_required": True,
        }

    gate_summary = None
    if s4_gates:
        gate_summary = {
            "available": True,
            "provenance": "EXPERIMENT",
            "candidate_version": s4_gates.get("candidate_version"),
            "overall_status": s4_gates.get("overall_status"),
            "promotion_eligibility": s4_gates.get("promotion_eligibility"),
            "passed_count": sum(1 for c in s4_gates.get("checks", []) if c.get("passed")),
            "total_count": len(s4_gates.get("checks", [])),
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "champion": {
            "provenance": "REGISTRY",
            "model_identifier": "village-preparedness-classifier",
            "version": champion_version,
            "status": "production" if champion_version else "UNAVAILABLE",
            "all_active_verified": reg.get("all_active_verified", False),
        },
        "candidates": candidates,
        "quality_gates": gate_summary or {"available": False, "provenance": "UNAVAILABLE"},
        "data_quality": dq_summary or {"available": False, "provenance": "UNAVAILABLE"},
        "drift_status": drift_summary or {"available": False, "provenance": "UNAVAILABLE"},
        "retraining_trigger": trigger_summary or {"available": False, "provenance": "UNAVAILABLE"},
        "last_experiment_runs": {
            "sprint2_drift_utc": s2_data.get("experiment_metadata", {}).get("generated_at_utc") if s2_data else None,
            "sprint3_degradation_utc": s3_data.get("experiment_metadata", {}).get("generated_at_utc") if s3_data else None,
            "sprint4_retraining_utc": s4_comp.get("experiment_metadata", {}).get("timestamp_utc") if s4_comp else None,
        },
        "live_infrastructure": {
            "provenance": "LIVE",
            "api_health": api_health,
            "prometheus": prom,
        },
        "pipeline_status": {
            "dataset_loaded": bool(api_health.get("dataset_loaded")),
            "surrogate_model_loaded": bool(api_health.get("model_loaded")),
            "registry_verified": bool(reg.get("all_active_verified")),
            "challenger_staged": len(candidates) > 0,
            "auto_promotion_enabled": False,
        },
    }


def _relative_repo_label(path: Path) -> str:
    """Return a host-independent relative path label without exposing absolute local directories."""
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else path.name


def _summarize_single_synthetic_scenario(item: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Extract bounded metadata from one Sprint 2 scenario dict without raw feature dumps or host paths."""
    if not isinstance(item, dict):
        return None, "Scenario entry in Sprint 2 drift report is not a JSON object."
    if item.get("is_synthetic") is False:
        return None, "Non-synthetic scenario entry cannot be summarized as synthetic drift simulation."

    sc_id = item.get("scenario_id")
    if not isinstance(sc_id, str) or not sc_id.strip():
        return None, "Scenario entry is missing a valid 'scenario_id'."

    ds = item.get("drift_summary")
    if not isinstance(ds, dict):
        return None, f"Scenario '{sc_id}' is missing 'drift_summary' object."

    drift_share = ds.get("drift_share")
    dataset_drift = ds.get("dataset_drift_detected")
    if isinstance(drift_share, bool) or not isinstance(drift_share, (int, float)) or not math.isfinite(float(drift_share)):
        return None, f"Scenario '{sc_id}' has invalid 'drift_share' value."
    if not isinstance(dataset_drift, bool):
        return None, f"Scenario '{sc_id}' has invalid 'dataset_drift_detected' boolean."

    sample_counts = item.get("sample_counts") if isinstance(item.get("sample_counts"), dict) else {}
    schema_val = item.get("schema_validation") if isinstance(item.get("schema_validation"), dict) else {}

    return (
        {
            "scenario_id": sc_id,
            "title": item.get("title"),
            "category": item.get("category"),
            "is_synthetic": True,
            "provenance": "SYNTHETIC",
            "reference_sample_count": sample_counts.get("reference"),
            "current_sample_count": sample_counts.get("current"),
            "drift_share": float(drift_share),
            "drift_threshold": ds.get("drift_threshold"),
            "dataset_drift_detected": dataset_drift,
            "drifted_features_count": ds.get("drifted_features_count"),
            "total_features_evaluated": ds.get("total_features_evaluated"),
            "max_psi": ds.get("max_psi"),
            "mean_psi": ds.get("mean_psi"),
            "schema_valid": schema_val.get("is_valid") if "is_valid" in schema_val else None,
        },
        None,
    )


def _empty_synthetic_drift_summary(
    *,
    status: str,
    reason: str,
    report_path: str,
    prom_synth_loaded: bool,
    generated_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a bounded unavailable/invalid synthetic drift summary envelope without fabricating metrics."""
    return {
        "available": False,
        "provenance": "SYNTHETIC",
        "is_synthetic": True,
        "status": status,
        "reason": reason,
        "report_path": report_path,
        "generated_at_utc": generated_at_utc,
        "disclaimer": None,
        "scenarios_count": 0,
        "dataset_drift_alert_count": 0,
        "drifted_scenarios": [],
        "prometheus_report_loaded": prom_synth_loaded,
        "scenarios": [],
    }


def _build_synthetic_drift_simulation_summary(
    s2_envelope: Dict[str, Any],
    prom_snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate and compactly summarize the Sprint 2 synthetic drift simulation envelope."""
    prom_synth_loaded = bool((prom_snapshot.get("synthetic_drift") or {}).get("report_loaded", False))
    report_path = str(s2_envelope.get("report_path") or "drift_simulation_summary.json")

    if not s2_envelope.get("available"):
        return _empty_synthetic_drift_summary(
            status=s2_envelope.get("status", "UNAVAILABLE"),
            reason=s2_envelope.get("reason") or "Sprint 2 synthetic drift summary is unavailable.",
            report_path=report_path,
            prom_synth_loaded=prom_synth_loaded,
        )

    data = s2_envelope.get("data")
    if not isinstance(data, dict):
        return _empty_synthetic_drift_summary(
            status="INVALID",
            reason="Sprint 2 drift report root payload must be a JSON object.",
            report_path=report_path,
            prom_synth_loaded=prom_synth_loaded,
        )

    exp_meta = data.get("experiment_metadata")
    gen_at = exp_meta.get("generated_at_utc") if isinstance(exp_meta, dict) else None
    if isinstance(exp_meta, dict) and exp_meta.get("is_synthetic") is False:
        return _empty_synthetic_drift_summary(
            status="INVALID",
            reason="Sprint 2 report metadata explicitly marks is_synthetic=false; rejected.",
            report_path=report_path,
            prom_synth_loaded=prom_synth_loaded,
            generated_at_utc=gen_at,
        )

    raw_scenarios = data.get("scenarios")
    if not isinstance(raw_scenarios, list) or not raw_scenarios:
        return _empty_synthetic_drift_summary(
            status="INVALID",
            reason="Sprint 2 drift report must include a non-empty 'scenarios' list.",
            report_path=report_path,
            prom_synth_loaded=prom_synth_loaded,
            generated_at_utc=gen_at,
        )

    scenarios_out: List[Dict[str, Any]] = []
    for raw_item in raw_scenarios:
        parsed_item, err = _summarize_single_synthetic_scenario(raw_item)
        if parsed_item is None:
            return _empty_synthetic_drift_summary(
                status="INVALID",
                reason=err or "Malformed scenario entry in Sprint 2 drift report.",
                report_path=report_path,
                prom_synth_loaded=prom_synth_loaded,
                generated_at_utc=gen_at,
            )
        scenarios_out.append(parsed_item)

    drifted = [s["scenario_id"] for s in scenarios_out if s["dataset_drift_detected"]]
    disclaimer = exp_meta.get("disclaimer") if isinstance(exp_meta, dict) else None
    return {
        "available": True,
        "provenance": "SYNTHETIC",
        "is_synthetic": True,
        "status": "AVAILABLE",
        "reason": None,
        "report_path": report_path,
        "generated_at_utc": gen_at,
        "disclaimer": disclaimer or "SYNTHETIC EXPERIMENT DATA ONLY: Not live production drift.",
        "scenarios_count": len(scenarios_out),
        "dataset_drift_alert_count": len(drifted),
        "drifted_scenarios": drifted,
        "prometheus_report_loaded": prom_synth_loaded,
        "scenarios": scenarios_out,
    }


def _summarize_baseline_artifact(key: str, path: Path) -> Dict[str, Any]:
    """Read and validate one Stage 1 baseline artifact compactly without fabricating values."""
    rel_path = _relative_repo_label(path)
    if not path.is_file():
        return {
            "available": False,
            "provenance": "UNAVAILABLE",
            "status": "UNAVAILABLE",
            "reason": f"Baseline artifact not found at {path.name}.",
            "artifact_path": rel_path,
        }

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        model_cls = ClassifierBaselineArtifact if key == "classifier" else KMeansBaselineArtifact
        artifact = model_cls.model_validate(raw)
    except Exception as exc:
        return {
            "available": False,
            "provenance": "UNAVAILABLE",
            "status": "INVALID",
            "reason": f"Failed to validate {key} baseline artifact ({type(exc).__name__}).",
            "artifact_path": rel_path,
        }

    prov = artifact.dataset_provenance
    fschema = artifact.feature_schema
    ref_split = prov.get("reference_split") or ("study_area_subset" if key == "kmeans" else None)
    return {
        "available": True,
        "provenance": "BASELINE_REFERENCE",
        "status": "AVAILABLE",
        "reason": None,
        "artifact_path": rel_path,
        "artifact_schema_version": artifact.artifact_schema_version,
        "generated_at_utc": artifact.generated_at_utc,
        "model_name": artifact.model.get("model_name"),
        "model_version": artifact.model.get("model_version"),
        "reference_split": ref_split,
        "reference_sample_count": prov.get("reference_sample_count"),
        "feature_count": fschema.get("feature_count"),
        "dataset_sha256": prov.get("dataset_sha256"),
    }


def get_mlops_baseline_reference_snapshot(
    baseline_paths: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Return compact Stage 1 baseline reference status across classifier and KMeans artifacts."""
    paths = baseline_paths or {
        "classifier": DEFAULT_CLASSIFIER_BASELINE_PATH,
        "kmeans": DEFAULT_KMEANS_BASELINE_PATH,
    }
    artifacts = {
        key: _summarize_baseline_artifact(key, Path(p))
        for key, p in paths.items()
    }
    avail_count = sum(1 for item in artifacts.values() if item["available"])
    total_count = len(artifacts)

    if avail_count == total_count and total_count > 0:
        status = "AVAILABLE"
        reason = None
    elif avail_count > 0:
        missing = [k for k, v in artifacts.items() if not v["available"]]
        status = "PARTIAL"
        reason = f"Unavailable baseline artifact(s): {', '.join(missing)}."
    else:
        status = "UNAVAILABLE"
        reason = "No valid Stage 1 baseline reference artifacts are currently available."

    return {
        "available": avail_count > 0,
        "provenance": "BASELINE_REFERENCE" if avail_count > 0 else "UNAVAILABLE",
        "status": status,
        "reason": reason,
        "artifacts": artifacts,
    }


def get_mlops_summary_snapshot(
    api_health: Dict[str, Any],
    registry_path: Optional[Path] = None,
    report_paths: Optional[Dict[str, Path]] = None,
    baseline_paths: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Compile compact MLOps summary strictly separating LIVE, REGISTRY, BASELINE_REFERENCE, SYNTHETIC, and UNAVAILABLE."""
    prom = get_prometheus_snapshot()
    reg = get_mlops_registry_snapshot(registry_path)
    if report_paths is not None and "sprint2_drift" not in report_paths:
        s2_envelope = {
            "available": False,
            "status": "UNAVAILABLE",
            "report_path": "drift_simulation_summary.json",
            "reason": "Sprint 2 drift report path not configured in caller override.",
            "data": None,
        }
    else:
        s2_envelope = _read_allowlisted_report("sprint2_drift", report_paths)

    classifier_info = next(
        (m for m in reg.get("models", []) if m["model_identifier"] == "village-preparedness-classifier"),
        None,
    )
    champion_version = classifier_info["active_version"] if classifier_info else None
    champion = {
        "provenance": "REGISTRY" if reg.get("available") else "UNAVAILABLE",
        "model_identifier": "village-preparedness-classifier",
        "version": champion_version,
        "status": "production" if champion_version else "UNAVAILABLE",
        "all_active_verified": bool(reg.get("all_active_verified", False)),
    }

    health_with_provenance = {**api_health, "provenance": "LIVE"}
    synthetic_drift = _build_synthetic_drift_simulation_summary(s2_envelope, prom)
    baseline_reference = get_mlops_baseline_reference_snapshot(baseline_paths)

    live_monitoring = {
        "provenance": "LIVE",
        "prometheus_source": prom.get("source"),
        "model_loaded": bool(prom.get("model_loaded")),
        "model_info": prom.get("model_info"),
        "has_live_http_traffic": bool(prom.get("has_live_http_traffic")),
        "has_live_inference_traffic": bool(prom.get("has_live_inference_traffic")),
        "http": prom.get("http"),
        "inference": prom.get("inference"),
        "live_drift": prom.get("live_drift"),
    }

    unavailable_capabilities = {
        "provenance": "UNAVAILABLE",
        "live_feature_drift": {
            "available": False,
            "provenance": "UNAVAILABLE",
            "status": "UNAVAILABLE_NOT_IMPLEMENTED",
            "reason": "Online feature drift tracking on live /api/models/predict traffic is not yet implemented.",
        },
        "live_prediction_drift": {
            "available": False,
            "provenance": "UNAVAILABLE",
            "status": "UNAVAILABLE_NOT_IMPLEMENTED",
            "reason": "Windowed live prediction distribution comparison against Stage 1 baselines is not yet implemented.",
        },
        "ground_truth_label_feedback": {
            "available": False,
            "provenance": "UNAVAILABLE",
            "status": "UNAVAILABLE_NOT_IMPLEMENTED",
            "reason": "Delayed post-cyclone ground-truth outcome ingestion is not implemented.",
        },
    }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": api_health.get("status", "degraded"),
        "api_health": health_with_provenance,
        "champion": champion,
        "live_monitoring": live_monitoring,
        "synthetic_drift_simulation": synthetic_drift,
        "baseline_reference": baseline_reference,
        "unavailable_capabilities": unavailable_capabilities,
        "prometheus": prom,
    }
