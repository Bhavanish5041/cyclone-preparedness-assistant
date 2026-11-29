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
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.models.registry.local_registry import DEFAULT_REGISTRY_PATH, LocalModelRegistry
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
            all_ver_valid = bool(val_checks) and all(c.get("status") == "VALID" for c in val_checks)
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
