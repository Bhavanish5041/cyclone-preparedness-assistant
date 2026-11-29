"""Pydantic schemas for read-only Phase 3 MLOps dashboard endpoints."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ReportEnvelope(BaseModel):
    """Explicit envelope wrapping allowlisted Phase 3 report payloads."""

    available: bool
    status: str
    report_path: str
    reason: Optional[str] = None
    data: Optional[Dict[str, Any]] = None


class MlopsExperimentsResponse(BaseModel):
    """Structured Sprint 2, Sprint 3, and Sprint 4 experiment reports."""

    generated_at_utc: str
    sprint2_drift: ReportEnvelope
    sprint3_degradation: ReportEnvelope
    sprint4_retraining_trigger: ReportEnvelope
    sprint4_champion_challenger: ReportEnvelope
    sprint4_candidate_gates: ReportEnvelope


class MlopsRegistryResponse(BaseModel):
    """Read-only multi-version registry catalog with SHA256 artifact checks."""

    available: bool
    provenance: str = "REGISTRY"
    reason: Optional[str] = None
    registry_version: Optional[str] = None
    updated_at_utc: Optional[str] = None
    all_active_verified: bool
    models: List[Dict[str, Any]] = Field(default_factory=list)


class MlopsInfrastructureResponse(BaseModel):
    """Live in-process API health and Prometheus metric snapshot."""

    generated_at_utc: str
    provenance: str = "LIVE"
    api_health: Dict[str, Any]
    prometheus: Dict[str, Any]
    external_prometheus_note: str = (
        "Counters and histograms reflect live in-process FastAPI Prometheus registry since service startup."
    )


class MlopsOverviewResponse(BaseModel):
    """Executive MLOps overview distinguishing LIVE, REGISTRY, EXPERIMENT, SYNTHETIC, and UNAVAILABLE."""

    generated_at_utc: str
    champion: Dict[str, Any]
    candidates: List[Dict[str, Any]]
    quality_gates: Dict[str, Any]
    data_quality: Dict[str, Any]
    drift_status: Dict[str, Any]
    retraining_trigger: Dict[str, Any]
    last_experiment_runs: Dict[str, Optional[str]]
    live_infrastructure: Dict[str, Any]
    pipeline_status: Dict[str, bool]
