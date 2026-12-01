"""Read-only MLOps Monitoring, Experiment, Registry, and Governance endpoints (Sprint 5)."""

import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import httpx
from fastapi import APIRouter, Depends, Request

from api.dependencies import get_model, get_service
from api.schemas.mlops import (
    MlopsExperimentsResponse,
    MlopsInfrastructureResponse,
    MlopsOverviewResponse,
    MlopsRegistryResponse,
)
from src.assistant.decision_support import DecisionSupportService
from src.models.load_registered_model import RegisteredModelContainer
from src.monitoring.mlops_dashboard import (
    get_mlops_experiments_snapshot,
    get_mlops_overview_snapshot,
    get_mlops_registry_snapshot,
)
from src.monitoring.prometheus_metrics import get_prometheus_snapshot

router = APIRouter(prefix="/mlops", tags=["MLOps Monitoring & Governance"])


def _build_api_health_summary(
    service: DecisionSupportService,
    model: Optional[RegisteredModelContainer],
) -> Dict[str, Any]:
    return {
        "status": "healthy" if (len(service.ranked_df) > 0 and model is not None) else "degraded",
        "dataset_loaded": len(service.ranked_df) > 0,
        "total_units": len(service.ranked_df),
        "model_loaded": model is not None,
        "model_artifact_name": "village-preparedness-classifier" if model else None,
        "model_artifact_version": model.artifact_version if model else None,
        "feature_count": len(model.features) if model else 26,
    }


@router.get(
    "/overview",
    response_model=MlopsOverviewResponse,
    summary="Read-only MLOps overview combining live health, registry, and Phase 3 experiment summaries",
)
def get_mlops_overview(
    service: DecisionSupportService = Depends(get_service),
    model: Optional[RegisteredModelContainer] = Depends(get_model),
) -> MlopsOverviewResponse:
    """Return structured MLOps status with explicit provenance tags (LIVE, REGISTRY, EXPERIMENT, SYNTHETIC, UNAVAILABLE)."""
    health = _build_api_health_summary(service, model)
    return MlopsOverviewResponse(**get_mlops_overview_snapshot(api_health=health))


@router.get(
    "/experiments",
    response_model=MlopsExperimentsResponse,
    summary="Retrieve allowlisted Sprint 2 drift, Sprint 3 degradation, and Sprint 4 retraining/challenger reports",
)
def get_mlops_experiments() -> MlopsExperimentsResponse:
    """Return structured Phase 3 experiment reports without allowing arbitrary filesystem access."""
    return MlopsExperimentsResponse(**get_mlops_experiments_snapshot())


@router.get(
    "/registry",
    response_model=MlopsRegistryResponse,
    summary="Retrieve read-only multi-version model registry catalog and SHA256 artifact checks",
)
def get_mlops_registry() -> MlopsRegistryResponse:
    """Return all registered model versions, statuses, metadata, and SHA256 verification checks."""
    return MlopsRegistryResponse(**get_mlops_registry_snapshot())


@router.get(
    "/infrastructure",
    response_model=MlopsInfrastructureResponse,
    summary="Retrieve live in-process Prometheus operational metrics and API readiness",
)
async def get_mlops_infrastructure(
    request: Request,
    service: DecisionSupportService = Depends(get_service),
    model: Optional[RegisteredModelContainer] = Depends(get_model),
) -> MlopsInfrastructureResponse:
    """Return live HTTP/inference Prometheus counters, latency averages, and API health."""
    ollama_accessible = False
    ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    try:
        async with httpx.AsyncClient(timeout=0.5) as client:
            r = await client.get(f"{ollama_url}/api/tags")
            ollama_accessible = r.status_code == 200
    except Exception:
        ollama_accessible = False

    health = _build_api_health_summary(service, model)
    health["ollama_accessible"] = ollama_accessible
    return MlopsInfrastructureResponse(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        api_health=health,
        prometheus=get_prometheus_snapshot(),
    )


@router.get(
    "/summary",
    summary="Compact MLOps summary combining health, active model, drift share, and Prometheus metrics",
)
def get_mlops_summary(
    service: DecisionSupportService = Depends(get_service),
    model: Optional[RegisteredModelContainer] = Depends(get_model),
) -> Dict[str, Any]:
    """Return a compact JSON summary for Grafana Infinity/JSON panels and quick health checks."""
    health = _build_api_health_summary(service, model)
    overview = get_mlops_overview_snapshot(api_health=health)
    experiments = get_mlops_experiments_snapshot()
    drift_summary = experiments.get("drift_simulation") or {}
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": health["status"],
        "api_health": health,
        "champion": overview.get("champion"),
        "latest_drift_simulation": {
            "available": drift_summary.get("available", False),
            "scenarios_count": drift_summary.get("scenarios_count", 0),
            "scenarios": drift_summary.get("scenarios", []),
        },
        "prometheus": get_prometheus_snapshot(),
    }
