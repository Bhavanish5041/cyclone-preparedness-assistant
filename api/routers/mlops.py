"""Read-only MLOps Monitoring, Experiment, Registry, and Governance endpoints (Sprint 5)."""

import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import ValidationError

from api.dependencies import get_model, get_service
from api.schemas.mlops import (
    MlopsExperimentsResponse,
    MlopsInfrastructureResponse,
    MlopsOverviewResponse,
    MlopsRegistryResponse,
    MlopsSummaryResponse,
    SyntheticDriftExperimentListResponse,
    SyntheticDriftExperimentReport,
    SyntheticDriftExperimentRequest,
)
from src.assistant.decision_support import DecisionSupportService
from src.models.load_registered_model import RegisteredModelContainer
from src.monitoring.mlops_dashboard import (
    get_mlops_experiments_snapshot,
    get_mlops_overview_snapshot,
    get_mlops_registry_snapshot,
    get_mlops_summary_snapshot,
)
from src.monitoring.prometheus_metrics import (
    get_prometheus_snapshot,
    record_synthetic_drift_experiment_failure,
    record_synthetic_drift_experiment_success,
)
from src.monitoring.synthetic_drift import (
    DEFAULT_SCENARIO_ORDER,
    MAX_STORED_SYNTHETIC_EXPERIMENTS,
    SYNTHETIC_EXPERIMENT_DISCLAIMER,
    SYNTHETIC_INDUCED_PROVENANCE,
    CorruptStoredExperimentError,
    InvalidExperimentIdError,
    SyntheticExperimentDependencyError,
    get_synthetic_drift_experiment_store,
    run_controlled_synthetic_drift_experiment,
)
from src.privacy.rbac import require_roles

logger = logging.getLogger("cyclone_api.mlops")
router = APIRouter(prefix="/mlops", tags=["MLOps Monitoring & Governance"])

_require_drift_experiment_trigger = Depends(
    require_roles({"admin", "operator"}, feature_name="Synthetic drift experiment trigger")
)
_ABS_PATH_PATTERN = re.compile(r"(?:^|[\s'\"(])(?:/[^\s'\")]+|[A-Za-z]:\\)")


def _sanitize_client_error(message: str, fallback: str) -> str:
    """Ensure exception strings returned to HTTP clients never contain host paths or tracebacks."""
    if not message or "\n" in message or _ABS_PATH_PATTERN.search(message):
        return fallback
    return message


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
    from src.monitoring.slm_health import is_slm_enabled
    if is_slm_enabled():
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
    response_model=MlopsSummaryResponse,
    summary="Compact MLOps summary separating live metrics, Stage 1 baselines, synthetic drift, and unavailable capabilities",
)
def get_mlops_summary(
    service: DecisionSupportService = Depends(get_service),
    model: Optional[RegisteredModelContainer] = Depends(get_model),
) -> MlopsSummaryResponse:
    """Return a compact, provenance-separated MLOps summary without conflating synthetic drift with live monitoring."""
    health = _build_api_health_summary(service, model)
    return MlopsSummaryResponse(**get_mlops_summary_snapshot(api_health=health))


@router.post(
    "/drift/experiments",
    response_model=SyntheticDriftExperimentReport,
    status_code=status.HTTP_201_CREATED,
    summary="Run a controlled synthetic drift experiment against the persisted Stage 1 baseline",
    dependencies=[_require_drift_experiment_trigger],
    responses={
        401: {"description": "Missing or invalid administrative/operator RBAC token"},
        403: {"description": "Insufficient permissions or RBAC tokens not configured"},
        422: {"description": "Invalid synthetic drift scenario or parameter bounds"},
        500: {"description": "Unexpected synthetic drift experiment storage or execution failure"},
        503: {"description": "Persisted Stage 1 baseline or reference dataset unavailable or invalid"},
    },
)
def run_synthetic_drift_experiment_endpoint(
    payload: SyntheticDriftExperimentRequest,
) -> SyntheticDriftExperimentReport:
    """Execute one controlled synthetic drift experiment with explicit SYNTHETIC_INDUCED provenance."""
    store = get_synthetic_drift_experiment_store()
    try:
        report = run_controlled_synthetic_drift_experiment(
            scenario_name=payload.scenario_name,
            sample_size=payload.sample_size,
            random_seed=payload.random_seed,
            store=store,
        )
        validated_response = SyntheticDriftExperimentReport(**report)
    except SyntheticExperimentDependencyError as exc:
        logger.warning("Synthetic drift experiment dependency error: %s", exc)
        record_synthetic_drift_experiment_failure(
            payload.scenario_name,
            reason="dependency_unavailable",
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Required Stage 1 baseline or reference dataset dependency is unavailable or failed integrity verification.",
        ) from exc
    except CorruptStoredExperimentError as exc:
        logger.error("Synthetic drift experiment storage error: %s", exc)
        record_synthetic_drift_experiment_failure(
            payload.scenario_name,
            reason="storage_error",
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist synthetic drift experiment report safely.",
        ) from exc
    except ValueError as exc:
        logger.warning("Invalid synthetic drift experiment parameters: %s", exc)
        record_synthetic_drift_experiment_failure(
            payload.scenario_name,
            reason="validation_error",
        )
        raise HTTPException(
            status_code=422,
            detail=_sanitize_client_error(
                str(exc),
                fallback="Invalid synthetic drift experiment request parameters.",
            ),
        ) from exc
    except Exception as exc:
        logger.error("Unexpected synthetic drift experiment execution error (%s): %s", type(exc).__name__, exc)
        record_synthetic_drift_experiment_failure(
            payload.scenario_name,
            reason="unexpected_error",
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected error executing controlled synthetic drift experiment.",
        ) from exc

    record_synthetic_drift_experiment_success(report)
    return validated_response


@router.get(
    "/drift/experiments",
    response_model=SyntheticDriftExperimentListResponse,
    summary="List stored controlled synthetic drift experiments",
    responses={
        422: {"description": "Invalid pagination query parameter"},
        503: {"description": "Experiment store directory unavailable or invalid"},
    },
)
def list_synthetic_drift_experiments(
    limit: int = Query(default=20, ge=1, le=MAX_STORED_SYNTHETIC_EXPERIMENTS),
) -> SyntheticDriftExperimentListResponse:
    """Return bounded summaries of stored synthetic drift experiments separated from live drift monitoring."""
    store = get_synthetic_drift_experiment_store()
    try:
        summaries = store.list_summaries(limit=limit)
    except CorruptStoredExperimentError as exc:
        logger.error("Failed to access synthetic drift experiment store: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Synthetic drift experiment store is currently unavailable.",
        ) from exc
    return SyntheticDriftExperimentListResponse(
        provenance=SYNTHETIC_INDUCED_PROVENANCE,
        is_synthetic=True,
        disclaimer=SYNTHETIC_EXPERIMENT_DISCLAIMER,
        supported_scenarios=list(DEFAULT_SCENARIO_ORDER),
        total_stored=len(summaries),
        experiments=summaries,
    )


@router.get(
    "/drift/experiments/{experiment_id}",
    response_model=SyntheticDriftExperimentReport,
    summary="Fetch a stored controlled synthetic drift experiment report by ID",
    responses={
        400: {"description": "Invalid synthetic experiment_id format"},
        404: {"description": "Synthetic drift experiment not found"},
        500: {"description": "Stored synthetic drift experiment report is corrupted or invalid"},
    },
)
def get_synthetic_drift_experiment(experiment_id: str) -> SyntheticDriftExperimentReport:
    """Retrieve one previously executed Stage B synthetic drift experiment report by validated ID."""
    store = get_synthetic_drift_experiment_store()
    try:
        report = store.get(experiment_id)
    except InvalidExperimentIdError as exc:
        logger.warning("Rejected invalid synthetic drift experiment ID lookup: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid experiment_id format. Expected 'exp_synth_<12-32 hex chars>'.",
        ) from exc
    except CorruptStoredExperimentError as exc:
        logger.error("Corrupted stored synthetic drift experiment %s: %s", experiment_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Stored synthetic drift experiment report is corrupted or failed integrity verification.",
        ) from exc
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Synthetic drift experiment '{experiment_id}' not found.",
        )
    try:
        return SyntheticDriftExperimentReport(**report)
    except (ValidationError, TypeError, ValueError) as exc:
        logger.error("Stored report schema validation failed for %s: %s", experiment_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Stored synthetic drift experiment report failed schema verification.",
        ) from exc
