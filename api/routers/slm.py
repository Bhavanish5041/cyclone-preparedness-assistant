"""SLM (Qwen 2.5 0.5B Instruct) MLOps Monitoring, Benchmark & Governance Endpoints."""

from datetime import datetime, timezone
import os
import secrets
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status

from api.dependencies import get_service
from api.schemas.slm import (
    SlmEvaluationCompareResponse,
    SlmEvaluationEnvelopeResponse,
    SlmEvaluationHistoryResponse,
    SlmEvaluationJobStatusResponse,
    SlmEvaluationTriggerRequest,
    SlmHealthResponse,
    SlmMetricsResponse,
    SlmOverviewResponse,
)
from src.assistant.decision_support import DecisionSupportService
from src.evaluation.slm_evaluator import SLM_REPORTS_ROOT
from src.monitoring.slm_drift import compute_slm_usage_drift_snapshot
from src.monitoring.slm_health import check_slm_health_async
from src.monitoring.slm_runner_service import (
    compare_evaluation_runs,
    get_evaluation_run_detail,
    get_latest_evaluation_envelope,
    get_slm_evaluation_manager,
    get_slm_overview_snapshot,
    list_evaluation_history,
)
from src.monitoring.slm_telemetry import get_slm_prometheus_snapshot
from src.privacy.rbac import AuthPrincipal, authenticate_token, extract_bearer_or_header_token

router = APIRouter(prefix="/mlops/slm", tags=["SLM MLOps Monitoring"])


@router.get(
    "/overview",
    response_model=SlmOverviewResponse,
    summary="Retrieve unified SLM MLOps overview combining LIVE health/telemetry, EXPERIMENT evaluations, W&B sync, and governance",
)
async def get_slm_overview(
    refresh: bool = Query(default=False, description="Force fresh Ollama /api/tags & /api/version metadata probe"),
    service: DecisionSupportService = Depends(get_service),
) -> SlmOverviewResponse:
    snap = await get_slm_overview_snapshot(force_refresh_health=refresh, service=service)
    return SlmOverviewResponse(**snap)


@router.get(
    "/health",
    response_model=SlmHealthResponse,
    summary="Probe local Ollama daemon & Qwen 2.5 0.5B availability (AVAILABLE, UNAVAILABLE, MODEL_NOT_FOUND, UNKNOWN)",
)
async def get_slm_health(
    refresh: bool = Query(default=False, description="Bypass short TTL probe cache"),
) -> SlmHealthResponse:
    health = await check_slm_health_async(force_refresh=refresh)
    return SlmHealthResponse(**health)


@router.get(
    "/metrics",
    response_model=SlmMetricsResponse,
    summary="Retrieve live SLM Prometheus counters/latencies and bounded usage drift signals",
)
def get_slm_metrics() -> SlmMetricsResponse:
    telemetry = get_slm_prometheus_snapshot()
    latest = get_latest_evaluation_envelope()
    drift = compute_slm_usage_drift_snapshot(
        telemetry_snapshot=telemetry,
        latest_eval_report=latest.get("data"),
    )
    return SlmMetricsResponse(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        telemetry=telemetry,
        drift=drift,
    )


@router.get(
    "/evaluations/latest",
    response_model=SlmEvaluationEnvelopeResponse,
    summary="Retrieve latest offline SLM benchmark evaluation report or explicit UNAVAILABLE envelope",
)
def get_latest_slm_evaluation() -> SlmEvaluationEnvelopeResponse:
    return SlmEvaluationEnvelopeResponse(**get_latest_evaluation_envelope())


@router.get(
    "/evaluations",
    response_model=SlmEvaluationHistoryResponse,
    summary="List historical SLM benchmark evaluation runs",
)
def get_slm_evaluation_history() -> SlmEvaluationHistoryResponse:
    return SlmEvaluationHistoryResponse(**list_evaluation_history())


@router.get(
    "/evaluations/compare",
    response_model=SlmEvaluationCompareResponse,
    summary="Compare metrics and prompt/model versions across two SLM evaluation runs",
)
def compare_slm_evaluations(
    run_a: str = Query(..., min_length=3, max_length=80, description="Baseline run_id"),
    run_b: str = Query(..., min_length=3, max_length=80, description="Target run_id"),
) -> SlmEvaluationCompareResponse:
    try:
        comp = compare_evaluation_runs(run_a, run_b, reports_root=SLM_REPORTS_ROOT)
        return SlmEvaluationCompareResponse(**comp)
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err))
    except FileNotFoundError as err:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(err))


def require_mlops_admin_token(
    x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token"),
    x_privacy_token: Optional[str] = Header(default=None, alias="X-Privacy-Token"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> AuthPrincipal:
    """Fail-closed RBAC verification for mutating SLM evaluation triggers."""
    provided = extract_bearer_or_header_token(x_admin_token, x_privacy_token, authorization)
    return authenticate_token(
        provided,
        {"admin", "operator"},
        feature_name="SLM evaluation trigger",
    )


@router.post(
    "/evaluations/run",
    response_model=SlmEvaluationJobStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a safe asynchronous SLM benchmark evaluation job (single-flight locked)",
    dependencies=[Depends(require_mlops_admin_token)],
)
async def start_slm_evaluation_job(
    body: SlmEvaluationTriggerRequest,
    service: DecisionSupportService = Depends(get_service),
) -> SlmEvaluationJobStatusResponse:
    mgr = get_slm_evaluation_manager()
    try:
        job = mgr.start_evaluation(
            preset=body.preset,
            wandb_mode=body.wandb_mode,
            service=service,
        )
        return SlmEvaluationJobStatusResponse(**job)
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(err))
    except RuntimeError as err:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(err))


@router.get(
    "/evaluations/status",
    response_model=SlmEvaluationJobStatusResponse,
    summary="Poll latest SLM background evaluation job progress and status",
)
def get_latest_slm_job_status() -> SlmEvaluationJobStatusResponse:
    mgr = get_slm_evaluation_manager()
    return SlmEvaluationJobStatusResponse(**mgr.get_status())


@router.get(
    "/evaluations/status/{job_id}",
    response_model=SlmEvaluationJobStatusResponse,
    summary="Poll a specific SLM background evaluation job progress and status",
)
def get_slm_job_status_by_id(job_id: str) -> SlmEvaluationJobStatusResponse:
    mgr = get_slm_evaluation_manager()
    return SlmEvaluationJobStatusResponse(**mgr.get_status(job_id=job_id))


@router.get(
    "/evaluations/{run_id}",
    response_model=Dict[str, Any],
    summary="Retrieve complete JSON report for a specific historical SLM evaluation run",
)
def get_slm_evaluation_detail(run_id: str) -> Dict[str, Any]:
    try:
        detail = get_evaluation_run_detail(run_id, reports_root=SLM_REPORTS_ROOT)
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err))
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Evaluation run '{run_id}' not found.")
    return detail
