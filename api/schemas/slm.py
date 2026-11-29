"""Pydantic request and response schemas for SLM (Qwen 2.5 0.5B) MLOps endpoints."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class SlmHealthResponse(BaseModel):
    """Live Ollama runtime & Qwen model availability status."""

    provenance: str = "LIVE"
    checked_at_utc: str
    status: str
    provider: str = "ollama"
    base_url: str
    ollama_reachable: bool
    runtime_version: Optional[str] = None
    configured_model: str
    model_installed: bool
    model_digest: Optional[str] = None
    model_digest_short: Optional[str] = None
    quantization: Optional[str] = None
    parameter_size: Optional[str] = None
    model_family: Optional[str] = None
    size_bytes: Optional[int] = None
    size_mb: Optional[float] = None
    last_successful_inference_utc: Optional[str] = None
    last_failed_inference_utc: Optional[str] = None
    last_failure_reason: Optional[str] = None
    installed_model_names: Optional[List[str]] = None
    error: Optional[str] = None
    cached: bool = False


class SlmMetricsResponse(BaseModel):
    """Live SLM operational telemetry and bounded usage drift snapshot."""

    generated_at_utc: str
    provenance: str = "LIVE"
    telemetry: Dict[str, Any]
    drift: Dict[str, Any]


class SlmEvaluationEnvelopeResponse(BaseModel):
    """Latest offline SLM evaluation run wrapped in honest availability envelope."""

    available: bool
    status: str
    provenance: str = "EXPERIMENT"
    reason: Optional[str] = None
    data: Optional[Dict[str, Any]] = None


class SlmEvaluationHistoryResponse(BaseModel):
    """Historical list of SLM benchmark evaluation runs."""

    available: bool
    provenance: str = "EXPERIMENT"
    total_runs: int
    runs: List[Dict[str, Any]] = Field(default_factory=list)
    reason: Optional[str] = None


class SlmEvaluationTriggerRequest(BaseModel):
    """Safe preset-restricted trigger body for asynchronous SLM benchmark execution."""

    preset: Literal["quick_15", "standard_30", "full_60"] = Field(
        default="quick_15",
        description="Safe bounded benchmark preset ('quick_15', 'standard_30', or 'full_60').",
    )
    wandb_mode: Literal["offline", "online", "disabled"] = Field(
        default="offline",
        description="Weights & Biases sync mode ('offline', 'online', or 'disabled').",
    )


class SlmEvaluationJobStatusResponse(BaseModel):
    """Execution progress & outcome status for a background SLM benchmark job."""

    job_id: Optional[str] = None
    status: str
    running: bool
    completed_cases: int = 0
    total_cases: int = 0
    progress_pct: float = 0.0
    current_case_id: Optional[str] = None
    preset: Optional[str] = None
    wandb_mode: Optional[str] = None
    started_at_utc: Optional[str] = None
    finished_at_utc: Optional[str] = None
    result_run_id: Optional[str] = None
    result_status: Optional[str] = None
    error: Optional[str] = None


class SlmEvaluationCompareResponse(BaseModel):
    """Paired delta comparison between two historical SLM evaluation runs."""

    provenance: str = "EXPERIMENT"
    generated_at_utc: str
    run_a: Dict[str, Any]
    run_b: Dict[str, Any]
    deltas_b_minus_a: Dict[str, Optional[float]]
    version_changes: Dict[str, bool]


class SlmOverviewResponse(BaseModel):
    """Unified SLM MLOps overview combining LIVE, EXPERIMENT, W&B, and UNAVAILABLE provenance."""

    generated_at_utc: str
    health: Dict[str, Any]
    telemetry: Dict[str, Any]
    latest_evaluation: Dict[str, Any]
    history_summary: Dict[str, Any]
    drift: Dict[str, Any]
    wandb: Dict[str, Any]
    governance: Dict[str, Any]
    runner_status: Dict[str, Any]
