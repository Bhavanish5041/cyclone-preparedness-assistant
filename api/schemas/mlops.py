"""Pydantic schemas for read-only Phase 3 MLOps dashboard endpoints."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.monitoring.synthetic_drift import (
    DEFAULT_SCENARIO_ORDER,
    MAX_SYNTHETIC_EXPERIMENT_SAMPLE_SIZE,
    SCENARIO_SPECS,
)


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


class SyntheticDriftScenarioSummary(BaseModel):
    """Bounded summary for a single offline synthetic drift scenario."""

    scenario_id: str
    title: Optional[str] = None
    category: Optional[str] = None
    is_synthetic: bool = True
    provenance: str = "SYNTHETIC"
    reference_sample_count: Optional[int] = None
    current_sample_count: Optional[int] = None
    drift_share: float
    drift_threshold: Optional[float] = None
    dataset_drift_detected: bool
    drifted_features_count: Optional[int] = None
    total_features_evaluated: Optional[int] = None
    max_psi: Optional[float] = None
    mean_psi: Optional[float] = None
    schema_valid: Optional[bool] = None


class SyntheticDriftSimulationSummary(BaseModel):
    """Offline Sprint 2 synthetic drift simulation summary (strictly non-live provenance)."""

    available: bool
    provenance: str = "SYNTHETIC"
    is_synthetic: bool = True
    status: str
    reason: Optional[str] = None
    report_path: str
    generated_at_utc: Optional[str] = None
    disclaimer: Optional[str] = None
    scenarios_count: int = 0
    dataset_drift_alert_count: int = 0
    drifted_scenarios: List[str] = Field(default_factory=list)
    prometheus_report_loaded: bool = False
    scenarios: List[SyntheticDriftScenarioSummary] = Field(default_factory=list)


class BaselineArtifactSummary(BaseModel):
    """Compact summary of a persisted Stage 1 reference baseline JSON artifact."""

    available: bool
    provenance: str
    status: str
    reason: Optional[str] = None
    artifact_path: str
    artifact_schema_version: Optional[str] = None
    generated_at_utc: Optional[str] = None
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    reference_split: Optional[str] = None
    reference_sample_count: Optional[int] = None
    feature_count: Optional[int] = None
    dataset_sha256: Optional[str] = None


class BaselineReferenceSummary(BaseModel):
    """Stage 1 persisted baseline reference artifacts metadata."""

    available: bool
    provenance: str
    status: str
    reason: Optional[str] = None
    artifacts: Dict[str, BaselineArtifactSummary] = Field(default_factory=dict)


class MlopsSummaryResponse(BaseModel):
    """Compact MLOps summary strictly separating LIVE, REGISTRY, BASELINE_REFERENCE, SYNTHETIC, and UNAVAILABLE."""

    generated_at_utc: str
    status: str
    api_health: Dict[str, Any]
    champion: Dict[str, Any]
    live_monitoring: Dict[str, Any]
    synthetic_drift_simulation: SyntheticDriftSimulationSummary
    baseline_reference: BaselineReferenceSummary
    unavailable_capabilities: Dict[str, Any]
    prometheus: Dict[str, Any]


class SyntheticDriftExperimentRequest(BaseModel):
    """Request payload to execute a controlled Stage B synthetic data drift experiment."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: str = Field(
        ...,
        description="Named synthetic drift scenario from SCENARIO_SPECS.",
    )
    sample_size: int = Field(
        default=500,
        ge=1,
        le=MAX_SYNTHETIC_EXPERIMENT_SAMPLE_SIZE,
        description="Synthetic batch size to sample from the Stage 1 reference pool (1..5000).",
    )
    random_seed: int = Field(
        default=42,
        ge=0,
        le=2147483647,
        description="Deterministic random seed controlling sampling and synthetic perturbations.",
    )

    @field_validator("scenario_name")
    @classmethod
    def _validate_scenario_name(cls, value: str) -> str:
        if value not in SCENARIO_SPECS:
            supported = ", ".join(DEFAULT_SCENARIO_ORDER)
            raise ValueError(f"Unsupported synthetic drift scenario '{value}'. Must be one of: {supported}")
        return value

    @field_validator("sample_size", "random_seed", mode="before")
    @classmethod
    def _reject_boolean_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean values are not valid for integer parameters")
        return value


class SyntheticExperimentFeatureResult(BaseModel):
    """Per-feature statistical drift result returned by a Stage B synthetic experiment."""

    feature: str
    feature_type: str
    test_method: str
    status: str
    psi: float
    statistic: float
    p_value: Optional[float] = None
    adjusted_p_value: Optional[float] = None
    correction_method: Optional[str] = None
    drift_detected: bool
    reference_sample_count: int
    current_sample_count: int
    notes: str = ""


class SyntheticDriftExperimentReport(BaseModel):
    """Structured Stage B synthetic drift experiment report with explicit SYNTHETIC_INDUCED provenance."""

    experiment_id: str
    scenario_name: str
    random_seed: int
    sample_size: int
    baseline_identifier: str
    baseline_version: str
    baseline_artifact_checksum: str
    timestamp_utc: str
    provenance: str
    is_synthetic: bool
    disclaimer: str
    evaluation_status: str
    dataset_drift_detected: bool
    drift_share: float
    drift_threshold: float
    min_samples_required: int
    min_evaluated_ratio: float
    correction_method: Optional[str] = None
    requested_features_count: int
    evaluated_feature_count: int
    numerical_features_evaluated: int
    categorical_features_evaluated: int
    insufficient_feature_count: int
    drifted_feature_count: int
    drifted_features: List[str]
    feature_results: List[SyntheticExperimentFeatureResult]
    skipped_features: List[str]
    schema_validation: Dict[str, Any]
    schema_valid: bool
    data_quality_status: str
    data_quality_degradation_detected: bool
    scenario_metadata: Dict[str, Any]
    limitations: List[str]


class SyntheticDriftExperimentSummaryItem(BaseModel):
    """Compact summary entry for a stored Stage B synthetic drift experiment."""

    experiment_id: str
    scenario_name: str
    random_seed: int
    sample_size: int
    timestamp_utc: str
    provenance: str
    is_synthetic: bool
    evaluation_status: str
    dataset_drift_detected: bool
    schema_valid: bool
    data_quality_status: str
    data_quality_degradation_detected: bool
    drift_share: float
    drifted_feature_count: int
    evaluated_feature_count: int
    baseline_identifier: str


class SyntheticDriftExperimentListResponse(BaseModel):
    """Response payload listing bounded stored Stage B synthetic drift experiments."""

    provenance: str
    is_synthetic: bool
    disclaimer: str
    supported_scenarios: List[str]
    total_stored: int
    experiments: List[SyntheticDriftExperimentSummaryItem]
