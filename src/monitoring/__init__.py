"""Model quality monitoring and data/prediction drift auditing module.

Provides schema validation, empirical performance evaluation, statistical drift detection,
and Evidently AI integration hooks for the Cyclone Preparedness Assistant.
"""

# Evidently AI 0.7.23 references pandas.core.dtypes.common.infer_dtype_from_object,
# which was relocated in pandas 3.x. Provide compatibility alias before importing model_quality.
try:
    import pandas.core.dtypes.common as _pd_common
    import pandas._libs.lib as _pd_lib

    if not hasattr(_pd_common, "infer_dtype_from_object"):
        _pd_common.infer_dtype_from_object = _pd_lib.infer_dtype
except Exception:
    pass

from src.monitoring.model_quality import (
    AHP_TARGET_MEANING,
    CATEGORICAL_FEATURES,
    DEFAULT_REPORTS_DIR,
    TARGET_CLASSES,
    ComprehensiveMonitoringReport,
    DataDriftReport,
    EvidentlyExecutionError,
    EvidentlyIntegrationStatus,
    EvidentlyReportGenerator,
    EvidentlyReportResult,
    EvidentlySuiteResult,
    FeatureSchemaValidator,
    ModelQualityEvaluator,
    ModelQualityMetrics,
    ModelQualityMonitor,
    PredictionDriftReport,
    SchemaValidationResult,
    check_evidently_availability,
    compute_data_drift,
    compute_prediction_drift,
    evaluate_model_quality,
    load_model_metadata,
    validate_input_schema,
)

from src.monitoring.prometheus_metrics import (
    HTTP_REQUEST_DURATION_SECONDS,
    HTTP_REQUESTS_TOTAL,
    MODEL_AHP_DISAGREEMENTS_TOTAL,
    MODEL_BOUNDARY_CASES_TOTAL,
    MODEL_INFERENCE_DURATION_SECONDS,
    MODEL_INFERENCE_ERRORS_TOTAL,
    MODEL_INFERENCE_REQUESTS_TOTAL,
    MODEL_INFO,
    MODEL_LOADED,
    MODEL_PREDICTIONS_TIER_TOTAL,
    get_metrics_response,
    get_normalized_endpoint,
    record_http_request,
    record_inference_error,
    record_inference_success,
    set_model_status,
)
from src.monitoring.synthetic_drift import (
    DEFAULT_PHASE3_DRIFT_DIR,
    DEFAULT_SCENARIO_ORDER,
    SCENARIO_SPECS,
    SYNTHETIC_EXPERIMENT_DISCLAIMER,
    DriftScenarioSpec,
    SimulatedBatch,
    SyntheticDriftGenerator,
    load_reference_dataset,
    render_markdown_report,
    run_drift_simulation,
)

__all__ = [
    "AHP_TARGET_MEANING",
    "CATEGORICAL_FEATURES",
    "DEFAULT_REPORTS_DIR",
    "TARGET_CLASSES",
    "ComprehensiveMonitoringReport",
    "DataDriftReport",
    "EvidentlyExecutionError",
    "EvidentlyIntegrationStatus",
    "EvidentlyReportGenerator",
    "EvidentlyReportResult",
    "EvidentlySuiteResult",
    "FeatureSchemaValidator",
    "ModelQualityEvaluator",
    "ModelQualityMetrics",
    "ModelQualityMonitor",
    "PredictionDriftReport",
    "SchemaValidationResult",
    "check_evidently_availability",
    "compute_data_drift",
    "compute_prediction_drift",
    "evaluate_model_quality",
    "load_model_metadata",
    "validate_input_schema",
    "HTTP_REQUEST_DURATION_SECONDS",
    "HTTP_REQUESTS_TOTAL",
    "MODEL_AHP_DISAGREEMENTS_TOTAL",
    "MODEL_BOUNDARY_CASES_TOTAL",
    "MODEL_INFERENCE_DURATION_SECONDS",
    "MODEL_INFERENCE_ERRORS_TOTAL",
    "MODEL_INFERENCE_REQUESTS_TOTAL",
    "MODEL_INFO",
    "MODEL_LOADED",
    "MODEL_PREDICTIONS_TIER_TOTAL",
    "get_metrics_response",
    "get_normalized_endpoint",
    "record_http_request",
    "record_inference_error",
    "record_inference_success",
    "set_model_status",
    "DEFAULT_PHASE3_DRIFT_DIR",
    "DEFAULT_SCENARIO_ORDER",
    "SCENARIO_SPECS",
    "SYNTHETIC_EXPERIMENT_DISCLAIMER",
    "DriftScenarioSpec",
    "SimulatedBatch",
    "SyntheticDriftGenerator",
    "load_reference_dataset",
    "render_markdown_report",
    "run_drift_simulation",
]
