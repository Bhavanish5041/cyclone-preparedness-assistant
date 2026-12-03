"""Model quality monitoring, schema validation, and drift auditing module.

Implements Phase 2 production monitoring requirements:
- Loading model metadata and provenance tracking.
- Strict inference input schema validation (feature presence, strict ordering, data types, nulls, infs).
- Comprehensive model quality evaluation (accuracy, precision, recall, F1, confusion matrix,
  class imbalance, Brier score, log loss, probability distributions, boundary cases,
  and AHP agreement consistency).
- Statistical data drift auditing (Kolmogorov-Smirnov tests, Wasserstein distance, Population Stability Index).
- Prediction distribution drift auditing (probability simplex shifts, argmax class distribution divergence).
- Evidently AI integration bridge and fallback reporting.
- Structured Pydantic report generation with timestamps, artifact versions, and alerts.

NOTE: This module strictly isolates monitoring and auditing from prediction logic.
It does NOT modify any AHP formulas, K-Means archetypes, or priority-band rules.
"""

from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import uuid

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.stats import chi2_contingency, false_discovery_control, fisher_exact, ks_2samp, wasserstein_distance
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

logger = logging.getLogger(__name__)

# Canonical paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_DIR = Path(os.environ.get("CYCLONE_MODEL_DIR", PROJECT_ROOT / "models"))
DEFAULT_METADATA_PATH = DEFAULT_MODEL_DIR / "logistic_regression_metadata.json"
DEFAULT_PIPELINE_PATH = DEFAULT_MODEL_DIR / "logistic_regression_tier.joblib"
DEFAULT_ENCODER_PATH = DEFAULT_MODEL_DIR / "label_encoder.joblib"
DEFAULT_REPORTS_DIR = Path(os.environ.get("MONITORING_REPORTS_DIR", PROJECT_ROOT / "reports/model_monitoring"))

# Canonical feature groups and target definition
CATEGORICAL_FEATURES = ["has_pucca_road", "has_major_district_road", "bus_connectivity"]
TARGET_CLASSES = ["High", "Low", "Medium"]
DEFAULT_MIN_DRIFT_SAMPLES = 20
DEFAULT_PSI_ALERT_THRESHOLD = 0.25
DEFAULT_MIN_EVALUATED_RATIO = 0.5
DEFAULT_CORRECTION_METHOD = "benjamini_hochberg"
AHP_TARGET_MEANING = (
    "AHP-derived village preparedness tiers (High, Medium, Low) reflecting composite physical, "
    "social, and infrastructural readiness. Deterministic AHP assessments serve as the baseline ground truth. "
    "Logistic Regression outputs provide calibrated tier probabilities for granular boundary case detection, "
    "NOT physical cyclone-risk or hazard prediction."
)

# Optional Evidently AI imports with dual legacy/modern resolution
try:
    from evidently.report import Report
    from evidently.metric_preset import ClassificationPreset, DataDriftPreset, DataQualityPreset, TargetDriftPreset
    from evidently.pipeline.column_mapping import ColumnMapping
    EVIDENTLY_AVAILABLE = True
    EVIDENTLY_IMPORT_ERROR = None
except ImportError:
    try:
        from evidently.legacy.report import Report
        from evidently.legacy.metric_preset import ClassificationPreset, DataDriftPreset, DataQualityPreset, TargetDriftPreset
        from evidently.legacy.pipeline.column_mapping import ColumnMapping
        EVIDENTLY_AVAILABLE = True
        EVIDENTLY_IMPORT_ERROR = None
    except ImportError as _e:
        Report = None  # type: ignore
        DataQualityPreset = None  # type: ignore
        DataDriftPreset = None  # type: ignore
        ClassificationPreset = None  # type: ignore
        TargetDriftPreset = None  # type: ignore
        ColumnMapping = None  # type: ignore
        EVIDENTLY_AVAILABLE = False
        EVIDENTLY_IMPORT_ERROR = str(_e)


# =============================================================================
# Structured Pydantic Schemas for Monitoring Outputs
# =============================================================================

class SchemaValidationResult(BaseModel):
    """Result of inference input schema validation."""

    is_valid: bool = Field(..., description="Whether input strictly conforms to model schema")
    total_records: int = Field(..., description="Number of evaluated input records")
    expected_feature_count: int = Field(26, description="Number of expected features")
    received_feature_count: int = Field(..., description="Number of features present in input")
    missing_features: List[str] = Field(default_factory=list, description="Required features missing from input")
    extra_features: List[str] = Field(default_factory=list, description="Unrecognized extra columns")
    order_matches_strictly: bool = Field(..., description="Whether column sequence exactly matches training order")
    invalid_dtypes: Dict[str, str] = Field(default_factory=dict, description="Columns with non-numeric data types")
    null_counts: Dict[str, int] = Field(default_factory=dict, description="Counts of NaN/None values per column")
    infinite_counts: Dict[str, int] = Field(default_factory=dict, description="Counts of +/-Inf values per column")
    warnings: List[str] = Field(default_factory=list, description="Non-fatal warnings")
    errors: List[str] = Field(default_factory=list, description="Fatal validation errors")


class ModelQualityMetrics(BaseModel):
    """Empirical quality metrics evaluated against ground-truth or reference labels."""

    sample_size: int = Field(..., description="Evaluation sample size")
    accuracy: float = Field(..., description="Overall classification accuracy")
    macro_precision: float = Field(..., description="Unweighted mean precision across classes")
    weighted_precision: float = Field(..., description="Support-weighted precision across classes")
    macro_recall: float = Field(..., description="Unweighted mean recall across classes")
    weighted_recall: float = Field(..., description="Support-weighted recall across classes")
    macro_f1: float = Field(..., description="Unweighted mean F1 score across classes")
    weighted_f1: float = Field(..., description="Support-weighted F1 score across classes")
    per_class_metrics: Dict[str, Dict[str, float]] = Field(
        ..., description="Precision, recall, f1-score, and support per class"
    )
    confusion_matrix: Dict[str, Any] = Field(
        ..., description="Confusion matrix labels and 2D integer count matrix"
    )
    class_balance: Dict[str, float] = Field(
        ..., description="Fraction of records belonging to each class in evaluation sample"
    )
    brier_scores: Optional[Dict[str, float]] = Field(
        None, description="Brier score loss per class (lower is better, 0.0 is perfect)"
    )
    log_loss_value: Optional[float] = Field(
        None, description="Multinomial cross-entropy log loss (lower is better)"
    )
    boundary_case_count: Optional[int] = Field(
        None, description="Number of boundary cases (prob margin < 0.10 or max prob < 0.60)"
    )
    boundary_case_ratio: Optional[float] = Field(
        None, description="Ratio of boundary cases to total sample size"
    )
    ahp_agreement_rate: Optional[float] = Field(
        None, description="Proportion of cases where predicted tier agrees with AHP tier"
    )
    disagreement_counts: Optional[Dict[str, int]] = Field(
        None, description="Breakdown of specific off-diagonal disagreement transitions"
    )


class FeatureDriftResult(BaseModel):
    """Distribution drift result for a single candidate feature."""

    feature_name: str
    feature_type: str = Field("numerical", description="Feature statistical type: 'numerical' or 'categorical'")
    test_method: str = Field("two_sample_kolmogorov_smirnov", description="Statistical test used")
    statistic: float = Field(..., description="Primary test statistic (KS D, Chi-square, or Fisher odds ratio)")
    p_value: float = Field(..., description="Raw statistical p-value")
    adjusted_p_value: Optional[float] = Field(
        None, description="Multiple-testing adjusted p-value / FDR q-value when correction is enabled"
    )
    correction_method: Optional[str] = Field(
        None, description="Multiple-testing correction applied (e.g. 'benjamini_hochberg')"
    )
    wasserstein_distance: float = Field(0.0, description="First Wasserstein distance (0.0 for categorical features)")
    psi: float = Field(0.0, description="Population Stability Index (quantile continuous or discrete categorical)")
    drift_detected: bool = Field(..., description="Whether statistical drift threshold was crossed")
    significance_level: float = Field(0.05, description="Significance threshold alpha")
    status: str = Field("EVALUATED", description="'EVALUATED', 'INSUFFICIENT_SAMPLES', or 'SKIPPED_INVALID'")
    reference_sample_count: int = Field(0, description="Valid non-null finite samples in reference")
    current_sample_count: int = Field(0, description="Valid non-null finite samples in current")
    notes: Optional[str] = Field(None, description="Diagnostic note for constant/small-sample/missing edge cases")


class DataDriftReport(BaseModel):
    """Aggregate dataset-level feature drift report."""

    total_features_evaluated: int
    drifted_features_count: int
    drift_share: float = Field(..., description="Proportion of features displaying significant drift")
    dataset_drift_detected: bool = Field(..., description="True if drift_share exceeds drift_threshold")
    drift_threshold: float = Field(0.33, description="Dataset-level drift alert threshold (default: 33%)")
    correction_method: Optional[str] = Field(
        None, description="Multiple-testing correction applied across hypothesis tests"
    )
    status: str = Field("EVALUATED", description="'EVALUATED' or 'INSUFFICIENT_SAMPLES'")
    min_samples_required: int = Field(DEFAULT_MIN_DRIFT_SAMPLES, description="Minimum valid samples required before raising drift alerts")
    min_evaluated_ratio: float = Field(
        DEFAULT_MIN_EVALUATED_RATIO, description="Minimum fraction of requested features required to declare dataset drift"
    )
    requested_features_count: int = Field(0, description="Total number of requested features")
    insufficient_features_count: int = Field(
        0, description="Number of requested features skipped or marked INSUFFICIENT_SAMPLES"
    )
    reference_sample_count: int = Field(0, description="Row count of reference dataset")
    current_sample_count: int = Field(0, description="Row count of current dataset")
    numerical_features_evaluated: int = Field(0, description="Number of numerical features evaluated")
    categorical_features_evaluated: int = Field(0, description="Number of categorical features evaluated")
    skipped_features: Dict[str, str] = Field(default_factory=dict, description="Features skipped and reasons")
    per_feature_drift: Dict[str, FeatureDriftResult]


class PredictionDriftReport(BaseModel):
    """Model output and probability prediction drift report."""

    sample_size_reference: int
    sample_size_current: int
    probability_drift: Dict[str, Dict[str, float]] = Field(
        ..., description="KS statistic, p-value, and Wasserstein distance per class probability column"
    )
    class_distribution_reference: Dict[str, float] = Field(
        ..., description="Reference split predicted class share"
    )
    class_distribution_current: Dict[str, float] = Field(
        ..., description="Current split predicted class share"
    )
    population_stability_index: Dict[str, float] = Field(
        ..., description="PSI per class probability distribution"
    )
    prediction_drift_detected: bool = Field(
        ..., description="Whether any class probability or output distribution exhibits significant shift"
    )


class EvidentlyIntegrationStatus(BaseModel):
    """Status and configuration for Evidently AI integration."""

    installed: bool
    version: Optional[str] = None
    status_message: str
    supported_presets: List[str] = Field(
        default_factory=lambda: [
            "DataQualityPreset",
            "DataDriftPreset",
            "ClassificationPreset",
            "TargetDriftPreset",
        ]
    )
    proposed_pip_dependency: str = "evidently==0.7.23"


class EvidentlyReportResult(BaseModel):
    """Result and metadata for an individual Evidently report."""

    report_type: str = Field(..., description="Report type: data_quality, feature_drift, prediction_drift, or classification_performance")
    status: str = Field(..., description="'success' or 'failed'")
    html_path: Optional[str] = Field(None, description="Path to generated HTML report file")
    json_path: Optional[str] = Field(None, description="Path to generated JSON report file")
    error_message: Optional[str] = Field(None, description="Error message if generation failed")
    generated_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    target_description: Optional[str] = Field(None, description="Clear description of evaluation target")
    summary_metrics: Dict[str, Any] = Field(default_factory=dict, description="Key summary metrics extracted from report")


class EvidentlySuiteResult(BaseModel):
    """Container for multi-report Evidently monitoring execution."""

    evidently_version: str
    status: str = Field(..., description="'success', 'partial', or 'failed'")
    output_directory: str
    reports: Dict[str, EvidentlyReportResult] = Field(default_factory=dict)
    generated_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ComprehensiveMonitoringReport(BaseModel):
    """Full structured monitoring output for deployment pipelines and dashboards."""

    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    model_artifact: str = "logistic_regression_tier.joblib"
    model_version_metadata: Dict[str, Any] = Field(default_factory=dict)
    schema_validation: SchemaValidationResult
    quality_metrics: Optional[ModelQualityMetrics] = None
    data_drift: Optional[DataDriftReport] = None
    prediction_drift: Optional[PredictionDriftReport] = None
    evidently_status: EvidentlyIntegrationStatus
    active_alerts: List[str] = Field(default_factory=list)
    evidently_suite: Optional[EvidentlySuiteResult] = Field(
        None, description="Detailed Evidently AI suite results when run_evidently is True"
    )


class EvidentlyExecutionError(RuntimeError):
    """Raised when Evidently report execution fails or Evidently is unavailable."""

    pass


# =============================================================================
# Helper Functions & Core Implementations
# =============================================================================

def load_model_metadata(metadata_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load and validate the serialized logistic regression metadata JSON.

    Args:
        metadata_path: Optional path to JSON metadata file. Defaults to models/logistic_regression_metadata.json.

    Returns:
        Dictionary containing verified model provenance and hyperparameters.
    """
    path = metadata_path or DEFAULT_METADATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Model metadata not found at {path}")

    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Basic structural check
    required_keys = ["model_artifact", "features", "target", "validation_results"]
    for key in required_keys:
        if key not in meta:
            raise KeyError(f"Metadata file {path} missing required auditing field: {key}")

    return meta


class FeatureSchemaValidator:
    """Validates inference input schemas against strict model specifications."""

    def __init__(self, metadata_path: Optional[Path] = None):
        self.metadata = load_model_metadata(metadata_path)
        self.expected_features: List[str] = self.metadata["features"]

    def validate(self, df: pd.DataFrame, strict_order: bool = True) -> SchemaValidationResult:
        """Validate input DataFrame feature names, ordering, nulls, and types.

        Args:
            df: Input feature DataFrame.
            strict_order: Whether column sequence must match training feature order exactly.

        Returns:
            SchemaValidationResult summarizing issues found.
        """
        received_cols = list(df.columns)
        missing = [f for f in self.expected_features if f not in received_cols]
        extra = [c for c in received_cols if c not in self.expected_features]

        # Check strict ordering among present expected features
        order_matches = True
        if not missing and strict_order:
            order_matches = received_cols[: len(self.expected_features)] == self.expected_features

        # Check data types, nulls, infs on expected features present
        invalid_dtypes: Dict[str, str] = {}
        null_counts: Dict[str, int] = {}
        inf_counts: Dict[str, int] = {}
        warnings: List[str] = []
        errors: List[str] = []

        if missing:
            errors.append(
                f"Missing {len(missing)} required model features: {missing}. "
                "Ensure candidate feature engineering has been applied before inference."
            )

        if extra:
            warnings.append(
                f"Input contains {len(extra)} extra unmodeled columns (e.g. {extra[:3]}). "
                "These will be ignored if strict extraction is used."
            )

        for feat in self.expected_features:
            if feat in df.columns:
                col_series = df[feat]
                # Type check: must be numeric
                if not pd.api.types.is_numeric_dtype(col_series):
                    invalid_dtypes[feat] = str(col_series.dtype)
                    errors.append(f"Feature '{feat}' has non-numeric dtype '{col_series.dtype}'")

                # Null check
                n_nulls = int(col_series.isna().sum())
                if n_nulls > 0:
                    null_counts[feat] = n_nulls
                    errors.append(f"Feature '{feat}' contains {n_nulls} missing (NaN/None) values")

                # Infinite check
                if pd.api.types.is_numeric_dtype(col_series):
                    n_infs = int(np.isinf(col_series.to_numpy(dtype=float, na_value=0.0)).sum())
                    if n_infs > 0:
                        inf_counts[feat] = n_infs
                        errors.append(f"Feature '{feat}' contains {n_infs} infinite (+/-Inf) values")

        if not order_matches and not missing:
            warnings.append(
                "Feature column sequence differs from fit order. Scikit-learn Pipeline "
                "will raise an exception unless columns are reordered."
            )

        is_valid = len(errors) == 0

        return SchemaValidationResult(
            is_valid=is_valid,
            total_records=len(df),
            expected_feature_count=len(self.expected_features),
            received_feature_count=len(received_cols),
            missing_features=missing,
            extra_features=extra,
            order_matches_strictly=order_matches,
            invalid_dtypes=invalid_dtypes,
            null_counts=null_counts,
            infinite_counts=inf_counts,
            warnings=warnings,
            errors=errors,
        )

    def extract_and_align(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract and reorder expected 26 features strictly in fit order.

        Args:
            df: Input DataFrame containing at least the 26 expected features.

        Returns:
            DataFrame with exactly 26 columns in canonical order.

        Raises:
            ValueError: If schema validation fails with fatal errors.
        """
        val_result = self.validate(df, strict_order=False)
        if not val_result.is_valid:
            raise ValueError(
                f"Cannot extract and align features: Input schema validation failed with {len(val_result.errors)} errors: "
                + "; ".join(val_result.errors[:3])
            )

        return df[self.expected_features].copy()


def validate_input_schema(
    df: pd.DataFrame,
    metadata_path: Optional[Path] = None,
    strict_order: bool = True,
) -> SchemaValidationResult:
    """Convenience function to validate an input DataFrame against model schema."""
    validator = FeatureSchemaValidator(metadata_path)
    return validator.validate(df, strict_order=strict_order)


class ModelQualityEvaluator:
    """Evaluates classification performance, calibration, boundary cases, and AHP consistency."""

    def __init__(self, class_names: Optional[List[str]] = None):
        self.class_names = class_names or ["High", "Low", "Medium"]

    def evaluate(
        self,
        y_true: Union[pd.Series, np.ndarray, List[str]],
        y_pred: Union[pd.Series, np.ndarray, List[str]],
        y_probs: Optional[np.ndarray] = None,
    ) -> ModelQualityMetrics:
        """Compute comprehensive performance and quality metrics.

        Args:
            y_true: Ground truth or reference AHP tiers.
            y_pred: Model predicted tiers.
            y_probs: Optional Nx3 matrix of predicted class probabilities aligned to sorted class_names.

        Returns:
            ModelQualityMetrics model.
        """
        y_t = np.array(y_true).astype(str)
        y_p = np.array(y_pred).astype(str)

        if len(y_t) != len(y_p):
            raise ValueError(f"Length mismatch: len(y_true)={len(y_t)} vs len(y_pred)={len(y_p)}")

        sample_size = len(y_t)
        if sample_size == 0:
            raise ValueError("Cannot evaluate model quality on empty dataset")

        acc = float(accuracy_score(y_t, y_p))
        macro_p = float(precision_score(y_t, y_p, labels=self.class_names, average="macro", zero_division=0))
        wtd_p = float(precision_score(y_t, y_p, labels=self.class_names, average="weighted", zero_division=0))
        macro_r = float(recall_score(y_t, y_p, labels=self.class_names, average="macro", zero_division=0))
        wtd_r = float(recall_score(y_t, y_p, labels=self.class_names, average="weighted", zero_division=0))
        macro_f1 = float(f1_score(y_t, y_p, labels=self.class_names, average="macro", zero_division=0))
        wtd_f1 = float(f1_score(y_t, y_p, labels=self.class_names, average="weighted", zero_division=0))

        # Per-class report
        clf_dict = classification_report(
            y_t, y_p, labels=self.class_names, output_dict=True, zero_division=0
        )
        per_class = {}
        for cls in self.class_names:
            if cls in clf_dict:
                per_class[cls] = {
                    "precision": float(clf_dict[cls]["precision"]),
                    "recall": float(clf_dict[cls]["recall"]),
                    "f1_score": float(clf_dict[cls]["f1-score"]),
                    "support": float(clf_dict[cls]["support"]),
                }

        # Confusion Matrix
        cm = confusion_matrix(y_t, y_p, labels=self.class_names).tolist()
        cm_data = {"labels": self.class_names, "matrix": cm}

        # Class balance
        val_counts = pd.Series(y_t).value_counts(normalize=True).to_dict()
        class_balance = {cls: float(val_counts.get(cls, 0.0)) for cls in self.class_names}

        # Probability metrics (Brier, Log Loss, Boundary cases)
        brier_dict: Optional[Dict[str, float]] = None
        log_loss_val: Optional[float] = None
        boundary_count: Optional[int] = None
        boundary_ratio: Optional[float] = None

        if y_probs is not None:
            if y_probs.shape != (sample_size, len(self.class_names)):
                raise ValueError(
                    f"y_probs shape {y_probs.shape} does not match ({sample_size}, {len(self.class_names)})"
                )

            # Ensure probabilities strictly sum to 1.0 to eliminate float rounding warnings in sklearn.metrics.log_loss
            y_sums = y_probs.sum(axis=1, keepdims=True)
            y_sums[y_sums == 0] = 1.0
            probs_clean = y_probs / y_sums

            # Map class strings to integers for log_loss
            cls_to_idx = {cls: i for i, cls in enumerate(self.class_names)}
            y_t_idx = np.array([cls_to_idx.get(c, 0) for c in y_t])

            try:
                log_loss_val = float(log_loss(y_t_idx, probs_clean, labels=list(range(len(self.class_names)))))
            except Exception as e:
                logger.warning(f"Failed to compute log loss: {e}")

            brier_dict = {}
            for i, cls in enumerate(self.class_names):
                binary_true = (y_t == cls).astype(int)
                brier_dict[cls] = float(brier_score_loss(binary_true, probs_clean[:, i]))

            # Boundary cases: probability margin < 0.10 or max probability < 0.60
            sorted_probs = np.sort(probs_clean, axis=1)
            max_prob = sorted_probs[:, -1]
            margin = sorted_probs[:, -1] - sorted_probs[:, -2]
            is_boundary = (margin < 0.10) | (max_prob < 0.60)
            boundary_count = int(is_boundary.sum())
            boundary_ratio = float(boundary_count / sample_size)

        # Disagreement breakdown
        disagreements = y_t != y_p
        disagreement_counts = {}
        for i, t_val in enumerate(y_t):
            p_val = y_p[i]
            if t_val != p_val:
                key = f"{t_val}_predicted_as_{p_val}"
                disagreement_counts[key] = disagreement_counts.get(key, 0) + 1

        return ModelQualityMetrics(
            sample_size=sample_size,
            accuracy=acc,
            macro_precision=macro_p,
            weighted_precision=wtd_p,
            macro_recall=macro_r,
            weighted_recall=wtd_r,
            macro_f1=macro_f1,
            weighted_f1=wtd_f1,
            per_class_metrics=per_class,
            confusion_matrix=cm_data,
            class_balance=class_balance,
            brier_scores=brier_dict,
            log_loss_value=log_loss_val,
            boundary_case_count=boundary_count,
            boundary_case_ratio=boundary_ratio,
            ahp_agreement_rate=acc,
            disagreement_counts=disagreement_counts,
        )


def evaluate_model_quality(
    y_true: Union[pd.Series, np.ndarray, List[str]],
    y_pred: Union[pd.Series, np.ndarray, List[str]],
    y_probs: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
) -> ModelQualityMetrics:
    """Convenience wrapper to evaluate model classification and calibration quality."""
    evaluator = ModelQualityEvaluator(class_names=class_names)
    return evaluator.evaluate(y_true=y_true, y_pred=y_pred, y_probs=y_probs)


def _clean_numeric_1d(values: Any, field_name: str = "values") -> np.ndarray:
    """Validate 1D numeric input, reject non-numeric strings/booleans, and strip NaN/Inf."""
    if values is None:
        raise ValueError(f"{field_name} cannot be None.")
    if isinstance(values, pd.Series):
        if pd.api.types.is_bool_dtype(values.dtype):
            raise ValueError(f"{field_name} cannot be boolean for numerical PSI/KS.")
        arr_raw = values.to_numpy()
    else:
        arr_raw = np.asarray(values)

    if arr_raw.ndim != 1:
        raise ValueError(f"{field_name} must be 1D numeric data, got shape {arr_raw.shape}.")
    if len(arr_raw) == 0:
        return np.array([], dtype=float)
    if arr_raw.dtype == bool or np.issubdtype(arr_raw.dtype, np.bool_):
        raise ValueError(f"{field_name} cannot be boolean for numerical PSI/KS.")

    try:
        numeric = pd.to_numeric(pd.Series(arr_raw), errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} contains non-numeric values: {exc}") from exc

    return numeric[np.isfinite(numeric)]


def _psi_from_counts(
    ref_counts: Sequence[Union[int, float]],
    cur_counts: Sequence[Union[int, float]],
    eps: float = 1e-4,
) -> float:
    """Compute smoothed Population Stability Index from aligned bin/category counts."""
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    ref_arr = np.asarray(ref_counts, dtype=float)
    cur_arr = np.asarray(cur_counts, dtype=float)
    if ref_arr.ndim != 1 or cur_arr.ndim != 1 or len(ref_arr) != len(cur_arr):
        raise ValueError("Reference and current counts must be 1D sequences of identical length.")
    if len(ref_arr) == 0:
        return 0.0
    if np.any(ref_arr < 0) or np.any(cur_arr < 0):
        raise ValueError("Histogram counts cannot be negative.")

    ref_total = float(np.sum(ref_arr))
    cur_total = float(np.sum(cur_arr))
    if ref_total <= 0.0 or cur_total <= 0.0:
        return 0.0

    k = float(len(ref_arr))
    ref_pct = (ref_arr + eps) / (ref_total + eps * k)
    cur_pct = (cur_arr + eps) / (cur_total + eps * k)
    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return float(max(0.0, psi_val)) if np.isfinite(psi_val) else 0.0


def compute_psi(
    reference: Any,
    current: Any,
    num_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current continuous distributions.

    Hardened against NaN, +/-Inf, empty inputs, and constant features.

    PSI Interpretation:
    - PSI < 0.10: No significant distribution change.
    - 0.10 <= PSI < 0.25: Moderate shift; warrants monitoring.
    - PSI >= 0.25: Significant distribution shift; action required.
    """
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")

    ref = _clean_numeric_1d(reference, field_name="reference")
    cur = _clean_numeric_1d(current, field_name="current")

    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    ref_min, ref_max = float(ref.min()), float(ref.max())

    if ref_min == ref_max:
        in_band_mask = np.isclose(cur, ref_min, rtol=1e-9, atol=1e-12)
        if bool(np.all(in_band_mask)):
            return 0.0
        in_band = int(np.sum(in_band_mask))
        out_band = int(len(cur) - in_band)
        return _psi_from_counts([len(ref), 0], [in_band, out_band], eps=eps)

    ref_span = ref_max - ref_min
    pad = max(ref_span * 1e-6, 1e-9)
    quantiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(ref, quantiles)
    if len(np.unique(bin_edges)) < 3:
        # Fallback boundaries fixed solely on reference span so current outliers do not compress bins.
        unique_edges = np.linspace(ref_min - pad, ref_max + pad, num_bins + 1)
    else:
        bin_edges[0] -= pad
        bin_edges[-1] += pad
        unique_edges = np.unique(bin_edges)

    # Extend outer boundaries so out-of-range shifted samples fall cleanly into edge bins.
    eval_edges = unique_edges.copy()
    eval_edges[0] = -np.inf
    eval_edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=eval_edges)
    cur_counts, _ = np.histogram(cur, bins=eval_edges)
    return _psi_from_counts(ref_counts, cur_counts, eps=eps)


def _format_cat_token(val: Any, normalize_bool_to_binary: bool = False) -> str:
    if isinstance(val, bool) or isinstance(val, np.bool_):
        if normalize_bool_to_binary:
            return "1" if bool(val) else "0"
        return str(bool(val))
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)) and float(val).is_integer():
        return str(int(val))
    return str(val)


def _extract_category_counts(
    values: Any,
    normalize_bool_to_binary: bool = False,
) -> Tuple[Dict[str, int], int]:
    """Extract normalized category frequency counts while filtering None/NaN/Inf."""
    if isinstance(values, dict):
        counts: Dict[str, int] = {}
        total = 0
        for raw_k, raw_v in values.items():
            cnt = int(raw_v)
            if cnt < 0:
                raise ValueError(f"Category count for '{raw_k}' cannot be negative: {cnt}")
            if cnt == 0:
                continue
            key = _format_cat_token(raw_k, normalize_bool_to_binary=normalize_bool_to_binary)
            counts[key] = counts.get(key, 0) + cnt
            total += cnt
        return counts, total

    series = values if isinstance(values, pd.Series) else pd.Series(list(values))
    tokens: List[str] = []
    for item in series.tolist():
        if item is None or pd.isna(item):
            continue
        if isinstance(item, (float, np.floating)) and not np.isfinite(float(item)):
            continue
        tokens.append(_format_cat_token(item, normalize_bool_to_binary=normalize_bool_to_binary))

    counts = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    return counts, len(tokens)


def compute_categorical_psi(
    reference: Union[Any, Dict[str, int]],
    current: Union[Any, Dict[str, int]],
    eps: float = 1e-4,
    normalize_bool_to_binary: Optional[bool] = None,
) -> float:
    """Compute smoothed Population Stability Index over aligned categorical frequencies."""
    ref_counts, ref_total = _extract_category_counts(reference)
    use_bool_bin = (
        bool(normalize_bool_to_binary)
        if normalize_bool_to_binary is not None
        else bool(ref_counts) and set(ref_counts.keys()).issubset({"0", "1"})
    )
    cur_counts, cur_total = _extract_category_counts(current, normalize_bool_to_binary=use_bool_bin)
    if ref_total == 0 or cur_total == 0:
        return 0.0

    categories = sorted(set(ref_counts.keys()) | set(cur_counts.keys()))
    if len(categories) < 2 and set(ref_counts.keys()) == set(cur_counts.keys()):
        return 0.0

    ref_vec = [ref_counts.get(cat, 0) for cat in categories]
    cur_vec = [cur_counts.get(cat, 0) for cat in categories]
    return _psi_from_counts(ref_vec, cur_vec, eps=eps)


def compute_categorical_drift(
    reference_values: Union[Any, Dict[str, int]],
    current_values: Union[Any, Dict[str, int]],
    feature_name: str,
    alpha: float = 0.05,
    min_samples: int = DEFAULT_MIN_DRIFT_SAMPLES,
    eps: float = 1e-4,
    normalize_bool_to_binary: Optional[bool] = None,
) -> FeatureDriftResult:
    """Evaluate drift on a discrete/categorical feature using Fisher exact (sparse 2x2) or Chi-square + PSI."""
    ref_counts, ref_total = _extract_category_counts(reference_values)
    use_bool_bin = (
        bool(normalize_bool_to_binary)
        if normalize_bool_to_binary is not None
        else bool(ref_counts) and set(ref_counts.keys()).issubset({"0", "1"})
    )
    cur_counts, cur_total = _extract_category_counts(
        current_values, normalize_bool_to_binary=use_bool_bin
    )

    if ref_total == 0 or cur_total == 0:
        return FeatureDriftResult(
            feature_name=feature_name,
            feature_type="categorical",
            test_method="chi_square_contingency",
            statistic=0.0,
            p_value=1.0,
            wasserstein_distance=0.0,
            psi=0.0,
            drift_detected=False,
            significance_level=alpha,
            status="SKIPPED_INVALID",
            reference_sample_count=ref_total,
            current_sample_count=cur_total,
            notes="No valid non-missing categorical observations.",
        )

    if ref_total < min_samples or cur_total < min_samples:
        return FeatureDriftResult(
            feature_name=feature_name,
            feature_type="categorical",
            test_method="chi_square_contingency",
            statistic=0.0,
            p_value=1.0,
            wasserstein_distance=0.0,
            psi=0.0,
            drift_detected=False,
            significance_level=alpha,
            status="INSUFFICIENT_SAMPLES",
            reference_sample_count=ref_total,
            current_sample_count=cur_total,
            notes=f"Minimum sample safeguard ({min_samples}) not met: ref={ref_total}, cur={cur_total}.",
        )

    categories = sorted(set(ref_counts.keys()) | set(cur_counts.keys()))
    if len(categories) < 2:
        return FeatureDriftResult(
            feature_name=feature_name,
            feature_type="categorical",
            test_method="chi_square_contingency",
            statistic=0.0,
            p_value=1.0,
            wasserstein_distance=0.0,
            psi=0.0,
            drift_detected=False,
            significance_level=alpha,
            status="EVALUATED",
            reference_sample_count=ref_total,
            current_sample_count=cur_total,
            notes="Constant single-category feature across reference and current.",
        )

    ref_vec = [ref_counts.get(cat, 0) for cat in categories]
    cur_vec = [cur_counts.get(cat, 0) for cat in categories]
    contingency = np.asarray([ref_vec, cur_vec], dtype=float)
    chi2_stat, chi2_p, _, expected = chi2_contingency(contingency)
    psi_val = _psi_from_counts(ref_vec, cur_vec, eps=eps)

    min_expected = float(expected.min())
    low_expected = int(np.sum(expected < 5.0))
    if contingency.shape == (2, 2) and min_expected < 5.0:
        odds_ratio, fisher_p = fisher_exact(contingency.astype(int))
        p_val = float(min(1.0, max(0.0, float(fisher_p))))
        stat_val = float(odds_ratio) if math.isfinite(float(odds_ratio)) else float(chi2_stat)
        selected_method = "fisher_exact"
        note = (
            f"Sparse 2x2 contingency table (min_expected={min_expected:.2f} < 5.0); "
            "Fisher's exact test applied."
        )
    else:
        p_val = float(min(1.0, max(0.0, float(chi2_p))))
        stat_val = float(chi2_stat)
        selected_method = "chi_square_contingency"
        note = (
            f"Sparse contingency cells with expected count < 5 ({low_expected}/{expected.size})."
            if low_expected > 0
            else None
        )

    return FeatureDriftResult(
        feature_name=feature_name,
        feature_type="categorical",
        test_method=selected_method,
        statistic=stat_val,
        p_value=p_val,
        wasserstein_distance=0.0,
        psi=psi_val,
        drift_detected=bool(p_val < alpha),
        significance_level=alpha,
        status="EVALUATED",
        reference_sample_count=ref_total,
        current_sample_count=cur_total,
        notes=note,
    )


def _normalize_correction_method(correction: Optional[str]) -> Optional[str]:
    """Validate and canonicalize multiple-testing correction option."""
    if correction is None:
        return None
    if isinstance(correction, str):
        norm = correction.strip().lower()
        if norm in ("benjamini_hochberg", "bh"):
            return DEFAULT_CORRECTION_METHOD
        if norm in ("none", ""):
            return None
    raise ValueError(
        f"Unsupported multiple-testing correction '{correction}'. "
        "Expected 'benjamini_hochberg', 'bh', or None."
    )


def _validate_drift_controls(
    *,
    alpha: float,
    drift_share_threshold: float,
    min_samples: int,
    min_evaluated_ratio: float,
    correction: Optional[str],
) -> Optional[str]:
    """Validate statistical drift configuration parameters uniformly."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if not (0.0 <= drift_share_threshold <= 1.0):
        raise ValueError(f"drift_share_threshold must lie in [0, 1], got {drift_share_threshold}")
    if min_samples < 1:
        raise ValueError(f"min_samples must be >= 1, got {min_samples}")
    if not math.isfinite(min_evaluated_ratio) or not (0.0 < min_evaluated_ratio <= 1.0):
        raise ValueError(f"min_evaluated_ratio must lie in (0, 1], got {min_evaluated_ratio}")
    return _normalize_correction_method(correction)


def _apply_multiple_testing_correction(
    per_feature: Dict[str, FeatureDriftResult],
    *,
    alpha: float,
    correction: Optional[str],
) -> None:
    """Apply Benjamini-Hochberg FDR control across evaluated hypothesis tests cleanly."""
    hyp_methods = {"two_sample_kolmogorov_smirnov", "chi_square_contingency", "fisher_exact"}
    valid_keys: List[str] = []
    raw_pvals: List[float] = []

    for feat, fres in per_feature.items():
        if fres.status != "EVALUATED" or fres.test_method not in hyp_methods:
            continue
        pval = float(fres.p_value)
        if not math.isfinite(pval) or pval < -1e-12 or pval > 1.0 + 1e-12:
            fres.status = "SKIPPED_INVALID"
            fres.drift_detected = False
            fres.adjusted_p_value = None
            fres.correction_method = None
            fres.notes = f"Invalid p-value ({fres.p_value}) excluded from drift detection."
            continue
        clamped = min(1.0, max(0.0, pval))
        fres.p_value = clamped
        if correction is None:
            fres.adjusted_p_value = None
            fres.correction_method = None
            fres.drift_detected = bool(clamped < alpha)
        else:
            valid_keys.append(feat)
            raw_pvals.append(clamped)

    if correction == DEFAULT_CORRECTION_METHOD and valid_keys:
        q_vals = false_discovery_control(np.asarray(raw_pvals, dtype=float), method="bh")
        for feat, q_val in zip(valid_keys, q_vals):
            q_clamped = float(min(1.0, max(0.0, float(q_val))))
            fres = per_feature[feat]
            fres.adjusted_p_value = q_clamped
            fres.correction_method = DEFAULT_CORRECTION_METHOD
            fres.drift_detected = bool(q_clamped < alpha)


def _finalize_data_drift_report(
    *,
    per_feature: Dict[str, FeatureDriftResult],
    skipped_features: Dict[str, str],
    requested_count: int,
    ref_row_count: int,
    cur_row_count: int,
    alpha: float,
    drift_share_threshold: float,
    min_samples: int,
    min_evaluated_ratio: float,
    correction: Optional[str],
) -> DataDriftReport:
    """Apply FDR control, feature coverage guard, and assemble a DataDriftReport."""
    _apply_multiple_testing_correction(per_feature, alpha=alpha, correction=correction)

    eval_results = [r for r in per_feature.values() if r.status == "EVALUATED"]
    evaluated_count = len(eval_results)
    num_evaluated = sum(1 for r in eval_results if r.feature_type == "numerical")
    cat_evaluated = sum(1 for r in eval_results if r.feature_type == "categorical")
    drifted_count = sum(1 for r in eval_results if r.drift_detected)
    insufficient_count = max(0, requested_count - evaluated_count)

    min_required = math.ceil(requested_count * min_evaluated_ratio) if requested_count > 0 else 0
    coverage_insufficient = (
        ref_row_count < min_samples
        or cur_row_count < min_samples
        or evaluated_count == 0
        or evaluated_count < min_required
    )

    drift_share = float(drifted_count / evaluated_count) if evaluated_count > 0 else 0.0
    if coverage_insufficient:
        return DataDriftReport(
            total_features_evaluated=evaluated_count,
            drifted_features_count=drifted_count,
            drift_share=drift_share,
            dataset_drift_detected=False,
            drift_threshold=drift_share_threshold,
            correction_method=correction,
            status="INSUFFICIENT_SAMPLES",
            min_samples_required=min_samples,
            min_evaluated_ratio=min_evaluated_ratio,
            requested_features_count=requested_count,
            insufficient_features_count=insufficient_count,
            reference_sample_count=ref_row_count,
            current_sample_count=cur_row_count,
            numerical_features_evaluated=num_evaluated,
            categorical_features_evaluated=cat_evaluated,
            skipped_features=skipped_features,
            per_feature_drift=per_feature,
        )

    return DataDriftReport(
        total_features_evaluated=evaluated_count,
        drifted_features_count=drifted_count,
        drift_share=drift_share,
        dataset_drift_detected=bool(drift_share >= drift_share_threshold),
        drift_threshold=drift_share_threshold,
        correction_method=correction,
        status="EVALUATED",
        min_samples_required=min_samples,
        min_evaluated_ratio=min_evaluated_ratio,
        requested_features_count=requested_count,
        insufficient_features_count=insufficient_count,
        reference_sample_count=ref_row_count,
        current_sample_count=cur_row_count,
        numerical_features_evaluated=num_evaluated,
        categorical_features_evaluated=cat_evaluated,
        skipped_features=skipped_features,
        per_feature_drift=per_feature,
    )


def _is_categorical_feature(
    ref_series: pd.Series,
    cur_series: pd.Series,
    feature_name: str,
    categorical_features: Optional[Sequence[str]],
) -> bool:
    if categorical_features is not None and feature_name in categorical_features:
        return True
    if categorical_features is None and feature_name in CATEGORICAL_FEATURES:
        return True
    for s in (ref_series, cur_series):
        if isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(s.dtype):
            return True
    if not pd.api.types.is_numeric_dtype(ref_series.dtype):
        return True
    return False


def compute_data_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: Optional[List[str]] = None,
    alpha: float = 0.05,
    drift_share_threshold: float = 0.33,
    categorical_features: Optional[Sequence[str]] = None,
    min_samples: int = DEFAULT_MIN_DRIFT_SAMPLES,
    correction: Optional[str] = DEFAULT_CORRECTION_METHOD,
    min_evaluated_ratio: float = DEFAULT_MIN_EVALUATED_RATIO,
) -> DataDriftReport:
    """Compute feature-level and dataset-level drift with proper numerical/categorical dispatch.

    - Numerical features: two-sample Kolmogorov-Smirnov test, Wasserstein distance, and PSI.
    - Categorical/binary features: Fisher's exact (sparse 2x2) or Chi-square test and categorical PSI.
    - Applies Benjamini-Hochberg FDR control by default (pass correction=None for unadjusted p-values).
    - Enforces minimum sample and feature-coverage safeguards to avoid misleading dataset drift alerts.
    """
    if not isinstance(reference_df, pd.DataFrame) or not isinstance(current_df, pd.DataFrame):
        raise TypeError("reference_df and current_df must be pandas DataFrames.")
    if len(reference_df) == 0 or len(current_df) == 0:
        raise ValueError("reference_df and current_df must be non-empty DataFrames.")
    corr_method = _validate_drift_controls(
        alpha=alpha,
        drift_share_threshold=drift_share_threshold,
        min_samples=min_samples,
        min_evaluated_ratio=min_evaluated_ratio,
        correction=correction,
    )

    if features is None:
        features = [c for c in reference_df.columns if c in current_df.columns]
        if not features:
            raise ValueError("reference_df and current_df share no common columns to evaluate.")
    else:
        if len(features) == 0:
            raise ValueError("features list cannot be empty.")
        missing_ref = [f for f in features if f not in reference_df.columns]
        missing_cur = [f for f in features if f not in current_df.columns]
        if missing_ref or missing_cur:
            raise ValueError(
                f"Missing required features (ref_missing={missing_ref}, cur_missing={missing_cur})."
            )

    per_feature: Dict[str, FeatureDriftResult] = {}
    skipped_features: Dict[str, str] = {}

    for feat in features:
        ref_col = reference_df[feat]
        cur_col = current_df[feat]
        is_cat = _is_categorical_feature(ref_col, cur_col, feat, categorical_features)

        if is_cat:
            fres = compute_categorical_drift(
                ref_col,
                cur_col,
                feature_name=feat,
                alpha=alpha,
                min_samples=min_samples,
            )
            if fres.status == "SKIPPED_INVALID":
                skipped_features[feat] = fres.notes or "No valid categorical observations."
                continue
            per_feature[feat] = fres
            continue

        # Numerical feature path (KS + Wasserstein + PSI)
        ref_vals = _clean_numeric_1d(ref_col, field_name=f"reference_df['{feat}']")
        cur_vals = _clean_numeric_1d(cur_col, field_name=f"current_df['{feat}']")

        if len(ref_vals) == 0 or len(cur_vals) == 0:
            skipped_features[feat] = (
                f"No valid finite numeric samples (ref_valid={len(ref_vals)}, cur_valid={len(cur_vals)})."
            )
            continue

        if len(ref_vals) < min_samples or len(cur_vals) < min_samples:
            per_feature[feat] = FeatureDriftResult(
                feature_name=feat,
                feature_type="numerical",
                test_method="two_sample_kolmogorov_smirnov",
                statistic=0.0,
                p_value=1.0,
                wasserstein_distance=0.0,
                psi=0.0,
                drift_detected=False,
                significance_level=alpha,
                status="INSUFFICIENT_SAMPLES",
                reference_sample_count=len(ref_vals),
                current_sample_count=len(cur_vals),
                notes=(
                    f"Minimum sample safeguard ({min_samples}) not met: "
                    f"ref={len(ref_vals)}, cur={len(cur_vals)}."
                ),
            )
            continue

        if float(ref_vals.min()) == float(ref_vals.max()) and bool(
            np.all(np.isclose(cur_vals, float(ref_vals[0]), rtol=1e-9, atol=1e-12))
        ):
            stat, p_val, w_dist, psi_val = 0.0, 1.0, 0.0, 0.0
            is_drift = False
            note = "Constant identical numeric feature across reference and current."
        else:
            ks_res = ks_2samp(ref_vals, cur_vals)
            w_dist = float(wasserstein_distance(ref_vals, cur_vals))
            p_val = float(ks_res.pvalue)
            stat = float(ks_res.statistic)
            psi_val = compute_psi(ref_vals, cur_vals)
            is_drift = bool(p_val < alpha)
            note = None

        per_feature[feat] = FeatureDriftResult(
            feature_name=feat,
            feature_type="numerical",
            test_method="two_sample_kolmogorov_smirnov",
            statistic=stat,
            p_value=p_val,
            wasserstein_distance=w_dist,
            psi=psi_val,
            drift_detected=is_drift,
            significance_level=alpha,
            status="EVALUATED",
            reference_sample_count=len(ref_vals),
            current_sample_count=len(cur_vals),
            notes=note,
        )

    return _finalize_data_drift_report(
        per_feature=per_feature,
        skipped_features=skipped_features,
        requested_count=len(features),
        ref_row_count=len(reference_df),
        cur_row_count=len(current_df),
        alpha=alpha,
        drift_share_threshold=drift_share_threshold,
        min_samples=min_samples,
        min_evaluated_ratio=min_evaluated_ratio,
        correction=corr_method,
    )


def compute_prediction_drift(
    reference_probs: np.ndarray,
    current_probs: np.ndarray,
    reference_preds: Optional[np.ndarray] = None,
    current_preds: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    alpha: float = 0.05,
) -> PredictionDriftReport:
    """Compute prediction score and probability distribution drift across splits.

    Args:
        reference_probs: Nx3 matrix of reference split predicted probabilities.
        current_probs: Mx3 matrix of current split predicted probabilities.
        reference_preds: Optional array of reference predicted tier strings.
        current_preds: Optional array of current predicted tier strings.
        class_names: List of class strings ['High', 'Low', 'Medium'].
        alpha: Statistical significance threshold.

    Returns:
        PredictionDriftReport.
    """
    classes = class_names or ["High", "Low", "Medium"]
    if reference_probs.shape[1] != len(classes) or current_probs.shape[1] != len(classes):
        raise ValueError(f"Probability matrices must have shape (N, {len(classes)})")

    prob_drift: Dict[str, Dict[str, float]] = {}
    psi_dict: Dict[str, float] = {}
    any_drift = False

    for idx, cls in enumerate(classes):
        ref_col = reference_probs[:, idx]
        cur_col = current_probs[:, idx]

        ks_res = ks_2samp(ref_col, cur_col)
        w_dist = float(wasserstein_distance(ref_col, cur_col))
        psi_val = compute_psi(ref_col, cur_col)

        p_val = float(ks_res.pvalue)
        stat = float(ks_res.statistic)
        drift_flag = p_val < alpha or psi_val >= 0.25
        if drift_flag:
            any_drift = True

        prob_drift[cls] = {
            "ks_statistic": stat,
            "p_value": p_val,
            "wasserstein_distance": w_dist,
            "psi": psi_val,
            "drift_detected": float(drift_flag),
        }
        psi_dict[cls] = psi_val

    # Class distribution shares
    if reference_preds is not None:
        ref_shares = pd.Series(reference_preds).value_counts(normalize=True).to_dict()
    else:
        ref_argmax = np.argmax(reference_probs, axis=1)
        ref_shares = pd.Series([classes[i] for i in ref_argmax]).value_counts(normalize=True).to_dict()

    if current_preds is not None:
        cur_shares = pd.Series(current_preds).value_counts(normalize=True).to_dict()
    else:
        cur_argmax = np.argmax(current_probs, axis=1)
        cur_shares = pd.Series([classes[i] for i in cur_argmax]).value_counts(normalize=True).to_dict()

    ref_dist = {cls: float(ref_shares.get(cls, 0.0)) for cls in classes}
    cur_dist = {cls: float(cur_shares.get(cls, 0.0)) for cls in classes}

    return PredictionDriftReport(
        sample_size_reference=len(reference_probs),
        sample_size_current=len(current_probs),
        probability_drift=prob_drift,
        class_distribution_reference=ref_dist,
        class_distribution_current=cur_dist,
        population_stability_index=psi_dict,
        prediction_drift_detected=any_drift,
    )


def check_evidently_availability() -> EvidentlyIntegrationStatus:
    """Inspect whether Evidently AI is installed in the current environment."""
    if not EVIDENTLY_AVAILABLE:
        return EvidentlyIntegrationStatus(
            installed=False,
            version=None,
            status_message=(
                f"Evidently AI is NOT available: {EVIDENTLY_IMPORT_ERROR}. "
                "The built-in SciPy/NumPy statistical monitoring engine is currently active as fallback."
            ),
        )

    try:
        import evidently  # type: ignore

        version = getattr(evidently, "__version__", "unknown")
        return EvidentlyIntegrationStatus(
            installed=True,
            version=version,
            status_message=f"Evidently AI version {version} is installed and available for execution.",
        )
    except Exception as e:
        return EvidentlyIntegrationStatus(
            installed=False,
            version=None,
            status_message=f"Error inspecting Evidently installation: {e}",
        )


class EvidentlyReportGenerator:
    """Modular Evidently AI report generator for production and offline model monitoring.

    Generates:
    - Data Quality Report: missing values, invalid values, column stats, distributions.
    - Feature Drift Report: 26 model features across reference (training) and comparison (test) splits.
    - Prediction Drift Report: predicted class distribution and probability simplex shifts.
    - Classification Performance Report: accuracy, precision, recall, F1, confusion matrix vs AHP labels.

    Note on Target:
    The classification target strictly represents AHP-derived village preparedness tiers (High, Medium, Low),
    reflecting composite physical, social, and infrastructural readiness. It is NOT physical cyclone-risk or
    hazard prediction. Deterministic AHP assessments serve as the baseline ground truth.
    """

    def __init__(
        self,
        metadata_path: Optional[Path] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ):
        self.metadata_path = metadata_path or DEFAULT_METADATA_PATH
        self.metadata = load_model_metadata(self.metadata_path)
        self.expected_features: List[str] = self.metadata["features"]
        self.target_classes: List[str] = self.metadata["target"]["classes"]
        self.categorical_features = [f for f in CATEGORICAL_FEATURES if f in self.expected_features]
        self.numerical_features = [f for f in self.expected_features if f not in self.categorical_features]
        self.output_dir = Path(output_dir) if output_dir else DEFAULT_REPORTS_DIR

    def _ensure_evidently(self) -> None:
        if not EVIDENTLY_AVAILABLE or Report is None:
            raise EvidentlyExecutionError(
                f"Evidently AI is not available in the active environment: {EVIDENTLY_IMPORT_ERROR}"
            )

    def _save_report(
        self,
        report: Any,
        output_prefix: str,
        save_html: bool,
        save_json: bool,
    ) -> Tuple[Optional[str], Optional[str]]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        html_path = None
        json_path = None

        if save_html:
            hp = self.output_dir / f"{output_prefix}.html"
            report.save_html(str(hp))
            html_path = str(hp.resolve())

        if save_json:
            jp = self.output_dir / f"{output_prefix}.json"
            report.save_json(str(jp))
            json_path = str(jp.resolve())

        return html_path, json_path

    def generate_data_quality_report(
        self,
        current_features: pd.DataFrame,
        reference_features: Optional[pd.DataFrame] = None,
        save_html: bool = True,
        save_json: bool = True,
        output_prefix: str = "evidently_data_quality",
    ) -> Tuple[Any, EvidentlyReportResult]:
        """Generate Evidently Data Quality report assessing missing values, stats, and types."""
        self._ensure_evidently()

        if len(current_features) == 0:
            raise ValueError("Cannot generate Data Quality report on empty dataset")

        missing_cur = [f for f in self.expected_features if f not in current_features.columns]
        if missing_cur:
            raise ValueError(f"Input features missing {len(missing_cur)} required columns: {missing_cur[:5]}")

        cur_df = current_features[self.expected_features].copy()
        ref_df = None
        if reference_features is not None:
            if len(reference_features) == 0:
                raise ValueError("Reference features dataset is empty")
            missing_ref = [f for f in self.expected_features if f not in reference_features.columns]
            if missing_ref:
                raise ValueError(f"Reference features missing {len(missing_ref)} required columns: {missing_ref[:5]}")
            ref_df = reference_features[self.expected_features].copy()

        col_mapping = ColumnMapping(
            numerical_features=self.numerical_features,
            categorical_features=self.categorical_features,
        )

        report = Report(metrics=[DataQualityPreset()])
        report.run(reference_data=ref_df, current_data=cur_df, column_mapping=col_mapping)

        html_p, json_p = self._save_report(report, output_prefix, save_html, save_json)

        # Extract summary metrics
        summary: Dict[str, Any] = {}
        for m in report.as_dict().get("metrics", []):
            if m.get("metric") == "DatasetSummaryMetric":
                res = m.get("result", {}).get("current", {})
                summary["number_of_rows"] = res.get("number_of_rows")
                summary["number_of_columns"] = res.get("number_of_columns")
                summary["number_of_missing_values"] = res.get("number_of_missing_values")
                summary["number_of_empty_rows"] = res.get("number_of_empty_rows")
                summary["number_of_empty_columns"] = res.get("number_of_empty_columns")
                summary["number_of_constant_columns"] = res.get("number_of_constant_columns")

        result = EvidentlyReportResult(
            report_type="data_quality",
            status="success",
            html_path=html_p,
            json_path=json_p,
            target_description="Input feature distributions, missing values, and column-level summary statistics",
            summary_metrics=summary,
        )
        return report, result

    def generate_feature_drift_report(
        self,
        reference_features: pd.DataFrame,
        current_features: pd.DataFrame,
        save_html: bool = True,
        save_json: bool = True,
        output_prefix: str = "evidently_feature_drift",
    ) -> Tuple[Any, EvidentlyReportResult]:
        """Generate Evidently Feature Drift report comparing 26 model features."""
        self._ensure_evidently()

        if len(reference_features) == 0 or len(current_features) == 0:
            raise ValueError("Datasets for feature drift evaluation must not be empty")

        missing_ref = [f for f in self.expected_features if f not in reference_features.columns]
        missing_cur = [f for f in self.expected_features if f not in current_features.columns]
        if missing_ref:
            raise ValueError(f"Reference features missing {len(missing_ref)} required columns: {missing_ref[:5]}")
        if missing_cur:
            raise ValueError(f"Current features missing {len(missing_cur)} required columns: {missing_cur[:5]}")

        ref_df = reference_features[self.expected_features].copy()
        cur_df = current_features[self.expected_features].copy()

        col_mapping = ColumnMapping(
            numerical_features=self.numerical_features,
            categorical_features=self.categorical_features,
        )

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df, current_data=cur_df, column_mapping=col_mapping)

        html_p, json_p = self._save_report(report, output_prefix, save_html, save_json)

        summary: Dict[str, Any] = {}
        for m in report.as_dict().get("metrics", []):
            if m.get("metric") == "DatasetDriftMetric":
                res = m.get("result", {})
                summary["number_of_columns"] = res.get("number_of_columns")
                summary["number_of_drifted_columns"] = res.get("number_of_drifted_columns")
                summary["share_of_drifted_columns"] = res.get("share_of_drifted_columns")
                summary["dataset_drift"] = res.get("dataset_drift")

        result = EvidentlyReportResult(
            report_type="feature_drift",
            status="success",
            html_path=html_p,
            json_path=json_p,
            target_description="Distribution drift across 26 model features (offline training vs test comparison)",
            summary_metrics=summary,
        )
        return report, result

    def generate_prediction_drift_report(
        self,
        reference_preds: Union[pd.Series, np.ndarray, List[str]],
        current_preds: Union[pd.Series, np.ndarray, List[str]],
        reference_probs: Optional[np.ndarray] = None,
        current_probs: Optional[np.ndarray] = None,
        reference_labels: Optional[Union[pd.Series, np.ndarray, List[str]]] = None,
        current_labels: Optional[Union[pd.Series, np.ndarray, List[str]]] = None,
        save_html: bool = True,
        save_json: bool = True,
        output_prefix: str = "evidently_prediction_drift",
    ) -> Tuple[Any, EvidentlyReportResult]:
        """Generate Evidently Prediction Drift report assessing predicted class and probability shifts."""
        self._ensure_evidently()

        ref_p = list(reference_preds)
        cur_p = list(current_preds)
        if len(ref_p) == 0 or len(cur_p) == 0:
            raise ValueError("Prediction datasets must not be empty")

        ref_data: Dict[str, Any] = {"prediction": ref_p}
        cur_data: Dict[str, Any] = {"prediction": cur_p}
        prob_cols: List[str] = []

        if reference_probs is not None and current_probs is not None:
            if reference_probs.shape[1] != len(self.target_classes) or current_probs.shape[1] != len(self.target_classes):
                raise ValueError(
                    f"Probability matrices must have shape (N, {len(self.target_classes)})"
                )
            for idx, cls in enumerate(self.target_classes):
                col_name = f"prob_{cls.lower()}"
                prob_cols.append(col_name)
                ref_data[col_name] = reference_probs[:, idx]
                cur_data[col_name] = current_probs[:, idx]

        cat_cols = ["prediction"]
        if reference_labels is not None and current_labels is not None:
            ref_data["target"] = list(reference_labels)
            cur_data["target"] = list(current_labels)
            cat_cols.append("target")

        ref_df = pd.DataFrame(ref_data)
        cur_df = pd.DataFrame(cur_data)

        col_mapping = ColumnMapping(
            prediction="prediction",
            target="target" if "target" in ref_df.columns else None,
            categorical_features=cat_cols,
            numerical_features=prob_cols if prob_cols else None,
        )

        metrics: List[Any] = [DataDriftPreset()]
        if "target" in ref_df.columns:
            metrics.append(TargetDriftPreset())

        report = Report(metrics=metrics)
        report.run(reference_data=ref_df, current_data=cur_df, column_mapping=col_mapping)

        html_p, json_p = self._save_report(report, output_prefix, save_html, save_json)

        summary: Dict[str, Any] = {}
        for m in report.as_dict().get("metrics", []):
            if m.get("metric") == "DatasetDriftMetric":
                res = m.get("result", {})
                summary["number_of_columns"] = res.get("number_of_columns")
                summary["number_of_drifted_columns"] = res.get("number_of_drifted_columns")
                summary["share_of_drifted_columns"] = res.get("share_of_drifted_columns")
                summary["dataset_drift"] = res.get("dataset_drift")

        result = EvidentlyReportResult(
            report_type="prediction_drift",
            status="success",
            html_path=html_p,
            json_path=json_p,
            target_description="Predicted tier class frequencies and calibrated probability distributions",
            summary_metrics=summary,
        )
        return report, result

    def generate_classification_performance_report(
        self,
        current_labels: Union[pd.Series, np.ndarray, List[str]],
        current_preds: Union[pd.Series, np.ndarray, List[str]],
        current_probs: Optional[np.ndarray] = None,
        reference_labels: Optional[Union[pd.Series, np.ndarray, List[str]]] = None,
        reference_preds: Optional[Union[pd.Series, np.ndarray, List[str]]] = None,
        reference_probs: Optional[np.ndarray] = None,
        save_html: bool = True,
        save_json: bool = True,
        output_prefix: str = "evidently_classification_performance",
    ) -> Tuple[Any, EvidentlyReportResult]:
        """Generate Evidently Classification Performance report against verified AHP ground-truth labels."""
        self._ensure_evidently()

        cur_l = list(current_labels)
        cur_p = list(current_preds)
        if len(cur_l) != len(cur_p):
            raise ValueError(f"Current labels and predictions length mismatch: {len(cur_l)} vs {len(cur_p)}")
        if len(cur_l) == 0:
            raise ValueError("Evaluation dataset must not be empty")

        cur_data: Dict[str, Any] = {"target": cur_l, "prediction": cur_p}
        ref_data: Optional[Dict[str, Any]] = None

        if reference_labels is not None and reference_preds is not None:
            ref_l = list(reference_labels)
            ref_p = list(reference_preds)
            if len(ref_l) != len(ref_p):
                raise ValueError(f"Reference labels and predictions length mismatch: {len(ref_l)} vs {len(ref_p)}")
            ref_data = {"target": ref_l, "prediction": ref_p}

        prob_classes: Optional[List[str]] = None
        if current_probs is not None:
            if current_probs.shape[1] != len(self.target_classes):
                raise ValueError(f"current_probs shape {current_probs.shape} does not match classes {self.target_classes}")
            # Ensure probabilities strictly sum to 1.0 to eliminate float rounding artifacts in downstream sklearn metrics
            cur_sums = current_probs.sum(axis=1, keepdims=True)
            cur_sums[cur_sums == 0] = 1.0
            cur_norm_probs = current_probs / cur_sums

            prob_classes = list(self.target_classes)
            for idx, cls in enumerate(self.target_classes):
                cur_data[cls] = cur_norm_probs[:, idx]

        if ref_data is not None and reference_probs is not None:
            if reference_probs.shape[1] != len(self.target_classes):
                raise ValueError(f"reference_probs shape {reference_probs.shape} does not match classes {self.target_classes}")
            ref_sums = reference_probs.sum(axis=1, keepdims=True)
            ref_sums[ref_sums == 0] = 1.0
            ref_norm_probs = reference_probs / ref_sums
            for idx, cls in enumerate(self.target_classes):
                ref_data[cls] = ref_norm_probs[:, idx]

        cur_df = pd.DataFrame(cur_data)
        ref_df = pd.DataFrame(ref_data) if ref_data is not None else None

        col_mapping = ColumnMapping(
            target="target",
            prediction=prob_classes if prob_classes else "prediction",
            target_names=None,
        )

        report = Report(metrics=[ClassificationPreset()])
        report.run(reference_data=ref_df, current_data=cur_df, column_mapping=col_mapping)

        html_p, json_p = self._save_report(report, output_prefix, save_html, save_json)

        summary: Dict[str, Any] = {}
        for m in report.as_dict().get("metrics", []):
            if m.get("metric") == "ClassificationQualityMetric":
                res = m.get("result", {}).get("current", {})
                summary["accuracy"] = res.get("accuracy")
                summary["precision"] = res.get("precision")
                summary["recall"] = res.get("recall")
                summary["f1"] = res.get("f1")

        result = EvidentlyReportResult(
            report_type="classification_performance",
            status="success",
            html_path=html_p,
            json_path=json_p,
            target_description=AHP_TARGET_MEANING,
            summary_metrics=summary,
        )
        return report, result

    def run_suite(
        self,
        current_features: pd.DataFrame,
        reference_features: Optional[pd.DataFrame] = None,
        current_labels: Optional[pd.Series] = None,
        current_preds: Optional[pd.Series] = None,
        current_probs: Optional[np.ndarray] = None,
        reference_labels: Optional[pd.Series] = None,
        reference_preds: Optional[pd.Series] = None,
        reference_probs: Optional[np.ndarray] = None,
        save_html: bool = True,
        save_json: bool = True,
    ) -> EvidentlySuiteResult:
        """Run all applicable Evidently reports and compile a comprehensive suite result."""
        self._ensure_evidently()
        reports_dict: Dict[str, EvidentlyReportResult] = {}
        overall_status = "success"

        # 1. Data Quality
        try:
            _, dq_res = self.generate_data_quality_report(
                current_features=current_features,
                reference_features=reference_features,
                save_html=save_html,
                save_json=save_json,
            )
            reports_dict["data_quality"] = dq_res
        except Exception as e:
            logger.error(f"Evidently Data Quality report generation failed: {e}")
            overall_status = "partial" if reports_dict else "failed"
            reports_dict["data_quality"] = EvidentlyReportResult(
                report_type="data_quality",
                status="failed",
                error_message=str(e),
                target_description="Input feature distributions and missing values",
            )

        # 2. Feature Drift (requires reference features)
        if reference_features is not None:
            try:
                _, fd_res = self.generate_feature_drift_report(
                    reference_features=reference_features,
                    current_features=current_features,
                    save_html=save_html,
                    save_json=save_json,
                )
                reports_dict["feature_drift"] = fd_res
            except Exception as e:
                logger.error(f"Evidently Feature Drift report generation failed: {e}")
                overall_status = "partial"
                reports_dict["feature_drift"] = EvidentlyReportResult(
                    report_type="feature_drift",
                    status="failed",
                    error_message=str(e),
                    target_description="Feature distribution drift (26 features)",
                )

        # 3. Prediction Drift (requires reference & current preds)
        if reference_preds is not None and current_preds is not None:
            try:
                _, pd_res = self.generate_prediction_drift_report(
                    reference_preds=reference_preds,
                    current_preds=current_preds,
                    reference_probs=reference_probs,
                    current_probs=current_probs,
                    reference_labels=reference_labels,
                    current_labels=current_labels,
                    save_html=save_html,
                    save_json=save_json,
                )
                reports_dict["prediction_drift"] = pd_res
            except Exception as e:
                logger.error(f"Evidently Prediction Drift report generation failed: {e}")
                overall_status = "partial"
                reports_dict["prediction_drift"] = EvidentlyReportResult(
                    report_type="prediction_drift",
                    status="failed",
                    error_message=str(e),
                    target_description="Prediction distribution and probability drift",
                )

        # 4. Classification Performance (requires labels and preds)
        if current_labels is not None and current_preds is not None:
            try:
                _, cp_res = self.generate_classification_performance_report(
                    current_labels=current_labels,
                    current_preds=current_preds,
                    current_probs=current_probs,
                    reference_labels=reference_labels,
                    reference_preds=reference_preds,
                    reference_probs=reference_probs,
                    save_html=save_html,
                    save_json=save_json,
                )
                reports_dict["classification_performance"] = cp_res
            except Exception as e:
                logger.error(f"Evidently Classification Performance report generation failed: {e}")
                overall_status = "partial"
                reports_dict["classification_performance"] = EvidentlyReportResult(
                    report_type="classification_performance",
                    status="failed",
                    error_message=str(e),
                    target_description=AHP_TARGET_MEANING,
                )

        import evidently
        v = getattr(evidently, "__version__", "unknown")

        return EvidentlySuiteResult(
            evidently_version=v,
            status=overall_status,
            output_directory=str(self.output_dir.resolve()),
            reports=reports_dict,
        )


class ModelQualityMonitor:
    """Integrated monitoring coordinator for model quality, schema validation, and drift auditing."""

    def __init__(
        self,
        metadata_path: Optional[Path] = None,
        model_path: Optional[Path] = None,
        encoder_path: Optional[Path] = None,
    ):
        self.metadata_path = metadata_path or DEFAULT_METADATA_PATH
        self.metadata = load_model_metadata(self.metadata_path)
        self.features: List[str] = self.metadata["features"]
        self.target_classes: List[str] = self.metadata["target"]["classes"]
        self.validator = FeatureSchemaValidator(self.metadata_path)
        self.evaluator = ModelQualityEvaluator(class_names=self.target_classes)

    def run_monitoring_cycle(
        self,
        current_features: pd.DataFrame,
        reference_features: Optional[pd.DataFrame] = None,
        current_labels: Optional[pd.Series] = None,
        current_preds: Optional[pd.Series] = None,
        current_probs: Optional[np.ndarray] = None,
        reference_probs: Optional[np.ndarray] = None,
        reference_preds: Optional[pd.Series] = None,
        reference_labels: Optional[pd.Series] = None,
        run_evidently: bool = False,
        evidently_output_dir: Optional[Union[str, Path]] = None,
    ) -> ComprehensiveMonitoringReport:
        """Execute a complete model monitoring cycle on incoming and reference data.

        Args:
            current_features: Feature DataFrame for the current evaluation period or inference batch.
            reference_features: Optional reference feature DataFrame (e.g. training split).
            current_labels: Optional ground-truth or reference AHP tiers for current data.
            current_preds: Optional model predicted tiers for current data.
            current_probs: Optional predicted class probability matrix for current data.
            reference_probs: Optional predicted class probability matrix for reference data.
            reference_preds: Optional predicted tiers for reference data.
            reference_labels: Optional ground-truth or reference AHP tiers for reference data.
            run_evidently: Whether to execute the Evidently AI monitoring suite.
            evidently_output_dir: Directory where Evidently HTML and JSON reports will be saved.

        Returns:
            ComprehensiveMonitoringReport containing validation, metrics, drift, and alerts.
        """
        alerts: List[str] = []

        # 1. Schema Validation
        schema_val = self.validator.validate(current_features)
        if not schema_val.is_valid:
            alerts.append(f"CRITICAL: Schema validation failed with {len(schema_val.errors)} fatal errors.")

        # 2. Performance Quality Metrics (if ground truth and predictions are available)
        # Note: Performance evaluation requires verified AHP ground-truth labels.
        # Provisional engineering thresholds: Low-tier recall < 80%, Boundary cases > 15%.
        quality_metrics: Optional[ModelQualityMetrics] = None
        if current_labels is not None and current_preds is not None:
            quality_metrics = self.evaluator.evaluate(
                y_true=current_labels, y_pred=current_preds, y_probs=current_probs
            )
            low_recall = quality_metrics.per_class_metrics.get("Low", {}).get("recall", 1.0)
            if low_recall < 0.80:
                alerts.append(
                    f"WARNING: Low Preparedness Tier recall dropped to {low_recall:.2%}. "
                    "Risk of under-estimating highly vulnerable villages!"
                )
            if quality_metrics.boundary_case_ratio and quality_metrics.boundary_case_ratio > 0.15:
                alerts.append(
                    f"NOTICE: Elevated boundary case proportion ({quality_metrics.boundary_case_ratio:.1%}). "
                    "Higher likelihood of tier ambiguity."
                )

        # 3. Data Drift (if reference features provided and schema valid)
        # Provisional engineering threshold: Dataset drift alerted if > 33% of features drift.
        data_drift: Optional[DataDriftReport] = None
        if reference_features is not None and schema_val.is_valid:
            ref_aligned = self.validator.extract_and_align(reference_features)
            cur_aligned = self.validator.extract_and_align(current_features)
            data_drift = compute_data_drift(ref_aligned, cur_aligned, features=self.features)
            if data_drift.dataset_drift_detected:
                alerts.append(
                    f"DATA DRIFT ALERT: {data_drift.drifted_features_count} / {data_drift.total_features_evaluated} "
                    f"features ({data_drift.drift_share:.1%}) display significant distribution shift."
                )

        # 4. Prediction Drift (if probabilities provided for both)
        pred_drift: Optional[PredictionDriftReport] = None
        if reference_probs is not None and current_probs is not None:
            pred_drift = compute_prediction_drift(
                reference_probs=reference_probs,
                current_probs=current_probs,
                reference_preds=reference_preds.to_numpy() if reference_preds is not None else None,
                current_preds=current_preds.to_numpy() if current_preds is not None else None,
                class_names=self.target_classes,
            )
            if pred_drift.prediction_drift_detected:
                alerts.append(
                    "PREDICTION DRIFT ALERT: Model output probabilities or predicted class distributions "
                    "have diverged significantly from baseline."
                )

        # 5. Evidently status
        evidently_status = check_evidently_availability()

        # 6. Optional Evidently Suite Execution
        evidently_suite: Optional[EvidentlySuiteResult] = None
        if run_evidently:
            if not EVIDENTLY_AVAILABLE:
                raise EvidentlyExecutionError(
                    f"Evidently AI is not available in the active environment: {EVIDENTLY_IMPORT_ERROR}"
                )
            generator = EvidentlyReportGenerator(
                metadata_path=self.metadata_path,
                output_dir=evidently_output_dir,
            )
            evidently_suite = generator.run_suite(
                current_features=current_features,
                reference_features=reference_features,
                current_labels=current_labels,
                current_preds=current_preds,
                current_probs=current_probs,
                reference_labels=reference_labels,
                reference_preds=reference_preds,
                reference_probs=reference_probs,
            )
            if evidently_suite.status == "failed":
                alerts.append("CRITICAL: Evidently monitoring suite failed to generate reports.")
            elif evidently_suite.status == "partial":
                alerts.append("WARNING: One or more Evidently monitoring reports failed during suite execution.")

        return ComprehensiveMonitoringReport(
            report_id=str(uuid.uuid4()),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            model_artifact=self.metadata.get("model_artifact", "logistic_regression_tier.joblib"),
            model_version_metadata={
                "creation_timestamp_utc": self.metadata.get("creation_timestamp_utc"),
                "scikit_learn_version": self.metadata.get("scikit_learn_version"),
                "python_version": self.metadata.get("python_version"),
                "model_nature": self.metadata.get("model_nature"),
            },
            schema_validation=schema_val,
            quality_metrics=quality_metrics,
            data_drift=data_drift,
            prediction_drift=pred_drift,
            evidently_status=evidently_status,
            active_alerts=alerts,
            evidently_suite=evidently_suite,
        )
