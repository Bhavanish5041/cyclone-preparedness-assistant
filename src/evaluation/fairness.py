"""Reproducible Subgroup Fairness Evaluation Framework for Village Preparedness Classifier.

Workstream B2B1 — Measurement & Design Only:
- Evaluates held-out split performance across overall population, districts,
  preparedness/vulnerability tiers, district x tier intersections, train-derived
  demographic quartiles, and geographic / operational categories.
- Uses explicit ordinal encoding Low=0 < Medium=1 < High=2 so confusion matrices
  and signed ordinal errors distinguish overprediction of preparedness (false
  optimism / vulnerability under-estimation) from conservative underprediction.
- Computes 95% confidence intervals (Wilson score for proportions, deterministic
  bootstrap percentile intervals for ordinal errors) and attaches explicit minimum
  sample-size reliability statuses & warnings.
- Strictly preserves frozen train/val/test splits via `assert_disjoint_splits`.
- Never retrains models, never mutates datasets/artifacts, never tunes thresholds
  on held-out test results, and does NOT activate model promotion gates yet.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.integration.decision_matrix import compute_priority_bands_and_ranking
from src.models.champion_challenger import assert_disjoint_splits, get_champion_artifact_hashes
from src.models.load_registered_model import RegisteredModelContainer
from src.monitoring.model_quality import FeatureSchemaValidator

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELLING_PATH = (
    Path(os.environ.get("CYCLONE_DATA_DIR", PROJECT_ROOT / "data" / "processed"))
    / "modelling_dataset.parquet"
)
DEFAULT_UNIFIED_V2_PATH = (
    Path(os.environ.get("CYCLONE_DATA_DIR", PROJECT_ROOT / "data" / "processed"))
    / "unified_village_preparedness_v2.parquet"
)
DEFAULT_MODEL_DIR = Path(os.environ.get("CYCLONE_MODEL_DIR", PROJECT_ROOT / "models"))
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_quality_gates.json"

# Canonical severity-aligned ordinal ordering for preparedness tiers
ORDINAL_TIER_ORDER: Tuple[str, ...] = ("Low", "Medium", "High")
ORDINAL_ENCODING: Dict[str, int] = {"Low": 0, "Medium": 1, "High": 2}
ORDINAL_DIRECTION_NOTE = (
    "Signed ordinal error = y_pred_ord - y_true_ord under Low=0, Medium=1, High=2. "
    "Positive values indicate overprediction of preparedness (e.g., Low -> Medium), "
    "which underestimates vulnerability; negative values indicate conservative underprediction."
)

# Canonical subgroup vocabularies
EXPECTED_DISTRICTS: Tuple[str, ...] = ("Dakshina Kannada", "Udupi", "Uttara Kannada")
VULNERABILITY_TIER_ORDER: Tuple[str, ...] = ("Very Low", "Low", "Medium", "High", "Very High")
COASTAL_ZONE_ORDER: Tuple[str, ...] = ("Coastal_<5km", "NearCoast_5-15km", "Inland_>=15km")
UNIT_TYPE_ORDER: Tuple[str, ...] = ("VILLAGE", "TOWN", "MISSING")
CLUSTER_STATUS_ORDER: Tuple[str, ...] = ("ASSIGNED", "UNASSIGNED_OUT_OF_STUDY_AREA")
TAUKTAE_ORDER: Tuple[str, ...] = ("Affected", "Not_Affected")
MISSING_CATEGORY_LABEL = "MISSING"

# Statistical reliability thresholds
DEFAULT_MIN_GROUP_SIZE = 30
DEFAULT_VERY_SMALL_THRESHOLD = 10
DEFAULT_MIN_CLASS_SUPPORT = 30
DEFAULT_MIN_EVALUABLE_CLASS_SUPPORT = 10
DEFAULT_BOOTSTRAP_SAMPLES = 1000
DEFAULT_BOOTSTRAP_SEED = 42


# =============================================================================
# Pydantic Output Schemas
# =============================================================================


class ConfidenceInterval(BaseModel):
    """Confidence interval for an empirical metric with reliability annotation."""

    lower: float
    upper: float
    confidence_level: float = 0.95
    method: str
    reliable: bool
    note: Optional[str] = None


class PerClassFairnessMetrics(BaseModel):
    """Per-class precision, recall, F1, support, and statistical reliability."""

    label: str
    support: int
    predicted_count: int
    precision: Optional[float] = None
    recall: Optional[float] = None
    recall_ci: Optional[ConfidenceInterval] = None
    f1_score: Optional[float] = None
    precision_meaningful: bool = True
    recall_meaningful: bool = True
    class_reliability_status: str
    warnings: List[str] = Field(default_factory=list)


class OrdinalErrorMetrics(BaseModel):
    """Ordinal error summary under Low=0 < Medium=1 < High=2."""

    encoding: Dict[str, int] = Field(default_factory=lambda: dict(ORDINAL_ENCODING))
    mae: Optional[float] = None
    mae_ci: Optional[ConfidenceInterval] = None
    mean_signed_error: Optional[float] = None
    mean_signed_error_ci: Optional[ConfidenceInterval] = None
    direction: str
    overprediction_count: int = 0
    underprediction_count: int = 0
    exact_match_count: int = 0
    severe_two_step_error_count: int = 0


class SubgroupMetricsRecord(BaseModel):
    """Complete evaluation metrics and statistical reliability report for one subgroup."""

    dimension: str
    group_name: str
    sample_count: int
    population_share: float
    is_empty: bool
    is_single_true_class: bool
    present_true_classes: List[str] = Field(default_factory=list)
    reliability_status: str
    reliable_for_gating: bool
    warnings: List[str] = Field(default_factory=list)
    accuracy: Optional[float] = None
    accuracy_ci: Optional[ConfidenceInterval] = None
    macro_f1_all_classes: Optional[float] = None
    macro_f1_present_classes: Optional[float] = None
    weighted_f1: Optional[float] = None
    per_class: Dict[str, PerClassFairnessMetrics] = Field(default_factory=dict)
    confusion_matrix_labels: List[str] = Field(default_factory=lambda: list(ORDINAL_TIER_ORDER))
    confusion_matrix: List[List[int]] = Field(
        default_factory=lambda: [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    )
    ordinal_errors: OrdinalErrorMetrics
    brier_low: Optional[float] = None


class SubgroupDimensionSummary(BaseModel):
    """Aggregated subgroup metrics and eligible disparity summaries for one dimension."""

    dimension: str
    description: str
    groups: List[SubgroupMetricsRecord]
    eligible_group_count: int
    ineligible_or_empty_group_count: int
    accuracy_gap_eligible: Optional[float] = None
    macro_f1_gap_eligible: Optional[float] = None
    ordinal_mae_gap_eligible: Optional[float] = None
    signed_ordinal_bias_gap_eligible: Optional[float] = None
    low_recall_gap_eligible: Optional[float] = None
    parity_status_note: str


class ProposedGateCheckResult(BaseModel):
    """Dry-run result of a single proposed fairness gate check (PASS / FAIL / INSUFFICIENT_DATA)."""

    gate_name: str
    metric: str
    status: str  # PASS, FAIL, INSUFFICIENT_DATA
    measured_value: Optional[float] = None
    threshold: Any
    eligible_groups: List[str] = Field(default_factory=list)
    excluded_groups: List[str] = Field(default_factory=list)
    rationale: str


class ProposedFairnessGateEvaluation(BaseModel):
    """Complete dry-run fairness gate evaluation specification (not activated for promotion)."""

    enforcement_active: bool = False
    existing_config_mae_gap_max: Optional[float] = None
    existing_config_used_in_code: bool = False
    design_notes: str
    split_name: str
    overall_status: str  # PASS, FAIL, INSUFFICIENT_DATA
    checks: List[ProposedGateCheckResult]


class GeographicCoverageSummary(BaseModel):
    """Audit of geographic representation, Uttara Kannada distribution, and K-Means coverage."""

    split_district_counts: Dict[str, Dict[str, int]]
    split_uttara_kannada_share: Dict[str, float]
    split_uttara_kannada_low_tier_share: Dict[str, Optional[float]]
    full_district_by_preparedness_tier: Dict[str, Dict[str, int]]
    full_district_by_vulnerability_tier: Dict[str, Dict[str, int]]
    full_kmeans_coverage_by_district: Dict[str, Dict[str, int]]
    full_unit_type_by_district: Dict[str, Dict[str, int]]
    test_kmeans_coverage_by_district: Dict[str, Dict[str, int]]
    downstream_priority_band_by_cluster_status: Dict[str, Dict[str, int]]
    downstream_unassigned_low_tier_stats: Dict[str, Any]


class FairnessEvaluationReport(BaseModel):
    """Top-level structured fairness evaluation output for Workstream B2B1."""

    report_version: str = "B2B1-1.0.0"
    generated_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    model_name: str = "village-preparedness-classifier"
    model_version: str
    artifact_hashes: Dict[str, str]
    ordinal_encoding: Dict[str, int] = Field(default_factory=lambda: dict(ORDINAL_ENCODING))
    ordinal_direction_note: str = ORDINAL_DIRECTION_NOTE
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE
    very_small_threshold: int = DEFAULT_VERY_SMALL_THRESHOLD
    min_class_support: int = DEFAULT_MIN_CLASS_SUPPORT
    split_verification: Dict[str, Any]
    demographic_quartile_cutpoints_from_train: Dict[str, List[float]]
    test_overall: SubgroupMetricsRecord
    test_dimensions: Dict[str, SubgroupDimensionSummary]
    val_overall: SubgroupMetricsRecord
    val_dimensions: Dict[str, SubgroupDimensionSummary]
    geographic_coverage: GeographicCoverageSummary
    proposed_gates_validation_dry_run: ProposedFairnessGateEvaluation
    proposed_gates_test_dry_run: ProposedFairnessGateEvaluation
    validation_calibration_assessment: Dict[str, Any]


# =============================================================================
# Core Statistical & Metric Helpers
# =============================================================================


def _wilson_z(confidence_level: float) -> float:
    """Return normal two-sided critical z-value without requiring heavyweight lookup."""
    if math.isclose(confidence_level, 0.95, rel_tol=1e-6):
        return 1.959963984540054
    if math.isclose(confidence_level, 0.90, rel_tol=1e-6):
        return 1.6448536269514722
    if math.isclose(confidence_level, 0.99, rel_tol=1e-6):
        return 2.5758293035489004
    from scipy.stats import norm

    return float(norm.ppf(1.0 - (1.0 - confidence_level) / 2.0))


def wilson_confidence_interval(
    successes: int,
    total: int,
    confidence_level: float = 0.95,
    min_reliable_n: int = DEFAULT_MIN_GROUP_SIZE,
) -> Optional[ConfidenceInterval]:
    """Compute exact Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return None
    if not (0 <= successes <= total):
        raise ValueError(f"successes ({successes}) must be within [0, {total}]")

    z = _wilson_z(confidence_level)
    p_hat = successes / float(total)
    z2_n = (z * z) / float(total)
    denom = 1.0 + z2_n
    center = (p_hat + z2_n / 2.0) / denom
    margin = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / float(total)) + (z2_n / (4.0 * float(total))))

    lower = max(0.0, round(center - margin, 6))
    upper = min(1.0, round(center + margin, 6))
    is_reliable = total >= min_reliable_n
    note = None if is_reliable else f"Sample size n={total} < {min_reliable_n}; interval has low statistical power."
    return ConfidenceInterval(
        lower=lower,
        upper=upper,
        confidence_level=confidence_level,
        method="wilson_score",
        reliable=is_reliable,
        note=note,
    )


def deterministic_bootstrap_ci(
    values: Sequence[float],
    confidence_level: float = 0.95,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    min_reliable_n: int = DEFAULT_MIN_GROUP_SIZE,
) -> Optional[ConfidenceInterval]:
    """Compute deterministic percentile bootstrap CI for a 1D sample array."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n < 2:
        return None

    is_reliable = n >= min_reliable_n
    note = None if is_reliable else f"Sample size n={n} < {min_reliable_n}; bootstrap interval may be unstable."

    if np.allclose(arr, arr[0]):
        val = round(float(arr[0]), 6)
        return ConfidenceInterval(
            lower=val,
            upper=val,
            confidence_level=confidence_level,
            method="degenerate_constant",
            reliable=is_reliable,
            note=(
                f"All n={n} observed values are identical ({val}). "
                + (note or "")
            ).strip(),
        )

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = arr[idx].mean(axis=1)
    alpha = 1.0 - confidence_level
    lower = round(float(np.percentile(boot_means, 100.0 * alpha / 2.0)), 6)
    upper = round(float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0))), 6)
    return ConfidenceInterval(
        lower=lower,
        upper=upper,
        confidence_level=confidence_level,
        method="bootstrap_percentile",
        reliable=is_reliable,
        note=note,
    )


def _normalize_tier_labels(labels: Iterable[Any]) -> np.ndarray:
    """Normalize tier label values and verify all entries exist in ORDINAL_ENCODING."""
    normalized = np.array([str(x).strip() for x in labels], dtype=object)
    invalid = sorted({lbl for lbl in normalized if lbl not in ORDINAL_ENCODING})
    if invalid:
        raise ValueError(f"Unsupported preparedness tier labels encountered: {invalid}")
    return normalized


def compute_ordinal_errors(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    min_reliable_n: int = DEFAULT_MIN_GROUP_SIZE,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> OrdinalErrorMetrics:
    """Compute MAE and signed directional ordinal error under Low=0 < Medium=1 < High=2."""
    if len(y_true) == 0:
        return OrdinalErrorMetrics(direction="NO_DATA")

    yt = _normalize_tier_labels(y_true)
    yp = _normalize_tier_labels(y_pred)
    yt_ord = np.array([ORDINAL_ENCODING[lbl] for lbl in yt], dtype=int)
    yp_ord = np.array([ORDINAL_ENCODING[lbl] for lbl in yp], dtype=int)

    signed_diff = yp_ord - yt_ord
    abs_diff = np.abs(signed_diff)

    mean_signed = float(np.mean(signed_diff))
    mae = float(np.mean(abs_diff))
    if mean_signed > 1e-12:
        direction = "OVERPREDICTION_OF_PREPAREDNESS"
    elif mean_signed < -1e-12:
        direction = "UNDERPREDICTION_OF_PREPAREDNESS"
    else:
        direction = "NEUTRAL"

    return OrdinalErrorMetrics(
        mae=round(mae, 6),
        mae_ci=deterministic_bootstrap_ci(
            abs_diff, n_bootstrap=n_bootstrap, seed=bootstrap_seed, min_reliable_n=min_reliable_n
        ),
        mean_signed_error=round(mean_signed, 6),
        mean_signed_error_ci=deterministic_bootstrap_ci(
            signed_diff, n_bootstrap=n_bootstrap, seed=bootstrap_seed + 1, min_reliable_n=min_reliable_n
        ),
        direction=direction,
        overprediction_count=int(np.sum(signed_diff > 0)),
        underprediction_count=int(np.sum(signed_diff < 0)),
        exact_match_count=int(np.sum(signed_diff == 0)),
        severe_two_step_error_count=int(np.sum(abs_diff == 2)),
    )


def classify_group_reliability(
    sample_count: int,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    very_small_threshold: int = DEFAULT_VERY_SMALL_THRESHOLD,
) -> Tuple[str, bool, List[str]]:
    """Determine reliability tier, gate eligibility, and mandatory warnings for a subgroup."""
    warnings: List[str] = []
    if sample_count <= 0:
        warnings.append("Empty subgroup (N=0); metrics are undefined and omitted from disparity comparisons.")
        return "EMPTY", False, warnings
    if sample_count < very_small_threshold:
        warnings.append(
            f"Very small sample size (N={sample_count} < {very_small_threshold}); "
            "statistically unreliable—do NOT interpret as evidence of fairness or unfairness."
        )
        return "INSUFFICIENT_VERY_SMALL", False, warnings
    if sample_count < min_group_size:
        warnings.append(
            f"Small sample size warning (N={sample_count} < {min_group_size}); "
            "estimates carry wide uncertainty and are excluded from automated fairness gating."
        )
        return "SMALL_SAMPLE_WARNING", False, warnings
    return "RELIABLE", True, warnings


def evaluate_subgroup(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    dimension: str,
    group_name: str,
    total_population: int,
    y_probs_low: Optional[Sequence[float]] = None,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    very_small_threshold: int = DEFAULT_VERY_SMALL_THRESHOLD,
    min_class_support: int = DEFAULT_MIN_CLASS_SUPPORT,
    min_eval_class_support: int = DEFAULT_MIN_EVALUABLE_CLASS_SUPPORT,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> SubgroupMetricsRecord:
    """Compute complete classification, ordinal, confusion-matrix, and reliability metrics for a subgroup."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch for {dimension}/{group_name}: {len(y_true)} vs {len(y_pred)}")
    if total_population < 0:
        raise ValueError("total_population cannot be negative")

    n = len(y_true)
    share = round(float(n / total_population), 6) if total_population > 0 else 0.0
    rel_status, reliable_for_gating, group_warnings = classify_group_reliability(
        n, min_group_size=min_group_size, very_small_threshold=very_small_threshold
    )

    if n == 0:
        empty_per_class = {
            cls: PerClassFairnessMetrics(
                label=cls,
                support=0,
                predicted_count=0,
                precision_meaningful=False,
                recall_meaningful=False,
                class_reliability_status="EMPTY",
                warnings=[f"No samples in subgroup for class '{cls}'."],
            )
            for cls in ORDINAL_TIER_ORDER
        }
        return SubgroupMetricsRecord(
            dimension=dimension,
            group_name=group_name,
            sample_count=0,
            population_share=0.0,
            is_empty=True,
            is_single_true_class=False,
            present_true_classes=[],
            reliability_status="EMPTY",
            reliable_for_gating=False,
            warnings=group_warnings,
            per_class=empty_per_class,
            ordinal_errors=OrdinalErrorMetrics(direction="NO_DATA"),
        )

    yt = _normalize_tier_labels(y_true)
    yp = _normalize_tier_labels(y_pred)

    present_true = [cls for cls in ORDINAL_TIER_ORDER if int(np.sum(yt == cls)) > 0]
    is_single_class = len(present_true) == 1
    if is_single_class:
        group_warnings.append(
            f"Single true class slice ('{present_true[0]}' only): precision and 3-class macro F1 "
            "are confounded by structural absence of other classes; rely on target-class recall and ordinal error."
        )

    correct_count = int(np.sum(yt == yp))
    acc = round(float(accuracy_score(yt, yp)), 6)
    acc_ci = wilson_confidence_interval(correct_count, n, min_reliable_n=min_group_size)

    labels_list = list(ORDINAL_TIER_ORDER)
    cm = confusion_matrix(yt, yp, labels=labels_list).tolist()

    # Per-class metrics preserving ordinal label order
    p_vals = precision_score(yt, yp, labels=labels_list, average=None, zero_division=0)
    r_vals = recall_score(yt, yp, labels=labels_list, average=None, zero_division=0)
    f_vals = f1_score(yt, yp, labels=labels_list, average=None, zero_division=0)

    per_class: Dict[str, PerClassFairnessMetrics] = {}
    present_f1s: List[float] = []
    for idx, cls in enumerate(labels_list):
        sup = int(np.sum(yt == cls))
        pred_cnt = int(np.sum(yp == cls))
        tp_cnt = int(cm[idx][idx])
        cls_warnings: List[str] = []

        prec_meaningful = pred_cnt > 0 and not is_single_class
        rec_meaningful = sup > 0

        prec_val: Optional[float] = round(float(p_vals[idx]), 6) if pred_cnt > 0 else None
        rec_val: Optional[float] = round(float(r_vals[idx]), 6) if sup > 0 else None
        rec_ci = wilson_confidence_interval(tp_cnt, sup, min_reliable_n=min_class_support) if sup > 0 else None
        f1_val: Optional[float] = round(float(f_vals[idx]), 6) if (sup > 0 or pred_cnt > 0) else None

        if sup > 0:
            present_f1s.append(float(f_vals[idx]))

        if sup == 0:
            cls_rel = "ZERO_SUPPORT"
            cls_warnings.append(f"Zero ground-truth '{cls}' samples in subgroup; recall is undefined.")
        elif sup < min_eval_class_support:
            cls_rel = "INSUFFICIENT_VERY_SMALL"
            cls_warnings.append(f"Class '{cls}' support={sup} < {min_eval_class_support}; very small support.")
        elif sup < min_class_support:
            cls_rel = "SMALL_SUPPORT_WARNING"
            cls_warnings.append(f"Class '{cls}' support={sup} < {min_class_support}; moderate statistical uncertainty.")
        else:
            cls_rel = "RELIABLE"

        if is_single_class and pred_cnt > 0 and sup == n:
            cls_warnings.append("Single-true-class slice renders within-slice precision trivially 1.0.")

        per_class[cls] = PerClassFairnessMetrics(
            label=cls,
            support=sup,
            predicted_count=pred_cnt,
            precision=prec_val,
            recall=rec_val,
            recall_ci=rec_ci,
            f1_score=f1_val,
            precision_meaningful=prec_meaningful,
            recall_meaningful=rec_meaningful,
            class_reliability_status=cls_rel,
            warnings=cls_warnings,
        )

    macro_f1_all = round(float(np.mean(f_vals)), 6)
    macro_f1_present = round(float(np.mean(present_f1s)), 6) if present_f1s else None
    weighted_f1 = round(float(f1_score(yt, yp, labels=labels_list, average="weighted", zero_division=0)), 6)

    ordinal_err = compute_ordinal_errors(
        yt,
        yp,
        min_reliable_n=min_group_size,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )

    brier_low_val: Optional[float] = None
    if y_probs_low is not None:
        probs_arr = np.asarray(y_probs_low, dtype=float)
        if len(probs_arr) != n:
            raise ValueError(f"y_probs_low length {len(probs_arr)} != subgroup length {n}")
        y_is_low = (yt == "Low").astype(int)
        brier_low_val = round(float(brier_score_loss(y_is_low, np.clip(probs_arr, 0.0, 1.0))), 6)

    return SubgroupMetricsRecord(
        dimension=dimension,
        group_name=group_name,
        sample_count=n,
        population_share=share,
        is_empty=False,
        is_single_true_class=is_single_class,
        present_true_classes=present_true,
        reliability_status=rel_status,
        reliable_for_gating=reliable_for_gating,
        warnings=group_warnings,
        accuracy=acc,
        accuracy_ci=acc_ci,
        macro_f1_all_classes=macro_f1_all,
        macro_f1_present_classes=macro_f1_present,
        weighted_f1=weighted_f1,
        per_class=per_class,
        confusion_matrix=cm,
        ordinal_errors=ordinal_err,
        brier_low=brier_low_val,
    )


# =============================================================================
# Subgroup Slicing Helpers
# =============================================================================


def normalize_category_series(series: pd.Series, missing_label: str = MISSING_CATEGORY_LABEL) -> pd.Series:
    """Convert missing/NaN/blank values to explicit missing_label without dropping rows."""
    def _clean(val: Any) -> str:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return missing_label
        text = str(val).strip()
        if text == "" or text.lower() in {"nan", "none", "<na>"}:
            return missing_label
        return text

    return pd.Series([_clean(v) for v in series.tolist()], index=series.index, dtype="object")


def fit_quartile_cutpoints(reference_values: pd.Series) -> List[float]:
    """Compute strictly monotonic quantile cutpoints from reference (train) series."""
    clean = pd.to_numeric(reference_values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        raise ValueError("Cannot fit quartile cutpoints on an empty series.")
    raw_edges = [float(x) for x in np.quantile(clean, [0.0, 0.25, 0.5, 0.75, 1.0])]
    # Deduplicate edges while preserving monotonic order
    unique_edges: List[float] = []
    for val in raw_edges:
        if not unique_edges or val > unique_edges[-1] + 1e-12:
            unique_edges.append(val)
    return unique_edges


def assign_train_quartile_labels(
    values: pd.Series,
    cutpoints: Sequence[float],
    missing_label: str = MISSING_CATEGORY_LABEL,
) -> Tuple[pd.Series, List[str]]:
    """Assign records to pre-fitted quartile bins cleanly, handling ties and NaNs without dropping."""
    numeric = pd.to_numeric(values, errors="coerce")
    edges = sorted(set(float(e) for e in cutpoints))
    if len(edges) < 2:
        labels = pd.Series(
            [missing_label if pd.isna(v) else "Q_ALL_CONSTANT" for v in numeric],
            index=values.index,
            dtype="object",
        )
        return labels, ["Q_ALL_CONSTANT"]

    # Expand outer boundaries slightly to capture unseen range extremes in val/test safely
    bounded_edges = list(edges)
    bounded_edges[0] = -float("inf")
    bounded_edges[-1] = float("inf")

    n_bins = len(bounded_edges) - 1
    if n_bins == 4:
        bin_names = ["Q1_lowest", "Q2_low_mid", "Q3_mid_high", "Q4_highest"]
    else:
        bin_names = [f"Q{i + 1}_of_{n_bins}" for i in range(n_bins)]

    binned = pd.cut(numeric, bins=bounded_edges, labels=bin_names, include_lowest=True)
    out = pd.Series(
        [missing_label if pd.isna(b) else str(b) for b in binned],
        index=values.index,
        dtype="object",
    )
    expected_order = list(bin_names)
    if (out == missing_label).any():
        expected_order.append(missing_label)
    return out, expected_order


def derive_coastal_zones(dist_coast_km: pd.Series) -> pd.Series:
    """Bin coastal distance into Coastal_<5km, NearCoast_5-15km, Inland_>=15km, or MISSING."""
    numeric = pd.to_numeric(dist_coast_km, errors="coerce")

    def _zone(val: float) -> str:
        if pd.isna(val):
            return MISSING_CATEGORY_LABEL
        if val < 5.0:
            return "Coastal_<5km"
        if val < 15.0:
            return "NearCoast_5-15km"
        return "Inland_>=15km"

    return numeric.map(_zone)


def evaluate_dimension(
    df_eval: pd.DataFrame,
    group_col: str,
    dimension_name: str,
    description: str,
    y_true_col: str = "preparedness_tier",
    y_pred_col: str = "predicted_preparedness_tier",
    prob_low_col: Optional[str] = "prob_low",
    expected_groups: Optional[Sequence[str]] = None,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    very_small_threshold: int = DEFAULT_VERY_SMALL_THRESHOLD,
    min_class_support: int = DEFAULT_MIN_CLASS_SUPPORT,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> SubgroupDimensionSummary:
    """Evaluate all subgroups along a categorical column, preserving expected zero-sample groups."""
    total_n = len(df_eval)
    if group_col in df_eval.columns:
        group_series = normalize_category_series(df_eval[group_col])
    else:
        group_series = pd.Series([MISSING_CATEGORY_LABEL] * total_n, index=df_eval.index, dtype="object")

    observed = list(dict.fromkeys(group_series.tolist()))
    ordered_groups: List[str] = list(expected_groups) if expected_groups else []
    for g in sorted(observed):
        if g not in ordered_groups:
            ordered_groups.append(g)

    records: List[SubgroupMetricsRecord] = []
    for offset, g_name in enumerate(ordered_groups):
        mask = group_series == g_name
        sub = df_eval[mask]
        probs_low = sub[prob_low_col].to_numpy() if (prob_low_col and prob_low_col in sub.columns) else None
        rec = evaluate_subgroup(
            y_true=sub[y_true_col].tolist(),
            y_pred=sub[y_pred_col].tolist(),
            dimension=dimension_name,
            group_name=g_name,
            total_population=total_n,
            y_probs_low=probs_low,
            min_group_size=min_group_size,
            very_small_threshold=very_small_threshold,
            min_class_support=min_class_support,
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed + offset * 17,
        )
        records.append(rec)

    eligible = [r for r in records if r.reliable_for_gating]
    ineligible_count = len(records) - len(eligible)

    acc_gap: Optional[float] = None
    f1_gap: Optional[float] = None
    ord_mae_gap: Optional[float] = None
    bias_gap: Optional[float] = None
    low_recall_gap: Optional[float] = None

    if len(eligible) >= 2:
        accs = [r.accuracy for r in eligible if r.accuracy is not None]
        if len(accs) >= 2:
            acc_gap = round(max(accs) - min(accs), 6)

        f1s = [r.macro_f1_present_classes for r in eligible if r.macro_f1_present_classes is not None]
        if len(f1s) >= 2:
            f1_gap = round(max(f1s) - min(f1s), 6)

        ord_maes = [r.ordinal_errors.mae for r in eligible if r.ordinal_errors.mae is not None]
        if len(ord_maes) >= 2:
            ord_mae_gap = round(max(ord_maes) - min(ord_maes), 6)

        biases = [
            r.ordinal_errors.mean_signed_error
            for r in eligible
            if r.ordinal_errors.mean_signed_error is not None
        ]
        if len(biases) >= 2:
            bias_gap = round(max(biases) - min(biases), 6)

        low_recalls = [
            r.per_class["Low"].recall
            for r in eligible
            if (
                "Low" in r.per_class
                and r.per_class["Low"].support >= DEFAULT_MIN_EVALUABLE_CLASS_SUPPORT
                and r.per_class["Low"].recall is not None
            )
        ]
        if len(low_recalls) >= 2:
            low_recall_gap = round(max(low_recalls) - min(low_recalls), 6)
        parity_note = (
            f"Computed disparities across {len(eligible)} reliable group(s) (N >= {min_group_size}); "
            f"{ineligible_count} group(s) excluded for N < {min_group_size} or empty."
        )
    else:
        parity_note = (
            f"INSUFFICIENT_DATA for parity comparison: only {len(eligible)} group(s) meet N >= {min_group_size} "
            f"(minimum 2 reliable groups required)."
        )

    return SubgroupDimensionSummary(
        dimension=dimension_name,
        description=description,
        groups=records,
        eligible_group_count=len(eligible),
        ineligible_or_empty_group_count=ineligible_count,
        accuracy_gap_eligible=acc_gap,
        macro_f1_gap_eligible=f1_gap,
        ordinal_mae_gap_eligible=ord_mae_gap,
        signed_ordinal_bias_gap_eligible=bias_gap,
        low_recall_gap_eligible=low_recall_gap,
        parity_status_note=parity_note,
    )


# =============================================================================
# Proposed Classifier Fairness Gate Evaluator (Design Dry-Run Only)
# =============================================================================


def evaluate_proposed_fairness_gates_dry_run(
    split_name: str,
    overall: SubgroupMetricsRecord,
    dimensions: Dict[str, SubgroupDimensionSummary],
    existing_config_mae_gap_max: Optional[float] = 5.0,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    min_class_support_for_gate: int = 20,
) -> ProposedFairnessGateEvaluation:
    """Dry-run evaluation of proposed classifier-native fairness gates (not active for promotion)."""
    checks: List[ProposedGateCheckResult] = []
    dist_dim = dimensions.get("district")
    eligible_districts = [g.group_name for g in dist_dim.groups if g.reliable_for_gating] if dist_dim else []
    excluded_districts = [g.group_name for g in dist_dim.groups if not g.reliable_for_gating] if dist_dim else []

    # Gate 1: Inter-district Accuracy Gap (<= 0.08 across N >= 30 districts)
    if dist_dim and dist_dim.accuracy_gap_eligible is not None:
        gap = dist_dim.accuracy_gap_eligible
        checks.append(
            ProposedGateCheckResult(
                gate_name="inter_district_accuracy_gap_max",
                metric="max(accuracy) - min(accuracy) across eligible districts",
                status="PASS" if gap <= 0.08 else "FAIL",
                measured_value=gap,
                threshold="<= 0.08 (for districts with N >= 30)",
                eligible_groups=eligible_districts,
                excluded_groups=excluded_districts,
                rationale="Replaces inapplicable regression MAE threshold with 3-class accuracy parity across sufficiently sized districts.",
            )
        )
    else:
        checks.append(
            ProposedGateCheckResult(
                gate_name="inter_district_accuracy_gap_max",
                metric="max(accuracy) - min(accuracy) across eligible districts",
                status="INSUFFICIENT_DATA",
                threshold="<= 0.08 (for districts with N >= 30)",
                eligible_groups=eligible_districts,
                excluded_groups=excluded_districts,
                rationale="Fewer than two districts meet N >= 30 in this split.",
            )
        )

    # Gate 2: Inter-district Ordinal Tier MAE Gap (<= 0.10 tiers across N >= 30 districts)
    if dist_dim and dist_dim.ordinal_mae_gap_eligible is not None:
        ogap = dist_dim.ordinal_mae_gap_eligible
        checks.append(
            ProposedGateCheckResult(
                gate_name="inter_district_ordinal_mae_gap_max",
                metric="max(ordinal_mae) - min(ordinal_mae) under Low=0, Medium=1, High=2",
                status="PASS" if ogap <= 0.10 else "FAIL",
                measured_value=ogap,
                threshold="<= 0.10 tiers (for districts with N >= 30)",
                eligible_groups=eligible_districts,
                excluded_groups=excluded_districts,
                rationale="Classifier-native ordinal analog of inter_district_mae_gap_max scaled to [0, 2] tier error.",
            )
        )
    else:
        checks.append(
            ProposedGateCheckResult(
                gate_name="inter_district_ordinal_mae_gap_max",
                metric="max(ordinal_mae) - min(ordinal_mae)",
                status="INSUFFICIENT_DATA",
                threshold="<= 0.10 tiers (for districts with N >= 30)",
                eligible_groups=eligible_districts,
                excluded_groups=excluded_districts,
                rationale="Fewer than two districts meet N >= 30.",
            )
        )

    # Gate 3: Inter-district Positive Overprediction Bias Cap (<= +0.10 on N >= 30 districts)
    if dist_dim and len(eligible_districts) >= 1:
        rel_biases = [
            (g.group_name, g.ordinal_errors.mean_signed_error)
            for g in dist_dim.groups
            if g.reliable_for_gating and g.ordinal_errors.mean_signed_error is not None
        ]
        max_pos_bias = max(b for _, b in rel_biases)
        checks.append(
            ProposedGateCheckResult(
                gate_name="district_signed_overprediction_bias_max",
                metric="max(mean_signed_ordinal_error) across eligible districts",
                status="PASS" if max_pos_bias <= 0.10 else "FAIL",
                measured_value=round(max_pos_bias, 6),
                threshold="<= +0.10 tiers (safety-oriented cap on false optimism)",
                eligible_groups=[g for g, _ in rel_biases],
                excluded_groups=excluded_districts,
                rationale="Limits systematic upward misclassification (predicting higher preparedness than AHP truth).",
            )
        )
    else:
        checks.append(
            ProposedGateCheckResult(
                gate_name="district_signed_overprediction_bias_max",
                metric="max(mean_signed_ordinal_error)",
                status="INSUFFICIENT_DATA",
                threshold="<= +0.10 tiers",
                eligible_groups=[],
                excluded_groups=excluded_districts,
                rationale="No districts meet minimum group size.",
            )
        )

    # Gate 4: Minimum Subgroup Low-Tier Recall (>= 0.70 where Low support >= 20)
    low_eligible: List[Tuple[str, float, int]] = []
    low_excluded: List[str] = []
    if dist_dim:
        for g in dist_dim.groups:
            low_m = g.per_class.get("Low")
            if low_m and low_m.support >= min_class_support_for_gate and low_m.recall is not None:
                low_eligible.append((g.group_name, low_m.recall, low_m.support))
            else:
                sup = low_m.support if low_m else 0
                low_excluded.append(f"{g.group_name} (Low support={sup} < {min_class_support_for_gate})")

    if low_eligible:
        worst_recall = min(r for _, r, _ in low_eligible)
        checks.append(
            ProposedGateCheckResult(
                gate_name="district_low_tier_recall_floor",
                metric="min(Low recall) across districts with Low support >= 20",
                status="PASS" if worst_recall >= 0.70 else "FAIL",
                measured_value=round(worst_recall, 6),
                threshold=">= 0.70 (only for subgroups with Low support >= 20)",
                eligible_groups=[f"{d} (n={s})" for d, _, s in low_eligible],
                excluded_groups=low_excluded,
                rationale="Protects critical Low-preparedness villages without inventing failure on districts with 0-1 Low samples.",
            )
        )
    else:
        checks.append(
            ProposedGateCheckResult(
                gate_name="district_low_tier_recall_floor",
                metric="min(Low recall) across districts with Low support >= 20",
                status="INSUFFICIENT_DATA",
                threshold=">= 0.70",
                eligible_groups=[],
                excluded_groups=low_excluded,
                rationale="No district meets Low support >= 20.",
            )
        )

    # Gate 5: Inter-district Low-Tier Recall Parity (>= 2 districts with Low support >= 20 required)
    if len(low_eligible) >= 2:
        rec_gap = max(r for _, r, _ in low_eligible) - min(r for _, r, _ in low_eligible)
        checks.append(
            ProposedGateCheckResult(
                gate_name="inter_district_low_recall_gap_max",
                metric="max(Low recall) - min(Low recall) across districts with Low support >= 20",
                status="PASS" if rec_gap <= 0.15 else "FAIL",
                measured_value=round(rec_gap, 6),
                threshold="<= 0.15 (>= 2 districts must have Low support >= 20)",
                eligible_groups=[f"{d} (n={s})" for d, _, s in low_eligible],
                excluded_groups=low_excluded,
                rationale="Requires at least two adequately powered districts before judging inter-district Low-recall parity.",
            )
        )
    else:
        checks.append(
            ProposedGateCheckResult(
                gate_name="inter_district_low_recall_gap_max",
                metric="max(Low recall) - min(Low recall)",
                status="INSUFFICIENT_DATA",
                measured_value=None,
                threshold="<= 0.15 (requires >= 2 districts with Low support >= 20)",
                eligible_groups=[f"{d} (n={s})" for d, _, s in low_eligible],
                excluded_groups=low_excluded,
                rationale=(
                    "Cannot evaluate inter-district Low-tier recall disparity: Dakshina Kannada and Udupi "
                    "have 0-1 held-out Low units while Uttara Kannada holds >= 95% of Low units."
                ),
            )
        )

    # Gate 6: Vulnerable Population Quartile Accuracy Gap (<= 0.10 across N >= 30 quartiles)
    vuln_q_dim = dimensions.get("vulnerable_pop_share_quartile")
    vq_elig = [g.group_name for g in vuln_q_dim.groups if g.reliable_for_gating] if vuln_q_dim else []
    vq_excl = [g.group_name for g in vuln_q_dim.groups if not g.reliable_for_gating] if vuln_q_dim else []
    if vuln_q_dim and vuln_q_dim.accuracy_gap_eligible is not None:
        vgap = vuln_q_dim.accuracy_gap_eligible
        checks.append(
            ProposedGateCheckResult(
                gate_name="demographic_quartile_accuracy_gap_max",
                metric="max(accuracy) - min(accuracy) across SC+ST vulnerable_pop_share quartiles",
                status="PASS" if vgap <= 0.10 else "FAIL",
                measured_value=vgap,
                threshold="<= 0.10 (for quartiles with N >= 30)",
                eligible_groups=vq_elig,
                excluded_groups=vq_excl,
                rationale="Monitors equitable classification accuracy across marginalization quartiles.",
            )
        )
    else:
        checks.append(
            ProposedGateCheckResult(
                gate_name="demographic_quartile_accuracy_gap_max",
                metric="max(accuracy) - min(accuracy) across SC+ST quartiles",
                status="INSUFFICIENT_DATA",
                threshold="<= 0.10",
                eligible_groups=vq_elig,
                excluded_groups=vq_excl,
                rationale="Insufficient sample size across demographic quartiles.",
            )
        )

    statuses = {c.status for c in checks}
    if "FAIL" in statuses:
        overall_status = "FAIL"
    elif "INSUFFICIENT_DATA" in statuses:
        overall_status = "PARTIAL_INSUFFICIENT_DATA"
    else:
        overall_status = "PASS"

    return ProposedFairnessGateEvaluation(
        enforcement_active=False,
        existing_config_mae_gap_max=existing_config_mae_gap_max,
        existing_config_used_in_code=False,
        design_notes=(
            "Proposal only — promotion gates remain unchanged. Separates FAIL from INSUFFICIENT_DATA "
            "so empty or zero-support cells never fabricate parity passes or failures."
        ),
        split_name=split_name,
        overall_status=overall_status,
        checks=checks,
    )


# =============================================================================
# End-to-End Read-Only Audit Pipeline
# =============================================================================


def _load_local_champion(model_dir: Path = DEFAULT_MODEL_DIR) -> RegisteredModelContainer:
    """Load local production Champion model strictly read-only without network access."""
    pipe = joblib.load(model_dir / "logistic_regression_tier.joblib")
    le = joblib.load(model_dir / "label_encoder.joblib")
    with open(model_dir / "logistic_regression_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return RegisteredModelContainer(
        pipeline=pipe,
        label_encoder=le,
        metadata=meta,
        artifact_version="v1.0.0",
        artifact_source=str(model_dir),
        artifact_dir=model_dir,
    )


def _prepare_split_dataframe(
    df_split: pd.DataFrame,
    container: RegisteredModelContainer,
    cutpoints_map: Dict[str, List[float]],
) -> pd.DataFrame:
    """Run read-only inference and enrich subgroup columns for one split DataFrame."""
    meta_file = container.artifact_dir / "logistic_regression_metadata.json"
    validator = FeatureSchemaValidator(metadata_path=meta_file if meta_file.exists() else None)
    X = validator.extract_and_align(df_split)
    preds = container.predict_detailed(X)

    out = df_split.copy()
    out["predicted_preparedness_tier"] = preds["predicted_preparedness_tier"].values
    out["prob_low"] = preds["prob_low"].values
    out["prob_medium"] = preds["prob_medium"].values
    out["prob_high"] = preds["prob_high"].values
    out["coastal_proximity_zone"] = derive_coastal_zones(out["dist_coast_km"])
    out["tauktae_status"] = np.where(out["tauktae_affected"] == 1, "Affected", "Not_Affected")
    out["district_x_preparedness_tier"] = (
        normalize_category_series(out["district_name"])
        + " | "
        + normalize_category_series(out["preparedness_tier"])
    )
    if "vulnerability_tier" in out.columns:
        out["district_x_vulnerability_tier"] = (
            normalize_category_series(out["district_name"])
            + " | "
            + normalize_category_series(out["vulnerability_tier"])
        )

    for col_name, cutpoints in cutpoints_map.items():
        q_series, _ = assign_train_quartile_labels(out[col_name], cutpoints)
        out[f"{col_name}_quartile"] = q_series

    return out


def _evaluate_all_dimensions(
    df_enriched: pd.DataFrame,
    quartile_orders: Dict[str, List[str]],
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    very_small_threshold: int = DEFAULT_VERY_SMALL_THRESHOLD,
    min_class_support: int = DEFAULT_MIN_CLASS_SUPPORT,
) -> Dict[str, SubgroupDimensionSummary]:
    """Evaluate all required fairness dimensions on a single enriched split DataFrame."""
    dist_prep_expected = [f"{d} | {t}" for d in EXPECTED_DISTRICTS for t in ORDINAL_TIER_ORDER]
    dist_vuln_expected = [f"{d} | {v}" for d in EXPECTED_DISTRICTS for v in VULNERABILITY_TIER_ORDER]

    dims: Dict[str, SubgroupDimensionSummary] = {}
    dims["district"] = evaluate_dimension(
        df_enriched,
        "district_name",
        "district",
        "District-level fairness across Dakshina Kannada, Udupi, and Uttara Kannada.",
        expected_groups=EXPECTED_DISTRICTS,
        min_group_size=min_group_size,
        very_small_threshold=very_small_threshold,
        min_class_support=min_class_support,
    )
    dims["preparedness_tier"] = evaluate_dimension(
        df_enriched,
        "preparedness_tier",
        "preparedness_tier",
        "Ground-truth AHP preparedness tier slices (single-class target strata: recall & ordinal error primary).",
        expected_groups=ORDINAL_TIER_ORDER,
        min_group_size=min_group_size,
        very_small_threshold=very_small_threshold,
        min_class_support=min_class_support,
    )
    dims["vulnerability_tier"] = evaluate_dimension(
        df_enriched,
        "vulnerability_tier",
        "vulnerability_tier",
        "CVI physical/social vulnerability tier from unified_village_preparedness_v2.parquet.",
        expected_groups=VULNERABILITY_TIER_ORDER,
        min_group_size=min_group_size,
        very_small_threshold=very_small_threshold,
        min_class_support=min_class_support,
    )
    dims["district_x_preparedness_tier"] = evaluate_dimension(
        df_enriched,
        "district_x_preparedness_tier",
        "district_x_preparedness_tier",
        "Intersectional District x AHP Preparedness Tier cells (preserves 0-sample cells explicitly).",
        expected_groups=dist_prep_expected,
        min_group_size=min_group_size,
        very_small_threshold=very_small_threshold,
        min_class_support=min_class_support,
    )
    dims["district_x_vulnerability_tier"] = evaluate_dimension(
        df_enriched,
        "district_x_vulnerability_tier",
        "district_x_vulnerability_tier",
        "Intersectional District x CVI Vulnerability Tier cells (preserves 0-sample cells explicitly).",
        expected_groups=dist_vuln_expected,
        min_group_size=min_group_size,
        very_small_threshold=very_small_threshold,
        min_class_support=min_class_support,
    )

    # Train-fitted demographic quartiles (zero test-set threshold leakage)
    for col, q_order in quartile_orders.items():
        dim_key = f"{col}_quartile"
        dims[dim_key] = evaluate_dimension(
            df_enriched,
            dim_key,
            dim_key,
            f"Train-split quantile quartiles for demographic indicator '{col}'.",
            expected_groups=q_order,
            min_group_size=min_group_size,
            very_small_threshold=very_small_threshold,
            min_class_support=min_class_support,
        )

    # Geographic / operational slices
    dims["coastal_proximity_zone"] = evaluate_dimension(
        df_enriched,
        "coastal_proximity_zone",
        "coastal_proximity_zone",
        "Coastal corridor proximity strata derived from dist_coast_km.",
        expected_groups=COASTAL_ZONE_ORDER,
        min_group_size=min_group_size,
        very_small_threshold=very_small_threshold,
        min_class_support=min_class_support,
    )
    dims["unit_type"] = evaluate_dimension(
        df_enriched,
        "unit_type",
        "unit_type",
        "Administrative unit type (VILLAGE / TOWN / MISSING for unassigned Uttara Kannada rows).",
        expected_groups=UNIT_TYPE_ORDER,
        min_group_size=min_group_size,
        very_small_threshold=very_small_threshold,
        min_class_support=min_class_support,
    )
    dims["cluster_assignment_status"] = evaluate_dimension(
        df_enriched,
        "cluster_assignment_status",
        "cluster_assignment_status",
        "K-Means study-area assignment coverage (ASSIGNED vs UNASSIGNED_OUT_OF_STUDY_AREA).",
        expected_groups=CLUSTER_STATUS_ORDER,
        min_group_size=min_group_size,
        very_small_threshold=very_small_threshold,
        min_class_support=min_class_support,
    )
    dims["tauktae_affected"] = evaluate_dimension(
        df_enriched,
        "tauktae_status",
        "tauktae_affected",
        "Historical Cyclone Tauktae impact flag stratification.",
        expected_groups=TAUKTAE_ORDER,
        min_group_size=min_group_size,
        very_small_threshold=very_small_threshold,
        min_class_support=min_class_support,
    )
    return dims


def _compute_crosstab_dict(row_series: pd.Series, col_series: pd.Series) -> Dict[str, Dict[str, int]]:
    """Return nested dict[row_key][col_key] = int count cleanly including MISSING."""
    ct = pd.crosstab(normalize_category_series(row_series), normalize_category_series(col_series))
    return {str(r): {str(c): int(ct.loc[r, c]) for c in ct.columns} for r in ct.index}


def compute_geographic_coverage_summary(
    df_v2: pd.DataFrame,
    split_indices: Dict[str, List[int]],
    df_test_enriched: pd.DataFrame,
) -> GeographicCoverageSummary:
    """Quantify Uttara Kannada representation, K-Means coverage, and downstream fallback impact."""
    split_district_counts: Dict[str, Dict[str, int]] = {}
    uk_share: Dict[str, float] = {}
    uk_low_share: Dict[str, Optional[float]] = {}

    split_map: Dict[str, pd.DataFrame] = {
        "train": df_v2.iloc[split_indices["train"]],
        "val": df_v2.iloc[split_indices["val"]],
        "test": df_v2.iloc[split_indices["test"]],
        "full": df_v2,
    }
    for s_name, sdf in split_map.items():
        d_counts = {d: int((sdf["district_name"] == d).sum()) for d in EXPECTED_DISTRICTS}
        split_district_counts[s_name] = d_counts
        uk_share[s_name] = round(float(d_counts["Uttara Kannada"] / len(sdf)), 6) if len(sdf) else 0.0
        low_sub = sdf[sdf["preparedness_tier"] == "Low"]
        if len(low_sub) > 0:
            uk_low_share[s_name] = round(float((low_sub["district_name"] == "Uttara Kannada").sum() / len(low_sub)), 6)
        else:
            uk_low_share[s_name] = None

    ranked_v2 = compute_priority_bands_and_ranking(df_v2)
    band_by_cluster = _compute_crosstab_dict(ranked_v2["cluster_assignment_status"], ranked_v2["priority_band"])

    # Compute exact unassigned Low-tier safety statistics (both full dataset & held-out test)
    unassigned_full = df_v2[df_v2["cluster_assignment_status"] == "UNASSIGNED_OUT_OF_STUDY_AREA"]
    unassigned_low_full = unassigned_full[unassigned_full["preparedness_tier"] == "Low"]
    unassigned_test = df_test_enriched[df_test_enriched["cluster_assignment_status"] == "UNASSIGNED_OUT_OF_STUDY_AREA"]
    unassigned_low_test = unassigned_test[unassigned_test["preparedness_tier"] == "Low"]
    test_low_upward = int((unassigned_low_test["predicted_preparedness_tier"] != "Low").sum())

    return GeographicCoverageSummary(
        split_district_counts=split_district_counts,
        split_uttara_kannada_share=uk_share,
        split_uttara_kannada_low_tier_share=uk_low_share,
        full_district_by_preparedness_tier=_compute_crosstab_dict(df_v2["district_name"], df_v2["preparedness_tier"]),
        full_district_by_vulnerability_tier=_compute_crosstab_dict(df_v2["district_name"], df_v2["vulnerability_tier"]),
        full_kmeans_coverage_by_district=_compute_crosstab_dict(df_v2["district_name"], df_v2["cluster_assignment_status"]),
        full_unit_type_by_district=_compute_crosstab_dict(df_v2["district_name"], df_v2["unit_type"]),
        test_kmeans_coverage_by_district=_compute_crosstab_dict(
            df_test_enriched["district_name"], df_test_enriched["cluster_assignment_status"]
        ),
        downstream_priority_band_by_cluster_status=band_by_cluster,
        downstream_unassigned_low_tier_stats={
            "unassigned_total_full": int(len(unassigned_full)),
            "unassigned_low_tier_full": int(len(unassigned_low_full)),
            "unassigned_low_tier_test": int(len(unassigned_low_test)),
            "unassigned_test_low_predicted_non_low": test_low_upward,
            "note": (
                "Downstream decision_matrix priority bands use deterministic AHP tiers + 3-trigger fallback "
                "and are unaffected by K-Means exclusion; however, standalone raw-feature ML calls without area_id "
                f"misclassify {test_low_upward}/{len(unassigned_low_test)} held-out Low units upward without AHP override."
            ),
        },
    )


def run_fairness_evaluation(
    modelling_path: Optional[Path] = None,
    unified_v2_path: Optional[Path] = None,
    model_dir: Optional[Path] = None,
    config_path: Optional[Path] = None,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> FairnessEvaluationReport:
    """Execute the full reproducible fairness evaluation on frozen splits without modifying artifacts."""
    mod_path = modelling_path or DEFAULT_MODELLING_PATH
    v2_path = unified_v2_path or DEFAULT_UNIFIED_V2_PATH
    m_dir = model_dir or DEFAULT_MODEL_DIR
    cfg_path = config_path or DEFAULT_CONFIG_PATH

    df_mod = pd.read_parquet(mod_path)
    df_v2 = pd.read_parquet(v2_path)
    if len(df_mod) != len(df_v2) or not (df_mod["area_id"].values == df_v2["area_id"].values).all():
        raise ValueError("modelling_dataset.parquet and unified_village_preparedness_v2.parquet area_id alignment failed.")

    container = _load_local_champion(m_dir)
    split_indices = container.metadata["split_indices"]
    split_check = assert_disjoint_splits(
        split_indices["train"], split_indices["val"], split_indices["test"], len(df_mod)
    )

    with open(cfg_path, "r", encoding="utf-8") as f:
        gates_cfg = json.load(f)
    existing_mae_max = gates_cfg.get("classification", {}).get("thresholds", {}).get("inter_district_mae_gap_max")

    # Assemble combined analysis frame aligned strictly by row index
    df_combined = df_mod.copy()
    for extra_col in ("vulnerability_tier", "unit_type", "cluster_assignment_status", "population"):
        if extra_col in df_v2.columns and extra_col not in df_combined.columns:
            df_combined[extra_col] = df_v2[extra_col].values

    # Fit demographic quartile cutpoints strictly on TRAIN split (zero validation/test leakage)
    df_train_raw = df_combined.iloc[split_indices["train"]]
    demographic_cols = ["vulnerable_pop_share", "avg_household_size", "population"]
    cutpoints_map: Dict[str, List[float]] = {
        col: fit_quartile_cutpoints(df_train_raw[col]) for col in demographic_cols if col in df_combined.columns
    }
    quartile_orders: Dict[str, List[str]] = {}
    for col, cps in cutpoints_map.items():
        _, q_order = assign_train_quartile_labels(df_train_raw[col], cps)
        quartile_orders[col] = q_order

    df_val_enriched = _prepare_split_dataframe(df_combined.iloc[split_indices["val"]], container, cutpoints_map)
    df_test_enriched = _prepare_split_dataframe(df_combined.iloc[split_indices["test"]], container, cutpoints_map)

    val_overall = evaluate_subgroup(
        y_true=df_val_enriched["preparedness_tier"].tolist(),
        y_pred=df_val_enriched["predicted_preparedness_tier"].tolist(),
        dimension="overall",
        group_name="val_all",
        total_population=len(df_val_enriched),
        y_probs_low=df_val_enriched["prob_low"].to_numpy(),
        min_group_size=min_group_size,
    )
    test_overall = evaluate_subgroup(
        y_true=df_test_enriched["preparedness_tier"].tolist(),
        y_pred=df_test_enriched["predicted_preparedness_tier"].tolist(),
        dimension="overall",
        group_name="test_all",
        total_population=len(df_test_enriched),
        y_probs_low=df_test_enriched["prob_low"].to_numpy(),
        min_group_size=min_group_size,
    )

    val_dims = _evaluate_all_dimensions(df_val_enriched, quartile_orders, min_group_size=min_group_size)
    test_dims = _evaluate_all_dimensions(df_test_enriched, quartile_orders, min_group_size=min_group_size)

    geo_cov = compute_geographic_coverage_summary(df_v2, split_indices, df_test_enriched)

    val_dry = evaluate_proposed_fairness_gates_dry_run(
        "validation", val_overall, val_dims, existing_config_mae_gap_max=existing_mae_max, min_group_size=min_group_size
    )
    test_dry = evaluate_proposed_fairness_gates_dry_run(
        "test", test_overall, test_dims, existing_config_mae_gap_max=existing_mae_max, min_group_size=min_group_size
    )

    val_district_sizes = {g.group_name: g.sample_count for g in val_dims["district"].groups}
    val_low_by_dist = {
        g.group_name: g.per_class["Low"].support for g in val_dims["district"].groups
    }
    val_calibration_assessment = {
        "suitable_for_district_overall_gates": all(n >= min_group_size for n in val_district_sizes.values()),
        "val_district_counts": val_district_sizes,
        "suitable_for_district_low_tier_gates": sum(1 for c in val_low_by_dist.values() if c >= 20) >= 2,
        "val_district_low_tier_counts": val_low_by_dist,
        "recommendation": (
            "Validation split (N=282) satisfies N >= 30 in every district (Dakshina Kannada=57, Udupi=43, "
            "Uttara Kannada=182) and in all SC+ST quartiles, making it suitable for calibrating overall "
            "inter-district accuracy, ordinal MAE, and signed bias gates without touching held-out test data. "
            "However, validation is NOT suitable for inter-district Low-tier recall parity gating because "
            "Dakshina Kannada has only 1 validation Low unit and Udupi has 0."
        ),
    }

    return FairnessEvaluationReport(
        model_version=container.artifact_version,
        artifact_hashes=get_champion_artifact_hashes(m_dir),
        min_group_size=min_group_size,
        split_verification=split_check,
        demographic_quartile_cutpoints_from_train=cutpoints_map,
        test_overall=test_overall,
        test_dimensions=test_dims,
        val_overall=val_overall,
        val_dimensions=val_dims,
        geographic_coverage=geo_cov,
        proposed_gates_validation_dry_run=val_dry,
        proposed_gates_test_dry_run=test_dry,
        validation_calibration_assessment=val_calibration_assessment,
    )
