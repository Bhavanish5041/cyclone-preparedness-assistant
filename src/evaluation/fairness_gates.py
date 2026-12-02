"""Fairness-Aware Model Quality Gates in Shadow Mode (Workstream B2B2).

Implements classifier-specific fairness quality gates on top of the B2B1
evaluation framework (`src.evaluation.fairness`).

Key Guarantees:
- Runs strictly in SHADOW MODE (`shadow_mode=True`, `promotion_blocking=False`):
  never blocks model promotion, alters predictions, or retrains models.
- Reuses canonical B2B1 metric definitions (`ORDINAL_ENCODING = Low:0, Medium:1, High:2`,
  `evaluate_dimension`, Wilson CIs, and reliability classifications) without duplicating math.
- Enforces strict Insufficient Data Policy: districts/intersections lacking sufficient
  Low-tier or overall support return `INSUFFICIENT_DATA` (with explicit human-review
  flagging) rather than emitting zero recall or treating missing subgroups as `PASS`.
- Uses validation split metrics for candidate evaluation and shadow gating so held-out
  test splits remain uncontaminated.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.evaluation.fairness import (
    DEFAULT_MIN_GROUP_SIZE,
    EXPECTED_DISTRICTS,
    MISSING_CATEGORY_LABEL,
    ORDINAL_ENCODING,
    ORDINAL_TIER_ORDER,
    VULNERABILITY_TIER_ORDER,
    SubgroupDimensionSummary,
    SubgroupMetricsRecord,
    evaluate_dimension,
    normalize_category_series,
)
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

GateStatus = Literal["PASS", "FAIL", "INSUFFICIENT_DATA"]

LEGACY_MAE_CONFIG_EXPLANATION = (
    "Legacy config `configs/model_quality_gates.json` defines `inter_district_mae_gap_max: 5.0`, "
    "which belongs to a 0-100 continuous regression score and is unused in code. "
    "B2B2 replaces it in shadow mode with classifier-native accuracy, macro-F1, Low-tier recall, "
    "ordinal MAE (0-2 scale), signed ordinal bias, and District x Vulnerability-Tier representation gates."
)


# =============================================================================
# Schemas & Threshold Specification
# =============================================================================


class FairnessGateThresholds(BaseModel):
    """Classifier-specific shadow fairness thresholds and sample-size requirements."""

    min_group_size: int = Field(
        DEFAULT_MIN_GROUP_SIZE,
        ge=1,
        description="Minimum subgroup N required for overall metric gating.",
    )
    min_low_class_support: int = Field(
        20,
        ge=1,
        description="Minimum Low-tier ground-truth support required for Low-recall gating.",
    )
    min_representation_cell_size: int = Field(
        20,
        ge=1,
        description="Minimum sample count per expected District x Tier intersection for coverage adequacy.",
    )
    inter_district_accuracy_gap_max: float = Field(
        0.08,
        gt=0.0,
        le=1.0,
        description="Provisional 8pp shadow accuracy disparity threshold (not yet operationally validated).",
    )
    inter_district_macro_f1_gap_max: float = Field(
        0.10,
        gt=0.0,
        le=1.0,
        description="Maximum difference in present-class macro F1 across eligible districts.",
    )
    low_tier_recall_min: float = Field(
        0.70,
        ge=0.0,
        le=1.0,
        description="Minimum Low-tier recall per district with sufficient Low support.",
    )
    inter_district_low_recall_gap_max: float = Field(
        0.15,
        gt=0.0,
        le=1.0,
        description="Maximum Low-tier recall disparity across >=2 sufficiently supported districts.",
    )
    inter_district_ordinal_mae_gap_max: float = Field(
        0.10,
        gt=0.0,
        le=2.0,
        description="Maximum ordinal MAE gap across eligible districts under Low=0, Medium=1, High=2.",
    )
    district_ordinal_mae_max: float = Field(
        0.20,
        gt=0.0,
        le=2.0,
        description="Maximum single-district ordinal MAE allowed under Low=0, Medium=1, High=2.",
    )
    district_signed_ordinal_error_max: float = Field(
        0.10,
        ge=0.0,
        le=2.0,
        description="Safety cap on positive mean signed ordinal error (false optimism / upward bias).",
    )
    district_signed_ordinal_error_min: float = Field(
        -0.15,
        ge=-2.0,
        le=0.0,
        description="Lower conservative bound on negative mean signed ordinal error.",
    )


class FairnessShadowGateResult(BaseModel):
    """Single classifier fairness gate output in non-blocking shadow mode."""

    gate_name: str
    metric_name: str
    status: GateStatus
    measured_value: Optional[float] = None
    threshold: str
    subgroup_sample_counts: Dict[str, int] = Field(default_factory=dict)
    eligible_groups: List[str] = Field(default_factory=list)
    insufficient_or_empty_groups: List[str] = Field(default_factory=list)
    requires_explicit_human_review: bool = False
    reason: str
    details: Dict[str, Any] = Field(default_factory=dict)
    shadow_mode: bool = True
    blocking: bool = False


class FairnessShadowEvaluationReport(BaseModel):
    """Complete non-blocking shadow fairness gate report for a model and evaluation split."""

    report_version: str = "B2B2-1.0.0"
    generated_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    shadow_mode: bool = True
    promotion_blocking: bool = False
    model_identifier: str
    model_version: str
    split_evaluated: str
    total_samples: int
    ordinal_encoding: Dict[str, int] = Field(default_factory=lambda: dict(ORDINAL_ENCODING))
    thresholds: FairnessGateThresholds
    overall_shadow_status: GateStatus
    overall_shadow_decision: str
    requires_explicit_human_review: bool
    gate_counts: Dict[str, int]
    gates: List[FairnessShadowGateResult]
    legacy_config_mae_gap_max: Optional[float] = None
    legacy_config_note: str = LEGACY_MAE_CONFIG_EXPLANATION


# =============================================================================
# Helper Functions for Gate Computation
# =============================================================================


def _has_usable_column(df: pd.DataFrame, col: Optional[str]) -> bool:
    """Return True if column exists and contains at least one non-missing category."""
    if not col or col not in df.columns or len(df) == 0:
        return False
    norm = normalize_category_series(df[col])
    return bool((norm != MISSING_CATEGORY_LABEL).any())


def _safe_district_counts(dim: SubgroupDimensionSummary) -> Dict[str, int]:
    """Extract ordered sample counts per group name."""
    return {g.group_name: int(g.sample_count) for g in dim.groups}


def _split_eligible_district_groups(
    dim: SubgroupDimensionSummary,
    metric_present_fn: Any,
) -> Tuple[List[SubgroupMetricsRecord], List[str], bool]:
    """Separate real reliable district groups from empty/small/MISSING groups."""
    eligible: List[SubgroupMetricsRecord] = []
    excluded: List[str] = []
    has_missing = False
    for g in dim.groups:
        if g.group_name == MISSING_CATEGORY_LABEL:
            if g.sample_count > 0:
                has_missing = True
                excluded.append(f"{g.group_name} (N={g.sample_count}, MISSING_SUBGROUP_VALUE)")
            continue
        if g.reliable_for_gating and metric_present_fn(g):
            eligible.append(g)
        else:
            excluded.append(f"{g.group_name} (N={g.sample_count}, {g.reliability_status})")
    return eligible, excluded, has_missing


def _gate_inter_district_accuracy(
    dim: SubgroupDimensionSummary,
    thresholds: FairnessGateThresholds,
    district_col_usable: bool,
) -> FairnessShadowGateResult:
    counts = _safe_district_counts(dim)
    eligible, excluded, has_missing = _split_eligible_district_groups(dim, lambda g: g.accuracy is not None)

    if not district_col_usable or len(eligible) < 2:
        return FairnessShadowGateResult(
            gate_name="inter_district_accuracy_gap",
            metric_name="max(accuracy) - min(accuracy) across eligible districts",
            status="INSUFFICIENT_DATA",
            measured_value=None,
            threshold=f"<= {thresholds.inter_district_accuracy_gap_max:.2f} (N >= {thresholds.min_group_size}, >= 2 districts)",
            subgroup_sample_counts=counts,
            eligible_groups=[g.group_name for g in eligible],
            insufficient_or_empty_groups=excluded,
            requires_explicit_human_review=True,
            reason=(
                "Insufficient district sample size: fewer than 2 named districts meet "
                f"N >= {thresholds.min_group_size} or district metadata is missing."
            ),
            details={"per_district_accuracy": {g.group_name: g.accuracy for g in dim.groups}},
        )

    accs = [float(g.accuracy) for g in eligible if g.accuracy is not None]
    gap = max(accs) - min(accs)
    passed = gap <= thresholds.inter_district_accuracy_gap_max
    per_dist = {g.group_name: round(float(g.accuracy), 4) for g in eligible if g.accuracy is not None}
    reason = (
        f"Measured accuracy disparity {gap:.4f} across {len(eligible)} eligible districts "
        f"({per_dist}) is {'within' if passed else 'above'} provisional 8pp shadow limit "
        f"{thresholds.inter_district_accuracy_gap_max:.2f}."
        + (" Missing subgroup records present; review recommended." if has_missing else "")
    )
    return FairnessShadowGateResult(
        gate_name="inter_district_accuracy_gap",
        metric_name="max(accuracy) - min(accuracy) across eligible districts",
        status="PASS" if passed else "FAIL",
        measured_value=round(gap, 6),
        threshold=f"<= {thresholds.inter_district_accuracy_gap_max:.2f} (N >= {thresholds.min_group_size}, >= 2 districts)",
        subgroup_sample_counts=counts,
        eligible_groups=[g.group_name for g in eligible],
        insufficient_or_empty_groups=excluded,
        requires_explicit_human_review=(not passed) or has_missing,
        reason=reason,
        details={
            "per_district_accuracy": {g.group_name: g.accuracy for g in dim.groups},
            "threshold_note": "Provisional shadow threshold; district N ~ 43-59 exhibits ~8-12pp binomial CI half-width.",
        },
    )


def _gate_inter_district_macro_f1(
    dim: SubgroupDimensionSummary,
    thresholds: FairnessGateThresholds,
    district_col_usable: bool,
) -> FairnessShadowGateResult:
    counts = _safe_district_counts(dim)
    eligible, excluded, has_missing = _split_eligible_district_groups(
        dim, lambda g: g.macro_f1_present_classes is not None
    )

    if not district_col_usable or len(eligible) < 2:
        return FairnessShadowGateResult(
            gate_name="inter_district_macro_f1_gap",
            metric_name="max(macro_f1_present_classes) - min(macro_f1_present_classes)",
            status="INSUFFICIENT_DATA",
            measured_value=None,
            threshold=f"<= {thresholds.inter_district_macro_f1_gap_max:.2f} (N >= {thresholds.min_group_size}, >= 2 districts)",
            subgroup_sample_counts=counts,
            eligible_groups=[g.group_name for g in eligible],
            insufficient_or_empty_groups=excluded,
            requires_explicit_human_review=True,
            reason=(
                "Insufficient district data to compare macro F1: fewer than 2 named districts meet "
                f"N >= {thresholds.min_group_size}."
            ),
            details={
                "per_district_present_macro_f1": {g.group_name: g.macro_f1_present_classes for g in dim.groups},
                "per_district_all3_macro_f1": {g.group_name: g.macro_f1_all_classes for g in dim.groups},
            },
        )

    f1s = [float(g.macro_f1_present_classes) for g in eligible if g.macro_f1_present_classes is not None]
    gap = max(f1s) - min(f1s)
    passed = gap <= thresholds.inter_district_macro_f1_gap_max
    per_dist = {
        g.group_name: round(float(g.macro_f1_present_classes), 4)
        for g in eligible
        if g.macro_f1_present_classes is not None
    }
    return FairnessShadowGateResult(
        gate_name="inter_district_macro_f1_gap",
        metric_name="max(macro_f1_present_classes) - min(macro_f1_present_classes)",
        status="PASS" if passed else "FAIL",
        measured_value=round(gap, 6),
        threshold=f"<= {thresholds.inter_district_macro_f1_gap_max:.2f} (N >= {thresholds.min_group_size}, >= 2 districts)",
        subgroup_sample_counts=counts,
        eligible_groups=[g.group_name for g in eligible],
        insufficient_or_empty_groups=excluded,
        requires_explicit_human_review=(not passed) or has_missing,
        reason=(
            f"Present-class macro F1 disparity {gap:.4f} ({per_dist}) is "
            f"{'within' if passed else 'above'} <= {thresholds.inter_district_macro_f1_gap_max:.2f}. "
            "Uses present true classes so Udupi (0 Low units) is not penalized for missingness."
        ),
        details={
            "per_district_present_macro_f1": {g.group_name: g.macro_f1_present_classes for g in dim.groups},
            "per_district_all3_macro_f1": {g.group_name: g.macro_f1_all_classes for g in dim.groups},
        },
    )


def _gate_district_low_tier_recall(
    dim: SubgroupDimensionSummary,
    thresholds: FairnessGateThresholds,
    district_col_usable: bool,
) -> Tuple[FairnessShadowGateResult, FairnessShadowGateResult]:
    """Evaluate per-district Low-tier recall floor AND inter-district Low-recall parity."""
    counts = _safe_district_counts(dim)
    low_support_counts = {
        g.group_name: int(g.per_class["Low"].support) if "Low" in g.per_class else 0
        for g in dim.groups
    }

    qualifying: List[Tuple[str, float, int]] = []
    insufficient_or_zero: List[str] = []
    per_dist_low_recalls: Dict[str, Optional[float]] = {}

    if district_col_usable:
        for g in dim.groups:
            low_m = g.per_class.get("Low")
            sup = int(low_m.support) if low_m else 0
            rec = low_m.recall if low_m else None
            per_dist_low_recalls[g.group_name] = rec
            if g.group_name == MISSING_CATEGORY_LABEL:
                if g.sample_count > 0:
                    insufficient_or_zero.append(f"{g.group_name} (N={g.sample_count}, MISSING_SUBGROUP_VALUE)")
                continue
            if sup >= thresholds.min_low_class_support and rec is not None:
                qualifying.append((g.group_name, float(rec), sup))
            else:
                tag = "ZERO_SUPPORT" if sup == 0 else f"LOW_SUPPORT={sup}<{thresholds.min_low_class_support}"
                insufficient_or_zero.append(f"{g.group_name} ({tag})")
    else:
        insufficient_or_zero.append("district_name missing or entirely MISSING")

    # Gate A: Minimum Low-tier recall across qualifying districts
    if not qualifying:
        floor_gate = FairnessShadowGateResult(
            gate_name="district_low_tier_recall_floor",
            metric_name="min(Low recall) across districts with Low support >= min_low_class_support",
            status="INSUFFICIENT_DATA",
            measured_value=None,
            threshold=f">= {thresholds.low_tier_recall_min:.2f} (per district with Low support >= {thresholds.min_low_class_support})",
            subgroup_sample_counts=low_support_counts,
            eligible_groups=[],
            insufficient_or_empty_groups=insufficient_or_zero,
            requires_explicit_human_review=True,
            reason=(
                "No district reaches minimum Low-tier support "
                f"(>= {thresholds.min_low_class_support}); missing Low recall is NOT reported as 0.0 or PASS."
            ),
            details={"per_district_low_recall": per_dist_low_recalls, "district_totals": counts},
        )
    else:
        min_rec = min(r for _, r, _ in qualifying)
        passed_floor = min_rec >= thresholds.low_tier_recall_min
        needs_review = (not passed_floor) or bool(insufficient_or_zero)
        floor_gate = FairnessShadowGateResult(
            gate_name="district_low_tier_recall_floor",
            metric_name="min(Low recall) across districts with Low support >= min_low_class_support",
            status="PASS" if passed_floor else "FAIL",
            measured_value=round(min_rec, 6),
            threshold=f">= {thresholds.low_tier_recall_min:.2f} (per district with Low support >= {thresholds.min_low_class_support})",
            subgroup_sample_counts=low_support_counts,
            eligible_groups=[f"{d} (Low_n={s})" for d, _, s in qualifying],
            insufficient_or_empty_groups=insufficient_or_zero,
            requires_explicit_human_review=needs_review,
            reason=(
                f"Minimum Low-tier recall among sufficiently supported districts is {min_rec:.4f} "
                f"({'PASS' if passed_floor else 'FAIL'} vs >= {thresholds.low_tier_recall_min:.2f}). "
                + (
                    f"Note: {len(insufficient_or_zero)} district(s) lacked sufficient Low support and were NOT assigned 0.0 recall."
                    if insufficient_or_zero
                    else ""
                )
            ).strip(),
            details={"per_district_low_recall": per_dist_low_recalls, "district_totals": counts},
        )

    # Gate B: Inter-district Low-tier recall parity (strictly requires >= 2 qualifying districts)
    if len(qualifying) < 2:
        parity_gate = FairnessShadowGateResult(
            gate_name="inter_district_low_recall_gap",
            metric_name="max(Low recall) - min(Low recall) across districts with Low support >= 20",
            status="INSUFFICIENT_DATA",
            measured_value=None,
            threshold=f"<= {thresholds.inter_district_low_recall_gap_max:.2f} (>= 2 districts with Low support >= {thresholds.min_low_class_support})",
            subgroup_sample_counts=low_support_counts,
            eligible_groups=[f"{d} (Low_n={s})" for d, _, s in qualifying],
            insufficient_or_empty_groups=insufficient_or_zero,
            requires_explicit_human_review=True,
            reason=(
                f"INSUFFICIENT_DATA policy triggered: only {len(qualifying)} district(s) meet "
                f"Low support >= {thresholds.min_low_class_support} ({insufficient_or_zero}). "
                "Zero-support districts cannot be assigned 0.0 recall or treated as PASS; explicit review required."
            ),
            details={"per_district_low_recall": per_dist_low_recalls, "district_totals": counts},
        )
    else:
        rec_gap = max(r for _, r, _ in qualifying) - min(r for _, r, _ in qualifying)
        passed_gap = rec_gap <= thresholds.inter_district_low_recall_gap_max
        parity_gate = FairnessShadowGateResult(
            gate_name="inter_district_low_recall_gap",
            metric_name="max(Low recall) - min(Low recall) across districts with Low support >= 20",
            status="PASS" if passed_gap else "FAIL",
            measured_value=round(rec_gap, 6),
            threshold=f"<= {thresholds.inter_district_low_recall_gap_max:.2f} (>= 2 districts with Low support >= {thresholds.min_low_class_support})",
            subgroup_sample_counts=low_support_counts,
            eligible_groups=[f"{d} (Low_n={s})" for d, _, s in qualifying],
            insufficient_or_empty_groups=insufficient_or_zero,
            requires_explicit_human_review=(not passed_gap) or bool(insufficient_or_zero),
            reason=(
                f"Low-tier recall parity gap {rec_gap:.4f} across {len(qualifying)} districts "
                f"is {'within' if passed_gap else 'above'} <= {thresholds.inter_district_low_recall_gap_max:.2f}."
            ),
            details={"per_district_low_recall": per_dist_low_recalls, "district_totals": counts},
        )

    return floor_gate, parity_gate


def _gate_district_ordinal_mae(
    dim: SubgroupDimensionSummary,
    thresholds: FairnessGateThresholds,
    district_col_usable: bool,
) -> FairnessShadowGateResult:
    counts = _safe_district_counts(dim)
    eligible, excluded, has_missing = _split_eligible_district_groups(
        dim, lambda g: g.ordinal_errors.mae is not None
    )
    per_dist_mae = {g.group_name: g.ordinal_errors.mae for g in dim.groups}

    if not district_col_usable or len(eligible) < 2:
        return FairnessShadowGateResult(
            gate_name="inter_district_ordinal_mae_gap",
            metric_name="max(ordinal_mae) - min(ordinal_mae) under Low=0, Medium=1, High=2",
            status="INSUFFICIENT_DATA",
            measured_value=None,
            threshold=(
                f"gap <= {thresholds.inter_district_ordinal_mae_gap_max:.2f} & "
                f"max_district <= {thresholds.district_ordinal_mae_max:.2f} tiers"
            ),
            subgroup_sample_counts=counts,
            eligible_groups=[g.group_name for g in eligible],
            insufficient_or_empty_groups=excluded,
            requires_explicit_human_review=True,
            reason="Insufficient eligible districts (fewer than 2 named districts with N >= 30) to evaluate ordinal MAE parity.",
            details={"per_district_ordinal_mae": per_dist_mae},
        )

    maes = [float(g.ordinal_errors.mae) for g in eligible if g.ordinal_errors.mae is not None]
    mae_gap = max(maes) - min(maes)
    max_mae = max(maes)
    passed = (
        mae_gap <= thresholds.inter_district_ordinal_mae_gap_max
        and max_mae <= thresholds.district_ordinal_mae_max
    )
    return FairnessShadowGateResult(
        gate_name="inter_district_ordinal_mae_gap",
        metric_name="max(ordinal_mae) - min(ordinal_mae) under Low=0, Medium=1, High=2",
        status="PASS" if passed else "FAIL",
        measured_value=round(mae_gap, 6),
        threshold=(
            f"gap <= {thresholds.inter_district_ordinal_mae_gap_max:.2f} & "
            f"max_district <= {thresholds.district_ordinal_mae_max:.2f} tiers"
        ),
        subgroup_sample_counts=counts,
        eligible_groups=[g.group_name for g in eligible],
        insufficient_or_empty_groups=excluded,
        requires_explicit_human_review=(not passed) or has_missing,
        reason=(
            f"Ordinal MAE gap={mae_gap:.4f} (max district={max_mae:.4f}) under Low=0/Medium=1/High=2 "
            f"{'satisfies' if passed else 'exceeds'} shadow limits "
            f"(gap <= {thresholds.inter_district_ordinal_mae_gap_max:.2f}, max <= {thresholds.district_ordinal_mae_max:.2f})."
        ),
        details={
            "per_district_ordinal_mae": per_dist_mae,
            "max_district_ordinal_mae": round(max_mae, 6),
        },
    )


def _gate_district_signed_ordinal_error(
    dim: SubgroupDimensionSummary,
    thresholds: FairnessGateThresholds,
    district_col_usable: bool,
) -> FairnessShadowGateResult:
    counts = _safe_district_counts(dim)
    eligible, excluded, has_missing = _split_eligible_district_groups(
        dim, lambda g: g.ordinal_errors.mean_signed_error is not None
    )
    per_dist_bias = {g.group_name: g.ordinal_errors.mean_signed_error for g in dim.groups}

    if not district_col_usable or not eligible:
        return FairnessShadowGateResult(
            gate_name="district_mean_signed_ordinal_error",
            metric_name="mean(y_pred_ord - y_true_ord) across eligible districts",
            status="INSUFFICIENT_DATA",
            measured_value=None,
            threshold=(
                f"[{thresholds.district_signed_ordinal_error_min:+.2f}, "
                f"{thresholds.district_signed_ordinal_error_max:+.2f}] tiers"
            ),
            subgroup_sample_counts=counts,
            eligible_groups=[],
            insufficient_or_empty_groups=excluded,
            requires_explicit_human_review=True,
            reason="No eligible named districts meet N >= 30 for signed ordinal bias evaluation.",
            details={"per_district_mean_signed_error": per_dist_bias},
        )

    biases = [float(g.ordinal_errors.mean_signed_error) for g in eligible if g.ordinal_errors.mean_signed_error is not None]
    max_pos = max(biases)
    min_neg = min(biases)
    passed = (
        max_pos <= thresholds.district_signed_ordinal_error_max
        and min_neg >= thresholds.district_signed_ordinal_error_min
    )
    dominant_extreme = max_pos if abs(max_pos / max(thresholds.district_signed_ordinal_error_max, 1e-6)) >= abs(min_neg / min(thresholds.district_signed_ordinal_error_min, -1e-6)) else min_neg
    return FairnessShadowGateResult(
        gate_name="district_mean_signed_ordinal_error",
        metric_name="mean(y_pred_ord - y_true_ord) across eligible districts",
        status="PASS" if passed else "FAIL",
        measured_value=round(dominant_extreme, 6),
        threshold=(
            f"[{thresholds.district_signed_ordinal_error_min:+.2f}, "
            f"{thresholds.district_signed_ordinal_error_max:+.2f}] tiers"
        ),
        subgroup_sample_counts=counts,
        eligible_groups=[g.group_name for g in eligible],
        insufficient_or_empty_groups=excluded,
        requires_explicit_human_review=(not passed) or has_missing,
        reason=(
            f"District signed ordinal error spans [{min_neg:+.4f}, {max_pos:+.4f}] "
            f"({'within' if passed else 'outside'} asymmetric safety range "
            f"[{thresholds.district_signed_ordinal_error_min:+.2f}, {thresholds.district_signed_ordinal_error_max:+.2f}])."
        ),
        details={
            "per_district_mean_signed_error": per_dist_bias,
            "max_positive_overprediction": round(max_pos, 6),
            "min_negative_underprediction": round(min_neg, 6),
        },
    )


def _gate_district_vulnerability_representation(
    dim_inter: SubgroupDimensionSummary,
    thresholds: FairnessGateThresholds,
    tier_col_usable: bool,
    district_col_usable: bool,
    cell_dimension_label: str,
) -> FairnessShadowGateResult:
    counts = {g.group_name: int(g.sample_count) for g in dim_inter.groups}
    total_cells = len(dim_inter.groups)

    if not district_col_usable or not tier_col_usable or total_cells == 0:
        return FairnessShadowGateResult(
            gate_name="district_x_vulnerability_tier_representation",
            metric_name=f"Fraction of {cell_dimension_label} cells meeting N >= {thresholds.min_representation_cell_size}",
            status="INSUFFICIENT_DATA",
            measured_value=None,
            threshold=f"100% of expected cells with N >= {thresholds.min_representation_cell_size}",
            subgroup_sample_counts=counts,
            eligible_groups=[],
            insufficient_or_empty_groups=list(counts.keys()) or ["missing_column"],
            requires_explicit_human_review=True,
            reason=(
                f"Cannot evaluate {cell_dimension_label} representation: required district or tier column is missing/empty."
            ),
        )

    adequate = [
        g.group_name
        for g in dim_inter.groups
        if g.sample_count >= thresholds.min_representation_cell_size
        and MISSING_CATEGORY_LABEL not in g.group_name.split(" | ")
    ]
    underpowered = [
        f"{g.group_name} (N={g.sample_count}, {g.reliability_status})"
        for g in dim_inter.groups
        if g.group_name not in adequate
    ]
    coverage_ratio = len(adequate) / float(total_cells)

    if len(underpowered) == 0:
        return FairnessShadowGateResult(
            gate_name="district_x_vulnerability_tier_representation",
            metric_name=f"Fraction of {cell_dimension_label} cells meeting N >= {thresholds.min_representation_cell_size}",
            status="PASS",
            measured_value=round(coverage_ratio, 6),
            threshold=f"100% of {total_cells} cells with N >= {thresholds.min_representation_cell_size}",
            subgroup_sample_counts=counts,
            eligible_groups=adequate,
            insufficient_or_empty_groups=[],
            requires_explicit_human_review=False,
            reason=f"All {total_cells} intersection cells meet minimum representation N >= {thresholds.min_representation_cell_size}.",
        )

    return FairnessShadowGateResult(
        gate_name="district_x_vulnerability_tier_representation",
        metric_name=f"Fraction of {cell_dimension_label} cells meeting N >= {thresholds.min_representation_cell_size}",
        status="INSUFFICIENT_DATA",
        measured_value=round(coverage_ratio, 6),
        threshold=f"100% of {total_cells} cells with N >= {thresholds.min_representation_cell_size}",
        subgroup_sample_counts=counts,
        eligible_groups=adequate,
        insufficient_or_empty_groups=underpowered,
        requires_explicit_human_review=True,
        reason=(
            f"Only {len(adequate)}/{total_cells} ({coverage_ratio:.1%}) {cell_dimension_label} cells meet "
            f"N >= {thresholds.min_representation_cell_size}; {len(underpowered)} cell(s) are empty or underpowered. "
            "Intersectional parity cannot be assumed across missing groups; explicit human review required."
        ),
        details={
            "per_cell_accuracy": {g.group_name: g.accuracy for g in dim_inter.groups},
            "empty_cell_count": sum(1 for g in dim_inter.groups if g.is_empty),
        },
    )


# =============================================================================
# Public Evaluation Entry Points
# =============================================================================


def evaluate_fairness_shadow_gates(
    df_eval: pd.DataFrame,
    y_true_col: str = "preparedness_tier",
    y_pred_col: str = "predicted_preparedness_tier",
    district_col: str = "district_name",
    vulnerability_col: Optional[str] = "vulnerability_tier",
    prob_low_col: Optional[str] = "prob_low",
    split_name: str = "validation",
    model_identifier: str = "village-preparedness-classifier",
    model_version: str = "v1.0.0",
    thresholds: Optional[FairnessGateThresholds] = None,
    expected_districts: Optional[Sequence[str]] = None,
    config_path: Optional[Path] = DEFAULT_CONFIG_PATH,
) -> FairnessShadowEvaluationReport:
    """Evaluate all classifier-specific shadow fairness gates on a labeled evaluation DataFrame.

    Never raises promotion failures and never treats empty/zero-support groups as PASS.
    """
    cfg = thresholds or FairnessGateThresholds()

    legacy_mae_gap_max: Optional[float] = None
    if config_path and Path(config_path).exists():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                legacy_cfg = json.load(f)
            legacy_mae_gap_max = (
                legacy_cfg.get("classification", {}).get("thresholds", {}).get("inter_district_mae_gap_max")
            )
        except Exception:
            legacy_mae_gap_max = None

    total_n = len(df_eval)
    required_eval_ok = (
        total_n > 0
        and y_true_col in df_eval.columns
        and y_pred_col in df_eval.columns
        and not df_eval[y_true_col].isna().any()
        and not df_eval[y_pred_col].isna().any()
    )

    if not required_eval_ok:
        missing_reason = (
            "Evaluation DataFrame is empty or missing required ground-truth / predicted tier values; "
            "returning INSUFFICIENT_DATA across all shadow gates."
        )
        gate_names = [
            ("inter_district_accuracy_gap", "max(accuracy) - min(accuracy)", f"<= {cfg.inter_district_accuracy_gap_max:.2f}"),
            ("inter_district_macro_f1_gap", "max(macro_f1_present) - min(macro_f1_present)", f"<= {cfg.inter_district_macro_f1_gap_max:.2f}"),
            ("district_low_tier_recall_floor", "min(Low recall)", f">= {cfg.low_tier_recall_min:.2f}"),
            ("inter_district_low_recall_gap", "max(Low recall) - min(Low recall)", f"<= {cfg.inter_district_low_recall_gap_max:.2f}"),
            ("inter_district_ordinal_mae_gap", "max(ordinal_mae) - min(ordinal_mae)", f"<= {cfg.inter_district_ordinal_mae_gap_max:.2f}"),
            ("district_mean_signed_ordinal_error", "mean(y_pred_ord - y_true_ord)", f"[{cfg.district_signed_ordinal_error_min:+.2f}, {cfg.district_signed_ordinal_error_max:+.2f}]"),
            ("district_x_vulnerability_tier_representation", "Intersection coverage fraction", f"N >= {cfg.min_representation_cell_size}"),
        ]
        gates = [
            FairnessShadowGateResult(
                gate_name=name,
                metric_name=metric,
                status="INSUFFICIENT_DATA",
                measured_value=None,
                threshold=thresh,
                requires_explicit_human_review=True,
                reason=missing_reason,
            )
            for name, metric, thresh in gate_names
        ]
        return FairnessShadowEvaluationReport(
            model_identifier=model_identifier,
            model_version=model_version,
            split_evaluated=split_name,
            total_samples=total_n,
            thresholds=cfg,
            overall_shadow_status="INSUFFICIENT_DATA",
            overall_shadow_decision="SHADOW_INSUFFICIENT_DATA_REVIEW_REQUIRED",
            requires_explicit_human_review=True,
            gate_counts={"PASS": 0, "FAIL": 0, "INSUFFICIENT_DATA": len(gates)},
            gates=gates,
            legacy_config_mae_gap_max=legacy_mae_gap_max,
        )

    work = df_eval.copy()
    dist_usable = _has_usable_column(work, district_col)
    if dist_usable:
        work["_district_norm"] = normalize_category_series(work[district_col])
    else:
        work["_district_norm"] = pd.Series([MISSING_CATEGORY_LABEL] * total_n, index=work.index, dtype="object")

    if expected_districts is not None:
        exp_districts = list(expected_districts)
    else:
        observed_named = sorted({d for d in work["_district_norm"].tolist() if d != MISSING_CATEGORY_LABEL})
        if observed_named and set(observed_named).issubset(set(EXPECTED_DISTRICTS)):
            exp_districts = list(EXPECTED_DISTRICTS)
        else:
            exp_districts = observed_named or list(EXPECTED_DISTRICTS)

    work["_true_norm"] = normalize_category_series(work[y_true_col])

    # Determine district x tier intersection source:
    # 1) If vulnerability_col exists with usable data, use CVI vulnerability_tier.
    # 2) If vulnerability_col exists in schema but is completely null/missing, mark tier_usable=False -> INSUFFICIENT_DATA.
    # 3) If vulnerability_col is omitted from DataFrame, evaluate against preparedness_tier.
    vuln_col_present = bool(vulnerability_col and vulnerability_col in work.columns)
    vuln_usable = _has_usable_column(work, vulnerability_col) if vuln_col_present else False
    if vuln_col_present and not vuln_usable:
        work["_tier_for_inter"] = pd.Series([MISSING_CATEGORY_LABEL] * total_n, index=work.index, dtype="object")
        inter_expected = [f"{d} | {v}" for d in exp_districts for v in VULNERABILITY_TIER_ORDER]
        inter_label = f"District x {vulnerability_col} (missing)"
        tier_usable = False
    elif vuln_usable and vulnerability_col:
        work["_tier_for_inter"] = normalize_category_series(work[vulnerability_col])
        inter_expected = [f"{d} | {v}" for d in exp_districts for v in VULNERABILITY_TIER_ORDER]
        inter_label = "District x vulnerability_tier (CVI)"
        tier_usable = True
    else:
        work["_tier_for_inter"] = work["_true_norm"]
        inter_expected = [f"{d} | {t}" for d in exp_districts for t in ORDINAL_TIER_ORDER]
        inter_label = "District x preparedness_tier"
        tier_usable = True

    work["_district_x_tier"] = work["_district_norm"] + " | " + work["_tier_for_inter"]
    work["_district_x_prep_tier"] = work["_district_norm"] + " | " + work["_true_norm"]

    dim_district = evaluate_dimension(
        work,
        group_col="_district_norm",
        dimension_name="district",
        description="District-level subgroup fairness evaluation.",
        y_true_col=y_true_col,
        y_pred_col=y_pred_col,
        prob_low_col=prob_low_col if (prob_low_col and prob_low_col in work.columns) else None,
        expected_groups=exp_districts if dist_usable else None,
        min_group_size=cfg.min_group_size,
        min_class_support=cfg.min_low_class_support,
    )
    dim_inter_vuln = evaluate_dimension(
        work,
        group_col="_district_x_tier",
        dimension_name="district_x_vulnerability_tier",
        description=f"{inter_label} intersection representation and accuracy.",
        y_true_col=y_true_col,
        y_pred_col=y_pred_col,
        prob_low_col=prob_low_col if (prob_low_col and prob_low_col in work.columns) else None,
        expected_groups=inter_expected if dist_usable else None,
        min_group_size=cfg.min_representation_cell_size,
        min_class_support=cfg.min_low_class_support,
    )

    low_floor_gate, low_parity_gate = _gate_district_low_tier_recall(dim_district, cfg, dist_usable)
    rep_gate = _gate_district_vulnerability_representation(
        dim_inter_vuln, cfg, tier_usable, dist_usable, inter_label
    )
    if vuln_usable:
        # Also evaluate 3x3 preparedness_tier representation inside details for completeness
        prep_expected = [f"{d} | {t}" for d in exp_districts for t in ORDINAL_TIER_ORDER]
        dim_inter_prep = evaluate_dimension(
            work,
            group_col="_district_x_prep_tier",
            dimension_name="district_x_preparedness_tier",
            description="District x preparedness_tier intersection coverage.",
            y_true_col=y_true_col,
            y_pred_col=y_pred_col,
            prob_low_col=None,
            expected_groups=prep_expected if dist_usable else None,
            min_group_size=cfg.min_representation_cell_size,
            min_class_support=cfg.min_low_class_support,
        )
        rep_gate.details["district_x_preparedness_tier_counts"] = _safe_district_counts(dim_inter_prep)

    gates: List[FairnessShadowGateResult] = [
        _gate_inter_district_accuracy(dim_district, cfg, dist_usable),
        _gate_inter_district_macro_f1(dim_district, cfg, dist_usable),
        low_floor_gate,
        low_parity_gate,
        _gate_district_ordinal_mae(dim_district, cfg, dist_usable),
        _gate_district_signed_ordinal_error(dim_district, cfg, dist_usable),
        rep_gate,
    ]

    counts_by_status = {
        "PASS": sum(1 for g in gates if g.status == "PASS"),
        "FAIL": sum(1 for g in gates if g.status == "FAIL"),
        "INSUFFICIENT_DATA": sum(1 for g in gates if g.status == "INSUFFICIENT_DATA"),
    }
    if counts_by_status["FAIL"] > 0:
        overall_status: GateStatus = "FAIL"
        overall_decision = "SHADOW_FAIL_REVIEW_RECOMMENDED"
    elif counts_by_status["INSUFFICIENT_DATA"] > 0:
        overall_status = "INSUFFICIENT_DATA"
        overall_decision = "SHADOW_INSUFFICIENT_DATA_REVIEW_REQUIRED"
    else:
        overall_status = "PASS"
        overall_decision = "SHADOW_PASS"

    requires_review = any(g.requires_explicit_human_review for g in gates)

    return FairnessShadowEvaluationReport(
        model_identifier=model_identifier,
        model_version=model_version,
        split_evaluated=split_name,
        total_samples=total_n,
        thresholds=cfg,
        overall_shadow_status=overall_status,
        overall_shadow_decision=overall_decision,
        requires_explicit_human_review=requires_review,
        gate_counts=counts_by_status,
        gates=gates,
        legacy_config_mae_gap_max=legacy_mae_gap_max,
    )


def evaluate_container_fairness_shadow_gates(
    container: RegisteredModelContainer,
    df_split_with_metadata: pd.DataFrame,
    split_name: str = "validation",
    thresholds: Optional[FairnessGateThresholds] = None,
    config_path: Optional[Path] = DEFAULT_CONFIG_PATH,
) -> FairnessShadowEvaluationReport:
    """Run read-only inference on df_split_with_metadata and evaluate shadow fairness gates."""
    meta_file = Path(container.artifact_dir) / "logistic_regression_metadata.json"
    if meta_file.exists() and "validation_results" in container.metadata:
        validator = FeatureSchemaValidator(metadata_path=meta_file)
    else:
        validator = FeatureSchemaValidator()
        validator.expected_features = list(container.features)
    X_aligned = validator.extract_and_align(df_split_with_metadata)
    preds = container.predict_detailed(X_aligned)

    eval_df = df_split_with_metadata.copy()
    eval_df["predicted_preparedness_tier"] = preds["predicted_preparedness_tier"].values
    eval_df["prob_low"] = preds["prob_low"].values

    return evaluate_fairness_shadow_gates(
        df_eval=eval_df,
        split_name=split_name,
        model_identifier=container.metadata.get("model_name", "village-preparedness-classifier"),
        model_version=getattr(container, "artifact_version", "v1.0.0"),
        thresholds=thresholds,
        config_path=config_path,
    )


def evaluate_validation_shadow_fairness(
    model_dir: Path = DEFAULT_MODEL_DIR,
    model_version: str = "v1.0.0",
    modelling_path: Optional[Path] = None,
    unified_v2_path: Optional[Path] = None,
    config_path: Optional[Path] = DEFAULT_CONFIG_PATH,
    thresholds: Optional[FairnessGateThresholds] = None,
) -> FairnessShadowEvaluationReport:
    """Load local registered artifact and run validation-split-only shadow fairness gates."""
    mod_path = modelling_path or DEFAULT_MODELLING_PATH
    v2_path = unified_v2_path or DEFAULT_UNIFIED_V2_PATH

    df_mod = pd.read_parquet(mod_path)
    if v2_path.exists():
        df_v2 = pd.read_parquet(v2_path)
        if len(df_v2) == len(df_mod) and (df_v2["area_id"].values == df_mod["area_id"].values).all():
            if "vulnerability_tier" in df_v2.columns and "vulnerability_tier" not in df_mod.columns:
                df_mod["vulnerability_tier"] = df_v2["vulnerability_tier"].values

    pipe = joblib.load(model_dir / "logistic_regression_tier.joblib")
    le = joblib.load(model_dir / "label_encoder.joblib")
    with open(model_dir / "logistic_regression_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    split_indices = meta["split_indices"]
    from src.models.champion_challenger import assert_disjoint_splits

    assert_disjoint_splits(split_indices["train"], split_indices["val"], split_indices["test"], len(df_mod))

    container = RegisteredModelContainer(
        pipeline=pipe,
        label_encoder=le,
        metadata=meta,
        artifact_version=model_version,
        artifact_source=str(model_dir),
        artifact_dir=model_dir,
    )
    df_val = df_mod.iloc[split_indices["val"]].copy()
    return evaluate_container_fairness_shadow_gates(
        container=container,
        df_split_with_metadata=df_val,
        split_name="validation",
        thresholds=thresholds,
        config_path=config_path,
    )
