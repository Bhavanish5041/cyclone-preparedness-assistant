"""Deterministic fallback and incomplete-input explanations (strictly separate from SHAP).

Never generates pseudo-SHAP numbers for rule-based fallback routes, K-Means
out-of-study-area exclusions (Uttara Kannada), or missing/invalid inputs.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

from src.features.inference_features import CANONICAL_26_FEATURES, REQUIRED_RAW_SOURCE_COLUMNS, SEVENTEEN_BASE_FEATURES
from src.integration.decision_matrix import (
    BAND_UNVERIFIED,
    COASTAL_PROXIMITY_THRESHOLD_KM,
    MEDICAL_DEFICIT_THRESHOLD,
    SHELTER_DEFICIT_THRESHOLD,
    _normalize_preparedness_tier,
    _to_finite_float,
    build_priority_explanation,
    evaluate_unit_advisories,
)

CRITICAL_AHP_FALLBACK_COLUMNS: Tuple[str, ...] = (
    "preparedness_tier",
    "preparedness_score",
    "score_shelters",
    "score_medical",
    "score_infrastructure",
    "score_early_warning",
    "dist_coast_km",
    "dist_nearest_hospital_km",
)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        num = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def inspect_feature_completeness(inputs: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Identify missing or non-numeric/non-finite fields across 26-feature or raw-indicator schemas."""
    if inputs is None or not isinstance(inputs, Mapping):
        return {
            "missing_26_features": list(CANONICAL_26_FEATURES),
            "invalid_26_features": {},
            "missing_raw_sources": list(REQUIRED_RAW_SOURCE_COLUMNS),
            "invalid_raw_sources": {},
            "missing_ahp_critical_fields": list(CRITICAL_AHP_FALLBACK_COLUMNS),
            "invalid_ahp_critical_fields": {},
        }

    missing_26: List[str] = []
    invalid_26: Dict[str, str] = {}
    for col in CANONICAL_26_FEATURES:
        if col not in inputs or inputs[col] is None:
            missing_26.append(col)
        elif not _is_finite_number(inputs[col]):
            invalid_26[col] = f"Non-finite or non-numeric value: {inputs[col]!r}"

    missing_raw: List[str] = []
    invalid_raw: Dict[str, str] = {}
    for col in REQUIRED_RAW_SOURCE_COLUMNS + [c for c in SEVENTEEN_BASE_FEATURES if c not in REQUIRED_RAW_SOURCE_COLUMNS]:
        if col not in inputs or inputs[col] is None:
            missing_raw.append(col)
        elif not _is_finite_number(inputs[col]):
            invalid_raw[col] = f"Non-finite or non-numeric value: {inputs[col]!r}"

    missing_ahp: List[str] = []
    invalid_ahp: Dict[str, str] = {}
    for col in CRITICAL_AHP_FALLBACK_COLUMNS:
        raw_val = inputs.get(col)
        if col not in inputs or raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
            missing_ahp.append(col)
        elif col == "preparedness_tier":
            if _normalize_preparedness_tier(raw_val) is None:
                invalid_ahp[col] = f"Unrecognized tier {raw_val!r} (expected High, Medium, or Low)"
        elif _to_finite_float(raw_val) is None:
            invalid_ahp[col] = f"Non-finite numeric value: {raw_val!r}"

    return {
        "missing_26_features": missing_26,
        "invalid_26_features": invalid_26,
        "missing_raw_sources": missing_raw,
        "invalid_raw_sources": invalid_raw,
        "missing_ahp_critical_fields": missing_ahp,
        "invalid_ahp_critical_fields": invalid_ahp,
    }


def explain_fallback_decision(
    inputs: Optional[Union[Mapping[str, Any], pd.Series]] = None,
    *,
    reason: str,
    fallback_path: str,
    unit_metadata: Optional[Dict[str, Any]] = None,
    validation_errors: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Produce an explicit non-SHAP explanation for deterministic fallback or incomplete-input paths.

    Guaranteed NEVER to invoke SHAP or invent pseudo-SHAP feature attributions.
    """
    row_dict: Dict[str, Any]
    if isinstance(inputs, pd.Series):
        row_dict = inputs.to_dict()
    elif isinstance(inputs, Mapping):
        row_dict = dict(inputs)
    else:
        row_dict = {}

    meta = dict(unit_metadata or {})
    completeness = inspect_feature_completeness(row_dict)

    has_incomplete_ahp = bool(
        completeness["missing_ahp_critical_fields"] or completeness["invalid_ahp_critical_fields"]
    )
    is_out_of_study_area = (
        str(row_dict.get("cluster_assignment_status", meta.get("cluster_assignment_status", ""))).strip()
        == "UNASSIGNED_OUT_OF_STUDY_AREA"
    )

    advisories_out: List[Dict[str, Any]] = []
    priority_text: Optional[str] = None
    if row_dict:
        try:
            advisories = evaluate_unit_advisories(row_dict)
            advisories_out = [adv.model_dump() for adv in advisories]
        except Exception:
            advisories_out = []
        try:
            if "preparedness_tier" in row_dict or "priority_band" in row_dict:
                priority_text = build_priority_explanation(row_dict)
        except Exception:
            priority_text = None

    rule_triggers = {
        "coastal_proximity_km_lt": {
            "threshold": COASTAL_PROXIMITY_THRESHOLD_KM,
            "observed": _to_finite_float(row_dict.get("dist_coast_km")),
            "triggered": (
                (_v := _to_finite_float(row_dict.get("dist_coast_km"))) is not None
                and _v < COASTAL_PROXIMITY_THRESHOLD_KM
            ),
        },
        "shelter_deficit_score_lt": {
            "threshold": SHELTER_DEFICIT_THRESHOLD,
            "observed": _to_finite_float(row_dict.get("score_shelters")),
            "triggered": (
                (_v := _to_finite_float(row_dict.get("score_shelters"))) is not None
                and _v < SHELTER_DEFICIT_THRESHOLD
            ),
        },
        "medical_deficit_score_lt": {
            "threshold": MEDICAL_DEFICIT_THRESHOLD,
            "observed": _to_finite_float(row_dict.get("score_medical")),
            "triggered": (
                (_v := _to_finite_float(row_dict.get("score_medical"))) is not None
                and _v < MEDICAL_DEFICIT_THRESHOLD
            ),
        },
    }

    ml_status = (
        "NOT_APPLICABLE_KMEANS_OUT_OF_STUDY_AREA_DETERMINISTIC_FALLBACK"
        if is_out_of_study_area and not has_incomplete_ahp
        else "UNAVAILABLE_MISSING_OR_INVALID_INPUTS"
    )

    return {
        "status": "FALLBACK_EXPLAINED",
        "is_fallback_decision": True,
        "shap_values_generated": False,
        "shap_contributions": None,
        "ml_explanation_status": ml_status,
        "decision_origin": "INCOMPLETE_INPUT_GUARD" if (has_incomplete_ahp or validation_errors) else "DETERMINISTIC_FALLBACK",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "fallback_reason": reason,
        "fallback_path": fallback_path,
        "unit_context": {
            "area_id": meta.get("area_id") or row_dict.get("pc11_id") or row_dict.get("area_id"),
            "village_name": meta.get("village_name") or row_dict.get("village_name"),
            "district_name": meta.get("district_name") or row_dict.get("district_name"),
            "cluster_assignment_status": meta.get("cluster_assignment_status")
            or row_dict.get("cluster_assignment_status"),
            "priority_band": meta.get("priority_band")
            or row_dict.get("priority_band")
            or (BAND_UNVERIFIED if has_incomplete_ahp else None),
        },
        "missing_or_invalid_inputs": {
            **completeness,
            "explicit_validation_errors": list(validation_errors or []),
        },
        "deterministic_rule_evaluation": {
            "priority_explanation": priority_text,
            "sector_triggers": rule_triggers,
            "advisories_emitted": advisories_out,
        },
        "model_vs_rule_separation": (
            "This explanation describes deterministic AHP domain rules, missing-input safety guards, "
            "or two-district K-Means out-of-study-area fallback logic. No surrogate classifier or "
            "K-Means SHAP attributions were generated or fabricated."
        ),
    }
