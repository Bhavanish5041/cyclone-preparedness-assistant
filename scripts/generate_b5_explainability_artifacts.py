#!/usr/bin/env python3
"""Generate verified B5 explainability outputs (global SHAP, local examples, fallback examples, and inspection summary)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability import PreparednessExplainer, explain_fallback_decision  # noqa: E402
from src.integration.decision_matrix import compute_priority_bands_and_ranking  # noqa: E402
from src.models.load_registered_model import load_registered_model  # noqa: E402
from src.models.registry.local_registry import LocalModelRegistry, compute_file_sha256  # noqa: E402

OUT_DIR = PROJECT_ROOT / "reports" / "explainability"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    reg = LocalModelRegistry()
    reg_checks = {
        m["model_identifier"]: reg.validate_artifacts(m["model_identifier"])
        for m in reg.list_models()
    }
    model = load_registered_model("village-preparedness-classifier:v1.0.0")
    explainer = PreparednessExplainer(model=model)

    df_mod = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "modelling_dataset.parquet")
    df_unified = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "unified_village_preparedness_v2.parquet")
    df_ranked = compute_priority_bands_and_ranking(df_unified)

    split_indices = model.metadata["split_indices"]
    test_global = explainer.explain_global(
        df_mod.iloc[split_indices["test"]],
        split_name="test",
        dataset_reference="data/processed/modelling_dataset.parquet",
    )
    val_global = explainer.explain_global(
        df_mod.iloc[split_indices["val"]],
        split_name="val",
        dataset_reference="data/processed/modelling_dataset.parquet",
    )

    global_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_split": test_global,
        "val_split": val_global,
    }
    (OUT_DIR / "global_shap_summary.json").write_text(
        json.dumps(global_payload, indent=2),
        encoding="utf-8",
    )

    # Pick representative held-out test units across High, Medium, Low, and boundary cases
    test_indices = set(split_indices["test"])
    ranked_test = df_ranked[df_ranked["area_id"].isin(df_mod.iloc[list(test_indices)]["area_id"])].copy()

    def _find_mod_row(area_id_val: str) -> pd.Series:
        m = df_mod[df_mod["area_id"] == area_id_val]
        return m.iloc[0]

    local_examples: List[Dict[str, Any]] = []
    for target_tier in ("High", "Medium", "Low"):
        subset = ranked_test[ranked_test["predicted_preparedness_tier"] == target_tier]
        if not subset.empty:
            row = subset.iloc[0]
            mod_row = _find_mod_row(str(row["area_id"]))
            local_examples.append(
                explainer.explain_local(
                    mod_row,
                    identifier=str(row["pc11_id"]),
                    area_id=str(row["area_id"]),
                    village_name=str(row["village_name"]),
                    district_name=str(row["district_name"]),
                    ahp_tier=str(row["preparedness_tier"]),
                    ahp_score=round(float(row["preparedness_score"]), 2),
                    cluster_assignment_status=str(row["cluster_assignment_status"]),
                )
            )

    boundary_rows = ranked_test[ranked_test["is_boundary_case"]]
    if not boundary_rows.empty:
        row = boundary_rows.iloc[0]
        mod_row = _find_mod_row(str(row["area_id"]))
        ex_bound = explainer.explain_local(
            mod_row,
            identifier=str(row["pc11_id"]),
            area_id=str(row["area_id"]),
            village_name=str(row["village_name"]),
            district_name=str(row["district_name"]),
            ahp_tier=str(row["preparedness_tier"]),
            ahp_score=round(float(row["preparedness_score"]), 2),
            cluster_assignment_status=str(row["cluster_assignment_status"]),
        )
        ex_bound["example_role"] = "boundary_case"
        local_examples.append(ex_bound)

    # Fallback Example 1: Out-of-study-area unit (Uttara Kannada deterministic AHP fallback)
    uk_row = df_ranked[df_ranked["cluster_assignment_status"] == "UNASSIGNED_OUT_OF_STUDY_AREA"].iloc[0]
    fallback_uk = explain_fallback_decision(
        uk_row,
        reason="out_of_study_area_kmeans_exclusion",
        fallback_path="src/integration/decision_matrix.py:evaluate_unit_advisories -> _evaluate_fallback_advisories",
        unit_metadata={
            "area_id": str(uk_row["area_id"]),
            "village_name": str(uk_row["village_name"]),
            "district_name": str(uk_row["district_name"]),
            "cluster_assignment_status": str(uk_row["cluster_assignment_status"]),
            "priority_band": str(uk_row["priority_band"]),
        },
    )

    # Fallback Example 2: Incomplete / malformed features triggering BAND_UNVERIFIED guard
    fallback_incomplete = explain_fallback_decision(
        {
            "area_id": "SYNTHETIC_INCOMPLETE_EXAMPLE",
            "district_name": "Uttara Kannada",
            "cluster_assignment_status": "UNASSIGNED_OUT_OF_STUDY_AREA",
            "preparedness_tier": "Medium",
            "preparedness_score": None,
            "dist_coast_km": float("nan"),
        },
        reason="incomplete_critical_inputs",
        fallback_path="src/integration/decision_matrix.py:compute_priority_bands_and_ranking -> BAND_UNVERIFIED",
        validation_errors=["Missing preparedness_score and dist_coast_km; ML inference rejected and SHAP skipped."],
    )

    examples_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "local_shap_examples": local_examples,
        "fallback_examples": [fallback_uk, fallback_incomplete],
    }
    (OUT_DIR / "local_and_fallback_examples.json").write_text(
        json.dumps(examples_payload, indent=2),
        encoding="utf-8",
    )

    inspection_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "production_classifier": {
            "registry_id": "village-preparedness-classifier",
            "active_version": "v1.0.0",
            "runtime_default_api_main": "village-preparedness-classifier:v1.0.0",
            "runtime_default_docker_compose": "village-preparedness-classifier:v0 (offline local resolution loads v1.0.0 binary with artifact_version='v0')",
            "pipeline_steps": list(model.pipeline.named_steps.keys()),
            "estimator_class": type(model.pipeline.named_steps["model"]).__name__,
            "scaler_class": type(model.pipeline.named_steps["scaler"]).__name__,
            "feature_count": len(model.features),
            "classes": list(model.label_encoder.classes_),
            "binary_sha256": compute_file_sha256(PROJECT_ROOT / "models" / "logistic_regression_tier.joblib"),
        },
        "clustering_model": {
            "registry_id": "coastal-vulnerability-kmeans",
            "active_version": "v1.0.0",
            "estimator_class": "KMeans",
            "scaler_class": "StandardScaler",
            "dimensions": 4,
            "study_area_units": 622,
            "unassigned_units": 1257,
            "binary_sha256": compute_file_sha256(PROJECT_ROOT / "models" / "kmeans_k4_model.joblib"),
        },
        "registry_validation": reg_checks,
    }
    (OUT_DIR / "model_inspection_summary.json").write_text(
        json.dumps(inspection_payload, indent=2),
        encoding="utf-8",
    )

    print("Generated B5 explainability JSON artifacts in", OUT_DIR)
    print("Top 8 Global Test SHAP Features:")
    for item in test_global["feature_importance_ranking"][:8]:
        print(f"  #{item['rank']:2d} {item['feature']:32s} mean|SHAP|={item['mean_abs_shap_overall']:.4f} by_cls={item['mean_abs_shap_by_class']}")
    print("Test max_abs_margin_error:", test_global["mathematical_consistency"]["max_abs_margin_error"])
    print("Val  max_abs_margin_error:", val_global["mathematical_consistency"]["max_abs_margin_error"])
    print("Local examples count:", len(local_examples), "| Fallback examples count: 2")


if __name__ == "__main__":
    main()
