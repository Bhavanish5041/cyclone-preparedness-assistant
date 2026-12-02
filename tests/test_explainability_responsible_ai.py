"""Automated B5 tests: SHAP alignment, additive consistency, model cards, fallbacks, and report provenance."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.explainability import (
    PreparednessExplainer,
    UnsupportedExplainerError,
    explain_fallback_decision,
)
from src.models.load_registered_model import load_registered_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_CARDS_DIR = PROJECT_ROOT / "reports" / "model_cards"
EXPLAINABILITY_DIR = PROJECT_ROOT / "reports" / "explainability"
B5_REPORT_PATH = PROJECT_ROOT / "reports" / "workstream_b_audit" / "B5_explainability_responsible_ai_report.md"


@pytest.fixture(scope="module")
def model_and_explainer():
    model = load_registered_model("village-preparedness-classifier:v1.0.0")
    explainer = PreparednessExplainer(model=model)
    df_mod = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "modelling_dataset.parquet")
    df_unified = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "unified_village_preparedness_v2.parquet")
    return model, explainer, df_mod, df_unified


def test_shap_feature_alignment_and_unsupported_models(model_and_explainer):
    """Shuffled feature column order yields identical SHAP values; non-linear/KMeans models fail explicitly."""
    model, explainer, df_mod, _ = model_and_explainer
    test_idx = model.metadata["split_indices"]["test"]
    sample = df_mod.iloc[test_idx[:1]].copy()

    reversed_cols = list(reversed(model.features))
    sample_reordered = sample[reversed_cols]

    res_canonical = explainer.explain_local(sample[model.features], identifier="canonical")
    res_reordered = explainer.explain_local(sample_reordered, identifier="reordered")

    assert res_canonical["predicted_preparedness_tier"] == res_reordered["predicted_preparedness_tier"]
    assert res_canonical["input_features"] == res_reordered["input_features"]

    c_map_a = {
        c["feature"]: c["shap_value"]
        for c in res_canonical["predicted_class_explanation"]["all_contributions_by_abs"]
    }
    c_map_b = {
        c["feature"]: c["shap_value"]
        for c in res_reordered["predicted_class_explanation"]["all_contributions_by_abs"]
    }
    for feat in model.features:
        assert c_map_a[feat] == pytest.approx(c_map_b[feat], abs=1e-12)

    km = joblib.load(PROJECT_ROOT / "models" / "kmeans_k4_model.joblib")
    with pytest.raises(UnsupportedExplainerError):
        PreparednessExplainer(model=km)  # type: ignore[arg-type]


def test_local_explanation_mathematical_consistency_and_version(model_and_explainer):
    """Verify additive log-odds decomposition, softmax probability match, and model version provenance."""
    model, explainer, df_mod, df_unified = model_and_explainer
    test_idx = model.metadata["split_indices"]["test"]

    for idx in (test_idx[0], test_idx[5], test_idx[10]):
        row_mod = df_mod.iloc[idx]
        uni_row = df_unified[df_unified["area_id"] == row_mod["area_id"]].iloc[0]

        loc = explainer.explain_local(
            row_mod,
            area_id=str(uni_row["area_id"]),
            village_name=str(uni_row["village_name"]),
            district_name=str(uni_row["district_name"]),
            ahp_tier=str(uni_row["preparedness_tier"]),
            ahp_score=round(float(uni_row["preparedness_score"]), 2),
        )
        assert loc["status"] == "SUCCESS"
        assert loc["is_fallback_decision"] is False
        assert loc["model_version"] == "v1.0.0"
        assert loc["artifact_sha256"] == "c7a4a48beeb326b328c59115b331542038cba3323a2c08e0eceba7f67888e67e"
        assert loc["explanation_method"] == "shap.LinearExplainer"
        assert len(loc["input_features"]) == 26

        pce = loc["predicted_class_explanation"]
        assert pce["is_additively_consistent"] is True
        assert pce["additive_error"] < 1e-8
        assert pce["base_value_log_odds"] + pce["shap_sum_log_odds"] == pytest.approx(
            pce["model_decision_log_odds"], abs=1e-8
        )
        assert all(item["shap_value"] > 0 for item in pce["positive_contributions"])
        assert all(item["shap_value"] < 0 for item in pce["negative_contributions"])
        assert loc["deterministic_ahp_comparison"]["provenance"] == "DETERMINISTIC_AHP_SEPARATE_FROM_SHAP"


def test_global_explanation_metrics_and_malformed_input_rejection(model_and_explainer):
    """Global SHAP covers held-out test set accurately; invalid/missing inputs fail cleanly without fabrication."""
    model, explainer, df_mod, _ = model_and_explainer
    test_idx = model.metadata["split_indices"]["test"]
    g_res = explainer.explain_global(df_mod.iloc[test_idx], split_name="test")

    assert g_res["status"] == "SUCCESS"
    assert g_res["explainer_type"] == "shap.LinearExplainer"
    assert g_res["model_version"] == "v1.0.0"
    assert g_res["background_sample_count"] == 1315
    assert g_res["evaluation_sample_count"] == 282
    assert g_res["mathematical_consistency"]["max_abs_margin_error"] < 1e-8
    assert g_res["mathematical_consistency"]["max_abs_probability_error"] < 1e-8
    assert len(g_res["feature_importance_ranking"]) == 26

    # Missing/NaN/string inputs must fail explicitly (no fabricated SHAP)
    bad_nan = df_mod.iloc[test_idx[0]].to_dict()
    bad_nan["dist_coast_km"] = float("nan")
    fail_nan = explainer.explain_safe(bad_nan, mode="local")
    assert fail_nan["status"] == "FAILED"
    assert fail_nan["explanation"] is None

    fail_missing = explainer.explain_safe({"dist_coast_km": 1.0}, mode="local")
    assert fail_missing["status"] == "FAILED"
    assert fail_missing["explanation"] is None

    bad_str = df_mod.iloc[test_idx[0]].to_dict()
    bad_str["elevation_mean"] = "invalid_text"
    fail_str = explainer.explain_safe(bad_str, mode="local")
    assert fail_str["status"] == "FAILED"
    assert fail_str["explanation"] is None


def test_fallback_explanation_separation_and_incomplete_inputs():
    """Fallback explanations enumerate missing inputs and deterministic rules with shap_values_generated=False."""
    fb_uk = explain_fallback_decision(
        {
            "area_id": "11-29-563-05482-603028",
            "village_name": "Bappalgundi",
            "district_name": "Uttara Kannada",
            "cluster_assignment_status": "UNASSIGNED_OUT_OF_STUDY_AREA",
            "preparedness_tier": "Low",
            "preparedness_score": 25.0,
            "score_shelters": 10.0,
            "score_medical": 15.0,
            "score_infrastructure": 20.0,
            "score_early_warning": 25.0,
            "dist_coast_km": 2.0,
            "dist_nearest_hospital_km": 8.0,
            "priority_band": "BAND_1_CRITICAL",
        },
        reason="out_of_study_area_kmeans_exclusion",
        fallback_path="src/integration/decision_matrix.py:evaluate_unit_advisories -> _evaluate_fallback_advisories",
    )
    assert fb_uk["is_fallback_decision"] is True
    assert fb_uk["shap_values_generated"] is False
    assert fb_uk["shap_contributions"] is None
    assert fb_uk["ml_explanation_status"] == "NOT_APPLICABLE_KMEANS_OUT_OF_STUDY_AREA_DETERMINISTIC_FALLBACK"
    assert fb_uk["deterministic_rule_evaluation"]["sector_triggers"]["coastal_proximity_km_lt"]["triggered"] is True

    fb_inc = explain_fallback_decision(
        {
            "preparedness_tier": "INVALID_TIER",
            "preparedness_score": np.nan,
            "dist_coast_km": None,
        },
        reason="incomplete_critical_inputs",
        fallback_path="src/integration/decision_matrix.py:compute_priority_bands_and_ranking -> BAND_UNVERIFIED",
        validation_errors=["Missing critical inputs"],
    )
    assert fb_inc["is_fallback_decision"] is True
    assert fb_inc["shap_values_generated"] is False
    assert fb_inc["shap_contributions"] is None
    assert fb_inc["decision_origin"] == "INCOMPLETE_INPUT_GUARD"
    assert fb_inc["unit_context"]["priority_band"] == "BAND_UNVERIFIED"
    assert "preparedness_score" in fb_inc["missing_or_invalid_inputs"]["missing_ahp_critical_fields"]
    assert "preparedness_tier" in fb_inc["missing_or_invalid_inputs"]["invalid_ahp_critical_fields"]


def test_model_cards_and_governance_outputs_completeness():
    """Verify both Model Cards, machine-readable JSON outputs, and B5 report completeness & provenance."""
    clf_card = (MODEL_CARDS_DIR / "village_preparedness_classifier_model_card.md").read_text(encoding="utf-8")
    km_card = (MODEL_CARDS_DIR / "coastal_vulnerability_kmeans_model_card.md").read_text(encoding="utf-8")
    b5_report = B5_REPORT_PATH.read_text(encoding="utf-8")

    required_sections = (
        "Intended Use",
        "Out-of-Scope",
        "Training Dataset",
        "Preprocessing",
        "Known Failure Modes",
        "Explanation Limitations",
        "SHA-256",
    )
    for sec in required_sections:
        assert sec in clf_card, f"Classifier model card missing '{sec}'"
        assert sec in km_card, f"KMeans model card missing '{sec}'"

    assert "c7a4a48beeb326b328c59115b331542038cba3323a2c08e0eceba7f67888e67e" in clf_card
    assert "9926203b82e7b8f642a15fb13a0cb56618e4163410c244be016774a3cdb91ce9" in km_card
    assert "Uttara Kannada" in clf_card and "Uttara Kannada" in km_card
    assert "1,257" in km_card

    global_json = json.loads((EXPLAINABILITY_DIR / "global_shap_summary.json").read_text(encoding="utf-8"))
    assert global_json["test_split"]["model_version"] == "v1.0.0"
    assert global_json["test_split"]["evaluation_sample_count"] == 282
    assert global_json["test_split"]["mathematical_consistency"]["max_abs_margin_error"] < 1e-8

    examples_json = json.loads((EXPLAINABILITY_DIR / "local_and_fallback_examples.json").read_text(encoding="utf-8"))
    assert len(examples_json["local_shap_examples"]) >= 3
    assert all(item["is_fallback_decision"] is False for item in examples_json["local_shap_examples"])
    assert len(examples_json["fallback_examples"]) >= 2
    assert all(
        fb["is_fallback_decision"] is True and fb["shap_values_generated"] is False and fb["shap_contributions"] is None
        for fb in examples_json["fallback_examples"]
    )

    assert "shadow" in b5_report.lower() and "Uttara Kannada" in b5_report and "1,257" in b5_report
