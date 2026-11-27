"""Focused tests for Phase 3 Sprint 3: Controlled Model Performance Degradation Experiments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.performance_degradation import (
    DEFAULT_DEGRADATION_ORDER,
    METHODOLOGY_DISCLAIMER,
    generate_degradation_scenario_data,
    load_labelled_holdout_split,
    run_degradation_experiment,
)
from src.models.load_registered_model import load_registered_model
from src.monitoring.model_quality import (
    DEFAULT_METADATA_PATH,
    TARGET_CLASSES,
    FeatureSchemaValidator,
    ModelQualityEvaluator,
)


@pytest.fixture(scope="module")
def holdout_bundle():
    test_X, test_y, ref_X, features, meta = load_labelled_holdout_split()
    model = load_registered_model("village-preparedness-classifier:v1.0.0")
    return test_X, test_y, ref_X, features, meta, model


def test_reproducibility_with_fixed_seed(holdout_bundle):
    """Fixed seed generates identical features and labels; distinct seeds diverge on stochastic scenarios."""
    test_X, test_y, _, features, _, _ = holdout_bundle

    for scenario_id in DEFAULT_DEGRADATION_ORDER:
        X1, y1, _ = generate_degradation_scenario_data(scenario_id, test_X, test_y, features, seed=42)
        X2, y2, _ = generate_degradation_scenario_data(scenario_id, test_X, test_y, features, seed=42)
        pd.testing.assert_frame_equal(X1, X2)
        pd.testing.assert_series_equal(y1, y2)

        if scenario_id != "baseline_holdout_test":
            X_diff, _, _ = generate_degradation_scenario_data(scenario_id, test_X, test_y, features, seed=99)
            assert not X1.equals(X_diff)


def test_baseline_metrics_match_existing_evaluator_and_metadata(holdout_bundle, tmp_path: Path):
    """Baseline scenario matches ModelQualityEvaluator and logistic_regression_metadata.json exactly."""
    test_X, test_y, _, features, meta, model = holdout_bundle
    expected = meta["validation_results"]["test_metrics"]

    summary = run_degradation_experiment(
        output_dir=tmp_path,
        seed=42,
        scenarios=["baseline_holdout_test"],
        model_container=model,
    )
    base = summary["scenarios"][0]
    pm = base["performance_metrics"]

    assert base["sample_counts"]["total_samples"] == 282
    assert base["sample_counts"]["valid_samples_evaluated"] == 282
    assert base["sample_counts"]["rejected_invalid_samples"] == 0
    assert pm["accuracy"] == pytest.approx(expected["accuracy"], abs=1e-6)
    assert pm["macro_f1"] == pytest.approx(expected["macro_f1"], abs=1e-6)
    assert pm["weighted_f1"] == pytest.approx(expected["weighted_f1"], abs=1e-6)
    assert base["low_tier_recall"] == pytest.approx(17.0 / 23.0, abs=1e-6)

    # Cross-check directly against ModelQualityEvaluator
    preds_df = model.predict_detailed(test_X)
    direct = ModelQualityEvaluator(class_names=TARGET_CLASSES).evaluate(
        y_true=test_y,
        y_pred=preds_df["predicted_preparedness_tier"],
        y_probs=preds_df[["prob_high", "prob_low", "prob_medium"]].to_numpy(),
    )
    assert pm["log_loss_value"] == pytest.approx(direct.log_loss_value, abs=1e-9)
    assert pm["confusion_matrix"] == direct.confusion_matrix


def test_schema_compatibility_and_invalid_input_rejection(holdout_bundle, tmp_path: Path):
    """Missingness scenario is strictly rejected at batch level and tracks row-level rejections without imputation."""
    test_X, test_y, _, features, _, model = holdout_bundle
    validator = FeatureSchemaValidator(DEFAULT_METADATA_PATH)

    for scenario_id in DEFAULT_DEGRADATION_ORDER:
        X_sc, _, _ = generate_degradation_scenario_data(scenario_id, test_X, test_y, features, seed=42)
        assert list(X_sc.columns) == features
        val = validator.validate(X_sc, strict_order=True)
        assert val.expected_feature_count == 26
        assert val.order_matches_strictly is True
        if scenario_id == "missingness_data_quality_degradation":
            assert val.is_valid is False
            assert sum(val.null_counts.values()) > 0
        else:
            assert val.is_valid is True

    summary = run_degradation_experiment(
        output_dir=tmp_path,
        seed=42,
        scenarios=["baseline_holdout_test", "missingness_data_quality_degradation"],
        model_container=model,
    )
    miss = summary["scenarios"][1]
    assert miss["schema_validation"]["batch_schema_valid"] is False
    assert miss["sample_counts"]["rejected_invalid_samples"] > 0
    assert (
        miss["sample_counts"]["valid_samples_evaluated"]
        + miss["sample_counts"]["rejected_invalid_samples"]
        == 282
    )
    assert (
        miss["sample_counts"]["effective_coverage_accuracy"]
        < miss["performance_metrics"]["accuracy"]
    )
    assert miss["delta_vs_baseline"]["effective_coverage_accuracy_delta"] < 0.0


def test_end_to_end_outputs_json_markdown_and_chart(holdout_bundle, tmp_path: Path):
    """Full experiment produces valid JSON, Markdown report, comparison table, and PNG chart."""
    _, _, _, _, _, model = holdout_bundle
    out_dir = tmp_path / "degradation_out"
    summary = run_degradation_experiment(
        output_dir=out_dir,
        seed=42,
        model_container=model,
    )

    assert len(summary["scenarios"]) == len(DEFAULT_DEGRADATION_ORDER)
    assert METHODOLOGY_DISCLAIMER in summary["experiment_metadata"]["disclaimer"]

    json_file = out_dir / "degradation_experiment_results.json"
    md_file = out_dir / "degradation_experiment_report.md"
    chart_file = out_dir / "degradation_comparison.png"

    assert json_file.is_file()
    assert md_file.is_file()
    assert chart_file.is_file()
    assert chart_file.stat().st_size > 1000

    loaded = json.loads(json_file.read_text(encoding="utf-8"))
    assert loaded["experiment_metadata"]["seed"] == 42
    assert len(loaded["scenarios"]) == 6

    md_text = md_file.read_text(encoding="utf-8")
    assert "Scenario Comparison Table" in md_text
    assert "Metric Deltas Relative to Baseline" in md_text
    assert "SYNTHETIC" in md_text
    for sc in loaded["scenarios"]:
        assert sc["scenario_id"] in md_text
