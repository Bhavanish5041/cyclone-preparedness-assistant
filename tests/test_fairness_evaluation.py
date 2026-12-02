"""Unit and integration tests for Workstream B2B1 Fairness Evaluation Framework."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.fairness import (
    DEFAULT_MIN_GROUP_SIZE,
    ORDINAL_ENCODING,
    ORDINAL_TIER_ORDER,
    assign_train_quartile_labels,
    classify_group_reliability,
    compute_ordinal_errors,
    deterministic_bootstrap_ci,
    evaluate_dimension,
    evaluate_proposed_fairness_gates_dry_run,
    evaluate_subgroup,
    fit_quartile_cutpoints,
    normalize_category_series,
    run_fairness_evaluation,
    wilson_confidence_interval,
)


def test_ordinal_error_encoding_and_direction():
    """Verify ordinal encoding Low=0 < Medium=1 < High=2 and directional over/underprediction."""
    assert ORDINAL_ENCODING == {"Low": 0, "Medium": 1, "High": 2}
    assert ORDINAL_TIER_ORDER == ("Low", "Medium", "High")

    # Overprediction: Low -> Medium (+1) and Low -> High (+2)
    over = compute_ordinal_errors(["Low", "Low", "Medium"], ["Medium", "High", "Medium"])
    assert over.exact_match_count == 1
    assert over.overprediction_count == 2
    assert over.underprediction_count == 0
    assert over.severe_two_step_error_count == 1
    assert over.mae == pytest.approx(1.0)
    assert over.mean_signed_error == pytest.approx(1.0)
    assert over.direction == "OVERPREDICTION_OF_PREPAREDNESS"

    # Underprediction: High -> Medium (-1) and Medium -> Low (-1)
    under = compute_ordinal_errors(["High", "Medium", "High"], ["Medium", "Low", "High"])
    assert under.exact_match_count == 1
    assert under.overprediction_count == 0
    assert under.underprediction_count == 2
    assert under.severe_two_step_error_count == 0
    assert under.mae == pytest.approx(2.0 / 3.0, rel=1e-5)
    assert under.mean_signed_error == pytest.approx(-2.0 / 3.0, rel=1e-5)
    assert under.direction == "UNDERPREDICTION_OF_PREPAREDNESS"


def test_empty_subgroup_handling():
    """Empty groups (N=0) must be preserved explicitly without crashing or inventing metrics."""
    rec = evaluate_subgroup(
        y_true=[],
        y_pred=[],
        dimension="district_x_preparedness_tier",
        group_name="Udupi | Low",
        total_population=282,
    )
    assert rec.sample_count == 0
    assert rec.population_share == 0.0
    assert rec.is_empty is True
    assert rec.reliability_status == "EMPTY"
    assert rec.reliable_for_gating is False
    assert rec.accuracy is None
    assert rec.accuracy_ci is None
    assert rec.macro_f1_present_classes is None
    assert rec.ordinal_errors.mae is None
    assert rec.ordinal_errors.direction == "NO_DATA"
    assert rec.confusion_matrix == [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert rec.per_class["Low"].support == 0
    assert rec.per_class["Low"].recall is None
    assert rec.per_class["Low"].precision is None


def test_single_class_group_handling():
    """Single-true-class slices must flag precision/macro-F1 confounding while preserving recall & ordinal error."""
    y_true = ["Low"] * 20
    y_pred = ["Low"] * 15 + ["Medium"] * 5
    rec = evaluate_subgroup(
        y_true=y_true,
        y_pred=y_pred,
        dimension="preparedness_tier",
        group_name="Low",
        total_population=100,
    )
    assert rec.sample_count == 20
    assert rec.is_single_true_class is True
    assert rec.present_true_classes == ["Low"]
    assert rec.reliability_status == "SMALL_SAMPLE_WARNING"
    assert rec.accuracy == pytest.approx(0.75)
    assert rec.per_class["Low"].recall == pytest.approx(0.75)
    assert rec.per_class["Low"].precision_meaningful is False
    assert rec.per_class["Medium"].support == 0
    assert rec.per_class["Medium"].recall is None
    assert rec.ordinal_errors.mean_signed_error == pytest.approx(0.25)
    assert rec.ordinal_errors.direction == "OVERPREDICTION_OF_PREPAREDNESS"
    assert any("Single true class slice" in w for w in rec.warnings)


def test_missing_subgroup_values_preserved():
    """Missing / NaN / None subgroup labels must be grouped under MISSING without dropping rows."""
    df = pd.DataFrame(
        {
            "unit_type": ["VILLAGE", np.nan, None, "", "TOWN"],
            "preparedness_tier": ["Low", "Medium", "High", "Low", "Medium"],
            "predicted_preparedness_tier": ["Low", "Medium", "High", "Medium", "Medium"],
            "prob_low": [0.8, 0.1, 0.05, 0.4, 0.1],
        }
    )
    cleaned = normalize_category_series(df["unit_type"])
    assert (cleaned == "MISSING").sum() == 3

    summary = evaluate_dimension(
        df,
        group_col="unit_type",
        dimension_name="unit_type",
        description="Unit type test",
        expected_groups=["VILLAGE", "TOWN", "MISSING"],
    )
    by_name = {g.group_name: g for g in summary.groups}
    assert by_name["MISSING"].sample_count == 3
    assert by_name["VILLAGE"].sample_count == 1
    assert by_name["TOWN"].sample_count == 1
    assert sum(g.sample_count for g in summary.groups) == len(df)


def test_small_sample_warnings_and_thresholds():
    """Verify reliability thresholds (<10, 10..29, >=30) and gate eligibility exclusion."""
    status_0, elig_0, _ = classify_group_reliability(0)
    assert status_0 == "EMPTY" and elig_0 is False

    status_5, elig_5, w_5 = classify_group_reliability(5)
    assert status_5 == "INSUFFICIENT_VERY_SMALL" and elig_5 is False
    assert any("do NOT interpret as evidence" in w for w in w_5)

    status_23, elig_23, w_23 = classify_group_reliability(23)
    assert status_23 == "SMALL_SAMPLE_WARNING" and elig_23 is False
    assert any("excluded from automated fairness gating" in w for w in w_23)

    status_30, elig_30, w_30 = classify_group_reliability(DEFAULT_MIN_GROUP_SIZE)
    assert status_30 == "RELIABLE" and elig_30 is True and w_30 == []


def test_confidence_interval_behavior():
    """Verify Wilson score and deterministic bootstrap CIs across boundary and small samples."""
    assert wilson_confidence_interval(0, 0) is None
    ci_zero_rate = wilson_confidence_interval(0, 10, min_reliable_n=30)
    assert ci_zero_rate is not None
    assert 0.0 <= ci_zero_rate.lower <= ci_zero_rate.upper <= 1.0
    assert ci_zero_rate.reliable is False

    ci_full = wilson_confidence_interval(47, 50, min_reliable_n=30)
    assert ci_full is not None
    assert ci_full.lower < 47 / 50 < ci_full.upper
    assert ci_full.reliable is True

    # Bootstrap CI behavior: <2 -> None, constant -> degenerate_constant, mixed -> deterministic interval
    assert deterministic_bootstrap_ci([1.0]) is None
    const_ci = deterministic_bootstrap_ci([0.0, 0.0, 0.0, 0.0], min_reliable_n=30)
    assert const_ci is not None and const_ci.method == "degenerate_constant" and const_ci.reliable is False
    b1 = deterministic_bootstrap_ci([0, 1, 0, 1, 2, 0, 0, 1] * 5, min_reliable_n=30)
    b2 = deterministic_bootstrap_ci([0, 1, 0, 1, 2, 0, 0, 1] * 5, min_reliable_n=30)
    assert b1 == b2
    assert b1 is not None and b1.reliable is True and b1.lower < b1.upper


def test_normal_subgroup_and_dimension_disparity_calculation():
    """Verify disparity calculation excludes small groups while preserving all expected groups."""
    rows = []
    # Group A (N=40, reliable, 38/40 exact -> accuracy 0.95, ordinal MAE 0.05)
    for i in range(40):
        rows.append(("DistrictA", "High" if i < 20 else "Medium", "High" if i < 18 else "Medium", 0.05))
    # Group B (N=35, reliable, 28/35 exact -> accuracy 0.80, ordinal MAE 0.20)
    for i in range(35):
        pred = "Low" if i < 28 else "Medium"
        rows.append(("DistrictB", "Low", pred, 0.70))
    # Group C (N=6, too small -> must be excluded from gap!)
    for i in range(6):
        rows.append(("DistrictC", "Medium", "Low" if i < 5 else "Medium", 0.30))

    df = pd.DataFrame(
        rows,
        columns=["district_name", "preparedness_tier", "predicted_preparedness_tier", "prob_low"],
    )
    summary = evaluate_dimension(
        df,
        group_col="district_name",
        dimension_name="district",
        description="Synthetic disparity test",
        expected_groups=["DistrictA", "DistrictB", "DistrictC", "DistrictD_Empty"],
    )
    assert summary.eligible_group_count == 2
    assert summary.ineligible_or_empty_group_count == 2
    assert summary.accuracy_gap_eligible == pytest.approx(0.95 - 0.80, abs=1e-5)
    assert summary.ordinal_mae_gap_eligible == pytest.approx(0.20 - 0.05, abs=1e-5)
    by_name = {g.group_name: g for g in summary.groups}
    assert by_name["DistrictD_Empty"].is_empty is True
    assert by_name["DistrictC"].reliable_for_gating is False


def test_train_quartile_cutpoints_prevent_test_leakage():
    """Quartile cutpoints fitted on train assign test records deterministically without using test distribution."""
    train_s = pd.Series([0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.80])
    test_s = pd.Series([0.0, 0.99, np.nan])
    cps = fit_quartile_cutpoints(train_s)
    labels, order = assign_train_quartile_labels(test_s, cps)
    assert labels.iloc[0] == "Q1_lowest"
    assert labels.iloc[1] == "Q4_highest"
    assert labels.iloc[2] == "MISSING"
    assert "MISSING" in order


def test_end_to_end_fairness_evaluation_deterministic_and_no_split_leakage():
    """Verify deterministic output, split integrity, exact test metrics, and non-active gate design."""
    r1 = run_fairness_evaluation()
    r2 = run_fairness_evaluation()

    assert r1.split_verification["disjoint_verified"] is True
    assert r1.split_verification["train_size"] == 1315
    assert r1.split_verification["val_size"] == 282
    assert r1.split_verification["test_size"] == 282

    # Determinism across runs (ignoring timestamp)
    d1 = r1.model_dump(exclude={"generated_at_utc"})
    d2 = r2.model_dump(exclude={"generated_at_utc"})
    assert d1 == d2

    # Verify canonical held-out test metrics remain strictly unchanged
    assert r1.test_overall.accuracy == pytest.approx(0.943262, abs=1e-5)
    assert r1.test_overall.ordinal_errors.encoding == {"Low": 0, "Medium": 1, "High": 2}
    assert r1.test_overall.per_class["Low"].support == 23
    assert r1.test_overall.per_class["Low"].recall == pytest.approx(17 / 23, abs=1e-5)

    # Zero-sample intersection cells must be explicitly present, never omitted
    inter_groups = {g.group_name: g for g in r1.test_dimensions["district_x_preparedness_tier"].groups}
    assert len(inter_groups) == 9
    assert inter_groups["Dakshina Kannada | Low"].is_empty is True
    assert inter_groups["Udupi | Low"].is_empty is True
    assert inter_groups["Uttara Kannada | Low"].sample_count == 23
    assert inter_groups["Uttara Kannada | Low"].ordinal_errors.direction == "OVERPREDICTION_OF_PREPAREDNESS"

    # K-Means coverage and unassigned counts
    geo = r1.geographic_coverage
    assert geo.full_kmeans_coverage_by_district["Uttara Kannada"]["UNASSIGNED_OUT_OF_STUDY_AREA"] == 1257
    assert geo.split_uttara_kannada_low_tier_share["test"] == pytest.approx(1.0)

    # Proposed gates remain dry-run only and distinguish INSUFFICIENT_DATA cleanly
    assert r1.proposed_gates_validation_dry_run.enforcement_active is False
    assert r1.proposed_gates_test_dry_run.enforcement_active is False
    test_checks = {c.gate_name: c for c in r1.proposed_gates_test_dry_run.checks}
    assert test_checks["inter_district_low_recall_gap_max"].status == "INSUFFICIENT_DATA"

    # Ensure JSON serialization succeeds cleanly
    payload = json.loads(r1.model_dump_json())
    assert payload["model_version"] == "v1.0.0"
