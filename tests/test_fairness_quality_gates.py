"""Unit and integration tests for Workstream B2B2 Fairness-Aware Quality Gates (Shadow Mode)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.fairness_gates import (
    FairnessGateThresholds,
    evaluate_fairness_shadow_gates,
    evaluate_validation_shadow_fairness,
)
from src.evaluation.model_quality_pipeline import ModelQualityPipeline
from src.models.champion_challenger import (
    DEFAULT_MODEL_DIR,
    DEFAULT_REGISTRY_PATH,
    evaluate_candidate_quality_gates,
    run_champion_challenger_workflow,
)
from src.models.quality_checks import QualityGateRunner


def _make_balanced_multi_district_df(accuracy_by_district: dict[str, float]) -> pd.DataFrame:
    """Create synthetic multi-district data covering all 3 preparedness tiers and all CVI tiers."""
    rows = []
    tiers = ["Low", "Medium", "High"]
    cvi_tiers = ["Very Low", "Low", "Medium", "High", "Very High"]
    for dist, target_acc in accuracy_by_district.items():
        n_per_tier = 25  # 75 per district; every District x CVI cell gets 15, or let's make 100/dist -> 20 per CVI cell!
        n_total = 100
        n_correct = int(round(target_acc * n_total))
        for i in range(n_total):
            y_true = tiers[i % 3]
            cvi = cvi_tiers[i % 5]
            if i < n_correct:
                y_pred = y_true
            else:
                # Overpredict one step where possible
                y_pred = "Medium" if y_true == "Low" else ("High" if y_true == "Medium" else "Medium")
            prob_low = 0.85 if y_pred == "Low" else 0.08
            rows.append((dist, y_true, y_pred, cvi, prob_low))
    return pd.DataFrame(
        rows,
        columns=[
            "district_name",
            "preparedness_tier",
            "predicted_preparedness_tier",
            "vulnerability_tier",
            "prob_low",
        ],
    )


def test_all_shadow_gates_pass_on_balanced_districts():
    """Verify PASS across all 7 shadow gates when districts and intersections meet coverage and parity."""
    df = _make_balanced_multi_district_df({"DistA": 0.94, "DistB": 0.92, "DistC": 0.90})
    report = evaluate_fairness_shadow_gates(
        df,
        expected_districts=["DistA", "DistB", "DistC"],
        thresholds=FairnessGateThresholds(min_group_size=30, min_low_class_support=20, min_representation_cell_size=20),
    )
    assert report.shadow_mode is True
    assert report.promotion_blocking is False
    assert report.overall_shadow_status == "PASS"
    assert report.overall_shadow_decision == "SHADOW_PASS"
    assert report.requires_explicit_human_review is False
    assert report.gate_counts == {"PASS": 7, "FAIL": 0, "INSUFFICIENT_DATA": 0}


def test_shadow_gates_detect_failures_without_blocking():
    """Verify FAIL outcomes on accuracy, macro F1, Low recall, ordinal MAE, and signed bias."""
    rows = []
    cvi = "Very Low"
    # DistA: 100 samples, high accuracy 0.95 (Low recall 28/30 = 0.9333)
    for i in range(100):
        yt = "Low" if i < 30 else ("Medium" if i < 65 else "High")
        yp = yt if i < 95 else ("Medium" if yt == "Low" else "Medium")
        rows.append(("DistA", yt, yp, cvi, 0.8))
    # DistB: 100 samples, poor Low recall + strong positive upward bias (30/30 Low predicted High -> +2!)
    for i in range(100):
        yt = "Low" if i < 30 else ("Medium" if i < 65 else "High")
        yp = "High" if yt == "Low" else yt
        rows.append(("DistB", yt, yp, cvi, 0.1))

    df = pd.DataFrame(
        rows,
        columns=["district_name", "preparedness_tier", "predicted_preparedness_tier", "vulnerability_tier", "prob_low"],
    )
    report = evaluate_fairness_shadow_gates(df, expected_districts=["DistA", "DistB"])
    by_name = {g.gate_name: g for g in report.gates}

    assert report.shadow_mode is True
    assert report.promotion_blocking is False
    assert report.overall_shadow_status == "FAIL"
    assert report.overall_shadow_decision == "SHADOW_FAIL_REVIEW_RECOMMENDED"
    assert report.requires_explicit_human_review is True
    assert by_name["inter_district_accuracy_gap"].status == "FAIL"
    assert by_name["inter_district_macro_f1_gap"].status == "FAIL"
    assert by_name["district_low_tier_recall_floor"].status == "FAIL"
    assert by_name["district_low_tier_recall_floor"].measured_value == pytest.approx(0.0)
    assert by_name["inter_district_low_recall_gap"].status == "FAIL"
    assert by_name["inter_district_ordinal_mae_gap"].status == "FAIL"
    assert by_name["district_mean_signed_ordinal_error"].status == "FAIL"
    assert by_name["district_mean_signed_ordinal_error"].measured_value > 0.50
    assert by_name["district_x_vulnerability_tier_representation"].status == "INSUFFICIENT_DATA"


def test_zero_support_low_class_returns_insufficient_data_not_zero_or_pass():
    """Zero Low-tier support in a district must yield INSUFFICIENT_DATA, never 0.0 recall or PASS."""
    rows = []
    # DistA has 30 Low, 30 Medium, 30 High (all accurate)
    for i in range(90):
        t = ["Low", "Medium", "High"][i % 3]
        rows.append(("DistA", t, t, 0.8 if t == "Low" else 0.1))
    # DistB has 0 Low, 45 Medium, 45 High (all accurate)
    for i in range(90):
        t = "Medium" if i < 45 else "High"
        rows.append(("DistB", t, t, 0.05))

    df = pd.DataFrame(rows, columns=["district_name", "preparedness_tier", "predicted_preparedness_tier", "prob_low"])
    report = evaluate_fairness_shadow_gates(df, vulnerability_col=None, expected_districts=["DistA", "DistB"])
    by_name = {g.gate_name: g for g in report.gates}

    floor = by_name["district_low_tier_recall_floor"]
    parity = by_name["inter_district_low_recall_gap"]

    assert floor.status == "PASS"
    assert floor.details["per_district_low_recall"]["DistB"] is None
    assert any("DistB (ZERO_SUPPORT)" in s for s in floor.insufficient_or_empty_groups)

    assert parity.status == "INSUFFICIENT_DATA"
    assert parity.measured_value is None
    assert parity.requires_explicit_human_review is True
    assert parity.details["per_district_low_recall"]["DistB"] is None


def test_missing_subgroup_values_and_missing_columns():
    """Missing/NaN subgroup labels must never pollute eligible parity groups or silently PASS."""
    df = _make_balanced_multi_district_df({"DistA": 0.94, "DistB": 0.92})
    # Inject 35 rows with NaN district_name (even >=30 rows of MISSING must not count as a district!)
    extra = df.iloc[:35].copy()
    extra["district_name"] = np.nan
    df_with_missing = pd.concat([df, extra], ignore_index=True)

    rep_partial = evaluate_fairness_shadow_gates(df_with_missing, expected_districts=["DistA", "DistB"])
    by_name = {g.gate_name: g for g in rep_partial.gates}
    assert by_name["inter_district_accuracy_gap"].eligible_groups == ["DistA", "DistB"]
    assert any("MISSING" in s for s in by_name["inter_district_accuracy_gap"].insufficient_or_empty_groups)
    assert by_name["inter_district_accuracy_gap"].requires_explicit_human_review is True

    # All-null vulnerability_tier column -> INSUFFICIENT_DATA for representation
    df_null_vuln = df.copy()
    df_null_vuln["vulnerability_tier"] = np.nan
    rep_null_vuln = evaluate_fairness_shadow_gates(df_null_vuln, expected_districts=["DistA", "DistB"])
    assert {g.gate_name: g for g in rep_null_vuln.gates}["district_x_vulnerability_tier_representation"].status == "INSUFFICIENT_DATA"

    # Completely missing district column -> all district gates INSUFFICIENT_DATA
    df_no_dist = df.drop(columns=["district_name"])
    rep_no_dist = evaluate_fairness_shadow_gates(df_no_dist)
    assert rep_no_dist.overall_shadow_status == "INSUFFICIENT_DATA"
    assert all(g.status == "INSUFFICIENT_DATA" for g in rep_no_dist.gates)


def test_small_groups_and_missing_metrics():
    """Small districts (N < 30) and empty/missing prediction DataFrames yield INSUFFICIENT_DATA safely."""
    small_df = _make_balanced_multi_district_df({"DistA": 0.95, "DistB": 0.70}).groupby("district_name").head(15)
    rep_small = evaluate_fairness_shadow_gates(small_df, expected_districts=["DistA", "DistB"])
    by_name = {g.gate_name: g for g in rep_small.gates}
    assert by_name["inter_district_accuracy_gap"].status == "INSUFFICIENT_DATA"
    assert by_name["inter_district_macro_f1_gap"].status == "INSUFFICIENT_DATA"
    assert by_name["inter_district_ordinal_mae_gap"].status == "INSUFFICIENT_DATA"
    assert by_name["district_mean_signed_ordinal_error"].status == "INSUFFICIENT_DATA"

    empty_df = small_df.iloc[0:0]
    rep_empty = evaluate_fairness_shadow_gates(empty_df)
    assert rep_empty.overall_shadow_status == "INSUFFICIENT_DATA"
    assert rep_empty.gate_counts == {"PASS": 0, "FAIL": 0, "INSUFFICIENT_DATA": 7}

    bad_df = small_df.drop(columns=["predicted_preparedness_tier"])
    rep_bad = evaluate_fairness_shadow_gates(bad_df)
    assert rep_bad.overall_shadow_status == "INSUFFICIENT_DATA"
    assert all(g.measured_value is None for g in rep_bad.gates)


def test_validation_only_determinism_and_split_isolation():
    """Shadow evaluation on Champion v1.0.0 must be deterministic and restricted to validation split."""
    r1 = evaluate_validation_shadow_fairness(model_version="v1.0.0")
    r2 = evaluate_validation_shadow_fairness(model_version="v1.0.0")

    assert r1.split_evaluated == "validation"
    assert r1.total_samples == 282
    assert r1.shadow_mode is True
    assert r1.promotion_blocking is False
    assert r1.model_dump(exclude={"generated_at_utc"}) == r2.model_dump(exclude={"generated_at_utc"})

    by_name = {g.gate_name: g for g in r1.gates}
    # Validation findings established in B2B1: DK=57 (0.8421), Udupi=43 (0.9767), UK=182 (0.9615) -> gap=0.134639
    assert by_name["inter_district_accuracy_gap"].status == "FAIL"
    assert by_name["inter_district_accuracy_gap"].measured_value == pytest.approx(0.134639, abs=1e-5)
    assert by_name["inter_district_macro_f1_gap"].status == "PASS"
    assert by_name["inter_district_low_recall_gap"].status == "INSUFFICIENT_DATA"
    assert by_name["district_low_tier_recall_floor"].status == "PASS"
    assert by_name["district_x_vulnerability_tier_representation"].status == "INSUFFICIENT_DATA"


def test_quality_gate_runner_shadow_integration_non_blocking(tmp_path: Path):
    """QualityGateRunner records validation shadow fairness gates without blocking promotion."""
    runner = QualityGateRunner()
    runner.run_code_quality_checks()
    df_mod, df_base = runner.run_data_quality_checks()
    pipe, le, lr_meta, km_model, km_scaler, km_meta = runner.run_model_loading_checks()
    shadow = runner.run_fairness_shadow_checks(pipe, le, lr_meta, df_mod)

    assert shadow["shadow_mode"] is True
    assert shadow["promotion_blocking"] is False
    assert shadow["split_evaluated"] == "validation"
    # Even though validation accuracy gap FAILs threshold 0.08 in shadow mode, overall gate runner remains non-blocked
    assert runner.all_passed is True
    assert "inter_district_accuracy_gap" in runner.results["fairness_shadow"]
    assert runner.results["fairness_shadow"]["inter_district_accuracy_gap"]["blocking"] is False

    # Readiness report preserves shadow gates
    readiness = runner.evaluate_deployment_readiness({}, {}, fairness_shadow_summary=shadow)
    assert readiness["promotion_eligibility"] == "PROMOTION_ELIGIBLE"
    assert readiness["fairness_shadow_gates"]["overall_shadow_status"] == "FAIL"


def test_candidate_gates_shadow_integration_and_split_isolation(tmp_path: Path):
    """Candidate quality gates run shadow checks strictly on validation and never leak test data when omitted."""
    cand_dir = Path("models/candidates/v1.1.0-candidate")
    if not (cand_dir / "logistic_regression_tier.joblib").exists():
        pytest.skip("Challenger v1.1.0-candidate not present on disk")

    df_mod = pd.read_parquet("data/processed/modelling_dataset.parquet")
    import json

    meta = json.loads(Path("models/logistic_regression_metadata.json").read_text(encoding="utf-8"))
    tr_idx = meta["split_indices"]["train"]
    te_idx = meta["split_indices"]["test"]
    features = meta["features"]

    # When val_df_with_metadata is omitted, gate engine must NOT evaluate shadow gates on X_test
    gate_no_val = evaluate_candidate_quality_gates(
        candidate_dir=cand_dir,
        candidate_version="v1.1.0-candidate",
        X_train=df_mod.iloc[tr_idx][features],
        y_train=df_mod.iloc[tr_idx]["preparedness_tier"].astype(str),
        X_test=df_mod.iloc[te_idx][features],
        y_test=df_mod.iloc[te_idx]["preparedness_tier"].astype(str),
    )
    assert gate_no_val["overall_status"] == "PASS"
    assert gate_no_val["fairness_shadow_gates"]["overall_shadow_status"] == "INSUFFICIENT_DATA"
    assert gate_no_val["fairness_shadow_gates"]["promotion_blocking"] is False

    # Full isolated workflow runs Champion + Challenger validation shadow gates cleanly
    iso_reg = tmp_path / "model_registry.json"
    shutil.copy2(DEFAULT_REGISTRY_PATH, iso_reg)
    wf = run_champion_challenger_workflow(
        challenger_version="v1.1.0-b2b2test",
        candidates_root=tmp_path / "candidates",
        registry_path=iso_reg,
        register_in_registry=False,
    )
    assert wf["champion"]["fairness_shadow_gates"]["split_evaluated"] == "validation"
    assert wf["challenger"]["fairness_shadow_gates"]["split_evaluated"] == "validation"
    assert wf["champion"]["fairness_shadow_gates"]["overall_shadow_status"] == "FAIL"
    assert wf["challenger"]["fairness_shadow_gates"]["overall_shadow_status"] == "INSUFFICIENT_DATA"
    assert wf["quality_gates"]["overall_status"] == "PASS"


def test_conservative_negative_signed_ordinal_error_triggers_shadow_fail():
    """Severe systematic underprediction (mean signed ordinal error < -0.15) triggers FAIL cleanly."""
    rows = []
    for i in range(60):
        rows.append(("DistA", "High", "Medium" if i < 20 else "High", "Very Low", 0.05))
    for i in range(60):
        rows.append(("DistB", "High", "High", "Very Low", 0.02))
    df = pd.DataFrame(
        rows,
        columns=["district_name", "preparedness_tier", "predicted_preparedness_tier", "vulnerability_tier", "prob_low"],
    )
    rep = evaluate_fairness_shadow_gates(df, expected_districts=["DistA", "DistB"])
    bias_gate = {g.gate_name: g for g in rep.gates}["district_mean_signed_ordinal_error"]
    assert bias_gate.status == "FAIL"
    assert bias_gate.measured_value == pytest.approx(-20 / 60, abs=1e-5)


def test_model_quality_pipeline_shadow_integration(tmp_path: Path):
    """ModelQualityPipeline outputs shadow fairness gates without blocking pipeline_status."""
    pipeline = ModelQualityPipeline(reports_dir=tmp_path)
    report = pipeline.evaluate_all()

    assert report["pipeline_status"] == "PASSED"
    assert "fairness_shadow_gates" in report
    shadow = report["fairness_shadow_gates"]
    assert shadow["shadow_mode"] is True
    assert shadow["promotion_blocking"] is False
    assert shadow["split_evaluated"] == "validation"
    assert len(shadow["gates"]) == 7

    md_text = (tmp_path / "model_quality_summary.md").read_text(encoding="utf-8")
    assert "Fairness-Aware Quality Gates (Shadow Mode" in md_text
