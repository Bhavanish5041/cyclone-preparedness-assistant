"""Focused tests for Phase 3 Sprint 4: Retraining Trigger & Champion vs Challenger."""

import inspect
import json
from pathlib import Path
import shutil

import pytest

from src.models.champion_challenger import (
    DEFAULT_CANDIDATES_ROOT,
    DEFAULT_MODEL_DIR,
    _select_challenger_on_validation,
    assert_disjoint_splits,
    evaluate_candidate_quality_gates,
    get_champion_artifact_hashes,
    run_champion_challenger_workflow,
)
from src.models.registry.local_registry import DEFAULT_REGISTRY_PATH, LocalModelRegistry
from src.models.retraining_trigger import (
    DataDriftSignal,
    DataQualitySignal,
    MonitoringSignalInput,
    PerformanceSignal,
    PredictionDriftSignal,
    RetrainingPolicyConfig,
    RetrainingPolicyEngine,
    signals_from_sprint2_report,
    signals_from_sprint3_report,
)


def test_trigger_engine_distinguishes_drift_quality_and_degradation():
    """Policy engine separates healthy, drift-only, data-quality failure, synthetic stress, and real degradation."""
    engine = RetrainingPolicyEngine(RetrainingPolicyConfig.from_quality_gates_file())

    # 1. Healthy nominal signal
    healthy = MonitoringSignalInput(
        signal_id="unit::healthy",
        signal_provenance="unit_test",
        is_synthetic_evidence=False,
        data_quality=DataQualitySignal(schema_valid=True, total_samples=282, rejected_samples=0),
        data_drift=DataDriftSignal(drift_share=0.05, drifted_features_count=1, dataset_drift_detected=False, max_psi=0.04),
        performance=PerformanceSignal(evaluated=True, sample_size=282, accuracy=0.94, macro_f1=0.90, weighted_f1=0.94, low_tier_recall=0.74),
    )
    d_healthy = engine.evaluate(healthy)
    assert d_healthy.should_retrain is False
    assert d_healthy.recommended_action == "NO_ACTION_HEALTHY"
    assert d_healthy.trigger_types == ["none"]

    # 2. Drift alone without performance degradation -> investigate only, do not retrain
    drift_only = MonitoringSignalInput(
        signal_id="unit::drift_only",
        signal_provenance="unit_test",
        is_synthetic_evidence=True,
        data_quality=DataQualitySignal(schema_valid=True, total_samples=500),
        data_drift=DataDriftSignal(drift_share=0.4615, drifted_features_count=12, dataset_drift_detected=True, max_psi=13.0),
        performance=PerformanceSignal(evaluated=False, label_validity="unlabelled"),
    )
    d_drift = engine.evaluate(drift_only)
    assert d_drift.should_retrain is False
    assert d_drift.recommended_action == "INVESTIGATE_DRIFT_AND_MONITOR"
    assert "data_drift" in d_drift.trigger_types

    # 3. Data-quality failure -> must remediate pipeline, never retrain on corrupted data
    dq_fail = MonitoringSignalInput(
        signal_id="unit::dq_fail",
        signal_provenance="unit_test",
        is_synthetic_evidence=True,
        data_quality=DataQualitySignal(schema_valid=False, total_samples=282, rejected_samples=107, rejection_rate=0.3794, null_cell_count=139),
        data_drift=DataDriftSignal(drift_share=0.50, drifted_features_count=13, dataset_drift_detected=True),
        performance=PerformanceSignal(evaluated=True, sample_size=175, accuracy=0.60, low_tier_recall=0.50),
    )
    d_dq = engine.evaluate(dq_fail)
    assert d_dq.should_retrain is False
    assert d_dq.recommended_action == "DATA_REMEDIATION_AND_PIPELINE_FIX"
    assert "data_quality_failure" in d_dq.trigger_types

    # 4. Valid-label performance degradation -> recommend candidate retraining with human approval
    perf_drop = MonitoringSignalInput(
        signal_id="unit::valid_degradation",
        signal_provenance="unit_test",
        is_synthetic_evidence=True,
        data_quality=DataQualitySignal(schema_valid=True, total_samples=282),
        data_drift=DataDriftSignal(drift_share=0.7308, drifted_features_count=19, dataset_drift_detected=True),
        prediction_drift=PredictionDriftSignal(boundary_case_ratio=0.03),
        performance=PerformanceSignal(
            evaluated=True,
            sample_size=282,
            accuracy=0.9326,
            macro_f1=0.8759,
            weighted_f1=0.9319,
            low_tier_recall=0.6154,
            label_validity="valid_ahp_labels",
        ),
    )
    d_retrain = engine.evaluate(perf_drop)
    assert d_retrain.should_retrain is True
    assert d_retrain.recommended_action == "RETRAIN_CANDIDATE_WITH_HUMAN_REVIEW"
    assert d_retrain.auto_promote_permitted is False
    assert d_retrain.human_approval_required is True
    assert "performance_degradation" in d_retrain.trigger_types
    assert "data_drift" in d_retrain.trigger_types

    # 5. Synthetic fixed-label perturbation drop -> stress alert only, no retraining
    synth_stress = MonitoringSignalInput(
        signal_id="unit::synth_stress",
        signal_provenance="unit_test",
        is_synthetic_evidence=True,
        data_quality=DataQualitySignal(schema_valid=True, total_samples=282),
        data_drift=DataDriftSignal(drift_share=0.50, drifted_features_count=13, dataset_drift_detected=True),
        performance=PerformanceSignal(
            evaluated=True,
            sample_size=282,
            accuracy=0.3972,
            macro_f1=0.3178,
            weighted_f1=0.3601,
            low_tier_recall=1.0,
            label_validity="synthetic_fixed_labels",
        ),
    )
    d_stress = engine.evaluate(synth_stress)
    assert d_stress.should_retrain is False
    assert d_stress.recommended_action == "STRESS_TEST_SENSITIVITY_ALERT_ONLY"


def test_sprint2_and_sprint3_adapters():
    """Verify report adapters load Sprint 2 and Sprint 3 JSONs into valid MonitoringSignalInput objects."""
    s2_path = Path("reports/phase3_drift_simulation/drift_simulation_summary.json")
    s3_path = Path("reports/phase3_degradation/degradation_experiment_results.json")
    s2_signals = signals_from_sprint2_report(s2_path)
    s3_signals = signals_from_sprint3_report(s3_path)

    assert len(s2_signals) == 5
    assert len(s3_signals) == 6
    engine = RetrainingPolicyEngine()
    s3_decisions = {s.signal_id: engine.evaluate(s) for s in s3_signals}
    assert s3_decisions["sprint3::covariate_shift_coastal_weighted"].should_retrain is True
    assert s3_decisions["sprint3::missingness_data_quality_degradation"].recommended_action == "DATA_REMEDIATION_AND_PIPELINE_FIX"
    assert s3_decisions["sprint3::feature_perturbation_severe"].recommended_action == "STRESS_TEST_SENSITIVITY_ALERT_ONLY"


def test_split_leakage_guards():
    """Verify split disjointness enforcement and validation-only selection signature."""
    with pytest.raises(ValueError, match="Split leakage"):
        assert_disjoint_splits([0, 1, 2], [2, 3], [4, 5], 6)

    sig = inspect.signature(_select_challenger_on_validation)
    assert "X_test" not in sig.parameters
    assert "y_test" not in sig.parameters


def test_champion_challenger_isolated_workflow_and_rollback(tmp_path: Path):
    """Run full Champion vs Challenger workflow on isolated registry copy; verify hashes, gates, and rollback."""
    iso_reg_path = tmp_path / "model_registry.json"
    shutil.copy2(DEFAULT_REGISTRY_PATH, iso_reg_path)
    iso_cand_root = tmp_path / "candidates"

    champ_hashes_pre = get_champion_artifact_hashes(DEFAULT_MODEL_DIR)

    report = run_champion_challenger_workflow(
        challenger_version="v1.1.0-testcand",
        seed=42,
        candidates_root=iso_cand_root,
        registry_path=iso_reg_path,
        register_in_registry=True,
    )

    # Champion artifacts & active_version strictly unchanged
    champ_hashes_post = get_champion_artifact_hashes(DEFAULT_MODEL_DIR)
    assert champ_hashes_pre == champ_hashes_post
    assert report["champion"]["hashes_unchanged"] is True
    assert report["registry_integrity"]["active_version_before"] == "v1.0.0"
    assert report["registry_integrity"]["active_version_after"] == "v1.0.0"
    assert report["registry_integrity"]["auto_promoted"] is False

    # Required paired metrics present
    te_c = report["champion"]["test_evaluation"]["metrics"]
    te_k = report["challenger"]["test_evaluation"]["metrics"]
    for key in ("accuracy", "macro_f1", "low_tier_recall", "log_loss", "brier_scores", "ahp_disagreement_count", "boundary_case_ratio", "confusion_matrix"):
        assert key in te_c and key in te_k

    # Candidate SHA256 validation works against candidate-specific paths
    reg = LocalModelRegistry(iso_reg_path)
    val_res = reg.validate_artifacts("village-preparedness-classifier", version="v1.1.0-testcand")
    assert len(val_res) == 3
    assert all(r["status"] == "VALID" for r in val_res)
    assert reg.get_model("village-preparedness-classifier")["version"] == "v1.0.0"

    # Promotion + rollback lifecycle on isolated registry
    reg.promote_model("village-preparedness-classifier", "v1.1.0-testcand", target_status="production", author="pytest")
    assert reg.get_model("village-preparedness-classifier")["version"] == "v1.1.0-testcand"
    reg.rollback_model("village-preparedness-classifier", "v1.0.0", author="pytest")
    assert reg.get_model("village-preparedness-classifier")["version"] == "v1.0.0"


def test_failed_quality_gate_blocks_promotion_without_crashing(tmp_path: Path):
    """Ensure failing candidate quality gates report results cleanly and block promotion eligibility."""
    iso_cand_root = tmp_path / "candidates"
    iso_reg_path = tmp_path / "model_registry.json"
    shutil.copy2(DEFAULT_REGISTRY_PATH, iso_reg_path)

    # Impossible threshold in a temporary gate config copy to test failure reporting
    bad_gates_path = tmp_path / "strict_gates.json"
    gates_raw = json.loads(Path("configs/model_quality_gates.json").read_text(encoding="utf-8"))
    gates_raw["classification"]["thresholds"]["low_tier_recall_min"] = 0.9999
    bad_gates_path.write_text(json.dumps(gates_raw), encoding="utf-8")

    report = run_champion_challenger_workflow(
        challenger_version="v1.1.0-failgate",
        seed=42,
        candidates_root=iso_cand_root,
        registry_path=iso_reg_path,
        gates_config_path=bad_gates_path,
        register_in_registry=False,
    )
    gates = report["quality_gates"]
    assert gates["overall_status"] == "FAIL"
    assert gates["promotion_eligibility"] == "PROMOTION_BLOCKED"
    assert "lr_low_tier_recall_gate" in gates["failed_gates"]
    assert report["challenger"]["test_evaluation"]["metrics"]["accuracy"] > 0.0
