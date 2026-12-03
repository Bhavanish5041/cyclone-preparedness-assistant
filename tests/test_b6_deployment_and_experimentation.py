"""Automated B6 tests: Blue-Green deployment, gated A/B routing, promotion gates, and model rollback."""

import json
from pathlib import Path
import shutil

import pandas as pd
import pytest
import yaml

from src.deployment.blue_green import BlueGreenReleaseController
from src.models.lifecycle import (
    ABExperimentManager,
    ExperimentGateError,
    ModelRollbackError,
    PromotionBlockedError,
    evaluate_promotion_eligibility,
    promote_verified_candidate,
    rollback_to_verified_champion,
)
from src.models.registry.local_registry import LocalModelRegistry

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _copy_registry(tmp_path: Path) -> Path:
    reg_copy = tmp_path / "model_registry.json"
    shutil.copyfile(PROJECT_ROOT / "models" / "model_registry.json", reg_copy)
    return reg_copy


def test_blue_green_compose_and_auto_cd_disabled_guard():
    """Verify blue-green Compose preserves external volumes/network and workflow keeps AUTO_CD_ENABLED false."""
    bg_doc = yaml.safe_load((PROJECT_ROOT / "docker-compose.blue-green.yml").read_text(encoding="utf-8"))
    services = bg_doc["services"]
    assert {"api-blue", "api-green", "frontend-router"} <= set(services.keys())

    assert bg_doc["volumes"]["wandb_cache"]["name"] == "cyclone_wandb_cache"
    assert bg_doc["volumes"]["monitoring_reports"]["name"] == "cyclone_monitoring_reports"
    assert bg_doc["volumes"]["prometheus_data"]["name"] == "cyclone_prometheus_data"
    assert bg_doc["volumes"]["grafana_data"]["name"] == "cyclone_grafana_data"
    assert bg_doc["networks"]["cyclone-net"]["name"] == "cyclone_internal_net"

    wf_raw = (PROJECT_ROOT / ".github" / "workflows" / "manual-deploy.yml").read_text(encoding="utf-8")
    assert "vars.AUTO_CD_ENABLED == 'true'" in wf_raw
    assert 'if [ "$AUTO_CD_ENABLED" != "true" ]; then' in wf_raw


def test_blue_green_health_gated_cutover_failure_and_rollback(tmp_path: Path):
    """Test healthy cutover, unhealthy standby abort, automatic post-switch revert, and manual rollback."""
    upstream = tmp_path / "upstream_slot.inc"
    ctrl = BlueGreenReleaseController(
        state_path=tmp_path / "bg_state.json",
        active_upstream_path=upstream,
    )

    with pytest.raises(ValueError, match="mutable or invalid"):
        ctrl.plan_release("latest")

    # 1. Unhealthy standby aborts safely while active slot stays blue
    res_abort = ctrl.execute_cutover(
        target_image_tag="sha-abc1234",
        deploy_slot_fn=lambda slot, tag: (True, f"deployed {tag} on {slot}"),
        health_probe_fn=lambda slot: (False, {"ready": False}) if slot == "green" else (True, {"ready": True}),
    )
    assert res_abort["outcome"] == "ABORTED_UNHEALTHY_STANDBY"
    assert res_abort["switched"] is False
    assert ctrl.load_state().active_slot == "blue"

    # 2. Healthy standby passes health+ready gate and switches to green while preserving blue
    res_ok = ctrl.execute_cutover(
        target_image_tag="sha-def5678",
        deploy_slot_fn=lambda slot, tag: (True, f"deployed {tag} on {slot}"),
        health_probe_fn=lambda slot: (True, {"status": "healthy", "ready": True}),
        routed_probe_fn=lambda slot: (True, {"status": "healthy"}),
    )
    assert res_ok["outcome"] == "CUTOVER_SUCCEEDED"
    assert res_ok["switched"] is True
    assert ctrl.load_state().active_slot == "green"
    assert ctrl.load_state().previous_healthy_slot == "blue"
    assert "api-green:8000" in upstream.read_text(encoding="utf-8")

    # 3. Post-switch failure triggers automatic rollback back to green
    res_auto_rb = ctrl.execute_cutover(
        target_image_tag="sha-bad9999",
        deploy_slot_fn=lambda slot, tag: (True, f"deployed {tag} on {slot}"),
        health_probe_fn=lambda slot: (True, {"status": "healthy", "ready": True}),
        routed_probe_fn=lambda slot: (False, {"error": "HTTP 502 post-switch"}),
    )
    assert res_auto_rb["outcome"] == "ROLLED_BACK_AUTOMATICALLY"
    assert res_auto_rb["switched"] is False
    assert ctrl.load_state().active_slot == "green"
    assert "api-green:8000" in upstream.read_text(encoding="utf-8")

    # 4. Rollback to unhealthy target fails safely; rollback to healthy blue succeeds
    rb_bad = ctrl.rollback_traffic(
        reason="Test unhealthy target",
        health_probe_fn=lambda slot: (False, {"status": "unhealthy"}),
    )
    assert rb_bad["outcome"] == "ROLLBACK_FAILED_TARGET_UNHEALTHY"
    assert ctrl.load_state().active_slot == "green"

    rb_good = ctrl.rollback_traffic(
        reason="Operator requested rollback to blue",
        health_probe_fn=lambda slot: (True, {"status": "healthy", "ready": True}),
    )
    assert rb_good["outcome"] == "ROLLBACK_SUCCEEDED"
    assert rb_good["to_slot"] == "blue"
    assert ctrl.load_state().active_slot == "blue"
    assert "api-blue:8000" in upstream.read_text(encoding="utf-8")


def test_ab_experiment_gates_deterministic_routing_and_termination(tmp_path: Path):
    """Candidate must pass checksum + quality gates; routing is deterministic and safely terminable."""
    reg_path = _copy_registry(tmp_path)
    reg_data = json.loads(reg_path.read_text(encoding="utf-8"))
    # Create an unverified candidate that failed quality gates
    bad_cand = dict(reg_data["models"]["village-preparedness-classifier"]["versions"]["v1.1.0-candidate"])
    bad_cand["version"] = "v1.2.0-unverified"
    bad_cand["quality_gate_status"] = "FAIL"
    reg_data["models"]["village-preparedness-classifier"]["versions"]["v1.2.0-unverified"] = bad_cand
    reg_path.write_text(json.dumps(reg_data, indent=2), encoding="utf-8")

    mgr = ABExperimentManager(
        state_path=tmp_path / "ab_state.json",
        outcomes_log_path=tmp_path / "ab_outcomes.jsonl",
        registry_path=reg_path,
    )

    with pytest.raises(ExperimentGateError, match="quality_gate_status"):
        mgr.start_experiment(
            experiment_id="exp_bad",
            model_id="village-preparedness-classifier",
            challenger_version="v1.2.0-unverified",
            challenger_traffic_pct=10.0,
        )

    # Verified gate-passing v1.1.0-candidate starts cleanly at 20%
    cfg = mgr.start_experiment(
        experiment_id="exp_b6_v11",
        model_id="village-preparedness-classifier",
        challenger_version="v1.1.0-candidate",
        challenger_traffic_pct=20.0,
    )
    assert cfg.status == "ACTIVE"

    # Deterministic subject assignment
    a1 = mgr.assign_arm("village-pc11-608691")
    a2 = mgr.assign_arm("village-pc11-608691")
    assert a1 == a2

    arms = [mgr.assign_arm(f"unit_{i}")["assigned_arm"] for i in range(250)]
    challenger_share = arms.count("challenger") / len(arms)
    assert 0.12 <= challenger_share <= 0.28

    # Record live predictions across Champion and Challenger
    df_mod = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "modelling_dataset.parquet")
    sample_row = df_mod.iloc[0].to_dict()
    ahp_tier = str(sample_row["preparedness_tier"])

    challenger_sub = next(f"unit_{i}" for i in range(250) if mgr.assign_arm(f"unit_{i}")["assigned_arm"] == "challenger")
    champion_sub = next(f"unit_{i}" for i in range(250) if mgr.assign_arm(f"unit_{i}")["assigned_arm"] == "champion")

    rec_chal = mgr.predict_and_record(subject_key=challenger_sub, features_or_row=sample_row, ahp_tier=ahp_tier)
    rec_champ = mgr.predict_and_record(subject_key=champion_sub, features_or_row=sample_row, ahp_tier=ahp_tier)

    assert rec_chal["model_version"] == "v1.1.0-candidate"
    assert rec_champ["model_version"] == "v1.0.0"
    assert rec_chal["experiment_id"] == "exp_b6_v11"
    lines = (tmp_path / "ab_outcomes.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    # Terminate restores 100% Champion routing immediately
    stopped = mgr.terminate_experiment(reason="Completed evaluation window")
    assert stopped.status == "STOPPED"
    assert stopped.challenger_traffic_pct == 0.0
    after = mgr.assign_arm(challenger_sub)
    assert after["assigned_arm"] == "champion"
    assert after["model_version"] == "v1.0.0"
    assert after["active"] is False


def test_champion_challenger_promotion_and_verified_rollback(tmp_path: Path):
    """Test insufficient-data refusal, checksum gate, human sign-off, shadow fairness preservation, and rollback."""
    reg_path = _copy_registry(tmp_path)
    df_mod = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "modelling_dataset.parquet")
    df_v2 = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "unified_village_preparedness_v2.parquet")
    meta = json.loads((PROJECT_ROOT / "models" / "logistic_regression_metadata.json").read_text(encoding="utf-8"))
    val_idx = meta["split_indices"]["val"]
    df_val = df_mod.iloc[val_idx].copy()
    df_val["vulnerability_tier"] = df_v2.iloc[val_idx]["vulnerability_tier"].values

    # 1. Insufficient sample metadata must never pass silently
    reg_insuff = tmp_path / "registry_insuff.json"
    insuff_doc = json.loads(reg_path.read_text(encoding="utf-8"))
    insuff_doc["models"]["village-preparedness-classifier"]["versions"]["v1.1.0-candidate"]["provenance"]["test_samples"] = 8
    reg_insuff.write_text(json.dumps(insuff_doc, indent=2), encoding="utf-8")

    insuff_report = evaluate_promotion_eligibility(
        model_id="village-preparedness-classifier",
        candidate_version="v1.1.0-candidate",
        registry_path=reg_insuff,
        validation_df=df_val,
    )
    assert insuff_report["overall_status"] == "INSUFFICIENT_DATA"
    assert insuff_report["promotion_eligibility"] == "PROMOTION_BLOCKED_INSUFFICIENT_DATA"

    # 2. Full eligibility passes gates & preserves shadow fairness, requiring human approval
    elig = evaluate_promotion_eligibility(
        model_id="village-preparedness-classifier",
        candidate_version="v1.1.0-candidate",
        registry_path=reg_path,
        validation_df=df_val,
    )
    assert elig["overall_status"] == "PASS"
    assert elig["promotion_eligibility"] == "REQUIRES_HUMAN_APPROVAL"
    assert elig["fairness_shadow_gates"]["shadow_mode"] is True
    assert elig["fairness_shadow_gates"]["promotion_blocking"] is False

    with pytest.raises(PromotionBlockedError, match="explicit human sign-off"):
        promote_verified_candidate(
            model_id="village-preparedness-classifier",
            candidate_version="v1.1.0-candidate",
            explicit_human_approval=False,
            approved_by="",
            registry_path=reg_path,
            validation_df=df_val,
        )

    # 3. Promote verified candidate cleanly inside tmp_path registry copy
    promoted = promote_verified_candidate(
        model_id="village-preparedness-classifier",
        candidate_version="v1.1.0-candidate",
        explicit_human_approval=True,
        approved_by="qa_reviewer",
        registry_path=reg_path,
        validation_df=df_val,
    )
    assert promoted["outcome"] == "PROMOTED"
    assert promoted["new_champion_version"] == "v1.1.0-candidate"

    # 4. Simulate failed rollback target (unhealthy model probe + corrupted checksum)
    with pytest.raises(ModelRollbackError, match="ROLLBACK_FAILED_UNHEALTHY_TARGET"):
        rollback_to_verified_champion(
            model_id="village-preparedness-classifier",
            target_version="v1.0.0",
            reason="Test unhealthy target probe",
            registry_path=reg_path,
            verify_health_fn=lambda c: (False, "Simulated predict crash"),
        )
    assert LocalModelRegistry(reg_path).data["models"]["village-preparedness-classifier"]["active_version"] == "v1.1.0-candidate"

    corrupt_reg = tmp_path / "registry_corrupt_rb.json"
    c_doc = json.loads(reg_path.read_text(encoding="utf-8"))
    c_doc["models"]["village-preparedness-classifier"]["versions"]["v1.0.0"]["artifact_files"][0]["sha256"] = "0" * 64
    corrupt_reg.write_text(json.dumps(c_doc, indent=2), encoding="utf-8")

    with pytest.raises(ModelRollbackError, match="OUTCOME_FAILED_UNVERIFIED_TARGET"):
        rollback_to_verified_champion(
            model_id="village-preparedness-classifier",
            target_version="v1.0.0",
            reason="Test checksum mismatch abort",
            registry_path=corrupt_reg,
        )

    # 5. Verified healthy rollback back to v1.0.0 succeeds and records audit trail
    rb_ok = rollback_to_verified_champion(
        model_id="village-preparedness-classifier",
        target_version="v1.0.0",
        reason="Post-release latency regression detected",
        author="qa_reviewer",
        registry_path=reg_path,
        verify_health_fn=lambda c: (True, "Model health ok"),
    )
    assert rb_ok["outcome"] == "ROLLBACK_SUCCEEDED"
    assert rb_ok["from_version"] == "v1.1.0-candidate"
    assert rb_ok["to_version"] == "v1.0.0"
    assert LocalModelRegistry(reg_path).data["models"]["village-preparedness-classifier"]["active_version"] == "v1.0.0"
