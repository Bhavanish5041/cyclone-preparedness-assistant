"""End-to-end B7 integration validation across provenance, inference, SHAP, privacy, monitoring, A/B, blue-green, and rollback."""

import json
from pathlib import Path
import shutil
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from api.main import app
from src.data.lineage import verify_dataset_provenance_manifest
from src.deployment.blue_green import BlueGreenReleaseController
from src.explainability import PreparednessExplainer, explain_fallback_decision
from src.integration.decision_matrix import BAND_UNVERIFIED, compute_priority_bands_and_ranking, evaluate_unit_advisories
from src.models.lifecycle import (
    ABExperimentManager,
    ExperimentGateError,
    PromotionBlockedError,
    promote_verified_candidate,
    rollback_to_verified_champion,
)
from src.models.load_registered_model import load_registered_model
from src.models.registry.local_registry import LocalModelRegistry
from src.privacy.log_sanitizer import sanitize_log_message

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_b7_end_to_end_mlops_closure(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # 1. Dataset provenance, verified model load & preparedness prediction
    prov_check = verify_dataset_provenance_manifest()
    assert prov_check["overall_valid"] is True
    assert prov_check["dataset_count"] == 14
    assert prov_check["valid_count"] == 14

    model = load_registered_model("village-preparedness-classifier:v1.0.0")
    pred_resp = client.post("/api/models/predict", json={"area_id": "Tallur"})
    assert pred_resp.status_code == 200
    pred_body = pred_resp.json()
    assert pred_body["predicted_tier"] == "High"
    assert sum(pred_body["probabilities"].values()) == pytest.approx(1.0, abs=1e-2)

    # 2. Local SHAP explanation aligned with actual model prediction
    df_mod = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "modelling_dataset.parquet")
    df_v2 = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "unified_village_preparedness_v2.parquet")
    tallur_v2 = df_v2[df_v2["village_name"] == "Tallur"].iloc[0]
    tallur_mod = df_mod[df_mod["area_id"] == tallur_v2["area_id"]].iloc[0]

    explainer = PreparednessExplainer(model=model)
    loc = explainer.explain_local(
        tallur_mod,
        area_id=str(tallur_v2["area_id"]),
        village_name=str(tallur_v2["village_name"]),
        district_name=str(tallur_v2["district_name"]),
        ahp_tier=str(tallur_v2["preparedness_tier"]),
        ahp_score=round(float(tallur_v2["preparedness_score"]), 2),
    )
    assert loc["predicted_preparedness_tier"] == "High"
    assert loc["predicted_class_explanation"]["additive_error"] < 1e-8
    assert loc["deterministic_ahp_comparison"]["provenance"] == "DETERMINISTIC_AHP_SEPARATE_FROM_SHAP"

    # 3. Incomplete-input deterministic fallback (zero fabricated SHAP values)
    bad_df = df_v2.iloc[:1].copy()
    bad_df.loc[bad_df.index[0], "preparedness_score"] = np.nan
    bad_df.loc[bad_df.index[0], "dist_coast_km"] = np.nan
    ranked_bad = compute_priority_bands_and_ranking(bad_df)
    assert ranked_bad.iloc[0]["priority_band"] == BAND_UNVERIFIED

    adv_bad = evaluate_unit_advisories(ranked_bad.iloc[0])
    assert any(a.directive_id == "ADV_DATA_INCOMPLETE" for a in adv_bad)

    fb_expl = explain_fallback_decision(
        ranked_bad.iloc[0],
        reason="incomplete_critical_inputs",
        fallback_path="src/integration/decision_matrix.py:compute_priority_bands_and_ranking -> BAND_UNVERIFIED",
    )
    assert fb_expl["is_fallback_decision"] is True
    assert fb_expl["shap_values_generated"] is False
    assert fb_expl["shap_contributions"] is None
    assert "preparedness_score" in fb_expl["missing_or_invalid_inputs"]["missing_ahp_critical_fields"]

    # 4. Privacy RBAC + log redaction verification
    monkeypatch.setenv("PRIVACY_OFFICER_TOKEN", "b7-priv-token")
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "b7-admin-token")
    monkeypatch.setenv("API_VIEWER_TOKEN", "b7-viewer-token")

    assert client.get("/api/privacy/inventory").status_code == 401
    assert (
        client.get(
            "/api/privacy/inventory",
            headers={"Authorization": "Bearer b7-viewer-token"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/privacy/inventory",
            headers={"X-Privacy-Token": "b7-priv-token"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/privacy/dsr",
            json={"request_type": "access", "subject_scope": "public_statistical_dataset"},
            headers={"Authorization": "Bearer b7-priv-token"},
        ).status_code
        == 200
    )
    with patch("api.routers.slm.get_slm_evaluation_manager") as mock_mgr:
        mock_mgr.return_value.start_evaluation.return_value = {
            "job_id": "b7_slm_ok",
            "status": "RUNNING",
            "running": True,
            "preset": "quick_15",
            "wandb_mode": "disabled",
            "total_cases": 15,
            "completed_cases": 0,
        }
        r_eval = client.post(
            "/api/mlops/slm/evaluations/run",
            json={"preset": "quick_15", "wandb_mode": "disabled"},
            headers={"X-Admin-Token": "b7-admin-token"},
        )
        assert r_eval.status_code == 202

    sanitized = sanitize_log_message("[ASSISTANT RUNTIME] MODE=SLM | Query='call 9876543210' | Bearer tok_12345")
    assert "9876543210" not in sanitized and "tok_12345" not in sanitized

    # 5. Prometheus metrics & MLOps monitoring API responses
    metrics_txt = client.get("/metrics").text
    assert "cyclone_geo_coverage_percentage 33.1027" in metrics_txt
    assert "cyclone_model_loaded 1.0" in metrics_txt
    summary_body = client.get("/api/mlops/summary").json()
    assert summary_body["api_health"]["provenance"] == "LIVE"
    assert summary_body["champion"]["provenance"] == "REGISTRY"
    assert summary_body["baseline_reference"]["provenance"] == "BASELINE_REFERENCE"
    assert summary_body["synthetic_drift_simulation"]["provenance"] == "SYNTHETIC"
    assert summary_body["unavailable_capabilities"]["live_feature_drift"]["status"] == "UNAVAILABLE_NOT_IMPLEMENTED"

    # 6. Candidate rejection on tampered checksum & failed promotion gate
    reg_copy = tmp_path / "model_registry.json"
    shutil.copyfile(PROJECT_ROOT / "models" / "model_registry.json", reg_copy)
    tamper_reg = tmp_path / "tampered_registry.json"
    tamper_doc = json.loads(reg_copy.read_text(encoding="utf-8"))
    tamper_doc["models"]["village-preparedness-classifier"]["versions"]["v1.1.0-candidate"]["artifact_files"][0]["sha256"] = "f" * 64
    tamper_reg.write_text(json.dumps(tamper_doc, indent=2), encoding="utf-8")

    with pytest.raises(PromotionBlockedError):
        promote_verified_candidate(
            model_id="village-preparedness-classifier",
            candidate_version="v1.1.0-candidate",
            explicit_human_approval=True,
            approved_by="b7_reviewer",
            registry_path=tamper_reg,
        )

    bad_ab = ABExperimentManager(
        state_path=tmp_path / "bad_ab.json",
        outcomes_log_path=tmp_path / "bad_ab.jsonl",
        registry_path=tamper_reg,
    )
    with pytest.raises(ExperimentGateError):
        bad_ab.start_experiment(
            experiment_id="b7_bad",
            model_id="village-preparedness-classifier",
            challenger_version="v1.1.0-candidate",
            challenger_traffic_pct=10.0,
        )

    # 7. A/B assignment, execution & termination
    ab_mgr = ABExperimentManager(
        state_path=tmp_path / "ab_state.json",
        outcomes_log_path=tmp_path / "ab_outcomes.jsonl",
        registry_path=reg_copy,
    )
    ab_mgr.start_experiment(
        experiment_id="b7_ab_test",
        model_id="village-preparedness-classifier",
        challenger_version="v1.1.0-candidate",
        challenger_traffic_pct=25.0,
    )
    rec = ab_mgr.predict_and_record(
        subject_key="unit_tallur_608691",
        features_or_row=tallur_mod.to_dict(),
        ahp_tier=str(tallur_v2["preparedness_tier"]),
    )
    assert rec["experiment_id"] == "b7_ab_test"
    stopped = ab_mgr.terminate_experiment(reason="B7 end-to-end validation complete")
    assert stopped.status == "STOPPED"
    assert ab_mgr.assign_arm("unit_tallur_608691")["assigned_arm"] == "champion"

    # 8. Blue-Green cutover & automatic rollback simulation
    upstream_file = tmp_path / "upstream_slot.inc"
    bg = BlueGreenReleaseController(
        state_path=tmp_path / "bg_state.json",
        active_upstream_path=upstream_file,
    )
    cut_ok = bg.execute_cutover(
        target_image_tag="sha-62c070d",
        deploy_slot_fn=lambda slot, tag: (True, f"deployed {tag} -> {slot}"),
        health_probe_fn=lambda slot: (True, {"status": "healthy", "ready": True}),
        routed_probe_fn=lambda slot: (True, {"status": "healthy"}),
    )
    assert cut_ok["outcome"] == "CUTOVER_SUCCEEDED"
    assert bg.load_state().active_slot == "green"

    auto_rb = bg.execute_cutover(
        target_image_tag="sha-bad0001",
        deploy_slot_fn=lambda slot, tag: (True, f"deployed {tag} -> {slot}"),
        health_probe_fn=lambda slot: (True, {"status": "healthy", "ready": True}),
        routed_probe_fn=lambda slot: (False, {"error": "Post-cutover 502"}),
    )
    assert auto_rb["outcome"] == "ROLLED_BACK_AUTOMATICALLY"
    assert bg.load_state().active_slot == "green"

    # 9. Model promotion & verified rollback back to Champion v1.0.0
    val_idx = model.metadata["split_indices"]["val"]
    df_val = df_mod.iloc[val_idx].copy()
    df_val["vulnerability_tier"] = df_v2.iloc[val_idx]["vulnerability_tier"].values
    promo = promote_verified_candidate(
        model_id="village-preparedness-classifier",
        candidate_version="v1.1.0-candidate",
        explicit_human_approval=True,
        approved_by="b7_reviewer",
        registry_path=reg_copy,
        validation_df=df_val,
    )
    assert promo["new_champion_version"] == "v1.1.0-candidate"

    rb = rollback_to_verified_champion(
        model_id="village-preparedness-classifier",
        target_version="v1.0.0",
        reason="B7 rollback validation",
        author="b7_reviewer",
        registry_path=reg_copy,
        verify_health_fn=lambda c: (True, "Healthy verified champion"),
    )
    assert rb["outcome"] == "ROLLBACK_SUCCEEDED"
    assert LocalModelRegistry(reg_copy).data["models"]["village-preparedness-classifier"]["active_version"] == "v1.0.0"
