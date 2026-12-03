"""Tests for read-only Phase 3 Sprint 5 MLOps dashboard API endpoints and data layer."""

import json
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from api.main import app
from api.schemas.mlops import MlopsSummaryResponse
from src.monitoring.mlops_dashboard import (
    get_mlops_experiments_snapshot,
    get_mlops_summary_snapshot,
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_mlops_overview_endpoint(client: TestClient):
    """Overview endpoint returns Champion v1.0.0, staged candidate, live status, and provenance tags."""
    resp = client.get("/api/mlops/overview")
    assert resp.status_code == 200
    data = resp.json()

    assert data["champion"]["provenance"] == "REGISTRY"
    assert data["champion"]["version"] == "v1.0.0"
    assert data["champion"]["all_active_verified"] is True
    assert any(c["version"] == "v1.1.0-candidate" for c in data["candidates"])
    assert data["pipeline_status"]["auto_promotion_enabled"] is False
    assert data["quality_gates"]["overall_status"] == "PASS"
    assert data["drift_status"]["provenance"] == "SYNTHETIC"
    assert data["live_infrastructure"]["provenance"] == "LIVE"


def test_mlops_experiments_endpoint(client: TestClient):
    """Experiments endpoint returns grounded Sprint 2, 3, and 4 report payloads."""
    resp = client.get("/api/mlops/experiments")
    assert resp.status_code == 200
    data = resp.json()

    assert data["sprint2_drift"]["available"] is True
    assert len(data["sprint2_drift"]["data"]["scenarios"]) == 5

    assert data["sprint3_degradation"]["available"] is True
    assert len(data["sprint3_degradation"]["data"]["scenarios"]) == 6

    assert data["sprint4_retraining_trigger"]["available"] is True
    assert data["sprint4_retraining_trigger"]["data"]["signals_evaluated"] == 11

    assert data["sprint4_champion_challenger"]["available"] is True
    assert data["sprint4_candidate_gates"]["available"] is True
    assert data["sprint4_candidate_gates"]["data"]["overall_status"] == "PASS"


def test_mlops_registry_endpoint_read_only(client: TestClient):
    """Registry endpoint exposes both v1.0.0 production and v1.1.0-candidate with SHA256 validation."""
    resp = client.get("/api/mlops/registry")
    assert resp.status_code == 200
    data = resp.json()

    assert data["available"] is True
    assert data["provenance"] == "REGISTRY"
    assert data["all_active_verified"] is True

    cls_model = next(m for m in data["models"] if m["model_identifier"] == "village-preparedness-classifier")
    assert cls_model["active_version"] == "v1.0.0"
    versions = {v["version"]: v for v in cls_model["versions"]}
    assert "v1.0.0" in versions
    assert "v1.1.0-candidate" in versions
    assert versions["v1.0.0"]["artifact_validation_status"] == "ALL_VALID"
    assert versions["v1.1.0-candidate"]["artifact_validation_status"] == "ALL_VALID"
    assert versions["v1.1.0-candidate"]["status"] == "candidate"

    # Confirm no mutation methods are exposed on /api/mlops/*
    assert client.post("/api/mlops/registry", json={}).status_code in (404, 405)


def test_mlops_infrastructure_reflects_live_prometheus(client: TestClient):
    """Infrastructure endpoint returns live in-process Prometheus counters updated by inference."""
    pred_resp = client.post("/api/models/predict", json={"area_id": "Tallur"})
    assert pred_resp.status_code == 200

    resp = client.get("/api/mlops/infrastructure")
    assert resp.status_code == 200
    data = resp.json()
    assert data["provenance"] == "LIVE"
    assert data["api_health"]["model_loaded"] is True
    assert data["prometheus"]["has_live_http_traffic"] is True
    assert data["prometheus"]["has_live_inference_traffic"] is True
    assert data["prometheus"]["inference"]["success_count"] >= 1


def test_missing_report_files_handled_gracefully(tmp_path: Path):
    """Missing allowlisted report files return explicit unavailable state without raising."""
    missing_paths = {
        "sprint2_drift": tmp_path / "missing_s2.json",
        "sprint3_degradation": tmp_path / "missing_s3.json",
        "sprint4_trigger": tmp_path / "missing_s4_trig.json",
        "sprint4_comparison": tmp_path / "missing_s4_comp.json",
        "sprint4_gates": tmp_path / "missing_s4_gates.json",
    }
    snap = get_mlops_experiments_snapshot(report_paths=missing_paths)
    for key in (
        "sprint2_drift",
        "sprint3_degradation",
        "sprint4_retraining_trigger",
        "sprint4_champion_challenger",
        "sprint4_candidate_gates",
    ):
        assert snap[key]["available"] is False
        assert snap[key]["status"] == "UNAVAILABLE"
        assert snap[key]["data"] is None


def test_mlops_summary_endpoint_schema_and_provenance(client: TestClient):
    """GET /api/mlops/summary extracts Sprint 2 drift, Stage 1 baselines, and separates provenance."""
    resp = client.get("/api/mlops/summary")
    assert resp.status_code == 200
    data = resp.json()
    validated = MlopsSummaryResponse(**data)

    assert validated.status == "healthy"
    assert validated.api_health["provenance"] == "LIVE"
    assert validated.champion["provenance"] == "REGISTRY"
    assert validated.champion["version"] == "v1.0.0"

    # Live vs unavailable separation
    assert validated.live_monitoring["provenance"] == "LIVE"
    assert validated.live_monitoring["live_drift"]["provenance"] == "UNAVAILABLE"
    assert validated.live_monitoring["live_drift"]["available"] is False
    assert validated.live_monitoring["live_drift"]["status"] == "UNAVAILABLE_NOT_IMPLEMENTED"

    # Correct Sprint 2 synthetic drift extraction (no broken experiments['drift_simulation'] lookup)
    synth = validated.synthetic_drift_simulation
    assert synth.available is True
    assert synth.provenance == "SYNTHETIC"
    assert synth.is_synthetic is True
    assert synth.status == "AVAILABLE"
    assert synth.scenarios_count == 5
    assert synth.dataset_drift_alert_count == 3
    assert synth.drifted_scenarios == [
        "sudden_covariate_drift",
        "gradual_covariate_drift",
        "synthetic_cyclone_impact_shift",
    ]
    assert synth.prometheus_report_loaded is True
    for sc in synth.scenarios:
        dumped = sc.model_dump()
        assert dumped["provenance"] == "SYNTHETIC"
        assert dumped["is_synthetic"] is True
        assert "feature_level_drift" not in dumped

    # Stage 1 baseline reference artifacts
    base = validated.baseline_reference
    assert base.available is True
    assert base.provenance == "BASELINE_REFERENCE"
    assert base.status == "AVAILABLE"
    assert base.artifacts["classifier"].reference_sample_count == 1315
    assert base.artifacts["classifier"].feature_count == 26
    assert base.artifacts["kmeans"].reference_sample_count == 622
    assert base.artifacts["kmeans"].feature_count == 4

    # Unavailable live capabilities honestly declared
    assert validated.unavailable_capabilities["provenance"] == "UNAVAILABLE"
    for cap in ("live_feature_drift", "live_prediction_drift", "ground_truth_label_feedback"):
        assert validated.unavailable_capabilities[cap]["available"] is False
        assert validated.unavailable_capabilities[cap]["status"] == "UNAVAILABLE_NOT_IMPLEMENTED"

    # Read-only guarantee and no host home directory leaks
    assert client.post("/api/mlops/summary", json={}).status_code in (404, 405)
    assert "/home/" not in json.dumps(data)


def test_mlops_summary_handles_missing_and_malformed_sources(tmp_path: Path):
    """Missing or malformed Sprint 2 reports, baselines, and registry fail transparently without fabrication."""
    health = {
        "status": "degraded",
        "dataset_loaded": False,
        "total_units": 0,
        "model_loaded": False,
        "model_artifact_name": None,
        "model_artifact_version": None,
        "feature_count": 26,
    }
    corrupt_s2 = tmp_path / "corrupt_drift.json"
    corrupt_s2.write_text("{malformed json", encoding="utf-8")
    corrupt_base = tmp_path / "corrupt_baseline.json"
    corrupt_base.write_text(json.dumps({"unexpected": "schema"}), encoding="utf-8")

    snap = get_mlops_summary_snapshot(
        api_health=health,
        registry_path=tmp_path / "missing_registry.json",
        report_paths={"sprint2_drift": corrupt_s2},
        baseline_paths={
            "classifier": corrupt_base,
            "kmeans": tmp_path / "missing_kmeans_baseline.json",
        },
    )
    validated = MlopsSummaryResponse(**snap)
    assert validated.status == "degraded"
    assert validated.champion["provenance"] == "UNAVAILABLE"
    assert validated.synthetic_drift_simulation.available is False
    assert validated.synthetic_drift_simulation.status == "UNAVAILABLE"
    assert validated.synthetic_drift_simulation.reason is not None
    assert validated.baseline_reference.available is False
    assert validated.baseline_reference.status == "UNAVAILABLE"
    assert validated.baseline_reference.artifacts["classifier"].status == "INVALID"
    assert validated.baseline_reference.artifacts["kmeans"].status == "UNAVAILABLE"


def test_mlops_summary_rejects_non_synthetic_and_bad_schema_drift_report(tmp_path: Path):
    """Malformed scenario structure or is_synthetic=false must return explicit INVALID status."""
    health = {"status": "healthy", "dataset_loaded": True, "total_units": 1879, "model_loaded": True}
    bad_schema_report = tmp_path / "bad_drift.json"
    bad_schema_report.write_text(
        json.dumps(
            {
                "experiment_metadata": {"is_synthetic": False},
                "scenarios": [],
            }
        ),
        encoding="utf-8",
    )

    snap = get_mlops_summary_snapshot(
        api_health=health,
        report_paths={"sprint2_drift": bad_schema_report},
    )
    assert snap["synthetic_drift_simulation"]["available"] is False
    assert snap["synthetic_drift_simulation"]["status"] == "INVALID"
    assert "is_synthetic=false" in snap["synthetic_drift_simulation"]["reason"]


def test_stage_b_run_list_and_retrieve_synthetic_drift_experiments(
    client: TestClient, tmp_path: Path, monkeypatch
):
    """Stage B endpoints execute controlled synthetic experiments with RBAC and explicit data-quality separation."""
    monkeypatch.setenv("MONITORING_REPORTS_DIR", str(tmp_path))
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "stage-b-test-admin-token")
    auth_headers = {"Authorization": "Bearer stage-b-test-admin-token"}

    initial_list = client.get("/api/mlops/drift/experiments")
    assert initial_list.status_code == 200
    initial_payload = initial_list.json()
    assert initial_payload["provenance"] == "SYNTHETIC_INDUCED"
    assert initial_payload["is_synthetic"] is True
    assert initial_payload["total_stored"] == 0
    assert len(initial_payload["supported_scenarios"]) == 5

    baseline_resp = client.post(
        "/api/mlops/drift/experiments",
        json={"scenario_name": "baseline_no_drift", "sample_size": 300, "random_seed": 42},
        headers=auth_headers,
    )
    assert baseline_resp.status_code == 201
    baseline_data = baseline_resp.json()
    assert baseline_data["provenance"] == "SYNTHETIC_INDUCED"
    assert baseline_data["is_synthetic"] is True
    assert baseline_data["evaluation_status"] == "EVALUATED"
    assert baseline_data["dataset_drift_detected"] is False
    assert baseline_data["schema_valid"] is True
    assert baseline_data["data_quality_status"] == "PASS"
    assert baseline_data["data_quality_degradation_detected"] is False
    assert baseline_data["baseline_identifier"] == "village-preparedness-classifier:v1.0.0"

    drift_resp = client.post(
        "/api/mlops/drift/experiments",
        json={"scenario_name": "sudden_covariate_drift", "sample_size": 300, "random_seed": 42},
        headers=auth_headers,
    )
    assert drift_resp.status_code == 201
    drift_data = drift_resp.json()
    assert drift_data["evaluation_status"] == "EVALUATED"
    assert drift_data["dataset_drift_detected"] is True
    assert drift_data["drifted_feature_count"] >= 10

    missing_resp = client.post(
        "/api/mlops/drift/experiments",
        json={"scenario_name": "missingness_data_quality_degradation", "sample_size": 250, "random_seed": 42},
        headers=auth_headers,
    )
    assert missing_resp.status_code == 201
    missing_data = missing_resp.json()
    assert missing_data["evaluation_status"] == "EVALUATED"
    assert missing_data["dataset_drift_detected"] is False
    assert missing_data["schema_validation"]["is_valid"] is False
    assert missing_data["schema_valid"] is False
    assert missing_data["data_quality_status"] == "DEGRADED"
    assert missing_data["data_quality_degradation_detected"] is True

    small_resp = client.post(
        "/api/mlops/drift/experiments",
        json={"scenario_name": "sudden_covariate_drift", "sample_size": 10, "random_seed": 42},
        headers=auth_headers,
    )
    assert small_resp.status_code == 201
    assert small_resp.json()["evaluation_status"] == "INSUFFICIENT_SAMPLES"
    assert small_resp.json()["dataset_drift_detected"] is False

    list_resp = client.get("/api/mlops/drift/experiments")
    assert list_resp.status_code == 200
    listed_items = list_resp.json()["experiments"]
    assert list_resp.json()["total_stored"] == 4
    by_id = {item["experiment_id"]: item for item in listed_items}
    assert by_id[missing_data["experiment_id"]]["schema_valid"] is False
    assert by_id[missing_data["experiment_id"]]["data_quality_status"] == "DEGRADED"
    assert by_id[missing_data["experiment_id"]]["data_quality_degradation_detected"] is True
    assert by_id[missing_data["experiment_id"]]["dataset_drift_detected"] is False
    assert by_id[baseline_data["experiment_id"]]["schema_valid"] is True
    assert by_id[baseline_data["experiment_id"]]["data_quality_status"] == "PASS"

    fetch_resp = client.get(f"/api/mlops/drift/experiments/{drift_data['experiment_id']}")
    assert fetch_resp.status_code == 200
    assert fetch_resp.json() == drift_data

    # Confirm live MLOps summary and model registry remain completely unaffected
    summary_resp = client.get("/api/mlops/summary")
    assert summary_resp.status_code == 200
    summary_data = summary_resp.json()
    assert summary_data["live_monitoring"]["live_drift"]["status"] == "UNAVAILABLE_NOT_IMPLEMENTED"
    assert summary_data["champion"]["all_active_verified"] is True


def test_stage_b_drift_experiment_trigger_requires_mlops_rbac(
    client: TestClient, tmp_path: Path, monkeypatch
):
    """POST /api/mlops/drift/experiments enforces fail-closed RBAC matching SLM admin endpoints."""
    monkeypatch.setenv("MONITORING_REPORTS_DIR", str(tmp_path))
    monkeypatch.delenv("MLOPS_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("MLOPS_OPERATOR_TOKEN", raising=False)
    monkeypatch.delenv("CYCLONE_RBAC_TOKENS", raising=False)
    monkeypatch.delenv("API_VIEWER_TOKEN", raising=False)

    payload = {"scenario_name": "baseline_no_drift", "sample_size": 100, "random_seed": 42}

    # Unconfigured tokens -> 403 fail-closed
    r_unconfigured = client.post("/api/mlops/drift/experiments", json=payload)
    assert r_unconfigured.status_code == 403

    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "admin-secret-token")
    monkeypatch.setenv("MLOPS_OPERATOR_TOKEN", "operator-secret-token")
    monkeypatch.setenv("API_VIEWER_TOKEN", "viewer-secret-token")

    # Missing header -> 401
    assert client.post("/api/mlops/drift/experiments", json=payload).status_code == 401
    # Invalid header -> 401
    assert (
        client.post(
            "/api/mlops/drift/experiments",
            json=payload,
            headers={"X-Admin-Token": "wrong-token"},
        ).status_code
        == 401
    )
    # Insufficient privilege (viewer) -> 403
    assert (
        client.post(
            "/api/mlops/drift/experiments",
            json=payload,
            headers={"Authorization": "Bearer viewer-secret-token"},
        ).status_code
        == 403
    )

    # Operator via X-Admin-Token and Admin via Bearer -> 201
    r_op = client.post(
        "/api/mlops/drift/experiments",
        json=payload,
        headers={"X-Admin-Token": "operator-secret-token"},
    )
    assert r_op.status_code == 201
    r_admin = client.post(
        "/api/mlops/drift/experiments",
        json=payload,
        headers={"Authorization": "Bearer admin-secret-token"},
    )
    assert r_admin.status_code == 201

    # Read-only GET endpoints stay accessible without token
    monkeypatch.delenv("MLOPS_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("MLOPS_OPERATOR_TOKEN", raising=False)
    assert client.get("/api/mlops/drift/experiments").status_code == 200
    assert client.get(f"/api/mlops/drift/experiments/{r_admin.json()['experiment_id']}").status_code == 200


def test_stage_b_drift_experiment_api_validation_and_error_handling(
    client: TestClient, tmp_path: Path, monkeypatch
):
    """API rejects invalid payloads/IDs cleanly without leaking host filesystem paths."""
    monkeypatch.setenv("MONITORING_REPORTS_DIR", str(tmp_path))
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "stage-b-test-admin-token")
    auth_headers = {"Authorization": "Bearer stage-b-test-admin-token"}

    for bad_payload in (
        {"scenario_name": "unsupported_scenario", "sample_size": 200},
        {"scenario_name": "baseline_no_drift", "sample_size": 0},
        {"scenario_name": "baseline_no_drift", "sample_size": 5001},
        {"scenario_name": "baseline_no_drift", "sample_size": True},
        {"scenario_name": "baseline_no_drift", "sample_size": 100, "unexpected_field": 1},
    ):
        resp = client.post("/api/mlops/drift/experiments", json=bad_payload, headers=auth_headers)
        assert resp.status_code == 422
        assert "/home/" not in resp.text

    missing_exp = client.get("/api/mlops/drift/experiments/exp_synth_0000000000000000")
    assert missing_exp.status_code == 404
    assert "/home/" not in missing_exp.text

    for bad_id in ("bad_id", "exp_synth_short", "exp_synth_zzzzzzzzzzzz"):
        bad_resp = client.get(f"/api/mlops/drift/experiments/{bad_id}")
        assert bad_resp.status_code == 400
        assert "/home/" not in bad_resp.text


def test_stage_b_drift_experiment_returns_503_when_baseline_missing_or_invalid(
    client: TestClient, tmp_path: Path, monkeypatch
):
    """Missing or corrupt Stage 1 baseline returns sanitized HTTP 503 with zero silent fallback."""
    monkeypatch.setenv("MONITORING_REPORTS_DIR", str(tmp_path))
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "stage-b-test-admin-token")
    auth_headers = {"Authorization": "Bearer stage-b-test-admin-token"}

    missing_baseline = tmp_path / "does_not_exist.json"
    monkeypatch.setattr("src.monitoring.synthetic_drift.DEFAULT_CLASSIFIER_BASELINE_PATH", missing_baseline)

    resp_missing = client.post(
        "/api/mlops/drift/experiments",
        json={"scenario_name": "baseline_no_drift", "sample_size": 100, "random_seed": 42},
        headers=auth_headers,
    )
    assert resp_missing.status_code == 503
    assert "baseline" in resp_missing.json()["detail"].lower()
    assert "/home/" not in resp_missing.text
    assert "cyclone-drift-dev" not in resp_missing.text

    corrupt_baseline = tmp_path / "corrupt_baseline.json"
    corrupt_baseline.write_text(json.dumps({"model_name": "wrong", "features": {}}), encoding="utf-8")
    monkeypatch.setattr("src.monitoring.synthetic_drift.DEFAULT_CLASSIFIER_BASELINE_PATH", corrupt_baseline)

    resp_corrupt = client.post(
        "/api/mlops/drift/experiments",
        json={"scenario_name": "baseline_no_drift", "sample_size": 100, "random_seed": 42},
        headers=auth_headers,
    )
    assert resp_corrupt.status_code == 503
    assert "/home/" not in resp_corrupt.text
    assert "cyclone-drift-dev" not in resp_corrupt.text


def test_stage_b_store_corruption_api_resilience_and_path_sanitization(
    client: TestClient, tmp_path: Path, monkeypatch
):
    """Corrupted stored reports do not crash listing and return sanitized HTTP 500 on detail lookup."""
    monkeypatch.setenv("MONITORING_REPORTS_DIR", str(tmp_path))
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "stage-b-test-admin-token")

    created = client.post(
        "/api/mlops/drift/experiments",
        json={"scenario_name": "baseline_no_drift", "sample_size": 100, "random_seed": 42},
        headers={"Authorization": "Bearer stage-b-test-admin-token"},
    )
    assert created.status_code == 201
    valid_id = created.json()["experiment_id"]

    exp_dir = tmp_path / "synthetic_drift_experiments"
    corrupt_json_id = "exp_synth_deadbeefdeadbeef"
    (exp_dir / f"{corrupt_json_id}.json").write_text("{malformed-json", encoding="utf-8")
    bad_schema_id = "exp_synth_cafebabecafebabe"
    (exp_dir / f"{bad_schema_id}.json").write_text(
        json.dumps({"experiment_id": bad_schema_id, "unexpected": True}),
        encoding="utf-8",
    )

    list_resp = client.get("/api/mlops/drift/experiments")
    assert list_resp.status_code == 200
    assert [item["experiment_id"] for item in list_resp.json()["experiments"]] == [valid_id]

    for bad_id in (corrupt_json_id, bad_schema_id):
        err_resp = client.get(f"/api/mlops/drift/experiments/{bad_id}")
        assert err_resp.status_code == 500
        assert "/home/" not in err_resp.text
        assert "cyclone-drift-dev" not in err_resp.text


def test_stage_c_api_endpoints_update_prometheus_metrics_end_to_end(
    client: TestClient, tmp_path: Path, monkeypatch
):
    """Stage B API runs and failures update Stage C synthetic Prometheus metrics and clear stale drift gauges."""
    monkeypatch.setenv("MONITORING_REPORTS_DIR", str(tmp_path))
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "stage-c-test-admin-token")
    headers = {"Authorization": "Bearer stage-c-test-admin-token"}

    # 1. Baseline no-drift run -> drift_detected=0, dq_degraded=0
    r_base = client.post(
        "/api/mlops/drift/experiments",
        json={"scenario_name": "baseline_no_drift", "sample_size": 200, "random_seed": 42},
        headers=headers,
    )
    assert r_base.status_code == 201

    # 2. Missingness scenario -> drift_detected=0, dq_degraded=1
    r_miss = client.post(
        "/api/mlops/drift/experiments",
        json={"scenario_name": "missingness_data_quality_degradation", "sample_size": 250, "random_seed": 42},
        headers=headers,
    )
    assert r_miss.status_code == 201

    # 3. Genuine drift scenario -> drift_detected=1, dq_degraded=0
    r_drift = client.post(
        "/api/mlops/drift/experiments",
        json={"scenario_name": "sudden_covariate_drift", "sample_size": 250, "random_seed": 42},
        headers=headers,
    )
    assert r_drift.status_code == 201

    metrics_after_runs = client.get("/metrics").text
    assert (
        'cyclone_synthetic_drift_experiment_runs_total{evaluation_status="EVALUATED",'
        'provenance="synthetic_induced",scenario="sudden_covariate_drift"}'
    ) in metrics_after_runs
    assert (
        'cyclone_synthetic_drift_detected{provenance="synthetic_induced",'
        'scenario="baseline_no_drift"} 0.0'
    ) in metrics_after_runs
    assert (
        'cyclone_synthetic_data_quality_degraded{provenance="synthetic_induced",'
        'scenario="missingness_data_quality_degradation"} 1.0'
    ) in metrics_after_runs
    assert (
        'cyclone_synthetic_drift_detected{provenance="synthetic_induced",'
        'scenario="missingness_data_quality_degradation"} 0.0'
    ) in metrics_after_runs
    assert (
        'cyclone_synthetic_drift_detected{provenance="synthetic_induced",'
        'scenario="sudden_covariate_drift"} 1.0'
    ) in metrics_after_runs
    assert (
        'cyclone_synthetic_drifted_features{provenance="synthetic_induced",'
        'scenario="sudden_covariate_drift"}'
    ) in metrics_after_runs
    assert "cyclone_dataset_drift_detected{" not in metrics_after_runs

    # 4. Subsequent execution failure on sudden_covariate_drift must clear stale drift=1 gauge and increment failure counter
    missing_baseline = tmp_path / "missing_baseline.json"
    monkeypatch.setattr("src.monitoring.synthetic_drift.DEFAULT_CLASSIFIER_BASELINE_PATH", missing_baseline)
    r_fail = client.post(
        "/api/mlops/drift/experiments",
        json={"scenario_name": "sudden_covariate_drift", "sample_size": 250, "random_seed": 42},
        headers=headers,
    )
    assert r_fail.status_code == 503

    metrics_after_fail = client.get("/metrics").text
    assert (
        'cyclone_synthetic_drift_experiment_failures_total{provenance="synthetic_induced",'
        'reason="dependency_unavailable",scenario="sudden_covariate_drift"}'
    ) in metrics_after_fail
    assert (
        'cyclone_synthetic_drift_detected{provenance="synthetic_induced",'
        'scenario="sudden_covariate_drift"}'
    ) not in metrics_after_fail
    assert (
        'cyclone_synthetic_drift_share_ratio{provenance="synthetic_induced",'
        'scenario="sudden_covariate_drift"}'
    ) not in metrics_after_fail
