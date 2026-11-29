"""Tests for read-only Phase 3 Sprint 5 MLOps dashboard API endpoints and data layer."""

from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from api.main import app
from src.monitoring.mlops_dashboard import get_mlops_experiments_snapshot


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
