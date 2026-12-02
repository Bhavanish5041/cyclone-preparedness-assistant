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
