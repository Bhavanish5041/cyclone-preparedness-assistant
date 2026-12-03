"""Tests for read-only Phase 3 Sprint 5 MLOps dashboard API endpoints and data layer."""

import json
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from api.main import app
from src.models.registry.local_registry import compute_file_sha256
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


def test_mlops_registry_endpoint_read_only(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Registry endpoint exposes v1.0.0 production and v1.1.0-candidate with real SHA256 validation."""
    def _write_synthetic_artifacts(version_dir: Path, payload_prefix: str) -> list[dict]:
        version_dir.mkdir(parents=True, exist_ok=True)
        specs = [
            ("logistic_regression_tier.joblib", f"{payload_prefix}-model-bytes\n".encode("utf-8")),
            ("label_encoder.joblib", f"{payload_prefix}-encoder-bytes\n".encode("utf-8")),
            ("logistic_regression_metadata.json", json.dumps({"version": payload_prefix}).encode("utf-8")),
        ]
        entries = []
        for filename, content in specs:
            artifact_path = version_dir / filename
            artifact_path.write_bytes(content)
            entries.append(
                {
                    "path": str(artifact_path),
                    "sha256": compute_file_sha256(artifact_path),
                    "size_bytes": artifact_path.stat().st_size,
                }
            )
        return entries

    tmp_registry_path = tmp_path / "model_registry.json"
    registry_manifest = {
        "registry_version": "1.0.0",
        "updated_at_utc": "2026-12-03T00:00:00+00:00",
        "models": {
            "village-preparedness-classifier": {
                "model_identifier": "village-preparedness-classifier",
                "model_family": "scikit-learn",
                "purpose": "Synthetic test registry manifest for read-only MLOps registry API test.",
                "active_version": "v1.0.0",
                "versions": {
                    "v1.0.0": {
                        "version": "v1.0.0",
                        "status": "production",
                        "framework": "scikit-learn 1.5+",
                        "quality_gate_status": "PASS",
                        "artifact_files": _write_synthetic_artifacts(tmp_path / "prod", "v1.0.0"),
                        "evaluation_metrics": {"test_accuracy": 0.9433},
                    },
                    "v1.1.0-candidate": {
                        "version": "v1.1.0-candidate",
                        "status": "candidate",
                        "framework": "scikit-learn 1.5+",
                        "quality_gate_status": "PASS",
                        "artifact_files": _write_synthetic_artifacts(tmp_path / "cand", "v1.1.0-candidate"),
                        "evaluation_metrics": {"test_accuracy": 0.9043},
                    },
                },
            }
        },
    }
    tmp_registry_path.write_text(json.dumps(registry_manifest, indent=2), encoding="utf-8")
    monkeypatch.setattr("src.monitoring.mlops_dashboard.DEFAULT_REGISTRY_PATH", tmp_registry_path)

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
    assert len(versions["v1.1.0-candidate"]["artifact_checks"]) == 3
    assert all(c["status"] == "VALID" for c in versions["v1.1.0-candidate"]["artifact_checks"])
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
