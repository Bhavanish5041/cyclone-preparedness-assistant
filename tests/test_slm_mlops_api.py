"""API Integration Tests for SLM (Qwen 2.5 0.5B) MLOps Endpoints."""

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from api.main import app
from src.monitoring.slm_runner_service import (
    SlmEvaluationManager,
    compare_evaluation_runs,
    get_latest_evaluation_envelope,
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _write_fake_run(root: Path, run_id: str, prompt_hash: str, pass_rate: float, tool_acc: float):
    rdir = root / "runs" / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    payload = {
        "provenance": "EXPERIMENT",
        "run_id": run_id,
        "timestamp_utc": "2026-11-28T00:00:00+00:00",
        "status": "COMPLETED",
        "completed": True,
        "benchmark_version": "v1.0.0",
        "version_bundle": {
            "model_name": "qwen2.5:0.5b-instruct",
            "model_digest": "a8b0c5157701",
            "model_digest_short": "a8b0c5157701",
            "quantization": "Q4_K_M",
            "prompt_version": "1.0.0",
            "prompt_bundle_hash": prompt_hash,
            "prompt_bundle_short": prompt_hash[:12],
            "benchmark_version": "v1.0.0",
            "benchmark_sha256": "bench123",
        },
        "aggregate_metrics": {
            "total_cases": 15,
            "completed_cases": 15,
            "completion_rate": 1.0,
            "overall_pass_rate": pass_rate,
            "intent_accuracy": tool_acc,
            "tool_selection_accuracy": tool_acc,
            "argument_extraction_accuracy": 0.9,
            "disambiguation_accuracy": 1.0,
            "json_validity_rate": 0.9333,
            "ahp_preservation_rate": 1.0,
            "refusal_recall": 1.0,
            "fallback_rate": 0.0667,
            "mean_latency_ms": 420.0,
            "median_latency_ms": 390.0,
        },
        "wandb_sync": {
            "status": "offline_saved",
            "project": "cyclone-intel-slm-evaluation",
            "run_id": f"wb_{run_id}",
        },
        "case_results": [],
    }
    (rdir / "evaluation_report.json").write_text(json.dumps(payload), encoding="utf-8")
    (root / "latest_evaluation.json").write_text(json.dumps(payload), encoding="utf-8")


def test_slm_health_and_metrics_endpoints(client: TestClient):
    """Health & metrics endpoints return LIVE provenance and structured SLM telemetry."""
    with patch("api.routers.slm.check_slm_health_async") as mock_h:
        mock_h.return_value = {
            "provenance": "LIVE",
            "checked_at_utc": "2026-11-28T00:00:00Z",
            "status": "UNAVAILABLE",
            "provider": "ollama",
            "base_url": "http://127.0.0.1:11434",
            "ollama_reachable": False,
            "runtime_version": None,
            "configured_model": "qwen2.5:0.5b-instruct",
            "model_installed": False,
            "error": "Ollama unreachable",
        }
        r_h = client.get("/api/mlops/slm/health?refresh=true")
        assert r_h.status_code == 200
        assert r_h.json()["status"] == "UNAVAILABLE"
        assert r_h.json()["provenance"] == "LIVE"

    r_m = client.get("/api/mlops/slm/metrics")
    assert r_m.status_code == 200
    mdata = r_m.json()
    assert mdata["provenance"] == "LIVE"
    assert "slm_inference" in mdata["telemetry"]
    assert mdata["drift"]["auto_mutation_permitted"] is False


def test_slm_overview_and_missing_evaluation_unavailable(tmp_path: Path):
    """Missing evaluation directory yields UNAVAILABLE envelope rather than fake metrics."""
    env = get_latest_evaluation_envelope(reports_root=tmp_path)
    assert env["available"] is False
    assert env["status"] == "UNAVAILABLE"
    assert env["data"] is None


def test_slm_compare_and_path_traversal_guard(client: TestClient, tmp_path: Path):
    """Comparison computes exact deltas and rejects unsafe run_id paths cleanly."""
    _write_fake_run(tmp_path, "run_001", "hash_aaa_111111", pass_rate=0.80, tool_acc=0.85)
    _write_fake_run(tmp_path, "run_002", "hash_bbb_222222", pass_rate=0.93, tool_acc=0.92)

    comp = compare_evaluation_runs("run_001", "run_002", reports_root=tmp_path)
    assert comp["version_changes"]["prompt_changed"] is True
    assert comp["deltas_b_minus_a"]["tool_selection_accuracy"] == 0.07

    r_bad = client.get("/api/mlops/slm/evaluations/..%2F..%2Fetc")
    assert r_bad.status_code in (400, 404)


def test_slm_overview_endpoint_returns_complete_envelope(client: TestClient):
    """Overview endpoint returns structured sections with explicit LIVE/EXPERIMENT/W&B provenance."""
    with patch("src.monitoring.slm_runner_service.check_slm_health_async") as mock_h:
        mock_h.return_value = {
            "provenance": "LIVE",
            "checked_at_utc": "2026-11-28T00:00:00Z",
            "status": "AVAILABLE",
            "provider": "ollama",
            "base_url": "http://127.0.0.1:11434",
            "ollama_reachable": True,
            "runtime_version": "0.40.2",
            "configured_model": "qwen2.5:0.5b-instruct",
            "model_installed": True,
            "model_digest": "a8b0c5157701",
            "model_digest_short": "a8b0c5157701",
            "quantization": "Q4_K_M",
        }
        r = client.get("/api/mlops/slm/overview")
        assert r.status_code == 200
        d = r.json()
        assert d["health"]["provenance"] == "LIVE"
        assert d["latest_evaluation"]["provenance"] == "EXPERIMENT"
        assert d["wandb"]["provenance"] == "W&B"
        assert "scientific_invariants" in d["governance"]


def test_slm_evaluation_async_manager_prevents_duplicate_runs(tmp_path: Path):
    """Single-flight runner starts background job, blocks duplicates, and updates progress to completion."""
    mgr = SlmEvaluationManager()

    async def _fake_eval(**kwargs):
        cb = kwargs.get("progress_callback")
        if cb:
            cb(1, 15, "SLM-001")
        await asyncio.sleep(0.05)
        if cb:
            cb(15, 15, "SLM-015")
        return {"run_id": "slm_eval_test_job", "completed": True, "status": "COMPLETED"}

    async def _run():
        with patch("src.monitoring.slm_runner_service.run_slm_evaluation_async", side_effect=_fake_eval):
            j1 = mgr.start_evaluation(preset="quick_15", wandb_mode="disabled", reports_root=tmp_path)
            assert j1["running"] is True
            assert j1["total_cases"] == 15

            with pytest.raises(RuntimeError, match="already running"):
                mgr.start_evaluation(preset="quick_15", wandb_mode="disabled", reports_root=tmp_path)

            await asyncio.sleep(0.12)
            st = mgr.get_status(j1["job_id"])
            assert st["running"] is False
            assert st["status"] == "COMPLETED"
            assert st["result_run_id"] == "slm_eval_test_job"

    asyncio.run(_run())


def test_slm_evaluation_trigger_requires_admin_token(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """POST /api/mlops/slm/evaluations/run fails closed when unconfigured or unauthorized."""
    monkeypatch.delenv("MLOPS_ADMIN_TOKEN", raising=False)
    r_unconfigured = client.post(
        "/api/mlops/slm/evaluations/run",
        json={"preset": "quick_15", "wandb_mode": "disabled"},
    )
    assert r_unconfigured.status_code == 403

    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "unit-test-admin-secret")
    r_missing = client.post(
        "/api/mlops/slm/evaluations/run",
        json={"preset": "quick_15", "wandb_mode": "disabled"},
    )
    assert r_missing.status_code == 401

    r_wrong = client.post(
        "/api/mlops/slm/evaluations/run",
        json={"preset": "quick_15", "wandb_mode": "disabled"},
        headers={"X-Admin-Token": "wrong-token"},
    )
    assert r_wrong.status_code == 401

    class _FakeMgr:
        def start_evaluation(self, preset, wandb_mode, service=None):
            return {
                "job_id": "slm_job_auth_ok",
                "status": "RUNNING",
                "running": True,
                "preset": preset,
                "wandb_mode": wandb_mode,
                "total_cases": 15,
                "completed_cases": 0,
            }

    with patch("api.routers.slm.get_slm_evaluation_manager", return_value=_FakeMgr()):
        r_ok = client.post(
            "/api/mlops/slm/evaluations/run",
            json={"preset": "quick_15", "wandb_mode": "disabled"},
            headers={"Authorization": "Bearer unit-test-admin-secret"},
        )
        assert r_ok.status_code == 202
        assert r_ok.json()["job_id"] == "slm_job_auth_ok"
