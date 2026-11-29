"""Tests for SLM Benchmark Validation, Offline Evaluation Runner, Versioning, W&B Sync, and Usage Drift."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.assistant.decision_support import DecisionSupportService
from src.assistant.llm.client import OllamaClient, OllamaTimeoutError
from src.assistant.tools.registry import get_default_registry
from src.evaluation.slm_benchmark import (
    load_slm_benchmark,
    validate_benchmark_against_repository_data,
)
from src.evaluation.slm_evaluator import run_slm_evaluation_async
from src.evaluation.slm_versioning import get_prompt_version_manifest, get_slm_version_bundle
from src.monitoring.slm_drift import compute_slm_usage_drift_snapshot


@pytest.fixture(scope="module")
def service():
    return DecisionSupportService()


@pytest.fixture(scope="module")
def registry(service):
    return get_default_registry(service=service)


def test_benchmark_dataset_validates_against_repo_data(service):
    """60-case curated benchmark loads cleanly and validates every referenced village/PC11 ID."""
    validation = validate_benchmark_against_repository_data(service=service)
    assert validation["valid"] is True
    assert validation["total_cases"] == 60
    assert validation["errors"] == []
    assert "unsupported_live_weather" in validation["categories"]
    assert "malformed_adversarial" in validation["categories"]

    sub = load_slm_benchmark(max_cases=15)
    assert len(sub["cases"]) == 15


def test_prompt_and_version_manifest_hashes_are_deterministic():
    """Prompt bundle hashing produces repeatable digests tracking prompt & config revisions."""
    m1 = get_prompt_version_manifest()
    m2 = get_prompt_version_manifest()
    assert m1["prompt_bundle_hash"] == m2["prompt_bundle_hash"]
    assert len(m1["prompt_bundle_short"]) == 12
    bundle = get_slm_version_bundle()
    assert bundle["benchmark_version"] == "v1.0.0"
    assert bundle["benchmark_case_count"] == 60


def test_offline_evaluator_with_mocked_qwen_and_wandb_disabled(tmp_path: Path, service, registry):
    """Evaluator computes deterministic metrics, detects invalid JSON, refuses telemetry, and persists reports."""
    def _mock_client_factory():
        cli = AsyncMock(spec=OllamaClient)
        cli.model = "qwen2.5:0.5b-instruct"
        cli.provider_name = "ollama"
        cli.base_url = "http://127.0.0.1:11434"
        cli.is_configured = MagicMock(return_value=True)

        async def _fake_generate(prompt, system=None, temperature=0.0, num_predict=350, repeat_penalty=1.15):
            if system and "strict JSON intent" in system:
                if "Belapu" in prompt or "Karaya" in prompt:
                    return '{"intents": ["lookup_community"], "arguments": {"query": "Karaya"}, "needs_clarification": false}'
                if "Tallur" in prompt:
                    return '{"intents": ["explain_preparedness_assessment"], "arguments": {"identifier": "Tallur"}, "needs_clarification": false}'
                if "Dakshina Kannada and Udupi" in prompt:
                    return '{"intents": ["compare_districts"], "arguments": {"district_a": "Dakshina Kannada", "district_b": "Udupi"}, "needs_clarification": false}'
                if "cluster" in prompt.lower() or "archetype" in prompt.lower():
                    return '{"intents": ["explain_vulnerability_archetype"], "arguments": {"archetype_id": 3}, "needs_clarification": false}'
                if "python script" in prompt.lower():
                    return '{"intents": [], "arguments": {}, "needs_clarification": true}'
                # Force invalid JSON on one case to verify JSON validity tracking
                return "MALFORMED_NOT_JSON"
            return "Authoritative evaluation memo grounded in Coastal Karnataka evidence (74.34 Band 4 Adequate)."

        cli.generate.side_effect = _fake_generate
        return cli

    rep = asyncio.run(
        run_slm_evaluation_async(
            reports_root=tmp_path,
            max_cases=15,
            wandb_mode="disabled",
            client_factory=_mock_client_factory,
            service=service,
            registry=registry,
        )
    )
    assert rep["completed"] is True
    assert rep["status"] == "COMPLETED"
    assert rep["aggregate_metrics"]["total_cases"] == 15
    assert rep["aggregate_metrics"]["refusal_recall"] == 1.0
    assert rep["aggregate_metrics"]["p95_latency_ms"] is None  # N=15 < 20 threshold
    assert "Requires N>=20" in rep["aggregate_metrics"]["p95_latency_note"]
    assert rep["evaluation_tiers"]["human_reviewed"]["status"] == "PENDING_HUMAN_REVIEW"
    assert (tmp_path / "latest_evaluation.json").is_file()
    assert (tmp_path / "history.json").is_file()
    assert rep["wandb_sync"]["status"] == "disabled"


def test_offline_evaluator_handles_ollama_unavailable_without_fabricating_scores(tmp_path: Path, service, registry):
    """When Ollama is unavailable, evaluator outputs incomplete status with None accuracy metrics."""
    async def _down_health(**kwargs):
        return {
            "status": "UNAVAILABLE",
            "ollama_reachable": False,
            "configured_model": "qwen2.5:0.5b-instruct",
            "model_digest": None,
            "model_digest_short": None,
            "quantization": None,
            "runtime_version": None,
            "error": "Ollama daemon unreachable",
        }

    with patch("src.evaluation.slm_evaluator.check_slm_health_async", side_effect=_down_health):
        rep = asyncio.run(
            run_slm_evaluation_async(
                reports_root=tmp_path,
                max_cases=15,
                wandb_mode="disabled",
                service=service,
                registry=registry,
            )
        )
    assert rep["completed"] is False
    assert rep["status"] == "OLLAMA_UNAVAILABLE"
    assert rep["aggregate_metrics"]["intent_accuracy"] is None
    assert rep["aggregate_metrics"]["tool_selection_accuracy"] is None
    assert rep["aggregate_metrics"]["completed_cases"] == 0


def test_wandb_integration_sanitizes_queries_and_falls_back_when_offline(tmp_path: Path, service, registry):
    """W&B tracking uses project 'cyclone-intel-slm-evaluation', strips raw queries, and never crashes if offline."""
    fake_run = MagicMock()
    fake_run.id = "wandb_slm_test_123"
    fake_run.url = "https://wandb.ai/entity/cyclone-intel-slm-evaluation/runs/wandb_slm_test_123"
    fake_run.entity = "entity"

    def _mock_client_factory():
        cli = AsyncMock(spec=OllamaClient)
        cli.model = "qwen2.5:0.5b-instruct"
        cli.base_url = "http://127.0.0.1:11434"
        cli.is_configured = MagicMock(return_value=True)
        cli.generate.return_value = '{"intents": ["lookup_community"], "arguments": {"query": "Karaya"}, "needs_clarification": false}'
        return cli

    with patch("src.tracking.slm_wandb.resolve_wandb_mode", return_value="online"), \
         patch("src.tracking.slm_wandb.is_wandb_authenticated", return_value=True), \
         patch("src.tracking.slm_wandb.wandb.init", return_value=fake_run) as mock_init, \
         patch("src.tracking.slm_wandb.wandb.Artifact") as mock_art, \
         patch("src.tracking.slm_wandb.wandb.finish"):
        rep = asyncio.run(
            run_slm_evaluation_async(
                reports_root=tmp_path,
                max_cases=5,
                wandb_mode="online",
                client_factory=_mock_client_factory,
                service=service,
                registry=registry,
            )
        )

    assert mock_init.called
    assert mock_init.call_args.kwargs["project"] == "cyclone-intel-slm-evaluation"
    assert rep["wandb_sync"]["status"] == "synced"
    assert rep["wandb_sync"]["run_id"] == "wandb_slm_test_123"

    # Verify uploaded summary JSON contains NO raw query strings
    run_id = rep["run_id"]
    sanitized_file = tmp_path / "runs" / run_id / "wandb_payload" / "slm_evaluation_summary.json"
    content = sanitized_file.read_text(encoding="utf-8")
    assert "Where is Karaya located?" not in content
    assert mock_art.called


def test_usage_drift_separates_signals_and_never_auto_mutates():
    """Bounded drift detector waits for N>=20 before JS alert and keeps auto_mutation_permitted=False."""
    low_traffic = {
        "assistant_requests": {"total": 4, "deterministic_fallback_count": 0, "fallback_rate": 0.0},
        "slm_inference": {"requests_total": 4, "failed_count": 0},
        "parsing_and_routing": {"json_valid_rate": 1.0},
        "runtime_state": {
            "query_category_counts": {"community_lookup": 4},
            "tool_routing_counts": {"lookup_community": 4},
            "query_length_bucket_counts": {"short_le_40": 4},
            "refusal_turns": 0,
            "invalid_argument_turns": 0,
        },
    }
    snap_low = compute_slm_usage_drift_snapshot(telemetry_snapshot=low_traffic)
    assert snap_low["signal_separation"]["input_distribution_drift"]["status"] == "INSUFFICIENT_LIVE_SAMPLES"
    assert snap_low["auto_mutation_permitted"] is False

    skewed_traffic = {
        "assistant_requests": {"total": 30, "deterministic_fallback_count": 10, "fallback_rate": 0.3333},
        "slm_inference": {"requests_total": 30, "failed_count": 6},
        "parsing_and_routing": {"json_valid_rate": 0.70},
        "runtime_state": {
            "query_category_counts": {"live_telemetry_refusal": 30},
            "tool_routing_counts": {"none": 30},
            "query_length_bucket_counts": {"medium_41_120": 30},
            "refusal_turns": 30,
            "invalid_argument_turns": 0,
        },
    }
    snap_skew = compute_slm_usage_drift_snapshot(telemetry_snapshot=skewed_traffic)
    assert snap_skew["signal_separation"]["input_distribution_drift"]["drift_detected"] is True
    assert snap_skew["signal_separation"]["operational_degradation"]["status"] == "ALERT"
    assert snap_skew["auto_mutation_permitted"] is False
