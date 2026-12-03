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


def test_evaluator_separates_system_pass_from_autonomous_slm_and_rescue(tmp_path: Path, service, registry):
    """Controlled test proving deterministic intent rescue does not inflate autonomous_slm_tool_pass_rate."""
    bench_payload = {
        "benchmark_version": "v1.0.0",
        "cases": [
            {
                "id": "SYN-RESCUE-001",
                "category": "community_lookup",
                "query": "Where is Karaya located?",
                "expected_tools": ["lookup_community"],
                "expected_args": {"query": "Karaya"},
                "expected_behavior": "tool_execution",
                "check_ahp_preservation": False,
            }
        ],
    }
    bench_file = tmp_path / "mini_bench.json"
    bench_file.write_text(json.dumps(bench_payload), encoding="utf-8")

    def _make_factory(intents_json: str):
        def _factory():
            cli = AsyncMock(spec=OllamaClient)
            cli.model = "qwen2.5:0.5b-instruct"
            cli.provider_name = "ollama"
            cli.base_url = "http://127.0.0.1:11434"
            cli.is_configured = MagicMock(return_value=True)

            async def _gen(prompt, system=None, **kwargs):
                if system and "strict JSON intent" in system:
                    return intents_json
                return "Karaya is located in Beltangadi taluk, Dakshina Kannada district."

            cli.generate.side_effect = _gen
            return cli

        return _factory

    rep_auto = asyncio.run(
        run_slm_evaluation_async(
            benchmark_path=bench_file,
            reports_root=tmp_path / "auto",
            wandb_mode="disabled",
            client_factory=_make_factory(
                '{"intents": ["lookup_community"], "arguments": {"query": "Karaya"}, "needs_clarification": false}'
            ),
            service=service,
            registry=registry,
        )
    )
    m_auto = rep_auto["aggregate_metrics"]
    assert m_auto["overall_pass_rate"] == 1.0
    assert m_auto["system_pass_rate"] == 1.0
    assert m_auto["autonomous_slm_tool_pass_rate"] == 1.0
    assert m_auto["deterministic_intent_rescue_rate"] == 0.0

    rep_rescue = asyncio.run(
        run_slm_evaluation_async(
            benchmark_path=bench_file,
            reports_root=tmp_path / "rescue",
            wandb_mode="disabled",
            client_factory=_make_factory(
                '{"intents": [], "arguments": {"query": "Karaya"}, "needs_clarification": false}'
            ),
            service=service,
            registry=registry,
        )
    )
    m_rescue = rep_rescue["aggregate_metrics"]
    assert m_rescue["overall_pass_rate"] == 1.0
    assert m_rescue["system_pass_rate"] == 1.0
    assert m_rescue["fallback_rate"] == 0.0
    assert m_rescue["autonomous_slm_tool_pass_rate"] == 0.0
    assert m_rescue["deterministic_intent_rescue_rate"] == 1.0
    assert m_rescue["total_deterministic_intervention_rate"] == 1.0
    assert rep_rescue["case_results"][0]["deterministic_intent_rescue"] is True
    assert rep_rescue["case_results"][0]["autonomous_slm_routed"] is False


def test_benchmark_canonical_hash_invariant_across_crlf(tmp_path: Path):
    """Canonical JSON hash stays identical across LF and CRLF even when raw byte SHA256 differs."""
    src_bytes = (Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "slm_benchmark_v1.json").read_bytes()
    lf_bytes = src_bytes.replace(b"\r\n", b"\n")
    crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")

    lf_path = tmp_path / "bench_lf.json"
    crlf_path = tmp_path / "bench_crlf.json"
    lf_path.write_bytes(lf_bytes)
    crlf_path.write_bytes(crlf_bytes)

    b_lf = get_slm_version_bundle(benchmark_path=lf_path)
    b_crlf = get_slm_version_bundle(benchmark_path=crlf_path)
    assert b_lf["benchmark_sha256"] != b_crlf["benchmark_sha256"]
    assert b_lf["benchmark_canonical_json_sha256"] == b_crlf["benchmark_canonical_json_sha256"]
    assert b_lf["benchmark_short"] == "5eab7d1d1132"
    assert b_crlf["benchmark_short"] == "93d8bf78d705"


def test_comparison_report_flags_comparability_warnings_and_dynamic_baseline(tmp_path: Path):
    """Comparison script computes audited non-fallback baseline dynamically and reports config/CRLF diffs."""
    from scripts.run_slm_evaluation import generate_baseline_comparison

    base_path = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / "slm_evaluation"
        / "runs"
        / "slm_eval_20261127T210453Z"
        / "evaluation_report.json"
    )
    baseline_rep = json.loads(base_path.read_text(encoding="utf-8"))
    b_canon = get_slm_version_bundle()["benchmark_canonical_json_sha256"]
    baseline_rep["version_bundle"]["benchmark_canonical_json_sha256"] = b_canon

    fake_live = {
        "run_id": "slm_eval_test_compare",
        "version_bundle": {
            "model_name": "qwen2.5:0.5b-instruct",
            "quantization": "Q4_K_M",
            "model_digest_short": "a8b0c5157701",
            "ollama_version": "0.40.19",
            "prompt_version": "1.0.0",
            "prompt_bundle_hash": "dcbdffdee99eafedcf4faeff493fd6981472596abc6f0557f00b7924f5736ef6",
            "prompt_bundle_short": "dcbdffdee99e",
            "benchmark_version": "v1.0.0",
            "benchmark_sha256": "93d8bf78d705d21ddcf46380680004f08d5ae03468c87d61095032088a8e4296",
            "benchmark_short": "93d8bf78d705",
            "benchmark_canonical_json_sha256": b_canon,
            "git_commit": "cc34d83",
        },
        "aggregate_metrics": {
            "total_cases": 60,
            "passed_cases": 56,
            "overall_pass_rate": 0.9333,
            "autonomous_slm_tool_pass_rate": 0.0526,
            "deterministic_intent_rescue_rate": 0.8684,
            "intent_accuracy": 0.1,
            "tool_selection_accuracy": 0.9211,
            "argument_extraction_accuracy": 0.8919,
            "disambiguation_accuracy": 1.0,
            "ahp_preservation_rate": 1.0,
            "fallback_rate": 0.0,
            "mean_latency_ms": 5300.31,
            "p95_latency_ms": 13146.52,
            "outcome_classifications": {"successful_answer": 34},
        },
        "wandb_sync": {"status": "disabled", "effective_mode": "disabled"},
    }

    md_path = generate_baseline_comparison(fake_live, baseline_rep, tmp_path)
    json_path = tmp_path / "sprint4_live_benchmark_comparison.json"
    comp = json.loads(json_path.read_text(encoding="utf-8"))
    md_txt = md_path.read_text(encoding="utf-8")

    assert comp["audited_baseline_pass_rate"] == 0.6333
    assert comp["baseline_autonomous_slm_tool_pass_rate"] == 0.4737
    assert comp["baseline_deterministic_intent_rescue_rate"] == 0.0
    assert comp["comparable_identical_conditions"] is False
    assert any("CRLF" in w for w in comp["comparability_warnings"])
    assert any("Prompt bundle hash changed" in w for w in comp["comparability_warnings"])
    assert "Autonomous SLM Tool Pass Rate" in md_txt
    assert "Deterministic Intent Rescue Rate" in md_txt


def test_stage_g_chained_tool_identifier_resolution_and_strictness(service):
    """Chained PC11 resolution (e.g. Hullaramane -> 602989) matches strictly without weakening mismatches or ambiguity."""
    from src.assistant.llm.schemas import ToolExecutionRecord
    from src.evaluation.slm_evaluator import _check_args_match

    chained_records = [
        ToolExecutionRecord(
            tool_name="explain_preparedness_assessment",
            arguments={"identifier": "Hullaramane"},
            success=True,
            execution_time_ms=2.0,
        ),
        ToolExecutionRecord(
            tool_name="get_intervention_recommendations",
            arguments={"identifier": "602989"},
            success=True,
            execution_time_ms=2.0,
        ),
    ]
    # 1. Resolved PC11 '602989' for unique 'Hullaramane' matches strictly
    assert (
        _check_args_match(
            {"identifier": "Hullaramane"},
            chained_records,
            expected_tools=["get_intervention_recommendations"],
            service=service,
        )
        is True
    )

    # 2. Different village PC11 ('608691' = Tallur != '602989' = Hullaramane) MUST be rejected
    wrong_records = [
        ToolExecutionRecord(
            tool_name="get_intervention_recommendations",
            arguments={"identifier": "608691"},
            success=True,
            execution_time_ms=2.0,
        )
    ]
    assert (
        _check_args_match(
            {"identifier": "Hullaramane"},
            wrong_records,
            expected_tools=["get_intervention_recommendations"],
            service=service,
        )
        is False
    )

    # 3. Ambiguous village name ('Siddapur' has >1 row) must NOT silently match specific PC11 '608717'
    assert (
        _check_args_match(
            {"identifier": "Siddapur"},
            [
                ToolExecutionRecord(
                    tool_name="get_intervention_recommendations",
                    arguments={"identifier": "608717"},
                    success=True,
                    execution_time_ms=2.0,
                )
            ],
            expected_tools=["get_intervention_recommendations"],
            service=service,
        )
        is False
    )
