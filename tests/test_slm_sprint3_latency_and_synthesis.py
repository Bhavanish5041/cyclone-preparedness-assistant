"""Sprint 3 regression tests for evidence synthesis optimization, index caching, concurrency, and stage latency telemetry."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from types import MappingProxyType
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.assistant.decision_support import DecisionSupportService
from src.assistant.llm.client import OllamaClient, OllamaTimeoutError
from src.assistant.llm.orchestrator import (
    ToolCallingOrchestrator,
    _clean_evidence_for_prompt,
    _prepare_evidence_for_synthesis,
    _select_synthesis_num_predict,
)
from src.assistant.llm.schemas import ChatRequest, ConversationStatus
from src.assistant.tools.argument_extractor import ArgumentExtractor
from src.assistant.tools.registry import get_default_registry
from src.evaluation.slm_evaluator import _check_heuristic_numeric_grounding
from src.monitoring.slm_telemetry import get_slm_prometheus_snapshot, reset_slm_runtime_state


@pytest.fixture(scope="module")
def service():
    return DecisionSupportService()


@pytest.fixture(scope="module")
def registry(service):
    return get_default_registry(service=service)


def _mock_qwen_stage1_only(intent_json: str, synthesis_text: str = "Grounded summary.") -> OllamaClient:
    cli = AsyncMock(spec=OllamaClient)
    cli.model = "qwen2.5:0.5b-instruct"
    cli.provider_name = "ollama"
    cli.base_url = "http://127.0.0.1:11434"
    cli.is_configured = MagicMock(return_value=True)

    async def _fake_generate(prompt, system=None, temperature=0.0, num_predict=350, repeat_penalty=1.15):
        if system and "strict JSON intent" in system:
            return intent_json
        return synthesis_text

    cli.generate.side_effect = _fake_generate
    return cli


# ==============================================================================
# 1. LARGE COMMUNITY ROSTER DETERMINISTIC SYNTHESIS & COMPLETENESS
# ==============================================================================


@pytest.mark.parametrize("limit_val", [10, 20])
def test_large_roster_uses_deterministic_synthesis_preserves_rank_and_zero_truncation(service, registry, limit_val):
    """filter_and_rank_communities bypasses slow Stage-2 SLM generation, preserves order, all fields, and grounds cleanly."""
    cli = _mock_qwen_stage1_only(
        f'{{"intents": ["filter_and_rank_communities"], "arguments": {{"priority_band": 1, "limit": {limit_val}}}}}'
    )
    orch = ToolCallingOrchestrator(client=cli, registry=registry, service=service)
    res = asyncio.run(orch.process_chat(ChatRequest(message=f"List top {limit_val} Band 1 critical communities.")))

    assert res.conversation_status == ConversationStatus.COMPLETED
    assert res.is_fallback is False
    assert res.model_name == "deterministic-synthesis"
    # Stage-1 intent extraction called ONCE; Stage-2 Qwen synthesis NOT called
    assert cli.generate.call_count == 1

    ev = res.structured_evidence["filter_and_rank_communities"]
    units = ev["units"]
    assert len(units) == ev["returned_count"]
    assert ev["returned_count"] == limit_val

    # Every returned unit must appear in answer in exact rank order with exact score & PC11
    prev_pos = -1
    for u in units:
        pos = res.answer.find(u["pc11_id"])
        assert pos > prev_pos, f"Unit {u['village_name']} ({u['pc11_id']}) missing or out of order!"
        prev_pos = pos
        assert u["village_name"] in res.answer
        assert f"{u['preparedness_score']:.2f}" in res.answer

    # Coverage transparency must report returned count and total matching
    assert str(ev["total_matching"]) in res.answer
    assert "BAND_1_CRITICAL" in res.answer

    # Zero heuristic unsupported numeric claims on deterministic roster
    heur = _check_heuristic_numeric_grounding(res.answer, res.structured_evidence)
    assert heur["flagged"] is False, f"Unexpected numeric grounding flag: {heur['unmatched_numbers']}"


def test_sort_by_metric_preserved_in_deterministic_roster(service, registry):
    """Non-default sort_by (dist_coast_km) preserves sort metric column and transparency."""
    cli = _mock_qwen_stage1_only(
        '{"intents": ["filter_and_rank_communities"], "arguments": {"district": "Udupi", "limit": 10}}'
    )
    orch = ToolCallingOrchestrator(client=cli, registry=registry, service=service)
    res = asyncio.run(
        orch.process_chat(ChatRequest(message="List top 10 communities in Udupi closest to coast."))
    )
    assert res.conversation_status == ConversationStatus.COMPLETED
    assert "dist_coast_km" in res.answer
    assert "Udupi" in res.answer
    assert cli.generate.call_count == 1
    assert _check_heuristic_numeric_grounding(res.answer, res.structured_evidence)["flagged"] is False


# ==============================================================================
# 2. COMPACT EVIDENCE PREPARATION & OUTPUT TOKEN BUDGETS
# ==============================================================================


def test_compact_evidence_prep_reduces_payload_without_losing_warnings_or_facts(service, registry):
    """_prepare_evidence_for_synthesis trims boilerplate and duplicate headers while keeping True warnings & advisories."""
    r_eval = registry.execute("explain_preparedness_assessment", {"identifier": "Tallur"}).data
    r_adv = registry.execute("get_intervention_recommendations", {"identifier": "Tallur"}).data
    paired = {
        "explain_preparedness_assessment": r_eval,
        "get_intervention_recommendations": r_adv,
    }

    legacy_json = json.dumps(_clean_evidence_for_prompt(paired), indent=2, default=str)
    compact_payload = _prepare_evidence_for_synthesis(paired)
    compact_json = json.dumps(compact_payload, separators=(",", ":"), default=str)

    # Substantial size reduction vs pretty-printed JSON
    assert len(compact_json) < len(legacy_json) * 0.85

    # Important evidence intact
    assert compact_payload["explain_preparedness_assessment"]["pc11_id"] == "608691"
    assert compact_payload["explain_preparedness_assessment"]["deterministic_ahp"]["preparedness_score"] == r_eval["deterministic_ahp"]["preparedness_score"]
    assert len(compact_payload["get_intervention_recommendations"]["advisories"]) == len(r_adv["advisories"])
    # Duplicate metadata removed from paired advisories dict
    assert "pc11_id" not in compact_payload["get_intervention_recommendations"]

    # True warning flag is NEVER stripped
    warn_case = {
        "explain_preparedness_assessment": {
            "community_name": "Mock",
            "data_integrity_warning": True,
            "deterministic_ahp": {"preparedness_score": 30.0},
        }
    }
    assert _prepare_evidence_for_synthesis(warn_case)["explain_preparedness_assessment"]["data_integrity_warning"] is True

    # Bounded output token budgets tailored by tool complexity (< legacy 350)
    assert _select_synthesis_num_predict({"lookup_community": {}}) == 140
    assert _select_synthesis_num_predict({"compare_districts": {}}) == 220
    assert _select_synthesis_num_predict(paired) == 260


def test_slm_fallback_still_works_when_stage2_times_out(service, registry):
    """Optimizations preserve OllamaTimeoutError fallback to deterministic templates."""
    cli = AsyncMock(spec=OllamaClient)
    cli.model = "qwen2.5:0.5b-instruct"
    cli.is_configured = MagicMock(return_value=True)
    cli.generate.side_effect = [
        '{"intents": ["explain_preparedness_assessment"], "arguments": {"identifier": "Tallur"}}',
        OllamaTimeoutError("Timed out"),
    ]
    orch = ToolCallingOrchestrator(client=cli, registry=registry, service=service)
    res = asyncio.run(orch.process_chat(ChatRequest(message="Explain preparedness for Tallur.")))

    assert res.is_fallback is True
    assert res.conversation_status == ConversationStatus.FALLBACK
    assert "74.34" in res.answer
    assert "BAND_4_ADEQUATE" in res.answer


# ==============================================================================
# 3. IMMUTABLE INDEX CACHING & CONCURRENT THREAD/ASYNC SAFETY
# ==============================================================================


def test_immutable_gazetteer_cache_reuse_and_concurrent_safety(service, registry):
    """Repeated ArgumentExtractor construction shares read-only indexes safely under concurrent load."""
    ext1 = ArgumentExtractor(service)
    ext2 = ArgumentExtractor(service)

    assert ext1.village_index is ext2.village_index
    assert isinstance(ext1.village_index, MappingProxyType)
    assert isinstance(ext1.pc11_index, MappingProxyType)
    assert isinstance(ext1.shrid_index, MappingProxyType)

    # Read-only protection: cannot mutate cached indexes
    with pytest.raises(TypeError):
        ext1.village_index["injected"] = []  # type: ignore[index]

    # Concurrent multi-query extraction shows zero cross-request leakage
    queries = [
        ("lookup_community", "Locate Tallur.", "Tallur"),
        ("explain_preparedness_assessment", "Assess Bappalgundi.", "Bappalgundi"),
        ("lookup_community", "Locate 608691.", "608691"),
        ("explain_preparedness_assessment", "Assess Siddapur 608717.", "608717"),
        ("analyze_infrastructure_and_exposure", "Inspect Edmoge roads.", "Edmoge"),
    ] * 8

    def _run_extract(item):
        intent, q, expected = item
        ex = ArgumentExtractor(service)
        res = ex.extract_arguments(intent, q)
        key = "query" if intent == "lookup_community" else "identifier"
        return res.is_valid, res.parameters.get(key), expected

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_run_extract, queries))

    for is_valid, actual, expected in results:
        assert is_valid is True
        assert actual.lower() == expected.lower()


# ==============================================================================
# 4. PIPELINE STAGE LATENCY TELEMETRY VERIFICATION
# ==============================================================================


def test_pipeline_stage_latencies_recorded_and_slm_counters_unpolluted(service, registry):
    """ChatResponse and telemetry expose all 5 pipeline stages cleanly without inflating SLM inference counters."""
    reset_slm_runtime_state()
    snap_before = get_slm_prometheus_snapshot()
    es_before = snap_before["slm_inference"]["by_stage"].get("evidence_synthesis", {}).get("success", 0)

    # 1. Deterministic roster path: records pipeline stages, does NOT increment evidence_synthesis SLM counter
    cli_roster = _mock_qwen_stage1_only(
        '{"intents": ["filter_and_rank_communities"], "arguments": {"priority_band": 1, "limit": 10}}'
    )
    orch1 = ToolCallingOrchestrator(client=cli_roster, registry=registry, service=service)
    res_roster = asyncio.run(orch1.process_chat(ChatRequest(message="List top 10 Band 1 critical communities.")))

    assert res_roster.stage_latencies_ms is not None
    for stage_key in ("intent_extraction_ms", "tool_execution_ms", "evidence_preparation_ms", "synthesis_ms", "total_ms"):
        assert stage_key in res_roster.stage_latencies_ms
        assert res_roster.stage_latencies_ms[stage_key] >= 0.0

    # 2. Compact SLM synthesis path: records both pipeline stages and evidence_synthesis SLM inference
    cli_slm = _mock_qwen_stage1_only(
        '{"intents": ["lookup_community"], "arguments": {"query": "Tallur"}}',
        synthesis_text="Tallur (PC11 608691) is in Kundapura taluk, Udupi (score 74.34).",
    )
    orch2 = ToolCallingOrchestrator(client=cli_slm, registry=registry, service=service)
    res_slm = asyncio.run(orch2.process_chat(ChatRequest(message="Where is Tallur?")))

    assert res_slm.stage_latencies_ms is not None
    assert cli_slm.generate.call_args_list[1].kwargs["num_predict"] == 140

    snap_after = get_slm_prometheus_snapshot()
    es_after = snap_after["slm_inference"]["by_stage"].get("evidence_synthesis", {}).get("success", 0)
    # Only the SLM-synthesized lookup_community incremented evidence_synthesis (+1, NOT +2)
    assert es_after == es_before + 1

    pipe = snap_after.get("pipeline_stage_latencies_ms", {})
    for stage_name in ("intent_extraction", "tool_execution", "evidence_preparation", "synthesis", "total_request"):
        assert stage_name in pipe
        assert pipe[stage_name]["count"] >= 2
