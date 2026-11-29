"""Tests for SLM Prometheus Telemetry, Stage Separation, Bounded Labels, and Ollama Health Checks."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from prometheus_client import REGISTRY, generate_latest

from src.assistant.decision_support import DecisionSupportService
from src.assistant.llm.client import OllamaClient, OllamaConnectionError, OllamaTimeoutError
from src.assistant.llm.orchestrator import ToolCallingOrchestrator
from src.assistant.llm.schemas import ChatRequest, ConversationStatus
from src.assistant.tools.registry import get_default_registry
from src.monitoring.slm_health import (
    check_slm_health_async,
    clear_slm_health_cache,
)
from src.monitoring.slm_telemetry import (
    get_slm_prometheus_snapshot,
    reset_slm_runtime_state,
)


@pytest.fixture(scope="module")
def service():
    return DecisionSupportService()


@pytest.fixture(scope="module")
def registry(service):
    return get_default_registry(service=service)


def test_ollama_client_stage_telemetry_and_real_tokens_only():
    """Real OllamaClient records stage latency and records token stats ONLY when eval_count present."""
    reset_slm_runtime_state()
    before = get_slm_prometheus_snapshot()
    base_succ = before["slm_inference"]["by_stage"].get("generate", {}).get("success", 0)
    base_tokens = before["slm_inference"]["tokens_generated_total"] or 0

    async def _run():
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        # Response WITH real Ollama eval_count/eval_duration
        resp_with_tok = MagicMock()
        resp_with_tok.status_code = 200
        resp_with_tok.json.return_value = {
            "response": "OK",
            "eval_count": 40,
            "eval_duration": 1_000_000_000,  # 1.0s => 40 tok/s
        }
        # Response WITHOUT eval_count (must not fabricate token counts)
        resp_no_tok = MagicMock()
        resp_no_tok.status_code = 200
        resp_no_tok.json.return_value = {"response": "OK2"}

        mock_http.post.side_effect = [resp_with_tok, resp_no_tok]
        client = OllamaClient(http_client=mock_http)
        await client.generate("test prompt 1")
        await client.generate("test prompt 2")

    asyncio.run(_run())
    after = get_slm_prometheus_snapshot()
    assert after["slm_inference"]["by_stage"]["generate"]["success"] == base_succ + 2
    assert after["slm_inference"]["tokens_generated_total"] == base_tokens + 40
    assert after["slm_inference"]["last_tokens_per_second"] == 40.0
    assert after["slm_inference"]["tokens_measured"] is True


def test_orchestrator_separates_stages_fallbacks_and_protects_labels(service, registry):
    """Intent vs synthesis stages increment separately; fallbacks & timeouts never count as SLM success."""
    reset_slm_runtime_state()
    snap0 = get_slm_prometheus_snapshot()
    ie_succ0 = snap0["slm_inference"]["by_stage"].get("intent_extraction", {}).get("success", 0)
    es_succ0 = snap0["slm_inference"]["by_stage"].get("evidence_synthesis", {}).get("success", 0)
    fb_turns0 = snap0["assistant_requests"]["deterministic_fallback_count"]
    timeout0 = snap0["slm_inference"]["timeout_count"]

    async def _run():
        # 1. Successful Qwen JSON parse + synthesis for Tallur
        mock_ok = AsyncMock(spec=OllamaClient)
        mock_ok.model = "qwen2.5:0.5b-instruct"
        mock_ok.is_configured = MagicMock(return_value=True)
        mock_ok.generate.side_effect = [
            '{"intents": ["explain_preparedness_assessment"], "arguments": {"identifier": "Tallur"}, "needs_clarification": false}',
            "Tallur has AHP score 74.34 in Band 4 Adequate.",
        ]
        orch_ok = ToolCallingOrchestrator(client=mock_ok, registry=registry, service=service)
        res_ok = await orch_ok.process_chat(ChatRequest(message="UNIQUE_RAW_QUERY_MARKER Tallur score?"))
        assert res_ok.conversation_status == ConversationStatus.COMPLETED

        # 2. Timeout failure falling back deterministically
        mock_to = AsyncMock(spec=OllamaClient)
        mock_to.model = "qwen2.5:0.5b-instruct"
        mock_to.is_configured = MagicMock(return_value=True)
        mock_to.generate.side_effect = OllamaTimeoutError("Timed out")
        orch_to = ToolCallingOrchestrator(client=mock_to, registry=registry, service=service)
        res_to = await orch_to.process_chat(ChatRequest(message="Prepare evaluation for Bappalgundi?"))
        assert "explain_preparedness_assessment" in res_to.tools_executed

        # 3. Unconfigured Ollama -> pure deterministic fallback (NOT SLM success)
        mock_unconf = MagicMock(spec=OllamaClient)
        mock_unconf.is_configured.return_value = False
        orch_fb = ToolCallingOrchestrator(client=mock_unconf, registry=registry, service=service)
        res_fb = await orch_fb.process_chat(ChatRequest(message="Explain preparedness for Tallur", community_identifier="Tallur"))
        assert res_fb.is_fallback is True

    asyncio.run(_run())
    snap1 = get_slm_prometheus_snapshot()

    assert snap1["slm_inference"]["by_stage"]["intent_extraction"]["success"] == ie_succ0 + 1
    assert snap1["slm_inference"]["by_stage"]["evidence_synthesis"]["success"] == es_succ0 + 1
    assert snap1["slm_inference"]["timeout_count"] >= timeout0 + 1
    assert snap1["assistant_requests"]["deterministic_fallback_count"] == fb_turns0 + 2

    # Raw user text or village names must NEVER appear anywhere in Prometheus exposition
    prom_text = generate_latest(REGISTRY).decode("utf-8")
    assert "UNIQUE_RAW_QUERY_MARKER" not in prom_text
    assert "Tallur" not in prom_text
    assert "Bappalgundi" not in prom_text


def test_ollama_health_probe_distinguishes_all_statuses():
    """Health check cleanly distinguishes AVAILABLE, MODEL_NOT_FOUND, UNAVAILABLE, and UNKNOWN."""
    clear_slm_health_cache()

    async def _run():
        # 1. AVAILABLE with digest & quantization
        c_ok = AsyncMock(spec=httpx.AsyncClient)
        c_ok.get.side_effect = [
            MagicMock(
                status_code=200,
                json=MagicMock(
                    return_value={
                        "models": [
                            {
                                "name": "qwen2.5:0.5b-instruct",
                                "digest": "a8b0c5157701abcdef",
                                "size": 397821319,
                                "details": {"quantization_level": "Q4_K_M", "parameter_size": "494.03M", "family": "qwen2"},
                            }
                        ]
                    }
                ),
            ),
            MagicMock(status_code=200, json=MagicMock(return_value={"version": "0.40.2"})),
        ]
        h_ok = await check_slm_health_async(force_refresh=True, http_client=c_ok)
        assert h_ok["status"] == "AVAILABLE"
        assert h_ok["model_digest_short"] == "a8b0c5157701"
        assert h_ok["quantization"] == "Q4_K_M"
        assert h_ok["runtime_version"] == "0.40.2"

        # 2. MODEL_NOT_FOUND when Ollama responds without target tag
        c_miss = AsyncMock(spec=httpx.AsyncClient)
        c_miss.get.side_effect = [
            MagicMock(status_code=200, json=MagicMock(return_value={"models": [{"name": "mistral:latest"}]})),
            MagicMock(status_code=200, json=MagicMock(return_value={"version": "0.40.2"})),
        ]
        h_miss = await check_slm_health_async(force_refresh=True, http_client=c_miss)
        assert h_miss["status"] == "MODEL_NOT_FOUND"
        assert h_miss["ollama_reachable"] is True
        assert h_miss["model_digest"] is None

        # 3. UNAVAILABLE when Ollama connection fails
        c_down = AsyncMock(spec=httpx.AsyncClient)
        c_down.get.side_effect = httpx.ConnectError("Connection refused")
        h_down = await check_slm_health_async(force_refresh=True, http_client=c_down)
        assert h_down["status"] == "UNAVAILABLE"
        assert h_down["ollama_reachable"] is False
        assert h_down["runtime_version"] is None

    asyncio.run(_run())
