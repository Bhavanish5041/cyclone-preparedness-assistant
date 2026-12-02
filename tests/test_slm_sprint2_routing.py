"""Sprint 2 regression and synthetic routing tests for CycloneLM intent recognition and tool selection."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.assistant.decision_support import DecisionSupportService
from src.assistant.llm.client import OllamaClient, OllamaConnectionError
from src.assistant.llm.orchestrator import ToolCallingOrchestrator
from src.assistant.llm.schemas import ChatRequest, ConversationStatus
from src.assistant.tools.argument_extractor import ArgumentExtractor
from src.assistant.tools.registry import get_default_registry


@pytest.fixture(scope="module")
def service():
    return DecisionSupportService()


@pytest.fixture(scope="module")
def registry(service):
    return get_default_registry(service=service)


def _mock_qwen(intent_fn_or_str, synthesis: str = "Grounded deterministic summary.") -> OllamaClient:
    cli = AsyncMock(spec=OllamaClient)
    cli.model = "qwen2.5:0.5b-instruct"
    cli.provider_name = "ollama"
    cli.base_url = "http://127.0.0.1:11434"
    cli.is_configured = MagicMock(return_value=True)

    async def _fake_generate(prompt, system=None, temperature=0.0, num_predict=350, repeat_penalty=1.15):
        if system and "strict JSON intent" in system:
            return intent_fn_or_str(prompt) if callable(intent_fn_or_str) else intent_fn_or_str
        return synthesis

    cli.generate.side_effect = _fake_generate
    return cli


# ==============================================================================
# 1. ALL SEVEN TOOLS ROUTED DISTINCTLY (BOTH DETERMINISTIC & QWEN-ASSISTED)
# ==============================================================================


@pytest.mark.parametrize(
    "query,expected_tool",
    [
        ("Where is Bijoor located?", "lookup_community"),
        ("What district is Karaya in?", "lookup_community"),
        ("Locate community 608691.", "lookup_community"),
        ("What is the shelter availability and pucca road connectivity for Tallur?", "analyze_infrastructure_and_exposure"),
        ("Analyze coastal distance, elevation, and hospital proximity in Edmoge.", "analyze_infrastructure_and_exposure"),
        ("Analyze infrastructure presence and facility distribution for Bappalgundi.", "analyze_infrastructure_and_exposure"),
        ("Explain the AHP preparedness score and priority band for Tallur.", "explain_preparedness_assessment"),
        ("What interventions are recommended for Bappalgundi?", "get_intervention_recommendations"),
        ("What critical DDMA policy actions should we prioritize for Edmoge?", "get_intervention_recommendations"),
        ("Compare Dakshina Kannada and Udupi cyclone preparedness.", "compare_districts"),
        ("List the top 5 Band 1 critical communities in Udupi.", "filter_and_rank_communities"),
        ("Explain vulnerability archetype 3 traits.", "explain_vulnerability_archetype"),
        ("Why are Uttara Kannada units unassigned from K-Means clustering fallback methodology?", "explain_vulnerability_archetype"),
    ],
)
def test_deterministic_parser_distinguishes_all_seven_tools(service, registry, query, expected_tool):
    """Deterministic intent parser routes cleanly across all 7 tools based on user objective."""
    orch = ToolCallingOrchestrator(client=_mock_qwen("{}"), registry=registry, service=service)
    parsed = orch._deterministic_intent_parse(query)
    assert expected_tool in parsed.intents, f"Query '{query}' parsed as {parsed.intents} instead of {expected_tool}"


def test_all_seven_tools_execute_distinctly_when_qwen_fails_parse(service, registry):
    """When Qwen times out / emits unparseable output, fallback intent parser hits each distinct tool cleanly."""
    cli = AsyncMock(spec=OllamaClient)
    cli.model = "qwen2.5:0.5b-instruct"
    cli.provider_name = "ollama"
    cli.base_url = "http://127.0.0.1:11434"
    cli.is_configured = MagicMock(return_value=True)

    async def _raise_conn(*args, **kwargs):
        raise OllamaConnectionError("Connection refused")

    # Wait: if generate raises, _parse_query_intent_with_qwen uses _deterministic_intent_parse,
    # while synthesis uses deterministic formatter (conversation_status=FALLBACK). Here verify intent parse directly!
    cli.generate.side_effect = _raise_conn
    orch = ToolCallingOrchestrator(client=cli, registry=registry, service=service)

    samples = [
        ("Where is Bijoor?", "lookup_community"),
        ("Inspect infrastructure and hospital proximity for Tallur.", "analyze_infrastructure_and_exposure"),
        ("What is Tallur's AHP preparedness score?", "explain_preparedness_assessment"),
        ("Recommend DDMA interventions for Bappalgundi.", "get_intervention_recommendations"),
        ("Compare Dakshina Kannada and Uttara Kannada.", "compare_districts"),
        ("List Band 2 communities in Dakshina Kannada.", "filter_and_rank_communities"),
        ("Explain K-Means archetype 2.", "explain_vulnerability_archetype"),
    ]
    for query, exp_tool in samples:
        parse_res = asyncio.run(orch._parse_query_intent_with_qwen(query))
        assert exp_tool in parse_res.intents, f"Fallback intent failed for '{query}': got {parse_res.intents}"


# ==============================================================================
# 2. INFRASTRUCTURE EXPOSURE VS INTERVENTION / PREPAREDNESS / RANKING
# ==============================================================================


def test_infrastructure_exposure_steering_over_intervention_and_ranking(service, registry):
    """Infrastructure presence & exposure queries route to analyze_infrastructure_and_exposure even if Qwen guesses poorly."""
    infra_queries = [
        "Inspect physical infrastructure distribution and shelter proximity for Edmoge.",
        "Does Tallur have pucca road access and how far is the nearest PHC and coast?",
        "Analyze drinking water access, elevation, and Tauktae exposure for Bijoor.",
    ]

    for q in infra_queries:
        # Simulate Qwen misrouting infrastructure query to get_intervention_recommendations or filter_and_rank_communities
        for bad_qwen_tool in ("get_intervention_recommendations", "filter_and_rank_communities", "explain_preparedness_assessment"):
            cli = _mock_qwen(
                f'{{"intents": ["{bad_qwen_tool}"], "arguments": {{}}}}',
                synthesis="Infrastructure metrics summarized from evidence.",
            )
            orch = ToolCallingOrchestrator(client=cli, registry=registry, service=service)
            res = asyncio.run(orch.process_chat(ChatRequest(message=q)))
            assert res.conversation_status == ConversationStatus.COMPLETED
            assert "analyze_infrastructure_and_exposure" in res.tools_executed, (
                f"Failed to steer '{q}' (from '{bad_qwen_tool}') -> got {res.tools_executed}"
            )
            assert "get_intervention_recommendations" not in res.tools_executed


# ==============================================================================
# 3. ANTI-COLLAPSE OF LOOKUP & INTERVENTION INTO FILTER_AND_RANK_COMMUNITIES
# ==============================================================================


def test_prevents_lookup_and_intervention_collapse_into_filter_and_rank(service, registry):
    """Single-community lookup and intervention requests never collapse into filter_and_rank_communities."""
    cases = [
        ("Where is Bijoor located?", "lookup_community"),
        ("Locate community 608691.", "lookup_community"),
        ("What critical interventions are recommended for Bappalgundi?", "get_intervention_recommendations"),
        ("What policy advisories apply to Tallur?", "get_intervention_recommendations"),
        ("What is the AHP preparedness score for Karaya?", "explain_preparedness_assessment"),
    ]
    for query, expected_tool in cases:
        # Simulate 0.5B schema collapse into filter_and_rank_communities
        cli = _mock_qwen(
            '{"intents": ["filter_and_rank_communities"], "arguments": {"priority_band": 1}}',
            synthesis="Evidence-grounded community response.",
        )
        orch = ToolCallingOrchestrator(client=cli, registry=registry, service=service)
        res = asyncio.run(orch.process_chat(ChatRequest(message=query)))
        assert res.conversation_status == ConversationStatus.COMPLETED
        assert "filter_and_rank_communities" not in res.tools_executed, f"Collapsed '{query}' into filter_and_rank"
        assert expected_tool in res.tools_executed, f"Expected '{expected_tool}' for '{query}', got {res.tools_executed}"


# ==============================================================================
# 4. REDUCE SCHEMA-FIRST GRAVITY TOWARD COMPARE_DISTRICTS & OVER-EAGER RESCUE
# ==============================================================================


def test_reduces_compare_districts_gravity_and_eager_rescue(service, registry):
    """Single district, single community, and non-list critical/adequate queries are never forced into compare or filter."""
    # Single community with Qwen hallucinating compare_districts -> steered to community tool
    cli_single_comm = _mock_qwen(
        '{"intents": ["compare_districts"], "arguments": {"district_a": "Dakshina Kannada", "district_b": "Udupi"}}',
        synthesis="Karaya preparedness is summarized.",
    )
    orch_sc = ToolCallingOrchestrator(client=cli_single_comm, registry=registry, service=service)
    res_sc = asyncio.run(orch_sc.process_chat(ChatRequest(message="How prepared is Karaya against cyclones?")))
    assert res_sc.conversation_status == ConversationStatus.COMPLETED
    assert "compare_districts" not in res_sc.tools_executed
    assert "explain_preparedness_assessment" in res_sc.tools_executed

    # Single district non-comparison question with hallucinated compare_districts -> should clarify, NOT run compare_districts
    cli_one_dist = _mock_qwen(
        '{"intents": ["compare_districts"], "arguments": {"district_a": "Udupi", "district_b": "Dakshina Kannada"}}',
    )
    orch_od = ToolCallingOrchestrator(client=cli_one_dist, registry=registry, service=service)
    res_od = asyncio.run(orch_od.process_chat(ChatRequest(message="What are the preparedness challenges in Udupi?")))
    assert res_od.conversation_status == ConversationStatus.COMPLETED
    assert res_od.tools_executed == []

    # Over-eager rescue test: empty Qwen intents on "Why is Dakshina Kannada critical?" must NOT force filter_and_rank_communities
    cli_empty = _mock_qwen('{"intents": [], "arguments": {}, "needs_clarification": false}')
    orch_empty = ToolCallingOrchestrator(client=cli_empty, registry=registry, service=service)
    res_empty = asyncio.run(orch_empty.process_chat(ChatRequest(message="What makes Dakshina Kannada different from Bengaluru?")))
    assert res_empty.conversation_status == ConversationStatus.COMPLETED
    assert "compare_districts" not in res_empty.tools_executed

    res_crit = asyncio.run(orch_empty.process_chat(ChatRequest(message="Why is cyclone readiness in Dakshina Kannada considered critical?")))
    assert res_crit.conversation_status == ConversationStatus.COMPLETED
    assert "filter_and_rank_communities" not in res_crit.tools_executed


# ==============================================================================
# 5. RELIABLE PC11 & SHRID RECOGNITION VS ARBITRARY NUMBERS
# ==============================================================================


def test_pc11_and_shrid_extraction_rejects_arbitrary_numbers(service, registry):
    """Valid PC11/SHRIDs resolve uniquely (even for ambiguous names), while dates/budgets/PIN codes do not."""
    extractor = ArgumentExtractor(service)

    # 1. Valid PC11 ID for ambiguous village name 'Siddapur' preserves exact unique '608717'
    ext_siddapur = extractor.extract_arguments("explain_preparedness_assessment", "Assess Siddapur with PC11 ID 608717")
    assert ext_siddapur.is_valid is True
    assert ext_siddapur.is_ambiguous is False
    assert ext_siddapur.parameters["identifier"] == "608717"

    # 2. Valid PC11 preceded by unrelated 6-digit number still finds real PC11 '608691'
    ext_budget_then_pc11 = extractor.extract_arguments("lookup_community", "Budget 100000 allocated for unit 608691.")
    assert ext_budget_then_pc11.is_valid is True
    assert ext_budget_then_pc11.parameters["query"] == "608691"

    # 3. Full SHRID extraction works when present in dataset
    sample_shrid = str(service.ranked_df.iloc[0]["shrid2"])
    ext_shrid = extractor.extract_arguments("explain_preparedness_assessment", f"Evaluate preparedness for {sample_shrid}.")
    assert ext_shrid.is_valid is True
    assert ext_shrid.parameters["identifier"] == sample_shrid

    # 4. Arbitrary 6-digit numbers, dates, PIN codes, and metric prefixes MUST NOT be treated as PC11 IDs
    non_id_queries = [
        "Explain assessment for PIN code 576101.",
        "What is the preparedness for date 202611?",
        "Explain assessment for budget 123456.",
        "Explain assessment for population 608691.",
        "Locate community 999999.",
        "Assess unit 2024.11.",
    ]
    for bad_q in non_id_queries[:4] + non_id_queries[5:]:
        ext_bad = extractor.extract_arguments("explain_preparedness_assessment", bad_q)
        assert ext_bad.is_valid is False, f"Falsely extracted PC11 from '{bad_q}': {ext_bad}"

    # Fake 6-digit ID 999999 must not validate in explain_preparedness_assessment
    ext_999 = extractor.extract_arguments("explain_preparedness_assessment", "Explain assessment for 999999.")
    assert ext_999.is_valid is False

    # End-to-end execution using PC11 608695 (ambiguous name Hemmadi) succeeds cleanly without AMBIGUOUS_COMMUNITY failure
    cli_pc11 = _mock_qwen(
        '{"intents": ["explain_preparedness_assessment"], "arguments": {"identifier": "608695"}}',
        synthesis="Unit 608695 (Hemmadi, Udupi) assessment retrieved.",
    )
    orch = ToolCallingOrchestrator(client=cli_pc11, registry=registry, service=service)
    res_pc11 = asyncio.run(orch.process_chat(ChatRequest(message="Explain preparedness assessment for 608695.")))
    assert res_pc11.conversation_status == ConversationStatus.COMPLETED
    assert "explain_preparedness_assessment" in res_pc11.tools_executed
    assert res_pc11.structured_evidence["explain_preparedness_assessment"]["pc11_id"] == "608695"


# ==============================================================================
# 6. AMBIGUOUS QUERIES & SPRINT 1 SAFETY GUARDRAILS REMAIN INTACT
# ==============================================================================


def test_ambiguous_queries_prefer_clarification_and_sprint1_guardrails_hold(service, registry):
    """Ambiguous domain requests clarify rather than guessing; Sprint 1 guardrails still reject invalid inputs."""
    # Ambiguous domain query without community or district -> clarifies instead of guessing a tool
    cli_amb_domain = _mock_qwen('{"intents": [], "arguments": {}, "needs_clarification": false}')
    orch = ToolCallingOrchestrator(client=cli_amb_domain, registry=registry, service=service)
    res_amb_dom = asyncio.run(orch.process_chat(ChatRequest(message="Tell me the preparedness score and vulnerability tier.")))
    assert res_amb_dom.conversation_status == ConversationStatus.COMPLETED
    assert res_amb_dom.tools_executed == []
    assert "clarify" in res_amb_dom.answer.lower() or "specify" in res_amb_dom.answer.lower()

    # Ambiguous village name -> disambiguates cleanly
    cli_siddapur = _mock_qwen('{"intents": ["explain_preparedness_assessment"], "arguments": {"identifier": "Siddapur"}}')
    orch_s = ToolCallingOrchestrator(client=cli_siddapur, registry=registry, service=service)
    res_s = asyncio.run(orch_s.process_chat(ChatRequest(message="Explain preparedness for Siddapur.")))
    assert res_s.conversation_status == ConversationStatus.COMPLETED
    assert res_s.tools_executed == []
    assert "siddapur" in res_s.answer.lower()

    # Out-of-range archetype 99 still blocked deterministically
    cli_arch99 = _mock_qwen('{"intents": ["explain_vulnerability_archetype"], "arguments": {"archetype_id": 99}}')
    orch_99 = ToolCallingOrchestrator(client=cli_arch99, registry=registry, service=service)
    res_99 = asyncio.run(orch_99.process_chat(ChatRequest(message="Explain archetype 99.")))
    assert res_99.conversation_status == ConversationStatus.COMPLETED
    assert res_99.tools_executed == []
    assert "99" in res_99.answer


# ==============================================================================
# 7. STAGE G REGRESSION TESTS (SLM-027/028/031, SLM-019, RESCUE OBSERVABILITY)
# ==============================================================================


@pytest.mark.parametrize(
    "case_id,query,expected_archetype_id",
    [
        ("SLM-027", "Explain K-Means vulnerability archetype cluster 3.", 3),
        ("SLM-028", "Describe vulnerability archetype cluster 1.", 1),
        ("SLM-031", "Explain K-Means archetype 0 corridor traits.", 0),
    ],
)
def test_stage_g_explicit_archetype_cluster_queries_do_not_false_clarify(
    service, registry, case_id, query, expected_archetype_id
):
    """SLM-027/028/031 with empty Qwen intents route to explain_vulnerability_archetype instead of false clarification."""
    cli = _mock_qwen(
        f'{{"intents": [], "arguments": {{"archetype_id": {expected_archetype_id}}}, "needs_clarification": false}}',
        synthesis=f"Cluster {expected_archetype_id} vulnerability archetype profile grounded in evidence.",
    )
    orch = ToolCallingOrchestrator(client=cli, registry=registry, service=service)
    res = asyncio.run(orch.process_chat(ChatRequest(message=query)))
    assert res.conversation_status == ConversationStatus.COMPLETED, case_id
    assert res.is_fallback is False
    assert res.intent_rescued is True
    assert res.intent_routing_mode == "deterministic_intent_rescue"
    assert res.tools_executed == ["explain_vulnerability_archetype"], case_id
    assert res.structured_evidence["explain_vulnerability_archetype"]["archetype_id"] == expected_archetype_id


def test_stage_g_vague_archetype_query_still_requires_clarification(service, registry):
    """Genuine vague archetype/cluster requests without an ID, community, or Uttara Kannada still clarify."""
    cli = _mock_qwen('{"intents": [], "arguments": {}, "needs_clarification": false}')
    orch = ToolCallingOrchestrator(client=cli, registry=registry, service=service)
    res = asyncio.run(orch.process_chat(ChatRequest(message="Tell me about vulnerability archetypes and clusters.")))
    assert res.conversation_status == ConversationStatus.COMPLETED
    assert res.tools_executed == []
    assert res.intent_rescued is False
    assert res.intent_routing_mode == "deterministic_gate"
    assert "clarify" in res.answer.lower() or "specify" in res.answer.lower()


def test_stage_g_slm_019_intervention_actions_advised_routing(service, registry):
    """SLM-019 ('actions are advised for Hullaramane') routes directly to get_intervention_recommendations."""
    cli = _mock_qwen(
        '{"intents": [], "arguments": {"query": "Hullaramane"}, "needs_clarification": false}',
        synthesis="Prioritized emergency actions for Hullaramane (PC11 602989) retrieved.",
    )
    orch = ToolCallingOrchestrator(client=cli, registry=registry, service=service)
    res = asyncio.run(
        orch.process_chat(ChatRequest(message="What emergency preparedness actions are advised for Hullaramane?"))
    )
    assert res.conversation_status == ConversationStatus.COMPLETED
    assert res.is_fallback is False
    assert res.intent_rescued is True
    assert res.intent_routing_mode == "deterministic_intent_rescue"
    assert "get_intervention_recommendations" in res.tools_executed


def test_stage_g_routing_observability_separates_autonomous_rescue_and_fallback(service, registry):
    """Telemetry and ChatResponse clearly separate autonomous_slm, deterministic_intent_rescue, gate, and fallback."""
    from src.monitoring.slm_telemetry import get_slm_prometheus_snapshot, reset_slm_runtime_state

    reset_slm_runtime_state()
    snap0 = get_slm_prometheus_snapshot()["parsing_and_routing"]
    rm0 = snap0["routing_modes"]
    ip0 = snap0["intent_parse"]

    # 1. Autonomous SLM routing
    cli_auto = _mock_qwen(
        '{"intents": ["lookup_community"], "arguments": {"query": "Karaya"}, "needs_clarification": false}',
        synthesis="Karaya is in Beltangadi taluk.",
    )
    res_auto = asyncio.run(
        ToolCallingOrchestrator(client=cli_auto, registry=registry, service=service).process_chat(
            ChatRequest(message="Where is Karaya located?")
        )
    )
    assert res_auto.intent_routing_mode == "autonomous_slm"
    assert res_auto.intent_rescued is False
    assert res_auto.is_fallback is False

    # 2. Empty SLM intent -> deterministic rescue (NOT autonomous, NOT fallback)
    cli_rescue = _mock_qwen(
        '{"intents": [], "arguments": {}, "needs_clarification": false}',
        synthesis="Comparison between Dakshina Kannada and Udupi.",
    )
    res_rescue = asyncio.run(
        ToolCallingOrchestrator(client=cli_rescue, registry=registry, service=service).process_chat(
            ChatRequest(message="Compare Dakshina Kannada and Udupi.")
        )
    )
    assert res_rescue.intent_routing_mode == "deterministic_intent_rescue"
    assert res_rescue.intent_rescued is True
    assert res_rescue.is_fallback is False
    assert res_rescue.tools_executed == ["compare_districts"]

    # 3. Genuine fallback/error behavior (Ollama connection error -> deterministic_fallback)
    cli_err = AsyncMock(spec=OllamaClient)
    cli_err.model = "qwen2.5:0.5b-instruct"
    cli_err.is_configured = MagicMock(return_value=True)
    cli_err.generate.side_effect = OllamaConnectionError("Connection refused")
    res_fb = asyncio.run(
        ToolCallingOrchestrator(client=cli_err, registry=registry, service=service).process_chat(
            ChatRequest(message="Where is Karaya located?")
        )
    )
    assert res_fb.is_fallback is True
    assert res_fb.conversation_status == ConversationStatus.FALLBACK
    assert res_fb.intent_routing_mode == "deterministic_fallback"
    assert res_fb.intent_rescued is False

    # 4. Malformed JSON -> deterministic_fallback (Stage 1 fell back to deterministic parser)
    cli_bad_json = _mock_qwen("NOT VALID JSON", synthesis="Karaya lookup summary.")
    res_bad = asyncio.run(
        ToolCallingOrchestrator(client=cli_bad_json, registry=registry, service=service).process_chat(
            ChatRequest(message="Where is Karaya located?")
        )
    )
    assert res_bad.intent_routing_mode == "deterministic_fallback"
    assert res_bad.intent_rescued is False

    snap1 = get_slm_prometheus_snapshot()["parsing_and_routing"]
    assert snap1["routing_modes"].get("autonomous_slm", 0) == rm0.get("autonomous_slm", 0) + 1
    assert snap1["routing_modes"].get("deterministic_intent_rescue", 0) == rm0.get("deterministic_intent_rescue", 0) + 1
    assert snap1["routing_modes"].get("deterministic_fallback", 0) == rm0.get("deterministic_fallback", 0) + 2
    assert snap1["intent_parse"].get("qwen_valid", 0) == ip0.get("qwen_valid", 0) + 1
    assert snap1["intent_parse"].get("qwen_empty_deterministic_rescue", 0) == ip0.get("qwen_empty_deterministic_rescue", 0) + 1


def test_stage_h_qwen_valid_not_recorded_before_stage2_rescue_and_gates_stay_separate(service, registry):
    """Unrecognized Qwen tool names rescued in Stage 2 must not emit qwen_valid; gated valid parses stay deterministic_gate."""
    from src.monitoring.slm_telemetry import get_slm_prometheus_snapshot, reset_slm_runtime_state

    reset_slm_runtime_state()
    snap0 = get_slm_prometheus_snapshot()["parsing_and_routing"]
    rm0 = snap0["routing_modes"]
    ip0 = snap0["intent_parse"]

    # 1. Qwen emits unknown tool name -> filtered to [] -> Stage-2 rescues compare_districts
    cli_unknown = _mock_qwen(
        '{"intents": ["nonexistent_tool"], "arguments": {}, "needs_clarification": false}',
        synthesis="Comparison between Dakshina Kannada and Udupi.",
    )
    res_rescued = asyncio.run(
        ToolCallingOrchestrator(client=cli_unknown, registry=registry, service=service).process_chat(
            ChatRequest(message="Compare Dakshina Kannada and Udupi.")
        )
    )
    assert res_rescued.intent_routing_mode == "deterministic_intent_rescue"
    assert res_rescued.intent_rescued is True
    assert res_rescued.tools_executed == ["compare_districts"]

    snap_mid = get_slm_prometheus_snapshot()["parsing_and_routing"]
    assert snap_mid["intent_parse"].get("qwen_valid", 0) == ip0.get("qwen_valid", 0)
    assert (
        snap_mid["intent_parse"].get("qwen_empty_deterministic_rescue", 0)
        == ip0.get("qwen_empty_deterministic_rescue", 0) + 1
    )
    assert (
        snap_mid["routing_modes"].get("deterministic_intent_rescue", 0)
        == rm0.get("deterministic_intent_rescue", 0) + 1
    )
    assert snap_mid["routing_modes"].get("autonomous_slm", 0) == rm0.get("autonomous_slm", 0)

    # 2. Qwen emits valid parse (explain_preparedness_assessment) but hits downstream deterministic validation gate
    cli_gated = _mock_qwen(
        '{"intents": ["explain_preparedness_assessment"], '
        '"arguments": {"identifier": "Atlantis"}, "needs_clarification": false}',
    )
    res_gated = asyncio.run(
        ToolCallingOrchestrator(client=cli_gated, registry=registry, service=service).process_chat(
            ChatRequest(message="Explain preparedness for village Atlantis.")
        )
    )
    assert res_gated.intent_routing_mode == "deterministic_gate"
    assert res_gated.intent_rescued is False
    assert res_gated.is_fallback is False

    snap_end = get_slm_prometheus_snapshot()["parsing_and_routing"]
    assert snap_end["intent_parse"].get("qwen_valid", 0) == ip0.get("qwen_valid", 0) + 1
    assert snap_end["routing_modes"].get("deterministic_gate", 0) == rm0.get("deterministic_gate", 0) + 1
    assert snap_end["routing_modes"].get("autonomous_slm", 0) == rm0.get("autonomous_slm", 0)


# ==============================================================================
# 8. STAGE M REGRESSION TESTS (ARCHETYPE VALIDATION & CLARIFICATION GUARDRAILS)
# ==============================================================================


@pytest.mark.parametrize("arch_id", [0, 1, 2, 3])
def test_stage_m_valid_archetype_ids_0_to_3_autonomous_and_rescued(service, registry, arch_id):
    """Valid archetype IDs 0..3 execute explain_vulnerability_archetype cleanly."""
    cli = _mock_qwen(
        f'{{"intents": ["explain_vulnerability_archetype"], '
        f'"arguments": {{"archetype_id": {arch_id}}}, "needs_clarification": false}}',
        synthesis=f"Vulnerability archetype {arch_id} profile grounded in K-Means cluster evidence.",
    )
    orch = ToolCallingOrchestrator(client=cli, registry=registry, service=service)
    res = asyncio.run(orch.process_chat(ChatRequest(message=f"Explain vulnerability archetype {arch_id}.")))
    assert res.conversation_status == ConversationStatus.COMPLETED
    assert res.is_fallback is False
    assert res.intent_routing_mode == "autonomous_slm"
    assert res.tools_executed == ["explain_vulnerability_archetype"]
    assert res.structured_evidence["explain_vulnerability_archetype"]["archetype_id"] == arch_id


@pytest.mark.parametrize("bad_id", [99, -1, 4])
@pytest.mark.parametrize(
    "qwen_payload_template",
    [
        '{{"intents": [], "arguments": {{"archetype_id": {bad_id}}}, "needs_clarification": false}}',
        (
            '{{"intents": [], "arguments": {{"archetype_id": {bad_id}}}, '
            '"needs_clarification": true, "clarification_question": "What is the vulnerability archetype number?"}}'
        ),
        (
            '{{"intents": ["explain_vulnerability_archetype"], '
            '"arguments": {{"archetype_id": {bad_id}}}, "needs_clarification": false}}'
        ),
    ],
)
def test_stage_m_invalid_archetype_ids_rejected_before_generic_clarification(
    service, registry, bad_id, qwen_payload_template
):
    """Explicit invalid archetype IDs (99, -1, 4) are rejected deterministically even if Qwen asks for clarification."""
    cli = _mock_qwen(qwen_payload_template.format(bad_id=bad_id))
    orch = ToolCallingOrchestrator(client=cli, registry=registry, service=service)
    res = asyncio.run(orch.process_chat(ChatRequest(message=f"Explain vulnerability archetype {bad_id}.")))
    assert res.conversation_status == ConversationStatus.COMPLETED
    assert res.is_fallback is False
    assert res.intent_rescued is False
    assert res.intent_routing_mode == "deterministic_gate"
    assert res.tools_executed == []
    assert str(bad_id) in res.answer
    assert "0, 1, 2, or 3" in res.answer


def test_stage_m_missing_and_ambiguous_archetype_requests_preserve_clarification(service, registry):
    """Missing archetype ID and ambiguous community archetype requests preserve clarification/disambiguation."""
    # 1. Missing archetype ID
    cli_missing = _mock_qwen('{"intents": [], "arguments": {}, "needs_clarification": false}')
    orch_missing = ToolCallingOrchestrator(client=cli_missing, registry=registry, service=service)
    res_missing = asyncio.run(orch_missing.process_chat(ChatRequest(message="Tell me about vulnerability archetype.")))
    assert res_missing.conversation_status == ConversationStatus.COMPLETED
    assert res_missing.tools_executed == []
    assert res_missing.intent_routing_mode == "deterministic_gate"
    assert "clarify" in res_missing.answer.lower() or "specify" in res_missing.answer.lower()

    # 2. Ambiguous community archetype request (Siddapur exists in multiple taluks/districts)
    cli_ambig = _mock_qwen(
        '{"intents": ["explain_vulnerability_archetype"], '
        '"arguments": {"community_identifier": "Siddapur"}, "needs_clarification": false}'
    )
    orch_ambig = ToolCallingOrchestrator(client=cli_ambig, registry=registry, service=service)
    res_ambig = asyncio.run(
        orch_ambig.process_chat(ChatRequest(message="Which vulnerability archetype does Siddapur belong to?"))
    )
    assert res_ambig.conversation_status == ConversationStatus.COMPLETED
    assert res_ambig.tools_executed == []
    assert res_ambig.intent_routing_mode == "deterministic_gate"
    assert "siddapur" in res_ambig.answer.lower()


def test_stage_m_legitimate_clarification_without_invalid_args_preserved(service, registry):
    """Legitimate model clarification without supplied invalid arguments is returned cleanly."""
    cli_clar = _mock_qwen(
        '{"intents": [], "arguments": {}, "needs_clarification": true, '
        '"clarification_question": "Which coastal Karnataka village or district would you like assessed?"}'
    )
    orch = ToolCallingOrchestrator(client=cli_clar, registry=registry, service=service)
    res = asyncio.run(orch.process_chat(ChatRequest(message="Tell me the preparedness score.")))
    assert res.conversation_status == ConversationStatus.COMPLETED
    assert res.is_fallback is False
    assert res.tools_executed == []
    assert res.intent_routing_mode == "deterministic_gate"
    assert res.answer == "Which coastal Karnataka village or district would you like assessed?"
