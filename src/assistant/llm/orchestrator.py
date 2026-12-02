"""Tool-calling conversational orchestrator for the Cyclone Preparedness Assistant.

Manages:
- The full multi-turn conversation turn cycle backed by local self-hosted Qwen 2.5 (Ollama).
- Prompt-grounded tool invocation detection, argument validation, and controlled execution.
- Prevention of infinite tool loops (strictly capped at 4 rounds and 8 executions per turn).
- Automatic deterministic fallback when Ollama is unconfigured or unreachable.
"""

import json
import logging
import re
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union
from pydantic import ValidationError

if TYPE_CHECKING:
    from src.assistant.decision_support import DecisionSupportService
    from src.assistant.tools.argument_extractor import ArgumentExtractor
    from src.assistant.safety.refusal_gate import RefusalGate
from src.assistant.llm.client import (
    OllamaClient,
    OllamaClientError,
    OllamaConnectionError,
    OllamaResponseError,
    OllamaTimeoutError,
    get_default_llm_client,
)
from src.monitoring.slm_telemetry import (
    record_assistant_turn,
    record_fallback_activation,
    record_intent_parse_outcome,
    record_intent_routing_mode,
    record_json_parse_result,
    record_pipeline_stage_latencies,
    record_slm_inference,
    record_tool_execution,
    slm_stage_context,
)
from src.assistant.llm.prompts import (
    SCIENTIFIC_PRECEDENCE_DISCLAIMER,
    SYSTEM_INSTRUCTION,
    format_ambiguous_community_response,
    format_band_filter_response,
    format_community_assessment_response,
    format_deterministic_fallback_response,
    format_district_comparison_response,
    format_unsupported_query_response,
    format_uttara_kannada_fallback_response,
)
from src.assistant.llm.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ConversationStatus,
    MessageRole,
    QwenIntentParse,
    ToolExecutionRecord,
)
from src.assistant.tools.community import DISTRICT_CANONICAL, VALID_DISTRICTS
from src.assistant.tools.regional import VALID_PRIORITY_BANDS
from src.assistant.tools.registry import ToolRegistry, get_default_registry

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 4
MAX_TOTAL_TOOL_CALLS = 8


def audit_and_guard_answer(answer: str, structured_evidence: Optional[Dict[str, Any]]) -> str:
    """Audit LLM-generated prose against deterministic ground truth.

    If an authoritative preparedness assessment was executed during this turn,
    verifies that the model does not omit or contradict the authoritative AHP score
    or priority band. If omission or contradiction is detected, appends an explicit
    deterministic reconciliation block to prevent operational misrepresentation.
    """
    if not structured_evidence or not isinstance(structured_evidence, dict):
        return answer

    assessment = structured_evidence.get("explain_preparedness_assessment")
    if not isinstance(assessment, dict):
        return answer

    ahp_data = assessment.get("deterministic_ahp")
    prio_data = assessment.get("operational_prioritization")
    score = ahp_data.get("preparedness_score") if isinstance(ahp_data, dict) else None
    band = prio_data.get("priority_band") if isinstance(prio_data, dict) else None
    c_name = assessment.get("community_name") or assessment.get("name", "Community")

    if score is not None and band is not None:
        score_2dec = f"{score:.2f}"
        score_1dec = f"{score:.1f}"
        band_raw = str(band).strip()
        band_clean = band_raw.replace("BAND_", "Band ").replace("_", " ")

        score_in_answer = score_2dec in answer or score_1dec in answer
        band_in_answer = band_raw.lower() in answer.lower() or band_clean.lower() in answer.lower()

        if not (score_in_answer and band_in_answer):
            reconciliation = (
                f"\n\n---\n**Authoritative Metric Verification (Deterministic Ground Truth):**\n"
                f"- **Community:** {c_name}\n"
                f"- **Authoritative AHP Score:** `{score_2dec} / 100.0`\n"
                f"- **Priority Classification:** `{band_raw}`\n"
                f"*Governance Note: Deterministic AHP scores and priority bands maintain absolute operational precedence.*"
            )
            return answer + reconciliation

    return answer


def _clean_evidence_for_prompt(evidence: Any) -> Any:
    """Strip repetitive legal boilerplate from evidence dictionary for prompt brevity."""
    if isinstance(evidence, dict):
        return {
            k: _clean_evidence_for_prompt(v)
            for k, v in evidence.items()
            if k not in ("scientific_precedence_mandate", "disclaimer", "eligibility_rule")
        }
    elif isinstance(evidence, list):
        return [_clean_evidence_for_prompt(x) for x in evidence]
    return evidence


def _prepare_evidence_for_synthesis(structured_evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Build a compact, lossless synthesis payload without redundant boilerplate or duplicated metadata."""
    cleaned = _clean_evidence_for_prompt(structured_evidence)
    if not isinstance(cleaned, dict):
        return {}

    # Deduplicate repeated community header keys when assessment + intervention advisories are paired
    if "explain_preparedness_assessment" in cleaned and isinstance(cleaned.get("get_intervention_recommendations"), dict):
        adv_copy = dict(cleaned["get_intervention_recommendations"])
        for redundant_k in ("community_name", "pc11_id", "shrid2", "district_name", "subdistrict_name"):
            adv_copy.pop(redundant_k, None)
        cleaned["get_intervention_recommendations"] = adv_copy

    for tool_k, tool_v in list(cleaned.items()):
        if isinstance(tool_v, dict):
            # Omit False warning flags while always preserving True integrity/warning flags
            if tool_v.get("data_integrity_warning") is False:
                tool_v.pop("data_integrity_warning", None)
            if tool_v.get("has_unverified_indicators") is False:
                tool_v.pop("has_unverified_indicators", None)

    return cleaned


def _select_synthesis_num_predict(structured_evidence: Dict[str, Any]) -> int:
    """Choose a bounded output token ceiling tailored to tool complexity without truncating evidence."""
    keys = set(structured_evidence.keys())
    if keys == {"lookup_community"}:
        return 140
    if keys <= {"compare_districts", "analyze_infrastructure_and_exposure", "explain_vulnerability_archetype", "get_intervention_recommendations"}:
        return 220
    return 260


QWEN_SYSTEM_INSTRUCTION = (
    "You are CycloneLM, an AI technical assistant for coastal Karnataka cyclone preparedness intelligence. "
    "Your duty is to assist District Disaster Management Authorities (DDMAs) and emergency planners "
    "by formulating objective, grounded briefing memos using EXCLUSIVELY the provided deterministic evidence.\n\n"
    "STRICT INVARIANTS:\n"
    "1. Base all statements, scores, ranks, and priority tiers strictly on the provided evidence.\n"
    "2. Always cite the exact authoritative AHP preparedness score (0.0 to 100.0) and exact priority band "
    "(Band 1 Critical, Band 2 Specialized, Band 3 Moderate, or Band 4 Adequate) from the evidence. Never alter or contradict them.\n"
    "3. Never invent live weather forecasts, wind speeds, shelter vacancy, hospital bed counts, or road conditions.\n"
    "4. Logistic Regression tiers are empirical surrogate classifications approximating AHP boundaries on Census 2011 indicators, "
    "not physical cyclone hazard risk or casualty forecasts.\n"
    "5. If information is unrecorded in the evidence, explicitly state that it is unrecorded."
)


class ToolCallingOrchestrator:
    """Orchestrates multi-turn conversation and deterministic tool-calling with LLMs."""

    def __init__(
        self,
        client: Optional[OllamaClient] = None,
        registry: Optional[ToolRegistry] = None,
        service: Optional[DecisionSupportService] = None,
        max_rounds: int = MAX_TOOL_ROUNDS,
        max_tool_calls: int = MAX_TOTAL_TOOL_CALLS,
    ) -> None:
        """Initialize orchestrator with tool registry and LLM client."""
        if service is None:
            from src.assistant.decision_support import DecisionSupportService
            self.service = DecisionSupportService()
        else:
            self.service = service
        self.registry = registry or get_default_registry(service=self.service)
        self.client = client or get_default_llm_client()
        self.max_rounds = max_rounds
        self.max_tool_calls = max_tool_calls
        self._refusal_gate: Optional["RefusalGate"] = None
        self._argument_extractor: Optional["ArgumentExtractor"] = None

    @property
    def refusal_gate(self) -> Any:
        """Lazy-loaded RefusalGate for dynamic live telemetry checks with lightweight fallback."""
        if self._refusal_gate is None:
            try:
                from src.assistant.safety.refusal_gate import RefusalGate
                self._refusal_gate = RefusalGate()
            except Exception as err:
                logger.warning("RefusalGate load error (%s); initializing default RefusalGate.", err)
                from src.assistant.safety.refusal_gate import RefusalGate
                self._refusal_gate = RefusalGate()
        return self._refusal_gate

    @property
    def argument_extractor(self) -> Any:
        """Lazy-loaded ArgumentExtractor for entity resolution and Pydantic validation."""
        if self._argument_extractor is None:
            from src.assistant.tools.argument_extractor import ArgumentExtractor
            self._argument_extractor = ArgumentExtractor(service=self.service)
        return self._argument_extractor


    async def _execute_deterministic_fallback(
        self,
        request: ChatRequest,
        reason: str,
        tool_records: List[ToolExecutionRecord],
        tools_executed: List[str],
        start_time: float,
    ) -> ChatResponse:
        """Execute deterministic fallback by identifying intent and executing verified tools."""
        logger.info(f"Activating deterministic fallback. Reason: {reason}")
        structured_evidence: Dict[str, Any] = {}
        query_text = request.message.strip()
        query_lower = query_text.lower()

        def _call_tool(tool_name: str, args: Dict[str, Any]) -> Any:
            """Execute a tool through registry and record timing and telemetry."""
            t0 = time.perf_counter()
            res = self.registry.execute(tool_name, args)
            dur = round((time.perf_counter() - t0) * 1000, 2)
            record_tool_execution(tool_name, res.success)
            summary = res.metadata.get("summary") or f"Status: {'ok' if res.success else 'error'}"
            tool_records.append(
                ToolExecutionRecord(
                    tool_name=tool_name,
                    arguments=args,
                    success=res.success,
                    execution_time_ms=dur,
                    result_summary=summary,
                    error=res.error,
                    error_type=res.error_type,
                )
            )
            tools_executed.append(tool_name)
            return res

        # Multi-turn context resolution from conversation history
        prior_districts: List[str] = []
        prior_community: Optional[str] = None

        df_villages = self.service.ranked_df
        all_village_names = set(df_villages["village_name"].str.strip().str.lower().unique())

        # Step 1: Scan user messages first for explicitly mentioned districts/communities
        for prior_msg in reversed(request.conversation_history or []):
            p_content = prior_msg.content or ""
            p_lower = p_content.lower()

            if prior_msg.role == MessageRole.USER:
                if len(prior_districts) < 2:
                    for d_name in ["Dakshina Kannada", "Udupi", "Uttara Kannada"]:
                        if (
                            d_name.lower() in p_lower
                            or (d_name == "Dakshina Kannada" and re.search(r"\bdk\b", p_lower))
                            or (d_name == "Uttara Kannada" and re.search(r"\buk\b", p_lower))
                        ) and d_name not in prior_districts:
                            prior_districts.append(d_name)

                if not prior_community:
                    pc11_m = re.search(r"\b\d{6}\b", p_content)
                    shrid_m = re.search(r"\b\d{2}-\d{2}-\d{3}-\d{5}-\d{6}\b", p_content)
                    if pc11_m:
                        prior_community = pc11_m.group(0)
                    elif shrid_m:
                        prior_community = shrid_m.group(0)
                    else:
                        for v_name in sorted(all_village_names, key=len, reverse=True):
                            if len(v_name) >= 3 and re.search(r"\b" + re.escape(v_name) + r"\b", p_lower):
                                prior_community = v_name
                                break

        # Step 2: Fallback to structured headers in assistant messages if user messages were generic
        if len(prior_districts) < 2 or not prior_community:
            for prior_msg in reversed(request.conversation_history or []):
                p_content = prior_msg.content or ""
                if len(prior_districts) < 2:
                    m_comp = re.search(r"### District Comparative Analysis:\s*([A-Za-z\s]+)\s+vs\.\s+([A-Za-z\s]+)", p_content)
                    if m_comp:
                        prior_districts = [m_comp.group(1).strip(), m_comp.group(2).strip()]
                if not prior_community:
                    m_prof = re.search(r"#### Community Profile:\s*([A-Za-z\s\(\)]+)", p_content)
                    if m_prof:
                        raw_cname = m_prof.group(1).split("(")[0].strip()
                        if raw_cname.lower() in all_village_names:
                            prior_community = raw_cname

        # INTENT DETECTION 1: District Comparison
        districts_found = []
        if "dakshina kannada" in query_lower or re.search(r"\bdk\b", query_lower):
            districts_found.append("Dakshina Kannada")
        if "udupi" in query_lower:
            districts_found.append("Udupi")
        if "uttara kannada" in query_lower or re.search(r"\buk\b", query_lower):
            districts_found.append("Uttara Kannada")

        if len(districts_found) < 2 and len(prior_districts) == 2:
            is_comp_followup = any(
                w in query_lower
                for w in [
                    "compare", "comparison", "versus", "vs", "difference", "between",
                    "which district", "more band", "higher score", "lower score",
                    "average ahp", "ahp score", "average score", "band 1"
                ]
            )
            if is_comp_followup:
                districts_found = list(prior_districts)

        is_compare_query = (
            any(w in query_lower for w in ["compare", "comparison", "versus", "vs", "difference", "between", "which district", "more band", "average ahp"])
            and len(districts_found) >= 2
        ) or len(districts_found) == 2

        if is_compare_query and len(districts_found) >= 2:
            dist_a = districts_found[0]
            dist_b = districts_found[1]
            res_comp = _call_tool("compare_districts", {"district_a": dist_a, "district_b": dist_b})
            if res_comp.success and res_comp.data:
                structured_evidence["compare_districts"] = res_comp.data
                answer_text = format_district_comparison_response(res_comp.data, query_text)
            else:
                answer_text = f"Failed to compare districts: {res_comp.error}"

        # INTENT DETECTION 2: Priority Band Filtering & Ranking
        elif any(w in query_lower for w in ["find", "list", "show", "rank", "filter", "display", "get"]) and any(
            b in query_lower for b in ["band 1", "band 2", "band 3", "band 4", "critical", "specialized", "moderate", "adequate"]
        ):
            target_band = None
            if "band 1" in query_lower or "critical" in query_lower:
                target_band = "BAND_1_CRITICAL"
            elif "band 2" in query_lower or "specialized" in query_lower:
                target_band = "BAND_2_SPECIALIZED"
            elif "band 3" in query_lower or "moderate" in query_lower:
                target_band = "BAND_3_MODERATE"
            elif "band 4" in query_lower or "adequate" in query_lower:
                target_band = "BAND_4_ADEQUATE"

            target_dist = districts_found[0] if len(districts_found) == 1 else None
            args_filter: Dict[str, Any] = {"limit": 10}
            if target_band:
                args_filter["priority_band"] = target_band
            if target_dist:
                args_filter["district"] = target_dist

            res_filter = _call_tool("filter_and_rank_communities", args_filter)
            if res_filter.success and res_filter.data:
                structured_evidence["filter_and_rank_communities"] = res_filter.data
                answer_text = format_band_filter_response(res_filter.data, query_text)
            else:
                answer_text = f"Failed to filter communities: {res_filter.error}"

        # INTENT DETECTION 3: Uttara Kannada Fallback Methodology
        elif ("uttara kannada" in query_lower or re.search(r"\buk\b", query_lower)) and any(
            w in query_lower for w in ["fallback", "methodology", "unassigned", "clustering", "k-means", "sector", "three-sector", "3-sector"]
        ):
            res_arch = _call_tool("explain_vulnerability_archetype", {"community_identifier": "Bappalgundi"})
            reg_summary = self.service.get_regional_decision_summary()
            if res_arch.success and res_arch.data:
                structured_evidence["explain_vulnerability_archetype"] = res_arch.data
                answer_text = format_uttara_kannada_fallback_response(res_arch.data, query_text, reg_summary)
            else:
                answer_text = f"Failed to retrieve fallback methodology: {res_arch.error}"

        # INTENT DETECTION 4: Community Lookup & Preparedness Assessment
        else:
            target_community = request.community_identifier
            if not target_community:
                pc11_match = re.search(r"\b\d{6}\b", query_text)
                shrid_match = re.search(r"\b\d{2}-\d{2}-\d{3}-\d{5}-\d{6}\b", query_text)
                if pc11_match:
                    target_community = pc11_match.group(0)
                elif shrid_match:
                    target_community = shrid_match.group(0)
                else:
                    for v_name in sorted(all_village_names, key=len, reverse=True):
                        if len(v_name) >= 3 and re.search(r"\b" + re.escape(v_name) + r"\b", query_lower):
                            target_community = v_name
                            break

            if not target_community and prior_community:
                is_comm_followup = any(
                    w in query_lower
                    for w in [
                        "infrastructure", "indicator", "score", "contribute", "why", "intervention",
                        "recommend", "advisory", "action", "hazard", "shelter", "hospital", "phc",
                        "road", "water", "archetype", "cluster", "band", "rank", "access", "transit",
                        "health", "demographic", "exposure", "assess"
                    ]
                )
                if is_comm_followup:
                    target_community = prior_community

            if target_community:
                res_lookup = _call_tool("lookup_community", {"query": target_community, "limit": 10})
                if res_lookup.success and res_lookup.data:
                    matches = res_lookup.data.get("matches", [])
                    total_matches = res_lookup.data.get("total_matches", len(matches))

                    if total_matches == 0:
                        answer_text = (
                            f"Administrative unit '{target_community}' was not found in the coastal Karnataka study area "
                            "(1,879 surveyed units). Please verify the spelling or provide a Census PC11 ID (e.g. `608691`)."
                        )
                    elif total_matches > 1:
                        answer_text = format_ambiguous_community_response(target_community, matches)
                    else:
                        match_row = matches[0]
                        resolved_id = str(match_row.get("pc11_id") or match_row.get("shrid2") or target_community)

                        res_eval = _call_tool("explain_preparedness_assessment", {"identifier": resolved_id})
                        if res_eval.success and res_eval.data:
                            structured_evidence["explain_preparedness_assessment"] = res_eval.data

                        res_infra = _call_tool("analyze_infrastructure_and_exposure", {"identifier": resolved_id})
                        if res_infra.success and res_infra.data:
                            structured_evidence["analyze_infrastructure_and_exposure"] = res_infra.data

                        res_adv = _call_tool("get_intervention_recommendations", {"identifier": resolved_id})
                        if res_adv.success and res_adv.data:
                            structured_evidence["get_intervention_recommendations"] = res_adv.data

                        eval_data = res_eval.data if res_eval.success else None
                        infra_data = res_infra.data if res_infra.success else None
                        adv_data = res_adv.data.get("advisories", []) if res_adv.success and res_adv.data else None
                        answer_text = format_community_assessment_response(eval_data, adv_data, query_text, reason, infra_data)
                else:
                    if res_lookup.error_type == "AMBIGUOUS_COMMUNITY":
                        candidates = res_lookup.data.get("candidates", []) if res_lookup.data else []
                        answer_text = format_ambiguous_community_response(target_community, candidates)
                    else:
                        answer_text = f"Community resolution error: {res_lookup.error}"
            else:
                answer_text = format_unsupported_query_response(query_text)

        total_duration = round((time.perf_counter() - start_time) * 1000, 2)

        record_intent_parse_outcome("deterministic_fallback", validated_tools=tools_executed)
        record_intent_routing_mode("deterministic_fallback")
        record_fallback_activation("unconfigured")
        record_assistant_turn(
            outcome="deterministic_fallback",
            query_length=len(request.message),
            tools_executed=tools_executed,
        )

        return ChatResponse(
            answer=answer_text,
            tools_executed=tools_executed,
            tool_records=tool_records,
            structured_evidence=structured_evidence if structured_evidence else None,
            is_fallback=True,
            fallback_reason=reason,
            intent_routing_mode="deterministic_fallback",
            intent_rescued=False,
            conversation_status=ConversationStatus.FALLBACK,
            model_name="deterministic-fallback",
            total_duration_ms=total_duration,
            scientific_precedence_note=SCIENTIFIC_PRECEDENCE_DISCLAIMER,
        )

    _PLURAL_LIST_CUES = (
        "list ",
        "list all",
        "show all",
        "show me all",
        "filter ",
        "rank ",
        "top ",
        "which communities",
        "which villages",
        "communities in",
        "villages in",
        "units in",
    )

    _COMPARE_STRONG_CUES = ("compare", "comparison", "versus", "vs")
    _COMPARE_WEAK_CUES = ("difference", "differences", "between")

    def _infer_community_intent(self, query: str) -> str:
        """Infer the most appropriate single-community tool from the user's stated objective."""
        q_lower = query.lower()

        is_location_lookup = (
            any(w in q_lower for w in ("where is", "where's", "locate", "lookup", "look up", "what district", "which district", "which taluk", "identify community", "pc11 id of", "shrid of"))
            or (
                any(w in q_lower for w in ("find ", "find the community"))
                and not any(w in q_lower for w in ("band ", "critical", "moderate", "adequate", "communities", "villages", "rank", "top "))
            )
        )
        if is_location_lookup:
            return "lookup_community"

        has_archetype_cue = any(
            w in q_lower
            for w in ("archetype", "cluster", "clustering", "k-means", "kmeans", "fallback", "unassigned", "3-sector", "three-sector")
        )
        if has_archetype_cue:
            return "explain_vulnerability_archetype"

        has_intervention_cue = any(
            w in q_lower
            for w in (
                "intervention",
                "interventions",
                "recommend",
                "recommendation",
                "recommendations",
                "policy",
                "advisory",
                "advisories",
                "advised",
                "checklist",
                "action plan",
                "actions",
                "what actions",
                "which actions",
                "prioritize",
                "mitigat",
            )
        )
        has_infra_cue = any(
            w in q_lower
            for w in (
                "infrastructure",
                "exposure",
                "pucca",
                "road",
                "roads",
                "hospital",
                "phc",
                "clinic",
                "shelter",
                "shelters",
                "coastal distance",
                "distance to coast",
                "proximity to coast",
                "coast distance",
                "elevation",
                "drinking water",
                "water access",
                "tauktae",
                "demographic",
                "population density",
                "facility distribution",
                "facilities",
            )
        )

        if has_infra_cue and not has_intervention_cue:
            return "analyze_infrastructure_and_exposure"
        if has_intervention_cue:
            return "get_intervention_recommendations"
        return "explain_preparedness_assessment"

    def _deterministic_intent_parse(
        self,
        query: str,
        community_hint: Optional[str] = None,
    ) -> QwenIntentParse:
        """Rule-based fallback intent and argument parser when Qwen parsing is unavailable or malformed."""
        q_lower = query.lower()
        districts_found = self.argument_extractor._extract_all_districts(query)
        has_strong_cmp = any(w in q_lower for w in self._COMPARE_STRONG_CUES)
        has_any_cmp = has_strong_cmp or any(w in q_lower for w in self._COMPARE_WEAK_CUES)

        # 1. Explicit district comparison check (never hijack 0-district or single-community questions)
        if (len(districts_found) >= 2 and has_any_cmp) or (len(districts_found) == 1 and has_strong_cmp):
            da = districts_found[0]
            if len(districts_found) >= 2:
                return QwenIntentParse(
                    intents=["compare_districts"],
                    arguments={"district_a": da, "district_b": districts_found[1]},
                )
            return QwenIntentParse(
                intents=["compare_districts"],
                arguments={"district_a": da},
                needs_clarification=True,
                clarification_question=f"Comparison requires two districts. Please specify the second district to compare with {da}.",
            )

        # 2. Community lookup/assessment/infrastructure/intervention/archetype resolution FIRST
        # so named community queries mentioning "band" or "critical" do not collapse into filter_and_rank_communities.
        found_comm, _, _ = self.argument_extractor._find_community_in_text(query)
        comm_cand = found_comm
        if not comm_cand and community_hint:
            hint_str = str(community_hint).strip()
            hint_low = hint_str.lower()
            if (
                hint_low in self.argument_extractor.village_index
                or hint_low in self.argument_extractor.pc11_index
                or hint_str in self.argument_extractor.shrid_index
            ):
                comm_cand = hint_str

        is_plural_list = any(cue in q_lower for cue in self._PLURAL_LIST_CUES)
        if comm_cand and not is_plural_list:
            # Guard against treating bare "Udupi" district name in regional queries as town "Udupi (CMC + OG)"
            if not (comm_cand.lower().startswith("udupi") and "udupi" in q_lower and "cmc" not in q_lower and len(districts_found) >= 1 and any(b in q_lower for b in ("band ", "communities", "villages", "rank", "top "))):
                primary_intent = self._infer_community_intent(query)
                arg_key = (
                    "query"
                    if primary_intent == "lookup_community"
                    else "community_identifier"
                    if primary_intent == "explain_vulnerability_archetype"
                    else "identifier"
                )
                return QwenIntentParse(
                    intents=[primary_intent],
                    arguments={arg_key: comm_cand},
                )

        # 3. Uttara Kannada fallback / clustering methodology or explicit archetype ID check
        if (
            "uttara kannada" in q_lower
            and any(w in q_lower for w in ("fallback", "methodology", "unassigned", "clustering", "k-means", "three-sector", "3-sector"))
        ) or re.search(r"\b(?:archetype|cluster)\s+-?\d+\b", q_lower):
            args: Dict[str, Any] = {}
            arch_match = re.search(r"\b(?:archetype|cluster)\s+(-?\d+)\b", q_lower)
            if arch_match:
                args["archetype_id"] = int(arch_match.group(1))
            elif "uttara kannada" in q_lower:
                args["community_identifier"] = "Bappalgundi"
            return QwenIntentParse(
                intents=["explain_vulnerability_archetype"],
                arguments=args,
            )

        # 4. Priority Band & multi-community filtering/ranking check
        band_int_map = {
            1: "BAND_1_CRITICAL",
            2: "BAND_2_SPECIALIZED",
            3: "BAND_3_MODERATE",
            4: "BAND_4_ADEQUATE",
        }
        matched_band: Optional[str] = None
        for band_num in [1, 2, 3, 4]:
            if f"band {band_num}" in q_lower or (
                is_plural_list
                and (
                    (band_num == 1 and "critical" in q_lower)
                    or (band_num == 2 and "specialized" in q_lower)
                    or (band_num == 3 and "moderate" in q_lower)
                    or (band_num == 4 and "adequate" in q_lower)
                )
            ):
                matched_band = band_int_map[band_num]
                break

        has_ranking_cue = is_plural_list or bool(re.search(r"\btop\s+\d+\b", q_lower))
        if matched_band or (has_ranking_cue and (districts_found or any(w in q_lower for w in ("preparedness", "coast", "shelter", "medical", "population", "band")))):
            filter_args: Dict[str, Any] = {}
            if matched_band:
                filter_args["priority_band"] = matched_band
            if len(districts_found) == 1:
                filter_args["district"] = districts_found[0]
            return QwenIntentParse(
                intents=["filter_and_rank_communities"],
                arguments=filter_args,
            )

        DOMAIN_KEYWORDS = {
            "cyclone", "disaster", "preparedness", "vulnerability", "hazard", "risk",
            "karnataka", "dakshina", "udupi", "uttara", "coastal", "village", "district",
            "ahp", "tier", "band", "shelter", "hospital", "pucca", "kutcha", "flood",
            "tsunami", "infrastructure", "exposure", "evacuation", "archetype", "cluster",
            "score", "assessment", "rank", "intervention", "ddma", "ksdma", "capacity",
        }
        has_domain_context = any(kw in q_lower for kw in DOMAIN_KEYWORDS)
        if has_domain_context:
            return QwenIntentParse(
                intents=[],
                arguments={},
                needs_clarification=True,
                clarification_question="Query is ambiguous or missing a specific community, PC11 ID, or district. Please clarify what unit or comparison you want.",
            )

        return QwenIntentParse(
            intents=[],
            arguments={},
            needs_clarification=False,
            clarification_question=None,
        )

    _EXPLICIT_ARCHETYPE_ID_RE = re.compile(
        r"\b(?:archetype|cluster)(?:\s*(?:#|id|number|no\.?)\s*|\s*[:=]\s*|\s+)(-?\d+)\b"
    )

    @classmethod
    def _has_explicit_archetype_id(cls, query_lower: str) -> bool:
        return bool(cls._EXPLICIT_ARCHETYPE_ID_RE.search(query_lower))

    def _check_explicit_invalid_archetype_id(
        self,
        query_text: str,
        clarification_question: Optional[str] = None,
    ) -> Optional[str]:
        """Reject out-of-range explicit archetype/cluster IDs before returning a generic clarification."""
        if "outside the scope" in (clarification_question or "").lower():
            return None
        if not self._has_explicit_archetype_id(query_text.lower()):
            return None
        ext_res = self.argument_extractor.extract_arguments("explain_vulnerability_archetype", query_text)
        if not ext_res.is_valid and ext_res.parameters.get("archetype_id") is not None:
            return ext_res.validation_error
        return None

    async def _parse_query_intent_with_qwen(
        self,
        query: str,
        community_hint: Optional[str] = None,
    ) -> QwenIntentParse:
        """Query Qwen via Ollama to identify required tools and structured arguments."""
        prompt = (
            "You are the CYCLONE INTEL intent understanding engine.\n"
            "Analyze the user query and select ONLY the deterministic tool(s) needed to fulfill the user's objective.\n\n"
            "Available Deterministic Tools:\n"
            "1. lookup_community: Locate or identify a specific village by name, 6-digit Census PC11 ID, or SHRID (e.g. 'Where is Karaya', 'Locate community 608691'). "
            "Arguments: query (str), district (str, optional).\n"
            "2. explain_preparedness_assessment: Explain the composite AHP preparedness score (0-100), 4-band tier, domain breakdown, or surrogate concordance for ONE named community/PC11 ID. "
            "Argument: identifier (str).\n"
            "3. analyze_infrastructure_and_exposure: Inspect physical infrastructure presence/distribution and hazard exposure (coastal distance, elevation, hospitals, PHCs, shelters, pucca roads, water access) for ONE community/PC11 ID. "
            "Argument: identifier (str).\n"
            "4. get_intervention_recommendations: Recommend prioritized operational advisories, mitigation actions, or DDMA checklists for ONE community/PC11 ID. "
            "Argument: identifier (str).\n"
            "5. explain_vulnerability_archetype: Explain K-Means clusters (0-3) or why Uttara Kannada units are unassigned under the 3-sector fallback methodology. "
            "Arguments: archetype_id (int 0-3, optional), community_identifier (str, optional).\n"
            "6. filter_and_rank_communities: List, filter, or rank MULTIPLE communities by priority band (1-4), district, or metric (e.g. 'Top 5 Band 1 villages in Udupi'). "
            "Arguments: priority_band (int 1-4 or string, optional), district (str, optional), limit (int, optional).\n"
            "7. compare_districts: Compare TWO coastal districts side by side ('Dakshina Kannada', 'Udupi', 'Uttara Kannada'). "
            "Arguments: district_a (str), district_b (str).\n\n"
            "Routing & Disambiguation Rules:\n"
            "- Select the best matching tool name in 'intents' for every coastal Karnataka preparedness query.\n"
            "- If locating a village or PC11 ID, choose 'lookup_community'.\n"
            "- If asking for AHP preparedness score, priority band, or assessment of a community, choose 'explain_preparedness_assessment'.\n"
            "- If asking about shelters, roads, hospitals, PHCs, water, elevation, or coastal exposure of a community, choose 'analyze_infrastructure_and_exposure'.\n"
            "- If asking for interventions, policy actions, or advisories for a community, choose 'get_intervention_recommendations'.\n"
            "- If asking about K-Means clusters/archetypes or Uttara Kannada fallback methodology, choose 'explain_vulnerability_archetype'.\n"
            "- If listing or ranking multiple communities by priority band or district, choose 'filter_and_rank_communities'.\n"
            "- If comparing two coastal districts, choose 'compare_districts'.\n"
            "- If completely unrelated to cyclone preparedness in coastal Karnataka, set 'needs_clarification': true.\n\n"
            "Return ONLY valid JSON matching this schema (include ONLY keys supported by the chosen tool):\n"
            "{\n"
            '  "intents": ["tool_name"],\n'
            '  "arguments": {},\n'
            '  "needs_clarification": false,\n'
            '  "clarification_question": null\n'
            "}\n\n"
            f'User Query: "{query}"\n'
        )
        if community_hint:
            prompt += f'Context Community: "{community_hint}"\n'

        t_gen = time.perf_counter()
        raw_prev_seq = getattr(self.client, "_slm_metric_seq", None)
        prev_seq = raw_prev_seq if isinstance(raw_prev_seq, int) else None
        try:
            with slm_stage_context("intent_extraction"):
                raw = await self.client.generate(
                    prompt=prompt,
                    system="You are a strict JSON intent parsing engine. Return valid JSON only, without commentary.",
                    temperature=0.0,
                    num_predict=180,
                    repeat_penalty=1.15,
                )
            gen_elapsed = time.perf_counter() - t_gen
            curr_seq = getattr(self.client, "_slm_metric_seq", None)
            if prev_seq is None or not isinstance(curr_seq, int) or curr_seq == prev_seq:
                record_slm_inference(
                    stage="intent_extraction",
                    status="success",
                    duration_seconds=gen_elapsed,
                    model_name=getattr(self.client, "model", None),
                )
        except Exception as exc:
            gen_elapsed = time.perf_counter() - t_gen
            curr_seq = getattr(self.client, "_slm_metric_seq", None)
            if isinstance(exc, OllamaTimeoutError):
                status_kind = "timeout"
                fb_reason = "timeout"
            elif isinstance(exc, OllamaConnectionError):
                status_kind = "unavailable"
                fb_reason = "connection_error"
            elif isinstance(exc, OllamaResponseError):
                status_kind = "response_error"
                fb_reason = "response_error"
            else:
                status_kind = "error"
                fb_reason = "intent_parse_error"

            if prev_seq is None or not isinstance(curr_seq, int) or curr_seq == prev_seq:
                record_slm_inference(
                    stage="intent_extraction",
                    status=status_kind,
                    duration_seconds=gen_elapsed,
                    model_name=getattr(self.client, "model", None),
                )
            record_intent_parse_outcome("qwen_error_fallback")
            record_fallback_activation(fb_reason)
            logger.warning(f"Qwen intent parsing failed ({exc}); falling back to deterministic parser.")
            fb_parse = self._deterministic_intent_parse(query, community_hint)
            fb_parse.parse_fallback_reason = str(exc)
            fb_parse.intent_routing_mode = "deterministic_fallback"
            fb_parse.raw_qwen_intents = None
            return fb_parse

        try:
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
                cleaned = re.sub(r"\s*```$", "", cleaned)
            parsed = json.loads(cleaned)
            parse_obj = QwenIntentParse.model_validate(parsed)
            parse_obj.raw_qwen_intents = list(parse_obj.intents)
            record_json_parse_result(True)
        except Exception as exc:
            record_json_parse_result(False)
            record_intent_parse_outcome("qwen_invalid_fallback")
            record_fallback_activation("json_parse_error")
            logger.warning(f"Qwen intent JSON validation failed ({exc}); falling back to deterministic parser.")
            fb_parse = self._deterministic_intent_parse(query, community_hint)
            fb_parse.parse_fallback_reason = f"json_parse_error: {type(exc).__name__}"
            fb_parse.intent_routing_mode = "deterministic_fallback"
            fb_parse.raw_qwen_intents = None
            return fb_parse

        # Sanity validation for 0.5B model intent resolution:
        q_lower = query.lower()
        districts_in_query = self.argument_extractor._extract_all_districts(query)
        has_strong_cmp = any(w in q_lower for w in self._COMPARE_STRONG_CUES)
        comp_cue = has_strong_cmp or any(w in q_lower for w in self._COMPARE_WEAK_CUES)
        is_plural_list = any(cue in q_lower for cue in self._PLURAL_LIST_CUES) or bool(re.search(r"\btop\s+\d+\b", q_lower))

        # 1. Anti compare_districts schema-gravity: strip unless grounded comparison between coastal districts
        if "compare_districts" in parse_obj.intents:
            valid_cmp = (
                (len(districts_in_query) >= 2 and comp_cue)
                or (len(districts_in_query) == 1 and has_strong_cmp)
                or len(districts_in_query) >= 2
            )
            if not valid_cmp:
                parse_obj.intents = [t for t in parse_obj.intents if t != "compare_districts"]
                parse_obj.arguments.pop("district_a", None)
                parse_obj.arguments.pop("district_b", None)

        # 2. Check for community match in SHRID / PC11 / village index
        detected_comm = None
        found_comm, _, _ = self.argument_extractor._find_community_in_text(query)
        if found_comm:
            # Do not treat a coastal district name (e.g., "Udupi") as a village lookup during district comparisons/rankings
            if not (
                found_comm.lower() in VALID_DISTRICTS
                and (
                    ("compare_districts" in parse_obj.intents and comp_cue)
                    or is_plural_list
                )
            ):
                detected_comm = found_comm
        elif community_hint:
            hint_str = str(community_hint).strip()
            hint_low = hint_str.lower()
            if (
                hint_low in self.argument_extractor.village_index
                or hint_low in self.argument_extractor.pc11_index
                or hint_str in self.argument_extractor.shrid_index
            ):
                detected_comm = hint_str

        if detected_comm:
            # Strip hallucinated compare_districts if query only names a community without 2 districts (or explicit strong comp cue)
            if (
                "compare_districts" in parse_obj.intents
                and len(districts_in_query) < 2
                and not has_strong_cmp
            ):
                parse_obj.intents = [t for t in parse_obj.intents if t != "compare_districts"]
                parse_obj.arguments.pop("district_a", None)
                parse_obj.arguments.pop("district_b", None)

            inferred_comm_tool = self._infer_community_intent(query)

            # Prevent single-community lookup / intervention / exposure requests from collapsing into filter_and_rank_communities
            if (
                parse_obj.intents == ["filter_and_rank_communities"]
                and not is_plural_list
                and detected_comm.lower() not in VALID_DISTRICTS
            ):
                parse_obj.intents = [inferred_comm_tool]
                parse_obj.needs_clarification = False
                parse_obj.clarification_question = None

            # Rescue empty intents or misrouted infrastructure exposure requests
            if not parse_obj.intents:
                parse_obj.intents = [inferred_comm_tool]
                parse_obj.needs_clarification = False
                parse_obj.clarification_question = None
                parse_obj.intent_rescued = True
                parse_obj.intent_routing_mode = "deterministic_intent_rescue"
                parse_obj.intent_rescue_reason = "community_entity_empty_intent_rescue"
            elif (
                inferred_comm_tool == "analyze_infrastructure_and_exposure"
                and parse_obj.intents in (["get_intervention_recommendations"], ["explain_preparedness_assessment"])
            ):
                parse_obj.intents = ["analyze_infrastructure_and_exposure"]

            target_arg_key = (
                "query"
                if parse_obj.intents and parse_obj.intents[0] == "lookup_community"
                else "community_identifier"
                if parse_obj.intents and parse_obj.intents[0] == "explain_vulnerability_archetype"
                else "identifier"
            )
            cur_id = str(parse_obj.arguments.get(target_arg_key) or parse_obj.arguments.get("identifier") or "").strip().lower()
            if not cur_id or (
                cur_id not in self.argument_extractor.village_index
                and cur_id not in self.argument_extractor.pc11_index
                and not cur_id.startswith("shrid")
                and str(parse_obj.arguments.get(target_arg_key) or "").strip() not in self.argument_extractor.shrid_index
            ):
                parse_obj.arguments[target_arg_key] = detected_comm

        # 3. If no village/ID is detected, check ambiguous/incomplete domain queries vs out of scope
        else:
            out_of_scope_keywords = ["recipe", "cookie", "cake", "python", "script", "code", "movie", "book", "cricket", "world cup", "relativity"]
            explicit_archetype_ref = self._has_explicit_archetype_id(q_lower)
            explicit_uttara_fallback = (
                "uttara kannada" in q_lower
                and any(
                    w in q_lower
                    for w in ("fallback", "methodology", "unassigned", "clustering", "k-means", "kmeans", "three-sector", "3-sector")
                )
            )
            if any(w in q_lower for w in out_of_scope_keywords):
                parse_obj.intents = []
                parse_obj.needs_clarification = True
                parse_obj.clarification_question = "Query is outside the scope of coastal Karnataka cyclone preparedness intelligence."
                parse_obj.intent_routing_mode = "deterministic_gate"
            elif not parse_obj.intents and not parse_obj.needs_clarification:
                domain_ambiguity_cues = (
                    "preparedness", "vulnerability", "cyclone", "ahp", "archetype",
                    "cluster", "community", "village", "infrastructure", "intervention",
                )
                if (
                    any(w in q_lower for w in domain_ambiguity_cues)
                    and not is_plural_list
                    and len(districts_in_query) == 0
                    and not explicit_archetype_ref
                    and not explicit_uttara_fallback
                ):
                    parse_obj.needs_clarification = True
                    parse_obj.clarification_question = (
                        "Please clarify your request by specifying a coastal Karnataka village name, 6-digit Census PC11 ID, or district."
                    )
                    parse_obj.intent_routing_mode = "deterministic_gate"

        return parse_obj

    def _merge_validated_tool_arguments(
        self,
        tool: Any,
        tool_name: str,
        ext_parameters: Dict[str, Any],
        qwen_arguments: Dict[str, Any],
        query_text: str,
        request: Optional[ChatRequest] = None,
    ) -> Tuple[bool, Dict[str, Any], Optional[str]]:
        """Safely merge optional SLM-extracted hints onto validated deterministic parameters.

        Deterministic extractor parameters are never overwritten by unvalidated Qwen output.
        Unknown keys outside the tool's Pydantic schema and ungrounded district/community/band
        hallucinations are dropped or safely rejected before final schema validation.
        """
        merged: Dict[str, Any] = dict(ext_parameters or {})
        schema_cls = getattr(tool, "input_schema", None)
        schema_fields = set(schema_cls.model_fields.keys()) if schema_cls is not None else set(merged.keys())
        query_low = query_text.lower()
        history_text = (
            "\n".join(m.content for m in (request.conversation_history or []) if getattr(m, "content", None))
            if request is not None
            else ""
        )
        history_low = history_text.lower()
        districts_in_query = set(self.argument_extractor._extract_all_districts(query_text))

        # Allow Qwen to refine raw full-sentence lookup fallback query ONLY when substring-grounded in user query
        if tool_name == "lookup_community" and isinstance(merged.get("query"), str) and merged["query"].strip() == query_text.strip():
            ext_comm, _, _ = self.argument_extractor._find_community_in_text(query_text)
            if not ext_comm:
                for qk in ("query", "identifier", "community", "village"):
                    qv = (qwen_arguments or {}).get(qk)
                    if isinstance(qv, str):
                        q_clean = qv.strip()
                        if (
                            q_clean
                            and q_clean.lower() not in {"...", "null", "none", "n/a"}
                            and q_clean.lower() in query_low
                            and len(q_clean) < len(query_text.strip())
                        ):
                            merged["query"] = q_clean
                            break

        for k, raw_v in (qwen_arguments or {}).items():
            if k not in schema_fields:
                continue
            # Never override a populated deterministic value (including explicit 0/False)
            if k in merged and merged[k] is not None:
                continue
            if raw_v is None:
                continue
            if isinstance(raw_v, str) and raw_v.strip().lower() in {"", "...", "null", "none", "n/a"}:
                continue

            if k in ("district", "district_a", "district_b"):
                canon = DISTRICT_CANONICAL.get(str(raw_v).strip().lower())
                if canon and canon in districts_in_query:
                    merged[k] = canon
                continue

            if k == "priority_band":
                band_cues = (
                    "priority_band",
                    "priority band",
                    "band ",
                    "critical",
                    "specialized",
                    "moderate",
                    "adequate",
                )
                if not any(cue in query_low for cue in band_cues):
                    continue
                if schema_cls is not None and hasattr(schema_cls, "validate_priority_band"):
                    try:
                        validated_band = schema_cls.validate_priority_band(raw_v)
                        if validated_band is not None:
                            merged[k] = validated_band
                    except ValueError as exc:
                        return False, merged, str(exc)
                continue

            if k in ("identifier", "community_identifier", "query"):
                s_val = str(raw_v).strip()
                s_low = s_val.lower()
                if s_low in VALID_DISTRICTS and s_low not in self.argument_extractor.village_index:
                    continue
                is_known = (
                    s_low in self.argument_extractor.village_index
                    or s_low in self.argument_extractor.pc11_index
                    or s_val in self.argument_extractor.shrid_index
                    or s_low.startswith("shrid")
                )
                is_grounded = (
                    s_low in query_low
                    or (bool(history_low) and s_low in history_low)
                    or (
                        request is not None
                        and bool(request.community_identifier)
                        and s_low == request.community_identifier.strip().lower()
                    )
                    or (
                        tool_name == "explain_vulnerability_archetype"
                        and "uttara kannada" in query_low
                        and s_low == "bappalgundi"
                    )
                )
                if is_known and is_grounded:
                    merged[k] = s_val
                continue

            if k == "archetype_id":
                if isinstance(raw_v, int) and not isinstance(raw_v, bool) and 0 <= raw_v <= 3:
                    merged[k] = raw_v
                elif "archetype" in query_low or "cluster" in query_low:
                    return (
                        False,
                        merged,
                        f"Invalid archetype_id '{raw_v}'. Valid vulnerability archetypes are 0, 1, 2, or 3.",
                    )
                continue

            # Other optional schema fields (limit, offset, sort_by, ascending, topic): test safely
            if schema_cls is not None:
                try:
                    candidate = dict(merged)
                    candidate[k] = raw_v
                    schema_cls.model_validate(candidate)
                    merged[k] = raw_v
                except ValidationError:
                    continue
            else:
                merged[k] = raw_v

        if schema_cls is not None:
            try:
                validated = schema_cls.model_validate(merged)
                return True, validated.model_dump(), None
            except ValidationError as exc:
                return False, merged, str(exc)

        return True, merged, None

    async def _process_chat_ollama(
        self,
        request: ChatRequest,
        start_time: float,
        tool_records: List[ToolExecutionRecord],
        tools_executed: List[str],
    ) -> ChatResponse:
        """Execute conversational turn using local Ollama (Qwen) with structured intent orchestration."""
        query_text = request.message.strip()

        # 1. Refusal check (dynamic operational telemetry / live data)
        # Evaluated BEFORE LLM call for sub-millisecond safety gating
        refusal_res = self.refusal_gate.evaluate(query_text)
        if refusal_res.is_refused:
            total_duration = round((time.perf_counter() - start_time) * 1000, 2)
            record_assistant_turn(
                outcome="refusal_gate",
                query_length=len(query_text),
                tools_executed=[],
            )
            record_intent_routing_mode("deterministic_gate")
            logger.info(
                f"[ASSISTANT RUNTIME] MODE=DETERMINISTIC_REFUSAL | Query='{query_text[:50]}' | "
                f"Duration={total_duration}ms"
            )
            return ChatResponse(
                answer=refusal_res.reason or (
                    "Request involves live dynamic operational telemetry which CYCLONE INTEL does not track. "
                    "Please refer to IMD or district DDMA emergency bulletins."
                ),
                tools_executed=[],
                tool_records=[],
                structured_evidence=None,
                is_fallback=False,
                intent_routing_mode="deterministic_gate",
                intent_rescued=False,
                conversation_status=ConversationStatus.COMPLETED,
                model_name="deterministic-gate",
                total_duration_ms=total_duration,
                scientific_precedence_note=SCIENTIFIC_PRECEDENCE_DISCLAIMER,
            )

        # 2. Qwen Intent Understanding & Argument Extraction
        t_parse_start = time.perf_counter()
        qwen_parse = await self._parse_query_intent_with_qwen(
            query=query_text,
            community_hint=request.community_identifier,
        )
        parse_dur = round((time.perf_counter() - t_parse_start) * 1000, 2)
        logger.info(
            f"Qwen intent parse completed in {parse_dur}ms: intents={qwen_parse.intents}, "
            f"args={qwen_parse.arguments}, needs_clarification={qwen_parse.needs_clarification}"
        )

        # 3. Resolve & filter target tools against registered catalog
        allowed_tools = set(self.registry.get_tool_descriptions().keys())
        target_tools = [t for t in qwen_parse.intents if t in allowed_tools]
        intent_rescued = bool(getattr(qwen_parse, "intent_rescued", False))

        # Conservative deterministic rescue ONLY when Qwen returned no valid tools and the query clearly satisfies the rule
        query_lower = query_text.lower()
        if not target_tools and not qwen_parse.needs_clarification:
            rescue_districts = self.argument_extractor._extract_all_districts(query_text)
            rescue_comm, _, _ = self.argument_extractor._find_community_in_text(query_text)
            has_single_comm = bool(rescue_comm and rescue_comm.lower() not in VALID_DISTRICTS)
            is_plural_rescue = any(cue in query_lower for cue in self._PLURAL_LIST_CUES) or bool(re.search(r"\btop\s+\d+\b", query_lower))
            has_band_token = bool(re.search(r"\bband\s+-?\d+\b", query_lower))
            has_arch_id_cue = self._has_explicit_archetype_id(query_lower)

            rescue_reason: Optional[str] = None
            if (
                "uttara kannada" in query_lower
                and any(w in query_lower for w in ("fallback", "methodology", "unassigned", "clustering", "k-means", "kmeans", "three-sector", "3-sector"))
            ) or has_arch_id_cue:
                target_tools = ["explain_vulnerability_archetype"]
                rescue_reason = "archetype_or_cluster_empty_intent_rescue"
                if "uttara kannada" in query_lower and not has_single_comm:
                    qwen_parse.arguments["community_identifier"] = "Bappalgundi"
            elif (
                len(rescue_districts) >= 2
                and any(w in query_lower for w in ("compare", "comparison", "versus", "vs", "difference", "differences", "between"))
            ) or (
                len(rescue_districts) == 1
                and not has_single_comm
                and any(w in query_lower for w in self._COMPARE_STRONG_CUES)
            ):
                target_tools = ["compare_districts"]
                rescue_reason = "district_comparison_empty_intent_rescue"
            elif not has_single_comm and (
                is_plural_rescue
                or has_band_token
            ):
                target_tools = ["filter_and_rank_communities"]
                rescue_reason = "band_filter_empty_intent_rescue"

            if target_tools:
                intent_rescued = True
                qwen_parse.intent_rescued = True
                qwen_parse.intent_rescue_reason = rescue_reason
                if getattr(qwen_parse, "intent_routing_mode", None) != "deterministic_fallback":
                    qwen_parse.intent_routing_mode = "deterministic_intent_rescue"

        # Record parse-stage outcome exactly once after all Stage-1 and Stage-2 rescue checks
        # resolve (and only when Stage-1 did not already fail over to deterministic fallback).
        if getattr(qwen_parse, "parse_fallback_reason", None) is None:
            if intent_rescued:
                record_intent_parse_outcome("qwen_empty_deterministic_rescue", validated_tools=target_tools)
            else:
                record_intent_parse_outcome("qwen_valid", validated_tools=target_tools)

        # If still no valid tools and user needs clarification / out-of-scope:
        if not target_tools:
            total_duration = round((time.perf_counter() - start_time) * 1000, 2)
            explicit_arch_err = self._check_explicit_invalid_archetype_id(
                query_text,
                qwen_parse.clarification_question,
            )
            if explicit_arch_err:
                record_assistant_turn(
                    outcome="clarification",
                    query_length=len(query_text),
                    tools_executed=[],
                    qwen_intents=qwen_parse.intents,
                    invalid_argument=True,
                )
                record_intent_routing_mode("deterministic_gate")
                logger.info(
                    f"[ASSISTANT RUNTIME] MODE=DETERMINISTIC_VALIDATION_REJECT | Tool='explain_vulnerability_archetype' | "
                    f"Query='{query_text[:50]}'"
                )
                return ChatResponse(
                    answer=explicit_arch_err,
                    tools_executed=[],
                    tool_records=[],
                    structured_evidence=None,
                    is_fallback=False,
                    intent_routing_mode="deterministic_gate",
                    intent_rescued=False,
                    conversation_status=ConversationStatus.COMPLETED,
                    model_name="deterministic-router",
                    total_duration_ms=total_duration,
                    scientific_precedence_note=SCIENTIFIC_PRECEDENCE_DISCLAIMER,
                )

            if qwen_parse.needs_clarification and qwen_parse.clarification_question:
                msg = qwen_parse.clarification_question
                mode = "DETERMINISTIC_CLARIFICATION"
                turn_outcome = "clarification"
            else:
                msg = (
                    "Query is outside the scope of coastal Karnataka cyclone preparedness intelligence. "
                    "Supported tasks include community lookups, AHP evaluations, intervention recommendations, "
                    "district comparisons, priority band filtering, and vulnerability archetypes."
                )
                mode = "DETERMINISTIC_OUT_OF_SCOPE"
                turn_outcome = "out_of_scope"
            record_assistant_turn(
                outcome=turn_outcome,
                query_length=len(query_text),
                tools_executed=[],
                qwen_intents=qwen_parse.intents,
            )
            record_intent_routing_mode("deterministic_gate")
            logger.info(f"[ASSISTANT RUNTIME] MODE={mode} | Query='{query_text[:50]}' | Duration={total_duration}ms")
            return ChatResponse(
                answer=msg,
                tools_executed=[],
                tool_records=[],
                structured_evidence=None,
                is_fallback=False,
                intent_routing_mode="deterministic_gate",
                intent_rescued=False,
                conversation_status=ConversationStatus.COMPLETED,
                model_name="deterministic-gate",
                total_duration_ms=total_duration,
                scientific_precedence_note=SCIENTIFIC_PRECEDENCE_DISCLAIMER,
            )

        # 4. Multi-Intent Argument Validation & Execution
        t_tools_start = time.perf_counter()
        structured_evidence: Dict[str, Any] = {}
        query_districts_low = {d.lower() for d in self.argument_extractor._extract_all_districts(query_text)}
        q_da = str(qwen_parse.arguments.get("district_a") or "").strip().lower()
        q_db = str(qwen_parse.arguments.get("district_b") or "").strip().lower()
        is_district_query = "compare_districts" in target_tools or (
            bool(q_da)
            and bool(q_db)
            and q_da != q_db
            and q_da in query_districts_low
            and q_db in query_districts_low
        )

        community_scoped_tools = {
            "lookup_community",
            "explain_preparedness_assessment",
            "analyze_infrastructure_and_exposure",
            "get_intervention_recommendations",
            "explain_vulnerability_archetype",
        }
        history_text = "\n".join(
            m.content for m in (request.conversation_history or []) if getattr(m, "content", None)
        )

        for tool_name in list(target_tools):
            tool = self.registry.get_tool(tool_name)
            if not tool:
                continue

            # Validate arguments deterministically via ArgumentExtractor
            ext_res = self.argument_extractor.extract_arguments(tool_name, query_text)
            if (
                not ext_res.is_valid
                and not ext_res.is_ambiguous
                and tool_name in community_scoped_tools
            ):
                if request.community_identifier:
                    ext_res = self.argument_extractor.extract_arguments(
                        tool_name, f"{query_text} {request.community_identifier}".strip()
                    )
                elif ext_res.missing_required == ["identifier"] and history_text:
                    hist_low = history_text.lower()
                    for cand_k in ("identifier", "community_identifier", "community", "village"):
                        cand_v = qwen_parse.arguments.get(cand_k)
                        if isinstance(cand_v, str) and cand_v.strip() and cand_v.strip().lower() in hist_low:
                            hist_dist = self.argument_extractor._extract_district(history_text)
                            probe_txt = f"{cand_v.strip()} {hist_dist}".strip() if hist_dist else cand_v.strip()
                            ext_res = self.argument_extractor.extract_arguments(tool_name, probe_txt)
                            break

            # Check for ambiguous community matches across districts
            if ext_res.is_ambiguous and not is_district_query:
                total_duration = round((time.perf_counter() - start_time) * 1000, 2)
                candidates = ext_res.ambiguous_candidates
                entity_label = (candidates[0].get("village_name") if candidates else None) or query_text
                cand_msg = (
                    format_ambiguous_community_response(entity_label, candidates)
                    if candidates
                    else (ext_res.validation_error or "Ambiguous community name. Please specify district.")
                )
                logger.info(
                    f"[ASSISTANT RUNTIME] MODE=DETERMINISTIC_DISAMBIGUATION | Query='{query_text[:50]}' | "
                    f"Matches={len(candidates)} | Duration={total_duration}ms"
                )
                record_assistant_turn(
                    outcome="disambiguation",
                    query_length=len(query_text),
                    tools_executed=[],
                    qwen_intents=target_tools,
                )
                record_intent_routing_mode("deterministic_gate")
                return ChatResponse(
                    answer=cand_msg,
                    tools_executed=[],
                    tool_records=[],
                    structured_evidence=None,
                    is_fallback=False,
                    intent_routing_mode="deterministic_gate",
                    intent_rescued=False,
                    conversation_status=ConversationStatus.COMPLETED,
                    model_name="deterministic-router",
                    total_duration_ms=total_duration,
                    scientific_precedence_note=SCIENTIFIC_PRECEDENCE_DISCLAIMER,
                )

            # Omit unrelated community tool in a broad district comparison when no community was extracted
            if (
                is_district_query
                and tool_name
                in (
                    "explain_preparedness_assessment",
                    "analyze_infrastructure_and_exposure",
                    "get_intervention_recommendations",
                    "lookup_community",
                )
                and not ext_res.parameters.get("identifier")
                and not ext_res.parameters.get("query")
            ):
                continue

            # Respect invalid/missing deterministic extractions rather than letting Qwen overwrite or bypass
            if not ext_res.is_valid:
                total_duration = round((time.perf_counter() - start_time) * 1000, 2)
                record_assistant_turn(
                    outcome="clarification",
                    query_length=len(query_text),
                    tools_executed=[],
                    qwen_intents=target_tools,
                    invalid_argument=True,
                )
                record_intent_routing_mode("deterministic_gate")
                if tool_name == "compare_districts":
                    clar_msg = (
                        "Comparison requires two coastal districts (e.g., 'Compare Dakshina Kannada and Udupi'). "
                        "Please specify both districts."
                    )
                elif tool_name in (
                    "explain_preparedness_assessment",
                    "analyze_infrastructure_and_exposure",
                    "get_intervention_recommendations",
                ) and ext_res.missing_required:
                    clar_msg = (
                        f"Please specify a valid coastal Karnataka community name, PC11 ID, or SHRID to perform "
                        f"{tool_name.replace('_', ' ')}."
                    )
                else:
                    clar_msg = ext_res.validation_error or (
                        f"Please provide valid parameters for {tool_name.replace('_', ' ')}."
                    )
                logger.info(
                    f"[ASSISTANT RUNTIME] MODE=DETERMINISTIC_VALIDATION_REJECT | Tool='{tool_name}' | "
                    f"Query='{query_text[:50]}'"
                )
                return ChatResponse(
                    answer=clar_msg,
                    tools_executed=[],
                    tool_records=[],
                    structured_evidence=None,
                    is_fallback=False,
                    intent_routing_mode="deterministic_gate",
                    intent_rescued=False,
                    conversation_status=ConversationStatus.COMPLETED,
                    model_name="deterministic-router",
                    total_duration_ms=total_duration,
                    scientific_precedence_note=SCIENTIFIC_PRECEDENCE_DISCLAIMER,
                )

            # Build final arguments safely: deterministic parameters prioritized; only schema-valid grounded hints allowed
            args_ok, final_args, merge_err = self._merge_validated_tool_arguments(
                tool=tool,
                tool_name=tool_name,
                ext_parameters=ext_res.parameters,
                qwen_arguments=qwen_parse.arguments,
                query_text=query_text,
                request=request,
            )
            if not args_ok:
                total_duration = round((time.perf_counter() - start_time) * 1000, 2)
                record_assistant_turn(
                    outcome="clarification",
                    query_length=len(query_text),
                    tools_executed=[],
                    qwen_intents=target_tools,
                    invalid_argument=True,
                )
                record_intent_routing_mode("deterministic_gate")
                return ChatResponse(
                    answer=merge_err or f"Invalid arguments for {tool_name.replace('_', ' ')}.",
                    tools_executed=[],
                    tool_records=[],
                    structured_evidence=None,
                    is_fallback=False,
                    intent_routing_mode="deterministic_gate",
                    intent_rescued=False,
                    conversation_status=ConversationStatus.COMPLETED,
                    model_name="deterministic-router",
                    total_duration_ms=total_duration,
                    scientific_precedence_note=SCIENTIFIC_PRECEDENCE_DISCLAIMER,
                )

            # If district/subdistrict or PC11 narrowed an ambiguous village name down to 1 exact row, execute by unique pc11_id
            if (
                not ext_res.is_ambiguous
                and len(ext_res.ambiguous_candidates) == 1
                and ext_res.ambiguous_candidates[0].get("pc11_id")
                and tool_name in community_scoped_tools
            ):
                cand = ext_res.ambiguous_candidates[0]
                vname_low = str(cand.get("village_name") or "").strip().lower()
                if len(self.argument_extractor.village_index.get(vname_low, [])) > 1:
                    if "identifier" in final_args:
                        final_args["identifier"] = str(cand["pc11_id"])
                    elif "community_identifier" in final_args:
                        final_args["community_identifier"] = str(cand["pc11_id"])

            # Execute tool authoritatively
            t_tool_start = time.perf_counter()
            tool_res = self.registry.execute(tool_name, final_args)
            tool_dur = round((time.perf_counter() - t_tool_start) * 1000, 2)
            record_tool_execution(tool_name, tool_res.success)
            logger.info(f"[ASSISTANT RUNTIME] TOOL_EXECUTION | '{tool_name}' in {tool_dur}ms | Success: {tool_res.success}")

            summary = tool_res.metadata.get("summary") or f"Status: {'ok' if tool_res.success else 'error'}"
            tool_records.append(
                ToolExecutionRecord(
                    tool_name=tool_name,
                    arguments=final_args,
                    success=tool_res.success,
                    execution_time_ms=tool_dur,
                    result_summary=summary,
                    error=tool_res.error,
                    error_type=tool_res.error_type,
                )
            )

            if tool_res.success and tool_res.data:
                tools_executed.append(tool_name)
                structured_evidence[tool_name] = tool_res.data

        # If explain_preparedness_assessment succeeded, auto-chain get_intervention_recommendations using real schema keys
        if "explain_preparedness_assessment" in structured_evidence and "get_intervention_recommendations" not in structured_evidence:
            assess_data = structured_evidence["explain_preparedness_assessment"]
            ident = (
                assess_data.get("pc11_id")
                or assess_data.get("shrid2")
                or assess_data.get("community_name")
                or request.community_identifier
            )
            if ident:
                t_adv_start = time.perf_counter()
                adv_res = self.registry.execute("get_intervention_recommendations", {"identifier": ident})
                adv_dur = round((time.perf_counter() - t_adv_start) * 1000, 2)
                record_tool_execution("get_intervention_recommendations", adv_res.success)
                adv_summary = adv_res.metadata.get("summary") or (
                    "Intervention advisories retrieved" if adv_res.success else "Intervention advisories unavailable"
                )
                tool_records.append(
                    ToolExecutionRecord(
                        tool_name="get_intervention_recommendations",
                        arguments={"identifier": ident},
                        success=adv_res.success,
                        execution_time_ms=adv_dur,
                        result_summary=adv_summary,
                        error=adv_res.error,
                        error_type=adv_res.error_type,
                    )
                )
                if adv_res.success and adv_res.data:
                    structured_evidence["get_intervention_recommendations"] = adv_res.data
                    tools_executed.append("get_intervention_recommendations")

        if not structured_evidence:
            total_duration = round((time.perf_counter() - start_time) * 1000, 2)
            client_rejection_types = {"COMMUNITY_NOT_FOUND", "AMBIGUOUS_COMMUNITY", "VALIDATION_ERROR"}
            last_err = next((r.error for r in reversed(tool_records) if r.error), None)
            if tool_records and all((not r.success) and (r.error_type in client_rejection_types) for r in tool_records):
                err_answer = (
                    last_err
                    if last_err
                    else "The specified community or parameter could not be matched in coastal Karnataka. Please specify a valid community or district."
                )
                record_assistant_turn(
                    outcome="clarification",
                    query_length=len(query_text),
                    tools_executed=[],
                    qwen_intents=target_tools,
                    invalid_argument=True,
                )
                record_intent_routing_mode("deterministic_gate")
                logger.info(
                    f"[ASSISTANT RUNTIME] MODE=DETERMINISTIC_SAFE_REJECTION | Query='{query_text[:50]}' | Duration={total_duration}ms"
                )
                return ChatResponse(
                    answer=err_answer,
                    tools_executed=[],
                    tool_records=tool_records,
                    structured_evidence=None,
                    is_fallback=False,
                    intent_routing_mode="deterministic_gate",
                    intent_rescued=False,
                    conversation_status=ConversationStatus.COMPLETED,
                    model_name="deterministic-router",
                    total_duration_ms=total_duration,
                    scientific_precedence_note=SCIENTIFIC_PRECEDENCE_DISCLAIMER,
                )

            record_fallback_activation("empty_evidence")
            record_intent_routing_mode("deterministic_fallback")
            record_assistant_turn(
                outcome="error",
                query_length=len(query_text),
                tools_executed=tools_executed,
                qwen_intents=target_tools,
                invalid_argument=True,
            )
            err_answer = (
                last_err
                if last_err
                else "No authoritative evidence could be retrieved for the specified parameters."
            )
            return ChatResponse(
                answer=err_answer,
                tools_executed=tools_executed,
                tool_records=tool_records,
                structured_evidence=None,
                is_fallback=True,
                fallback_reason="All tool executions failed or returned empty data.",
                intent_routing_mode="deterministic_fallback",
                intent_rescued=False,
                conversation_status=ConversationStatus.ERROR,
                model_name=self.client.model,
                total_duration_ms=total_duration,
                scientific_precedence_note=SCIENTIFIC_PRECEDENCE_DISCLAIMER,
            )

        tool_exec_ms = round((time.perf_counter() - t_tools_start) * 1000, 2)

        # 5. Evidence Preparation & Adaptive Synthesis (Deterministic for Rosters, Compact SLM otherwise)
        t_prep_start = time.perf_counter()
        use_deterministic_roster = set(structured_evidence.keys()) == {"filter_and_rank_communities"}
        use_deterministic_empty_lookup = (
            set(structured_evidence.keys()) == {"lookup_community"}
            and int(structured_evidence["lookup_community"].get("total_matches", 0) or 0) == 0
        )

        stage1_fb = getattr(qwen_parse, "parse_fallback_reason", None)
        if use_deterministic_roster:
            prep_ms = round((time.perf_counter() - t_prep_start) * 1000, 2)
            t_synth_start = time.perf_counter()
            filter_data = structured_evidence["filter_and_rank_communities"]
            is_fallback = bool(stage1_fb)
            fallback_reason = stage1_fb
            synth_model_name = "deterministic-fallback" if is_fallback else "deterministic-synthesis"
            final_answer = format_band_filter_response(
                filter_data, query_text, deterministic_mode=is_fallback
            )
            synth_ms = round((time.perf_counter() - t_synth_start) * 1000, 2)
            logger.info(
                f"[ASSISTANT RUNTIME] MODE=DETERMINISTIC_ROSTER_SYNTHESIS | "
                f"Units={filter_data.get('returned_count', 0)}/{filter_data.get('total_matching', 0)} | "
                f"Fallback={is_fallback} | PrepLatency={prep_ms}ms | SynthesisLatency={synth_ms}ms"
            )
        elif use_deterministic_empty_lookup:
            prep_ms = round((time.perf_counter() - t_prep_start) * 1000, 2)
            t_synth_start = time.perf_counter()
            q_val = structured_evidence["lookup_community"].get("query", query_text)
            final_answer = (
                f"No matching administrative unit was found for `{q_val}` in the 1,879 surveyed units of coastal Karnataka "
                "(Dakshina Kannada, Udupi, Uttara Kannada). Please verify the spelling or provide a 6-digit Census PC11 ID."
            )
            synth_ms = round((time.perf_counter() - t_synth_start) * 1000, 2)
            is_fallback = bool(stage1_fb)
            fallback_reason = stage1_fb
            synth_model_name = "deterministic-fallback" if is_fallback else "deterministic-synthesis"
        else:
            prompt_evidence = _prepare_evidence_for_synthesis(structured_evidence)
            compact_json = json.dumps(prompt_evidence, separators=(",", ":"), default=str)
            prompt = (
                f"User Query: {query_text}\n\n"
                f"Authoritative Deterministic Evidence:\n"
                f"```json\n{compact_json}\n```\n\n"
                f"Instruction: Formulate a concise, evidence-grounded briefing memo answering the user query. "
                f"Explicitly cite exact composite scores, priority bands, metrics, and recommendations "
                f"from the evidence above."
            )
            prep_ms = round((time.perf_counter() - t_prep_start) * 1000, 2)
            num_predict_budget = _select_synthesis_num_predict(structured_evidence)

            t_gen_start = time.perf_counter()
            raw_prev_seq = getattr(self.client, "_slm_metric_seq", None)
            prev_seq = raw_prev_seq if isinstance(raw_prev_seq, int) else None
            try:
                with slm_stage_context("evidence_synthesis"):
                    raw_synthesis = await self.client.generate(
                        prompt=prompt,
                        system=QWEN_SYSTEM_INSTRUCTION,
                        temperature=request.temperature or 0.0,
                        num_predict=num_predict_budget,
                        repeat_penalty=1.15,
                    )
                gen_elapsed = time.perf_counter() - t_gen_start
                curr_seq = getattr(self.client, "_slm_metric_seq", None)
                if prev_seq is None or not isinstance(curr_seq, int) or curr_seq == prev_seq:
                    record_slm_inference(
                        stage="evidence_synthesis",
                        status="success",
                        duration_seconds=gen_elapsed,
                        model_name=getattr(self.client, "model", None),
                    )
                synth_ms = round(gen_elapsed * 1000, 2)
                final_answer = raw_synthesis or "Analysis complete based on deterministic evidence."
                is_fallback = False
                fallback_reason = None
                synth_model_name = self.client.model
                logger.info(
                    f"[ASSISTANT RUNTIME] MODE=QWEN_SYNTHESIS | Model={self.client.model} | "
                    f"PromptChars={len(compact_json)} | NumPredict={num_predict_budget} | "
                    f"PrepLatency={prep_ms}ms | GenerationLatency={synth_ms}ms | Tools={tools_executed}"
                )
            except Exception as qwen_err:
                gen_elapsed = time.perf_counter() - t_gen_start
                curr_seq = getattr(self.client, "_slm_metric_seq", None)
                if isinstance(qwen_err, OllamaTimeoutError):
                    status_kind = "timeout"
                    fb_reason = "timeout"
                elif isinstance(qwen_err, OllamaConnectionError):
                    status_kind = "unavailable"
                    fb_reason = "connection_error"
                elif isinstance(qwen_err, OllamaResponseError):
                    status_kind = "response_error"
                    fb_reason = "response_error"
                else:
                    status_kind = "error"
                    fb_reason = "synthesis_error"

                if prev_seq is None or not isinstance(curr_seq, int) or curr_seq == prev_seq:
                    record_slm_inference(
                        stage="evidence_synthesis",
                        status=status_kind,
                        duration_seconds=gen_elapsed,
                        model_name=getattr(self.client, "model", None),
                    )
                record_fallback_activation(fb_reason)
                synth_ms = round(gen_elapsed * 1000, 2)
                logger.warning(
                    f"[ASSISTANT RUNTIME] MODE=DETERMINISTIC_FALLBACK | Reason='{qwen_err}' | "
                    f"Latency={synth_ms}ms | Serving deterministic template briefing."
                )
                is_fallback = True
                fallback_reason = str(qwen_err)
                synth_model_name = "deterministic-fallback"
                if "compare_districts" in structured_evidence:
                    comp_data = structured_evidence["compare_districts"]
                    final_answer = format_district_comparison_response(comp_data, query_text)
                elif "explain_preparedness_assessment" in structured_evidence:
                    eval_data = structured_evidence["explain_preparedness_assessment"]
                    adv_data = structured_evidence.get("get_intervention_recommendations", {}).get("advisories")
                    final_answer = format_community_assessment_response(
                        eval_data, adv_data, query_text, f"Deterministic mode (local LLM: {qwen_err})"
                    )
                elif "filter_and_rank_communities" in structured_evidence:
                    filter_data = structured_evidence["filter_and_rank_communities"]
                    final_answer = format_band_filter_response(filter_data, query_text)
                elif "explain_vulnerability_archetype" in structured_evidence and "uttara kannada" in query_text.lower():
                    arch_data = structured_evidence["explain_vulnerability_archetype"]
                    reg_summary = self.service.get_regional_decision_summary()
                    final_answer = format_uttara_kannada_fallback_response(arch_data, query_text, reg_summary)
                else:
                    final_answer = f"### Authoritative Tool Output\n\n```json\n{json.dumps(structured_evidence, indent=2, default=str)}\n```"

        guarded_answer = audit_and_guard_answer(final_answer, structured_evidence)
        total_duration = round((time.perf_counter() - start_time) * 1000, 2)
        stage_latencies = {
            "intent_extraction_ms": parse_dur,
            "tool_execution_ms": tool_exec_ms,
            "evidence_preparation_ms": prep_ms,
            "synthesis_ms": synth_ms,
            "total_ms": total_duration,
        }
        record_pipeline_stage_latencies(stage_latencies)
        if is_fallback or getattr(qwen_parse, "intent_routing_mode", None) == "deterministic_fallback":
            final_routing_mode = "deterministic_fallback"
        elif intent_rescued:
            final_routing_mode = "deterministic_intent_rescue"
        else:
            final_routing_mode = "autonomous_slm"
        effective_intent_rescued = bool(intent_rescued and final_routing_mode == "deterministic_intent_rescue")

        record_intent_routing_mode(final_routing_mode)
        record_assistant_turn(
            outcome="deterministic_fallback" if is_fallback else "completed",
            query_length=len(query_text),
            tools_executed=tools_executed,
            qwen_intents=target_tools,
        )

        return ChatResponse(
            answer=guarded_answer,
            tools_executed=tools_executed,
            tool_records=tool_records,
            structured_evidence=structured_evidence if structured_evidence else None,
            is_fallback=is_fallback,
            fallback_reason=fallback_reason,
            intent_routing_mode=final_routing_mode,
            intent_rescued=effective_intent_rescued,
            conversation_status=ConversationStatus.COMPLETED if not is_fallback else ConversationStatus.FALLBACK,
            model_name=synth_model_name,
            total_duration_ms=total_duration,
            stage_latencies_ms=stage_latencies,
            scientific_precedence_note=SCIENTIFIC_PRECEDENCE_DISCLAIMER,
        )

    async def process_chat(self, request: ChatRequest) -> ChatResponse:
        """Execute a complete conversational turn with local Qwen (Ollama) and deterministic tools.

        Lifecycle:
        1. Validates Ollama configuration; if unconfigured, triggers immediate fallback.
        2. Parses user query and community hints using structured Qwen prompt / heuristic extractor.
        3. Executes deterministic tools via ToolRegistry (lookup, evaluate, rank, advisory).
        4. Synthesizes natural language answer grounded strictly in structured tool evidence.
        5. Audits synthesis against evidence and returns complete ChatResponse with audit trails.
        """
        start_time = time.perf_counter()
        tool_records: List[ToolExecutionRecord] = []
        tools_executed: List[str] = []

        if not self.client.is_configured():
            return await self._execute_deterministic_fallback(
                request=request,
                reason="Ollama client is not configured or unavailable",
                tool_records=tool_records,
                tools_executed=tools_executed,
                start_time=start_time,
            )

        return await self._process_chat_ollama(
            request=request,
            start_time=start_time,
            tool_records=tool_records,
            tools_executed=tools_executed,
        )
