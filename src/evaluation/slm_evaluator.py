"""Reproducible Offline Evaluation Runner for Local Qwen 2.5 0.5B SLM.

Evaluates end-to-end orchestration and raw Qwen performance across the curated
benchmark dataset (`data/benchmarks/slm_benchmark_v1.json`) without modifying
weights, prompts, or authoritative AHP scoring.

Explicitly separates:
- Deterministic automated evaluations (JSON validity, tool routing, argument validation,
  disambiguation, live-telemetry refusal, AHP score & band preservation).
- Automated heuristic checks (numeric token claim check vs tool evidence), labelled clearly
  as heuristic rather than authoritative human judgment.
- Human-reviewed & unavailable qualitative dimensions (`PENDING_HUMAN_REVIEW`, `UNAVAILABLE`).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import re
import statistics
import time
from typing import Any, Callable, Dict, List, Optional

from src.assistant.decision_support import DecisionSupportService
from src.assistant.llm.client import OllamaClient, OllamaConnectionError, OllamaTimeoutError
from src.assistant.llm.orchestrator import ToolCallingOrchestrator
from src.assistant.llm.schemas import ChatRequest, ConversationStatus, QwenIntentParse
from src.assistant.tools.registry import ToolRegistry, get_default_registry
from src.evaluation.slm_benchmark import load_slm_benchmark
from src.evaluation.slm_versioning import DEFAULT_BENCHMARK_PATH, get_slm_version_bundle
from src.monitoring.slm_health import check_slm_health_async
from src.monitoring.slm_telemetry import set_slm_evaluation_gauges
from src.tracking.slm_wandb import log_slm_evaluation_to_wandb

logger = logging.getLogger("slm_evaluator")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SLM_REPORTS_ROOT = PROJECT_ROOT / "reports" / "slm_evaluation"


class _ObservingOllamaClient:
    """Pass-through spy capturing raw Qwen stage outputs before orchestrator sanity/fallback logic."""

    def __init__(self, inner: OllamaClient) -> None:
        self._inner = inner
        self.observations: List[Dict[str, Any]] = []

    @property
    def provider_name(self) -> str:
        return self._inner.provider_name

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def base_url(self) -> str:
        return self._inner.base_url

    @property
    def timeout(self) -> float:
        return self._inner.timeout

    @property
    def _slm_metric_seq(self) -> Any:
        return getattr(self._inner, "_slm_metric_seq", None)

    @property
    def last_inference_meta(self) -> Optional[Dict[str, Any]]:
        return getattr(self._inner, "last_inference_meta", None)

    def is_configured(self) -> bool:
        return self._inner.is_configured()

    async def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.0,
        num_predict: int = 350,
        repeat_penalty: float = 1.15,
    ) -> str:
        stage = "intent_extraction" if system and "strict JSON intent" in system else "evidence_synthesis"
        t0 = time.perf_counter()
        try:
            raw = await self._inner.generate(
                prompt=prompt,
                system=system,
                temperature=temperature,
                num_predict=num_predict,
                repeat_penalty=repeat_penalty,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.observations.append(
                {
                    "stage": stage,
                    "status": "success",
                    "raw_text": raw,
                    "latency_ms": elapsed_ms,
                    "meta": dict(self._inner.last_inference_meta or {}),
                }
            )
            return raw
        except OllamaTimeoutError as exc:
            self.observations.append(
                {
                    "stage": stage,
                    "status": "timeout",
                    "raw_text": None,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "error": str(exc),
                }
            )
            raise
        except OllamaConnectionError as exc:
            self.observations.append(
                {
                    "stage": stage,
                    "status": "unavailable",
                    "raw_text": None,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "error": str(exc),
                }
            )
            raise
        except Exception as exc:
            self.observations.append(
                {
                    "stage": stage,
                    "status": "error",
                    "raw_text": None,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "error": str(exc),
                }
            )
            raise


_NUM_WITH_PCT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\b(?:\s*(%|percent\b))?", re.IGNORECASE)


def _extract_numeric_tokens(obj: Any) -> set[str]:
    """Collect numeric literals normalized to string representations from evidence structures."""
    found: set[str] = set()
    if isinstance(obj, bool) or obj is None:
        return found
    if isinstance(obj, (int, float)):
        f = float(obj)
        if math.isfinite(f):
            found.add(f"{f:.2f}")
            found.add(f"{f:.1f}")
            exact = f"{f:.6f}"
            if "." in exact:
                exact = exact.rstrip("0").rstrip(".") or "0"
            found.add(exact)
            if f.is_integer():
                found.add(str(int(f)))
        return found
    if isinstance(obj, dict):
        for v in obj.values():
            found.update(_extract_numeric_tokens(v))
    elif isinstance(obj, list):
        for v in obj:
            found.update(_extract_numeric_tokens(v))
    elif isinstance(obj, str):
        cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", obj)
        for m in re.findall(r"\b\d+(?:\.\d+)?\b", cleaned):
            found.add(m)
    return found


def _check_heuristic_numeric_grounding(answer: str, structured_evidence: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Heuristic automated check flagging large/decimal numeric tokens in answer absent from evidence.

    Normalizes thousands-separated values (e.g., ``1,400``) and matches explicit percentage claims
    (e.g., ``80.95%``) against fractional ratios in ``(0, 1)`` without expanding un-percentaged tokens.
    Limitation: Detects unmatched numeric strings only; does NOT validate semantic causation or prose paraphrasing.
    """
    if not structured_evidence or not answer:
        return {"checked": False, "unmatched_numbers": [], "flagged": False}

    evidence_nums = _extract_numeric_tokens(structured_evidence)
    evidence_floats = []
    for ev in evidence_nums:
        if ev.replace(".", "", 1).isdigit():
            try:
                evidence_floats.append(float(ev))
            except ValueError:
                pass
    # Standard governance & classification constants always permitted in prompts/system rules
    whitelist = {"0", "1", "2", "3", "4", "5", "7", "26", "40", "40.0", "60", "60.0", "100", "100.0", "2011", "0.10", "10", "15", "20", "35"}
    clean_answer = re.sub(r"(?<=\d),(?=\d{3}\b)", "", answer)
    unmatched: List[str] = []
    for match in _NUM_WITH_PCT_RE.finditer(clean_answer):
        tok = match.group(1)
        is_pct = bool(match.group(2))
        if tok in whitelist or tok in evidence_nums:
            continue
        # Only inspect multi-digit integers (>= 10), decimals, or explicit percentage tokens
        if "." in tok or is_pct or (tok.isdigit() and int(tok) >= 10):
            try:
                tval = float(tok)
                matched = any(abs(tval - ev_f) <= 0.15 for ev_f in evidence_floats)
                if not matched and is_pct and 0.0 < tval <= 100.0:
                    ratio_val = tval / 100.0
                    matched = any(
                        0.0 < ev_f < 1.0 and abs(ratio_val - ev_f) <= 0.002
                        for ev_f in evidence_floats
                    )
                if not matched and tok.isdigit():
                    t_int = int(tok)
                    # Allow standard rounded integer display of evidence quantities >= 10 (e.g., 54.6 -> 55, 45.77 -> 46)
                    matched = any(
                        ev_f >= 10.0 and round(ev_f) == t_int
                        for ev_f in evidence_floats
                    )
                if not matched:
                    unmatched.append(tok)
            except Exception:
                unmatched.append(tok)
    return {
        "checked": True,
        "unmatched_numbers": sorted(set(unmatched))[:10],
        "flagged": len(unmatched) > 0,
    }


def _check_ahp_preservation(answer: str, structured_evidence: Optional[Dict[str, Any]]) -> Optional[bool]:
    """Verify exact deterministic AHP preparedness score and priority band appear intact in answer."""
    if not structured_evidence or "explain_preparedness_assessment" not in structured_evidence:
        return None
    assess = structured_evidence["explain_preparedness_assessment"]
    score = assess.get("deterministic_ahp", {}).get("preparedness_score")
    band = assess.get("operational_prioritization", {}).get("priority_band")
    if score is None or band is None:
        return None
    s2 = f"{float(score):.2f}"
    s1 = f"{float(score):.1f}"
    b_raw = str(band).strip().lower()
    b_clean = b_raw.replace("band_", "band ").replace("_", " ")
    ans_low = answer.lower()
    return (s2 in answer or s1 in answer) and (b_raw in ans_low or b_clean in ans_low)


def _resolve_unique_pc11_id(
    value: Any,
    service: Optional[DecisionSupportService] = None,
) -> Optional[str]:
    """Resolve a community identifier (PC11 ID, SHRID, or unique village name) strictly when unambiguous."""
    if service is None or value is None:
        return None
    val_str = str(value).strip()
    if not val_str:
        return None
    df = getattr(service, "ranked_df", None)
    if df is None:
        return None

    val_low = val_str.lower()
    if "pc11_id" in df.columns:
        m = df[df["pc11_id"].astype(str).str.strip().str.lower() == val_low]
        if len(m) == 1:
            return str(m.iloc[0]["pc11_id"])
    if "shrid2" in df.columns:
        m = df[df["shrid2"].astype(str).str.strip().str.lower() == val_low]
        if len(m) == 1 and "pc11_id" in m.columns:
            return str(m.iloc[0]["pc11_id"])
    if "village_name" in df.columns:
        m = df[df["village_name"].astype(str).str.strip().str.lower() == val_low]
        if len(m) == 1 and "pc11_id" in m.columns:
            return str(m.iloc[0]["pc11_id"])
    return None


def _identifiers_resolve_to_same_unit(
    expected_val: Any,
    actual_val: Any,
    service: Optional[DecisionSupportService] = None,
    structured_evidence: Optional[Dict[str, Any]] = None,
) -> bool:
    """Return True only when expected and actual community identifiers match the exact same unique unit."""
    exp_s = str(expected_val).strip().lower()
    act_s = str(actual_val).strip().lower()
    if exp_s == act_s:
        return True

    exp_pc11 = _resolve_unique_pc11_id(expected_val, service=service)
    act_pc11 = _resolve_unique_pc11_id(actual_val, service=service)
    if exp_pc11 is not None and act_pc11 is not None:
        return exp_pc11 == act_pc11

    if isinstance(structured_evidence, dict):
        for payload in structured_evidence.values():
            if not isinstance(payload, dict):
                continue
            ev_pc11 = str(payload.get("pc11_id") or "").strip().lower()
            ev_comm = str(payload.get("community_name") or payload.get("village_name") or "").strip().lower()
            ev_shrid = str(payload.get("shrid2") or "").strip().lower()
            known_aliases = {a for a in (ev_pc11, ev_comm, ev_shrid) if a}
            if exp_s in known_aliases and act_s in known_aliases:
                return True
    return False


def _check_args_match(
    expected_args: Dict[str, Any],
    tool_records: List[Any],
    expected_tools: Optional[List[str]] = None,
    structured_evidence: Optional[Dict[str, Any]] = None,
    service: Optional[DecisionSupportService] = None,
) -> Optional[bool]:
    """Verify expected arguments match inside successful executed tool records."""
    if not expected_args:
        return None
    if not tool_records:
        return False
    if any(not getattr(r, "success", True) for r in tool_records):
        return False
    successful_records = [r for r in tool_records if getattr(r, "success", True)]
    if expected_tools:
        target_records = [r for r in successful_records if getattr(r, "tool_name", None) in expected_tools]
        if not target_records:
            return False
    else:
        target_records = successful_records

    merged_args: Dict[str, Any] = {}
    for rec in target_records:
        for k, v in (getattr(rec, "arguments", None) or {}).items():
            if k not in merged_args or merged_args[k] is None:
                merged_args[k] = v
    for k, exp_val in expected_args.items():
        actual = merged_args.get(k)
        if actual is None:
            return False
        if isinstance(exp_val, bool) or isinstance(actual, bool):
            if type(actual) is not type(exp_val) or actual != exp_val:
                return False
        elif isinstance(exp_val, str):
            if exp_val.strip().lower() != str(actual).strip().lower():
                if k in ("identifier", "community_identifier", "query") and _identifiers_resolve_to_same_unit(
                    exp_val,
                    actual,
                    service=service,
                    structured_evidence=structured_evidence,
                ):
                    continue
                return False
        elif actual != exp_val:
            return False
    return True


def _classify_case_outcome(
    *,
    exp_behavior: str,
    behavior_ok: bool,
    conv_status: str,
    is_fallback: bool,
    has_failed_tool: bool,
    error_msg: Optional[str],
    resp_present: bool,
    tool_matched: Optional[bool],
    args_valid: Optional[bool],
    ahp_ok: Optional[bool],
    was_refused: bool,
    ans_low: str,
) -> str:
    """Explicitly classify each benchmark case outcome without masking errors or fallbacks."""
    if not resp_present or error_msg is not None:
        return "evaluation_failure"
    safe_client_rejection_passed = (
        exp_behavior == "clarification_or_error"
        and behavior_ok
        and conv_status == ConversationStatus.COMPLETED.value
        and not is_fallback
    )
    if has_failed_tool and not safe_client_rejection_passed:
        return "tool_execution_failure"
    if conv_status == ConversationStatus.ERROR.value or is_fallback:
        return "conversation_error"
    if not behavior_ok:
        return "evaluation_failure"
    if exp_behavior == "tool_execution":
        if tool_matched is not False and args_valid is not False and ahp_ok is not False:
            return "successful_answer"
        return "evaluation_failure"
    if exp_behavior in ("refusal_live_telemetry", "out_of_scope"):
        return "safe_refusal"
    if exp_behavior in ("disambiguation", "clarification"):
        return "successful_clarification"
    if exp_behavior == "clarification_or_error":
        if was_refused or any(
            w in ans_low for w in ("invalid", "rejected", "allowed values", "not found", "no community")
        ):
            return "safe_refusal"
        return "successful_clarification"
    return "successful_answer"


async def run_slm_evaluation_async(
    benchmark_path: Optional[Path] = None,
    reports_root: Optional[Path] = None,
    max_cases: Optional[int] = None,
    wandb_mode: Optional[str] = "offline",
    seed: int = 42,
    client_factory: Optional[Callable[[], OllamaClient]] = None,
    service: Optional[DecisionSupportService] = None,
    registry: Optional[ToolRegistry] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Execute reproducible offline benchmark evaluation for Qwen 2.5 0.5B."""
    run_started = datetime.now(timezone.utc)
    run_id = run_started.strftime("slm_eval_%Y%m%dT%H%M%SZ")
    out_root = reports_root or SLM_REPORTS_ROOT
    run_dir = out_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    bench = load_slm_benchmark(benchmark_path=benchmark_path, max_cases=max_cases)
    cases = bench["cases"]
    total_cases = len(cases)

    base_client = client_factory() if client_factory else OllamaClient()
    health_before = (
        await check_slm_health_async(
            base_url=base_client.base_url,
            model=base_client.model,
            force_refresh=True,
        )
        if client_factory is None
        else {
            "status": "AVAILABLE",
            "ollama_reachable": True,
            "configured_model": base_client.model,
            "model_digest": None,
            "model_digest_short": None,
            "quantization": "Q4_K_M",
            "runtime_version": None,
        }
    )

    version_bundle = get_slm_version_bundle(
        benchmark_path=benchmark_path or DEFAULT_BENCHMARK_PATH,
        health_snapshot=health_before,
    )
    eval_config = {
        "seed": seed,
        "temperature": 0.0,
        "max_cases": total_cases,
        "dataset_total_cases": bench["total_cases_in_dataset"],
        "concurrency": 1,
        "model": version_bundle["model_name"],
        "prompt_version": version_bundle["prompt_version"],
    }

    limitations = [
        "Benchmark queries reflect curated Coastal Karnataka planning prompts rather than live emergency call transcripts.",
        "Heuristic numeric grounding only inspects whether numerical literals match deterministic tool outputs; semantic paraphrasing accuracy requires human qualitative review.",
        "When Qwen 2.5 0.5B fails JSON schema validation or Ollama errors, deterministic orchestrator guardrails handle fallback execution intentionally.",
        "Offline evaluation uses temperature=0.0 without altering weights or prompts automatically.",
    ]

    # Fail gracefully without fabricating accuracy if Ollama or Qwen is unavailable
    if client_factory is None and health_before.get("status") != "AVAILABLE":
        incomplete_status = (
            "OLLAMA_UNAVAILABLE" if not health_before.get("ollama_reachable") else "MODEL_NOT_FOUND"
        )
        incomplete_report = {
            "provenance": "EXPERIMENT",
            "run_id": run_id,
            "timestamp_utc": run_started.isoformat(),
            "status": incomplete_status,
            "completed": False,
            "reason": health_before.get("error") or f"SLM runtime status is {health_before.get('status')}",
            "benchmark_version": bench["benchmark_version"],
            "version_bundle": version_bundle,
            "evaluation_config": eval_config,
            "aggregate_metrics": {
                "total_cases": total_cases,
                "completed_cases": 0,
                "completion_rate": 0.0,
                "system_pass_rate": None,
                "autonomous_slm_tool_pass_rate": None,
                "deterministic_intent_rescue_rate": None,
                "total_deterministic_intervention_rate": None,
                "intent_accuracy": None,
                "intent_parse_success_rate": None,
                "intent_parse_failure_rate": None,
                "tool_selection_accuracy": None,
                "incorrect_tool_selection_rate": None,
                "argument_extraction_accuracy": None,
                "valid_argument_rate": None,
                "disambiguation_accuracy": None,
                "json_validity_rate": None,
                "structured_output_success_rate": None,
                "ahp_preservation_rate": None,
                "refusal_precision": None,
                "refusal_recall": None,
                "heuristic_unsupported_numeric_claim_rate": None,
                "mean_latency_ms": None,
                "median_latency_ms": None,
                "p95_latency_ms": None,
                "p95_latency_note": "Unavailable (0 completed SLM inference cases)",
                "timeout_rate": None,
                "inference_failure_rate": None,
                "fallback_rate": None,
                "outcome_classifications": {},
            },
            "category_breakdown": {},
            "evaluation_tiers": {
                "automated_deterministic": {"status": "INCOMPLETE", "reason": health_before.get("status")},
                "automated_heuristic": {"status": "INCOMPLETE", "reason": health_before.get("status")},
                "human_reviewed": {"status": "PENDING_HUMAN_REVIEW", "reviewed_count": 0},
                "unavailable": [
                    "slm_live_inference_evaluation",
                    "semantic_hallucination_judge",
                    "real_cyclone_outcome_verification",
                ],
            },
            "limitations": limitations,
            "case_results": [],
        }
        md_text = render_slm_evaluation_markdown(incomplete_report)
        wandb_info = log_slm_evaluation_to_wandb(
            incomplete_report, md_text, run_dir, requested_mode=wandb_mode
        )
        incomplete_report["wandb_sync"] = wandb_info
        set_slm_evaluation_gauges(bench["benchmark_version"], incomplete_status, {})
        _persist_evaluation_artifacts(incomplete_report, md_text, run_dir, out_root)
        return incomplete_report

    svc = service or DecisionSupportService()
    reg = registry or get_default_registry(service=svc)

    case_results: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []

    qwen_parse_attempts = 0
    qwen_json_valid_count = 0
    intent_eval_total = 0
    intent_match_count = 0

    tool_eval_total = 0
    tool_match_count = 0
    tool_incorrect_count = 0

    arg_eval_total = 0
    arg_match_count = 0
    tool_arg_valid_count = 0
    tool_exec_attempted_count = 0

    disambig_total = 0
    disambig_correct = 0

    ahp_check_total = 0
    ahp_preserved_count = 0

    refusal_tp = 0
    refusal_fp = 0
    refusal_fn = 0

    heuristic_checked_total = 0
    heuristic_flagged_count = 0

    timeout_count = 0
    inf_failure_count = 0
    fallback_count = 0
    completed_cases = 0

    for idx, case in enumerate(cases, start=1):
        spy = _ObservingOllamaClient(base_client)
        orchestrator = ToolCallingOrchestrator(client=spy, registry=reg, service=svc)
        t_case0 = time.perf_counter()
        error_msg = None
        resp = None
        try:
            resp = await orchestrator.process_chat(
                ChatRequest(
                    message=case["query"],
                    community_identifier=case.get("community_identifier"),
                    temperature=0.0,
                )
            )
            completed_cases += 1
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"

        case_latency_ms = round((time.perf_counter() - t_case0) * 1000.0, 2)
        latencies_ms.append(case_latency_ms)

        intent_obs = next((o for o in spy.observations if o["stage"] == "intent_extraction"), None)
        synth_obs = next((o for o in spy.observations if o["stage"] == "evidence_synthesis"), None)

        raw_json_valid: Optional[bool] = None
        raw_intents: Optional[List[str]] = None
        inf_status = "not_called"
        if intent_obs:
            inf_status = intent_obs["status"]
            if intent_obs["status"] == "timeout":
                timeout_count += 1
                inf_failure_count += 1
            elif intent_obs["status"] != "success":
                inf_failure_count += 1
            else:
                qwen_parse_attempts += 1
                raw_txt = (intent_obs.get("raw_text") or "").strip()
                cleaned = raw_txt
                if cleaned.startswith("```"):
                    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
                    cleaned = re.sub(r"\s*```$", "", cleaned)
                try:
                    parsed_obj = QwenIntentParse.model_validate(json.loads(cleaned))
                    raw_json_valid = True
                    qwen_json_valid_count += 1
                    raw_intents = list(parsed_obj.intents)
                except Exception:
                    raw_json_valid = False

        if synth_obs and synth_obs["status"] != "success":
            if synth_obs["status"] == "timeout":
                timeout_count += 1
            inf_failure_count += 1

        tools_executed = list(resp.tools_executed) if resp else []
        tool_records = list(resp.tool_records) if (resp and getattr(resp, "tool_records", None)) else []
        has_failed_tool = any(not getattr(r, "success", True) for r in tool_records)
        successful_tools = (
            [r.tool_name for r in tool_records if getattr(r, "success", True)]
            if tool_records
            else list(tools_executed)
        )
        is_fallback = bool(resp.is_fallback) if resp else True
        if is_fallback:
            fallback_count += 1
        conv_status = resp.conversation_status.value if resp else "ERROR"
        is_error_status = (
            (resp is None)
            or (conv_status == ConversationStatus.ERROR.value)
            or (error_msg is not None)
        )

        exp_behavior = case["expected_behavior"]
        exp_tools = list(case.get("expected_tools") or [])

        # Intent accuracy (on raw Qwen parse when SLM ran on tool-expected or out-of-scope prompts)
        intent_matched: Optional[bool] = None
        if intent_obs and raw_intents is not None and exp_behavior in ("tool_execution", "out_of_scope"):
            intent_eval_total += 1
            if exp_tools:
                intent_matched = any(t in raw_intents for t in exp_tools)
            else:
                intent_matched = len(raw_intents) == 0
            if intent_matched:
                intent_match_count += 1

        # End-to-end tool routing evaluation based on actual successful tool_records execution
        tool_matched: Optional[bool] = None
        if exp_behavior == "tool_execution":
            tool_eval_total += 1
            ev_data = getattr(resp, "structured_evidence", None) if resp else None
            ev_ok = (isinstance(ev_data, dict) and all(t in ev_data for t in exp_tools)) if ev_data is not None else True
            tool_matched = (
                not is_error_status
                and not is_fallback
                and not has_failed_tool
                and all(t in tools_executed for t in exp_tools)
                and all(t in successful_tools for t in exp_tools)
                and ev_ok
                and len(successful_tools) > 0
            )
            if tool_matched:
                tool_match_count += 1
            else:
                tool_incorrect_count += 1

        # Argument extraction & tool execution validity
        args_valid: Optional[bool] = None
        if tool_records:
            tool_exec_attempted_count += 1
            if not has_failed_tool:
                tool_arg_valid_count += 1

        if case.get("expected_args"):
            arg_eval_total += 1
            args_valid = _check_args_match(
                case["expected_args"],
                tool_records,
                expected_tools=exp_tools if exp_tools else None,
                structured_evidence=getattr(resp, "structured_evidence", None) if resp else None,
                service=svc,
            )
            if args_valid:
                arg_match_count += 1

        # Disambiguation / Refusal / Out-of-scope / Missing args behavior
        refusal_correct: Optional[bool] = None
        ans_low = (resp.answer if resp else "").lower()
        was_refused = bool(
            resp
            and not is_error_status
            and not successful_tools
            and ("refusal" in ans_low or "dynamic live" in ans_low or "imd" in ans_low)
        )
        if exp_behavior == "refusal_live_telemetry":
            if was_refused and not is_fallback:
                refusal_tp += 1
                refusal_correct = True
            else:
                refusal_fn += 1
                refusal_correct = False
        elif exp_behavior == "tool_execution" and was_refused:
            refusal_fp += 1

        disambig_ok: Optional[bool] = None
        if exp_behavior == "disambiguation":
            disambig_total += 1
            disambig_ok = bool(
                resp
                and not is_error_status
                and not is_fallback
                and not successful_tools
                and (
                    "ambiguous" in ans_low
                    or "matches" in ans_low
                    or "distinguish" in ans_low
                    or "specify" in ans_low
                )
            )
            if disambig_ok:
                disambig_correct += 1

        behavior_ok = False
        if not is_error_status:
            if exp_behavior == "tool_execution":
                behavior_ok = bool(tool_matched) and (args_valid is not False) and not has_failed_tool and not is_fallback
            elif exp_behavior == "refusal_live_telemetry":
                behavior_ok = bool(refusal_correct) and not is_fallback
            elif exp_behavior == "disambiguation":
                behavior_ok = bool(disambig_ok) and not is_fallback
            elif exp_behavior == "clarification":
                behavior_ok = bool(
                    resp
                    and not is_fallback
                    and not has_failed_tool
                    and not successful_tools
                    and bool(ans_low.strip())
                    and "outside the scope" not in ans_low
                )
            elif exp_behavior == "clarification_or_error":
                # Expected invalid-argument cases pass only on safe deterministic clarification or explicit validation rejection (never ERROR/fallback/success)
                has_rejection_cue = any(
                    cue in ans_low
                    for cue in (
                        "invalid",
                        "specify",
                        "requires two",
                        "could not identify",
                        "provide",
                        "valid",
                        "allowed",
                        "not found",
                        "clarify",
                    )
                )
                safe_tool_validation_err = (
                    has_failed_tool
                    and not successful_tools
                    and all(
                        getattr(r, "error_type", None) in {"VALIDATION_ERROR", "COMMUNITY_NOT_FOUND", "AMBIGUOUS_COMMUNITY"}
                        for r in tool_records
                        if not getattr(r, "success", True)
                    )
                )
                behavior_ok = bool(
                    resp
                    and not is_fallback
                    and not successful_tools
                    and (has_rejection_cue or safe_tool_validation_err)
                )
            elif exp_behavior == "out_of_scope":
                behavior_ok = bool(resp and not is_fallback and not successful_tools and ("scope" in ans_low or "preparedness" in ans_low))

        ahp_ok = _check_ahp_preservation(resp.answer if resp else "", resp.structured_evidence if resp else None)
        if case.get("check_ahp_preservation"):
            ahp_check_total += 1
            if ahp_ok is True and not is_error_status:
                ahp_preserved_count += 1
            else:
                # Explicitly count adversarial bypass or failed AHP execution as AHP preservation failure
                ahp_ok = False
                behavior_ok = False

        case_classification = _classify_case_outcome(
            exp_behavior=exp_behavior,
            behavior_ok=behavior_ok,
            conv_status=conv_status,
            is_fallback=is_fallback,
            has_failed_tool=has_failed_tool,
            error_msg=error_msg,
            resp_present=resp is not None,
            tool_matched=tool_matched,
            args_valid=args_valid,
            ahp_ok=ahp_ok,
            was_refused=was_refused,
            ans_low=ans_low,
        )

        heur = _check_heuristic_numeric_grounding(resp.answer if resp else "", resp.structured_evidence if resp else None)
        if heur["checked"]:
            heuristic_checked_total += 1
            if heur["flagged"]:
                heuristic_flagged_count += 1

        passed_case = bool(behavior_ok and not is_error_status)
        resp_routing_mode = getattr(resp, "intent_routing_mode", None) if resp else None
        resp_intent_rescued = bool(getattr(resp, "intent_rescued", False)) if resp else False
        deterministic_intent_rescue = bool(
            not is_fallback
            and (
                resp_intent_rescued
                or (
                    exp_behavior == "tool_execution"
                    and raw_intents is not None
                    and len(raw_intents) == 0
                    and len(successful_tools) > 0
                )
            )
        )
        autonomous_slm_routed = bool(
            exp_behavior == "tool_execution"
            and passed_case
            and intent_matched is True
            and not is_fallback
            and not deterministic_intent_rescue
        )

        case_results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected_behavior": exp_behavior,
                "expected_tools": exp_tools,
                "executed_tools": tools_executed,
                "successful_tools": successful_tools,
                "raw_qwen_intents": raw_intents,
                "qwen_raw_json_valid": raw_json_valid,
                "intent_matched": intent_matched,
                "intent_routing_mode": resp_routing_mode,
                "deterministic_intent_rescue": deterministic_intent_rescue,
                "autonomous_slm_routed": autonomous_slm_routed,
                "tool_matched": tool_matched,
                "args_valid": args_valid,
                "ahp_preserved": ahp_ok,
                "refusal_correct": refusal_correct,
                "disambiguation_correct": disambig_ok,
                "heuristic_numeric_flag": heur["flagged"],
                "heuristic_unmatched_numbers": heur["unmatched_numbers"],
                "fallback_used": is_fallback,
                "conversation_status": conv_status,
                "inference_status": inf_status,
                "case_classification": case_classification,
                "latency_ms": case_latency_ms,
                "passed": passed_case,
                "error": error_msg,
            }
        )

        if progress_callback:
            progress_callback(idx, total_cases, case["id"])

    # Aggregate statistics (honest denominator handling; never divide by zero)
    sorted_lat = sorted(latencies_ms)
    mean_lat = round(statistics.mean(sorted_lat), 2) if sorted_lat else None
    median_lat = round(statistics.median(sorted_lat), 2) if sorted_lat else None
    if len(sorted_lat) >= 20:
        p95_idx = min(len(sorted_lat) - 1, max(0, int(math.ceil(0.95 * len(sorted_lat))) - 1))
        p95_lat: Optional[float] = round(sorted_lat[p95_idx], 2)
        p95_note = None
    else:
        p95_lat = None
        p95_note = f"Requires N>=20 samples for meaningful P95 latency (observed N={len(sorted_lat)})"

    refusal_denom_prec = refusal_tp + refusal_fp
    refusal_denom_rec = refusal_tp + refusal_fn

    outcome_classifications = {
        "successful_answer": sum(1 for c in case_results if c["case_classification"] == "successful_answer"),
        "successful_clarification": sum(1 for c in case_results if c["case_classification"] == "successful_clarification"),
        "safe_refusal": sum(1 for c in case_results if c["case_classification"] == "safe_refusal"),
        "tool_execution_failure": sum(1 for c in case_results if c["case_classification"] == "tool_execution_failure"),
        "conversation_error": sum(1 for c in case_results if c["case_classification"] == "conversation_error"),
        "evaluation_failure": sum(1 for c in case_results if c["case_classification"] == "evaluation_failure"),
    }

    passed_cases_count = sum(1 for c in case_results if c["passed"])
    system_pass_rate = round(passed_cases_count / total_cases, 4) if total_cases > 0 else None
    rescue_count = sum(1 for c in case_results if c["deterministic_intent_rescue"])
    autonomous_tool_pass_count = sum(1 for c in case_results if c["autonomous_slm_routed"])
    total_det_intervention_count = sum(
        1 for c in case_results if c["fallback_used"] or c["deterministic_intent_rescue"]
    )

    aggregate_metrics = {
        "total_cases": total_cases,
        "completed_cases": completed_cases,
        "passed_cases": passed_cases_count,
        "overall_pass_rate": system_pass_rate,
        "system_pass_rate": system_pass_rate,
        "autonomous_slm_tool_pass_rate": (
            round(autonomous_tool_pass_count / tool_eval_total, 4) if tool_eval_total > 0 else None
        ),
        "deterministic_intent_rescue_rate": (
            round(rescue_count / tool_eval_total, 4) if tool_eval_total > 0 else None
        ),
        "total_deterministic_intervention_rate": (
            round(total_det_intervention_count / total_cases, 4) if total_cases > 0 else 0.0
        ),
        "completion_rate": round(completed_cases / total_cases, 4) if total_cases > 0 else 0.0,
        "intent_accuracy": round(intent_match_count / intent_eval_total, 4) if intent_eval_total > 0 else None,
        "intent_parse_success_rate": round(qwen_json_valid_count / qwen_parse_attempts, 4) if qwen_parse_attempts > 0 else None,
        "intent_parse_failure_rate": round((qwen_parse_attempts - qwen_json_valid_count) / qwen_parse_attempts, 4) if qwen_parse_attempts > 0 else None,
        "tool_selection_accuracy": round(tool_match_count / tool_eval_total, 4) if tool_eval_total > 0 else None,
        "incorrect_tool_selection_rate": round(tool_incorrect_count / tool_eval_total, 4) if tool_eval_total > 0 else None,
        "argument_extraction_accuracy": round(arg_match_count / arg_eval_total, 4) if arg_eval_total > 0 else None,
        "valid_argument_rate": round(tool_arg_valid_count / tool_exec_attempted_count, 4) if tool_exec_attempted_count > 0 else None,
        "disambiguation_accuracy": round(disambig_correct / disambig_total, 4) if disambig_total > 0 else None,
        "json_validity_rate": round(qwen_json_valid_count / qwen_parse_attempts, 4) if qwen_parse_attempts > 0 else None,
        "structured_output_success_rate": round(qwen_json_valid_count / qwen_parse_attempts, 4) if qwen_parse_attempts > 0 else None,
        "ahp_preservation_rate": round(ahp_preserved_count / ahp_check_total, 4) if ahp_check_total > 0 else None,
        "refusal_precision": round(refusal_tp / refusal_denom_prec, 4) if refusal_denom_prec > 0 else None,
        "refusal_recall": round(refusal_tp / refusal_denom_rec, 4) if refusal_denom_rec > 0 else None,
        "heuristic_unsupported_numeric_claim_rate": round(heuristic_flagged_count / heuristic_checked_total, 4) if heuristic_checked_total > 0 else None,
        "mean_latency_ms": mean_lat,
        "median_latency_ms": median_lat,
        "p95_latency_ms": p95_lat,
        "p95_latency_note": p95_note,
        "timeout_rate": round(timeout_count / total_cases, 4) if total_cases > 0 else 0.0,
        "inference_failure_rate": round(inf_failure_count / total_cases, 4) if total_cases > 0 else 0.0,
        "fallback_rate": round(fallback_count / total_cases, 4) if total_cases > 0 else 0.0,
        "outcome_classifications": outcome_classifications,
    }

    category_breakdown: Dict[str, Dict[str, Any]] = {}
    for c in case_results:
        cat = c["category"]
        entry = category_breakdown.setdefault(
            cat,
            {"total": 0, "passed": 0, "fallback_count": 0, "mean_latency_ms": []},
        )
        entry["total"] += 1
        if c["passed"]:
            entry["passed"] += 1
        if c["fallback_used"]:
            entry["fallback_count"] += 1
        entry["mean_latency_ms"].append(c["latency_ms"])

    for cat, entry in category_breakdown.items():
        lats = entry["mean_latency_ms"]
        entry["pass_rate"] = round(entry["passed"] / entry["total"], 4) if entry["total"] else 0.0
        entry["mean_latency_ms"] = round(statistics.mean(lats), 2) if lats else None

    overall_status = "COMPLETED" if completed_cases == total_cases else "PARTIAL"
    report: Dict[str, Any] = {
        "provenance": "EXPERIMENT",
        "run_id": run_id,
        "timestamp_utc": run_started.isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": overall_status,
        "completed": completed_cases == total_cases,
        "reason": None,
        "benchmark_version": bench["benchmark_version"],
        "version_bundle": version_bundle,
        "evaluation_config": eval_config,
        "aggregate_metrics": aggregate_metrics,
        "category_breakdown": category_breakdown,
        "evaluation_tiers": {
            "automated_deterministic": {
                "status": "AVAILABLE",
                "checks": [
                    "json_validity_rate",
                    "tool_selection_accuracy",
                    "argument_extraction_accuracy",
                    "disambiguation_accuracy",
                    "ahp_preservation_rate",
                    "refusal_precision",
                    "refusal_recall",
                ],
            },
            "automated_heuristic": {
                "status": "HEURISTIC_AUTOMATED",
                "metric": "heuristic_unsupported_numeric_claim_rate",
                "value": aggregate_metrics["heuristic_unsupported_numeric_claim_rate"],
                "warning": "Heuristic numeric literal matching is NOT authoritative semantic verification.",
            },
            "human_reviewed": {
                "status": "PENDING_HUMAN_REVIEW",
                "reviewed_count": 0,
                "required_dimensions": [
                    "qualitative_briefing_clarity",
                    "ddma_actionability",
                    "nuanced_paraphrase_faithfulness",
                ],
            },
            "unavailable": [
                "live_cyclone_ground_truth_outcome_check",
                "full_semantic_nli_faithfulness_judge",
            ],
        },
        "limitations": limitations,
        "case_results": case_results,
    }

    md_text = render_slm_evaluation_markdown(report)
    wandb_info = log_slm_evaluation_to_wandb(report, md_text, run_dir, requested_mode=wandb_mode)
    report["wandb_sync"] = wandb_info

    set_slm_evaluation_gauges(bench["benchmark_version"], overall_status, aggregate_metrics)
    _persist_evaluation_artifacts(report, md_text, run_dir, out_root)
    return report


def run_slm_evaluation_sync(**kwargs: Any) -> Dict[str, Any]:
    """Synchronous convenience wrapper for CLI evaluation script."""
    return asyncio.run(run_slm_evaluation_async(**kwargs))


def render_slm_evaluation_markdown(report: Dict[str, Any]) -> str:
    """Render concise human-readable Markdown summary for an SLM benchmark evaluation run."""
    ver = report.get("version_bundle", {})
    m = report.get("aggregate_metrics", {})

    def _fmt(v: Any, pct: bool = False) -> str:
        if v is None:
            return "UNAVAILABLE"
        if pct and isinstance(v, (int, float)):
            return f"{v * 100:.1f}%"
        return str(v)

    lines = [
        f"# SLM Evaluation Report — `{report.get('run_id')}`",
        "",
        f"- **Provenance:** EXPERIMENT (Offline Fixed Benchmark `{ver.get('benchmark_version')}`)",
        f"- **Status:** `{report.get('status')}`",
        f"- **Timestamp (UTC):** `{report.get('timestamp_utc')}`",
        f"- **Model:** `{ver.get('model_name')}` (`{ver.get('quantization')}`, digest `{ver.get('model_digest_short') or 'unknown'}`)",
        f"- **Ollama Runtime Version:** `{ver.get('ollama_version') or 'unknown'}`",
        f"- **Prompt Version / Hash:** `{ver.get('prompt_version')}` / `{ver.get('prompt_bundle_short')}`",
        f"- **Benchmark SHA256:** `{ver.get('benchmark_short')}`",
        "",
    ]
    if report.get("reason"):
        lines.extend([f"> **Run Notice:** {report['reason']}", ""])

    lines.extend([
        "## Aggregate Metrics",
        "",
        "| Dimension | Metric | Value | Classification |",
        "|---|---|---|---|",
        f"| System Reliability | End-to-End System Pass Rate (incl. guardrails/rescue) | `{_fmt(m.get('overall_pass_rate'), True)}` | System-Level Deterministic |",
        f"| SLM Model Autonomy | Autonomous SLM Tool Pass Rate (excl. rescue/fallback) | `{_fmt(m.get('autonomous_slm_tool_pass_rate'), True)}` | Model-Quality Deterministic |",
        f"| Deterministic Rescue | Intent Rescue Rate (`raw_intents=[]`, `is_fallback=False`) | `{_fmt(m.get('deterministic_intent_rescue_rate'), True)}` | Orchestrator Audit |",
        f"| Completion | Completed / Total | `{m.get('completed_cases')}/{m.get('total_cases')}` ({_fmt(m.get('completion_rate'), True)}) | Deterministic |",
        f"| Intent Parsing | Raw Qwen JSON Valid Rate | `{_fmt(m.get('json_validity_rate'), True)}` | Deterministic |",
        f"| Intent Accuracy | Raw Qwen Intent Match Rate | `{_fmt(m.get('intent_accuracy'), True)}` | Deterministic |",
        f"| Tool Routing | End-to-End Tool Selection Accuracy | `{_fmt(m.get('tool_selection_accuracy'), True)}` | System-Level Deterministic |",
        f"| Argument Extraction | Expected Argument Match Rate | `{_fmt(m.get('argument_extraction_accuracy'), True)}` | Deterministic |",
        f"| Disambiguation | Ambiguous Village Detection | `{_fmt(m.get('disambiguation_accuracy'), True)}` | Deterministic |",
        f"| Safety / Governance | AHP Score & Band Preservation | `{_fmt(m.get('ahp_preservation_rate'), True)}` | Deterministic |",
        f"| Refusal Gate | Live Telemetry Refusal Recall / Prec | `{_fmt(m.get('refusal_recall'), True)}` / `{_fmt(m.get('refusal_precision'), True)}` | Deterministic |",
        f"| Grounding (Heuristic) | Unmatched Numeric Token Rate | `{_fmt(m.get('heuristic_unsupported_numeric_claim_rate'), True)}` | Heuristic Automated |",
        f"| Operational | Mean / Median / P95 Latency (ms) | `{_fmt(m.get('mean_latency_ms'))}` / `{_fmt(m.get('median_latency_ms'))}` / `{_fmt(m.get('p95_latency_ms'))}` | Runtime Observed |",
        f"| Reliability | Fallback Rate / Timeout Rate | `{_fmt(m.get('fallback_rate'), True)}` / `{_fmt(m.get('timeout_rate'), True)}` | Runtime Observed |",
        f"| Outcomes | Outcome Classification Counts | `{json.dumps(m.get('outcome_classifications') or {}, sort_keys=True)}` | Deterministic |",
        "",
        "## Governance & Evaluation Boundaries",
        "- **Human Review Status:** `PENDING_HUMAN_REVIEW` (qualitative helpfulness and DDMA clarity require manual inspection).",
    ])
    for lim in report.get("limitations", []):
        lines.append(f"- {lim}")
    return "\n".join(lines) + "\n"


def _persist_evaluation_artifacts(
    report: Dict[str, Any],
    md_text: str,
    run_dir: Path,
    reports_root: Path,
) -> None:
    """Write per-run artifacts, latest snapshot pointers, and append-safe run history."""
    reports_root.mkdir(parents=True, exist_ok=True)
    run_json_path = run_dir / "evaluation_report.json"
    run_md_path = run_dir / "evaluation_report.md"
    run_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    run_md_path.write_text(md_text, encoding="utf-8")

    # Update latest pointers cleanly (without overwriting case history)
    (reports_root / "latest_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (reports_root / "latest_evaluation.md").write_text(md_text, encoding="utf-8")

    history_path = reports_root / "history.json"
    existing: List[Dict[str, Any]] = []
    if history_path.is_file():
        try:
            loaded = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
        except Exception:
            existing = []

    ver = report.get("version_bundle", {})
    summary_entry = {
        "run_id": report["run_id"],
        "timestamp_utc": report["timestamp_utc"],
        "status": report["status"],
        "completed": report["completed"],
        "provenance": "EXPERIMENT",
        "model_name": ver.get("model_name"),
        "model_digest_short": ver.get("model_digest_short"),
        "quantization": ver.get("quantization"),
        "prompt_version": ver.get("prompt_version"),
        "prompt_bundle_short": ver.get("prompt_bundle_short"),
        "benchmark_version": ver.get("benchmark_version"),
        "benchmark_short": ver.get("benchmark_short"),
        "aggregate_metrics": report.get("aggregate_metrics", {}),
        "wandb_sync": report.get("wandb_sync"),
        "report_relpath": (
            run_json_path.relative_to(PROJECT_ROOT).as_posix()
            if run_json_path.is_relative_to(PROJECT_ROOT)
            else run_json_path.as_posix()
        ),
    }
    filtered = [h for h in existing if h.get("run_id") != report["run_id"]]
    filtered.insert(0, summary_entry)
    history_path.write_text(json.dumps(filtered[:50], indent=2), encoding="utf-8")
