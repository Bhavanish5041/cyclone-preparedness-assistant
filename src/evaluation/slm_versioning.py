"""SLM Prompt, Evaluation Config, and Model Version Tracking.

Tracks prompt hashes (even when model weights remain unchanged), benchmark
dataset SHA256 digests, evaluation runner script versions, and Git commit hashes
to support reproducible comparison of SLM evaluation runs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SLM_PROMPT_VERSION = "1.0.0"
SLM_EVALUATION_SCRIPT_VERSION = "1.0.0"
DEFAULT_BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmarks" / "slm_benchmark_v1.json"


def compute_sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_git_commit_short() -> Optional[str]:
    """Return short HEAD commit hash if inside a Git checkout without mutating state."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return out.decode("utf-8").strip() or None
    except Exception:
        return None


def get_prompt_version_manifest() -> Dict[str, Any]:
    """Compute canonical SHA256 fingerprint across active SLM prompts & refusal rules."""
    from src.assistant.llm.orchestrator import QWEN_SYSTEM_INSTRUCTION
    from src.assistant.llm.prompts import SCIENTIFIC_PRECEDENCE_DISCLAIMER, SYSTEM_INSTRUCTION
    from src.assistant.safety.refusal_gate import RefusalGate

    orchestrator_path = PROJECT_ROOT / "src" / "assistant" / "llm" / "orchestrator.py"
    intent_template_snippet = ""
    if orchestrator_path.is_file():
        src = orchestrator_path.read_text(encoding="utf-8")
        marker = "async def _parse_query_intent_with_qwen"
        end_marker = "try:\n            with slm_stage_context"
        i0 = src.find(marker)
        i1 = src.find(end_marker, i0) if i0 != -1 else -1
        if i0 != -1 and i1 != -1:
            intent_template_snippet = src[i0:i1]

    components = {
        "qwen_system_instruction_sha256": compute_sha256_text(QWEN_SYSTEM_INSTRUCTION),
        "system_instruction_sha256": compute_sha256_text(SYSTEM_INSTRUCTION),
        "scientific_precedence_disclaimer_sha256": compute_sha256_text(SCIENTIFIC_PRECEDENCE_DISCLAIMER),
        "intent_prompt_template_sha256": compute_sha256_text(intent_template_snippet),
        "refusal_patterns_sha256": compute_sha256_text(json.dumps(RefusalGate.DYNAMIC_INDICATORS, sort_keys=True)),
    }
    bundle_hash = compute_sha256_text(json.dumps(components, sort_keys=True))

    return {
        "prompt_version": SLM_PROMPT_VERSION,
        "prompt_bundle_hash": bundle_hash,
        "prompt_bundle_short": bundle_hash[:12],
        "components": components,
    }


def get_slm_version_bundle(
    benchmark_path: Optional[Path] = None,
    health_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble unified version tracking manifest across model, prompt, benchmark, and code."""
    b_path = benchmark_path or DEFAULT_BENCHMARK_PATH
    b_sha = compute_sha256_file(b_path)
    b_canonical_sha: Optional[str] = None
    b_version = None
    b_count = None
    if b_path.is_file():
        try:
            payload = json.loads(b_path.read_text(encoding="utf-8"))
            b_version = payload.get("benchmark_version")
            b_count = len(payload.get("cases", []))
            b_canonical_sha = compute_sha256_text(json.dumps(payload, sort_keys=True))
        except Exception:
            pass

    prompts = get_prompt_version_manifest()
    model_info = health_snapshot or {}

    return {
        "model_name": model_info.get("configured_model", "qwen2.5:0.5b-instruct"),
        "model_digest": model_info.get("model_digest"),
        "model_digest_short": model_info.get("model_digest_short"),
        "quantization": model_info.get("quantization") or "Q4_K_M",
        "ollama_version": model_info.get("runtime_version"),
        "prompt_version": prompts["prompt_version"],
        "prompt_bundle_hash": prompts["prompt_bundle_hash"],
        "prompt_bundle_short": prompts["prompt_bundle_short"],
        "benchmark_version": b_version or "unknown",
        "benchmark_sha256": b_sha,
        "benchmark_short": b_sha[:12] if b_sha else None,
        "benchmark_canonical_json_sha256": b_canonical_sha,
        "benchmark_canonical_short": b_canonical_sha[:12] if b_canonical_sha else None,
        "benchmark_case_count": b_count,
        "evaluation_script_version": SLM_EVALUATION_SCRIPT_VERSION,
        "git_commit": get_git_commit_short(),
    }
