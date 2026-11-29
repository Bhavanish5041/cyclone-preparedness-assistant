"""Weights & Biases Experiment Tracking for CYCLONE INTEL SLM Evaluation.

Dedicated W&B project: `cyclone-intel-slm-evaluation`.

Guarantees:
- Reuses `resolve_wandb_mode` and `is_wandb_authenticated` from `src/tracking/wandb_logger.py`.
- Logs strictly anonymized metadata, prompt/model versions, aggregate metrics, and sanitized artifacts.
- Never logs API keys, credentials, private user data, or raw chatbot conversations.
- Offline evaluation and local report generation always succeed even when W&B is disabled or unreachable.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import wandb

from src.tracking.wandb_logger import is_wandb_authenticated, resolve_wandb_mode

logger = logging.getLogger("slm_wandb")

SLM_WANDB_PROJECT = "cyclone-intel-slm-evaluation"


def _sanitize_run_for_wandb(report: Dict[str, Any]) -> Dict[str, Any]:
    """Strip individual prompt/response strings before uploading sanitized summary artifacts."""
    case_outcomes_sanitized = [
        {
            "id": c.get("id"),
            "category": c.get("category"),
            "expected_behavior": c.get("expected_behavior"),
            "case_classification": c.get("case_classification"),
            "passed": c.get("passed"),
            "qwen_raw_json_valid": c.get("qwen_raw_json_valid"),
            "intent_matched": c.get("intent_matched"),
            "tool_matched": c.get("tool_matched"),
            "args_valid": c.get("args_valid"),
            "ahp_preserved": c.get("ahp_preserved"),
            "refusal_correct": c.get("refusal_correct"),
            "fallback_used": c.get("fallback_used"),
            "latency_ms": c.get("latency_ms"),
            "inference_status": c.get("inference_status"),
        }
        for c in report.get("case_results", [])
    ]
    return {
        "run_id": report.get("run_id"),
        "timestamp_utc": report.get("timestamp_utc"),
        "status": report.get("status"),
        "version_bundle": report.get("version_bundle"),
        "evaluation_config": report.get("evaluation_config"),
        "aggregate_metrics": report.get("aggregate_metrics"),
        "category_breakdown": report.get("category_breakdown"),
        "evaluation_tiers": report.get("evaluation_tiers"),
        "limitations": report.get("limitations"),
        "case_outcomes_sanitized": case_outcomes_sanitized,
    }


def log_slm_evaluation_to_wandb(
    report: Dict[str, Any],
    markdown_report: str,
    run_dir: Path,
    requested_mode: Optional[str] = None,
    project_name: str = SLM_WANDB_PROJECT,
    entity: Optional[str] = None,
) -> Dict[str, Any]:
    """Log an SLM benchmark evaluation run and sanitized artifacts to W&B safely."""
    resolved_mode = resolve_wandb_mode(requested_mode)
    resolved_entity = entity or os.environ.get("WANDB_ENTITY") or None

    if resolved_mode == "disabled":
        return {
            "status": "disabled",
            "project": project_name,
            "entity": resolved_entity,
            "requested_mode": requested_mode or "disabled",
            "effective_mode": "disabled",
            "authenticated": is_wandb_authenticated(),
            "run_id": None,
            "run_name": None,
            "run_url": None,
            "reason": "W&B logging disabled; local reports preserved.",
        }

    # Check if user explicitly asked for online when unauthenticated -> resolve_wandb_mode fell back to offline
    unauth_fallback = (requested_mode or "").strip().lower() == "online" and resolved_mode != "online"

    ver = report.get("version_bundle", {})
    metrics = report.get("aggregate_metrics", {})
    cfg = report.get("evaluation_config", {})
    run_name = f"qwen25-05b-{ver.get('prompt_bundle_short', 'prompt')}-{report.get('run_id', 'eval')}"

    sanitized_dir = run_dir / "wandb_payload"
    sanitized_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = sanitized_dir / "slm_evaluation_summary.json"
    summary_md_path = sanitized_dir / "slm_evaluation_report.md"
    metadata_json_path = sanitized_dir / "slm_prompt_model_metadata.json"

    summary_json_path.write_text(json.dumps(_sanitize_run_for_wandb(report), indent=2), encoding="utf-8")
    summary_md_path.write_text(markdown_report, encoding="utf-8")
    metadata_json_path.write_text(
        json.dumps(
            {
                "version_bundle": ver,
                "evaluation_config": cfg,
                "limitations": report.get("limitations", []),
                "privacy_notice": "Raw user chatbot queries and conversational logs are excluded by policy.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    run = None
    try:
        init_kwargs: Dict[str, Any] = {
            "project": project_name,
            "name": run_name,
            "job_type": "slm_offline_benchmark",
            "group": f"prompt-{ver.get('prompt_version', '1.0.0')}",
            "mode": resolved_mode,
            "tags": [
                "slm",
                "qwen2.5-0.5b-instruct",
                f"bench-{ver.get('benchmark_version', 'v1.0.0')}",
                f"status-{report.get('status', 'unknown').lower()}",
            ],
            "config": {
                "model_name": ver.get("model_name"),
                "model_digest": ver.get("model_digest"),
                "quantization": ver.get("quantization"),
                "ollama_version": ver.get("ollama_version"),
                "prompt_version": ver.get("prompt_version"),
                "prompt_bundle_hash": ver.get("prompt_bundle_hash"),
                "benchmark_version": ver.get("benchmark_version"),
                "benchmark_sha256": ver.get("benchmark_sha256"),
                "evaluation_script_version": ver.get("evaluation_script_version"),
                "git_commit": ver.get("git_commit"),
                "evaluation_date_utc": report.get("timestamp_utc"),
                **cfg,
            },
            "reinit": True,
        }
        if resolved_entity:
            init_kwargs["entity"] = resolved_entity

        run = wandb.init(**init_kwargs)
        numeric_metrics = {
            k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if numeric_metrics:
            run.log(numeric_metrics)

        artifact = wandb.Artifact(
            name=f"slm-eval-{ver.get('benchmark_version', 'v1')}",
            type="slm-evaluation",
            description="Sanitized Qwen 2.5 0.5B benchmark evaluation metrics, Markdown summary, and version manifest.",
            metadata={
                "model_name": ver.get("model_name"),
                "model_digest_short": ver.get("model_digest_short"),
                "prompt_bundle_short": ver.get("prompt_bundle_short"),
                "benchmark_version": ver.get("benchmark_version"),
                "status": report.get("status"),
            },
        )
        artifact.add_file(str(summary_json_path))
        artifact.add_file(str(summary_md_path))
        artifact.add_file(str(metadata_json_path))
        run.log_artifact(artifact)

        run_id_val = getattr(run, "id", None)
        run_url_val = getattr(run, "url", None)
        actual_entity = getattr(run, "entity", None) or resolved_entity

        if unauth_fallback:
            sync_status = "offline_unauthenticated_fallback"
            reason = "Online W&B requested without active credentials; saved offline run locally."
        elif resolved_mode == "online":
            sync_status = "synced"
            reason = None
        else:
            sync_status = "offline_saved"
            reason = "Saved offline W&B run locally; run `wandb sync` to upload when desired."

        return {
            "status": sync_status,
            "project": project_name,
            "entity": actual_entity,
            "requested_mode": requested_mode or resolved_mode,
            "effective_mode": resolved_mode,
            "authenticated": is_wandb_authenticated(),
            "run_id": run_id_val,
            "run_name": run_name,
            "run_url": run_url_val,
            "reason": reason,
        }
    except Exception as exc:
        logger.warning("W&B logging skipped (%s); local reports generated cleanly.", type(exc).__name__)
        return {
            "status": "unavailable",
            "project": project_name,
            "entity": resolved_entity,
            "requested_mode": requested_mode or resolved_mode,
            "effective_mode": resolved_mode,
            "authenticated": is_wandb_authenticated(),
            "run_id": None,
            "run_name": run_name,
            "run_url": None,
            "reason": f"W&B unavailable ({type(exc).__name__}); local evaluation reports generated safely.",
        }
    finally:
        if run is not None:
            try:
                wandb.finish(quiet=True)
            except Exception:
                pass
