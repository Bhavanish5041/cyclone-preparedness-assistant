"""Safe Asynchronous SLM Evaluation Manager, History Reader & Comparison Service.

Restricts UI/API-triggered evaluations strictly to validated local benchmark
presets without arbitrary command execution, tracks background progress cleanly,
and blocks duplicate concurrent evaluations.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import threading
import uuid
from typing import Any, Dict, List, Optional

from src.assistant.decision_support import DecisionSupportService
from src.evaluation.slm_benchmark import load_slm_benchmark
from src.evaluation.slm_evaluator import SLM_REPORTS_ROOT, run_slm_evaluation_async
from src.evaluation.slm_versioning import DEFAULT_BENCHMARK_PATH, get_slm_version_bundle
from src.monitoring.slm_drift import compute_slm_usage_drift_snapshot
from src.monitoring.slm_health import check_slm_health_async
from src.monitoring.slm_telemetry import get_slm_prometheus_snapshot

logger = logging.getLogger("slm_runner_service")

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
PRESET_CASE_COUNTS: Dict[str, Optional[int]] = {
    "quick_15": 15,
    "standard_30": 30,
    "full_60": None,
}
ALLOWED_WANDB_MODES = {"offline", "online", "disabled"}


def _read_json_safe(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def get_latest_evaluation_envelope(reports_root: Optional[Path] = None) -> Dict[str, Any]:
    root = reports_root or SLM_REPORTS_ROOT
    latest_path = root / "latest_evaluation.json"
    data = _read_json_safe(latest_path)
    if not isinstance(data, dict):
        return {
            "available": False,
            "status": "UNAVAILABLE",
            "provenance": "EXPERIMENT",
            "reason": "No SLM benchmark evaluation report exists yet. Run the SLM evaluation script or trigger one from the dashboard.",
            "data": None,
        }
    return {
        "available": True,
        "status": str(data.get("status", "AVAILABLE")),
        "provenance": "EXPERIMENT",
        "reason": data.get("reason"),
        "data": data,
    }


def list_evaluation_history(reports_root: Optional[Path] = None) -> Dict[str, Any]:
    root = reports_root or SLM_REPORTS_ROOT
    hist_path = root / "history.json"
    rows = _read_json_safe(hist_path)
    if not isinstance(rows, list) or len(rows) == 0:
        return {
            "available": False,
            "provenance": "EXPERIMENT",
            "total_runs": 0,
            "runs": [],
            "reason": "No historical SLM evaluation runs recorded yet.",
        }
    return {
        "available": True,
        "provenance": "EXPERIMENT",
        "total_runs": len(rows),
        "runs": rows,
        "reason": None,
    }


def get_evaluation_run_detail(run_id: str, reports_root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    if not SAFE_ID_RE.match(run_id or ""):
        raise ValueError("Invalid run identifier format.")
    root = reports_root or SLM_REPORTS_ROOT
    target = (root / "runs" / run_id / "evaluation_report.json").resolve()
    root_resolved = root.resolve()
    if root_resolved not in target.parents:
        raise ValueError("Invalid run path resolution.")
    data = _read_json_safe(target)
    if not isinstance(data, dict):
        return None
    return data


def compare_evaluation_runs(
    run_a_id: str,
    run_b_id: str,
    reports_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare two historical SLM evaluation runs (run_b minus run_a deltas)."""
    run_a = get_evaluation_run_detail(run_a_id, reports_root=reports_root)
    if run_a is None:
        raise FileNotFoundError(f"Evaluation run '{run_a_id}' not found.")
    run_b = get_evaluation_run_detail(run_b_id, reports_root=reports_root)
    if run_b is None:
        raise FileNotFoundError(f"Evaluation run '{run_b_id}' not found.")

    ma = run_a.get("aggregate_metrics", {})
    mb = run_b.get("aggregate_metrics", {})
    metric_keys = [
        "completion_rate",
        "overall_pass_rate",
        "intent_accuracy",
        "tool_selection_accuracy",
        "argument_extraction_accuracy",
        "disambiguation_accuracy",
        "json_validity_rate",
        "ahp_preservation_rate",
        "refusal_recall",
        "fallback_rate",
        "mean_latency_ms",
        "median_latency_ms",
    ]
    deltas: Dict[str, Optional[float]] = {}
    for k in metric_keys:
        va = ma.get(k)
        vb = mb.get(k)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            deltas[k] = round(float(vb) - float(va), 4)
        else:
            deltas[k] = None

    va_ver = run_a.get("version_bundle", {})
    vb_ver = run_b.get("version_bundle", {})
    version_changes = {
        "prompt_changed": va_ver.get("prompt_bundle_hash") != vb_ver.get("prompt_bundle_hash"),
        "model_digest_changed": va_ver.get("model_digest") != vb_ver.get("model_digest"),
        "benchmark_changed": va_ver.get("benchmark_sha256") != vb_ver.get("benchmark_sha256"),
    }

    return {
        "provenance": "EXPERIMENT",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_a": {
            "run_id": run_a.get("run_id"),
            "timestamp_utc": run_a.get("timestamp_utc"),
            "status": run_a.get("status"),
            "version_bundle": va_ver,
            "aggregate_metrics": ma,
        },
        "run_b": {
            "run_id": run_b.get("run_id"),
            "timestamp_utc": run_b.get("timestamp_utc"),
            "status": run_b.get("status"),
            "version_bundle": vb_ver,
            "aggregate_metrics": mb,
        },
        "deltas_b_minus_a": deltas,
        "version_changes": version_changes,
    }


def get_slm_governance_summary(
    health: Optional[Dict[str, Any]] = None,
    latest_eval: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble structured SLM governance & limitation metadata for API and dashboard."""
    version_bundle = get_slm_version_bundle(
        benchmark_path=DEFAULT_BENCHMARK_PATH,
        health_snapshot=health,
    )
    eval_data = (latest_eval or {}).get("data")
    return {
        "model_summary": {
            "model_name": version_bundle["model_name"],
            "quantization": version_bundle["quantization"],
            "model_digest": version_bundle["model_digest"],
            "runtime": f"Local Ollama ({version_bundle['ollama_version'] or 'unknown'})",
            "local_only": True,
            "intended_use": (
                "Closed-world conversational intent parsing (7 deterministic AHP/GIS tools) and "
                "evidence-conditioned briefing synthesis for Coastal Karnataka disaster planners."
            ),
            "prohibited_uses": [
                "Overriding deterministic AHP scores or downgrading Band 1 Critical / AHP Low priorities",
                "Forecasting physical cyclone tracks, wind speeds, inundation, or casualties",
                "Fabricating live shelter vacancies, hospital bed availability, or road closures",
                "Autonomous prompt editing, retraining, or promotion without human approval",
            ],
        },
        "version_bundle": version_bundle,
        "evaluation_provenance": {
            "last_evaluation_utc": eval_data.get("timestamp_utc") if eval_data else None,
            "last_evaluation_status": eval_data.get("status") if eval_data else "UNAVAILABLE",
            "automated_checks": [
                "JSON Schema Validity",
                "Tool Routing Accuracy",
                "Argument Match",
                "AHP Score & Band Preservation",
                "Live Telemetry Refusal Precision/Recall",
                "Heuristic Numeric Token Matching (non-authoritative)",
            ],
            "human_reviewed_status": (
                eval_data.get("evaluation_tiers", {}).get("human_reviewed", {}).get("status")
                if eval_data
                else "PENDING_HUMAN_REVIEW"
            ),
            "privacy_policy": "No raw user queries or PII are persisted in Prometheus labels, drift summaries, or W&B runs.",
        },
        "scientific_invariants": [
            "Deterministic AHP composite scores maintain absolute operational precedence.",
            "Logistic Regression classifier is an AHP tier surrogate, never a physical cyclone hazard model.",
            "ML / SLM outputs must never downgrade an authoritative AHP Low unit.",
            "Usage category/tool drift recommends investigation & benchmark re-run only; never proves degradation alone.",
        ],
    }


async def get_slm_overview_snapshot(
    force_refresh_health: bool = False,
    reports_root: Optional[Path] = None,
    service: Optional[DecisionSupportService] = None,
) -> Dict[str, Any]:
    """Compile comprehensive SLM MLOps overview keeping LIVE, EXPERIMENT, W&B, and UNAVAILABLE distinct."""
    health = await check_slm_health_async(force_refresh=force_refresh_health)
    telemetry = get_slm_prometheus_snapshot()
    latest_env = get_latest_evaluation_envelope(reports_root=reports_root)
    history = list_evaluation_history(reports_root=reports_root)
    eval_data = latest_env.get("data")
    drift = compute_slm_usage_drift_snapshot(telemetry_snapshot=telemetry, latest_eval_report=eval_data)
    governance = get_slm_governance_summary(health=health, latest_eval=latest_env)

    wandb_meta: Dict[str, Any] = {
        "provenance": "W&B",
        "available": False,
        "status": "UNAVAILABLE",
        "project": "cyclone-intel-slm-evaluation",
        "run_id": None,
        "run_name": None,
        "run_url": None,
        "reason": "No SLM benchmark evaluation logged yet.",
    }
    if eval_data and isinstance(eval_data.get("wandb_sync"), dict):
        ws = eval_data["wandb_sync"]
        ws_st = str(ws.get("status", "unavailable"))
        wandb_meta = {
            "provenance": "W&B",
            "available": ws_st in ("synced", "offline_saved", "offline_unauthenticated_fallback"),
            "status": ws_st.upper(),
            "project": ws.get("project", "cyclone-intel-slm-evaluation"),
            "entity": ws.get("entity"),
            "run_id": ws.get("run_id"),
            "run_name": ws.get("run_name"),
            "run_url": ws.get("run_url"),
            "effective_mode": ws.get("effective_mode"),
            "reason": ws.get("reason"),
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "health": health,
        "telemetry": telemetry,
        "latest_evaluation": latest_env,
        "history_summary": {
            "available": history["available"],
            "total_runs": history["total_runs"],
            "latest_runs": history["runs"][:10],
        },
        "drift": drift,
        "wandb": wandb_meta,
        "governance": governance,
        "runner_status": _eval_manager.get_status(),
    }


class SlmEvaluationManager:
    """Thread-safe single-flight async manager for safe local benchmark executions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_task: Optional[asyncio.Task[Any]] = None
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._latest_job_id: Optional[str] = None

    def get_status(self, job_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            target_id = job_id or self._latest_job_id
            if not target_id or target_id not in self._jobs:
                return {
                    "job_id": None,
                    "status": "IDLE",
                    "running": False,
                    "completed_cases": 0,
                    "total_cases": 0,
                    "progress_pct": 0.0,
                    "current_case_id": None,
                    "preset": None,
                    "wandb_mode": None,
                    "started_at_utc": None,
                    "finished_at_utc": None,
                    "result_run_id": None,
                    "result_status": None,
                    "error": None,
                }
            return dict(self._jobs[target_id])

    def start_evaluation(
        self,
        preset: str = "quick_15",
        wandb_mode: str = "offline",
        service: Optional[DecisionSupportService] = None,
        reports_root: Optional[Path] = None,
        benchmark_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        if preset not in PRESET_CASE_COUNTS:
            raise ValueError(f"Unsupported benchmark preset '{preset}'. Allowed: {sorted(PRESET_CASE_COUNTS.keys())}")
        if wandb_mode not in ALLOWED_WANDB_MODES:
            raise ValueError(f"Unsupported wandb_mode '{wandb_mode}'. Allowed: {sorted(ALLOWED_WANDB_MODES)}")

        max_cases = PRESET_CASE_COUNTS[preset]
        bench = load_slm_benchmark(benchmark_path=benchmark_path, max_cases=max_cases)
        total_cases = len(bench["cases"])

        with self._lock:
            if self._active_task is not None and not self._active_task.done():
                active = self._jobs.get(self._latest_job_id or "", {})
                raise RuntimeError(f"An SLM evaluation job ({active.get('job_id')}) is already running.")

            job_id = f"job_{uuid.uuid4().hex[:10]}"
            job_state: Dict[str, Any] = {
                "job_id": job_id,
                "status": "RUNNING",
                "running": True,
                "completed_cases": 0,
                "total_cases": total_cases,
                "progress_pct": 0.0,
                "current_case_id": None,
                "preset": preset,
                "wandb_mode": wandb_mode,
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "finished_at_utc": None,
                "result_run_id": None,
                "result_status": None,
                "error": None,
            }
            self._jobs[job_id] = job_state
            self._latest_job_id = job_id

            def _on_progress(done: int, total: int, case_id: str) -> None:
                with self._lock:
                    st = self._jobs[job_id]
                    st["completed_cases"] = done
                    st["total_cases"] = total
                    st["progress_pct"] = round((done / total) * 100.0, 1) if total > 0 else 0.0
                    st["current_case_id"] = case_id

            async def _runner() -> None:
                try:
                    rep = await run_slm_evaluation_async(
                        benchmark_path=benchmark_path,
                        reports_root=reports_root,
                        max_cases=max_cases,
                        wandb_mode=wandb_mode,
                        service=service,
                        progress_callback=_on_progress,
                    )
                    with self._lock:
                        st = self._jobs[job_id]
                        st["status"] = "COMPLETED" if rep.get("completed") else str(rep.get("status", "INCOMPLETE"))
                        st["running"] = False
                        st["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
                        st["result_run_id"] = rep.get("run_id")
                        st["result_status"] = rep.get("status")
                        if not rep.get("completed"):
                            st["error"] = rep.get("reason")
                except Exception as exc:
                    logger.exception("Background SLM evaluation failed cleanly")
                    with self._lock:
                        st = self._jobs[job_id]
                        st["status"] = "FAILED"
                        st["running"] = False
                        st["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
                        st["error"] = f"{type(exc).__name__}: {exc}"

            loop = asyncio.get_running_loop()
            self._active_task = loop.create_task(_runner())
            return dict(job_state)


_eval_manager = SlmEvaluationManager()


def get_slm_evaluation_manager() -> SlmEvaluationManager:
    """Return global singleton managing background SLM evaluation jobs."""
    return _eval_manager
