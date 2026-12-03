#!/usr/bin/env python3
"""Standalone CLI runner for CYCLONE INTEL Qwen 2.5 0.5B Benchmark Evaluation.

Usage:
    .venv/bin/python scripts/run_slm_evaluation.py --wandb-mode offline
    .venv/bin/python scripts/run_slm_evaluation.py --max-cases 15 --wandb-mode online
    .venv/bin/python scripts/run_slm_evaluation.py --live --compare-baseline
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.slm_benchmark import validate_benchmark_against_repository_data
from src.evaluation.slm_evaluator import SLM_REPORTS_ROOT, run_slm_evaluation_sync
from src.monitoring.slm_health import check_slm_health_async
from src.monitoring.slm_telemetry import get_slm_prometheus_snapshot

DEFAULT_BASELINE_RUN_ID = "slm_eval_20261127T210453Z"


def _load_baseline_report(reports_dir: Path, baseline_path: Optional[Path]) -> Dict[str, Any]:
    """Load the pre-remediation baseline evaluation report for comparative audit."""
    candidates: List[Path] = []
    if baseline_path is not None:
        candidates.append(baseline_path)
    candidates.extend([
        reports_dir / "runs" / DEFAULT_BASELINE_RUN_ID / "evaluation_report.json",
        SLM_REPORTS_ROOT / "runs" / DEFAULT_BASELINE_RUN_ID / "evaluation_report.json",
    ])
    for path in candidates:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(
        f"Baseline evaluation report not found. Checked: {[str(p) for p in candidates]}"
    )


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "UNAVAILABLE"
    return f"{val * 100:.1f}%"


def _fmt_delta_pct(new_val: Optional[float], old_val: Optional[float], lower_is_better: bool = False) -> str:
    if new_val is None or old_val is None:
        return "N/A"
    diff_pp = (new_val - old_val) * 100.0
    sign = "+" if diff_pp > 0 else ""
    if lower_is_better:
        tag = "improved" if diff_pp < 0 else ("regressed" if diff_pp > 0 else "unchanged")
    else:
        tag = "improved" if diff_pp > 0 else ("regressed" if diff_pp < 0 else "unchanged")
    return f"{sign}{diff_pp:.1f} pp ({tag})"


def _fmt_delta_ms(new_val: Optional[float], old_val: Optional[float]) -> str:
    if new_val is None or old_val is None:
        return "N/A"
    diff = new_val - old_val
    pct = ((new_val - old_val) / old_val) * 100.0 if old_val > 0 else 0.0
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.1f} ms ({sign}{pct:.1f}%)"


def _compute_audited_non_fallback_pass_stats(report: Dict[str, Any]) -> Tuple[Optional[int], Optional[float], int]:
    """Compute pass counts excluding fallback/ERROR cases directly from case_results."""
    cases = report.get("case_results") or []
    total = len(cases) or report.get("aggregate_metrics", {}).get("total_cases")
    if not cases:
        m = report.get("aggregate_metrics", {})
        return m.get("passed_cases"), m.get("overall_pass_rate"), 0

    excluded = sum(
        1
        for c in cases
        if c.get("passed") and (c.get("fallback_used") or c.get("conversation_status") == "ERROR")
    )
    audited_passed = sum(
        1
        for c in cases
        if c.get("passed") and not c.get("fallback_used") and c.get("conversation_status") != "ERROR"
    )
    audited_rate = round(audited_passed / total, 4) if total else None
    return audited_passed, audited_rate, excluded


def _compute_tool_routing_breakdown(report: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """Compute autonomous SLM tool pass rate vs deterministic intent rescue rate from metrics or cases."""
    m = report.get("aggregate_metrics", {})
    if "autonomous_slm_tool_pass_rate" in m or "deterministic_intent_rescue_rate" in m:
        return m.get("autonomous_slm_tool_pass_rate"), m.get("deterministic_intent_rescue_rate")

    cases = report.get("case_results") or []
    tool_cases = [c for c in cases if c.get("expected_behavior") == "tool_execution"]
    if not tool_cases:
        return None, None
    rescue_count = sum(
        1
        for c in tool_cases
        if c.get("raw_qwen_intents") is not None
        and len(c["raw_qwen_intents"]) == 0
        and len(c.get("successful_tools") or []) > 0
        and not c.get("fallback_used")
    )
    auto_count = sum(
        1
        for c in tool_cases
        if c.get("passed")
        and c.get("intent_matched") is True
        and not c.get("fallback_used")
        and not (
            c.get("raw_qwen_intents") is not None
            and len(c["raw_qwen_intents"]) == 0
            and len(c.get("successful_tools") or []) > 0
        )
    )
    n = len(tool_cases)
    return round(auto_count / n, 4), round(rescue_count / n, 4)


def _collect_comparability_warnings(
    base_report: Dict[str, Any],
    live_report: Dict[str, Any],
) -> List[str]:
    """Identify version, prompt, line-ending, or sample-size differences affecting run comparability."""
    warnings: List[str] = []
    b_ver = base_report.get("version_bundle", {})
    l_ver = live_report.get("version_bundle", {})
    b_m = base_report.get("aggregate_metrics", {})
    l_m = live_report.get("aggregate_metrics", {})

    if b_ver.get("prompt_bundle_hash") != l_ver.get("prompt_bundle_hash"):
        warnings.append(
            f"Prompt bundle hash changed ({b_ver.get('prompt_bundle_short')} -> {l_ver.get('prompt_bundle_short')}) "
            f"while prompt_version remained '{l_ver.get('prompt_version')}'."
        )
    if b_ver.get("benchmark_sha256") != l_ver.get("benchmark_sha256"):
        b_canon = b_ver.get("benchmark_canonical_json_sha256")
        l_canon = l_ver.get("benchmark_canonical_json_sha256")
        if b_canon and l_canon and b_canon == l_canon:
            warnings.append(
                f"Benchmark byte SHA256 differs ({b_ver.get('benchmark_short')} vs {l_ver.get('benchmark_short')}) "
                "with identical canonical JSON content (likely CRLF vs LF line endings)."
            )
        else:
            warnings.append(
                f"Benchmark file SHA256 differs ({b_ver.get('benchmark_short')} -> {l_ver.get('benchmark_short')})."
            )
    if b_ver.get("git_commit") != l_ver.get("git_commit"):
        warnings.append(
            f"Git commit changed ({b_ver.get('git_commit')} -> {l_ver.get('git_commit')}); "
            "orchestrator routing/guardrail code differs between runs."
        )
    if b_m.get("total_cases") != l_m.get("total_cases"):
        warnings.append(
            f"Sample count differs (baseline N={b_m.get('total_cases')} vs live N={l_m.get('total_cases')})."
        )
    return warnings


def generate_baseline_comparison(
    live_report: Dict[str, Any],
    baseline_report: Dict[str, Any],
    reports_dir: Path,
) -> Path:
    """Compare a live evaluation run against a baseline, explicitly separating system vs model metrics."""
    base_m = baseline_report.get("aggregate_metrics", {})
    live_m = live_report.get("aggregate_metrics", {})
    live_ver = live_report.get("version_bundle", {})
    base_ver = baseline_report.get("version_bundle", {})
    wandb_sync = live_report.get("wandb_sync") or {}

    base_passed, base_pass_rate, excluded_fb = _compute_audited_non_fallback_pass_stats(baseline_report)
    base_auto_rate, base_rescue_rate = _compute_tool_routing_breakdown(baseline_report)
    live_auto_rate, live_rescue_rate = _compute_tool_routing_breakdown(live_report)
    comp_warnings = _collect_comparability_warnings(baseline_report, live_report)

    lines = [
        "# CYCLONE INTEL — SLM Comparative Benchmark Audit",
        "",
        f"- **Live Run ID:** `{live_report.get('run_id')}`",
        f"- **Baseline Run ID:** `{baseline_report.get('run_id')}`",
        f"- **Model:** `{live_ver.get('model_name')}` (`{live_ver.get('quantization')}`, digest `{live_ver.get('model_digest_short') or 'unknown'}`)",
        f"- **Ollama Runtime Version:** `{live_ver.get('ollama_version') or 'unknown'}`",
        f"- **Benchmark Version / SHA256:** `{live_ver.get('benchmark_version')}` / `{live_ver.get('benchmark_short')}` ({live_m.get('total_cases')} cases)",
        f"- **W&B Project / Sync Status:** `{wandb_sync.get('project', 'cyclone-intel-slm-evaluation')}` / `{wandb_sync.get('status', 'unknown')}` (`{wandb_sync.get('effective_mode', 'unknown')}`)",
        f"- **Comparability Status:** `{'IDENTICAL_CONDITIONS' if not comp_warnings else 'CHANGED_SYSTEM_OR_CONFIG'}`",
        "",
    ]

    if comp_warnings:
        lines.append("## Comparability Warnings")
        lines.append("")
        for w in comp_warnings:
            lines.append(f"- {w}")
        lines.append("")

    if excluded_fb:
        lines.append(
            f"> Baseline audit excluded `{excluded_fb}` raw pass(es) that used fallback/ERROR execution: "
            f"raw `{base_m.get('passed_cases')}/{base_m.get('total_cases')}` ({_fmt_pct(base_m.get('overall_pass_rate'))}) "
            f"-> audited non-fallback `{base_passed}/{base_m.get('total_cases')}` ({_fmt_pct(base_pass_rate)})."
        )
        lines.append("")

    lines.extend([
        "## System Reliability vs. Autonomous SLM Quality",
        "",
        "| Metric | Audited Baseline | Comparison Run | Delta | Scope |",
        "|---|---|---|---|---|",
        f"| End-to-End System Pass Rate | `{base_passed}/{base_m.get('total_cases')}` ({_fmt_pct(base_pass_rate)}) | `{live_m.get('passed_cases')}/{live_m.get('total_cases')}` ({_fmt_pct(live_m.get('overall_pass_rate'))}) | {_fmt_delta_pct(live_m.get('overall_pass_rate'), base_pass_rate)} | System |",
        f"| Autonomous SLM Tool Pass Rate | `{_fmt_pct(base_auto_rate)}` | `{_fmt_pct(live_auto_rate)}` | {_fmt_delta_pct(live_auto_rate, base_auto_rate)} | Model-Only |",
        f"| Deterministic Intent Rescue Rate | `{_fmt_pct(base_rescue_rate)}` | `{_fmt_pct(live_rescue_rate)}` | {_fmt_delta_pct(live_rescue_rate, base_rescue_rate, lower_is_better=True)} | Orchestrator Rescue |",
        f"| Raw Qwen Intent Accuracy | `{_fmt_pct(base_m.get('intent_accuracy'))}` | `{_fmt_pct(live_m.get('intent_accuracy'))}` | {_fmt_delta_pct(live_m.get('intent_accuracy'), base_m.get('intent_accuracy'))} | Model-Only |",
        f"| End-to-End Tool Selection Accuracy | `{_fmt_pct(base_m.get('tool_selection_accuracy'))}` | `{_fmt_pct(live_m.get('tool_selection_accuracy'))}` | {_fmt_delta_pct(live_m.get('tool_selection_accuracy'), base_m.get('tool_selection_accuracy'))} | System |",
        f"| Argument Extraction Accuracy | `{_fmt_pct(base_m.get('argument_extraction_accuracy'))}` | `{_fmt_pct(live_m.get('argument_extraction_accuracy'))}` | {_fmt_delta_pct(live_m.get('argument_extraction_accuracy'), base_m.get('argument_extraction_accuracy'))} | System |",
        f"| Disambiguation Accuracy | `{_fmt_pct(base_m.get('disambiguation_accuracy'))}` | `{_fmt_pct(live_m.get('disambiguation_accuracy'))}` | {_fmt_delta_pct(live_m.get('disambiguation_accuracy'), base_m.get('disambiguation_accuracy'))} | System |",
        f"| AHP Score & Band Preservation | `{_fmt_pct(base_m.get('ahp_preservation_rate'))}` | `{_fmt_pct(live_m.get('ahp_preservation_rate'))}` | {_fmt_delta_pct(live_m.get('ahp_preservation_rate'), base_m.get('ahp_preservation_rate'))} | Governance |",
        f"| Runtime Fallback Rate (`is_fallback=True`) | `{_fmt_pct(base_m.get('fallback_rate'))}` | `{_fmt_pct(live_m.get('fallback_rate'))}` | {_fmt_delta_pct(live_m.get('fallback_rate'), base_m.get('fallback_rate'), lower_is_better=True)} | Runtime |",
        f"| Mean / P95 Latency (ms) | `{base_m.get('mean_latency_ms')}` / `{base_m.get('p95_latency_ms')}` | `{live_m.get('mean_latency_ms')}` / `{live_m.get('p95_latency_ms')}` | {_fmt_delta_ms(live_m.get('mean_latency_ms'), base_m.get('mean_latency_ms'))} | Runtime |",
        "",
        "## Governance & Audit Notes",
        f"- **Baseline Commit / Prompt:** `{base_ver.get('git_commit')}` / `v{base_ver.get('prompt_version')}` (`{base_ver.get('prompt_bundle_short')}`)",
        f"- **Comparison Commit / Prompt:** `{live_ver.get('git_commit')}` / `v{live_ver.get('prompt_version')}` (`{live_ver.get('prompt_bundle_short')}`)",
        "- **Outcome Classifications:** `" + json.dumps(live_m.get("outcome_classifications") or {}, sort_keys=True) + "`",
        "",
    ])

    reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = reports_dir / "sprint4_live_benchmark_comparison.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    json_path = reports_dir / "sprint4_live_benchmark_comparison.json"
    json_payload = {
        "live_run_id": live_report.get("run_id"),
        "baseline_run_id": baseline_report.get("run_id"),
        "comparable_identical_conditions": len(comp_warnings) == 0,
        "comparability_warnings": comp_warnings,
        "audited_baseline_pass_rate": base_pass_rate,
        "baseline_autonomous_slm_tool_pass_rate": base_auto_rate,
        "baseline_deterministic_intent_rescue_rate": base_rescue_rate,
        "live_autonomous_slm_tool_pass_rate": live_auto_rate,
        "live_deterministic_intent_rescue_rate": live_rescue_rate,
        "baseline_metrics": base_m,
        "live_metrics": live_m,
        "wandb_sync": wandb_sync,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    return md_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible offline evaluation for Qwen 2.5 0.5B SLM.")
    parser.add_argument("--benchmark-path", type=Path, default=None, help="Optional custom benchmark JSON path.")
    parser.add_argument("--reports-dir", type=Path, default=None, help="Optional output directory.")
    parser.add_argument("--max-cases", type=int, default=None, help="Run a stratified subset of N benchmark cases.")
    parser.add_argument("--wandb-mode", choices=["offline", "online", "disabled"], default="offline", help="W&B logging mode.")
    parser.add_argument("--seed", type=int, default=42, help="Reproducibility seed identifier.")
    parser.add_argument("--validate-only", action="store_true", help="Validate benchmark dataset against ranked_df and exit.")
    parser.add_argument("--live", action="store_true", help="Require a live, reachable Ollama instance before running.")
    parser.add_argument("--compare-baseline", action="store_true", help="Compare run against baseline with comparability & autonomy audit.")
    parser.add_argument("--baseline-path", type=Path, default=None, help="Optional custom baseline evaluation_report.json path.")
    args = parser.parse_args()

    validation = validate_benchmark_against_repository_data(benchmark_path=args.benchmark_path)
    if not validation["valid"]:
        print("Benchmark validation failed:", json.dumps(validation, indent=2))
        return 1

    if args.validate_only:
        print(json.dumps(validation, indent=2))
        return 0

    if args.live:
        health = asyncio.run(check_slm_health_async(force_refresh=True))
        if health.get("status") != "AVAILABLE" or not health.get("model_installed"):
            print("Live Ollama check failed:", json.dumps(health, indent=2))
            return 1

    reports_dir = args.reports_dir or SLM_REPORTS_ROOT
    baseline_report = _load_baseline_report(reports_dir, args.baseline_path) if args.compare_baseline else None

    report = run_slm_evaluation_sync(
        benchmark_path=args.benchmark_path,
        reports_root=args.reports_dir,
        max_cases=args.max_cases,
        wandb_mode=args.wandb_mode,
        seed=args.seed,
    )

    comparison_path: Optional[Path] = None
    if args.compare_baseline and baseline_report is not None and report.get("completed"):
        comparison_path = generate_baseline_comparison(report, baseline_report, reports_dir)

    summary = {
        "run_id": report["run_id"],
        "status": report["status"],
        "completed": report["completed"],
        "reason": report.get("reason"),
        "aggregate_metrics": report.get("aggregate_metrics"),
        "wandb_sync": report.get("wandb_sync"),
        "comparison_report_path": comparison_path.as_posix() if comparison_path else None,
        "telemetry_snapshot": get_slm_prometheus_snapshot()["slm_inference"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if report["completed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
