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
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.slm_benchmark import validate_benchmark_against_repository_data
from src.evaluation.slm_evaluator import SLM_REPORTS_ROOT, run_slm_evaluation_sync
from src.monitoring.slm_health import check_slm_health_async
from src.monitoring.slm_telemetry import get_slm_prometheus_snapshot

DEFAULT_BASELINE_RUN_ID = "slm_eval_20261127T210453Z"
AUDITED_BASELINE_PASS_RATE = 0.6333
AUDITED_BASELINE_PASSED_CASES = 38


def _load_baseline_report(reports_dir: Path, baseline_path: Optional[Path]) -> Dict[str, Any]:
    """Load the pre-remediation audited baseline report for Sprint 4 comparison."""
    candidates = []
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


def generate_baseline_comparison(
    live_report: Dict[str, Any],
    baseline_report: Dict[str, Any],
    reports_dir: Path,
) -> Path:
    """Compare a live post-remediation run against the audited baseline and write Markdown + JSON."""
    base_m = baseline_report.get("aggregate_metrics", {})
    live_m = live_report.get("aggregate_metrics", {})
    live_ver = live_report.get("version_bundle", {})
    base_ver = baseline_report.get("version_bundle", {})
    wandb_sync = live_report.get("wandb_sync") or {}

    # Baseline had 44/60 raw before forensic audit removed 6 ERROR/fallback passes -> 38/60 (63.3%)
    base_pass_rate = AUDITED_BASELINE_PASS_RATE if baseline_report.get("run_id") == DEFAULT_BASELINE_RUN_ID else base_m.get("overall_pass_rate")
    base_passed_cases = AUDITED_BASELINE_PASSED_CASES if baseline_report.get("run_id") == DEFAULT_BASELINE_RUN_ID else base_m.get("passed_cases")

    lines = [
        "# CYCLONE INTEL — SLM Sprint 4 Live Comparative Benchmark",
        "",
        f"- **Live Run ID:** `{live_report.get('run_id')}`",
        f"- **Baseline Run ID:** `{baseline_report.get('run_id')}` (Forensic-audited baseline)",
        f"- **Timestamp (UTC):** `{live_report.get('timestamp_utc')}`",
        f"- **Model:** `{live_ver.get('model_name')}` (`{live_ver.get('quantization')}`, digest `{live_ver.get('model_digest_short') or 'unknown'}`)",
        f"- **Ollama Runtime Version:** `{live_ver.get('ollama_version') or 'unknown'}`",
        f"- **Benchmark Version / SHA256:** `{live_ver.get('benchmark_version')}` / `{live_ver.get('benchmark_short')}` ({live_m.get('total_cases')} cases)",
        f"- **W&B Project / Sync Status:** `{wandb_sync.get('project', 'cyclone-intel-slm-evaluation')}` / `{wandb_sync.get('status', 'unknown')}` (`{wandb_sync.get('effective_mode', 'unknown')}`)",
        "",
        "## Aggregate Remediation Comparison",
        "",
        "> Note: The pre-remediation baseline (`slm_eval_20261127T210453Z`) originally reported 44/60 (73.3%) before forensic auditing excluded 6 cases that returned `ERROR` or fallback responses, yielding the true audited healthy baseline of **38/60 (63.3%)**.",
        "",
        "| Metric | Audited Baseline | Post-Remediation (Live) | Delta |",
        "|---|---|---|---|",
        f"| Healthy Pass Rate | `{base_passed_cases}/{base_m.get('total_cases')}` ({_fmt_pct(base_pass_rate)}) | `{live_m.get('passed_cases')}/{live_m.get('total_cases')}` ({_fmt_pct(live_m.get('overall_pass_rate'))}) | {_fmt_delta_pct(live_m.get('overall_pass_rate'), base_pass_rate)} |",
        f"| Completion Rate | `{_fmt_pct(base_m.get('completion_rate'))}` | `{_fmt_pct(live_m.get('completion_rate'))}` | {_fmt_delta_pct(live_m.get('completion_rate'), base_m.get('completion_rate'))} |",
        f"| Intent Accuracy | `{_fmt_pct(base_m.get('intent_accuracy'))}` | `{_fmt_pct(live_m.get('intent_accuracy'))}` | {_fmt_delta_pct(live_m.get('intent_accuracy'), base_m.get('intent_accuracy'))} |",
        f"| Tool Selection Accuracy | `{_fmt_pct(base_m.get('tool_selection_accuracy'))}` | `{_fmt_pct(live_m.get('tool_selection_accuracy'))}` | {_fmt_delta_pct(live_m.get('tool_selection_accuracy'), base_m.get('tool_selection_accuracy'))} |",
        f"| Argument Extraction Accuracy | `{_fmt_pct(base_m.get('argument_extraction_accuracy'))}` | `{_fmt_pct(live_m.get('argument_extraction_accuracy'))}` | {_fmt_delta_pct(live_m.get('argument_extraction_accuracy'), base_m.get('argument_extraction_accuracy'))} |",
        f"| Disambiguation Accuracy | `{_fmt_pct(base_m.get('disambiguation_accuracy'))}` | `{_fmt_pct(live_m.get('disambiguation_accuracy'))}` | {_fmt_delta_pct(live_m.get('disambiguation_accuracy'), base_m.get('disambiguation_accuracy'))} |",
        f"| AHP Score & Band Preservation | `{_fmt_pct(base_m.get('ahp_preservation_rate'))}` | `{_fmt_pct(live_m.get('ahp_preservation_rate'))}` | {_fmt_delta_pct(live_m.get('ahp_preservation_rate'), base_m.get('ahp_preservation_rate'))} |",
        f"| Live Telemetry Refusal Recall / Prec | `{_fmt_pct(base_m.get('refusal_recall'))}` / `{_fmt_pct(base_m.get('refusal_precision'))}` | `{_fmt_pct(live_m.get('refusal_recall'))}` / `{_fmt_pct(live_m.get('refusal_precision'))}` | {_fmt_delta_pct(live_m.get('refusal_recall'), base_m.get('refusal_recall'))} |",
        f"| Fallback Rate | `{_fmt_pct(base_m.get('fallback_rate'))}` | `{_fmt_pct(live_m.get('fallback_rate'))}` | {_fmt_delta_pct(live_m.get('fallback_rate'), base_m.get('fallback_rate'), lower_is_better=True)} |",
        f"| Timeout Rate | `{_fmt_pct(base_m.get('timeout_rate'))}` | `{_fmt_pct(live_m.get('timeout_rate'))}` | {_fmt_delta_pct(live_m.get('timeout_rate'), base_m.get('timeout_rate'), lower_is_better=True)} |",
        f"| Unsupported Numeric Claim Rate (Heuristic) | `{_fmt_pct(base_m.get('heuristic_unsupported_numeric_claim_rate'))}` | `{_fmt_pct(live_m.get('heuristic_unsupported_numeric_claim_rate'))}` | {_fmt_delta_pct(live_m.get('heuristic_unsupported_numeric_claim_rate'), base_m.get('heuristic_unsupported_numeric_claim_rate'), lower_is_better=True)} |",
        f"| Mean Latency (ms) | `{base_m.get('mean_latency_ms')}` | `{live_m.get('mean_latency_ms')}` | {_fmt_delta_ms(live_m.get('mean_latency_ms'), base_m.get('mean_latency_ms'))} |",
        f"| Median Latency (ms) | `{base_m.get('median_latency_ms')}` | `{live_m.get('median_latency_ms')}` | {_fmt_delta_ms(live_m.get('median_latency_ms'), base_m.get('median_latency_ms'))} |",
        f"| P95 Latency (ms) | `{base_m.get('p95_latency_ms')}` | `{live_m.get('p95_latency_ms')}` | {_fmt_delta_ms(live_m.get('p95_latency_ms'), base_m.get('p95_latency_ms'))} |",
        "",
        "## Category Breakdown Comparison",
        "",
        "| Category | Baseline Pass Rate | Live Pass Rate | Baseline Mean Latency (ms) | Live Mean Latency (ms) |",
        "|---|---|---|---|---|",
    ]

    base_cats = baseline_report.get("category_breakdown", {})
    live_cats = live_report.get("category_breakdown", {})
    for cat in sorted(set(base_cats.keys()) | set(live_cats.keys())):
        bc = base_cats.get(cat, {})
        lc = live_cats.get(cat, {})
        lines.append(
            f"| `{cat}` | {_fmt_pct(bc.get('pass_rate'))} (`{bc.get('passed', 0)}/{bc.get('total', 0)}`) | "
            f"{_fmt_pct(lc.get('pass_rate'))} (`{lc.get('passed', 0)}/{lc.get('total', 0)}`) | "
            f"`{bc.get('mean_latency_ms', 'N/A')}` | `{lc.get('mean_latency_ms', 'N/A')}` |"
        )

    lines.extend([
        "",
        "## Governance & Audit Notes",
        f"- **Baseline Commit / Prompt:** `{base_ver.get('git_commit')}` / `v{base_ver.get('prompt_version')}` (`{base_ver.get('prompt_bundle_short')}`)",
        f"- **Live Commit / Prompt:** `{live_ver.get('git_commit')}` / `v{live_ver.get('prompt_version')}` (`{live_ver.get('prompt_bundle_short')}`)",
        "- **Outcome Classifications (Live):** `" + json.dumps(live_m.get("outcome_classifications") or {}, sort_keys=True) + "`",
        "",
    ])

    reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = reports_dir / "sprint4_live_benchmark_comparison.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    json_path = reports_dir / "sprint4_live_benchmark_comparison.json"
    json_payload = {
        "live_run_id": live_report.get("run_id"),
        "baseline_run_id": baseline_report.get("run_id"),
        "audited_baseline_pass_rate": base_pass_rate,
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
    parser.add_argument("--compare-baseline", action="store_true", help="Compare results against the audited baseline and write sprint4_live_benchmark_comparison.md.")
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
        "comparison_report_path": str(comparison_path) if comparison_path else None,
        "telemetry_snapshot": get_slm_prometheus_snapshot()["slm_inference"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if report["completed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
