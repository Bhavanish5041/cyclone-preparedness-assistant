#!/usr/bin/env python3
"""Standalone CLI runner for CYCLONE INTEL Qwen 2.5 0.5B Benchmark Evaluation.

Usage:
    .venv/bin/python scripts/run_slm_evaluation.py --wandb-mode offline
    .venv/bin/python scripts/run_slm_evaluation.py --max-cases 15 --wandb-mode online
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.slm_benchmark import validate_benchmark_against_repository_data
from src.evaluation.slm_evaluator import run_slm_evaluation_sync
from src.monitoring.slm_telemetry import get_slm_prometheus_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible offline evaluation for Qwen 2.5 0.5B SLM.")
    parser.add_argument("--benchmark-path", type=Path, default=None, help="Optional custom benchmark JSON path.")
    parser.add_argument("--reports-dir", type=Path, default=None, help="Optional output directory.")
    parser.add_argument("--max-cases", type=int, default=None, help="Run a stratified subset of N benchmark cases.")
    parser.add_argument("--wandb-mode", choices=["offline", "online", "disabled"], default="offline", help="W&B logging mode.")
    parser.add_argument("--seed", type=int, default=42, help="Reproducibility seed identifier.")
    parser.add_argument("--validate-only", action="store_true", help="Validate benchmark dataset against ranked_df and exit.")
    args = parser.parse_args()

    validation = validate_benchmark_against_repository_data(benchmark_path=args.benchmark_path)
    if not validation["valid"]:
        print("Benchmark validation failed:", json.dumps(validation, indent=2))
        return 1

    if args.validate_only:
        print(json.dumps(validation, indent=2))
        return 0

    report = run_slm_evaluation_sync(
        benchmark_path=args.benchmark_path,
        reports_root=args.reports_dir,
        max_cases=args.max_cases,
        wandb_mode=args.wandb_mode,
        seed=args.seed,
    )
    summary = {
        "run_id": report["run_id"],
        "status": report["status"],
        "completed": report["completed"],
        "reason": report.get("reason"),
        "aggregate_metrics": report.get("aggregate_metrics"),
        "wandb_sync": report.get("wandb_sync"),
        "telemetry_snapshot": get_slm_prometheus_snapshot()["slm_inference"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if report["completed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
