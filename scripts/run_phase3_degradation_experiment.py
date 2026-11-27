#!/usr/bin/env python3
"""Reproducible CLI Runner for Phase 3 Sprint 3 Controlled Performance Degradation Experiments."""

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.performance_degradation import (
    DEFAULT_DEGRADATION_DIR,
    DEFAULT_DEGRADATION_ORDER,
    METHODOLOGY_DISCLAIMER,
    run_degradation_experiment,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 Sprint 3 Controlled Model Performance Degradation Experiments"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DEGRADATION_DIR,
        help="Output directory for JSON, Markdown, and chart artifacts",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=DEFAULT_DEGRADATION_ORDER,
        default=None,
        help="Optional subset of scenarios to run",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 80)
    print("CYCLONE PREPAREDNESS ASSISTANT — PHASE 3 SPRINT 3: PERFORMANCE DEGRADATION")
    print("=" * 80)
    print(f"NOTICE: {METHODOLOGY_DISCLAIMER}")
    print(f"Seed: {args.seed} | Output: {args.output_dir.resolve()}")
    print("=" * 80)

    summary = run_degradation_experiment(
        output_dir=args.output_dir,
        seed=args.seed,
        scenarios=args.scenarios,
    )

    print("\nScenario Results Summary:")
    for sc in summary["scenarios"]:
        cnt = sc["sample_counts"]
        pm = sc["performance_metrics"]
        acc_str = f"{pm['accuracy']:.4f}" if pm else "N/A"
        f1_str = f"{pm['macro_f1']:.4f}" if pm else "N/A"
        low_str = f"{sc['low_tier_recall']:.4f}" if sc["low_tier_recall"] is not None else "N/A"
        print(
            f"  • {sc['scenario_id']:<38} | valid={cnt['valid_samples_evaluated']}/{cnt['total_samples']} | "
            f"acc={acc_str} | eff_acc={cnt['effective_coverage_accuracy']:.4f} | "
            f"f1={f1_str} | low_rec={low_str}"
        )
    print(f"\nArtifacts written to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
