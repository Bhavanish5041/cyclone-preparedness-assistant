#!/usr/bin/env python3
"""Reproducible CLI Runner for Phase 3 Sprint 2 Synthetic Production Drift Simulation.

Generates synthetic production feature batches across documented drift scenarios,
evaluates them using the existing ModelQualityMonitor and Evidently AI suite, and
writes machine-readable JSON and human-readable Markdown reports under
`reports/phase3_drift_simulation/` without modifying existing Phase 2 reports.
"""

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.monitoring.synthetic_drift import (
    DEFAULT_PHASE3_DRIFT_DIR,
    DEFAULT_SCENARIO_ORDER,
    SYNTHETIC_EXPERIMENT_DISCLAIMER,
    run_drift_simulation,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 Sprint 2 Synthetic Production Drift Simulation & Monitoring"
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for reproducibility (default: 42)")
    parser.add_argument("--n-samples", type=int, default=500, help="Samples per synthetic batch (default: 500)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_PHASE3_DRIFT_DIR,
        help="Output directory for Phase 3 drift reports",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=DEFAULT_SCENARIO_ORDER,
        default=None,
        help="Optional subset of scenarios to run",
    )
    parser.add_argument(
        "--no-evidently",
        action="store_true",
        help="Skip Evidently HTML/JSON generation (statistical JSON/MD only)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 80)
    print("CYCLONE PREPAREDNESS ASSISTANT — PHASE 3 SPRINT 2: SYNTHETIC DRIFT SIMULATION")
    print("=" * 80)
    print(f"NOTICE: {SYNTHETIC_EXPERIMENT_DISCLAIMER}")
    print(f"Seed: {args.seed} | Batch Size: {args.n_samples} | Output: {args.output_dir.resolve()}")
    print("=" * 80)

    summary = run_drift_simulation(
        output_dir=args.output_dir,
        seed=args.seed,
        n_samples=args.n_samples,
        scenarios=args.scenarios,
        run_evidently=not args.no_evidently,
    )

    print("\nScenario Results Summary:")
    for sc in summary["scenarios"]:
        ds = sc["drift_summary"]
        dq = sc["data_quality_issues"]
        print(
            f"  • {sc['scenario_id']:<38} | valid={str(dq['schema_valid']):<5} | "
            f"nulls={dq['total_null_cells']:<4} | "
            f"drifted={ds['drifted_features_count']:>2}/{ds['total_features_evaluated']} ({ds['drift_share']:>5.1%}) | "
            f"alert={ds['dataset_drift_detected']}"
        )
    print(f"\nReports written to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
