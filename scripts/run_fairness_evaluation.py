#!/usr/bin/env python3
"""CLI runner for Workstream B2B1 Subgroup Fairness Evaluation Framework.

Executes strictly read-only subgroup fairness analysis on frozen validation
and held-out test splits of the Champion `village-preparedness-classifier`
without modifying datasets, models, or active promotion gates.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.fairness import DEFAULT_MIN_GROUP_SIZE, run_fairness_evaluation

DEFAULT_OUTPUT_JSON = (
    PROJECT_ROOT / "reports" / "workstream_b_audit" / "b2b1_fairness_evaluation.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible subgroup fairness evaluation on frozen splits."
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help="Path to write structured JSON fairness evaluation results.",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=DEFAULT_MIN_GROUP_SIZE,
        help="Minimum subgroup sample size N required for gate eligibility (default: 30).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_fairness_evaluation(min_group_size=args.min_group_size)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print("=" * 72)
    print("CYCLONE INTEL — B2B1 Subgroup Fairness Evaluation (Read-Only)")
    print("=" * 72)
    print(f"Model: {report.model_name} ({report.model_version})")
    print(f"Ordinal Encoding: {report.ordinal_encoding}")
    print(f"Test Overall (N={report.test_overall.sample_count}): "
          f"acc={report.test_overall.accuracy:.4f}, "
          f"macro_f1={report.test_overall.macro_f1_present_classes:.4f}, "
          f"ord_mae={report.test_overall.ordinal_errors.mae:.4f}, "
          f"ord_bias={report.test_overall.ordinal_errors.mean_signed_error:+.4f}")
    print("\nTest District Summary:")
    for g in report.test_dimensions["district"].groups:
        low_r = g.per_class["Low"].recall
        low_r_str = f"{low_r:.4f}" if low_r is not None else "N/A"
        print(
            f"  - {g.group_name:<18} N={g.sample_count:3d} ({g.population_share*100:5.1f}%) "
            f"acc={g.accuracy:.4f} ord_mae={g.ordinal_errors.mae:.4f} "
            f"bias={g.ordinal_errors.mean_signed_error:+.4f} "
            f"Low_rec={low_r_str} [{g.reliability_status}]"
        )
    print(f"\nJSON report written to: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
