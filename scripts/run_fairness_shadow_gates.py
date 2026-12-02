#!/usr/bin/env python3
"""CLI runner for Workstream B2B2 Fairness-Aware Quality Gates (Shadow Mode).

Evaluates Champion (`v1.0.0`) and staged Challenger (`v1.1.0-candidate`, if present)
strictly on the frozen validation split (`N=282`) in non-blocking shadow mode.
Does NOT retrain models, modify datasets/artifacts, touch held-out test metrics for
gating, or activate promotion blocking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.fairness_gates import evaluate_validation_shadow_fairness

DEFAULT_OUTPUT_JSON = (
    PROJECT_ROOT / "reports" / "workstream_b_audit" / "b2b2_fairness_shadow_gates.json"
)
DEFAULT_CANDIDATE_DIR = PROJECT_ROOT / "models" / "candidates" / "v1.1.0-candidate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run non-blocking validation-split shadow fairness quality gates."
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help="Path to write JSON shadow fairness gate results.",
    )
    return parser.parse_args()


def _print_report(title: str, payload: dict) -> None:
    print(f"\n--- {title} ---")
    print(
        f"Split: {payload['split_evaluated']} (N={payload['total_samples']}) | "
        f"Shadow Mode: {payload['shadow_mode']} | Blocking: {payload['promotion_blocking']}"
    )
    print(
        f"Overall Shadow Status: {payload['overall_shadow_status']} "
        f"({payload['overall_shadow_decision']}) | Counts: {payload['gate_counts']}"
    )
    for g in payload["gates"]:
        m_val = g["measured_value"]
        m_str = f"{m_val:.4f}" if isinstance(m_val, (int, float)) else "N/A"
        print(
            f"  [{g['status']:17s}] {g['gate_name']:<42} "
            f"measured={m_str:<8} threshold={g['threshold']}"
        )


def main() -> int:
    args = parse_args()
    champion_shadow = evaluate_validation_shadow_fairness(
        model_version="v1.0.0"
    ).model_dump()

    output = {
        "workstream": "B2B2",
        "shadow_mode": True,
        "promotion_blocking": False,
        "split_evaluated": "validation",
        "champion_v1_0_0": champion_shadow,
    }

    if (DEFAULT_CANDIDATE_DIR / "logistic_regression_tier.joblib").exists():
        challenger_shadow = evaluate_validation_shadow_fairness(
            model_dir=DEFAULT_CANDIDATE_DIR,
            model_version="v1.1.0-candidate",
        ).model_dump()
        output["challenger_v1_1_0_candidate"] = challenger_shadow

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("=" * 76)
    print("CYCLONE INTEL — B2B2 Fairness-Aware Quality Gates (SHADOW MODE)")
    print("=" * 76)
    _print_report("Champion v1.0.0", champion_shadow)
    if "challenger_v1_1_0_candidate" in output:
        _print_report("Challenger v1.1.0-candidate", output["challenger_v1_1_0_candidate"])
    print(f"\nShadow gate JSON saved to: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
