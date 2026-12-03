#!/usr/bin/env python3
"""Reproducible CLI Runner for Phase 3 Stage 1: Baseline / Reference Statistics Persistence.

Generates and validates:
1. models/baselines/village-preparedness-classifier_v1.0.0_baseline.json
   - Exact verified training split (N=1,315) from data/processed/modelling_dataset.parquet
2. models/baselines/coastal-vulnerability-kmeans_v1.0.0_baseline.json
   - Separate study-area reference baseline (N=622) from coastal_prioritization_baseline.parquet

Does NOT modify any model binaries, source datasets, or models/model_registry.json.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.monitoring.baseline_reference import (  # noqa: E402
    DEFAULT_CLASSIFIER_BASELINE_PATH,
    DEFAULT_KMEANS_BASELINE_PATH,
    build_classifier_baseline,
    build_kmeans_baseline,
    save_baseline_artifact,
    validate_classifier_baseline_artifact,
    validate_kmeans_baseline_artifact,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("generate_baseline_reference")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and validate versioned baseline reference statistics artifacts."
    )
    parser.add_argument(
        "--classifier-output",
        type=Path,
        default=DEFAULT_CLASSIFIER_BASELINE_PATH,
        help="Output JSON path for classifier baseline artifact",
    )
    parser.add_argument(
        "--kmeans-output",
        type=Path,
        default=DEFAULT_KMEANS_BASELINE_PATH,
        help="Output JSON path for K-Means baseline artifact",
    )
    parser.add_argument(
        "--skip-kmeans",
        action="store_true",
        help="Generate only the classifier baseline artifact",
    )
    parser.add_argument(
        "--timestamp-utc",
        type=str,
        default=None,
        help="Optional explicit UTC ISO-8601 timestamp for reproducible output",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 80)
    print("CYCLONE PREPAREDNESS ASSISTANT — PHASE 3 STAGE 1: BASELINE REFERENCE GENERATION")
    print("=" * 80)

    clf_artifact = build_classifier_baseline(generated_at_utc=args.timestamp_utc)
    clf_path = save_baseline_artifact(clf_artifact, args.classifier_output)
    clf_val = validate_classifier_baseline_artifact(clf_path)

    print(f"[Classifier] Output:   {clf_path}")
    print(f"  • Model:             {clf_artifact.model['model_name']} ({clf_artifact.model['model_version']})")
    print(f"  • Reference split:   {clf_artifact.dataset_provenance['reference_split']} "
          f"(N={clf_artifact.dataset_provenance['reference_sample_count']} / "
          f"{clf_artifact.dataset_provenance['total_dataset_rows']})")
    print(f"  • Excluded splits:   val={clf_artifact.dataset_provenance['excluded_splits']['val']}, "
          f"test={clf_artifact.dataset_provenance['excluded_splits']['test']}")
    print(f"  • Class dist:        {clf_artifact.reference_class_distribution.counts}")
    print(f"  • Prob parity check: {clf_artifact.reference_prediction_probabilities.verified_against_probabilities_parquet} "
          f"(max diff={clf_artifact.reference_prediction_probabilities.max_abs_diff_vs_parquet})")
    print(f"  • Validation valid:  {clf_val.is_valid} (checks={len(clf_val.checks_passed)}, errors={len(clf_val.errors)})")
    if clf_val.warnings:
        for w in clf_val.warnings:
            print(f"  • Warning:           {w}")

    if not clf_val.is_valid:
        logger.error("Classifier baseline validation failed: %s", clf_val.errors)
        sys.exit(1)

    if not args.skip_kmeans:
        km_artifact = build_kmeans_baseline(generated_at_utc=args.timestamp_utc)
        km_path = save_baseline_artifact(km_artifact, args.kmeans_output)
        km_val = validate_kmeans_baseline_artifact(km_path)

        print(f"\n[K-Means] Output:      {km_path}")
        print(f"  • Model:             {km_artifact.model['model_name']} ({km_artifact.model['model_version']})")
        print(f"  • Reference units:   N={km_artifact.dataset_provenance['reference_sample_count']} "
              f"({km_artifact.dataset_provenance['study_area']})")
        print(f"  • Cluster counts:    {km_artifact.cluster_proportions['counts']}")
        print(f"  • Validation valid:  {km_val.is_valid} (checks={len(km_val.checks_passed)}, errors={len(km_val.errors)})")

        if not km_val.is_valid:
            logger.error("K-Means baseline validation failed: %s", km_val.errors)
            sys.exit(1)

    print("=" * 80)
    print("Baseline reference statistics generation and validation completed successfully.")


if __name__ == "__main__":
    main()
