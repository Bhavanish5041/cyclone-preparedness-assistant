#!/usr/bin/env python3
"""Deterministic Dataset Provenance Verification & Reproducible Pipeline CLI (B2B4B3).

Usage:
    python scripts/reproduce_processed_datasets.py --verify-manifest
    python scripts/reproduce_processed_datasets.py --reproduce --output-dir /tmp/cyclone_repro
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.lineage import (  # noqa: E402
    DEFAULT_PROVENANCE_MANIFEST_PATH,
    REPRODUCIBLE_STAGE_NAMES,
    reproduce_dataset_stages,
    verify_dataset_provenance_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify dataset provenance and run reproducible stages safely.")
    parser.add_argument(
        "--verify-manifest",
        action="store_true",
        help="Validate data/dataset_provenance.json checksums, sizes, shapes, and dependencies.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=DEFAULT_PROVENANCE_MANIFEST_PATH,
        help="Path to dataset_provenance.json.",
    )
    parser.add_argument(
        "--reproduce",
        action="store_true",
        help="Run reproducible preprocessing stages into an isolated staging output directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Isolated output directory for reproduced artifacts (defaults to temporary directory).",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=REPRODUCIBLE_STAGE_NAMES,
        default=None,
        help="Optional subset of reproducible stages to run.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.verify_manifest and not args.reproduce:
        args.verify_manifest = True

    exit_code = 0

    if args.verify_manifest:
        report = verify_dataset_provenance_manifest(manifest_path=args.manifest_path)
        print(f"Manifest verification: overall_valid={report['overall_valid']} "
              f"({report.get('valid_count', 0)}/{report.get('dataset_count', 0)} valid)")
        if not report["overall_valid"]:
            for r in report.get("results", []):
                if r.get("status") != "VALID":
                    print(f"  [FAIL] {r.get('dataset_name')}: {r.get('status')} — {r.get('error')}")
            if report.get("error"):
                print(f"  [ERROR] {report['error']}")
            exit_code = 1

    if args.reproduce:
        if args.output_dir is not None:
            repro = reproduce_dataset_stages(output_dir=args.output_dir, stages=args.stages)
            print(json.dumps(repro, indent=2))
            if not repro["overall_passed"]:
                exit_code = 1
        else:
            with tempfile.TemporaryDirectory(prefix="cyclone_repro_") as td:
                repro = reproduce_dataset_stages(output_dir=Path(td), stages=args.stages)
                print(json.dumps(repro, indent=2))
                if not repro["overall_passed"]:
                    exit_code = 1

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
