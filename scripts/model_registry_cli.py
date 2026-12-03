#!/usr/bin/env python3
"""CLI utility to inspect, validate, and safely manage models in the local CYCLONE INTEL Model Registry.

Commands:
    list                     List all registered models and active versions
    show <model_id>          Display detailed metadata and schema for a model
    validate [model_id]      Verify presence and SHA256 checksums of model artifacts
    promote <model_id> <v>   Promote a model version after passing quality gates & explicit human approval
    rollback <model_id> <v>  Roll back active production model after checksum, health & approval checks
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Tuple

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.lifecycle import (  # noqa: E402
    DEFAULT_GATES_PATH,
    ModelRollbackError,
    PromotionBlockedError,
    promote_verified_candidate,
    rollback_to_verified_champion,
)
from src.models.load_registered_model import RegisteredModelContainer  # noqa: E402
from src.models.registry.local_registry import (  # noqa: E402
    DEFAULT_REGISTRY_PATH,
    STATUS_VALID,
    LocalModelRegistry,
)


def _classifier_health_probe(container: RegisteredModelContainer) -> Tuple[bool, str]:
    """Run a deterministic inference sanity check before activating a classifier version."""
    import numpy as np
    import pandas as pd

    sample = pd.DataFrame([np.zeros(len(container.features))], columns=container.features)
    preds = container.predict(sample)
    probs = container.predict_proba(sample)
    if len(preds) != 1 or preds[0] not in {"High", "Low", "Medium"}:
        return False, f"Unexpected prediction output: {preds!r}"
    prob_sum = float(probs["prob_high"][0] + probs["prob_medium"][0] + probs["prob_low"][0])
    if not np.isfinite(prob_sum) or abs(prob_sum - 1.0) > 1e-4:
        return False, f"Invalid probability sum: {prob_sum!r}"
    return True, f"Verified inference sanity (tier={preds[0]}, sum={prob_sum:.6f})"


def _require_human_approval(approve: bool, approved_by: str, action_label: str) -> str:
    """Enforce explicit --approve flag and non-empty --approved-by identity."""
    if not approve:
        raise ValueError(
            f"{action_label} blocked: explicit human approval is required (pass --approve)."
        )
    approver = (approved_by or "").strip()
    if not approver:
        raise ValueError(
            f"{action_label} blocked: explicit human approver identity is required (pass --approved-by <name>)."
        )
    return approver


def main():
    registry_parent = argparse.ArgumentParser(add_help=False)
    registry_parent.add_argument(
        "--registry-path",
        type=Path,
        default=None,
        help="Optional path to model_registry.json (defaults to models/model_registry.json)",
    )

    parser = argparse.ArgumentParser(
        description="CYCLONE INTEL Local Model Registry Management CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. list
    subparsers.add_parser("list", parents=[registry_parent], help="List all registered models and their active versions")

    # 2. show
    show_parser = subparsers.add_parser("show", parents=[registry_parent], help="Show full metadata for a specific model")
    show_parser.add_argument("model_id", type=str, help="Model identifier")
    show_parser.add_argument("--version", "-v", type=str, default=None, help="Specific version (default: active)")

    # 3. validate
    val_parser = subparsers.add_parser(
        "validate", parents=[registry_parent], help="Validate artifact files and cryptographic SHA256 checksums"
    )
    val_parser.add_argument("model_id", type=str, nargs="?", default=None, help="Optional model identifier")

    # 4. promote
    prom_parser = subparsers.add_parser(
        "promote",
        parents=[registry_parent],
        help="Promote a model version after quality-gate verification and explicit human approval",
    )
    prom_parser.add_argument("model_id", type=str, help="Model identifier")
    prom_parser.add_argument("version", type=str, help="Version string to promote")
    prom_parser.add_argument(
        "--status",
        "-s",
        type=str,
        default="production",
        choices=["candidate", "validated", "production", "retired"],
    )
    prom_parser.add_argument("--approve", action="store_true", help="Explicit human approval confirmation")
    prom_parser.add_argument("--approved-by", type=str, default="", help="Human approver name/identifier")
    prom_parser.add_argument("--gates-config", type=Path, default=DEFAULT_GATES_PATH, help="Quality gates JSON path")
    prom_parser.add_argument("--note", "-n", type=str, default="", help="Audit note explaining promotion reason")

    # 5. rollback
    roll_parser = subparsers.add_parser(
        "rollback",
        parents=[registry_parent],
        help="Roll back active production version after checksum, health, and human approval checks",
    )
    roll_parser.add_argument("model_id", type=str, help="Model identifier")
    roll_parser.add_argument("version", type=str, help="Target version to restore to production")
    roll_parser.add_argument("--approve", action="store_true", help="Explicit human approval confirmation")
    roll_parser.add_argument("--approved-by", type=str, default="", help="Human operator name/identifier")
    roll_parser.add_argument("--reason", "-r", type=str, default="", help="Explicit reason for rollback")
    roll_parser.add_argument("--note", "-n", type=str, default="", help="Alias for --reason")

    args = parser.parse_args()
    eff_registry_path = args.registry_path or DEFAULT_REGISTRY_PATH
    registry = LocalModelRegistry(registry_path=eff_registry_path)

    if args.command == "list":
        models = registry.list_models()
        print("\n=== CYCLONE INTEL LOCAL MODEL REGISTRY ===")
        print(f"{'Model Identifier':<35} {'Family':<20} {'Active Ver':<12} {'Status':<12} {'Total Ver':<10}")
        print("-" * 92)
        for m in models:
            print(f"{m['model_identifier']:<35} {m['model_family']:<20} {m['active_version']:<12} {m['status']:<12} {m['total_versions']:<10}")
        print("-" * 92)
        print(f"Total Models: {len(models)}\n")

    elif args.command == "show":
        try:
            details = registry.get_model(args.model_id, version=args.version)
            print(f"\n=== METADATA: {args.model_id} (Version: {details.get('version')}) ===")
            print(json.dumps(details, indent=2))
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "validate":
        print("\n=== ARTIFACT VALIDATION REPORT ===")
        results = registry.validate_artifacts(model_id=args.model_id)
        all_valid = True
        for r in results:
            status = r["status"]
            icon = "✅" if status == STATUS_VALID else "❌"
            m_id = r["model_identifier"]
            if "artifact_path" in r:
                target = r["artifact_path"]
            elif "tag" in r:
                target = f"Ollama tag: {r['tag']} (Digest: {r.get('digest')})"
            else:
                target = "Unknown artifact"

            print(f" {icon} [{status}] {m_id} -> {target}")
            if status != STATUS_VALID:
                all_valid = False
                print(f"    Details: {r.get('error') or r.get('actual_sha256')}")

        print("=" * 60)
        if all_valid:
            print("Status: ALL ARTIFACTS VERIFIED AND VALID ✅\n")
            sys.exit(0)
        else:
            print("Status: ARTIFACT VALIDATION FAILED ❌\n", file=sys.stderr)
            sys.exit(1)

    elif args.command == "promote":
        try:
            approver = _require_human_approval(args.approve, args.approved_by, "Promotion")
            if args.status == "production":
                result = promote_verified_candidate(
                    model_id=args.model_id,
                    candidate_version=args.version,
                    explicit_human_approval=True,
                    approved_by=approver,
                    note=args.note,
                    registry_path=eff_registry_path,
                    gates_config_path=args.gates_config,
                )
                print(f"Successfully promoted '{args.model_id}:{args.version}' to production.")
                print(json.dumps(result, indent=2))
            else:
                if args.status == "validated":
                    checks = registry.validate_artifacts(model_id=args.model_id, version=args.version)
                    if not checks or any(c.get("status") != STATUS_VALID for c in checks):
                        raise PromotionBlockedError(
                            f"Cannot mark '{args.model_id}:{args.version}' as validated: artifact checks failed ({checks})."
                        )
                entry = registry.promote_model(
                    model_id=args.model_id,
                    version=args.version,
                    target_status=args.status,
                    author=approver,
                    note=args.note,
                    require_artifacts=(args.status == "validated"),
                )
                print(f"Successfully updated '{args.model_id}:{args.version}' to status '{args.status}'.")
                print(json.dumps(entry, indent=2))
        except (ValueError, KeyError, PromotionBlockedError) as e:
            print(f"Error promoting model: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "rollback":
        try:
            approver = _require_human_approval(args.approve, args.approved_by, "Rollback")
            reason = (args.reason or args.note or "").strip()
            if not reason:
                raise ValueError("Rollback blocked: explicit non-empty --reason (or --note) is required.")

            v_data = registry.get_model(args.model_id, version=args.version)
            has_classifier = any(
                isinstance(af, dict) and "logistic_regression_tier.joblib" in str(af.get("path", ""))
                for af in (v_data.get("artifact_files") or [])
            )
            result = rollback_to_verified_champion(
                model_id=args.model_id,
                target_version=args.version,
                reason=reason,
                author=approver,
                explicit_human_approval=True,
                registry_path=eff_registry_path,
                verify_health_fn=_classifier_health_probe if has_classifier else None,
            )
            print(f"Successfully rolled back '{args.model_id}' to version '{args.version}' (production).")
            print(json.dumps(result, indent=2))
        except (ValueError, KeyError, ModelRollbackError) as e:
            print(f"Error rolling back model: {e}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
