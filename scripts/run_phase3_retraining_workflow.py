#!/usr/bin/env python3
"""Reproducible Phase 3 Sprint 4 Runner: Retraining Trigger & Champion vs Challenger Workflow."""

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.champion_challenger import run_champion_challenger_workflow
from src.models.registry.local_registry import DEFAULT_REGISTRY_PATH, LocalModelRegistry
from src.models.retraining_trigger import (
    RetrainingPolicyConfig,
    RetrainingPolicyEngine,
    signals_from_sprint2_report,
    signals_from_sprint3_report,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "phase3_retraining"
DEFAULT_SPRINT2_JSON = PROJECT_ROOT / "reports" / "phase3_drift_simulation" / "drift_simulation_summary.json"
DEFAULT_SPRINT3_JSON = PROJECT_ROOT / "reports" / "phase3_degradation" / "degradation_experiment_results.json"


def verify_isolated_rollback(registry_path: Path, candidate_version: str) -> Dict[str, Any]:
    """Demonstrate promotion and rollback on a temporary isolated copy without touching production registry."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_reg_path = Path(tmp_dir) / "isolated_registry.json"
        shutil.copy2(registry_path, tmp_reg_path)
        iso_reg = LocalModelRegistry(tmp_reg_path)

        before = iso_reg.get_model("village-preparedness-classifier")["version"]
        iso_reg.promote_model(
            model_id="village-preparedness-classifier",
            version=candidate_version,
            target_status="production",
            author="isolated_rollback_check",
            note="Isolated dry-run promotion test",
        )
        during = iso_reg.get_model("village-preparedness-classifier")["version"]
        iso_reg.rollback_model(
            model_id="village-preparedness-classifier",
            target_version=before,
            author="isolated_rollback_check",
            note="Isolated dry-run rollback verification",
        )
        restored = iso_reg.get_model("village-preparedness-classifier")["version"]
        return {
            "isolated_test_only": True,
            "initial_active_version": before,
            "promoted_to": during,
            "rolled_back_to": restored,
            "rollback_succeeded": restored == before,
        }


def render_sprint4_markdown(
    trigger_report: Dict[str, Any],
    comparison_report: Dict[str, Any],
    gate_report: Dict[str, Any],
    rollback_check: Dict[str, Any],
) -> str:
    """Render concise human-readable Markdown summary for Phase 3 Sprint 4."""
    ch = comparison_report["champion"]["test_evaluation"]["metrics"]
    ka = comparison_report["challenger"]["test_evaluation"]["metrics"]
    deltas = comparison_report["comparison"]["test_deltas_challenger_minus_champion"]
    reg_int = comparison_report["registry_integrity"]

    lines: List[str] = [
        "# Phase 3 Sprint 4: Retraining Trigger & Champion vs Challenger Report",
        "",
        "> **GOVERNANCE & SAFETY NOTICE:** Trigger evaluations using Sprint 2/3 artifacts reflect **experimental/synthetic** signals unless explicitly noted. Candidate promotion is strictly separated from registration and requires passing all quality gates plus explicit human approval.",
        "",
        "## 1. Retraining Trigger Policy Decisions",
        "",
        "| Signal ID | Synthetic | Trigger Types | Recommended Action | Should Retrain |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for dec in trigger_report["decisions"]:
        lines.append(
            f"| `{dec['signal_id']}` | `{dec['is_synthetic_evidence']}` | "
            f"`{', '.join(dec['trigger_types'])}` | `{dec['recommended_action']}` | `{dec['should_retrain']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Champion vs Challenger Comparison (Held-Out Test Split, N=282)",
            "",
            f"- **Leakage Control:** {comparison_report['experiment_metadata']['leakage_prevention']}",
            f"- **Champion Version:** `{comparison_report['champion']['version']}` (hashes unchanged: `{comparison_report['champion']['hashes_unchanged']}`)",
            f"- **Challenger Version:** `{comparison_report['challenger']['version']}` (`{comparison_report['challenger']['selected_hyperparameters']}`)",
            "",
            "| Metric | Champion (`v1.0.0`) | Challenger (`v1.1.0-candidate`) | Delta (Challenger − Champion) |",
            "| :--- | ---: | ---: | ---: |",
            f"| Accuracy | `{ch['accuracy']:.6f}` | `{ka['accuracy']:.6f}` | `{deltas['accuracy_delta']:+.6f}` |",
            f"| Macro F1 | `{ch['macro_f1']:.6f}` | `{ka['macro_f1']:.6f}` | `{deltas['macro_f1_delta']:+.6f}` |",
            f"| Weighted F1 | `{ch['weighted_f1']:.6f}` | `{ka['weighted_f1']:.6f}` | `{deltas['weighted_f1_delta']:+.6f}` |",
            f"| Low-Tier Recall | `{ch['low_tier_recall']:.6f}` | `{ka['low_tier_recall']:.6f}` | `{deltas['low_tier_recall_delta']:+.6f}` |",
            f"| Log Loss | `{ch['log_loss']:.6f}` | `{ka['log_loss']:.6f}` | `{deltas['log_loss_delta']:+.6f}` |",
            f"| AHP Agreement Rate | `{ch['ahp_agreement_rate']:.6f}` | `{ka['ahp_agreement_rate']:.6f}` | `{deltas['ahp_agreement_rate_delta']:+.6f}` |",
            f"| AHP Disagreements | `{ch['ahp_disagreement_count']}` | `{ka['ahp_disagreement_count']}` | `{deltas['ahp_disagreement_count_delta']:+d}` |",
            f"| Boundary Case Ratio | `{ch['boundary_case_ratio']:.6f}` | `{ka['boundary_case_ratio']:.6f}` | `{deltas['boundary_case_ratio_delta']:+.6f}` |",
            "",
            f"- **Champion Confusion Matrix (`{ch['confusion_matrix']['labels']}`):** `{ch['confusion_matrix']['matrix']}`",
            f"- **Challenger Confusion Matrix (`{ka['confusion_matrix']['labels']}`):** `{ka['confusion_matrix']['matrix']}`",
            "",
            "## 3. Candidate Quality-Gate Results",
            "",
            f"- **Overall Gate Verdict:** `{gate_report['overall_status']}` (`{gate_report['promotion_eligibility']}`)",
            "",
            "| Gate Check | Measured | Threshold | Passed |",
            "| :--- | ---: | ---: | :--- |",
        ]
    )

    for chk in gate_report["checks"]:
        lines.append(f"| `{chk['name']}` | `{chk['measured']}` | `{chk['threshold']}` | `{chk['passed']}` |")

    lines.extend(
        [
            "",
            "## 4. Registry Integrity & Isolated Rollback Verification",
            f"- **Production `active_version` before → after:** `{reg_int['active_version_before']}` → `{reg_int['active_version_after']}`",
            f"- **Challenger Registered Status:** `{reg_int['challenger_registered_as']}` (`{reg_int['challenger_status']}`, `auto_promoted={reg_int['auto_promoted']}`)",
            f"- **Isolated Rollback Check:** `{rollback_check['initial_active_version']}` → `{rollback_check['promoted_to']}` → `{rollback_check['rolled_back_to']}` (passed: `{rollback_check['rollback_succeeded']}`)",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Sprint 4 Retraining Trigger & Champion vs Challenger Workflow")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--challenger-version", type=str, default="v1.1.0-candidate")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-registry-write", action="store_true")
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Retraining trigger evaluation using Sprint 2 & Sprint 3 adapters
    policy_cfg = RetrainingPolicyConfig.from_quality_gates_file()
    engine = RetrainingPolicyEngine(policy_cfg)
    signals = []
    if DEFAULT_SPRINT2_JSON.exists():
        signals.extend(signals_from_sprint2_report(DEFAULT_SPRINT2_JSON))
    if DEFAULT_SPRINT3_JSON.exists():
        signals.extend(signals_from_sprint3_report(DEFAULT_SPRINT3_JSON))

    decisions = [engine.evaluate(sig).model_dump() for sig in signals]
    trigger_report = {
        "phase": "Phase 3 Sprint 4",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "policy_config": policy_cfg.model_dump(),
        "signals_evaluated": len(decisions),
        "retrain_recommended_count": sum(1 for d in decisions if d["should_retrain"]),
        "decisions": decisions,
    }

    # 2. Controlled Champion vs Challenger comparison & candidate staging
    comparison_report = run_champion_challenger_workflow(
        challenger_version=args.challenger_version,
        seed=args.seed,
        register_in_registry=not args.skip_registry_write,
    )
    gate_report = comparison_report["quality_gates"]

    # 3. Isolated rollback check on a temporary registry copy
    rollback_check = verify_isolated_rollback(DEFAULT_REGISTRY_PATH, args.challenger_version) if not args.skip_registry_write else {
        "isolated_test_only": True,
        "skipped": True,
    }
    comparison_report["isolated_rollback_verification"] = rollback_check

    # 4. Write all Sprint 4 artifacts
    with open(out_dir / "retraining_trigger_report.json", "w", encoding="utf-8") as f:
        json.dump(trigger_report, f, indent=2)
    with open(out_dir / "champion_challenger_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison_report, f, indent=2)
    with open(out_dir / "candidate_quality_gate_report.json", "w", encoding="utf-8") as f:
        json.dump(gate_report, f, indent=2)
    with open(out_dir / "sprint4_retraining_summary.md", "w", encoding="utf-8") as f:
        f.write(render_sprint4_markdown(trigger_report, comparison_report, gate_report, rollback_check))

    print("=" * 80)
    print("PHASE 3 SPRINT 4: RETRAINING TRIGGER & CHAMPION VS CHALLENGER COMPLETE")
    print("=" * 80)
    print(f"Trigger signals evaluated: {len(decisions)} | Retrain recommended: {trigger_report['retrain_recommended_count']}")
    print(f"Champion version: {comparison_report['registry_integrity']['active_version_after']} (hashes unchanged: {comparison_report['champion']['hashes_unchanged']})")
    print(f"Challenger version: {args.challenger_version} | Quality gates: {gate_report['overall_status']}")
    print(f"Artifacts written to: {out_dir}")


if __name__ == "__main__":
    main()
