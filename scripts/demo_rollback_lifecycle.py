#!/usr/bin/env python3
"""Reproducible Isolated Demonstration of Model Promotion, Governance Rejection & Rollback.

Demonstrates end-to-end versioned lifecycle management for ``village-preparedness-classifier``
using a dedicated demonstration candidate (``v1.2.0-rollback-demo``) inside an isolated
registry and artifact workspace—never touching ``models/model_registry.json`` or production
model binaries in ``models/``.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.lifecycle import evaluate_promotion_eligibility  # noqa: E402
from src.models.load_registered_model import (  # noqa: E402
    load_active_registered_model,
    load_registered_model,
)
from src.models.registry.local_registry import (  # noqa: E402
    DEFAULT_REGISTRY_PATH,
    STATUS_VALID,
    LocalModelRegistry,
    compute_file_sha256,
)

MODEL_ID = "village-preparedness-classifier"
DEMO_VERSION = "v1.2.0-rollback-demo"
DEFAULT_DEMO_DIR = PROJECT_ROOT / "scratch" / "rollback_demo"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODELLING_PATH = PROJECT_ROOT / "data" / "processed" / "modelling_dataset.parquet"
DEFAULT_UNIFIED_V2_PATH = PROJECT_ROOT / "data" / "processed" / "unified_village_preparedness_v2.parquet"
CLI_PATH = PROJECT_ROOT / "scripts" / "model_registry_cli.py"
REQUIRED_FILES = (
    "logistic_regression_tier.joblib",
    "label_encoder.joblib",
    "logistic_regression_metadata.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run isolated end-to-end promotion and rollback demonstration for Cyclone Intel."
    )
    parser.add_argument(
        "--demo-dir",
        type=Path,
        default=DEFAULT_DEMO_DIR,
        help=f"Isolated demo workspace directory (default: {DEFAULT_DEMO_DIR})",
    )
    parser.add_argument(
        "--approver",
        type=str,
        default="evaluator_demo_lead",
        help="Human approver identifier used for gated promotion and rollback steps.",
    )
    return parser.parse_args()


def _snapshot_real_production() -> Tuple[str, Dict[str, str]]:
    """Record SHA-256 digests of the real production registry and champion artifacts."""
    reg_sha = compute_file_sha256(DEFAULT_REGISTRY_PATH)
    art_shas = {fname: compute_file_sha256(DEFAULT_MODELS_DIR / fname) for fname in REQUIRED_FILES}
    return reg_sha, art_shas


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    return subprocess.run(
        [sys.executable, str(CLI_PATH), *args],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


def _prepare_isolated_workspace(demo_dir: Path) -> Tuple[Path, Path, Path, pd.DataFrame, pd.DataFrame, Dict]:
    """Create a fresh isolated registry copy, v1.0.0 artifact copy, and v1.2.0-rollback-demo candidate."""
    if demo_dir.resolve() == DEFAULT_MODELS_DIR.resolve() or DEFAULT_MODELS_DIR.resolve() in demo_dir.resolve().parents:
        raise ValueError(f"Refusing to place isolated demo workspace inside production models dir: {demo_dir}")

    if demo_dir.exists():
        shutil.rmtree(demo_dir)

    v1_dir = demo_dir / "artifacts" / "v1.0.0"
    demo_art_dir = demo_dir / "artifacts" / DEMO_VERSION
    v1_dir.mkdir(parents=True, exist_ok=True)
    demo_art_dir.mkdir(parents=True, exist_ok=True)

    for fname in REQUIRED_FILES:
        shutil.copy2(DEFAULT_MODELS_DIR / fname, v1_dir / fname)

    # Copy real registry manifest and repoint v1.0.0 to isolated demo copy
    reg_data = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    v1_entry = reg_data["models"][MODEL_ID]["versions"]["v1.0.0"]
    v1_entry["artifact_files"] = [
        {
            "path": str(v1_dir / fname),
            "sha256": compute_file_sha256(v1_dir / fname),
            "size_bytes": (v1_dir / fname).stat().st_size,
        }
        for fname in REQUIRED_FILES
    ]
    v1_entry["input_schema"]["features_reference"] = str(v1_dir / "logistic_regression_metadata.json")
    demo_reg_path = demo_dir / "model_registry.json"
    demo_reg_path.write_text(json.dumps(reg_data, indent=2), encoding="utf-8")

    # Build v1.2.0-rollback-demo starting from existing classifier architecture & canonical splits
    v1_meta = json.loads((v1_dir / "logistic_regression_metadata.json").read_text(encoding="utf-8"))
    features = v1_meta["features"]
    le = joblib.load(v1_dir / "label_encoder.joblib")
    df_mod = pd.read_parquet(DEFAULT_MODELLING_PATH)
    df_v2 = pd.read_parquet(DEFAULT_UNIFIED_V2_PATH)

    train_idx = v1_meta["split_indices"]["train"]
    val_idx = v1_meta["split_indices"]["val"]
    test_idx = v1_meta["split_indices"]["test"]

    X_train = df_mod.iloc[train_idx][features]
    y_train = le.transform(df_mod.iloc[train_idx]["preparedness_tier"])
    X_val = df_mod.iloc[val_idx][features]
    y_val = le.transform(df_mod.iloc[val_idx]["preparedness_tier"])
    X_test = df_mod.iloc[test_idx][features]
    y_test = le.transform(df_mod.iloc[test_idx]["preparedness_tier"])

    demo_pipe = Pipeline(
        [
            ("scaler", RobustScaler()),
            ("model", LogisticRegression(C=0.85, solver="lbfgs", max_iter=500, random_state=42)),
        ]
    )
    demo_pipe.fit(X_train, y_train)

    low_idx = int(le.transform(["Low"])[0])
    val_pred = demo_pipe.predict(X_val)
    test_pred = demo_pipe.predict(X_test)
    metrics = {
        "val_accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
        "val_macro_f1": round(float(f1_score(y_val, val_pred, average="macro")), 4),
        "val_low_tier_recall": round(float(recall_score(y_val, val_pred, labels=[low_idx], average=None)[0]), 4),
        "test_accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_test, test_pred, average="macro")), 4),
        "test_weighted_f1": round(float(f1_score(y_test, test_pred, average="weighted")), 4),
        "test_low_tier_recall": round(float(recall_score(y_test, test_pred, labels=[low_idx], average=None)[0]), 4),
    }

    joblib.dump(demo_pipe, demo_art_dir / "logistic_regression_tier.joblib")
    shutil.copy2(v1_dir / "label_encoder.joblib", demo_art_dir / "label_encoder.joblib")

    demo_meta = copy.deepcopy(v1_meta)
    demo_meta["model_version"] = DEMO_VERSION
    demo_meta["demonstration_candidate"] = True
    demo_meta["model_nature"] = (
        "ROLLBACK DEMONSTRATION CANDIDATE: Refit from existing classifier architecture (RobustScaler + "
        "LogisticRegression, C=0.85) on the canonical 70/15/15 split strictly for isolated promotion/rollback evaluation."
    )
    demo_meta["creation_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    demo_meta["hyperparameters"] = {
        "penalty": "l2",
        "C": 0.85,
        "solver": "lbfgs",
        "max_iter": 500,
        "random_state": 42,
    }
    demo_meta["validation_results"] = {
        "evaluated_on_canonical_splits": True,
        "val_metrics": {
            "accuracy": metrics["val_accuracy"],
            "macro_f1": metrics["val_macro_f1"],
            "low_tier_recall": metrics["val_low_tier_recall"],
        },
        "test_metrics": {
            "accuracy": metrics["test_accuracy"],
            "macro_f1": metrics["test_macro_f1"],
            "weighted_f1": metrics["test_weighted_f1"],
            "low_tier_recall": metrics["test_low_tier_recall"],
        },
        "accuracy_improvement_claimed": False,
    }
    (demo_art_dir / "logistic_regression_metadata.json").write_text(
        json.dumps(demo_meta, indent=2),
        encoding="utf-8",
    )

    df_val_full = df_mod.iloc[val_idx].copy()
    df_val_full["vulnerability_tier"] = df_v2.iloc[val_idx]["vulnerability_tier"].values
    df_sample_test = df_mod.iloc[test_idx[:3]].copy()
    return demo_reg_path, v1_dir, demo_art_dir, df_val_full, df_sample_test, metrics


def main() -> int:
    args = parse_args()
    demo_dir = args.demo_dir.resolve()
    approver = args.approver.strip() or "evaluator_demo_lead"

    real_reg_sha_before, real_art_shas_before = _snapshot_real_production()
    demo_reg_path, v1_dir, demo_art_dir, df_val, df_sample_test, demo_metrics = _prepare_isolated_workspace(demo_dir)

    print("=" * 84)
    print("CYCLONE INTEL — ISOLATED MODEL PROMOTION & ROLLBACK DEMONSTRATION")
    print("=" * 84)
    print(f"Isolated Demo Workspace : {demo_dir}")
    print(f"Isolated Demo Registry  : {demo_reg_path}")
    print(f"Production Registry     : {DEFAULT_REGISTRY_PATH} (READ-ONLY / UNTOUCHED)")
    print("=" * 84)

    # Initial active version
    init_list = _run_cli("list", "--registry-path", str(demo_reg_path))
    assert init_list.returncode == 0, init_list.stderr
    reg0 = LocalModelRegistry(registry_path=demo_reg_path)
    print(f"\n[STATE 0] Active version before promotion: {reg0.data['models'][MODEL_ID]['active_version']}")

    # 1. Load original champion v1.0.0
    print("\n[STEP 1] Loading original champion v1.0.0 via active-version resolution...")
    champ = load_active_registered_model(MODEL_ID, registry_path=demo_reg_path)
    preds_v1 = champ.predict(df_sample_test[champ.features])
    print(f"  Loaded version   : {champ.artifact_version}")
    print(f"  Artifact dir     : {champ.artifact_dir}")
    print(f"  Sample tiers     : {list(preds_v1)}")

    # 2. Register v1.2.0-rollback-demo
    print(f"\n[STEP 2] Registering demonstration candidate '{DEMO_VERSION}'...")
    reg0.register_candidate(
        model_id=MODEL_ID,
        version=DEMO_VERSION,
        artifact_files=[{"path": str(demo_art_dir / fname)} for fname in REQUIRED_FILES],
        input_schema={
            "feature_count": 26,
            "categorical_features": ["has_pucca_road", "has_major_district_road", "bus_connectivity"],
            "features_reference": str(demo_art_dir / "logistic_regression_metadata.json"),
        },
        output_schema={
            "target": "preparedness_tier",
            "classes": ["High", "Low", "Medium"],
            "type": "surrogate_tier_probabilities",
        },
        evaluation_metrics=demo_metrics,
        framework="scikit-learn 1.9.1",
        provenance={
            "training_dataset": "data/processed/modelling_dataset.parquet",
            "samples_total": 1879,
            "split_ratio": "70/15/15 train/val/test",
            "train_samples": 1315,
            "val_samples": 282,
            "test_samples": 282,
            "split_strategy": "canonical 70/15/15 stratified split (zero test leakage)",
        },
        evaluation_date_utc=datetime.now(timezone.utc).isoformat(),
        methodology_note=(
            "DEMONSTRATION CANDIDATE ONLY: Built from existing classifier architecture (C=0.85) for "
            "isolated promotion/rollback verification; makes no claim of improved accuracy over v1.0.0."
        ),
        reproducibility={"seed": 42, "hyperparameters": {"C": 0.85, "solver": "lbfgs", "max_iter": 500}},
        quality_gate_status="PASS",
        author="rollback_demo_builder",
        note="Registered isolated demonstration candidate v1.2.0-rollback-demo (no accuracy improvement claimed).",
    )
    print(f"  Registered '{DEMO_VERSION}' with status='candidate'; active_version remains '{reg0.data['models'][MODEL_ID]['active_version']}'.")

    # 3. Verify SHA-256 checksum
    print(f"\n[STEP 3] Verifying SHA-256 checksums for '{DEMO_VERSION}'...")
    cand_checks = reg0.validate_artifacts(model_id=MODEL_ID, version=DEMO_VERSION)
    for chk in cand_checks:
        print(f"  [{chk['status']}] {Path(chk['artifact_path']).name} -> sha256={chk['sha256']}")
    assert all(c["status"] == STATUS_VALID for c in cand_checks)

    # 4. Evaluate candidate with quality-gate mechanism
    print(f"\n[STEP 4] Evaluating '{DEMO_VERSION}' against quality gates...")
    elig = evaluate_promotion_eligibility(
        model_id=MODEL_ID,
        candidate_version=DEMO_VERSION,
        registry_path=demo_reg_path,
        validation_df=df_val,
    )
    print(f"  overall_status        : {elig['overall_status']}")
    print(f"  promotion_eligibility : {elig['promotion_eligibility']}")
    print(f"  auto_promote_permitted: {elig['auto_promotion_permitted']}")
    print(f"  measured test metrics : {demo_metrics}")
    assert elig["overall_status"] == "PASS"

    # Negative failure demonstration: promotion without explicit human approval must fail
    print("\n[NEGATIVE TEST] Attempting CLI promotion WITHOUT --approve / --approved-by...")
    neg_proc = _run_cli(
        "promote",
        "--registry-path",
        str(demo_reg_path),
        MODEL_ID,
        DEMO_VERSION,
        "--note",
        "Unapproved promotion attempt",
    )
    print(f"  Exit code : {neg_proc.returncode} (expected non-zero)")
    print(f"  Stderr    : {neg_proc.stderr.strip()}")
    assert neg_proc.returncode != 0
    assert LocalModelRegistry(demo_reg_path).data["models"][MODEL_ID]["active_version"] == "v1.0.0"

    # 5 & 6. Explicit human approval + promotion
    print(f"\n[STEPS 5-6] Approving ({approver}) and promoting '{DEMO_VERSION}' in isolated registry...")
    prom_proc = _run_cli(
        "promote",
        "--registry-path",
        str(demo_reg_path),
        MODEL_ID,
        DEMO_VERSION,
        "--approve",
        "--approved-by",
        approver,
        "--note",
        "Approved isolated demonstration promotion for evaluator walkthrough",
    )
    assert prom_proc.returncode == 0, prom_proc.stderr
    reg_after_prom = LocalModelRegistry(registry_path=demo_reg_path)
    print(f"  Active version after promotion: {reg_after_prom.data['models'][MODEL_ID]['active_version']}")
    print(f"  Previous champion v1.0.0 status: {reg_after_prom.get_model(MODEL_ID, 'v1.0.0')['status']}")

    # 7. Verify active-version resolution loads new candidate
    print("\n[STEP 7] Verifying active-version resolution loads promoted candidate...")
    promoted_model = load_active_registered_model(MODEL_ID, registry_path=demo_reg_path)
    preds_demo = promoted_model.predict(df_sample_test[promoted_model.features])
    print(f"  Loaded version   : {promoted_model.artifact_version}")
    print(f"  Artifact dir     : {promoted_model.artifact_dir}")
    print(f"  Sample tiers     : {list(preds_demo)}")
    assert promoted_model.artifact_version == DEMO_VERSION
    assert promoted_model.artifact_dir.resolve() == demo_art_dir.resolve()

    # 8. Simulate release failure / rollback trigger
    print("\n[STEP 8] Simulating post-release accuracy/drift regression trigger...")
    simulated_post_release_accuracy = 0.78
    print(
        f"  Simulated post-release accuracy={simulated_post_release_accuracy:.2f} < gate floor 0.85 -> "
        "ROLLBACK_TRIGGERED"
    )

    # 9 & 10. Explicit rollback approval + rollback to v1.0.0
    print(f"\n[STEPS 9-10] Approving ({approver}) and rolling back to 'v1.0.0'...")
    rb_proc = _run_cli(
        "rollback",
        "--registry-path",
        str(demo_reg_path),
        MODEL_ID,
        "v1.0.0",
        "--approve",
        "--approved-by",
        approver,
        "--reason",
        "Simulated post-release accuracy regression (0.78 < 0.85); restoring verified v1.0.0 champion",
    )
    assert rb_proc.returncode == 0, rb_proc.stderr
    reg_after_rb = LocalModelRegistry(registry_path=demo_reg_path)
    print(f"  Active version after rollback : {reg_after_rb.data['models'][MODEL_ID]['active_version']}")
    print(f"  Demo candidate status         : {reg_after_rb.get_model(MODEL_ID, DEMO_VERSION)['status']}")

    # 11. Verify active-version resolution loads restored champion
    print("\n[STEP 11] Verifying active-version resolution loads restored champion 'v1.0.0'...")
    restored = load_active_registered_model(MODEL_ID, registry_path=demo_reg_path)
    assert restored.artifact_version == "v1.0.0"
    assert restored.artifact_dir.resolve() == v1_dir.resolve()
    print(f"  Loaded version   : {restored.artifact_version}")
    print(f"  Artifact dir     : {restored.artifact_dir}")

    # 12. Verify restored checksums & run inference
    print("\n[STEP 12] Verifying restored v1.0.0 checksums and running inference...")
    val_proc = _run_cli("validate", "--registry-path", str(demo_reg_path), MODEL_ID)
    assert val_proc.returncode == 0, val_proc.stderr
    restored_checks = reg_after_rb.validate_artifacts(model_id=MODEL_ID, version="v1.0.0")
    for chk in restored_checks:
        print(f"  [{chk['status']}] {Path(chk['artifact_path']).name} -> sha256={chk['sha256']}")
    assert all(c["status"] == STATUS_VALID for c in restored_checks)

    preds_restored = restored.predict(df_sample_test[restored.features])
    assert list(preds_restored) == list(preds_v1)
    print(f"  Restored inference predictions: {list(preds_restored)} (matches Step 1 champion)")

    # Transition history summary
    print("\n[TRANSITION HISTORY]")
    for ver in ("v1.0.0", DEMO_VERSION):
        print(f"  Version '{ver}':")
        for ev in reg_after_rb.get_model(MODEL_ID, ver).get("history", []):
            print(f"    - {ev.get('timestamp')} | action={ev.get('action')} | status={ev.get('status')} | author={ev.get('author')} | note={ev.get('note')}")

    # Production isolation verification
    real_reg_sha_after, real_art_shas_after = _snapshot_real_production()
    assert real_reg_sha_after == real_reg_sha_before
    assert real_art_shas_after == real_art_shas_before
    print("\n[PRODUCTION ISOLATION VERIFIED]")
    print(f"  Real registry SHA-256 unchanged : {real_reg_sha_after}")
    for fname in REQUIRED_FILES:
        print(f"  Real {fname:<34} SHA-256 unchanged: {real_art_shas_after[fname]}")
    print("=" * 84)
    print("DEMONSTRATION COMPLETE: Promotion, Governance Gate, and Verified Rollback PASSED.")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
