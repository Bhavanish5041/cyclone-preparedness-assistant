"""Isolated tests for model registry artifact resolution, atomic promotion/rollback, and CLI governance gates."""

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

import pytest

from src.models.lifecycle import (
    ModelRollbackError,
    PromotionBlockedError,
    promote_verified_candidate,
    rollback_to_verified_champion,
)
from src.models.load_registered_model import (
    RegisteredModelContainer,
    load_active_registered_model,
    load_registered_model,
)
from src.models.registry.local_registry import (
    DEFAULT_REGISTRY_PATH,
    STATUS_VALID,
    LocalModelRegistry,
    compute_file_sha256,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
CLI_PATH = PROJECT_ROOT / "scripts" / "model_registry_cli.py"
MODEL_ID = "village-preparedness-classifier"
REQUIRED_FILES = (
    "logistic_regression_tier.joblib",
    "label_encoder.joblib",
    "logistic_regression_metadata.json",
)


def _setup_isolated_registry(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a completely isolated registry JSON and v1.0.0 artifact directory in tmp_path."""
    v1_dir = tmp_path / "artifacts" / "v1.0.0"
    v1_dir.mkdir(parents=True, exist_ok=True)
    for fname in REQUIRED_FILES:
        shutil.copy2(MODELS_DIR / fname, v1_dir / fname)

    raw_reg = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    v1_entry = raw_reg["models"][MODEL_ID]["versions"]["v1.0.0"]
    v1_entry["artifact_files"] = [
        {
            "path": str(v1_dir / fname),
            "sha256": compute_file_sha256(v1_dir / fname),
            "size_bytes": (v1_dir / fname).stat().st_size,
        }
        for fname in REQUIRED_FILES
    ]
    v1_entry["input_schema"]["features_reference"] = str(v1_dir / "logistic_regression_metadata.json")

    reg_path = tmp_path / "model_registry.json"
    reg_path.write_text(json.dumps(raw_reg, indent=2), encoding="utf-8")
    return reg_path, v1_dir, tmp_path / "artifacts"


def _create_distinct_candidate_artifacts(
    *,
    artifacts_root: Path,
    version: str,
) -> Path:
    """Build a valid, distinct classifier artifact bundle in an isolated temporary directory."""
    cand_dir = artifacts_root / version
    cand_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((MODELS_DIR / "logistic_regression_metadata.json").read_text(encoding="utf-8"))
    features = meta["features"]
    le = joblib.load(MODELS_DIR / "label_encoder.joblib")

    rng = np.random.default_rng(123)
    X_syn = pd.DataFrame(rng.normal(size=(60, len(features))), columns=features)
    y_syn = np.tile(np.array([0, 1, 2]), 20)

    pipe = Pipeline(
        [
            ("scaler", RobustScaler()),
            ("model", LogisticRegression(C=0.5, max_iter=300, random_state=123)),
        ]
    )
    pipe.fit(X_syn, y_syn)

    joblib.dump(pipe, cand_dir / "logistic_regression_tier.joblib")
    shutil.copy2(MODELS_DIR / "label_encoder.joblib", cand_dir / "label_encoder.joblib")
    meta_copy = copy.deepcopy(meta)
    meta_copy["candidate_version_tag"] = version
    (cand_dir / "logistic_regression_metadata.json").write_text(
        json.dumps(meta_copy, indent=2),
        encoding="utf-8",
    )
    return cand_dir


def _register_isolated_candidate(
    *,
    reg_path: Path,
    cand_dir: Path,
    version: str,
    quality_gate_status: str = "PASS",
    low_tier_recall: float = 0.90,
    test_samples: int = 282,
) -> None:
    """Register an isolated candidate version in the temporary registry."""
    reg = LocalModelRegistry(registry_path=reg_path)
    reg.register_candidate(
        model_id=MODEL_ID,
        version=version,
        artifact_files=[{"path": str(cand_dir / fname)} for fname in REQUIRED_FILES],
        input_schema={
            "feature_count": 26,
            "categorical_features": ["has_pucca_road", "has_major_district_road", "bus_connectivity"],
            "features_reference": str(cand_dir / "logistic_regression_metadata.json"),
        },
        output_schema={
            "target": "preparedness_tier",
            "classes": ["High", "Low", "Medium"],
            "type": "surrogate_tier_probabilities",
        },
        evaluation_metrics={
            "test_accuracy": 0.92,
            "test_macro_f1": 0.89,
            "test_weighted_f1": 0.92,
            "test_low_tier_recall": low_tier_recall,
        },
        provenance={
            "training_dataset": "data/processed/modelling_dataset.parquet",
            "samples_total": 1879,
            "val_samples": 282,
            "test_samples": test_samples,
        },
        quality_gate_status=quality_gate_status,
        note=f"Isolated candidate {version} for rollback preparation test",
    )


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CLI_PATH), *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )


def test_isolated_promotion_and_rollback_end_to_end(tmp_path: Path):
    """End-to-end isolated lifecycle: load champion, register candidate, promote, load promoted, rollback, verify."""
    real_hashes_before = {fname: compute_file_sha256(MODELS_DIR / fname) for fname in REQUIRED_FILES}
    real_reg_sha_before = compute_file_sha256(DEFAULT_REGISTRY_PATH)

    reg_path, v1_dir, artifacts_root = _setup_isolated_registry(tmp_path)
    cand_version = "v1.2.0-prep-candidate"
    cand_dir = _create_distinct_candidate_artifacts(artifacts_root=artifacts_root, version=cand_version)
    assert compute_file_sha256(cand_dir / "logistic_regression_tier.joblib") != compute_file_sha256(
        v1_dir / "logistic_regression_tier.joblib"
    )

    # 1. Load the existing champion via active alias and explicit version
    champ_active = load_active_registered_model(MODEL_ID, registry_path=reg_path)
    assert isinstance(champ_active, RegisteredModelContainer)
    assert champ_active.artifact_version == "v1.0.0"
    assert champ_active.artifact_dir == v1_dir

    # 2. Register a separate candidate version
    _register_isolated_candidate(reg_path=reg_path, cand_dir=cand_dir, version=cand_version)
    reg_after_register = LocalModelRegistry(registry_path=reg_path)
    assert reg_after_register.data["models"][MODEL_ID]["active_version"] == "v1.0.0"

    # 3. Verify candidate artifact checksums and isolated version resolution
    cand_checks = reg_after_register.validate_artifacts(model_id=MODEL_ID, version=cand_version)
    assert len(cand_checks) == 3
    assert all(c["status"] == STATUS_VALID for c in cand_checks)

    cand_direct = load_registered_model(f"{MODEL_ID}:{cand_version}", registry_path=reg_path)
    assert cand_direct.artifact_version == cand_version
    assert cand_direct.artifact_dir == cand_dir

    # 4. Promote the candidate in the temporary registry via gated CLI
    prom_proc = _run_cli(
        "promote",
        "--registry-path",
        str(reg_path),
        MODEL_ID,
        cand_version,
        "--approve",
        "--approved-by",
        "qa_release_lead",
        "--note",
        "Passed isolated promotion gates",
    )
    assert prom_proc.returncode == 0, f"CLI promote failed: {prom_proc.stderr}\n{prom_proc.stdout}"

    reg_after_promote = LocalModelRegistry(registry_path=reg_path)
    assert reg_after_promote.data["models"][MODEL_ID]["active_version"] == cand_version
    assert reg_after_promote.get_model(MODEL_ID, version="v1.0.0")["status"] == "validated"
    assert reg_after_promote.get_model(MODEL_ID, version=cand_version)["status"] == "production"

    # 5. Load the promoted version via active runtime resolution (and verify v1.0.0 remains loadable)
    promoted_active = load_active_registered_model(MODEL_ID, registry_path=reg_path)
    assert promoted_active.artifact_version == cand_version
    assert promoted_active.artifact_dir == cand_dir
    sample = pd.DataFrame([np.zeros(26)], columns=promoted_active.features)
    assert promoted_active.predict(sample)[0] in {"High", "Low", "Medium"}

    v1_still_available = load_registered_model(f"{MODEL_ID}:v1.0.0", registry_path=reg_path)
    assert v1_still_available.artifact_version == "v1.0.0"
    assert v1_still_available.artifact_dir == v1_dir

    # 6. Simulate a rollback trigger (e.g., post-release performance/health alert)
    simulated_post_release_low_tier_recall = 0.62
    rollback_triggered = simulated_post_release_low_tier_recall < 0.70
    assert rollback_triggered is True

    # 7. Roll back to the previous champion via gated CLI
    rb_proc = _run_cli(
        "rollback",
        "--registry-path",
        str(reg_path),
        MODEL_ID,
        "v1.0.0",
        "--approve",
        "--approved-by",
        "qa_release_lead",
        "--reason",
        "Simulated post-release low-tier recall degradation trigger",
    )
    assert rb_proc.returncode == 0, f"CLI rollback failed: {rb_proc.stderr}\n{rb_proc.stdout}"

    reg_after_rb = LocalModelRegistry(registry_path=reg_path)
    assert reg_after_rb.data["models"][MODEL_ID]["active_version"] == "v1.0.0"
    assert reg_after_rb.get_model(MODEL_ID, version="v1.0.0")["status"] == "production"
    assert reg_after_rb.get_model(MODEL_ID, version=cand_version)["status"] == "validated"
    assert reg_after_rb.get_model(MODEL_ID, version="v1.0.0")["history"][-1]["action"] == "rollback"

    # 8. Load the restored champion via active runtime resolution
    restored_active = load_active_registered_model(MODEL_ID, registry_path=reg_path)
    assert restored_active.artifact_version == "v1.0.0"
    assert restored_active.artifact_dir == v1_dir
    restored_pred = restored_active.predict(sample)
    assert restored_pred[0] in {"High", "Low", "Medium"}

    # 9. Verify restored champion checksums in temporary registry and on disk
    restored_checks = reg_after_rb.validate_artifacts(model_id=MODEL_ID, version="v1.0.0")
    assert len(restored_checks) == 3
    assert all(c["status"] == STATUS_VALID for c in restored_checks)
    for fname in REQUIRED_FILES:
        assert compute_file_sha256(v1_dir / fname) == real_hashes_before[fname]

    # Confirm real repository registry and production artifacts were never touched
    assert compute_file_sha256(DEFAULT_REGISTRY_PATH) == real_reg_sha_before
    for fname in REQUIRED_FILES:
        assert compute_file_sha256(MODELS_DIR / fname) == real_hashes_before[fname]


def test_failed_promotions_rollbacks_and_cli_gate_enforcement(tmp_path: Path):
    """Verify CLI/lifecycle reject missing approval, failed gates, tampered files, and atomic write failures."""
    reg_path, v1_dir, artifacts_root = _setup_isolated_registry(tmp_path)

    good_ver = "v1.2.0-good"
    good_dir = _create_distinct_candidate_artifacts(artifacts_root=artifacts_root, version=good_ver)
    _register_isolated_candidate(reg_path=reg_path, cand_dir=good_dir, version=good_ver)

    bad_gate_ver = "v1.2.0-bad-gates"
    bad_gate_dir = _create_distinct_candidate_artifacts(artifacts_root=artifacts_root, version=bad_gate_ver)
    _register_isolated_candidate(
        reg_path=reg_path,
        cand_dir=bad_gate_dir,
        version=bad_gate_ver,
        quality_gate_status="FAIL",
        low_tier_recall=0.40,
    )

    # A. Reject CLI promotion when human approval flag or approver identity is missing
    res_no_approve = _run_cli("promote", "--registry-path", str(reg_path), MODEL_ID, good_ver, "--approved-by", "qa")
    assert res_no_approve.returncode != 0
    assert "explicit human approval" in res_no_approve.stderr.lower()
    assert LocalModelRegistry(reg_path).data["models"][MODEL_ID]["active_version"] == "v1.0.0"

    res_no_user = _run_cli("promote", "--registry-path", str(reg_path), MODEL_ID, good_ver, "--approve")
    assert res_no_user.returncode != 0
    assert "approver identity" in res_no_user.stderr.lower()
    assert LocalModelRegistry(reg_path).data["models"][MODEL_ID]["active_version"] == "v1.0.0"

    # B. Reject CLI promotion when quality gates fail even with human approval
    res_bad_gates = _run_cli(
        "promote",
        "--registry-path",
        str(reg_path),
        MODEL_ID,
        bad_gate_ver,
        "--approve",
        "--approved-by",
        "qa_lead",
    )
    assert res_bad_gates.returncode != 0
    assert "promotion blocked" in res_bad_gates.stderr.lower()
    assert LocalModelRegistry(reg_path).data["models"][MODEL_ID]["active_version"] == "v1.0.0"

    # C. Tamper candidate artifact -> checksum mismatch blocks promotion and blocks unpickling
    tampered_ver = "v1.2.0-tampered"
    tampered_dir = _create_distinct_candidate_artifacts(artifacts_root=artifacts_root, version=tampered_ver)
    _register_isolated_candidate(reg_path=reg_path, cand_dir=tampered_dir, version=tampered_ver)
    pipe_bytes = bytearray((tampered_dir / "logistic_regression_tier.joblib").read_bytes())
    pipe_bytes[-1] ^= 0xFF
    (tampered_dir / "logistic_regression_tier.joblib").write_bytes(bytes(pipe_bytes))

    with pytest.raises(PromotionBlockedError, match="artifact_checksums_valid"):
        promote_verified_candidate(
            model_id=MODEL_ID,
            candidate_version=tampered_ver,
            explicit_human_approval=True,
            approved_by="qa_lead",
            registry_path=reg_path,
        )
    assert LocalModelRegistry(reg_path).data["models"][MODEL_ID]["active_version"] == "v1.0.0"

    with patch("src.models.load_registered_model.joblib.load") as mock_joblib:
        with pytest.raises(ValueError, match="Cryptographic SHA256 checksum mismatch"):
            load_registered_model(f"{MODEL_ID}:{tampered_ver}", registry_path=reg_path)
        mock_joblib.assert_not_called()

    # D. Atomic persistence failure during promotion preserves previous champion in memory and on disk
    reg = LocalModelRegistry(registry_path=reg_path)
    with patch("src.models.registry.local_registry.os.replace", side_effect=OSError("simulated disk failure")):
        with pytest.raises(OSError, match="simulated disk failure"):
            reg.promote_model(MODEL_ID, good_ver, target_status="production", author="qa_lead")
    assert reg.data["models"][MODEL_ID]["active_version"] == "v1.0.0"
    assert LocalModelRegistry(reg_path).data["models"][MODEL_ID]["active_version"] == "v1.0.0"
    assert not list(tmp_path.glob("*.tmp"))

    # Active runtime load still resolves cleanly to untouched v1.0.0 champion
    active = load_active_registered_model(MODEL_ID, registry_path=reg_path)
    assert active.artifact_version == "v1.0.0"
    assert active.artifact_dir == v1_dir

    # E. Promote valid candidate, then verify CLI rollback enforces approval, reason, and atomicity
    assert (
        _run_cli(
            "promote",
            "--registry-path",
            str(reg_path),
            MODEL_ID,
            good_ver,
            "--approve",
            "--approved-by",
            "qa_lead",
        ).returncode
        == 0
    )
    assert LocalModelRegistry(reg_path).data["models"][MODEL_ID]["active_version"] == good_ver

    res_rb_no_approve = _run_cli(
        "rollback",
        "--registry-path",
        str(reg_path),
        MODEL_ID,
        "v1.0.0",
        "--approved-by",
        "qa_lead",
        "--reason",
        "Need rollback",
    )
    assert res_rb_no_approve.returncode != 0
    assert LocalModelRegistry(reg_path).data["models"][MODEL_ID]["active_version"] == good_ver

    res_rb_no_reason = _run_cli(
        "rollback",
        "--registry-path",
        str(reg_path),
        MODEL_ID,
        "v1.0.0",
        "--approve",
        "--approved-by",
        "qa_lead",
    )
    assert res_rb_no_reason.returncode != 0
    assert LocalModelRegistry(reg_path).data["models"][MODEL_ID]["active_version"] == good_ver

    with pytest.raises(ModelRollbackError, match="explicit human sign-off"):
        rollback_to_verified_champion(
            model_id=MODEL_ID,
            target_version="v1.0.0",
            reason="Missing approval",
            author="qa_lead",
            explicit_human_approval=False,
            registry_path=reg_path,
        )

    # Simulate disk failure during rollback -> active champion remains good_ver atomically
    reg_rb = LocalModelRegistry(registry_path=reg_path)
    with patch("src.models.registry.local_registry.os.replace", side_effect=OSError("simulated rollback io error")):
        with pytest.raises(OSError, match="simulated rollback io error"):
            reg_rb.rollback_model(MODEL_ID, "v1.0.0", author="qa_lead", note="test")
    assert reg_rb.data["models"][MODEL_ID]["active_version"] == good_ver
    assert LocalModelRegistry(reg_path).data["models"][MODEL_ID]["active_version"] == good_ver


def test_unregistered_model_local_production_alias_raises_clear_error(tmp_path: Path):
    """Requesting :local-production or :active for an unregistered model fails with ValueError, not TypeError."""
    reg_path, _, _ = _setup_isolated_registry(tmp_path)

    for alias in ("local-production", "active"):
        with pytest.raises(ValueError, match="not registered"):
            load_registered_model(f"unregistered-demo-model:{alias}", registry_path=reg_path)

    with pytest.raises(ValueError, match="not registered"):
        load_active_registered_model("unregistered-demo-model", registry_path=reg_path)

    missing_reg = tmp_path / "missing_registry.json"
    with pytest.raises(ValueError, match="not registered"):
        load_registered_model(f"{MODEL_ID}:local-production", registry_path=missing_reg)
