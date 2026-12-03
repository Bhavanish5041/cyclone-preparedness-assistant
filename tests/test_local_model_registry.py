"""Unit tests for the local Git-compatible Model Registry and CLI."""

import joblib
import json
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import pytest

from src.models.load_registered_model import (
    RegisteredModelContainer,
    build_artifact_staging_package,
    load_registered_model,
)
from src.models.quality_checks import QualityGateRunner
from src.models.registry.local_registry import (
    DEFAULT_REGISTRY_PATH,
    PROJECT_ROOT,
    STATUS_CHECKSUM_MISMATCH,
    STATUS_DIGEST_UNVERIFIABLE,
    STATUS_MALFORMED_METADATA,
    STATUS_MISSING_ARTIFACT,
    STATUS_MISSING_CHECKSUM,
    STATUS_SIZE_MISMATCH,
    STATUS_VALID,
    VALID_VALIDATION_STATUSES,
    LocalModelRegistry,
    compute_file_sha256,
    normalize_repo_path,
    resolve_artifact_path,
)
from src.models.train_and_serialize_logistic_model import MODEL_FEATURES


@pytest.fixture
def registry():
    """Create LocalModelRegistry instance."""
    return LocalModelRegistry()


def test_registry_manifest_exists():
    """Verify that default model_registry.json exists on disk."""
    assert DEFAULT_REGISTRY_PATH.exists()


def test_list_models_contains_all_three_families(registry):
    """Verify registry tracks Logistic Regression, K-Means, and Qwen."""
    models = registry.list_models()
    model_ids = {m["model_identifier"] for m in models}

    assert "village-preparedness-classifier" in model_ids
    assert "coastal-vulnerability-kmeans" in model_ids
    assert "qwen-orchestration-llm" in model_ids


def test_validate_all_artifacts(registry):
    """Verify all model artifact files match SHA256 hashes (and Ollama verifies online or reports unverifiable offline)."""
    results = registry.validate_artifacts()
    assert len(results) >= 5

    for res in results:
        if res.get("artifact_type") == "ollama_model":
            assert res["status"] in {STATUS_VALID, STATUS_DIGEST_UNVERIFIABLE}, f"Unexpected Ollama status: {res}"
        else:
            assert res["status"] == STATUS_VALID, f"Artifact check failed: {res}"


def test_get_model_details(registry):
    """Verify metadata attributes for each model."""
    # 1. Logistic Regression
    lr = registry.get_model("village-preparedness-classifier")
    assert lr["framework"].startswith("scikit-learn")
    assert lr["status"] == "production"
    assert lr["input_schema"]["feature_count"] == 26
    assert lr["evaluation_metrics"]["test_accuracy"] >= 0.90
    assert "methodology_note" in lr

    # 2. K-Means
    km = registry.get_model("coastal-vulnerability-kmeans")
    assert km["status"] == "production"
    assert km["input_schema"]["dimensions"] == 4
    assert len(km["output_schema"]["clusters"]) == 4

    # 3. Qwen
    qwen = registry.get_model("qwen-orchestration-llm")
    assert qwen["status"] == "production"
    assert qwen["artifact_files"][0]["model_tag"] == "qwen2.5:0.5b-instruct"
    assert qwen["evaluation_metrics"]["intent_accuracy"] == 1.0


def test_get_nonexistent_model_raises_keyerror(registry):
    """Verify KeyError is raised when querying invalid model ID."""
    with pytest.raises(KeyError):
        registry.get_model("nonexistent-model-xyz")


def test_promotion_and_rollback_lifecycle(tmp_path):
    """Verify promotion and rollback lifecycle on an isolated registry copy."""
    test_manifest_path = tmp_path / "model_registry_test.json"
    with open(DEFAULT_REGISTRY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Add a candidate version
    data["models"]["village-preparedness-classifier"]["versions"]["v2.0.0-candidate"] = {
        "version": "v2.0.0-candidate",
        "status": "candidate",
        "history": [],
    }
    with open(test_manifest_path, "w", encoding="utf-8") as f:
        json.dump(data, f)

    test_reg = LocalModelRegistry(registry_path=test_manifest_path)

    # 1. Promote v2.0.0-candidate to production
    test_reg.promote_model(
        model_id="village-preparedness-classifier",
        version="v2.0.0-candidate",
        target_status="production",
        author="test_suite",
        note="Candidate passed quality checks",
    )

    updated = test_reg.get_model("village-preparedness-classifier")
    assert updated["version"] == "v2.0.0-candidate"
    assert updated["status"] == "production"

    # Previous version should be demoted from production to validated
    old_v = test_reg.get_model("village-preparedness-classifier", version="v1.0.0")
    assert old_v["status"] == "validated"

    # 2. Rollback to v1.0.0
    test_reg.rollback_model(
        model_id="village-preparedness-classifier",
        target_version="v1.0.0",
        author="test_suite",
        note="Emergency rollback to v1.0.0",
    )

    restored = test_reg.get_model("village-preparedness-classifier")
    assert restored["version"] == "v1.0.0"
    assert restored["status"] == "production"


def test_classifier_provenance_split_and_calibration_wording(registry):
    """Classifier v1.0.0 and v1.1.0-candidate must reflect 1,879 rows, 70/15/15 splits, and non-calibrated wording."""
    meta_v1 = json.loads((PROJECT_ROOT / "models" / "logistic_regression_metadata.json").read_text(encoding="utf-8"))
    split_cfg = meta_v1["split_configuration"]
    assert split_cfg["train_size"] == 1315
    assert split_cfg["val_size"] == 282
    assert split_cfg["test_size"] == 282

    for ver in ("v1.0.0", "v1.1.0-candidate"):
        entry = registry.get_model("village-preparedness-classifier", version=ver)
        prov = entry["provenance"]
        assert prov["training_dataset"] == "data/processed/modelling_dataset.parquet"
        assert not Path(prov["training_dataset"]).is_absolute()
        assert prov["samples_total"] == 1879
        assert prov["split_ratio"] == "70/15/15 train/val/test"
        assert prov["train_samples"] == 1315
        assert prov["val_samples"] == 282
        assert prov["test_samples"] == 282
        assert entry["output_schema"]["type"] == "surrogate_tier_probabilities"
        assert entry["output_schema"]["type"] != "calibrated_probabilities"


def test_kmeans_manifest_completeness_and_metrics_reconciliation(registry):
    """K-Means registry entry must declare all 4 runtime/archetype files and match kmeans_metadata.json."""
    km = registry.get_model("coastal-vulnerability-kmeans", version="v1.0.0")
    declared_paths = [af["path"] for af in km["artifact_files"]]
    assert declared_paths == [
        "models/kmeans_k4_model.joblib",
        "models/kmeans_scaler.joblib",
        "models/kmeans_metadata.json",
        "data/processed/coastal_vulnerability_archetypes.parquet",
    ]
    for p in declared_paths:
        assert not Path(p).is_absolute()

    assert km["provenance"]["source_dataset"] == "data/processed/coastal_prioritization_baseline.parquet"
    assert km["provenance"]["study_area_units"] == 622
    assert km["provenance"]["unassigned_regional_units"] == 1257

    km_meta = json.loads((PROJECT_ROOT / "models" / "kmeans_metadata.json").read_text(encoding="utf-8"))
    metrics = km["evaluation_metrics"]
    assert metrics["silhouette_score"] == pytest.approx(km_meta["evaluation_metrics"]["silhouette"], abs=1e-6)
    assert metrics["inertia"] == pytest.approx(km_meta["evaluation_metrics"]["inertia"], abs=1e-6)
    assert metrics["davies_bouldin"] == pytest.approx(km_meta["evaluation_metrics"]["davies_bouldin"], abs=1e-6)
    assert metrics["calinski_harabasz"] == pytest.approx(km_meta["evaluation_metrics"]["calinski_harabasz"], abs=1e-6)
    assert metrics["cluster_balance_ratio"] == pytest.approx(km_meta["evaluation_metrics"]["cluster_balance_ratio"], abs=1e-6)
    assert metrics["study_units_covered"] == km_meta["total_units"] == 622


def test_artifact_size_and_checksum_consistency_all_versions(registry):
    """Every declared file artifact across active and candidate versions matches disk size and SHA256."""
    results = registry.validate_artifacts(include_all_versions=True)
    assert len(results) >= 11
    for res in results:
        if res.get("artifact_type") == "ollama_model":
            assert res["status"] in {STATUS_VALID, STATUS_DIGEST_UNVERIFIABLE}, f"Unexpected Ollama status: {res}"
        else:
            assert res["status"] == STATUS_VALID, f"Validation failed for {res}"
        if res.get("artifact_path"):
            full_path = resolve_artifact_path(res["artifact_path"])
            assert res["size_bytes"] == full_path.stat().st_size
            assert res["sha256"] == compute_file_sha256(full_path)


def test_artifact_path_resolution_and_candidate_normalization(tmp_path):
    """Relative paths resolve cleanly and absolute in-repo paths normalize in candidate registrations."""
    resolved = resolve_artifact_path("models/logistic_regression_tier.joblib")
    assert resolved == PROJECT_ROOT / "models" / "logistic_regression_tier.joblib"
    assert normalize_repo_path(resolved) == "models/logistic_regression_tier.joblib"

    with pytest.raises(ValueError):
        resolve_artifact_path("")

    test_manifest = tmp_path / "model_registry_norm.json"
    test_manifest.write_text(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    test_reg = LocalModelRegistry(registry_path=test_manifest)

    abs_model = str(PROJECT_ROOT / "models" / "candidates" / "v1.1.0-candidate" / "logistic_regression_tier.joblib")
    abs_meta = str(PROJECT_ROOT / "models" / "candidates" / "v1.1.0-candidate" / "logistic_regression_metadata.json")
    abs_ds = str(PROJECT_ROOT / "data" / "processed" / "modelling_dataset.parquet")

    cand = test_reg.register_candidate(
        model_id="village-preparedness-classifier",
        version="v1.9.0-test",
        artifact_files=[{"path": abs_model}],
        input_schema={"feature_count": 26, "features_reference": abs_meta},
        output_schema={"target": "preparedness_tier", "type": "surrogate_tier_probabilities"},
        evaluation_metrics={"val_accuracy": 0.9},
        provenance={"training_dataset": abs_ds},
    )
    assert cand["artifact_files"][0]["path"] == "models/candidates/v1.1.0-candidate/logistic_regression_tier.joblib"
    assert cand["input_schema"]["features_reference"] == "models/candidates/v1.1.0-candidate/logistic_regression_metadata.json"
    assert cand["provenance"]["training_dataset"] == "data/processed/modelling_dataset.parquet"


def test_missing_artifacts_size_mismatch_and_malformed_metadata(tmp_path):
    """Registry detects missing files, size mismatches, checksum mismatches, and malformed metadata."""
    # 1. Malformed top-level JSON structure
    bad_root = tmp_path / "bad_root.json"
    bad_root.write_text(json.dumps({"not_models": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed model registry manifest"):
        LocalModelRegistry(registry_path=bad_root)

    # 2. Missing file, size mismatch, checksum mismatch, and malformed artifact descriptors
    real_file = tmp_path / "sample.bin"
    real_file.write_bytes(b"cyclone-preparedness-bytes")
    real_sha = compute_file_sha256(real_file)

    manifest = {
        "registry_version": "1.0.0",
        "models": {
            "missing-model": {
                "active_version": "v1.0.0",
                "versions": {
                    "v1.0.0": {
                        "version": "v1.0.0",
                        "status": "production",
                        "artifact_files": [{"path": str(tmp_path / "nonexistent.joblib")}],
                    }
                },
            },
            "size-mismatch-model": {
                "active_version": "v1.0.0",
                "versions": {
                    "v1.0.0": {
                        "version": "v1.0.0",
                        "status": "production",
                        "artifact_files": [{"path": str(real_file), "sha256": real_sha, "size_bytes": 99999}],
                    }
                },
            },
            "checksum-mismatch-model": {
                "active_version": "v1.0.0",
                "versions": {
                    "v1.0.0": {
                        "version": "v1.0.0",
                        "status": "production",
                        "artifact_files": [{"path": str(real_file), "sha256": "0" * 64, "size_bytes": real_file.stat().st_size}],
                    }
                },
            },
            "malformed-entry-model": {
                "active_version": "v1.0.0",
                "versions": {
                    "v1.0.0": {
                        "version": "v1.0.0",
                        "status": "production",
                        "artifact_files": [
                            "not-a-dict",
                            {"path": ""},
                            {"path": str(real_file), "sha256": real_sha, "size_bytes": "bad-int"},
                        ],
                    }
                },
            },
            "missing-checksum-model": {
                "active_version": "v1.0.0",
                "versions": {
                    "v1.0.0": {
                        "version": "v1.0.0",
                        "status": "production",
                        "artifact_files": [{"path": str(real_file)}],
                    }
                },
            },
            "empty-manifest-model": {
                "active_version": "v1.0.0",
                "versions": {
                    "v1.0.0": {"version": "v1.0.0", "status": "production", "artifact_files": []}
                },
            },
        },
    }
    reg_path = tmp_path / "edge_registry.json"
    reg_path.write_text(json.dumps(manifest), encoding="utf-8")
    edge_reg = LocalModelRegistry(registry_path=reg_path)

    assert edge_reg.validate_artifacts("missing-model")[0]["status"] == STATUS_MISSING_ARTIFACT
    size_res = edge_reg.validate_artifacts("size-mismatch-model")[0]
    assert size_res["status"] == STATUS_SIZE_MISMATCH
    assert size_res["expected_size_bytes"] == 99999
    assert size_res["actual_size_bytes"] == real_file.stat().st_size
    assert edge_reg.validate_artifacts("checksum-mismatch-model")[0]["status"] == STATUS_CHECKSUM_MISMATCH
    assert edge_reg.validate_artifacts("missing-checksum-model")[0]["status"] == STATUS_MISSING_CHECKSUM

    malformed_res = edge_reg.validate_artifacts("malformed-entry-model")
    assert all(r["status"] == STATUS_MALFORMED_METADATA for r in malformed_res)
    assert edge_reg.validate_artifacts("empty-manifest-model")[0]["status"] == STATUS_MALFORMED_METADATA
    assert edge_reg.validate_artifacts("unknown-model")[0]["status"] == STATUS_MALFORMED_METADATA


def test_ollama_digest_validation_and_unverifiable_rejection(tmp_path):
    """Ollama validation must enforce digest equality and reject unreachable or mismatched daemons."""
    full_digest = "a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67"
    manifest = {
        "registry_version": "1.0.0",
        "models": {
            "ollama-ok": {
                "active_version": "0.5b-instruct",
                "versions": {
                    "0.5b-instruct": {
                        "version": "0.5b-instruct",
                        "status": "production",
                        "artifact_files": [
                            {"model_tag": "qwen2.5:0.5b-instruct", "digest": full_digest, "size_bytes": 397821319}
                        ],
                    }
                },
            },
            "ollama-no-digest": {
                "active_version": "v1",
                "versions": {
                    "v1": {
                        "version": "v1",
                        "status": "production",
                        "artifact_files": [{"model_tag": "qwen2.5:0.5b-instruct"}],
                    }
                },
            },
            "ollama-bad-digest": {
                "active_version": "v1",
                "versions": {
                    "v1": {
                        "version": "v1",
                        "status": "production",
                        "artifact_files": [{"model_tag": "qwen2.5:0.5b-instruct", "digest": "not-hex"}],
                    }
                },
            },
            "ollama-wrong-digest": {
                "active_version": "v1",
                "versions": {
                    "v1": {
                        "version": "v1",
                        "status": "production",
                        "artifact_files": [{"model_tag": "qwen2.5:0.5b-instruct", "digest": "f" * 64}],
                    }
                },
            },
        },
    }
    reg_path = tmp_path / "ollama_registry.json"
    reg_path.write_text(json.dumps(manifest), encoding="utf-8")
    reg = LocalModelRegistry(registry_path=reg_path)

    live_tags = {
        "qwen2.5:0.5b-instruct": {
            "name": "qwen2.5:0.5b-instruct",
            "model": "qwen2.5:0.5b-instruct",
            "digest": full_digest,
            "size": 397821319,
        }
    }
    assert reg.validate_artifacts("ollama-ok", ollama_tags=live_tags)[0]["status"] == STATUS_VALID
    assert reg.validate_artifacts("ollama-ok", ollama_tags={})[0]["status"] == STATUS_MISSING_ARTIFACT
    assert reg.validate_artifacts("ollama-no-digest", ollama_tags=live_tags)[0]["status"] == STATUS_MISSING_CHECKSUM
    assert reg.validate_artifacts("ollama-bad-digest", ollama_tags=live_tags)[0]["status"] == STATUS_MALFORMED_METADATA
    assert reg.validate_artifacts("ollama-wrong-digest", ollama_tags=live_tags)[0]["status"] == STATUS_CHECKSUM_MISMATCH

    # Unreachable Ollama daemon must yield DIGEST_UNVERIFIABLE (never silently VALID)
    with patch("src.models.registry.local_registry.httpx.get", side_effect=ConnectionError("daemon down")):
        res = reg.validate_artifacts("ollama-ok")[0]
        assert res["status"] == STATUS_DIGEST_UNVERIFIABLE
        assert res["status"] in VALID_VALIDATION_STATUSES


def test_cyclonelm_intent_classifier_registered_and_verified(registry):
    """CycloneLM v0.8 logistic intent classifier is cataloged cleanly and verifies via SHA256."""
    entry = registry.get_model("cyclonelm-intent-classifier", version="v0.8.0")
    assert entry["status"] == "retired"
    assert entry["artifact_files"][0]["path"] == "models/cyclonelm/v0.8/intent/logistic_intent_model.joblib"
    checks = registry.validate_artifacts("cyclonelm-intent-classifier", version="v0.8.0")
    assert len(checks) == 1
    assert checks[0]["status"] == STATUS_VALID
    assert checks[0]["size_bytes"] == 19055


def test_wandb_cache_checksum_enforcement_and_tamper_rejection(tmp_path):
    """W&B cached active & candidate bundles verify SHA256 before unpickling and reject tampering."""
    # 1. Active bundle via build_artifact_staging_package (sanitized metadata)
    cache_active = tmp_path / "cache_active"
    addr_v0 = "bhavanishreddy69-na/cyclone-preparedness-assistant/village-preparedness-classifier:v0"
    dest_v0 = cache_active / addr_v0.replace("/", "_").replace(":", "_")
    build_artifact_staging_package(model_dir=PROJECT_ROOT / "models", staging_dir=dest_v0)

    loaded_v0 = load_registered_model(addr_v0, cache_dir=cache_active)
    assert isinstance(loaded_v0, RegisteredModelContainer)

    # Corrupt 1 byte of cached pipeline -> fails SHA256 BEFORE joblib.load
    bad_pipe_bytes = bytearray((dest_v0 / "logistic_regression_tier.joblib").read_bytes())
    bad_pipe_bytes[-1] ^= 0xFF
    (dest_v0 / "logistic_regression_tier.joblib").write_bytes(bytes(bad_pipe_bytes))
    with patch("src.models.load_registered_model.joblib.load") as mock_unpickle:
        with pytest.raises(ValueError, match="Cryptographic SHA256 checksum mismatch"):
            load_registered_model(addr_v0, cache_dir=cache_active)
        mock_unpickle.assert_not_called()

    # 2. Candidate bundle in cache also enforces candidate checksums consistently
    cache_cand = tmp_path / "cache_cand"
    addr_cand = "bhavanishreddy69-na/cyclone-preparedness-assistant/village-preparedness-classifier:v1.1.0-candidate"
    dest_cand = cache_cand / addr_cand.replace("/", "_").replace(":", "_")
    dest_cand.mkdir(parents=True)
    cand_src = PROJECT_ROOT / "models" / "candidates" / "v1.1.0-candidate"
    for fname in ("logistic_regression_tier.joblib", "label_encoder.joblib", "logistic_regression_metadata.json"):
        (dest_cand / fname).write_bytes((cand_src / fname).read_bytes())

    loaded_cand = load_registered_model(addr_cand, cache_dir=cache_cand)
    assert loaded_cand.artifact_version == "v1.1.0-candidate"

    # Tamper candidate metadata JSON -> rejected even when parseable JSON
    meta_obj = json.loads((dest_cand / "logistic_regression_metadata.json").read_text(encoding="utf-8"))
    meta_obj["tampered"] = True
    (dest_cand / "logistic_regression_metadata.json").write_text(json.dumps(meta_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="Cryptographic SHA256 checksum mismatch"):
        load_registered_model(addr_cand, cache_dir=cache_cand)

    # 3. Unknown model / missing checksum in registry fails closed (never silent bypass)
    missing_sha_reg = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    del missing_sha_reg["models"]["village-preparedness-classifier"]["versions"]["v1.1.0-candidate"]["artifact_files"][0]["sha256"]
    bad_reg_path = tmp_path / "missing_sha_registry.json"
    bad_reg_path.write_text(json.dumps(missing_sha_reg), encoding="utf-8")
    # Restore valid metadata bytes first
    (dest_cand / "logistic_regression_metadata.json").write_bytes(
        (cand_src / "logistic_regression_metadata.json").read_bytes()
    )
    with pytest.raises(ValueError, match="MISSING_CHECKSUM"):
        load_registered_model(addr_cand, cache_dir=cache_cand, registry_path=bad_reg_path)


def _mock_ollama_tags_response(digest: str = "a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67", size: int = 397821319, include_model: bool = True):
    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            if not include_model:
                return {"models": []}
            return {
                "models": [
                    {
                        "name": "qwen2.5:0.5b-instruct",
                        "model": "qwen2.5:0.5b-instruct",
                        "digest": digest,
                        "size": size,
                    }
                ]
            }

    return _FakeResp()


def test_quality_gate_runner_checksum_enforcement(tmp_path):
    """QualityGateRunner enforces registry checksums before loading artifacts and blocks tampering."""
    with patch("src.models.registry.local_registry.httpx.get", return_value=_mock_ollama_tags_response()):
        runner_ok = QualityGateRunner()
        ok, _, _ = runner_ok.verify_registry_artifact_checksums()
    assert ok is True
    assert runner_ok.results["model_loading"]["registry_ollama_digest_verified"]["passed"] is True

    # Tampered registry manifest causes verify_registry_artifact_checksums to fail cleanly
    tampered_reg = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    tampered_reg["models"]["coastal-vulnerability-kmeans"]["versions"]["v1.0.0"]["artifact_files"][0]["sha256"] = "0" * 64
    tampered_reg_path = tmp_path / "tampered_quality_reg.json"
    tampered_reg_path.write_text(json.dumps(tampered_reg), encoding="utf-8")

    with patch("src.models.registry.local_registry.httpx.get", return_value=_mock_ollama_tags_response()):
        runner_bad = QualityGateRunner()
        bad_ok, verified_map, _ = runner_bad.verify_registry_artifact_checksums(registry_path=tampered_reg_path)
    assert bad_ok is False
    assert verified_map[str((PROJECT_ROOT / "models" / "kmeans_k4_model.joblib").resolve())] == STATUS_CHECKSUM_MISMATCH
    ml_checks = runner_bad.results["model_loading"]
    assert runner_bad.all_passed is False
    assert ml_checks["registry_file_artifacts_checksum_valid"]["passed"] is False
    assert ml_checks["registry_kmeans_artifacts_verified"]["passed"] is False

    # Full run_model_loading_checks refuses to unpickle tampered K-Means model
    with patch("src.models.registry.local_registry.httpx.get", return_value=_mock_ollama_tags_response()):
        pipe, le, _, km_model, km_scaler, km_meta = runner_bad.run_model_loading_checks(registry_path=tampered_reg_path)
    assert pipe is not None and le is not None
    assert km_model is None and km_scaler is None and km_meta is None
    assert runner_bad.results["model_loading"]["kmeans_artifacts_loadable"]["passed"] is False


def test_quality_gate_runner_offline_and_online_ollama_behavior(tmp_path):
    """Offline Ollama fails strict mode, stays unverified-non-blocking in offline CI mode, and still blocks mismatches."""
    # 1. Offline Ollama fails strict default mode (allow_offline_ollama=False)
    with patch("src.models.registry.local_registry.httpx.get", side_effect=ConnectionError("daemon down")):
        strict_runner = QualityGateRunner(allow_offline_ollama=False)
        strict_ok, _, _ = strict_runner.verify_registry_artifact_checksums()
    assert strict_ok is False
    assert strict_runner.all_passed is False
    assert strict_runner.results["model_loading"]["registry_file_artifacts_checksum_valid"]["passed"] is True
    assert strict_runner.results["model_loading"]["registry_ollama_digest_verified"]["passed"] is False
    assert strict_runner.results["model_loading"]["registry_ollama_digest_verified"]["measured"] == STATUS_DIGEST_UNVERIFIABLE

    # 2. Offline Ollama in CI mode (allow_offline_ollama=True) verifies all file artifacts,
    #    records UNAVAILABLE_OFFLINE / DIGEST_UNVERIFIABLE explicitly (never passed=True / VALID)
    with patch("src.models.registry.local_registry.httpx.get", side_effect=ConnectionError("daemon down")):
        offline_runner = QualityGateRunner(allow_offline_ollama=True)
        offline_ok, _, _ = offline_runner.verify_registry_artifact_checksums()
    assert offline_ok is True
    assert offline_runner.all_passed is True
    assert offline_runner.results["model_loading"]["registry_file_artifacts_checksum_valid"]["passed"] is True
    ollama_entry = offline_runner.results["model_loading"]["registry_ollama_digest_verified"]
    assert ollama_entry["passed"] is None
    assert ollama_entry["status"] == STATUS_DIGEST_UNVERIFIABLE
    assert ollama_entry["measured"] == "UNAVAILABLE_OFFLINE"

    # 3. Genuine file checksum mismatch STILL blocks even when allow_offline_ollama=True
    tampered_reg = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    tampered_reg["models"]["village-preparedness-classifier"]["versions"]["v1.0.0"]["artifact_files"][0]["sha256"] = "f" * 64
    tampered_path = tmp_path / "tampered_file_offline_ollama.json"
    tampered_path.write_text(json.dumps(tampered_reg), encoding="utf-8")
    with patch("src.models.registry.local_registry.httpx.get", side_effect=ConnectionError("daemon down")):
        tamper_runner = QualityGateRunner(allow_offline_ollama=True)
        tamper_ok, _, _ = tamper_runner.verify_registry_artifact_checksums(registry_path=tampered_path)
    assert tamper_ok is False
    assert tamper_runner.all_passed is False
    assert tamper_runner.results["model_loading"]["registry_file_artifacts_checksum_valid"]["passed"] is False

    # 4. Reachable Ollama with mismatched digest or missing tag STILL blocks even when allow_offline_ollama=True
    with patch("src.models.registry.local_registry.httpx.get", return_value=_mock_ollama_tags_response(digest="0" * 64)):
        mismatch_runner = QualityGateRunner(allow_offline_ollama=True)
        mismatch_ok, _, _ = mismatch_runner.verify_registry_artifact_checksums()
    assert mismatch_ok is False
    assert mismatch_runner.all_passed is False
    assert mismatch_runner.results["model_loading"]["registry_ollama_digest_verified"]["passed"] is False
    assert mismatch_runner.results["model_loading"]["registry_ollama_digest_verified"]["measured"] == STATUS_CHECKSUM_MISMATCH

    with patch("src.models.registry.local_registry.httpx.get", return_value=_mock_ollama_tags_response(include_model=False)):
        missing_runner = QualityGateRunner(allow_offline_ollama=True)
        missing_ok, _, _ = missing_runner.verify_registry_artifact_checksums()
    assert missing_ok is False
    assert missing_runner.all_passed is False
    assert missing_runner.results["model_loading"]["registry_ollama_digest_verified"]["measured"] == STATUS_MISSING_ARTIFACT


def test_quality_gate_runner_multiple_ollama_entries(tmp_path):
    """Multi-Ollama registries enforce strict/offline/mismatch/missing/file-tamper rules consistently."""
    reg_data = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    second_tag = "qwen2.5:1.5b-instruct"
    second_digest = "b" * 64
    second_size = 123456789
    reg_data["models"]["qwen-secondary-llm"] = {
        "model_identifier": "qwen-secondary-llm",
        "model_type": "ollama_slm",
        "active_version": "1.5b-instruct",
        "versions": {
            "1.5b-instruct": {
                "version": "1.5b-instruct",
                "status": "production",
                "artifact_files": [
                    {
                        "artifact_type": "ollama_model",
                        "model_tag": second_tag,
                        "digest": second_digest,
                        "size_bytes": second_size,
                    }
                ],
                "input_schema": {"type": "chat_prompt"},
                "output_schema": {"type": "text"},
                "evaluation_metrics": {},
            }
        },
    }
    multi_reg_path = tmp_path / "multi_ollama_registry.json"
    multi_reg_path.write_text(json.dumps(reg_data), encoding="utf-8")

    def _multi_tags_resp(second_present=True, second_resp_digest=second_digest):
        models = [
            {
                "name": "qwen2.5:0.5b-instruct",
                "model": "qwen2.5:0.5b-instruct",
                "digest": "a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67",
                "size": 397821319,
            }
        ]
        if second_present:
            models.append(
                {
                    "name": second_tag,
                    "model": second_tag,
                    "digest": second_resp_digest,
                    "size": second_size,
                }
            )

        class _Resp:
            def raise_for_status(self):
                return None

            def json(self):
                return {"models": models}

        return _Resp()

    # 1. Offline daemon with multiple Ollama entries: strict fails, allow_offline_ollama passes non-blocking
    with patch("src.models.registry.local_registry.httpx.get", side_effect=ConnectionError("daemon down")):
        strict_runner = QualityGateRunner(allow_offline_ollama=False)
        strict_ok, _, _ = strict_runner.verify_registry_artifact_checksums(registry_path=multi_reg_path)
    assert strict_ok is False
    assert strict_runner.all_passed is False
    strict_entry = strict_runner.results["model_loading"]["registry_ollama_digest_verified"]
    assert strict_entry["passed"] is False
    assert strict_entry["measured"] == f"{STATUS_DIGEST_UNVERIFIABLE}; {STATUS_DIGEST_UNVERIFIABLE}"
    assert "qwen2.5:0.5b-instruct=DIGEST_UNVERIFIABLE" in strict_entry["detail"]
    assert f"{second_tag}=DIGEST_UNVERIFIABLE" in strict_entry["detail"]

    with patch("src.models.registry.local_registry.httpx.get", side_effect=ConnectionError("daemon down")):
        offline_runner = QualityGateRunner(allow_offline_ollama=True)
        offline_ok, _, _ = offline_runner.verify_registry_artifact_checksums(registry_path=multi_reg_path)
    assert offline_ok is True
    assert offline_runner.all_passed is True
    assert offline_runner.results["model_loading"]["registry_file_artifacts_checksum_valid"]["passed"] is True
    offline_entry = offline_runner.results["model_loading"]["registry_ollama_digest_verified"]
    assert offline_entry["passed"] is None
    assert offline_entry["status"] == STATUS_DIGEST_UNVERIFIABLE
    assert offline_entry["measured"] == "UNAVAILABLE_OFFLINE"
    assert f"{second_tag}=DIGEST_UNVERIFIABLE" in offline_entry["detail"]

    # 2. Reachable Ollama with both models valid passes
    with patch("src.models.registry.local_registry.httpx.get", return_value=_multi_tags_resp()):
        online_runner = QualityGateRunner(allow_offline_ollama=True)
        online_ok, _, _ = online_runner.verify_registry_artifact_checksums(registry_path=multi_reg_path)
    assert online_ok is True
    assert online_runner.all_passed is True
    assert online_runner.results["model_loading"]["registry_ollama_digest_verified"]["passed"] is True

    # 3. One valid + one mismatched digest or missing tag still fails under allow_offline_ollama=True
    with patch("src.models.registry.local_registry.httpx.get", return_value=_multi_tags_resp(second_resp_digest="c" * 64)):
        mismatch_runner = QualityGateRunner(allow_offline_ollama=True)
        mismatch_ok, _, _ = mismatch_runner.verify_registry_artifact_checksums(registry_path=multi_reg_path)
    assert mismatch_ok is False
    assert mismatch_runner.all_passed is False
    assert mismatch_runner.results["model_loading"]["registry_ollama_digest_verified"]["measured"] == STATUS_CHECKSUM_MISMATCH

    with patch("src.models.registry.local_registry.httpx.get", return_value=_multi_tags_resp(second_present=False)):
        missing_runner = QualityGateRunner(allow_offline_ollama=True)
        missing_ok, _, _ = missing_runner.verify_registry_artifact_checksums(registry_path=multi_reg_path)
    assert missing_ok is False
    assert missing_runner.all_passed is False
    assert missing_runner.results["model_loading"]["registry_ollama_digest_verified"]["measured"] == STATUS_MISSING_ARTIFACT

    # 4. File checksum mismatch still fails alongside multiple Ollama entries under allow_offline_ollama=True
    reg_data["models"]["coastal-vulnerability-kmeans"]["versions"]["v1.0.0"]["artifact_files"][0]["sha256"] = "e" * 64
    tampered_multi_path = tmp_path / "tampered_multi_ollama_registry.json"
    tampered_multi_path.write_text(json.dumps(reg_data), encoding="utf-8")
    with patch("src.models.registry.local_registry.httpx.get", side_effect=ConnectionError("daemon down")):
        tamper_runner = QualityGateRunner(allow_offline_ollama=True)
        tamper_ok, _, _ = tamper_runner.verify_registry_artifact_checksums(registry_path=tampered_multi_path)
    assert tamper_ok is False
    assert tamper_runner.all_passed is False
    assert tamper_runner.results["model_loading"]["registry_file_artifacts_checksum_valid"]["passed"] is False


def test_existing_registered_models_load_and_predict_compatibly():
    """Classifier and K-Means registered production artifacts remain fully loadable without inference changes."""
    container = load_registered_model("village-preparedness-classifier:v1.0.0")
    assert container.artifact_version == "v1.0.0"

    df_mod = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "modelling_dataset.parquet")
    sample = df_mod.iloc[[0]][MODEL_FEATURES]
    preds = container.predict(sample)
    assert len(preds) == 1
    assert preds[0] in {"High", "Medium", "Low"}

    km_model = joblib.load(PROJECT_ROOT / "models" / "kmeans_k4_model.joblib")
    km_scaler = joblib.load(PROJECT_ROOT / "models" / "kmeans_scaler.joblib")
    km_meta = json.loads((PROJECT_ROOT / "models" / "kmeans_metadata.json").read_text(encoding="utf-8"))
    df_arch = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "coastal_vulnerability_archetypes.parquet")
    X_km = km_scaler.transform(df_arch[km_meta["features"]].fillna(0.0).to_numpy())
    assert km_model.predict(X_km).shape == (622,)
