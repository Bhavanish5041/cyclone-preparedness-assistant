"""Tests for B2B4B3 dataset provenance manifest, checksum verification, and reproducibility."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.data.lineage import (
    DEFAULT_PROVENANCE_MANIFEST_PATH,
    PROJECT_ROOT,
    REQUIRED_DATASET_FIELDS,
    STATUS_CHECKSUM_MISMATCH,
    STATUS_MALFORMED_METADATA,
    STATUS_MISSING_DATASET,
    STATUS_MISSING_SOURCE,
    STATUS_SCHEMA_MISMATCH,
    STATUS_SIZE_MISMATCH,
    STATUS_VALID,
    VALID_LINEAGE_VERIFICATIONS,
    VALID_REPRODUCIBILITY_STATUSES,
    reproduce_dataset_stages,
    verify_dataset_provenance_manifest,
)


def test_provenance_manifest_schema_and_unavailable_markers():
    """Manifest must include required schema fields and explicitly mark unavailable historical info."""
    assert DEFAULT_PROVENANCE_MANIFEST_PATH.is_file()
    payload = json.loads(DEFAULT_PROVENANCE_MANIFEST_PATH.read_text(encoding="utf-8"))
    datasets = {d["dataset_name"]: d for d in payload["datasets"]}

    for name in (
        "master_village_preparedness",
        "modelling_dataset",
        "unified_village_preparedness_v2",
        "coastal_prioritization_baseline",
    ):
        assert name in datasets

    for d in datasets.values():
        assert REQUIRED_DATASET_FIELDS.issubset(set(d.keys()))
        assert d["reproducibility_status"] in VALID_REPRODUCIBILITY_STATUSES
        assert d["lineage_verification"] in VALID_LINEAGE_VERIFICATIONS
        assert not Path(d["relative_path"]).is_absolute()

    # Upstream external datasets must remain explicitly unavailable rather than fabricated
    master = datasets["master_village_preparedness"]
    assert master["generation_script"] == "UNAVAILABLE"
    assert master["git_commit_sha"] == "UNAVAILABLE"
    assert master["reproducibility_status"] == "not_reproducible"
    assert master["lineage_verification"] == "UNAVAILABLE_UPSTREAM"

    modelling = datasets["modelling_dataset"]
    assert modelling["reproducibility_status"] == "partially_reproducible"
    assert modelling["lineage_verification"] == "PARTIALLY_VERIFIED"


def test_dataset_checksum_size_and_shape_verification():
    """All datasets in data/dataset_provenance.json pass SHA-256, size, shape, and dependency checks."""
    report = verify_dataset_provenance_manifest()
    assert report["overall_valid"] is True
    assert report["dataset_count"] == 14
    assert report["valid_count"] == 14
    for r in report["results"]:
        assert r["status"] == STATUS_VALID, f"Dataset check failed: {r}"


def test_missing_source_checksum_size_and_shape_failures(tmp_path: Path):
    """Verifier catches missing datasets, missing parent sources, checksum/size mismatches, and shape drift."""
    base = json.loads(DEFAULT_PROVENANCE_MANIFEST_PATH.read_text(encoding="utf-8"))

    # 1. Missing target dataset file
    m1 = json.loads(json.dumps(base))
    m1["datasets"][0]["relative_path"] = "data/processed/does_not_exist.parquet"
    p1 = tmp_path / "m_missing_ds.json"
    p1.write_text(json.dumps(m1), encoding="utf-8")
    r1 = verify_dataset_provenance_manifest(manifest_path=p1)
    assert r1["overall_valid"] is False
    assert r1["results"][0]["status"] == STATUS_MISSING_DATASET

    # 2. Missing parent source dataset
    m2 = json.loads(json.dumps(base))
    m2_v2 = next(d for d in m2["datasets"] if d["dataset_name"] == "unified_village_preparedness_v2")
    m2_v2["parent_datasets"] = ["data/processed/nonexistent_parent.parquet"]
    p2 = tmp_path / "m_missing_parent.json"
    p2.write_text(json.dumps(m2), encoding="utf-8")
    r2 = verify_dataset_provenance_manifest(manifest_path=p2)
    assert r2["overall_valid"] is False
    assert next(r for r in r2["results"] if r["dataset_name"] == "unified_village_preparedness_v2")["status"] == STATUS_MISSING_SOURCE

    # 3. Missing generation script
    m3 = json.loads(json.dumps(base))
    m3_v2 = next(d for d in m3["datasets"] if d["dataset_name"] == "unified_village_preparedness_v2")
    m3_v2["generation_script"] = "scripts/nonexistent_pipeline.py"
    p3 = tmp_path / "m_missing_script.json"
    p3.write_text(json.dumps(m3), encoding="utf-8")
    r3 = verify_dataset_provenance_manifest(manifest_path=p3)
    assert next(r for r in r3["results"] if r["dataset_name"] == "unified_village_preparedness_v2")["status"] == STATUS_MISSING_SOURCE

    # 4. SHA-256 mismatch
    m4 = json.loads(json.dumps(base))
    m4["datasets"][0]["sha256"] = "0" * 64
    p4 = tmp_path / "m_bad_sha.json"
    p4.write_text(json.dumps(m4), encoding="utf-8")
    r4 = verify_dataset_provenance_manifest(manifest_path=p4)
    assert r4["results"][0]["status"] == STATUS_CHECKSUM_MISMATCH

    # 5. Byte size mismatch
    m5 = json.loads(json.dumps(base))
    m5["datasets"][0]["size_bytes"] = 999999
    p5 = tmp_path / "m_bad_size.json"
    p5.write_text(json.dumps(m5), encoding="utf-8")
    r5 = verify_dataset_provenance_manifest(manifest_path=p5)
    assert r5["results"][0]["status"] == STATUS_SIZE_MISMATCH

    # 6. Parquet row/column count mismatch
    m6 = json.loads(json.dumps(base))
    m6["datasets"][0]["row_count"] = 9999
    p6 = tmp_path / "m_bad_shape.json"
    p6.write_text(json.dumps(m6), encoding="utf-8")
    r6 = verify_dataset_provenance_manifest(manifest_path=p6)
    assert r6["results"][0]["status"] == STATUS_SCHEMA_MISMATCH

    # 7. Malformed entry missing fields & absolute path rejection
    m7 = json.loads(json.dumps(base))
    del m7["datasets"][0]["sha256"]
    m7["datasets"][1]["relative_path"] = "/abs/path/forbidden.parquet"
    p7 = tmp_path / "m_malformed.json"
    p7.write_text(json.dumps(m7), encoding="utf-8")
    r7 = verify_dataset_provenance_manifest(manifest_path=p7)
    assert r7["results"][0]["status"] == STATUS_MALFORMED_METADATA
    assert r7["results"][1]["status"] == STATUS_MALFORMED_METADATA


def test_reproducible_preprocessing_stages_and_determinism(tmp_path: Path):
    """Supported preprocessing/integration stages reproduce canonical shapes, schemas, and values."""
    # Safety: refuse accidental overwrite of canonical data/processed directory
    with pytest.raises(ValueError, match="Refusing in-place overwrite"):
        reproduce_dataset_stages(output_dir=PROJECT_ROOT / "data" / "processed")

    run_a = reproduce_dataset_stages(output_dir=tmp_path / "run_a")
    assert run_a["overall_passed"] is True

    stages = run_a["stages"]
    assert stages["coastal_accessibility"]["shape"] == [622, 48]
    assert stages["coastal_accessibility"]["geom_equal"] is True
    assert stages["coastal_exposure"]["shape"] == [622, 53]
    assert stages["coastal_exposure"]["geom_equal"] is True
    assert stages["coastal_prioritization"]["shape"] == [622, 75]
    assert stages["coastal_prioritization"]["geom_equal"] is True
    assert stages["modelling_features_parity"]["max_abs_diff"] <= 1e-12
    assert stages["preparedness_probabilities"]["shape"] == [1879, 9]
    assert stages["preparedness_probabilities"]["tier_exact_match"] is True
    assert stages["unified_v1"]["shape"] == [1879, 57]
    assert stages["unified_v1"]["df_equals"] is True
    assert stages["unified_v2"]["shape"] == [1879, 63]
    assert stages["unified_v2"]["df_equals"] is True

    # Consecutive runs in this environment produce deterministic SHA-256 outputs
    run_b = reproduce_dataset_stages(
        output_dir=tmp_path / "run_b",
        stages=["preparedness_probabilities", "unified_v1", "unified_v2"],
    )
    assert run_b["overall_passed"] is True
    for s_name in ("preparedness_probabilities", "unified_v1", "unified_v2"):
        assert stages[s_name]["reproduced_sha256"] == run_b["stages"][s_name]["reproduced_sha256"]
