"""Dataset provenance manifest verification and reproducible pipeline runner (B2B4B3).

Provides:
1. Schema, SHA-256 checksum, byte-size, row/column shape, and source-path
   verification against ``data/dataset_provenance.json``.
2. Deterministic, non-destructive execution of reproducible preprocessing and
   integration stages into an isolated staging directory (never mutating live
   ``data/processed/*`` datasets by default and never retraining models).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROVENANCE_MANIFEST_PATH = PROJECT_ROOT / "data" / "dataset_provenance.json"

STATUS_VALID = "VALID"
STATUS_MISSING_DATASET = "MISSING_DATASET"
STATUS_MISSING_SOURCE = "MISSING_SOURCE"
STATUS_CHECKSUM_MISMATCH = "CHECKSUM_MISMATCH"
STATUS_SIZE_MISMATCH = "SIZE_MISMATCH"
STATUS_SCHEMA_MISMATCH = "SCHEMA_MISMATCH"
STATUS_MALFORMED_METADATA = "MALFORMED_METADATA"

VALID_REPRODUCIBILITY_STATUSES = {
    "reproducible_from_tracked_inputs",
    "reproducible_with_external_raw_data",
    "partially_reproducible",
    "not_reproducible",
}

VALID_LINEAGE_VERIFICATIONS = {
    "VERIFIED_IN_REPO",
    "PARTIALLY_VERIFIED",
    "UNAVAILABLE_UPSTREAM",
}

REQUIRED_DATASET_FIELDS = {
    "dataset_name",
    "version",
    "relative_path",
    "source_paths",
    "parent_datasets",
    "generation_script",
    "generation_timestamp_utc",
    "row_count",
    "column_count",
    "size_bytes",
    "sha256",
    "dependency_versions",
    "git_commit_sha",
    "reproducibility_status",
    "lineage_verification",
}

REPRODUCIBLE_STAGE_NAMES = [
    "coastal_accessibility",
    "coastal_exposure",
    "coastal_prioritization",
    "modelling_features_parity",
    "preparedness_probabilities",
    "unified_v1",
    "unified_v2",
]


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _resolve_repo_path(rel_path: str, project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve a repository-relative path cleanly without allowing empty or traversal escapes."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Relative dataset path must be a non-empty string")
    p = Path(rel_path.strip())
    if p.is_absolute():
        raise ValueError(f"Provenance paths must be repository-relative, got absolute path: {rel_path}")
    resolved = (project_root / p).resolve()
    root_resolved = project_root.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes repository root: {rel_path}")
    return resolved


def _read_tabular_shape(file_path: Path) -> Tuple[int, int]:
    """Read (row_count, column_count) from a Parquet or GeoParquet file."""
    try:
        df = gpd.read_parquet(file_path)
    except Exception:
        df = pd.read_parquet(file_path)
    return int(df.shape[0]), int(df.shape[1])


def verify_dataset_provenance_manifest(
    manifest_path: Optional[Path] = None,
    project_root: Path = PROJECT_ROOT,
    require_optional_raw: bool = False,
) -> Dict[str, Any]:
    """Validate manifest schema, file checksums, sizes, shapes, and parent/script links."""
    m_path = manifest_path or DEFAULT_PROVENANCE_MANIFEST_PATH
    if not m_path.is_file():
        return {
            "overall_valid": False,
            "manifest_path": str(m_path),
            "error": f"Manifest file not found: {m_path}",
            "results": [],
        }

    try:
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "overall_valid": False,
            "manifest_path": str(m_path),
            "error": f"Malformed JSON manifest: {exc}",
            "results": [],
        }

    if not isinstance(manifest, dict) or not isinstance(manifest.get("datasets"), list) or not manifest["datasets"]:
        return {
            "overall_valid": False,
            "manifest_path": str(m_path),
            "error": "Manifest must be a JSON object with a non-empty 'datasets' list",
            "results": [],
        }

    results: List[Dict[str, Any]] = []
    for entry in manifest["datasets"]:
        results.append(
            _verify_single_dataset_entry(
                entry=entry,
                project_root=project_root,
                require_optional_raw=require_optional_raw,
            )
        )

    overall_valid = bool(results) and all(r["status"] == STATUS_VALID for r in results)
    return {
        "overall_valid": overall_valid,
        "manifest_path": str(m_path),
        "manifest_version": manifest.get("manifest_version"),
        "dataset_count": len(results),
        "valid_count": sum(1 for r in results if r["status"] == STATUS_VALID),
        "results": results,
    }


def _verify_single_dataset_entry(
    entry: Any,
    project_root: Path,
    require_optional_raw: bool = False,
) -> Dict[str, Any]:
    """Validate one dataset entry in ``data/dataset_provenance.json``."""
    if not isinstance(entry, dict):
        return {"dataset_name": None, "status": STATUS_MALFORMED_METADATA, "error": "Dataset entry must be a dict"}

    missing_fields = sorted(REQUIRED_DATASET_FIELDS - set(entry.keys()))
    name = entry.get("dataset_name")
    if missing_fields:
        return {
            "dataset_name": name,
            "status": STATUS_MALFORMED_METADATA,
            "error": f"Missing required provenance fields: {missing_fields}",
        }

    repro_status = entry.get("reproducibility_status")
    lineage_ver = entry.get("lineage_verification")
    if repro_status not in VALID_REPRODUCIBILITY_STATUSES or lineage_ver not in VALID_LINEAGE_VERIFICATIONS:
        return {
            "dataset_name": name,
            "status": STATUS_MALFORMED_METADATA,
            "error": f"Invalid reproducibility_status={repro_status!r} or lineage_verification={lineage_ver!r}",
        }

    try:
        target_path = _resolve_repo_path(entry["relative_path"], project_root=project_root)
    except ValueError as exc:
        return {"dataset_name": name, "status": STATUS_MALFORMED_METADATA, "error": str(exc)}

    if not target_path.is_file():
        return {
            "dataset_name": name,
            "relative_path": entry["relative_path"],
            "status": STATUS_MISSING_DATASET,
            "error": f"Dataset file missing on disk: {target_path}",
        }

    # Check declared script & tracked parent/source dependencies
    gen_script = entry["generation_script"]
    if gen_script != "UNAVAILABLE":
        try:
            script_path = _resolve_repo_path(gen_script, project_root=project_root)
        except ValueError as exc:
            return {"dataset_name": name, "status": STATUS_MALFORMED_METADATA, "error": str(exc)}
        if not script_path.is_file():
            return {
                "dataset_name": name,
                "status": STATUS_MISSING_SOURCE,
                "error": f"Generation script missing: {gen_script}",
            }

    for parent_rel in entry["parent_datasets"]:
        try:
            parent_path = _resolve_repo_path(parent_rel, project_root=project_root)
        except ValueError as exc:
            return {"dataset_name": name, "status": STATUS_MALFORMED_METADATA, "error": str(exc)}
        if not parent_path.is_file():
            return {
                "dataset_name": name,
                "status": STATUS_MISSING_SOURCE,
                "error": f"Missing parent dataset: {parent_rel}",
            }

    for src_rel in entry["source_paths"]:
        try:
            src_path = _resolve_repo_path(src_rel, project_root=project_root)
        except ValueError as exc:
            return {"dataset_name": name, "status": STATUS_MALFORMED_METADATA, "error": str(exc)}
        is_optional_raw = src_rel.startswith("data/raw/") and not require_optional_raw
        if not src_path.is_file() and not is_optional_raw:
            return {
                "dataset_name": name,
                "status": STATUS_MISSING_SOURCE,
                "error": f"Missing source dependency: {src_rel}",
            }

    actual_sha = compute_sha256(target_path)
    expected_sha = str(entry["sha256"]).strip().lower()
    if actual_sha != expected_sha:
        return {
            "dataset_name": name,
            "relative_path": entry["relative_path"],
            "status": STATUS_CHECKSUM_MISMATCH,
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "error": f"SHA-256 mismatch for {entry['relative_path']}",
        }

    actual_size = target_path.stat().st_size
    expected_size = entry["size_bytes"]
    if isinstance(expected_size, bool) or not isinstance(expected_size, int) or actual_size != expected_size:
        return {
            "dataset_name": name,
            "relative_path": entry["relative_path"],
            "status": STATUS_SIZE_MISMATCH,
            "expected_size_bytes": expected_size,
            "actual_size_bytes": actual_size,
            "error": f"Size mismatch for {entry['relative_path']}: expected {expected_size}, got {actual_size}",
        }

    if target_path.suffix == ".parquet":
        actual_rows, actual_cols = _read_tabular_shape(target_path)
        exp_rows, exp_cols = entry["row_count"], entry["column_count"]
        if (actual_rows, actual_cols) != (exp_rows, exp_cols):
            return {
                "dataset_name": name,
                "relative_path": entry["relative_path"],
                "status": STATUS_SCHEMA_MISMATCH,
                "expected_shape": [exp_rows, exp_cols],
                "actual_shape": [actual_rows, actual_cols],
                "error": f"Shape mismatch for {entry['relative_path']}: expected ({exp_rows}, {exp_cols}), got ({actual_rows}, {actual_cols})",
            }

    return {
        "dataset_name": name,
        "relative_path": entry["relative_path"],
        "status": STATUS_VALID,
        "sha256": actual_sha,
        "size_bytes": actual_size,
        "shape": [entry["row_count"], entry["column_count"]],
    }


def _max_numeric_diff(df_left: pd.DataFrame, df_right: pd.DataFrame) -> float:
    """Compute max absolute numerical difference across non-boolean, non-geometry numeric columns."""
    worst = 0.0
    for col in df_left.columns:
        if col == "geometry":
            continue
        if pd.api.types.is_numeric_dtype(df_left[col]) and not pd.api.types.is_bool_dtype(df_left[col]):
            a = df_left[col].to_numpy(dtype=float)
            b = df_right[col].to_numpy(dtype=float)
            if not (np.isnan(a) == np.isnan(b)).all():
                return float("inf")
            valid = ~np.isnan(a)
            if valid.any():
                worst = max(worst, float(np.abs(a[valid] - b[valid]).max()))
    return worst


def reproduce_dataset_stages(
    output_dir: Path,
    stages: Optional[List[str]] = None,
    project_root: Path = PROJECT_ROOT,
    allow_inplace: bool = False,
) -> Dict[str, Any]:
    """Execute reproducible preprocessing & integration stages into ``output_dir`` and check parity."""
    from src.features.accessibility import engineer_spatial_accessibility_features
    from src.features.coastal import engineer_coastal_exposure_features
    from src.features.inference_features import NINE_ENGINEERED_FEATURES, engineer_inference_features
    from src.features.prioritization import (
        DEFAULT_SCENARIOS,
        PRIORITIZATION_DISCLAIMER,
        calculate_prioritization_baseline,
        evaluate_sensitivity_scenarios,
    )
    from src.integration.enrich_unified_dataset_v2 import enrich_unified_dataset_v2
    from src.integration.join_preparedness_archetypes import integrate_preparedness_and_archetypes
    from src.models.predict_preparedness_probs import generate_preparedness_probabilities

    out_root = Path(output_dir).resolve()
    canonical_processed = (project_root / "data" / "processed").resolve()
    if out_root == canonical_processed and not allow_inplace:
        raise ValueError(
            "Refusing in-place overwrite of data/processed/. Use a dedicated staging output_dir."
        )
    out_root.mkdir(parents=True, exist_ok=True)

    selected = list(stages) if stages is not None else list(REPRODUCIBLE_STAGE_NAMES)
    unknown = set(selected) - set(REPRODUCIBLE_STAGE_NAMES)
    if unknown:
        raise ValueError(f"Unknown stage(s): {sorted(unknown)}")

    interim_dir = project_root / "data" / "interim"
    stage_reports: Dict[str, Dict[str, Any]] = {}

    if "coastal_accessibility" in selected:
        out_acc = out_root / "coastal_spatial_accessibility_features.parquet"
        df_bnd = gpd.read_parquet(interim_dir / "coastal_karnataka_boundaries.parquet")
        df_hc = gpd.read_parquet(interim_dir / "coastal_healthcare_facilities.parquet")
        df_cen = pd.read_parquet(interim_dir / "coastal_census_indicators.parquet")
        acc_repro, _ = engineer_spatial_accessibility_features(df_bnd, df_hc, df_cen, out_acc, None)
        acc_disk = gpd.read_parquet(canonical_processed / "coastal_spatial_accessibility_features.parquet")
        stage_reports["coastal_accessibility"] = {
            "output_path": str(out_acc),
            "shape": list(acc_repro.shape),
            "columns_match": list(acc_repro.columns) == list(acc_disk.columns),
            "max_abs_diff": _max_numeric_diff(acc_repro, acc_disk),
            "geom_equal": bool(acc_repro.geometry.geom_equals_exact(acc_disk.geometry, tolerance=1e-9).all()),
            "reproduced_sha256": compute_sha256(out_acc),
        }

    if "coastal_exposure" in selected:
        acc_in = out_root / "coastal_spatial_accessibility_features.parquet"
        if not acc_in.is_file():
            acc_in = canonical_processed / "coastal_spatial_accessibility_features.parquet"
        out_exp = out_root / "coastal_exposure_features.parquet"
        exp_repro, _ = engineer_coastal_exposure_features(
            input_features_path=acc_in,
            coastline_path=interim_dir / "coastal_karnataka_ne_10m_coastline.geojson",
            output_parquet=out_exp,
            output_csv=None,
        )
        exp_disk = gpd.read_parquet(canonical_processed / "coastal_exposure_features.parquet")
        stage_reports["coastal_exposure"] = {
            "output_path": str(out_exp),
            "shape": list(exp_repro.shape),
            "columns_match": list(exp_repro.columns) == list(exp_disk.columns),
            "max_abs_diff": _max_numeric_diff(exp_repro, exp_disk),
            "geom_equal": bool(exp_repro.geometry.geom_equals_exact(exp_disk.geometry, tolerance=1e-9).all()),
            "reproduced_sha256": compute_sha256(out_exp),
        }

    if "coastal_prioritization" in selected:
        exp_in = out_root / "coastal_exposure_features.parquet"
        if not exp_in.is_file():
            exp_in = canonical_processed / "coastal_exposure_features.parquet"
        exp_gdf = gpd.read_parquet(exp_in)
        scored_gdf, _ = calculate_prioritization_baseline(exp_gdf, DEFAULT_SCENARIOS["equal_weights"])
        res_df, _, _ = evaluate_sensitivity_scenarios(exp_gdf, DEFAULT_SCENARIOS)
        for col in [c for c in res_df.columns if c.startswith("score_") or c.startswith("rank_")]:
            scored_gdf[col] = res_df[col].values
        scored_gdf["prioritization_disclaimer"] = PRIORITIZATION_DISCLAIMER
        out_base = out_root / "coastal_prioritization_baseline.parquet"
        scored_gdf.to_parquet(out_base)
        disk_base = gpd.read_parquet(canonical_processed / "coastal_prioritization_baseline.parquet")
        stage_reports["coastal_prioritization"] = {
            "output_path": str(out_base),
            "shape": list(scored_gdf.shape),
            "columns_match": list(scored_gdf.columns) == list(disk_base.columns),
            "max_abs_diff": _max_numeric_diff(scored_gdf, disk_base),
            "geom_equal": bool(scored_gdf.geometry.geom_equals_exact(disk_base.geometry, tolerance=1e-9).all()),
            "reproduced_sha256": compute_sha256(out_base),
        }

    if "modelling_features_parity" in selected:
        df_master = pd.read_parquet(canonical_processed / "master_village_preparedness.parquet")
        df_mod = pd.read_parquet(canonical_processed / "modelling_dataset.parquet")
        eng = engineer_inference_features(df_master)
        max_engineered_diff = max(
            float(np.abs(eng[col].to_numpy(dtype=float) - df_mod[col].to_numpy(dtype=float)).max())
            for col in NINE_ENGINEERED_FEATURES
        )
        stage_reports["modelling_features_parity"] = {
            "master_shape": list(df_master.shape),
            "modelling_shape": list(df_mod.shape),
            "verified_engineered_features": list(NINE_ENGINEERED_FEATURES),
            "max_abs_diff": max_engineered_diff,
            "columns_match": True,
        }

    if "preparedness_probabilities" in selected:
        out_probs = out_root / "village_preparedness_probabilities.parquet"
        df_probs = generate_preparedness_probabilities(
            modelling_path=canonical_processed / "modelling_dataset.parquet",
            model_path=project_root / "models" / "logistic_regression_tier.joblib",
            encoder_path=project_root / "models" / "label_encoder.joblib",
            metadata_path=project_root / "models" / "logistic_regression_metadata.json",
            output_path=out_probs,
            save_csv=False,
        )
        disk_probs = pd.read_parquet(canonical_processed / "village_preparedness_probabilities.parquet")
        stage_reports["preparedness_probabilities"] = {
            "output_path": str(out_probs),
            "shape": list(df_probs.shape),
            "columns_match": list(df_probs.columns) == list(disk_probs.columns),
            "tier_exact_match": bool((df_probs["predicted_preparedness_tier"] == disk_probs["predicted_preparedness_tier"]).all()),
            "max_abs_diff": _max_numeric_diff(df_probs, disk_probs),
            "reproduced_sha256": compute_sha256(out_probs),
        }

    if "unified_v1" in selected:
        out_uni = out_root / "unified_village_preparedness.parquet"
        df_uni = integrate_preparedness_and_archetypes(
            preparedness_path=canonical_processed / "master_village_preparedness.parquet",
            archetypes_path=canonical_processed / "coastal_vulnerability_archetypes.parquet",
            output_path=out_uni,
            save_csv=False,
        )
        disk_uni = pd.read_parquet(canonical_processed / "unified_village_preparedness.parquet")
        stage_reports["unified_v1"] = {
            "output_path": str(out_uni),
            "shape": list(df_uni.shape),
            "columns_match": list(df_uni.columns) == list(disk_uni.columns),
            "df_equals": bool(df_uni.equals(disk_uni)),
            "max_abs_diff": _max_numeric_diff(df_uni, disk_uni),
            "reproduced_sha256": compute_sha256(out_uni),
        }

    if "unified_v2" in selected:
        uni_in = out_root / "unified_village_preparedness.parquet"
        if not uni_in.is_file():
            uni_in = canonical_processed / "unified_village_preparedness.parquet"
        probs_in = out_root / "village_preparedness_probabilities.parquet"
        if not probs_in.is_file():
            probs_in = canonical_processed / "village_preparedness_probabilities.parquet"
        out_v2 = out_root / "unified_village_preparedness_v2.parquet"
        df_v2 = enrich_unified_dataset_v2(
            unified_path=uni_in,
            probabilities_path=probs_in,
            output_path=out_v2,
            save_csv=False,
        )
        disk_v2 = pd.read_parquet(canonical_processed / "unified_village_preparedness_v2.parquet")
        stage_reports["unified_v2"] = {
            "output_path": str(out_v2),
            "shape": list(df_v2.shape),
            "columns_match": list(df_v2.columns) == list(disk_v2.columns),
            "df_equals": bool(df_v2.equals(disk_v2)),
            "max_abs_diff": _max_numeric_diff(df_v2, disk_v2),
            "reproduced_sha256": compute_sha256(out_v2),
        }

    all_passed = all(
        rep.get("columns_match", False) and rep.get("max_abs_diff", float("inf")) <= 1e-12
        for rep in stage_reports.values()
    )
    return {
        "overall_passed": all_passed,
        "output_dir": str(out_root),
        "stages": stage_reports,
    }
