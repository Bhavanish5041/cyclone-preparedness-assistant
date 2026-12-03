# Workstream B2B4B1 — Model Registry Metadata & Artifact Manifest Remediation

**Implementation Stage:** B2B4B1 (Metadata & Artifact Manifest Remediation Only)  
**Baseline Audit:** [B2B4A_dataset_lineage_registry_audit.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2B4A_dataset_lineage_registry_audit.md)  
**Repository Branch / Revision (`HEAD`):** `integration/phase3-monitoring` @ `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6`  

---

## 1. Scope & Objectives

B2B4B1 remediates verified metadata inaccuracies and incomplete artifact manifests inside [models/model_registry.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json) and hardens validation/path handling in [src/models/registry/local_registry.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/registry/local_registry.py), while preserving all existing model binaries, versions, datasets, inference behavior, and downstream compatibility.

Out-of-scope items deferred to later stages (not implemented here): dataset pipeline reconstruction / DVC integration (`B2B4B2`), runtime W&B loader SHA-256 enforcement changes, quality-gate runner changes, or live Ollama daemon digest probing.

---

## 2. Changed Files Summary

| File | Purpose of Change |
| :--- | :--- |
| [models/model_registry.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json) | Reconciled sample counts, split metadata, `output_schema.type`, portable dataset paths, complete K-Means artifact manifest, accurate `source_dataset`, file byte sizes, and reconciled K-Means evaluation metrics against `kmeans_metadata.json` and on-disk files. |
| [src/models/registry/local_registry.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/registry/local_registry.py) | Added `resolve_artifact_path` & `normalize_repo_path` helpers; enforced `size_bytes` validation alongside SHA-256; added explicit `"MALFORMED_METADATA"` detection for invalid manifests/entries and top-level `_load()` structure validation; added optional `include_all_versions` flag to `validate_artifacts`; normalized in-repo candidate paths inside `register_candidate`. |
| [tests/test_local_model_registry.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_local_model_registry.py) | Added 6 automated regression tests covering classifier provenance/split/non-calibrated contract, K-Means manifest & metric parity, multi-version checksum/size consistency, path resolution/normalization, missing artifacts & malformed metadata handling, and existing model loading compatibility. |
| [B2B4B1_registry_metadata_remediation.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2B4B1_registry_metadata_remediation.md) | This implementation report documenting before/after findings, verification evidence, and remaining limitations. |

---

## 3. Before / After Findings

### 3.1 `village-preparedness-classifier` (`v1.0.0` & `v1.1.0-candidate`)

| Field / Attribute | Before B2B4B1 | After B2B4B1 | Supporting Evidence |
| :--- | :--- | :--- | :--- |
| `v1.0.0` `provenance.samples_total` | `1410` | `1879` | [modelling_dataset.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet) (`1879 x 33`) & [logistic_regression_metadata.json#L10](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json#L10) |
| `v1.0.0` `provenance.split_ratio` & split counts | `"80/10/10 train/val/test"` (no counts) | `"70/15/15 train/val/test"`, `train_samples: 1315`, `val_samples: 282`, `test_samples: 282`, `split_strategy: "Stratified train_test_split (split_70_15_15, random_state=42)"` | [logistic_regression_metadata.json#L58-L68](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json#L58-L68) & canonical `make_70_15_15_splits` |
| `v1.0.0` `output_schema.type` | `"calibrated_probabilities"` | `"surrogate_tier_probabilities"` | Aligns with `v1.1.0-candidate` and [configs/model_quality_gates.json#L24](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json#L24) (no calibration evaluation performed) |
| `v1.1.0-candidate` `provenance.training_dataset` | `"/home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet"` | `"data/processed/modelling_dataset.parquet"` (+ `samples_total: 1879`, `split_ratio: "70/15/15 train/val/test"`) | Portable repo-relative path; normalized automatically in `LocalModelRegistry.register_candidate()` |
| Classifier artifact hashes & binaries | 3 artifacts (`v1.0.0`) + 3 artifacts (`v1.1.0-candidate`) | **Unchanged** — all `.joblib`, encoder, and metadata JSON bytes & SHA-256 preserved | Verified via `sha256sum` & `validate_artifacts(include_all_versions=True)` |

### 3.2 `coastal-vulnerability-kmeans` (`v1.0.0`)

| Field / Attribute | Before B2B4B1 | After B2B4B1 | Supporting Evidence |
| :--- | :--- | :--- | :--- |
| `artifact_files` | Listed only `data/processed/coastal_vulnerability_archetypes.parquet` | Lists all 4 artifacts: `models/kmeans_k4_model.joblib` (`3343` B, `9926203b...`), `models/kmeans_scaler.joblib` (`679` B, `9294ad57...`), `models/kmeans_metadata.json` (`1379` B, `be273896...`), and `data/processed/coastal_vulnerability_archetypes.parquet` (`1076485` B, `4a522f95...`) | Disk files + [coastal-vulnerability-kmeans_v1.0.0_baseline.json#L11-L16](file:///home/bhavanish/cyclone-preparedness-assistant/models/baselines/coastal-vulnerability-kmeans_v1.0.0_baseline.json#L11-L16) |
| `coastal_vulnerability_archetypes.parquet` `size_bytes` | `105822` B | `1076485` B | Actual file size on disk (`os.stat().st_size`) |
| `provenance.source_dataset` | `"data/processed/master_village_preparedness.parquet"` | `"data/processed/coastal_prioritization_baseline.parquet"` | [train_and_register.py#L31](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/train_and_register.py#L31) & [clustering.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/clustering.py) (`622` DK+Udupi units) |
| `evaluation_metrics` | `silhouette_score: 0.3812`, `inertia: 1184.2`, `study_units_covered: 622` | `silhouette_score: 0.3348`, `davies_bouldin: 1.1771`, `calinski_harabasz: 298.59`, `inertia: 1015.7314342331124`, `cluster_balance_ratio: 0.3293`, `study_units_covered: 622` | [kmeans_metadata.json#L16-L22](file:///home/bhavanish/cyclone-preparedness-assistant/models/kmeans_metadata.json#L16-L22) & live metric verification |
| `input_schema.features_reference` & `runtime_requirements.dependencies` | No `features_reference`; omitted `scikit-learn`/`joblib` | Added `"features_reference": "models/kmeans_metadata.json"` and `scikit-learn>=1.5.0`, `joblib>=1.3.0` | Reflects serialized sklearn K-Means + StandardScaler artifacts |

### 3.3 Registry Validation & Compatibility Enforcement ([src/models/registry/local_registry.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/registry/local_registry.py))

| Capability | Before B2B4B1 | After B2B4B1 |
| :--- | :--- | :--- |
| File size verification | `size_bytes` in `artifact_files` ignored | Verified whenever `size_bytes` is specified; returns `SIZE_MISMATCH` on discrepancy and `MALFORMED_METADATA` for non-integer/negative values |
| Path resolution & normalization | Duplicated inline; `register_candidate` left `provenance` dataset paths absolute | Centralized `resolve_artifact_path` & `normalize_repo_path`; validates non-empty strings; normalizes `artifact_files[].path`, `input_schema.features_reference`, and `provenance.{training_dataset,source_dataset}` |
| Malformed metadata handling | `Path(None)` raised `TypeError`; missing `artifact_files` or invalid top-level types failed ungracefully | `_load()` enforces dict + `"models"` dict; `_validate_single_artifact_entry()` & `validate_artifacts()` return explicit `MALFORMED_METADATA` records |
| Multi-version checks & consumer compatibility | Single active version check only | Default signature remains backward compatible; added `include_all_versions: bool = False` option |

---

## 4. Verification Results

- **CLI Artifact Validation (`./.venv/bin/python scripts/model_registry_cli.py validate`):** `8/8` active artifacts `VALID` across `village-preparedness-classifier:v1.0.0` (3 files), `coastal-vulnerability-kmeans:v1.0.0` (4 files), and `qwen-orchestration-llm:0.5b-instruct` (Ollama tag `qwen2.5:0.5b-instruct`).
- **Focused & Broader Pytest Suites (`./.venv/bin/pytest ...` across 18 test files):** **`277 passed`** in `44.46s` (`tests/test_local_model_registry.py`, `tests/test_model_integrity_and_safeguards.py`, `tests/test_baseline_reference.py`, `tests/test_mlops_dashboard_api.py`, `tests/test_model_quality.py`, `tests/test_model_quality_gates.py`, `tests/test_model_quality_monitoring.py`, `tests/test_model_reproduction.py`, `tests/test_model_inference_suite.py`, `tests/test_api_model_inference.py`, `tests/test_api_v2_inference_and_lifecycle.py`, `tests/test_route_inventory.py`, `tests/test_new_api.py`, `tests/test_prometheus_observability.py`, `tests/test_render_deployment.py`, `tests/test_wandb_model_registry.py`, `tests/test_phase3_retraining_and_challenger.py`, `tests/test_slm_mlops_api.py`).

---

## 5. Remaining Limitations & Out-of-Scope Items (For Subsequent Stages)

1. **Historical Missing Provenance Preserved as Unavailable:** Neither `village-preparedness-classifier:v1.0.0`, `v1.1.0-candidate`, `coastal-vulnerability-kmeans:v1.0.0`, nor `qwen-orchestration-llm:0.5b-instruct` records historical `git_commit_sha` or locked training-time `dataset_sha256` inside `model_registry.json` because those were not captured at original training time. No retrospective Git SHAs or dates were invented.
2. **Pre-existing Sibling Metadata Files Untouched to Preserve Baseline Hashes:** `models/logistic_regression_metadata.json` (`9d331ac7...`, line 9 references external `/home/bhavanish/cyclone-preparedness/...`), `models/baselines/village-preparedness-classifier_v1.0.0_baseline.json` (which archives the pre-B2B4B1 discrepancy warning checked by `tests/test_baseline_reference.py#L264`), `models/render_artifact/feature_schema.json#L74`, and `api/routers/models.py#L34` were intentionally preserved so existing SHA-256 baseline assertions and inference API strings remain undisturbed.
3. **W&B Loader, QualityGateRunner, Ollama Runtime Probing, & Pipeline DVC (`B2B4B2`+):** Runtime W&B cache loading in `load_registered_model.py`, SHA-256 integration inside `QualityGateRunner`, live Ollama `/api/tags` digest verification, registration of `models/cyclonelm/v0.8/intent/logistic_intent_model.joblib`, and dataset lineage / DVC remain deferred to future approved stages.
