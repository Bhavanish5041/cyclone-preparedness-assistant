# Workstream B2B4B3 — Dataset Provenance & Reproducibility Report

**Implementation Stage:** B2B4B3 (Bounded Dataset Provenance & Reproducibility)  
**Prerequisite Reports:**
- [B2B4A_dataset_lineage_registry_audit.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2B4A_dataset_lineage_registry_audit.md)
- [B2B4B1_registry_metadata_remediation.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2B4B1_registry_metadata_remediation.md)
- [B2B4B2_checksum_enforcement_report.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2B4B2_checksum_enforcement_report.md)

**Repository Branch / Revision (`HEAD`):** `integration/phase3-monitoring` @ `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6`  

---

## 1. Deliverables & Changed Files

| Artifact | Purpose |
| :--- | :--- |
| [data/dataset_provenance.json](file:///home/bhavanish/cyclone-preparedness-assistant/data/dataset_provenance.json) | Consistent JSON provenance manifest covering `14` interim & processed datasets (`relative_path`, `sha256`, `size_bytes`, `(row_count, column_count)`, `parent_datasets`, `source_paths`, `generation_script`, `git_commit_sha`, `reproducibility_status`, `lineage_verification`, and explicit `"UNAVAILABLE"` markers where historical metadata was never captured). |
| [src/data/lineage.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/data/lineage.py) | Non-destructive manifest validator (`verify_dataset_provenance_manifest`) and isolated deterministic pipeline runner (`reproduce_dataset_stages`) supporting safe verification into a staging directory without overwriting live data or retraining models. |
| [scripts/reproduce_processed_datasets.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/reproduce_processed_datasets.py) | Single CLI entry point (`--verify-manifest`, `--reproduce`, `--output-dir`, `--stages`) to verify dataset integrity and reproduce supported preprocessing/integration stages cleanly. |
| [tests/test_dataset_provenance.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_dataset_provenance.py) | Automated tests for manifest schema & `"UNAVAILABLE"` markers, checksum/size/shape integrity, missing source/parent/script detection, isolated stage reproducibility, self-determinism, and in-place overwrite protection. |
| [B2B4B3_dataset_provenance_report.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2B4B3_dataset_provenance_report.md) | This dataset lineage, reproducibility, and versioning decision report. |

---

## 2. Dataset Lineage Inspection (Verified vs Partial vs Unavailable)

### 2.1 Four Core Modeling & Inference Datasets

| Dataset | Verified Shape & SHA-256 | Parents / Sources | Transformation Script | Commit History (This Repo) | Lineage Classification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `data/processed/master_village_preparedness.parquet` | `(1879, 49)`<br>`d1b0631bb7bdfec3dc33e3186261a1916dc101bdbd68a7e4ae21774864f11bee` | External sibling repo (`cyclone-preparedness`); exact upstream raw inputs & AHP build scripts not present here. | **UNAVAILABLE** in this repo | Imported into Git LFS in `ed14909d` (`2026-11-09T18:53:15+05:30`) | **Unavailable Historical Upstream Lineage** |
| `data/processed/modelling_dataset.parquet` | `(1879, 33)`<br>`aeb50f941e2f5a944eec9269df9a01685e4f885bdbd6ba72f97f575b6e06fa69` | Parent: `master_village_preparedness.parquet` (`24` shared cols, `25` AHP/meta cols dropped, `+9` engineered cols). | [src/features/inference_features.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/features/inference_features.py) reproduces all `9` engineered cols (`max_abs_diff = 1.776e-15`); original upstream `01_EDA.ipynb` export ran outside repo. | Imported into Git LFS in `ed14909d` (`2026-11-09T18:53:15+05:30`) | **Partially Verified / Partially Reproducible** |
| `data/processed/coastal_prioritization_baseline.parquet` | `(622, 75)`<br>`95ee5d8c53b270b3750f4209a13c0d749a999f3dd2121b0350164d21162af373` | Parent: `coastal_exposure_features.parquet` <- `coastal_spatial_accessibility_features.parquet` <- `data/interim/{boundaries, healthcare, census, coastal_coastline}`. | [scripts/evaluate_prioritization_baseline.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/evaluate_prioritization_baseline.py) + [src/features/prioritization.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/features/prioritization.py) (reproduces `0.0` numeric diff & exact geometry). | `f2365512` (`2026-10-23T09:41:10+05:30`) | **Verified In-Repo Lineage** |
| `data/processed/unified_village_preparedness_v2.parquet` | `(1879, 63)`<br>`ec8a734052847031c42bc792084dbd72e56148f3174ff3301b6dbb9cc27f1815` | Parents: `unified_village_preparedness.parquet` + `village_preparedness_probabilities.parquet` (`1:1` left join on `shrid2 == area_id`). | [src/integration/enrich_unified_dataset_v2.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/integration/enrich_unified_dataset_v2.py) (`df.equals == True`, byte-identical across consecutive runs). | `6d193014` (`2026-11-07T20:13:09+05:30`) | **Verified In-Repo Lineage** |

### 2.2 Complete Transformation Graph (`data/dataset_provenance.json`, 14 Datasets)

- **Raw-to-Interim (Coastal Study Area — DK & Udupi, `622` units):**
  - `src/data/census.py` (`DH_2011_DCHB_{Village,Town}_Release_2900.xlsx`) -> `coastal_census_indicators.parquet` (`625 x 36`).
  - `src/data/healthcare.py` (`geocode_health_centre.csv`) -> `coastal_healthcare_facilities.parquet` (`911 x 24`).
  - `scripts/run_eda_and_subset.py` / `src/geo/boundaries.py` (`shrid2_open.shp` + `coastal_census_indicators.parquet`) -> `coastal_karnataka_boundaries.parquet` (`622 x 12`).
  - `data/interim/ne_10m_coastline.geojson` (`10,110,735` B, `6f75ae0e...`) has **no raw download script** in this repo (`not_reproducible`), while `src/features/coastal.py` derives `coastal_karnataka_ne_10m_coastline.geojson` (`2,901` B) cleanly from it.
- **Tracked-Interim-to-Serving Pipeline:**
  - `scripts/run_accessibility.py` -> `coastal_spatial_accessibility_features.parquet` (`622 x 48`)
  - `scripts/engineer_coastal_features.py` -> `coastal_exposure_features.parquet` (`622 x 53`)
  - `scripts/evaluate_prioritization_baseline.py` -> `coastal_prioritization_baseline.parquet` (`622 x 75`)
  - `scripts/run_clustering_experiments.py` -> `coastal_vulnerability_archetypes.parquet` (`622 x 79`)
  - `src/models/predict_preparedness_probs.py` (using frozen `models/logistic_regression_tier.joblib`) -> `village_preparedness_probabilities.parquet` (`1879 x 9`)
  - `src/integration/join_preparedness_archetypes.py` (`master_village_preparedness.parquet` + `coastal_vulnerability_archetypes.parquet`) -> `unified_village_preparedness.parquet` (`1879 x 57`)
  - `src/integration/enrich_unified_dataset_v2.py` -> `unified_village_preparedness_v2.parquet` (`1879 x 63`)

---

## 3. Reproducibility & Parity Measurements

Running `./.venv/bin/python scripts/reproduce_processed_datasets.py --verify-manifest --reproduce` executed all `7` deterministic downstream/feature stages into an isolated temporary directory without altering any repository datasets or model binaries:

| Stage | Output Shape | Columns Exact Match | Geometry / Tier Parity | Max Numerical Diff vs Disk | Double-Run Self-Determinism |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `coastal_accessibility` | `[622, 48]` | True | `geom_equal = True` | `0.0` | Deterministic |
| `coastal_exposure` | `[622, 53]` | True | `geom_equal = True` | `0.0` | Deterministic |
| `coastal_prioritization` | `[622, 75]` | True | `geom_equal = True` | `0.0` | Deterministic |
| `modelling_features_parity` | `[1879, 33]` | True (`9` engineered cols) | N/A | `1.7763568e-15` (IEEE-754 float64) | Deterministic |
| `preparedness_probabilities` | `[1879, 9]` | True | `tier_exact_match = True` | `0.0` | Byte-identical (`7b35d8c3...`) |
| `unified_v1` | `[1879, 57]` | True | `df_equals = True` | `0.0` | Byte-identical (`3d59a6b0...`) |
| `unified_v2` | `[1879, 63]` | True | `df_equals = True` | `0.0` | Byte-identical (`04c366d0...`) |

**Key Observation on Parquet Container Bytes:** Reproduced data tables (`df.equals`, `geom_equal`, `max_abs_diff = 0.0`) match the committed `data/processed/*.parquet` files identically, and consecutive runs in the pinned `.venv` runtime (`pandas==3.0.6`, `pyarrow==26.0.0`, `geopandas==1.2.0`) produce byte-identical SHA-256 digests (`04c366d0...` for `unified_village_preparedness_v2.parquet`). Byte-level SHA-256 differences against the November/October LFS blobs (`ec8a7340...`, `95ee5d8c...`) reflect Parquet writer metadata differences from earlier library builds rather than content divergence.

### Explicitly Unavailable Historical Metadata (Never Fabricated)

1. Original runtime build timestamps (`generation_timestamp_utc`) for the Oct/Nov commits (`UNAVAILABLE`; only Git commit timestamps are recorded separately).
2. Original build-time Python/PyArrow versions (`dependency_versions.original_build_env = "UNAVAILABLE"`).
3. Upstream `master_village_preparedness.parquet` AHP weighting script and upstream commit SHA (`UNAVAILABLE_UPSTREAM`, imported from sibling `cyclone-preparedness` repo).
4. `data/interim/ne_10m_coastline.geojson` acquisition script/URL (`UNAVAILABLE`) and gitignored `data/raw/` (`18` files present locally, `2` historical files in `reports/data_manifest.json` absent locally).

---

## 4. Data Versioning Decision: Git LFS vs DVC

**Recommendation: Keep Git LFS + [data/dataset_provenance.json](file:///home/bhavanish/cyclone-preparedness-assistant/data/dataset_provenance.json) + [src/data/lineage.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/data/lineage.py). Do NOT introduce DVC at this stage.**

| Evaluation Criterion | Git LFS + Lightweight Manifest (`Recommended`) | Adding DVC (`Not Justified`) |
| :--- | :--- | :--- |
| **Scale of Tracked Data** | Total `data/interim/*.parquet` + `data/processed/*.parquet` is `~6.1 MB` across `12` Parquet files; `.parquet` updates are infrequent baseline snapshots. | DVC shines for multi-GB evolving training sets, external cloud buckets (S3/GCS), and distributed hyperparameter sweeps across teams. |
| **Operational Complexity** | Zero extra daemons, zero separate S3/GCS remote credentials in CI/Render/Docker, works natively with `git clone` / `git lfs pull`, plus CI can enforce `python scripts/reproduce_processed_datasets.py --verify-manifest` in `<2s`. | Adds `.dvc/` state, `dvc.yaml`, `dvc.lock`, separate remote credential provisioning, and developer workflow coupling for minimal benefit on static Census 2011 baselines. |
| **When to Reconsider DVC** | Keep clean threshold triggers: only adopt DVC if (a) multi-100 MB raw/satellite rasters or live cyclone time-series feeds need shared CI remote storage (`data/raw/` portability), or (b) automated frequent dataset retraining pipelines require DAG caching across remote workers. | Deferred until multi-hundred-MB remote artifact storage is needed. |

*(Optional low-cost hygiene noted for a future cleanup: `data/interim/ne_10m_coastline.geojson` (`10.1 MB`) and companion `.csv` exports are currently plain-Git rather than LFS, which is working fine without adding DVC.)*

---

## 5. Verification Results

- **Provenance Manifest & Isolated Reproducibility CLI (`./.venv/bin/python scripts/reproduce_processed_datasets.py --verify-manifest --reproduce`):** Passed (`overall_valid=True`, `14/14` datasets `VALID`; `overall_passed=True` across all `7` reproducible stages).
- **Automated Pytest Suite (`./.venv/bin/pytest ...` across 12 test files):** **`105 passed`** in `16.88s` (`tests/test_dataset_provenance.py`, `tests/test_integration_integrity.py`, `tests/test_local_model_registry.py`, `tests/test_model_reproduction.py`, `tests/test_baseline_reference.py`, `tests/test_data_consistency_phase4_4_1.py`, `tests/test_inventory.py`, `tests/test_coastal.py`, `tests/test_prioritization.py`, `tests/test_clustering.py`, `tests/test_census.py`, `tests/test_healthcare.py`).
