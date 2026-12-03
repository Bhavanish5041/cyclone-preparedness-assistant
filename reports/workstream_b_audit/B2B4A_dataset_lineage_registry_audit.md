# Workstream B2B4A — Dataset Lineage & Model Registry Integrity Audit

**Audit Type:** Strictly Read-Only Audit  
**Baseline Reference:** [B2A_governance_fairness_audit.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/B2A_governance_fairness_audit.md)  
**Target Repository Revision (`HEAD`):** `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6` (`integration/phase3-monitoring`)  
**Scope:** Raw, interim, processed, benchmark, and domain datasets; Git LFS and DVC configuration; `models/model_registry.json`, serialized model artifacts, candidate artifacts, staged/W&B artifacts, baseline manifests, quality gates, and runtime artifact-loading controls.

---

## 1. Executive Summary

Every finding from Workstream B2A was independently re-verified against files on disk, Git/LFS history, and live read-only Python parity checks against the `.venv` runtime (`scikit-learn 1.9.1`, `Python 3.14.4`). No datasets, manifests, model artifacts, registry entries, containers, or Docker volumes were modified during this audit.

### Audit Scorecard

| Audit Pillar | Rating | Summary of Verified Evidence |
| :--- | :--- | :--- |
| **Raw Data Inventory & Manifest Reconciliation** | **GAP** | [reports/data_manifest.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/data_manifest.json#L2-L7) lists `20` files (`1,295.19 MB`) under `data/raw/`, but only `18` exist on disk; 1 duplicate CSV (`geocode_health_centre (1).csv`) and 1 zero-byte PDF (`REPORT-8-OF-2025---ENGLISH-0694389fd547e10.69426873.pdf`) are absent. `data/raw/` is `.gitignore`d ([.gitignore#L25](file:///home/bhavanish/cyclone-preparedness-assistant/.gitignore#L25)). |
| **Processed Upstream Dataset Lineage (`master` & `modelling`)** | **PARTIAL** | [master_village_preparedness.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/master_village_preparedness.parquet) (`1879 x 49`) and [modelling_dataset.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet) (`1879 x 33`) were committed directly via Git LFS in commit `ed14909` without raw-to-master build code in this repository; `24` shared columns and `9` engineered columns match [inference_features.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/features/inference_features.py) within float64 precision (`<= 1.78e-15`). |
| **Coastal Track & Downstream Integration Lineage (`v2`)** | **PASS** | Coastal interim/processed Parquets (`622` units), [village_preparedness_probabilities.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/village_preparedness_probabilities.parquet), [unified_village_preparedness.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/unified_village_preparedness.parquet), and [unified_village_preparedness_v2.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/unified_village_preparedness_v2.parquet) (`1879 x 63`) have explicit creation modules in `src/data/`, `src/features/`, `src/integration/`, and `src/models/`. |
| **Git LFS & DVC Governance** | **PARTIAL** | Git LFS tracks all `12` `.parquet` files in `data/interim/` and `data/processed/` ([.gitattributes#L2-L3](file:///home/bhavanish/cyclone-preparedness-assistant/.gitattributes#L2-L3)). DVC is **not configured** (`dvc.yaml`, `dvc.lock`, `.dvc` absent). Companion `.csv`, `.geojson`, `*.joblib`, `data/benchmarks/*`, and `data/cyclonelm/*` files live in plain Git. |
| **Model Registry Consistency (`model_registry.json`)** | **GAP** | All 5 B2A registry discrepancies remain: Classifier `v1.0.0` claims `samples_total: 1410` and `"80/10/10"` vs actual `1,879` and `70/15/15`; Classifier `v1.0.0` metadata/path points to external repo `/home/bhavanish/cyclone-preparedness/...`; Classifier `v1.1.0-candidate` uses an absolute workstation path; K-Means `v1.0.0` omits 3 serialized artifacts, misstates Parquet byte size (`105,822` vs `1,076,485`), misstates `source_dataset`, and reports `silhouette_score: 0.3812` / `inertia: 1184.2` vs `0.3348` / `1015.7314` in [kmeans_metadata.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/kmeans_metadata.json#L16-L22). |
| **Model Binary & Split Reproducibility** | **PASS** | Canonical stratified 70/15/15 splits (`1315/282/282`, `random_state=42`) match [logistic_regression_metadata.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json) (`SPLIT_PARITY: True`), and live model evaluations match stored metadata for Classifier `v1.0.0`, Classifier `v1.1.0-candidate`, and K-Means `v1.0.0` (`labels_exact_match: True`). |
| **Artifact Integrity Enforcement & Immutability** | **GAP** | `LocalModelRegistry.validate_artifacts()` ignores `size_bytes`, skips non-active candidate versions by default, and returns unconditional `"VALID"` for `qwen-orchestration-llm`; `QualityGateRunner` does not verify SHA-256 hashes; `load_registered_model.py` skips registry SHA-256 verification on W&B-cached variants unless matching `(DEFAULT_MODEL_DIR or version_label in ("v1.0.0", "local-production"))`; `register_candidate()` allows silent overwriting of existing non-production versions. |
| **Training & Evaluation Provenance (Git SHA & Env Pins)** | **GAP** | No registered model in `model_registry.json` records `git_commit_sha`, `dataset_sha256`, or locked training environment SHA/manifest. Baseline JSONs in `models/baselines/` record dataset SHA-256s for Phase 3 monitoring only. |

---

## 2. Dataset Inventory & Lineage

### 2.1 Raw Datasets (`data/raw/`) — Ignored by Git

Per [.gitignore#L25](file:///home/bhavanish/cyclone-preparedness-assistant/.gitignore#L25), `data/raw/` is excluded from Git (`git ls-files data/raw` returns empty). Inventory metadata is tracked in [reports/data_manifest.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/data_manifest.json) (generated `2026-10-22T16:15:39.650605` by [src/data/inventory.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/data/inventory.py)).

| Relative Path (`data/raw/...`) | Disk Status | Bytes | SHA-256 | Source Organization / Purpose (per `provenance.py` & `data_manifest.json`) |
| :--- | :--- | ---: | :--- | :--- |
| `70578d25-7ede-426c-8e8e-5c679274a55a.kml` | **PASS** (Matches manifest) | 3,470,021 | `0221e12654777f84f6035ceb3560980995e80d82e4be523bfb355a034db9a747` | KGIS / KSRSAC telemetric rain gauge stations (`5,929` points, EPSG:4326) |
| `7bfe0453-27a3-4013-a09d-3f56e2d3ab15.kml` | **PASS** (Matches manifest) | 15,447 | `6f586eac78cb9d818c25ba76799208581e637dceee531fc6ec024b116262dcad` | KGIS / KSRSAC weather/telemetry KML point layer |
| `DH_2011_2921-Dakshina_Kannada.zip` | **PASS** (Matches manifest) | 733,948 | `81771c886068eadf33d70cc195d1e1f01745828510950a964ff12670493c3427` | Census 2011 / DataMeet Dakshina Kannada boundary archive |
| `DH_2011_2921_PART_A_DCHB_DAKSHINA_KANNADA.pdf` | **PASS** (Matches manifest) | 10,694,863 | `75fd09b9a30c3bceb9bccf7a063626f92346d18e884f2958a64aafc69cc20cb4` | Census 2011 District Census Handbook Part A PDF |
| `DH_2011_DCHB_Town_Release_2900.xlsx` | **PASS** (Matches manifest) | 1,206,770 | `0febe14dbb5c85d351535b4af87ea12a8a9aa2b1c1523549f8677a02f3e23ea4` | Census 2011 Karnataka DCHB Town release (used by `src/data/census.py`) |
| `DH_2011_DCHB_Village_Release_2900.xlsx` | **PASS** (Matches manifest) | 58,167,463 | `ac2ce0cb45f208e3d582e538340f73850e26c0494ef2e66184c8ea936d506671` | Census 2011 Karnataka DCHB Village release (used by `src/data/census.py`) |
| `Hospital_with_discipline_jul_15.csv` | **PASS** (Matches manifest) | 459,943 | `d338b0d0cfd395ced6137b5b197a728e5a82b25467695ebc7f3f3389864d1652` | Karnataka hospital registry CSV |
| `IntegratedCoastalVulnerabilityAssessment.pdf` | **PASS** (Matches manifest) | 1,074,355 | `e7443f95397671cea121733f200bbbdbac70ec13c2bbb7242ee6db52d9909900` | INCOIS / coastal vulnerability reference document |
| `PCA_CDB_2915_F_Census.xls` | **PASS** (Matches manifest) | 218,112 | `3da950032d6c8daee5a8d313b783a40c5ffbb0e7e14896552e46b726fe995c15` | Census 2011 Primary Census Abstract CD Block XLS |
| `geocode_health_centre.csv` | **PASS** (Matches manifest) | 20,967,450 | `390782219070604556d1daa7ed5925fe4136b1f0e425fceb91a950893e5ae78a` | National geocoded health centres CSV (used by `src/data/healthcare.py`) |
| `shrug-shrid-poly-shp.zip` | **PASS** (Matches manifest) | 356,109,517 | `8ab9b3bbad13dd40d99726eabafb499519f7b54046fbfdb1f30ef65785ce2f0b` | SHRUG v2 (`shrid2`) India village/town polygon shapefile ZIP |
| `shrug/shrug-shrid-poly-shp/README.md` | **PASS** (Matches manifest) | 1,114 | `b2a461eabd02847659f6fe6e7d227ca9216e1cae0d96927507dea5e72138fc3d` | SHRUG extracted shapefile documentation |
| `shrug/shrug-shrid-poly-shp/open_poly.bib` | **PASS** (Matches manifest) | 378 | `f92e4d3ce9f56fcf92e342d801fac66d46470acdce873c15f2c9d0b72032c722` | SHRUG BibTeX citation |
| `shrug/shrug-shrid-poly-shp/shrid2_open.cpg` | **PASS** (Matches manifest) | 10 | `09fc313075748ce8ead962229ed89c919d5a9ff71974ee725a0b48bb87d975a2` | SHRUG DBF character encoding |
| `shrug/shrug-shrid-poly-shp/shrid2_open.dbf` | **PASS** (Matches manifest) | 234,007,392 | `8746c72bca164dcad4adfccc03123d3e75ddf4c947c996a3cfa7ed1dd909df60` | SHRUG attribute table |
| `shrug/shrug-shrid-poly-shp/shrid2_open.prj` | **PASS** (Matches manifest) | 145 | `a02a27b1d1982c8516d83398e85a3c8b1aef1713c13ef4d84d7bde17430c07c4` | SHRUG CRS projection definition |
| `shrug/shrug-shrid-poly-shp/shrid2_open.shp` | **PASS** (Matches manifest) | 645,247,180 | `39ae25222aa6b68d3bdf9cd0b7594b5331e916772be3dbcaba7b56d04c09e65e` | SHRUG geometry polygons |
| `shrug/shrug-shrid-poly-shp/shrid2_open.shx` | **PASS** (Matches manifest) | 4,763,604 | `7a87fbccf7c1879801fb1d4aa63133b38bf2d0e3f1a566fc374260c9041ec3fb` | SHRUG spatial index |
| `geocode_health_centre (1).csv` | **GAP** (Missing on disk) | *20,967,450 (manifest)* | `390782219070604556d1daa7ed5925fe4136b1f0e425fceb91a950893e5ae78a` | Listed in manifest duplicate group; deleted or never synced to disk |
| `REPORT-8-OF-2025---ENGLISH-0694389fd547e10.69426873.pdf` | **GAP** (Missing on disk) | *0 (manifest)* | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | Empty (`0`-byte) file recorded in manifest; absent on disk |

**Manifest Count Finding (GAP):** `reports/data_manifest.json` records `20` files (`1,295.19 MB`); `18` files exist on disk (`~1,275.20 MB` / `1,337,143,932` bytes), and `2` manifest records are missing on disk.

---

### 2.2 Interim Datasets (`data/interim/`)

All `7` files under `data/interim/` are tracked in Git (`3` `.parquet` via Git LFS; `2` `.csv` and `2` `.geojson` in ordinary Git).

| File Path | Tracking | Shape | Bytes | SHA-256 | Source / Script |
| :--- | :--- | :---: | ---: | :--- | :--- |
| `data/interim/coastal_census_indicators.parquet` | Git LFS | `(625, 36)` | 68,072 | `b3e3f39062b8dc8333486764f4dd44a39f3175162e4870754980074c5b77cfbd` | `src/data/census.py` from `DH_2011_DCHB_{Town,Village}_Release_2900.xlsx` |
| `data/interim/coastal_census_indicators.csv` | Plain Git | `(625, 36)` | 248,838 | `074a93fbd05b93fc6d6ec5422edf31683734a0bbed6835691840e5656e273096` | Companion CSV export from `src/data/census.py` |
| `data/interim/coastal_healthcare_facilities.parquet` | Git LFS | `(911, 24)` | 84,243 | `46f153a13d3f8aca63ecbd8cf6bed9a6d10f8c7e2e165540b8589c777d195ec8` | `src/data/healthcare.py` from `data/raw/geocode_health_centre.csv` |
| `data/interim/coastal_healthcare_facilities.csv` | Plain Git | `(911, 24)` | 462,675 | `95e877cde8afc026f89e9cdc4148a4e5fd8b946dccea401e1d1bfceeb09864ae` | Companion CSV export from `src/data/healthcare.py` |
| `data/interim/coastal_karnataka_boundaries.parquet` | Git LFS | `(622, 12)` | 882,515 | `0a3b382fa4c539deb4e7ff707e065a76d598e6a72b666a47d20f100b2802a68c` | `scripts/run_eda_and_subset.py` from SHRUG polygons + `coastal_census_indicators.parquet` |
| `data/interim/coastal_karnataka_ne_10m_coastline.geojson` | Plain Git | GeoJSON | 2,901 | `c084386c80e7e71a1e223e3d514c7cfead16068bc2cc752ec7972536f79c5cb4` | `src/features/coastal.py` clipped Natural Earth coastline |
| `data/interim/ne_10m_coastline.geojson` | Plain Git | GeoJSON | 10,110,735 | `6f75ae0e0de157b14946e2255eb1f5486d9a13819032e26d4610852d296788f6` | External Natural Earth `ne_10m_coastline` download (**no copy in `data/raw/`**, committed directly as 10.1 MB plain Git object) |

---

### 2.3 Processed Datasets (`data/processed/`)

All `16` artifact files (`9` Git LFS Parquets + `7` plain-Git CSVs) are tracked in Git (`git ls-files data/processed` returns `16` paths; all `9` Parquets match `git lfs ls-files -l`).

| File Path | Tracking | Shape | Bytes | SHA-256 | Creation Code / Upstream Origin |
| :--- | :--- | :---: | ---: | :--- | :--- |
| `data/processed/coastal_spatial_accessibility_features.parquet` | Git LFS | `(622, 48)` | 971,146 | `059a973ff0c2cc2cf5db187575fb1169bf159f1c2878b438314e41fd1b750170` | `scripts/run_accessibility.py` / `src/features/accessibility.py` |
| `data/processed/coastal_spatial_accessibility_features.csv` | Plain Git | — | 444,442 | `caef5373c5ee6fff6dcd09a88608cf380289929692a3f5b55eed6d0065c38b83` | Companion CSV |
| `data/processed/coastal_exposure_features.parquet` | Git LFS | `(622, 53)` | 980,487 | `a50101967bb4eb71d6ecf4cc778736a78da8598bc46705bc7d0962e58f356c37` | `scripts/engineer_coastal_features.py` / `src/features/coastal.py` |
| `data/processed/coastal_exposure_features.csv` | Plain Git | — | 709,857 | `a1a24c172cb6a9a828c11aaaf87610d9960fd5008c8e81f9ab26701951f09a58` | Companion CSV |
| `data/processed/coastal_prioritization_baseline.parquet` | Git LFS | `(622, 75)` | 1,070,557 | `95ee5d8c53b270b3750f4209a13c0d749a999f3dd2121b0350164d21162af373` | `scripts/evaluate_prioritization_baseline.py` / `src/features/prioritization.py` |
| `data/processed/coastal_prioritization_baseline.csv` | Plain Git | — | 1,064,299 | `eafe2c411e8073d1b52ea3434fdd2a5dac9945a36eba35d24695ec634cb155a0` | Companion CSV |
| `data/processed/coastal_vulnerability_archetypes.parquet` | Git LFS | `(622, 79)` | 1,076,485 | `4a522f955969b333ac75fe534bb16c7ef56962cb9121ea51515322f92de03c5b` | `scripts/run_clustering_experiments.py` / `src/models/clustering.py` (commit `f236551`) |
| `data/processed/coastal_vulnerability_archetypes.csv` | Plain Git | — | 1,372,811 | `37e00cce7e7c2b874d3844ae52ae022c61bcf1cc03f6d9d48b5f11df9a1765fb` | Companion CSV |
| `data/processed/master_village_preparedness.parquet` | Git LFS | `(1879, 49)` | 289,387 | `d1b0631bb7bdfec3dc33e3186261a1916dc101bdbd68a7e4ae21774864f11bee` | Imported from external upstream repo (`cyclone-preparedness`); committed in `ed14909` |
| `data/processed/modelling_dataset.parquet` | Git LFS | `(1879, 33)` | 214,275 | `aeb50f941e2f5a944eec9269df9a01685e4f885bdbd6ba72f97f575b6e06fa69` | Imported from external upstream repo (`01_EDA.ipynb`); committed in `ed14909`; derived deterministically from `master_village_preparedness.parquet` |
| `data/processed/unified_village_preparedness.parquet` | Git LFS | `(1879, 57)` | 320,135 | `7cee545ef76a766d5483e1b9a21c86240d887b56c5f4fe961c48cc2880e8afce` | `src/integration/join_preparedness_archetypes.py` |
| `data/processed/unified_village_preparedness.csv` | Plain Git | — | 1,751,663 | `f08d5c11f4d90960743a8e565887356f2cbfa0a313cee7bc5d4f27c4d43030bd` | Companion CSV |
| `data/processed/village_preparedness_probabilities.parquet` | Git LFS | `(1879, 9)` | 50,010 | `7f33aedfd22301f8b025e28b4c3ee4eceb35c79a636fa795d6e3f8737fe14f1f` | `src/models/predict_preparedness_probs.py` |
| `data/processed/village_preparedness_probabilities.csv` | Plain Git | — | 806,258 | `4fcb885be7256a0adff6779678e0fb50095f331df98865b5570604300176450f` | Companion CSV |
| `data/processed/unified_village_preparedness_v2.parquet` | Git LFS | `(1879, 63)` | 344,683 | `ec8a734052847031c42bc792084dbd72e56148f3174ff3301b6dbb9cc27f1815` | `src/integration/enrich_unified_dataset_v2.py` (commit `6d19301`) |
| `data/processed/unified_village_preparedness_v2.csv` | Plain Git | — | 2,459,951 | `936a75a5b01b41cae519963b92e0aa5ebc695fc0a32c247ec4dabf8e3ab6eb6e` | Companion CSV |

---

### 2.4 Benchmark & CycloneLM Corpora (`data/benchmarks/`, `data/cyclonelm/`)

| Dataset / Directory | Tracking | Count / Bytes | Verified Checksum(s) & Notes |
| :--- | :--- | :--- | :--- |
| `data/benchmarks/slm_benchmark_v1.json` | Plain Git (`git ls-files`: 1) | `7` benchmark groups, `24,409` B | `sha256: 5eab7d1d11323b726a5142495131bdebe1e61ab0e4921946156cc3257e853249`. Used by `scripts/run_slm_evaluation.py`. |
| `data/cyclonelm/` (`v0.1`, `v0.2`, `v0.8/intent`) | Plain Git (`git ls-files`: 38) | `38` files across versions | Metadata files present (`metadata.json` `a96d8af8...`, `v0.1/metadata.json` `a96d8af8...` duplicate, `v0.2/metadata.json` `ded4a471...`, `v0.8/intent/dataset_metadata.json` `ab2aca06...`: 560 train / 208 val + test intent suite). |

---

### 2.5 Deep Dive on Key Processed Datasets & End-to-End Dependency DAG

```
[External repo: cyclone-preparedness]          [Local Data Pipeline (DK + Udupi, 622 units)]
               |                                raw/DH_2011_*.xlsx + raw/geocode_health_centre.csv + raw/shrug/... + ne_10m_coastline.geojson
               v                                       |                                   |
   (No build script in this repo)                      v                                   v
               |                       census.py -> coastal_census_indicators (625x36)   healthcare.py -> coastal_healthcare_facilities (911x24)
               v                                       \                                   /
master_village_preparedness.parquet (1879x49)           +--> run_eda_and_subset.py -> coastal_karnataka_boundaries (622x12)
       |                                                               |
       | (24 shared, 25 dropped,                                       v
       |  +9 engineered via inference_features.py)          coastal.py -> coastal_exposure_features (622x53)
       v                                                               |
modelling_dataset.parquet (1879x33)                                    v
       |                                                    accessibility.py -> coastal_spatial_accessibility_features (622x48)
       +--> train_and_serialize_logistic_model.py                      |
       |       -> models/logistic_regression_tier.joblib + metadata    v
       |                                                    prioritization.py -> coastal_prioritization_baseline (622x75)
       v                                                               |
predict_preparedness_probs.py                                          v
  -> village_preparedness_probabilities.parquet (1879x9)    clustering.py -> coastal_vulnerability_archetypes (622x79) + kmeans_k4_model.joblib
       |                                                               |
       +------------------------> join_preparedness_archetypes.py <----+
                                               |
                                               v
                                  unified_village_preparedness.parquet (1879x57)
                                               |
                                               v
                                   enrich_unified_dataset_v2.py (1:1 join shrid2 == area_id)
                                               |
                                               v
                                  unified_village_preparedness_v2.parquet (1879x63)
```

1. **`master_village_preparedness.parquet` (`1879 x 49`, SHA-256 `d1b0631bb7bdfec3dc33e3186261a1916dc101bdbd68a7e4ae21774864f11bee`):**
   - Covers `1,879` Karnataka units (`Dakshina Kannada`, `Udupi`, and `Uttara Kannada`) with `area_id` (`shrid2` format), census demographics, distances to nearest shelter/HC/PHC/hospital/rain gauge, road/water flags, `cvi_physical`, `cvi_social`, `cvi_integrated`, `vulnerability_tier`, 5 AHP domain scores (`score_medical`, `score_shelters`, `score_infrastructure`, `score_early_warning`, `score_socioeconomic`), `preparedness_score`, `preparedness_tier`, and `tauktae_affected`.
   - **Lineage Gap (NOT VERIFIED / GAP):** Committed directly in `ed14909` (`fix: make CI datasets and model validation reproducible`). No preprocessing or AHP scoring construction script for this `1,879`-row file exists inside `cyclone-preparedness-assistant`; [logistic_regression_metadata.json#L9](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json#L9) confirms an external sibling repository path (`/home/bhavanish/cyclone-preparedness/...`).
2. **`modelling_dataset.parquet` (`1879 x 33`, SHA-256 `aeb50f941e2f5a944eec9269df9a01685e4f885bdbd6ba72f97f575b6e06fa69`):**
   - Drops `25` identifiers/AHP-component columns from `master_village_preparedness.parquet` (`score_medical`, `score_shelters`, etc., preventing direct target formula leakage) and adds `9` engineered features (`log1p_population`, `log1p_pop_density_sqkm`, `log1p_dist_nearest_shelter_km`, `log1p_dist_nearest_hospital_km`, `coastal_risk_score`, `evacuation_sufficiency`, `vulnerability_exposure`, `infra_composite`, `monitoring_coverage`) for `26` predictors + IDs + `preparedness_score` + `preparedness_tier` + `tauktae_affected`.
   - Live verification in this audit ran `engineer_inference_features(df_master)` from [src/features/inference_features.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/features/inference_features.py) and proved all `9` engineered columns match `modelling_dataset.parquet` within float64 precision (`max_abs_diff = 1.776e-15`).
3. **`unified_village_preparedness_v2.parquet` (`1879 x 63`, SHA-256 `ec8a734052847031c42bc792084dbd72e56148f3174ff3301b6dbb9cc27f1815`):**
   - Created by [src/integration/enrich_unified_dataset_v2.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/integration/enrich_unified_dataset_v2.py) via 1:1 left-join on `shrid2 == area_id` between `unified_village_preparedness.parquet` (`1879 x 57`) and `village_preparedness_probabilities.parquet` (`1879 x 9`). Preserves all `1,879` rows, `622` K-Means archetype assignments (`cluster_assignment_status`), and `1,257` unassigned Uttara Kannada units, while adding `predicted_preparedness_tier`, `prob_low`, `prob_medium`, `prob_high`, `prediction_provenance`, and `probability_disclaimer`.
   - **Note:** Only `.joblib` / `.parquet` outputs are persisted; no dataset version ID or input SHA-256 sidecar is written alongside `unified_village_preparedness_v2.parquet`.

---

## 3. Dataset Reproducibility Assessment

Classification rubric:
- **Fully reproducible:** All inputs and scripts tracked in Git/LFS inside this repo; regenerable cleanly from repo contents alone.
- **Reproducible with external dependencies:** Regenerable only if gitignored local `data/raw/` files (or external Ollama/runtime services) are present on the workstation.
- **Partially reproducible:** Downstream derivation from intermediate/processed artifacts works in repo code, but upstream creation script or raw input is missing.
- **Not reproducible:** Originated externally or lacks source data/build pipeline inside this repository.

| Dataset / Stage | Reproducibility Classification | Exact Limiting Dependencies & Missing Links |
| :--- | :--- | :--- |
| `data/interim/coastal_census_indicators.*` & `coastal_healthcare_facilities.*` & `coastal_karnataka_boundaries.parquet` | **Reproducible with external dependencies** | Scripts exist (`src/data/census.py`, `src/data/healthcare.py`, `scripts/run_eda_and_subset.py`), but `data/raw/` (`DH_2011_*.xlsx`, `geocode_health_centre.csv`, `shrug/shrid2_open.shp`) is `.gitignore`d (`~1.28 GB` local dependency). |
| `data/interim/ne_10m_coastline.geojson` | **Not reproducible** | Committed directly (`10.1 MB`); no download/fetch script or copy in `data/raw/`. |
| `data/processed/coastal_exposure_features.*`, `coastal_spatial_accessibility_features.*`, `coastal_prioritization_baseline.*`, `coastal_vulnerability_archetypes.*` | **Fully reproducible** (from tracked `data/interim/`) / **Reproducible with external dependencies** (from `data/raw/`) | Once `data/interim/coastal_karnataka_boundaries.parquet`, `coastal_karnataka_ne_10m_coastline.geojson`, and `coastal_healthcare_facilities.parquet` (all tracked in Git/LFS) exist, `engineer_coastal_features.py`, `run_accessibility.py`, `evaluate_prioritization_baseline.py`, and `run_clustering_experiments.py` regenerate all four outputs deterministically (`random_state=42`, `n_init=20`). Live K-Means verification matched `4a522f95...` labels 100%. |
| `data/processed/master_village_preparedness.parquet` | **Not reproducible** | Upstream AHP scoring and raw-to-master synthesis live in an external workspace (`/home/bhavanish/cyclone-preparedness`); no creation script exists in this repository. |
| `data/processed/modelling_dataset.parquet` | **Partially reproducible** | Downstream `9` engineered columns are **100% reproducible** from `master_village_preparedness.parquet` using `src/features/inference_features.py` (verified `max_abs_diff <= 1.78e-15`), and [train_and_serialize_logistic_model.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/train_and_serialize_logistic_model.py) expects `modelling_dataset.parquet` as input; however, raw-to-master origin is external and the original `01_EDA.ipynb` column-drop manifest lives upstream. |
| `data/processed/village_preparedness_probabilities.*`, `unified_village_preparedness.*`, `unified_village_preparedness_v2.*` | **Fully reproducible** (given `master_village_preparedness.parquet`, `modelling_dataset.parquet`, `coastal_vulnerability_archetypes.parquet`, and `models/logistic_regression_tier.joblib` tracked in Git/LFS) | Scripts [predict_preparedness_probs.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/predict_preparedness_probs.py), [join_preparedness_archetypes.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/integration/join_preparedness_archetypes.py), and [enrich_unified_dataset_v2.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/integration/enrich_unified_dataset_v2.py) are deterministic and self-contained. |
| `data/benchmarks/slm_benchmark_v1.json` & `data/cyclonelm/*` | **Partially reproducible** / **Not verified** | Tracked directly in Git; no raw generator provenance links most synthetic JSONL splits to a deterministic seed/hash manifest in `model_registry.json`. |
| **Python / System Dependency Lock** | **Reproducible with pinned pip dependencies** | [requirements.txt](file:///home/bhavanish/cyclone-preparedness-assistant/requirements.txt#L1-L35) pins exact package versions (`scikit-learn==1.9.1`, `pandas==3.0.6`, `numpy==2.5.4`, `pyarrow==26.0.0`, `evidently==0.7.23`, `wandb==0.31.0`), matching the live `.venv` (`Python 3.14.4`). No `Dockerfile`/system GDAL/PROJL lock or `poetry.lock`/`uv.lock` hash file is present beyond [Dockerfile.api](file:///home/bhavanish/cyclone-preparedness-assistant/Dockerfile.api). |

---

## 4. Git LFS & DVC Assessment

| Mechanism | Status | Evidence & Findings |
| :--- | :--- | :--- |
| **Git LFS Configuration** | **PARTIAL** | [.gitattributes#L1-L7](file:///home/bhavanish/cyclone-preparedness-assistant/.gitattributes#L1-L7) tracks `data/interim/*.parquet` and `data/processed/*.parquet` (`filter=lfs diff=lfs merge=lfs -text`). `git lfs ls-files -l` confirms all `12` Parquet files (`3` interim, `9` processed) are stored in LFS with matching OID SHA-256 digests. |
| **Untracked Binary/Bulk Gaps in Git vs LFS** | **GAP** | Non-Parquet data objects remain in plain Git history: `data/interim/ne_10m_coastline.geojson` (`10.11 MB`), 8 companion CSVs (`~8.16 MB` total), `38` `data/cyclonelm/*` files, `models/cyclonelm/v0.8/intent/logistic_intent_model.joblib`, and serialized `models/*.joblib` files ([.gitignore#L45-L50](file:///home/bhavanish/cyclone-preparedness-assistant/.gitignore#L45-L50)). |
| **DVC (Data Version Control)** | **GAP (Absent)** | `dvc.yaml`, `dvc.lock`, `.dvc/`, `.dvcignore`, and `params.yaml` do **not** exist anywhere in the repository. Pipeline stage DAGs, command invocations, parameter hashes, input dependencies, and output hashes are not enforced by any pipeline runner. |
| **Raw Data Remote Storage** | **GAP** | Because `data/raw/` (`~1.28 GB`) is in `.gitignore` and neither DVC remotes nor LFS track `data/raw/`, raw inputs exist only on the local workstation and cannot be reconstructed from a fresh `git clone`. |
| **Experiment Cache Isolation** | **PASS** | `wandb/` and `.wandb_artifacts_cache/` are `.gitignore`d ([.gitignore#L18-L19](file:///home/bhavanish/cyclone-preparedness-assistant/.gitignore#L18-L19)). |

---

## 5. Registry Consistency Comparison

Every registered model in [models/model_registry.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json) was cross-checked against on-disk artifacts, training metadata JSONs, [models/baselines/](file:///home/bhavanish/cyclone-preparedness-assistant/models/baselines), [configs/model_quality_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json), and live read-only test evaluation.

### 5.1 `village-preparedness-classifier` — `v1.0.0` (Active Production)

| Field / Metric | `model_registry.json` (`#L11-L87`) | Measured / Metadata on Disk | Status |
| :--- | :--- | :--- | :--- |
| `logistic_regression_tier.joblib` SHA-256 & Size | `c7a4a48b...8e67e` (`3,089` B) | `c7a4a48beeb326b328c59115b331542038cba3323a2c08e0eceba7f67888e67e` (`3,089` B) | **PASS** |
| `label_encoder.joblib` SHA-256 & Size | `c2288fc0...e105` (`495` B) | `c2288fc0d244631bb1e8b126706b2aac52bc48dbae0b9972b5abb8b0ce51e105` (`495` B) | **PASS** |
| `logistic_regression_metadata.json` SHA-256 & Size | `9d331ac7...869da` (`26,096` B) | `9d331ac7714b42621b355db657d827eb498bb33f8ad211ca5b493abea55869da` (`26,096` B) | **PASS** |
| **Provenance `samples_total`** | **`1410`** ([`#L52`](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json#L52)) | **`1,879`** rows in `modelling_dataset.parquet` and [`logistic_regression_metadata.json#L10`](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json#L10) | **GAP** |
| **Provenance `split_ratio`** | **`"80/10/10 train/val/test"`** ([`#L53`](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json#L53)) | **`70/15/15`** (`1315/282/282`) in [`logistic_regression_metadata.json#L59-L68`](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json#L59-L68) and `make_70_15_15_splits` | **GAP** |
| **`output_schema.type`** | **`"calibrated_probabilities"`** ([`#L48`](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json#L48)) | Conflicts with [`configs/model_quality_gates.json#L24`](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json#L24): probabilities *"must not be described as calibrated without calibration evaluation"* | **GAP** |
| `test_accuracy` / `macro_f1` / `weighted_f1` | `0.9433` / `0.906` / `0.9422` ([`#L56-L58`](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json#L56-L58)) | Live test run on `282` held-out units: `0.943262` / `0.906023` / `0.942247` | **PASS** (within rounding) |
| `ahp_concordance_rate` | `0.9537` (`#L59`) | **NOT VERIFIED** — `train_metrics` accuracy is `0.9589`, `test_accuracy` is `0.9433`, overall `1,879` row concordance not re-emitted under this key in `metadata` | **PARTIAL** |
| `training_dataset_source` / `git_commit_sha` / `dataset_sha256` | Relative dataset path only; no hashes or commit SHA | [logistic_regression_metadata.json#L9](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json#L9) hardcodes external path `/home/bhavanish/cyclone-preparedness/data/processed/modelling_dataset.parquet`; no `git_commit_sha` or `dataset_sha256` | **GAP** |

*Staged / Cached Siblings Check:*  
- `.wandb_artifacts_cache/.../v0` and `.../candidate` contain identical `logistic_regression_tier.joblib` (`c7a4a48b...`), `label_encoder.joblib` (`c2288fc0...`), and `logistic_regression_metadata.json` (`9d331ac7...`), plus `evaluation_summary.json` (`f4f5f204...`), `feature_schema.json` (`16284521...`), `intended_use_and_limitations.md` (`8b8809f7...`), and `model_card.md` (`672add38...`).  
- `models/render_artifact/` shares the exact `v1.0.0` binaries (`c7a4a48b...`, `c2288fc0...`), but [models/render_artifact/logistic_regression_metadata.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/render_artifact/logistic_regression_metadata.json) has SHA-256 `83b71aae59850fd770888110efe0c3ac9ec5d6b75909938cfca3d28dfe10856d` (`4,573` B vs `26,096` B) because `split_indices` was stripped for deployment packaging.

### 5.2 `village-preparedness-classifier` — `v1.1.0-candidate` (Registered Candidate)

| Field / Metric | `model_registry.json` (`#L89-L169`) | Measured / Metadata on Disk | Status |
| :--- | :--- | :--- | :--- |
| Candidate Artifact Hashes & Sizes | `logistic_regression_tier.joblib`: `a8d42274...38b4` (`3,105` B); `label_encoder.joblib`: `c2288fc0...e105` (`495` B); `logistic_regression_metadata.json`: `5fa995c5...8136` (`27,313` B) | Verified exact SHA-256 and byte match on disk and via `validate_artifacts(..., "v1.1.0-candidate")` | **PASS** |
| Split Counts & Live Test Metrics | `1315/282/282`; `test_accuracy: 0.9042553`, `test_macro_f1: 0.8607514`, `test_weighted_f1: 0.9093268` | Live test run: `acc = 0.9042553191489362`, `macro_f1 = 0.8607514236440236`, `weighted_f1 = 0.9093267933274584` | **PASS** |
| Provenance Path & Hash / Git SHA | `training_dataset: "/home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet"` ([`#L141`](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json#L141)) | Non-portable workstation absolute path; missing `dataset_sha256` and `git_commit_sha` | **GAP** |

### 5.3 `coastal-vulnerability-kmeans` — `v1.0.0` (Active Production)

| Field / Metric | `model_registry.json` (`#L172-L261`) | Measured / Metadata on Disk | Status |
| :--- | :--- | :--- | :--- |
| **Serialized Model Artifact Inventory** | Lists **only** `data/processed/coastal_vulnerability_archetypes.parquet` ([`#L182-L188`](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json#L182-L188)) | **3 model artifacts exist on disk and are omitted:** `models/kmeans_k4_model.joblib` (`3,343` B, `9926203b...`), `models/kmeans_scaler.joblib` (`679` B, `9294ad57...`), `models/kmeans_metadata.json` (`1,379` B, `be273896...`) | **GAP** |
| **Parquet `size_bytes`** | **`105,822` B** ([`#L186`](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json#L186)) | **`1,076,485` B** on disk (10x discrepancy; SHA-256 `4a522f95...` matches) | **GAP** |
| **Provenance `source_dataset`** | **`data/processed/master_village_preparedness.parquet`** ([`#L224`](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json#L224)) | Wrong source: `clustering.py` clusters the `622` DK+Udupi units from **`data/processed/coastal_prioritization_baseline.parquet`** (`95ee5d8c...`), confirmed by [coastal-vulnerability-kmeans_v1.0.0_baseline.json#L19-L20](file:///home/bhavanish/cyclone-preparedness-assistant/models/baselines/coastal-vulnerability-kmeans_v1.0.0_baseline.json#L19-L20) | **GAP** |
| **`silhouette_score` & `inertia`** | **`0.3812` & `1184.2`** ([`#L229-L230`](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json#L229-L230)) | **`0.3348` (`0.33479783`) & `1015.7314` (`1015.7314342331124`)** in both [kmeans_metadata.json#L17-L20](file:///home/bhavanish/cyclone-preparedness-assistant/models/kmeans_metadata.json#L17-L20) and live calculation | **GAP** |
| Cluster Assignments (`0:130, 1:82, 2:161, 3:249`) | `130, 82, 161, 249` (`#L200-L221`) | Exact match (`labels_exact_match: True`) across all `622` study-area units | **PASS** |

### 5.4 `qwen-orchestration-llm` — `0.5b-instruct` (Active Production)

| Field / Metric | `model_registry.json` (`#L263-L325`) | Reality / Controls | Status |
| :--- | :--- | :--- | :--- |
| Artifact Tag & Digest | `qwen2.5:0.5b-instruct`, digest `a8b0c5157701`, `397 MB` (`#L274-L278`) | Not cryptographically checked against running Ollama daemon by `LocalModelRegistry.validate_artifacts()` | **NOT VERIFIED** |
| Evaluation Metrics & Benchmark Link | All `7` metrics recorded as `1.0` (`2026-11-10T23:00:00Z`, `#L293-L302`) | Pre-dates Stage K–O routing hardening (`slm_benchmark_v1.json`, `5eab7d1d...`); no `benchmark_sha256` or `git_commit_sha` recorded | **GAP** |

---

## 6. Artifact Integrity Assessment

Inspection of [src/models/registry/local_registry.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/registry/local_registry.py), [src/models/load_registered_model.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/load_registered_model.py), [src/models/quality_checks.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/quality_checks.py), and [models/baselines/](file:///home/bhavanish/cyclone-preparedness-assistant/models/baselines) reveals partial cryptographic checks with critical bypasses:

1. **Registry Integrity Enforcement Scope (`PARTIAL`):**
   - `LocalModelRegistry.validate_artifacts()` (`local_registry.py#L91-L157`) computes file SHA-256 and checks existence **only for active versions unless `--version` is explicitly passed**. Non-active candidates (`v1.1.0-candidate`) are bypassed during default checks.
   - `validate_artifacts()` **never verifies `size_bytes`** against disk (allowing the `105,822` vs `1,076,485` byte K-Means mismatch in `model_registry.json#L186` to report `"VALID"`).
   - For Ollama tags (`"model_tag" in af`, `#L110-L120`), `validate_artifacts()` unconditionally returns `"status": "VALID"` without querying the Ollama API or verifying digest `a8b0c5157701`.
2. **Runtime Model Loader Bypass (`GAP`):**
   - [load_registered_model.py#L512-L543](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/load_registered_model.py#L512-L543) enforces SHA-256 verification against `model_registry.json` **only when** `download_dir == DEFAULT_MODEL_DIR or version_label in ("v1.0.0", "local-production")` (`#L512`). When loading cached W&B artifacts (`.wandb_artifacts_cache/...`) under aliases like `:candidate` or `:latest`, registry SHA-256 verification is skipped.
   - Schema/shape guardrails (`#L568-L578`) check `len(features) == 26` and `clf.coef_.shape[1] == 26` (`PASS`), though exact feature-name ordering is left to downstream DataFrame indexing rather than enforced inside the sklearn `Pipeline`.
3. **Quality Gate Check Gap (`GAP`):**
   - [quality_checks.py#L265-L274](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/quality_checks.py#L265-L274) opens `models/model_registry.json` only to verify valid JSON and key presence (`"village-preparedness-classifier"`, `"coastal-vulnerability-kmeans"`). It never calls `LocalModelRegistry.validate_artifacts()`, never validates SHA-256 digests, and never validates dataset SHA-256 hashes.
4. **Dataset Integrity Verification (`GAP`):**
   - Neither `model_registry.json` nor any dataset loader in `src/integration/` or `api/` validates `modelling_dataset.parquet` (`aeb50f94...`), `unified_village_preparedness_v2.parquet` (`ec8a7340...`), or `coastal_vulnerability_archetypes.parquet` (`4a522f95...`) against expected SHA-256 digests at runtime. (Only Phase 3 monitoring scripts referencing `models/baselines/*.json` verify baseline dataset hashes.)
5. **Version Immutability Risk (`GAP`):**
   - [local_registry.py#L187-L188](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/registry/local_registry.py#L187-L188) blocks overwriting a version with `status == "production"` inside `register_candidate()`, **but permits overwriting any `"candidate"`, `"validated"`, or `"retired"` version key in place**, and `versions[version]` overwrites history (`#L232-L241`). Additionally, manual edits to `model_registry.json` are unsigned and unguarded against stale metadata writes.

---

## 7. Training & Evaluation Provenance

### 7.1 Classifier (`village-preparedness-classifier`)

- **`v1.0.0` (Production):**
  - Training/evaluation script: [src/models/train_and_serialize_logistic_model.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/train_and_serialize_logistic_model.py) reconstructs the experiment cleanly from `modelling_dataset.parquet` (`1879` rows, `26` strict `MODEL_FEATURES`), `RobustScaler + LogisticRegression(C=1.0, solver='lbfgs', max_iter=500, random_state=42)`, stratified 70/15/15 split (`1315/282/282`).
  - **Environment Recorded:** `Python 3.14.4`, `scikit-learn 1.9.1`, created `2026-11-07T13:09:44.972849+00:00`.
  - **Missing in Registry/Metadata:** No `git_commit_sha`, no `dataset_sha256` (`aeb50f94...`), and [logistic_regression_metadata.json#L9](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json#L9) stores `/home/bhavanish/cyclone-preparedness/data/processed/modelling_dataset.parquet` (non-existent external path in this container/clone context). Note also `split_sizes` and `test_metrics` live under `split_configuration` (`#L58-L68`) and `validation_results` (`#L88+`), not top-level keys.
  - **Stage 1 Baseline Mitigation:** [village-preparedness-classifier_v1.0.0_baseline.json#L19-L33](file:///home/bhavanish/cyclone-preparedness-assistant/models/baselines/village-preparedness-classifier_v1.0.0_baseline.json#L19-L33) independently records `dataset_sha256: aeb50f94...`, artifact hashes, exact feature dtypes, `split_reproduction_parity_verified: true`, and explicitly flags `registry_provenance_discrepancy_detected: true`.
- **`v1.1.0-candidate` (Challenger):**
  - Trained via [src/models/champion_challenger.py#L548-L645](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/champion_challenger.py#L548-L645) on `2026-11-27T20:11:44+00:00` (`seed=42`, `class_weight="balanced"`, `C=1.0`). Zero test leakage verified (`validation_selection_trials` selected strictly on `val` split, test evaluated once). Still lacks `git_commit_sha`, `dataset_sha256`, and portable relative dataset path in `model_registry.json#L141`.

### 7.2 Unsupervised Archetypes (`coastal-vulnerability-kmeans`)

- Fitted by [scripts/run_clustering_experiments.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/run_clustering_experiments.py) / [src/models/clustering.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/clustering.py) (`k=4`, `StandardScaler`, `random_state=42`, `n_init=20`) on `622` study-area units from `coastal_prioritization_baseline.parquet` (`95ee5d8c...`). Committed in `ac3b54f` (`kmeans_*.joblib`) and `f236551` (`coastal_vulnerability_archetypes.parquet`).
- Live inference in this audit (`sklearn 1.9.1`) reproduces identical cluster assignments (`labels_exact_match: True`), `inertia = 1015.7314`, `silhouette = 0.3348`, `davies_bouldin = 1.1771`, and `calinski_harabasz = 298.59`. However, `model_registry.json` was never updated from an earlier/incorrect draft (`0.3812` / `1184.2`).

### 7.3 CycloneLM & Orchestration LLM (`qwen-orchestration-llm`)

- `models/cyclonelm/experiments/*` tracks `config.yaml`, `provenance.json`, `evaluation_report.json`, and `training_summary.json` for historical PyTorch micro-LM experiments (`.pt`/`.bin`/`.onnx` gitignored). `models/cyclonelm/v0.8/intent/logistic_intent_model.joblib` is tracked in Git without an entry in `model_registry.json`.
- Active runtime LLM `qwen-orchestration-llm:0.5b-instruct` relies on Ollama digest `a8b0c5157701`, without `git_commit_sha`, Modelfile hash, or Stage K–O benchmark report SHA-256 linked in `model_registry.json`.

---

## 8. Missing Metadata & Traceability Gaps

1. **`GAP-01` (Model Registry Accuracy):** `model_registry.json` contains factual contradictions on `village-preparedness-classifier:v1.0.0` (`samples_total=1410`, `80/10/10`, `calibrated_probabilities`) and `coastal-vulnerability-kmeans:v1.0.0` (`105,822` B, wrong `source_dataset`, wrong `silhouette_score`/`inertia`, missing 3 model artifacts).
2. **`GAP-02` (Missing Git Revision & Environment Digest):** Zero registered model versions record `git_commit_sha`, working-tree dirty state, or dependency lock hash.
3. **`GAP-03` (Missing Dataset SHA-256 & Immutable Version IDs in Registry & Pipelines):** Downstream datasets (`modelling_dataset.parquet`, `unified_village_preparedness_v2.parquet`) and model registry entries lack cryptographic links between input dataset SHA-256 and output artifact SHA-256 (outside `models/baselines/`).
4. **`GAP-04` (External / Upstream Black Box for `master_village_preparedness.parquet`):** Raw census/SHP/KML -> `master_village_preparedness.parquet` transformation code and `ahp` weighting provenance do not reside inside this repository.
5. **`GAP-05` (Non-Reproducible `data/raw/` & `ne_10m_coastline.geojson` + Stale Raw Manifest):** `data/raw/` (`18` files vs `20` in manifest) is `.gitignore`d with no remote DVC/LFS store; `ne_10m_coastline.geojson` has no raw source or acquisition script.
6. **`GAP-06` (Incomplete Integrity Gates & Overwrite Protection):** `QualityGateRunner`, `validate_artifacts()`, and W&B-cached `load_registered_model()` leave checksums, byte sizes, Ollama digests, non-active versions, and candidate immutability partially unchecked.
7. **`GAP-07` (Untracked Production Sub-Model):** `models/cyclonelm/v0.8/intent/logistic_intent_model.joblib` is tracked in Git and excluded from `model_registry.json`.

---

## 9. Recommended Remediation Plan (Design Proposal Only — Do Not Implement Yet)

### 9.1 Proposed Dataset & Model Provenance Standard (`v1.0`)

Every dataset artifact and registered model version should conform to a signed JSON sidecar / manifest schema integrated with `LocalModelRegistry` and a lightweight DVC or Python manifest runner:

| Standard Dimension | Required Schema Fields | Enforcement / Validation Rule |
| :--- | :--- | :--- |
| **Immutable Identifiers** | `artifact_id`, `semantic_version`, `immutable_id` (`<id>@sha256:<12-hex>`) | Immutable once written; candidate registrations cannot reuse an existing version key unless `status` is never persisted (append-only version ledger). |
| **SHA-256 Content & Size Hashes** | `sha256` (lowercase 64-hex), `size_bytes` (exact integer) | Both fields mandatory for every file in `data/processed/`, `models/`, and `model_registry.json`; `validate_artifacts()` must verify **both**. |
| **Source & License Metadata** | `source_org`, `source_url_or_repo`, `license`, `retrieved_at_utc`, `geographic_scope` | Port existing `src/data/provenance.py` entries to cover `ne_10m_coastline.geojson`, external `master_village_preparedness.parquet`, and `data/cyclonelm/*`. |
| **Transformation Lineage** | `parent_artifacts: [{path, sha256, role}]`, `script_path`, `script_args`, `parameters` | Recorded in a dataset sidecar (`<dataset>.provenance.json` or `dvc.lock`) linking every derived Parquet back to its exact inputs. |
| **Training Configuration** | `framework`, `algorithm`, `hyperparameters`, `random_seed`, `split_strategy`, `split_indices_sha256` | Stored identically in both metadata JSON and `model_registry.json`; zero absolute workstation paths (`Path.relative_to(PROJECT_ROOT)` required). |
| **Git Revision** | `git_commit_sha`, `git_branch`, `git_dirty` (bool), `code_diff_sha256` (if dirty) | Captured at training/data-build time; CI/production promotion warns or blocks if `git_dirty == true`. |
| **Dependency / Environment Versions** | `python_version`, `platform`, `requirements_sha256`, `key_packages` (`scikit-learn`, `numpy`, `pandas`, `pyarrow`, `joblib`) | Hash of [requirements.txt](file:///home/bhavanish/cyclone-preparedness-assistant/requirements.txt) recorded so runtime deserialization detects `scikit-learn`/`joblib` ABI drift. |
| **Evaluation Report References** | `evaluation_metrics`, `evaluation_report_path`, `evaluation_report_sha256`, `quality_gate_report_path` | Ties summary numbers in `model_registry.json` (`test_accuracy`, `silhouette`, SLM benchmarks) directly to immutable JSON evaluation outputs. |
| **Model Artifact Inventory** | Complete list of **all** runtime objects (estimator `.joblib`, scaler `.joblib`, encoder `.joblib`, metadata `.json`, schema `.json`, precomputed lookup `.parquet`, or Ollama `{model_tag, digest}`) | No partial registration (e.g., K-Means must include `kmeans_k4_model.joblib`, `kmeans_scaler.joblib`, `kmeans_metadata.json`, and `coastal_vulnerability_archetypes.parquet`). |
| **Dataset-to-Model Traceability** | `training_dataset: {path, sha256, row_count, feature_schema_sha256}` and bidirectional lookup | Every model binds exact input dataset SHA-256 + feature list SHA-256; enriched outputs (`v2.parquet`, `probabilities.parquet`) bind the generating model's `immutable_id`. |

### 9.2 Phased Remediation Sequence (Deferred to Future Workstream B2B4B)

1. **Phase A — Registry Metadata Repair (Immediate, Zero Model Retraining):**
   - Correct `village-preparedness-classifier:v1.0.0` (`samples_total: 1879`, `split_ratio: "70/15/15 train/val/test"`, `output_schema.type: "surrogate_tier_probabilities"`), replace workstation absolute paths with repo-relative paths, add `dataset_sha256` / `git_commit_sha` fields, and complete `coastal-vulnerability-kmeans:v1.0.0` artifact inventory + metrics (`0.3348`, `1015.7314`, `1,076,485` B, `coastal_prioritization_baseline.parquet`). Register `logistic_intent_model.joblib` under its own entry (`intent-classifier`).
2. **Phase B — Integrity Enforcement Hardening:**
   - Update `LocalModelRegistry.validate_artifacts()` to verify all versions (production + candidate), check `size_bytes`, verify Ollama digests via `/api/tags` when reachable (explicit `"NOT_VERIFIED_OFFLINE"` vs `"VALID"`), enforce append-only versioning in `register_candidate()`, wire `validate_artifacts()` into `QualityGateRunner`, and enforce SHA-256 checks across all `load_registered_model()` load paths (including W&B cache).
3. **Phase C — Pipeline & Storage Governance:**
   - Adopt either DVC (`dvc.yaml` + `dvc.lock`) or a lightweight repository manifest verifier script (`scripts/verify_lineage.py`) in CI, migrate `ne_10m_coastline.geojson` and `.joblib` artifacts to Git LFS (or DVC remote), reconcile `reports/data_manifest.json` against disk (`18` vs `20` files), and mirror/import the upstream `master_village_preparedness.parquet` AHP construction script + provenance doc into this repository.

---

## 10. Risks & Unresolved Decisions

| Item | Severity | Description & Open Decision |
| :--- | :---: | :--- |
| **Upstream External Scripts Missing (`master_village_preparedness.parquet`)** | **High** | Full end-to-end raw-to-master regeneration of the `1,879`-row AHP dataset is impossible from this repository alone until the upstream `cyclone-preparedness` notebook/script logic is imported or documented cleanly. |
| **Raw Source Portability (`data/raw/`, `~1.28 GB`)** | **Medium** | New contributors or clean CI runners cannot rebuild coastal `data/interim/` tables from scratch because `data/raw/` is `.gitignore`d without an object-store / DVC remote. **Decision needed:** provision a private S3/GCS/DVC remote or explicitly lock `data/interim/*.parquet` in LFS as the CI source boundary. |
| **Production Loader vs Registry Contract (`v1.0.0` `output_schema.type`)** | **Medium** | Changing `output_schema.type` in `model_registry.json` from `"calibrated_probabilities"` to `"surrogate_tier_probabilities"` (to align with `v1.1.0-candidate` and `configs/model_quality_gates.json`) must be checked against any API or monitoring tests parsing that literal field. |
| **Offline Ollama Verification Semantics** | **Low** | Should CI environments without a running Ollama daemon treat `qwen-orchestration-llm:0.5b-instruct` as `SKIPPED_RUNTIME_UNAVAILABLE` (non-blocking) while production startup requires exact digest `a8b0c5157701` match? |
| **Legacy Plain-Git Bloat Migration** | **Low** | Moving existing tracked `.csv` / `.geojson` / `.joblib` files into Git LFS rewrites future commits (not history unless `git lfs migrate` is authorized). Plain `.gitattributes` updates on `HEAD` suffice unless repo clone size becomes critical. |
