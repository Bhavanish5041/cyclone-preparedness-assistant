# Workstream B2A — Data Governance, Fairness & Bias Audit

**Audit Date:** 2026-12-02  
**Branch:** `integration/phase3-monitoring`  
**Git HEAD:** `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6` (`62c070d`)  
**Audit Mode:** Strictly READ-ONLY inspection and empirical evaluation on existing frozen splits and artifacts (zero code, dataset, config, model, registry, or container changes performed).

---

## 1. Executive Summary

This audit evaluates dataset lineage and reproducibility, model registry integrity, subgroup fairness across districts and vulnerability tiers, explainability, and privacy/data governance across `cyclone-preparedness-assistant`.

### Key Measured Conclusions
1. **Reproducibility Gap (`GAP`):** While the Dakshina Kannada & Udupi coastal pipeline (`N=622`) is fully scripted from `data/raw/` to `data/processed/coastal_vulnerability_archetypes.parquet`, **neither `data/processed/master_village_preparedness.parquet` (`1,879 × 49`) nor `data/processed/modelling_dataset.parquet` (`1,879 × 33`) has a generation script in this repository**—both were committed directly via Git LFS in commit `ed14909d` from an external upstream repository (`cyclone-preparedness` / `01_EDA.ipynb`). No DVC tracking exists.
2. **Registry Metadata Inconsistencies (`PARTIAL`):** Cryptographic SHA-256 checksums for all active registered artifacts pass (`scripts/model_registry_cli.py validate`), **but `models/model_registry.json` contains two factual metadata errors**:
   - `village-preparedness-classifier:v1.0.0` records `samples_total: 1410` and `split_ratio: "80/10/10 train/val/test"`, whereas the actual dataset and `models/logistic_regression_metadata.json` establish `1,879` rows and `70/15/15` (`1,315 / 282 / 282`).
   - `coastal-vulnerability-kmeans:v1.0.0` registers only `data/processed/coastal_vulnerability_archetypes.parquet` (omitting `models/kmeans_k4_model.joblib`, `models/kmeans_scaler.joblib`, and `models/kmeans_metadata.json`) and records `silhouette_score: 0.3812`, `inertia: 1184.2`, whereas `models/kmeans_metadata.json` and live re-measurement on `kmeans_k4_model.joblib` yield `silhouette: 0.3348`, `inertia: 1015.7314`.
3. **Unenforced Fairness Gate & Metric Mismatch (`GAP`):** `configs/model_quality_gates.json` line 22 defines `"inter_district_mae_gap_max": 5.0`, **but it is completely unused** across `src/models/quality_checks.py`, `src/evaluation/model_quality_pipeline.py`, CI workflows, and tests. Moreover, an MAE threshold of `5.0` corresponds to `0–100` continuous score regression (explored only in `notebooks/02_Baseline_Models.ipynb`), not the deployed 3-class `LogisticRegression` surrogate classifier.
4. **Extreme Geographic & Vulnerability Skew (`GAP` / `PARTIAL`):**
   - **Uttara Kannada** accounts for `66.9%` (`1,257 / 1,879`) of all units, `98.7%` (`153 / 155`) of all `Low`-preparedness units, and **`100.0%` (`23 / 23`) of all held-out `Low`-tier test units** (mean AHP score `50.06` vs `61.06` in Dakshina Kannada and `65.04` in Udupi).
   - **Small-Sample Unreliability:** Dakshina Kannada has `0` `Low`-tier units in `test` (`2` total across `train`/`val`) and Udupi has `0` `Low`-tier units anywhere (`min score = 46.66`), making district-level `Low`-tier fairness parity unmeasurable for DK and Udupi.
   - **Clustering Exclusion:** K-Means (`coastal-vulnerability-kmeans`) covers only DK (`369`) and Udupi (`253`), leaving all `1,257` Uttara Kannada units unassigned (`cluster_assignment_status = "UNASSIGNED_OUT_OF_STUDY_AREA"`, `unit_type = NaN`).
   - **Upward Bias on `Low`-Tier Units:** On the `23` held-out Uttara Kannada `Low`-tier units, Champion `v1.0.0` achieves `0.7391` recall (`17/23`; 95% Wilson CI `[0.5353, 0.8745]`), misclassifying `6/23` (`26.1%`) upward as `Medium` (`ord_bias = +0.2609`). Challenger `v1.1.0-candidate` (`class_weight="balanced"`) improves `Low` recall to `0.9565` (`22/23`), at the cost of lower Uttara Kannada overall accuracy (`0.8958` vs `0.9427`).
5. **Explainability (`PARTIAL`):** Deterministic 5-domain AHP decompositions and 18 rule-based advisories are fully implemented and exposed via API/tools (`PASS`), **but ML surrogate explainability is absent at inference time (`GAP`)**—no SHAP, LIME, or per-prediction `coef_` feature attributions are exposed in `POST /api/models/predict` or the UI.
6. **Privacy & Data Governance (`PARTIAL` / `GAP`):** Source datasets contain aggregate village/facility records without individual PII (`PASS`), and logging/telemetry apply strict IP/query minimization (`PASS`). **However**, data retention/deletion automation, an append-only prediction/governance audit trail, a K-Means model card, and a formal DPIA/privacy risk assessment do not exist (`GAP`). GDPR/CCPA compliance is **not** claimed or achieved.

---

## 2. Verification of B0 Known Findings & Audit Status Matrix

| # | B0 Finding / Capability | B2A Verdict | Status | Exact File & Evidence Reference |
|---|---|---|---|---|
| 1 | `modelling_dataset.parquet` lacks local generation script | **Confirmed.** Committed directly in `ed14909d`; derived externally (`cyclone-preparedness` / `01_EDA.ipynb`). `master_village_preparedness.parquet` also lacks a local generation script. | **GAP** | `src/models/train_and_serialize_logistic_model.py#L3-L4`, `src/features/inference_features.py#L86`, `git log ed14909d` |
| 2 | Registry `v1.0.0` reports `1,410` records vs `1,879` in dataset | **Confirmed.** Plus secondary K-Means registry mismatch (`0.3812` vs `0.3348`). | **GAP** | `models/model_registry.json#L50-L54`, `#L228-L232`; `models/logistic_regression_metadata.json`; `models/kmeans_metadata.json#L16-L22` |
| 3 | `inter_district_mae_gap_max: 5.0` is not enforced | **Confirmed.** Defined only in `configs/model_quality_gates.json#L22`; zero references in `src/`, `api/`, `scripts/`, `tests/`. | **GAP** | `configs/model_quality_gates.json#L22`, `src/models/quality_checks.py#L345-L389`, `src/evaluation/model_quality_pipeline.py#L58-L78` |
| 4 | All `23` held-out `Low`-tier test units belong to Uttara Kannada | **Confirmed.** `23/23` `test` `Low` units (`100%`) and `153/155` total `Low` units (`98.7%`) are in Uttara Kannada; DK has `0` in `test` (`2` total), Udupi has `0` overall. | **GAP** | `data/processed/modelling_dataset.parquet`, `models/logistic_regression_metadata.json` (`split_indices.test`) |
| 5 | K-Means excludes Uttara Kannada (`1,257` unassigned) | **Confirmed.** Intentional boundary in code (`UNASSIGNED_OUT_OF_STUDY_AREA`), handled by 3-trigger deterministic fallback; `unit_type` is also `NaN` for all `1,257` UK rows. | **PARTIAL** | `src/integration/join_preparedness_archetypes.py#L189-L193`, `src/integration/decision_matrix.py#L6-L7`, `data/processed/unified_village_preparedness_v2.parquet` |
| 6 | No comprehensive subgroup fairness metrics | **Confirmed.** Only two importance-weighted synthetic/subpopulation shifts (`hinterland` / `coastal`) exist in Sprint 3; zero district, tier, or demographic (`sc_share`/`st_share`) fairness gates or reports. | **GAP** | `src/evaluation/performance_degradation.py#L90-L113`, `src/models/quality_checks.py` |
| 7 | Data retention and deletion policies missing/incomplete | **Confirmed.** Zero TTL/purge/archival jobs or retention policy documents exist for logs, monitoring reports, Prometheus TSDB, Grafana, W&B runs, or SLM evaluation runs. | **GAP** | `logs/`, `reports/`, `wandb/`, `docs/phase3/governance.md` |
| 8 | Active registry SHA-256 artifact checksums | Verified valid across all 3 registered models (`5` artifact entries). | **PASS** | `scripts/model_registry_cli.py validate`, `src/models/registry/local_registry.py#L91-L157` |
| 9 | AHP deterministic score & rule explainability | 5 domain sub-scores, 18 deterministic advisories, and AHP precedence mandate work end-to-end. | **PASS** | `src/integration/decision_matrix.py#L158-L250`, `src/assistant/tools/decision.py#L59-L173`, `api/routers/communities.py#L124-L245` |
| 10 | ML surrogate explainability (SHAP / LIME / `coef_`) | Standardized `coef_` exists inside `logistic_regression_tier.joblib`, but zero per-prediction or global ML feature attributions are computed or exposed via API/UI. | **GAP** | `api/routers/models.py#L39-L205`, `api/schemas/models.py#L21-L38`, `src/models/generate_models_notebook.py#L492-L534` |
| 11 | Data minimization in runtime logs & telemetry | IPs, query strings, headers, and raw feature payloads stripped from JSON logs, Prometheus labels, and W&B SLM artifacts. | **PASS** | `api/middleware/request_id.py`, `src/monitoring/prometheus_metrics.py`, `src/tracking/slm_wandb.py#L29-L60` |
| 12 | GDPR / CCPA & persistent audit trail | No DSAR, consent, DPIA, RBAC across read-only endpoints, or append-only prediction/governance audit log. | **GAP** | `api/main.py`, `docs/phase3/governance.md#L79-L82` |

---

## 3. Dataset Lineage and Reproducibility Assessment

### 3.1 Versioning & Tracking Infrastructure
- **DVC:** **Not used (`GAP`).** Zero `.dvc`, `.dvcignore`, or `.dvc/` artifacts exist in the repository.
- **Git LFS:** **Implemented (`PASS`).** `.gitattributes` tracks `data/interim/*.parquet` and `data/processed/*.parquet` via Git LFS (`12` LFS-tracked Parquet files confirmed hydrated on disk via `git lfs ls-files -l`).
- **Raw Data (`data/raw/`):** Excluded from Git via `.gitignore` (`L25`). On disk today, `data/raw/` contains `18` regular files (`11` top-level + `7` under `data/raw/shrug/shrug-shrid-poly-shp/`). Notably, `reports/data_manifest.json` (`2026-10-22`) cataloged `20` files; the duplicate `geocode_health_centre (1).csv` and empty 0-byte `REPORT-8-OF-2025---ENGLISH-0694389fd547e10.69426873.pdf` are no longer present in `data/raw/` (**manifest drift `PARTIAL`**).

### 3.2 End-to-End Lineage Trace (Raw $\rightarrow$ Interim $\rightarrow$ Processed)

| Stage / Output File | Rows × Cols | Null Columns | Generating Code / Provenance | Reproducible Locally? |
|---|---|---|---|---|
| `data/interim/coastal_healthcare_facilities.parquet` | `911 × 24` | `Facility Address` (`911`), `Nin_N` (`221`) | `src/data/healthcare.py` (`process_coastal_healthcare`) from `data/raw/geocode_health_centre.csv` | **PASS** |
| `data/interim/coastal_census_indicators.parquet` | `625 × 36` | `has_fire_fighting_service` (`564`), Udupi PCA cols (`375`) | `src/data/census.py` from `DH_2011_DCHB_{Village,Town}_Release_2900.xlsx` & `PCA_CDB_2915_F_Census.xls` | **PASS** |
| `data/interim/coastal_karnataka_boundaries.parquet` | `622 × 12` | `n`, `geometry_t` (`2`), `n_ncontig`, `maxdist_km` (`620`) | `src/geo/boundaries.py` from `data/raw/shrug/.../shrid2_open.shp` (`3` Census towns dissolved in SHRUG) | **PASS** |
| `data/processed/coastal_spatial_accessibility_features.parquet` | `622 × 48` | Same boundary metadata + `literacy_rate` (`372`) | `scripts/run_accessibility.py` + `src/features/accessibility.py` | **PASS** |
| `data/processed/coastal_exposure_features.parquet` | `622 × 53` | Same + `literacy_rate` (`372`) | `scripts/engineer_coastal_features.py` + `src/features/coastal.py` | **PASS** |
| `data/processed/coastal_prioritization_baseline.parquet` | `622 × 75` | Same + `literacy_rate` (`372`) | `scripts/evaluate_prioritization_baseline.py` + `src/features/prioritization.py` | **PASS** |
| `data/processed/coastal_vulnerability_archetypes.parquet` | `622 × 79` | Same + `literacy_rate` (`372`) | `scripts/run_clustering_experiments.py` + `src/models/clustering.py` | **PASS** |
| **`data/processed/master_village_preparedness.parquet`** | **`1,879 × 49`** | **None (`0`)** | **NO local script.** Imported from external teammate repo and committed directly in `ed14909d` (`2026-11-09`). | **GAP** |
| **`data/processed/modelling_dataset.parquet`** | **`1,879 × 33`** | **None (`0`)** | **NO local script.** Imported from `cyclone-preparedness` (`01_EDA.ipynb`) and committed in `ed14909d`. Drops `25` columns from `master_*` and adds `9` engineered features (`log1p_*`, `coastal_risk_score`, `evacuation_sufficiency`, `vulnerability_exposure`, `infra_composite`, `monitoring_coverage`). | **GAP** |
| `data/processed/unified_village_preparedness.parquet` | `1,879 × 57` | `unit_type`, `vulnerability_archetype_*` (`1,257` UK rows) | `src/integration/join_preparedness_archetypes.py` (1:1 join of `master_*` + `coastal_vulnerability_archetypes.parquet`) | **PASS** (given `master_*`) |
| `data/processed/village_preparedness_probabilities.parquet` | `1,879 × 9` | None (`0`) | `src/models/predict_preparedness_probs.py` using `modelling_dataset.parquet` + `models/logistic_regression_tier.joblib` | **PASS** (given `modelling_*`) |
| `data/processed/unified_village_preparedness_v2.parquet` | `1,879 × 63` | `unit_type`, `vulnerability_archetype_*` (`1,257` UK rows) | `src/integration/enrich_unified_dataset_v2.py` | **PASS** (given inputs) |

### 3.3 Reproducibility Verdict (`PARTIAL`)
- Downstream model training (`src/models/train_and_serialize_logistic_model.py`), inference enrichment, and K-Means clustering (`N=622`) are deterministically reproducible from the Git-LFS-tracked processed Parquets (`random_state=42`, exact test accuracy `0.943262` and macro F1 `0.906023` verified).
- **Full end-to-end raw-to-modelling regeneration is NOT reproducible (`GAP`)** because the raw-to-`master_village_preparedness.parquet` and `master_village_preparedness.parquet`-to-`modelling_dataset.parquet` transformations (covering all `1,879` rows including Uttara Kannada `1,257` rows, shelter capacity, elevation, and Tauktae flags) exist outside this repository.

---

## 4. Model Registry Integrity Comparison

Inspected `models/model_registry.json`, `models/logistic_regression_metadata.json`, `models/render_artifact/`, `models/candidates/v1.1.0-candidate/`, `models/kmeans_metadata.json`, and `.wandb_artifacts_cache/`.

| Model / Version | Field / Artifact | Registry (`models/model_registry.json`) | Actual Ground Truth on Disk | Status |
|---|---|---|---|---|
| `village-preparedness-classifier` `v1.0.0` | Artifact SHA-256s (`logistic_regression_tier.joblib`, `label_encoder.joblib`, `logistic_regression_metadata.json`) | `c7a4a48b...`, `c2288fc0...`, `9d331ac7...` | Exact byte match on disk (`scripts/model_registry_cli.py validate` $\rightarrow$ `VALID`); `render_artifact` & `.wandb_artifacts_cache/*_v0` share identical `c7a4a48b...` `.joblib` (only metadata has `split_indices` stripped: `83b71aae...`). | **PASS** |
| `village-preparedness-classifier` `v1.0.0` | `provenance.samples_total` & `split_ratio` | **`samples_total: 1410`**, **`"80/10/10 train/val/test"`** (`#L52-L53`) | **`1,879` rows**, **`70/15/15`** (`train=1,315`, `val=282`, `test=282`) in `modelling_dataset.parquet` and `logistic_regression_metadata.json`. | **GAP** |
| `village-preparedness-classifier` `v1.0.0` | `output_schema.type` & `evaluation_metrics.ahp_concordance_rate` | `"calibrated_probabilities"` (`#L48`); `ahp_concordance_rate: 0.9537` (`#L59`) | `configs/model_quality_gates.json#L24` warns probabilities must **not** be described as calibrated without evaluation; `0.9537` is full-dataset (`1,879`) concordance while test accuracy is `0.9433`. | **PARTIAL** |
| `village-preparedness-classifier` `v1.1.0-candidate` | Artifact SHA-256s, split provenance, metrics | `a8d42274...`, `1315/282/282`, `test_accuracy: 0.9043`, `test_low_tier_recall: 0.9565` | Matches `models/candidates/v1.1.0-candidate/` artifacts and independent measurement in Section 5. | **PASS** |
| `coastal-vulnerability-kmeans` `v1.0.0` | `artifact_files` | Only `data/processed/coastal_vulnerability_archetypes.parquet` (`4a522f95...`) (`#L183-L187`) | Does **not** register `models/kmeans_k4_model.joblib` (`9926203b...`), `models/kmeans_scaler.joblib` (`9294ad57...`), or `models/kmeans_metadata.json` (`be273896...`). | **GAP** |
| `coastal-vulnerability-kmeans` `v1.0.0` | `evaluation_metrics` (`silhouette_score`, `inertia`) | **`silhouette_score: 0.3812`**, **`inertia: 1184.2`** (`#L229-L230`) | `models/kmeans_metadata.json#L17-L20`, `reports/model_quality_gate_report.json#L73`, and live evaluation on `kmeans_k4_model.joblib` measure **`silhouette: 0.3348`**, **`inertia: 1015.7314`**. | **GAP** |
| `qwen-orchestration-llm` `0.5b-instruct` | Tag & digest | `qwen2.5:0.5b-instruct`, digest `a8b0c5157701` | Validated by `model_registry_cli.py`; note `model_registry.json` does not store Git commit SHA for any model version. | **PARTIAL** |
| Git Commit Traceability | Code revision link per model version | Not recorded in `models/model_registry.json` | Cannot trace a registered artifact directly to a Git SHA from the registry manifest alone. | **GAP** |

---

## 5. District and Vulnerability-Tier Fairness Results (Measured)

All metrics below were measured read-only on the frozen `70/15/15` split (`models/logistic_regression_metadata.json` `split_indices`) without altering splits, parameters, or artifacts. Because `village-preparedness-classifier` is a 3-class classifier (`Low=0`, `Medium=1`, `High=2`), `ord_MAE` measures mean absolute ordinal tier error (`|pred_ord - true_ord|`) and `ord_bias` measures mean signed directional error (`pred_ord - true_ord`, where positive values mean **over-estimating preparedness / under-estimating vulnerability**). Confidence intervals are 95% Wilson score intervals.

### 5.1 Split × District × Tier Sample Counts (`modelling_dataset.parquet`, `N=1,879`)

| Split | District | `Low` | `Medium` | `High` | Total | Share of Split |
|---|---|---:|---:|---:|---:|---:|
| **Train (`1,315`)** | Dakshina Kannada | 1 | 108 | 144 | 253 | 19.2% |
| | Udupi | 0 | 48 | 131 | 179 | 13.6% |
| | Uttara Kannada | 108 | 634 | 141 | 883 | 67.1% |
| **Val (`282`)** | Dakshina Kannada | 1 | 31 | 25 | 57 | 20.2% |
| | Udupi | 0 | 11 | 32 | 43 | 15.2% |
| | Uttara Kannada | 22 | 127 | 33 | 182 | 64.5% |
| **Test (`282`)** | Dakshina Kannada | **0** | 29 | 30 | 59 | 20.9% |
| | Udupi | **0** | **4** | 27 | 31 | 11.0% |
| | Uttara Kannada | **23** | 136 | 33 | 192 | 68.1% |
| **Full (`1,879`)** | **Total** | **155** | **1,128** | **596** | **1,879** | **100.0%** |

### 5.2 District-Level Held-Out Test Performance (`v1.0.0` Champion, `N=282`)

| Group | `N` (% Test) | Accuracy (95% Wilson CI) | 3-Class Macro F1 | Present-Class Macro F1 | `Low` Support (`N`) | `Low` Recall (95% CI) | `ord_MAE` | `ord_bias` | Log Loss | Brier (`Low`) | ECE (10-bin) | Boundary Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **OVERALL** | 282 (100.0%) | `0.9433` `[0.9098, 0.9648]` | `0.9060` | `0.9060` | 23 | `0.7391` `[0.5353, 0.8745]` | `0.0567` | `+0.0071` | `0.1498` | `0.0214` | `0.0181` | `0.0248` |
| **Dakshina Kannada** | 59 (20.9%) | `0.9322` `[0.8382, 0.9733]` | `0.6215` *(0 `Low`)* | `0.9322` | **0** *(insufficient)* | `N/A` | `0.0678` | `0.0000` | `0.1355` | `0.0000` | `0.0351` | `0.0508` |
| **Udupi** | 31 (11.0%) | `0.9677` `[0.8381, 0.9943]` | `0.6233` *(0 `Low`)* | `0.9350` | **0** *(insufficient)* | `N/A` | `0.0323` | `-0.0323` | `0.1213` | `0.0000` | `0.0660` | `0.0645` |
| **Uttara Kannada** | 192 (68.1%) | `0.9427` `[0.9003, 0.9677]` | `0.9079` | `0.9079` | 23 | `0.7391` `[0.5353, 0.8745]` | `0.0573` | `+0.0156` | `0.1588` | `0.0314` | `0.0220` | `0.0104` |

- **Inter-District Gaps (`Test`, `v1.0.0`):**
  - Accuracy gap (`max - min`): `0.9677 - 0.9322 = 0.0355` (`3.55` percentage points).
  - Ordinal tier MAE gap (`max - min`): `0.0678 - 0.0323 = 0.0355` tiers.
  - Calibration ECE gap (`max - min`): `0.0660 - 0.0220 = 0.0440` (Udupi `n=31` has small-sample bin noise).
  - Full-dataset (`N=1,879`) AHP-vs-ML concordance: DK `0.9295` (`n=369`), Udupi `0.9605` (`n=253`), Uttara Kannada `0.9594` (`n=1,257`) — gap `3.10` percentage points.

### 5.3 Intersectional District × Vulnerability-Tier Results (`Test N=282`, `v1.0.0`)

| District × Tier | `N` | Recall (95% Wilson CI) | Prediction Breakdown | Mean `ord_bias` | Statistical Reliability |
|---|---:|---:|---|---:|---|
| DK × `Low` | **0** | `N/A` | — | — | **Unmeasurable (`N=0`)** |
| DK × `Medium` | 29 | `0.9310` `[0.7804, 0.9809]` | `Medium: 27, High: 2` | `+0.0690` | Moderate (`n=29`) |
| DK × `High` | 30 | `0.9333` `[0.7868, 0.9815]` | `High: 28, Medium: 2` | `-0.0667` | Adequate (`n=30`) |
| Udupi × `Low` | **0** | `N/A` | — | — | **Unmeasurable (`N=0`)** |
| Udupi × `Medium` | **4** | `1.0000` `[0.5101, 1.0000]` | `Medium: 4` | `0.0000` | **Insufficient (`N=4 < 30`)** |
| Udupi × `High` | 27 | `0.9630` `[0.8172, 0.9934]` | `High: 26, Medium: 1` | `-0.0370` | Borderline (`n=27 < 30`) |
| **UK × `Low`** | **23** | **`0.7391` `[0.5353, 0.8745]`** | **`Low: 17, Medium: 6`** | **`+0.2609`** | **Small (`n=23 < 30`; upward safety bias)** |
| UK × `Medium` | 136 | `0.9779` `[0.9372, 0.9925]` | `Medium: 133, Low: 2, High: 1` | `-0.0074` | Reliable (`n=136`) |
| UK × `High` | 33 | `0.9394` `[0.8039, 0.9832]` | `High: 31, Medium: 2` | `-0.0606` | Adequate (`n=33`) |

### 5.4 Demographic (`sc_share + st_share`), Spatial & Unit-Type Subgroups (`Test N=282`, `v1.0.0`)

| Subgroup Dimension | Slice | `N` | Accuracy (95% Wilson CI) | `Low` Support | `Low` Recall | `ord_MAE` | `ord_bias` |
|---|---|---:|---:|---:|---:|---:|---:|
| **SC+ST Share Quartile** | `Q1_lowest_SCST` | 72 | `0.9306` `[0.8475, 0.9700]` | 7 *(small)* | `0.7143` | `0.0694` | `+0.0139` |
| | `Q2` | 70 | `0.9857` `[0.9234, 0.9975]` | 3 *(small)* | `1.0000` | `0.0143` | `-0.0143` |
| | `Q3` | 69 | `0.9420` `[0.8602, 0.9772]` | 4 *(small)* | `0.5000` | `0.0580` | `+0.0290` |
| | `Q4_highest_SCST` | 71 | **`0.9155`** `[0.8276, 0.9607]` | 9 *(small)* | `0.7778` | **`0.0845`** | `0.0000` |
| **Coastal Zone** | `Coastal_<5km` | 42 | `0.9286` `[0.8099, 0.9754]` | 1 *(insufficient)* | `0.0000` *(0/1)* | `0.0714` | `-0.0238` |
| | `NearCoast_5-15km` | 42 | `0.9762` `[0.8768, 0.9958]` | 1 *(insufficient)* | `1.0000` *(1/1)* | `0.0238` | `+0.0238` |
| | `Inland_>=15km` | 198 | `0.9394` `[0.8971, 0.9650]` | 21 *(small)* | `0.7619` | `0.0606` | `+0.0101` |
| **Unit Type** | `VILLAGE` (DK/Udupi) | 84 | `0.9405` `[0.8681, 0.9743]` | 0 | `N/A` | `0.0595` | `-0.0119` |
| | `TOWN` (DK/Udupi) | 6 *(small)* | `1.0000` `[0.6097, 1.0000]` | 0 | `N/A` | `0.0000` | `0.0000` |
| | `UNRECORDED_UK` | 192 | `0.9427` `[0.9003, 0.9677]` | 23 | `0.7391` | `0.0573` | `+0.0156` |

### 5.5 Champion (`v1.0.0`) vs. Challenger (`v1.1.0-candidate`) District Comparison (`Test N=282`)

| Model | Overall Acc | DK Acc (`n=59`) | Udupi Acc (`n=31`) | UK Acc (`n=192`) | UK `Low` Recall (`n=23`) | UK `ord_bias` |
|---|---:|---:|---:|---:|---:|---:|
| Champion `v1.0.0` | `0.9433` | `0.9322` | `0.9677` | `0.9427` | `0.7391` | `+0.0156` |
| Challenger `v1.1.0-candidate` (`class_weight="balanced"`) | `0.9043` | `0.9153` | `0.9355` | `0.8958` | **`0.9565`** (`22/23`) | `-0.0833` *(conservative)* |

---

## 6. Uttara Kannada Investigation

Inspection of `data/processed/unified_village_preparedness_v2.parquet`, `src/integration/join_preparedness_archetypes.py`, and `src/integration/decision_matrix.py` explains **why** Uttara Kannada behaves differently across the platform:

1. **Structural Vulnerability Reality:** Across all `1,879` units, Uttara Kannada has substantially weaker baseline infrastructure and medical access than DK and Udupi:
   - Mean AHP preparedness score: **Uttara Kannada `50.06`** (`min=20.14`, `std=9.52`) vs **Dakshina Kannada `61.06`** (`min=38.44`) vs **Udupi `65.04`** (`min=46.66`).
   - Mean distance to nearest hospital: **Uttara Kannada `69.08 km`** vs **DK `37.86 km`** vs **Udupi `25.40 km`**.
   - Mean `score_medical`: **UK `43.11`** vs **DK `65.86`** vs **Udupi `71.12`**.
   - Mean population per unit: **UK `804.5`** (small, dispersed Western Ghats/interior villages) vs **DK `2,944.2`** vs **Udupi `3,333.2`**.
2. **Concentration of Critical Units:** `153` of the `155` `BAND_1_CRITICAL` (`Low` tier) units (`98.7%`) and `686` of `829` `BAND_2_SPECIALIZED` units (`82.8%`) are in Uttara Kannada.
3. **K-Means Coverage Gap (`PARTIAL`):** `coastal-vulnerability-kmeans` (`N=622`) was trained and scoped strictly to Dakshina Kannada (`369`) and Udupi (`253`). All `1,257` Uttara Kannada units are flagged `UNASSIGNED_OUT_OF_STUDY_AREA` and handled via deterministic 3-trigger fallback (`dist_coast_km < 5.0`, `score_shelters < 20.0`, `score_medical < 35.0`). While preventing out-of-domain cluster extrapolation is methodologically defensible (`docs/DECISION_SUPPORT_ENGINE.md#L62-L63`), it also leaves `unit_type` (`VILLAGE`/`TOWN`) `NaN` for all `1,257` Uttara Kannada records because `unit_type` was only joined from the clustering dataset (`join_preparedness_archetypes.py#L139`).
4. **Surrogate Risk:** Because `v1.0.0` misclassifies `6/23` Uttara Kannada `Low` test units upward as `Medium` (`ord_bias = +0.2609`), the AHP non-downgrading safeguard in `api/routers/models.py#L167-L172` is essential and must remain enforced whenever `area_id` is supplied—**however, when raw `features` are passed without `area_id`, no AHP ground truth is available to override upward `Medium` misclassifications!**

---

## 7. Fairness Threshold Enforcement Assessment (`GAP`)

### 7.1 Trace of `inter_district_mae_gap_max: 5.0`
- **Configuration:** Present in `configs/model_quality_gates.json` line 22 under `classification.thresholds.inter_district_mae_gap_max: 5.0`.
- **Evaluation Code:** **NOT referenced** in `src/models/quality_checks.py` (`QualityGateRunner`), `src/evaluation/model_quality_pipeline.py`, `src/models/champion_challenger.py`, or `src/models/retraining_trigger.py`.
- **CI & Tests:** **NOT referenced** in `.github/workflows/ci-cd.yml`, `tests/test_model_quality_gates.py`, or any test file.
- **Model Promotion:** **NOT enforced** during `QualityGateRunner.run_all()` or `LocalModelRegistry.promote_model()`.
- **Verdict:** **Documented/configured only; completely UNUSED (`GAP`).**

### 7.2 Why `inter_district_mae_gap_max: 5.0` Cannot Be Directly Applied As-Is
An MAE gap of `5.0` is calibrated for a `0–100` continuous regression score (`preparedness_score`, explored in `notebooks/02_Baseline_Models.ipynb`), whereas the deployed model (`village-preparedness-classifier`) outputs 3 discrete classes (`Low`, `Medium`, `High`) and probability vectors.

### 7.3 Recommended Enforcement Design (Design Only — Not Implemented)
1. **Replace or Split into Classifier-Native Fairness Gates in `configs/model_quality_gates.json`:**
   - `inter_district_accuracy_gap_max`: e.g., `<= 0.08` across districts with `N >= 30`.
   - `inter_district_ord_mae_gap_max`: e.g., `<= 0.10` tiers across districts with `N >= 30`.
   - `inter_district_ece_gap_max` / `brier_gap_max`: e.g., `<= 0.08`.
   - `subgroup_min_support_for_gating`: `30` (explicitly mark subgroups with `n < 30`, such as DK/Udupi `Low`, as `INSUFFICIENT_SUPPORT_WARNING` rather than silently passing or failing on `0` samples).
   - `scst_quartile_accuracy_gap_max` & `scst_q4_low_recall_min`: ensure highest-vulnerability SC/ST quartile (`Q4`) does not suffer elevated false-negative (`Low` $\rightarrow$ `Medium`) rates.
2. **Wire into `QualityGateRunner` (`src/models/quality_checks.py`) and `evaluate_candidate_quality_gates()` (`src/models/champion_challenger.py`)** so any candidate promotion is blocked on subgroup gate breaches.

---

## 8. Explainability Assessment

| Capability | Current Implementation | Status | File References |
|---|---|---|---|
| Deterministic AHP decomposition | 5 domain sub-scores (`score_medical`, `score_shelters`, `score_infrastructure`, `score_early_warning`, `score_socioeconomic`), composite `preparedness_score`, and priority band justification returned by API and assistant tools. | **PASS** | `src/integration/decision_matrix.py`, `src/assistant/tools/decision.py`, `api/routers/communities.py` |
| Deterministic rule-based advisories | 18 threshold-grounded rules (`eligibility_rule` + `supporting_evidence`) with missing-data fallback (`ADV_DATA_INCOMPLETE`). | **PASS** | `src/integration/decision_matrix.py#L158-L250` |
| Surrogate prediction confidence & boundary flag | Returns `probabilities`, `confidence_score`, `is_boundary_case`, `ahp_agreement`, and `operational_precedence_note`. | **PARTIAL** | `api/routers/models.py#L143-L205` |
| Runtime feature attributions (`coef_` / SHAP / LIME) | **Absent.** `shap` and `lime` are not installed (`docker/requirements-api.txt`, `requirements.txt`). Even though `LogisticRegression` has exact linear log-odds contributions (`coef_ * RobustScaler(x)`), neither per-prediction attributions nor global coefficients are exposed by `RegisteredModelContainer`, `POST /api/models/predict`, or the frontend. | **GAP** | `api/schemas/models.py`, `src/models/load_registered_model.py`, `docker/requirements-api.txt` |
| Offline feature importance | Random Forest MDI (`feature_importances_`) plotted once in `02_Baseline_Models.ipynb` (`fig_16_feature_importance.png`); `permutation_importance` imported on line 57 but unused. | **PARTIAL** | `src/models/generate_models_notebook.py#L57`, `#L492-L534` |
| K-Means cluster assignment explanations | Static archetype descriptions + dimension means; no per-community distance-to-centroid breakdown at inference time. | **PARTIAL** | `src/models/clustering.py`, `api/routers/analytics.py#L126-L161` |

---

## 9. Privacy and Data Governance Assessment

| Dimension | Finding | Status | Evidence |
|---|---|---|---|
| Personal / Sensitive Fields in Source Data | Source datasets (`Census 2011 DCHB`, `SHRUG`, `MoHFW` facility directories, `KGIS` gauges) contain **aggregate community totals** (`total_population`, `sc_population`, `st_population`, `sc_share`, `st_share`) and public facility coordinates—**no individual-level PII** (names, Aadhaar, phone numbers, addresses of citizens). | **PASS** | `src/data/census.py`, `src/data/healthcare.py`, `data/processed/*.parquet` |
| Data Minimization in Telemetry & Logs | `RequestIDMiddleware` omits client IPs, query strings, headers, and feature payloads; Prometheus labels are bounded to allowlists; `slm_wandb.py` strips raw user chat strings/answers. | **PASS** | `api/middleware/request_id.py`, `src/monitoring/prometheus_metrics.py`, `src/tracking/slm_wandb.py#L29-L60` |
| Retention & Deletion Procedures | **Not implemented.** No TTL, rotation, archival, or purge policies exist for `logs/`, `reports/model_monitoring/`, `reports/slm_evaluation/`, `wandb/`, `cyclone_prometheus_data`, or `cyclone_grafana_data`. | **GAP** | `docker-compose.yml`, `src/monitoring/` |
| Persistent Audit Trail | **Not implemented.** `docs/phase3/governance.md#L81` lists an append-only JSONL/SQLite prediction and registry lifecycle audit log as "Proposed", not built. | **GAP** | `docs/phase3/governance.md#L79-L82`, `docs/phase3/README.md#L42` |
| Access Controls | **Partial.** B1B added `MLOPS_ADMIN_TOKEN` on `POST /api/mlops/slm/evaluations/run`, localhost bindings on internal ports, and Grafana auth. All `GET /api/*`, `GET /api/mlops/*`, `POST /api/models/predict`, and `POST /api/assistant/chat` remain unauthenticated via Cloudflare Tunnel. | **PARTIAL** | `api/main.py`, `api/routers/slm.py`, `deployment/nginx/nginx.conf` |
| Data Licensing & Source Attribution | `src/data/provenance.py` & `reports/data_inventory.md` document sources (`ORGI Census 2011`, `MoHFW GODL`, `KGIS`, `Natural Earth CC0`, `SHRUG CC BY-NC-SA 4.0`, `Disaster Advances`). **Note:** `SHRUG` carries `CC BY-NC-SA 4.0` (NonCommercial-ShareAlike), and several `license`/`download_date` fields are marked `"needs verification"` / `"unknown"`. | **PARTIAL** | `src/data/provenance.py#L16-L246`, `reports/data_manifest.json` |
| Regulatory Posture (GDPR / CCPA) | **Not compliant / Not assessed.** No DPIA, privacy notice, lawful-basis record, DSAR export/erasure workflow, or chat-input PII scrubbing exists. Regulatory applicability is limited by aggregate public datasets, **not** by implemented GDPR/CCPA controls. | **GAP** | `reports/risk_assessment_report.md` (lacks privacy/DPIA section) |

---

## 10. Prioritized Remediation Recommendations

### P0 — Governance & Integrity Corrections (High Priority, Low Risk)
1. **Reconcile `models/model_registry.json` Metadata:** Update `village-preparedness-classifier:v1.0.0` (`samples_total: 1879`, `split_ratio: "70/15/15 train/val/test"`, clarify `uncalibrated` probabilities), register `kmeans_k4_model.joblib` / `kmeans_scaler.joblib` / `kmeans_metadata.json` under `coastal-vulnerability-kmeans:v1.0.0` with `silhouette: 0.3348` and `inertia: 1015.7314`, and add `git_commit_sha` tracking to registry entries.
2. **Replace Unused `inter_district_mae_gap_max: 5.0` with Enforced Classifier Fairness Gates:** Implement district, `unit_type`, and `sc_st` quartile fairness checks (with explicit `min_support >= 30` handling) in `src/models/quality_checks.py` and `src/models/champion_challenger.py`.
3. **Implement Append-Only Audit Trail & Retention Policy:** Write structured non-PII prediction & registry lifecycle audit logs (JSONL/SQLite) and define/automate retention TTLs for logs, reports, and Prometheus/W&B artifacts.

### P1 — Explainability, Calibration & Bias Mitigation
4. **Expose Exact Linear Feature Attributions at Inference Time:** Add exact per-prediction log-odds contributions (`coef_ * x_scaled`) + top-k positive/negative drivers to `RegisteredModelContainer` and `POST /api/models/predict` (zero heavy dependencies, `O(26)` flops), plus global `coef_` summaries and K-Means distance-to-centroid breakdowns.
5. **Evaluate Calibration & Challenger Trade-Off (`v1.0.0` vs `v1.1.0-candidate`):** Present the `Low`-tier recall (`0.7391` vs `0.9565`) vs overall accuracy (`0.9433` vs `0.9043`) trade-off to disaster management stakeholders with ECE/reliability diagrams before any promotion decision.
6. **Reconstruct `modelling_dataset.parquet` & `master_village_preparedness.parquet` Lineage:** Port the external `01_EDA.ipynb` feature pipeline into versioned scripts under `src/` (or formally archive SHA-256-pinned upstream provenance) and populate `unit_type` for Uttara Kannada (`1,257` units).

### P2 — Privacy, Licensing & Operational Completeness
7. **Publish DPIA / Privacy Risk Assessment & K-Means Model Card:** Document chat-input privacy boundaries (including PII filtering/non-retention guarantees), resolve `"needs verification"` raw licenses (notably SHRUG `CC BY-NC-SA 4.0` non-commercial constraint), and publish `coastal-vulnerability-kmeans` model card.
8. **Refresh `reports/data_manifest.json`:** Re-run inventory manifest generation cleanly if raw files have changed since `2026-10-22` (only after approval).

---

## 11. Risks, Limitations & Questions Requiring Human Decisions

1. **Champion (`v1.0.0`) vs. Challenger (`v1.1.0-candidate`) Trade-Off:** Does DDMA operational policy prefer Champion `v1.0.0` (`94.33%` overall accuracy, `73.91%` `Low` recall, `+0.2609` upward bias on `Low` units) or Challenger `v1.1.0-candidate` (`90.43%` overall accuracy, `95.65%` `Low` recall, conservative `-0.0833` bias in UK)?
2. **Raw `features` Requests Without `area_id`:** When `POST /api/models/predict` receives raw `features` without `area_id`, no AHP ground truth is available to prevent upward `Low` $\rightarrow$ `Medium` misclassification. Should raw-feature mode attach an explicit `Low`-probability safety threshold (e.g., flag if `P(Low) >= 0.20`)?
3. **SHRUG `CC BY-NC-SA 4.0` Licensing Scope:** Does any intended government/operational deployment of `cyclone-preparedness-assistant` trigger NonCommercial restrictions under SHRUG v2.1's `CC BY-NC-SA 4.0` license?
4. **Uttara Kannada Unassigned Archetypes:** Should Uttara Kannada (`1,257` units) remain permanently `UNASSIGNED_OUT_OF_STUDY_AREA` under the 3-trigger fallback, or should an expanded 3-district clustering study be commissioned?
5. **External `modelling_dataset.parquet` Lineage:** Can the upstream `cyclone-preparedness` (`01_EDA.ipynb`) pipeline be imported into this repo for full raw-to-model reproducibility?

---

## 12. Read-Only Integrity Verification (Post-Audit)

Verified immediately prior to closing this audit:
- **Branch & HEAD:** `integration/phase3-monitoring` at `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6` (unchanged).
- **Stage O1 Uncommitted Files:** Untouched (`orchestrator.py` SHA-256 `42d317c61a37f1c677b551c698b9ef4c8e06f9668cb02885260638e441e8d8ba`, `test_slm_sprint2_routing.py` SHA-256 `3e34a4e9d58ca108efaa0ac30380a9ac15f7e79f9c1c73781e0ed66a5def7598`).
- **`.github/workflows/manual-deploy.yml` & `AUTO_CD_ENABLED`:** Untouched.
- **Docker Containers & Volumes:** No containers started, stopped, or restarted; all persistent volumes (`cyclone_wandb_cache`, `cyclone_monitoring_reports`, `cyclone_prometheus_data`, `cyclone_grafana_data`) untouched.
