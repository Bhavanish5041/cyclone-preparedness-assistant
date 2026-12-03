# Phase 3 Stage 1: Baseline / Reference Statistics Persistence

This document describes the versioned, reproducible baseline reference artifacts implemented for **Phase 3 Drift Monitoring (Stage 1)** in `cyclone-preparedness-assistant`.

---

## 1. Persisted Baseline Artifacts

| Model | Artifact Path | Reference Population | Features | Schema Version |
| :--- | :--- | :--- | :--- | :--- |
| `village-preparedness-classifier` (`v1.0.0`) | [village-preparedness-classifier_v1.0.0_baseline.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/baselines/village-preparedness-classifier_v1.0.0_baseline.json) | Stratified 70% training split (`N=1,315` of `1,879` rows) | 26 canonical features (`23` numerical, `3` categorical) + 3 class probabilities (`High`, `Low`, `Medium`) | `1.0.0` |
| `coastal-vulnerability-kmeans` (`v1.0.0`) | [coastal-vulnerability-kmeans_v1.0.0_baseline.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/baselines/coastal-vulnerability-kmeans_v1.0.0_baseline.json) | Dakshina Kannada & Udupi study area (`N=622`; `1,257` Uttara Kannada units excluded) | 4 normalized spatial dimensions (`dim_healthcare_deficit`, `dim_demographic_vulnerability`, `dim_infrastructure_deficit`, `dim_coastal_exposure`) | `1.0.0` |

Both artifacts are strictly isolated from existing model binaries, `models/logistic_regression_metadata.json`, `models/render_artifact/`, and `models/model_registry.json`, preserving all existing SHA256 checksums.

---

## 2. How the Reference Baselines Were Generated

1. **Generator Module & CLI:**
   - Core implementation: [baseline_reference.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/baseline_reference.py)
   - Reproducible CLI: [generate_baseline_reference.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/generate_baseline_reference.py)
2. **Classifier Split Verification (`N=1,315`):**
   - Loads [modelling_dataset.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet) (`1,879` rows) and [logistic_regression_metadata.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json).
   - Verifies that `split_indices.train` (`1,315`), `split_indices.val` (`282`), and `split_indices.test` (`282`) are non-empty, pairwise disjoint, sum to `1,879`, and reproduce `make_70_15_15_splits(..., random_state=42)` in [train_and_serialize_logistic_model.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/train_and_serialize_logistic_model.py) identically.
   - Raises immediately if `split_indices` is missing or mismatched—never substitutes the full `1,879`-row dataset, and strictly excludes `val` and `test` records.
3. **Computed Statistics & PSI Histograms:**
   - **Numerical features (`23`) & class probabilities (`High`, `Low`, `Medium`):** `count`, `missing_count`, `mean`, `std` (`ddof=1`), `population_std` (`ddof=0`), `median`, `min`, `max`, `q25`, `q75`, `iqr`, and 10-bin reference quantile `psi_histogram` (`bin_edges`, `counts`, `proportions`, `epsilon_smoothing=1e-4`) matching [`compute_psi`](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/model_quality.py#L548-L582).
   - **Categorical/binary features (`3`):** `has_pucca_road`, `has_major_district_road`, `bus_connectivity` exact category counts and proportions.
   - **Target & prediction distributions:** Training split AHP tier counts (`High: 416`, `Low: 109`, `Medium: 790`) and predicted class probabilities from `models/logistic_regression_tier.joblib`, cross-verified against [village_preparedness_probabilities.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/village_preparedness_probabilities.parquet) (`max_abs_diff = 0.0`).
4. **Separate K-Means Baseline (`N=622`):**
   - Built strictly from [coastal_prioritization_baseline.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/coastal_prioritization_baseline.parquet) using `models/kmeans_scaler.joblib` and `models/kmeans_k4_model.joblib`, verified 100% consistent with [coastal_vulnerability_archetypes.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/coastal_vulnerability_archetypes.parquet) (`{0: 130, 1: 82, 2: 161, 3: 249}`).

---

## 3. Known Registry Provenance Discrepancy (Documented, Not Mutated)

- [model_registry.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/model_registry.json) for `village-preparedness-classifier` (`v1.0.0`) records `provenance.samples_total = 1410` and `split_ratio = "80/10/10 train/val/test"`.
- In contrast, [modelling_dataset.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet), [logistic_regression_metadata.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json), [model_quality_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json), and `v1.1.0-candidate` all establish **`1,879` total rows** with a **`70/15/15` stratified split** (`train=1,315`, `val=282`, `test=282`).
- Per Stage 1 integrity rules, `models/model_registry.json` was **not modified**; instead, the discrepancy is explicitly recorded inside `dataset_provenance.registry_provenance_discrepancy_note` in the classifier baseline artifact and surfaced as a validation warning.

---

## 4. How These Baselines Will Be Used in Future Drift Stages

- **Data Drift (PSI & Histogram Comparison):** Incoming production feature batches can be compared directly against persisted `psi_histogram.bin_edges` and `psi_histogram.counts` without needing full access to raw training rows or `split_indices` (particularly important in `render_artifact` deployments where `split_indices` are stripped).
- **Prediction Drift:** Incoming predicted class probabilities (`prob_high`, `prob_low`, `prob_medium`) and tier shares can be evaluated against `reference_prediction_probabilities` using PSI and class-share divergence.
- **Provenance Gating:** Before running drift comparisons, `validate_classifier_baseline_artifact()` and `validate_kmeans_baseline_artifact()` verify model version, artifact SHA256s, and source dataset SHA256s so stale or mismatched baselines are rejected explicitly.

---

## 5. How to Regenerate & Validate

```bash
.venv/bin/python scripts/generate_baseline_reference.py
.venv/bin/pytest tests/test_baseline_reference.py -v
```

To generate with a pinned UTC timestamp for byte-identical verification:

```bash
.venv/bin/python scripts/generate_baseline_reference.py --timestamp-utc "2026-12-01T00:00:00+00:00"
```
