# Phase 3 Chronological Experiment Log

This log records all Phase 3 engineering sprints and empirical experiments in chronological order. All metrics, sample counts, and paths are derived directly from verified repository code, test runs, and generated JSON/Markdown artifacts.

---

## EXP-P3-S1: Observability Foundation (Structured JSON Logging & Primary Endpoint Prometheus Instrumentation)

- **Experiment / Sprint ID:** `EXP-P3-S1` (Phase 3 Sprint 1)
- **Date:** Executed during the current local session (`2026-11-27 UTC` / `2026-11-28 IST`, matching Sprint 2/3 artifact session timestamps; no separate persisted JSON timestamp artifact exists for Sprint 1).
- **Objective:** Close Sprint 1 observability gaps by wiring existing Prometheus inference metrics into `POST /api/models/predict` and converting plain-text FastAPI access/application logs into structured single-line JSON correlated by `X-Request-ID`.
- **Hypothesis / Question:** Can existing Prometheus helpers and `RequestIDMiddleware` provide full request-to-inference correlation and bounded-cardinality error/latency telemetry on the primary v2 prediction endpoint without altering AHP precedence, model behavior, or response headers?
- **Model & Dataset Used:** Loaded `village-preparedness-classifier` (`v1.0.0` local verified artifact) via FastAPI lifespan in [main.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/main.py) and `DecisionSupportService` (`1,879` units).
- **Methodology:**
  1. Instrumented `predict_model_tier` in [models.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/models.py) with `record_inference_success` and `record_inference_error` from [prometheus_metrics.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/prometheus_metrics.py).
  2. Added `StructuredJsonFormatter`, `configure_structured_logging()`, and async-safe `ContextVar` tracking (`request_id_ctx`, `request_method_ctx`, `request_path_ctx`) to [request_id.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/middleware/request_id.py), enabled in [main.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/main.py).
  3. Removed client IP, query string, headers, request payloads, and raw exception strings from emitted logs.
- **Scenario Definitions (Verification Cases):**
  - Success inference via `area_id` (`Tallur`).
  - Not-found error (`404`), validation errors (`422` empty body and incomplete feature dict), unavailable model (`503`), and runtime inference failure (`500`).
  - Custom `X-Request-ID` propagation and auto-generated `req_<hex12>` IDs with `X-Process-Time` headers.
- **Configuration & Seed:** Not stochastic (deterministic instrumentation & unit/integration checks).
- **Metrics Collected:** `cyclone_http_requests_total`, `cyclone_http_request_duration_seconds`, `cyclone_model_inference_requests_total`, `cyclone_model_inference_duration_seconds`, `cyclone_model_inference_errors_total`, `cyclone_model_predictions_tier_total`, `cyclone_model_boundary_cases_total`, `cyclone_model_ahp_disagreements_total`; structured JSON log fields (`timestamp`, `level`, `logger`, `message`, `request_id`, `method`, `path`, `status_code`, `duration_ms`, `error_type`).
- **Results:**
  - `POST /api/models/predict` increments success, latency histogram, tier, and AHP agreement counters on 200 responses, and classifies `model_unavailable`, `validation_error`, `not_found`, and `runtime_error` on failure paths.
  - `X-Request-ID` and `X-Process-Time` headers preserved; JSON logs emit `request_id`, `method`, `path`, `status_code`, and `duration_ms` across both `api_access` and downstream `api_models` loggers.
  - Targeted test suite passed (`47 passed` across 4 test files; `flake8` critical syntax/undefined checks exited `0`).
- **Observations:** FastAPI mounts `models_router` at prefix `/api`, while Starlette's matched `APIRoute.path` resolves as `/models/predict` in `get_normalized_endpoint()` (bounded static route template), whereas `RequestIDMiddleware` logs `request.url.path` (`/api/models/predict`).
- **Limitations:** Does not add Prometheus drift/retraining gauges, Grafana dashboards, or persistent file-based audit trails (deferred to later sprints).
- **Decisions Made:** Reused `prometheus_metrics.py` without modifying metric definitions or label schemas; used Python `contextvars` in `RequestIDMiddleware` so downstream loggers automatically inherit `request_id` without changing function signatures.
- **Generated Artifacts:** Code & tests in [models.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/models.py), [request_id.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/middleware/request_id.py), [main.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/main.py), [test_prometheus_observability.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_prometheus_observability.py), [test_structured_logging.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_structured_logging.py).
- **Tests Performed:** `.venv/bin/pytest tests/test_prometheus_observability.py tests/test_structured_logging.py tests/test_api_v2_inference_and_lifecycle.py tests/test_api_model_inference.py -v` (`47 passed`); `flake8` (`0` errors).
- **Status:** **Completed** — [Full Report](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint1_observability.md).

---

## EXP-P3-S2: Synthetic Production Drift Simulation & Monitoring

- **Experiment / Sprint ID:** `EXP-P3-S2` (Phase 3 Sprint 2)
- **Date:** `2026-11-27T19:51:26.139472+00:00` (recorded in [drift_simulation_summary.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/drift_simulation_summary.json)).
- **Objective:** Build a reproducible synthetic production-data generator over the canonical 26-feature schema and evaluate five documented drift/data-quality scenarios using the existing statistical and Evidently AI monitoring infrastructure.
- **Hypothesis / Question:** Does the existing `ModelQualityMonitor` + `EvidentlyReportGenerator` stack reliably distinguish steady-state synthetic traffic from sudden, gradual, missingness, and cyclone-inspired covariate shifts without false alarms on baseline data?
- **Model & Dataset Used:** Reference baseline = training split (`split_indices["train"]`, $N=1,315$) of [modelling_dataset.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet) using the 26 canonical features in [logistic_regression_metadata.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json). No model predictions were modified.
- **Methodology:** Generated $N=500$ synthetic rows per scenario via `SyntheticDriftGenerator` (`seed=42`) and evaluated each batch against the $N=1,315$ training reference using `FeatureSchemaValidator`, `ModelQualityMonitor.run_monitoring_cycle()`, `compute_data_drift()` (2-sample KS at $\alpha=0.05$, Wasserstein, 33% feature-share threshold), `compute_psi()`, and `EvidentlyReportGenerator` (Evidently `0.7.23` `DataQualityPreset` and `DataDriftPreset`).
- **Scenario Definitions:** `baseline_no_drift` (i.i.d. bootstrap), `sudden_covariate_drift` (12 coastal/demographic features shifted), `gradual_covariate_drift` (11 infrastructure/access features ramped linearly $\alpha \in [0, 1]$), `missingness_data_quality_degradation` (12%–20% `NaN`s across 6 columns + sensor noise on 2 columns), `synthetic_cyclone_impact_shift` (SYNTHETIC stress shift across 14 transport/shelter/gauge/CVI features).
- **Configuration & Seed:** `seed=42`, `n_samples=500`, `reference_sample_size=1315`, `alpha=0.05`, native `drift_threshold=0.33`.
- **Metrics Collected:** `schema_valid`, `null_counts`, `drifted_features_count`, `drift_share`, `dataset_drift_detected`, per-feature KS statistic, p-value, Wasserstein distance, PSI, and Evidently `DatasetSummaryMetric` / `DatasetDriftMetric`.
- **Results:**
  - `baseline_no_drift`: valid=`True`, nulls=`0`, native drifted=`0/26` (`0.0%`, alert=`False`, max PSI=`0.036222`), Evidently drifted=`2/26` (`dataset_drift=False`).
  - `sudden_covariate_drift`: valid=`True`, nulls=`0`, native drifted=`12/26` (`46.15%`, alert=`True`, max PSI=`13.043876`), Evidently drifted=`12/26` (`dataset_drift=False` under Evidently's default 50% preset threshold).
  - `gradual_covariate_drift`: valid=`True`, nulls=`0`, native drifted=`11/26` (`42.31%`, alert=`True`, max PSI=`1.631673`; windows `t1=9/26` `34.62%` → `t2=10/26` `38.46%` → `t3=11/26` `42.31%`), Evidently drifted=`10/26`.
  - `missingness_data_quality_degradation`: valid=`False`, nulls=`514` cells across 6 columns, native drifted=`2/26` (`7.69%`, alert=`False`, max PSI=`1.452664`), Evidently `number_of_missing_values=514`.
  - `synthetic_cyclone_impact_shift` *(SYNTHETIC)*: valid=`True`, nulls=`0`, native drifted=`14/26` (`53.85%`, alert=`True`, max PSI=`12.705363`), Evidently drifted=`14/26` (`dataset_drift=True`).
- **Observations:** `ModelQualityMonitor.run_monitoring_cycle()` skips `compute_data_drift` when `schema_validation.is_valid` is `False`; calling `compute_data_drift` directly on non-null values ensures missingness batches still report per-feature drift alongside schema rejection. Evidently's default `DataDriftPreset` uses a `0.50` column-share threshold vs `0.33` in `compute_data_drift`.
- **Limitations:** All comparison batches are synthetic simulations, not real observed traffic or real cyclone impacts. Distributional shift alone does not measure model accuracy degradation.
- **Decisions Made:** Added pandas 3.x `infer_dtype_from_object` compatibility shim in [src/monitoring/__init__.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/__init__.py) so Evidently runs cleanly in standalone CLI scripts as well as pytest; isolated outputs under [reports/phase3_drift_simulation/](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/drift_simulation_summary.json).
- **Generated Artifacts:** [drift_simulation_summary.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/drift_simulation_summary.json), [drift_simulation_report.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_drift_simulation/drift_simulation_report.md), 5 per-scenario JSONs, and 20 Evidently HTML/JSON files.
- **Tests Performed:** `.venv/bin/python scripts/run_phase3_drift_simulation.py --seed 42 --n-samples 500` (exit `0`); `.venv/bin/pytest tests/test_phase3_synthetic_drift.py tests/test_model_quality_monitoring.py -v` (`29 passed`); `flake8` (`0` errors).
- **Status:** **Completed** — [Full Report](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint2_drift_simulation.md).

---

## EXP-P3-S3: Controlled Model Performance Degradation Experiments

- **Experiment / Sprint ID:** `EXP-P3-S3` (Phase 3 Sprint 3)
- **Date:** `2026-11-27T19:56:26.553148+00:00` (recorded in [degradation_experiment_results.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_degradation/degradation_experiment_results.json)).
- **Objective:** Quantify how the production Logistic Regression surrogate classifier (`v1.0.0`) performs under baseline, valid-label covariate-shift, synthetic feature-perturbation, and strict-rejection missingness scenarios.
- **Hypothesis / Question:** How do accuracy, Macro F1, Low-tier recall, probability calibration, boundary ambiguity, and effective sample coverage behave across distribution shifts, feature perturbations, and missing data without silent imputation?
- **Model & Dataset Used:** `village-preparedness-classifier:v1.0.0` evaluated on `split_indices["test"]` ($N=282$; `High=90`, `Medium=169`, `Low=23`) of [modelling_dataset.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet) with `split_indices["train"]` ($N=1,315$) as drift reference.
- **Methodology:** Evaluated each scenario using `FeatureSchemaValidator`, row-level `RegisteredModelContainer.validate_and_align_input()` (strict rejection on nulls, no imputation), `RegisteredModelContainer.predict_detailed()`, `ModelQualityEvaluator`, and `compute_data_drift()`. Reported both valid-subset accuracy and `effective_coverage_accuracy` (`correct_valid / total_samples`).
- **Scenario Definitions:** `baseline_holdout_test` (unmodified $N=282$), `covariate_shift_hinterland_weighted` (5x weight for `dist_coast_km >= 15` or `road_connectivity_score <= 2.0`), `covariate_shift_coastal_weighted` (5x weight for `dist_coast_km < 15`), `feature_perturbation_moderate` (SYNTHETIC noise/connectivity shift, labels fixed), `feature_perturbation_severe` (SYNTHETIC severe infrastructure/distance/CVI shift, labels fixed), `missingness_data_quality_degradation` (8% `NaN`s across 6 columns, no imputation).
- **Configuration & Seed:** `seed=42`, `class_names=['High', 'Low', 'Medium']`.
- **Metrics Collected:** Accuracy, effective coverage accuracy, Macro/Weighted Precision, Recall, F1, per-tier metrics, Low-tier recall, confusion matrix, Brier scores, log loss, boundary case count/ratio, AHP agreement rate, valid/rejected sample counts, drift share, and deltas vs baseline.
- **Results:**
  - `baseline_holdout_test`: `282/282` valid, acc=`0.943262`, macro F1=`0.906023`, Low recall=`0.739130`, log loss=`0.149794`.
  - `covariate_shift_hinterland_weighted`: `282/282` valid, drift=`61.54%`, acc=`0.936170` (`-0.007092`), macro F1=`0.906941` (`+0.000918`), Low recall=`0.821429` (`+0.082298`).
  - `covariate_shift_coastal_weighted`: `282/282` valid, drift=`73.08%`, acc=`0.932624` (`-0.010638`), macro F1=`0.875934` (`-0.030089`), Low recall=`0.615385` (`-0.123746`, support `13`), log loss=`0.199366` (`+0.049572`).
  - `feature_perturbation_moderate` *(SYNTHETIC)*: `282/282` valid, acc=`0.890071` (`-0.053191`), macro F1=`0.851594` (`-0.054429`), Low recall=`0.869565`, boundary=`6.03%`, log loss=`0.250070`.
  - `feature_perturbation_severe` *(SYNTHETIC)*: `282/282` valid, acc=`0.397163` (`-0.546099`), macro F1=`0.317817` (`-0.588206`), Low recall=`1.000000`, log loss=`3.143858`.
  - `missingness_data_quality_degradation`: `175/282` valid, **`107` rejected (`37.94%`)**, valid-subset acc=`0.954286`, **`effective_coverage_accuracy=0.592199`** (`-0.351064`).
- **Observations:**
  1. High feature drift (`61.54%`–`73.08%`) under valid-label covariate shift does not guarantee overall accuracy collapse (`-0.007` to `-0.011`), yet `Low`-tier recall drops substantially (`-0.1237`) in coastal-weighted traffic.
  2. Discarding rejected missing-data rows makes valid-subset accuracy appear *higher* (`0.9543` vs `0.9433`) while masking a `37.94%` pipeline rejection outage (`effective_coverage_accuracy=0.5922`).
- **Limitations:** Held-out test split has only `23` `Low`-tier villages (all in Uttara Kannada; only `2` with `dist_coast_km < 15`), creating small-sample variance in coastal Low-tier recall; feature perturbations hold reference AHP labels fixed and test input sensitivity only.
- **Decisions Made:** Standardized `effective_coverage_accuracy` alongside valid-subset accuracy and separated `reports/phase3_degradation/` from Sprint 2 and Phase 2 reports.
- **Generated Artifacts:** [degradation_experiment_results.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_degradation/degradation_experiment_results.json), [degradation_experiment_report.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_degradation/degradation_experiment_report.md), [degradation_comparison.png](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_degradation/degradation_comparison.png).
- **Tests Performed:** `.venv/bin/python scripts/run_phase3_degradation_experiment.py --seed 42` (exit `0`); `.venv/bin/pytest tests/test_phase3_performance_degradation.py tests/test_model_quality.py -v` (`33 passed`); `flake8` (`0` errors).
- **Status:** **Completed** — [Full Report](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint3_performance_degradation.md).

---

## EXP-P3-S4: Retraining Trigger & Controlled Champion vs Challenger

- **Experiment / Sprint ID:** `EXP-P3-S4` (Phase 3 Sprint 4)
- **Date:** `2026-11-27T20:11:44.424045+00:00` (recorded in [champion_challenger_comparison.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/champion_challenger_comparison.json)).
- **Objective:** Implement a decoupled retraining trigger policy engine and a leakage-free Champion (`v1.0.0`) vs Challenger (`v1.1.0-candidate`) evaluation, quality-gate verification, and candidate registry staging workflow.
- **Hypothesis / Question:** Can policy rules cleanly separate drift-only, data-quality, synthetic-stress, and valid-label degradation signals, and can a validation-selected Challenger improve `Low`-tier recall without mutating Champion `v1.0.0` or leaking the held-out test split?
- **Model & Dataset Used:** Champion `village-preparedness-classifier:v1.0.0` vs Challenger `v1.1.0-candidate` (`RobustScaler + LogisticRegression(C=1.0, class_weight="balanced")`) on [modelling_dataset.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet) (`train=1,315`, `val=282`, `test=282`).
- **Methodology:** Evaluated 11 structured `MonitoringSignalInput` payloads (via Sprint 2/3 report adapters) with `RetrainingPolicyEngine`; trained 6 candidate configurations strictly on `train`, froze the winner solely on `val`, evaluated Champion vs Challenger once on `test`, verified all 11 candidate quality gates against [model_quality_gates.json](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json), registered `v1.1.0-candidate` (`status="candidate"`), and tested rollback on an isolated registry copy.
- **Scenario Definitions:** Trigger evaluation across 5 Sprint 2 + 6 Sprint 3 monitoring signals; Champion vs Challenger paired comparison on `val` and `test`.
- **Configuration & Seed:** `seed=42`, `challenger_version="v1.1.0-candidate"`, `auto_promote_permitted=False`, `human_approval_required=True`.
- **Metrics Collected:** Accuracy, Macro/Weighted F1, Low-tier recall, Log loss, Brier scores, AHP agreement/disagreement counts, boundary-case ratio, schema coverage, confusion matrices, quality gates, and Champion SHA256 hashes.
- **Results:**
  - Trigger engine (`11` signals): `1` `RETRAIN_CANDIDATE_WITH_HUMAN_REVIEW` (`sprint3::covariate_shift_coastal_weighted`), `2` `DATA_REMEDIATION_AND_PIPELINE_FIX`, `4` `INVESTIGATE_DRIFT_AND_MONITOR` (drift alone), `1` `STRESS_TEST_SENSITIVITY_ALERT_ONLY`, `3` `NO_ACTION_HEALTHY`.
  - Champion `v1.0.0` test: acc=`0.943262`, macro F1=`0.906023`, weighted F1=`0.942247`, Low recall=`0.739130`, log loss=`0.149794`, AHP disagreements=`16`, boundary=`0.024823`.
  - Challenger `v1.1.0-candidate` test: acc=`0.904255` (`-0.039007`), macro F1=`0.860751` (`-0.045271`), weighted F1=`0.909327` (`-0.032920`), Low recall=`0.956522` (`+0.217391`), log loss=`0.196403` (`+0.046610`), AHP disagreements=`27` (`+11`), boundary=`0.028369` (`+0.003546`).
  - Quality gates: `PASS` (`11/11`, `PROMOTION_ELIGIBLE_PENDING_HUMAN_APPROVAL`); Champion hashes & `active_version="v1.0.0"` unchanged; isolated rollback `v1.0.0 → v1.1.0-candidate → v1.0.0` passed.
- **Observations:** `class_weight="balanced"` lifts `Low`-tier recall from `73.9%` (`17/23`) to `95.7%` (`22/23`) while increasing `Medium→Low` predictions (`16` units), creating a clear precision-vs-safety trade-off requiring human review.
- **Limitations:** Held-out `test` split has only `23` `Low`-tier samples; Sprint 2/3 trigger inputs come from experimental/synthetic reports rather than live production traffic.
- **Decisions Made:** Kept `v1.0.0` as active Champion, registered `v1.1.0-candidate` strictly as `candidate`, and verified SHA256 integrity on candidate files.
- **Generated Artifacts:** [retraining_trigger_report.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/retraining_trigger_report.json), [champion_challenger_comparison.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/champion_challenger_comparison.json), [candidate_quality_gate_report.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/candidate_quality_gate_report.json), [sprint4_retraining_summary.md](file:///home/bhavanish/cyclone-preparedness-assistant/reports/phase3_retraining/sprint4_retraining_summary.md).
- **Tests Performed:** `.venv/bin/python scripts/run_phase3_retraining_workflow.py --seed 42` (exit `0`); `.venv/bin/pytest tests/test_phase3_retraining_and_challenger.py tests/test_local_model_registry.py tests/test_model_reproduction.py tests/test_model_quality_gates.py -v` (`33 passed`); `flake8` (`0` errors).
- **Status:** **Completed** — [Full Report](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/experiments/sprint4_retraining_challenger.md).

---

## EXP-P3-DRIFT-1: Baseline / Reference Statistics Persistence (Stage 1)

- **Experiment / Sprint ID:** `EXP-P3-DRIFT-1` (Phase 3 Drift Monitoring Stage 1)
- **Date:** `2026-12-01` (verified UTC timestamp recorded in generated baseline JSON artifacts)
- **Objective:** Generate and validate versioned, reproducible reference baseline statistics artifacts for `village-preparedness-classifier` (`v1.0.0`) and `coastal-vulnerability-kmeans` (`v1.0.0`) without modifying model binaries, datasets, or registry manifests.
- **Hypothesis / Question:** Can reference feature statistics, PSI-compatible quantile histograms, categorical frequencies, and training prediction probability distributions be persisted deterministically from the verified 70% training split (`N=1,315`) while isolating K-Means (`N=622`) separately?
- **Model & Dataset Used:** `village-preparedness-classifier:v1.0.0` on verified `split_indices.train` (`N=1,315`) of [modelling_dataset.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet), and `coastal-vulnerability-kmeans:v1.0.0` on [coastal_prioritization_baseline.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/coastal_prioritization_baseline.parquet) (`N=622`).
- **Methodology:** Cross-verified `split_indices` against `make_70_15_15_splits(..., random_state=42)`, computed numerical statistics, 10-bin PSI quantile histograms matching `compute_psi()`, categorical frequencies, target class distribution, and `predict_proba` baseline statistics via [baseline_reference.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/baseline_reference.py) and [generate_baseline_reference.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/generate_baseline_reference.py).
- **Scenario Definitions:** Classifier reference split (`train`, `N=1,315`; `val=282` and `test=282` excluded) and separate K-Means study-area population (`N=622`; `1,257` Uttara Kannada units excluded).
- **Configuration & Seed:** `seed=42`, `num_bins=10`, `epsilon_smoothing=1e-4`, `artifact_schema_version="1.0.0"`.
- **Metrics Collected:** Per-feature count, missing count, mean, std, median, min, max, quartiles, IQR, PSI bin edges/counts/proportions; categorical frequencies; class counts (`High=416`, `Low=109`, `Medium=790`); K-Means cluster proportions (`0=130`, `1=82`, `2=161`, `3=249`); SHA256 artifact/dataset checksums.
- **Results:** Classifier validation passed (`16` checks, `0` errors; `max_abs_diff_vs_parquet=0.0`); K-Means validation passed (`11` checks, `0` errors).
- **Observations:** Confirmed `models/model_registry.json` (`v1.0.0`) still records `samples_total=1410` and `split_ratio="80/10/10 train/val/test"`, conflicting with the verified `1,879`-row `70/15/15` split; preserved registry unmodified and logged the discrepancy inside the baseline artifact.
- **Limitations:** Offline reference baseline only; live prediction logging and sliding-window production drift comparison are deferred to later Phase 3 stages.
- **Decisions Made:** Isolated baselines under `models/baselines/` so existing model binaries, `models/render_artifact/`, and `models/model_registry.json` checksums remain untouched.
- **Generated Artifacts:** [village-preparedness-classifier_v1.0.0_baseline.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/baselines/village-preparedness-classifier_v1.0.0_baseline.json), [coastal-vulnerability-kmeans_v1.0.0_baseline.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/baselines/coastal-vulnerability-kmeans_v1.0.0_baseline.json), [baseline_reference_statistics.md](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/baseline_reference_statistics.md).
- **Tests Performed:** `.venv/bin/python scripts/generate_baseline_reference.py` (exit `0`); `.venv/bin/pytest tests/test_baseline_reference.py tests/test_model_quality_monitoring.py tests/test_phase3_synthetic_drift.py tests/test_phase3_performance_degradation.py tests/test_phase3_retraining_and_challenger.py tests/test_mlops_dashboard_api.py tests/test_local_model_registry.py tests/test_model_integrity_and_safeguards.py tests/test_model_reproduction.py -v` (`84 passed`, including `13` in `test_baseline_reference.py`); `flake8` (`0` errors).
- **Status:** **Completed** — [Baseline Reference Documentation](file:///home/bhavanish/cyclone-preparedness-assistant/docs/phase3/baseline_reference_statistics.md).

---

## Template for Future Phase 3 Experiments

Append new entries chronologically using this structure and add a matching detail report under `docs/phase3/experiments/`:

```markdown
## EXP-P3-S<N>: <Experiment Title>

- **Experiment / Sprint ID:** `EXP-P3-S<N>`
- **Date:** `<UTC ISO-8601 timestamp from generated artifact>`
- **Objective:** <What engineering or scientific capability is being tested>
- **Hypothesis / Question:** <Specific falsifiable question>
- **Model & Dataset Used:** <Exact artifact ID/version and dataset/split>
- **Methodology:** <Exact procedure and reused modules>
- **Scenario Definitions:** <List of scenarios / controls>
- **Configuration & Seed:** <Seed, thresholds, sample counts>
- **Metrics Collected:** <Exact metric names>
- **Results:** <Exact measured numbers without alteration>
- **Observations:** <Key empirical takeaways>
- **Limitations:** <Sample-size, synthetic-data, or scope caveats>
- **Decisions Made:** <Resulting engineering/governance decisions>
- **Generated Artifacts:** <Clickable file links>
- **Tests Performed:** <Exact commands and pass counts>
- **Status:** <Completed | Partial | Blocked>
```
