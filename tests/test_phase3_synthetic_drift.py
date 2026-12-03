"""Focused tests for Phase 3 Sprint 2: Synthetic Production Drift Simulation and Monitoring."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.monitoring.baseline_reference import DEFAULT_CLASSIFIER_BASELINE_PATH, compute_file_sha256
from src.monitoring.model_quality import (
    DEFAULT_METADATA_PATH,
    FeatureSchemaValidator,
    ModelQualityMonitor,
    load_model_metadata,
)
from src.monitoring.synthetic_drift import (
    DEFAULT_SCENARIO_ORDER,
    MAX_SYNTHETIC_EXPERIMENT_SAMPLE_SIZE,
    SCENARIO_SPECS,
    SYNTHETIC_EXPERIMENT_DISCLAIMER,
    SYNTHETIC_INDUCED_PROVENANCE,
    CorruptStoredExperimentError,
    InvalidExperimentIdError,
    SyntheticDriftExperimentStore,
    SyntheticDriftGenerator,
    SyntheticExperimentDependencyError,
    load_and_verify_classifier_baseline,
    load_reference_dataset,
    run_controlled_synthetic_drift_experiment,
    run_drift_simulation,
)


@pytest.fixture(scope="module")
def ref_bundle():
    ref_df, features, meta = load_reference_dataset()
    return ref_df, features, meta


def test_reproducibility_with_fixed_seed(ref_bundle):
    """Same seed produces identical synthetic batches; different seeds produce distinct batches."""
    ref_df, features, _ = ref_bundle
    gen_a = SyntheticDriftGenerator(ref_df, features, seed=42)
    gen_b = SyntheticDriftGenerator(ref_df, features, seed=42)
    gen_diff = SyntheticDriftGenerator(ref_df, features, seed=99)

    for scenario_id in DEFAULT_SCENARIO_ORDER:
        df_a, _ = gen_a.generate(scenario_id, n_samples=120)
        df_b, _ = gen_b.generate(scenario_id, n_samples=120)
        df_c, _ = gen_diff.generate(scenario_id, n_samples=120)

        pd.testing.assert_frame_equal(df_a, df_b)
        assert not df_a.equals(df_c), f"Scenario {scenario_id} did not vary with different seed"


def test_canonical_schema_compatibility_and_strict_ordering(ref_bundle):
    """Generated batches strictly match the 26-feature canonical schema and fit order."""
    ref_df, features, _ = ref_bundle
    validator = FeatureSchemaValidator(DEFAULT_METADATA_PATH)
    gen = SyntheticDriftGenerator(ref_df, features, seed=42)

    assert len(features) == 26
    for scenario_id in DEFAULT_SCENARIO_ORDER:
        batch_df, batch_meta = gen.generate(scenario_id, n_samples=200)
        assert list(batch_df.columns) == features
        assert batch_meta.feature_columns == features
        assert batch_meta.scenario.is_synthetic is True

        val_res = validator.validate(batch_df, strict_order=True)
        assert val_res.expected_feature_count == 26
        assert val_res.received_feature_count == 26
        assert val_res.missing_features == []
        assert val_res.extra_features == []
        assert val_res.order_matches_strictly is True

        if scenario_id == "missingness_data_quality_degradation":
            assert val_res.is_valid is False
            assert sum(val_res.null_counts.values()) > 0
        else:
            assert val_res.is_valid is True
            assert val_res.null_counts == {}
            assert val_res.infinite_counts == {}


def test_scenario_expected_feature_changes_and_bounds(ref_bundle):
    """Verify each scenario alters its documented features within domain-plausible bounds."""
    ref_df, features, _ = ref_bundle
    gen = SyntheticDriftGenerator(ref_df, features, seed=42)

    # 1. Baseline preserves reference bounds without missingness
    base_df, _ = gen.generate("baseline_no_drift", n_samples=300)
    assert base_df["dist_coast_km"].min() >= 0.0
    assert base_df["dist_coast_km"].max() <= 90.38

    # 2. Sudden covariate drift moves coastal distance down and physical vulnerability up
    sudden_df, _ = gen.generate("sudden_covariate_drift", n_samples=300)
    assert sudden_df["dist_coast_km"].mean() < ref_df["dist_coast_km"].mean() * 0.6
    assert sudden_df["cvi_physical"].mean() > ref_df["cvi_physical"].mean() + 5.0
    assert sudden_df["coastal_risk_score"].between(0.0, 1.0).all()

    # 3. Gradual drift exhibits stronger shift in tail half than head half
    gradual_df, _ = gen.generate("gradual_covariate_drift", n_samples=300)
    head_infra = gradual_df.iloc[:60]["infra_composite"].mean()
    tail_infra = gradual_df.iloc[-60:]["infra_composite"].mean()
    assert tail_infra < head_infra

    # 4. Missingness scenario injects NaNs only in documented degraded columns
    miss_df, _ = gen.generate("missingness_data_quality_degradation", n_samples=300)
    documented_null_cols = {
        "elevation_mean",
        "avg_household_size",
        "road_connectivity_score",
        "drinking_water_score",
        "n_gauges_20km",
        "monitoring_coverage",
    }
    actual_null_cols = {c for c in features if miss_df[c].isna().any()}
    assert actual_null_cols == documented_null_cols

    # 5. Synthetic cyclone-impact shift degrades connectivity and increases facility distances
    cyc_df, cyc_meta = gen.generate("synthetic_cyclone_impact_shift", n_samples=300)
    assert "SYNTHETIC" in cyc_meta.scenario.title
    assert cyc_df["bus_connectivity"].mean() < ref_df["bus_connectivity"].mean()
    assert cyc_df["log1p_dist_nearest_shelter_km"].mean() > ref_df["log1p_dist_nearest_shelter_km"].mean() + 0.5


def test_drift_monitor_integration_outcomes(ref_bundle):
    """Existing ModelQualityMonitor differentiates baseline vs drifted synthetic scenarios."""
    ref_df, features, _ = ref_bundle
    gen = SyntheticDriftGenerator(ref_df, features, seed=42)
    monitor = ModelQualityMonitor(metadata_path=DEFAULT_METADATA_PATH)

    base_df, _ = gen.generate("baseline_no_drift", n_samples=400)
    base_rep = monitor.run_monitoring_cycle(current_features=base_df, reference_features=ref_df, run_evidently=False)
    assert base_rep.schema_validation.is_valid is True
    assert base_rep.data_drift is not None
    assert base_rep.data_drift.dataset_drift_detected is False

    for drifted_id in ("sudden_covariate_drift", "gradual_covariate_drift", "synthetic_cyclone_impact_shift"):
        drift_df, _ = gen.generate(drifted_id, n_samples=400)
        rep = monitor.run_monitoring_cycle(current_features=drift_df, reference_features=ref_df, run_evidently=False)
        assert rep.schema_validation.is_valid is True
        assert rep.data_drift is not None
        assert rep.data_drift.dataset_drift_detected is True
        assert rep.data_drift.drifted_features_count >= 9


def test_output_generation_json_markdown_and_evidently(tmp_path: Path):
    """run_drift_simulation generates isolated JSON, Markdown, and Evidently HTML/JSON artifacts."""
    out_dir = tmp_path / "phase3_drift_out"
    summary = run_drift_simulation(
        output_dir=out_dir,
        seed=42,
        n_samples=150,
        scenarios=["baseline_no_drift", "sudden_covariate_drift", "missingness_data_quality_degradation"],
        run_evidently=True,
    )

    assert summary["experiment_metadata"]["is_synthetic"] is True
    assert SYNTHETIC_EXPERIMENT_DISCLAIMER in summary["experiment_metadata"]["disclaimer"]
    assert len(summary["scenarios"]) == 3

    summary_json = out_dir / "drift_simulation_summary.json"
    summary_md = out_dir / "drift_simulation_report.md"
    assert summary_json.is_file()
    assert summary_md.is_file()

    loaded = json.loads(summary_json.read_text(encoding="utf-8"))
    assert loaded["experiment_metadata"]["seed"] == 42

    md_text = summary_md.read_text(encoding="utf-8")
    assert "SYNTHETIC EXPERIMENT DATA ONLY" in md_text
    assert "baseline_no_drift" in md_text
    assert "sudden_covariate_drift" in md_text
    assert "missingness_data_quality_degradation" in md_text

    # Verify per-scenario JSON and Evidently HTML/JSON outputs
    for sc in loaded["scenarios"]:
        sid = sc["scenario_id"]
        assert (out_dir / "scenarios" / f"{sid}_report.json").is_file()
        ev = sc["evidently_reports"]
        assert ev["data_quality"]["status"] == "success"
        assert ev["feature_drift"]["status"] == "success"
        assert Path(ev["data_quality"]["html_path"]).is_file()
        assert Path(ev["data_quality"]["json_path"]).is_file()
        assert Path(ev["feature_drift"]["html_path"]).is_file()
        assert Path(ev["feature_drift"]["json_path"]).is_file()


def test_controlled_experiment_all_scenarios_and_baseline_contract(tmp_path: Path):
    """Stage B runner evaluates all 5 scenarios against persisted Stage 1 baseline with strict provenance."""
    store = SyntheticDriftExperimentStore(experiments_dir=tmp_path / "exp_store")
    expected_checksum = compute_file_sha256(DEFAULT_CLASSIFIER_BASELINE_PATH)

    reports = {
        sid: run_controlled_synthetic_drift_experiment(
            scenario_name=sid,
            sample_size=250,
            random_seed=42,
            store=store,
        )
        for sid in DEFAULT_SCENARIO_ORDER
    }

    for sid, rep in reports.items():
        assert rep["scenario_name"] == sid
        assert rep["provenance"] == SYNTHETIC_INDUCED_PROVENANCE
        assert rep["is_synthetic"] is True
        assert rep["baseline_identifier"] == "village-preparedness-classifier:v1.0.0"
        assert rep["baseline_version"] == "1.0.0"
        assert rep["baseline_artifact_checksum"] == expected_checksum
        assert rep["evaluation_status"] == "EVALUATED"
        assert rep["evaluated_feature_count"] == 26
        assert rep["correction_method"] == "benjamini_hochberg"
        assert len(rep["feature_results"]) == 26
        assert store.get(rep["experiment_id"]) is not None

        num_res = [f for f in rep["feature_results"] if f["feature_type"] == "numerical"]
        cat_res = [f for f in rep["feature_results"] if f["feature_type"] == "categorical"]
        assert len(num_res) == 23
        assert len(cat_res) == 3
        assert all(f["test_method"] == "baseline_histogram_psi" and f["p_value"] is None for f in num_res)
        assert all(
            f["test_method"] in {"fisher_exact", "chi_square_contingency"}
            and f["p_value"] is not None
            and f["adjusted_p_value"] is not None
            for f in cat_res
        )

    assert reports["baseline_no_drift"]["dataset_drift_detected"] is False
    assert reports["baseline_no_drift"]["schema_valid"] is True
    assert reports["baseline_no_drift"]["data_quality_status"] == "PASS"
    assert reports["baseline_no_drift"]["data_quality_degradation_detected"] is False
    assert reports["sudden_covariate_drift"]["dataset_drift_detected"] is True
    assert reports["gradual_covariate_drift"]["dataset_drift_detected"] is True
    assert reports["synthetic_cyclone_impact_shift"]["dataset_drift_detected"] is True
    missing_rep = reports["missingness_data_quality_degradation"]
    assert missing_rep["evaluation_status"] == "EVALUATED"
    assert missing_rep["dataset_drift_detected"] is False
    assert missing_rep["schema_validation"]["is_valid"] is False
    assert missing_rep["schema_validation"]["null_counts"]
    assert missing_rep["schema_valid"] is False
    assert missing_rep["data_quality_status"] == "DEGRADED"
    assert missing_rep["data_quality_degradation_detected"] is True


def test_controlled_experiment_reproducibility_by_seed(tmp_path: Path):
    """Identical random_seed yields identical drift statistics; different seeds produce distinct values."""
    rep_a = run_controlled_synthetic_drift_experiment(
        scenario_name="sudden_covariate_drift",
        sample_size=200,
        random_seed=77,
    )
    rep_b = run_controlled_synthetic_drift_experiment(
        scenario_name="sudden_covariate_drift",
        sample_size=200,
        random_seed=77,
    )
    rep_c = run_controlled_synthetic_drift_experiment(
        scenario_name="sudden_covariate_drift",
        sample_size=200,
        random_seed=999,
    )

    assert rep_a["experiment_id"] != rep_b["experiment_id"]
    assert rep_a["drifted_features"] == rep_b["drifted_features"]
    assert [
        (f["feature"], f["psi"], f["statistic"], f["adjusted_p_value"])
        for f in rep_a["feature_results"]
    ] == [
        (f["feature"], f["psi"], f["statistic"], f["adjusted_p_value"])
        for f in rep_b["feature_results"]
    ]
    assert [f["psi"] for f in rep_a["feature_results"]] != [
        f["psi"] for f in rep_c["feature_results"]
    ]


def test_controlled_experiment_insufficient_sample_and_invalid_inputs():
    """Small sample N<20 returns INSUFFICIENT_SAMPLES; invalid params raise ValueError."""
    small = run_controlled_synthetic_drift_experiment(
        scenario_name="sudden_covariate_drift",
        sample_size=10,
        random_seed=42,
    )
    assert small["evaluation_status"] == "INSUFFICIENT_SAMPLES"
    assert small["dataset_drift_detected"] is False
    assert small["drifted_feature_count"] == 0
    assert small["insufficient_feature_count"] == 26

    with pytest.raises(ValueError, match="Unsupported synthetic drift scenario"):
        run_controlled_synthetic_drift_experiment(scenario_name="nonexistent_scenario")

    for bad_size in (0, -5, MAX_SYNTHETIC_EXPERIMENT_SAMPLE_SIZE + 1, True):
        with pytest.raises(ValueError, match="sample_size"):
            run_controlled_synthetic_drift_experiment(
                scenario_name="baseline_no_drift",
                sample_size=bad_size,
            )


def test_controlled_experiment_fails_explicitly_on_missing_or_corrupt_baseline(tmp_path: Path):
    """Missing or corrupt baseline artifact fails explicitly with no silent fallback."""
    missing_path = tmp_path / "missing_baseline.json"
    with pytest.raises(FileNotFoundError):
        load_and_verify_classifier_baseline(missing_path)
    with pytest.raises(SyntheticExperimentDependencyError, match="Persisted baseline unavailable"):
        run_controlled_synthetic_drift_experiment(
            scenario_name="baseline_no_drift",
            baseline_path=missing_path,
        )

    corrupt_path = tmp_path / "corrupt_baseline.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_and_verify_classifier_baseline(corrupt_path)
    with pytest.raises(SyntheticExperimentDependencyError, match="Persisted baseline unavailable"):
        run_controlled_synthetic_drift_experiment(
            scenario_name="baseline_no_drift",
            baseline_path=corrupt_path,
        )


def test_synthetic_drift_experiment_store_bounded_retention_and_id_safety(tmp_path: Path):
    """Store enforces bounded FIFO retention and rejects path traversal / malformed IDs."""
    store = SyntheticDriftExperimentStore(experiments_dir=tmp_path / "bounded", max_experiments=3)

    for bad_id in ("../evil", "exp_synth_short", "exp_synth_../../etc/passwd", "not-an-id"):
        with pytest.raises(InvalidExperimentIdError, match="Invalid experiment_id"):
            store.get(bad_id)

    ids = []
    for idx in range(5):
        rep = run_controlled_synthetic_drift_experiment(
            scenario_name="baseline_no_drift",
            sample_size=50,
            random_seed=42 + idx,
            store=store,
        )
        ids.append(rep["experiment_id"])

    stored_files = list((tmp_path / "bounded").glob("exp_synth_*.json"))
    assert len(stored_files) == 3
    summaries = store.list_summaries(limit=10)
    assert len(summaries) == 3
    assert set(item["experiment_id"] for item in summaries) == set(ids[-3:])


def test_controlled_experiment_tampered_baseline_checksums_and_reordered_features(tmp_path: Path):
    """Tampered artifact checksums, dataset hashes, histograms, reordered features, or missing datasets fail closed."""
    baseline_raw = json.loads(DEFAULT_CLASSIFIER_BASELINE_PATH.read_text(encoding="utf-8"))

    # 1. Tampered dataset SHA256
    tampered_ds = json.loads(json.dumps(baseline_raw))
    tampered_ds["dataset_provenance"]["dataset_sha256"] = "0" * 64
    p_ds = tmp_path / "tampered_dataset_sha.json"
    p_ds.write_text(json.dumps(tampered_ds), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset_sha256"):
        load_and_verify_classifier_baseline(p_ds)
    with pytest.raises(SyntheticExperimentDependencyError) as exc_info:
        run_controlled_synthetic_drift_experiment(scenario_name="baseline_no_drift", baseline_path=p_ds)
    assert "/home/" not in str(exc_info.value)

    # 2. Tampered internal model artifact SHA256
    tampered_art = json.loads(json.dumps(baseline_raw))
    tampered_art["model"]["artifact_files_sha256"]["logistic_regression_tier.joblib"] = "f" * 64
    p_art = tmp_path / "tampered_artifact_sha.json"
    p_art.write_text(json.dumps(tampered_art), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact_files_sha256"):
        load_and_verify_classifier_baseline(p_art)

    # 3. Reordered feature list
    reordered = json.loads(json.dumps(baseline_raw))
    reordered["feature_schema"]["features"] = list(reversed(reordered["feature_schema"]["features"]))
    p_order = tmp_path / "reordered_features.json"
    p_order.write_text(json.dumps(reordered), encoding="utf-8")
    with pytest.raises(ValueError, match="feature_schema_order"):
        load_and_verify_classifier_baseline(p_order)

    # 4. Tampered histogram count invariant
    tampered_hist = json.loads(json.dumps(baseline_raw))
    first_num = next(iter(tampered_hist["numerical_feature_statistics"]))
    tampered_hist["numerical_feature_statistics"][first_num]["psi_histogram"]["counts"][0] += 5
    p_hist = tmp_path / "tampered_hist.json"
    p_hist.write_text(json.dumps(tampered_hist), encoding="utf-8")
    with pytest.raises(ValueError, match="histogram_or_numeric_invariants"):
        load_and_verify_classifier_baseline(p_hist)

    # 5. Missing source dataset
    missing_parquet = tmp_path / "does_not_exist.parquet"
    with pytest.raises(SyntheticExperimentDependencyError) as exc_missing_ds:
        run_controlled_synthetic_drift_experiment(
            scenario_name="baseline_no_drift",
            modelling_path=missing_parquet,
        )
    assert "/home/" not in str(exc_missing_ds.value)


def test_synthetic_drift_experiment_store_corruption_symlinks_and_concurrency(tmp_path: Path):
    """Store skips corrupted/symlinked reports on list, raises CorruptStoredExperimentError on get, and handles concurrency."""
    exp_dir = tmp_path / "hardened_store"
    store = SyntheticDriftExperimentStore(experiments_dir=exp_dir, max_experiments=5)

    good = run_controlled_synthetic_drift_experiment(
        scenario_name="baseline_no_drift",
        sample_size=60,
        random_seed=42,
        store=store,
    )

    # Malformed JSON on disk
    bad_json_id = "exp_synth_deadbeefdeadbeef"
    (exp_dir / f"{bad_json_id}.json").write_text("{corrupt", encoding="utf-8")

    # Syntactically valid JSON with missing schema fields / wrong provenance
    bad_schema_id = "exp_synth_cafebabecafebabe"
    (exp_dir / f"{bad_schema_id}.json").write_text(
        json.dumps({"experiment_id": bad_schema_id, "provenance": "FAKE", "is_synthetic": False}),
        encoding="utf-8",
    )

    # Symlink escape attempt inside store directory
    outside_file = tmp_path / "secret.json"
    outside_file.write_text(json.dumps(good), encoding="utf-8")
    symlink_id = "exp_synth_abcdef0123456789"
    (exp_dir / f"{symlink_id}.json").symlink_to(outside_file)

    with pytest.raises(CorruptStoredExperimentError):
        store.get(bad_json_id)
    with pytest.raises(CorruptStoredExperimentError):
        store.get(bad_schema_id)
    with pytest.raises(CorruptStoredExperimentError):
        store.get(symlink_id)

    # list_summaries must stay operational and return only the valid report
    summaries = store.list_summaries(limit=10)
    assert [s["experiment_id"] for s in summaries] == [good["experiment_id"]]

    # Clean non-healthy files before concurrency stress test
    (exp_dir / f"{bad_json_id}.json").unlink()
    (exp_dir / f"{bad_schema_id}.json").unlink()
    (exp_dir / f"{symlink_id}.json").unlink()

    def _worker(seed_idx: int):
        rep = run_controlled_synthetic_drift_experiment(
            scenario_name="baseline_no_drift",
            sample_size=40,
            random_seed=100 + seed_idx,
            store=store,
        )
        store.list_summaries(limit=5)
        return rep["experiment_id"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(10)))

    assert len(results) == 10
    final_summaries = store.list_summaries(limit=10)
    assert len(final_summaries) == 5
