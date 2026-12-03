"""Tests for Phase 3 Drift Monitoring Stage 1: Baseline / Reference Statistics Persistence."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.clustering import CLUSTERING_DIMENSION_COLUMNS
from src.models.registry.local_registry import LocalModelRegistry
from src.models.train_and_serialize_logistic_model import MODEL_FEATURES
from src.monitoring.baseline_reference import (
    BASELINE_SCHEMA_VERSION,
    DEFAULT_CLASSIFIER_BASELINE_PATH,
    DEFAULT_KMEANS_BASELINE_PATH,
    ClassifierBaselineArtifact,
    KMeansBaselineArtifact,
    build_classifier_baseline,
    build_kmeans_baseline,
    compute_categorical_summary,
    compute_numeric_summary,
    compute_psi_from_histogram_spec,
    compute_psi_histogram_spec,
    evaluate_dataframe_against_baseline,
    save_baseline_artifact,
    validate_classifier_baseline_artifact,
    validate_kmeans_baseline_artifact,
    verify_and_extract_classifier_training_split,
)
from src.monitoring.model_quality import CATEGORICAL_FEATURES, TARGET_CLASSES, compute_psi, load_model_metadata

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELLING_PATH = PROJECT_ROOT / "data" / "processed" / "modelling_dataset.parquet"
METADATA_PATH = PROJECT_ROOT / "models" / "logistic_regression_metadata.json"
ENCODER_PATH = PROJECT_ROOT / "models" / "label_encoder.joblib"
COASTAL_BASELINE_PATH = PROJECT_ROOT / "data" / "processed" / "coastal_prioritization_baseline.parquet"


@pytest.fixture(scope="module")
def classifier_baseline() -> ClassifierBaselineArtifact:
    assert DEFAULT_CLASSIFIER_BASELINE_PATH.is_file()
    with open(DEFAULT_CLASSIFIER_BASELINE_PATH, "r", encoding="utf-8") as f:
        return ClassifierBaselineArtifact.model_validate(json.load(f))


@pytest.fixture(scope="module")
def kmeans_baseline() -> KMeansBaselineArtifact:
    assert DEFAULT_KMEANS_BASELINE_PATH.is_file()
    with open(DEFAULT_KMEANS_BASELINE_PATH, "r", encoding="utf-8") as f:
        return KMeansBaselineArtifact.model_validate(json.load(f))


def test_exact_reference_sample_count(classifier_baseline: ClassifierBaselineArtifact):
    """Classifier reference baseline must strictly represent the 1,315-row training split."""
    assert classifier_baseline.dataset_provenance["total_dataset_rows"] == 1879
    assert classifier_baseline.dataset_provenance["reference_split"] == "train"
    assert classifier_baseline.dataset_provenance["reference_sample_count"] == 1315
    assert classifier_baseline.dataset_provenance["excluded_splits"] == {"val": 282, "test": 282}
    assert classifier_baseline.reference_class_distribution.total_count == 1315
    assert classifier_baseline.reference_prediction_probabilities.sample_count == 1315


def test_deterministic_generation(tmp_path: Path):
    """Running baseline generation twice with fixed timestamp yields byte-identical JSON."""
    ts = "2026-12-01T00:00:00+00:00"
    clf_a = build_classifier_baseline(generated_at_utc=ts)
    clf_b = build_classifier_baseline(generated_at_utc=ts)
    path_a = save_baseline_artifact(clf_a, tmp_path / "clf_a.json")
    path_b = save_baseline_artifact(clf_b, tmp_path / "clf_b.json")
    assert path_a.read_text(encoding="utf-8") == path_b.read_text(encoding="utf-8")

    km_a = build_kmeans_baseline(generated_at_utc=ts)
    km_b = build_kmeans_baseline(generated_at_utc=ts)
    km_path_a = save_baseline_artifact(km_a, tmp_path / "km_a.json")
    km_path_b = save_baseline_artifact(km_b, tmp_path / "km_b.json")
    assert km_path_a.read_text(encoding="utf-8") == km_path_b.read_text(encoding="utf-8")


def test_correct_feature_names_and_types(classifier_baseline: ClassifierBaselineArtifact):
    """Verify canonical 26-feature schema, strict ordering, and exact dataset dtypes."""
    df_mod = pd.read_parquet(MODELLING_PATH)
    fs = classifier_baseline.feature_schema
    assert fs["feature_count"] == 26
    assert fs["feature_order_is_strict"] is True
    assert fs["features"] == MODEL_FEATURES
    assert fs["categorical_features"] == CATEGORICAL_FEATURES
    assert len(fs["numerical_features"]) == 23
    assert set(fs["numerical_features"]) | set(fs["categorical_features"]) == set(MODEL_FEATURES)
    for col in MODEL_FEATURES:
        assert fs["feature_dtypes"][col] == str(df_mod[col].dtype)


def test_no_validation_or_test_leakage(classifier_baseline: ClassifierBaselineArtifact):
    """Verify stats match train split (N=1,315) exactly and fail fast if split metadata is missing/corrupt."""
    df_mod = pd.read_parquet(MODELLING_PATH)
    meta = load_model_metadata(METADATA_PATH)
    le = joblib.load(ENCODER_PATH)
    X_train, y_train, train_idx = verify_and_extract_classifier_training_split(df_mod, meta, le)

    assert len(X_train) == 1315
    assert set(train_idx).isdisjoint(set(meta["split_indices"]["val"]))
    assert set(train_idx).isdisjoint(set(meta["split_indices"]["test"]))

    # Confirm persisted statistics match train split, not full 1,879-row dataset
    for feat, st in classifier_baseline.numerical_feature_statistics.items():
        assert st.mean == pytest.approx(float(X_train[feat].mean()), abs=1e-7)
        assert st.median == pytest.approx(float(X_train[feat].median()), abs=1e-7)

    # Full dataset mean for dist_coast_km differs from train-only mean
    assert classifier_baseline.numerical_feature_statistics["dist_coast_km"].mean != pytest.approx(
        float(df_mod["dist_coast_km"].mean()), abs=1e-6
    )

    # Fail fast when split_indices is missing (never silently substitute full dataset)
    meta_no_splits = {k: v for k, v in meta.items() if k != "split_indices"}
    with pytest.raises(KeyError, match="split_indices"):
        verify_and_extract_classifier_training_split(df_mod, meta_no_splits, le)

    # Fail fast when train/val overlap
    meta_leak = json.loads(json.dumps(meta))
    meta_leak["split_indices"]["val"][0] = meta_leak["split_indices"]["train"][0]
    with pytest.raises(ValueError, match="overlap"):
        verify_and_extract_classifier_training_split(df_mod, meta_leak, le)

    # Fail fast when split_indices tampered against deterministic 70/15/15 reproduction
    meta_tampered = json.loads(json.dumps(meta))
    meta_tampered["split_indices"]["train"][0], meta_tampered["split_indices"]["test"][0] = (
        meta_tampered["split_indices"]["test"][0],
        meta_tampered["split_indices"]["train"][0],
    )
    with pytest.raises(ValueError, match="make_70_15_15_splits"):
        verify_and_extract_classifier_training_split(df_mod, meta_tampered, le)


def test_numerical_statistics_and_histogram_consistency(classifier_baseline: ClassifierBaselineArtifact):
    """Verify quartiles, IQR, PSI bin edges, histogram counts, and probability simplex distributions."""
    df_mod = pd.read_parquet(MODELLING_PATH)
    meta = load_model_metadata(METADATA_PATH)
    X_train = df_mod.iloc[meta["split_indices"]["train"]][MODEL_FEATURES]

    for feat, st in classifier_baseline.numerical_feature_statistics.items():
        assert st.count == 1315
        assert st.missing_count == 0
        assert st.min <= st.q25 <= st.median <= st.q75 <= st.max
        assert st.iqr == pytest.approx(st.q75 - st.q25, abs=1e-6)
        hist = st.psi_histogram
        assert len(hist.bin_edges) == len(hist.counts) + 1
        assert all(hist.bin_edges[i] < hist.bin_edges[i + 1] for i in range(len(hist.bin_edges) - 1))
        assert sum(hist.counts) == 1315
        assert sum(hist.proportions) == pytest.approx(1.0, abs=1e-5)

        # Verify bin edges capture 100% of X_train values
        recounted, _ = np.histogram(X_train[feat].to_numpy(dtype=float), bins=np.array(hist.bin_edges))
        assert recounted.tolist() == hist.counts

    # Check reference prediction probabilities
    rp = classifier_baseline.reference_prediction_probabilities
    assert rp.verified_against_probabilities_parquet is True
    assert rp.max_abs_diff_vs_parquet == 0.0
    assert set(rp.per_class_probabilities.keys()) == set(TARGET_CLASSES)
    for cls, p_stat in rp.per_class_probabilities.items():
        assert p_stat.count == 1315
        assert 0.0 <= p_stat.min <= p_stat.max <= 1.0
        assert sum(p_stat.psi_histogram.counts) == 1315


def test_categorical_frequency_and_class_distribution_consistency(classifier_baseline: ClassifierBaselineArtifact):
    """Verify categorical feature counts/proportions and target class counts sum accurately."""
    df_mod = pd.read_parquet(MODELLING_PATH)
    meta = load_model_metadata(METADATA_PATH)
    tr_df = df_mod.iloc[meta["split_indices"]["train"]]

    assert set(classifier_baseline.categorical_feature_frequencies.keys()) == set(CATEGORICAL_FEATURES)
    for col, cat_sum in classifier_baseline.categorical_feature_frequencies.items():
        assert cat_sum.count == 1315
        assert cat_sum.missing_count == 0
        assert sum(c.count for c in cat_sum.categories.values()) == 1315
        assert sum(c.proportion for c in cat_sum.categories.values()) == pytest.approx(1.0, abs=1e-6)
        # Cross-check against DataFrame value_counts
        expected_vc = tr_df[col].astype(int).astype(str).value_counts().to_dict()
        actual_vc = {k: v.count for k, v in cat_sum.categories.items()}
        assert actual_vc == expected_vc

    cls_dist = classifier_baseline.reference_class_distribution
    assert sum(cls_dist.counts.values()) == 1315
    assert sum(cls_dist.proportions.values()) == pytest.approx(1.0, abs=1e-6)
    assert cls_dist.counts == {"High": 416, "Low": 109, "Medium": 790}


def test_missing_or_invalid_features_rejected(tmp_path: Path):
    """Verify missing features, NaNs, Infs, and non-numeric values are strictly rejected."""
    with pytest.raises(ValueError, match="missing values"):
        compute_numeric_summary(pd.Series([1.0, np.nan, 3.0]))

    with pytest.raises(ValueError, match="Inf"):
        compute_numeric_summary(pd.Series([1.0, np.inf, 3.0]))

    with pytest.raises(ValueError, match="missing values"):
        compute_categorical_summary(pd.Series([0, 1, np.nan], name="bus_connectivity"))

    # Missing feature column in modelling dataset
    df_mod = pd.read_parquet(MODELLING_PATH).drop(columns=["dist_coast_km"])
    bad_ds = tmp_path / "missing_col.parquet"
    df_mod.to_parquet(bad_ds, index=False)
    with pytest.raises(KeyError, match="dist_coast_km"):
        build_classifier_baseline(modelling_path=bad_ds)

    # Non-numeric values in numeric summary and in modelling dataset
    with pytest.raises(ValueError, match="non-numeric"):
        compute_numeric_summary(pd.Series(["bad_val", "other_val"]))

    df_non_num = pd.read_parquet(MODELLING_PATH)
    df_non_num["dist_coast_km"] = "invalid_string"
    bad_non_num_ds = tmp_path / "non_numeric_col.parquet"
    df_non_num.to_parquet(bad_non_num_ds, index=False)
    with pytest.raises(ValueError, match="non-numeric"):
        build_classifier_baseline(modelling_path=bad_non_num_ds)


def test_constant_and_duplicate_quantile_histogram_handling():
    """Verify constant features, 2-value collapsed quantiles, and duplicate quantiles work cleanly."""
    # Constant feature produces single centered bin without artificial empty bin
    const_arr = np.full(100, 5.0)
    h_const = compute_psi_histogram_spec(const_arr)
    assert h_const.num_bins_actual == 1
    assert h_const.bin_edges == [4.5, 5.5]
    assert h_const.counts == [100]
    assert h_const.proportions == [1.0]

    # Two-value heavily skewed array (95x 0.0, 5x 1.0 -> only 2 raw unique quantiles < 3 -> uniform fallback)
    collapsed_two_val = np.array([0.0] * 95 + [1.0] * 5)
    h_collapsed = compute_psi_histogram_spec(collapsed_two_val, num_bins=10)
    assert h_collapsed.num_bins_actual == 10
    assert sum(h_collapsed.counts) == 100
    assert h_collapsed.counts[0] == 95
    assert h_collapsed.counts[-1] == 5

    # Two-value array with 3 raw unique quantiles (90x 0.0, 10x 1.0) preserves compute_psi quantile binning
    two_val = np.array([0.0] * 90 + [1.0] * 10)
    h_two = compute_psi_histogram_spec(two_val, num_bins=10)
    assert h_two.num_bins_actual == 3
    assert sum(h_two.counts) == 100
    assert compute_psi(two_val, two_val) == pytest.approx(0.0, abs=1e-12)

    # Multi-value duplicate quantiles (like n_shelters_10km) match compute_psi edges and counts
    df_mod = pd.read_parquet(MODELLING_PATH)
    meta = load_model_metadata(METADATA_PATH)
    shelters = df_mod.iloc[meta["split_indices"]["train"]]["n_shelters_10km"].to_numpy(dtype=float)
    h_sh = compute_psi_histogram_spec(shelters, num_bins=10)
    assert sum(h_sh.counts) == 1315
    assert h_sh.num_bins_actual == 3
    assert compute_psi(shelters, shelters) == pytest.approx(0.0, abs=1e-12)


def test_artifact_schema_validation():
    """Verify persisted classifier and K-Means baseline artifacts pass full validation."""
    clf_res = validate_classifier_baseline_artifact(DEFAULT_CLASSIFIER_BASELINE_PATH)
    assert clf_res.is_valid is True
    assert clf_res.errors == []
    assert clf_res.model_identifier == "village-preparedness-classifier"
    assert clf_res.model_version == "v1.0.0"
    assert any("KNOWN REGISTRY PROVENANCE DISCREPANCY" in w for w in clf_res.warnings)

    km_res = validate_kmeans_baseline_artifact(DEFAULT_KMEANS_BASELINE_PATH)
    assert km_res.is_valid is True
    assert km_res.errors == []
    assert km_res.model_identifier == "coastal-vulnerability-kmeans"

    # Existing registry SHA256 checksums remain completely untouched and valid
    reg_checks = LocalModelRegistry().validate_artifacts()
    for res in reg_checks:
        if res.get("artifact_type") == "ollama_model":
            assert res["status"] in {"VALID", "DIGEST_UNVERIFIABLE"}, res
        else:
            assert res["status"] == "VALID", res


def test_provenance_mismatch_rejection(tmp_path: Path):
    """Verify provenance validation rejects wrong dataset checksum, wrong model version, or bad count."""
    with open(DEFAULT_CLASSIFIER_BASELINE_PATH, "r", encoding="utf-8") as f:
        base_payload = json.load(f)

    assert base_payload["artifact_schema_version"] == BASELINE_SCHEMA_VERSION

    # 1. Dataset SHA256 mismatch
    bad_ds_payload = json.loads(json.dumps(base_payload))
    bad_ds_payload["dataset_provenance"]["dataset_sha256"] = "0" * 64
    p1 = tmp_path / "bad_ds.json"
    p1.write_text(json.dumps(bad_ds_payload), encoding="utf-8")
    res1 = validate_classifier_baseline_artifact(p1)
    assert res1.is_valid is False
    assert any("Dataset SHA256" in e for e in res1.errors)

    # 2. Model artifact SHA256 mismatch
    bad_model_payload = json.loads(json.dumps(base_payload))
    bad_model_payload["model"]["artifact_files_sha256"]["logistic_regression_tier.joblib"] = "f" * 64
    p2 = tmp_path / "bad_model.json"
    p2.write_text(json.dumps(bad_model_payload), encoding="utf-8")
    res2 = validate_classifier_baseline_artifact(p2)
    assert res2.is_valid is False
    assert any("logistic_regression_tier.joblib" in e for e in res2.errors)

    # 3. Model version mismatch
    p3 = tmp_path / "valid_copy.json"
    p3.write_text(json.dumps(base_payload), encoding="utf-8")
    res3 = validate_classifier_baseline_artifact(p3, expected_model_version="v9.9.9")
    assert res3.is_valid is False
    assert any("Model version mismatch" in e for e in res3.errors)

    # 4. Wrong reference sample count
    bad_count_payload = json.loads(json.dumps(base_payload))
    bad_count_payload["dataset_provenance"]["reference_sample_count"] = 1879
    p4 = tmp_path / "bad_count.json"
    p4.write_text(json.dumps(bad_count_payload), encoding="utf-8")
    res4 = validate_classifier_baseline_artifact(p4)
    assert res4.is_valid is False
    assert any("1879" in e for e in res4.errors)


def test_kmeans_baseline_separation(kmeans_baseline: KMeansBaselineArtifact):
    """Verify K-Means baseline is strictly separate (N=622, 4 dimensions, exact cluster counts)."""
    df_base = pd.read_parquet(COASTAL_BASELINE_PATH)
    assert kmeans_baseline.model["model_name"] == "coastal-vulnerability-kmeans"
    assert kmeans_baseline.dataset_provenance["reference_sample_count"] == 622
    assert kmeans_baseline.dataset_provenance["excluded_out_of_study_area_units"] == 1257
    assert kmeans_baseline.dataset_provenance["assignment_reproduction_verified"] is True
    assert kmeans_baseline.feature_schema["features"] == CLUSTERING_DIMENSION_COLUMNS
    assert len(kmeans_baseline.numerical_feature_statistics) == 4
    assert kmeans_baseline.cluster_proportions["total_count"] == 622
    assert kmeans_baseline.cluster_proportions["counts"] == {"0": 130, "1": 82, "2": 161, "3": 249}

    for col in CLUSTERING_DIMENSION_COLUMNS:
        st = kmeans_baseline.numerical_feature_statistics[col]
        assert st.count == 622
        assert st.mean == pytest.approx(float(df_base[col].mean()), abs=1e-7)
        assert sum(st.psi_histogram.counts) == 622


def test_classifier_validator_key_completeness_and_independent_checks(tmp_path: Path):
    """Verify missing/unexpected feature or class keys are rejected and passing checks still report."""
    base_payload = json.loads(DEFAULT_CLASSIFIER_BASELINE_PATH.read_text(encoding="utf-8"))

    # 1. Missing numerical feature key
    p_num = json.loads(json.dumps(base_payload))
    del p_num["numerical_feature_statistics"]["dist_coast_km"]
    f_num = tmp_path / "missing_num_key.json"
    f_num.write_text(json.dumps(p_num), encoding="utf-8")
    r_num = validate_classifier_baseline_artifact(f_num)
    assert r_num.is_valid is False
    assert any("numerical_feature_statistics missing required key" in e and "dist_coast_km" in e for e in r_num.errors)
    # Later independent checks still recorded in checks_passed
    assert "categorical_feature_frequencies_keys_complete" in r_num.checks_passed
    assert "reference_prediction_probabilities_keys_complete" in r_num.checks_passed

    # 2. Unexpected numerical feature key
    p_extra = json.loads(json.dumps(base_payload))
    p_extra["numerical_feature_statistics"]["unexpected_feat"] = p_extra["numerical_feature_statistics"]["dist_coast_km"]
    f_extra = tmp_path / "extra_num_key.json"
    f_extra.write_text(json.dumps(p_extra), encoding="utf-8")
    r_extra = validate_classifier_baseline_artifact(f_extra)
    assert r_extra.is_valid is False
    assert any("unexpected key" in e and "unexpected_feat" in e for e in r_extra.errors)

    # 3. Missing categorical feature key
    p_cat = json.loads(json.dumps(base_payload))
    del p_cat["categorical_feature_frequencies"]["bus_connectivity"]
    f_cat = tmp_path / "missing_cat_key.json"
    f_cat.write_text(json.dumps(p_cat), encoding="utf-8")
    r_cat = validate_classifier_baseline_artifact(f_cat)
    assert r_cat.is_valid is False
    assert any("categorical_feature_frequencies missing required key" in e and "bus_connectivity" in e for e in r_cat.errors)

    # 4. Missing class-probability key
    p_prob = json.loads(json.dumps(base_payload))
    del p_prob["reference_prediction_probabilities"]["per_class_probabilities"]["Low"]
    f_prob = tmp_path / "missing_prob_key.json"
    f_prob.write_text(json.dumps(p_prob), encoding="utf-8")
    r_prob = validate_classifier_baseline_artifact(f_prob)
    assert r_prob.is_valid is False
    assert any("reference_prediction_probabilities missing required key" in e and "Low" in e for e in r_prob.errors)

    # 5. Earlier error (bad version) must not suppress later passing checks_passed
    f_orig = tmp_path / "orig_copy.json"
    f_orig.write_text(json.dumps(base_payload), encoding="utf-8")
    r_ver = validate_classifier_baseline_artifact(f_orig, expected_model_version="v9.9.9")
    assert r_ver.is_valid is False
    assert "model_artifact_sha256_provenance" in r_ver.checks_passed
    assert "dataset_sha256_provenance" in r_ver.checks_passed
    assert any("numerical_feature_statistics:" in c for c in r_ver.checks_passed)

    # 6. Missing and unexpected predicted_class_distribution.counts keys
    p_pred_missing = json.loads(json.dumps(base_payload))
    del p_pred_missing["reference_prediction_probabilities"]["predicted_class_distribution"]["counts"]["Low"]
    f_pred_missing = tmp_path / "missing_pred_cls_key.json"
    f_pred_missing.write_text(json.dumps(p_pred_missing), encoding="utf-8")
    r_pred_missing = validate_classifier_baseline_artifact(f_pred_missing)
    assert r_pred_missing.is_valid is False
    assert any("predicted_class_distribution missing required key" in e and "Low" in e for e in r_pred_missing.errors)

    p_pred_extra = json.loads(json.dumps(base_payload))
    p_pred_extra["reference_prediction_probabilities"]["predicted_class_distribution"]["counts"]["Critical"] = 0
    f_pred_extra = tmp_path / "extra_pred_cls_key.json"
    f_pred_extra.write_text(json.dumps(p_pred_extra), encoding="utf-8")
    r_pred_extra = validate_classifier_baseline_artifact(f_pred_extra)
    assert r_pred_extra.is_valid is False
    assert any("predicted_class_distribution contains unexpected key" in e and "Critical" in e for e in r_pred_extra.errors)


def test_kmeans_validator_completeness_and_mismatch_rejection(tmp_path: Path):
    """Verify K-Means validator rejects missing keys, bad schema version, checksum, version, and sample count."""
    base_km = json.loads(DEFAULT_KMEANS_BASELINE_PATH.read_text(encoding="utf-8"))

    # 1. Missing K-Means numerical feature key
    p_missing = json.loads(json.dumps(base_km))
    del p_missing["numerical_feature_statistics"]["dim_coastal_exposure"]
    f_missing = tmp_path / "km_missing_feat.json"
    f_missing.write_text(json.dumps(p_missing), encoding="utf-8")
    r_missing = validate_kmeans_baseline_artifact(f_missing)
    assert r_missing.is_valid is False
    assert any("kmeans_numerical_feature_statistics missing required key" in e for e in r_missing.errors)
    assert "artifact_schema_version" in r_missing.checks_passed

    # 2. Incorrect K-Means artifact_schema_version
    p_sver = json.loads(json.dumps(base_km))
    p_sver["artifact_schema_version"] = "9.9.9"
    f_sver = tmp_path / "km_bad_schema_ver.json"
    f_sver.write_text(json.dumps(p_sver), encoding="utf-8")
    r_sver = validate_kmeans_baseline_artifact(f_sver)
    assert r_sver.is_valid is False
    assert any("artifact_schema_version" in e for e in r_sver.errors)
    assert "dataset_sha256_provenance" in r_sver.checks_passed

    # 3. K-Means model checksum mismatch
    p_sha = json.loads(json.dumps(base_km))
    p_sha["model"]["artifact_files_sha256"]["kmeans_k4_model.joblib"] = "a" * 64
    f_sha = tmp_path / "km_bad_sha.json"
    f_sha.write_text(json.dumps(p_sha), encoding="utf-8")
    r_sha = validate_kmeans_baseline_artifact(f_sha)
    assert r_sha.is_valid is False
    assert any("kmeans_k4_model.joblib" in e for e in r_sha.errors)

    # 4. K-Means expected model version mismatch
    f_copy = tmp_path / "km_copy.json"
    f_copy.write_text(json.dumps(base_km), encoding="utf-8")
    r_mver = validate_kmeans_baseline_artifact(f_copy, expected_model_version="v2.0.0")
    assert r_mver.is_valid is False
    assert any("Model version mismatch" in e for e in r_mver.errors)

    # 5. K-Means reference sample count mismatch
    p_cnt = json.loads(json.dumps(base_km))
    p_cnt["dataset_provenance"]["reference_sample_count"] = 1879
    f_cnt = tmp_path / "km_bad_count.json"
    f_cnt.write_text(json.dumps(p_cnt), encoding="utf-8")
    r_cnt = validate_kmeans_baseline_artifact(f_cnt)
    assert r_cnt.is_valid is False
    assert any("1879" in e for e in r_cnt.errors)

    # 6. Missing and unexpected cluster_proportions.counts keys (e.g. {"99": 622})
    p_cl_mal = json.loads(json.dumps(base_km))
    p_cl_mal["cluster_proportions"]["counts"] = {"99": 622}
    f_cl_mal = tmp_path / "km_malformed_clusters.json"
    f_cl_mal.write_text(json.dumps(p_cl_mal), encoding="utf-8")
    r_cl_mal = validate_kmeans_baseline_artifact(f_cl_mal)
    assert r_cl_mal.is_valid is False
    assert any("kmeans_cluster_proportions missing required key" in e for e in r_cl_mal.errors)
    assert any("kmeans_cluster_proportions contains unexpected key" in e and "99" in e for e in r_cl_mal.errors)

    p_cl_miss = json.loads(json.dumps(base_km))
    del p_cl_miss["cluster_proportions"]["counts"]["3"]
    f_cl_miss = tmp_path / "km_missing_cluster.json"
    f_cl_miss.write_text(json.dumps(p_cl_miss), encoding="utf-8")
    r_cl_miss = validate_kmeans_baseline_artifact(f_cl_miss)
    assert r_cl_miss.is_valid is False
    assert any("kmeans_cluster_proportions missing required key" in e and "3" in e for e in r_cl_miss.errors)

    p_cl_extra = json.loads(json.dumps(base_km))
    p_cl_extra["cluster_proportions"]["counts"]["4"] = 0
    f_cl_extra = tmp_path / "km_extra_cluster.json"
    f_cl_extra.write_text(json.dumps(p_cl_extra), encoding="utf-8")
    r_cl_extra = validate_kmeans_baseline_artifact(f_cl_extra)
    assert r_cl_extra.is_valid is False
    assert any("kmeans_cluster_proportions contains unexpected key" in e and "4" in e for e in r_cl_extra.errors)


def test_psi_from_persisted_baseline_histogram_and_dataframe_eval(classifier_baseline: ClassifierBaselineArtifact):
    """PSI and drift checks execute directly against persisted Stage 1 baseline JSON specs."""
    df_mod = pd.read_parquet(MODELLING_PATH)
    meta = load_model_metadata(METADATA_PATH)
    train_df = df_mod.iloc[meta["split_indices"]["train"]][MODEL_FEATURES]
    test_df = df_mod.iloc[meta["split_indices"]["test"]][MODEL_FEATURES]

    # 1. Exact parity on in-range train split and low PSI on held-out test split
    dist_hist = classifier_baseline.numerical_feature_statistics["dist_coast_km"].psi_histogram
    assert compute_psi_from_histogram_spec(dist_hist, train_df["dist_coast_km"]) == pytest.approx(0.0, abs=1e-12)
    assert compute_psi_from_histogram_spec(dist_hist, test_df["dist_coast_km"]) < 0.15

    # NaN / Inf filtered cleanly; out-of-range tail shift detected; constant spec guarded
    shifted_vals = np.concatenate([test_df["dist_coast_km"].to_numpy() + 120.0, [np.nan, np.inf]])
    assert compute_psi_from_histogram_spec(dist_hist, shifted_vals) > 0.25

    const_spec = compute_psi_histogram_spec(np.full(50, 5.0))
    assert compute_psi_from_histogram_spec(const_spec, np.full(30, 5.0)) == 0.0
    assert compute_psi_from_histogram_spec(const_spec, np.full(30, 12.0)) > 0.25

    # 2. Full baseline-vs-batch DataDriftReport (23 numerical PSI + 3 categorical Chi-square/PSI)
    rep_nominal = evaluate_dataframe_against_baseline(classifier_baseline, test_df)
    assert rep_nominal.status == "EVALUATED"
    assert rep_nominal.numerical_features_evaluated == 23
    assert rep_nominal.categorical_features_evaluated == 3
    assert rep_nominal.total_features_evaluated == 26
    assert rep_nominal.dataset_drift_detected is False

    # 3. Shifted DataFrame triggers baseline-backed drift without needing raw training data
    shifted_df = test_df.copy()
    for col in [
        "dist_coast_km",
        "elevation_mean",
        "coastal_risk_score",
        "cvi_physical",
        "cvi_social",
        "vulnerable_pop_share",
        "log1p_population",
        "log1p_dist_nearest_shelter_km",
        "log1p_dist_nearest_hospital_km",
        "infra_composite",
    ]:
        shifted_df[col] = shifted_df[col] + 5.0
    shifted_df["bus_connectivity"] = 0
    rep_shifted = evaluate_dataframe_against_baseline(classifier_baseline, shifted_df)
    assert rep_shifted.dataset_drift_detected is True
    assert rep_shifted.per_feature_drift["bus_connectivity"].feature_type == "categorical"
    assert rep_shifted.per_feature_drift["bus_connectivity"].drift_detected is True

    # 4. Small sample guard and missing column validation against persisted baseline
    rep_tiny = evaluate_dataframe_against_baseline(classifier_baseline, test_df.iloc[:10])
    assert rep_tiny.status == "INSUFFICIENT_SAMPLES"
    assert rep_tiny.dataset_drift_detected is False

    with pytest.raises(ValueError, match="missing required baseline features"):
        evaluate_dataframe_against_baseline(classifier_baseline, test_df.drop(columns=["dist_coast_km"]))

    # 5. Boolean binary column normalization against persisted {"0", "1"} baseline categories
    bool_test_df = test_df.copy()
    bool_test_df["bus_connectivity"] = bool_test_df["bus_connectivity"].astype(bool)
    rep_bool = evaluate_dataframe_against_baseline(classifier_baseline, bool_test_df)
    bus_res = rep_bool.per_feature_drift["bus_connectivity"]
    assert bus_res.status == "EVALUATED"
    assert bus_res.drift_detected is False
    assert bus_res.psi < 0.05
    assert bus_res.p_value > 0.05

    # 6. Feature coverage guard on persisted baseline evaluation (partial missingness < 50% coverage)
    sparse_cov_df = test_df.iloc[:30].copy()
    for col in MODEL_FEATURES[:18]:
        sparse_cov_df.loc[sparse_cov_df.index[:15], col] = np.nan
    for col in MODEL_FEATURES[18:]:
        if col not in CATEGORICAL_FEATURES:
            sparse_cov_df[col] = sparse_cov_df[col] + 50.0
    rep_low_cov = evaluate_dataframe_against_baseline(classifier_baseline, sparse_cov_df, min_evaluated_ratio=0.5)
    assert rep_low_cov.status == "INSUFFICIENT_SAMPLES"
    assert rep_low_cov.dataset_drift_detected is False
    assert rep_low_cov.requested_features_count == 26
    assert rep_low_cov.total_features_evaluated == 8
    assert rep_low_cov.insufficient_features_count == 18
