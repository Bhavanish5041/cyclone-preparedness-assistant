"""Focused tests for Phase 3 Sprint 2: Synthetic Production Drift Simulation and Monitoring."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.monitoring.model_quality import (
    DEFAULT_METADATA_PATH,
    FeatureSchemaValidator,
    ModelQualityMonitor,
    load_model_metadata,
)
from src.monitoring.synthetic_drift import (
    DEFAULT_SCENARIO_ORDER,
    SCENARIO_SPECS,
    SYNTHETIC_EXPERIMENT_DISCLAIMER,
    SyntheticDriftGenerator,
    load_reference_dataset,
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
