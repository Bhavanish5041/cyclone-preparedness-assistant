"""Controlled Model Performance Degradation Experiment (Phase 3 Sprint 3).

Evaluates the production Logistic Regression preparedness-tier surrogate classifier
(`village-preparedness-classifier`) under controlled, reproducible scenarios using
verified deterministic AHP labels from the held-out evaluation dataset.

Scenario Categories:
1. Baseline: Unmodified held-out test split (N=282).
2. Covariate Shift (Valid Unmodified Labels): Importance-weighted resampling of real
   held-out `(X, y)` pairs shifting feature distributions P(X) without altering P(Y|X).
3. Feature Perturbation Robustness (Fixed Reference Labels): Controlled synthetic
   perturbations applied to features while holding reference AHP labels fixed to
   measure surrogate sensitivity. Explicitly NOT real-world cyclone observations.
4. Missingness / Data-Quality Degradation: Injects missingness and evaluates strict
   schema validation and row-level rejection WITHOUT silent imputation.

Reuses:
- `src.models.load_registered_model.load_registered_model` / `RegisteredModelContainer`
- `src.monitoring.model_quality.FeatureSchemaValidator`, `ModelQualityEvaluator`,
  `compute_data_drift`, `load_model_metadata`, `TARGET_CLASSES`
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.models.load_registered_model import RegisteredModelContainer, load_registered_model
from src.monitoring.model_quality import (
    DEFAULT_METADATA_PATH,
    TARGET_CLASSES,
    FeatureSchemaValidator,
    ModelQualityEvaluator,
    ModelQualityMetrics,
    compute_data_drift,
    load_model_metadata,
)

logger = logging.getLogger("performance_degradation")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODELLING_PATH = (
    Path(os.environ.get("CYCLONE_DATA_DIR", PROJECT_ROOT / "data" / "processed"))
    / "modelling_dataset.parquet"
)
DEFAULT_DEGRADATION_DIR = PROJECT_ROOT / "reports" / "phase3_degradation"

METHODOLOGY_DISCLAIMER = (
    "CONTROLLED ROBUSTNESS & DEGRADATION EXPERIMENT: Baseline and covariate-shift scenarios "
    "use unmodified held-out records with verified AHP-derived preparedness tier labels. "
    "Feature-perturbation scenarios hold reference AHP labels fixed while perturbing inputs to "
    "test surrogate sensitivity; they are SYNTHETIC robustness tests and do NOT represent real "
    "cyclone impacts, causal outcomes, or live hazard forecasts."
)


class DegradationScenarioSpec(BaseModel):
    """Metadata describing an evaluation scenario and its label validity semantics."""

    scenario_id: str
    title: str
    category: str
    is_synthetic_perturbation: bool
    label_semantics: str
    description: str
    perturbation_details: str


DEGRADATION_SCENARIOS: Dict[str, DegradationScenarioSpec] = {
    "baseline_holdout_test": DegradationScenarioSpec(
        scenario_id="baseline_holdout_test",
        title="Baseline (Unmodified Held-Out Test Split)",
        category="baseline",
        is_synthetic_perturbation=False,
        label_semantics="Exact deterministic AHP tiers on unmodified held-out test split (N=282).",
        description="Unmodified 15% stratified held-out test split matching documented benchmark evaluation.",
        perturbation_details="None. Uses canonical 26 features in strict fit order.",
    ),
    "covariate_shift_hinterland_weighted": DegradationScenarioSpec(
        scenario_id="covariate_shift_hinterland_weighted",
        title="Covariate Shift — Inland / Lower-Connectivity Subpopulation (Valid Labels)",
        category="covariate_shift_valid_labels",
        is_synthetic_perturbation=False,
        label_semantics="Exact unmodified (X, y) pairs with genuine deterministic AHP labels (importance-weighted).",
        description=(
            "Reproducibly resamples N=282 records from the held-out test split with 5x sampling weight "
            "for inland / lower-connectivity villages (dist_coast_km >= 15 or road_connectivity_score <= 2.0)."
        ),
        perturbation_details="Shifts P(X) via weighted resampling of real held-out units without altering features or labels.",
    ),
    "covariate_shift_coastal_weighted": DegradationScenarioSpec(
        scenario_id="covariate_shift_coastal_weighted",
        title="Covariate Shift — High Coastal Proximity Subpopulation (Valid Labels)",
        category="covariate_shift_valid_labels",
        is_synthetic_perturbation=False,
        label_semantics="Exact unmodified (X, y) pairs with genuine deterministic AHP labels (importance-weighted).",
        description=(
            "Reproducibly resamples N=282 records from the held-out test split with 5x sampling weight "
            "for coastal units (dist_coast_km < 15 km)."
        ),
        perturbation_details="Shifts P(X) toward coastal corridor units; note lower Low-tier support in coastal strata.",
    ),
    "feature_perturbation_moderate": DegradationScenarioSpec(
        scenario_id="feature_perturbation_moderate",
        title="Feature Perturbation — Moderate Noise & Connectivity Stress (SYNTHETIC, Fixed Labels)",
        category="feature_perturbation_robustness",
        is_synthetic_perturbation=True,
        label_semantics=(
            "Reference AHP labels held fixed while features are perturbed. Measures surrogate sensitivity "
            "under input perturbation, NOT real-world cyclone outcomes."
        ),
        description=(
            "Applies moderate Gaussian noise (0.5*std on CVI/exposure/distances) and 20% binary "
            "transport degradation (bus_connectivity, has_pucca_road) to held-out test features."
        ),
        perturbation_details=(
            "Additive noise N(0, 0.5*std) on cvi_physical, cvi_social, vulnerability_exposure, "
            "log1p_dist_nearest_hospital_km, log1p_dist_nearest_shelter_km; -0.5 on road_connectivity_score "
            "and infra_composite (-0.12); 20% flip 1->0 on bus_connectivity and has_pucca_road."
        ),
    ),
    "feature_perturbation_severe": DegradationScenarioSpec(
        scenario_id="feature_perturbation_severe",
        title="Feature Perturbation — Severe Infrastructure & Access Shift (SYNTHETIC, Fixed Labels)",
        category="feature_perturbation_robustness",
        is_synthetic_perturbation=True,
        label_semantics=(
            "Reference AHP labels held fixed while features undergo severe synthetic shift. "
            "Synthetic stress test only; does NOT represent real cyclone observations."
        ),
        description=(
            "Applies Sprint 2-aligned severe infrastructure, facility-distance, and vulnerability "
            "perturbations to held-out test features while holding reference AHP labels fixed."
        ),
        perturbation_details=(
            "Flips 1->0 on has_pucca_road (40%), has_major_district_road (45%), bus_connectivity (60%); "
            "shifts road_connectivity_score (-1.2), infra_composite (-0.28), monitoring_coverage (-0.26), "
            "log1p_dist_nearest_shelter_km (+0.85), log1p_dist_nearest_hospital_km (+0.75), "
            "cvi_physical (+6.5), and vulnerability_exposure (+0.18), clipped to domain bounds."
        ),
    ),
    "missingness_data_quality_degradation": DegradationScenarioSpec(
        scenario_id="missingness_data_quality_degradation",
        title="Missingness & Data-Quality Degradation (Strict Rejection, No Imputation)",
        category="data_quality_degradation",
        is_synthetic_perturbation=True,
        label_semantics=(
            "Exact reference AHP labels on surviving non-corrupted rows; corrupted rows are strictly "
            "rejected by schema validation and reported as pipeline failures (no silent imputation)."
        ),
        description=(
            "Injects systematic NaN missingness (~8% per column across 6 monitoring/infrastructure columns, "
            "affecting ~38% of records) into held-out test features and evaluates strict schema gating."
        ),
        perturbation_details=(
            "Injects 8% NaNs into elevation_mean, avg_household_size, road_connectivity_score, "
            "drinking_water_score, n_gauges_20km, and monitoring_coverage. Rejected rows are NOT imputed."
        ),
    ),
}

DEFAULT_DEGRADATION_ORDER: List[str] = list(DEGRADATION_SCENARIOS.keys())


def load_labelled_holdout_split(
    modelling_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, List[str], Dict[str, Any]]:
    """Load canonical train reference features and labelled held-out test features/labels."""
    meta = load_model_metadata(metadata_path or DEFAULT_METADATA_PATH)
    features: List[str] = list(meta["features"])
    data_path = modelling_path or DEFAULT_MODELLING_PATH
    if not data_path.exists():
        raise FileNotFoundError(f"Modelling dataset not found at {data_path}")

    df_mod = pd.read_parquet(data_path)
    split_indices = meta.get("split_indices", {})
    train_idx = split_indices.get("train")
    test_idx = split_indices.get("test")
    if not train_idx or not test_idx:
        raise KeyError("Model metadata missing 'split_indices.train' or 'split_indices.test'.")

    ref_features = df_mod.iloc[train_idx][features].reset_index(drop=True).copy()
    test_features = df_mod.iloc[test_idx][features].reset_index(drop=True).copy()
    test_labels = df_mod.iloc[test_idx]["preparedness_tier"].astype(str).reset_index(drop=True).copy()
    return test_features, test_labels, ref_features, features, meta


def generate_degradation_scenario_data(
    scenario_id: str,
    test_features: pd.DataFrame,
    test_labels: pd.Series,
    features: Sequence[str],
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Generate deterministic feature matrix and corresponding valid labels for a scenario."""
    if scenario_id not in DEGRADATION_SCENARIOS:
        raise KeyError(f"Unknown scenario '{scenario_id}'. Available: {DEFAULT_DEGRADATION_ORDER}")

    feats = list(features)
    X_base = test_features[feats].reset_index(drop=True).copy()
    y_base = test_labels.reset_index(drop=True).copy()
    idx_offset = DEFAULT_DEGRADATION_ORDER.index(scenario_id)
    rng = np.random.default_rng(int(seed) + idx_offset * 1009)
    n = len(X_base)
    notes: Dict[str, Any] = {}

    if scenario_id == "baseline_holdout_test":
        notes["sampling"] = "exact_unmodified_holdout_test_split"

    elif scenario_id == "covariate_shift_hinterland_weighted":
        mask = (X_base["dist_coast_km"] >= 15.0) | (X_base["road_connectivity_score"] <= 2.0)
        weights = np.where(mask, 5.0, 1.0)
        probs = weights / weights.sum()
        sampled_idx = rng.choice(n, size=n, replace=True, p=probs)
        X_base = X_base.iloc[sampled_idx].reset_index(drop=True)
        y_base = y_base.iloc[sampled_idx].reset_index(drop=True)
        notes["hinterland_share"] = round(float(mask.iloc[sampled_idx].mean()), 4)

    elif scenario_id == "covariate_shift_coastal_weighted":
        mask = X_base["dist_coast_km"] < 15.0
        weights = np.where(mask, 5.0, 1.0)
        probs = weights / weights.sum()
        sampled_idx = rng.choice(n, size=n, replace=True, p=probs)
        X_base = X_base.iloc[sampled_idx].reset_index(drop=True)
        y_base = y_base.iloc[sampled_idx].reset_index(drop=True)
        notes["coastal_under_15km_share"] = round(float(mask.iloc[sampled_idx].mean()), 4)

    elif scenario_id == "feature_perturbation_moderate":
        for col, lo, hi in [
            ("cvi_physical", 2.27, 35.13),
            ("cvi_social", 2.5, 21.21),
            ("vulnerability_exposure", 0.0, 1.0),
            ("log1p_dist_nearest_hospital_km", 0.0, 5.2),
            ("log1p_dist_nearest_shelter_km", 0.0, 5.2),
        ]:
            col_std = float(X_base[col].std())
            X_base[col] = np.clip(X_base[col] + rng.normal(0.0, 0.5 * col_std, n), lo, hi)

        X_base["road_connectivity_score"] = np.clip(X_base["road_connectivity_score"] - 0.5, 0.0, 3.0)
        X_base["infra_composite"] = np.clip(X_base["infra_composite"] - 0.12, 0.0, 1.0)
        for bin_col in ("bus_connectivity", "has_pucca_road"):
            flip = (X_base[bin_col] > 0.5) & (rng.random(n) < 0.20)
            X_base.loc[flip, bin_col] = 0.0
        notes["perturbation_severity"] = "moderate"

    elif scenario_id == "feature_perturbation_severe":
        for bin_col, p_flip in [
            ("has_pucca_road", 0.40),
            ("has_major_district_road", 0.45),
            ("bus_connectivity", 0.60),
        ]:
            flip = (X_base[bin_col] > 0.5) & (rng.random(n) < p_flip)
            X_base.loc[flip, bin_col] = 0.0

        X_base["road_connectivity_score"] = np.clip(X_base["road_connectivity_score"] - 1.2, 0.0, 3.0)
        X_base["drinking_water_score"] = np.clip(X_base["drinking_water_score"] - 0.28, 0.0, 2.0)
        X_base["infra_composite"] = np.clip(X_base["infra_composite"] - 0.28, 0.0, 1.0)
        X_base["monitoring_coverage"] = np.clip(X_base["monitoring_coverage"] - 0.26, 0.0, 1.0)
        X_base["n_gauges_20km"] = np.clip(np.round(X_base["n_gauges_20km"] * 0.55), 0.0, 77.0)
        shelter_out = rng.random(n) < 0.60
        X_base.loc[shelter_out, "n_shelters_10km"] = 0.0
        X_base["evacuation_sufficiency"] = np.clip(X_base["evacuation_sufficiency"] * 0.35, 0.0, 10.0)
        X_base["log1p_dist_nearest_shelter_km"] = np.clip(X_base["log1p_dist_nearest_shelter_km"] + 0.85, 0.0, 5.2)
        X_base["log1p_dist_nearest_hospital_km"] = np.clip(X_base["log1p_dist_nearest_hospital_km"] + 0.75, 0.0, 5.2)
        X_base["cvi_physical"] = np.clip(X_base["cvi_physical"] + 6.5, 2.27, 35.13)
        X_base["vulnerability_exposure"] = np.clip(X_base["vulnerability_exposure"] + 0.18, 0.0, 1.0)
        notes["perturbation_severity"] = "severe"

    elif scenario_id == "missingness_data_quality_degradation":
        degraded_cols = [
            "elevation_mean",
            "avg_household_size",
            "road_connectivity_score",
            "drinking_water_score",
            "n_gauges_20km",
            "monitoring_coverage",
        ]
        injected: Dict[str, int] = {}
        for col in degraded_cols:
            mask = rng.random(n) < 0.08
            if not mask.any():
                mask[0] = True
            X_base[col] = X_base[col].astype(float)
            X_base.loc[mask, col] = np.nan
            injected[col] = int(mask.sum())
        notes["injected_null_counts"] = injected

    return X_base[feats].copy(), y_base, notes


def _evaluate_scenario(
    scenario_id: str,
    X: pd.DataFrame,
    y_true: pd.Series,
    ref_features: pd.DataFrame,
    features: Sequence[str],
    model: RegisteredModelContainer,
    validator: FeatureSchemaValidator,
    evaluator: ModelQualityEvaluator,
    notes: Dict[str, Any],
    seed: int,
    baseline_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate inputs, run registered model inference, and compute metrics & baseline deltas."""
    spec = DEGRADATION_SCENARIOS[scenario_id]
    total_samples = len(X)

    # Batch-level strict schema validation
    batch_schema = validator.validate(X, strict_order=True)

    # Row-level strict validation via RegisteredModelContainer (never silently impute!)
    valid_indices: List[int] = []
    rejected_indices: List[int] = []
    rejection_reasons_sample: List[str] = []

    for row_idx in range(total_samples):
        row_df = X.iloc[[row_idx]]
        try:
            model.validate_and_align_input(row_df)
            valid_indices.append(row_idx)
        except ValueError as err:
            rejected_indices.append(row_idx)
            if len(rejection_reasons_sample) < 5:
                rejection_reasons_sample.append(f"row_{row_idx}: {err}")

    valid_count = len(valid_indices)
    rejected_count = len(rejected_indices)
    rejection_rate = float(rejected_count / total_samples) if total_samples > 0 else 0.0

    # Distributional drift summary (explicitly tracked separately from performance)
    drift_rep = compute_data_drift(ref_features, X, features=list(features))

    metrics_dict: Optional[Dict[str, Any]] = None
    low_tier_recall: Optional[float] = None
    effective_coverage_accuracy: Optional[float] = None
    deltas: Optional[Dict[str, Optional[float]]] = None

    if valid_count > 0:
        X_valid = X.iloc[valid_indices].reset_index(drop=True)
        y_valid = y_true.iloc[valid_indices].reset_index(drop=True)

        preds_df = model.predict_detailed(X_valid)
        y_pred = preds_df["predicted_preparedness_tier"]
        y_probs = preds_df[["prob_high", "prob_low", "prob_medium"]].to_numpy()

        qm: ModelQualityMetrics = evaluator.evaluate(y_true=y_valid, y_pred=y_pred, y_probs=y_probs)
        metrics_dict = qm.model_dump()
        low_tier_recall = float(qm.per_class_metrics.get("Low", {}).get("recall", 0.0))
        correct_valid = int((np.array(y_valid, dtype=str) == np.array(y_pred, dtype=str)).sum())
        effective_coverage_accuracy = float(correct_valid / total_samples)

        if baseline_metrics is not None:
            b_low = baseline_metrics["per_class_metrics"]["Low"]["recall"]
            b_logloss = baseline_metrics.get("log_loss_value")
            b_boundary = baseline_metrics.get("boundary_case_ratio")
            deltas = {
                "accuracy_delta": round(qm.accuracy - baseline_metrics["accuracy"], 6),
                "macro_f1_delta": round(qm.macro_f1 - baseline_metrics["macro_f1"], 6),
                "weighted_f1_delta": round(qm.weighted_f1 - baseline_metrics["weighted_f1"], 6),
                "low_tier_recall_delta": round(low_tier_recall - b_low, 6),
                "ahp_agreement_delta": round((qm.ahp_agreement_rate or 0.0) - (baseline_metrics.get("ahp_agreement_rate") or 0.0), 6),
                "effective_coverage_accuracy_delta": round(effective_coverage_accuracy - baseline_metrics["accuracy"], 6),
                "log_loss_delta": round((qm.log_loss_value - b_logloss), 6) if (qm.log_loss_value is not None and b_logloss is not None) else None,
                "boundary_case_ratio_delta": round((qm.boundary_case_ratio - b_boundary), 6) if (qm.boundary_case_ratio is not None and b_boundary is not None) else None,
            }

    return {
        "scenario_id": spec.scenario_id,
        "title": spec.title,
        "category": spec.category,
        "is_synthetic_perturbation": spec.is_synthetic_perturbation,
        "label_semantics": spec.label_semantics,
        "description": spec.description,
        "perturbation_details": spec.perturbation_details,
        "generation_notes": notes,
        "seed": int(seed),
        "sample_counts": {
            "total_samples": total_samples,
            "valid_samples_evaluated": valid_count,
            "rejected_invalid_samples": rejected_count,
            "rejection_rate": round(rejection_rate, 4),
            "effective_coverage_accuracy": round(effective_coverage_accuracy, 6) if effective_coverage_accuracy is not None else None,
        },
        "schema_validation": {
            "batch_schema_valid": batch_schema.is_valid,
            "order_matches_strictly": batch_schema.order_matches_strictly,
            "null_counts": batch_schema.null_counts,
            "errors": batch_schema.errors,
            "rejection_reasons_sample": rejection_reasons_sample,
        },
        "distributional_drift": {
            "drifted_features_count": drift_rep.drifted_features_count,
            "total_features_evaluated": drift_rep.total_features_evaluated,
            "drift_share": round(drift_rep.drift_share, 4),
            "dataset_drift_detected": drift_rep.dataset_drift_detected,
        },
        "performance_metrics": metrics_dict,
        "low_tier_recall": round(low_tier_recall, 6) if low_tier_recall is not None else None,
        "delta_vs_baseline": deltas,
    }


def generate_degradation_chart(summary: Dict[str, Any], chart_path: Path) -> Path:
    """Create a 2-panel comparison figure of performance metrics and coverage/calibration."""
    scenarios = summary["scenarios"]
    short_labels = {
        "baseline_holdout_test": "Baseline\n(Holdout)",
        "covariate_shift_hinterland_weighted": "Cov. Shift\n(Hinterland)",
        "covariate_shift_coastal_weighted": "Cov. Shift\n(Coastal)",
        "feature_perturbation_moderate": "Perturb.\n(Moderate)*",
        "feature_perturbation_severe": "Perturb.\n(Severe)*",
        "missingness_data_quality_degradation": "Missingness\n(No Impute)",
    }

    names = [short_labels.get(s["scenario_id"], s["scenario_id"]) for s in scenarios]
    acc_vals = [
        (s["performance_metrics"]["accuracy"] if s["performance_metrics"] else 0.0) * 100.0
        for s in scenarios
    ]
    eff_acc_vals = [
        (s["sample_counts"]["effective_coverage_accuracy"] or 0.0) * 100.0
        for s in scenarios
    ]
    f1_vals = [
        (s["performance_metrics"]["macro_f1"] if s["performance_metrics"] else 0.0) * 100.0
        for s in scenarios
    ]
    low_rec_vals = [
        (s["low_tier_recall"] if s["low_tier_recall"] is not None else 0.0) * 100.0
        for s in scenarios
    ]
    rej_vals = [s["sample_counts"]["rejection_rate"] * 100.0 for s in scenarios]
    drift_vals = [s["distributional_drift"]["drift_share"] * 100.0 for s in scenarios]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), dpi=150)
    x = np.arange(len(names))
    w = 0.25

    ax1.bar(x - w, acc_vals, width=w, label="Valid-Subset Accuracy (%)", color="#4EA5D9")
    ax1.bar(x, f1_vals, width=w, label="Macro F1 (%)", color="#E5983B")
    ax1.bar(x + w, low_rec_vals, width=w, label="Low-Tier Recall (%)", color="#D9534F")
    # Overlay effective coverage accuracy marker when rejection > 0
    for i, (eff, rej) in enumerate(zip(eff_acc_vals, rej_vals)):
        if rej > 0:
            ax1.scatter([i - w], [eff], color="#111111", marker="D", s=45, zorder=5,
                        label="Effective Coverage Accuracy (%)" if i == len(names) - 1 else "")
    ax1.axhline(acc_vals[0], color="#4EA5D9", linestyle="--", linewidth=0.9, alpha=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Classification Quality Across Controlled Scenarios")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=8)

    w2 = 0.35
    ax2.bar(x - w2 / 2, drift_vals, width=w2, label="Feature Drift Share (%)", color="#9D6DE6")
    ax2.bar(x + w2 / 2, rej_vals, width=w2, label="Rejected Invalid Samples (%)", color="#7A8B99")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.5)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Distributional Drift vs Input Rejection Rate")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8)

    fig.suptitle(
        "Phase 3 Sprint 3: Surrogate Model Performance & Input Rejection Across Scenarios",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.03,
        "*Feature-perturbation scenarios hold reference AHP labels fixed (synthetic robustness test only, not real cyclone outcomes).",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#444444",
    )
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, bbox_inches="tight")
    plt.close(fig)
    return chart_path


def render_degradation_markdown(summary: Dict[str, Any]) -> str:
    """Render a structured human-readable Markdown report of the degradation experiment."""
    meta = summary["experiment_metadata"]
    lines: List[str] = [
        "# Phase 3 Sprint 3: Controlled Model Performance Degradation Report",
        "",
        f"> **METHODOLOGY & LIMITATIONS NOTICE:** {meta['disclaimer']}",
        "",
        "## 1. Experimental Setup & Methodology",
        f"- **Generated (UTC):** `{meta['generated_at_utc']}`",
        f"- **Model Evaluated:** `{meta['model_artifact_name']}` (Version `{meta['model_artifact_version']}`)",
        f"- **Dataset & Split:** `{meta['dataset_source']}` — `{meta['evaluation_split']}` (`N={meta['baseline_sample_size']}`)",
        f"- **Reproducibility Seed:** `{meta['seed']}`",
        f"- **Canonical Features:** `{len(meta['feature_schema'])} features` (strict order validated via `FeatureSchemaValidator`)",
        f"- **Class Labels:** `{meta['target_classes']}` (AHP-derived preparedness capacity tiers)",
        "",
        "## 2. Scenario Comparison Table",
        "",
        "| Scenario | Category | Valid / Total | Rejected | Drift Share | Accuracy | Eff. Cov. Acc | Macro F1 | Low Recall | Log Loss | Boundary % |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for sc in summary["scenarios"]:
        cnt = sc["sample_counts"]
        pm = sc["performance_metrics"]
        dr = sc["distributional_drift"]
        if pm:
            acc = f"{pm['accuracy']:.4f}"
            eff_acc = f"{cnt['effective_coverage_accuracy']:.4f}"
            f1 = f"{pm['macro_f1']:.4f}"
            low_r = f"{sc['low_tier_recall']:.4f}"
            ll = f"{pm['log_loss_value']:.4f}" if pm.get("log_loss_value") is not None else "N/A"
            bnd = f"{(pm.get('boundary_case_ratio') or 0.0):.1%}"
        else:
            acc = eff_acc = f1 = low_r = ll = bnd = "N/A"

        lines.append(
            f"| `{sc['scenario_id']}` | {sc['category']} | "
            f"{cnt['valid_samples_evaluated']}/{cnt['total_samples']} | "
            f"{cnt['rejected_invalid_samples']} ({cnt['rejection_rate']:.1%}) | "
            f"{dr['drift_share']:.1%} | {acc} | {eff_acc} | {f1} | {low_r} | {ll} | {bnd} |"
        )

    lines.extend(
        [
            "",
            "## 3. Metric Deltas Relative to Baseline",
            "",
            "| Scenario | Δ Accuracy | Δ Eff. Cov. Acc | Δ Macro F1 | Δ Low Recall | Δ Log Loss | Δ Boundary Share |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for sc in summary["scenarios"]:
        d = sc.get("delta_vs_baseline")
        if not d:
            lines.append(f"| `{sc['scenario_id']}` | `0.0000` (ref) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0%` |")
        else:
            ll_d = f"{d['log_loss_delta']:+.4f}" if d.get("log_loss_delta") is not None else "N/A"
            bnd_d = f"{d['boundary_case_ratio_delta']:+.1%}" if d.get("boundary_case_ratio_delta") is not None else "N/A"
            lines.append(
                f"| `{sc['scenario_id']}` | {d['accuracy_delta']:+.4f} | "
                f"{d['effective_coverage_accuracy_delta']:+.4f} | {d['macro_f1_delta']:+.4f} | "
                f"{d['low_tier_recall_delta']:+.4f} | {ll_d} | {bnd_d} |"
            )

    lines.extend(["", "## 4. Per-Scenario Details, Confusion Matrices & Limitations", ""])

    for sc in summary["scenarios"]:
        pm = sc["performance_metrics"]
        cnt = sc["sample_counts"]
        sv = sc["schema_validation"]
        lines.extend(
            [
                f"### {sc['title']}",
                f"- **Scenario ID:** `{sc['scenario_id']}` | **Synthetic Perturbation:** `{sc['is_synthetic_perturbation']}`",
                f"- **Label Semantics:** {sc['label_semantics']}",
                f"- **Perturbation / Sampling:** {sc['perturbation_details']}",
                f"- **Batch Schema Valid:** `{sv['batch_schema_valid']}` | **Evaluated:** `{cnt['valid_samples_evaluated']}/{cnt['total_samples']}` | **Rejected:** `{cnt['rejected_invalid_samples']}`",
            ]
        )
        if sv["null_counts"]:
            lines.append(f"- **Injected Null Counts:** `{sv['null_counts']}`")
        if pm:
            per_cls = pm["per_class_metrics"]
            cls_str = ", ".join(
                f"{cls}: P={per_cls[cls]['precision']:.3f}/R={per_cls[cls]['recall']:.3f}/F1={per_cls[cls]['f1_score']:.3f} (n={int(per_cls[cls]['support'])})"
                for cls in TARGET_CLASSES
                if cls in per_cls
            )
            lines.append(f"- **Per-Tier Metrics:** {cls_str}")
            lines.append(f"- **AHP Agreement Rate:** `{pm['ahp_agreement_rate']:.4f}` | **Confusion Matrix (`{pm['confusion_matrix']['labels']}`):** `{pm['confusion_matrix']['matrix']}`")
            if pm.get("brier_scores"):
                b_str = ", ".join(f"{k}={v:.4f}" for k, v in pm["brier_scores"].items())
                lines.append(f"- **Brier Scores:** {b_str} | **Log Loss:** `{pm['log_loss_value']:.4f}`")
        lines.append("")

    if meta.get("chart_file"):
        lines.extend(
            [
                "## 5. Visual Comparison",
                f"Generated chart: `{Path(meta['chart_file']).name}`",
                "",
            ]
        )

    return "\n".join(lines)


def run_degradation_experiment(
    output_dir: Optional[Path] = None,
    seed: int = 42,
    scenarios: Optional[Sequence[str]] = None,
    modelling_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
    model_container: Optional[RegisteredModelContainer] = None,
) -> Dict[str, Any]:
    """Run controlled performance degradation scenarios and save JSON, Markdown, and chart artifacts."""
    out_dir = Path(output_dir or DEFAULT_DEGRADATION_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = metadata_path or DEFAULT_METADATA_PATH
    test_X, test_y, ref_X, features, meta = load_labelled_holdout_split(
        modelling_path=modelling_path, metadata_path=meta_path
    )

    model = model_container or load_registered_model("village-preparedness-classifier:v1.0.0")
    validator = FeatureSchemaValidator(meta_path)
    evaluator = ModelQualityEvaluator(class_names=TARGET_CLASSES)

    selected = list(scenarios) if scenarios else list(DEFAULT_DEGRADATION_ORDER)
    if "baseline_holdout_test" in selected:
        # Ensure baseline runs first so deltas are always available
        selected = ["baseline_holdout_test"] + [s for s in selected if s != "baseline_holdout_test"]

    results: List[Dict[str, Any]] = []
    baseline_metrics: Optional[Dict[str, Any]] = None

    for scenario_id in selected:
        logger.info(f"Evaluating Phase 3 Sprint 3 scenario '{scenario_id}' (seed={seed})...")
        X_sc, y_sc, notes = generate_degradation_scenario_data(
            scenario_id=scenario_id,
            test_features=test_X,
            test_labels=test_y,
            features=features,
            seed=seed,
        )
        res = _evaluate_scenario(
            scenario_id=scenario_id,
            X=X_sc,
            y_true=y_sc,
            ref_features=ref_X,
            features=features,
            model=model,
            validator=validator,
            evaluator=evaluator,
            notes=notes,
            seed=seed,
            baseline_metrics=baseline_metrics,
        )
        if scenario_id == "baseline_holdout_test" and res["performance_metrics"] is not None:
            baseline_metrics = res["performance_metrics"]
        results.append(res)

    chart_path = out_dir / "degradation_comparison.png"
    summary: Dict[str, Any] = {
        "experiment_metadata": {
            "phase": "Phase 3 Sprint 3",
            "title": "Controlled Model Performance Degradation Experiments",
            "disclaimer": METHODOLOGY_DISCLAIMER,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": int(seed),
            "model_artifact_name": "village-preparedness-classifier",
            "model_artifact_version": model.artifact_version,
            "dataset_source": str(modelling_path or DEFAULT_MODELLING_PATH),
            "evaluation_split": "split_70_15_15 held-out test split",
            "baseline_sample_size": len(test_X),
            "reference_sample_size": len(ref_X),
            "feature_schema": features,
            "target_classes": TARGET_CLASSES,
            "chart_file": str(chart_path),
        },
        "scenarios": results,
    }

    generate_degradation_chart(summary, chart_path)

    json_path = out_dir / "degradation_experiment_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_path = out_dir / "degradation_experiment_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_degradation_markdown(summary))

    logger.info(f"Saved Phase 3 Sprint 3 degradation experiment artifacts to {out_dir}")
    return summary
