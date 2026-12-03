"""Versioned, Reproducible Reference Baseline Statistics Persistence (Phase 3 Drift Stage 1).

Generates, serializes, loads, and validates baseline reference statistics artifacts for:
1. `village-preparedness-classifier` (v1.0.0): Strictly restricted to the verified 70%
   stratified training split (N=1,315 of 1,879 units in `modelling_dataset.parquet`).
   Validation (N=282) and held-out test (N=282) records are strictly excluded.
2. `coastal-vulnerability-kmeans` (v1.0.0): Strictly restricted to the 622 Dakshina Kannada
   and Udupi study-area units in `coastal_prioritization_baseline.parquet` across the
   4 canonical clustering dimensions (1,257 Uttara Kannada units excluded).

Guarantees:
- Fail-fast split verification: never silently substitutes the full dataset when split
  metadata is missing, mismatched, or overlapping.
- Reuses canonical `MODEL_FEATURES`, `make_70_15_15_splits`, `FeatureSchemaValidator`,
  `CLUSTERING_DIMENSION_COLUMNS`, and `compute_file_sha256` without altering model binaries,
  source datasets, or `models/model_registry.json`.
- PSI bin edges and reference counts match `src.monitoring.model_quality.compute_psi`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.models.clustering import ARCHETYPE_LABELS_K4, CLUSTERING_DIMENSION_COLUMNS
from src.models.registry.local_registry import DEFAULT_REGISTRY_PATH, compute_file_sha256
from src.models.train_and_serialize_logistic_model import MODEL_FEATURES, make_70_15_15_splits
from src.monitoring.model_quality import (
    CATEGORICAL_FEATURES,
    DEFAULT_CORRECTION_METHOD,
    DEFAULT_ENCODER_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_MIN_DRIFT_SAMPLES,
    DEFAULT_MIN_EVALUATED_RATIO,
    DEFAULT_PIPELINE_PATH,
    DEFAULT_PSI_ALERT_THRESHOLD,
    TARGET_CLASSES,
    DataDriftReport,
    FeatureDriftResult,
    FeatureSchemaValidator,
    _clean_numeric_1d,
    _finalize_data_drift_report,
    _psi_from_counts,
    _validate_drift_controls,
    compute_categorical_drift,
    load_model_metadata,
)

BASELINE_SCHEMA_VERSION = "1.0.0"
DEFAULT_PSI_NUM_BINS = 10
DEFAULT_PSI_EPSILON = 1e-4

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CYCLONE_DATA_DIR", PROJECT_ROOT / "data" / "processed"))
MODEL_DIR = Path(os.environ.get("CYCLONE_MODEL_DIR", PROJECT_ROOT / "models"))
DEFAULT_BASELINES_DIR = MODEL_DIR / "baselines"

DEFAULT_MODELLING_PATH = DATA_DIR / "modelling_dataset.parquet"
DEFAULT_COASTAL_BASELINE_PATH = DATA_DIR / "coastal_prioritization_baseline.parquet"
DEFAULT_ARCHETYPES_PATH = DATA_DIR / "coastal_vulnerability_archetypes.parquet"
DEFAULT_PROBABILITIES_PATH = DATA_DIR / "village_preparedness_probabilities.parquet"

DEFAULT_KMEANS_MODEL_PATH = MODEL_DIR / "kmeans_k4_model.joblib"
DEFAULT_KMEANS_SCALER_PATH = MODEL_DIR / "kmeans_scaler.joblib"
DEFAULT_KMEANS_METADATA_PATH = MODEL_DIR / "kmeans_metadata.json"

DEFAULT_CLASSIFIER_BASELINE_PATH = (
    DEFAULT_BASELINES_DIR / "village-preparedness-classifier_v1.0.0_baseline.json"
)
DEFAULT_KMEANS_BASELINE_PATH = (
    DEFAULT_BASELINES_DIR / "coastal-vulnerability-kmeans_v1.0.0_baseline.json"
)


class PsiHistogramSpec(BaseModel):
    """Reference histogram specification compatible with `compute_psi`."""

    strategy: str = Field(
        default="quantile_edges_matching_compute_psi",
        description="Reference quantile binning matching src.monitoring.model_quality.compute_psi",
    )
    num_bins_requested: int = DEFAULT_PSI_NUM_BINS
    num_bins_actual: int
    epsilon_smoothing: float = DEFAULT_PSI_EPSILON
    bin_edges: List[float]
    counts: List[int]
    proportions: List[float]


class NumericFeatureSummary(BaseModel):
    """Deterministic summary statistics and PSI histogram for a continuous feature or probability."""

    count: int
    missing_count: int
    mean: float
    std: float
    population_std: float
    median: float
    min: float
    max: float
    q25: float
    q75: float
    iqr: float
    psi_histogram: PsiHistogramSpec


class CategoryCount(BaseModel):
    """Frequency and proportion for a single categorical level."""

    count: int
    proportion: float


class CategoricalFeatureSummary(BaseModel):
    """Category frequency distribution for a discrete/binary feature."""

    count: int
    missing_count: int
    dtype: str
    categories: Dict[str, CategoryCount]


class DiscreteDistributionSummary(BaseModel):
    """Discrete class or cluster distribution summary."""

    total_count: int
    counts: Dict[str, int]
    proportions: Dict[str, float]


class ClassifierReferenceProbabilities(BaseModel):
    """Reference prediction probabilities on the training split (High, Low, Medium)."""

    source: str
    sample_count: int
    verified_against_probabilities_parquet: bool
    max_abs_diff_vs_parquet: Optional[float] = None
    train_ahp_agreement_rate: float
    boundary_case_count: int
    boundary_case_ratio: float
    predicted_class_distribution: DiscreteDistributionSummary
    per_class_probabilities: Dict[str, NumericFeatureSummary]


class ClassifierBaselineArtifact(BaseModel):
    """Versioned reference statistics artifact for `village-preparedness-classifier`."""

    artifact_schema_version: str = BASELINE_SCHEMA_VERSION
    generated_at_utc: str
    deterministic_seed: int
    model: Dict[str, Any]
    dataset_provenance: Dict[str, Any]
    feature_schema: Dict[str, Any]
    numerical_feature_statistics: Dict[str, NumericFeatureSummary]
    categorical_feature_frequencies: Dict[str, CategoricalFeatureSummary]
    reference_class_distribution: DiscreteDistributionSummary
    reference_prediction_probabilities: ClassifierReferenceProbabilities


class KMeansBaselineArtifact(BaseModel):
    """Separate versioned reference statistics artifact for `coastal-vulnerability-kmeans`."""

    artifact_schema_version: str = BASELINE_SCHEMA_VERSION
    generated_at_utc: str
    deterministic_seed: int
    model: Dict[str, Any]
    dataset_provenance: Dict[str, Any]
    feature_schema: Dict[str, Any]
    scaler_parameters: Dict[str, Any]
    numerical_feature_statistics: Dict[str, NumericFeatureSummary]
    cluster_proportions: Dict[str, Any]


class BaselineValidationResult(BaseModel):
    """Structured result from validating a persisted baseline artifact."""

    is_valid: bool
    artifact_path: str
    model_identifier: str
    model_version: str
    checks_passed: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


def _round_float(val: float, digits: int = 8) -> float:
    return float(round(float(val), digits))


def compute_psi_histogram_spec(
    reference_values: np.ndarray,
    num_bins: int = DEFAULT_PSI_NUM_BINS,
) -> PsiHistogramSpec:
    """Compute reference PSI bin edges and counts matching `compute_psi` semantics."""
    arr = np.asarray(reference_values, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("Reference array for PSI histogram must be non-empty 1D numeric data.")
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError("Reference array for PSI histogram contains NaN or Inf values.")

    min_v = float(arr.min())
    max_v = float(arr.max())
    if min_v == max_v:
        # Constant feature: single centered bin avoids artificial empty quantile bins.
        unique_edges = np.array([min_v - 0.5, min_v + 0.5], dtype=float)
    else:
        quantiles = np.linspace(0, 100, num_bins + 1)
        raw_quantiles = np.percentile(arr, quantiles)
        if len(np.unique(raw_quantiles)) < 3:
            # Heavily discrete/collapsed quantiles (e.g., 2 distinct values): fall back to uniform bins.
            unique_edges = np.linspace(min_v - 1e-5, max_v + 1e-5, num_bins + 1)
        else:
            bin_edges = raw_quantiles.copy()
            bin_edges[0] -= 1e-5
            bin_edges[-1] += 1e-5
            unique_edges = np.unique(bin_edges)

    counts_arr, _ = np.histogram(arr, bins=unique_edges)
    counts = [int(c) for c in counts_arr]
    total = len(arr)
    proportions = [_round_float(c / total) for c in counts]

    return PsiHistogramSpec(
        num_bins_requested=num_bins,
        num_bins_actual=len(counts),
        epsilon_smoothing=DEFAULT_PSI_EPSILON,
        bin_edges=[float(e) for e in unique_edges],
        counts=counts,
        proportions=proportions,
    )


def compute_numeric_summary(
    series: Union[pd.Series, np.ndarray],
    num_bins: int = DEFAULT_PSI_NUM_BINS,
) -> NumericFeatureSummary:
    """Compute deterministic summary statistics and PSI histogram for a 1D numeric vector."""
    s = pd.Series(series)
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        try:
            arr = s.astype(float).to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Numeric reference series contains non-numeric values: {exc}") from exc
    else:
        arr = s.to_numpy(dtype=float)

    missing_count = int(np.isnan(arr).sum())
    if missing_count > 0:
        raise ValueError(f"Numeric reference series contains {missing_count} missing values.")
    if len(arr) == 0:
        raise ValueError("Cannot summarize empty numeric series.")
    if np.isinf(arr).any():
        raise ValueError("Numeric reference series contains +/-Inf values.")

    q25, median, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    std_sample = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    std_pop = float(np.std(arr, ddof=0))

    return NumericFeatureSummary(
        count=int(len(arr)),
        missing_count=0,
        mean=_round_float(float(np.mean(arr))),
        std=_round_float(std_sample),
        population_std=_round_float(std_pop),
        median=_round_float(float(median)),
        min=_round_float(float(np.min(arr))),
        max=_round_float(float(np.max(arr))),
        q25=_round_float(float(q25)),
        q75=_round_float(float(q75)),
        iqr=_round_float(float(q75 - q25)),
        psi_histogram=compute_psi_histogram_spec(arr, num_bins=num_bins),
    )


def _format_category_key(val: Any) -> str:
    if isinstance(val, (float, np.floating)) and float(val).is_integer():
        return str(int(val))
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return str(val)


def compute_categorical_summary(series: pd.Series) -> CategoricalFeatureSummary:
    """Compute exact category counts and proportions for a discrete/binary column."""
    missing_count = int(series.isna().sum())
    if missing_count > 0:
        raise ValueError(f"Categorical reference series '{series.name}' contains {missing_count} missing values.")
    total = int(len(series))
    if total == 0:
        raise ValueError("Cannot summarize empty categorical series.")

    vc = series.value_counts(dropna=False)
    categories: Dict[str, CategoryCount] = {}
    for raw_k in sorted(vc.index, key=lambda x: _format_category_key(x)):
        cnt = int(vc[raw_k])
        categories[_format_category_key(raw_k)] = CategoryCount(
            count=cnt,
            proportion=_round_float(cnt / total),
        )

    return CategoricalFeatureSummary(
        count=total,
        missing_count=0,
        dtype=str(series.dtype),
        categories=categories,
    )


def compute_discrete_distribution(
    values: Sequence[Any],
    expected_keys: Optional[Sequence[str]] = None,
) -> DiscreteDistributionSummary:
    """Compute counts and normalized proportions over discrete labels."""
    s = pd.Series(list(values)).astype(str)
    total = int(len(s))
    if total == 0:
        raise ValueError("Cannot compute distribution on empty sequence.")
    vc = s.value_counts().to_dict()
    keys = list(expected_keys) if expected_keys is not None else sorted(vc.keys())
    counts = {str(k): int(vc.get(str(k), 0)) for k in keys}
    proportions = {str(k): _round_float(counts[str(k)] / total) for k in keys}
    return DiscreteDistributionSummary(total_count=total, counts=counts, proportions=proportions)


def _rel_path_str(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def verify_and_extract_classifier_training_split(
    df_mod: pd.DataFrame,
    metadata: Dict[str, Any],
    label_encoder: Any,
) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Strictly verify split_indices and extract ONLY the training split (expected N=1,315).

    Raises ValueError/KeyError on missing split metadata, split overlap, or parity mismatch;
    never substitutes the full dataset.
    """
    features: List[str] = list(metadata.get("features", []))
    if features != MODEL_FEATURES:
        raise ValueError(
            "Metadata feature list/order does not match canonical MODEL_FEATURES "
            f"(metadata count={len(features)}, canonical count={len(MODEL_FEATURES)})."
        )

    missing_cols = [c for c in [*features, "preparedness_tier"] if c not in df_mod.columns]
    if missing_cols:
        raise KeyError(f"Modelling dataset missing required column(s): {missing_cols}")

    split_indices = metadata.get("split_indices")
    if not isinstance(split_indices, dict):
        raise KeyError(
            "Model metadata lacks 'split_indices'. Refusing to silently substitute the full dataset."
        )

    for split_name in ("train", "val", "test"):
        if split_name not in split_indices or not split_indices[split_name]:
            raise KeyError(f"Model metadata missing non-empty 'split_indices.{split_name}'.")

    train_idx = list(split_indices["train"])
    val_idx = list(split_indices["val"])
    test_idx = list(split_indices["test"])

    s_tr, s_va, s_te = set(train_idx), set(val_idx), set(test_idx)
    if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
        raise ValueError("Split leakage detected: train/val/test indices overlap.")
    if len(train_idx) + len(val_idx) + len(test_idx) != len(df_mod):
        raise ValueError(
            f"Split index counts ({len(train_idx)}+{len(val_idx)}+{len(test_idx)}) "
            f"do not equal dataset row count ({len(df_mod)})."
        )
    if len(train_idx) != len(s_tr) or len(val_idx) != len(s_va) or len(test_idx) != len(s_te):
        raise ValueError("Duplicate row indices detected inside split_indices.")

    split_cfg = metadata.get("split_configuration", {})
    seed = int(split_cfg.get("random_state", 42))
    expected_train_size = int(split_cfg.get("train_size", 1315))
    if len(train_idx) != expected_train_size:
        raise ValueError(
            f"Training split size {len(train_idx)} does not match "
            f"split_configuration.train_size={expected_train_size}."
        )

    # Cross-check against deterministic split reproduction function
    y_raw = df_mod["preparedness_tier"].astype(str)
    y_enc = label_encoder.transform(y_raw)
    rep_tr, rep_va, rep_te, _, _, _ = make_70_15_15_splits(
        df_mod[features], y_enc, random_state=seed
    )
    if list(rep_tr) != train_idx or list(rep_va) != val_idx or list(rep_te) != test_idx:
        raise ValueError(
            "Stored split_indices in metadata do not match deterministic make_70_15_15_splits() reproduction."
        )

    X_train = df_mod.iloc[train_idx][features].reset_index(drop=True).copy()
    y_train = y_raw.iloc[train_idx].reset_index(drop=True).copy()
    return X_train, y_train, np.asarray(train_idx, dtype=int)


def _inspect_registry_provenance_discrepancy(
    registry_path: Path,
    actual_total_rows: int,
    actual_split_sizes: Tuple[int, int, int],
) -> Optional[str]:
    """Check models/model_registry.json v1.0.0 provenance vs verified dataset metadata without mutating registry."""
    if not registry_path.is_file():
        return None
    with open(registry_path, "r", encoding="utf-8") as f:
        reg = json.load(f)
    v1 = (
        reg.get("models", {})
        .get("village-preparedness-classifier", {})
        .get("versions", {})
        .get("v1.0.0", {})
    )
    prov = v1.get("provenance", {})
    reg_samples = prov.get("samples_total")
    reg_split = prov.get("split_ratio")
    if reg_samples != actual_total_rows or reg_split != "70/15/15 train/val/test":
        return (
            f"KNOWN REGISTRY PROVENANCE DISCREPANCY (not modified): models/model_registry.json "
            f"v1.0.0 records provenance.samples_total={reg_samples} and split_ratio='{reg_split}', "
            f"whereas modelling_dataset.parquet and logistic_regression_metadata.json verify "
            f"{actual_total_rows} total rows with a 70/15/15 stratified split "
            f"({actual_split_sizes[0]}/{actual_split_sizes[1]}/{actual_split_sizes[2]})."
        )
    return None


def build_classifier_baseline(
    modelling_path: Path = DEFAULT_MODELLING_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    pipeline_path: Path = DEFAULT_PIPELINE_PATH,
    encoder_path: Path = DEFAULT_ENCODER_PATH,
    probabilities_path: Optional[Path] = DEFAULT_PROBABILITIES_PATH,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    model_version: str = "v1.0.0",
    num_bins: int = DEFAULT_PSI_NUM_BINS,
    generated_at_utc: Optional[str] = None,
) -> ClassifierBaselineArtifact:
    """Build deterministic reference statistics for `village-preparedness-classifier` from its training split."""
    if not modelling_path.is_file():
        raise FileNotFoundError(f"Modelling dataset not found at {modelling_path}")
    for req_p in (metadata_path, pipeline_path, encoder_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required model artifact not found at {req_p}")

    metadata = load_model_metadata(metadata_path)
    pipeline = joblib.load(pipeline_path)
    label_encoder = joblib.load(encoder_path)
    df_mod = pd.read_parquet(modelling_path)

    X_train, y_train, train_idx = verify_and_extract_classifier_training_split(
        df_mod=df_mod, metadata=metadata, label_encoder=label_encoder
    )

    # Validate strict 26-feature schema on training reference split
    validator = FeatureSchemaValidator(metadata_path)
    schema_res = validator.validate(X_train, strict_order=True)
    if not schema_res.is_valid or not schema_res.order_matches_strictly:
        raise ValueError(f"Training split failed strict schema validation: {schema_res.errors}")

    features: List[str] = list(metadata["features"])
    categorical_feats = [f for f in CATEGORICAL_FEATURES if f in features]
    numerical_feats = [f for f in features if f not in categorical_feats]

    numerical_stats = {
        feat: compute_numeric_summary(X_train[feat], num_bins=num_bins)
        for feat in numerical_feats
    }
    categorical_stats = {
        feat: compute_categorical_summary(X_train[feat])
        for feat in categorical_feats
    }
    ref_class_dist = compute_discrete_distribution(y_train, expected_keys=TARGET_CLASSES)

    # Compute reference prediction probabilities using the verified pipeline & encoder
    raw_preds = pipeline.predict(X_train)
    pred_labels = label_encoder.inverse_transform(raw_preds)
    raw_probs = pipeline.predict_proba(X_train)
    clf_classes = pipeline.named_steps["model"].classes_
    class_index_map = {
        str(label_encoder.inverse_transform([c])[0]): idx
        for idx, c in enumerate(clf_classes)
    }

    aligned_probs: Dict[str, np.ndarray] = {}
    for cls in TARGET_CLASSES:
        if cls not in class_index_map:
            raise KeyError(f"Target class '{cls}' missing from model classes_ mapping.")
        aligned_probs[cls] = raw_probs[:, class_index_map[cls]]

    prob_matrix = np.column_stack([aligned_probs[cls] for cls in TARGET_CLASSES])
    row_sums = prob_matrix.sum(axis=1, keepdims=True)
    if not np.allclose(row_sums, 1.0, atol=1e-5):
        raise ValueError("Predicted reference probabilities violate simplex sum == 1.0.")

    sorted_probs = np.sort(prob_matrix, axis=1)
    max_prob = sorted_probs[:, -1]
    margin = sorted_probs[:, -1] - sorted_probs[:, -2]
    is_boundary = (margin < 0.10) | (max_prob < 0.60)
    ahp_agreement = float(np.mean(np.asarray(pred_labels, dtype=str) == y_train.to_numpy(dtype=str)))

    # Optional cross-verification against village_preparedness_probabilities.parquet
    verified_vs_parquet = False
    max_abs_diff: Optional[float] = None
    if probabilities_path is not None and probabilities_path.is_file():
        df_prob = pd.read_parquet(probabilities_path)
        if len(df_prob) == len(df_mod):
            diffs = [
                float(
                    np.max(
                        np.abs(
                            np.round(aligned_probs[cls], 4)
                            - df_prob.iloc[train_idx][f"prob_{cls.lower()}"].to_numpy()
                        )
                    )
                )
                for cls in TARGET_CLASSES
            ]
            max_abs_diff = _round_float(max(diffs))
            verified_vs_parquet = max_abs_diff <= 1e-4

    per_class_prob_stats = {
        cls: compute_numeric_summary(aligned_probs[cls], num_bins=num_bins)
        for cls in TARGET_CLASSES
    }
    pred_class_dist = compute_discrete_distribution(pred_labels, expected_keys=TARGET_CLASSES)

    split_cfg = metadata.get("split_configuration", {})
    seed = int(split_cfg.get("random_state", 42))
    val_size = len(metadata["split_indices"]["val"])
    test_size = len(metadata["split_indices"]["test"])
    discrepancy_note = _inspect_registry_provenance_discrepancy(
        registry_path=registry_path,
        actual_total_rows=len(df_mod),
        actual_split_sizes=(len(X_train), val_size, test_size),
    )

    return ClassifierBaselineArtifact(
        artifact_schema_version=BASELINE_SCHEMA_VERSION,
        generated_at_utc=generated_at_utc or datetime.now(timezone.utc).isoformat(),
        deterministic_seed=seed,
        model={
            "model_name": "village-preparedness-classifier",
            "model_version": model_version,
            "model_artifact": metadata.get("model_artifact", "logistic_regression_tier.joblib"),
            "model_type": metadata.get("model_type"),
            "framework": metadata.get("framework", "scikit-learn"),
            "scikit_learn_version": metadata.get("scikit_learn_version"),
            "artifact_files_sha256": {
                "logistic_regression_tier.joblib": compute_file_sha256(pipeline_path),
                "label_encoder.joblib": compute_file_sha256(encoder_path),
                "logistic_regression_metadata.json": compute_file_sha256(metadata_path),
            },
        },
        dataset_provenance={
            "dataset_path": _rel_path_str(modelling_path),
            "dataset_sha256": compute_file_sha256(modelling_path),
            "total_dataset_rows": int(len(df_mod)),
            "split_strategy": split_cfg.get("split_name", "split_70_15_15"),
            "split_random_state": seed,
            "reference_split": "train",
            "reference_sample_count": int(len(X_train)),
            "excluded_splits": {
                "val": int(val_size),
                "test": int(test_size),
            },
            "split_disjoint_verified": True,
            "split_reproduction_parity_verified": True,
            "registry_provenance_discrepancy_detected": discrepancy_note is not None,
            "registry_provenance_discrepancy_note": discrepancy_note,
        },
        feature_schema={
            "feature_count": len(features),
            "feature_order_is_strict": True,
            "features": features,
            "feature_dtypes": {col: str(df_mod[col].dtype) for col in features},
            "numerical_features": numerical_feats,
            "categorical_features": categorical_feats,
            "target_variable": "preparedness_tier",
            "target_classes": TARGET_CLASSES,
        },
        numerical_feature_statistics=numerical_stats,
        categorical_feature_frequencies=categorical_stats,
        reference_class_distribution=ref_class_dist,
        reference_prediction_probabilities=ClassifierReferenceProbabilities(
            source="model.predict_proba(X_train) on verified train split (N=1,315)",
            sample_count=int(len(X_train)),
            verified_against_probabilities_parquet=verified_vs_parquet,
            max_abs_diff_vs_parquet=max_abs_diff,
            train_ahp_agreement_rate=_round_float(ahp_agreement),
            boundary_case_count=int(is_boundary.sum()),
            boundary_case_ratio=_round_float(float(is_boundary.mean())),
            predicted_class_distribution=pred_class_dist,
            per_class_probabilities=per_class_prob_stats,
        ),
    )


def build_kmeans_baseline(
    coastal_baseline_path: Path = DEFAULT_COASTAL_BASELINE_PATH,
    archetypes_path: Path = DEFAULT_ARCHETYPES_PATH,
    kmeans_model_path: Path = DEFAULT_KMEANS_MODEL_PATH,
    kmeans_scaler_path: Path = DEFAULT_KMEANS_SCALER_PATH,
    kmeans_metadata_path: Path = DEFAULT_KMEANS_METADATA_PATH,
    model_version: str = "v1.0.0",
    num_bins: int = DEFAULT_PSI_NUM_BINS,
    generated_at_utc: Optional[str] = None,
) -> KMeansBaselineArtifact:
    """Build a separate reference statistics artifact for `coastal-vulnerability-kmeans` (N=622 study units)."""
    for req_p in (
        coastal_baseline_path,
        archetypes_path,
        kmeans_model_path,
        kmeans_scaler_path,
        kmeans_metadata_path,
    ):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required K-Means artifact or dataset not found at {req_p}")

    with open(kmeans_metadata_path, "r", encoding="utf-8") as f:
        km_meta = json.load(f)
    km_model = joblib.load(kmeans_model_path)
    km_scaler = joblib.load(kmeans_scaler_path)

    df_base = pd.read_parquet(coastal_baseline_path)
    df_arch = pd.read_parquet(archetypes_path)

    features = list(km_meta.get("features", []))
    if features != CLUSTERING_DIMENSION_COLUMNS:
        raise ValueError(
            f"K-Means metadata features {features} do not match canonical {CLUSTERING_DIMENSION_COLUMNS}."
        )
    if len(df_base) != len(df_arch):
        raise ValueError(
            f"Row count mismatch between {coastal_baseline_path.name} ({len(df_base)}) "
            f"and {archetypes_path.name} ({len(df_arch)})."
        )

    missing_cols = [c for c in features if c not in df_base.columns]
    if missing_cols:
        raise KeyError(f"Coastal prioritization baseline missing K-Means columns: {missing_cols}")

    X_df = df_base[features].copy()
    if X_df.isna().any().any() or np.isinf(X_df.to_numpy(dtype=float)).any():
        raise ValueError("K-Means reference features contain NaN or Inf values.")

    # Verify serialized scaler + model reproduce persisted archetype assignments 100%
    X_scaled = km_scaler.transform(X_df.to_numpy(dtype=float))
    predicted_clusters = km_model.predict(X_scaled)
    if "vulnerability_archetype_id" not in df_arch.columns:
        raise KeyError(f"Missing 'vulnerability_archetype_id' in {archetypes_path}")
    persisted_clusters = df_arch["vulnerability_archetype_id"].to_numpy(dtype=int)
    if not np.array_equal(predicted_clusters, persisted_clusters):
        raise ValueError(
            "Serialized K-Means model+scaler predictions do not match coastal_vulnerability_archetypes.parquet."
        )

    numerical_stats = {
        feat: compute_numeric_summary(X_df[feat], num_bins=num_bins)
        for feat in features
    }

    n_clusters = int(km_meta.get("n_clusters", 4))
    cluster_keys = [str(i) for i in range(n_clusters)]
    cluster_dist = compute_discrete_distribution(predicted_clusters, expected_keys=cluster_keys)
    cluster_details = {
        str(cid): {
            "count": cluster_dist.counts[str(cid)],
            "proportion": cluster_dist.proportions[str(cid)],
            "short_label": ARCHETYPE_LABELS_K4.get(cid, {}).get("short_label", f"Cluster {cid}"),
        }
        for cid in range(n_clusters)
    }

    seed = int(km_meta.get("random_state", 42))
    return KMeansBaselineArtifact(
        artifact_schema_version=BASELINE_SCHEMA_VERSION,
        generated_at_utc=generated_at_utc or datetime.now(timezone.utc).isoformat(),
        deterministic_seed=seed,
        model={
            "model_name": "coastal-vulnerability-kmeans",
            "model_version": model_version,
            "algorithm": km_meta.get("algorithm", "KMeans"),
            "n_clusters": n_clusters,
            "n_init": int(km_meta.get("n_init", 20)),
            "artifact_files_sha256": {
                "kmeans_k4_model.joblib": compute_file_sha256(kmeans_model_path),
                "kmeans_scaler.joblib": compute_file_sha256(kmeans_scaler_path),
                "kmeans_metadata.json": compute_file_sha256(kmeans_metadata_path),
                "coastal_vulnerability_archetypes.parquet": compute_file_sha256(archetypes_path),
            },
        },
        dataset_provenance={
            "dataset_path": _rel_path_str(coastal_baseline_path),
            "dataset_sha256": compute_file_sha256(coastal_baseline_path),
            "archetypes_dataset_path": _rel_path_str(archetypes_path),
            "archetypes_dataset_sha256": compute_file_sha256(archetypes_path),
            "study_area": "Dakshina Kannada and Udupi (622 coastal revenue units)",
            "reference_sample_count": int(len(X_df)),
            "excluded_out_of_study_area_units": 1257,
            "assignment_reproduction_verified": True,
            "note": (
                "Separate unsupervised baseline population; strictly isolated from the 1,315-unit "
                "classifier training split."
            ),
        },
        feature_schema={
            "feature_count": len(features),
            "feature_order_is_strict": True,
            "features": features,
            "feature_dtypes": {col: str(df_base[col].dtype) for col in features},
            "scaling": "sklearn.preprocessing.StandardScaler",
        },
        scaler_parameters={
            "mean": [float(v) for v in km_scaler.mean_],
            "scale": [float(v) for v in km_scaler.scale_],
            "cluster_centers_scaled": [[float(x) for x in row] for row in km_model.cluster_centers_],
        },
        numerical_feature_statistics=numerical_stats,
        cluster_proportions={
            "total_count": cluster_dist.total_count,
            "counts": cluster_dist.counts,
            "proportions": cluster_dist.proportions,
            "clusters": cluster_details,
        },
    )


def save_baseline_artifact(
    artifact: Union[ClassifierBaselineArtifact, KMeansBaselineArtifact],
    output_path: Path,
) -> Path:
    """Write a validated Pydantic baseline artifact to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(artifact.model_dump_json(indent=2) + "\n")
    return output_path


def compute_psi_from_histogram_spec(
    histogram_spec: Union[PsiHistogramSpec, Dict[str, Any]],
    current_values: Any,
) -> float:
    """Calculate PSI directly against a persisted Stage 1 PsiHistogramSpec without raw reference rows."""
    spec = (
        histogram_spec
        if isinstance(histogram_spec, PsiHistogramSpec)
        else PsiHistogramSpec.model_validate(histogram_spec)
    )
    if len(spec.counts) == 0 or len(spec.bin_edges) != len(spec.counts) + 1:
        raise ValueError("Invalid PsiHistogramSpec: bin_edges length must equal counts length + 1.")
    edges = np.asarray(spec.bin_edges, dtype=float)
    if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0.0):
        raise ValueError("Invalid PsiHistogramSpec: bin_edges must be finite and strictly increasing.")

    cur = _clean_numeric_1d(current_values, field_name="current_values")
    if len(cur) == 0 or sum(spec.counts) <= 0:
        return 0.0

    eps = float(spec.epsilon_smoothing)
    if len(spec.counts) == 1:
        # Constant baseline feature stored as a single centered interval [edges[0], edges[1]].
        lo, hi = float(edges[0]), float(edges[1])
        in_band = int(np.sum((cur >= lo) & (cur <= hi)))
        out_band = int(len(cur) - in_band)
        if out_band == 0:
            return 0.0
        return _psi_from_counts([spec.counts[0], 0], [in_band, out_band], eps=eps)

    open_edges = edges.copy()
    open_edges[0] = -np.inf
    open_edges[-1] = np.inf
    cur_counts, _ = np.histogram(cur, bins=open_edges)
    return _psi_from_counts(spec.counts, cur_counts, eps=eps)


def evaluate_dataframe_against_baseline(
    baseline: Union[ClassifierBaselineArtifact, KMeansBaselineArtifact, Dict[str, Any]],
    current_df: pd.DataFrame,
    *,
    alpha: float = 0.05,
    psi_threshold: float = DEFAULT_PSI_ALERT_THRESHOLD,
    drift_share_threshold: float = 0.33,
    min_samples: int = DEFAULT_MIN_DRIFT_SAMPLES,
    min_evaluated_ratio: float = DEFAULT_MIN_EVALUATED_RATIO,
    correction: Optional[str] = DEFAULT_CORRECTION_METHOD,
) -> DataDriftReport:
    """Evaluate a current DataFrame directly against a persisted Stage 1 baseline JSON artifact."""
    if not isinstance(current_df, pd.DataFrame):
        raise TypeError("current_df must be a pandas DataFrame.")
    if len(current_df) == 0:
        raise ValueError("current_df cannot be empty.")
    if psi_threshold <= 0.0:
        raise ValueError(f"psi_threshold must be > 0, got {psi_threshold}")
    corr_method = _validate_drift_controls(
        alpha=alpha,
        drift_share_threshold=drift_share_threshold,
        min_samples=min_samples,
        min_evaluated_ratio=min_evaluated_ratio,
        correction=correction,
    )

    if isinstance(baseline, dict):
        if "categorical_feature_frequencies" in baseline:
            artifact: Union[ClassifierBaselineArtifact, KMeansBaselineArtifact] = ClassifierBaselineArtifact.model_validate(baseline)
        else:
            artifact = KMeansBaselineArtifact.model_validate(baseline)
    else:
        artifact = baseline

    features: List[str] = list(artifact.feature_schema.get("features") or [])
    if not features:
        raise ValueError("Baseline artifact does not declare 'feature_schema.features'.")
    missing_cols = [f for f in features if f not in current_df.columns]
    if missing_cols:
        raise ValueError(f"current_df missing required baseline features: {missing_cols}")

    ref_total = int(artifact.dataset_provenance.get("reference_sample_count") or 0)
    per_feature: Dict[str, FeatureDriftResult] = {}
    skipped: Dict[str, str] = {}

    cat_map = artifact.categorical_feature_frequencies if isinstance(artifact, ClassifierBaselineArtifact) else {}

    for feat in features:
        if feat in cat_map:
            ref_counts = {k: v.count for k, v in cat_map[feat].categories.items()}
            is_binary_baseline = bool(ref_counts) and set(ref_counts.keys()).issubset({"0", "1"})
            fres = compute_categorical_drift(
                ref_counts,
                current_df[feat],
                feature_name=feat,
                alpha=alpha,
                min_samples=min_samples,
                eps=DEFAULT_PSI_EPSILON,
                normalize_bool_to_binary=is_binary_baseline,
            )
            if fres.status == "SKIPPED_INVALID":
                skipped[feat] = fres.notes or "No valid categorical observations."
                continue
            per_feature[feat] = fres
            continue

        num_stats = artifact.numerical_feature_statistics.get(feat)
        if num_stats is None:
            skipped[feat] = "Missing baseline statistics entry."
            continue

        clean_cur = _clean_numeric_1d(current_df[feat], field_name=f"current_df['{feat}']")
        if len(clean_cur) == 0:
            skipped[feat] = "No valid finite numeric samples in current_df."
            continue

        ref_n = int(num_stats.count)
        if ref_n < min_samples or len(clean_cur) < min_samples:
            per_feature[feat] = FeatureDriftResult(
                feature_name=feat,
                feature_type="numerical",
                test_method="baseline_histogram_psi",
                statistic=0.0,
                p_value=1.0,
                wasserstein_distance=0.0,
                psi=0.0,
                drift_detected=False,
                significance_level=alpha,
                status="INSUFFICIENT_SAMPLES",
                reference_sample_count=ref_n,
                current_sample_count=len(clean_cur),
                notes=f"Minimum sample safeguard ({min_samples}) not met: ref={ref_n}, cur={len(clean_cur)}.",
            )
            continue

        psi_val = compute_psi_from_histogram_spec(num_stats.psi_histogram, clean_cur)
        is_drift = bool(psi_val >= psi_threshold)

        per_feature[feat] = FeatureDriftResult(
            feature_name=feat,
            feature_type="numerical",
            test_method="baseline_histogram_psi",
            statistic=psi_val,
            p_value=1.0,
            wasserstein_distance=0.0,
            psi=psi_val,
            drift_detected=is_drift,
            significance_level=alpha,
            status="EVALUATED",
            reference_sample_count=ref_n,
            current_sample_count=len(clean_cur),
            notes=f"Evaluated against persisted Stage 1 PSI histogram (threshold={psi_threshold}).",
        )

    return _finalize_data_drift_report(
        per_feature=per_feature,
        skipped_features=skipped,
        requested_count=len(features),
        ref_row_count=ref_total,
        cur_row_count=len(current_df),
        alpha=alpha,
        drift_share_threshold=drift_share_threshold,
        min_samples=min_samples,
        min_evaluated_ratio=min_evaluated_ratio,
        correction=corr_method,
    )


def _validate_schema_version_and_identity(
    schema_version: str,
    model_name: Any,
    model_version: Any,
    expected_model_name: str,
    expected_model_version: str,
    checks_passed: List[str],
    errors: List[str],
) -> None:
    """Validate artifact_schema_version, model_name, and model_version independently."""
    if schema_version != BASELINE_SCHEMA_VERSION:
        errors.append(
            f"Unsupported artifact_schema_version '{schema_version}' "
            f"(expected '{BASELINE_SCHEMA_VERSION}')."
        )
    else:
        checks_passed.append("artifact_schema_version")

    identity_ok = True
    if model_name != expected_model_name:
        errors.append(f"Unexpected model_name '{model_name}' (expected '{expected_model_name}').")
        identity_ok = False
    if model_version != expected_model_version:
        errors.append(
            f"Model version mismatch: artifact='{model_version}' vs expected='{expected_model_version}'."
        )
        identity_ok = False
    if identity_ok:
        checks_passed.append("model_identity_and_version")


def _validate_artifact_hashes(
    recorded_hashes: Dict[str, Any],
    expected_files: Dict[str, Path],
    checks_passed: List[str],
    errors: List[str],
    check_label: str,
) -> None:
    """Verify SHA256 digests against source artifact files independently."""
    hash_errors: List[str] = []
    for fname, fpath in expected_files.items():
        if not fpath.is_file():
            hash_errors.append(f"Source model file missing for provenance check: {fpath}")
        elif recorded_hashes.get(fname) != compute_file_sha256(fpath):
            hash_errors.append(f"SHA256 provenance mismatch for model artifact '{fname}'.")
    errors.extend(hash_errors)
    if not hash_errors:
        checks_passed.append(check_label)


def _validate_exact_key_set(
    actual_keys: Sequence[str],
    expected_keys: Sequence[str],
    checks_passed: List[str],
    errors: List[str],
    prefix: str,
) -> None:
    """Require exact key-set match (reject both missing and unexpected keys)."""
    actual_set = set(actual_keys)
    expected_set = set(expected_keys)
    missing = sorted(expected_set - actual_set)
    unexpected = sorted(actual_set - expected_set)
    key_errors: List[str] = []
    if missing:
        key_errors.append(f"{prefix} missing required key(s): {missing}")
    if unexpected:
        key_errors.append(f"{prefix} contains unexpected key(s): {unexpected}")
    errors.extend(key_errors)
    if not key_errors:
        checks_passed.append(f"{prefix}_keys_complete")


def _validate_numeric_stats_block(
    stats_map: Dict[str, NumericFeatureSummary],
    expected_count: int,
    checks_passed: List[str],
    errors: List[str],
    prefix: str,
) -> None:
    block_errors: List[str] = []
    for name, st in stats_map.items():
        if st.count != expected_count:
            block_errors.append(f"{prefix}.{name}.count={st.count} != expected {expected_count}")
        if st.min > st.q25 or st.q25 > st.median or st.median > st.q75 or st.q75 > st.max:
            block_errors.append(f"{prefix}.{name} quartiles/bounds order invalid")
        if abs(st.iqr - (st.q75 - st.q25)) > 1e-6:
            block_errors.append(f"{prefix}.{name} IQR mismatch")
        hist = st.psi_histogram
        if len(hist.bin_edges) != len(hist.counts) + 1:
            block_errors.append(f"{prefix}.{name} psi_histogram bin_edges/counts length mismatch")
        if any(hist.bin_edges[i] >= hist.bin_edges[i + 1] for i in range(len(hist.bin_edges) - 1)):
            block_errors.append(f"{prefix}.{name} psi_histogram bin_edges not strictly increasing")
        if sum(hist.counts) != expected_count:
            block_errors.append(f"{prefix}.{name} psi_histogram sum(counts)={sum(hist.counts)} != {expected_count}")
    errors.extend(block_errors)
    if not block_errors:
        checks_passed.append(f"{prefix}: {len(stats_map)} numeric summaries & PSI histograms consistent")


def validate_classifier_baseline_artifact(
    artifact_path: Path,
    modelling_path: Path = DEFAULT_MODELLING_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    pipeline_path: Path = DEFAULT_PIPELINE_PATH,
    encoder_path: Path = DEFAULT_ENCODER_PATH,
    expected_model_version: str = "v1.0.0",
) -> BaselineValidationResult:
    """Validate a persisted classifier baseline JSON against schema and source dataset/model provenance."""
    with open(artifact_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    artifact = ClassifierBaselineArtifact.model_validate(raw)

    checks_passed: List[str] = ["schema_validation"]
    warnings: List[str] = []
    errors: List[str] = []

    m_name = artifact.model.get("model_name")
    m_ver = artifact.model.get("model_version")
    _validate_schema_version_and_identity(
        schema_version=artifact.artifact_schema_version,
        model_name=m_name,
        model_version=m_ver,
        expected_model_name="village-preparedness-classifier",
        expected_model_version=expected_model_version,
        checks_passed=checks_passed,
        errors=errors,
    )

    _validate_artifact_hashes(
        recorded_hashes=artifact.model.get("artifact_files_sha256", {}),
        expected_files={
            "logistic_regression_tier.joblib": pipeline_path,
            "label_encoder.joblib": encoder_path,
            "logistic_regression_metadata.json": metadata_path,
        },
        checks_passed=checks_passed,
        errors=errors,
        check_label="model_artifact_sha256_provenance",
    )

    # Verify dataset SHA256 and sample count
    if not modelling_path.is_file():
        errors.append(f"Source dataset missing for provenance check: {modelling_path}")
    else:
        actual_ds_sha = compute_file_sha256(modelling_path)
        if artifact.dataset_provenance.get("dataset_sha256") != actual_ds_sha:
            errors.append("Dataset SHA256 provenance mismatch against modelling_dataset.parquet.")
        else:
            checks_passed.append("dataset_sha256_provenance")

    ref_n = int(artifact.dataset_provenance.get("reference_sample_count", -1))
    if ref_n != 1315:
        errors.append(f"Reference sample count is {ref_n}, expected 1315 (train split only).")
    else:
        checks_passed.append("reference_sample_count_1315")

    if artifact.feature_schema.get("features") != MODEL_FEATURES:
        errors.append("Feature schema list/order does not match canonical MODEL_FEATURES.")
    else:
        checks_passed.append("canonical_26_feature_schema")

    expected_numerical_features = [f for f in MODEL_FEATURES if f not in CATEGORICAL_FEATURES]
    _validate_exact_key_set(
        actual_keys=list(artifact.numerical_feature_statistics.keys()),
        expected_keys=expected_numerical_features,
        checks_passed=checks_passed,
        errors=errors,
        prefix="numerical_feature_statistics",
    )
    _validate_exact_key_set(
        actual_keys=list(artifact.categorical_feature_frequencies.keys()),
        expected_keys=CATEGORICAL_FEATURES,
        checks_passed=checks_passed,
        errors=errors,
        prefix="categorical_feature_frequencies",
    )
    _validate_exact_key_set(
        actual_keys=list(artifact.reference_prediction_probabilities.per_class_probabilities.keys()),
        expected_keys=TARGET_CLASSES,
        checks_passed=checks_passed,
        errors=errors,
        prefix="reference_prediction_probabilities",
    )
    _validate_exact_key_set(
        actual_keys=list(artifact.reference_class_distribution.counts.keys()),
        expected_keys=TARGET_CLASSES,
        checks_passed=checks_passed,
        errors=errors,
        prefix="reference_class_distribution",
    )
    _validate_exact_key_set(
        actual_keys=list(
            artifact.reference_prediction_probabilities.predicted_class_distribution.counts.keys()
        ),
        expected_keys=TARGET_CLASSES,
        checks_passed=checks_passed,
        errors=errors,
        prefix="predicted_class_distribution",
    )

    _validate_numeric_stats_block(
        artifact.numerical_feature_statistics,
        expected_count=ref_n,
        checks_passed=checks_passed,
        errors=errors,
        prefix="numerical_feature_statistics",
    )
    _validate_numeric_stats_block(
        artifact.reference_prediction_probabilities.per_class_probabilities,
        expected_count=ref_n,
        checks_passed=checks_passed,
        errors=errors,
        prefix="reference_prediction_probabilities",
    )

    cat_errors: List[str] = []
    for cat_feat, cat_sum in artifact.categorical_feature_frequencies.items():
        cat_total = sum(c.count for c in cat_sum.categories.values())
        if cat_total != ref_n:
            cat_errors.append(f"categorical.{cat_feat} sum(counts)={cat_total} != {ref_n}")
    errors.extend(cat_errors)
    if not cat_errors:
        checks_passed.append("categorical_feature_frequencies_consistency")

    if sum(artifact.reference_class_distribution.counts.values()) != ref_n:
        errors.append("reference_class_distribution counts do not sum to reference_sample_count.")
    else:
        checks_passed.append("reference_class_distribution_consistency")

    disc_note = artifact.dataset_provenance.get("registry_provenance_discrepancy_note")
    if disc_note:
        warnings.append(disc_note)

    return BaselineValidationResult(
        is_valid=len(errors) == 0,
        artifact_path=str(artifact_path),
        model_identifier=str(m_name),
        model_version=str(m_ver),
        checks_passed=checks_passed,
        warnings=warnings,
        errors=errors,
    )


def validate_kmeans_baseline_artifact(
    artifact_path: Path,
    coastal_baseline_path: Path = DEFAULT_COASTAL_BASELINE_PATH,
    archetypes_path: Path = DEFAULT_ARCHETYPES_PATH,
    kmeans_model_path: Path = DEFAULT_KMEANS_MODEL_PATH,
    kmeans_scaler_path: Path = DEFAULT_KMEANS_SCALER_PATH,
    kmeans_metadata_path: Path = DEFAULT_KMEANS_METADATA_PATH,
    expected_model_version: str = "v1.0.0",
) -> BaselineValidationResult:
    """Validate a persisted K-Means baseline JSON against schema and source dataset/model provenance."""
    with open(artifact_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    artifact = KMeansBaselineArtifact.model_validate(raw)

    checks_passed: List[str] = ["schema_validation"]
    warnings: List[str] = []
    errors: List[str] = []

    m_name = artifact.model.get("model_name")
    m_ver = artifact.model.get("model_version")
    _validate_schema_version_and_identity(
        schema_version=artifact.artifact_schema_version,
        model_name=m_name,
        model_version=m_ver,
        expected_model_name="coastal-vulnerability-kmeans",
        expected_model_version=expected_model_version,
        checks_passed=checks_passed,
        errors=errors,
    )

    _validate_artifact_hashes(
        recorded_hashes=artifact.model.get("artifact_files_sha256", {}),
        expected_files={
            "kmeans_k4_model.joblib": kmeans_model_path,
            "kmeans_scaler.joblib": kmeans_scaler_path,
            "kmeans_metadata.json": kmeans_metadata_path,
            "coastal_vulnerability_archetypes.parquet": archetypes_path,
        },
        checks_passed=checks_passed,
        errors=errors,
        check_label="kmeans_artifact_sha256_provenance",
    )

    if not coastal_baseline_path.is_file():
        errors.append(f"Coastal baseline dataset missing: {coastal_baseline_path}")
    elif artifact.dataset_provenance.get("dataset_sha256") != compute_file_sha256(coastal_baseline_path):
        errors.append("Dataset SHA256 mismatch against coastal_prioritization_baseline.parquet.")
    else:
        checks_passed.append("dataset_sha256_provenance")

    ref_n = int(artifact.dataset_provenance.get("reference_sample_count", -1))
    if ref_n != 622:
        errors.append(f"K-Means reference_sample_count is {ref_n}, expected 622.")
    else:
        checks_passed.append("reference_sample_count_622")

    if artifact.feature_schema.get("features") != CLUSTERING_DIMENSION_COLUMNS:
        errors.append("K-Means feature_schema.features mismatch.")
    else:
        checks_passed.append("canonical_4_feature_schema")

    _validate_exact_key_set(
        actual_keys=list(artifact.numerical_feature_statistics.keys()),
        expected_keys=CLUSTERING_DIMENSION_COLUMNS,
        checks_passed=checks_passed,
        errors=errors,
        prefix="kmeans_numerical_feature_statistics",
    )

    _validate_numeric_stats_block(
        artifact.numerical_feature_statistics,
        expected_count=ref_n,
        checks_passed=checks_passed,
        errors=errors,
        prefix="kmeans_numerical_feature_statistics",
    )

    _validate_exact_key_set(
        actual_keys=list(artifact.cluster_proportions.get("counts", {}).keys()),
        expected_keys=("0", "1", "2", "3"),
        checks_passed=checks_passed,
        errors=errors,
        prefix="kmeans_cluster_proportions",
    )

    cluster_errors: List[str] = []
    if artifact.cluster_proportions.get("total_count") != ref_n:
        cluster_errors.append("K-Means cluster_proportions total_count mismatch.")
    if sum(artifact.cluster_proportions.get("counts", {}).values()) != ref_n:
        cluster_errors.append("K-Means cluster counts do not sum to reference_sample_count.")
    errors.extend(cluster_errors)
    if not cluster_errors:
        checks_passed.append("kmeans_cluster_proportions_consistency")

    return BaselineValidationResult(
        is_valid=len(errors) == 0,
        artifact_path=str(artifact_path),
        model_identifier=str(m_name),
        model_version=str(m_ver),
        checks_passed=checks_passed,
        warnings=warnings,
        errors=errors,
    )
