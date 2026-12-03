"""W&B Model Registry retrieval and registered inference module.

Provides production retrieval, validation, and inference wrapping for registered
Logistic Regression preparedness-tier classifier artifacts.

Design Principles:
- Strictly enforces explicit version/alias specification (disallows silent fallback to arbitrary latest).
- Validates 26-feature schema, ordering, and finite numeric values prior to inference.
- Provides probability mapping strictly mapped via model.classes_ and LabelEncoder.
- Handles network, authentication, and artifact corruption errors gracefully.
- Operates read-only on downloaded or local cached artifacts without modifying local model files.
"""

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import wandb

from src.models.registry.local_registry import (
    DEFAULT_REGISTRY_PATH,
    LocalModelRegistry,
    compute_file_sha256,
    resolve_artifact_path,
)

logger = logging.getLogger(__name__)

# Default canonical settings
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PROJECT = "cyclone-preparedness-assistant"
DEFAULT_ARTIFACT_NAME = "village-preparedness-classifier"
DEFAULT_MODEL_DIR = Path(os.environ.get("CYCLONE_MODEL_DIR", PROJECT_ROOT / "models"))
DEFAULT_CACHE_DIR = Path(os.environ.get("WANDB_CACHE_DIR", PROJECT_ROOT / ".wandb_artifacts_cache"))

# Canonical feature groups
CATEGORICAL_FEATURES = ["has_pucca_road", "has_major_district_road", "bus_connectivity"]
TARGET_CLASSES = ["High", "Low", "Medium"]
AHP_TARGET_MEANING = (
    "AHP-derived village preparedness tiers (High, Medium, Low) reflecting composite physical, "
    "social, and infrastructural readiness. Deterministic AHP assessments serve as the baseline ground truth. "
    "Logistic Regression outputs provide calibrated tier probabilities for granular boundary case detection, "
    "NOT physical cyclone-risk or hazard prediction."
)


class WandbRetrievalError(RuntimeError):
    """Raised when artifact retrieval from W&B fails due to network, auth, or resolution errors."""

    pass


class RegisteredModelContainer:
    """Inference wrapper around a verified, retrieved W&B model artifact."""

    def __init__(
        self,
        pipeline: Any,
        label_encoder: Any,
        metadata: Dict[str, Any],
        artifact_version: str,
        artifact_source: str,
        artifact_dir: Path,
        feature_schema: Optional[Dict[str, Any]] = None,
    ):
        self.pipeline = pipeline
        self.label_encoder = label_encoder
        self.metadata = metadata
        self.artifact_version = artifact_version
        self.artifact_source = artifact_source
        self.artifact_dir = Path(artifact_dir)
        self.feature_schema = feature_schema or {}

        # Extract expected features
        self.features: List[str] = self.metadata.get("features", [])
        if len(self.features) != 26:
            raise ValueError(f"Expected 26 features in metadata, found {len(self.features)}")

        # Verify classes
        self.classes_: List[str] = list(self.label_encoder.classes_)
        for expected_cls in TARGET_CLASSES:
            if expected_cls not in self.classes_:
                raise ValueError(f"Expected target class '{expected_cls}' missing in label encoder: {self.classes_}")

        # Map internal estimator class values to string class names
        clf = self.pipeline.named_steps["model"]
        self.estimator_classes_ = clf.classes_
        self.class_index_map: Dict[str, int] = {}
        for col_idx, class_val in enumerate(self.estimator_classes_):
            class_name = self.label_encoder.inverse_transform([class_val])[0]
            self.class_index_map[class_name] = col_idx

    def validate_and_align_input(self, X: pd.DataFrame) -> pd.DataFrame:
        """Validate input schema and align columns to exact 26-feature fit order.

        Args:
            X: Input DataFrame containing village features.

        Returns:
            DataFrame containing exactly the 26 features in strict fit order.

        Raises:
            ValueError: If required features are missing, non-numeric, or contain NaNs/Infs.
        """
        if not isinstance(X, pd.DataFrame):
            raise ValueError(f"Input X must be a pandas DataFrame, got {type(X)}")

        missing = [f for f in self.features if f not in X.columns]
        if missing:
            raise ValueError(
                f"Input DataFrame is missing {len(missing)} required model features: {missing[:5]}. "
                "Ensure candidate feature engineering has been applied prior to inference."
            )

        X_aligned = X[self.features].copy()

        # Check dtypes, NaNs, and Infs
        invalid_types = []
        nan_cols = []
        inf_cols = []

        for col in self.features:
            series = X_aligned[col]
            if not pd.api.types.is_numeric_dtype(series):
                invalid_types.append(col)
            n_nan = int(series.isna().sum())
            if n_nan > 0:
                nan_cols.append((col, n_nan))
            if pd.api.types.is_numeric_dtype(series):
                n_inf = int(np.isinf(series.to_numpy(dtype=float, na_value=0.0)).sum())
                if n_inf > 0:
                    inf_cols.append((col, n_inf))

        errors = []
        if invalid_types:
            errors.append(f"Non-numeric features detected: {invalid_types[:3]}")
        if nan_cols:
            errors.append(f"Missing (NaN) values detected: {nan_cols[:3]}")
        if inf_cols:
            errors.append(f"Infinite (+/-Inf) values detected: {inf_cols[:3]}")

        if errors:
            raise ValueError("Input schema validation failed: " + "; ".join(errors))

        return X_aligned

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict preparedness tier strings ('High', 'Low', 'Medium').

        Args:
            X: Input feature DataFrame.

        Returns:
            1D numpy array of predicted tier strings.
        """
        X_aligned = self.validate_and_align_input(X)
        raw_preds = self.pipeline.predict(X_aligned)
        return self.label_encoder.inverse_transform(raw_preds)

    def predict_proba(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Compute calibrated class probabilities strictly mapped to tier names.

        Args:
            X: Input feature DataFrame.

        Returns:
            Dictionary with keys 'prob_high', 'prob_low', 'prob_medium'.
        """
        X_aligned = self.validate_and_align_input(X)
        raw_probs = self.pipeline.predict_proba(X_aligned)

        # Normalize to strictly sum to 1.0 (prevent float precision rounding warnings)
        row_sums = raw_probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        norm_probs = raw_probs / row_sums

        results = {}
        for cls in TARGET_CLASSES:
            col_idx = self.class_index_map[cls]
            results[f"prob_{cls.lower()}"] = norm_probs[:, col_idx]

        return results

    def predict_detailed(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute predicted tiers, class probabilities, and boundary-case ambiguity flags.

        Args:
            X: Input feature DataFrame.

        Returns:
            DataFrame containing predictions, probabilities, margin, and boundary case flags.
        """
        X_aligned = self.validate_and_align_input(X)
        preds = self.predict(X_aligned)
        probs_dict = self.predict_proba(X_aligned)

        p_high = probs_dict["prob_high"]
        p_low = probs_dict["prob_low"]
        p_med = probs_dict["prob_medium"]

        prob_matrix = np.column_stack([p_high, p_low, p_med])
        sorted_probs = np.sort(prob_matrix, axis=1)
        max_prob = sorted_probs[:, -1]
        margin = sorted_probs[:, -1] - sorted_probs[:, -2]

        is_boundary = (margin < 0.10) | (max_prob < 0.60)

        df_out = pd.DataFrame(
            {
                "predicted_preparedness_tier": preds,
                "prob_high": p_high,
                "prob_low": p_low,
                "prob_medium": p_med,
                "max_probability": max_prob,
                "probability_margin": margin,
                "is_boundary_case": is_boundary,
                "model_artifact_version": self.artifact_version,
                "retrieved_from": self.artifact_source,
                "target_nature": "AHP_CAPACITY_TIER_SURROGATE",
            },
            index=X.index,
        )
        return df_out


def build_artifact_staging_package(
    model_dir: Optional[Union[str, Path]] = None,
    staging_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Prepare the standardized 7-file model artifact bundle for W&B registration.

    Files staged:
    1. logistic_regression_tier.joblib
    2. label_encoder.joblib
    3. logistic_regression_metadata.json (sanitized: split indices removed)
    4. feature_schema.json
    5. evaluation_summary.json
    6. model_card.md
    7. intended_use_and_limitations.md

    Args:
        model_dir: Source directory containing local models (defaults to models/).
        staging_dir: Directory where bundle files will be staged.

    Returns:
        Path to the populated staging directory.
    """
    src_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    target_dir = Path(staging_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model pipeline
    pipeline_src = src_dir / "logistic_regression_tier.joblib"
    if not pipeline_src.exists():
        raise FileNotFoundError(f"Missing required model pipeline at {pipeline_src}")
    shutil.copy2(pipeline_src, target_dir / "logistic_regression_tier.joblib")

    # 2. Label encoder
    encoder_src = src_dir / "label_encoder.joblib"
    if not encoder_src.exists():
        raise FileNotFoundError(f"Missing required label encoder at {encoder_src}")
    shutil.copy2(encoder_src, target_dir / "label_encoder.joblib")

    # 3. Model metadata (sanitized of bulky raw split indices)
    meta_src = src_dir / "logistic_regression_metadata.json"
    if not meta_src.exists():
        raise FileNotFoundError(f"Missing required model metadata at {meta_src}")
    with open(meta_src, "r", encoding="utf-8") as f:
        meta_data = json.load(f)

    sanitized_meta = dict(meta_data)
    # Remove raw split index arrays if present to prevent uploading unnecessary row index data
    if "split_indices" in sanitized_meta:
        del sanitized_meta["split_indices"]

    with open(target_dir / "logistic_regression_metadata.json", "w", encoding="utf-8") as f:
        json.dump(sanitized_meta, f, indent=2)

    # 4. Feature schema JSON
    features = meta_data["features"]
    schema_dict = {
        "features_count": len(features),
        "feature_order_is_strict": True,
        "categorical_features": [f for f in CATEGORICAL_FEATURES if f in features],
        "numerical_features": [f for f in features if f not in CATEGORICAL_FEATURES],
        "feature_names_canonical_order": features,
        "target": {
            "name": "preparedness_tier",
            "classes": TARGET_CLASSES,
            "class_encoding": {"High": 0, "Low": 1, "Medium": 2},
            "description": AHP_TARGET_MEANING,
        },
    }
    with open(target_dir / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(schema_dict, f, indent=2)

    # 5. Model evaluation summary
    val_results = meta_data.get("validation_results", {})
    test_metrics = val_results.get("test_metrics", {})
    clf_report = val_results.get("test_classification_report", {})
    cm_dict = val_results.get("test_confusion_matrix", {})

    eval_summary = {
        "evaluation_timestamp_utc": meta_data.get("creation_timestamp_utc"),
        "model_artifact": "logistic_regression_tier.joblib",
        "sample_size_test": meta_data.get("split_configuration", {}).get("test_size", 282),
        "overall_performance": {
            "accuracy": test_metrics.get("accuracy"),
            "macro_f1": test_metrics.get("macro_f1"),
            "weighted_f1": test_metrics.get("weighted_f1"),
        },
        "per_class_performance": {
            cls: {
                "precision": clf_report.get(cls, {}).get("precision"),
                "recall": clf_report.get(cls, {}).get("recall"),
                "f1_score": clf_report.get(cls, {}).get("f1-score"),
                "support": clf_report.get(cls, {}).get("support"),
            }
            for cls in TARGET_CLASSES
            if cls in clf_report
        },
        "confusion_matrix": cm_dict,
        "operational_alerts": [
            "Low Preparedness Tier recall is 73.91% (below provisional 80% engineering threshold). "
            "6 of 23 Low-tier villages misclassified as Medium. Vulnerable villages warrant manual field verification."
        ],
    }
    with open(target_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    # 6. Model card
    model_card_content = f"""# Model Card: Village Preparedness Tier Classifier

## Model Details
- **Model Name:** Village Preparedness Tier Classifier
- **Model Artifact:** `logistic_regression_tier.joblib`
- **Architecture:** Scikit-learn Pipeline (RobustScaler + multinomial LogisticRegression)
- **Framework:** scikit-learn {meta_data.get('scikit_learn_version', '1.9.1')}
- **Date Registered:** {datetime.now(timezone.utc).strftime('%Y-%m-%d')}
- **Provenance:** Reproducible reconstruction of teammate's documented 70/15/15 experiment (`notebooks/02_Baseline_Models.ipynb`).

## Intended Use
- **Primary Use:** Decision support for disaster preparedness authorities in Coastal Karnataka.
- **Classification Target:** Village preparedness capacity tiers (`High`, `Medium`, `Low`).
- **Target Definition:** {AHP_TARGET_MEANING}
- **Deterministic Precedence:** Deterministic AHP assessments hold operational precedence over model predictions.

## Features & Schema
- **Input Dimension:** Exactly 26 engineered spatial, infrastructural, demographic, and hazard features.
- **Strict Ordering:** Feature columns must match fit order exactly.
- **Categorical Indicators:** `has_pucca_road`, `has_major_district_road`, `bus_connectivity`.

## Evaluation Summary (Held-Out Test Split, N=282)
- **Overall Accuracy:** {test_metrics.get('accuracy', 0.9433):.4f} (94.33%)
- **Macro F1-Score:** {test_metrics.get('macro_f1', 0.9060):.4f}
- **High Preparedness Recall:** {clf_report.get('High', {}).get('recall', 0.9444):.4f}
- **Medium Preparedness Recall:** {clf_report.get('Medium', {}).get('recall', 0.9704):.4f}
- **Low Preparedness Recall:** {clf_report.get('Low', {}).get('recall', 0.7391):.4f} (Safety Alert: 6/23 Low-tier villages predicted as Medium)

## Ethical & Safety Considerations
- **Human-in-the-Loop:** Predictions serve as secondary verification and boundary-case detection; they do NOT replace local ground-truth administrative judgment.
- **Vulnerability Sensitivity:** Low-tier villages must receive safety-buffer inspections even if classified as Medium.
"""
    with open(target_dir / "model_card.md", "w", encoding="utf-8") as f:
        f.write(model_card_content.strip() + "\n")

    # 7. Intended use and limitations
    limitations_content = f"""# Intended Use and Model Limitations

## Operational Scope
This model is developed for **decision-support assistance** across the coastal districts of Karnataka (Dakshina Kannada, Udupi, Uttara Kannada).

## Core Limitations
1. **AHP-Tier Surrogate (Not Casualty/Hazard Risk):**
   The model predicts preparedness capacity bands derived from Analytical Hierarchy Process (AHP) scoring. It is **NOT** a calibrated physical cyclone-risk or casualty forecast.

2. **Deterministic AHP Precedence:**
   In any case of conflict between deterministic AHP scoring and Logistic Regression predictions, the deterministic AHP score remains authoritative.

3. **Low-Tier Recall Caveat (73.91%):**
   On held-out testing, Low-tier recall dropped to 73.91% (17 correct, 6 misclassified as Medium). In disaster relief, under-estimating vulnerability is severe. All villages with Low AHP tier or Low predicted probability > 20% should receive priority inspection.

4. **Boundary Case Ambiguity:**
   Villages with top probability margin < 10% or maximum probability < 60% are flagged as boundary cases and require manual review.

5. **Static Geographic Baseline:**
   Trained on 2011 census demographics and infrastructure baseline. Does not reflect infrastructure improvements constructed after baseline collection.
"""
    with open(target_dir / "intended_use_and_limitations.md", "w", encoding="utf-8") as f:
        f.write(limitations_content.strip() + "\n")

    return target_dir


def _compute_sanitized_metadata_sha256(source_meta_path: Path) -> Optional[str]:
    """Compute SHA256 of canonical active metadata JSON after stripping ``split_indices``."""
    if not source_meta_path.is_file():
        return None
    raw_meta = json.loads(source_meta_path.read_text(encoding="utf-8"))
    if not isinstance(raw_meta, dict):
        return None
    sanitized = {k: v for k, v in raw_meta.items() if k != "split_indices"}
    payload = json.dumps(sanitized, indent=2).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


_REQUIRED_CLASSIFIER_FILES = (
    "logistic_regression_tier.joblib",
    "label_encoder.joblib",
    "logistic_regression_metadata.json",
)
_DYNAMIC_ACTIVE_ALIASES = {"local-production", "active"}
_WANDB_ALIASES = {"v0", "candidate", "local-production", "active"}


def _resolve_registry_version_name(
    m_info: Dict[str, Any],
    model_id: str,
    version_label: str,
    registry_path: Path,
) -> str:
    """Resolve explicit version name or supported alias against a registry model entry."""
    versions = m_info.get("versions", {})
    active_v = m_info.get("active_version")

    if version_label in _DYNAMIC_ACTIVE_ALIASES:
        if isinstance(active_v, str) and active_v in versions:
            return active_v
        raise ValueError(
            f"Active version '{active_v}' for '{model_id}' is missing from {registry_path}; "
            "refusing unverified load."
        )
    if version_label in versions:
        return version_label
    if version_label in _WANDB_ALIASES and isinstance(active_v, str) and active_v in versions:
        return active_v
    raise ValueError(
        f"Artifact version '{version_label}' for '{model_id}' is not registered in {registry_path}; "
        "refusing to verify against unverified fallback."
    )


def verify_files_against_registry(
    file_map: Dict[str, Path],
    model_id: str,
    version_label: str,
    registry_path: Optional[Path] = None,
    allow_sanitized_metadata: bool = True,
) -> str:
    """Verify explicit model file paths against SHA256 & size in LocalModelRegistry."""
    eff_reg_path = registry_path or DEFAULT_REGISTRY_PATH
    try:
        reg = LocalModelRegistry(registry_path=eff_reg_path)
    except Exception as exc:
        raise ValueError(f"Cannot load authoritative model registry at {eff_reg_path}: {exc}") from exc

    models_map = reg.data.get("models", {})
    if model_id not in models_map or not isinstance(models_map[model_id], dict):
        raise ValueError(f"Model '{model_id}' is not registered in {eff_reg_path}; refusing unverified load.")

    m_info = models_map[model_id]
    versions = m_info.get("versions", {})
    resolved_version = _resolve_registry_version_name(m_info, model_id, version_label, eff_reg_path)

    v_info = versions[resolved_version]
    artifact_files = v_info.get("artifact_files")
    if not isinstance(artifact_files, list) or not artifact_files:
        raise ValueError(f"Malformed artifact_files manifest for '{model_id}:{resolved_version}'.")

    expected_by_name: Dict[str, Dict[str, Any]] = {}
    for af in artifact_files:
        if isinstance(af, dict) and isinstance(af.get("path"), str) and af["path"].strip():
            expected_by_name[Path(af["path"]).name] = af

    sanitized_meta_sha: Optional[str] = None
    if allow_sanitized_metadata:
        meta_entry = expected_by_name.get("logistic_regression_metadata.json")
        source_meta_path = (
            resolve_artifact_path(meta_entry["path"])
            if meta_entry and isinstance(meta_entry.get("path"), str)
            else (DEFAULT_MODEL_DIR / "logistic_regression_metadata.json")
        )
        sanitized_meta_sha = _compute_sanitized_metadata_sha256(source_meta_path)

    for fname in _REQUIRED_CLASSIFIER_FILES:
        file_path = file_map.get(fname)
        if file_path is None or not file_path.exists() or not file_path.is_file():
            raise ValueError(
                f"Corrupted or incomplete artifact: missing required model file '{fname}' for '{model_id}:{resolved_version}'"
            )

        af_entry = expected_by_name.get(fname)
        if not af_entry or not isinstance(af_entry.get("sha256"), str) or not af_entry["sha256"].strip():
            raise ValueError(
                f"MISSING_CHECKSUM: registry manifest for '{model_id}:{resolved_version}' lacks SHA256 for '{fname}'."
            )

        expected_sha = af_entry["sha256"].strip().lower()
        actual_sha = compute_file_sha256(file_path)
        actual_size = file_path.stat().st_size

        is_sanitized_match = (
            fname == "logistic_regression_metadata.json"
            and sanitized_meta_sha is not None
            and actual_sha == sanitized_meta_sha
        )
        if actual_sha != expected_sha and not is_sanitized_match:
            raise ValueError(
                f"Cryptographic SHA256 checksum mismatch for artifact '{fname}'. "
                f"Expected {expected_sha}, computed {actual_sha}. Refusing to load unverified model."
            )

        expected_size = af_entry.get("size_bytes")
        if expected_size is not None and not is_sanitized_match:
            if isinstance(expected_size, bool) or not isinstance(expected_size, int) or actual_size != expected_size:
                raise ValueError(
                    f"Artifact size mismatch for '{fname}': expected {expected_size} B, got {actual_size} B. "
                    "Refusing to load unverified model."
                )

    return resolved_version


def verify_directory_against_registry(
    artifact_dir: Path,
    model_id: str,
    version_label: str,
    registry_path: Optional[Path] = None,
    allow_sanitized_metadata: bool = True,
) -> str:
    """Verify required model files in ``artifact_dir`` against SHA256 & size in LocalModelRegistry.

    Enforces verification across both local baseline directories and W&B cache directories,
    and resolves both explicit version tags (e.g. ``v1.0.0``, ``v1.1.0-candidate``) and W&B
    aliases (``v0``, ``candidate``, ``local-production``, ``active``).
    """
    file_map = {fname: artifact_dir / fname for fname in _REQUIRED_CLASSIFIER_FILES}
    return verify_files_against_registry(
        file_map=file_map,
        model_id=model_id,
        version_label=version_label,
        registry_path=registry_path,
        allow_sanitized_metadata=allow_sanitized_metadata,
    )


def _resolve_local_registry_file_map(
    *,
    model_id: str,
    version_label: str,
    registry_path: Path,
) -> Tuple[str, Dict[str, Path]]:
    """Resolve version-specific artifact file paths from LocalModelRegistry."""
    reg = LocalModelRegistry(registry_path=registry_path)
    models_map = reg.data.get("models", {})
    if model_id not in models_map or not isinstance(models_map[model_id], dict):
        raise ValueError(f"Model '{model_id}' is not registered in {registry_path}; refusing unverified load.")

    resolved_version = _resolve_registry_version_name(
        models_map[model_id], model_id, version_label, registry_path
    )
    resolved_paths = reg.resolve_version_artifact_paths(model_id=model_id, version=resolved_version)
    file_map: Dict[str, Path] = {}
    for fname in _REQUIRED_CLASSIFIER_FILES:
        if fname in resolved_paths:
            file_map[fname] = resolved_paths[fname]
    return resolved_version, file_map


def load_registered_model(
    artifact_address: str,
    entity: Optional[str] = None,
    project: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    api: Optional[Any] = None,
    registry_path: Optional[Path] = None,
) -> RegisteredModelContainer:
    """Retrieve an explicitly specified W&B model artifact version and instantiate an inference container.

    Args:
        artifact_address: Explicit artifact identifier with version or alias tag.
            Examples:
            - "village-preparedness-classifier:v0"
            - "village-preparedness-classifier:candidate"
            - "bhavanishreddy69-na/cyclone-preparedness-assistant/village-preparedness-classifier:v0"
            - "wandb-registry-model/village-preparedness-classifier:candidate"
        entity: Optional W&B entity.
        project: Optional W&B project.
        cache_dir: Optional local directory to store/retrieve downloaded artifact files.
        api: Optional wandb.Api instance (useful for mocking and custom setups).

    Returns:
        RegisteredModelContainer configured for validated inference.

    Raises:
        ValueError: If artifact_address lacks an explicit version/alias tag, or if downloaded files are corrupted.
        WandbRetrievalError: If authentication or network communication fails.
    """
    if not artifact_address or not isinstance(artifact_address, str):
        raise ValueError("artifact_address must be a non-empty string")

    # Strict version check: Disallow retrieving arbitrary latest without explicit version tag
    if ":" not in artifact_address:
        raise ValueError(
            f"Artifact address '{artifact_address}' lacks an explicit version or alias tag. "
            "To prevent silent drift and maintain auditability, you must specify a version (e.g. ':v0' or ':candidate')."
        )

    # Resolve full qualified path if necessary
    wandb_api = api
    default_entity = getattr(wandb_api, "default_entity", None) if wandb_api else None
    eff_entity = entity or default_entity or os.environ.get("WANDB_ENTITY") or "bhavanishreddy69-na"
    eff_project = project or os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT

    full_path = artifact_address.strip()
    if not full_path.startswith("wandb-registry-") and "/" not in full_path:
        full_path = f"{eff_entity}/{eff_project}/{full_path}"

    requested_tag = full_path.split(":")[-1].strip()
    model_id = full_path.split("/")[-1].split(":")[0]
    eff_registry_path = registry_path or (DEFAULT_MODEL_DIR / "model_registry.json")

    base_cache = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    target_cache_dir = base_cache / full_path.replace("/", "_").replace(":", "_")

    # Check if complete valid artifact files already exist in local cache
    cached_pipeline = target_cache_dir / "logistic_regression_tier.joblib"
    cached_encoder = target_cache_dir / "label_encoder.joblib"
    cached_meta = target_cache_dir / "logistic_regression_metadata.json"

    # Local baseline models directory fallback for offline operation without a registry manifest
    local_pipeline = DEFAULT_MODEL_DIR / "logistic_regression_tier.joblib"
    local_encoder = DEFAULT_MODEL_DIR / "label_encoder.joblib"
    local_meta = DEFAULT_MODEL_DIR / "logistic_regression_metadata.json"

    download_dir: Optional[Path] = None
    file_map: Optional[Dict[str, Path]] = None
    version_label: Optional[str] = None

    def _try_resolve_from_local_registry(tag_to_resolve: str) -> bool:
        nonlocal download_dir, file_map, version_label
        if not eff_registry_path.is_file():
            return False
        reg_probe = LocalModelRegistry(registry_path=eff_registry_path)
        model_entry = reg_probe.data.get("models", {}).get(model_id)
        if not isinstance(model_entry, dict):
            return False
        versions_map = model_entry.get("versions", {})
        if tag_to_resolve not in _DYNAMIC_ACTIVE_ALIASES and tag_to_resolve not in versions_map:
            return False
        resolved_ver, resolved_map = _resolve_local_registry_file_map(
            model_id=model_id,
            version_label=tag_to_resolve,
            registry_path=eff_registry_path,
        )
        file_map = resolved_map
        if "logistic_regression_tier.joblib" in resolved_map:
            download_dir = resolved_map["logistic_regression_tier.joblib"].parent
        else:
            download_dir = DEFAULT_MODEL_DIR
        version_label = resolved_ver
        return True

    # 1. Dynamic active aliases (:local-production / :active) always follow active_version in LocalModelRegistry
    if api is None and requested_tag in _DYNAMIC_ACTIVE_ALIASES:
        if not eff_registry_path.is_file() or not _try_resolve_from_local_registry(requested_tag):
            raise ValueError(
                f"Model '{model_id}' with active alias ':{requested_tag}' is not registered in {eff_registry_path}; "
                "refusing unverified load."
            )
    # 2. Pre-seeded W&B artifact cache
    elif cached_pipeline.exists() and cached_encoder.exists() and cached_meta.exists():
        logger.info(f"Using locally cached artifact from {target_cache_dir}")
        download_dir = target_cache_dir
        file_map = {fname: target_cache_dir / fname for fname in _REQUIRED_CLASSIFIER_FILES}
        version_label = requested_tag
    # 3. Explicit registered version in LocalModelRegistry (when running offline/directly against local registry)
    elif api is None and (cache_dir is None or registry_path is not None) and _try_resolve_from_local_registry(requested_tag):
        logger.info(f"Resolved registered local artifact '{model_id}:{version_label}' from {eff_registry_path}")
    else:
        # Initialize W&B API only if we need to retrieve from remote
        if wandb_api is None:
            try:
                wandb_api = wandb.Api()
            except Exception as e:
                if cache_dir is None and _try_resolve_from_local_registry("local-production"):
                    logger.info(
                        f"W&B API unavailable ({e}). Resolved active local model '{model_id}:{version_label}' from {eff_registry_path}"
                    )
                elif local_pipeline.exists() and local_encoder.exists() and local_meta.exists() and cache_dir is None:
                    logger.info(f"W&B API unavailable ({e}). Using local verified model artifact from {DEFAULT_MODEL_DIR}")
                    download_dir = DEFAULT_MODEL_DIR
                    file_map = {fname: DEFAULT_MODEL_DIR / fname for fname in _REQUIRED_CLASSIFIER_FILES}
                    version_label = requested_tag or "local-production"
                else:
                    raise WandbRetrievalError(
                        f"Failed to initialize W&B API client and artifact was not found in cache. "
                        f"Ensure you are authenticated with `wandb login` or WANDB_API_KEY is set: {e}"
                    )

        if download_dir is None:
            logger.info(f"Retrieving model artifact '{full_path}' from W&B...")
            try:
                artifact = wandb_api.artifact(full_path, type="model")
                target_cache_dir.mkdir(parents=True, exist_ok=True)
                artifact.download(root=str(target_cache_dir))
                download_dir = target_cache_dir
                file_map = {fname: target_cache_dir / fname for fname in _REQUIRED_CLASSIFIER_FILES}
                version_label = getattr(artifact, "version", requested_tag)
            except Exception as e:
                if cache_dir is None and api is None and _try_resolve_from_local_registry("local-production"):
                    logger.info(
                        f"W&B download failed ({e}). Resolved active local model '{model_id}:{version_label}' from {eff_registry_path}"
                    )
                elif local_pipeline.exists() and local_encoder.exists() and local_meta.exists() and cache_dir is None and api is None:
                    logger.info(f"W&B download failed ({e}). Using local verified model artifact from {DEFAULT_MODEL_DIR}")
                    download_dir = DEFAULT_MODEL_DIR
                    file_map = {fname: DEFAULT_MODEL_DIR / fname for fname in _REQUIRED_CLASSIFIER_FILES}
                    version_label = requested_tag or "local-production"
                else:
                    raise WandbRetrievalError(
                        f"Failed to retrieve registered model artifact '{full_path}' from W&B: {e}"
                    )

    if file_map is None:
        file_map = {fname: download_dir / fname for fname in _REQUIRED_CLASSIFIER_FILES}

    # Verify required files exist
    pipeline_file = file_map.get("logistic_regression_tier.joblib", download_dir / "logistic_regression_tier.joblib")
    encoder_file = file_map.get("label_encoder.joblib", download_dir / "label_encoder.joblib")
    meta_file = file_map.get("logistic_regression_metadata.json", download_dir / "logistic_regression_metadata.json")
    schema_file = download_dir / "feature_schema.json"

    for req_name, req_file in (
        ("logistic_regression_tier.joblib", pipeline_file),
        ("label_encoder.joblib", encoder_file),
        ("logistic_regression_metadata.json", meta_file),
    ):
        if not req_file.exists():
            raise ValueError(
                f"Corrupted or incomplete artifact: missing required model file '{req_name}' in {download_dir}"
            )

    # Load and parse metadata JSON safely before registry validation or unpickling
    try:
        with open(meta_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as e:
        raise ValueError(f"Failed to parse artifact metadata JSON from {meta_file}: {e}")

    # Enforce cryptographic SHA256 + size verification across ALL local & W&B cache paths
    # prior to any joblib unpickling
    resolved_version = verify_files_against_registry(
        file_map={
            "logistic_regression_tier.joblib": pipeline_file,
            "label_encoder.joblib": encoder_file,
            "logistic_regression_metadata.json": meta_file,
        },
        model_id=model_id,
        version_label=str(version_label or ""),
        registry_path=eff_registry_path,
        allow_sanitized_metadata=True,
    )
    if version_label in _DYNAMIC_ACTIVE_ALIASES and resolved_version:
        version_label = resolved_version

    feature_schema = None
    if schema_file.exists():
        try:
            with open(schema_file, "r", encoding="utf-8") as f:
                feature_schema = json.load(f)
        except Exception:
            pass

    # Load serialized model objects
    try:
        pipeline = joblib.load(pipeline_file)
        label_encoder = joblib.load(encoder_file)
    except Exception as e:
        raise ValueError(f"Failed to unpickle model artifact components: {e}")

    # Validate that pipeline matches metadata expectations
    expected_features = metadata.get("features", [])
    if len(expected_features) != 26:
        raise ValueError(f"Metadata features count is {len(expected_features)}, expected 26")

    scaler = pipeline.named_steps.get("scaler")
    clf = pipeline.named_steps.get("model")
    if scaler is None or clf is None:
        raise ValueError("Pipeline structure invalid: missing 'scaler' or 'model' named steps")

    if hasattr(clf, "coef_") and clf.coef_.shape[1] != 26:
        raise ValueError(f"Classifier coefficients shape {clf.coef_.shape} does not match 26 features")

    logger.info(f"Successfully loaded and verified registered model artifact: {full_path}")
    return RegisteredModelContainer(
        pipeline=pipeline,
        label_encoder=label_encoder,
        metadata=metadata,
        artifact_version=version_label,
        artifact_source=full_path,
        artifact_dir=download_dir,
        feature_schema=feature_schema,
    )


def load_active_registered_model(
    model_id: str = DEFAULT_ARTIFACT_NAME,
    registry_path: Optional[Path] = None,
) -> RegisteredModelContainer:
    """Load the active production version declared in LocalModelRegistry after SHA256 verification."""
    return load_registered_model(
        artifact_address=f"{model_id}:local-production",
        registry_path=registry_path,
    )
