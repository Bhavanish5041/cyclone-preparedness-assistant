"""SHAP-based global and local explainability for the registered Logistic Regression classifier.

Strictly grounds all attributions in the verified serialized Pipeline
(`RobustScaler` + multinomial `LogisticRegression`) in log-odds margin space
and verifies mathematical additivity against `decision_function` and `predict_proba`.
Never fabricates contributions when inputs are incomplete or models are unsupported.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.special import softmax
import shap

from src.features.inference_features import engineer_inference_features
from src.models.load_registered_model import RegisteredModelContainer, load_registered_model
from src.models.registry.local_registry import compute_file_sha256

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELLING_PATH = PROJECT_ROOT / "data" / "processed" / "modelling_dataset.parquet"

DEFAULT_LIMITATIONS: Tuple[str, ...] = (
    "Surrogate Scope: Explains an L2-regularized multinomial Logistic Regression surrogate trained on "
    "Census 2011 and spatial indicators to approximate AHP preparedness tiers—NOT physical storm-surge "
    "or casualty risk.",
    "Log-Odds Margin Space: SHAP values are computed after RobustScaler preprocessing in linear log-odds "
    "margin space (base_value + sum(phi_j) == decision_function(X_scaled)); nonlinear softmax couples "
    "probabilities across all 3 classes.",
    "Correlation vs. Causation: Feature contributions reflect statistical associations under an "
    "interventional feature-independence background masker and do not prove causal engineering efficacy.",
    "Non-Blocking Boundary Rule: Deterministic AHP tier and domain-deficit priority bands retain absolute "
    "operational precedence; SHAP explanations never override or downgrade AHP Low classifications.",
)


class UnsupportedExplainerError(ValueError):
    """Raised when a supplied model container or estimator cannot be explained with LinearExplainer."""


class ExplainerFailureError(RuntimeError):
    """Raised when explanation computation fails consistency or numerical validity checks."""


def _validate_linear_pipeline(model: Any) -> Tuple[Any, Any]:
    """Inspect model container and return (scaler, linear_classifier) or raise UnsupportedExplainerError."""
    if not isinstance(model, RegisteredModelContainer):
        raise UnsupportedExplainerError(
            f"Expected RegisteredModelContainer, got {type(model).__name__}. "
            "K-Means, rule-based AHP fallbacks, and arbitrary estimators require fallback explanations rather than SHAP."
        )

    pipeline = getattr(model, "pipeline", None)
    if pipeline is None or not hasattr(pipeline, "named_steps"):
        raise UnsupportedExplainerError("Model pipeline missing sklearn Pipeline named_steps.")

    steps = pipeline.named_steps
    if "scaler" not in steps or "model" not in steps:
        raise UnsupportedExplainerError(
            f"Unsupported pipeline structure {list(steps.keys())}; expected 'scaler' and 'model' steps."
        )

    scaler = steps["scaler"]
    clf = steps["model"]
    if not (hasattr(clf, "coef_") and hasattr(clf, "intercept_") and hasattr(clf, "decision_function")):
        raise UnsupportedExplainerError(
            f"Estimator '{type(clf).__name__}' lacks linear coef_/decision_function required by shap.LinearExplainer."
        )

    return scaler, clf


def _coerce_single_row_df(record: Union[pd.DataFrame, pd.Series, Dict[str, Any]]) -> pd.DataFrame:
    """Convert a single village record into a 1-row DataFrame before feature alignment."""
    if isinstance(record, pd.Series):
        df = pd.DataFrame([record.to_dict()])
    elif isinstance(record, dict):
        df = pd.DataFrame([record])
    elif isinstance(record, pd.DataFrame):
        if len(record) != 1:
            raise ValueError(f"Local explanation requires exactly 1 record, received {len(record)} rows.")
        df = record.copy()
    else:
        raise ValueError(f"Unsupported input type for local explanation: {type(record).__name__}")
    return df


class PreparednessExplainer:
    """Deterministic SHAP LinearExplainer wrapper bound to RegisteredModelContainer."""

    def __init__(
        self,
        model: Optional[RegisteredModelContainer] = None,
        *,
        background_df: Optional[pd.DataFrame] = None,
        modelling_path: Path = DEFAULT_MODELLING_PATH,
    ) -> None:
        self.model = model or load_registered_model("village-preparedness-classifier:v1.0.0")
        self.scaler, self.clf = _validate_linear_pipeline(self.model)
        self.features: List[str] = list(self.model.features)

        # Resolve index -> canonical class label order matching clf.classes_
        self.class_names: List[str] = [
            str(self.model.label_encoder.inverse_transform([c])[0])
            for c in self.clf.classes_
        ]

        if background_df is None:
            if not modelling_path.is_file():
                raise FileNotFoundError(
                    f"Canonical background dataset not found at {modelling_path}. "
                    "Pass explicit background_df from the training split."
                )
            df_mod = pd.read_parquet(modelling_path)
            split_indices = self.model.metadata.get("split_indices") or {}
            train_idx = split_indices.get("train")
            if train_idx is None:
                raise ValueError("Model metadata missing 'split_indices.train' for leakage-free SHAP background.")
            bg_raw = df_mod.iloc[train_idx]
        else:
            bg_raw = background_df

        self.background_aligned = self.model.validate_and_align_input(bg_raw)
        self.background_sample_count = int(len(self.background_aligned))
        X_bg_scaled = self.scaler.transform(self.background_aligned)
        self.masker = shap.maskers.Independent(
            X_bg_scaled,
            max_samples=max(1, self.background_sample_count),
        )
        self.explainer = shap.LinearExplainer(
            self.clf,
            self.masker,
            feature_names=self.features,
        )
        self.expected_values: np.ndarray = np.asarray(self.explainer.expected_value, dtype=float)
        if self.expected_values.shape != (len(self.class_names),):
            raise ExplainerFailureError(
                f"Expected {len(self.class_names)} expected_value entries, got {self.expected_values.shape}."
            )

    def _model_artifact_sha256(self) -> Optional[str]:
        joblib_path = Path(self.model.artifact_dir) / "logistic_regression_tier.joblib"
        if joblib_path.is_file():
            return compute_file_sha256(joblib_path)
        return None

    def _compute_shap_bundle(
        self,
        X_aligned: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute scaled features, SHAP values (N, F, C), margins, reconstructed margins, and model probs."""
        X_scaled = self.scaler.transform(X_aligned)
        sv = np.asarray(self.explainer.shap_values(X_scaled), dtype=float)
        n_rows = len(X_aligned)
        n_feats = len(self.features)
        n_classes = len(self.class_names)

        # Normalize potential list output vs 3D array into (N, F, C)
        if isinstance(sv, list) or (sv.ndim == 3 and sv.shape == (n_classes, n_rows, n_feats)):
            sv = np.transpose(np.asarray(sv, dtype=float), (1, 2, 0))
        if sv.shape != (n_rows, n_feats, n_classes):
            raise ExplainerFailureError(
                f"Unexpected SHAP array shape {sv.shape}; expected {(n_rows, n_feats, n_classes)}."
            )

        decision_logits = np.asarray(self.clf.decision_function(X_scaled), dtype=float)
        reconstructed_logits = self.expected_values[None, :] + sv.sum(axis=1)

        probs_dict = self.model.predict_proba(X_aligned)
        prob_key_map = {"High": "prob_high", "Low": "prob_low", "Medium": "prob_medium"}
        model_probs = np.column_stack([probs_dict[prob_key_map[cls]] for cls in self.class_names])
        return X_scaled, sv, decision_logits, reconstructed_logits, model_probs

    def explain_global(
        self,
        X_eval: pd.DataFrame,
        *,
        split_name: str = "test",
        dataset_reference: str = "data/processed/modelling_dataset.parquet",
        consistency_tol: float = 1e-8,
    ) -> Dict[str, Any]:
        """Compute global SHAP feature importance rankings and additive consistency diagnostics."""
        if not isinstance(X_eval, pd.DataFrame) or X_eval.empty:
            raise ValueError("Global explanation requires a non-empty pandas DataFrame.")

        X_aligned = self.model.validate_and_align_input(X_eval)
        _, sv, dec_logits, rec_logits, model_probs = self._compute_shap_bundle(X_aligned)

        max_margin_err = float(np.max(np.abs(rec_logits - dec_logits)))
        max_proba_err = float(np.max(np.abs(softmax(rec_logits, axis=1) - model_probs)))
        if not (np.isfinite(max_margin_err) and max_margin_err <= consistency_tol):
            raise ExplainerFailureError(
                f"Global SHAP additivity check failed: max_abs_margin_error={max_margin_err} > {consistency_tol}"
            )

        # Overall importance: mean absolute SHAP averaged across samples and classes
        mean_abs_per_feat_cls = np.mean(np.abs(sv), axis=0)  # (F, C)
        mean_signed_per_feat_cls = np.mean(sv, axis=0)  # (F, C)
        overall_mean_abs = np.mean(mean_abs_per_feat_cls, axis=1)  # (F,)

        order = np.argsort(-overall_mean_abs)
        rankings: List[Dict[str, Any]] = []
        for rank_idx, feat_idx in enumerate(order, start=1):
            fname = self.features[int(feat_idx)]
            per_cls_abs = {
                cls: round(float(mean_abs_per_feat_cls[feat_idx, c_idx]), 6)
                for c_idx, cls in enumerate(self.class_names)
            }
            per_cls_signed = {
                cls: round(float(mean_signed_per_feat_cls[feat_idx, c_idx]), 6)
                for c_idx, cls in enumerate(self.class_names)
            }
            rankings.append(
                {
                    "rank": rank_idx,
                    "feature": fname,
                    "mean_abs_shap_overall": round(float(overall_mean_abs[feat_idx]), 6),
                    "mean_abs_shap_by_class": per_cls_abs,
                    "mean_signed_shap_by_class": per_cls_signed,
                }
            )

        return {
            "status": "SUCCESS",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "explainer_type": "shap.LinearExplainer",
            "shap_version": shap.__version__,
            "explanation_space": "log_odds_margin_over_robust_scaled_features",
            "model_name": "village-preparedness-classifier",
            "model_version": self.model.artifact_version,
            "artifact_sha256": self._model_artifact_sha256(),
            "estimator_type": type(self.clf).__name__,
            "preprocessing_steps": list(self.model.pipeline.named_steps.keys()),
            "dataset_reference": dataset_reference,
            "split_name": split_name,
            "background_sample_count": self.background_sample_count,
            "evaluation_sample_count": int(len(X_aligned)),
            "class_order": self.class_names,
            "expected_values_log_odds": {
                cls: round(float(self.expected_values[i]), 6)
                for i, cls in enumerate(self.class_names)
            },
            "mathematical_consistency": {
                "is_additively_consistent": True,
                "max_abs_margin_error": max_margin_err,
                "max_abs_probability_error": max_proba_err,
                "tolerance": consistency_tol,
            },
            "feature_importance_ranking": rankings,
            "limitations": list(DEFAULT_LIMITATIONS),
        }

    def explain_local(
        self,
        record: Union[pd.DataFrame, pd.Series, Dict[str, Any]],
        *,
        identifier: Optional[str] = None,
        area_id: Optional[str] = None,
        village_name: Optional[str] = None,
        district_name: Optional[str] = None,
        ahp_tier: Optional[str] = None,
        ahp_score: Optional[float] = None,
        cluster_assignment_status: Optional[str] = None,
        top_k: int = 10,
        consistency_tol: float = 1e-8,
    ) -> Dict[str, Any]:
        """Generate a single-village local SHAP explanation with full additive consistency check."""
        raw_df = _coerce_single_row_df(record)
        # Allow 17-base-feature dicts or full 26-feature rows identically to API inference
        if all(f in raw_df.columns for f in self.features):
            X_aligned = self.model.validate_and_align_input(raw_df)
        else:
            X_aligned = engineer_inference_features(raw_df)
            X_aligned = self.model.validate_and_align_input(X_aligned)

        X_scaled, sv, dec_logits, rec_logits, model_probs = self._compute_shap_bundle(X_aligned)
        pred_tier = str(self.model.predict(X_aligned)[0])

        raw_row = X_aligned.iloc[0]
        scaled_row = X_scaled[0]

        per_class: Dict[str, Any] = {}
        for c_idx, cls in enumerate(self.class_names):
            cls_sv = sv[0, :, c_idx]
            base_val = float(self.expected_values[c_idx])
            shap_sum = float(np.sum(cls_sv))
            rec_logit = float(rec_logits[0, c_idx])
            model_logit = float(dec_logits[0, c_idx])
            err = abs(rec_logit - model_logit)
            if not (np.isfinite(err) and err <= consistency_tol):
                raise ExplainerFailureError(
                    f"Local SHAP additivity check failed for class '{cls}': abs_err={err} > {consistency_tol}"
                )

            contributions = [
                {
                    "feature": self.features[j],
                    "raw_value": float(raw_row.iloc[j]),
                    "scaled_value": round(float(scaled_row[j]), 6),
                    "shap_value": float(cls_sv[j]),
                }
                for j in range(len(self.features))
            ]
            pos = sorted(
                (c for c in contributions if c["shap_value"] > 0.0),
                key=lambda item: -item["shap_value"],
            )
            neg = sorted(
                (c for c in contributions if c["shap_value"] < 0.0),
                key=lambda item: item["shap_value"],
            )
            by_mag = sorted(contributions, key=lambda item: -abs(item["shap_value"]))

            per_class[cls] = {
                "base_value_log_odds": base_val,
                "shap_sum_log_odds": shap_sum,
                "reconstructed_log_odds": rec_logit,
                "model_decision_log_odds": model_logit,
                "predicted_probability": round(float(model_probs[0, c_idx]), 6),
                "additive_error": err,
                "is_additively_consistent": True,
                "positive_contributions": pos[:top_k],
                "negative_contributions": neg[:top_k],
                "all_contributions_by_abs": by_mag,
            }

        pred_summary = per_class[pred_tier]
        ahp_agreement = (
            bool(pred_tier.lower() == str(ahp_tier).strip().lower())
            if ahp_tier is not None
            else None
        )

        return {
            "status": "SUCCESS",
            "is_fallback_decision": False,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "explanation_method": "shap.LinearExplainer",
            "shap_version": shap.__version__,
            "explanation_space": "log_odds_margin_over_robust_scaled_features",
            "model_name": "village-preparedness-classifier",
            "model_version": self.model.artifact_version,
            "artifact_sha256": self._model_artifact_sha256(),
            "unit_context": {
                "identifier": identifier or area_id,
                "area_id": area_id,
                "village_name": village_name,
                "district_name": district_name,
                "cluster_assignment_status": cluster_assignment_status,
            },
            "predicted_preparedness_tier": pred_tier,
            "predicted_probabilities": {
                cls: round(float(model_probs[0, c_idx]), 6)
                for c_idx, cls in enumerate(self.class_names)
            },
            "input_features": {f: float(raw_row[f]) for f in self.features},
            "predicted_class_explanation": {
                "target_class": pred_tier,
                "base_value_log_odds": pred_summary["base_value_log_odds"],
                "shap_sum_log_odds": pred_summary["shap_sum_log_odds"],
                "reconstructed_log_odds": pred_summary["reconstructed_log_odds"],
                "model_decision_log_odds": pred_summary["model_decision_log_odds"],
                "additive_error": pred_summary["additive_error"],
                "is_additively_consistent": pred_summary["is_additively_consistent"],
                "positive_contributions": pred_summary["positive_contributions"],
                "negative_contributions": pred_summary["negative_contributions"],
                "all_contributions_by_abs": pred_summary["all_contributions_by_abs"],
            },
            "per_class_explanations": per_class,
            "deterministic_ahp_comparison": {
                "provenance": "DETERMINISTIC_AHP_SEPARATE_FROM_SHAP",
                "ahp_tier": ahp_tier,
                "ahp_score": ahp_score,
                "ahp_agreement": ahp_agreement,
                "precedence_note": (
                    "Deterministic AHP tier and priority band are computed from domain rules, NOT SHAP; "
                    "AHP Low tiers cannot be downgraded by surrogate classifier probabilities."
                ),
            },
            "limitations": list(DEFAULT_LIMITATIONS),
        }

    def explain_safe(
        self,
        payload: Union[pd.DataFrame, pd.Series, Dict[str, Any]],
        *,
        mode: str = "local",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute global or local explanation returning an explicit structured status on failure."""
        try:
            if mode == "global":
                return self.explain_global(payload, **kwargs)  # type: ignore[arg-type]
            if mode == "local":
                return self.explain_local(payload, **kwargs)
            return {
                "status": "UNSUPPORTED",
                "error_type": "ValueError",
                "error_message": f"Unsupported explanation mode: {mode!r}",
                "explanation": None,
            }
        except UnsupportedExplainerError as exc:
            return {
                "status": "UNSUPPORTED",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "explanation": None,
            }
        except Exception as exc:
            return {
                "status": "FAILED",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "explanation": None,
            }
