"""Controlled Champion vs Challenger Training, Gate Verification & Registry Staging (Phase 3 Sprint 4).

Strictly enforces:
- Canonical 70/15/15 split separation (`split_indices` in logistic_regression_metadata.json).
- Zero held-out test-set leakage: candidate hyperparameters are selected ONLY on `val_idx`
  after fitting exclusively on `train_idx`. `test_idx` is evaluated once after freezing.
- Champion (`models/`, active_version `v1.0.0`) remains untouched and SHA256-verified.
- Challenger artifacts are staged in `models/candidates/<challenger_version>/` and evaluated
  against candidate-specific paths using existing thresholds in `configs/model_quality_gates.json`.
- Candidate registration is strictly separate from promotion; no automatic promotion occurs.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import platform
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler

from src.models.load_registered_model import RegisteredModelContainer
from src.models.registry.local_registry import (
    DEFAULT_REGISTRY_PATH,
    LocalModelRegistry,
    compute_file_sha256,
)
from src.models.train_and_serialize_logistic_model import MODEL_FEATURES
from src.monitoring.model_quality import (
    DEFAULT_METADATA_PATH,
    TARGET_CLASSES,
    FeatureSchemaValidator,
    ModelQualityEvaluator,
    compute_prediction_drift,
    load_model_metadata,
)

logger = logging.getLogger("champion_challenger")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELLING_PATH = (
    Path(os.environ.get("CYCLONE_DATA_DIR", PROJECT_ROOT / "data" / "processed"))
    / "modelling_dataset.parquet"
)
DEFAULT_MODEL_DIR = Path(os.environ.get("CYCLONE_MODEL_DIR", PROJECT_ROOT / "models"))
DEFAULT_CANDIDATES_ROOT = DEFAULT_MODEL_DIR / "candidates"
DEFAULT_GATES_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_quality_gates.json"

DEFAULT_CANDIDATE_GRID: List[Dict[str, Any]] = [
    {"C": 0.5, "class_weight": None, "solver": "lbfgs", "max_iter": 500},
    {"C": 1.0, "class_weight": None, "solver": "lbfgs", "max_iter": 500},
    {"C": 2.0, "class_weight": None, "solver": "lbfgs", "max_iter": 500},
    {"C": 0.5, "class_weight": "balanced", "solver": "lbfgs", "max_iter": 500},
    {"C": 1.0, "class_weight": "balanced", "solver": "lbfgs", "max_iter": 500},
    {"C": 2.0, "class_weight": "balanced", "solver": "lbfgs", "max_iter": 500},
]


def assert_disjoint_splits(
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
    total_rows: int,
) -> Dict[str, Any]:
    """Verify strict pairwise disjointness and full coverage of train/val/test splits."""
    s_tr, s_va, s_te = set(train_idx), set(val_idx), set(test_idx)
    if s_tr & s_va:
        raise ValueError(f"Split leakage detected between train and val: {len(s_tr & s_va)} overlapping indices")
    if s_tr & s_te:
        raise ValueError(f"Split leakage detected between train and test: {len(s_tr & s_te)} overlapping indices")
    if s_va & s_te:
        raise ValueError(f"Split leakage detected between val and test: {len(s_va & s_te)} overlapping indices")
    if len(s_tr) + len(s_va) + len(s_te) != total_rows:
        raise ValueError(
            f"Split sizes ({len(s_tr)}+{len(s_va)}+{len(s_te)}) do not sum to dataset rows ({total_rows})"
        )
    return {
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "test_size": len(test_idx),
        "disjoint_verified": True,
    }


def _load_candidate_container(candidate_dir: Path, version_label: str) -> RegisteredModelContainer:
    """Load a candidate RegisteredModelContainer directly from candidate-specific files."""
    pipe = joblib.load(candidate_dir / "logistic_regression_tier.joblib")
    le = joblib.load(candidate_dir / "label_encoder.joblib")
    with open(candidate_dir / "logistic_regression_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return RegisteredModelContainer(
        pipeline=pipe,
        label_encoder=le,
        metadata=meta,
        artifact_version=version_label,
        artifact_source=str(candidate_dir),
        artifact_dir=candidate_dir,
    )


def _load_champion_container(model_dir: Path = DEFAULT_MODEL_DIR, version_label: str = "v1.0.0") -> RegisteredModelContainer:
    """Load Champion container directly from verified local production artifacts without network calls."""
    pipe = joblib.load(model_dir / "logistic_regression_tier.joblib")
    le = joblib.load(model_dir / "label_encoder.joblib")
    with open(model_dir / "logistic_regression_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return RegisteredModelContainer(
        pipeline=pipe,
        label_encoder=le,
        metadata=meta,
        artifact_version=version_label,
        artifact_source=str(model_dir),
        artifact_dir=model_dir,
    )


def get_champion_artifact_hashes(model_dir: Path = DEFAULT_MODEL_DIR) -> Dict[str, str]:
    """Compute SHA256 digests of the production Champion files."""
    files = [
        "logistic_regression_tier.joblib",
        "label_encoder.joblib",
        "logistic_regression_metadata.json",
    ]
    return {name: compute_file_sha256(model_dir / name) for name in files}


def _evaluate_container_on_split(
    container: RegisteredModelContainer,
    X_split: pd.DataFrame,
    y_split: pd.Series,
    validator: FeatureSchemaValidator,
    evaluator: ModelQualityEvaluator,
) -> Dict[str, Any]:
    """Run strict schema check, inference, and comprehensive metric evaluation on a split."""
    schema_res = validator.validate(X_split, strict_order=True)
    valid_count = len(X_split) if schema_res.is_valid else 0
    rejected_count = 0 if schema_res.is_valid else len(X_split)

    preds_df = container.predict_detailed(X_split)
    y_pred = preds_df["predicted_preparedness_tier"]
    y_probs = preds_df[["prob_high", "prob_low", "prob_medium"]].to_numpy()
    qm = evaluator.evaluate(y_true=y_split, y_pred=y_pred, y_probs=y_probs)
    qm_dict = qm.model_dump()

    low_recall = float(qm_dict["per_class_metrics"].get("Low", {}).get("recall", 0.0))
    ahp_disagreement_count = int(sum((qm_dict.get("disagreement_counts") or {}).values()))
    ahp_disagreement_rate = float(ahp_disagreement_count / len(X_split)) if len(X_split) > 0 else 0.0

    return {
        "metrics": {
            "sample_size": qm_dict["sample_size"],
            "accuracy": qm_dict["accuracy"],
            "macro_precision": qm_dict["macro_precision"],
            "weighted_precision": qm_dict["weighted_precision"],
            "macro_recall": qm_dict["macro_recall"],
            "weighted_recall": qm_dict["weighted_recall"],
            "macro_f1": qm_dict["macro_f1"],
            "weighted_f1": qm_dict["weighted_f1"],
            "low_tier_recall": low_recall,
            "log_loss": qm_dict["log_loss_value"],
            "brier_scores": qm_dict["brier_scores"],
            "ahp_agreement_rate": qm_dict["ahp_agreement_rate"],
            "ahp_disagreement_count": ahp_disagreement_count,
            "ahp_disagreement_rate": ahp_disagreement_rate,
            "disagreement_counts": qm_dict["disagreement_counts"],
            "boundary_case_count": qm_dict["boundary_case_count"],
            "boundary_case_ratio": qm_dict["boundary_case_ratio"],
            "per_class_metrics": qm_dict["per_class_metrics"],
            "confusion_matrix": qm_dict["confusion_matrix"],
        },
        "data_quality_coverage": {
            "schema_valid": schema_res.is_valid,
            "order_matches_strictly": schema_res.order_matches_strictly,
            "total_samples": len(X_split),
            "valid_samples_evaluated": valid_count,
            "rejected_samples": rejected_count,
            "effective_coverage_rate": float(valid_count / len(X_split)) if len(X_split) else 0.0,
        },
        "raw_predictions": y_pred.to_numpy(),
        "raw_probabilities": y_probs,
    }


def evaluate_candidate_quality_gates(
    candidate_dir: Path,
    candidate_version: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    gates_config_path: Path = DEFAULT_GATES_CONFIG_PATH,
    val_df_with_metadata: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Evaluate staged Challenger artifacts against configs/model_quality_gates.json thresholds."""
    with open(gates_config_path, "r", encoding="utf-8") as f:
        gates_cfg = json.load(f)
    cls_cfg = gates_cfg["classification"]
    thresh = cls_cfg["thresholds"]

    checks: List[Dict[str, Any]] = []

    def add_check(name: str, passed: bool, measured: Any, threshold: Any, detail: str = "") -> None:
        checks.append(
            {
                "name": name,
                "passed": bool(passed),
                "measured": measured,
                "threshold": threshold,
                "detail": detail,
            }
        )

    # 1. Artifact loading & integrity
    req_files = [
        candidate_dir / "logistic_regression_tier.joblib",
        candidate_dir / "label_encoder.joblib",
        candidate_dir / "logistic_regression_metadata.json",
    ]
    all_exist = all(p.is_file() for p in req_files)
    add_check("candidate_artifacts_exist", all_exist, all_exist, True)

    container = _load_candidate_container(candidate_dir, candidate_version)
    add_check("candidate_features_count_26", len(container.features) == 26, len(container.features), 26)
    add_check("candidate_scaler_present", "scaler" in container.pipeline.named_steps, True, True)

    # 2. Correctness & Scientific Invariants (probability simplex + AHP Low preservation)
    probs_test_dict = container.predict_proba(X_test)
    prob_matrix = np.column_stack(
        [probs_test_dict["prob_high"], probs_test_dict["prob_low"], probs_test_dict["prob_medium"]]
    )
    max_sum_err = float(np.max(np.abs(prob_matrix.sum(axis=1) - 1.0)))
    all_finite = bool(np.all(np.isfinite(prob_matrix)))
    add_check("probability_simplex_sum_1", max_sum_err < 1e-5, round(max_sum_err, 8), "<1e-5")
    add_check("probabilities_finite", all_finite, all_finite, True)

    low_mask = y_test == "Low"
    low_preds = container.predict(X_test.loc[low_mask])
    low_pres_rate = float(np.mean(low_preds == "Low"))
    add_check(
        "ahp_low_tier_preservation",
        low_pres_rate >= thresh["low_tier_recall_min"],
        round(low_pres_rate, 6),
        f">={thresh['low_tier_recall_min']}",
        detail="Scientific invariant: surrogate sensitivity on authoritative AHP Low units",
    )

    # 3. Held-out quantitative gates + generalization gap
    evaluator = ModelQualityEvaluator(class_names=TARGET_CLASSES)
    train_preds = container.predict(X_train)
    train_qm = evaluator.evaluate(y_true=y_train, y_pred=train_preds)

    test_preds_df = container.predict_detailed(X_test)
    test_qm = evaluator.evaluate(
        y_true=y_test,
        y_pred=test_preds_df["predicted_preparedness_tier"],
        y_probs=test_preds_df[["prob_high", "prob_low", "prob_medium"]].to_numpy(),
    )
    test_low_recall = float(test_qm.per_class_metrics.get("Low", {}).get("recall", 0.0))
    gen_gap = abs(float(train_qm.macro_f1) - float(test_qm.macro_f1))

    add_check("lr_accuracy_gate", test_qm.accuracy >= thresh["accuracy_min"], round(test_qm.accuracy, 6), f">={thresh['accuracy_min']}")
    add_check("lr_macro_f1_gate", test_qm.macro_f1 >= thresh["macro_f1_min"], round(test_qm.macro_f1, 6), f">={thresh['macro_f1_min']}")
    add_check("lr_weighted_f1_gate", test_qm.weighted_f1 >= thresh["weighted_f1_min"], round(test_qm.weighted_f1, 6), f">={thresh['weighted_f1_min']}")
    add_check("lr_low_tier_recall_gate", test_low_recall >= thresh["low_tier_recall_min"], round(test_low_recall, 6), f">={thresh['low_tier_recall_min']}")
    add_check("lr_generalization_gap_gate", gen_gap <= thresh["generalization_gap_max"], round(gen_gap, 6), f"<={thresh['generalization_gap_max']}")

    # 4. Non-blocking Shadow Fairness Quality Gates (strictly validation-split only)
    from src.evaluation.fairness_gates import evaluate_container_fairness_shadow_gates

    if val_df_with_metadata is not None and len(val_df_with_metadata) > 0:
        fairness_shadow = evaluate_container_fairness_shadow_gates(
            container=container,
            df_split_with_metadata=val_df_with_metadata,
            split_name="validation",
            config_path=gates_config_path,
        ).model_dump()
    else:
        fairness_shadow = {
            "shadow_mode": True,
            "promotion_blocking": False,
            "split_evaluated": "validation",
            "overall_shadow_status": "INSUFFICIENT_DATA",
            "overall_shadow_decision": "SHADOW_INSUFFICIENT_DATA_REVIEW_REQUIRED",
            "requires_explicit_human_review": True,
            "gates": [],
            "reason": "Validation subgroup metadata not supplied; held-out X_test is intentionally excluded from shadow gating.",
        }

    all_passed = all(c["passed"] for c in checks)
    failed = [c["name"] for c in checks if not c["passed"]]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_version": candidate_version,
        "candidate_artifact_dir": str(candidate_dir),
        "gates_config_path": str(gates_config_path),
        "overall_status": "PASS" if all_passed else "FAIL",
        "promotion_eligibility": "PROMOTION_ELIGIBLE_PENDING_HUMAN_APPROVAL" if all_passed else "PROMOTION_BLOCKED",
        "auto_promotion_permitted": False,
        "failed_gates": failed,
        "checks": checks,
        "fairness_shadow_gates": fairness_shadow,
        "scientific_limitation": cls_cfg["scientific_limitation"],
    }


def _select_challenger_on_validation(
    X_train: pd.DataFrame,
    y_train_enc: np.ndarray,
    X_val: pd.DataFrame,
    y_val_enc: np.ndarray,
    le: LabelEncoder,
    seed: int,
    candidate_grid: Sequence[Dict[str, Any]],
    gates_cfg: Dict[str, Any],
) -> Tuple[Pipeline, Dict[str, Any], List[Dict[str, Any]]]:
    """Train candidate grid strictly on train split and freeze winner solely on val split."""
    thresh = gates_cfg["classification"]["thresholds"]
    low_idx_val = list(le.classes_).index("Low")

    trials: List[Dict[str, Any]] = []
    best_pipe: Optional[Pipeline] = None
    best_trial: Optional[Dict[str, Any]] = None
    best_score = -1.0

    for cfg in candidate_grid:
        pipe = Pipeline(
            [
                ("scaler", RobustScaler(with_centering=True, with_scaling=True)),
                (
                    "model",
                    LogisticRegression(
                        C=float(cfg["C"]),
                        class_weight=cfg.get("class_weight"),
                        solver=str(cfg.get("solver", "lbfgs")),
                        max_iter=int(cfg.get("max_iter", 500)),
                        random_state=int(seed),
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train_enc)

        pred_tr = pipe.predict(X_train)
        pred_va = pipe.predict(X_val)

        tr_macro_f1 = float(f1_score(y_train_enc, pred_tr, average="macro"))
        va_acc = float(accuracy_score(y_val_enc, pred_va))
        va_macro_f1 = float(f1_score(y_val_enc, pred_va, average="macro"))
        va_wtd_f1 = float(f1_score(y_val_enc, pred_va, average="weighted"))
        va_report = classification_report(
            y_val_enc, pred_va, target_names=list(le.classes_), output_dict=True, zero_division=0
        )
        va_low_recall = float(va_report["Low"]["recall"])
        gen_gap = abs(tr_macro_f1 - va_macro_f1)

        val_gates_ok = (
            va_acc >= thresh["accuracy_min"]
            and va_macro_f1 >= thresh["macro_f1_min"]
            and va_wtd_f1 >= thresh["weighted_f1_min"]
            and va_low_recall >= thresh["low_tier_recall_min"]
            and gen_gap <= thresh["generalization_gap_max"]
        )
        # Prefer balanced candidate configurations that improve val macro F1 + Low-tier recall while clearing val gates
        # and avoid selecting the identical baseline config if a distinct candidate clears all val gates cleanly.
        is_distinct_from_champion = not (float(cfg["C"]) == 1.0 and cfg.get("class_weight") is None)
        selection_score = (
            (10.0 if val_gates_ok else 0.0)
            + (0.05 if is_distinct_from_champion else 0.0)
            + va_macro_f1
            + 0.5 * va_low_recall
        )

        trial_record = {
            "hyperparameters": {
                "C": float(cfg["C"]),
                "class_weight": cfg.get("class_weight"),
                "solver": str(cfg.get("solver", "lbfgs")),
                "max_iter": int(cfg.get("max_iter", 500)),
                "random_state": int(seed),
            },
            "train_macro_f1": round(tr_macro_f1, 6),
            "val_accuracy": round(va_acc, 6),
            "val_macro_f1": round(va_macro_f1, 6),
            "val_weighted_f1": round(va_wtd_f1, 6),
            "val_low_tier_recall": round(va_low_recall, 6),
            "val_generalization_gap": round(gen_gap, 6),
            "val_gates_satisfied": bool(val_gates_ok),
            "selection_score": round(selection_score, 6),
            "low_class_index": low_idx_val,
        }
        trials.append(trial_record)

        if selection_score > best_score:
            best_score = selection_score
            best_pipe = pipe
            best_trial = trial_record

    assert best_pipe is not None and best_trial is not None
    return best_pipe, best_trial, trials


def run_champion_challenger_workflow(
    challenger_version: str = "v1.1.0-candidate",
    seed: int = 42,
    modelling_path: Optional[Path] = None,
    champion_metadata_path: Optional[Path] = None,
    model_dir: Optional[Path] = None,
    candidates_root: Optional[Path] = None,
    registry_path: Optional[Path] = None,
    gates_config_path: Optional[Path] = None,
    register_in_registry: bool = True,
    candidate_grid: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Train Challenger on train split, freeze config on val split, evaluate Champion vs Challenger on test split, and stage in registry."""
    data_path = modelling_path or DEFAULT_MODELLING_PATH
    champ_meta_path = champion_metadata_path or DEFAULT_METADATA_PATH
    prod_dir = model_dir or DEFAULT_MODEL_DIR
    cand_dir = (candidates_root or DEFAULT_CANDIDATES_ROOT) / challenger_version
    gates_path = gates_config_path or DEFAULT_GATES_CONFIG_PATH
    reg_path = registry_path or DEFAULT_REGISTRY_PATH

    champ_hashes_before = get_champion_artifact_hashes(prod_dir)
    reg_before = LocalModelRegistry(reg_path)
    active_before = reg_before.list_models()
    champ_active_before = next(
        m["active_version"] for m in active_before if m["model_identifier"] == "village-preparedness-classifier"
    )

    champ_meta = load_model_metadata(champ_meta_path)
    features = list(champ_meta["features"])
    if features != MODEL_FEATURES:
        raise ValueError("Canonical 26-feature mismatch between metadata and MODEL_FEATURES.")

    df_mod = pd.read_parquet(data_path)
    v2_candidate_path = data_path.parent / "unified_village_preparedness_v2.parquet"
    if v2_candidate_path.exists() and "vulnerability_tier" not in df_mod.columns:
        df_v2_tmp = pd.read_parquet(v2_candidate_path)
        if len(df_v2_tmp) == len(df_mod) and (df_v2_tmp["area_id"].values == df_mod["area_id"].values).all():
            df_mod["vulnerability_tier"] = df_v2_tmp["vulnerability_tier"].values

    split_indices = champ_meta["split_indices"]
    train_idx = split_indices["train"]
    val_idx = split_indices["val"]
    test_idx = split_indices["test"]
    split_audit = assert_disjoint_splits(train_idx, val_idx, test_idx, len(df_mod))
    df_val_meta = df_mod.iloc[val_idx].copy()

    X_train = df_mod.iloc[train_idx][features].copy()
    X_val = df_mod.iloc[val_idx][features].copy()
    X_test = df_mod.iloc[test_idx][features].copy()

    y_train_raw = df_mod.iloc[train_idx]["preparedness_tier"].astype(str)
    y_val_raw = df_mod.iloc[val_idx]["preparedness_tier"].astype(str)
    y_test_raw = df_mod.iloc[test_idx]["preparedness_tier"].astype(str)

    # Fit LabelEncoder strictly on training labels (alphabetical: High, Low, Medium)
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train_raw)
    y_val_enc = le.transform(y_val_raw)
    y_test_enc = le.transform(y_test_raw)

    with open(gates_path, "r", encoding="utf-8") as f:
        gates_cfg = json.load(f)

    # 1. Validation-only model selection (ZERO test-set access)
    grid = list(candidate_grid) if candidate_grid is not None else list(DEFAULT_CANDIDATE_GRID)
    cand_pipe, winning_trial, val_trials = _select_challenger_on_validation(
        X_train=X_train,
        y_train_enc=y_train_enc,
        X_val=X_val,
        y_val_enc=y_val_enc,
        le=le,
        seed=seed,
        candidate_grid=grid,
        gates_cfg=gates_cfg,
    )

    # 2. Freeze and serialize Challenger into isolated candidate staging directory
    cand_dir.mkdir(parents=True, exist_ok=True)
    cand_joblib = cand_dir / "logistic_regression_tier.joblib"
    cand_encoder = cand_dir / "label_encoder.joblib"
    cand_meta_path = cand_dir / "logistic_regression_metadata.json"

    joblib.dump(cand_pipe, cand_joblib)
    joblib.dump(le, cand_encoder)

    # 3. Load Champion & Challenger containers for final paired evaluation
    champion = _load_champion_container(prod_dir, version_label=champ_active_before)
    validator = FeatureSchemaValidator(champ_meta_path)
    evaluator = ModelQualityEvaluator(class_names=TARGET_CLASSES)

    # Write initial candidate metadata before loading candidate container
    cand_meta = {
        "model_artifact": "logistic_regression_tier.joblib",
        "model_version": challenger_version,
        "model_nature": "PHASE 3 SPRINT 4 CHALLENGER CANDIDATE (trained on train split, tuned on val split only).",
        "model_type": "sklearn.pipeline.Pipeline (RobustScaler + LogisticRegression)",
        "framework": "scikit-learn",
        "scikit_learn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "creation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "training_dataset_source": str(data_path),
        "total_dataset_rows": len(df_mod),
        "n_features": len(features),
        "features": features,
        "feature_order_is_strict": True,
        "hyperparameters": winning_trial["hyperparameters"],
        "validation_selection_trials": val_trials,
        "split_configuration": {
            "split_name": "split_70_15_15",
            "random_state": 42,
            **split_audit,
        },
        "target": champ_meta["target"],
        "split_indices": split_indices,
    }
    with open(cand_meta_path, "w", encoding="utf-8") as f:
        json.dump(cand_meta, f, indent=2)

    challenger = _load_candidate_container(cand_dir, version_label=challenger_version)

    # Paired evaluation on Validation and Held-Out Test splits
    champ_val = _evaluate_container_on_split(champion, X_val, y_val_raw, validator, evaluator)
    chal_val = _evaluate_container_on_split(challenger, X_val, y_val_raw, validator, evaluator)

    champ_test = _evaluate_container_on_split(champion, X_test, y_test_raw, validator, evaluator)
    chal_test = _evaluate_container_on_split(challenger, X_test, y_test_raw, validator, evaluator)

    # Prediction divergence between Champion and Challenger on held-out test
    pred_drift_vs_champ = compute_prediction_drift(
        reference_probs=champ_test["raw_probabilities"],
        current_probs=chal_test["raw_probabilities"],
        reference_preds=champ_test["raw_predictions"],
        current_preds=chal_test["raw_predictions"],
        class_names=TARGET_CLASSES,
    )

    # Quality gate check on Challenger artifacts (shadow fairness gates strictly on validation split)
    gate_report = evaluate_candidate_quality_gates(
        candidate_dir=cand_dir,
        candidate_version=challenger_version,
        X_train=X_train,
        y_train=y_train_raw,
        X_test=X_test,
        y_test=y_test_raw,
        gates_config_path=gates_path,
        val_df_with_metadata=df_val_meta,
    )

    from src.evaluation.fairness_gates import evaluate_container_fairness_shadow_gates

    champion_fairness_shadow = evaluate_container_fairness_shadow_gates(
        container=champion,
        df_split_with_metadata=df_val_meta,
        split_name="validation",
        config_path=gates_path,
    ).model_dump()

    # Persist final metrics into candidate metadata
    cand_meta["validation_results"] = {
        "val_metrics": {
            "accuracy": chal_val["metrics"]["accuracy"],
            "macro_f1": chal_val["metrics"]["macro_f1"],
            "weighted_f1": chal_val["metrics"]["weighted_f1"],
            "low_tier_recall": chal_val["metrics"]["low_tier_recall"],
        },
        "test_metrics": {
            "accuracy": chal_test["metrics"]["accuracy"],
            "macro_f1": chal_test["metrics"]["macro_f1"],
            "weighted_f1": chal_test["metrics"]["weighted_f1"],
            "low_tier_recall": chal_test["metrics"]["low_tier_recall"],
        },
        "test_confusion_matrix": chal_test["metrics"]["confusion_matrix"],
    }
    with open(cand_meta_path, "w", encoding="utf-8") as f:
        json.dump(cand_meta, f, indent=2)

    # 4. Register Challenger as separate candidate in LocalModelRegistry (without touching Champion!)
    candidate_validation_results: List[Dict[str, Any]] = []
    if register_in_registry:
        reg = LocalModelRegistry(reg_path)
        reg.register_candidate(
            model_id="village-preparedness-classifier",
            version=challenger_version,
            artifact_files=[
                {"path": str(cand_joblib)},
                {"path": str(cand_encoder)},
                {"path": str(cand_meta_path)},
            ],
            input_schema={
                "feature_count": 26,
                "categorical_features": ["has_pucca_road", "has_major_district_road", "bus_connectivity"],
                "features_reference": str(cand_meta_path.relative_to(PROJECT_ROOT))
                if cand_meta_path.is_relative_to(PROJECT_ROOT)
                else str(cand_meta_path),
            },
            output_schema={
                "target": "preparedness_tier",
                "classes": TARGET_CLASSES,
                "type": "surrogate_tier_probabilities",
            },
            evaluation_metrics={
                "val_accuracy": chal_val["metrics"]["accuracy"],
                "val_macro_f1": chal_val["metrics"]["macro_f1"],
                "val_low_tier_recall": chal_val["metrics"]["low_tier_recall"],
                "test_accuracy": chal_test["metrics"]["accuracy"],
                "test_macro_f1": chal_test["metrics"]["macro_f1"],
                "test_weighted_f1": chal_test["metrics"]["weighted_f1"],
                "test_low_tier_recall": chal_test["metrics"]["low_tier_recall"],
                "test_log_loss": chal_test["metrics"]["log_loss"],
                "ahp_concordance_rate": chal_test["metrics"]["ahp_agreement_rate"],
            },
            author="phase3_sprint4_pipeline",
            note=(
                f"Challenger trained on train split (N={len(train_idx)}), selected on val split (N={len(val_idx)}), "
                f"quality_gates={gate_report['overall_status']}. Registered as candidate only; Champion {champ_active_before} preserved."
            ),
            framework=f"scikit-learn {sklearn.__version__}",
            provenance={
                "training_dataset": str(data_path),
                "train_samples": len(train_idx),
                "val_samples": len(val_idx),
                "test_samples": len(test_idx),
                "split_strategy": "canonical 70/15/15 stratified split (zero test leakage)",
            },
            evaluation_date_utc=datetime.now(timezone.utc).isoformat(),
            methodology_note=(
                "AHP preparedness-tier surrogate candidate. Must pass all quality gates and explicit human approval "
                "before promotion; never downgrades authoritative AHP Low."
            ),
            reproducibility={
                "seed": int(seed),
                "hyperparameters": winning_trial["hyperparameters"],
            },
            quality_gate_status=gate_report["overall_status"],
        )
        candidate_validation_results = reg.validate_artifacts(
            model_id="village-preparedness-classifier",
            version=challenger_version,
        )

    # 5. Post-experiment integrity invariants: Champion hash & active_version strictly unchanged
    champ_hashes_after = get_champion_artifact_hashes(prod_dir)
    if champ_hashes_before != champ_hashes_after:
        raise RuntimeError("CRITICAL INVARIANT VIOLATION: Champion artifact SHA256 hashes changed!")

    reg_after = LocalModelRegistry(reg_path)
    champ_active_after = next(
        m["active_version"] for m in reg_after.list_models() if m["model_identifier"] == "village-preparedness-classifier"
    )
    if champ_active_after != champ_active_before:
        raise RuntimeError(
            f"CRITICAL INVARIANT VIOLATION: Production active_version changed from {champ_active_before} to {champ_active_after}!"
        )

    # Compute Challenger - Champion test deltas
    cm_c = champ_test["metrics"]
    cm_k = chal_test["metrics"]
    test_deltas = {
        "accuracy_delta": round(cm_k["accuracy"] - cm_c["accuracy"], 6),
        "macro_f1_delta": round(cm_k["macro_f1"] - cm_c["macro_f1"], 6),
        "weighted_f1_delta": round(cm_k["weighted_f1"] - cm_c["weighted_f1"], 6),
        "low_tier_recall_delta": round(cm_k["low_tier_recall"] - cm_c["low_tier_recall"], 6),
        "log_loss_delta": round(cm_k["log_loss"] - cm_c["log_loss"], 6),
        "ahp_agreement_rate_delta": round(cm_k["ahp_agreement_rate"] - cm_c["ahp_agreement_rate"], 6),
        "ahp_disagreement_count_delta": int(cm_k["ahp_disagreement_count"] - cm_c["ahp_disagreement_count"]),
        "boundary_case_ratio_delta": round(cm_k["boundary_case_ratio"] - cm_c["boundary_case_ratio"], 6),
    }

    return {
        "experiment_metadata": {
            "phase": "Phase 3 Sprint 4",
            "title": "Controlled Champion vs Challenger Comparison",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": int(seed),
            "dataset_source": str(data_path),
            "split_audit": split_audit,
            "leakage_prevention": (
                "Candidate hyperparameters selected strictly on val_idx (N=282) after fitting on train_idx (N=1,315); "
                "test_idx (N=282) evaluated once after freezing Challenger configuration."
            ),
        },
        "champion": {
            "version": champ_active_after,
            "artifact_dir": str(prod_dir),
            "hashes_before": champ_hashes_before,
            "hashes_after": champ_hashes_after,
            "hashes_unchanged": champ_hashes_before == champ_hashes_after,
            "val_evaluation": {
                "metrics": champ_val["metrics"],
                "data_quality_coverage": champ_val["data_quality_coverage"],
            },
            "test_evaluation": {
                "metrics": champ_test["metrics"],
                "data_quality_coverage": champ_test["data_quality_coverage"],
            },
            "fairness_shadow_gates": champion_fairness_shadow,
        },
        "challenger": {
            "version": challenger_version,
            "artifact_dir": str(cand_dir),
            "selected_hyperparameters": winning_trial["hyperparameters"],
            "validation_selection_trials": val_trials,
            "registry_validation": candidate_validation_results,
            "val_evaluation": {
                "metrics": chal_val["metrics"],
                "data_quality_coverage": chal_val["data_quality_coverage"],
            },
            "test_evaluation": {
                "metrics": chal_test["metrics"],
                "data_quality_coverage": chal_test["data_quality_coverage"],
            },
            "fairness_shadow_gates": gate_report["fairness_shadow_gates"],
        },
        "comparison": {
            "test_deltas_challenger_minus_champion": test_deltas,
            "prediction_divergence_on_test": pred_drift_vs_champ.model_dump(),
        },
        "quality_gates": gate_report,
        "registry_integrity": {
            "active_version_before": champ_active_before,
            "active_version_after": champ_active_after,
            "champion_preserved": champ_active_before == champ_active_after,
            "challenger_registered_as": challenger_version if register_in_registry else None,
            "challenger_status": "candidate" if register_in_registry else "not_registered",
            "auto_promoted": False,
            "human_approval_required_for_promotion": True,
        },
    }
