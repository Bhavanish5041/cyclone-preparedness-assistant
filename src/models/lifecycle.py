"""Model lifecycle governance: gated A/B testing, Champion/Challenger promotion, and verified rollback.

Reuses B2B2 shadow fairness gates, B2B4 SHA-256 artifact checksum verification,
and configs/model_quality_gates.json without modifying live production models.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from src.evaluation.fairness_gates import evaluate_container_fairness_shadow_gates
from src.features.inference_features import engineer_inference_features
from src.models.load_registered_model import (
    RegisteredModelContainer,
    verify_files_against_registry,
)
from src.models.registry.local_registry import DEFAULT_REGISTRY_PATH, LocalModelRegistry

logger = logging.getLogger("model_lifecycle")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GATES_PATH = PROJECT_ROOT / "configs" / "model_quality_gates.json"
DEFAULT_MODELLING_PATH = PROJECT_ROOT / "data" / "processed" / "modelling_dataset.parquet"
MIN_PROMOTION_EVAL_SAMPLES = 30


class ExperimentGateError(ValueError):
    """Raised when an A/B experiment violates checksum, quality-gate, or traffic constraints."""


class PromotionBlockedError(ValueError):
    """Raised when promotion fails mandatory quality, integrity, or approval requirements."""


class ModelRollbackError(RuntimeError):
    """Raised when target rollback model cannot be verified or fails health checks."""


@dataclass
class ABExperimentConfig:
    """Controlled traffic experiment configuration between Champion and verified Challenger."""

    experiment_id: str
    model_id: str
    champion_version: str
    challenger_version: str
    challenger_traffic_pct: float
    status: str = "ACTIVE"
    created_at_utc: str = ""
    stopped_at_utc: Optional[str] = None
    stop_reason: Optional[str] = None
    max_challenger_pct: float = 50.0


def _subject_bucket(experiment_id: str, subject_key: str) -> int:
    """Deterministic bucket in [0, 9999] via SHA-256 of experiment_id and subject_key."""
    raw = f"{experiment_id}:{subject_key}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return int(digest[:8], 16) % 10000


def _load_verified_version_container(
    *,
    registry: LocalModelRegistry,
    model_id: str,
    version: str,
) -> RegisteredModelContainer:
    """Validate SHA-256 checksums/sizes and load RegisteredModelContainer for a registered version."""
    checks = registry.validate_artifacts(model_id=model_id, version=version)
    failed = [c for c in checks if c.get("status") != "VALID"]
    if not checks or failed:
        raise ExperimentGateError(
            f"Refusing to load '{model_id}:{version}': artifact verification failed ({failed})."
        )

    file_map = registry.resolve_version_artifact_paths(model_id=model_id, version=version)
    for req_name in ("logistic_regression_tier.joblib", "label_encoder.joblib", "logistic_regression_metadata.json"):
        if req_name not in file_map:
            raise ExperimentGateError(f"Model '{model_id}:{version}' missing required artifact '{req_name}'.")

    # Verify per-file checksums & sizes against the registry manifest prior to any joblib.load
    verify_files_against_registry(
        file_map=file_map,
        model_id=model_id,
        version_label=version,
        registry_path=registry.registry_path,
        allow_sanitized_metadata=True,
    )

    import joblib

    pipeline_path = file_map["logistic_regression_tier.joblib"]
    pipe = joblib.load(pipeline_path)
    le = joblib.load(file_map["label_encoder.joblib"])
    meta = json.loads(file_map["logistic_regression_metadata.json"].read_text(encoding="utf-8"))
    if not hasattr(pipe, "named_steps") or "scaler" not in pipe.named_steps or "model" not in pipe.named_steps:
        raise ExperimentGateError(f"Model '{model_id}:{version}' has invalid pipeline structure.")
    return RegisteredModelContainer(
        pipeline=pipe,
        label_encoder=le,
        metadata=meta,
        artifact_version=version,
        artifact_source=str(pipeline_path.parent),
        artifact_dir=pipeline_path.parent,
    )


def evaluate_promotion_eligibility(
    *,
    model_id: str,
    candidate_version: str,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    gates_config_path: Path = DEFAULT_GATES_PATH,
    validation_df: Optional[pd.DataFrame] = None,
    candidate_container: Optional[RegisteredModelContainer] = None,
) -> Dict[str, Any]:
    """Evaluate all Champion/Challenger promotion gates without modifying production state.

    Integrates:
    1. Registry SHA-256 + size_bytes checksum verification.
    2. Quantitative quality gate verification against configs/model_quality_gates.json.
    3. Sample-size sufficiency checks (insufficient data cannot silently pass).
    4. Validation-split shadow fairness evaluation (shadow_mode=True, non-blocking).
    """
    reg = LocalModelRegistry(registry_path=registry_path)
    gates_cfg = json.loads(Path(gates_config_path).read_text(encoding="utf-8"))
    thresh = gates_cfg["classification"]["thresholds"]

    v_data = reg.get_model(model_id=model_id, version=candidate_version)
    artifact_checks = reg.validate_artifacts(model_id=model_id, version=candidate_version)
    artifacts_valid = bool(artifact_checks) and all(c.get("status") == "VALID" for c in artifact_checks)

    eval_metrics = v_data.get("evaluation_metrics") or {}
    prov = v_data.get("provenance") or {}
    val_samples = prov.get("val_samples")
    test_samples = prov.get("test_samples")

    checks: List[Dict[str, Any]] = [
        {
            "name": "artifact_checksums_valid",
            "status": "PASS" if artifacts_valid else "FAIL",
            "detail": f"{sum(1 for c in artifact_checks if c.get('status') == 'VALID')}/{len(artifact_checks)} artifacts valid",
        }
    ]

    # Sample sufficiency guard: never let empty/insufficient sample counts pass silently
    if not isinstance(test_samples, int) or not isinstance(val_samples, int):
        checks.append(
            {
                "name": "evaluation_sample_sufficiency",
                "status": "INSUFFICIENT_DATA",
                "detail": "Missing integer val_samples/test_samples in provenance; cannot certify promotion.",
            }
        )
    elif test_samples < MIN_PROMOTION_EVAL_SAMPLES or val_samples < MIN_PROMOTION_EVAL_SAMPLES:
        checks.append(
            {
                "name": "evaluation_sample_sufficiency",
                "status": "INSUFFICIENT_DATA",
                "detail": f"Samples val={val_samples}, test={test_samples} below minimum {MIN_PROMOTION_EVAL_SAMPLES}.",
            }
        )
    else:
        checks.append(
            {
                "name": "evaluation_sample_sufficiency",
                "status": "PASS",
                "detail": f"val={val_samples}, test={test_samples} >= {MIN_PROMOTION_EVAL_SAMPLES}",
            }
        )

    # Quality gate check against explicit thresholds
    required_metric_thresholds = (
        ("test_accuracy", thresh["accuracy_min"], "lr_accuracy_min"),
        ("test_macro_f1", thresh["macro_f1_min"], "lr_macro_f1_min"),
        ("test_weighted_f1", thresh["weighted_f1_min"], "lr_weighted_f1_min"),
        ("test_low_tier_recall", thresh["low_tier_recall_min"], "lr_low_tier_recall_min"),
    )
    for m_key, floor_val, check_name in required_metric_thresholds:
        val_num = eval_metrics.get(m_key)
        if val_num is None:
            checks.append(
                {
                    "name": check_name,
                    "status": "INSUFFICIENT_DATA",
                    "measured": None,
                    "threshold": floor_val,
                }
            )
        else:
            checks.append(
                {
                    "name": check_name,
                    "status": "PASS" if float(val_num) >= float(floor_val) else "FAIL",
                    "measured": float(val_num),
                    "threshold": float(floor_val),
                }
            )

    qg_recorded = v_data.get("quality_gate_status")
    checks.append(
        {
            "name": "recorded_quality_gate_status",
            "status": "PASS" if qg_recorded == "PASS" else ("INSUFFICIENT_DATA" if qg_recorded is None else "FAIL"),
            "measured": qg_recorded,
            "threshold": "PASS",
        }
    )

    # Shadow fairness evaluation (strictly non-blocking, preserves shadow_mode=True)
    if validation_df is not None and len(validation_df) > 0 and artifacts_valid:
        container = candidate_container or _load_verified_version_container(
            registry=reg, model_id=model_id, version=candidate_version
        )
        shadow_fairness = evaluate_container_fairness_shadow_gates(
            container=container,
            df_split_with_metadata=validation_df,
            split_name="validation",
            config_path=gates_config_path,
        ).model_dump()
    else:
        shadow_fairness = {
            "shadow_mode": True,
            "promotion_blocking": False,
            "overall_shadow_status": "INSUFFICIENT_DATA",
            "overall_shadow_decision": "SHADOW_INSUFFICIENT_DATA_REVIEW_REQUIRED",
            "requires_explicit_human_review": True,
            "gates": [],
        }

    failed = [c["name"] for c in checks if c["status"] == "FAIL"]
    insufficient = [c["name"] for c in checks if c["status"] == "INSUFFICIENT_DATA"]

    if failed:
        overall = "FAIL"
        eligibility = "PROMOTION_BLOCKED"
    elif insufficient:
        overall = "INSUFFICIENT_DATA"
        eligibility = "PROMOTION_BLOCKED_INSUFFICIENT_DATA"
    else:
        overall = "PASS"
        eligibility = "REQUIRES_HUMAN_APPROVAL"

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "candidate_version": candidate_version,
        "active_champion_version": reg.data["models"][model_id]["active_version"],
        "overall_status": overall,
        "promotion_eligibility": eligibility,
        "auto_promotion_permitted": False,
        "failed_checks": failed,
        "insufficient_data_checks": insufficient,
        "checks": checks,
        "fairness_shadow_gates": shadow_fairness,
    }


def promote_verified_candidate(
    *,
    model_id: str,
    candidate_version: str,
    explicit_human_approval: bool,
    approved_by: str,
    note: str = "",
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    gates_config_path: Path = DEFAULT_GATES_PATH,
    validation_df: Optional[pd.DataFrame] = None,
    candidate_container: Optional[RegisteredModelContainer] = None,
) -> Dict[str, Any]:
    """Promote candidate only after passing checksum/quality/sufficiency checks AND human approval."""
    eligibility = evaluate_promotion_eligibility(
        model_id=model_id,
        candidate_version=candidate_version,
        registry_path=registry_path,
        gates_config_path=gates_config_path,
        validation_df=validation_df,
        candidate_container=candidate_container,
    )
    if eligibility["overall_status"] != "PASS":
        raise PromotionBlockedError(
            f"Promotion blocked for '{model_id}:{candidate_version}' "
            f"({eligibility['promotion_eligibility']}: failed={eligibility['failed_checks']}, "
            f"insufficient={eligibility['insufficient_data_checks']})."
        )
    if not explicit_human_approval or not approved_by.strip():
        raise PromotionBlockedError(
            "Promotion blocked: explicit human sign-off (explicit_human_approval=True and approved_by) is required."
        )

    reg = LocalModelRegistry(registry_path=registry_path)
    prev_champion = reg.data["models"][model_id]["active_version"]
    v_data = reg.get_model(model_id=model_id, version=candidate_version)
    if v_data.get("status") == "retired":
        raise PromotionBlockedError(f"Promotion blocked: '{model_id}:{candidate_version}' is retired.")

    # Verify the candidate model loads cleanly before mutating active_version
    artifact_files = v_data.get("artifact_files", [])
    has_classifier_pipeline = any(
        isinstance(af, dict) and "logistic_regression_tier.joblib" in str(af.get("path", ""))
        for af in artifact_files
    )
    if has_classifier_pipeline and candidate_container is None:
        try:
            _load_verified_version_container(registry=reg, model_id=model_id, version=candidate_version)
        except Exception as exc:
            raise PromotionBlockedError(
                f"Promotion blocked: failed verified model load for '{model_id}:{candidate_version}': {exc}"
            ) from exc

    history_entry = reg.promote_model(
        model_id=model_id,
        version=candidate_version,
        target_status="production",
        author=approved_by.strip(),
        note=note or f"Promoted {candidate_version} after passing B6 quality/integrity gates and shadow review.",
        require_artifacts=True,
    )
    return {
        "outcome": "PROMOTED",
        "model_id": model_id,
        "previous_champion_version": prev_champion,
        "new_champion_version": candidate_version,
        "eligibility_report": eligibility,
        "registry_event": history_entry,
    }


def rollback_to_verified_champion(
    *,
    model_id: str,
    reason: str,
    target_version: Optional[str] = None,
    author: str = "operator",
    explicit_human_approval: bool = True,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    verify_health_fn: Optional[Callable[[RegisteredModelContainer], Tuple[bool, str]]] = None,
) -> Dict[str, Any]:
    """Safely roll back active champion to a checksum-verified, health-checked previous version."""
    if not explicit_human_approval:
        raise ModelRollbackError(
            "Rollback blocked: explicit human sign-off (explicit_human_approval=True) is required."
        )
    if not isinstance(author, str) or not author.strip():
        raise ModelRollbackError("Rollback blocked: non-empty human approver/author is required.")
    if not isinstance(reason, str) or not reason.strip():
        raise ModelRollbackError("Rollback blocked: explicit non-empty rollback reason is required.")

    reg = LocalModelRegistry(registry_path=registry_path)
    model_entry = reg.data.get("models", {}).get(model_id)
    if not model_entry:
        raise ModelRollbackError(f"Model '{model_id}' not found in registry.")

    current_active = model_entry.get("active_version")
    versions = model_entry.get("versions", {})

    resolved_target = target_version
    if not resolved_target:
        # Find most recent previously validated or non-active version
        candidates = [
            v_key
            for v_key, v_data in versions.items()
            if v_key != current_active and v_data.get("status") in {"validated", "production"}
        ]
        if not candidates:
            raise ModelRollbackError(
                f"No previous validated/production version available to roll back from '{current_active}'."
            )
        resolved_target = candidates[-1]

    if resolved_target not in versions:
        raise ModelRollbackError(f"Rollback target '{resolved_target}' not found in registry.")
    if resolved_target == current_active:
        raise ModelRollbackError(f"Rollback target '{resolved_target}' is already the active production version.")

    target_status = versions[resolved_target].get("status")
    if target_status not in {"validated", "production"}:
        raise ModelRollbackError(
            f"OUTCOME_FAILED_INVALID_TARGET_STATUS: Rollback target '{model_id}:{resolved_target}' "
            f"has status '{target_status}' (expected 'validated' or 'production')."
        )

    # Validate checksums & sizes BEFORE activating target version
    checks = reg.validate_artifacts(model_id=model_id, version=resolved_target)
    failed = [c for c in checks if c.get("status") != "VALID"]
    if not checks or failed:
        raise ModelRollbackError(
            f"OUTCOME_FAILED_UNVERIFIED_TARGET: Refusing rollback to '{model_id}:{resolved_target}' "
            f"due to checksum/artifact errors: {failed}"
        )

    target_files = versions[resolved_target].get("artifact_files", [])
    has_classifier_pipeline = any(
        isinstance(af, dict) and "logistic_regression_tier.joblib" in str(af.get("path", ""))
        for af in target_files
    )

    # Always verify classifier loading before modifying registry state; run verify_health_fn if supplied
    if verify_health_fn is not None or has_classifier_pipeline:
        try:
            container = _load_verified_version_container(
                registry=reg, model_id=model_id, version=resolved_target
            )
            if verify_health_fn is not None:
                healthy, health_detail = verify_health_fn(container)
            else:
                healthy, health_detail = True, "Verified container load succeeded"
        except Exception as exc:
            raise ModelRollbackError(
                f"ROLLBACK_FAILED_UNHEALTHY_TARGET: Target '{resolved_target}' failed load/health probe: {exc}"
            ) from exc
        if not healthy:
            raise ModelRollbackError(
                f"ROLLBACK_FAILED_UNHEALTHY_TARGET: Target '{resolved_target}' failed health check: {health_detail}"
            )

    history_entry = reg.rollback_model(
        model_id=model_id,
        target_version=resolved_target,
        author=author.strip(),
        note=f"Reason: {reason.strip()}",
        require_artifacts=True,
    )
    return {
        "outcome": "ROLLBACK_SUCCEEDED",
        "model_id": model_id,
        "from_version": current_active,
        "to_version": resolved_target,
        "reason": reason.strip(),
        "author": author.strip(),
        "artifact_checks": checks,
        "registry_event": history_entry,
    }


class ABExperimentManager:
    """Controlled deterministic A/B routing between Champion and gate-verified Challenger."""

    def __init__(
        self,
        *,
        state_path: Path,
        outcomes_log_path: Path,
        registry_path: Path = DEFAULT_REGISTRY_PATH,
    ) -> None:
        self.state_path = Path(state_path)
        self.outcomes_log_path = Path(outcomes_log_path)
        self.registry_path = Path(registry_path)

    def load_config(self) -> Optional[ABExperimentConfig]:
        if not self.state_path.is_file():
            return None
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        return ABExperimentConfig(**raw)

    def _save_config(self, cfg: ABExperimentConfig) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def start_experiment(
        self,
        *,
        experiment_id: str,
        model_id: str,
        challenger_version: str,
        challenger_traffic_pct: float,
        max_challenger_pct: float = 50.0,
    ) -> ABExperimentConfig:
        """Start an A/B experiment strictly rejecting unverified or gate-failing candidates."""
        if not experiment_id.strip():
            raise ExperimentGateError("experiment_id must be non-empty.")
        if challenger_traffic_pct <= 0.0 or challenger_traffic_pct > max_challenger_pct:
            raise ExperimentGateError(
                f"challenger_traffic_pct={challenger_traffic_pct} must be in (0, {max_challenger_pct}]."
            )

        reg = LocalModelRegistry(registry_path=self.registry_path)
        model_info = reg.data.get("models", {}).get(model_id)
        if not model_info:
            raise ExperimentGateError(f"Model '{model_id}' not found in registry.")
        champion_version = str(model_info.get("active_version"))
        if challenger_version == champion_version:
            raise ExperimentGateError("Challenger version must differ from active Champion version.")

        # Enforce quality gates & cryptographic checksums on BOTH Champion and Challenger
        for ver in (champion_version, challenger_version):
            checks = reg.validate_artifacts(model_id=model_id, version=ver)
            if not checks or any(c.get("status") != "VALID" for c in checks):
                raise ExperimentGateError(
                    f"Cannot start A/B experiment: artifact validation failed for '{model_id}:{ver}': {checks}"
                )

        challenger_data = reg.get_model(model_id=model_id, version=challenger_version)
        if challenger_data.get("quality_gate_status") != "PASS":
            raise ExperimentGateError(
                f"Cannot allocate experiment traffic to '{model_id}:{challenger_version}': "
                f"quality_gate_status={challenger_data.get('quality_gate_status')!r} (expected 'PASS')."
            )

        cfg = ABExperimentConfig(
            experiment_id=experiment_id.strip(),
            model_id=model_id,
            champion_version=champion_version,
            challenger_version=challenger_version,
            challenger_traffic_pct=float(challenger_traffic_pct),
            status="ACTIVE",
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            max_challenger_pct=float(max_challenger_pct),
        )
        self._save_config(cfg)
        return cfg

    def assign_arm(self, subject_key: str) -> Dict[str, Any]:
        """Deterministically assign subject_key to champion or challenger."""
        cfg = self.load_config()
        if cfg is None or cfg.status != "ACTIVE" or cfg.challenger_traffic_pct <= 0.0:
            champion_v = cfg.champion_version if cfg else "v1.0.0"
            return {
                "experiment_id": cfg.experiment_id if cfg else None,
                "assigned_arm": "champion",
                "model_version": champion_v,
                "active": False,
            }

        bucket = _subject_bucket(cfg.experiment_id, subject_key)
        threshold = int(round(cfg.challenger_traffic_pct * 100.0))
        is_challenger = bucket < threshold
        return {
            "experiment_id": cfg.experiment_id,
            "assigned_arm": "challenger" if is_challenger else "champion",
            "model_version": cfg.challenger_version if is_challenger else cfg.champion_version,
            "bucket": bucket,
            "active": True,
        }

    def predict_and_record(
        self,
        *,
        subject_key: str,
        features_or_row: Dict[str, Any],
        containers: Optional[Dict[str, RegisteredModelContainer]] = None,
        ahp_tier: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Route subject deterministically, predict tier, honor AHP precedence, and log outcome without PII."""
        assignment = self.assign_arm(subject_key)
        target_version = str(assignment["model_version"])
        cfg = self.load_config()
        model_id = cfg.model_id if cfg else "village-preparedness-classifier"

        if containers and target_version in containers:
            container = containers[target_version]
        else:
            reg = LocalModelRegistry(registry_path=self.registry_path)
            container = _load_verified_version_container(
                registry=reg, model_id=model_id, version=target_version
            )

        X_aligned = engineer_inference_features(features_or_row)
        t0 = time.perf_counter()
        pred_tier = str(container.predict(X_aligned)[0])
        probs_raw = container.predict_proba(X_aligned)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        probs = {
            "High": round(float(probs_raw["prob_high"][0]), 4),
            "Medium": round(float(probs_raw["prob_medium"][0]), 4),
            "Low": round(float(probs_raw["prob_low"][0]), 4),
        }
        top_p = max(probs.values())
        ahp_agreement = (
            bool(pred_tier.lower() == ahp_tier.strip().lower())
            if ahp_tier is not None and ahp_tier.strip()
            else None
        )

        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_id": assignment["experiment_id"],
            "subject_sha256_prefix": hashlib.sha256(subject_key.encode("utf-8")).hexdigest()[:16],
            "assigned_arm": assignment["assigned_arm"],
            "model_version": target_version,
            "predicted_tier": pred_tier,
            "probabilities": probs,
            "confidence_score": top_p,
            "ahp_tier": ahp_tier,
            "ahp_agreement": ahp_agreement,
            "latency_ms": latency_ms,
        }
        self.outcomes_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.outcomes_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return record

    def terminate_experiment(self, *, reason: str, rollback: bool = False) -> ABExperimentConfig:
        """Stop an A/B experiment and immediately restore 100% traffic allocation to Champion."""
        cfg = self.load_config()
        if cfg is None:
            raise ExperimentGateError("No active or recorded experiment found to terminate.")
        cfg.challenger_traffic_pct = 0.0
        cfg.status = "ROLLED_BACK" if rollback else "STOPPED"
        cfg.stopped_at_utc = datetime.now(timezone.utc).isoformat()
        cfg.stop_reason = reason
        self._save_config(cfg)
        return cfg
