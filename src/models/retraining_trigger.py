"""Configurable Retraining Trigger & Policy Engine (Phase 3 Sprint 4).

Evaluates structured monitoring signals across four distinct dimensions:
  1. Data quality failures (schema errors, nulls, infs, rejected rows)
  2. Distributional data drift (feature drift share, PSI)
  3. Prediction drift (output distribution / boundary ambiguity / AHP disagreement)
  4. Quantitative performance degradation (accuracy, macro F1, weighted F1, Low-tier recall)

Governance & Safety Design:
- Does NOT treat distributional drift alone as proof of model degradation.
- Does NOT recommend retraining on corrupted data-quality batches (routes to remediation).
- Does NOT auto-promote or auto-deploy models (`auto_promote_permitted=False`,
  `human_approval_required=True`).
- Decoupled from Sprint 2 / Sprint 3 report files; adapters convert those reports into
  `MonitoringSignalInput` payloads for demonstration.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUALITY_GATES_PATH = PROJECT_ROOT / "configs" / "model_quality_gates.json"


class DataQualitySignal(BaseModel):
    """Structured data-quality telemetry for an evaluated batch."""

    schema_valid: bool = True
    total_samples: int = 0
    rejected_samples: int = 0
    rejection_rate: float = 0.0
    null_cell_count: int = 0
    infinite_cell_count: int = 0
    effective_coverage_accuracy: Optional[float] = None


class DataDriftSignal(BaseModel):
    """Structured covariate drift telemetry."""

    drift_share: float = 0.0
    drifted_features_count: int = 0
    total_features_evaluated: int = 26
    dataset_drift_detected: bool = False
    max_psi: float = 0.0
    drifted_features: List[str] = Field(default_factory=list)


class PredictionDriftSignal(BaseModel):
    """Structured prediction-distribution and ambiguity telemetry."""

    prediction_drift_detected: bool = False
    max_psi: float = 0.0
    boundary_case_ratio: Optional[float] = None
    ahp_disagreement_rate: Optional[float] = None


class PerformanceSignal(BaseModel):
    """Structured classification performance telemetry against reference labels."""

    evaluated: bool = False
    sample_size: int = 0
    accuracy: Optional[float] = None
    macro_f1: Optional[float] = None
    weighted_f1: Optional[float] = None
    low_tier_recall: Optional[float] = None
    log_loss_value: Optional[float] = None
    label_validity: str = Field(
        "valid_ahp_labels",
        description="One of 'valid_ahp_labels', 'synthetic_fixed_labels', or 'unlabelled'",
    )


class MonitoringSignalInput(BaseModel):
    """Canonical structured input consumed by RetrainingPolicyEngine."""

    signal_id: str
    model_identifier: str = "village-preparedness-classifier"
    model_version: str = "v1.0.0"
    signal_provenance: str
    is_synthetic_evidence: bool = True
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data_quality: DataQualitySignal = Field(default_factory=DataQualitySignal)
    data_drift: DataDriftSignal = Field(default_factory=DataDriftSignal)
    prediction_drift: Optional[PredictionDriftSignal] = None
    performance: Optional[PerformanceSignal] = None
    notes: Dict[str, Any] = Field(default_factory=dict)


class RetrainingPolicyConfig(BaseModel):
    """Configurable policy thresholds aligned with configs/model_quality_gates.json and monitoring."""

    accuracy_min: float = 0.85
    macro_f1_min: float = 0.80
    weighted_f1_min: float = 0.85
    low_tier_recall_min: float = 0.70
    drift_share_threshold: float = 0.33
    psi_alert_threshold: float = 0.25
    boundary_case_ratio_alert: float = 0.15
    max_rejection_rate: float = 0.0
    require_human_approval: bool = True
    allow_auto_promote: bool = False

    @classmethod
    def from_quality_gates_file(cls, config_path: Optional[Path] = None) -> "RetrainingPolicyConfig":
        """Load classification thresholds from configs/model_quality_gates.json without altering them."""
        path = config_path or DEFAULT_QUALITY_GATES_PATH
        if not path.exists():
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        cls_thresh = raw.get("classification", {}).get("thresholds", {})
        promo_rules = raw.get("promotion_rules", {})
        return cls(
            accuracy_min=float(cls_thresh.get("accuracy_min", 0.85)),
            macro_f1_min=float(cls_thresh.get("macro_f1_min", 0.80)),
            weighted_f1_min=float(cls_thresh.get("weighted_f1_min", 0.85)),
            low_tier_recall_min=float(cls_thresh.get("low_tier_recall_min", 0.70)),
            allow_auto_promote=bool(promo_rules.get("auto_replace_production", False)),
        )


class RetrainingDecision(BaseModel):
    """Structured audit output from evaluating monitoring signals against retraining policy."""

    decision_id: str = Field(default_factory=lambda: f"retrain_dec_{uuid.uuid4().hex[:12]}")
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    signal_id: str
    model_identifier: str
    model_version: str
    signal_provenance: str
    is_synthetic_evidence: bool
    should_retrain: bool
    recommended_action: str
    trigger_types: List[str]
    reasons: List[str]
    evidence: Dict[str, Any]
    auto_promote_permitted: bool = False
    human_approval_required: bool = True
    safety_invariants: List[str] = Field(
        default_factory=lambda: [
            "AHP deterministic assessments retain absolute operational precedence.",
            "ML surrogate must never downgrade authoritative AHP Low tiers.",
            "Distributional drift alone does not trigger automatic model replacement.",
            "Retraining requires explicit human review and quality-gate passage prior to promotion.",
        ]
    )


class RetrainingPolicyEngine:
    """Explainable policy evaluator deciding between no-action, remediation, investigation, and retraining."""

    def __init__(self, config: Optional[RetrainingPolicyConfig] = None):
        self.config = config or RetrainingPolicyConfig.from_quality_gates_file()

    def evaluate(self, signal: MonitoringSignalInput) -> RetrainingDecision:
        """Evaluate a structured monitoring signal and emit a governance-safe decision."""
        triggers: List[str] = []
        reasons: List[str] = []
        dq = signal.data_quality
        dd = signal.data_drift
        pd_sig = signal.prediction_drift
        perf = signal.performance

        # 1. Data-Quality Failure Detection (blocks retraining on corrupted inputs)
        dq_failed = (
            (not dq.schema_valid)
            or (dq.rejection_rate > self.config.max_rejection_rate)
            or (dq.rejected_samples > 0)
            or (dq.null_cell_count > 0)
            or (dq.infinite_cell_count > 0)
        )
        if dq_failed:
            triggers.append("data_quality_failure")
            reasons.append(
                f"Data-quality failure detected (schema_valid={dq.schema_valid}, "
                f"rejected={dq.rejected_samples}/{dq.total_samples}, "
                f"null_cells={dq.null_cell_count}, inf_cells={dq.infinite_cell_count}). "
                "Remediate upstream data pipeline before any retraining."
            )

        # 2. Data Drift Detection
        data_drift_hit = (
            dd.dataset_drift_detected
            or (dd.drift_share >= self.config.drift_share_threshold)
            or (dd.max_psi >= self.config.psi_alert_threshold)
        )
        if data_drift_hit:
            triggers.append("data_drift")
            reasons.append(
                f"Covariate drift detected: {dd.drifted_features_count}/{dd.total_features_evaluated} "
                f"features ({dd.drift_share:.1%}, max_psi={dd.max_psi:.4f})."
            )

        # 3. Prediction Drift / Boundary Ambiguity Detection
        pred_drift_hit = False
        if pd_sig is not None:
            boundary_high = (
                pd_sig.boundary_case_ratio is not None
                and pd_sig.boundary_case_ratio > self.config.boundary_case_ratio_alert
            )
            if pd_sig.prediction_drift_detected or (pd_sig.max_psi >= self.config.psi_alert_threshold) or boundary_high:
                pred_drift_hit = True
                triggers.append("prediction_drift")
                reasons.append(
                    f"Prediction shift/ambiguity detected (pred_drift={pd_sig.prediction_drift_detected}, "
                    f"max_psi={pd_sig.max_psi:.4f}, boundary_ratio={pd_sig.boundary_case_ratio})."
                )

        # 4. Performance Degradation Detection (evaluated only when labels exist)
        perf_degraded = False
        breached_gates: List[str] = []
        if perf is not None and perf.evaluated:
            if perf.accuracy is not None and perf.accuracy < self.config.accuracy_min:
                breached_gates.append(f"accuracy={perf.accuracy:.4f} < {self.config.accuracy_min}")
            if perf.macro_f1 is not None and perf.macro_f1 < self.config.macro_f1_min:
                breached_gates.append(f"macro_f1={perf.macro_f1:.4f} < {self.config.macro_f1_min}")
            if perf.weighted_f1 is not None and perf.weighted_f1 < self.config.weighted_f1_min:
                breached_gates.append(f"weighted_f1={perf.weighted_f1:.4f} < {self.config.weighted_f1_min}")
            if perf.low_tier_recall is not None and perf.low_tier_recall < self.config.low_tier_recall_min:
                breached_gates.append(f"low_tier_recall={perf.low_tier_recall:.4f} < {self.config.low_tier_recall_min}")

            if breached_gates:
                perf_degraded = True
                triggers.append("performance_degradation")
                reasons.append(
                    f"Performance gate breach ({perf.label_validity}): " + "; ".join(breached_gates) + "."
                )

        # 5. Synthesize Governance Decision
        should_retrain = False
        if dq_failed:
            recommended_action = "DATA_REMEDIATION_AND_PIPELINE_FIX"
            reasons.append(
                "Retraining suppressed: corrupted/missing inputs must be fixed via pipeline remediation, not model fitting."
            )
        elif perf_degraded and perf is not None and perf.label_validity == "valid_ahp_labels":
            should_retrain = True
            recommended_action = "RETRAIN_CANDIDATE_WITH_HUMAN_REVIEW"
            reasons.append(
                "Valid-label performance threshold breached; Challenger retraining recommended for human-reviewed gate evaluation."
            )
        elif perf_degraded and perf is not None and perf.label_validity == "synthetic_fixed_labels":
            should_retrain = False
            recommended_action = "STRESS_TEST_SENSITIVITY_ALERT_ONLY"
            reasons.append(
                "Metric drop occurred under synthetic fixed-label perturbation (not real label shift); "
                "logging robustness alert without triggering retraining."
            )
        elif data_drift_hit or pred_drift_hit:
            should_retrain = False
            recommended_action = "INVESTIGATE_DRIFT_AND_MONITOR"
            reasons.append(
                "Drift observed without verified performance degradation; drift alone is not proof of degradation."
            )
        else:
            triggers = ["none"]
            recommended_action = "NO_ACTION_HEALTHY"
            reasons.append("All data-quality, drift, and performance signals are within policy bounds.")

        evidence: Dict[str, Any] = {
            "data_quality": dq.model_dump(),
            "data_drift": dd.model_dump(),
            "prediction_drift": pd_sig.model_dump() if pd_sig else None,
            "performance": perf.model_dump() if perf else None,
            "breached_performance_gates": breached_gates,
            "policy_thresholds": self.config.model_dump(),
            "notes": signal.notes,
        }

        return RetrainingDecision(
            signal_id=signal.signal_id,
            model_identifier=signal.model_identifier,
            model_version=signal.model_version,
            signal_provenance=signal.signal_provenance,
            is_synthetic_evidence=signal.is_synthetic_evidence,
            should_retrain=should_retrain,
            recommended_action=recommended_action,
            trigger_types=triggers,
            reasons=reasons,
            evidence=evidence,
            auto_promote_permitted=False,
            human_approval_required=self.config.require_human_approval,
        )


# ---------------------------------------------------------------------------
# Optional Adapters for Phase 3 Sprint 2 & Sprint 3 Experiment Reports
# ---------------------------------------------------------------------------

def signals_from_sprint2_report(report_path: Path) -> List[MonitoringSignalInput]:
    """Adapt Sprint 2 synthetic drift JSON summary into structured MonitoringSignalInput payloads."""
    with open(report_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    meta = data.get("experiment_metadata", {})
    ts = meta.get("generated_at_utc", datetime.now(timezone.utc).isoformat())

    signals: List[MonitoringSignalInput] = []
    for sc in data.get("scenarios", []):
        dq_raw = sc.get("data_quality_issues", {})
        ds_raw = sc.get("drift_summary", {})
        total_n = int(sc.get("sample_counts", {}).get("current", 0))
        null_cells = int(dq_raw.get("total_null_cells", 0))
        signals.append(
            MonitoringSignalInput(
                signal_id=f"sprint2::{sc['scenario_id']}",
                model_identifier="village-preparedness-classifier",
                model_version="v1.0.0",
                signal_provenance=f"Phase 3 Sprint 2 Synthetic Drift Report ({report_path.name})",
                is_synthetic_evidence=bool(sc.get("is_synthetic", True)),
                timestamp_utc=ts,
                data_quality=DataQualitySignal(
                    schema_valid=bool(dq_raw.get("schema_valid", True)),
                    total_samples=total_n,
                    rejected_samples=0 if dq_raw.get("schema_valid", True) else total_n,
                    rejection_rate=0.0 if dq_raw.get("schema_valid", True) else 1.0,
                    null_cell_count=null_cells,
                    infinite_cell_count=int(sum(dq_raw.get("infinite_counts", {}).values())),
                ),
                data_drift=DataDriftSignal(
                    drift_share=float(ds_raw.get("drift_share", 0.0)),
                    drifted_features_count=int(ds_raw.get("drifted_features_count", 0)),
                    total_features_evaluated=int(ds_raw.get("total_features_evaluated", 26)),
                    dataset_drift_detected=bool(ds_raw.get("dataset_drift_detected", False)),
                    max_psi=float(ds_raw.get("max_psi", 0.0)),
                    drifted_features=list(ds_raw.get("drifted_features", [])),
                ),
                performance=PerformanceSignal(evaluated=False, label_validity="unlabelled"),
                notes={"scenario_category": sc.get("category"), "title": sc.get("title")},
            )
        )
    return signals


def signals_from_sprint3_report(report_path: Path) -> List[MonitoringSignalInput]:
    """Adapt Sprint 3 performance degradation JSON into structured MonitoringSignalInput payloads."""
    with open(report_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    meta = data.get("experiment_metadata", {})
    ts = meta.get("generated_at_utc", datetime.now(timezone.utc).isoformat())
    model_ver = meta.get("model_artifact_version", "v1.0.0")

    signals: List[MonitoringSignalInput] = []
    for sc in data.get("scenarios", []):
        cnt = sc.get("sample_counts", {})
        sv = sc.get("schema_validation", {})
        dr = sc.get("distributional_drift", {})
        pm = sc.get("performance_metrics") or {}
        is_synth_perturb = bool(sc.get("is_synthetic_perturbation", False))
        cat = sc.get("category", "")
        label_validity = (
            "synthetic_fixed_labels"
            if cat == "feature_perturbation_robustness"
            else "valid_ahp_labels"
        )
        null_cells = int(sum(sv.get("null_counts", {}).values()))

        signals.append(
            MonitoringSignalInput(
                signal_id=f"sprint3::{sc['scenario_id']}",
                model_identifier="village-preparedness-classifier",
                model_version=model_ver,
                signal_provenance=f"Phase 3 Sprint 3 Degradation Report ({report_path.name})",
                is_synthetic_evidence=(cat != "baseline"),
                timestamp_utc=ts,
                data_quality=DataQualitySignal(
                    schema_valid=bool(sv.get("batch_schema_valid", True)),
                    total_samples=int(cnt.get("total_samples", 0)),
                    rejected_samples=int(cnt.get("rejected_invalid_samples", 0)),
                    rejection_rate=float(cnt.get("rejection_rate", 0.0)),
                    null_cell_count=null_cells,
                    effective_coverage_accuracy=cnt.get("effective_coverage_accuracy"),
                ),
                data_drift=DataDriftSignal(
                    drift_share=float(dr.get("drift_share", 0.0)),
                    drifted_features_count=int(dr.get("drifted_features_count", 0)),
                    total_features_evaluated=int(dr.get("total_features_evaluated", 26)),
                    dataset_drift_detected=bool(dr.get("dataset_drift_detected", False)),
                    max_psi=0.0,
                ),
                prediction_drift=PredictionDriftSignal(
                    prediction_drift_detected=False,
                    max_psi=0.0,
                    boundary_case_ratio=pm.get("boundary_case_ratio"),
                    ahp_disagreement_rate=(
                        round(1.0 - float(pm["ahp_agreement_rate"]), 6)
                        if pm.get("ahp_agreement_rate") is not None
                        else None
                    ),
                ),
                performance=PerformanceSignal(
                    evaluated=bool(pm),
                    sample_size=int(cnt.get("valid_samples_evaluated", 0)),
                    accuracy=pm.get("accuracy"),
                    macro_f1=pm.get("macro_f1"),
                    weighted_f1=pm.get("weighted_f1"),
                    low_tier_recall=sc.get("low_tier_recall"),
                    log_loss_value=pm.get("log_loss_value"),
                    label_validity=label_validity,
                ),
                notes={"scenario_category": cat, "is_synthetic_perturbation": is_synth_perturb},
            )
        )
    return signals
