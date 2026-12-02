"""Privacy governance, retention enforcement, and Data Subject Request (DSR) endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from src.privacy.dsr import DSRRequestType, DSRScope, process_dsr_request
from src.privacy.rbac import AuthPrincipal, require_roles
from src.privacy.retention import enforce_retention_policy, load_privacy_policy

router = APIRouter(prefix="/privacy", tags=["Privacy & Governance"])

_require_privacy_governance = Depends(
    require_roles({"privacy_officer", "admin"}, feature_name="Privacy governance API")
)


class RetentionEnforceRequest(BaseModel):
    """Request body to evaluate or execute retention rules on allowlisted operational directories."""

    dry_run: bool = Field(
        default=True,
        description="When true, evaluates eligible expirations without deleting files.",
    )
    rule_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional subset of rule IDs from configs/privacy_policy.json to evaluate.",
    )


class DSRWorkflowRequest(BaseModel):
    """Request body for evaluating or executing a Data Subject Request without collecting extra PII."""

    request_type: DSRRequestType = Field(
        ...,
        description="GDPR/CCPA request kind: 'access', 'correction', or 'deletion'.",
    )
    subject_scope: DSRScope = Field(
        default="all",
        description="System scope: 'chat_session', 'operational_logs', 'public_statistical_dataset', or 'all'.",
    )
    session_reference: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional ephemeral correlation ID (hashed immediately; never stored raw).",
    )
    unit_identifier: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Optional Census PC11 or SHRID2 code when requesting statistical record review.",
    )
    execute: bool = Field(
        default=False,
        description="When true with deletion, purges expired allowlisted operational logs beyond retention.",
    )


@router.get(
    "/inventory",
    summary="Inspect repository data classification inventory and external processors",
    dependencies=[_require_privacy_governance],
)
def get_privacy_inventory() -> Dict[str, Any]:
    """Return the verified data classification catalog and external processor boundaries."""
    policy = load_privacy_policy()
    return {
        "policy_version": policy.get("policy_version"),
        "last_updated": policy.get("last_updated"),
        "system_name": policy.get("system_name"),
        "data_categories": policy.get("data_categories", []),
        "external_processors": policy.get("external_processors", []),
    }


@router.get(
    "/retention",
    summary="Inspect configured retention rules with a safe non-destructive dry-run",
    dependencies=[_require_privacy_governance],
)
def get_retention_status(
    rule_id: Optional[str] = Query(default=None, description="Optional single rule ID to inspect"),
) -> Dict[str, Any]:
    """Evaluate current retention status without modifying filesystem artifacts."""
    try:
        rule_ids = [rule_id] if rule_id else None
        return enforce_retention_policy(dry_run=True, rule_ids=rule_ids)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc


@router.post(
    "/retention/enforce",
    summary="Evaluate or enforce age-based retention on allowlisted operational artifacts",
)
def run_retention_enforcement(
    body: RetentionEnforceRequest,
    principal: AuthPrincipal = _require_privacy_governance,
) -> Dict[str, Any]:
    """Evaluate or delete expired artifacts strictly inside non-exempt operational directories."""
    try:
        result = enforce_retention_policy(dry_run=body.dry_run, rule_ids=body.rule_ids)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    result["authorized_role"] = principal.role
    return result


@router.post(
    "/dsr",
    summary="Evaluate or fulfill a Data Subject Request (access, correction, deletion)",
)
def submit_dsr_workflow(
    body: DSRWorkflowRequest,
    principal: AuthPrincipal = _require_privacy_governance,
) -> Dict[str, Any]:
    """Assess applicability and execute permissible minimization actions without storing extra PII."""
    result = process_dsr_request(
        request_type=body.request_type,
        subject_scope=body.subject_scope,
        session_reference=body.session_reference,
        unit_identifier=body.unit_identifier,
        execute=body.execute,
    )
    result["authorized_role"] = principal.role
    return result
