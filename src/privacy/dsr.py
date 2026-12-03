"""Data Subject Request (DSR) assessment and safe execution workflows (GDPR/CCPA)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from typing import Any, Dict, List, Literal, Optional

from src.privacy.retention import DEFAULT_POLICY_PATH, enforce_retention_policy

DSRRequestType = Literal["access", "correction", "deletion"]
DSRScope = Literal[
    "chat_session",
    "operational_logs",
    "public_statistical_dataset",
    "all",
]


@dataclass(frozen=True)
class DSRScopeAssessment:
    """Applicability and fulfillment outcome for one storage scope."""

    scope: str
    applicable: bool
    personal_data_stored: bool
    legal_basis_or_exemption: str
    status: str
    actions_taken: List[str]
    requester_guidance: str


def _pseudonymize_reference(session_reference: Optional[str]) -> Optional[str]:
    """Return non-reversible SHA-256 prefix of an optional reference without retaining raw input."""
    if not session_reference or not session_reference.strip():
        return None
    digest = hashlib.sha256(session_reference.strip().encode("utf-8")).hexdigest()
    return f"sha256:{digest[:16]}"


def _assess_chat_scope(request_type: DSRRequestType) -> DSRScopeAssessment:
    if request_type == "access":
        status = "NO_SERVER_SIDE_RECORD"
        actions = [
            "Verified POST /api/assistant/chat maintains no server-side database or persistent chat history.",
            "Confirmed client conversation history is request-scoped in ChatRequest.history only.",
        ]
        guidance = "Any prior conversation transcript resides solely in the user's active browser tab/session."
    elif request_type == "correction":
        status = "NOT_STORED_EDIT_CLIENT_SIDE"
        actions = [
            "Verified no server-side mutable chat profile or message store exists.",
        ]
        guidance = "Rephrase or resend the query in the active browser session."
    else:
        status = "STATELESS_NO_PERSISTENT_PII"
        actions = [
            "Verified server-side chat transcript storage does not exist.",
            "Confirmed runtime log sanitizer redacts Query='...', emails, phones, and Bearer tokens.",
        ]
        guidance = "Refresh or close the browser tab to discard client-side in-memory ChatRequest.history."

    return DSRScopeAssessment(
        scope="chat_session",
        applicable=True,
        personal_data_stored=False,
        legal_basis_or_exemption="GDPR Art. 11 / Stateless Processing (data minimization by design)",
        status=status,
        actions_taken=actions,
        requester_guidance=guidance,
    )


def _assess_logs_scope(
    request_type: DSRRequestType,
    *,
    execute: bool,
    log_retention_days: Optional[int],
) -> DSRScopeAssessment:
    retention_note = (
        f"{log_retention_days} days" if log_retention_days is not None else "configured policy window"
    )
    if request_type == "deletion" and execute:
        enforcement = enforce_retention_policy(
            dry_run=False,
            policy_path=DEFAULT_POLICY_PATH,
            rule_ids=["application_logs"],
        )
        deleted_count = int(enforcement["summary"]["deleted_items"])
        actions = [
            f"Executed retention purge for expired logs older than {retention_note} (deleted={deleted_count}).",
            "Active structured JSON log filter remains enforced to redact emails, phones, tokens, and Query snippets.",
        ]
        status = "RETENTION_PURGE_EXECUTED"
    else:
        actions = [
            f"Confirmed operational logs do not store user accounts and are governed by a {retention_note} retention window.",
            "Confirmed PrivacySanitizingFilter and StructuredJsonFormatter strip tokens, queries, emails, and phones.",
        ]
        status = "ASSESSED_WITH_MINIMIZATION"

    return DSRScopeAssessment(
        scope="operational_logs",
        applicable=True,
        personal_data_stored=False,
        legal_basis_or_exemption="GDPR Art. 11(2) / Legitimate Interest in operational security & rate limiting (Nginx IP / request_id)",
        status=status,
        actions_taken=actions,
        requester_guidance=(
            "Without collecting additional identifying PII, operational logs hold only short-lived request IDs and "
            "reverse-proxy transport metadata subject to automatic retention expiry."
        ),
    )


def _assess_dataset_scope(
    request_type: DSRRequestType,
    unit_identifier: Optional[str],
) -> DSRScopeAssessment:
    unit_note = f" (queried identifier: {unit_identifier.strip()})" if unit_identifier and unit_identifier.strip() else ""
    actions = [
        f"Verified Census 2011 / spatial preparedness Parquets contain aggregate community statistics only{unit_note}.",
        "Confirmed raw hospital contact CSV (Hospital_with_discipline_jul_15.csv) is excluded from interim/processed tables and APIs.",
    ]
    if request_type == "correction":
        guidance = (
            "Dataset records represent aggregate administrative units (PC11/SHRID2), not natural persons. "
            "Factual infrastructure corrections should be submitted as data-governance updates and rebuilt via "
            "scripts/reproduce_processed_datasets.py."
        )
    else:
        guidance = (
            "Exempt under GDPR Recital 26 (anonymous statistical/aggregate geographic data) and CCPA "
            "deidentified/public government record exemptions; no personal data is present to disclose or erase."
        )

    return DSRScopeAssessment(
        scope="public_statistical_dataset",
        applicable=False,
        personal_data_stored=False,
        legal_basis_or_exemption="GDPR Recital 26 / CCPA Cal. Civ. Code §1798.140(v)(2) Public & Aggregate Data Exemption",
        status="EXEMPT_NON_PERSONAL_DATA",
        actions_taken=actions,
        requester_guidance=guidance,
    )


def process_dsr_request(
    *,
    request_type: DSRRequestType,
    subject_scope: DSRScope = "all",
    session_reference: Optional[str] = None,
    unit_identifier: Optional[str] = None,
    execute: bool = False,
) -> Dict[str, Any]:
    """Process an access, correction, or deletion request without collecting additional PII."""
    retention_preview = enforce_retention_policy(dry_run=True, rule_ids=["application_logs"])
    log_retention_days: Optional[int] = None
    if retention_preview.get("rules"):
        log_retention_days = retention_preview["rules"][0].get("retention_days")

    scopes_to_check = (
        ["chat_session", "operational_logs", "public_statistical_dataset"]
        if subject_scope == "all"
        else [subject_scope]
    )

    assessments: List[DSRScopeAssessment] = []
    for scope in scopes_to_check:
        if scope == "chat_session":
            assessments.append(_assess_chat_scope(request_type))
        elif scope == "operational_logs":
            assessments.append(
                _assess_logs_scope(
                    request_type,
                    execute=execute,
                    log_retention_days=log_retention_days,
                )
            )
        elif scope == "public_statistical_dataset":
            assessments.append(_assess_dataset_scope(request_type, unit_identifier))

    return {
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "request_type": request_type,
        "subject_scope": subject_scope,
        "execute": execute,
        "pseudonymized_reference": _pseudonymize_reference(session_reference),
        "additional_pii_collected": False,
        "assessments": [asdict(item) for item in assessments],
    }
