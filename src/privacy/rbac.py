"""Role-based access control (RBAC) for administrative and privacy governance APIs."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import secrets
from typing import Callable, Dict, Iterable, Optional, Set, Tuple

from fastapi import Header, HTTPException, status

VALID_ROLES: Tuple[str, ...] = ("viewer", "operator", "privacy_officer", "admin")

_ENV_ROLE_MAP: Tuple[Tuple[str, str], ...] = (
    ("MLOPS_ADMIN_TOKEN", "admin"),
    ("PRIVACY_OFFICER_TOKEN", "privacy_officer"),
    ("MLOPS_OPERATOR_TOKEN", "operator"),
    ("API_VIEWER_TOKEN", "viewer"),
)


@dataclass(frozen=True)
class AuthPrincipal:
    """Authenticated caller identity resolved from a configured RBAC token."""

    role: str
    token_source: str
    subject: str


def _parse_configured_tokens() -> Dict[str, Tuple[str, str]]:
    """Return mapping of secret token -> (role, token_source) from environment variables."""
    configured: Dict[str, Tuple[str, str]] = {}

    for env_name, role in _ENV_ROLE_MAP:
        token = os.environ.get(env_name, "").strip()
        if token:
            configured[token] = (role, env_name)

    raw_json = os.environ.get("CYCLONE_RBAC_TOKENS", "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            for role, value in parsed.items():
                norm_role = str(role).strip().lower()
                if norm_role not in VALID_ROLES:
                    continue
                tokens = value if isinstance(value, list) else [value]
                for item in tokens:
                    tok = str(item or "").strip()
                    if tok:
                        configured.setdefault(tok, (norm_role, "CYCLONE_RBAC_TOKENS"))
    return configured


def extract_bearer_or_header_token(
    x_admin_token: Optional[str],
    x_privacy_token: Optional[str],
    authorization: Optional[str],
) -> str:
    """Extract token from X-Privacy-Token, X-Admin-Token, or Authorization: Bearer."""
    for candidate in (x_privacy_token, x_admin_token):
        if candidate and candidate.strip():
            return candidate.strip()
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    return ""


def authenticate_token(
    provided: str,
    allowed_roles: Set[str],
    feature_name: str = "Administrative endpoint",
) -> AuthPrincipal:
    """Verify token in constant time and enforce role membership (fail-closed)."""
    token_map = _parse_configured_tokens()
    allowed_tokens_present = any(role in allowed_roles for role, _ in token_map.values())
    if not allowed_tokens_present:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"{feature_name} is disabled: no RBAC tokens are configured for allowed roles {sorted(allowed_roles)}.",
        )

    matched_role: Optional[str] = None
    matched_source: Optional[str] = None
    # Constant-time scan across all configured entries regardless of early matches.
    for expected_token, (role, source) in token_map.items():
        if provided and secrets.compare_digest(provided, expected_token):
            matched_role = role
            matched_source = source

    if matched_role is None or matched_source is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if matched_role not in allowed_roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Insufficient permissions: role '{matched_role}' cannot access {feature_name}.",
        )

    return AuthPrincipal(
        role=matched_role,
        token_source=matched_source,
        subject=f"role:{matched_role}",
    )


def require_roles(
    allowed_roles: Iterable[str],
    *,
    feature_name: str = "Administrative endpoint",
) -> Callable[..., AuthPrincipal]:
    """FastAPI dependency factory enforcing fail-closed RBAC verification."""
    allowed_set = {str(r).strip().lower() for r in allowed_roles}
    invalid = allowed_set - set(VALID_ROLES)
    if invalid:
        raise ValueError(f"Unsupported RBAC roles requested: {sorted(invalid)}")

    def _dependency(
        x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token"),
        x_privacy_token: Optional[str] = Header(default=None, alias="X-Privacy-Token"),
        authorization: Optional[str] = Header(default=None, alias="Authorization"),
    ) -> AuthPrincipal:
        provided = extract_bearer_or_header_token(x_admin_token, x_privacy_token, authorization)
        return authenticate_token(provided, allowed_set, feature_name=feature_name)

    return _dependency
