"""Centralized log redaction to prevent leakage of tokens, credentials, and incidental PII."""

from __future__ import annotations

import logging
import re
from typing import Iterable, Tuple

_BEARER_OR_BASIC_RE = re.compile(
    r"\b(Bearer|Basic)\s+([A-Za-z0-9._~+/=-]{4,})",
    re.IGNORECASE,
)

# Matches quoted Runtime Query logs produced by orchestrator / assistant runtime without changing protected files.
_RUNTIME_QUERY_RE = re.compile(
    r"(\bQuery=)(['\"])(.*?)\2(?=\s*(?:\||$|\n|Duration=))",
    re.DOTALL,
)

# Header / JSON / key=value / URL query parameter secrets.
_KV_SECRET_RE = re.compile(
    r"""(?ix)
    (
        (?:x-admin-token|x-privacy-token|x-api-key|authorization|
           admin_token|privacy_token|mlops_admin_token|secret_token|
           access_token|refresh_token|api_key|apikey|password|passwd|
           secret|token)
    )
    (\s*[:=]\s*|\s*["']\s*:\s*)
    (["']?)([^\s"'&;,}\]]+)\3
    """
)

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b"
)

# Carefully scoped phone patterns so coordinates (12.9141), SHRIDs (29-575-05556-608691),
# PC11 IDs (608691), and ISO timestamps (2026-12-02T17:31:00) are not altered.
_INTL_PHONE_RE = re.compile(
    r"(?<!\d)\+\d{1,3}[\s.-]?(?:\(\d{2,4}\)[\s.-]?)?\d{3,5}[\s.-]?\d{3,5}(?:[\s.-]?\d{2,5})?(?!\d)"
)
_LABELED_PHONE_RE = re.compile(
    r"(?i)(\b(?:phone|mobile|tel|contact)\s*[:=]\s*['\"]?)([+\d()\s.-]{8,20}\d)(['\"]?)"
)
_INDIAN_MOBILE_RE = re.compile(
    r"(?<![\d.-])[6-9]\d{9}(?![\d.-])"
)


def sanitize_log_message(message: str) -> str:
    """Redact credentials, tokens, chat query snippets, emails, and phone numbers from logs."""
    if not message:
        return message

    sanitized = str(message)
    sanitized = _RUNTIME_QUERY_RE.sub(
        lambda m: f"{m.group(1)}'[REDACTED_QUERY len={len(m.group(3))}]'",
        sanitized,
    )
    sanitized = _BEARER_OR_BASIC_RE.sub(
        lambda m: f"{m.group(1)} [REDACTED_TOKEN]",
        sanitized,
    )
    sanitized = _KV_SECRET_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}[REDACTED]{m.group(3)}",
        sanitized,
    )
    sanitized = _EMAIL_RE.sub("[REDACTED_EMAIL]", sanitized)
    sanitized = _LABELED_PHONE_RE.sub(
        lambda m: f"{m.group(1)}[REDACTED_PHONE]{m.group(3)}",
        sanitized,
    )
    sanitized = _INTL_PHONE_RE.sub("[REDACTED_PHONE]", sanitized)
    sanitized = _INDIAN_MOBILE_RE.sub("[REDACTED_PHONE]", sanitized)
    return sanitized


class PrivacySanitizingFilter(logging.Filter):
    """Logging filter that normalizes and redacts message text before emission."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            cleaned = sanitize_log_message(rendered)
            if cleaned != rendered:
                record.msg = cleaned
                record.args = ()
        except Exception:
            # Never break application logging on filter failure; fallback to safe marker.
            record.msg = "[LOG_SANITIZATION_FALLBACK]"
            record.args = ()
        return True


def attach_log_sanitizer(loggers: Iterable[logging.Logger] | None = None) -> int:
    """Attach idempotent PrivacySanitizingFilter instances to target loggers (or root logger)."""
    targets: Tuple[logging.Logger, ...] = (
        tuple(loggers) if loggers is not None else (logging.getLogger(),)
    )
    attached = 0
    for logger in targets:
        if not any(isinstance(f, PrivacySanitizingFilter) for f in logger.filters):
            logger.addFilter(PrivacySanitizingFilter())
            attached += 1
    return attached
