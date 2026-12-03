"""Lightweight Ollama & Local Qwen Model Availability Monitoring.

Probes only metadata endpoints (`GET /api/version`, `GET /api/tags`) with short
timeouts and short TTL caching. Never triggers model generation or alters state.
Distinguishes strictly between: AVAILABLE, UNAVAILABLE, MODEL_NOT_FOUND, UNKNOWN.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
import threading
import time
from typing import Any, Dict, Optional

import httpx

from src.assistant.llm.client import DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_MODEL, _get_config_var
from src.monitoring.slm_telemetry import (
    get_slm_prometheus_snapshot,
    set_slm_availability_gauges,
)

logger = logging.getLogger("slm_health")

DEFAULT_PROBE_TIMEOUT_SECONDS = 1.5
DEFAULT_CACHE_TTL_SECONDS = 10.0


def is_slm_enabled() -> bool:
    """Return True only when optional local SLM/Ollama runtime is explicitly enabled."""
    return _get_config_var("CYCLONE_SLM_ENABLED", "false").lower() in {"1", "true", "yes", "on"}


def are_registry_checks_release_valid(checks: list[Dict[str, Any]]) -> bool:
    """Check registry artifact verification status, treating offline Ollama as non-blocking when SLM is excluded."""
    if not checks:
        return False
    slm_enabled = is_slm_enabled()
    for chk in checks:
        status_val = chk.get("status")
        if chk.get("artifact_type") == "ollama_model" and not slm_enabled:
            if status_val not in {"VALID", "DIGEST_UNVERIFIABLE"}:
                return False
        elif status_val != "VALID":
            return False
    return True

_health_lock = threading.Lock()
_cached_health: Optional[Dict[str, Any]] = None
_cached_monotonic: float = 0.0


def _match_configured_model(configured_model: str, models_list: list[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Find matching model entry in Ollama /api/tags payload without guessing."""
    target = configured_model.strip()
    if not target:
        return None
    for entry in models_list:
        name = str(entry.get("name") or "")
        model = str(entry.get("model") or "")
        if name == target or model == target:
            return entry
    # If configured name omits `:latest` while tag has `:latest`
    if ":" not in target:
        for entry in models_list:
            if str(entry.get("name") or "") == f"{target}:latest":
                return entry
    return None


def _build_health_payload(
    base_url: str,
    configured_model: str,
    ollama_reachable: bool,
    runtime_version: Optional[str],
    models_list: Optional[list[Dict[str, Any]]],
    error_reason: Optional[str] = None,
) -> Dict[str, Any]:
    matched = _match_configured_model(configured_model, models_list or []) if ollama_reachable and models_list is not None else None
    if not ollama_reachable:
        status = "UNAVAILABLE"
        model_available = False
    elif models_list is None:
        status = "UNKNOWN"
        model_available = False
    elif matched is not None:
        status = "AVAILABLE"
        model_available = True
    else:
        status = "MODEL_NOT_FOUND"
        model_available = False

    details = matched.get("details", {}) if isinstance(matched, dict) else {}
    digest_full = str(matched.get("digest")) if matched and matched.get("digest") else None
    quant = str(details.get("quantization_level")) if details.get("quantization_level") else None
    param_size = str(details.get("parameter_size")) if details.get("parameter_size") else None
    model_family = str(details.get("family")) if details.get("family") else None
    size_bytes = int(matched["size"]) if matched and isinstance(matched.get("size"), int) else None

    set_slm_availability_gauges(
        reachable=ollama_reachable,
        model_available=model_available,
        status=status,
        model_name=configured_model,
        quantization=quant or "unknown",
    )

    prom_snap = get_slm_prometheus_snapshot()
    rt = prom_snap.get("runtime_state", {})

    return {
        "provenance": "LIVE",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "provider": "ollama",
        "base_url": base_url,
        "ollama_reachable": ollama_reachable,
        "runtime_version": runtime_version,
        "configured_model": configured_model,
        "model_installed": model_available,
        "model_digest": digest_full,
        "model_digest_short": digest_full[:12] if digest_full else None,
        "quantization": quant,
        "parameter_size": param_size,
        "model_family": model_family,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / 1_000_000.0, 1) if size_bytes is not None else None,
        "last_successful_inference_utc": rt.get("last_successful_inference_utc"),
        "last_failed_inference_utc": rt.get("last_failed_inference_utc"),
        "last_failure_reason": rt.get("last_failure_reason"),
        "installed_model_names": [
            str(m.get("name")) for m in (models_list or []) if isinstance(m, dict) and m.get("name")
        ][:15] if models_list is not None else None,
        "error": error_reason,
    }


def _resolve_target(base_url: Optional[str] = None, model: Optional[str] = None) -> tuple[str, str]:
    raw_url = base_url if base_url is not None else (os.environ.get("OLLAMA_BASE_URL") or _get_config_var("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL))
    raw_model = model if model is not None else (os.environ.get("OLLAMA_MODEL") or _get_config_var("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL))
    return str(raw_url).strip().rstrip("/"), str(raw_model).strip() or DEFAULT_OLLAMA_MODEL


def clear_slm_health_cache() -> None:
    """Clear TTL cache for SLM runtime availability probes."""
    global _cached_health, _cached_monotonic
    with _health_lock:
        _cached_health = None
        _cached_monotonic = 0.0


async def check_slm_health_async(
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    force_refresh: bool = False,
    cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
    http_client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Asynchronously check Ollama daemon & configured Qwen model using /api/version and /api/tags."""
    global _cached_health, _cached_monotonic
    resolved_url, resolved_model = _resolve_target(base_url, model)

    if not force_refresh and http_client is None:
        with _health_lock:
            if (
                _cached_health is not None
                and _cached_health.get("base_url") == resolved_url
                and _cached_health.get("configured_model") == resolved_model
                and (time.monotonic() - _cached_monotonic) < cache_ttl_seconds
            ):
                # Refresh runtime timestamps from telemetry without re-probing HTTP
                prom_rt = get_slm_prometheus_snapshot().get("runtime_state", {})
                snap = dict(_cached_health)
                snap["last_successful_inference_utc"] = prom_rt.get("last_successful_inference_utc")
                snap["last_failed_inference_utc"] = prom_rt.get("last_failed_inference_utc")
                snap["last_failure_reason"] = prom_rt.get("last_failure_reason")
                snap["cached"] = True
                return snap

    ollama_reachable = False
    runtime_version: Optional[str] = None
    models_list: Optional[list[Dict[str, Any]]] = None
    error_reason: Optional[str] = None

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=timeout_seconds)
    try:
        try:
            tags_resp = await client.get(f"{resolved_url}/api/tags", timeout=timeout_seconds)
            if tags_resp.status_code == 200:
                ollama_reachable = True
                body = tags_resp.json()
                models_list = body.get("models") if isinstance(body.get("models"), list) else []
            else:
                error_reason = f"Ollama /api/tags returned HTTP {tags_resp.status_code}"
        except httpx.TimeoutException:
            error_reason = f"Timed out probing Ollama at {resolved_url} ({timeout_seconds}s)"
        except httpx.ConnectError:
            error_reason = f"Ollama daemon unreachable at {resolved_url}"
        except Exception as exc:
            error_reason = f"Ollama probe error ({type(exc).__name__})"

        if ollama_reachable:
            try:
                ver_resp = await client.get(f"{resolved_url}/api/version", timeout=timeout_seconds)
                if ver_resp.status_code == 200:
                    ver_json = ver_resp.json()
                    if isinstance(ver_json, dict) and ver_json.get("version"):
                        runtime_version = str(ver_json["version"])
            except Exception:
                runtime_version = None
    finally:
        if owns_client:
            await client.aclose()

    payload = _build_health_payload(
        base_url=resolved_url,
        configured_model=resolved_model,
        ollama_reachable=ollama_reachable,
        runtime_version=runtime_version,
        models_list=models_list,
        error_reason=error_reason,
    )
    payload["cached"] = False

    if http_client is None:
        with _health_lock:
            _cached_health = dict(payload)
            _cached_monotonic = time.monotonic()

    return payload


def check_slm_health_sync(
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    force_refresh: bool = False,
    cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
) -> Dict[str, Any]:
    """Synchronous metadata probe for CLI scripts and offline evaluation runners."""
    global _cached_health, _cached_monotonic
    resolved_url, resolved_model = _resolve_target(base_url, model)

    if not force_refresh:
        with _health_lock:
            if (
                _cached_health is not None
                and _cached_health.get("base_url") == resolved_url
                and _cached_health.get("configured_model") == resolved_model
                and (time.monotonic() - _cached_monotonic) < cache_ttl_seconds
            ):
                snap = dict(_cached_health)
                snap["cached"] = True
                return snap

    ollama_reachable = False
    runtime_version: Optional[str] = None
    models_list: Optional[list[Dict[str, Any]]] = None
    error_reason: Optional[str] = None

    with httpx.Client(timeout=timeout_seconds) as client:
        try:
            tags_resp = client.get(f"{resolved_url}/api/tags")
            if tags_resp.status_code == 200:
                ollama_reachable = True
                body = tags_resp.json()
                models_list = body.get("models") if isinstance(body.get("models"), list) else []
            else:
                error_reason = f"Ollama /api/tags returned HTTP {tags_resp.status_code}"
        except httpx.TimeoutException:
            error_reason = f"Timed out probing Ollama at {resolved_url} ({timeout_seconds}s)"
        except httpx.ConnectError:
            error_reason = f"Ollama daemon unreachable at {resolved_url}"
        except Exception as exc:
            error_reason = f"Ollama probe error ({type(exc).__name__})"

        if ollama_reachable:
            try:
                ver_resp = client.get(f"{resolved_url}/api/version")
                if ver_resp.status_code == 200:
                    ver_json = ver_resp.json()
                    if isinstance(ver_json, dict) and ver_json.get("version"):
                        runtime_version = str(ver_json["version"])
            except Exception:
                runtime_version = None

    payload = _build_health_payload(
        base_url=resolved_url,
        configured_model=resolved_model,
        ollama_reachable=ollama_reachable,
        runtime_version=runtime_version,
        models_list=models_list,
        error_reason=error_reason,
    )
    payload["cached"] = False
    with _health_lock:
        _cached_health = dict(payload)
        _cached_monotonic = time.monotonic()
    return payload
