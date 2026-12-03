"""Lightweight, local, Git-compatible Model Registry for CYCLONE INTEL.

Tracks:
- Model identifier and version
- Model family and purpose
- Artifact paths or Ollama model tags
- Cryptographic SHA256 digests
- Input and output schemas
- Training dataset and source provenance
- Quantitative evaluation metrics
- Runtime requirements (CPU/RAM)
- Model status: candidate, validated, production, retired
- Promotion and rollback audit history
"""

import copy
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger("local_model_registry")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "models" / "model_registry.json"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"

VALID_STATUSES = {"candidate", "validated", "production", "retired"}

# Structured validation outcome taxonomy (B2B4B2)
STATUS_VALID = "VALID"
STATUS_MISSING_ARTIFACT = "MISSING_ARTIFACT"
STATUS_SIZE_MISMATCH = "SIZE_MISMATCH"
STATUS_CHECKSUM_MISMATCH = "CHECKSUM_MISMATCH"
STATUS_MISSING_CHECKSUM = "MISSING_CHECKSUM"
STATUS_MALFORMED_METADATA = "MALFORMED_METADATA"
STATUS_DIGEST_UNVERIFIABLE = "DIGEST_UNVERIFIABLE"

VALID_VALIDATION_STATUSES = {
    STATUS_VALID,
    STATUS_MISSING_ARTIFACT,
    STATUS_SIZE_MISMATCH,
    STATUS_CHECKSUM_MISMATCH,
    STATUS_MISSING_CHECKSUM,
    STATUS_MALFORMED_METADATA,
    STATUS_DIGEST_UNVERIFIABLE,
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_DIGEST_PREFIX_RE = re.compile(r"^[0-9a-f]{12,64}$")


def compute_file_sha256(file_path: Path) -> str:
    """Compute standard SHA256 hex digest for a file on disk."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_artifact_path(artifact_path: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve an artifact path cleanly, interpreting relative paths from ``project_root``."""
    if not isinstance(artifact_path, (str, Path)):
        raise ValueError(f"Artifact path must be str or Path, got {type(artifact_path).__name__}")
    raw = str(artifact_path).strip()
    if not raw:
        raise ValueError("Artifact path cannot be empty")
    path = Path(raw)
    return path if path.is_absolute() else (project_root / path)


def normalize_repo_path(artifact_path: str | Path, project_root: Path = PROJECT_ROOT) -> str:
    """Normalize paths inside ``project_root`` to portable repository-relative POSIX strings."""
    resolved = resolve_artifact_path(artifact_path, project_root=project_root)
    if resolved.is_relative_to(project_root):
        return resolved.relative_to(project_root).as_posix()
    return str(resolved)


def _atomic_write_json(target_path: Path, payload: Dict[str, Any]) -> None:
    """Persist JSON payload atomically via same-directory temp file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


class LocalModelRegistry:
    """Manages the local JSON-backed model registry manifest."""

    def __init__(
        self,
        registry_path: Optional[Path] = None,
        ollama_base_url: Optional[str] = None,
    ):
        self.registry_path = registry_path or DEFAULT_REGISTRY_PATH
        self.ollama_base_url = (
            ollama_base_url or os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
        ).rstrip("/")
        if not self.registry_path.exists():
            raise FileNotFoundError(f"Model registry manifest not found at {self.registry_path}")
        self._load()

    def _load(self) -> None:
        """Load and validate structural integrity of the manifest from disk."""
        with open(self.registry_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict) or not isinstance(loaded.get("models"), dict):
            raise ValueError(
                f"Malformed model registry manifest at {self.registry_path}: "
                "expected top-level JSON object with a 'models' mapping."
            )
        self.data = loaded

    def save(self, data: Optional[Dict[str, Any]] = None) -> None:
        """Atomically save manifest to disk without corrupting existing state on failure."""
        target_data = self.data if data is None else data
        staged = copy.deepcopy(target_data)
        staged["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(self.registry_path, staged)
        self.data = staged
        logger.info(f"Model registry manifest saved atomically to {self.registry_path}")

    def resolve_version_artifact_paths(
        self,
        model_id: str,
        version: Optional[str] = None,
    ) -> Dict[str, Path]:
        """Resolve each declared file artifact for a version to its absolute disk Path."""
        details = self.get_model(model_id=model_id, version=version)
        artifact_files = details.get("artifact_files")
        if not isinstance(artifact_files, list) or not artifact_files:
            resolved_v = version or self.data["models"][model_id].get("active_version")
            raise ValueError(f"Model '{model_id}:{resolved_v}' has no declared 'artifact_files'.")

        resolved: Dict[str, Path] = {}
        for af in artifact_files:
            if not isinstance(af, dict) or "path" not in af:
                continue
            full_path = resolve_artifact_path(af["path"])
            resolved[full_path.name] = full_path
        return resolved

    def list_models(self) -> List[Dict[str, Any]]:
        """Return a summary of all registered models."""
        summary = []
        for model_id, model_info in self.data.get("models", {}).items():
            if not isinstance(model_info, dict):
                continue
            active_v = model_info.get("active_version")
            versions = model_info.get("versions", {})
            v_data = versions.get(active_v, {}) if isinstance(versions, dict) else {}
            summary.append({
                "model_identifier": model_id,
                "model_family": model_info.get("model_family"),
                "active_version": active_v,
                "status": v_data.get("status") if isinstance(v_data, dict) else None,
                "total_versions": len(versions) if isinstance(versions, dict) else 0,
                "purpose": model_info.get("purpose"),
            })
        return summary

    def get_model(self, model_id: str, version: Optional[str] = None) -> Dict[str, Any]:
        """Get model details for a specific or active version."""
        models = self.data.get("models", {})
        if model_id not in models:
            raise KeyError(f"Model '{model_id}' not found in registry. Available: {list(models.keys())}")

        m = models[model_id]
        if not isinstance(m, dict):
            raise ValueError(f"Malformed registry entry for model '{model_id}'.")
        target_v = version or m.get("active_version")
        versions = m.get("versions", {})
        if not isinstance(versions, dict) or target_v not in versions:
            avail = list(versions.keys()) if isinstance(versions, dict) else []
            raise KeyError(f"Version '{target_v}' not found for model '{model_id}'. Available: {avail}")

        return versions[target_v]

    def _fetch_ollama_tags(self, timeout: float = 1.5) -> Tuple[Optional[Dict[str, Dict[str, Any]]], Optional[str]]:
        """Query local Ollama `/api/tags` endpoint to obtain authoritative installed model digests."""
        url = f"{self.ollama_base_url}/api/tags"
        try:
            resp = httpx.get(url, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            return None, f"Failed to query Ollama tags at {url}: {exc}"

        if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
            return None, f"Malformed Ollama /api/tags payload from {url}"

        tags: Dict[str, Dict[str, Any]] = {}
        for item in payload["models"]:
            if not isinstance(item, dict):
                continue
            for key in (item.get("name"), item.get("model")):
                if isinstance(key, str) and key.strip():
                    tags[key.strip()] = item
        return tags, None

    def _validate_ollama_artifact_entry(
        self,
        model_id: str,
        version: str,
        af: Dict[str, Any],
        ollama_tags: Optional[Dict[str, Dict[str, Any]]],
        ollama_error: Optional[str],
    ) -> Dict[str, Any]:
        """Validate an Ollama model entry via live digest comparison (tag existence alone is insufficient)."""
        tag = af.get("model_tag")
        if not isinstance(tag, str) or not tag.strip():
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_type": "ollama_model",
                "status": STATUS_MALFORMED_METADATA,
                "error": "Ollama artifact entry has empty or non-string 'model_tag'",
            }
        tag = tag.strip()

        raw_digest = af.get("digest")
        if raw_digest is None or (isinstance(raw_digest, str) and not raw_digest.strip()):
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_type": "ollama_model",
                "tag": tag,
                "status": STATUS_MISSING_CHECKSUM,
                "error": f"Ollama model entry '{tag}' is missing an expected 'digest'",
            }
        if not isinstance(raw_digest, str):
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_type": "ollama_model",
                "tag": tag,
                "status": STATUS_MALFORMED_METADATA,
                "error": f"Ollama 'digest' must be a hex string, got {type(raw_digest).__name__}",
            }

        expected_digest = raw_digest.strip().lower().removeprefix("sha256:")
        if not _HEX_DIGEST_PREFIX_RE.match(expected_digest):
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_type": "ollama_model",
                "tag": tag,
                "status": STATUS_MALFORMED_METADATA,
                "error": f"Invalid Ollama digest format: {raw_digest!r}",
            }

        if ollama_tags is None:
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_type": "ollama_model",
                "tag": tag,
                "expected_digest": expected_digest,
                "status": STATUS_DIGEST_UNVERIFIABLE,
                "error": ollama_error or "Ollama runtime unavailable for digest verification",
            }

        matched = ollama_tags.get(tag)
        if matched is None:
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_type": "ollama_model",
                "tag": tag,
                "expected_digest": expected_digest,
                "status": STATUS_MISSING_ARTIFACT,
                "error": f"Ollama tag '{tag}' is not installed in local Ollama runtime",
            }

        raw_actual = matched.get("digest")
        if not isinstance(raw_actual, str) or not raw_actual.strip():
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_type": "ollama_model",
                "tag": tag,
                "expected_digest": expected_digest,
                "status": STATUS_DIGEST_UNVERIFIABLE,
                "error": f"Ollama runtime returned tag '{tag}' without a verifiable digest",
            }

        actual_digest = raw_actual.strip().lower().removeprefix("sha256:")
        matches = actual_digest == expected_digest or (
            len(expected_digest) >= 12
            and len(actual_digest) == 64
            and actual_digest.startswith(expected_digest)
        )
        if not matches:
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_type": "ollama_model",
                "tag": tag,
                "expected_digest": expected_digest,
                "actual_digest": actual_digest,
                "status": STATUS_CHECKSUM_MISMATCH,
                "error": f"Ollama digest mismatch for '{tag}': expected {expected_digest}, got {actual_digest}",
            }

        expected_size = af.get("size_bytes")
        actual_size = matched.get("size")
        if expected_size is not None:
            if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0:
                return {
                    "model_identifier": model_id,
                    "version": version,
                    "artifact_type": "ollama_model",
                    "tag": tag,
                    "status": STATUS_MALFORMED_METADATA,
                    "error": f"Invalid Ollama 'size_bytes' metadata value: {expected_size!r}",
                }
            if isinstance(actual_size, int) and actual_size != expected_size:
                return {
                    "model_identifier": model_id,
                    "version": version,
                    "artifact_type": "ollama_model",
                    "tag": tag,
                    "expected_size_bytes": expected_size,
                    "actual_size_bytes": actual_size,
                    "digest": actual_digest,
                    "status": STATUS_SIZE_MISMATCH,
                    "error": f"Ollama size mismatch for '{tag}': expected {expected_size} B, got {actual_size} B",
                }

        return {
            "model_identifier": model_id,
            "version": version,
            "artifact_type": "ollama_model",
            "tag": tag,
            "digest": actual_digest,
            "size_bytes": actual_size,
            "status": STATUS_VALID,
            "note": "Verified digest against local Ollama runtime",
        }

    def _validate_file_artifact_entry(
        self,
        model_id: str,
        version: str,
        af: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Validate a single file-based artifact descriptor for existence, checksum, and size."""
        rel_path = af.get("path")
        try:
            full_path = resolve_artifact_path(rel_path)
        except ValueError as exc:
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_path": rel_path,
                "status": STATUS_MALFORMED_METADATA,
                "error": str(exc),
            }

        if not full_path.exists() or not full_path.is_file():
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_path": rel_path,
                "status": STATUS_MISSING_ARTIFACT,
                "error": f"File does not exist at {full_path}",
            }

        expected_sha = af.get("sha256")
        if expected_sha is None or (isinstance(expected_sha, str) and not expected_sha.strip()):
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_path": rel_path,
                "status": STATUS_MISSING_CHECKSUM,
                "error": f"Missing required 'sha256' checksum for artifact '{rel_path}'",
            }
        if not isinstance(expected_sha, str):
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_path": rel_path,
                "status": STATUS_MALFORMED_METADATA,
                "error": "'sha256' must be a 64-char hex string",
            }
        normalized_sha = expected_sha.strip().lower()
        if not _SHA256_RE.match(normalized_sha):
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_path": rel_path,
                "status": STATUS_MALFORMED_METADATA,
                "error": f"Invalid 'sha256' format for '{rel_path}': {expected_sha!r}",
            }

        actual_sha = compute_file_sha256(full_path)
        actual_size = full_path.stat().st_size

        if actual_sha != normalized_sha:
            return {
                "model_identifier": model_id,
                "version": version,
                "artifact_path": rel_path,
                "status": STATUS_CHECKSUM_MISMATCH,
                "expected_sha256": normalized_sha,
                "actual_sha256": actual_sha,
                "error": f"SHA256 mismatch for {rel_path}: expected {normalized_sha}, got {actual_sha}",
            }

        expected_size = af.get("size_bytes")
        if expected_size is not None:
            if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0:
                return {
                    "model_identifier": model_id,
                    "version": version,
                    "artifact_path": rel_path,
                    "status": STATUS_MALFORMED_METADATA,
                    "error": f"Invalid 'size_bytes' metadata value: {expected_size!r}",
                }
            if actual_size != expected_size:
                return {
                    "model_identifier": model_id,
                    "version": version,
                    "artifact_path": rel_path,
                    "status": STATUS_SIZE_MISMATCH,
                    "expected_size_bytes": expected_size,
                    "actual_size_bytes": actual_size,
                    "sha256": actual_sha,
                    "error": f"File size mismatch for {rel_path}: expected {expected_size} B, got {actual_size} B",
                }

        return {
            "model_identifier": model_id,
            "version": version,
            "artifact_path": rel_path,
            "status": STATUS_VALID,
            "sha256": actual_sha,
            "size_bytes": actual_size,
        }

    def _validate_single_artifact_entry(
        self,
        model_id: str,
        version: str,
        af: Any,
        ollama_tags: Optional[Dict[str, Dict[str, Any]]] = None,
        ollama_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate a single artifact descriptor dictionary."""
        if not isinstance(af, dict):
            return {
                "model_identifier": model_id,
                "version": version,
                "status": STATUS_MALFORMED_METADATA,
                "error": f"Artifact entry must be an object, got {type(af).__name__}",
            }

        if "model_tag" in af:
            return self._validate_ollama_artifact_entry(model_id, version, af, ollama_tags, ollama_error)

        return self._validate_file_artifact_entry(model_id, version, af)

    def validate_artifacts(
        self,
        model_id: Optional[str] = None,
        version: Optional[str] = None,
        include_all_versions: bool = False,
        ollama_tags: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Validate artifact presence, file size (when recorded), checksums, and Ollama digests."""
        models_map = self.data.get("models", {})
        target_models = [model_id] if model_id else list(models_map.keys())
        results: List[Dict[str, Any]] = []
        cached_ollama_tags: Optional[Dict[str, Dict[str, Any]]] = ollama_tags
        cached_ollama_error: Optional[str] = None
        ollama_fetched = ollama_tags is not None

        for m_id in target_models:
            if m_id not in models_map:
                if model_id is not None:
                    results.append({
                        "model_identifier": m_id,
                        "version": version,
                        "status": STATUS_MALFORMED_METADATA,
                        "error": f"Model '{m_id}' not found in registry",
                    })
                continue

            m_info = models_map.get(m_id)
            if not isinstance(m_info, dict):
                results.append({
                    "model_identifier": m_id,
                    "version": version,
                    "status": STATUS_MALFORMED_METADATA,
                    "error": f"Registry entry for '{m_id}' is not a mapping",
                })
                continue

            versions = m_info.get("versions")
            if not isinstance(versions, dict):
                results.append({
                    "model_identifier": m_id,
                    "version": version,
                    "status": STATUS_MALFORMED_METADATA,
                    "error": f"Missing or invalid 'versions' mapping for '{m_id}'",
                })
                continue

            if version is not None:
                target_versions = [version]
            elif include_all_versions:
                target_versions = list(versions.keys())
            else:
                target_versions = [m_info.get("active_version")]

            for target_v in target_versions:
                if not target_v or target_v not in versions or not isinstance(versions.get(target_v), dict):
                    results.append({
                        "model_identifier": m_id,
                        "version": target_v,
                        "status": STATUS_MALFORMED_METADATA,
                        "error": f"Version '{target_v}' missing or malformed for '{m_id}'",
                    })
                    continue

                artifact_files = versions[target_v].get("artifact_files")
                if not isinstance(artifact_files, list) or len(artifact_files) == 0:
                    results.append({
                        "model_identifier": m_id,
                        "version": target_v,
                        "status": STATUS_MALFORMED_METADATA,
                        "error": f"Missing or empty 'artifact_files' manifest for '{m_id}:{target_v}'",
                    })
                    continue

                for af in artifact_files:
                    if isinstance(af, dict) and "model_tag" in af and not ollama_fetched:
                        cached_ollama_tags, cached_ollama_error = self._fetch_ollama_tags()
                        ollama_fetched = True
                    results.append(
                        self._validate_single_artifact_entry(
                            m_id,
                            target_v,
                            af,
                            ollama_tags=cached_ollama_tags,
                            ollama_error=cached_ollama_error,
                        )
                    )

        return results

    def register_candidate(
        self,
        model_id: str,
        version: str,
        artifact_files: List[Dict[str, Any]],
        input_schema: Dict[str, Any],
        output_schema: Dict[str, Any],
        evaluation_metrics: Dict[str, Any],
        author: str = "pipeline",
        note: str = "",
        framework: Optional[str] = None,
        provenance: Optional[Dict[str, Any]] = None,
        evaluation_date_utc: Optional[str] = None,
        methodology_note: Optional[str] = None,
        reproducibility: Optional[Dict[str, Any]] = None,
        quality_gate_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Register a new candidate model version without altering active production aliases.

        Ensures that newly registered models receive 'candidate' status and that
        the active production version and champion aliases are preserved.
        """
        staged_data = copy.deepcopy(self.data)
        staged_models = staged_data.setdefault("models", {})
        if model_id not in staged_models:
            raise KeyError(f"Model '{model_id}' not found in registry.")

        m = staged_models[model_id]
        versions = m.setdefault("versions", {})
        if version in versions and versions[version].get("status") == "production":
            raise ValueError(f"Cannot overwrite active production version '{version}' with candidate registration.")

        enriched_artifacts: List[Dict[str, Any]] = []
        for af in artifact_files:
            entry = dict(af)
            rel_path = entry.get("path")
            if rel_path:
                full_path = resolve_artifact_path(rel_path)
                if full_path.exists():
                    if "sha256" not in entry:
                        entry["sha256"] = compute_file_sha256(full_path)
                    if "size_bytes" not in entry:
                        entry["size_bytes"] = full_path.stat().st_size
                entry["path"] = normalize_repo_path(rel_path)
            enriched_artifacts.append(entry)

        normalized_input_schema = dict(input_schema)
        if normalized_input_schema.get("features_reference"):
            normalized_input_schema["features_reference"] = normalize_repo_path(
                normalized_input_schema["features_reference"]
            )

        normalized_provenance = dict(provenance) if provenance is not None else None
        if normalized_provenance is not None:
            for key in ("training_dataset", "source_dataset"):
                if normalized_provenance.get(key):
                    normalized_provenance[key] = normalize_repo_path(normalized_provenance[key])

        now_utc = datetime.now(timezone.utc).isoformat()
        candidate_entry: Dict[str, Any] = {
            "version": version,
            "status": "candidate",
            "artifact_files": enriched_artifacts,
            "input_schema": normalized_input_schema,
            "output_schema": output_schema,
            "evaluation_metrics": evaluation_metrics,
            "registered_at_utc": now_utc,
        }
        if framework is not None:
            candidate_entry["framework"] = framework
        if normalized_provenance is not None:
            candidate_entry["provenance"] = normalized_provenance
        if evaluation_date_utc is not None:
            candidate_entry["evaluation_date_utc"] = evaluation_date_utc
        if methodology_note is not None:
            candidate_entry["methodology_note"] = methodology_note
        if reproducibility is not None:
            candidate_entry["reproducibility"] = reproducibility
        if quality_gate_status is not None:
            candidate_entry["quality_gate_status"] = quality_gate_status

        candidate_entry["history"] = [
            {
                "timestamp": now_utc,
                "action": "registered_candidate",
                "status": "candidate",
                "author": author,
                "note": note,
            }
        ]
        versions[version] = candidate_entry
        self.save(staged_data)
        logger.info(
            f"Registered candidate version '{version}' for model '{model_id}'. "
            f"Active version remains '{m.get('active_version')} [production]'."
        )
        return copy.deepcopy(self.data["models"][model_id]["versions"][version])

    def _validate_target_artifacts_if_present(
        self,
        *,
        model_id: str,
        version: str,
        v_data: Dict[str, Any],
        require_artifacts: bool,
    ) -> None:
        """Validate version artifacts prior to production promotion or rollback."""
        has_artifacts_field = "artifact_files" in v_data
        if not has_artifacts_field and not require_artifacts:
            return
        checks = self.validate_artifacts(model_id=model_id, version=version)
        if not checks:
            raise ValueError(f"Cannot activate '{model_id}:{version}': no artifact files declared.")
        failed = [c for c in checks if c.get("status") != STATUS_VALID]
        if failed:
            raise ValueError(
                f"Cannot activate '{model_id}:{version}': artifact verification failed ({failed})."
            )

    def promote_model(
        self,
        model_id: str,
        version: str,
        target_status: str = "production",
        author: str = "system",
        note: str = "",
        require_artifacts: bool = False,
        action: str = "promoted",
    ) -> Dict[str, Any]:
        """Atomically promote a model version to a new status after verifying artifacts."""
        if target_status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{target_status}'. Must be one of {VALID_STATUSES}")

        staged_data = copy.deepcopy(self.data)
        models = staged_data.get("models", {})
        if model_id not in models:
            raise KeyError(f"Model '{model_id}' not registered.")

        m = models[model_id]
        if version not in m.get("versions", {}):
            raise KeyError(f"Version '{version}' not found for model '{model_id}'.")

        v_data = m["versions"][version]
        old_status = v_data.get("status")
        prev_active = m.get("active_version")

        if target_status == "production":
            if old_status == "retired":
                raise ValueError(f"Cannot promote retired version '{model_id}:{version}' to production.")
            self._validate_target_artifacts_if_present(
                model_id=model_id,
                version=version,
                v_data=v_data,
                require_artifacts=require_artifacts,
            )
            for v_key, v_val in m["versions"].items():
                if v_val.get("status") == "production" and v_key != version:
                    v_val["status"] = "validated"
            m["active_version"] = version

        v_data["status"] = target_status
        history_entry: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "from_status": old_status,
            "status": target_status,
            "author": author,
            "note": note,
        }
        if action == "rollback" and prev_active is not None:
            history_entry["from_version"] = prev_active
            history_entry["to_version"] = version
        v_data.setdefault("history", []).append(history_entry)

        self.save(staged_data)
        logger.info(
            f"Model '{model_id}' version '{version}' transitioned from '{old_status}' to '{target_status}' ({action})."
        )
        return copy.deepcopy(history_entry)

    def rollback_model(
        self,
        model_id: str,
        target_version: str,
        author: str = "system",
        note: str = "",
        require_artifacts: bool = False,
    ) -> Dict[str, Any]:
        """Atomically roll back active production version to a previous validated version."""
        models = self.data.get("models", {})
        if model_id not in models:
            raise KeyError(f"Model '{model_id}' not registered.")
        m = models[model_id]
        versions = m.get("versions", {})
        if target_version not in versions:
            raise KeyError(f"Version '{target_version}' not found for model '{model_id}'.")

        current_active = m.get("active_version")
        if target_version == current_active:
            raise ValueError(f"Version '{target_version}' is already the active production version.")

        target_status = versions[target_version].get("status")
        if target_status not in {"validated", "production"}:
            raise ValueError(
                f"Cannot roll back to '{model_id}:{target_version}' with status '{target_status}'; "
                "target must be 'validated' or 'production'."
            )

        return self.promote_model(
            model_id=model_id,
            version=target_version,
            target_status="production",
            author=author,
            note=f"Rollback to {target_version}. {note}".strip(),
            require_artifacts=require_artifacts,
            action="rollback",
        )
