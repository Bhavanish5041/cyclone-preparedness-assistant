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

from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("local_model_registry")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "models" / "model_registry.json"

VALID_STATUSES = {"candidate", "validated", "production", "retired"}


def compute_file_sha256(file_path: Path) -> str:
    """Compute standard SHA256 hex digest for a file on disk."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class LocalModelRegistry:
    """Manages the local JSON-backed model registry manifest."""

    def __init__(self, registry_path: Optional[Path] = None):
        self.registry_path = registry_path or DEFAULT_REGISTRY_PATH
        if not self.registry_path.exists():
            raise FileNotFoundError(f"Model registry manifest not found at {self.registry_path}")
        self._load()

    def _load(self) -> None:
        """Load manifest from disk."""
        with open(self.registry_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

    def save(self) -> None:
        """Save manifest back to disk."""
        self.data["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)
        logger.info(f"Model registry manifest saved to {self.registry_path}")

    def list_models(self) -> List[Dict[str, Any]]:
        """Return a summary of all registered models."""
        summary = []
        for model_id, model_info in self.data.get("models", {}).items():
            active_v = model_info.get("active_version")
            v_data = model_info.get("versions", {}).get(active_v, {})
            summary.append({
                "model_identifier": model_id,
                "model_family": model_info.get("model_family"),
                "active_version": active_v,
                "status": v_data.get("status"),
                "total_versions": len(model_info.get("versions", {})),
                "purpose": model_info.get("purpose"),
            })
        return summary

    def get_model(self, model_id: str, version: Optional[str] = None) -> Dict[str, Any]:
        """Get model details for a specific or active version."""
        models = self.data.get("models", {})
        if model_id not in models:
            raise KeyError(f"Model '{model_id}' not found in registry. Available: {list(models.keys())}")

        m = models[model_id]
        target_v = version or m.get("active_version")
        versions = m.get("versions", {})
        if target_v not in versions:
            raise KeyError(f"Version '{target_v}' not found for model '{model_id}'. Available: {list(versions.keys())}")

        return versions[target_v]

    def validate_artifacts(
        self,
        model_id: Optional[str] = None,
        version: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Validate artifact presence and cryptographic SHA256 checksums."""
        target_models = [model_id] if model_id else list(self.data.get("models", {}).keys())
        results = []

        for m_id in target_models:
            m_info = self.data["models"].get(m_id)
            if not m_info:
                continue
            target_v = version or m_info.get("active_version")
            v_info = m_info.get("versions", {}).get(target_v, {})

            artifact_files = v_info.get("artifact_files", [])
            for af in artifact_files:
                # If artifact is an Ollama tag, verify it's not a local file
                if "model_tag" in af:
                    results.append({
                        "model_identifier": m_id,
                        "version": target_v,
                        "artifact_type": "ollama_model",
                        "tag": af.get("model_tag"),
                        "digest": af.get("digest"),
                        "status": "VALID",
                        "note": "Managed by local Ollama runtime",
                    })
                    continue

                rel_path = af.get("path")
                expected_sha = af.get("sha256")
                p = Path(rel_path)
                full_path = p if p.is_absolute() else (PROJECT_ROOT / p)

                if not full_path.exists():
                    results.append({
                        "model_identifier": m_id,
                        "version": target_v,
                        "artifact_path": rel_path,
                        "status": "MISSING",
                        "error": f"File does not exist at {full_path}",
                    })
                    continue

                actual_sha = compute_file_sha256(full_path)
                if expected_sha and actual_sha != expected_sha:
                    results.append({
                        "model_identifier": m_id,
                        "version": target_v,
                        "artifact_path": rel_path,
                        "status": "CHECKSUM_MISMATCH",
                        "expected_sha256": expected_sha,
                        "actual_sha256": actual_sha,
                    })
                else:
                    results.append({
                        "model_identifier": m_id,
                        "version": target_v,
                        "artifact_path": rel_path,
                        "status": "VALID",
                        "sha256": actual_sha,
                        "size_bytes": full_path.stat().st_size,
                    })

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
        models = self.data.setdefault("models", {})
        if model_id not in models:
            raise KeyError(f"Model '{model_id}' not found in registry.")

        m = models[model_id]
        versions = m.setdefault("versions", {})
        if version in versions and versions[version].get("status") == "production":
            raise ValueError(f"Cannot overwrite active production version '{version}' with candidate registration.")

        enriched_artifacts: List[Dict[str, Any]] = []
        for af in artifact_files:
            entry = dict(af)
            rel_path = entry.get("path")
            if rel_path:
                p = Path(rel_path)
                full_path = p if p.is_absolute() else (PROJECT_ROOT / p)
                if full_path.exists():
                    if "sha256" not in entry:
                        entry["sha256"] = compute_file_sha256(full_path)
                    if "size_bytes" not in entry:
                        entry["size_bytes"] = full_path.stat().st_size
                    if p.is_absolute():
                        try:
                            entry["path"] = str(full_path.relative_to(PROJECT_ROOT))
                        except ValueError:
                            pass
            enriched_artifacts.append(entry)

        now_utc = datetime.now(timezone.utc).isoformat()
        candidate_entry: Dict[str, Any] = {
            "version": version,
            "status": "candidate",
            "artifact_files": enriched_artifacts,
            "input_schema": input_schema,
            "output_schema": output_schema,
            "evaluation_metrics": evaluation_metrics,
            "registered_at_utc": now_utc,
        }
        if framework is not None:
            candidate_entry["framework"] = framework
        if provenance is not None:
            candidate_entry["provenance"] = provenance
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
        self.save()
        logger.info(
            f"Registered candidate version '{version}' for model '{model_id}'. "
            f"Active version remains '{m.get('active_version')} [production]'."
        )
        return candidate_entry

    def promote_model(
        self,
        model_id: str,
        version: str,
        target_status: str = "production",
        author: str = "system",
        note: str = "",
    ) -> Dict[str, Any]:
        """Promote a model version to a new status (e.g., candidate -> production)."""
        if target_status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{target_status}'. Must be one of {VALID_STATUSES}")

        models = self.data.get("models", {})
        if model_id not in models:
            raise KeyError(f"Model '{model_id}' not registered.")

        m = models[model_id]
        if version not in m.get("versions", {}):
            raise KeyError(f"Version '{version}' not found for model '{model_id}'.")

        v_data = m["versions"][version]
        old_status = v_data.get("status")

        # If promoting to production, update active_version and demote any existing production versions
        if target_status == "production":
            for v_key, v_val in m["versions"].items():
                if v_val.get("status") == "production" and v_key != version:
                    v_val["status"] = "validated"
            m["active_version"] = version

        v_data["status"] = target_status
        history_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": "promoted",
            "from_status": old_status,
            "status": target_status,
            "author": author,
            "note": note,
        }
        v_data.setdefault("history", []).append(history_entry)

        self.save()
        logger.info(f"Model '{model_id}' version '{version}' promoted from '{old_status}' to '{target_status}'.")
        return history_entry

    def rollback_model(
        self,
        model_id: str,
        target_version: str,
        author: str = "system",
        note: str = "",
    ) -> Dict[str, Any]:
        """Roll back active production version to a previous validated version."""
        return self.promote_model(
            model_id=model_id,
            version=target_version,
            target_status="production",
            author=author,
            note=f"Rollback to {target_version}. {note}".strip(),
        )
