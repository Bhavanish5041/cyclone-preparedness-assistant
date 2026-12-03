"""Configurable retention policy evaluation and safe allowlisted deletion workflow."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_POLICY_PATH = PROJECT_ROOT / "configs" / "privacy_policy.json"

# Hardcoded immutable roots that retention enforcement must NEVER delete.
_PROTECTED_IMMUTABLE_ROOTS: Tuple[str, ...] = (
    "data",
    "models",
    "src",
    "api",
    "configs",
    "frontend",
    "docs",
    "scripts",
    "tests",
    ".git",
)


@dataclass(frozen=True)
class RetentionCandidate:
    """Single filesystem item evaluated against a retention rule."""

    rule_id: str
    relative_path: str
    age_days: float
    size_bytes: int
    action: str


@dataclass
class RetentionRuleResult:
    """Evaluation/enforcement outcome for one configured retention rule."""

    rule_id: str
    relative_path: str
    classification: str
    exempt: bool
    retention_days: Optional[int]
    status: str
    checked_count: int = 0
    expired_count: int = 0
    deleted_count: int = 0
    reclaimed_bytes: int = 0
    rationale: Optional[str] = None
    items: List[Dict[str, Any]] = field(default_factory=list)


def load_privacy_policy(policy_path: Path = DEFAULT_POLICY_PATH) -> Dict[str, Any]:
    """Load the repository privacy & retention policy configuration."""
    with policy_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Privacy policy at {policy_path} must be a JSON object.")
    return data


def _resolve_retention_days(rule: Dict[str, Any]) -> Optional[int]:
    """Resolve effective retention_days with optional positive integer env override."""
    base_days = rule.get("retention_days")
    env_name = rule.get("env_override")
    if env_name:
        raw_override = os.environ.get(str(env_name), "").strip()
        if raw_override:
            try:
                parsed = int(raw_override)
            except ValueError as exc:
                raise ValueError(f"Invalid integer override for {env_name}: {raw_override!r}") from exc
            if parsed < 0:
                raise ValueError(f"Negative retention override not allowed for {env_name}: {parsed}")
            return parsed
    if base_days is None:
        return None
    return int(base_days)


def _is_protected_relative_path(rel_path: str) -> bool:
    """Return True if rel_path touches any immutable statistical/code/model root."""
    normalized = Path(rel_path).as_posix().lstrip("./")
    if not normalized:
        return True
    top = normalized.split("/", 1)[0]
    return top in _PROTECTED_IMMUTABLE_ROOTS


def _safe_within_root(candidate: Path, root: Path) -> bool:
    """Verify candidate resolves inside root and is not a symlink escaping outside."""
    root_resolved = root.resolve()
    try:
        cand_resolved = candidate.resolve()
    except OSError:
        return False
    return cand_resolved == root_resolved or root_resolved in cand_resolved.parents


def _entry_stats(entry: Path) -> Tuple[float, int]:
    """Return (latest_mtime_epoch, total_size_bytes) for a file or directory tree."""
    if entry.is_file() or entry.is_symlink():
        st = entry.lstat()
        return float(st.st_mtime), int(st.st_size)

    latest_mtime = float(entry.lstat().st_mtime)
    total_size = 0
    for child in entry.rglob("*"):
        if child.is_symlink():
            continue
        try:
            st = child.lstat()
            if child.is_file():
                total_size += int(st.st_size)
            if st.st_mtime > latest_mtime:
                latest_mtime = float(st.st_mtime)
        except OSError:
            continue
    return latest_mtime, total_size


def _iter_rule_entries(target_dir: Path, target_kind: str, exclude_names: Sequence[str]) -> List[Path]:
    """Return candidate paths eligible for age evaluation within target_dir."""
    if not target_dir.exists() or not target_dir.is_dir():
        return []

    excluded = set(exclude_names)
    if target_kind == "directory_or_file":
        items = sorted(target_dir.iterdir(), key=lambda p: p.name)
    else:
        items = sorted((p for p in target_dir.rglob("*") if p.is_file()), key=lambda p: str(p))

    return [p for p in items if p.name not in excluded and not p.name.startswith("README") and not p.is_symlink()]


def enforce_retention_policy(
    *,
    dry_run: bool = True,
    project_root: Path = PROJECT_ROOT,
    policy_path: Path = DEFAULT_POLICY_PATH,
    now_utc: Optional[datetime] = None,
    rule_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Evaluate and optionally purge expired files/runs within allowlisted non-exempt directories."""
    policy = load_privacy_policy(policy_path)
    reference_now = now_utc or datetime.now(timezone.utc)
    if reference_now.tzinfo is None:
        reference_now = reference_now.replace(tzinfo=timezone.utc)
    now_epoch = reference_now.timestamp()

    selected_rules = {r.strip() for r in rule_ids} if rule_ids else None
    results: List[RetentionRuleResult] = []
    total_deleted = 0
    total_expired = 0
    total_reclaimed_bytes = 0

    for rule in policy.get("retention_rules", []):
        rule_id = str(rule["rule_id"])
        if selected_rules is not None and rule_id not in selected_rules:
            continue

        rel_path = str(rule["relative_path"])
        classification = str(rule.get("classification", "UNKNOWN"))
        exempt = bool(rule.get("exempt", False)) or _is_protected_relative_path(rel_path)
        retention_days = _resolve_retention_days(rule)
        rationale = rule.get("rationale")

        if exempt or retention_days is None:
            results.append(
                RetentionRuleResult(
                    rule_id=rule_id,
                    relative_path=rel_path,
                    classification=classification,
                    exempt=True,
                    retention_days=retention_days,
                    status="EXEMPT_IMMUTABLE",
                    rationale=rationale or "Protected immutable data/model path.",
                )
            )
            continue

        target_dir = project_root / rel_path
        if not _safe_within_root(target_dir, project_root) or target_dir.is_symlink():
            results.append(
                RetentionRuleResult(
                    rule_id=rule_id,
                    relative_path=rel_path,
                    classification=classification,
                    exempt=True,
                    retention_days=retention_days,
                    status="BLOCKED_UNSAFE_PATH",
                    rationale="Target path resolves outside project root or is a symlink.",
                )
            )
            continue

        target_kind = str(rule.get("target_kind", "file"))
        exclude_names = list(rule.get("exclude_names", [".gitkeep"]))
        entries = _iter_rule_entries(target_dir, target_kind, exclude_names)

        rule_res = RetentionRuleResult(
            rule_id=rule_id,
            relative_path=rel_path,
            classification=classification,
            exempt=False,
            retention_days=retention_days,
            status="EVALUATED_DRY_RUN" if dry_run else "ENFORCED",
            checked_count=len(entries),
        )

        for entry in entries:
            if not _safe_within_root(entry, target_dir):
                continue
            mtime_epoch, size_bytes = _entry_stats(entry)
            age_days = max(0.0, (now_epoch - mtime_epoch) / 86400.0)
            if age_days <= float(retention_days):
                continue

            action = "WOULD_DELETE" if dry_run else "DELETED"
            if not dry_run:
                if entry.is_dir():
                    shutil.rmtree(entry)
                elif entry.is_file():
                    entry.unlink()
                rule_res.deleted_count += 1
                total_deleted += 1
                rule_res.reclaimed_bytes += size_bytes
                total_reclaimed_bytes += size_bytes

            rule_res.expired_count += 1
            total_expired += 1
            cand = RetentionCandidate(
                rule_id=rule_id,
                relative_path=entry.relative_to(project_root).as_posix(),
                age_days=round(age_days, 2),
                size_bytes=size_bytes,
                action=action,
            )
            rule_res.items.append(asdict(cand))

        results.append(rule_res)

    return {
        "policy_version": policy.get("policy_version", "1.0.0"),
        "evaluated_at_utc": reference_now.isoformat(),
        "dry_run": dry_run,
        "summary": {
            "rules_evaluated": len(results),
            "expired_items": total_expired,
            "deleted_items": total_deleted,
            "reclaimed_bytes": total_reclaimed_bytes,
        },
        "rules": [asdict(item) for item in results],
    }
