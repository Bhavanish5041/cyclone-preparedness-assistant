"""Automated tests for B3 privacy controls: log redaction, RBAC, retention, and DSR workflows."""

from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from api.main import app
from api.middleware.request_id import StructuredJsonFormatter
from src.privacy.dsr import process_dsr_request
from src.privacy.log_sanitizer import (
    PrivacySanitizingFilter,
    attach_log_sanitizer,
    sanitize_log_message,
)
from src.privacy.retention import enforce_retention_policy


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def clear_rbac_env(monkeypatch: pytest.MonkeyPatch):
    for key in (
        "MLOPS_ADMIN_TOKEN",
        "PRIVACY_OFFICER_TOKEN",
        "MLOPS_OPERATOR_TOKEN",
        "API_VIEWER_TOKEN",
        "CYCLONE_RBAC_TOKENS",
    ):
        monkeypatch.delenv(key, raising=False)


def test_log_sanitizer_redacts_secrets_queries_and_pii_preserves_geo_ids():
    runtime_log = (
        "[ASSISTANT RUNTIME] MODE=SLM | Query='Contact user@example.com or +91 9876543210 about Udupi' | "
        "Duration=145.2ms"
    )
    cleaned = sanitize_log_message(runtime_log)
    assert "user@example.com" not in cleaned
    assert "9876543210" not in cleaned
    assert "[REDACTED_QUERY len=" in cleaned
    assert "MODE=SLM" in cleaned
    assert "Duration=145.2ms" in cleaned

    secret_log = (
        "Authorization: Bearer top_secret_jwt_12345 X-Privacy-Token=priv_999 "
        "email=officer@gov.in phone=+91-9845012345 mobile=9880011223"
    )
    cleaned_secret = sanitize_log_message(secret_log)
    assert "top_secret_jwt_12345" not in cleaned_secret
    assert "priv_999" not in cleaned_secret
    assert "officer@gov.in" not in cleaned_secret
    assert "9845012345" not in cleaned_secret
    assert "9880011223" not in cleaned_secret
    assert "[REDACTED_TOKEN]" in cleaned_secret
    assert "[REDACTED_EMAIL]" in cleaned_secret
    assert "[REDACTED_PHONE]" in cleaned_secret

    # Geographic coordinates, SHRID2, PC11, and ISO timestamps must remain intact.
    geo_log = "Unit PC11=608691 SHRID=29-575-05556-608691 coords=(13.6214, 74.6912) at 2026-12-02T17:31:00+05:30"
    assert sanitize_log_message(geo_log) == geo_log


def test_structured_formatter_and_filter_redact_logs():
    formatter = StructuredJsonFormatter()
    record = logging.LogRecord(
        name="src.assistant.llm.orchestrator",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="[ASSISTANT RUNTIME] MODE=RULE | Query='secret user query' | Bearer my_secret_token",
        args=(),
        exc_info=None,
    )
    parsed = json.loads(formatter.format(record))
    assert "secret user query" not in parsed["message"]
    assert "my_secret_token" not in parsed["message"]
    assert "[REDACTED_QUERY" in parsed["message"]
    assert "[REDACTED_TOKEN]" in parsed["message"]

    custom_logger = logging.getLogger("test.privacy.filter")
    custom_logger.filters.clear()
    assert attach_log_sanitizer([custom_logger]) == 1
    assert attach_log_sanitizer([custom_logger]) == 0
    assert any(isinstance(f, PrivacySanitizingFilter) for f in custom_logger.filters)
    rec2 = logging.LogRecord(
        name="test.privacy.filter",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="api_key=abc123456 user=alice@example.org",
        args=(),
        exc_info=None,
    )
    assert custom_logger.filters[0].filter(rec2) is True
    assert "abc123456" not in rec2.msg
    assert "alice@example.org" not in rec2.msg


def test_privacy_endpoints_rbac_enforcement(
    client: TestClient, clear_rbac_env, monkeypatch: pytest.MonkeyPatch
):
    # 1. Fail-closed 403 when unconfigured
    for method, url, payload in (
        ("GET", "/api/privacy/inventory", None),
        ("GET", "/api/privacy/retention", None),
        ("POST", "/api/privacy/retention/enforce", {"dry_run": True}),
        ("POST", "/api/privacy/dsr", {"request_type": "access", "subject_scope": "all"}),
    ):
        resp = client.request(method, url, json=payload)
        assert resp.status_code == 403

    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "admin-secret-token")
    monkeypatch.setenv("PRIVACY_OFFICER_TOKEN", "privacy-secret-token")
    monkeypatch.setenv("MLOPS_OPERATOR_TOKEN", "operator-secret-token")
    monkeypatch.setenv("API_VIEWER_TOKEN", "viewer-secret-token")

    # 2. Missing / wrong token -> 401
    assert client.get("/api/privacy/inventory").status_code == 401
    assert (
        client.get(
            "/api/privacy/inventory",
            headers={"Authorization": "Bearer wrong-token"},
        ).status_code
        == 401
    )

    # 3. Role boundary checks -> 403 for insufficient role
    assert (
        client.get(
            "/api/privacy/inventory",
            headers={"Authorization": "Bearer viewer-secret-token"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/privacy/dsr",
            json={"request_type": "deletion", "subject_scope": "chat_session"},
            headers={"X-Admin-Token": "operator-secret-token"},
        ).status_code
        == 403
    )
    # Privacy officer cannot trigger SLM evaluation runs (admin/operator only)
    assert (
        client.post(
            "/api/mlops/slm/evaluations/run",
            json={"preset": "quick_15", "wandb_mode": "disabled"},
            headers={"X-Privacy-Token": "privacy-secret-token"},
        ).status_code
        == 403
    )

    # 4. Authorized access
    r_inv = client.get(
        "/api/privacy/inventory",
        headers={"X-Privacy-Token": "privacy-secret-token"},
    )
    assert r_inv.status_code == 200
    assert len(r_inv.json()["data_categories"]) >= 5

    r_ret = client.get(
        "/api/privacy/retention",
        headers={"Authorization": "Bearer admin-secret-token"},
    )
    assert r_ret.status_code == 200
    assert r_ret.json()["dry_run"] is True

    r_enf = client.post(
        "/api/privacy/retention/enforce",
        json={"dry_run": True, "rule_ids": ["application_logs"]},
        headers={"X-Privacy-Token": "privacy-secret-token"},
    )
    assert r_enf.status_code == 200
    assert r_enf.json()["dry_run"] is True
    assert r_enf.json()["authorized_role"] == "privacy_officer"

    monkeypatch.setenv("CYCLONE_RETENTION_LOGS_DAYS", "-1")
    r_bad_env = client.post(
        "/api/privacy/retention/enforce",
        json={"dry_run": True, "rule_ids": ["application_logs"]},
        headers={"X-Privacy-Token": "privacy-secret-token"},
    )
    assert r_bad_env.status_code == 422
    monkeypatch.delenv("CYCLONE_RETENTION_LOGS_DAYS", raising=False)

    # Operator can trigger SLM evaluation run
    class _FakeMgr:
        def start_evaluation(self, preset, wandb_mode, service=None):
            return {
                "job_id": "slm_job_operator_ok",
                "status": "RUNNING",
                "running": True,
                "preset": preset,
                "wandb_mode": wandb_mode,
                "total_cases": 15,
                "completed_cases": 0,
            }

    with patch("api.routers.slm.get_slm_evaluation_manager", return_value=_FakeMgr()):
        r_slm = client.post(
            "/api/mlops/slm/evaluations/run",
            json={"preset": "quick_15", "wandb_mode": "disabled"},
            headers={"Authorization": "Bearer operator-secret-token"},
        )
        assert r_slm.status_code == 202
        assert r_slm.json()["job_id"] == "slm_job_operator_ok"


def test_retention_policy_dry_run_and_safe_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    now = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=120)).timestamp()
    fresh_ts = (now - timedelta(days=2)).timestamp()

    logs_dir = tmp_path / "logs"
    slm_runs_dir = tmp_path / "reports" / "slm_evaluation" / "runs"
    monitoring_dir = tmp_path / "reports" / "model_monitoring"
    processed_dir = tmp_path / "data" / "processed"
    models_dir = tmp_path / "models"
    for d in (logs_dir, slm_runs_dir, monitoring_dir, processed_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    (logs_dir / ".gitkeep").write_text("", encoding="utf-8")
    old_log = logs_dir / "old_app.log"
    fresh_log = logs_dir / "recent_app.log"
    old_log.write_text("old log content", encoding="utf-8")
    fresh_log.write_text("fresh log content", encoding="utf-8")
    os.utime(logs_dir / ".gitkeep", (old_ts, old_ts))
    os.utime(old_log, (old_ts, old_ts))
    os.utime(fresh_log, (fresh_ts, fresh_ts))

    old_run = slm_runs_dir / "run_old"
    old_run.mkdir()
    old_run_file = old_run / "report.json"
    old_run_file.write_text("{}", encoding="utf-8")
    os.utime(old_run_file, (old_ts, old_ts))
    os.utime(old_run, (old_ts, old_ts))

    immutable_parquet = processed_dir / "master_village_preparedness.parquet"
    immutable_parquet.write_text("protected", encoding="utf-8")
    os.utime(immutable_parquet, (old_ts, old_ts))

    # Even a misconfigured policy attempting to expire data/processed must remain protected.
    custom_policy = tmp_path / "policy.json"
    custom_policy.write_text(
        json.dumps(
            {
                "policy_version": "1.0.0",
                "retention_rules": [
                    {
                        "rule_id": "slm_evaluation_runs",
                        "relative_path": "reports/slm_evaluation/runs",
                        "classification": "OPERATIONAL_GOVERNANCE_ARTIFACTS",
                        "retention_days": 90,
                        "exempt": False,
                        "target_kind": "directory_or_file",
                        "exclude_names": [".gitkeep"],
                    },
                    {
                        "rule_id": "application_logs",
                        "relative_path": "logs",
                        "classification": "OPERATIONAL_LOGS",
                        "retention_days": 30,
                        "env_override": "CYCLONE_RETENTION_LOGS_DAYS",
                        "exempt": False,
                        "target_kind": "file",
                        "exclude_names": [".gitkeep"],
                    },
                    {
                        "rule_id": "attempted_dataset_override",
                        "relative_path": "data/processed",
                        "classification": "PUBLIC_STATISTICAL",
                        "retention_days": 1,
                        "exempt": False,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    dry = enforce_retention_policy(
        dry_run=True,
        project_root=tmp_path,
        policy_path=custom_policy,
        now_utc=now,
    )
    assert dry["summary"]["expired_items"] == 2
    assert dry["summary"]["deleted_items"] == 0
    assert old_log.exists()
    assert old_run.exists()
    assert immutable_parquet.exists()

    enforced = enforce_retention_policy(
        dry_run=False,
        project_root=tmp_path,
        policy_path=custom_policy,
        now_utc=now,
    )
    assert enforced["summary"]["deleted_items"] == 2
    assert not old_log.exists()
    assert not old_run.exists()
    assert fresh_log.exists()
    assert (logs_dir / ".gitkeep").exists()
    assert immutable_parquet.exists()

    dataset_rule = next(
        r for r in enforced["rules"] if r["rule_id"] == "attempted_dataset_override"
    )
    assert dataset_rule["exempt"] is True
    assert dataset_rule["status"] == "EXEMPT_IMMUTABLE"

    # Symlink escape check: symlinked directory pointing outside project_root must be blocked.
    outside_dir = tmp_path.parent / "outside_escape_target"
    outside_dir.mkdir(exist_ok=True)
    escaped_reports = tmp_path / "escaped_logs"
    escaped_reports.symlink_to(outside_dir)
    escape_policy = tmp_path / "escape_policy.json"
    escape_policy.write_text(
        json.dumps(
            {
                "policy_version": "1.0.0",
                "retention_rules": [
                    {
                        "rule_id": "escaped_logs",
                        "relative_path": "escaped_logs",
                        "classification": "OPERATIONAL_LOGS",
                        "retention_days": 1,
                        "exempt": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    escape_res = enforce_retention_policy(
        dry_run=False,
        project_root=tmp_path,
        policy_path=escape_policy,
        now_utc=now,
    )
    assert escape_res["rules"][0]["status"] == "BLOCKED_UNSAFE_PATH"

    monkeypatch.setenv("CYCLONE_RETENTION_LOGS_DAYS", "-5")
    with pytest.raises(ValueError, match="Negative retention override"):
        enforce_retention_policy(
            dry_run=True,
            project_root=tmp_path,
            policy_path=custom_policy,
            now_utc=now,
        )


def test_dsr_workflow_all_scopes_no_pii_collection(
    client: TestClient, clear_rbac_env, monkeypatch: pytest.MonkeyPatch
):
    result = process_dsr_request(
        request_type="deletion",
        subject_scope="all",
        session_reference="req_sensitive_user_token_999",
        unit_identifier="608691",
        execute=False,
    )
    assert result["additional_pii_collected"] is False
    assert result["pseudonymized_reference"].startswith("sha256:")
    assert "req_sensitive_user_token_999" not in json.dumps(result)

    by_scope = {item["scope"]: item for item in result["assessments"]}
    assert by_scope["chat_session"]["personal_data_stored"] is False
    assert by_scope["chat_session"]["status"] == "STATELESS_NO_PERSISTENT_PII"
    assert by_scope["public_statistical_dataset"]["applicable"] is False
    assert by_scope["public_statistical_dataset"]["status"] == "EXEMPT_NON_PERSONAL_DATA"
    assert by_scope["operational_logs"]["personal_data_stored"] is False

    monkeypatch.setenv("PRIVACY_OFFICER_TOKEN", "privacy-officer-token")
    api_resp = client.post(
        "/api/privacy/dsr",
        json={
            "request_type": "access",
            "subject_scope": "public_statistical_dataset",
            "unit_identifier": "608691",
            "execute": False,
        },
        headers={"Authorization": "Bearer privacy-officer-token"},
    )
    assert api_resp.status_code == 200
    body = api_resp.json()
    assert body["authorized_role"] == "privacy_officer"
    assert body["additional_pii_collected"] is False
    assert body["assessments"][0]["status"] == "EXEMPT_NON_PERSONAL_DATA"


def test_release_packaging_includes_privacy_policy_and_candidate_models():
    """Verify Dockerfile.api, .dockerignore, and .gitignore keep assets."""
    project_root = Path(__file__).resolve().parent.parent
    dockerfile_api = (project_root / "Dockerfile.api").read_text(
        encoding="utf-8"
    )
    dockerignore = (project_root / ".dockerignore").read_text(
        encoding="utf-8"
    )
    gitignore = (project_root / ".gitignore").read_text(encoding="utf-8")

    expected_policy_copy = (
        "COPY configs/privacy_policy.json /app/configs/privacy_policy.json"
    )
    assert expected_policy_copy in dockerfile_api
    assert "COPY models/ /app/models/" in dockerfile_api
    assert "configs/privacy_policy.json" not in dockerignore
    assert "configs/" not in dockerignore
    assert "models/candidates/" not in dockerignore

    assert "*.joblib" in gitignore
    assert (
        "!models/candidates/v1.1.0-candidate/logistic_regression_tier.joblib"
        in gitignore
    )
    assert (
        "!models/candidates/v1.1.0-candidate/label_encoder.joblib"
        in gitignore
    )
