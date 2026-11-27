"""Focused tests for structured JSON logging and Request ID middleware."""

import io
import json
import logging
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from api.dependencies import get_model
from api.main import app
from api.middleware.request_id import (
    StructuredJsonFormatter,
    request_id_ctx,
    request_method_ctx,
    request_path_ctx,
)


@pytest.fixture(scope="module")
def client():
    """Create TestClient with initialized FastAPI lifespan."""
    with TestClient(app) as test_client:
        yield test_client


def _capture_json_logs(logger_names):
    """Attach an in-memory JSON stream handler to specified loggers for verification."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(StructuredJsonFormatter())
    attached = []
    for name in logger_names:
        log = logging.getLogger(name)
        log.setLevel(logging.INFO)
        log.addHandler(handler)
        attached.append(log)
    return stream, handler, attached


def _detach_handlers(handler, loggers):
    for log in loggers:
        log.removeHandler(handler)


def test_structured_json_formatter_fields():
    """Verify StructuredJsonFormatter emits valid JSON with required schema fields."""
    formatter = StructuredJsonFormatter()
    record = logging.LogRecord(
        name="api_access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Request completed",
        args=(),
        exc_info=None,
    )
    record.request_id = "req_abc123def456"
    record.method = "POST"
    record.path = "/api/models/predict"
    record.status_code = 200
    record.duration_ms = 12.34

    parsed = json.loads(formatter.format(record))
    assert parsed["timestamp"]
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "api_access"
    assert parsed["message"] == "Request completed"
    assert parsed["request_id"] == "req_abc123def456"
    assert parsed["method"] == "POST"
    assert parsed["path"] == "/api/models/predict"
    assert parsed["status_code"] == 200
    assert parsed["duration_ms"] == 12.34


def test_request_id_propagation_and_structured_logs(client: TestClient):
    """Verify X-Request-ID, X-Process-Time, and structured JSON log correlation."""
    stream, handler, attached = _capture_json_logs(["api_access"])
    try:
        custom_req_id = "sprint1-trace-001"
        resp = client.get(
            "/health?secret_token=do_not_log_me",
            headers={"X-Request-ID": custom_req_id, "Authorization": "Bearer super_secret"},
        )
        assert resp.status_code == 200
        assert resp.headers.get("X-Request-ID") == custom_req_id
        assert "X-Process-Time" in resp.headers

        # Generated request ID when omitted
        resp_auto = client.get("/health")
        assert resp_auto.status_code == 200
        auto_req_id = resp_auto.headers.get("X-Request-ID", "")
        assert auto_req_id.startswith("req_")
        assert "X-Process-Time" in resp_auto.headers
    finally:
        _detach_handlers(handler, attached)

    raw_output = stream.getvalue()
    assert "do_not_log_me" not in raw_output
    assert "super_secret" not in raw_output

    records = [json.loads(line) for line in raw_output.strip().splitlines() if line.strip()]
    custom_finish = [
        r for r in records if r.get("request_id") == custom_req_id and r.get("status_code") == 200
    ]
    assert len(custom_finish) == 1
    entry = custom_finish[0]
    assert entry["logger"] == "api_access"
    assert entry["level"] == "INFO"
    assert entry["method"] == "GET"
    assert entry["path"] == "/health"
    assert isinstance(entry["duration_ms"], float)
    assert entry["timestamp"]

    auto_finish = [
        r for r in records if r.get("request_id") == auto_req_id and r.get("status_code") == 200
    ]
    assert len(auto_finish) == 1

    # ContextVars must not leak across requests
    assert request_id_ctx.get() is None
    assert request_method_ctx.get() is None
    assert request_path_ctx.get() is None


def test_downstream_logger_inherits_request_id_and_omits_payload(client: TestClient):
    """Verify downstream route logs include request_id and omit sensitive input payloads."""
    stream, handler, attached = _capture_json_logs(["api_access", "api_models"])
    failing_model = MagicMock()
    failing_model.predict.side_effect = RuntimeError("sensitive_internal_detail_xyz")

    try:
        app.dependency_overrides[get_model] = lambda: failing_model
        resp = client.post(
            "/api/models/predict",
            json={"area_id": "Tallur"},
            headers={"X-Request-ID": "trace-err-42"},
        )
        assert resp.status_code == 500
    finally:
        app.dependency_overrides.pop(get_model, None)
        _detach_handlers(handler, attached)

    raw_output = stream.getvalue()
    assert "sensitive_internal_detail_xyz" not in raw_output

    records = [json.loads(line) for line in raw_output.strip().splitlines() if line.strip()]
    model_errors = [r for r in records if r.get("logger") == "api_models" and r.get("level") == "ERROR"]
    assert len(model_errors) == 1
    err_log = model_errors[0]
    assert err_log["request_id"] == "trace-err-42"
    assert err_log["method"] == "POST"
    assert err_log["path"] == "/api/models/predict"
    assert err_log["error_type"] == "RuntimeError"
