"""Tests for Prometheus operational observability and metric exposition.

Verifies:
- Prometheus exposition endpoint (`GET /metrics`) availability and formatting.
- HTTP request count and latency metric collection with bounded cardinality.
- Model inference execution count, latency histogram, and error classification.
- Predicted preparedness-tier distribution metrics.
- Boundary-case detection tracking.
- AHP vs ML tier agreement / discordance metrics.
- Model availability and artifact version reporting.
- Label cardinality protection and endpoint normalization.
- Prometheus configuration and Docker Compose integration validity.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
import pytest
import yaml

from api.dependencies import get_model
from api.main import app
from src.monitoring.prometheus_metrics import (
    ALLOWED_AGREEMENT_STATUSES,
    ALLOWED_ERROR_TYPES,
    ALLOWED_METHODS,
    ALLOWED_TIERS,
    HTTP_REQUESTS_TOTAL,
    MODEL_AHP_DISAGREEMENTS_TOTAL,
    MODEL_BOUNDARY_CASES_TOTAL,
    MODEL_INFERENCE_DURATION_SECONDS,
    MODEL_INFERENCE_ERRORS_TOTAL,
    MODEL_INFERENCE_REQUESTS_TOTAL,
    MODEL_INFO,
    MODEL_LOADED,
    MODEL_PREDICTIONS_TIER_TOTAL,
    get_metrics_response,
    get_normalized_endpoint,
    record_http_request,
    record_inference_error,
    record_inference_success,
    sanitize_agreement_status,
    sanitize_error_type,
    sanitize_method,
    sanitize_tier,
    set_model_status,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMETHEUS_CONFIG_PATH = PROJECT_ROOT / "monitoring/prometheus/prometheus.yml"
COMPOSE_CONFIG_PATH = PROJECT_ROOT / "docker-compose.yml"


@pytest.fixture(scope="module")
def client():
    """Create test client with initialized lifespan."""
    with TestClient(app) as test_client:
        yield test_client


def test_metrics_endpoint_availability(client: TestClient):
    """Verify /metrics returns HTTP 200 with Prometheus exposition content-type."""
    response = client.get("/metrics")
    assert response.status_code == 200
    content_type = response.headers.get("content-type", "")
    assert "text/plain" in content_type
    assert "version=" in content_type

    # Verify standard metric names are present in exposition payload
    text = response.text
    assert "cyclone_http_requests_total" in text
    assert "cyclone_http_request_duration_seconds" in text
    assert "cyclone_model_loaded" in text
    assert "cyclone_model_info" in text


def test_http_request_metrics_recorded(client: TestClient):
    """Verify that hitting API endpoints increments HTTP request metrics."""
    # Hit health endpoint
    health_resp = client.get("/health")
    assert health_resp.status_code == 200

    # Retrieve metrics and verify endpoint tracking
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    text = metrics_resp.text

    assert 'cyclone_http_requests_total{endpoint="/health",method="GET",status_code="200"}' in text
    assert 'cyclone_http_request_duration_seconds_count{endpoint="/health",method="GET"}' in text


def test_model_inference_metrics_success(client: TestClient):
    """Verify that successful inference records count, duration, tier, and agreement."""
    # Call prediction for Panjikal
    resp = client.post(
        "/api/v1/model/predict",
        json={"area_id": "11-29-575-05562-617533"},
    )
    assert resp.status_code == 200
    data = resp.json()
    pred_tier = data["predicted_preparedness_tier"]
    assert pred_tier == "High"

    # Inspect metrics output
    metrics_resp = client.get("/metrics")
    text = metrics_resp.text

    assert 'cyclone_model_inference_requests_total{status="success"}' in text
    assert 'cyclone_model_predictions_tier_total{tier="High"}' in text
    assert "cyclone_model_inference_duration_seconds_count" in text
    assert 'cyclone_model_ahp_disagreements_total{agreement_status="FULL_AGREEMENT"' in text


def test_model_inference_error_metrics(client: TestClient):
    """Verify inference errors increment error metrics with bounded classification."""
    # 1. Test Not Found (404)
    resp_404 = client.post(
        "/api/v1/model/predict",
        json={"area_id": "nonexistent_area_id_999999"},
    )
    assert resp_404.status_code == 404

    # 2. Test Validation Error (422)
    resp_422 = client.post(
        "/api/v1/model/predict",
        json={"features": {"invalid_col": 123.4}},
    )
    assert resp_422.status_code == 422

    # Verify Prometheus output
    metrics_resp = client.get("/metrics")
    text = metrics_resp.text
    assert 'cyclone_model_inference_errors_total{error_type="not_found"}' in text
    assert 'cyclone_model_inference_errors_total{error_type="validation_error"}' in text


def test_model_loaded_and_info_gauges(client: TestClient):
    """Verify model loaded state and model info version gauges."""
    metrics_resp = client.get("/metrics")
    text = metrics_resp.text

    assert "cyclone_model_loaded 1.0" in text
    assert (
        'cyclone_model_info{artifact_name="village-preparedness-classifier",artifact_version="v1.0.0"} 1.0' in text
        or 'cyclone_model_info{artifact_name="village-preparedness-classifier",artifact_version="v0"} 1.0' in text
    )


def test_boundary_case_tracking():
    """Verify boundary case tracking records when boundary conditions occur."""
    initial_metric = MODEL_BOUNDARY_CASES_TOTAL.labels(tier="Medium")._value.get()
    record_inference_success(
        duration_seconds=0.005,
        predicted_tier="Medium",
        is_boundary=True,
        model_version="v0",
    )
    updated_metric = MODEL_BOUNDARY_CASES_TOTAL.labels(tier="Medium")._value.get()
    assert updated_metric == initial_metric + 1


def test_label_cardinality_and_sanitization():
    """Verify strict label cardinality bounds and route parameter masking."""
    # Test method sanitization
    assert sanitize_method("get") == "GET"
    assert sanitize_method("post") == "POST"
    assert sanitize_method("MALICIOUS_METHOD_123") == "OTHER"

    # Test tier sanitization
    assert sanitize_tier("high") == "High"
    assert sanitize_tier("Medium") == "Medium"
    assert sanitize_tier("low") == "Low"
    assert sanitize_tier("RANDOM_TIER") == "unknown"
    assert sanitize_tier(None) == "unknown"

    # Test error type sanitization
    assert sanitize_error_type("validation_error") == "validation_error"
    assert sanitize_error_type("not_found") == "not_found"
    assert sanitize_error_type("INVENTED_ERROR_TYPE") == "other"

    # Test agreement status sanitization
    assert sanitize_agreement_status("full_agreement") == "FULL_AGREEMENT"
    assert sanitize_agreement_status("borderline_disagreement") == "BORDERLINE_DISAGREEMENT"
    assert sanitize_agreement_status("INVALID_STATUS") == "NONE"


def test_endpoint_normalization_masks_dynamic_identifiers():
    """Verify endpoint normalizer replaces dynamic identifiers with route templates."""
    class DummyURL:
        def __init__(self, path):
            self.path = path

    class DummyRequest:
        def __init__(self, path, route_path=None):
            self.url = DummyURL(path)
            self.scope = {}
            if route_path:
                class DummyRoute:
                    def __init__(self, rp):
                        self.path = rp
                self.scope["route"] = DummyRoute(route_path)

    # Static path
    req_health = DummyRequest("/health")
    assert get_normalized_endpoint(req_health) == "/health"

    # Matched parameterized route
    req_unit = DummyRequest("/api/v1/units/608720", route_path="/api/v1/units/{identifier}")
    assert get_normalized_endpoint(req_unit) == "/api/v1/units/{identifier}"

    # Parameterized fallback when route not in scope
    req_unit_fallback = DummyRequest("/api/v1/units/11-29-575-05562-617533")
    assert get_normalized_endpoint(req_unit_fallback) == "/api/v1/units/{identifier}"

    # Unknown path
    req_unknown = DummyRequest("/some/arbitrary/unmatched/url")
    assert get_normalized_endpoint(req_unknown) == "unmatched"


def test_prometheus_configuration_file():
    """Verify Prometheus configuration exists, parses cleanly, and targets API."""
    assert PROMETHEUS_CONFIG_PATH.is_file(), f"Prometheus config missing at {PROMETHEUS_CONFIG_PATH}"
    with open(PROMETHEUS_CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert isinstance(config, dict)
    assert "scrape_configs" in config

    # Find cyclone-assistant-api scrape job
    jobs = {j["job_name"]: j for j in config["scrape_configs"]}
    assert "cyclone-assistant-api" in jobs

    api_job = jobs["cyclone-assistant-api"]
    assert api_job.get("metrics_path") == "/metrics"
    static_configs = api_job.get("static_configs", [])
    assert len(static_configs) > 0
    targets = static_configs[0].get("targets", [])
    assert any("api:8000" in t for t in targets)


def test_docker_compose_prometheus_service_definition():
    """Verify docker-compose.yml defines Prometheus service with persistent volume."""
    assert COMPOSE_CONFIG_PATH.is_file(), f"Compose file missing at {COMPOSE_CONFIG_PATH}"
    with open(COMPOSE_CONFIG_PATH, "r", encoding="utf-8") as f:
        compose_data = yaml.safe_load(f)

    services = compose_data.get("services", {})
    assert "prometheus" in services, "Prometheus service missing from docker-compose.yml"

    prom_service = services["prometheus"]
    assert "prom/prometheus" in prom_service.get("image", "")
    assert "cyclone-prometheus" == prom_service.get("container_name")

    # Verify dependencies and healthcheck
    depends = prom_service.get("depends_on", {})
    assert "api" in depends

    health = prom_service.get("healthcheck", {})
    assert "test" in health

    # Verify persistent volume
    volumes = compose_data.get("volumes", {})
    assert "prometheus_data" in volumes


def test_primary_models_predict_records_success_metrics(client: TestClient):
    """Verify primary /api/models/predict endpoint records success, duration, tier, and AHP agreement metrics."""
    before_success = MODEL_INFERENCE_REQUESTS_TOTAL.labels(status="success")._value.get()
    before_high = MODEL_PREDICTIONS_TIER_TOTAL.labels(tier="High")._value.get()
    before_agree = MODEL_AHP_DISAGREEMENTS_TOTAL.labels(
        agreement_status="FULL_AGREEMENT",
        ahp_tier="High",
        predicted_tier="High",
    )._value.get()

    resp = client.post("/api/models/predict", json={"area_id": "Tallur"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_tier"] == "High"
    assert data["deterministic_ahp_tier"] == "High"

    assert MODEL_INFERENCE_REQUESTS_TOTAL.labels(status="success")._value.get() == before_success + 1
    assert MODEL_PREDICTIONS_TIER_TOTAL.labels(tier="High")._value.get() == before_high + 1
    assert (
        MODEL_AHP_DISAGREEMENTS_TOTAL.labels(
            agreement_status="FULL_AGREEMENT",
            ahp_tier="High",
            predicted_tier="High",
        )._value.get()
        == before_agree + 1
    )

    metrics_text = client.get("/metrics").text
    assert 'cyclone_http_requests_total{endpoint="/models/predict",method="POST",status_code="200"}' in metrics_text
    assert 'cyclone_model_inference_duration_seconds_count{model_version="' in metrics_text
    assert "Tallur" not in metrics_text


def test_primary_models_predict_records_error_metrics(client: TestClient):
    """Verify primary /api/models/predict endpoint classifies and records all error metric types."""
    before_err_total = MODEL_INFERENCE_REQUESTS_TOTAL.labels(status="error")._value.get()
    before_404 = MODEL_INFERENCE_ERRORS_TOTAL.labels(error_type="not_found")._value.get()
    before_422 = MODEL_INFERENCE_ERRORS_TOTAL.labels(error_type="validation_error")._value.get()
    before_503 = MODEL_INFERENCE_ERRORS_TOTAL.labels(error_type="model_unavailable")._value.get()
    before_500 = MODEL_INFERENCE_ERRORS_TOTAL.labels(error_type="runtime_error")._value.get()

    # 1. Not found (404)
    r_404 = client.post("/api/models/predict", json={"area_id": "NonExistentVillage999999"})
    assert r_404.status_code == 404

    # 2. Validation error (422) - missing inputs & incomplete feature dict
    r_422_empty = client.post("/api/models/predict", json={})
    assert r_422_empty.status_code == 422
    r_422_feats = client.post("/api/models/predict", json={"features": {"dist_coast_km": 1.0}})
    assert r_422_feats.status_code == 422

    # 3. Model unavailable (503) and runtime failure (500)
    try:
        app.dependency_overrides[get_model] = lambda: None
        r_503 = client.post("/api/models/predict", json={"area_id": "Tallur"})
        assert r_503.status_code == 503

        failing_model = MagicMock()
        failing_model.predict.side_effect = RuntimeError("simulated inference crash")
        app.dependency_overrides[get_model] = lambda: failing_model
        r_500 = client.post("/api/models/predict", json={"area_id": "Tallur"})
        assert r_500.status_code == 500
    finally:
        app.dependency_overrides.pop(get_model, None)

    assert MODEL_INFERENCE_ERRORS_TOTAL.labels(error_type="not_found")._value.get() == before_404 + 1
    assert MODEL_INFERENCE_ERRORS_TOTAL.labels(error_type="validation_error")._value.get() == before_422 + 2
    assert MODEL_INFERENCE_ERRORS_TOTAL.labels(error_type="model_unavailable")._value.get() == before_503 + 1
    assert MODEL_INFERENCE_ERRORS_TOTAL.labels(error_type="runtime_error")._value.get() == before_500 + 1
    assert MODEL_INFERENCE_REQUESTS_TOTAL.labels(status="error")._value.get() == before_err_total + 5

    metrics_text = client.get("/metrics").text
    assert "NonExistentVillage999999" not in metrics_text


def test_inference_error_counters_initialized_to_zero_and_observable_on_first_error():
    """Verify all supported inference error counters start at 0.0 so a single error yields increase > 0."""
    # Check in-process exposition includes every supported error_type label series
    in_process_text = get_metrics_response().body.decode("utf-8")
    for err_type in ALLOWED_ERROR_TYPES:
        assert f'cyclone_model_inference_errors_total{{error_type="{err_type}"}}' in in_process_text

    # Verify fresh module initialization -> pre-error sample 0.0 -> single error -> sample 1.0 -> delta 1.0 > 0
    script = """
import json
from prometheus_client.parser import text_string_to_metric_families
from src.monitoring.prometheus_metrics import (
    ALLOWED_ERROR_TYPES,
    get_metrics_response,
    record_inference_error,
)

def parse_error_samples(payload: str) -> dict:
    samples = {}
    for family in text_string_to_metric_families(payload):
        if family.name == "cyclone_model_inference_errors":
            for s in family.samples:
                if s.name == "cyclone_model_inference_errors_total":
                    samples[s.labels["error_type"]] = float(s.value)
    return samples

sample_1 = parse_error_samples(get_metrics_response().body.decode("utf-8"))
record_inference_error("not_found")
sample_2 = parse_error_samples(get_metrics_response().body.decode("utf-8"))

print(json.dumps({
    "allowed": sorted(ALLOWED_ERROR_TYPES),
    "sample_1": sample_1,
    "sample_2": sample_2,
}))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip())
    sample_1 = result["sample_1"]
    sample_2 = result["sample_2"]

    for err_type in result["allowed"]:
        assert err_type in sample_1, f"Missing pre-initialized error_type={err_type}"
        assert sample_1[err_type] == 0.0
        assert err_type in sample_2

    assert sample_2["not_found"] == 1.0
    # Prometheus increase([5m]) across two scrapes observes 0.0 -> 1.0 (delta = 1.0 > 0)
    assert (sample_2["not_found"] - sample_1["not_found"]) == 1.0
    assert (sample_2["not_found"] - sample_1["not_found"]) > 0.0
    for err_type in result["allowed"]:
        if err_type != "not_found":
            assert sample_2[err_type] == 0.0
