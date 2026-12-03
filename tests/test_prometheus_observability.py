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

from pathlib import Path
import json
import logging
import re
import subprocess
import sys
import time
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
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
    SYNTHETIC_DATA_QUALITY_DEGRADED,
    SYNTHETIC_DATASET_DRIFT_DETECTED,
    SYNTHETIC_DRIFT_DETECTED,
    SYNTHETIC_DRIFT_EXPERIMENT_FAILURES_TOTAL,
    SYNTHETIC_DRIFT_EXPERIMENT_RUNS_TOTAL,
    SYNTHETIC_DRIFT_PROVENANCE,
    SYNTHETIC_DRIFT_REPORT_LOADED,
    SYNTHETIC_DRIFT_REPORT_REFRESH_ERRORS_TOTAL,
    SYNTHETIC_DRIFT_SHARE_RATIO,
    SYNTHETIC_DRIFTED_FEATURES,
    SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
    get_normalized_endpoint,
    get_prometheus_snapshot,
    record_http_request,
    record_inference_error,
    record_inference_success,
    record_synthetic_drift_experiment_failure,
    record_synthetic_drift_experiment_success,
    refresh_synthetic_drift_gauges_from_reports,
    sanitize_agreement_status,
    sanitize_drift_refresh_error_reason,
    sanitize_drift_scenario,
    sanitize_error_type,
    sanitize_experiment_evaluation_status,
    sanitize_experiment_failure_reason,
    sanitize_method,
    sanitize_tier,
    set_model_status,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMETHEUS_CONFIG_PATH = PROJECT_ROOT / "monitoring/prometheus/prometheus.yml"
PROMETHEUS_ALERTS_PATH = PROJECT_ROOT / "monitoring/prometheus/alerts.yml"
COMPOSE_CONFIG_PATH = PROJECT_ROOT / "docker-compose.yml"
GRAFANA_DASHBOARD_PATH = PROJECT_ROOT / "monitoring/grafana/dashboards/cyclone_mlops.json"
GRAFANA_DS_PROVISIONING_PATH = PROJECT_ROOT / "monitoring/grafana/provisioning/datasources/datasource.yml"
GRAFANA_DB_PROVISIONING_PATH = PROJECT_ROOT / "monitoring/grafana/provisioning/dashboards/dashboard.yml"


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


def test_import_does_not_load_synthetic_drift_reports():
    """Importing prometheus_metrics must not perform report file I/O or populate synthetic drift gauges."""
    code = (
        "import json\n"
        "from prometheus_client import REGISTRY\n"
        "import src.monitoring.prometheus_metrics as pm\n"
        "samples = [\n"
        "    s.labels for f in REGISTRY.collect() for s in f.samples\n"
        "    if s.name in ('cyclone_synthetic_drift_share_ratio', 'cyclone_synthetic_dataset_drift_detected')\n"
        "]\n"
        "print(json.dumps({\n"
        "    'loaded': pm.SYNTHETIC_DRIFT_REPORT_LOADED._value.get(),\n"
        "    'samples': samples,\n"
        "    'live_registered': 'cyclone_dataset_drift_detected' in REGISTRY._names_to_collectors,\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    state = json.loads(proc.stdout.strip())
    assert state["loaded"] == 0.0
    assert state["samples"] == []
    assert state["live_registered"] is False


def test_synthetic_failure_and_run_counters_preinitialized_for_promql_increase():
    """Verify bounded scenario x reason/status series start at 0.0 so mixed 3-failure alerts count accurately."""
    code = (
        "import json\n"
        "from prometheus_client import REGISTRY\n"
        "import src.monitoring.prometheus_metrics as pm\n"
        "def _collect_counter_samples(metric_prefix):\n"
        "    out = []\n"
        "    for f in REGISTRY.collect():\n"
        "        for s in f.samples:\n"
        "            if s.name == f'{metric_prefix}_total':\n"
        "                out.append((dict(s.labels), float(s.value)))\n"
        "    return out\n"
        "fail_before = _collect_counter_samples('cyclone_synthetic_drift_experiment_failures')\n"
        "run_before = _collect_counter_samples('cyclone_synthetic_drift_experiment_runs')\n"
        "before_sum = sum(v for _, v in fail_before)\n"
        "pm.record_synthetic_drift_experiment_failure('baseline_no_drift', reason='dependency_unavailable')\n"
        "pm.record_synthetic_drift_experiment_failure('sudden_covariate_drift', reason='storage_error')\n"
        "pm.record_synthetic_drift_experiment_failure('gradual_covariate_drift', reason='unexpected_error')\n"
        "fail_after = _collect_counter_samples('cyclone_synthetic_drift_experiment_failures')\n"
        "after_sum = sum(v for _, v in fail_after)\n"
        "print(json.dumps({\n"
        "    'fail_series_count': len(fail_before),\n"
        "    'run_series_count': len(run_before),\n"
        "    'fail_all_zero_on_import': all(v == 0.0 for _, v in fail_before),\n"
        "    'run_all_zero_on_import': all(v == 0.0 for _, v in run_before),\n"
        "    'fail_provenances': sorted(set(l['provenance'] for l, _ in fail_before)),\n"
        "    'before_sum': before_sum,\n"
        "    'after_sum': after_sum,\n"
        "    'exact_three_series_delta': after_sum - before_sum,\n"
        "    'gauge_samples': [\n"
        "        s.name for f in REGISTRY.collect() for s in f.samples\n"
        "        if s.name in ('cyclone_synthetic_drift_detected', 'cyclone_synthetic_drifted_features', 'cyclone_synthetic_data_quality_degraded')\n"
        "    ],\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    state = json.loads(proc.stdout.strip())
    assert state["fail_series_count"] == 6 * 5
    assert state["run_series_count"] == 6 * 3
    assert state["fail_all_zero_on_import"] is True
    assert state["run_all_zero_on_import"] is True
    assert state["fail_provenances"] == ["synthetic_induced"]
    assert state["before_sum"] == 0.0
    assert state["after_sum"] == 3.0
    assert state["exact_three_series_delta"] == 3.0
    assert state["gauge_samples"] == []


def test_synthetic_drift_metric_registration_and_no_duplicates():
    """Synthetic drift collectors are registered cleanly without duplicates or fake live drift metrics."""
    collectors = REGISTRY._names_to_collectors
    expected = {
        "cyclone_synthetic_drift_share_ratio",
        "cyclone_synthetic_dataset_drift_detected",
        "cyclone_synthetic_drift_report_loaded",
        "cyclone_synthetic_drift_report_refresh_errors_total",
        "cyclone_synthetic_drift_experiment_runs_total",
        "cyclone_synthetic_drift_experiment_failures_total",
        "cyclone_synthetic_drift_detected",
        "cyclone_synthetic_drifted_features",
        "cyclone_synthetic_data_quality_degraded",
    }
    for name in expected:
        assert name in collectors

    # Live production drift is not implemented yet; synthetic reports must not register a live drift collector.
    assert "cyclone_dataset_drift_detected" not in collectors
    assert "cyclone_drift_share_ratio" not in collectors

    family_names = [f.name for f in REGISTRY.collect()]
    assert len(family_names) == len(set(family_names))


def test_synthetic_drift_scenario_and_error_sanitization():
    """Scenario, status, and failure reason labels remain strictly bounded against cardinality explosion."""
    assert sanitize_drift_scenario("sudden_covariate_drift") == "sudden_covariate_drift"
    assert sanitize_drift_scenario("BASELine_No_Drift") == "baseline_no_drift"
    assert sanitize_drift_scenario("exp_synth_0123456789abcdef") == "other"
    assert sanitize_drift_scenario("Panjikal_village_name") == "other"
    assert sanitize_drift_scenario("dist_coast_km") == "other"
    assert sanitize_drift_scenario(None) == "other"

    assert sanitize_drift_refresh_error_reason("file_not_found") == "file_not_found"
    assert sanitize_drift_refresh_error_reason("unknown_error_xyz") == "other"

    assert sanitize_experiment_evaluation_status("evaluated") == "EVALUATED"
    assert sanitize_experiment_evaluation_status("insufficient_samples") == "INSUFFICIENT_SAMPLES"
    assert sanitize_experiment_evaluation_status("exp_synth_999") == "other"

    assert sanitize_experiment_failure_reason("dependency_unavailable") == "dependency_unavailable"
    assert sanitize_experiment_failure_reason("/home/secret/path") == "other"


def test_synthetic_experiment_prometheus_lifecycle_and_failure_isolation():
    """Controlled Stage B recording updates synthetic_induced gauges accurately and clears stale gauges on failure."""
    before_no_drift = SYNTHETIC_DRIFT_EXPERIMENT_RUNS_TOTAL.labels(
        scenario="baseline_no_drift",
        provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
        evaluation_status="EVALUATED",
    )._value.get()
    before_drift = SYNTHETIC_DRIFT_EXPERIMENT_RUNS_TOTAL.labels(
        scenario="sudden_covariate_drift",
        provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
        evaluation_status="EVALUATED",
    )._value.get()
    before_missing = SYNTHETIC_DRIFT_EXPERIMENT_RUNS_TOTAL.labels(
        scenario="missingness_data_quality_degradation",
        provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
        evaluation_status="EVALUATED",
    )._value.get()
    before_fail = SYNTHETIC_DRIFT_EXPERIMENT_FAILURES_TOTAL.labels(
        scenario="sudden_covariate_drift",
        provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
        reason="dependency_unavailable",
    )._value.get()

    record_synthetic_drift_experiment_success(
        {
            "scenario_name": "baseline_no_drift",
            "evaluation_status": "EVALUATED",
            "dataset_drift_detected": False,
            "drift_share": 0.0,
            "drifted_feature_count": 0,
            "data_quality_degradation_detected": False,
        }
    )
    assert (
        SYNTHETIC_DRIFT_EXPERIMENT_RUNS_TOTAL.labels(
            scenario="baseline_no_drift",
            provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
            evaluation_status="EVALUATED",
        )._value.get()
        == before_no_drift + 1
    )
    assert (
        SYNTHETIC_DRIFT_DETECTED.labels(
            scenario="baseline_no_drift", provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE
        )._value.get()
        == 0.0
    )
    assert (
        SYNTHETIC_DATA_QUALITY_DEGRADED.labels(
            scenario="baseline_no_drift", provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE
        )._value.get()
        == 0.0
    )

    record_synthetic_drift_experiment_success(
        {
            "scenario_name": "missingness_data_quality_degradation",
            "evaluation_status": "EVALUATED",
            "dataset_drift_detected": False,
            "drift_share": 0.0385,
            "drifted_feature_count": 1,
            "data_quality_degradation_detected": True,
        }
    )
    assert (
        SYNTHETIC_DRIFT_EXPERIMENT_RUNS_TOTAL.labels(
            scenario="missingness_data_quality_degradation",
            provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
            evaluation_status="EVALUATED",
        )._value.get()
        == before_missing + 1
    )
    assert (
        SYNTHETIC_DRIFT_DETECTED.labels(
            scenario="missingness_data_quality_degradation", provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE
        )._value.get()
        == 0.0
    )
    assert (
        SYNTHETIC_DATA_QUALITY_DEGRADED.labels(
            scenario="missingness_data_quality_degradation", provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE
        )._value.get()
        == 1.0
    )

    record_synthetic_drift_experiment_success(
        {
            "scenario_name": "sudden_covariate_drift",
            "evaluation_status": "EVALUATED",
            "dataset_drift_detected": True,
            "drift_share": 0.4615,
            "drifted_feature_count": 12,
            "data_quality_degradation_detected": False,
        }
    )
    assert (
        SYNTHETIC_DRIFT_EXPERIMENT_RUNS_TOTAL.labels(
            scenario="sudden_covariate_drift",
            provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
            evaluation_status="EVALUATED",
        )._value.get()
        == before_drift + 1
    )
    assert (
        SYNTHETIC_DRIFT_DETECTED.labels(
            scenario="sudden_covariate_drift", provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE
        )._value.get()
        == 1.0
    )
    assert (
        SYNTHETIC_DRIFTED_FEATURES.labels(
            scenario="sudden_covariate_drift", provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE
        )._value.get()
        == 12.0
    )

    # Now simulate failure for sudden_covariate_drift: stale gauges must be removed so no fake drift remains
    record_synthetic_drift_experiment_failure("sudden_covariate_drift", reason="dependency_unavailable")
    assert (
        SYNTHETIC_DRIFT_EXPERIMENT_FAILURES_TOTAL.labels(
            scenario="sudden_covariate_drift",
            provenance=SYNTHETIC_INDUCED_DRIFT_PROVENANCE,
            reason="dependency_unavailable",
        )._value.get()
        == before_fail + 1
    )
    stale_samples = [
        (f.name, s.labels)
        for f in REGISTRY.collect()
        for s in f.samples
        if f.name in (
            "cyclone_synthetic_drift_detected",
            "cyclone_synthetic_drift_share_ratio",
            "cyclone_synthetic_drifted_features",
            "cyclone_synthetic_data_quality_degraded",
        )
        and s.labels.get("provenance") == SYNTHETIC_INDUCED_DRIFT_PROVENANCE
        and s.labels.get("scenario") == "sudden_covariate_drift"
    ]
    assert stale_samples == []


def test_explicit_refresh_updates_synthetic_gauges_and_provenance(client: TestClient, tmp_path: Path):
    """Explicit refresh loads synthetic report gauges with explicit synthetic provenance separation."""
    report_file = tmp_path / "drift_simulation_summary.json"
    report_file.write_text(
        json.dumps(
            {
                "experiment_metadata": {"is_synthetic": True},
                "scenarios": [
                    {
                        "scenario_id": "baseline_no_drift",
                        "is_synthetic": True,
                        "drift_summary": {"drift_share": 0.0, "dataset_drift_detected": False},
                    },
                    {
                        "scenario_id": "sudden_covariate_drift",
                        "is_synthetic": True,
                        "drift_summary": {"drift_share": 0.4615, "dataset_drift_detected": True},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    result = refresh_synthetic_drift_gauges_from_reports(report_file)
    assert result["loaded"] is True
    assert result["provenance"] == "SYNTHETIC"
    assert result["status"] == "LOADED"
    assert result["scenarios_updated"] == 2

    assert SYNTHETIC_DRIFT_REPORT_LOADED._value.get() == 1.0
    assert (
        SYNTHETIC_DRIFT_SHARE_RATIO.labels(
            scenario="sudden_covariate_drift",
            provenance=SYNTHETIC_DRIFT_PROVENANCE,
        )._value.get()
        == pytest.approx(0.4615)
    )
    assert (
        SYNTHETIC_DATASET_DRIFT_DETECTED.labels(
            scenario="sudden_covariate_drift",
            provenance=SYNTHETIC_DRIFT_PROVENANCE,
        )._value.get()
        == 1.0
    )

    snap = get_prometheus_snapshot()
    assert snap["synthetic_drift"]["provenance"] == "SYNTHETIC"
    assert snap["synthetic_drift"]["report_loaded"] is True
    assert snap["synthetic_drift"]["scenarios"]["sudden_covariate_drift"]["provenance"] == SYNTHETIC_DRIFT_PROVENANCE
    assert snap["live_drift"]["available"] is False
    assert snap["live_drift"]["status"] == "UNAVAILABLE_NOT_IMPLEMENTED"

    metrics_text = client.get("/metrics").text
    expected_series = (
        'cyclone_synthetic_drift_share_ratio{provenance="synthetic_experiment",'
        'scenario="sudden_covariate_drift"}'
    )
    assert expected_series in metrics_text
    assert "cyclone_dataset_drift_detected{" not in metrics_text


def test_refresh_handles_missing_malformed_and_non_synthetic_reports(tmp_path: Path, caplog):
    """Missing, corrupt, or non-synthetic payloads fail softly with logs and error counters."""
    before_missing = SYNTHETIC_DRIFT_REPORT_REFRESH_ERRORS_TOTAL.labels(reason="file_not_found")._value.get()
    before_json = SYNTHETIC_DRIFT_REPORT_REFRESH_ERRORS_TOTAL.labels(reason="json_decode_error")._value.get()
    before_schema = SYNTHETIC_DRIFT_REPORT_REFRESH_ERRORS_TOTAL.labels(reason="invalid_schema")._value.get()

    try:
        with caplog.at_level(logging.WARNING, logger="prometheus_metrics"):
            missing_res = refresh_synthetic_drift_gauges_from_reports(tmp_path / "does_not_exist.json")
            assert missing_res["loaded"] is False
            assert missing_res["reason"] == "file_not_found"
            assert SYNTHETIC_DRIFT_REPORT_LOADED._value.get() == 0.0

            bad_json = tmp_path / "corrupt.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            json_res = refresh_synthetic_drift_gauges_from_reports(bad_json)
            assert json_res["loaded"] is False
            assert json_res["reason"] == "json_decode_error"

            non_synth = tmp_path / "live_claim.json"
            non_synth.write_text(
                json.dumps(
                    {
                        "experiment_metadata": {"is_synthetic": False},
                        "scenarios": [
                            {
                                "scenario_id": "sudden_covariate_drift",
                                "drift_summary": {"drift_share": 0.8, "dataset_drift_detected": True},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            schema_res = refresh_synthetic_drift_gauges_from_reports(non_synth)
            assert schema_res["loaded"] is False
            assert schema_res["reason"] == "invalid_schema"

        assert SYNTHETIC_DRIFT_REPORT_REFRESH_ERRORS_TOTAL.labels(reason="file_not_found")._value.get() == before_missing + 1
        assert SYNTHETIC_DRIFT_REPORT_REFRESH_ERRORS_TOTAL.labels(reason="json_decode_error")._value.get() == before_json + 1
        assert SYNTHETIC_DRIFT_REPORT_REFRESH_ERRORS_TOTAL.labels(reason="invalid_schema")._value.get() == before_schema + 1
        assert "Synthetic drift gauge refresh failed" in caplog.text
    finally:
        # Restore state cleanly from the repository report if present
        refresh_synthetic_drift_gauges_from_reports()


def test_stage_a_alert_rules_compatible_and_ignore_synthetic_drift():
    """Production alert group ignores synthetic metrics, and synthetic alert group is strictly isolated."""
    assert PROMETHEUS_ALERTS_PATH.is_file()
    with open(PROMETHEUS_ALERTS_PATH, "r", encoding="utf-8") as f:
        alerts_doc = yaml.safe_load(f)

    collectors = set(REGISTRY._names_to_collectors.keys())
    groups_by_name = {grp["name"]: grp["rules"] for grp in alerts_doc["groups"]}
    assert "cyclone_mlops_alerts" in groups_by_name
    assert "cyclone_synthetic_drift_experiment_alerts" in groups_by_name

    prod_rules = groups_by_name["cyclone_mlops_alerts"]
    assert len(prod_rules) == 5
    for rule in prod_rules:
        expr = rule["expr"]
        metric_names = set(re.findall(r"cyclone_[a-z0-9_]+", expr))
        assert metric_names, f"No cyclone_* metric found in rule {rule['alert']}"
        for m in metric_names:
            base = m[:-7] if m.endswith("_bucket") else m
            assert base in collectors or m in collectors, f"Rule {rule['alert']} references unregistered metric {m}"
            assert not m.startswith("cyclone_synthetic_"), (
                f"Active alert rule {rule['alert']} must not trigger on synthetic metric {m}"
            )
            assert m != "cyclone_dataset_drift_detected"

    synth_rules = groups_by_name["cyclone_synthetic_drift_experiment_alerts"]
    assert len(synth_rules) == 3
    for rule in synth_rules:
        assert rule["labels"].get("category") == "synthetic_experiment"
        assert rule["labels"].get("provenance") == "synthetic_induced"
        assert rule["labels"].get("severity") != "critical"
        assert "SYNTHETIC EXPERIMENT" in rule["annotations"]["summary"].upper()
        assert rule.get("for")
        expr = rule["expr"]
        assert 'provenance="synthetic_induced"' in expr
        assert "== 1" in expr or ">= 3" in expr
        metric_names = set(re.findall(r"cyclone_[a-z0-9_]+", expr))
        assert metric_names
        for m in metric_names:
            assert m.startswith("cyclone_synthetic_")
            assert m in collectors


def test_grafana_provisioning_hardened_and_consistent():
    """Grafana provisioning YAML files parse cleanly, enforce read-only immutability, and contain no secrets."""
    assert GRAFANA_DS_PROVISIONING_PATH.is_file()
    assert GRAFANA_DB_PROVISIONING_PATH.is_file()

    ds_doc = yaml.safe_load(GRAFANA_DS_PROVISIONING_PATH.read_text(encoding="utf-8"))
    db_doc = yaml.safe_load(GRAFANA_DB_PROVISIONING_PATH.read_text(encoding="utf-8"))

    assert ds_doc.get("apiVersion") == 1
    datasources = ds_doc.get("datasources", [])
    assert len(datasources) == 1
    prom_ds = datasources[0]
    assert prom_ds["uid"] == "prometheus"
    assert prom_ds["type"] == "prometheus"
    assert prom_ds["url"] == "http://prometheus:9090"
    assert prom_ds["isDefault"] is True
    assert prom_ds["editable"] is False

    assert db_doc.get("apiVersion") == 1
    providers = db_doc.get("providers", [])
    assert len(providers) == 1
    provider = providers[0]
    assert provider["type"] == "file"
    assert provider["disableDeletion"] is True
    assert provider["allowUiUpdates"] is False
    assert provider["options"]["path"] == "/var/lib/grafana/dashboards"

    # Security scan: no weak passwords, tokens, or anonymous auth flags in provisioning files
    for path in (GRAFANA_DS_PROVISIONING_PATH, GRAFANA_DB_PROVISIONING_PATH):
        raw_lower = path.read_text(encoding="utf-8").lower()
        assert "cyclone-admin" not in raw_lower
        assert "securejson" not in raw_lower
        assert "basicauthpassword" not in raw_lower


def test_grafana_dashboard_queries_backed_and_provenance_safe():
    """Grafana dashboard JSON parses cleanly, queries only registered metrics, and isolates synthetic drift."""
    import src.monitoring.slm_telemetry  # noqa: F401

    assert GRAFANA_DASHBOARD_PATH.is_file()
    dash_raw = GRAFANA_DASHBOARD_PATH.read_text(encoding="utf-8")
    dash = json.loads(dash_raw)

    assert dash["uid"] == "cyclone-mlops"
    assert dash["editable"] is False
    assert "cyclone-admin" not in dash_raw.lower()

    ds_doc = yaml.safe_load(GRAFANA_DS_PROVISIONING_PATH.read_text(encoding="utf-8"))
    provisioned_uids = {d["uid"] for d in ds_doc["datasources"]}
    collectors = set(REGISTRY._names_to_collectors.keys())

    # Map each expected metric to its allowed label keys verified from source definitions
    allowed_metric_labels = {
        "cyclone_model_loaded": set(),
        "cyclone_model_info": {"artifact_name", "artifact_version"},
        "cyclone_http_requests_total": {"method", "endpoint", "status_code"},
        "cyclone_http_request_duration_seconds_bucket": {"method", "endpoint", "le"},
        "cyclone_model_inference_duration_seconds_bucket": {"model_version", "le"},
        "cyclone_model_inference_errors_total": {"error_type"},
        "cyclone_model_predictions_tier_total": {"tier"},
        "cyclone_slm_requests_total": {"outcome"},
        "cyclone_slm_inference_duration_seconds_bucket": {"stage", "le"},
        "cyclone_synthetic_drift_report_loaded": set(),
        "cyclone_synthetic_drift_share_ratio": {"scenario", "provenance"},
        "cyclone_synthetic_dataset_drift_detected": {"scenario", "provenance"},
        "cyclone_synthetic_drift_experiment_runs_total": {"scenario", "provenance", "evaluation_status"},
        "cyclone_synthetic_drift_experiment_failures_total": {"scenario", "provenance", "reason"},
        "cyclone_synthetic_drift_detected": {"scenario", "provenance"},
        "cyclone_synthetic_drifted_features": {"scenario", "provenance"},
        "cyclone_synthetic_data_quality_degraded": {"scenario", "provenance"},
        "cyclone_geo_coverage_percentage": set(),
        "cyclone_geo_coverage_units_by_status": {"district", "assignment_status"},
        "cyclone_decision_fallback_assessments_total": {"reason"},
        "cyclone_decision_incomplete_data_assessments_total": {"stage"},
    }

    all_panels = dash.get("panels", [])
    panel_ids = [p["id"] for p in all_panels]
    assert len(panel_ids) == len(set(panel_ids)), "Dashboard panel IDs must be unique"
    row_titles = {p["id"]: p["title"] for p in all_panels if p.get("type") == "row"}
    assert "SYNTHETIC EXPERIMENTS" in row_titles.get(106, "")

    target_panels = [p for p in all_panels if p.get("type") != "row" and p.get("targets")]
    assert len(target_panels) == 25

    offline_synthetic_panel_ids = {13, 14, 15}
    stage_c_synthetic_panel_ids = {20, 21, 22, 23, 24, 25, 26}
    synthetic_panel_ids = offline_synthetic_panel_ids | stage_c_synthetic_panel_ids
    for panel in target_panels:
        title = panel["title"]
        is_synthetic_panel = panel["id"] in synthetic_panel_ids
        if is_synthetic_panel:
            assert "SYNTHETIC" in title.upper() or "OFFLINE" in title.upper()
            assert "NOT live" in panel.get("description", "") or "NOT live" in title or "OFFLINE" in title

        for target in panel["targets"]:
            ds_uid = target["datasource"]["uid"]
            assert ds_uid in provisioned_uids, f"Panel '{title}' uses unknown datasource uid '{ds_uid}'"

            expr = target["expr"]
            metrics = set(re.findall(r"cyclone_[a-z0-9_]+", expr))
            assert metrics or "ALERTS{" in expr, f"Panel '{title}' has unexpected PromQL target: {expr}"

            for m in metrics:
                base = m[:-7] if m.endswith("_bucket") else m
                assert base in collectors or m in collectors, f"Panel '{title}' references unregistered metric {m}"
                assert m not in ("cyclone_dataset_drift_detected", "cyclone_drift_share_ratio"), (
                    f"Panel '{title}' must not query legacy/live drift metric {m}"
                )
                if panel["id"] in offline_synthetic_panel_ids:
                    assert m.startswith("cyclone_synthetic_"), f"Synthetic panel '{title}' mixed live metric {m}"
                    if m != "cyclone_synthetic_drift_report_loaded":
                        assert 'provenance="synthetic_experiment"' in expr
                elif panel["id"] in stage_c_synthetic_panel_ids:
                    assert m.startswith("cyclone_synthetic_"), f"Stage C panel '{title}' mixed live metric {m}"
                    assert 'provenance="synthetic_induced"' in expr
                else:
                    assert not m.startswith("cyclone_synthetic_"), f"Live panel '{title}' mixed synthetic metric {m}"

                # Validate label selectors used in braces for metric `m`
                for sel_block in re.findall(rf"{m}\{{([^}}]*)\}}", expr):
                    used_keys = set(re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=~?", sel_block))
                    assert used_keys <= allowed_metric_labels.get(m, set()), (
                        f"Panel '{title}' uses invalid label(s) {used_keys} for metric {m}"
                    )

    # Confirm explicit unavailable live-drift notice panel and accurate row references
    text_panels = [p for p in dash.get("panels", []) if p.get("type") == "text"]
    assert len(text_panels) == 1
    notice_md = text_panels[0]["options"]["content"]
    assert "UNAVAILABLE" in notice_md and "Not Yet Implemented" in notice_md
    assert "Row `103`" in notice_md and "Row `106`" in notice_md

    # Confirm Panel 26 cleanly separates drift share ratio (right percentunit axis) from feature/run counts (left short axis)
    panel_26 = next(p for p in all_panels if p["id"] == 26)
    p26_fc = panel_26["fieldConfig"]
    assert p26_fc["defaults"]["unit"] == "short"
    assert p26_fc["defaults"]["custom"]["axisPlacement"] == "left"
    overrides = p26_fc.get("overrides", [])
    assert len(overrides) == 1
    assert overrides[0]["matcher"] == {"id": "byFrameRefID", "options": "A"}
    override_props = {prop["id"]: prop["value"] for prop in overrides[0]["properties"]}
    assert override_props["unit"] == "percentunit"
    assert override_props["custom.axisPlacement"] == "right"
    assert override_props["min"] == 0 and override_props["max"] == 1


def test_docker_compose_prometheus_and_grafana_hardened():
    """Verify Compose pins monitoring images, binds loopback, mounts alerts/provisioning :ro, and locks Grafana auth."""
    compose_raw = COMPOSE_CONFIG_PATH.read_text(encoding="utf-8")
    compose_data = yaml.safe_load(compose_raw)
    services = compose_data["services"]

    # No privileged containers or Docker socket mounts
    assert "docker.sock" not in compose_raw
    for svc_name, svc in services.items():
        assert svc.get("privileged") is not True, f"Service '{svc_name}' must not run privileged"

    # Prometheus hardening
    prom = services["prometheus"]
    assert prom["image"] == "prom/prometheus:v3.16.0"
    assert ":latest" not in prom["image"]
    assert any("127.0.0.1" in p for p in prom["ports"])
    assert "./monitoring/prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro" in prom["volumes"]
    assert "./monitoring/prometheus/alerts.yml:/etc/prometheus/alerts.yml:ro" in prom["volumes"]
    assert "cyclone-net" in prom["networks"]

    # Grafana hardening
    assert "grafana" in services
    graf = services["grafana"]
    assert graf["container_name"] == "cyclone-grafana"
    assert graf["image"] == "grafana/grafana:13.3.1"
    assert ":latest" not in graf["image"]
    assert any("127.0.0.1" in p for p in graf["ports"])
    assert "./monitoring/grafana/provisioning:/etc/grafana/provisioning:ro" in graf["volumes"]
    assert "./monitoring/grafana/dashboards:/var/lib/grafana/dashboards:ro" in graf["volumes"]
    assert "grafana_data:/var/lib/grafana" in graf["volumes"]
    assert "grafana_data" in compose_data["volumes"]
    assert "cyclone-net" in graf["networks"]
    assert set(graf["depends_on"].keys()) == {"api", "prometheus"}

    env_list = graf["environment"]
    assert "GF_AUTH_ANONYMOUS_ENABLED=false" in env_list
    assert "GF_USERS_ALLOW_SIGN_UP=false" in env_list
    assert any("GF_SECURITY_ADMIN_PASSWORD=${GRAFANA_ADMIN_PASSWORD:-}" == item for item in env_list)
    entrypoint_str = "\n".join(graf["entrypoint"])
    assert "GF_SECURITY_ADMIN_PASSWORD" in entrypoint_str
    assert "exec /run.sh" in entrypoint_str


def test_dockerfile_api_selective_reports_and_dockerignore():
    """Verify Dockerfile.api avoids broad 86 MB COPY reports/ and .dockerignore excludes heavy offline outputs."""
    dockerfile_api = (PROJECT_ROOT / "Dockerfile.api").read_text(encoding="utf-8")
    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")

    assert "COPY reports/ /app/reports/" not in dockerfile_api
    expected_copies = (
        "COPY reports/phase3_drift_simulation/drift_simulation_summary.json "
        "/app/reports/phase3_drift_simulation/",
        "COPY reports/phase3_degradation/degradation_experiment_results.json "
        "/app/reports/phase3_degradation/",
        "COPY reports/phase3_retraining/*.json /app/reports/phase3_retraining/",
        "COPY reports/slm_evaluation/ /app/reports/slm_evaluation/",
    )
    for copy_line in expected_copies:
        assert copy_line in dockerfile_api

    for excluded in (
        "reports/phase3_drift_simulation/scenarios/",
        "reports/model_monitoring/",
        "reports/figures/",
        "reports/k_selection_experiments/",
        "reports/acceptance_screenshots/",
    ):
        assert excluded in dockerignore
