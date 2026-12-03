"""Automated tests verifying B4 monitoring, alert contracts, coverage panels, and provenance separation."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
import yaml

from api.main import app
from src.monitoring.prometheus_metrics import (
    ALLOWED_ERROR_TYPES,
    DECISION_FALLBACK_ASSESSMENTS_TOTAL,
    DECISION_INCOMPLETE_DATA_ASSESSMENTS_TOTAL,
    record_fallback_assessment,
    record_incomplete_data_assessment,
)
from src.monitoring.slm_drift import compute_slm_usage_drift_snapshot

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAFANA_DASHBOARD_PATH = PROJECT_ROOT / "monitoring" / "grafana" / "dashboards" / "cyclone_mlops.json"
ALERTS_PATH = PROJECT_ROOT / "monitoring" / "prometheus" / "alerts.yml"
ALERTS_TEST_PATH = PROJECT_ROOT / "monitoring" / "prometheus" / "alerts.test.yml"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_b2b3r_geographic_coverage_and_preinitialized_error_metrics(client: TestClient):
    """Verify B2B3R coverage gauges and bounded error series are exposed cleanly on /metrics."""
    metrics_text = client.get("/metrics").text

    assert "cyclone_geo_coverage_total_units 1879.0" in metrics_text
    assert "cyclone_geo_coverage_assigned_units 622.0" in metrics_text
    assert "cyclone_geo_coverage_unassigned_units 1257.0" in metrics_text
    assert "cyclone_geo_coverage_percentage 33.1027" in metrics_text
    assert (
        'cyclone_geo_coverage_units_by_status{assignment_status="ASSIGNED",district="Dakshina Kannada"} 369.0'
        in metrics_text
    )
    assert (
        'cyclone_geo_coverage_units_by_status{assignment_status="ASSIGNED",district="Udupi"} 253.0'
        in metrics_text
    )
    assert (
        'cyclone_geo_coverage_units_by_status{assignment_status="UNASSIGNED_OUT_OF_STUDY_AREA",district="Uttara Kannada"} 1257.0'
        in metrics_text
    )

    for err_type in sorted(ALLOWED_ERROR_TYPES):
        assert f'cyclone_model_inference_errors_total{{error_type="{err_type}"}}' in metrics_text

    before_fb = DECISION_FALLBACK_ASSESSMENTS_TOTAL.labels(reason="out_of_study_area")._value.get()
    before_inc = DECISION_INCOMPLETE_DATA_ASSESSMENTS_TOTAL.labels(stage="advisory_evaluation")._value.get()
    record_fallback_assessment("out_of_study_area")
    record_incomplete_data_assessment("advisory_evaluation", count=2)
    assert DECISION_FALLBACK_ASSESSMENTS_TOTAL.labels(reason="out_of_study_area")._value.get() == before_fb + 1
    assert DECISION_INCOMPLETE_DATA_ASSESSMENTS_TOTAL.labels(stage="advisory_evaluation")._value.get() == before_inc + 2


def test_grafana_dashboard_panel_layout_and_b2b3r_coverage_panels():
    """Verify updated Grafana dashboard has unique IDs, non-overlapping layout, and B2B3R panels."""
    dash = json.loads(GRAFANA_DASHBOARD_PATH.read_text(encoding="utf-8"))
    panels = dash["panels"]

    rows = [p for p in panels if p.get("type") == "row"]
    non_rows = [p for p in panels if p.get("type") != "row"]
    assert len(rows) == 7
    assert len(non_rows) == 26
    assert len(panels) == 33

    ids = [p["id"] for p in panels]
    assert len(ids) == len(set(ids)), "Duplicate panel IDs found in cyclone_mlops.json"

    geo_titles = {p["id"]: p["title"] for p in non_rows if p["id"] in {17, 18, 19}}
    assert set(geo_titles.keys()) == {17, 18, 19}
    assert "Coverage" in geo_titles[17]
    assert "Fallback" in geo_titles[19]

    # Verify non-overlapping grid boxes among sibling panels sharing y ranges
    boxes = []
    for p in non_rows:
        g = p["gridPos"]
        boxes.append((p["id"], g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]))
    for i, (id_a, x1a, y1a, x2a, y2a) in enumerate(boxes):
        for id_b, x1b, y1b, x2b, y2b in boxes[i + 1:]:  # noqa: E203
            overlap_x = max(x1a, x1b) < min(x2a, x2b)
            overlap_y = max(y1a, y1b) < min(y2a, y2b)
            assert not (overlap_x and overlap_y), f"Panels {id_a} and {id_b} overlap in gridPos"


def test_prometheus_alert_rules_and_unit_test_contract():
    """Verify all Prometheus alerts (live + isolated synthetic) and their unit test fixtures."""
    alerts_doc = yaml.safe_load(ALERTS_PATH.read_text(encoding="utf-8"))
    rules = [r for grp in alerts_doc["groups"] for r in grp["rules"]]
    alert_names = {r["alert"] for r in rules}
    assert alert_names == {
        "HighApiErrorRate",
        "ModelInferenceErrorsDetected",
        "HighInferenceLatencyP95",
        "SurrogateModelUnloaded",
        "SLMHighFallbackRate",
        "SyntheticDriftExperimentDriftDetected",
        "SyntheticDriftExperimentDataQualityDegraded",
        "SyntheticDriftExperimentRepeatedFailures",
    }

    unit_doc = yaml.safe_load(ALERTS_TEST_PATH.read_text(encoding="utf-8"))
    tested_alerts = set()
    for case in unit_doc["tests"]:
        checks = case.get("alert_rule_test", [])
        # Each tested alert should validate both non-empty firing and empty recovery states
        by_alert = {}
        for chk in checks:
            by_alert.setdefault(chk["alertname"], []).append(len(chk.get("exp_alerts", [])))
        for name, counts in by_alert.items():
            tested_alerts.add(name)
            assert any(c > 0 for c in counts), f"Alert test for {name} lacks firing case"
            assert any(c == 0 for c in counts), f"Alert test for {name} lacks recovery/guard case"

    assert tested_alerts == alert_names


def test_mlops_summary_provenance_and_slm_drift_sample_guard(client: TestClient):
    """Verify explicit provenance tags and refusal to fabricate live drift or SLM usage drift."""
    resp = client.get("/api/mlops/summary")
    assert resp.status_code == 200
    body = resp.json()

    assert body["api_health"]["provenance"] == "LIVE"
    assert body["live_monitoring"]["provenance"] == "LIVE"
    assert body["champion"]["provenance"] == "REGISTRY"
    assert body["baseline_reference"]["provenance"] == "BASELINE_REFERENCE"
    assert body["synthetic_drift_simulation"]["provenance"] == "SYNTHETIC"

    unavail = body["unavailable_capabilities"]
    assert unavail["provenance"] == "UNAVAILABLE"
    for cap in ("live_feature_drift", "live_prediction_drift", "ground_truth_label_feedback"):
        assert unavail[cap]["available"] is False
        assert unavail[cap]["status"] == "UNAVAILABLE_NOT_IMPLEMENTED"

    # Low-sample guard on bounded SLM usage drift (must never fire on < 20 samples)
    low_sample_drift = compute_slm_usage_drift_snapshot(
        telemetry_snapshot={
            "assistant_requests": {"total": 3, "fallback_rate": 0.0},
            "slm_inference": {"requests_total": 3, "failed_count": 0},
            "parsing_and_routing": {"json_valid_rate": 1.0},
            "runtime_state": {},
        }
    )
    assert low_sample_drift["provenance"] == "LIVE"
    indrift = low_sample_drift["signal_separation"]["input_distribution_drift"]
    assert indrift["status"] == "INSUFFICIENT_LIVE_SAMPLES"
    assert indrift["drift_detected"] is False
