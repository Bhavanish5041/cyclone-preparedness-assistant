"""Regression tests for Workstream B2B3R — Geographic Coverage Remediation.

Covers:
1. Valid assigned units (DK & Udupi) and valid unassigned units (Uttara Kannada).
2. Unit type normalization (VILLAGE, TOWN, UNKNOWN — never silent VILLAGE coercion).
3. Hardened deterministic fallback under missing critical features and unexpected tiers.
4. Geographic coverage calculations across API and Prometheus observability.
5. Prometheus metric label cardinality bounds and absence of drift conflation.
6. End-to-end preservation of baseline decision bands, ranks, and API behavior.
"""

from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.integration.decision_matrix import (
    BAND_UNVERIFIED,
    UNIT_TYPE_UNKNOWN,
    build_priority_explanation,
    build_unit_evaluation,
    compute_priority_bands_and_ranking,
    evaluate_unit_advisories,
    normalize_unit_type,
)
from src.monitoring.prometheus_metrics import (
    ALLOWED_ASSIGNMENT_STATUSES,
    ALLOWED_DISTRICTS,
    ALLOWED_FALLBACK_REASONS,
    ALLOWED_INCOMPLETE_DATA_STAGES,
    DECISION_FALLBACK_ASSESSMENTS_TOTAL,
    DECISION_INCOMPLETE_DATA_ASSESSMENTS_TOTAL,
    get_prometheus_snapshot,
    sanitize_assignment_status,
    sanitize_district,
    sanitize_fallback_reason,
    sanitize_incomplete_data_stage,
    set_geographic_coverage_metrics,
)


@pytest.fixture(scope="module")
def client() -> TestClient:
    """FastAPI TestClient with lifespan startup."""
    with TestClient(app) as test_client:
        yield test_client


# =============================================================================
# 1. unit_type Normalization & API Handling
# =============================================================================


@pytest.mark.parametrize(
    "raw_val,expected",
    [
        ("VILLAGE", "VILLAGE"),
        ("village", "VILLAGE"),
        ("TOWN", "TOWN"),
        (" town ", "TOWN"),
        (None, UNIT_TYPE_UNKNOWN),
        (np.nan, UNIT_TYPE_UNKNOWN),
        (pd.NA, UNIT_TYPE_UNKNOWN),
        ("", UNIT_TYPE_UNKNOWN),
        ("   ", UNIT_TYPE_UNKNOWN),
        ("nan", UNIT_TYPE_UNKNOWN),
        ("None", UNIT_TYPE_UNKNOWN),
        ("null", UNIT_TYPE_UNKNOWN),
        ("unknown", UNIT_TYPE_UNKNOWN),
        ("unavailable", UNIT_TYPE_UNKNOWN),
    ],
)
def test_normalize_unit_type_preserves_unknown_without_village_coercion(raw_val: Any, expected: str):
    """Missing/blank/unknown unit_type must NEVER silently become VILLAGE."""
    assert normalize_unit_type(raw_val) == expected


def test_communities_api_distinguishes_villages_towns_and_unknown_unit_types(client: TestClient):
    """Verify /api/communities, /api/communities/{id}, and /api/maps/communities preserve UNKNOWN for UK."""
    # 1. Known VILLAGE in Udupi (Tallur)
    r_tallur = client.get("/api/communities/608691")
    assert r_tallur.status_code == 200
    tallur = r_tallur.json()
    assert tallur["unit_type"] == "VILLAGE"
    assert tallur["cluster_assignment_status"] == "ASSIGNED"
    assert tallur["vulnerability_archetype_id"] is not None

    # 2. Known TOWN in DK/Udupi
    r_dk_towns = client.get("/api/communities?district=Dakshina+Kannada&limit=100")
    assert r_dk_towns.status_code == 200
    dk_types = {item["unit_type"] for item in r_dk_towns.json()["items"]}
    assert "VILLAGE" in dk_types
    assert "TOWN" in dk_types

    # 3. Unassigned Uttara Kannada unit (Bappalgundi) must report UNKNOWN, never VILLAGE
    r_uk = client.get("/api/communities?district=Uttara+Kannada&limit=20")
    assert r_uk.status_code == 200
    uk_items = r_uk.json()["items"]
    assert len(uk_items) == 20
    assert all(item["unit_type"] == "UNKNOWN" for item in uk_items)
    assert all(item["cluster_assignment_status"] == "UNASSIGNED_OUT_OF_STUDY_AREA" for item in uk_items)
    assert all(item["vulnerability_archetype_id"] is None for item in uk_items)

    r_uk_detail = client.get("/api/communities/Bappalgundi")
    assert r_uk_detail.status_code == 200
    uk_detail = r_uk_detail.json()
    assert uk_detail["unit_type"] == "UNKNOWN"
    assert uk_detail["cluster_assignment_status"] == "UNASSIGNED_OUT_OF_STUDY_AREA"
    assert uk_detail["vulnerability_archetype_id"] is None

    # 4. Map points expose unit_type and assignment status accurately
    r_map_uk = client.get("/api/maps/communities?district=Uttara+Kannada")
    assert r_map_uk.status_code == 200
    pts = r_map_uk.json()["points"]
    assert len(pts) == 1257
    assert all(p["unit_type"] == "UNKNOWN" for p in pts)
    assert all(p["cluster_assignment_status"] == "UNASSIGNED_OUT_OF_STUDY_AREA" for p in pts)
    assert all(p["archetype_id"] is None for p in pts)


# =============================================================================
# 2. Hardened Deterministic Fallback (Missing Inputs & Invalid Tiers)
# =============================================================================


def test_missing_critical_inputs_do_not_generate_optimistic_routine_assessment():
    """Missing preparedness_score / dist_coast_km / score_shelters / score_medical must NOT emit ADV_UK_ROUTINE."""
    row_absent_keys: Dict[str, Any] = {
        "shrid2": "TEST_ABSENT_KEYS",
        "pc11_id": "900001",
        "village_name": "Missing Keys Unit",
        "district_name": "Uttara Kannada",
        "subdistrict_name": "Kumta",
        "preparedness_tier": "Medium",
        "cluster_assignment_status": "UNASSIGNED_OUT_OF_STUDY_AREA",
        "prob_low": 0.1,
        "prob_medium": 0.8,
        "prob_high": 0.1,
    }
    advisories = evaluate_unit_advisories(row_absent_keys)
    adv_ids = {a.directive_id for a in advisories}
    assert "ADV_DATA_INCOMPLETE" in adv_ids
    assert "ADV_UK_ROUTINE" not in adv_ids

    explanation = build_priority_explanation(row_absent_keys)
    assert "No acute sector threshold triggers" not in explanation
    assert "Incomplete data notice" in explanation

    eval_obj = build_unit_evaluation(row_absent_keys)
    assert eval_obj.has_unverified_indicators is True
    assert eval_obj.provisional_priority_band == BAND_UNVERIFIED
    assert eval_obj.preparedness_score is None


def test_nan_sector_inputs_with_medium_tier_cannot_emit_routine_or_band3():
    """NaN trigger inputs must prevent optimistic ADV_UK_ROUTINE and BAND_3_MODERATE assignment."""
    df_synth = pd.DataFrame(
        [
            {
                "shrid2": "SYNTH_MISSING_TRIGGER",
                "pc11_id": "900002",
                "village_name": "Nan Trigger Unit",
                "district_name": "Uttara Kannada",
                "subdistrict_name": "Sirsi",
                "preparedness_score": 52.0,
                "preparedness_tier": "Medium",
                "dist_coast_km": np.nan,
                "score_shelters": np.nan,
                "score_medical": np.nan,
                "score_infrastructure": 60.0,
                "score_early_warning": 60.0,
                "prob_low": 0.1,
                "prob_medium": 0.8,
                "prob_high": 0.1,
                "predicted_preparedness_tier": "Medium",
                "cluster_assignment_status": "UNASSIGNED_OUT_OF_STUDY_AREA",
            }
        ]
    )
    ranked = compute_priority_bands_and_ranking(df_synth)
    row = ranked.iloc[0]
    assert row["priority_band"] == BAND_UNVERIFIED

    advisories = evaluate_unit_advisories(row)
    adv_ids = {a.directive_id for a in advisories}
    assert "ADV_DATA_INCOMPLETE" in adv_ids
    assert "ADV_UK_ROUTINE" not in adv_ids


@pytest.mark.parametrize("bad_tier", [None, np.nan, "", "Unknown", "Critical", "SEVERE_RISK", 123])
def test_unexpected_tiers_never_default_to_band_3_moderate(bad_tier: Any):
    """Unexpected or invalid preparedness_tier must be quarantined to BAND_UNVERIFIED, never BAND_3_MODERATE."""
    df_bad = pd.DataFrame(
        [
            {
                "shrid2": "SYNTH_BAD_TIER",
                "pc11_id": "900003",
                "village_name": "Bad Tier Unit",
                "district_name": "Uttara Kannada",
                "preparedness_score": 55.0,
                "preparedness_tier": bad_tier,
                "dist_coast_km": 25.0,
                "score_shelters": 55.0,
                "score_medical": 55.0,
                "score_infrastructure": 55.0,
                "score_early_warning": 55.0,
                "prob_low": 0.1,
                "prob_medium": 0.8,
                "prob_high": 0.1,
                "predicted_preparedness_tier": "Medium",
                "cluster_assignment_status": "UNASSIGNED_OUT_OF_STUDY_AREA",
            }
        ]
    )
    ranked = compute_priority_bands_and_ranking(df_bad)
    assert ranked.iloc[0]["priority_band"] == BAND_UNVERIFIED

    eval_obj = build_unit_evaluation(ranked.iloc[0])
    assert eval_obj.provisional_priority_band == BAND_UNVERIFIED
    assert eval_obj.has_unverified_indicators is True
    assert any(a.directive_id == "ADV_DATA_INCOMPLETE" for a in eval_obj.recommended_advisories)


def test_assigned_unit_missing_dist_coast_does_not_invent_99():
    """Assigned Archetype 3 unit with missing dist_coast_km must not invent 99.0 in evidence."""
    row_arch3_missing = {
        "shrid2": "SYNTH_ARCH3",
        "pc11_id": "900004",
        "village_name": "Coastal Missing",
        "district_name": "Udupi",
        "preparedness_score": 55.0,
        "preparedness_tier": "Medium",
        "cluster_assignment_status": "ASSIGNED",
        "vulnerability_archetype_id": 3,
        "dist_coast_km": np.nan,
        "n_shelters_10km": 0,
        "tauktae_affected": 1,
        "score_shelters": 50.0,
        "score_medical": 50.0,
        "score_infrastructure": 50.0,
        "score_early_warning": 50.0,
        "dist_nearest_hospital_km": 10.0,
    }
    advisories = evaluate_unit_advisories(row_arch3_missing)
    hist_adv = [a for a in advisories if a.directive_id == "ADV_3_HISTORIC_IMPACT"]
    assert len(hist_adv) == 1
    assert hist_adv[0].supporting_evidence["dist_coast_km"] is None
    assert any(a.directive_id == "ADV_DATA_INCOMPLETE" for a in advisories)


# =============================================================================
# 3. Geographic Coverage Observability & Cardinality Safeguards
# =============================================================================


def test_geographic_coverage_calculations_and_analytics_endpoint(client: TestClient):
    """Verify geographic coverage counts, percentage, and non-drift framing."""
    r_clusters = client.get("/api/analytics/clusters")
    assert r_clusters.status_code == 200
    c_data = r_clusters.json()
    assert c_data["total_units"] == 1879
    assert c_data["assigned_count"] == 622
    assert c_data["unassigned_count"] == 1257
    assert pytest.approx(c_data["coverage_percentage"], abs=0.05) == 33.10


def test_prometheus_geographic_coverage_metrics_and_counters(client: TestClient):
    """Verify Prometheus exposes coverage gauges, fallback counters, and incomplete-data counters."""
    # Trigger a fallback evaluation and an incomplete evaluation
    before_fallback = DECISION_FALLBACK_ASSESSMENTS_TOTAL.labels(reason="out_of_study_area")._value.get()
    before_incomplete = DECISION_INCOMPLETE_DATA_ASSESSMENTS_TOTAL.labels(stage="advisory_evaluation")._value.get()

    r_uk = client.get("/api/communities/Bappalgundi")
    assert r_uk.status_code == 200

    evaluate_unit_advisories(
        {
            "shrid2": "METRIC_INCOMPLETE_TEST",
            "preparedness_tier": "Medium",
            "cluster_assignment_status": "UNASSIGNED_OUT_OF_STUDY_AREA",
            "preparedness_score": np.nan,
        }
    )

    after_fallback = DECISION_FALLBACK_ASSESSMENTS_TOTAL.labels(reason="out_of_study_area")._value.get()
    after_incomplete = DECISION_INCOMPLETE_DATA_ASSESSMENTS_TOTAL.labels(stage="advisory_evaluation")._value.get()
    assert after_fallback >= before_fallback + 1
    assert after_incomplete >= before_incomplete + 1

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    text = metrics_resp.text

    assert "cyclone_geo_coverage_total_units 1879.0" in text
    assert "cyclone_geo_coverage_assigned_units 622.0" in text
    assert "cyclone_geo_coverage_unassigned_units 1257.0" in text
    assert "cyclone_geo_coverage_percentage 33.1027" in text
    assert 'cyclone_geo_coverage_units_by_status{assignment_status="ASSIGNED",district="Dakshina Kannada"} 369.0' in text
    assert 'cyclone_geo_coverage_units_by_status{assignment_status="ASSIGNED",district="Udupi"} 253.0' in text
    assert (
        'cyclone_geo_coverage_units_by_status{assignment_status="UNASSIGNED_OUT_OF_STUDY_AREA",district="Uttara Kannada"} 1257.0'
        in text
    )
    assert "cyclone_decision_fallback_assessments_total" in text
    assert "cyclone_decision_incomplete_data_assessments_total" in text

    snapshot = get_prometheus_snapshot()
    geo = snapshot["geographic_coverage"]
    assert geo["total_units"] == 1879
    assert geo["assigned_units"] == 622
    assert geo["unassigned_units"] == 1257
    assert pytest.approx(geo["coverage_percentage"], abs=0.01) == 33.1027
    assert "NOT model drift" in geo["study_area_scope_note"]


def test_metric_label_cardinality_bounds():
    """Verify arbitrary/unbounded label strings are clamped to small fixed vocabularies."""
    assert sanitize_district("Dakshina Kannada") == "Dakshina Kannada"
    assert sanitize_district("udupi") == "Udupi"
    assert sanitize_district("uttara kannada") == "Uttara Kannada"
    assert sanitize_district("ArbitraryVillage_12345") == "other"
    assert sanitize_district(None) == "other"
    assert len(ALLOWED_DISTRICTS) == 4

    assert sanitize_assignment_status("assigned") == "ASSIGNED"
    assert sanitize_assignment_status("unassigned_out_of_study_area") == "UNASSIGNED_OUT_OF_STUDY_AREA"
    assert sanitize_assignment_status("SHRID_11_29_563_99999") == "other"
    assert len(ALLOWED_ASSIGNMENT_STATUSES) == 3

    assert sanitize_fallback_reason("out_of_study_area") == "out_of_study_area"
    assert sanitize_fallback_reason("random_id_999") == "other"
    assert len(ALLOWED_FALLBACK_REASONS) == 2

    assert sanitize_incomplete_data_stage("advisory_evaluation") == "advisory_evaluation"
    assert sanitize_incomplete_data_stage("priority_band_ranking") == "priority_band_ranking"
    assert sanitize_incomplete_data_stage("dynamic_field_xyz") == "other"
    assert len(ALLOWED_INCOMPLETE_DATA_STAGES) == 3

    # set_geographic_coverage_metrics handles empty dataframe cleanly
    empty_stats = set_geographic_coverage_metrics(pd.DataFrame())
    assert empty_stats["total_units"] == 0
    assert empty_stats["coverage_percentage"] == 0.0
    # Restore live dataset gauges after empty test
    df_v2 = pd.read_parquet("data/processed/unified_village_preparedness_v2.parquet")
    restored = set_geographic_coverage_metrics(df_v2)
    assert restored["total_units"] == 1879
    assert restored["assigned_units"] == 622
    assert restored["unassigned_units"] == 1257
