# Workstream B2B3 — Geographic Coverage & Clustering Investigation

**Investigation Date:** 2026-12-02  
**Branch:** `integration/phase3-monitoring`  
**Git HEAD:** `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6` (`62c070d`)  
**Scope:** Strictly read-only investigation of geographic coverage, K-Means exclusions (`1,257` Uttara Kannada units), deterministic fallback adequacy, API/UI/monitoring impact, and architectural alternatives. Zero model retraining, zero dataset/code modifications, and zero container/service changes performed.

---

## 1. Executive Summary

- **Root Cause Classification:** Uttara Kannada's `1,257 / 1,257` exclusion from `coastal-vulnerability-kmeans` (`N=622`, `33.10%` coverage) is **an intentional two-district study-area restriction**, **NOT** missing source data, invalid geographic coordinates, or a runtime/preprocessing failure. All `1,257` Uttara Kannada polygons (`11-29-563-%`), `1,289` Census villages + `18` towns (district `563`), and `440` MoHFW healthcare facilities exist in `data/raw/`, and `unified_village_preparedness_v2.parquet` has `0` missing geographic/AHP/ML numeric values in Uttara Kannada.
- **Exclusion Justification (`PARTIAL` / Valid for Frozen Baseline, Inconvenient for Product Parity):** Distributional KS tests between `ASSIGNED` (`DK + Udupi`, `N=622`) and `Uttara Kannada` (`N=1,257`) show massive statistical divergence across virtually every spatial and demographic indicator—for example, `cvi_physical` (`KS=0.7834`), `score_medical` (`KS=0.7352`), `population` (`KS=0.6929`; median `423` vs `2,763.5`), and `dist_nearest_hospital_km` (`KS=0.6414`; median `73.94 km` vs `29.22 km`). Simply predicting Uttara Kannada against the frozen DK+Udupi `StandardScaler` + min-max thresholds would extrapolate far outside the training manifold.
- **Fallback Adequacy (`Adequate for Priority/Triage, Code Defects Found Under Missingness & UI/API Hygiene`):** For existing static data (`0` nulls in priority/trigger features), `compute_priority_bands_and_ranking` and Path B of `evaluate_unit_advisories` in [decision_matrix.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/integration/decision_matrix.py) deterministically rank and triage all `1,257` Uttara Kannada units without any zero-advisory gaps (`0/1,257` empty vs `202/622` (`32.5%`) zero-advisory assigned units). **However**, audit of callers and UI uncovered three concrete operational issues:
  1. `GET /api/communities` and `GET /api/communities/{id}` ([communities.py#L84-L89](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/communities.py#L84-L89), [`#L183-L188`](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/communities.py#L183-L188)) silently coerce `unit_type = NaN` to `"VILLAGE"` for all `1,257` Uttara Kannada units (masking `unit_type` absence, including urban settlements).
  2. `MapPage.tsx` hides cluster badges silently for unassigned units, and `AnalyticsPage.tsx` omits `clusters.unassigned_count` (`1,257`) visually.
  3. Zero runtime Prometheus metrics or automated `QualityGateRunner` gates monitor K-Means geographic coverage (`622 / 1,879`) or fallback usage.

> **Evidence Boundary:** All counts, KS statistics, fallback rules, and code paths below are directly verified observations from repository files and Parquets; Sections 7–9 separate analytical trade-offs, open hypotheses, and future recommendations.

---

## 2. Verified District Coverage Statistics

### 2.1 Master & Clustering Coverage Across Parquets and Splits

Independently verified from `data/interim/*.parquet`, `data/processed/*.parquet`, and `models/logistic_regression_metadata.json` (`split_indices`):

| District | Census Code | `coastal_census_indicators` | `coastal_karnataka_boundaries` & `coastal_vulnerability_archetypes` | `unified_village_preparedness_v2` | K-Means `ASSIGNED` | `UNASSIGNED_OUT_OF_STUDY_AREA` | `unit_type`: `VILLAGE` / `TOWN` / `NaN` |
|---|---:|---:|---:|---:|---:|---:|---|
| **Dakshina Kannada** | `575` | `372` | `369` | `369` (`19.64%`) | `369` (`100%`) | `0` | `330` / `39` / `0` |
| **Udupi** | `569` | `253` | `253` | `253` (`13.46%`) | `253` (`100%`) | `0` | `233` / `20` / `0` |
| **Uttara Kannada** | `563` | `0` | `0` | **`1,257` (`66.90%`)** | **`0` (`0%`)** | **`1,257` (`100%`)** | `0` / `0` / **`1,257`** |
| **Total** | — | **`625`** *(3 dissolved towns in SHRUG)* | **`622`** | **`1,879`** | **`622` (`33.10%`)** | **`1,257` (`66.90%`)** | `563` / `59` / `1,257` |

- **Split Coverage (`train=1,315` / `val=282` / `test=282`):**
  - `train` (`1,315`): Dakshina Kannada `253` (`ASSIGNED`), Udupi `179` (`ASSIGNED`), Uttara Kannada **`883` (`67.15%`, `UNASSIGNED`)**.
  - `val` (`282`): Dakshina Kannada `57` (`ASSIGNED`), Udupi `43` (`ASSIGNED`), Uttara Kannada **`182` (`64.54%`, `UNASSIGNED`)**.
  - `test` (`282`): Dakshina Kannada `59` (`ASSIGNED`), Udupi `31` (`ASSIGNED`), Uttara Kannada **`192` (`68.09%`, `UNASSIGNED`)**.
- **Cluster Distribution (`N=622`, Dakshina Kannada + Udupi Only):**
  - Cluster `0` (*Urban & Peri-Urban Corridor*): DK `99`, Udupi `31` (`total=130`)
  - Cluster `1` (*Remote Foothill & Healthcare-Isolated*): DK `49`, Udupi `33` (`total=82`)
  - Cluster `2` (*Socioeconomically Vulnerable Rural Interior*): DK `130`, Udupi `31` (`total=161`)
  - Cluster `3` (*High-Exposure Coastal Rural Belt*): DK `91`, Udupi `158` (`total=249`)
- **Tier Distributions by District (`N=1,879`):**
  - `preparedness_tier`: DK (`Low=2, Med=168, High=199`), Udupi (`Low=0, Med=63, High=190`), **Uttara Kannada (`Low=153, Med=897, High=207`)**.
  - CVI `vulnerability_tier`: DK (`Very Low=223, Low=72, High=74`), Udupi (`Very Low=20, Low=49, Med=98, Very High=86`), **Uttara Kannada (`Very Low=1106, High=92, Very High=59`)**.

---

## 3. Clustering Pipeline Trace & Exclusion Root Cause

Tracing the full clustering pipeline end-to-end proves **where** and **why** Uttara Kannada (`1,257` units) is excluded:

| Pipeline Stage | Module / Script | Exact Code Mechanism | Inclusion / Exclusion Effect |
|---|---|---|---|
| **Raw Inputs** | `data/raw/` | `shrid2_open.shp` (`1,257` `11-29-563-%` polygons), `DH_2011_DCHB_Village_Release_2900.xlsx` (`1,289` UK villages), `DH_2011_DCHB_Town_Release_2900.xlsx` (`18` UK towns), `geocode_health_centre.csv` (`440` UK facilities) | Raw data for Uttara Kannada is **present on disk**. |
| **1. Boundary Extraction** | [boundaries.py#L22-L46](file:///home/bhavanish/cyclone-preparedness-assistant/src/geo/boundaries.py#L22-L46) | `COASTAL_DISTRICT_CODES = {569: "Udupi", 575: "Dakshina Kannada"}` builds `shrid2 LIKE '11-29-569-%' OR shrid2 LIKE '11-29-575-%'` | **Primary Exclusion Point 1:** SQL filter omits district code `563` (Uttara Kannada). |
| **2. Census Extraction** | [census.py#L27](file:///home/bhavanish/cyclone-preparedness-assistant/src/data/census.py#L27) | `TARGET_DISTRICTS = {569: "Udupi", 575: "Dakshina Kannada"}` filters DCHB village & town workbooks | **Primary Exclusion Point 2:** Filters out `563`. |
| **3. Healthcare Extraction** | [healthcare.py#L24-L25](file:///home/bhavanish/cyclone-preparedness-assistant/src/data/healthcare.py#L24-L25), [`#L144-L169`](file:///home/bhavanish/cyclone-preparedness-assistant/src/data/healthcare.py#L144-L169) | `target_districts = ["Dakshina Kannada", "Udupi"]` and `LAT_MAX = 14.5°N` | **Primary Exclusion Point 3:** Excludes all `440` Uttara Kannada clinics/hospitals (`UK lat` extends to `15.5093°N`). |
| **4. Coastal Proximity** | [coastal.py#L29](file:///home/bhavanish/cyclone-preparedness-assistant/src/features/coastal.py#L29) | `STUDY_AREA_BBOX = (74.3, 12.3, 75.8, 14.2)` | Clips Natural Earth coastline below Uttara Kannada (`13.94–15.51°N`, `74.11–75.09°E`). |
| **5. Prioritization Prep** | [prioritization.py#L145-L262](file:///home/bhavanish/cyclone-preparedness-assistant/src/features/prioritization.py#L145-L262) | Min-max scales `dim_healthcare_deficit`, `dim_demographic_vulnerability`, `dim_infrastructure_deficit`, `dim_coastal_exposure` across the `622` extracted units | Requires DCHB `has_treated_tap_water`, `has_all_weather_road`, `drainage_system` (omitted in `master_village_preparedness.parquet`). |
| **6. Clustering Fit** | [clustering.py#L242-L374](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/clustering.py#L242-L374), [run_clustering_experiments.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/run_clustering_experiments.py) | `StandardScaler()` + `KMeans(k=4, random_state=42, n_init=20)` fit strictly on `X` (`622 × 4`); rejects NaNs/Infs via `ValueError` | Serializes `models/kmeans_k4_model.joblib`, `models/kmeans_scaler.joblib`, and `coastal_vulnerability_archetypes.parquet` (`622` rows). |
| **7. Master Left-Join** | [join_preparedness_archetypes.py#L148-L196](file:///home/bhavanish/cyclone-preparedness-assistant/src/integration/join_preparedness_archetypes.py#L148-L196) | Left-joins `master_village_preparedness.parquet` (`1,879` rows, including UK `1,257`) with `coastal_vulnerability_archetypes.parquet` (`622` rows) on `area_id == shrid2` | Sets `cluster_assignment_status = "UNASSIGNED_OUT_OF_STUDY_AREA"` and leaves `vulnerability_archetype_id`, `label`, `intervention_need`, and **`unit_type` as `NaN`** for all `1,257` UK rows. |

### Formal Root-Cause Classification
- **Intentional Study-Area Restriction (`CONFIRMED — PRIMARY CAUSE`):** Phase 1 ingestion explicitly scoped clustering and its feature pipeline to Dakshina Kannada (`575`) and Udupi (`569`).
- **Missing Source Data / Invalid Geographic Features / Preprocessing Error (`NOT THE CAUSE`):** Raw SHRUG, DCHB, and MoHFW sources contain Uttara Kannada, and `1,257` UK rows in `unified_village_preparedness_v2.parquet` have `0` coordinate or numeric nulls. However, **`unit_type` is null for all `1,257` UK rows as a side effect of sourcing `unit_type` solely from the clustering table in `join_preparedness_archetypes.py#L139`**, and the 3 raw DCHB columns (`has_treated_tap_water`, `has_all_weather_road`, `drainage_system`) were dropped from `master_village_preparedness.parquet`.
- **Model-Training / Inference Limitation (`SECONDARY`):** Because `kmeans_scaler.joblib` and `min_max_scale()` bounds were fit solely on the `622` DK+Udupi units (and Stage O1/Phase 1 intentionally disallowed extrapolating clusters out of study area), K-Means cannot validly classify Uttara Kannada without domain-shift re-normalization or retraining.

---

## 4. Geographic Feature Quality & Distributional Shift Assessment

### 4.1 Feature Completeness & Coordinate Coverage (`unified_village_preparedness_v2.parquet`, `N=1,879`)
- **Numeric / Coordinate Completeness (`100%` complete across all 3 districts):** Zero nulls, zero `lat=0`/`lon=0`, zero negative `elevation_mean`, zero `village_area_sqkm=0`.
- **Only 4 Null Columns in `unified_village_preparedness_v2.parquet`:** `unit_type`, `vulnerability_archetype_id`, `vulnerability_archetype_label`, and `archetype_intervention_need` — each strictly `1,257` nulls (`100%` Uttara Kannada, `0%` DK/Udupi).
- **Zero-Population Revenue Units:** `75` units have `population == 0` (`DK=40`, `Udupi=20`, `Uttara Kannada=15`, consistent with uninhabited/forest/reserve survey blocks; in UK, `7` are `Low` and `8` `Medium` preparedness).

### 4.2 Inter-District Distributional Divergence (`ASSIGNED` `N=622` vs. `Uttara Kannada` `N=1,257`)

| Feature | DK (`N=369`) Median `[IQR]` | Udupi (`N=253`) Median `[IQR]` | Uttara Kannada (`N=1,257`) Median `[IQR]` | Assigned vs. UK Two-Sample KS ($p$-value) |
|---|---|---|---|---|
| **Latitude (`°N`)** | `[12.4900, 13.1429]` | `[13.1028, 13.9229]` | `[13.9354, 15.5093]` | Non-overlapping latitudinal band above DK & Udupi (`lat > 14.2°N` exits `STUDY_AREA_BBOX`) |
| `dist_coast_km` | `33.15` `[15.54, 49.60]` | `7.37` `[1.99, 17.56]` | **`42.98`** `[12.48, 61.44]` | `0.3386` (`p = 7.82e-43`) |
| `elevation_mean` (m) | `214.0` `[82.2, 336.9]` | `30.3` `[9.4, 96.7]` | **`288.1`** `[60.4, 428.7]` | `0.3362` (`p = 3.26e-42`) |
| `population` | `2,611` `[1,673, 4,002]` | `2,863` `[1,927, 4,127]` | **`423`** `[177, 869]` | **`0.6929`** (`p = 1.73e-192`) |
| `pop_density_sqkm` | `291.9` `[174.4, 403.2]` | `263.4` `[164.6, 501.5]` | **`83.9`** `[38.8, 182.0]` | `0.4901` (`p = 2.23e-91`) |
| `dist_nearest_hospital_km` | `35.12` `[21.51, 53.50]` | `23.47` `[14.80, 34.61]` | **`73.94`** `[58.08, 84.84]` | **`0.6414`** (`p = 3.06e-162`) |
| `dist_nearest_shelter_km` | `33.99` `[16.46, 51.75]` | `11.60` `[7.03, 18.89]` | **`43.00`** `[13.30, 61.46]` | `0.3273` (`p = 5.40e-40`) |
| `cvi_physical` | `10.00` `[8.00, 12.00]` | `21.00` `[15.00, 35.13]` | **`4.00`** `[3.21, 5.00]` | **`0.7834`** (`p = 2.64e-255`) |
| `score_medical` | `65.86` *(mean)* | `71.12` *(mean)* | **`41.83`** *(median)* | **`0.7352`** (`p = 2.94e-220`) |
| `preparedness_score` | `60.63` `[55.17, 66.75]` | `65.66` `[60.06, 69.66]` | **`49.05`** `[43.85, 54.78]` | **`0.5929`** (`p = 9.27e-137`) |

**Key Structural Insight:** Uttara Kannada has valid, real Western Ghats / upland plateau geography (`288 m` median elevation, small dispersed `median pop=423` hamlets, `median 73.9 km` hospital distance) rather than corrupted features. Its feature regime differs sharply from coastal/peri-urban Udupi (`median dist_coast=7.4 km`) and Dakshina Kannada (`median pop=2,611`).

---

## 5. Deterministic Fallback Analysis ([decision_matrix.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/integration/decision_matrix.py))

### 5.1 Fallback Mechanism & Source Variable Alignment
1. **Priority Band Allocation (`compute_priority_bands_and_ranking`, lines `55–155`):** Identical deterministic formula across **both** `ASSIGNED` and `UNASSIGNED` units—uses `preparedness_tier` (`Low` $\rightarrow$ `BAND_1_CRITICAL`, `High` $\rightarrow$ `BAND_4_ADEQUATE`) plus three independent sector deficit triggers for `Medium`:
   - `dist_coast_km < 5.0`
   - `score_shelters < 20.0`
   - `score_medical < 35.0`
   If any trigger fires $\rightarrow$ `BAND_2_SPECIALIZED`; else $\rightarrow$ `BAND_3_MODERATE`. Ranking sorts deterministically by `(_band_num asc, preparedness_score asc, min(score_shelters, score_medical) asc, dist_coast_km asc, shrid2 asc)`.
2. **Unit Advisory Rules (`evaluate_unit_advisories`, Path B lines `490–628`):**
   - Uses the exact same AHP sub-scores (`preparedness_score`, `score_medical`, `score_shelters`, `score_infrastructure`, `score_early_warning`, `score_socioeconomic`) and physical proxies (`dist_coast_km`, `dist_nearest_hospital_km`, `dist_nearest_shelter_km`, `elevation_mean`, `road_connectivity_score`) that construct AHP preparedness.
   - Emits `ADV_UK_BASELINE_LOW` (`preparedness_score < 40.0`, `n=153`), `ADV_UK_COASTAL_PROXIMITY` (`dist_coast_km < 5.0`, `n=175`), `ADV_UK_SHELTER_DEFICIT` (`score_shelters < 20.0`, `n=710`), `ADV_UK_MEDICAL_REMOTENESS` (`score_medical < 35.0`, `n=278`), plus catch-all `ADV_UK_GENERAL_DEFICIT_REVIEW` (`sector_triggers == 0 & score < 40`, `n=7`) and `ADV_UK_ROUTINE` (`sector_triggers == 0 & score >= 40`, `n=282`).

### 5.2 Empirical Comparison: Assigned (`622`) vs. Unassigned (`1,257`) Behavior
- **Determinism:** Both paths are 100% deterministic (pure vectorized pandas + sorted threshold rules).
- **Advisory Coverage Asymmetry (Verified Observation):**
  - `UNASSIGNED` (`N=1,257`): **`0` units receive zero advisories** (`min=1, mean=1.28, max=3`), because zero-trigger `Medium`/`High` units still receive `ADV_UK_ROUTINE` (`282`) and zero-trigger `Low` units receive `ADV_UK_GENERAL_DEFICIT_REVIEW` (`7`).
  - `ASSIGNED` (`N=622`): **`202 / 622` (`32.5%`) units receive `0` advisories** (`min=0, mean=1.32, max=3`), because Path A (`arch_id` `0–3`) has no catch-all routine checklist when archetype-specific sub-thresholds do not fire!
  - Furthermore, `136 / 207` (`65.7%`) `High`-preparedness Uttara Kannada units still trigger `ADV_UK_SHELTER_DEFICIT` / `ADV_UK_COASTAL_PROXIMITY` / `ADV_UK_MEDICAL_REMOTENESS`, confirming Path B preserves localized risk visibility even inside `BAND_4_ADEQUATE`.

### 5.3 Missing-Feature Safety Audit (`Code Risk Found for Hypothetical Corrupted Inputs`)
- On the current static Parquet (`unified_village_preparedness_v2.parquet`), `0` nulls exist in the 7 checked indicators (`ADV_DATA_INCOMPLETE = 0`).
- **However**, inspect lines `197–212` vs `493–496` of [decision_matrix.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/integration/decision_matrix.py): `evaluate_unit_advisories` appends `ADV_DATA_INCOMPLETE` when a critical column is null **but continues execution** with hardcoded optimistic defaults (`preparedness_score = 50.0`, `dist_coast_km = 99.0`, `score_shelters = 50.0`, `score_medical = 50.0`), and if a dict contains literal `float('nan')`, `NaN < threshold` evaluates to `False`—silently suppressing deficit triggers! Similarly, `compute_priority_bands_and_ranking` lines `100–102` map unrecognized/null `preparedness_tier` to `BAND_3_MODERATE` rather than critical review.
- **Adequacy Verdict:** Adequate and reliable for all `1,257` existing Uttara Kannada units today; hard fail-safe guards should be added before ingesting live/unvalidated field records.

---

## 6. Downstream API, UI, Monitoring & Quality Gate Impact

| Surface | File Reference | K-Means / Fallback Consumption & Visibility | Identified Risk / Gap |
|---|---|---|---|
| **Regional & District APIs** | [dashboard.py#L41](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/dashboard.py#L41), [`#L89-L90`](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/dashboard.py#L89-L90); [districts.py#L33](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/districts.py#L33); [analytics.py#L127-L161](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/analytics.py#L127-L161) | Explicitly count `assigned_count=622`, `unassigned_count=1257`, and label unassigned units `"Unassigned (Uttara Kannada Fallback)"`. `analytics.py#L144` hardcodes `"Uttara Kannada": 0`. | `GET /api/districts/{id}` & `/api/dashboard/overview` surface fallback counts, though `/api/analytics/clusters` returns `clusters` only for `0..3` + separate `unassigned_count`. |
| **Communities APIs** | [communities.py#L57-L61](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/communities.py#L57-L61), [`#L84-L89`](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/communities.py#L84-L89), [`#L183-L188`](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/communities.py#L183-L188), [`#L222-L225`](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/communities.py#L222-L225) | Exposes `cluster_assignment_status`, supports `archetype_id=-1` filter, renders fallback advisories and rationale. | **BUG (`Silent Data Mislabeling`):** Lines `#L84-L89` and `#L183-L188` coerce `unit_type = NaN` to **`"VILLAGE"`** for all `1,257` Uttara Kannada rows—even towns (`18` DCHB towns exist in UK) and large urban settlements! Also `probability_margin` at `#L217` uses `abs(prob_high - prob_low)` instead of top-2 class margin. |
| **Maps API & UI** | [maps.py#L34-L55](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/maps.py#L34-L55); [MapPage.tsx#L245-L247](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/pages/MapPage.tsx#L245-L247) | Returns `archetype_id: None` for unassigned units. | `MapPage.tsx` simply omits the cluster `<Badge>` when `archetype_id` is `null` instead of displaying `"Unassigned (Fallback)"`. |
| **Analytics & Community UI** | [AnalyticsPage.tsx#L229-L263](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/pages/AnalyticsPage.tsx#L229-L263); [CommunityDetailPage.tsx#L121-L128](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/pages/CommunityDetailPage.tsx#L121-L128); [AssistantPage.tsx#L51](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/pages/AssistantPage.tsx#L51) | `CommunityDetailPage` explicitly renders `"Uttara Kannada Fallback"` + `UNASSIGNED_OUT_OF_STUDY_AREA` + `"Fallback"` badge; `AssistantPage` includes an explicit fallback prompt pill and tool (`explain_vulnerability_archetype`). | `AnalyticsPage` displays a static string `"622 Units Assigned (Dakshina Kannada & Udupi)"` without rendering `clusters.unassigned_count` (`1,257`) or linking to fallback criteria. |
| **Prometheus / Monitoring** | [prometheus_metrics.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/prometheus_metrics.py); [slm_telemetry.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/slm_telemetry.py); [baseline_reference.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/baseline_reference.py) | `baseline_reference.py#L25` records `excluded_out_of_study_area_units: 1257` statically; `cyclone_slm_fallback_total` tracks **SLM** routing only. | **Monitoring Gap:** Zero Prometheus gauges/counters track spatial clustering coverage (`assigned` vs `unassigned`) or fallback trigger counts in production requests. |
| **Quality Gates** | [quality_checks.py#L390-L465](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/quality_checks.py#L390-L465); [fairness_gates.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/evaluation/fairness_gates.py) | Evaluates K-Means Silhouette/DB/CH/Balance/ARI strictly on `coastal_prioritization_baseline.parquet` (`622` units). | **Gate Blind Spot:** `QualityGateRunner` checks only the `622`-unit file and would not detect a regression where `unified_village_preparedness_v2.parquet` lost coverage (`<622` assigned) or gained corrupted nulls. |

**Silent-Treatment Risk:** Silently treating unassigned units as clustered—or displaying fallback `"VILLAGE"` labels / blank badges without explicit provenance—risks policymakers assuming Uttara Kannada lacks coastal/medical archetypes simply because `Cluster 0–3` cards show `0` Uttara Kannada units (`AnalyticsPage` / `GET /api/analytics/clusters`), or mistaking urban UK settlements for rural villages.

---

## 7. Comparison of Alternative Approaches

| Criterion | Option A: Retain 2-District Clustering + Hardened Explicit Fallback | Option B: Extend Global K-Means ($k$-means over All `1,879` Units) | Option C: Separate Uttara Kannada / District-Aware Clustering Model | Option D: Replace K-Means with Interpretable Rule/Tree or Mixed-Feature Segmentation |
|---|---|---|---|---|
| **Data Requirements** | Already satisfied (`0` missing metrics in `v2`); restore `unit_type` from DCHB. | Re-run Phase 1 pipeline ([boundaries.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/geo/boundaries.py), [census.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/data/census.py), [healthcare.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/data/healthcare.py), [coastal.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/features/coastal.py)) including code `563`, expanded bboxes (`LAT <= 15.6°N`), and UK DCHB `drainage_system`/`tap_water`. | Same Phase 1 UK feature extraction as Option B, fit independently on `N=1,257` Uttara Kannada units using `dim_*` normalized within UK. | Can operate directly on `unified_village_preparedness_v2.parquet` (`score_medical`, `score_shelters`, `score_infrastructure`, `score_early_warning`, `score_socioeconomic`, `dist_coast_km`, `elevation_mean`) without requiring raw DCHB drainage re-extraction. |
| **Geographic Validity** | **High** (respects DK+Udupi vs Western Ghats plateau structural heterogeneity). | **Low-Moderate** — global min-max & z-scoring compress DK+Udupi variation because UK contributes `66.9%` of rows and `median hospital=73.9 km`. | **High** — preserves local intra-district typologies within coastal vs Ghat taluks of UK without distorting DK+Udupi clusters. | **High** — explicit, invariant threshold/domain profiles behave uniformly across DK, Udupi, and Uttara Kannada without scale distortion. |
| **Interpretability** | High (transparent AHP + 3 triggers), though `202` assigned units lack catch-all routine advisory. | Moderate; existing `Cluster 0–3` meanings break or shift centroid boundaries (`Mangalore` vs rural UK). | High within UK, but creates two parallel archetype taxonomies (`DK/Udupi C0–C3` vs `UK C0–Cm`) complicating regional maps. | **Highest** — deterministic domain-deficit archetypes (e.g., *Coastal Surge*, *Medical-Isolated Upland*, *Multi-Sector Deficit*) need no z-score explanation. |
| **Model Complexity** | Lowest (zero new ML clustering models). | Low algorithmically, high ETL coupling. | Moderate (2 clustering pipelines + registry artifacts). | Low (rule/decision tree or constrained GMM/K-Prototypes if statistical). |
| **Validation Needs** | Add missingness fail-safes + coverage/UI tests + gate checks. | Full Phase 1 audit + Silhouette/DB/CH/ARI re-validation + re-labelling clusters + API/UI updates. | Full unsupervised validation (Silhouette, multi-seed ARI, domain expert labeling) for UK `k=?`. | Stakeholder policy sign-off on segmentation taxonomy; API schema backwards compatibility. |
| **Risks to Existing Outputs** | Zero disruption to `Cluster 0–3`, AHP scores, or rankings. | **High disruption** — breaks published `v1.0.0` `coastal-vulnerability-kmeans` metrics and historical DK/Udupi assignments. | Low risk to DK+Udupi if `Cluster 0–3` kept frozen (`v1.0.0`) and UK clusters versioned separately. | Moderate API/frontend refactoring (`Cluster 0–3` IDs & colors in `AnalyticsPage`). |
| **Deployment & Monitoring** | Add `cyclone_geo_coverage_units` gauge & null checks in `QualityGateRunner`. | Update `kmeans_*` baseline artifacts, W&B registry, `QualityGateRunner`, and frontend cluster legends. | Requires tracking two separate clustering baselines (`DK/Udupi` + `UK`) in monitoring & registry. | Retires unsupervised clustering drift surface in favor of deterministic coverage/profile monitoring. |

---

## 8. Recommended Remediation Strategy

**Primary Recommendation — Adopt Option A (Harden & Clarify Explicit Fallback Coverage) Immediately, Pair Optionally with Option C Exploratory Prototype Only If Stakeholders Request UK Archetypes:**

1. **Fix Silent Data/UI Representation Defects (Immediate, Low Risk):**
   - Stop coercing `unit_type = NaN` to `"VILLAGE"` in [communities.py#L84-L89](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/communities.py#L84-L89) and [`#L183-L188`](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/communities.py#L183-L188) (either leave `None` / `"UNRECORDED"` or backfill authoritative `VILLAGE`/`TOWN` flags for Uttara Kannada from the DCHB Village/Town releases already in `data/raw/`).
   - Update `MapPage.tsx` and `AnalyticsPage.tsx` so `UNASSIGNED_OUT_OF_STUDY_AREA` (`1,257` fallback units) displays an explicit badge/callout rather than hidden icons or static copy.
   - Align `ADV_UK_ROUTINE` symmetry so assigned zero-trigger units (`202/622`) also receive a consistent baseline checklist, and harden `evaluate_unit_advisories` so `NaN` critical indicators trigger fail-safe review rather than optimistic `50.0` / `99.0` defaults.
2. **Add Coverage Observability & Gate Checks (B2 Follow-On):**
   - Track `assigned` (`622`) vs `unassigned` (`1,257`) geographic coverage in `QualityGateRunner` and operational telemetry so silent upstream exclusion or join drops fail automated verification.
3. **Contingent Long-Term Path (Option C over Option B):**
   - Only if DDMA stakeholders explicitly require unsupervised sub-regional grouping inside Uttara Kannada, build a **separate, independently normalized Uttara Kannada clustering module** (Option C) rather than retraining globally across all `1,879` units (Option B), preserving verified `DK+Udupi` `Cluster 0–3` stability.

---

## 9. Risks and Unresolved Questions

1. **Urban vs. Village Backfill Governance:** DCHB `2011` contains `18` towns and `1,289` villages for Uttara Kannada (`563`); reconciling exact `shrid2`-to-`pc11_id` town mappings for the `1,257` SHRUG polygons requires explicit approval before modifying `unified_village_preparedness_v2.parquet`.
2. **Stakeholder Preference on Fallback vs. UK Archetypes:** Do DDMA planners prefer transparent sector-trigger fallback for Uttara Kannada (Option A), or dedicated intra-district typologies separating coastal Karwar/Kumta/Bhatkal from upland Sirsi/Yellapur/Haliyal (Option C)?
3. **Cross-District Normalization Validity Hypothesis:** It remains an untested hypothesis whether Option B global normalization would collapse Dakshina Kannada and Udupi into fewer effective clusters (`Silhouette` drop) because `dist_nearest_hospital_km` and `cvi_physical` span substantially wider ranges across all three districts.

---

## 10. Evidence, Source Paths & Verification Results

### Primary Files Inspected
- Clustering & Ingestion: [boundaries.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/geo/boundaries.py), [census.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/data/census.py), [healthcare.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/data/healthcare.py), [coastal.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/features/coastal.py), [prioritization.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/features/prioritization.py), [clustering.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/clustering.py), [run_clustering_experiments.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/run_clustering_experiments.py)
- Integration & Fallback: [join_preparedness_archetypes.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/integration/join_preparedness_archetypes.py), [decision_matrix.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/integration/decision_matrix.py), [decision.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/assistant/tools/decision.py)
- APIs, Frontend & Monitoring: [analytics.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/analytics.py), [dashboard.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/dashboard.py), [districts.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/districts.py), [communities.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/communities.py), [maps.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/maps.py), [AnalyticsPage.tsx](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/pages/AnalyticsPage.tsx), [MapPage.tsx](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/pages/MapPage.tsx), [CommunityDetailPage.tsx](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/pages/CommunityDetailPage.tsx), [DistrictsPage.tsx](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/pages/DistrictsPage.tsx), [DashboardPage.tsx](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/pages/DashboardPage.tsx), [CommunitiesPage.tsx](file:///home/bhavanish/cyclone-preparedness-assistant/frontend/src/pages/CommunitiesPage.tsx), [prometheus_metrics.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/prometheus_metrics.py), [baseline_reference.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/baseline_reference.py), [coastal-vulnerability-kmeans_v1.0.0_baseline.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/baselines/coastal-vulnerability-kmeans_v1.0.0_baseline.json), [quality_checks.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/quality_checks.py)

### Read-Only Test & Verification Runs
- `.venv/bin/pytest -v -W ignore tests/test_clustering.py tests/test_integration_integrity.py tests/test_data_consistency_phase4_4_1.py tests/test_decision_engine.py` $\rightarrow$ **`58 passed in 13.83s`** (`0` failed, `0` skipped).
