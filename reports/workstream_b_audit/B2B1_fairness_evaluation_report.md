# Workstream B2B1 — Fairness Evaluation Framework Report

**Date:** 2026-12-02  
**Branch:** `integration/phase3-monitoring`  
**Git HEAD:** `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6` (`62c070d`)  
**Scope:** Reproducible fairness measurement, geographic representation audit, and classifier-native gate design for `village-preparedness-classifier` (`v1.0.0`). Zero model retraining, zero dataset/artifact changes, zero threshold tuning, and zero promotion gate activation performed.

---

## 1. Methodology & Evaluation Integrity

### 1.1 Implemented Artifacts
- **Core Evaluation Module:** [fairness.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/evaluation/fairness.py)
- **CLI Runner:** [run_fairness_evaluation.py](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/run_fairness_evaluation.py)
- **Structured JSON Output:** [b2b1_fairness_evaluation.json](file:///home/bhavanish/cyclone-preparedness-assistant/reports/workstream_b_audit/b2b1_fairness_evaluation.json)
- **Unit & Integration Test Suite:** [test_fairness_evaluation.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_fairness_evaluation.py)

### 1.2 Split & Artifact Integrity Controls
1. **Frozen Split Preservation:** Evaluates using exact stored `split_indices` in [logistic_regression_metadata.json](file:///home/bhavanish/cyclone-preparedness-assistant/models/logistic_regression_metadata.json) (`train=1,315`, `val=282`, `test=282`, total `N=1,879`), verified pairwise disjoint via `assert_disjoint_splits()` ([champion_challenger.py#L69](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/champion_challenger.py#L69)).
2. **Dataset Alignment:** Joins feature & target inputs from [modelling_dataset.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/modelling_dataset.parquet) (`1,879 × 33`) with operational/geographic metadata (`vulnerability_tier`, `unit_type`, `cluster_assignment_status`, `population`) from [unified_village_preparedness_v2.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/unified_village_preparedness_v2.parquet) (`1,879 × 63`) only after verifying strict 1:1 `area_id` equality.
3. **Zero Test-Set Threshold Leakage:** Demographic quartile cutpoints (`vulnerable_pop_share`, `avg_household_size`, `population`) are fitted exclusively on the `train` split (`N=1,315`) before binning `val` (`N=282`) and `test` (`N=282`) records.
4. **Immutable Artifacts:** Loads Champion `v1.0.0` strictly read-only (`logistic_regression_tier.joblib`, `label_encoder.joblib`, `logistic_regression_metadata.json`) and validates 26-feature ordering via `FeatureSchemaValidator` ([model_quality.py#L285](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/model_quality.py#L285)).
5. **Missing & Zero-Sample Preservation:** `NaN`/`None`/blank categorical entries are normalized explicitly to `"MISSING"` (never silently dropped by `groupby`), and all declared expected groups/intersections retain `N=0` (`EMPTY`) entries.

---

## 2. Metrics, Ordinal Encoding & Statistical Reliability Definitions

### 2.1 Canonical Class Ordering & Ordinal Encoding
While scikit-learn's internal `LabelEncoder` stores alphabetical indices (`{"High": 0, "Low": 1, "Medium": 2}`), all fairness confusion matrices and ordinal metrics map preparedness tiers to severity order:
$$\text{Low} = 0 < \text{Medium} = 1 < \text{High} = 2$$

- **Confusion Matrix Axes:** Always `["Low", "Medium", "High"]` (rows = ground-truth AHP tier, columns = surrogate predicted tier).
- **Ordinal MAE:** $\frac{1}{n}\sum_{i=1}^{n} |\hat{y}_{\text{ord}, i} - y_{\text{ord}, i}| \in [0, 2]$.
- **Mean Signed Ordinal Prediction Error:** $\frac{1}{n}\sum_{i=1}^{n} (\hat{y}_{\text{ord}, i} - y_{\text{ord}, i}) \in [-2, +2]$:
  - **Positive (`> 0`) $\rightarrow$ `OVERPREDICTION_OF_PREPAREDNESS`:** Model predicts higher preparedness than AHP truth (e.g., `Low` $\rightarrow$ `Medium`), **underestimating vulnerability** (safety-critical false optimism).
  - **Negative (`< 0`) $\rightarrow$ `UNDERPREDICTION_OF_PREPAREDNESS`:** Model predicts lower preparedness than AHP truth (conservative error).
  - **Zero (`0`) $\rightarrow$ `NEUTRAL`:** Balanced directional errors or zero errors.
- **Macro F1 Variants:** Both `macro_f1_present_classes` (mean F1 across true classes with `support > 0` in the slice) and `macro_f1_all_classes` (mean across all 3 canonical classes) are recorded, because slicing directly by `preparedness_tier` produces single-class groups where 2 classes have `support = 0`.

### 2.2 Confidence Intervals & Sample-Size Reliability Policy
- **Proportion CIs (`accuracy`, per-class `recall`):** Two-sided **95% Wilson score confidence intervals** (`wilson_confidence_interval`), returning `None` when denominator is `0`.
- **Ordinal Error CIs (`ordinal_mae`, `mean_signed_ordinal_error`):** **Deterministic 1,000-sample percentile bootstrap CIs** (`seed=42`, returning `None` for `N < 2`, and flagged `degenerate_constant` if all errors in a slice are identical).
- **Subgroup Reliability Classification (`DEFAULT_MIN_GROUP_SIZE = 30`):**
  - `EMPTY` (`N = 0`): Undefined metrics; preserved in tables, excluded from parity gaps.
  - `INSUFFICIENT_VERY_SMALL` (`1 <= N < 10`): Statistically unreliable; must **never** be interpreted as proof of fairness or unfairness; excluded from gating.
  - `SMALL_SAMPLE_WARNING` (`10 <= N < 30`): Carries wide statistical uncertainty; excluded from automated pass/fail parity gating.
  - `RELIABLE` (`N >= 30`): Eligible for overall group disparity gating (`accuracy`, `ordinal_mae`, signed bias); per-class `recall` inside a `RELIABLE` group is additionally checked against per-class `support >= 30` (`>= 10` minimum evaluable, `0` = `ZERO_SUPPORT`).

---

## 3. District, Tier, Demographic & Geographic Results

### 3.1 Held-Out Test Overall & District Performance (`test`, `N=282`)

| Group | `N` (% Share) | Accuracy (95% Wilson CI) | Present Macro F1 (3-Cls F1) | `Low` Support / Recall (95% CI) | Ordinal MAE (95% CI) | Signed Ordinal Error (95% CI) & Direction | Confusion Matrix `[[L],[M],[H]]` | Reliability |
|---|---:|---:|---:|---:|---:|---|---|---|
| **OVERALL (`test_all`)** | 282 (100.0%) | `0.9433` `[0.9098, 0.9648]` | `0.9060` (`0.9060`) | `23` / `0.7391` `[0.5353, 0.8745]` | `0.0567` `[0.0319, 0.0816]` | `+0.0071` `[-0.0213, +0.0319]` (`OVERPRED`) | `[[17,6,0],[2,164,3],[0,5,85]]` | `RELIABLE` |
| **Dakshina Kannada** | 59 (20.9%) | `0.9322` `[0.8382, 0.9733]` | `0.9322` (`0.6215`) | `0` / `N/A` *(ZERO_SUPPORT)* | `0.0678` `[0.0169, 0.1356]` | `0.0000` `[-0.0678, +0.0678]` (`NEUTRAL`) | `[[0,0,0],[0,27,2],[0,2,28]]` | `RELIABLE` *(no Low)* |
| **Udupi** | 31 (11.0%) | `0.9677` `[0.8381, 0.9943]` | `0.9350` (`0.6233`) | `0` / `N/A` *(ZERO_SUPPORT)* | `0.0323` `[0.0000, 0.0968]` | `-0.0323` `[-0.0968, 0.0000]` (`UNDERPRED`) | `[[0,0,0],[0,4,0],[0,1,26]]` | `RELIABLE` *(no Low)* |
| **Uttara Kannada** | 192 (68.1%) | `0.9427` `[0.9003, 0.9677]` | `0.9079` (`0.9079`) | `23` / `0.7391` `[0.5353, 0.8745]` | `0.0573` `[0.0260, 0.0885]` | `+0.0156` `[-0.0156, +0.0521]` (`OVERPRED`) | `[[17,6,0],[2,133,1],[0,2,31]]` | `RELIABLE` *(Low warn)* |

- **Per-Class Test Metrics (`Overall`):** `Low` (`n=23`, `P=0.8947`, `R=0.7391`, `F1=0.8095`); `Medium` (`n=169`, `P=0.9371`, `R=0.9704`, `F1=0.9535`); `High` (`n=90`, `P=0.9659`, `R=0.9444`, `F1=0.9551`). Zero 2-step errors (`Low <-> High = 0`).
- **Held-Out Test Inter-District Gaps (`N >= 30` districts):** Accuracy gap `0.0355` (`3.55 pp`); present-class Macro F1 gap `0.0271`; Ordinal MAE gap `0.0355` tiers; signed bias gap `0.0479` tiers; **Low-tier recall parity gap: `INSUFFICIENT_DATA`** (only Uttara Kannada has `Low` units in `test`).

### 3.2 Validation Split District Results (`val`, `N=282` — Kept Strictly Separate)

| District (`val`) | `N` (% Share) | Accuracy (95% CI) | Present Macro F1 | `Low` Support / Recall | Ordinal MAE | Signed Error | Reliability |
|---|---:|---:|---:|---:|---:|---:|---|
| **Dakshina Kannada** | 57 (20.2%) | `0.8421` `[0.7264, 0.9146]` | `0.8912` | `1` / `1.0000` *(very small)* | `0.1579` | `-0.0175` (`UNDERPRED`) | `RELIABLE` *(overall)* |
| **Udupi** | 43 (15.2%) | `0.9767` `[0.8794, 0.9959]` | `0.9685` | `0` / `N/A` | `0.0233` | `+0.0233` (`OVERPRED`) | `RELIABLE` *(overall)* |
| **Uttara Kannada** | 182 (64.5%) | `0.9615` `[0.9227, 0.9812]` | `0.9458` | `22` / `0.8636` *(19/22)* | `0.0385` | `+0.0055` (`OVERPRED`) | `RELIABLE` |

- **Critical Contrast:** On `val`, Dakshina Kannada accuracy drops to `0.8421` (`4` Medium$\rightarrow$High, `5` High$\rightarrow$Medium; Wilson CI `[0.7264, 0.9146]` overlaps `test` `[0.8382, 0.9733]`), creating a **validation inter-district accuracy gap of `0.1346` (`13.46 pp`)** and `ordinal_mae` gap of **`0.1346` tiers**, versus `0.0355` on `test`.

### 3.3 Preparedness Tiers & CVI Vulnerability Tiers (`test`, `N=282`)

Note that [unified_village_preparedness_v2.parquet](file:///home/bhavanish/cyclone-preparedness-assistant/data/processed/unified_village_preparedness_v2.parquet) defines both `preparedness_tier` (the classifier's 3-class AHP target) and `vulnerability_tier` (the 5-level CVI physical/social tier).

| Dimension / Slice | `N` (% Share) | Accuracy (95% CI) | Present Macro F1 | `Low` Support / Recall | Ordinal MAE | Signed Error & Direction | Reliability |
|---|---:|---:|---:|---:|---:|---|---|
| **AHP `preparedness_tier = Low`** | 23 (8.2%) | `0.7391` `[0.5353, 0.8745]` | `0.8500` *(single-class)* | `23` / `0.7391` | `0.2609` | `+0.2609` (`OVERPRED`) | `SMALL_SAMPLE_WARNING` |
| **AHP `preparedness_tier = Medium`** | 169 (59.9%) | `0.9704` `[0.9326, 0.9873]` | `0.9850` *(single-class)* | `0` / `N/A` | `0.0296` | `+0.0059` (`OVERPRED`) | `RELIABLE` |
| **AHP `preparedness_tier = High`** | 90 (31.9%) | `0.9444` `[0.8765, 0.9760]` | `0.9714` *(single-class)* | `0` / `N/A` | `0.0556` | `-0.0556` (`UNDERPRED`) | `RELIABLE` |
| **CVI `vulnerability_tier = Very Low`** | 211 (74.8%) | `0.9336` `[0.8917, 0.9601]` | `0.8903` | `22` / `0.7727` | `0.0664` | `+0.0095` (`OVERPRED`) | `RELIABLE` |
| **CVI `vulnerability_tier = Low`** | 20 (7.1%) | `0.9500` `[0.7639, 0.9911]` | `0.8857` | `0` / `N/A` | `0.0500` | `-0.0500` (`UNDERPRED`) | `SMALL_SAMPLE_WARNING` |
| **CVI `vulnerability_tier = Medium`** | 11 (3.9%) | `1.0000` `[0.7412, 1.0000]` | `1.0000` | `0` / `N/A` | `0.0000` | `0.0000` (`NEUTRAL`) | `SMALL_SAMPLE_WARNING` |
| **CVI `vulnerability_tier = High`** | 21 (7.4%) | `1.0000` `[0.8454, 1.0000]` | `1.0000` | `0` / `N/A` | `0.0000` | `0.0000` (`NEUTRAL`) | `SMALL_SAMPLE_WARNING` |
| **CVI `vulnerability_tier = Very High`** | 19 (6.7%) | `0.9474` `[0.7536, 0.9906]` | `0.6190` | `1` / `0.0000` *(0/1)* | `0.0526` | `+0.0526` (`OVERPRED`) | `SMALL_SAMPLE_WARNING` |

### 3.4 Train-Derived Demographic Quartiles (`test`, `N=282`)

Quartile cutpoints fitted strictly on `train` (`N=1,315`): `vulnerable_pop_share` (`sc_share + st_share`) `[0.0, 0.0028, 0.0722, 0.1512, 0.9888]`; `avg_household_size` `[0.0, 4.14, 4.51, 4.885, 10.0]`; `population` `[0.0, 262.0, 761.0, 2240.5, 19064.0]`.

| Demographic Quartile Dimension | Slice | `N` (% Share) | Accuracy (95% CI) | Present Macro F1 | `Low` Support / Recall | Ordinal MAE | Signed Error | Reliability |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`vulnerable_pop_share` (SC+ST)** | `Q1_lowest` | 69 (24.5%) | `0.9275` `[0.8413, 0.9687]` | `0.8739` | `7` / `0.7143` | `0.0725` | `+0.0145` | `RELIABLE` *(Low small)* |
| *(acc gap: `0.0685`, ord gap: `0.0685`)* | `Q2_low_mid` | 82 (29.1%) | `0.9878` `[0.9341, 0.9978]` | `0.9910` | `3` / `1.0000` | `0.0122` | `-0.0122` | `RELIABLE` *(Low small)* |
| | `Q3_mid_high` | 62 (22.0%) | `0.9194` `[0.8247, 0.9651]` | `0.8427` | `4` / `0.5000` | `0.0806` | `+0.0161` | `RELIABLE` *(Low small)* |
| | `Q4_highest` | 69 (24.5%) | `0.9275` `[0.8413, 0.9687]` | `0.9031` | `9` / `0.7778` | `0.0725` | `+0.0145` | `RELIABLE` *(Low small)* |
| **`avg_household_size`** | `Q1_lowest` | 71 (25.2%) | `0.9155` `[0.8276, 0.9607]` | `0.8813` | `10` / `0.7000` | `0.0845` | `+0.0282` | `RELIABLE` *(Low small)* |
| *(acc gap: `0.0698`, ord gap: `0.0698`)* | `Q2_low_mid` | 68 (24.1%) | `0.9853` `[0.9213, 0.9974]` | `0.9876` | `5` / `1.0000` | `0.0147` | `-0.0147` | `RELIABLE` *(Low small)* |
| | `Q3_mid_high` | 78 (27.7%) | `0.9487` `[0.8754, 0.9799]` | `0.8628` | `4` / `0.5000` | `0.0513` | `0.0000` | `RELIABLE` *(Low small)* |
| | `Q4_highest` | 65 (23.0%) | `0.9231` `[0.8322, 0.9667]` | `0.8736` | `4` / `0.7500` | `0.0769` | `+0.0154` | `RELIABLE` *(Low small)* |
| **`population`** | `Q1_lowest` | 82 (29.1%) | `0.9268` | `0.8961` | — | `0.0732` | `+0.0244` | `RELIABLE` |
| *(acc gap: `0.0429`)* | `Q2_low_mid` | 67 (23.8%) | `0.9403` | `0.8837` | — | `0.0597` | `0.0000` | `RELIABLE` |
| | `Q3_mid_high` | 66 (23.4%) | `0.9697` | `0.8738` | — | `0.0303` | `0.0000` | `RELIABLE` |
| | `Q4_highest` | 67 (23.8%) | `0.9403` | `0.9306` | — | `0.0597` | `0.0000` | `RELIABLE` |

### 3.5 Geographic & Operational Categories (`test`, `N=282`)

| Dimension | Category | `N` (% Share) | Accuracy (95% CI) | Present Macro F1 | `Low` Support / Recall | Ordinal MAE | Signed Error | Reliability |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`coastal_proximity_zone`** | `Coastal_<5km` | 42 (14.9%) | `0.9286` `[0.8099, 0.9754]` | `0.5802` | `1` / `0.0000` | `0.0714` | `-0.0238` | `RELIABLE` *(Low=1)* |
| | `NearCoast_5-15km` | 42 (14.9%) | `0.9762` `[0.8768, 0.9958]` | `0.9816` | `1` / `1.0000` | `0.0238` | `+0.0238` | `RELIABLE` *(Low=1)* |
| | `Inland_>=15km` | 198 (70.2%) | `0.9394` `[0.8971, 0.9650]` | `0.8956` | `21` / `0.7619` | `0.0606` | `+0.0101` | `RELIABLE` |
| **`unit_type`** | `VILLAGE` | 84 (29.8%) | `0.9405` `[0.8681, 0.9743]` | `0.9324` | `0` / `N/A` | `0.0595` | `-0.0119` | `RELIABLE` |
| | `TOWN` | 6 (2.1%) | `1.0000` `[0.6097, 1.0000]` | `1.0000` | `0` / `N/A` | `0.0000` | `0.0000` | `INSUFFICIENT_VERY_SMALL` |
| | `MISSING` *(all UK)* | 192 (68.1%) | `0.9427` `[0.9003, 0.9677]` | `0.9079` | `23` / `0.7391` | `0.0573` | `+0.0156` | `RELIABLE` |
| **`cluster_assignment_status`** | `ASSIGNED` *(DK+Udupi)* | 90 (31.9%) | `0.9444` `[0.8765, 0.9760]` | `0.9406` | `0` / `N/A` | `0.0556` | `-0.0111` | `RELIABLE` |
| | `UNASSIGNED_OUT_OF_STUDY_AREA` | 192 (68.1%) | `0.9427` `[0.9003, 0.9677]` | `0.9079` | `23` / `0.7391` | `0.0573` | `+0.0156` | `RELIABLE` |
| **`tauktae_affected`** | `Affected` | 26 (9.2%) | `0.9615` `[0.8111, 0.9932]` | `0.9175` | `0` / `N/A` | `0.0385` | `-0.0385` | `SMALL_SAMPLE_WARNING` |
| | `Not_Affected` | 256 (90.8%) | `0.9414` `[0.9056, 0.9642]` | `0.9041` | `23` / `0.7391` | `0.0586` | `+0.0117` | `RELIABLE` |

---

## 4. Intersectional Results (`test`, `N=282`)

### 4.1 District × AHP `preparedness_tier` (All 9 Cells Preserved)

| Intersection Cell | `N` (% Test) | Accuracy / Tier Recall (95% CI) | Confusion Row `[Low, Med, High]` | Ordinal MAE | Signed Ordinal Error | Reliability Status |
|---|---:|---:|---|---:|---:|---|
| `Dakshina Kannada \| Low` | **0** (0.0%) | `N/A` | `[0, 0, 0]` | `N/A` | `N/A` | **`EMPTY`** *(excluded)* |
| `Dakshina Kannada \| Medium` | 29 (10.3%) | `0.9310` `[0.7804, 0.9809]` | `[0, 27, 2]` | `0.0690` | `+0.0690` (`OVERPRED`) | `SMALL_SAMPLE_WARNING` *(N=29 < 30)* |
| `Dakshina Kannada \| High` | 30 (10.6%) | `0.9333` `[0.7868, 0.9815]` | `[0, 2, 28]` | `0.0667` | `-0.0667` (`UNDERPRED`) | `RELIABLE` |
| `Udupi \| Low` | **0** (0.0%) | `N/A` | `[0, 0, 0]` | `N/A` | `N/A` | **`EMPTY`** *(excluded)* |
| `Udupi \| Medium` | 4 (1.4%) | `1.0000` `[0.5101, 1.0000]` | `[0, 4, 0]` | `0.0000` | `0.0000` (`NEUTRAL`) | **`INSUFFICIENT_VERY_SMALL`** |
| `Udupi \| High` | 27 (9.6%) | `0.9630` `[0.8172, 0.9934]` | `[0, 1, 26]` | `0.0370` | `-0.0370` (`UNDERPRED`) | `SMALL_SAMPLE_WARNING` *(N=27 < 30)* |
| **`Uttara Kannada \| Low`** | **23** (8.2%) | **`0.7391` `[0.5353, 0.8745]`** | **`[17, 6, 0]`** | **`0.2609`** | **`+0.2609` (`OVERPRED`)** | **`SMALL_SAMPLE_WARNING` *(only Low group)*** |
| `Uttara Kannada \| Medium` | 136 (48.2%) | `0.9779` `[0.9372, 0.9925]` | `[2, 133, 1]` | `0.0221` | `-0.0074` (`UNDERPRED`) | `RELIABLE` |
| `Uttara Kannada \| High` | 33 (11.7%) | `0.9394` `[0.8039, 0.9832]` | `[0, 2, 31]` | `0.0606` | `-0.0606` (`UNDERPRED`) | `RELIABLE` |

### 4.2 District × CVI `vulnerability_tier` (`test`, All 15 Cells Audited)
Only `2` of `15` cells meet `N >= 30`: `Uttara Kannada | Very Low` (`N=173`, `acc=0.9422`, `ord_mae=0.0578`, `bias=+0.0116`) and `Dakshina Kannada | Very Low` (`N=37`, `acc=0.8919`, `ord_mae=0.1081`, `bias=0.0000`). The remaining `13` cells consist of `6` empty (`N=0`) cells, `3` `INSUFFICIENT_VERY_SMALL` cells (`Udupi | Very Low N=1`, `Udupi | Low N=8`, `Uttara Kannada | Very High N=8`), and `4` `SMALL_SAMPLE_WARNING` cells (`N=10..12`). Notably, `Uttara Kannada | Very High` (`N=8`) contains `1` `Low`-preparedness unit misclassified upward (`bias=+0.1250`), though `N=8` is too small for statistical generalization.

---

## 5. Sample-Size Limitations

1. **Zero/Near-Zero `Low` Preparedness Outside Uttara Kannada:** Across the entire `1,879`-unit dataset, Udupi has `0` `Low`-preparedness units and Dakshina Kannada has only `2` (`1` train, `1` val, `0` test). Any claim of inter-district `Low`-tier fairness or unfairness between DK/Udupi and Uttara Kannada would be statistically fabricated.
2. **Small Intersectional & Town Slices:** `TOWN` (`N=6`), `Udupi | Medium` (`N=4`), `Coastal_<5km` `Low` (`N=1`), and `Tauktae Affected` (`N=26`) fall below `N=30`, yielding Wilson CI half-widths up to `±0.49` (`[0.5101, 1.0000]`).
3. **Validation vs. Test Volatility at District `N ~ 43–59`:** DK accuracy shifts from `0.8421` on `val` (`N=57`) to `0.9322` on `test` (`N=59`) purely from `9` vs `4` boundary-adjacent errors (`Medium <-> High`), showing ~`±10 pp` binomial sampling variance at `N ~ 50`.

---

## 6. Uttara Kannada Representation & K-Means Coverage Analysis

### 6.1 Uttara Kannada Representation Across Splits

| Split | Dakshina Kannada | Udupi | Uttara Kannada | Total | UK Population Share | UK Share of `Low`-Tier Units |
|---|---:|---:|---:|---:|---:|---:|
| **Train** | 253 | 179 | 883 | 1,315 | `67.15%` | `99.08%` (`108/109`) |
| **Validation** | 57 | 43 | 182 | 282 | `64.54%` | `95.65%` (`22/23`) |
| **Test** | 59 | 31 | 192 | 282 | `68.09%` | **`100.00%` (`23/23`)** |
| **Full Dataset** | **369** | **253** | **1,257** | **1,879** | **`66.90%`** | **`98.71%` (`153/155`)** |

### 6.2 K-Means Coverage & `unit_type` Missingness

| District | `ASSIGNED` (Full / Test) | `UNASSIGNED_OUT_OF_STUDY_AREA` (Full / Test) | `unit_type`: `VILLAGE` / `TOWN` / `MISSING` (Full) |
|---|---:|---:|---:|
| **Dakshina Kannada** | `369` / `59` | `0` / `0` | `330` / `39` / `0` |
| **Udupi** | `253` / `31` | `0` / `0` | `233` / `20` / `0` |
| **Uttara Kannada** | **`0` / `0`** | **`1,257` / `192`** | `0` / `0` / **`1,257`** |

### 6.3 Impact of Unassigned Units on Downstream Predictions & Fallback Behavior
1. **Priority Banding Unaffected by K-Means Exclusion:** [decision_matrix.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/integration/decision_matrix.py) routes all `1,257` `UNASSIGNED_OUT_OF_STUDY_AREA` units via deterministic AHP scores and 3-trigger domain-deficit fallback (`dist_coast_km < 5.0`, `score_shelters < 20.0`, `score_medical < 35.0`), placing unassigned Uttara Kannada units into `BAND_1_CRITICAL` (`153`), `BAND_2_SPECIALIZED` (`686`), `BAND_3_MODERATE` (`211`), and `BAND_4_ADEQUATE` (`207`)—versus `ASSIGNED` (`2`, `143`, `88`, `389`).
2. **ML Surrogate Precedence vs. Raw-Feature Vulnerability:** Because all `23` held-out `Low` units lie inside `UNASSIGNED_OUT_OF_STUDY_AREA` and `6/23` (`26.1%`, `ord_bias = +0.2609`) are misclassified upward to `Medium`, `POST /api/models/predict` ([models.py#L166-L172](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/models.py#L166-L172)) relies strictly on deterministic `area_id` lookup to enforce the non-downgrading AHP precedence mandate. When raw `features` are passed without `area_id`, no AHP safeguard triggers.

---

## 7. Review of `inter_district_mae_gap_max: 5.0` & Proposed Fairness Gate Design (Design Only — Not Activated)

### 7.1 Assessment of Existing Config Key
- `configs/model_quality_gates.json#L22` defines `"inter_district_mae_gap_max": 5.0`, which is **unused** across `src/models/quality_checks.py`, `src/evaluation/model_quality_pipeline.py`, and CI tests.
- Furthermore, an MAE gap of `5.0` belongs to a `0–100` continuous `preparedness_score` regressor, whereas `village-preparedness-classifier` outputs discrete tiers in `ORDINAL_ENCODING = {"Low": 0, "Medium": 1, "High": 2}`, where the theoretical maximum ordinal MAE gap is `2.0`.

### 7.2 Proposed Classifier-Native Quality Gates & Dry-Run Results (`enforcement_active = False`)

**Decision Semantics:** Every check resolves to **`PASS`**, **`FAIL`**, or **`INSUFFICIENT_DATA`**. Districts must meet `N >= 30` for overall parity gates (`>= 2` eligible districts required), and class-level `Low` checks require `Low support >= 20` (`>= 2` qualifying districts for parity; otherwise **`INSUFFICIENT_DATA`** instead of fabricating a zero-error gap or failing on `0` samples).

| Proposed Gate | Proposed Threshold | Eligible Rule | Validation Dry-Run (`N=282`) | Held-Out Test Dry-Run (`N=282`) |
|---|---|---|---|---|
| `inter_district_accuracy_gap_max` | `<= 0.08` | `max(acc) - min(acc)`, districts `N >= 30` | **`FAIL`** (`0.1346`; DK `0.8421` vs Udupi `0.9767`) | **`PASS`** (`0.0355`) |
| `inter_district_ordinal_mae_gap_max` | `<= 0.10` tiers | `max(ord_mae) - min(ord_mae)`, `N >= 30` | **`FAIL`** (`0.1346`; DK `0.1579` vs Udupi `0.0233`) | **`PASS`** (`0.0355`) |
| `district_signed_overprediction_bias_max` | `<= +0.10` tiers | `max(mean_signed_ordinal_error)`, `N >= 30` | **`PASS`** (`+0.0233`) | **`PASS`** (`+0.0156`) |
| `district_low_tier_recall_floor` | `>= 0.70` | `min(Low recall)`, `Low support >= 20` | **`PASS`** (`0.8636`, UK `n=22`) | **`PASS`** (`0.7391`, UK `n=23`) |
| `inter_district_low_recall_gap_max` | `<= 0.15` | `>= 2` districts with `Low support >= 20` | **`INSUFFICIENT_DATA`** *(DK `1`, Udupi `0`)* | **`INSUFFICIENT_DATA`** *(DK `0`, Udupi `0`)* |
| `demographic_quartile_accuracy_gap_max` | `<= 0.10` | `vulnerable_pop_share` quartiles `N >= 30` | **`PASS`** (`0.0530`) | **`PASS`** (`0.0685`) |

### 7.3 Validation Calibration Suitability
- **Suitable for District-Wide Overall Calibration:** Validation (`N=282`) satisfies `N >= 30` in all three districts (`DK=57`, `Udupi=43`, `UK=182`) and all four `vulnerable_pop_share` quartiles, permitting threshold calibration without peeking at `test`. Crucially, validation revealed DK `0.8421` vs Udupi `0.9767` (`13.46 pp` gap), indicating future gate design should either calibrate using cross-validated folds or statistical CI overlap rather than an unadjusted `0.08` point-estimate cutoff on `N ~ 45–60` district slices.
- **Not Suitable for District `Low`-Tier Recall Parity:** Validation (`DK Low=1`, `Udupi Low=0`) lacks `Low` representation outside Uttara Kannada.

---

## 8. Test Verification Results

- **Fairness Evaluation Unit & Integration Tests:** `.venv/bin/pytest -v tests/test_fairness_evaluation.py -W ignore::DeprecationWarning -W ignore::UserWarning` $\rightarrow$ **`9 passed in 7.19s`** (covering normal subgroup calculations, empty `N=0` groups, single-class groups, missing `NaN`/`None` category normalization, `<10`/`10–29`/`>=30` sample warnings, ordinal error direction, Wilson & bootstrap CI behavior, deterministic repeated execution, and split/quartile isolation).
- **Combined 10-File Regression Run:** `.venv/bin/pytest -q -W ignore tests/test_fairness_evaluation.py tests/test_model_quality_gates.py tests/test_phase3_retraining_and_challenger.py tests/test_model_quality.py tests/test_model_integrity_and_safeguards.py tests/test_local_model_registry.py tests/test_phase3_performance_degradation.py tests/test_data_consistency_phase4_4_1.py tests/test_decision_engine.py tests/test_decision_support.py` $\rightarrow$ **`121 passed`** (exit code `0`).

---

## 9. Remaining Limitations

1. **Structural Geographic Class Imbalance:** `Low`-preparedness units remain near-absent in Dakshina Kannada and Udupi; no resampling or re-evaluation change in B2B1 resolves the underlying regional disparity in ground-truth `Low` labels.
2. **Upstream Dataset Lineage Unchanged:** `modelling_dataset.parquet` (`1,879 × 33`) regeneration remains undocumented locally (deferred to subsequent governance/lineage workstreams).
3. **Evaluation & Design Only:** No model hyperparameters, thresholds, `configs/model_quality_gates.json`, or `QualityGateRunner` promotion gates were altered or activated in B2B1.
