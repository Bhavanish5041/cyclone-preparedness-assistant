# B6 — Production Deployment & Experimentation Report

**Workstream:** B6 — Production Deployment and Experimentation  
**System:** Cyclone Preparedness Assistant  
**Assessment Date:** 2026-12-02  
**Branch / HEAD:** `integration/phase3-monitoring` @ `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6`  
**Production Safety State:** Zero live deployments executed; fail-closed `AUTO_CD_ENABLED` guard in `.github/workflows/manual-deploy.yml` preserved (`disabled unless AUTO_CD_ENABLED == 'true'`); existing Docker containers and persistent volumes undisturbed; active champion `village-preparedness-classifier:v1.0.0` preserved.

---

## 1. Architecture Summary: Implemented vs. Simulated vs. Maintenance-Gated

| Capability | Implemented in Repository (Code & Config Verified) | Simulated / Test-Verified Locally | Requires Approved Maintenance Window |
|---|---|---|---|
| **Blue-Green Deployment** | [`docker-compose.blue-green.yml`](file:///home/bhavanish/cyclone-preparedness-assistant/docker-compose.blue-green.yml), [`deployment/nginx/nginx.blue-green.conf`](file:///home/bhavanish/cyclone-preparedness-assistant/deployment/nginx/nginx.blue-green.conf), `upstream_{blue,green}.inc`, [`src/deployment/blue_green.py`](file:///home/bhavanish/cyclone-preparedness-assistant/src/deployment/blue_green.py), [`scripts/blue_green_release.py`](file:///home/bhavanish/cyclone-preparedness-assistant/scripts/blue_green_release.py) | `docker compose ... config` validation + `BlueGreenReleaseController` cutover (`blue -> green`), mutable tag rejection, unhealthy standby abort, post-switch automatic revert, and manual rollback via `tmp_path` & CLI `--simulate` | Standing up `docker-compose.blue-green.yml` slots alongside existing `cyclone_internal_net` and external persistent volumes |
| **Gated A/B Testing** | `ABExperimentManager` in [`src/models/lifecycle.py`](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/lifecycle.py) | SHA-256 checksum & `quality_gate_status == "PASS"` pre-gate enforcement, deterministic bucket routing across 250 synthetic subjects (`~20%`), prediction logging with Champion `v1.0.0` & Challenger `v1.1.0-candidate`, and clean termination restoring 100% Champion traffic | Enabling an A/B experiment configuration inside live API routing with operator sign-off |
| **Champion / Challenger Gates** | `evaluate_promotion_eligibility` & `promote_verified_candidate` in [`src/models/lifecycle.py`](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/lifecycle.py) integrating `LocalModelRegistry`, [`configs/model_quality_gates.json`](file:///home/bhavanish/cyclone-preparedness-assistant/configs/model_quality_gates.json), and B2B2 `evaluate_container_fairness_shadow_gates` | Verified insufficient-sample rejection (`INSUFFICIENT_DATA`), shadow fairness preservation (`shadow_mode=True, promotion_blocking=False`), mandatory human sign-off guard, and end-to-end promotion on isolated `tmp_path` registry copies | Human governance sign-off to promote any future challenger in `models/model_registry.json` |
| **Checksum-Verified Model Rollback** | `rollback_to_verified_champion` in [`src/models/lifecycle.py`](file:///home/bhavanish/cyclone-preparedness-assistant/src/models/lifecycle.py) + `LocalModelRegistry.rollback_model` | Verified SHA-256 + `size_bytes` enforcement before rollback activation, refusal on corrupted checksum (`OUTCOME_FAILED_UNVERIFIED_TARGET`) and unhealthy container (`ROLLBACK_FAILED_UNHEALTHY_TARGET`), and audit logging on healthy rollback back to `v1.0.0` | Reloading live `cyclone-api` after any future production model version change |

---

## 2. Blue-Green Deployment Design

1. **Zero-Disruption Persistent Monitoring & Storage:** [`docker-compose.blue-green.yml`](file:///home/bhavanish/cyclone-preparedness-assistant/docker-compose.blue-green.yml) mounts existing external persistent volumes (`cyclone_wandb_cache`, `cyclone_monitoring_reports`, `cyclone_prometheus_data`, `cyclone_grafana_data`) and joins existing `cyclone_internal_net` without recreating or restarting monitoring services (`prometheus`, `grafana`).
2. **Standby Deployment & Health Gate:** [`src/deployment/blue_green.py`](file:///home/bhavanish/cyclone-preparedness-assistant/src/deployment/blue_green.py) enforces immutable release tags (`sha-...` or semver via `is_immutable_image_tag()`), deploys exclusively to the standby slot (`blue` or `green`), verifies both `/health` (`dataset_loaded=True`, `model_loaded=True`) and `/ready`, and **aborts without touching traffic** (`ABORTED_UNHEALTHY_STANDBY`) if standby probes fail.
3. **Atomic Nginx Upstream Switch & Automatic Revert:** Traffic switching updates `upstream_slot.inc` ([`upstream_blue.inc`](file:///home/bhavanish/cyclone-preparedness-assistant/deployment/nginx/upstream_blue.inc) $\leftrightarrow$ [`upstream_green.inc`](file:///home/bhavanish/cyclone-preparedness-assistant/deployment/nginx/upstream_green.inc)) cleanly while keeping the previous healthy container warm for instant `rollback_traffic()`. If post-switch routed verification fails, the controller automatically reverts the upstream file (`ROLLED_BACK_AUTOMATICALLY`).

---

## 3. Controlled A/B Testing & Champion/Challenger Governance

1. **Strict Gate Preconditions (`ABExperimentManager`):** Candidates cannot enter A/B traffic unless **both** cryptographic artifact checks (`validate_artifacts` SHA-256 + `size_bytes`) **and** `quality_gate_status == "PASS"` hold (`ExperimentGateError` otherwise).
2. **Deterministic Assignment:** Subject keys map deterministically via SHA-256 (`int(sha256(f"{experiment_id}:{subject_key}")[:8], 16) % 10000`) to `champion` or `challenger` (`<= 50%` cap), and outcomes are logged as anonymized JSONL records (`subject_sha256_prefix`, `model_version`, `predicted_tier`, `ahp_agreement`, `latency_ms`) with zero PII.
3. **Explicit Promotion Criteria & Insufficient-Data Guard:**
   - Core quantitative thresholds (`accuracy >= 0.85`, `macro_f1 >= 0.80`, `weighted_f1 >= 0.85`, `low_tier_recall >= 0.70`), sample sufficiency (`val_samples >= 30`, `test_samples >= 30`), artifact integrity (`VALID`), non-blocking B2B2 shadow fairness (`shadow_mode=True, promotion_blocking=False`), and explicit human sign-off (`explicit_human_approval=True`) are all required. Insufficient data explicitly resolves to `PROMOTION_BLOCKED_INSUFFICIENT_DATA` rather than passing silently.
4. **Verified Model Rollback:** `rollback_to_verified_champion()` validates SHA-256 checksums/sizes and optional target container health **before** updating `active_version`, preserving a structured audit entry of `from_version`, `to_version`, `reason`, `author`, and `outcome`.

---

## 4. Verification Summary & Protected Repository State

- **`docker compose -f docker-compose.blue-green.yml config -q`:** Passed (exit code `0`).
- **Blue-Green CLI Simulation (`scripts/blue_green_release.py --simulate --image-tag sha-62c070d`):** Passed (`CUTOVER_SUCCEEDED` `blue -> green`, followed by `ROLLBACK_SUCCEEDED` `green -> blue`).
- **Automated B6 & Cross-Workstream Regression Suite:** Executed cleanly post-final edit in [`tests/test_b6_deployment_and_experimentation.py`](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_b6_deployment_and_experimentation.py) alongside deployment, quality-gate, challenger, registry, monitoring, privacy, explainability, and protected O1 routing suites.
- **Unmodified Production Controls:** `.github/workflows/manual-deploy.yml` (fail-closed `vars.AUTO_CD_ENABLED == 'true'` guard), `.env`, `models/model_registry.json` (`v1.0.0` active champion), `src/assistant/llm/orchestrator.py`, `tests/test_slm_sprint2_routing.py`, running containers, and Docker volumes remain completely untouched.
