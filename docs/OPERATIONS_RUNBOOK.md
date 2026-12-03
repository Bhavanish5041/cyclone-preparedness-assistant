# Cyclone Preparedness Assistant — MLOps Operations Runbook

**Target Stack:** FastAPI (`cyclone-api`), Prometheus (`cyclone-prometheus`), Grafana (`cyclone-grafana`), React/Nginx (`cyclone-frontend` / `cyclone-nginx`), Streamlit (`cyclone-dashboard`).  
**Release Scope Note:** Local SLM / Host Ollama (`127.0.0.1:11434`) is temporarily excluded from the current demonstration and release CI scope (`CYCLONE_SLM_ENABLED=false`, deterministic tool-grounded assistant active; SLM artifacts/tests preserved).

---

## 1. Routine Health, Integrity & Provenance Checks (Read-Only Safe)

```bash
# 1. Verify active model registry checksums & Ollama digest parity
.venv/bin/python scripts/model_registry_cli.py validate

# 2. Verify all 14 interim/processed dataset SHA-256s, sizes, shapes, and lineage dependencies
.venv/bin/python scripts/reproduce_processed_datasets.py --verify-manifest

# 3. Verify live stack health endpoints & Prometheus scrape target
curl -sf http://127.0.0.1:8000/health
curl -sf http://127.0.0.1:8000/ready
curl -sf http://127.0.0.1:9090/api/v1/targets | grep -q '"health":"up"'
curl -sf http://127.0.0.1:3000/api/health

# 4. Validate Prometheus alert rules & run non-disruptive unit tests
docker exec cyclone-prometheus promtool check rules /etc/prometheus/alerts.yml
cat monitoring/prometheus/alerts.test.yml | docker exec -i cyclone-prometheus sh -c \
  'cat > /tmp/alerts.test.yml && promtool test rules /tmp/alerts.test.yml; rc=$?; rm -f /tmp/alerts.test.yml; exit $rc'
```

---

## 2. Privacy Governance, Retention & DSR Operations (`/api/privacy/*`)

All `/api/privacy/*` routes enforce fail-closed RBAC (`PRIVACY_OFFICER_TOKEN` or `MLOPS_ADMIN_TOKEN` via `X-Privacy-Token`, `X-Admin-Token`, or `Authorization: Bearer`). When unconfigured, endpoints return HTTP `403`.

- **Inspect Data Inventory:** `GET /api/privacy/inventory`
- **Preview Retention Expirations (Non-Destructive):** `GET /api/privacy/retention`
- **Purge Expired Operational Artifacts Only (`logs/`, `reports/slm_evaluation/runs/`, `reports/model_monitoring/`):**
  `POST /api/privacy/retention/enforce` with `{"dry_run": false}` (`data/` and `models/` are permanently guarded by `_PROTECTED_IMMUTABLE_ROOTS`).
- **Process a Data Subject Request:** `POST /api/privacy/dsr` (`request_type`: `"access" | "correction" | "deletion"`, `subject_scope`: `"chat_session" | "operational_logs" | "public_statistical_dataset" | "all"`). Never supply or store additional citizen PII.

---

## 3. Model Lifecycle: Explainability, A/B Testing, Promotion & Rollback

- **Regenerate Global/Local SHAP & Fallback Artifacts:**
  `.venv/bin/python scripts/generate_b5_explainability_artifacts.py`
- **Run Champion/Challenger & Fairness Validation (Non-Blocking Shadow Mode):**
  `.venv/bin/python scripts/run_fairness_shadow_gates.py`
- **Gated Candidate Promotion (`src/models/lifecycle.py`):**
  Candidates require (`a`) 100% `VALID` artifact SHA-256 + byte size checks, (`b`) passing thresholds in `configs/model_quality_gates.json`, (`c`) integer `val_samples >= 30` and `test_samples >= 30` (`INSUFFICIENT_DATA` never auto-passes), (`d`) non-blocking shadow fairness review, and (`e`) explicit human sign-off (`explicit_human_approval=True`, `approved_by=...`).
- **A/B Experimentation (`ABExperimentManager`):**
  Pre-checks candidate SHA-256s + `quality_gate_status == "PASS"` before routing; `terminate_experiment()` restores `100%` Champion traffic immediately.
- **Model Rollback (`rollback_to_verified_champion`):**
  Cryptographically verifies rollback target SHA-256/size and health before updating `active_version`, aborting cleanly on `OUTCOME_FAILED_UNVERIFIED_TARGET` or `ROLLBACK_FAILED_UNHEALTHY_TARGET`.

---

## 4. Blue-Green Cutover & Rollback Procedures (Maintenance Window Only)

```bash
# 1. Always run an isolated simulation first (no Docker side effects)
.venv/bin/python scripts/blue_green_release.py --simulate --image-tag sha-<commit>

# 2. Validate Blue-Green Compose manifest against pinned immutable images
API_BLUE_IMAGE=cyclone-assistant-api:sha-<old> \
API_GREEN_IMAGE=cyclone-assistant-api:sha-<new> \
FRONTEND_IMAGE=cyclone-assistant-frontend:sha-<new> \
docker compose -f docker-compose.blue-green.yml config -q
```

**Emergency Host Rollback (if container stack outage occurs):** `scripts/rollback_to_host.sh` restores systemd `cyclone-api.service` + `cyclone-nginx` + `cyclone-tunnel.service`. Auto-CD remains disabled (`vars.AUTO_CD_ENABLED == 'true'` guard in `.github/workflows/manual-deploy.yml`).
