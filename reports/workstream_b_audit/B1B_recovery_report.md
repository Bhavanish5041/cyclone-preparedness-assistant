# Workstream B1B — Controlled Local Production Recovery Report

**Execution Date:** 2026-12-02  
**Branch:** `integration/phase3-monitoring`  
**Git HEAD:** `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6` (`62c070d`)  
**Mode:** Controlled local recovery (zero commits, pushes, merges, rebases, branch switches, external deployments, or Cloudflare Tunnel modifications).

> **Strict Confidentiality Notice:** No passwords, API keys, or administrative tokens are printed or stored in this report.

---

## 1. Changes Made and Exact Files Affected

All edits were strictly scoped to B1B observability recovery, container packaging completeness, localhost port hardening, Nginx `/metrics` protection, and `POST /api/mlops/slm/evaluations/run` authentication:

| File | Change Summary | Tracked / Untracked |
|---|---|---|
| `api/routers/slm.py` | Added fail-closed `require_mlops_admin_token()` dependency (`secrets.compare_digest` against `MLOPS_ADMIN_TOKEN` via `X-Admin-Token` or `Authorization: Bearer`) on `POST /api/mlops/slm/evaluations/run`. | Tracked (`M`) |
| `tests/test_slm_mlops_api.py` | Added `test_slm_evaluation_trigger_requires_admin_token` verifying `403` (unconfigured), `401` (missing/wrong token), and `202` (valid Bearer token, mocked manager). | Tracked (`M`) |
| `Dockerfile.api` | Added `COPY configs/model_quality_gates.json` and `COPY data/benchmarks/slm_benchmark_v1.json` so SLM drift priors and evaluation schemas exist inside the API container. | Tracked (`M`) |
| `docker-compose.yml` | Bound `api` (`${API_BIND_HOST:-127.0.0.1}:${API_PORT:-8000}:8000`) and `dashboard` (`${DASHBOARD_BIND_HOST:-127.0.0.1}:${DASHBOARD_PORT:-8501}:8501`) to loopback by default; passed `MLOPS_ADMIN_TOKEN=${MLOPS_ADMIN_TOKEN:-}` to `api`. | Tracked (`M`) |
| `deployment/nginx/nginx.conf` | Added `location = /metrics` routing loopback/Docker-internal requests to `http://127.0.0.1:8000/metrics` while blocking Cloudflare-forwarded requests (`CF-Connecting-IP`, `CF-Ray`, `X-Forwarded-For` $\rightarrow$ `403`) and non-local IPs (`deny all`). | Tracked (`M`) |
| `deployment/nginx/nginx.container.conf` | Added matching `location = /metrics` rule proxying internal traffic to `$api_upstream/metrics` with identical public/Cloudflare denial. | Tracked (`M`) |
| `.env.example` | Added non-secret placeholder keys (`API_BIND_HOST`, `DASHBOARD_BIND_HOST`, `MLOPS_ADMIN_TOKEN`, `GRAFANA_BIND_HOST`, `GRAFANA_PORT`, `GRAFANA_ADMIN_USER`, `GRAFANA_ADMIN_PASSWORD`, `PROMETHEUS_BIND_HOST`, `PROMETHEUS_PORT`). | Tracked (`M`) |
| `.env` | Added locally generated `GRAFANA_ADMIN_PASSWORD`, `MLOPS_ADMIN_TOKEN`, `GRAFANA_ADMIN_USER=admin`, `API_BIND_HOST=127.0.0.1`, `DASHBOARD_BIND_HOST=127.0.0.1` (`chmod 600`; gitignored). | Gitignored |

---

## 2. Services Restarted or Recreated

| Service / Container | Action Taken | Rationale | Unrelated Services Untouched |
|---|---|---|---|
| `cyclone-api` | Recreated via `docker compose up -d --no-deps --force-recreate api` | Replaced stale `2026-11-11` image with `cyclone-assistant-api:b1b-62c070d` (`77acd4e1b3cd`) and applied `127.0.0.1:8000` bind + `MLOPS_ADMIN_TOKEN`. | `cyclone-frontend` untouched |
| `cyclone-prometheus` | Recreated via `docker compose up -d --no-deps --force-recreate prometheus` | Mounted `monitoring/prometheus/alerts.yml` (previously unmounted) and enforced `127.0.0.1:9090` bind. | `cyclone-ollama-bridge.service` untouched (`active`) |
| `cyclone-grafana` | Created and started via `docker compose up -d --no-deps grafana` | Restored Grafana (`grafana/grafana:13.3.1`) on `127.0.0.1:3000` with provisioned datasource/dashboard. | `cyclone-tunnel.service` untouched (`active`) |
| `cyclone-dashboard` | Recreated via `docker compose up -d --no-deps --force-recreate dashboard` | Restricted host bind from `0.0.0.0:8501` to `127.0.0.1:8501` using existing `cyclone-assistant-dashboard:latest` image. | — |
| `cyclone-nginx` | Validated (`nginx -t`) & hot-reloaded (`nginx -s reload`) | Kept standalone `cyclone-nginx` as port `80` owner with zero container replacement and active `/metrics` protection. | — |

Rollback backup tags created prior to cutover:
- `cyclone-assistant-api:b1b-pre-recovery` (`d4479245eeb1`)
- `cyclone-assistant-dashboard:b1b-pre-recovery` (`d359ec7b0ac1`)

---

## 3. API Image Source Revision and Build Verification

1. **Isolated Worktree Build:**
   - Created detached worktree at `/tmp/cyclone-b1b-worktree-62c070d` pinned to exact commit `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6`.
   - Copied only the two scoped B1B API files (`Dockerfile.api`, `api/routers/slm.py`) into the worktree; verified `git diff --name-only` listed solely those two files.
   - Verified Git LFS hydration in the worktree (`unified_village_preparedness_v2.parquet` = `344,683` bytes, `modelling_dataset.parquet` = `214,275` bytes, `logistic_regression_tier.joblib` = `3,089` bytes; `is_lfs_pointer=False`).
   - Built image `cyclone-assistant-api:b1b-62c070d` (also tagged `cyclone-assistant-api:latest`, Image ID `77acd4e1b3cd`) from `/tmp/cyclone-b1b-worktree-62c070d`.
2. **Pre-Cutover Image Verification (`docker run --rm --entrypoint python cyclone-assistant-api:b1b-62c070d`):**
   - **PASS:** `/app/src/assistant/llm/orchestrator.py` inside the image has SHA-256 `8dd2b62730510602c00e308e74cac9fc6b0f6009232ab341cabdc4307c446460`, matching `git show 62c070d4e4ff8ddf946434b6b708f9ae018d4aa6:src/assistant/llm/orchestrator.py` byte-for-byte (uncommitted O1 changes were **excluded** from the image as required).
   - **PASS:** `/app/data/benchmarks/slm_benchmark_v1.json` (`24,409` bytes), `/app/configs/model_quality_gates.json` (`2,228` bytes), `/app/models/model_registry.json` (`12,393` bytes), and `/app/data/processed/unified_village_preparedness_v2.parquet` (`344,683` bytes) present.
   - **PASS:** `api.main:app` loaded `46` OpenAPI paths including `/api/mlops/*`, `/api/mlops/slm/*`, plus `/metrics`, `/health`, `/ready`.
   - Removed temporary worktree cleanly via `git worktree remove --force /tmp/cyclone-b1b-worktree-62c070d`.

---

## 4. Security Controls Implemented and Test Results

| Control | Implementation | Verification Result | Status |
|---|---|---|---|
| Protect `POST /api/mlops/slm/evaluations/run` | `require_mlops_admin_token()` in `api/routers/slm.py` (`X-Admin-Token` or `Authorization: Bearer`, fail-closed `403` when `MLOPS_ADMIN_TOKEN` unset, `401` on missing/invalid token) | Unit tests (`tests/test_slm_mlops_api.py`): `403` unset, `401` missing/wrong, `202` valid Bearer token.<br>Live HTTP via Nginx `:80`: unauth $\rightarrow$ `401`, bad token $\rightarrow$ `401`, valid token + invalid preset $\rightarrow$ `422` (proving auth passed without starting a job). | **PASS** |
| Restrict direct host port exposure | `docker-compose.yml` binds `api` (`127.0.0.1:8000`), `dashboard` (`127.0.0.1:8501`), `prometheus` (`127.0.0.1:9090`), `grafana` (`127.0.0.1:3000`) | `ss -tlnp` confirms `8000`, `8501`, `9090`, `3000` listen strictly on `127.0.0.1`. | **PASS** |
| Block public/Cloudflare `/metrics` access | `location = /metrics` in `nginx.conf` & `nginx.container.conf` denies `CF-Connecting-IP`, `CF-Ray`, `X-Forwarded-For` (`403`) and non-local IPs (`deny all`) | `curl http://127.0.0.1:80/metrics` with Cloudflare headers (`CF-Connecting-IP`, `CF-Ray`, `X-Forwarded-For`) returns `403`. | **PASS** |
| Grafana authentication | `GF_AUTH_ANONYMOUS_ENABLED=false`, `GF_USERS_ALLOW_SIGN_UP=false`, strong generated `GRAFANA_ADMIN_PASSWORD` in `.env` | Anonymous `GET http://127.0.0.1:3000/api/dashboards/uid/cyclone-mlops` returns `401`; authenticated `Basic` request returns `200`. | **PASS** |
| Automated unit/integration test suite | `.venv/bin/pytest tests/test_slm_mlops_api.py tests/test_prometheus_observability.py tests/test_structured_logging.py tests/test_mlops_dashboard_api.py tests/test_ci_cd_workflow.py -v` | `57 passed` in `21.49s` (executed after final code edit). | **PASS** |
| Live external internet test via Cloudflare Tunnel URL | Not executed externally to avoid altering or probing external tunnel edge | Local header-simulated Cloudflare proxy test returned `403`. | **NOT TESTED** (live edge) |

> **Honest Scope Caveat:** Authentication was added specifically to `POST /api/mlops/slm/evaluations/run` and Grafana. Read-only `GET /api/mlops/*`, `GET /api/mlops/slm/*`, `POST /api/models/predict`, `POST /api/assistant/chat`, and `/docs` remain unauthenticated (rate-limited at Nginx); comprehensive API-wide authentication / RBAC is **not** claimed.

---

## 5. Prometheus and Grafana Verification Results

| Check | Command / Target | Observed Output | Status |
|---|---|---|---|
| API `/metrics` direct | `GET http://127.0.0.1:8000/metrics` | `HTTP 200`, Prometheus exposition format (`cyclone_model_loaded 1.0`, `cyclone_synthetic_drift_report_loaded 1.0`, `cyclone_slm_model_available 1.0`). | **PASS** |
| Prometheus config & rules | `GET http://127.0.0.1:9090/api/v1/rules` | Rule group `cyclone_mlops_alerts` loaded with all 5 expected rules: `HighApiErrorRate`, `ModelInferenceErrorsDetected`, `HighInferenceLatencyP95`, `SurrogateModelUnloaded`, `SLMHighFallbackRate`. | **PASS** |
| Prometheus scrape target | `GET http://127.0.0.1:9090/api/v1/targets` | `http://api:8000/metrics` reports `health="up"`, `lastError=""`. | **PASS** |
| Grafana health | `GET http://127.0.0.1:3000/api/health` | `HTTP 200`, `{"database": "ok", "version": "13.3.1", ...}`. | **PASS** |
| Grafana datasource | `GET http://127.0.0.1:3000/api/datasources` (authenticated) | `HTTP 200`, `['Prometheus']`. | **PASS** |
| Grafana dashboard | `GET http://127.0.0.1:3000/api/dashboards/uid/cyclone-mlops` (authenticated) | `HTTP 200`, title `CYCLONE INTEL — Phase 3 MLOps & Governance`, `21` panels. | **PASS** |

---

## 6. Nginx Routing and Access-Control Results

| Check | Endpoint | Observed Result | Status |
|---|---|---|---|
| Nginx config syntax | `docker exec cyclone-nginx nginx -t` & ephemeral `nginx:alpine` test on `nginx.container.conf` | `syntax is ok`, `test is successful` on both configs. | **PASS** |
| Local `/metrics` routing | `GET http://127.0.0.1:80/metrics` | `HTTP 200`, `Content-Type: text/plain; version=1.0.0; charset=utf-8`, Prometheus `# HELP cyclone_` present, `is_html=False` (no SPA fallthrough). | **PASS** |
| Simulated public `/metrics` block | `GET http://127.0.0.1:80/metrics` with `CF-Connecting-IP`, `CF-Ray`, `X-Forwarded-For` | `HTTP 403`. | **PASS** |
| Public SPA & API routes | `GET http://127.0.0.1:80/`, `/api/dashboard/overview`, `/api/mlops/overview`, `/api/mlops/slm/overview`, `/api/mlops/slm/metrics` | All returned `HTTP 200` with expected HTML/JSON payloads. | **PASS** |
| Deployment validation suite | `python3 scripts/validate_deployment.py --proxy-url http://127.0.0.1 --api-url http://127.0.0.1:8000` | `9/9 CHECKS PASSED` (proxy health, Nginx security headers, `/ollama`/`/api/generate`/`/api/tags` isolation, 1,879 units, Tallur score `74.34`, registry `3` models, `/api/models/predict`, assistant tool grounding, refusal gate). | **PASS** |

---

## 7. Before / After Container and Port Exposure Summary

| Container | Before Image / Created | Before Port Binding | After Image | After Port Binding & Status |
|---|---|---|---|---|
| `cyclone-api` | `cyclone-assistant-api:latest` (`d4479245eeb1`, `2026-11-11`) | `0.0.0.0:8000->8000/tcp` | `cyclone-assistant-api:latest` (`77acd4e1b3cd` / `b1b-62c070d`) | `127.0.0.1:8000->8000/tcp` — `Up (healthy)` |
| `cyclone-prometheus` | `prom/prometheus:latest` (no `alerts.yml` mount) | `0.0.0.0:9090->9090/tcp` | `prom/prometheus:v3.16.0` (`alerts.yml` mounted) | `127.0.0.1:9090->9090/tcp` — `Up (healthy)` |
| `cyclone-grafana` | *Not running* | *None* | `grafana/grafana:13.3.1` (`bc5ca66188ce`) | `127.0.0.1:3000->3000/tcp` — `Up (healthy)` |
| `cyclone-dashboard` | `d07a284d1c3e` | `0.0.0.0:8501->8501/tcp` | `cyclone-assistant-dashboard:latest` | `127.0.0.1:8501->8501/tcp` — `Up (healthy)` |
| `cyclone-nginx` | `nginx:alpine` (`network_mode: host`) | `0.0.0.0:80`, `[::]:80` | `nginx:alpine` (reloaded in-place) | `0.0.0.0:80`, `[::]:80` — `Up 42 hours` |
| `cyclone-frontend` | `3b85c1e221c0` | `{}` (disconnected) | `3b85c1e221c0` (untouched) | `{}` — `Up 42 hours (healthy)` |

---

## 8. Volume Preservation Evidence

Verified via `docker volume ls` and `docker inspect`:
- `cyclone_wandb_cache` $\rightarrow$ preserved and mounted at `/app/.wandb_artifacts_cache` in `cyclone-api`.
- `cyclone_monitoring_reports` $\rightarrow$ preserved and mounted at `/app/reports/model_monitoring` in `cyclone-api`.
- `cyclone_prometheus_data` $\rightarrow$ preserved and mounted at `/prometheus` in `cyclone-prometheus`.
- `cyclone_grafana_data` $\rightarrow$ created and mounted at `/var/lib/grafana` in `cyclone-grafana`.

No `docker compose down -v`, `docker volume rm`, or `docker volume prune` commands were executed.

---

## 9. Git and Stage O1 Preservation Evidence

- **Branch & HEAD:** `integration/phase3-monitoring` at `62c070d4e4ff8ddf946434b6b708f9ae018d4aa6` (unchanged).
- **No Git Mutations:** Zero commits, pushes, merges, rebases, resets, or branch switches executed.
- **`.github/workflows/manual-deploy.yml`:** `git diff .github/workflows/manual-deploy.yml` is empty (unchanged; `AUTO_CD_ENABLED` untouched).
- **Stage O1 Uncommitted Files Preserved Byte-for-Byte:**
  - `src/assistant/llm/orchestrator.py`: SHA-256 `42d317c61a37f1c677b551c698b9ef4c8e06f9668cb02885260638e441e8d8ba` (identical to pre-B1B preflight).
  - `tests/test_slm_sprint2_routing.py`: SHA-256 `3e34a4e9d58ca108efaa0ac30380a9ac15f7e79f9c1c73781e0ed66a5def7598` (identical to pre-B1B preflight).
- **Host Services Preserved:** `cyclone-tunnel.service` (`active`) and `cyclone-ollama-bridge.service` (`active`) untouched.
- **Logs Clean:** `docker logs` for `cyclone-api` and `cyclone-grafana` verified free of leaked credentials.

---

## 10. Remaining Risks, Limitations, and Deferred Work

1. **Read-Only MLOps Endpoints Publicly Visible Through `/api/`:** `GET /api/mlops/*`, `GET /api/mlops/slm/*`, and `/docs` remain accessible without auth via Cloudflare Tunnel (`POST /api/mlops/slm/evaluations/run` now requires `MLOPS_ADMIN_TOKEN`, so the UI "Run Evaluation" button in `SlmMonitoringTab.tsx` will return `401` when triggered from a public browser without a token header). Full RBAC / Cloudflare Access remains planned.
2. **Legacy Zombie `cyclone-frontend` Container:** `cyclone-frontend` (`3b85c1e221c0`) remains running in a disconnected state (`Networks: {}`, `Ports: {}`) because standalone `cyclone-nginx` owns port `80` (retained per approved Decision #3).
3. **`frontend/dist/` Built on `2026-11-28`:** `cyclone-nginx` serves the existing `frontend/dist/` directory; future UI updates require rebuilding `frontend/dist/` or completing a controlled port-80 handoff.
4. **Deferred Workstream B Items (B1/B2+):**
   - CI workflow parity in `.github/workflows/ci-cd.yml` (adding Phase 3 observability/MLOps/SLM tests, `vitest`, `pip-audit`, `npm audit`) and docs synchronization (`README.md`, `docs/CI_CD_ARCHITECTURE.md`, `docs/phase3/README.md`).
   - Phase B2+ capabilities: persistent prediction/governance audit trail, retention/deletion jobs, DPIA/privacy risk assessment, `coastal-vulnerability-kmeans` model card, subgroup fairness checks (`inter_district_mae_gap_max`), calibration evaluation, XAI feature attributions, and live windowed drift detection.
