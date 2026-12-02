# Workstream B1A — Observability & Security Recovery Plan

**Date:** 2026-12-02  
**Branch:** `integration/phase3-monitoring`  
**Git HEAD:** `62c070d` (`fix(slm): recover autonomous intent routing and validate explicit archetype IDs`)  
**Mode:** Strictly read-only planning & implementation audit (zero containers, configs, source files, volumes, or tunnel settings modified).

> **Pre-Existing Uncommitted Stage O1 State Preserved:**  
> `src/assistant/llm/orchestrator.py` (SHA-256 `42d317c61a37f1c698b9ef4c8e0638e441e8d8ba`) and `tests/test_slm_sprint2_routing.py` (SHA-256 `3e34a4e9d58ca108efaa0ac30380a9ac15f7e79f9c1c73781e0ed66a5def7598`), along with `reports/model_quality_report.json` and `reports/model_quality_summary.md`, remain completely untouched.

---

## 1. Exact Root Causes Observed

### 1.1 Stale Container Image & Unrecreated Compose Services
1. **`cyclone-api` is running a pre-Phase-3 image (`2026-11-11`):**
   - `docker inspect cyclone-api` shows image `cyclone-assistant-api:latest` (`d4479245eeb1`, `Created: 2026-11-11 08:07:58 +0530 IST`).
   - `curl http://127.0.0.1:8000/health` returns `{"status":"healthy","total_units":1879,"version":"2.0.0"}` (the pre-Phase-3 schema).
   - `curl http://127.0.0.1:8000/metrics` and `curl http://127.0.0.1:8000/api/mlops/overview` both return **`404 {"detail":"Not Found"}`**.
   - By contrast, committed `api/main.py` at `62c070d` defines `@app.get("/metrics")` (lines 231–238), `prometheus_metrics_middleware` (lines 185–204), `mlops_router` (`/api/mlops/*`), and `slm_router` (`/api/mlops/slm/*`).
2. **`cyclone-prometheus` is running an older container configuration:**
   - `cyclone-prometheus` (`prom/prometheus:latest`, up 42 hours) binds `0.0.0.0:9090->9090/tcp` instead of `127.0.0.1:9090` (specified in current `docker-compose.yml` line 103).
   - `docker inspect cyclone-prometheus` shows only `monitoring/prometheus/prometheus.yml` is bind-mounted; **`monitoring/prometheus/alerts.yml` is NOT mounted**, and `GET http://127.0.0.1:9090/api/v1/rules` returns `{"status":"success","data":{"groups":[]}}`.
   - `GET http://127.0.0.1:9090/api/v1/targets` reports `cyclone-assistant-api` (`http://api:8000/metrics`) as **`health: "down"`** with `lastError: "server returned HTTP status 404 Not Found"`.
3. **`cyclone-grafana` is not running:**
   - `grafana/grafana:13.3.1` (`bc5ca66188ce`) is already pulled locally, and `monitoring/grafana/` provisioning + `cyclone_mlops.json` exist, but `cyclone-grafana` has never been started (`docker ps -a` shows no `cyclone-grafana` container) and `.env` lacks `GRAFANA_ADMIN_PASSWORD` (enforced by fail-closed entrypoint in `docker-compose.yml` lines 141–149).

### 1.2 Port 80 Split-Brain (`cyclone-nginx` vs `cyclone-frontend`) & `/metrics` Exposure
1. **Standalone `cyclone-nginx` holds host port `80`:**
   - `cyclone-nginx` (`nginx:alpine`, `NetworkMode=host`) owns `0.0.0.0:80` and `[::]:80`, serving `frontend/dist/` (built `2026-11-28 02:31`) with `deployment/nginx/nginx.conf` (proxying `/api/` $\rightarrow$ `http://127.0.0.1:8000/api/`).
   - `cyclone-frontend` (Compose service) is running in a disconnected state (`Networks: {}`, `Ports: {}`, `HostConfig.PortBindings: map[80/tcp:[{invalid IP 80}]]`) because host port `80` was already bound by `cyclone-nginx`.
   - `cyclone-tunnel.service` (`cloudflared tunnel --url http://127.0.0.1:80`) routes all public traffic through host port `80`.
2. **`/metrics` is not denied in Nginx:**
   - Neither `deployment/nginx/nginx.conf` nor `deployment/nginx/nginx.container.conf` defines a `location /metrics` rule.
   - Requests to `http://127.0.0.1:80/metrics` (and `<tunnel-url>/metrics`) fall through to `location / { try_files $uri $uri/ /index.html; }`, returning HTTP `200` with React SPA HTML instead of `404`/`403`.

### 1.3 Container Packaging & Volume Parity Gaps Found During B1A Inspection
1. **`Dockerfile.api` omits runtime benchmark & quality-gate files referenced on `62c070d`:**
   - `Dockerfile.api` copies `data/processed/` (line 39) and `models/` (line 40), **but does not copy `data/benchmarks/` (`data/benchmarks/slm_benchmark_v1.json`) or `configs/model_quality_gates.json`**.
   - Without `data/benchmarks/slm_benchmark_v1.json`, `src/monitoring/slm_drift.py` (`_reference_distributions()`) silently returns empty reference priors (`{"categories": {}, "tools": {}}`) and `POST /api/mlops/slm/evaluations/run` fails with `FileNotFoundError`.
2. **Named volume `cyclone_wandb_cache` shadows `Dockerfile.api` cache seeding:**
   - `docker exec cyclone-api ls -la /app/.wandb_artifacts_cache` shows ONLY `..._candidate` and `..._v0` inside the persistent volume `cyclone_wandb_cache` (no `_v1.0.0`).
   - `Dockerfile.api` seeds `_v1.0.0` into `/app/.wandb_artifacts_cache` during image build (lines 53–59), **but Docker Compose mounts the pre-existing `cyclone_wandb_cache` volume over `/app/.wandb_artifacts_cache`**, shadowing image-baked `_v1.0.0`.
   - As long as `WANDB_MODEL_ARTIFACT=village-preparedness-classifier:v0` is set in `.env` and `docker-compose.yml`, loading succeeds; however, `api/main.py` line 78 falls back to `:v1.0.0` if `WANDB_MODEL_ARTIFACT` is unset, which would abort API startup if the volume lacks `_v1.0.0`.
3. **Working-Tree O1 Changes vs Committed `62c070d`:**
   - `Dockerfile.api` executes `COPY src/ /app/src/`, which will copy the **uncommitted** O1 modifications in `src/assistant/llm/orchestrator.py` if built directly from the working directory. To build strictly from committed `62c070d` without altering the working tree, `docker build` must target a read-only `git archive 62c070d` / temporary `git worktree` (cleaned up afterward), OR the user must confirm whether the image should include the working-tree O1 edits.

---

## 2. Files and Configurations Involved

| File / Resource | Role in Recovery | Current Status / Finding |
|---|---|---|
| `api/main.py` | Canonical FastAPI app (`@app.get("/metrics")`, `lifespan`, routers) | Committed at `62c070d`; L78 fallback `v1.0.0` differs from `.env` (`v0`). |
| `Dockerfile.api` | Builds `cyclone-assistant-api` image | Missing `COPY data/benchmarks/` and `COPY configs/`; seeds `_v0` and `_v1.0.0` (shadowed by volume). |
| `docker/requirements-api.txt` | Pinned Python packages (`prometheus_client==0.26.0`, `evidently==0.7.23`, etc.) | All core API/monitoring imports satisfied (`python-dotenv` in `client.py` is optional `try/except`, `pyproj` is offline ETL only). |
| `docker-compose.yml` | Defines `frontend`, `api`, `dashboard`, `prometheus`, `grafana` + volumes | `api` (`:8000`) and `dashboard` (`:8501`) bind `0.0.0.0`; `prometheus` (`127.0.0.1:9090`) and `grafana` (`127.0.0.1:3000`) bind localhost; requires `GRAFANA_ADMIN_PASSWORD`. |
| `docker-compose.test.yml` | Isolated CI/validation stack (`8008`, `8088`, `cyclone_ci_internal_net`) | Ready for pre-cutover image verification without touching production. |
| `deployment/nginx/nginx.conf` | Host Nginx config mounted by `cyclone-nginx` (`:80`) | Proxies `/api/` $\rightarrow$ `127.0.0.1:8000`; **lacks `/metrics` block** (returns SPA `200`). |
| `deployment/nginx/nginx.container.conf` | Container Nginx config baked into `Dockerfile.frontend` | Proxies `/api/` $\rightarrow$ `http://api:8000`; **lacks `/metrics` block** (returns SPA `200`). |
| `monitoring/prometheus/prometheus.yml` | Scrape config (`api:8000/metrics`, 10s interval) | Matches `api/main.py` and `docker-compose.yml` DNS `api:8000`. |
| `monitoring/prometheus/alerts.yml` | 5 active alert rules (`HighApiErrorRate`, `ModelInferenceErrorsDetected`, `HighInferenceLatencyP95`, `SurrogateModelUnloaded`, `SLMHighFallbackRate`) | Matches `prometheus_metrics.py` & `slm_telemetry.py` metric names/labels; **not mounted** in currently running `cyclone-prometheus`. |
| `monitoring/grafana/provisioning/datasources/datasource.yml` | Immutable Prometheus datasource (`http://prometheus:9090`, `editable: false`) | Valid and ready. |
| `monitoring/grafana/provisioning/dashboards/dashboard.yml` | Immutable dashboard provider (`disableDeletion: true`, `allowUiUpdates: false`) | Valid and ready. |
| `monitoring/grafana/dashboards/cyclone_mlops.json` | 21-panel dashboard (LIVE API, LIVE SLM, OFFLINE/SYNTHETIC Drift) | All 12 PromQL metric families verified present in `prometheus_metrics.py` & `slm_telemetry.py`. |
| `.env` (gitignored) | Runtime Compose env vars (`API_PORT`, `WANDB_MODEL_ARTIFACT`, etc.) | Missing `GRAFANA_ADMIN_PASSWORD` (and optional `API_BIND_HOST`, `DASHBOARD_BIND_HOST`). |
| `scripts/ollama_bridge_proxy.py` (`cyclone-ollama-bridge.service`) | Host systemd bridge listening on `172.18.0.1:11434` & `172.17.0.1:11434` | Active and running; `cyclone_internal_net` gateway is `172.18.0.1`. Must remain untouched. |
| `cyclone-tunnel.service` | Host systemd `cloudflared` quick tunnel $\rightarrow$ `http://127.0.0.1:80` | Active and running. Must remain untouched. |

---

## 3. Persistent State & Volumes to Preserve

All persistent resources listed below **must NOT be deleted or pruned** (`never run docker compose down -v` or `docker volume rm`):

1. **Docker Named Volumes:**
   - `cyclone_wandb_cache` $\rightarrow$ `/app/.wandb_artifacts_cache` (contains `_v0` and `_candidate` model artifact caches).
   - `cyclone_monitoring_reports` $\rightarrow$ `/app/reports/model_monitoring` (persistent monitoring output storage).
   - `cyclone_prometheus_data` $\rightarrow$ `/prometheus` (existing Prometheus TSDB data).
   - `cyclone_grafana_data` $\rightarrow$ `/var/lib/grafana` (will be created on first `grafana` start).
2. **Host Bind Mounts & Runtime State:**
   - `frontend/dist/` (currently served by `cyclone-nginx` on port `80`).
   - `deployment/nginx/nginx.conf` (bind-mounted by `cyclone-nginx`).
   - `monitoring/prometheus/prometheus.yml` and `monitoring/prometheus/alerts.yml`.
   - `monitoring/grafana/provisioning/` and `monitoring/grafana/dashboards/`.
   - `~/.local/state/cyclone-intel-deploy/.deploy.lock` (deployment lock dir).
3. **Host Systemd Services (Leave Untouched):**
   - `cyclone-ollama-bridge.service` (`172.18.0.1:11434`, `172.17.0.1:11434`) and Snap Ollama (`127.0.0.1:11434`).
   - `cyclone-tunnel.service` (`cloudflared` $\rightarrow$ `http://127.0.0.1:80`).

---

## 4. Security, Exposure & Access-Control Assessment

### 4.1 `/metrics` Restriction to Internal Monitoring Traffic
- **Requirement:** `/metrics` exposes internal Prometheus operational counters, error breakdowns, model artifact versions, and SLM fallback rates. It must be scrapeable by `cyclone-prometheus` over `cyclone_internal_net` (`http://api:8000/metrics`) and **must NOT be exposed via port `80` / Cloudflare Quick Tunnel**.
- **Required Nginx Change (for B1B):** Add an explicit block in both `deployment/nginx/nginx.container.conf` and `deployment/nginx/nginx.conf` *before* `location /`:
  ```nginx
  # Restrict Prometheus exposition endpoint to internal Docker monitoring network
  location = /metrics {
      deny all;
      return 404;
  }
  ```

### 4.2 Host Port Bindings (`docker-compose.yml`)
- Currently `prometheus` (`127.0.0.1:9090`) and `grafana` (`127.0.0.1:3000`) bind localhost only, whereas **`api` (`0.0.0.0:8000`)** and **`dashboard` (`0.0.0.0:8501`)** bind all network interfaces!
- **Recommended B1B Hardening:** Bind `api` and `dashboard` to `127.0.0.1` by default (`${API_BIND_HOST:-127.0.0.1}:${API_PORT:-8000}:8000` and `${DASHBOARD_BIND_HOST:-127.0.0.1}:${DASHBOARD_PORT:-8501}:8501`). This blocks unauthenticated LAN access to port `8000` (including direct `:8000/metrics`) while keeping `127.0.0.1:8000` (for host `cyclone-nginx`), `http://api:8000` (for `prometheus`, `dashboard`, `cyclone-frontend`), and `127.0.0.1:8501` working.

### 4.3 Public Cloudflare / Nginx Routing & API Authentication Gaps
Inspection of `api/main.py`, `api/routers/`, and `deployment/nginx/` confirms:
1. **Zero API Authentication / RBAC:** All FastAPI routes lack authentication dependencies (`JWT`, `API key`, or `RBAC`).
2. **Sensitive / Mutating Endpoints Exposed Through `/api/` (and therefore Cloudflare Quick Tunnel):**
   - **`POST /api/mlops/slm/evaluations/run`** (`api/routers/slm.py` L116–137): Publicly callable through `location /api/` with Nginx rate limit `30r/s` (`api_limit`). Any external caller can trigger an asynchronous CPU-bound SLM benchmark evaluation job (single-flight locked, returning `409` if busy).
   - **`GET /api/mlops/*` and `/api/mlops/slm/*`**: Exposes internal MLOps registry SHA-256 hashes, experiment metadata, W&B project/entity names, and runtime counters publicly through `/api/`.
   - **`POST /api/models/predict`** & **`POST /api/assistant/chat`**: Rate-limited at Nginx (`30r/s` and `5r/s`), unauthenticated.
   - **`/docs`, `/redoc`, `/openapi.json`**: Proxied publicly via `nginx.conf` / `nginx.container.conf` and enabled by default (`ENABLE_DOCS=true` in `api/main.py` L123).
3. **Grafana & Prometheus Security:**
   - Grafana enforces `GF_AUTH_ANONYMOUS_ENABLED=false`, `GF_USERS_ALLOW_SIGN_UP=false`, `editable: false` datasource (SSRF protection), `allowUiUpdates: false` dashboards, and fails startup if `GRAFANA_ADMIN_PASSWORD` is empty or `admin`/`cyclone-admin`.
   - Prometheus has no authentication and relies solely on `127.0.0.1:9090` localhost binding.

**B1B Security Remediation Options (Before/During Recovery):**
- **Minimum required in B1B:**
  1. Deny `/metrics` on Nginx (`location = /metrics { deny all; return 404; }`).
  2. Bind Docker host ports `8000` and `8501` to `127.0.0.1`.
  3. Require a bearer token / `X-Admin-Token` (via env var `MLOPS_ADMIN_TOKEN`) on mutating/trigger endpoint `POST /api/mlops/slm/evaluations/run` (fail-closed `401`/`403` when unset or invalid), or block `POST /api/mlops/slm/evaluations/run` at Nginx (`location = /api/mlops/slm/evaluations/run { if ($request_method = POST) { return 403; } ... }`) until full RBAC is added.
  4. Consider setting `ENABLE_DOCS=false` in production `.env` (or blocking `/docs`, `/redoc`, `/openapi.json` on external Nginx if public API docs are not required).

---

## 5. Safe Recovery Sequence (For B1B Execution After Approval)

> **Decision Point Before B1B Execution — Image Source:**  
> Confirm whether `cyclone-assistant-api` should be built from:  
> - **Option 1 (Strict `HEAD` `62c070d` without O1 working-tree edits):** Build from a temporary read-only `git worktree` at `62c070d` (leaving `src/assistant/llm/orchestrator.py` and `tests/test_slm_sprint2_routing.py` untouched in the main tree), OR  
> - **Option 2 (Current working tree):** Build from the workspace (which includes the uncommitted O1 fix in `orchestrator.py`).

### Phase 1: Pre-Recovery Snapshot & Configuration Prep (Zero Downtime)
1. **Tag currently running images as rollback backups** (do not overwrite existing `:rollback-backup` if preferred, or tag uniquely with timestamp e.g. `:b1-pre-recovery`):
   ```bash
   docker tag cyclone-assistant-api:latest cyclone-assistant-api:b1-pre-recovery
   docker tag cyclone-assistant-dashboard:latest cyclone-assistant-dashboard:b1-pre-recovery
   docker tag cyclone-assistant-frontend:latest cyclone-assistant-frontend:b1-pre-recovery
   ```
2. **Record current container metadata & verify volumes exist:**
   ```bash
   docker ps -a --format "table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}"
   docker volume ls | grep cyclone_
   ```
3. **Apply approved B1B configuration hardening (minimal diff):**
   - Update `Dockerfile.api` to also copy `data/benchmarks/` and `configs/model_quality_gates.json` (so SLM drift & benchmark endpoints work inside container).
   - Add `location = /metrics { deny all; return 404; }` to both `deployment/nginx/nginx.conf` and `deployment/nginx/nginx.container.conf`.
   - Bind `api` (`8000`) and `dashboard` (`8501`) to `127.0.0.1` in `docker-compose.yml` (`${API_BIND_HOST:-127.0.0.1}:...`).
   - Add `GRAFANA_ADMIN_PASSWORD=<strong-generated-password>` to `.env` (never commit `.env`), and ensure `api/main.py` default `WANDB_MODEL_ARTIFACT` aligns with `:v0` (or verify `_v1.0.0` exists in `cyclone_wandb_cache`).
   - Protect `POST /api/mlops/slm/evaluations/run` (API admin token or Nginx `403` block for public POST).

### Phase 2: Isolated Pre-Validation on `docker-compose.test.yml` (Ports `8008` / `8088`)
Build and validate the new API & frontend images in complete isolation before touching live ports `80` or `8000`:
```bash
# Build test images (strictly isolated Compose project)
docker compose -f docker-compose.test.yml build --no-cache api-ci-test frontend-ci-test
docker compose -f docker-compose.test.yml up -d

# Verify /metrics, /health, /api/mlops/overview on 8008 and /metrics block on 8088
curl -fsS http://127.0.0.1:8008/health
curl -fsS http://127.0.0.1:8008/metrics | head -n 20
curl -fsS http://127.0.0.1:8008/api/mlops/overview | head -c 300
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8088/metrics   # Must be 404 or 403

# Tear down test stack (volumes/networks are isolated to cyclone_ci_internal_net)
docker compose -f docker-compose.test.yml down -v
```

### Phase 3: Production `api`, `prometheus`, and `grafana` Cutover (Tunnel-Safe)
1. **Build production `api` image:**
   ```bash
   docker compose build api
   ```
2. **Cut over `api` in-place preserving `cyclone_wandb_cache` & `cyclone_monitoring_reports`:**
   ```bash
   docker compose up -d --no-deps api
   ```
   Wait for `cyclone-api` `healthy` status (`curl -fsS http://127.0.0.1:8000/health`).
3. **Recreate `prometheus` so `alerts.yml` is mounted and `127.0.0.1:9090` binding is enforced (preserving `cyclone_prometheus_data`):**
   ```bash
   docker compose up -d --no-deps --force-recreate prometheus
   ```
4. **Start `grafana` with provisioned datasource & 21-panel `cyclone_mlops.json`:**
   ```bash
   docker compose up -d --no-deps grafana
   ```

### Phase 4: Controlled Port-80 Nginx `/metrics` Hardening & Frontend Reconciliation
Choose one of two clean paths:
- **Path A (Recommended — Consolidate onto Compose `cyclone-frontend`):**
  1. Build updated `frontend` image: `docker compose build frontend`
  2. Stop/remove standalone `cyclone-nginx` and immediately bring up Compose `frontend` (sub-second port-80 handoff; `cyclone-tunnel.service` reconnects automatically to `127.0.0.1:80`):
     ```bash
     docker stop cyclone-nginx && docker compose up -d --no-deps --force-recreate frontend
     ```
- **Path B (Minimal — Retain `cyclone-nginx` on `:80` temporarily):**
  1. Reload `cyclone-nginx` after updating `deployment/nginx/nginx.conf`:
     ```bash
     docker exec cyclone-nginx nginx -t && docker exec cyclone-nginx nginx -s reload
     ```
  2. Clean up the disconnected zombie `cyclone-frontend` container (`docker rm cyclone-frontend`) or leave `frontend` out of Compose until Path A cutover.

---

## 6. Verification Checklist (Post-Recovery)

| Check | Command | Expected Result |
|---|---|---|
| Container health | `docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"` | `cyclone-api`, `cyclone-prometheus`, `cyclone-grafana`, (`cyclone-frontend` or `cyclone-nginx`) all `Up (healthy)`, `9090` & `3000` & `8000` bound to `127.0.0.1`. |
| API `/health` | `curl -fsS http://127.0.0.1:8000/health` | JSON with `"status":"healthy"`, `"dataset_loaded":true`, `"model_loaded":true`, `"model_artifact_version":"v0"`. |
| API `/metrics` (internal) | `curl -fsS http://127.0.0.1:8000/metrics \| grep -E "cyclone_(http_requests_total\|model_loaded\|slm_model_available)"` | HTTP `200`, `text/plain`, metrics present (`cyclone_model_loaded 1.0`). |
| Nginx `/metrics` block | `curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:80/metrics` | HTTP `404` or `403` (never `200` SPA HTML). |
| MLOps API endpoints | `curl -fsS http://127.0.0.1:8000/api/mlops/overview && curl -fsS http://127.0.0.1:8000/api/mlops/slm/overview` | HTTP `200`, valid JSON with `LIVE`, `REGISTRY`, `BASELINE_REFERENCE`, `SYNTHETIC` provenance tags. |
| Mutating endpoint auth | `curl -s -o /dev/null -w "%{http_code}\n" -X POST http://127.0.0.1:80/api/mlops/slm/evaluations/run` | HTTP `401` or `403` without credentials. |
| Prometheus target UP | `curl -fsS http://127.0.0.1:9090/api/v1/targets` | `cyclone-assistant-api` (`http://api:8000/metrics`) has `"health":"up"`. |
| Prometheus alert rules | `curl -fsS http://127.0.0.1:9090/api/v1/rules` | Group `cyclone_mlops_alerts` loaded with 5 rules. |
| Grafana health & auth | `curl -fsS http://127.0.0.1:3000/api/health` and anonymous `/api/dashboards/uid/cyclone-mlops` | `/api/health` `200` (`"database":"ok"`); anonymous dashboard access returns `401`. |
| Existing functionality | `python3 scripts/validate_deployment.py --proxy-url http://127.0.0.1 --api-url http://127.0.0.1:8000` | All checks pass (Tallur score `74.34`, Nginx headers, Ollama isolation). |
| Tunnel & O1 preservation | `systemctl --user status cyclone-tunnel.service cyclone-ollama-bridge.service` and `sha256sum` on O1 files | Services active untouched; `orchestrator.py` and `test_slm_sprint2_routing.py` hashes unchanged. |

---

## 7. Rollback Procedure

If any verification step fails after cutover:

1. **Restore previous `cyclone-assistant-api` image & restart `api`:**
   ```bash
   docker tag cyclone-assistant-api:b1-pre-recovery cyclone-assistant-api:latest
   docker compose up -d --no-deps --force-recreate api
   ```
2. **If Path A port-80 handoff failed, restore `cyclone-nginx` immediately:**
   ```bash
   docker compose stop frontend || true
   docker start cyclone-nginx
   ```
3. **If container Compose stack fails entirely, execute host fallback (existing script):**
   ```bash
   ./scripts/rollback_to_host.sh
   ```
4. **Verify baseline recovery:**
   ```bash
   curl -fsS http://127.0.0.1:80/health && curl -fsS http://127.0.0.1:8000/health
   ```

---

## 8. Expected Final Monitoring Architecture (Post-B1)

```mermaid
flowchart LR
    User["Public / DDMA Browser"] -->|HTTPS| CF["Cloudflare Quick Tunnel\n(cyclone-tunnel.service)"]
    CF -->|"http://127.0.0.1:80"| FE["cyclone-frontend\nNginx :80\n- SPA static assets\n- /api/* -> api:8000\n- /metrics -> 404 DENY\n- /ollama -> 404 DENY"]

    FE -->|"/api/* (rate-limited)"| API["cyclone-api (:8000 -> 127.0.0.1:8000)\nFastAPI + RegisteredModelContainer\n- GET /metrics (internal)\n- GET /api/mlops/* & /api/mlops/slm/*\n- Auth-protected POST /evaluations/run"]

    API -->|"172.18.0.1:11434"| Bridge["cyclone-ollama-bridge.service\n-> Ollama 127.0.0.1:11434\n(qwen2.5:0.5b-instruct)"]
    API --- VolCache[("cyclone_wandb_cache\ncyclone_monitoring_reports")]

    Prom["cyclone-prometheus\n(127.0.0.1:9090)\n+ alerts.yml (5 rules)"] -->|"Scrape 10s\nhttp://api:8000/metrics"| API
    Prom --- VolProm[("cyclone_prometheus_data")]

    Graf["cyclone-grafana\n(127.0.0.1:3000)\nAuth required\n21 panels (cyclone_mlops.json)"] -->|"http://prometheus:9090"| Prom
    Graf --- VolGraf[("cyclone_grafana_data")]

    Dash["cyclone-dashboard\n(Streamlit 127.0.0.1:8501)"] -->|"http://api:8000"| API
```
