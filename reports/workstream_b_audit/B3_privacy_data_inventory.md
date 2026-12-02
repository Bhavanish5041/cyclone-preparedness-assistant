# B3 — Privacy Data Inventory & Data-Flow Audit

**Workstream:** B3 — Privacy, Data Protection and Governance  
**System:** Cyclone Preparedness Assistant (`cyclone-preparedness-assistant`)  
**Audit Date:** 2026-12-02  
**Authoritative Policy Config:** [`configs/privacy_policy.json`](file:///home/bhavanish/cyclone-preparedness-assistant/configs/privacy_policy.json)

---

## 1. Executive Audit Findings

A codebase, schema, configuration, and endpoint audit across `api/`, `src/`, `frontend/`, `configs/`, `deployment/`, `data/interim/`, and `data/processed/` establishes the following verified baseline:

1. **No user account or personal profile database exists.** The application contains no user registration, authentication credential tables, SQLite/PostgreSQL user stores, file-upload (`UploadFile`) endpoints, browser cookies, `localStorage`/`sessionStorage` personal tracking, or third-party behavioral analytics trackers.
2. **All analytical datasets (`data/interim/`, `data/processed/`) are non-personal aggregate statistical or public facility records.** Community preparedness data derives from Census 2011 village/town aggregates (1,879 coastal units across Dakshina Kannada, Udupi, and Uttara Kannada) and public health facility names/coordinates.
3. **One unused raw hospital file (`data/raw/Hospital_with_discipline_jul_15.csv`, gitignored) contains institutional contact details.** It has 1,049 national rows (26 in Karnataka) with `Contact Details` (1,049 non-null) and institutional `Email address` (739 non-null national, 20 in Karnataka), but is **not** ingested into `data/interim/`, `data/processed/`, ML training sets, or API routes.
4. **Incidental personal data can arise only transiently in operational traffic and free-text chat inputs:**
   - `POST /api/assistant/chat` accepts client-supplied `ChatRequest.history` and free-text queries (not persisted server-side, though unprotected logs previously recorded `Query='{query_text[:50]}'` at `src/assistant/llm/orchestrator.py:1376`).
   - Reverse-proxy Nginx access logs (`deployment/nginx/nginx.container.conf:19-23`) record client IP transport metadata (`$remote_addr`, `$http_x_forwarded_for`, `$http_user_agent`).
   - Frontend browsers load third-party basemap tiles and fonts (`Esri`, `Carto`, `unpkg`, `Google Fonts`), exposing standard browser HTTP request metadata directly to those CDNs.

---

## 2. Classification Schema

| Category | Definition in System | Personal Data? |
| :--- | :--- | :--- |
| **PUBLIC_STATISTICAL** | Census 2011 community aggregates, geographic distances, AHP scores, and K-Means cluster assignments | **No** (GDPR Recital 26 / CCPA public aggregate) |
| **PUBLIC_INSTITUTIONAL** | Facility names, addresses, and coordinates for public health infrastructure | **No** (organizational/public facilities) |
| **MODEL_ARTIFACTS** | Serialized classifier/clustering binaries, scalers, and checksum manifests | **No** |
| **POTENTIAL_USER_INPUT_PERSONAL_DATA** | Free-text conversational prompts/history submitted to `/api/assistant/chat` | **Incidental if user types PII** (stateless in memory) |
| **OPERATIONAL_PSEUDONYMOUS_OR_TECHNICAL** | Structured JSON logs, `request_id`, Nginx `$remote_addr` / `$http_x_forwarded_for`, bounded Prometheus counters | **Technical / network metadata only** |
| **OPERATIONAL_GOVERNANCE_ARTIFACTS** | Offline SLM benchmark reports (`reports/slm_evaluation/runs`) and monitoring snapshots (`reports/model_monitoring`) | **No** |

---

## 3. Comprehensive Data Asset & Endpoint Inventory

### 3.1 Datasets & Stored Files

| Asset / Location | Classification | Personal / Sensitive Data | Purpose | Access Path | Retention Policy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `data/interim/coastal_census_indicators.parquet` | `PUBLIC_STATISTICAL` | None | Cleaned Census 2011 indicators for 3 coastal districts | Preprocessing / `reproduce_processed_datasets.py` | Exempt (immutable baseline) |
| `data/interim/coastal_healthcare_facilities.parquet` | `PUBLIC_INSTITUTIONAL` | None (facility names & coordinates only) | Spatial healthcare accessibility scoring | Preprocessing (`src/data/healthcare.py`) | Exempt (immutable baseline) |
| `data/processed/master_village_preparedness.parquet`, `modelling_dataset.parquet`, `unified_village_preparedness_v2.parquet`, `coastal_prioritization_baseline.parquet` | `PUBLIC_STATISTICAL` | None | Core preparedness scoring, ML training, API decision support | `DecisionSupportService`, read-only analytics APIs | Exempt (immutable B2B4 provenance) |
| `data/raw/geocode_health_centre.csv` (gitignored) | `PUBLIC_INSTITUTIONAL` | None (`Facility Name`, `Facility Address`, lat/lon; no emails/phones) | Source facility table for coastal health scoring | Local preprocessing only | Exempt (immutable raw source) |
| `data/raw/Hospital_with_discipline_jul_15.csv` (gitignored, unused) | Institutional contact directory (excluded) | Institutional `Contact Details` & `Email address` (`739` non-null national, `20` Karnataka) | **Unused in runtime or processed outputs** | Not exposed via API or ETL pipeline | Local manual archival / non-ingested |
| `models/*` | `MODEL_ARTIFACTS` | None | Logistic regression, K-Means (`k=4`), CycloneLM intent artifacts | `load_registered_model`, `/api/models/*` | Exempt (checksum-verified models) |
| `reports/slm_evaluation/runs/*` | `OPERATIONAL_GOVERNANCE_ARTIFACTS` | None (synthetic/benchmark prompts only) | Phase 3 SLM MLOps evaluation records | `GET /api/mlops/slm/evaluations*` | `90 days` (`CYCLONE_RETENTION_SLM_RUNS_DAYS`) |
| `reports/model_monitoring/*` | `OPERATIONAL_GOVERNANCE_ARTIFACTS` | None | Statistical model drift & health snapshots | `/api/mlops/*` | `90 days` (`CYCLONE_RETENTION_MONITORING_DAYS`) |
| `logs/*` | `OPERATIONAL_PSEUDONYMOUS_OR_TECHNICAL` | Redacted (`PrivacySanitizingFilter` + `StructuredJsonFormatter`) | Application diagnostics and audit correlation | Host/container filesystem | `30 days` (`CYCLONE_RETENTION_LOGS_DAYS`) |

### 3.2 Runtime API Inputs, Outputs & Authorization

| Route Group | Key Endpoints | Data Processed | Authentication / Authorization | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Health & Metrics | `GET /health`, `GET /ready`, `GET /api/health`, `GET /api/health/ready`, `GET /metrics` | Readiness flags, aggregate counts, Prometheus counters | Public within ingress; `/metrics` guarded against external Cloudflare headers in Nginx (`nginx.container.conf:150-157`) | Bounded Prometheus labels (`src/monitoring/slm_telemetry.py`); zero query/PII labels |
| Community / Geospatial Intelligence | `/api/dashboard/*`, `/api/districts/*`, `/api/communities/*`, `/api/maps/*`, `/api/analytics/*`, `/api/models/*`, `/api/simulation/*`, `/api/v1/*` | Census 2011 unit scores, infrastructure deficits, model predictions | Unauthenticated read/decision-support (no PII exposed) | Returns institutional/statistical metrics only |
| MLOps Dashboards (Read) | `/api/mlops/overview`, `/experiments`, `/registry`, `/infrastructure`, `/api/mlops/slm/*` (`GET`) | Aggregate model metadata, benchmark pass rates, service health | Unauthenticated read-only monitoring | Zero user prompt payloads exposed |
| Administrative MLOps Mutation | `POST /api/mlops/slm/evaluations/run` | Preset evaluation run trigger (`preset`, `wandb_mode`) | **RBAC fail-closed (`admin`, `operator`)** via `src/privacy/rbac.py` (`X-Admin-Token` / `Bearer`) | Returns `403` when unconfigured or unauthorized role; `401` when missing/invalid token |
| Assistant Conversation | `POST /api/assistant/chat`, `GET /api/assistant/tools` | Free-text user query + request-scoped `ChatRequest.history` | Public decision-support UI | Stateless; runtime `Query='...'` redacted by [`src/privacy/log_sanitizer.py`](file:///home/bhavanish/cyclone-preparedness-assistant/src/privacy/log_sanitizer.py) |
| Privacy Governance | `GET /api/privacy/inventory`, `GET /api/privacy/retention`, `POST /api/privacy/retention/enforce`, `POST /api/privacy/dsr` | Policy catalog, safe retention dry-run/purge, non-PII DSR workflow | **RBAC fail-closed (`privacy_officer`, `admin`)** via `src/privacy/rbac.py` (`X-Privacy-Token` / `X-Admin-Token` / `Bearer`) | Protected against privilege escalation and path traversal |

### 3.3 Third-Party & Infrastructure Processors

| Processor / Dependency | Location | Data Sent / Transferred | Retention / Control |
| :--- | :--- | :--- | :--- |
| **Local Ollama Runtime** | `OLLAMA_BASE_URL` (`127.0.0.1:11434` / `host.docker.internal:11434`) | Assistant prompts on local host only (zero third-party cloud transfer); direct `/ollama` web access denied in Nginx (`nginx.container.conf:80`) | Ephemeral inference |
| **Weights & Biases (W&B)** | `WANDB_CACHE_DIR` / `WANDB_API_KEY` | Offline cache by default; if `WANDB_API_KEY` is enabled, benchmark evaluation summaries/artifacts only (never user chat queries) | `wandb_cache` Docker volume / optional offline mode (`wandb_mode=disabled`) |
| **Cloudflare Tunnel (Optional)** | `CLOUDFLARE_TUNNEL_ORIGIN_REGEX` in [`api/main.py`](file:///home/bhavanish/cyclone-preparedness-assistant/api/main.py) | HTTP TLS proxy traffic (`*.trycloudflare.com`) when tunnel preview is active | Subject to Cloudflare transport policy when deployed |
| **Nginx Reverse Proxy** | [`deployment/nginx/nginx.container.conf`](file:///home/bhavanish/cyclone-preparedness-assistant/deployment/nginx/nginx.container.conf) | Logs `$remote_addr`, `$http_x_forwarded_for`, `$http_user_agent` (`main` log format) | Standard container log rotation recommended in production |
| **Esri, Carto, unpkg, Google Fonts** | `MapPage.tsx:165`, `App.tsx:876`, `frontend/index.html:10-16`, `src/assistant/theme.py:121` | Client browser IP, User-Agent, and requested map tile/font URLs directly from browser | Documented in transparency notice / candidate for future local self-hosting |
