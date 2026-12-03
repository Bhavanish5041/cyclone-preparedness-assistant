# B3 — Privacy Impact Assessment (PIA / DPIA)

**Workstream:** B3 — Privacy, Data Protection and Governance  
**System:** Cyclone Preparedness Assistant  
**Assessment Date:** 2026-12-02  
**Scope:** API backend (`api/`), assistant runtime (`src/assistant/`), ML & MLOps pipelines (`src/models/`, `src/monitoring/`), privacy governance controls (`src/privacy/`), datasets (`data/`), and container ingress (`deployment/nginx/`).

---

## 1. Processing Purpose & Necessity Assessment

The Cyclone Preparedness Assistant supports regional disaster-preparedness planning across 1,879 communities in coastal Karnataka (Dakshina Kannada, Udupi, Uttara Kannada). Processing consists of:
- Deterministic AHP scoring, logistic-regression surrogate diagnostics, and two-district K-Means clustering over public aggregate Census 2011 indicators and facility locations.
- Conversational decision support (`POST /api/assistant/chat`) answering spatial preparedness questions using grounded tools and local Ollama fallback.
- Operational MLOps monitoring, artifact integrity verification (B2B4), and privacy governance workflows.

Because no citizen profiles, beneficiary records, health records of patients, or user login accounts are collected or stored, overall inherent privacy risk is **LOW**, concentrated in incidental user input and operational infrastructure boundaries.

---

## 2. Identified Privacy Risks & Mitigations Implemented

### Risk 1 — Incidental PII & Credential Leakage in Application Logs
- **Observed Evidence:** Protected O1 orchestration code (`src/assistant/llm/orchestrator.py:1376`) logs `[ASSISTANT RUNTIME] MODE=... | Query='{query_text[:50]}' | Duration=...ms`. Additionally, query strings, `Authorization: Bearer ...` headers, admin tokens, emails, or phone numbers passed in diagnostic messages could appear in text/JSON logs.
- **Residual Risk Before B3:** Medium (a user typing a phone number or email into chat, or misconfigured error tracing, could write incidental PII/tokens to logs).
- **Control Implemented:**
  - [`src/privacy/log_sanitizer.py`](file:///home/bhavanish/cyclone-preparedness-assistant/src/privacy/log_sanitizer.py) provides `sanitize_log_message()`, `PrivacySanitizingFilter`, and `attach_log_sanitizer()`, replacing `Query='...'` with `'[REDACTED_QUERY len=<n>]'`, `Bearer`/`Basic` tokens with `[REDACTED_TOKEN]`, header/query secret fields with `[REDACTED]`, emails with `[REDACTED_EMAIL]`, and phone numbers with `[REDACTED_PHONE]` while preserving Census PC11 codes, SHRID2 IDs, coordinates, and timestamps.
  - [`api/middleware/request_id.py`](file:///home/bhavanish/cyclone-preparedness-assistant/api/middleware/request_id.py) applies `sanitize_log_message()` inside `StructuredJsonFormatter.format()` and attaches `PrivacySanitizingFilter` to the root logger in `configure_structured_logging()`.
- **Residual Risk After B3:** **Low**.

### Risk 2 — Unauthorized Access to Administrative & Privacy Governance APIs
- **Observed Evidence:** Prior to B3, only `POST /api/mlops/slm/evaluations/run` checked `MLOPS_ADMIN_TOKEN`. Newly introduced privacy inventory inspection, retention purge, and DSR workflows require role separation so regular operators or read-only viewers cannot alter retention state or inspect governance endpoints without proper authorization.
- **Control Implemented:**
  - [`src/privacy/rbac.py`](file:///home/bhavanish/cyclone-preparedness-assistant/src/privacy/rbac.py) defines a 4-role hierarchy (`viewer`, `operator`, `privacy_officer`, `admin`), parses dedicated environment tokens (`MLOPS_ADMIN_TOKEN`, `PRIVACY_OFFICER_TOKEN`, `MLOPS_OPERATOR_TOKEN`, `API_VIEWER_TOKEN`) or JSON `CYCLONE_RBAC_TOKENS`, verifies tokens using constant-time `secrets.compare_digest`, and **fails closed (`403`)** when allowed-role tokens are unconfigured, **`401`** when missing/invalid, and **`403`** when role privilege is insufficient.
  - [`api/routers/privacy.py`](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/privacy.py) restricts `/api/privacy/*` to `{"privacy_officer", "admin"}`.
  - [`api/routers/slm.py`](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/slm.py) routes `require_mlops_admin_token` through `authenticate_token(..., {"admin", "operator"})`.
- **Residual Risk After B3:** **Low**.

### Risk 3 — Unbounded Retention vs. Accidental Deletion of Canonical Datasets
- **Observed Evidence:** Operational directories (`logs/`, `reports/slm_evaluation/runs/`, `reports/model_monitoring/`) accumulate runtime artifacts over time, whereas canonical datasets (`data/raw/`, `data/interim/`, `data/processed/`) and registered models (`models/`) must never be purged by retention scripts.
- **Control Implemented:**
  - [`configs/privacy_policy.json`](file:///home/bhavanish/cyclone-preparedness-assistant/configs/privacy_policy.json) establishes explicit per-directory retention windows (`30` days logs, `90` days SLM runs and monitoring reports, with env overrides) and marks `data/*` and `models/` exempt.
  - [`src/privacy/retention.py`](file:///home/bhavanish/cyclone-preparedness-assistant/src/privacy/retention.py) executes `dry_run=True` previews by default, validates negative/invalid overrides strictly, blocks symlinks resolving outside `project_root` (`BLOCKED_UNSAFE_PATH`), and enforces hardcoded `_PROTECTED_IMMUTABLE_ROOTS` (`EXEMPT_IMMUTABLE`) so canonical datasets and models cannot be deleted even by policy misconfiguration.
- **Residual Risk After B3:** **Low**.

### Risk 4 — External Browser CDN & Reverse Proxy Transport Metadata
- **Observed Evidence:**
  - Nginx logs `$remote_addr`, `$http_x_forwarded_for`, `$http_user_agent` (`deployment/nginx/nginx.container.conf:19-23`).
  - Frontend references external hosts (`services.arcgisonline.com`, `basemaps.cartocdn.com`, `unpkg.com`, `fonts.googleapis.com` / `fonts.gstatic.com`), exposing browser IP addresses directly to third-party CDNs during normal page loads.
  - Optional Cloudflare Tunnel ingress exposes requests to Cloudflare transport routing when enabled.
- **Mitigation & Residual Gap:**
  - Server-side backend performs zero outbound transmission of chat prompts (Ollama runs locally; W&B is offline/metric-only).
  - Reverse-proxy IP logging and browser CDN connections remain **operational/infrastructure governance gaps** requiring privacy notice disclosure and optional self-hosting of Leaflet/font assets and Nginx IP masking or log rotation in production deployment.

### Risk 5 — Unused Raw Hospital Directory Artifact (`Hospital_with_discipline_jul_15.csv`)
- **Observed Evidence:** `data/raw/Hospital_with_discipline_jul_15.csv` (gitignored) contains institutional phone and email columns (`Contact Details`, `Email address`).
- **Control / Determination:** Confirmed excluded from all interim/processed datasets, models, and runtime routes. Should be deleted from production images (`.dockerignore`/build exclusions verified before deployment) if not needed locally.

---

## 3. Data Minimization & Proportionality Review

| Design Choice | Privacy Assessment |
| :--- | :--- |
| Stateless `ChatRequest.history` | Eliminates need to maintain server-side user session tables or identity linkage. |
| Bounded Prometheus labels (`slm_telemetry.py`) | Prevents cardinality explosion and guarantees zero queries/identifiers enter time-series metrics. |
| Reference hashing in DSR engine (`src/privacy/dsr.py`) | Hashes optional `session_reference` (`sha256:<16 hex>`) immediately without storing raw input (`additional_pii_collected: false`). |
| Non-collection DSR compliance (`GDPR Art. 11`) | Avoids creating new PII databases solely to verify or respond to deletion/access requests. |
