# B3 — GDPR & CCPA Readiness Matrix

**Workstream:** B3 — Privacy, Data Protection and Governance  
**System:** Cyclone Preparedness Assistant  
**Assessment Date:** 2026-12-02  
**Status:** Technical controls implemented and test-verified; organizational notices and production ops items documented for legal/deployment review.

---

## 1. Applicability Summary

- **Statistical & Model Data (`data/processed/`, `data/interim/`, `models/`):** Consists exclusively of aggregate Census 2011 community statistics and public health facility metadata across coastal Karnataka (`1,879` units). **Does not constitute personal data** under GDPR Art. 4(1) / Recital 26 or personal information under CCPA Cal. Civ. Code § 1798.140(v)(2) (aggregate / deidentified / publicly available government data).
- **Conversational Inputs & Operational Logs:** Stateless chat prompts processed in memory (`POST /api/assistant/chat`) could contain incidental PII entered by a user; reverse-proxy access logs (`Nginx`, optional `Cloudflare Tunnel`) handle network IP metadata. Technical safeguards minimize, redact, restrict, and govern retention of these operational streams.

---

## 2. GDPR Readiness Matrix

| GDPR Provision | Requirement Summary | Controls Implemented (Code-Verified) | Current Gaps / Legal Review Items | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Art. 5(1)(c) Data Minimization & Art. 25 Privacy by Design** | Limit collection to what is strictly necessary; minimize persistence | Zero user DB/cookies/`localStorage`; stateless `/api/assistant/chat`; bounded Prometheus labels (`src/monitoring/slm_telemetry.py`); `Query='...'` & PII log redaction (`src/privacy/log_sanitizer.py`, `api/middleware/request_id.py`) | None at backend application tier | **Implemented** |
| **Art. 5(1)(e) Storage Limitation** | Retain operational data only as long as necessary | `configs/privacy_policy.json` + `src/privacy/retention.py` (`30d` logs, `90d` SLM/monitoring artifacts, env overrides, immutable `data/`/`models/` guard); `/api/privacy/retention*` endpoints | Nginx container stdout/log rotation schedule must be configured in production host orchestrator | **Partially Implemented** (Backend complete; host logrotate ops item) |
| **Art. 6 Lawful Basis & Art. 13/14 Transparency** | Document lawful basis (legitimate interest / public task) and inform users of CDN/proxy transfers | Internal data inventory & external processor catalog exposed at `GET /api/privacy/inventory` | Publish user-facing Privacy Notice in UI footer/docs covering Nginx/Cloudflare ingress logs and Esri/Carto/unpkg/Google Fonts browser CDN requests (**Legal Review Required**) | **Gap — Requires Legal/Product Notice** |
| **Art. 11 Processing Not Requiring Identification** | Do not acquire/store additional PII merely to comply with DSRs | `src/privacy/dsr.py` assesses/executes DSRs with `additional_pii_collected: false` and one-way `sha256:` reference hashing | Confirm notice wording with legal counsel | **Implemented** |
| **Art. 15–17 Access, Rectification, Erasure (DSR)** | Provide assessment/execution paths for access, correction, deletion | `POST /api/privacy/dsr` workflow handles `access`, `correction`, `deletion` across `chat_session` (stateless confirmation), `operational_logs` (redaction & retention purge), and `public_statistical_dataset` (Recital 26 exemption + governance route) | Organizational intake channel (email/form outside API) for end users to contact the Privacy Officer (**Governance/Ops Item**) | **Partially Implemented** (Backend workflow ready; public intake channel pending) |
| **Art. 28 Processors & Chapter V Transfers** | Document processors and cross-border data flows | `external_processors` audited (`Ollama` local, `W&B` offline unless enabled, `Cloudflare Tunnel` optional, frontend CDNs); `/ollama` denied in Nginx (`nginx.container.conf:80`) | Execute/review DPA with Cloudflare if tunnel deployed in production; consider self-hosting Leaflet/fonts (`unpkg`, `Google Fonts`) to eliminate EU/EEA browser requests to US CDNs (**Legal/Ops Review**) | **Partially Implemented** |
| **Art. 32 Security of Processing** | Access control, least privilege, secret/log hygiene | Fail-closed RBAC (`src/privacy/rbac.py`: `viewer`, `operator`, `privacy_officer`, `admin`, `secrets.compare_digest`); JSON/stream log scrubbing for Bearer tokens, keys, emails, phones, `Query='...'`; Nginx `/metrics` guard | Provision production secrets (`MLOPS_ADMIN_TOKEN`, `PRIVACY_OFFICER_TOKEN`) via secrets manager rather than static env files in deployment | **Implemented** |

---

## 3. CCPA / CPRA Readiness Matrix

| CCPA / CPRA Concept | Statutory Scope | Controls Implemented | Current Gaps / Legal Review Items | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Public / Aggregate Data Exemption (`§1798.140(v)(2)`, `(m)`)** | Excludes publicly available government records and aggregate consumer info | Confirmed Census 2011 and institutional facility tables contain zero personal data; formal exemption returned via `POST /api/privacy/dsr` | Legal confirmation of public-sector / non-commercial entity applicability (**Legal Review**) | **Documented & Exempt** |
| **Sale / Sharing Opt-Out (`§1798.120`)** | Applies if personal data is sold or shared for cross-context behavioral advertising | **Zero** ad trackers, cookies, analytics SDKs, or monetization sharing in frontend/backend (`frontend/` audited) | Add "Do Not Sell or Share" applicability statement in Privacy Notice if statutory threshold applies (**Legal Review**) | **Not Applicable / Verified Clean** |
| **Right to Know / Delete / Correct (`§§1798.105–1798.110`)** | Consumer access, correction, deletion workflows | `POST /api/privacy/dsr` + stateless chat architecture + `src/privacy/retention.py` log purge (`dry_run` & live) | Establish external Privacy Officer contact email/webform mapped to API governance calls | **Partially Implemented** |
| **Reasonable Security (`§1798.150`)** | Safeguards against unauthorized access or disclosure | RBAC fail-closed auth, constant-time token verification, log secret/query redaction, path-escape blocking, immutable dataset protection | Enforce TLS termination and automated log rotation in live hosting environment | **Implemented** |

---

## 4. Verification Evidence (Automated Tests)

All technical privacy controls implemented in Workstream B3 are exercised by automated tests in [`tests/test_privacy_controls.py`](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_privacy_controls.py) alongside API route inventory and structured logging regression checks:
- **Log Redaction (`test_log_sanitizer_redacts_secrets_queries_and_pii_preserves_geo_ids`, `test_structured_formatter_and_filter_redact_logs`):** Verifies `[ASSISTANT RUNTIME] ... Query='...'` snippets, Bearer tokens, API keys, emails, and phones are scrubbed without corrupting PC11 IDs, SHRID2 codes, coordinates, or timestamps.
- **RBAC Enforcement (`test_privacy_endpoints_rbac_enforcement`):** Verifies fail-closed `403` when tokens are unconfigured, `401` on invalid/missing tokens, role boundary isolation (`viewer`/`operator` rejected on `/api/privacy/*`, `privacy_officer` rejected on `/api/mlops/slm/evaluations/run`), and valid HTTP `422` on negative retention overrides.
- **Retention & Safe Deletion (`test_retention_policy_dry_run_and_safe_deletion`):** Verifies dry-run vs. live deletion of expired allowlisted logs/reports, preservation of `.gitkeep` and fresh artifacts, hardcoded protection of `data/` and `models/` (`EXEMPT_IMMUTABLE`), and symlink escape rejection (`BLOCKED_UNSAFE_PATH`).
- **DSR Workflow (`test_dsr_workflow_all_scopes_no_pii_collection`):** Verifies `additional_pii_collected: false`, one-way `sha256:` reference hashing, stateless chat assessment, and statistical dataset exemption.

---

## 5. Recommended Next Operational & Legal Actions

1. **Legal Counsel Sign-Off:** Review statutory applicability (public disaster-preparedness agency / research tool vs. commercial CCPA threshold) and approve a concise user-facing Privacy Notice covering Nginx/Cloudflare network logs and map tile CDN requests.
2. **Self-Host Frontend Static Fonts/Assets (Optional Hardening):** Bundle Leaflet CSS/JS (`unpkg.com`) and UI fonts locally in `frontend/dist` and `src/assistant/theme.py` to remove outbound browser requests to third-party CDNs.
3. **Production Secret & Log Ops:** Populate distinct `MLOPS_ADMIN_TOKEN` and `PRIVACY_OFFICER_TOKEN` values in the deployment secret store and schedule container log rotation aligned with the `30`-day policy in `configs/privacy_policy.json`.
4. **Raw Artifact Hygiene:** Exclude `data/raw/Hospital_with_discipline_jul_15.csv` from production Docker build contexts via `.dockerignore` (already gitignored and unused at runtime).
