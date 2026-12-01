# CYCLONE INTEL: CI/CD Pipeline Architecture & Operational Guide

## 1. Architectural Overview & Design Philosophy

The CYCLONE INTEL platform provides critical decision support for cyclone preparedness across 1,879 administrative units in coastal Karnataka (Dakshina Kannada, Udupi, and Uttara Kannada). Due to the high-stakes humanitarian nature of disaster risk reduction, the engineering architecture enforces:

1. **Strict Separation of CI and CD**: Continuous Integration validates code, model schemas, statistical quality, and container artifacts. Continuous Deployment is strictly gated, requiring manual authorization, verified image tags, and human operator confirmation.
2. **Scientific Invariance Enforcement**: The Analytical Hierarchy Process (AHP) composite metric maintains absolute operational authority. Logistic Regression functions strictly as an empirical AHP-tier surrogate and must never downgrade an authoritative AHP Low classification.
3. **Boundary-Preserving Security**: The production stack is self-hosted on a secured local host and proxied to disaster management stakeholders via an outbound Cloudflare Quick Tunnel (`*.trycloudflare.com`). No inbound SSH or Docker daemon ports are exposed to GitHub Actions runners.
4. **Offline Resilience & Mock Decoupling**: Routine CI operates entirely using deterministic tools and lightweight mocks for large language models (Qwen2.5-0.5B / Ollama), eliminating multi-gigabyte weight downloads and non-deterministic cloud flakiness during routine verification.

```mermaid
flowchart TD
    subgraph CI["Continuous Integration (.github/workflows/ci-cd.yml)"]
        S1["Stage 1: Repo & Config Validation"] --> S2["Stage 2: Model Integrity & Risk Checks"]
        S1 --> S4["Stage 4: Static Analysis & Security"]
        S2 --> S3["Stage 3: Model Quality Evaluation"]
        S2 --> S5["Stage 5: Backend Test Suite"]
        S4 --> S6["Stage 6: Frontend Tests & Build"]
        S5 --> S7["Stage 7: Qwen/Ollama Mocks"]
        S5 & S6 --> S8["Stage 8: Docker Stack Validation"]
        S5 & S7 & S8 --> S9["Stage 9: End-to-End Regression"]
        S3 & S7 & S8 & S9 --> S10["Stage 10: GHCR Image Publication"]
    end

    subgraph CD["Controlled CD (.github/workflows/manual-deploy.yml)"]
        CD1["1. Manual Release Selection\n(Tag, SHA, Environment)"] --> CD2["2. Pre-Deployment Verification\n(Model Hash, Quality Gates)"]
        CD2 --> CD3["3. Production Release Gate\n(Manual Environment Approval)"]
        CD3 --> CD4["4. Operator Release Manifest & Pull"]
        CD4 --> CD5["5. Rolling Compose Cutover"]
        CD5 --> CD6["6. Post-Deployment Smoke Tests"]
    end

    subgraph HOST["Self-Hosted Production Environment"]
        CF["Cloudflare Quick Tunnel"] --> NGINX["Nginx Container (:80)"]
        NGINX --> FASTAPI["FastAPI Canonical API (:8000)"]
        FASTAPI --> LOCAL_MODELS["Local Model Registry & Parquet Baseline"]
        FASTAPI -.-> OLLAMA["Local Ollama Daemon (:11434)"]
    end

    S10 -.->|"Published Images (ghcr.io)"| CD1
    CD5 -->|"Deploys Container Updates"| HOST
```

---

## 2. Trigger Matrix: CI vs. CD Workflows

| Workflow | File Path | Triggers | Automation Level | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Continuous Integration** | `.github/workflows/ci-cd.yml` | `push` (master, main)<br>`pull_request` (master, main)<br>`workflow_dispatch` | Fully Automated | Validates code quality, model integrity, quality gates, full test suites, Docker stacks, and publishes versioned images. |
| **Controlled Deployment** | `.github/workflows/manual-deploy.yml` | `workflow_dispatch`<br>`workflow_run` (`CI Multi-Stage Pipeline - Cyclone Intel`, `completed`, `master`) | Manual (`CONFIRM-DEPLOY`) & Gated Automatic (`AUTO_CD_ENABLED=true`) | Validates deployment provenance/tags, hydrates & verifies Git LFS, checks model registry & quality gates, enforces environment approval, and coordinates zero-downtime cutover with rollback. |
| **Qwen Integration** | `.github/workflows/qwen-integration.yml` | `workflow_dispatch` ONLY | Manual on Demand | Downloads Ollama daemon and pulls `qwen2.5:0.5b-instruct` to verify live LLM generation latency and token throughput. |

---

## 3. The 10 CI Pipeline Stages

### Stage 1: Repository & Configuration Validation
- **Dependencies:** None (root stage).
- **Environment:** Ubuntu Latest, Python 3.14, Node.js 22.
- **Verification Tasks:**
  1. Git LFS integrity: verifies `PAR1` magic bytes on all 6 core parquet datasets.
  2. Environment configuration schema validation (`.env.example`).
  3. Docker Compose configuration syntax (`docker compose config --quiet`).
  4. GitHub Actions workflow syntax validation across all YAML files.
  5. Automated secret scanning to guarantee zero committed access keys, private keys, or personal tokens.

### Stage 2: Model Integrity & Model Risk Checks
- **Dependencies:** `stage-1-repo-config-validation`
- **Verification Tasks:**
  1. Local Model Registry schema validity (`models/model_registry.json`).
  2. Cryptographic SHA256 verification of serialized model pipelines and encoders.
  3. Model tampering detection: verifies that corrupting artifact bytes triggers validation failure.
  4. Model artifact loading, versioning (`v1.0.0`), and surrogate provenance.
  5. Strict 26-feature input schema verification and column permutation invariance.
  6. Rejection of NaNs, infinities, non-numeric values, and non-DataFrame payloads.
  7. Output prediction schema and class probability simplex verification ($\sum P_i = 1.0$).
  8. Promotion and emergency rollback lifecycle in isolated registry copies.
  9. Preservation of all 155 authoritative AHP Low units (100% non-downgrading compliance).
  10. Verification of 622 descriptive K-Means coastal units and 1,257 unassigned Uttara Kannada units.

### Stage 3: Model Quality Evaluation
- **Dependencies:** `stage-2-model-integrity-and-risk`
- **Verification Tasks:**
  1. Executes `src/evaluation/model_quality_pipeline.py` across 130 curated test cases and 282 held-out test units.
  2. Computes test accuracy, macro F1, weighted F1, per-class precision/recall, and confusion matrix.
  3. Verifies low-tier recall ($\ge 70\%$) and AHP surrogate concordance ($\ge 85\%$).
  4. Computes conversational intent accuracy, tool argument correctness, and multi-intent completeness.
  5. Verifies zero unsupported claims/hallucinations ($0.0\%$) and $100\%$ refusal precision/recall.
  6. Profiles disaggregated CPU latency: deterministic pipeline $<250\text{ ms}$, deterministic tool $<10\text{ ms}$.
  7. Publishes `reports/model_quality_report.json` and `reports/model_quality_summary.md` as CI artifacts.

### Stage 4: Static Analysis & Security
- **Dependencies:** `stage-1-repo-config-validation`
- **Verification Tasks:**
  1. Python bytecode compilation (`python -m py_compile`) across all non-research source files.
  2. Python linting (`flake8`) for syntax errors, undefined names, and critical style regressions.
  3. Python dependency vulnerability audit (`pip-audit`).
  4. Frontend TypeScript strict compilation (`tsc -b`).
  5. Production frontend bundle build (`vite build`).
  6. Frontend package dependency audit (`npm audit`).

### Stage 5: Full Backend Test Suite
- **Dependencies:** `stage-2-model-integrity-and-risk`
- **Verification Tasks:**
  1. Runs complete backend test suite: 543 unit and integration tests across 43 test modules.
  2. Tests FastAPI endpoints, Pydantic contracts, decision engine algorithms, and Prometheus metrics.
  3. Excludes experimental CycloneLM research dependencies to ensure deterministic CI runs.

### Stage 6: Frontend Tests
- **Dependencies:** `stage-4-static-analysis-and-security`
- **Verification Tasks:**
  1. Executes Vitest component, layout, and page test suites.
  2. Validates interactive Presentation Demo Mode: step progression, Tallur dossier inspection, and sample prompts.
  3. Tests error boundaries and loading fallbacks.

### Stage 7: Qwen & Ollama Integration (Mocks in CI)
- **Dependencies:** `stage-5-backend-tests`
- **Verification Tasks:**
  1. Runs `tests/test_ollama_integration.py` and `tests/test_qwen_orchestration.py`.
  2. Validates client timeout handling, connection retries, and deterministic fallback routines using isolated mocks.

### Stage 8: Docker Validation (Isolated Test Stack)
- **Dependencies:** `stage-5-backend-tests`, `stage-6-frontend-tests`
- **Verification Tasks:**
  1. Builds isolated images (`cyclone-ci-api:test`, `cyclone-ci-frontend:test`).
  2. Starts dedicated test Compose project (`cyclone-ci-test`) on isolated ports (8088, 8008).
  3. Validates container healthchecks, Nginx static asset serving, and reverse proxy routing to FastAPI.
  4. Probes representative endpoints: `/health`, `/ready`, `/api/dashboard/overview`, `/api/communities`, `/docs`.
  5. Completely tears down test stack and networks (`docker compose down -v`).
  6. Never impacts running host or production containers.

### Stage 9: End-to-End Regression & Route Inventory
- **Dependencies:** `stage-5-backend-tests`, `stage-7-qwen-ollama-mocks`, `stage-8-docker-validation`
- **Verification Tasks:**
  1. Executes `tests/test_e2e_regression.py` validating the 9 core functional modules.
  2. Asserts the Tallur PC11 608691 invariant: AHP score 74.34, High tier, Priority Band 4.
  3. Executes `tests/test_route_inventory.py` to prevent documentation drift between live routes and API catalog.

### Stage 10: Artifact Publication to GHCR
- **Dependencies:** `stage-3-model-quality-evaluation`, `stage-7-qwen-ollama-mocks`, `stage-8-docker-validation`, `stage-9-e2e-regression`
- **Execution Condition:** Push to `master` or `main` (not on PRs).
- **Verification Tasks:**
  1. Seeds offline W&B cache for API container.
  2. Normalizes repository owner to lowercase per Docker OCI specification.
  3. Tags container images with Git commit SHA (`sha-<short_sha>`) and `latest`.
  4. Pushes `cyclone-assistant-api`, `cyclone-assistant-frontend`, and `cyclone-assistant-dashboard` to GitHub Container Registry.
  5. Emphasizes operational boundary: publishing images does NOT trigger automatic deployment.

---

## 4. Controlled Continuous Deployment (CD) Architecture

### Deployment Topology & Security Guardrails
The production CYCLONE INTEL platform is deployed on a dedicated self-hosted Linux host and published via Cloudflare Quick Tunnel:
- **Outbound Tunnel Only**: Traffic reaches the platform strictly through outbound Cloudflare Quick Tunnel (`*.trycloudflare.com`). No inbound SSH, TCP ports (80, 8000, 11434), or Docker sockets are exposed publicly.
- **Dedicated Self-Hosted Runner**: Installed in `/home/bhavanish/actions-runner` with labels `[self-hosted, linux, cyclone-runner]` and configured for automatic startup on system reboot via systemd.
- **Strict PR & Fork Isolation**: The runner NEVER executes untrusted pull-request or fork code. CD executes only via `workflow_dispatch` (with `CONFIRM-DEPLOY`) or `workflow_run` triggered by a successful `push` to `master` on `Bhavanish5041/cyclone-preparedness-assistant` when `vars.AUTO_CD_ENABLED == 'true'`.
- **Automatic CD Kill-Switch & Provenance Rules**:
  - Automatic CD remains **disabled by default** unless repository variable `AUTO_CD_ENABLED` is explicitly set to `'true'`.
  - Automatic runs target `vars.AUTO_CD_ENVIRONMENT || 'staging'` (restricted to `staging` or `production`, never `simulation`), respect GitHub Environment Protection Rules / Required Reviewers, and default services to `vars.AUTO_CD_SERVICES || 'api,dashboard'` so port-80 `cyclone-nginx` is preserved.
  - Commit SHA is taken strictly from `github.event.workflow_run.head_sha` (never `github.sha`), the immutable tag is derived as `sha-${RESOLVED_SHA:0:7}`, and `compare/master` status must be `identical` to reject stale/out-of-order CI runs.
  - External smoke tests default to disabled in automatic mode unless `vars.AUTO_CD_ENABLE_SMOKE_TESTS == 'true'` and a valid `https://` `vars.AUTO_CD_PUBLIC_TUNNEL_URL` are set (and are always excluded in `simulation`).
  - To enable automatic CD later, set `AUTO_CD_ENABLED=true` (and optional `AUTO_CD_ENVIRONMENT`, `AUTO_CD_SERVICES`) in GitHub repository variables; set it to `false` or delete it to disable immediately.
- **Ollama and Cloudflare Tunnel Isolation**: Host Ollama (`:11434`) and Cloudflare tunnel processes are completely excluded from deployment cutovers, ensuring zero LLM disruption or public tunnel flapping.

### CD Workflow Execution Sequence (`.github/workflows/manual-deploy.yml`)
1. **Trigger & Dual-Mode Provenance Resolution (`resolve_target`)**:
   - *Manual (`workflow_dispatch`)*: Operator supplies target environment (`simulation` | `staging` | `production`), immutable tag (`sha-<sha>` | `v*`), optional commit SHA, services, and `CONFIRM-DEPLOY`.
   - *Automatic (`workflow_run`)*: Fires after `CI Multi-Stage Pipeline - Cyclone Intel` completes with `conclusion == 'success'` on a `master` `push` when `AUTO_CD_ENABLED == 'true'`; resolves `workflow_run.head_sha`, derives `sha-<7char>`, enforces `compare/master` == `identical`, and defaults to `staging` + `api,dashboard`.
2. **Environment Approval & Concurrency Gate**: Acquires `cyclone-deployment-lock` (`cancel-in-progress: false`) and applies GitHub Environment Protection Rules (`environment: staging | production | simulation`).
3. **Self-Hosted Runner Pre-Deployment Integrity**: Checks out exact `target_commit` with `lfs: true`, runs `git lfs checkout` + LFS pointer verification, prepares cached runner venv, seeds offline W&B cache, validates `models/model_registry.json` SHA256 digests, and runs `tests/test_model_quality_gates.py`.
4. **Automated Cutover Engine (`scripts/deploy_production.py`)**:
   - Authenticates to GHCR (non-simulation), enforces port-80 conflict protection against standalone `cyclone-nginx`, and captures rollback state under `CYCLONE_DEPLOY_STATE_DIR`.
   - Pulls exact immutable GHCR images (`ghcr.io/bhavanish5041/cyclone-assistant-{api,dashboard,frontend}:sha-<7char>`).
   - Executes zero-downtime batched restart (`api` first, then dependents via `docker compose up -d --no-deps`).
   - Conducts multi-layer health probes; automatically rolls back all touched services on any health-check failure or timeout.
   - Records deployment audit logs to `logs/deployment.log`.
5. **Post-Deployment Validation & Read-Only Tunnel Smoke Tests**: Runs `scripts/validate_deployment.py` locally (non-simulation) and, if enabled with a valid `https://` tunnel URL in non-simulation mode, executes read-only `GET` contract checks against `/`, `/health`, `/ready`, `/api/health`, `/api/dashboard/overview`, `/api/districts`, and `/openapi.json`.
