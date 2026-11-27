# Phase 3 Sprint 1 Report: Observability Foundation

**Experiment ID:** `EXP-P3-S1`  
**Status:** Completed  
**Verification Session:** Current working session (`2026-11-27 UTC` / `2026-11-28 IST`; no standalone timestamped JSON report artifact exists for Sprint 1).

---

## 1. Objective

Establish production-grade API observability without rebuilding existing Prometheus or middleware infrastructure by:
1. Wiring existing Prometheus inference metrics into the primary v2 prediction endpoint `POST /api/models/predict` ([models.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/models.py)).
2. Converting plain-text FastAPI access and application logs to single-line structured JSON correlated by `X-Request-ID`.
3. Preserving `X-Request-ID` and `X-Process-Time` response headers while keeping logs privacy-conscious and Prometheus labels cardinality-bounded.

---

## 2. Implementation Details

### 2.1 Primary Inference Endpoint Prometheus Instrumentation
Prior to Sprint 1, only the legacy endpoint `POST /api/v1/model/predict` ([legacy_v1.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/legacy_v1.py#L431-L438)) called `record_inference_success()` and `record_inference_error()`. Sprint 1 wired the exact same helpers from [prometheus_metrics.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/prometheus_metrics.py) into `predict_model_tier()` in [models.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/models.py#L34-L195):

- **Success Path (`record_inference_success`):**
  - Measures inference duration around `model.predict()` / `model.predict_proba()` via `time.perf_counter()`.
  - Records `cyclone_model_inference_requests_total{status="success"}`, `cyclone_model_inference_duration_seconds{model_version=...}`, `cyclone_model_predictions_tier_total{tier=...}`, `cyclone_model_boundary_cases_total{tier=...}` (when `is_boundary` is `True`), and `cyclone_model_ahp_disagreements_total{agreement_status, ahp_tier, predicted_tier}` when `ahp_tier` is available.
  - Maps boolean `ahp_agreement` to bounded status strings `"FULL_AGREEMENT"` (`True`), `"BORDERLINE_DISAGREEMENT"` (`False`), or `None`.
- **Error Paths (`record_inference_error`):**
  - Model container unloaded (`503`): `error_type="model_unavailable"`.
  - Missing both `area_id` and `features`, invalid/incomplete feature payload, or bad row feature engineering (`422`): `error_type="validation_error"`.
  - Unknown community identifier (`404`): `error_type="not_found"`.
  - Unexpected model inference exception (`500`): `error_type="runtime_error"`.

### 2.2 Structured JSON Logging & Request ID Correlation
Implemented in [request_id.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/middleware/request_id.py) and enabled at module initialization in [main.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/main.py#L57-L58):

- **Async-Safe Request Context:** `request_id_ctx`, `request_method_ctx`, and `request_path_ctx` (`contextvars.ContextVar`) are bound at the start of `RequestIDMiddleware.dispatch()` and reset in a `finally` block. Any downstream logger (e.g., `api_models`, `cyclone_api`) emitting a log record during request handling automatically inherits `request_id`, `method`, and `path`.
- **`StructuredJsonFormatter`:** Emits compact single-line JSON (`json.dumps(..., separators=(",", ":"))`) with:
  - `timestamp` (UTC ISO-8601 from `record.created`)
  - `level` (`record.levelname`)
  - `logger` (`record.name`)
  - `message` (`record.getMessage()`)
  - Optional contextual fields when available: `request_id`, `method`, `path`, `status_code`, `duration_ms`, `error_type` (exception class name).
- **`configure_structured_logging()`:** Attaches `StructuredJsonFormatter` to stdout/stderr `StreamHandler` instances on the root logger without clobbering pytest's `LogCaptureHandler`.

### 2.3 Request Timing & Header Preservation
- `RequestIDMiddleware` preserves incoming `X-Request-ID` headers or generates `req_<12-hex-chars>`, sets `request.state.request_id`, and writes `X-Request-ID` and `X-Process-Time` (`<seconds>.4fs`) onto the response.
- Request duration in milliseconds (`duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)`) is logged on request completion and failure.

### 2.4 Privacy & Cardinality Safeguards
- **Logs:** Removed client IP logging (`request.client.host`), never log query strings (`request.url.query`), authorization headers, or request feature dictionaries, and log `type(exc).__name__` (`error_type`) rather than raw exception strings in `global_exception_handler` ([main.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/main.py#L181-L190)) and `predict_model_tier()` ([models.py](file:///home/bhavanish/cyclone-preparedness-assistant/api/routers/models.py#L135)).
- **Prometheus Labels:** All inference labels are sanitized via `ALLOWED_TIERS`, `ALLOWED_ERROR_TYPES`, `ALLOWED_AGREEMENT_STATUSES`, and `ALLOWED_METHODS` in [prometheus_metrics.py](file:///home/bhavanish/cyclone-preparedness-assistant/src/monitoring/prometheus_metrics.py#L38-L51). `get_normalized_endpoint()` resolves Starlette's matched `APIRoute.path` (`endpoint="/models/predict"`), ensuring village names, PC11 IDs, and SHRIDs never appear in `/metrics`.

---

## 3. Architectural Integration

- **HTTP Middleware Stack:** `prometheus_metrics_middleware` records HTTP counts and latency across all endpoints; `RequestIDMiddleware` manages `X-Request-ID`, `X-Process-Time`, `ContextVar` correlation, and JSON access logs.
- **Metrics Exposition & Scraping:** `GET /metrics` exposes `prometheus_client.REGISTRY`, configured for scraping every `10s` by the `prometheus` container in [prometheus.yml](file:///home/bhavanish/cyclone-preparedness-assistant/monitoring/prometheus/prometheus.yml) and [docker-compose.yml](file:///home/bhavanish/cyclone-preparedness-assistant/docker-compose.yml).

---

## 4. Test Evidence

1. **Targeted Pytest Execution:**
   ```bash
   .venv/bin/pytest tests/test_prometheus_observability.py tests/test_structured_logging.py tests/test_api_v2_inference_and_lifecycle.py tests/test_api_model_inference.py -v
   ```
   - **Outcome:** **47 passed** (`12` in [test_prometheus_observability.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_prometheus_observability.py), `3` in [test_structured_logging.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_structured_logging.py), `8` in [test_api_v2_inference_and_lifecycle.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_api_v2_inference_and_lifecycle.py), `24` in [test_api_model_inference.py](file:///home/bhavanish/cyclone-preparedness-assistant/tests/test_api_model_inference.py)).
   - Verified behaviors: `/api/models/predict` success/tier/AHP-agreement counters, `not_found`/`validation_error`/`model_unavailable`/`runtime_error` counters, absence of dynamic `area_id` values in `/metrics`, JSON schema fields, `X-Request-ID` & `X-Process-Time` headers, downstream `api_models` log correlation, `ContextVar` cleanup, and secret/query-param omission.
2. **Static Syntax & Undefined Name Check:**
   ```bash
   .venv/bin/flake8 api/main.py api/middleware/request_id.py api/routers/models.py tests/test_prometheus_observability.py tests/test_structured_logging.py --select=E9,F63,F7,F82 --show-source --statistics
   ```
   - **Outcome:** Exited `0` (0 issues).

---

## 5. Limitations & Remaining Work

- Does not yet export distributional drift or retraining gauges to `/metrics`.
- Does not yet include a Grafana container/dashboard or persistent append-only audit log storage.
- `get_normalized_endpoint()` resolves the primary mounted route template as `endpoint="/models/predict"`, whereas `RequestIDMiddleware` logs the full request path `/api/models/predict` (both intentional, documented here for query consistency).
