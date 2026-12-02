"""Request ID tracking and structured JSON logging middleware for FastAPI."""

from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import sys
import time
from typing import Any, Dict, Optional
import uuid
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from src.privacy.log_sanitizer import attach_log_sanitizer, sanitize_log_message

logger = logging.getLogger("api_access")

# Async-safe request context variables for cross-logger correlation
request_id_ctx: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
request_method_ctx: ContextVar[Optional[str]] = ContextVar("request_method", default=None)
request_path_ctx: ContextVar[Optional[str]] = ContextVar("request_path", default=None)


class StructuredJsonFormatter(logging.Formatter):
    """Format log records as single-line JSON without exposing sensitive request payloads."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a LogRecord to structured JSON with request context when available."""
        payload: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": sanitize_log_message(record.getMessage()),
        }

        req_id = getattr(record, "request_id", None) or request_id_ctx.get()
        if req_id is not None:
            payload["request_id"] = str(req_id)

        method = getattr(record, "method", None) or request_method_ctx.get()
        if method is not None:
            payload["method"] = str(method)

        path = getattr(record, "path", None) or request_path_ctx.get()
        if path is not None:
            payload["path"] = str(path)

        status_code = getattr(record, "status_code", None)
        if status_code is not None:
            payload["status_code"] = int(status_code)

        duration_ms = getattr(record, "duration_ms", None)
        if duration_ms is not None:
            payload["duration_ms"] = float(duration_ms)

        error_type = getattr(record, "error_type", None)
        if error_type is not None:
            payload["error_type"] = str(error_type)
        elif record.exc_info and record.exc_info[0] is not None:
            payload["error_type"] = record.exc_info[0].__name__

        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def configure_structured_logging(level: int = logging.INFO) -> None:
    """Attach StructuredJsonFormatter and privacy sanitizer to root logger handlers."""
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    attach_log_sanitizer([root_logger])
    formatter = StructuredJsonFormatter()

    std_handlers = [
        h
        for h in root_logger.handlers
        if isinstance(h, logging.StreamHandler)
        and not isinstance(h, logging.FileHandler)
        and getattr(h, "stream", None) in (sys.stdout, sys.stderr)
    ]
    if std_handlers:
        for handler in std_handlers:
            handler.setFormatter(formatter)
    else:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Injects and propagates a unique X-Request-ID header on all incoming requests."""

    async def dispatch(self, request: Request, call_next) -> Response:
        # Extract existing X-Request-ID or generate new unique identifier
        req_id = request.headers.get("X-Request-ID")
        if not req_id:
            req_id = f"req_{uuid.uuid4().hex[:12]}"

        request.state.request_id = req_id
        method = request.method
        path = request.url.path

        token_id = request_id_ctx.set(req_id)
        token_method = request_method_ctx.set(method)
        token_path = request_path_ctx.set(path)
        start_time = time.perf_counter()

        logger.info(
            "Request started",
            extra={"request_id": req_id, "method": method, "path": path},
        )

        try:
            response: Response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Process-Time"] = f"{elapsed_ms / 1000.0:.4f}s"

            logger.info(
                "Request completed",
                extra={
                    "request_id": req_id,
                    "method": method,
                    "path": path,
                    "status_code": response.status_code,
                    "duration_ms": elapsed_ms,
                },
            )
            return response
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            logger.error(
                f"Request failed ({type(exc).__name__})",
                extra={
                    "request_id": req_id,
                    "method": method,
                    "path": path,
                    "status_code": 500,
                    "duration_ms": elapsed_ms,
                    "error_type": type(exc).__name__,
                },
            )
            raise
        finally:
            request_id_ctx.reset(token_id)
            request_method_ctx.reset(token_method)
            request_path_ctx.reset(token_path)
