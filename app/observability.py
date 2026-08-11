from __future__ import annotations

import json
import logging
import re
from collections import deque
from threading import Lock
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest

EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SECRET_PATTERN = re.compile(
    r"(?i)(?:api[_-]?key|token|secret|authorization)\s*[:=]\s*(?:bearer\s+)?[A-Za-z0-9._~+/=-]{8,}"
)


def redact(value: Any) -> Any:
    """Redact PII and common secret formats before logs or audit persistence."""
    if isinstance(value, str):
        value = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", value)
        return SECRET_PATTERN.sub("[REDACTED_SECRET]", value)
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "event_data", None)
        if extra:
            payload.update(redact(extra))
        return json.dumps(payload, sort_keys=True)


def configure_logging() -> logging.Logger:
    logger = logging.getLogger("inference_api")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.http_requests = Counter(
            "http_requests_total", "HTTP requests served", ["route", "method", "status"], registry=self.registry
        )
        self.predict_requests = Counter("predict_requests_total", "Prediction requests", registry=self.registry)
        self.predict_errors = Counter("predict_errors_total", "Prediction request errors", registry=self.registry)
        self.audit_errors = Counter("audit_write_errors_total", "Audit write failures", registry=self.registry)
        self.latency_p95 = Gauge("http_request_latency_ms_p95", "Approximate p95 request latency", registry=self.registry)
        self._latencies: deque[float] = deque(maxlen=200)
        self._lock = Lock()

    def record(self, route: str, method: str, status: int, latency_ms: float) -> None:
        self.http_requests.labels(route=route, method=method, status=str(status)).inc()
        with self._lock:
            self._latencies.append(latency_ms)
            ordered = sorted(self._latencies)
            index = max(0, int(len(ordered) * 0.95) - 1)
            self.latency_p95.set(ordered[index])

    def render(self) -> bytes:
        return generate_latest(self.registry)