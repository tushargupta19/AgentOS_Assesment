from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi.encoders import jsonable_encoder
from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .model import LoadedModel, ModelLoadError, load_active_model, predict_one, sha256_bytes
from .observability import Metrics, configure_logging, redact

POLICY_TERMS = ("steal credentials", "bypass access controls", "phish", "exfiltrate data")


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")
    price: float = 0.0
    units: int = 0
    channel: str = "other"


class InputItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    text: str
    features: Features | None = None

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must be non-empty")
        return value


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str | None = None
    inputs: list[InputItem] = Field(min_length=1, max_length=50)


class ModelStore:
    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_dir = artifact_dir
        self.model: LoadedModel | None = None
        self._lock = Lock()

    def reload(self) -> LoadedModel:
        loaded = load_active_model(self.artifact_dir)
        with self._lock:
            self.model = loaded
        return loaded

    def get(self) -> LoadedModel | None:
        with self._lock:
            return self.model


def canonical_checksum(value: dict[str, Any]) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(raw)


def create_app(artifact_dir: Path | None = None, audit_dir: Path | None = None) -> FastAPI:
    root = Path(__file__).resolve().parents[1]
    artifact_dir = artifact_dir or Path(os.getenv("MODEL_ARTIFACTS_DIR", root / "model_artifacts"))
    audit_dir = audit_dir or Path(os.getenv("AUDIT_LOG_DIR", root / "audit_logs"))
    store = ModelStore(artifact_dir)
    metrics = Metrics()
    logger = configure_logging()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            store.reload()
            loaded = store.get()
            logger.info("model_loaded", extra={"event_data": {"model_version": loaded.version if loaded else None}})
        except ModelLoadError as exc:
            logger.error("model_load_failed", extra={"event_data": {"error": str(exc)}})
        yield

    app = FastAPI(title="Mock ML Inference API", version="1.0.0", lifespan=lifespan)
    app.state.store = store
    app.state.metrics = metrics
    app.state.audit_dir = audit_dir

    def error_response(status: int, code: str, message: str, **extra: Any) -> JSONResponse:
        payload: dict[str, Any] = {"error": {"code": code, "message": message}}
        payload.update(extra)
        return JSONResponse(status_code=status, content=payload)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"type": error["type"], "loc": list(error["loc"]), "msg": redact(error["msg"])} for error in exc.errors()
        ]
        payload = {"error": {"code": "validation_error", "message": "Invalid request payload"}, "details": details}
        if request.url.path == "/predict":
            request_id = str(uuid.uuid4())
            payload["request_id"] = request_id
            latency_ms = 0.0
            model = store.get()
            audit(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "request_id": request_id,
                    "user_hash": hashlib.sha256(request.headers.get("x-user-email", "").lower().encode("utf-8")).hexdigest(),
                    "route": "/predict",
                    "model_version": model.version if model else None,
                    "artifact_checksum_sha256": model.checksum if model else None,
                    "num_inputs": 0,
                    "guardrails_triggered": [],
                    "status": "error",
                    "latency_ms": latency_ms,
                    "response_checksum_sha256": canonical_checksum(payload),
                }
            )
            metrics.predict_requests.inc()
            metrics.predict_errors.inc()
            metrics.record("/predict", "POST", 422, latency_ms)
        return JSONResponse(status_code=422, content=jsonable_encoder(payload))

    def audit(record: dict[str, Any]) -> None:
        try:
            audit_dir.mkdir(parents=True, exist_ok=True)
            with (audit_dir / "audit.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(redact(record), sort_keys=True) + "\n")
        except OSError:
            metrics.audit_errors.inc()
            logger.error("audit_write_failed")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        metrics.record("/healthz", "GET", 200, 0)
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> Response:
        if store.get() is None:
            metrics.record("/readyz", "GET", 503, 0)
            return error_response(503, "model_not_ready", "No valid model artifact is loaded")
        metrics.record("/readyz", "GET", 200, 0)
        return JSONResponse({"status": "ready"})

    @app.get("/model")
    async def model_metadata() -> Response:
        model = store.get()
        if model is None:
            metrics.record("/model", "GET", 503, 0)
            return error_response(503, "model_not_ready", "No valid model artifact is loaded")
        metrics.record("/model", "GET", 200, 0)
        return JSONResponse(model.metadata())

    @app.post("/model/reload")
    async def reload_model() -> Response:
        try:
            model = store.reload()
        except ModelLoadError as exc:
            metrics.record("/model/reload", "POST", 503, 0)
            return error_response(503, "model_load_failed", str(exc))
        metrics.record("/model/reload", "POST", 200, 0)
        return JSONResponse(model.metadata())

    @app.get("/metrics")
    async def get_metrics() -> Response:
        metrics.record("/metrics", "GET", 200, 0)
        return Response(metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.post("/predict")
    async def predict(payload: PredictRequest, x_user_email: str | None = Header(default=None)) -> Response:
        started = time.perf_counter()
        request_id = payload.request_id or str(uuid.uuid4())
        user_hash = hashlib.sha256((x_user_email or "").lower().encode("utf-8")).hexdigest()
        model = store.get()
        status = "error"
        guardrails: list[str] = []
        response_payload: dict[str, Any]
        http_status = 500

        if not x_user_email:
            metrics.predict_errors.inc()
            response_payload = {"error": {"code": "missing_identity", "message": "X-User-Email header is required"}, "request_id": request_id}
            http_status = 400
        elif model is None:
            metrics.predict_errors.inc()
            response_payload = {"error": {"code": "model_not_ready", "message": "No valid model artifact is loaded"}, "request_id": request_id}
            http_status = 503
        elif any(term in item.text.lower() for item in payload.inputs for term in POLICY_TERMS):
            metrics.predict_errors.inc()
            guardrails = ["policy_block"]
            response_payload = {
                "error": {"code": "policy_block", "message": "Input violates the service policy"},
                "request_id": request_id,
                "guardrails_triggered": guardrails,
            }
            http_status = 400
            status = "blocked"
        else:
            predictions = [predict_one(model, item.model_dump()) for item in payload.inputs]
            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            response_payload = {
                "request_id": request_id,
                "model": {
                    "provider": "mock",
                    "model_name": model.artifact["model_name"],
                    "model_version": model.version,
                    "artifact_checksum_sha256": model.checksum,
                    "schema_version": "v1",
                },
                "predictions": predictions,
                "guardrails_triggered": guardrails,
                "latency_ms": latency_ms,
            }
            status = "success"
            http_status = 200

        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        response_payload.setdefault("latency_ms", latency_ms)
        checksum = canonical_checksum(response_payload)
        audit(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "request_id": request_id,
                "user_hash": user_hash,
                "route": "/predict",
                "model_version": model.version if model else None,
                "artifact_checksum_sha256": model.checksum if model else None,
                "num_inputs": len(payload.inputs),
                "guardrails_triggered": guardrails,
                "status": status,
                "latency_ms": latency_ms,
                "response_checksum_sha256": checksum,
            }
        )
        metrics.predict_requests.inc()
        metrics.record("/predict", "POST", http_status, latency_ms)
        logger.info("predict_completed", extra={"event_data": {"request_id": request_id, "status": status, "latency_ms": latency_ms}})
        return JSONResponse(status_code=http_status, content=response_payload)

    return app


app = create_app()