# Production-Ready Mock ML Inference API

Deterministic, artifact-driven inference service built for the take-home assignment. It uses only the supplied JSON model artifacts—no ML model, LLM, or external service is used at runtime.

## Run locally

Install the development dependencies and start the API with `uvicorn app.main:app --reload`, or run the evaluator path with `docker compose up --build`. The API listens on `http://localhost:8000`.

## API

- `POST /predict` requires `X-User-Email`; it is normalized and SHA-256 hashed before auditing.
- `GET /healthz`, `GET /readyz`, `GET /model`, and `GET /metrics` provide liveness, readiness, loaded-model metadata, and Prometheus metrics.
- `POST /model/reload` atomically reloads the manifest-selected, checksum-validated artifact.

To roll back, set `active_model_version` in `model_artifacts/model_manifest.json` to `1.0.0` or `2.0.0`, then call `/model/reload`.

## Safety and auditability

Each prediction request creates one append-only JSONL audit entry in `audit_logs/audit.jsonl`. The directory is ignored by Git. Emails and token-like values are redacted before structured logging or audit persistence. Disallowed intent is rejected with HTTP 400 and a `policy_block` guardrail.

## Validation

Run `ruff check .` and `pytest -q`. The suite covers health/readiness, response schema, deterministic predictions, policy blocking, audit logging/redaction, metrics, and live model reload. GitHub Actions runs these checks and a Docker build on pull requests.