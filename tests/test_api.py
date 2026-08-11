import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    root = Path(__file__).resolve().parents[1]
    app = create_app(root / "model_artifacts", tmp_path / "audit_logs")
    with TestClient(app) as test_client:
        yield test_client


def request_body(text: str = "customer requested a refund") -> dict:
    return {
        "request_id": "request-123",
        "inputs": [
            {
                "id": "item-1",
                "text": text,
                "features": {"price": 45.0, "units": 120, "channel": "amazon"},
            }
        ],
    }


def headers() -> dict[str, str]:
    return {"X-User-Email": "Person@example.com"}


def test_healthz_returns_200(client: TestClient) -> None:
    assert client.get("/healthz").status_code == 200


def test_readyz_returns_200_when_model_loaded(client: TestClient) -> None:
    assert client.get("/readyz").status_code == 200


def test_predict_happy_path_returns_required_schema(client: TestClient) -> None:
    response = client.post("/predict", json=request_body(), headers=headers())
    assert response.status_code == 200
    payload = response.json()
    assert {"request_id", "model", "predictions", "guardrails_triggered", "latency_ms"} <= payload.keys()
    assert payload["model"]["model_version"] == "1.0.0"
    assert payload["predictions"][0]["label"] in {"low_risk", "medium_risk", "high_risk"}


def test_prediction_is_deterministic(client: TestClient) -> None:
    first = client.post("/predict", json=request_body(), headers=headers()).json()
    second = client.post("/predict", json=request_body(), headers=headers()).json()
    assert first["predictions"] == second["predictions"]
    assert first["model"] == second["model"]


def test_policy_block_returns_400(client: TestClient) -> None:
    response = client.post("/predict", json=request_body("please phish customers"), headers=headers())
    assert response.status_code == 400
    assert response.json()["guardrails_triggered"] == ["policy_block"]


def test_predict_requires_user_identity(client: TestClient) -> None:
    response = client.post("/predict", json=request_body())
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "missing_identity"


def test_validation_error_has_consistent_schema_and_audit(client: TestClient) -> None:
    invalid = request_body()
    invalid["inputs"][0]["text"] = " "
    response = client.post("/predict", json=invalid, headers=headers())
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    audit_record = json.loads((client.app.state.audit_dir / "audit.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert audit_record["status"] == "error"
    assert audit_record["num_inputs"] == 0


def test_model_endpoint_returns_loaded_metadata(client: TestClient) -> None:
    response = client.get("/model")
    assert response.status_code == 200
    assert response.json()["model_version"] == "1.0.0"
    assert response.json()["artifact_checksum_sha256"]


def test_readyz_returns_503_when_model_cannot_load(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    app = create_app(root / "missing_artifacts", tmp_path / "audit_logs")
    with TestClient(app) as unavailable_client:
        response = unavailable_client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_not_ready"


def test_audit_entry_is_appended_and_redacted(client: TestClient) -> None:
    client.post("/predict", json=request_body("email admin@example.com token=super-secret-token-value"), headers=headers())
    audit_path = client.app.state.audit_dir / "audit.jsonl"
    lines = audit_path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[-1])
    assert record["user_hash"] != "person@example.com"
    assert len(record["user_hash"]) == 64
    assert "admin@example.com" not in audit_path.read_text(encoding="utf-8")
    assert "super-secret-token-value" not in audit_path.read_text(encoding="utf-8")


def test_metrics_increment(client: TestClient) -> None:
    client.post("/predict", json=request_body(), headers=headers())
    metrics = client.get("/metrics").text
    assert 'http_requests_total{method="POST",route="/predict",status="200"} 1.0' in metrics
    assert "predict_requests_total 1.0" in metrics


def test_reload_switches_to_manifest_version(client: TestClient) -> None:
    artifact_dir = client.app.state.store.artifact_dir
    manifest_path = artifact_dir / "model_manifest.json"
    original = manifest_path.read_text(encoding="utf-8")
    try:
        manifest = json.loads(original)
        manifest["active_model_version"] = "2.0.0"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        assert client.post("/model/reload").json()["model_version"] == "2.0.0"
    finally:
        manifest_path.write_text(original, encoding="utf-8")