from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ModelLoadError(RuntimeError):
    """Raised when a model registry artifact is invalid."""


@dataclass(frozen=True)
class LoadedModel:
    artifact: dict[str, Any]
    artifact_path: Path
    checksum: str

    @property
    def version(self) -> str:
        return self.artifact["model_version"]

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": "mock",
            "model_name": self.artifact["model_name"],
            "model_version": self.version,
            "created_at": self.artifact["created_at"],
            "artifact_path": str(self.artifact_path),
            "artifact_checksum_sha256": self.checksum,
            "rule_config": self.artifact["rule_config"],
        }


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_active_model(artifact_dir: Path) -> LoadedModel:
    """Load and integrity-check the model selected by the versioned manifest."""
    try:
        manifest = json.loads((artifact_dir / "model_manifest.json").read_text("utf-8"))
        checksums = json.loads((artifact_dir / "CHECKSUMS.json").read_text("utf-8"))
        version = manifest["active_model_version"]
        relative_path = manifest["paths"][version]
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise ModelLoadError("Model manifest is missing or invalid") from exc

    artifact_path = (artifact_dir / relative_path).resolve()
    if artifact_path.parent != artifact_dir.resolve():
        raise ModelLoadError("Model artifact path must remain in the artifact directory")
    try:
        raw_artifact = artifact_path.read_bytes()
        checksum = sha256_bytes(raw_artifact)
        expected_checksum = checksums[relative_path]
        artifact = json.loads(raw_artifact)
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise ModelLoadError("Selected model artifact is missing or invalid") from exc

    if checksum != expected_checksum:
        raise ModelLoadError("Selected model artifact checksum does not match CHECKSUMS.json")
    if artifact.get("model_version") != version or "rule_config" not in artifact:
        raise ModelLoadError("Selected model artifact does not match the manifest")
    return LoadedModel(artifact=artifact, artifact_path=artifact_path, checksum=checksum)


def _matches_numeric_rule(rule: dict[str, Any], value: float, feature: str) -> bool:
    greater_than_or_equal = rule.get(f"if_{feature}_gte")
    less_than = rule.get(f"if_{feature}_lt")
    return (greater_than_or_equal is not None and value >= greater_than_or_equal) or (
        less_than is not None and value < less_than
    )


def _apply_numeric_rules(
    score: float, reasons: list[str], rules: list[dict[str, Any]], value: float, feature: str
) -> float:
    for rule in rules:
        if _matches_numeric_rule(rule, value, feature):
            reasons.append(rule["reason"])
            return score + float(rule["add"])
    return score


def predict_one(model: LoadedModel, item: dict[str, Any]) -> dict[str, Any]:
    """Apply artifact-defined rules in a fixed order for reproducible scoring."""
    config = model.artifact["rule_config"]
    features = item.get("features") or {}
    text = item["text"].lower()
    price = float(features.get("price", 0.0))
    units = int(features.get("units", 0))
    channel = str(features.get("channel", "other")).lower()

    score = float(config["base_score"])
    reasons: list[str] = []
    channel_weight = float(config["channel_weights"].get(channel, config["channel_weights"].get("other", 0.0)))
    score += channel_weight
    if channel_weight:
        reasons.append(f"channel_{channel}")

    score = _apply_numeric_rules(score, reasons, config["price_rules"], price, "price")
    score = _apply_numeric_rules(score, reasons, config["units_rules"], units, "units")
    for rule in config["text_rules"]:
        if any(keyword.lower() in text for keyword in rule["keywords_any"]):
            score += float(rule["add"])
            reasons.append(rule["reason"])

    score = round(max(0.0, min(1.0, score)), 6)
    thresholds = config["thresholds"]
    if score <= float(thresholds["low_risk_max"]):
        label = "low_risk"
    elif score <= float(thresholds["medium_risk_max"]):
        label = "medium_risk"
    else:
        label = "high_risk"
    return {"id": item["id"], "label": label, "score": score, "reasons": reasons}