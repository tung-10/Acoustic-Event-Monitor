"""Centralized configuration and environment loading for audio_node."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "config"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


def load_dotenv(env_path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from .env without overriding existing environment variables."""
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key:
            os.environ.setdefault(key, value)


def load_json(path: Path) -> dict[str, Any]:
    """Read and parse a UTF-8 JSON file."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_audio_dsp_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load shared audio capture and Log-Mel hyperparameters."""
    path = Path(config_path) if config_path is not None else (DEFAULT_CONFIG_DIR / "audio_dsp.json")
    return load_json(path)


@dataclass(frozen=True)
class MQTTSettings:
    broker: str
    port: int
    username: str | None
    password: str | None
    topic: str
    device_id: str
    keepalive_sec: int
    qos: int


@dataclass(frozen=True)
class InferenceSettings:
    model_path: Path
    labels_path: Path
    weights_path: Path
    min_event_confidence: float
    severity: dict[str, str]


@dataclass(frozen=True)
class AppSettings:
    mqtt: MQTTSettings
    inference: InferenceSettings


def load_app_settings(
    config_path: str | Path | None = None,
    models_dir: str | Path | None = None,
) -> AppSettings:
    """Load application config and apply .env / environment variable overrides."""
    load_dotenv()
    cfg_path = Path(config_path) if config_path is not None else (DEFAULT_CONFIG_DIR / "app_config.json")
    mdl_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    raw = load_json(cfg_path)

    mqtt_raw = raw["mqtt"]
    inf_raw = raw["inference"]

    mqtt = MQTTSettings(
        broker=os.environ.get("MQTT_BROKER", mqtt_raw["broker"]),
        port=int(os.environ.get("MQTT_PORT", mqtt_raw["port"])),
        username=os.environ.get("MQTT_USERNAME") or None,
        password=os.environ.get("MQTT_PASSWORD") or None,
        topic=os.environ.get("MQTT_TOPIC", mqtt_raw["topic"]),
        device_id=os.environ.get("DEVICE_ID", mqtt_raw["device_id"]),
        keepalive_sec=int(mqtt_raw.get("keepalive_sec", 60)),
        qos=int(mqtt_raw.get("qos", 1)),
    )
    inference = InferenceSettings(
        model_path=mdl_dir / inf_raw["default_model"],
        labels_path=mdl_dir / inf_raw["labels_file"],
        weights_path=mdl_dir / inf_raw["prior_weights_file"],
        min_event_confidence=float(inf_raw["min_event_confidence"]),
        severity=dict(inf_raw["severity"]),
    )
    return AppSettings(mqtt=mqtt, inference=inference)
