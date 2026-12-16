"""MQTT publisher and alert formatting for smart building acoustic events."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

from audio_node.config import MQTTSettings


def resolve_event(label: str, confidence: float, min_event_confidence: float) -> str:
    """Map background or low-confidence detections to 'normal'."""
    if label == "background" or confidence < min_event_confidence:
        return "normal"
    return label


def build_alert_payload(
    device_id: str,
    event: str,
    confidence: float,
    severity: str,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Build JSON-serializable MQTT alert payload."""
    ts = timestamp or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    return {
        "device_id": device_id,
        "event": event,
        "confidence": float(confidence),
        "severity": severity,
        "timestamp": ts,
        "status": "alert",
    }


class MQTTAlertPublisher:
    """Manage MQTT broker connection and publish acoustic event alerts."""

    def __init__(self, settings: MQTTSettings) -> None:
        self.settings = settings
        self._client = None

    def connect(self) -> "MQTTAlertPublisher":
        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:
            raise RuntimeError(
                "Install paho-mqtt in this Python environment to publish MQTT results."
            ) from exc

        callback_api = getattr(mqtt, "CallbackAPIVersion", None)
        if callback_api is None:
            client = mqtt.Client(client_id=self.settings.device_id)
        else:
            client = mqtt.Client(
                callback_api_version=callback_api.VERSION2,
                client_id=self.settings.device_id,
            )

        if self.settings.username is not None:
            client.username_pw_set(self.settings.username, self.settings.password)

        print(f"Connecting to MQTT broker {self.settings.broker}:{self.settings.port}...")
        try:
            client.connect(self.settings.broker, self.settings.port, self.settings.keepalive_sec)
        except OSError as exc:
            raise ConnectionError(
                f"Could not connect to MQTT broker at {self.settings.broker}:{self.settings.port}: {exc}. "
                "Check that the broker is running, listening on this address and port, "
                "and reachable through the firewall."
            ) from exc
        client.loop_start()
        self._client = client
        return self

    def publish_alert(self, event: str, confidence: float, severity: str) -> None:
        """Publish an alert if the resolved event is abnormal."""
        if event == "normal":
            return
        if self._client is None:
            raise RuntimeError("MQTTAlertPublisher is not connected")

        payload = build_alert_payload(
            device_id=self.settings.device_id,
            event=event,
            confidence=confidence,
            severity=severity,
        )
        encoded = json.dumps(payload)
        result = self._client.publish(self.settings.topic, encoded, qos=self.settings.qos)
        if result.rc != 0:
            raise RuntimeError(f"MQTT publish failed with result code {result.rc}")
        result.wait_for_publish(timeout=10)
        if not result.is_published():
            raise TimeoutError(
                f"Timed out publishing an event to MQTT topic {self.settings.topic!r}"
            )
        print(f"Published to {self.settings.topic}: {encoded}")

    def close(self) -> None:
        if self._client is not None:
            self._client.loop_stop()
            self._client.disconnect()
            self._client = None

    def __enter__(self) -> "MQTTAlertPublisher":
        return self.connect()

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.close()
