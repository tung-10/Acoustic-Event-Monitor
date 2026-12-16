"""Unit tests for MQTT event resolution, quantization helpers, and TFLite inference."""

import numpy as np

from audio_node.comms.mqtt_client import build_alert_payload, resolve_event
from audio_node.config import DEFAULT_MODELS_DIR
from audio_node.dsp.logmel import LogMelFrontend
from audio_node.inference.tflite_classifier import TFLiteSoundClassifier, decode_output, encode_input


def test_resolve_event_and_payload():
    assert resolve_event("background", 0.99, 0.4) == "normal"
    assert resolve_event("glass_break", 0.39, 0.4) == "normal"
    assert resolve_event("glass_break", 0.40, 0.4) == "glass_break"

    payload = build_alert_payload("pi4_sensor_01", "alarm", 0.85, "critical", timestamp="2026-12-12T00:00:00Z")
    assert payload == {
        "device_id": "pi4_sensor_01",
        "event": "alarm",
        "confidence": 0.85,
        "severity": "critical",
        "timestamp": "2026-12-12T00:00:00Z",
        "status": "alert",
    }


def test_quantize_dequantize_roundtrip():
    detail = {"dtype": np.int8, "quantization": (0.1, 0)}
    arr = np.array([[0.5, -0.3]], dtype=np.float32)
    q = encode_input(arr, detail)
    assert q.dtype == np.int8
    dq = decode_output(q, detail)
    assert np.allclose(dq, arr, atol=1e-5)


def test_default_tflite_model_inference():
    model_path = DEFAULT_MODELS_DIR / "sound_classifier_int8_mixed.tflite"
    labels_path = DEFAULT_MODELS_DIR / "labels.json"
    weights_path = DEFAULT_MODELS_DIR / "class_prior_weights.json"
    if not model_path.is_file():
        return

    frontend = LogMelFrontend()
    classifier = TFLiteSoundClassifier(model_path, labels_path, weights_path, threads=1)
    patches = frontend.extract_patches(np.zeros(15360, dtype=np.float32))
    result = classifier.classify_patches(patches)

    assert result.label in classifier.labels
    assert 0.0 <= result.confidence <= 1.0
    assert np.isclose(np.sum(result.probabilities), 1.0, atol=1e-4)
