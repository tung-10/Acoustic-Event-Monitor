"""Main CLI entry point for real-time I2S sound classification and MQTT alerting."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from audio_node.audio.i2s_streamer import I2SAudioStreamer
from audio_node.comms.mqtt_client import MQTTAlertPublisher, resolve_event
from audio_node.live_view import live_view
from audio_node.config import DEFAULT_CONFIG_DIR, DEFAULT_MODELS_DIR, load_app_settings
from audio_node.dsp.logmel import LogMelFrontend
from audio_node.inference.tflite_classifier import TFLiteSoundClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to TFLite model (defaults to config/app_config.json)",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
        help="Directory containing app_config.json and audio_dsp.json",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory containing TFLite model, labels.json, and class_prior_weights.json",
    )
    parser.add_argument("--threads", type=int, default=1, help="TFLite CPU threads")
    parser.add_argument("--device-index", type=int, default=None, help="Explicit sounddevice input index")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    return args


def main() -> int:
    args = parse_args()
    settings = load_app_settings(
        config_path=args.config_dir / "app_config.json",
        models_dir=args.models_dir,
    )
    model_path = args.model if args.model is not None else settings.inference.model_path
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    frontend = LogMelFrontend(config_path=args.config_dir / "audio_dsp.json")
    classifier = TFLiteSoundClassifier(
        model_path=model_path,
        labels_path=settings.inference.labels_path,
        weights_path=settings.inference.weights_path,
        threads=args.threads,
    )
    if set(classifier.labels) != set(settings.inference.severity):
        raise ValueError("app_config.json severity keys must match labels.json")

    try:
        with MQTTAlertPublisher(settings.mqtt) as publisher:
            with I2SAudioStreamer(
                config_path=args.config_dir / "audio_dsp.json",
                device_index=args.device_index,
            ) as streamer, live_view(optional=True) as view:
                print(f"Listening for I2S audio using {streamer.backend_name}...")
                while True:
                    started = time.monotonic()
                    if view is None:
                        patches = frontend.extract_patches(streamer.read_window())
                    else:
                        patches = view.extract(streamer, frontend)
                    result = classifier.classify_patches(patches)
                    event = resolve_event(
                        result.label,
                        result.confidence,
                        settings.inference.min_event_confidence,
                    )
                    publisher.publish_alert(
                        event,
                        result.confidence,
                        settings.inference.severity[result.label],
                    )
                    streamer.wait_for_next_window(started)
    except KeyboardInterrupt:
        print("Stopping audio node...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
