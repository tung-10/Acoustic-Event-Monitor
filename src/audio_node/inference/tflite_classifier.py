"""Shared TFLite acoustic event classifier with prior-weight calibration."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np


def load_interpreter():
    """Import TFLite Interpreter from ai-edge-litert or tflite-runtime."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError as exc:
            raise RuntimeError(
                "Install ai-edge-litert or tflite-runtime in this Python environment "
                "to run the TFLite model."
            ) from exc
    return Interpreter


def encode_input(patches: np.ndarray, detail: dict[str, Any]) -> np.ndarray:
    """Quantize float32 Log-Mel patches if the model expects integer inputs."""
    dtype = detail["dtype"]
    if np.issubdtype(dtype, np.integer):
        scale, zero_point = detail["quantization"]
        if scale <= 0:
            raise ValueError("Integer model input has invalid quantization parameters")
        limits = np.iinfo(dtype)
        patches = np.clip(np.rint(patches / scale + zero_point), limits.min, limits.max)
    return patches.astype(dtype)


def decode_output(values: np.ndarray, detail: dict[str, Any]) -> np.ndarray:
    """Dequantize integer model outputs back to float32 probabilities."""
    if np.issubdtype(values.dtype, np.integer):
        scale, zero_point = detail["quantization"]
        if scale <= 0:
            raise ValueError("Integer model output has invalid quantization parameters")
        return (values.astype(np.float32) - zero_point) * scale
    return values.astype(np.float32)


@dataclass(frozen=True)
class PredictionResult:
    label: str
    confidence: float
    probabilities: np.ndarray
    patch_probs: np.ndarray
    inference_seconds: float


class TFLiteSoundClassifier:
    """Run quantized or float TFLite audio classification on (N, 96, 64) patches."""

    def __init__(
        self,
        model_path: str | Path,
        labels_path: str | Path,
        weights_path: str | Path,
        threads: int = 1,
        expected_patch_shape: tuple[int, int] = (96, 64),
    ) -> None:
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self.weights_path = Path(weights_path)
        if threads < 1:
            raise ValueError("threads must be at least 1")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        if not self.labels_path.is_file():
            raise FileNotFoundError(f"Labels file not found: {self.labels_path}")
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Weights file not found: {self.weights_path}")

        self.labels: list[str] = json.loads(self.labels_path.read_text(encoding="utf-8"))["labels"]
        weights_by_label: dict[str, float] = json.loads(
            self.weights_path.read_text(encoding="utf-8")
        )
        if set(weights_by_label) != set(self.labels):
            raise ValueError(
                f"{self.weights_path} must define one weight for each label in {self.labels}"
            )
        self.weights = np.asarray(
            [weights_by_label[label] for label in self.labels], dtype=np.float32
        )
        if not np.all(np.isfinite(self.weights)) or np.any(self.weights <= 0):
            raise ValueError(f"{self.weights_path} must contain finite, positive class weights")

        interpreter_cls = load_interpreter()
        self.interpreter = interpreter_cls(model_path=str(self.model_path), num_threads=threads)
        self.interpreter.allocate_tensors()
        self.input_detail = self.interpreter.get_input_details()[0]
        self.output_detail = self.interpreter.get_output_details()[0]

        shape = tuple(int(dim) for dim in self.input_detail["shape"])
        signature = tuple(int(dim) for dim in self.input_detail.get("shape_signature", shape))
        if len(shape) != 3 or shape[1:] != expected_patch_shape:
            raise ValueError(f"Expected model input shape [N, {expected_patch_shape[0]}, {expected_patch_shape[1]}], got {shape}")
        output_shape = tuple(int(dim) for dim in self.output_detail["shape"])
        if not output_shape or output_shape[-1] != len(self.labels):
            raise ValueError(
                f"Expected {len(self.labels)} model outputs for {self.labels}, got {output_shape}"
            )

        self._patch_shape = expected_patch_shape
        self._dynamic_batch = signature[0] == -1
        self._batch_size = shape[0]

    def predict_patches(self, patches: np.ndarray) -> tuple[np.ndarray, float]:
        """Run inference over (N, 96, 64) patches and return (patch_probs, inference_seconds)."""
        if len(patches) == 0:
            raise ValueError("Audio window did not produce any model input patches")

        if self._dynamic_batch and len(patches) != self._batch_size:
            self.interpreter.resize_tensor_input(
                self.input_detail["index"],
                [len(patches), self._patch_shape[0], self._patch_shape[1]],
            )
            self.interpreter.allocate_tensors()
            self.input_detail = self.interpreter.get_input_details()[0]
            self.output_detail = self.interpreter.get_output_details()[0]
            self._batch_size = len(patches)

        batch_size = self._batch_size
        patch_outputs: list[np.ndarray] = []
        elapsed = 0.0

        for start in range(0, len(patches), batch_size):
            batch = patches[start : start + batch_size]
            actual_count = len(batch)
            if actual_count < batch_size:
                batch = np.concatenate(
                    [batch, np.repeat(batch[-1:], batch_size - actual_count, axis=0)],
                    axis=0,
                )
            input_tensor = encode_input(batch, self.input_detail)
            begin = time.perf_counter()
            self.interpreter.set_tensor(self.input_detail["index"], input_tensor)
            self.interpreter.invoke()
            raw_output = self.interpreter.get_tensor(self.output_detail["index"])
            elapsed += time.perf_counter() - begin

            probs = decode_output(raw_output, self.output_detail).reshape(batch_size, -1)
            if probs.shape[1] != len(self.labels):
                raise ValueError(
                    f"Expected {len(self.labels)} model outputs, got {probs.shape[1]}"
                )
            if not np.all(np.isfinite(probs)) or np.any(probs < 0):
                raise ValueError("Model produced invalid class probabilities")
            patch_outputs.append(probs[:actual_count])

        return np.concatenate(patch_outputs, axis=0), elapsed

    def classify_patches(self, patches: np.ndarray) -> PredictionResult:
        """Predict class probabilities for patches and apply prior-weight calibration."""
        patch_probs, elapsed = self.predict_patches(patches)
        adjusted_scores = np.mean(patch_probs, axis=0) * self.weights
        score_total = float(np.sum(adjusted_scores))
        if not np.all(np.isfinite(adjusted_scores)) or np.any(adjusted_scores < 0) or score_total <= 0:
            raise ValueError("Model produced invalid adjusted class scores")

        normalized = adjusted_scores / score_total
        predicted_index = int(np.argmax(normalized))
        return PredictionResult(
            label=self.labels[predicted_index],
            confidence=float(normalized[predicted_index]),
            probabilities=normalized,
            patch_probs=patch_probs,
            inference_seconds=elapsed,
        )
