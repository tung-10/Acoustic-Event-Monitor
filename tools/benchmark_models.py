#!/usr/bin/env python3
"""Benchmark TFLite sound classifiers on a labeled WAV test set using shared audio_node code."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import resource
import sys
import time
import wave

import numpy as np

from audio_node.config import PROJECT_ROOT
from audio_node.dsp.logmel import LogMelFrontend
from audio_node.inference.tflite_classifier import TFLiteSoundClassifier

DEFAULT_MODELS = (
    PROJECT_ROOT / "models" / "sound_classifier_int8_mixed.tflite",
    PROJECT_ROOT / "models" / "archive" / "sound_classifier_int16x8.tflite",
)


def _decode_pcm(raw: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if sample_width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sample_width == 3:
        values = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = values[:, 0] | (values[:, 1] << 8) | (values[:, 2] << 16)
        values = (values ^ 0x800000) - 0x800000
        return values.astype(np.float32) / 8388608.0
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    raise ValueError(f"Unsupported PCM sample width: {sample_width} bytes")


def read_wav(path: Path, target_sr: int = 16000) -> tuple[np.ndarray, float]:
    """Read an uncompressed PCM WAV file as mono float32 resampled to target_sr."""
    with wave.open(str(path), "rb") as wav:
        if wav.getcomptype() != "NONE":
            raise ValueError(f"Compressed WAV is not supported: {path}")
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frames = wav.getnframes()
        samples = _decode_pcm(wav.readframes(frames), sample_width)

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    duration = len(samples) / sample_rate
    if sample_rate != target_sr:
        output_length = max(1, round(len(samples) * target_sr / sample_rate))
        old_times = np.arange(len(samples), dtype=np.float64) / sample_rate
        new_times = np.arange(output_length, dtype=np.float64) / target_sr
        samples = np.interp(new_times, old_times, samples).astype(np.float32)
    return samples.astype(np.float32), duration


def read_labels(csv_path: Path, audio_dir: Path, valid_labels: list[str]) -> list[tuple[Path, str]]:
    """Load labeled WAV sample paths from CSV and verify they reside inside audio_dir."""
    samples: list[tuple[Path, str]] = []
    audio_root = audio_dir.resolve()
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not {"file", "cls"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{csv_path} must have 'file' and 'cls' columns")
        for row in reader:
            path = (audio_root / row["file"]).resolve()
            if not path.is_relative_to(audio_root):
                raise ValueError(f"Audio path is outside the test directory: {row['file']}")
            label = row["cls"]
            if label not in valid_labels:
                raise ValueError(f"Unknown label {label!r} in {csv_path}")
            if not path.is_file():
                raise FileNotFoundError(f"Test audio file not found: {path}")
            samples.append((path, label))
    if not samples:
        raise ValueError(f"No test samples found in {csv_path}")
    return samples


def _current_rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024.0 if sys.platform.startswith("linux") else peak / (1024.0 * 1024.0)


def _system_cpu_counters() -> tuple[int, int] | None:
    try:
        fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
        values = [int(v) for v in fields]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        return sum(values), idle
    except (OSError, ValueError, IndexError):
        return None


def _cpu_percent(before: tuple[int, int] | None, after: tuple[int, int] | None) -> float | None:
    if before is None or after is None:
        return None
    total_delta = after[0] - before[0]
    if total_delta <= 0:
        return None
    idle_delta = after[1] - before[1]
    return max(0.0, 100.0 * (total_delta - idle_delta) / total_delta)


def _temperature_c() -> float | None:
    readings = []
    for path in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            value = float(path.read_text().strip())
            readings.append(value / 1000.0 if value > 1000 else value)
        except (OSError, ValueError):
            continue
    return max(readings) if readings else None


def _round_or_none(value: float | None, digits: int = 3) -> float | None:
    return round(value, digits) if value is not None and math.isfinite(value) else None


def run_model(
    model_path: Path,
    samples: list[tuple[Path, str]],
    labels_path: Path,
    weights_path: Path,
    output_dir: Path,
    threads: int,
) -> dict:
    frontend = LogMelFrontend()
    classifier = TFLiteSoundClassifier(
        model_path=model_path,
        labels_path=labels_path,
        weights_path=weights_path,
        threads=threads,
    )

    # Warmup pass
    first_wave, _ = read_wav(samples[0][0], target_sr=frontend.sample_rate)
    classifier.predict_patches(frontend.extract_patches(first_wave)[:1])

    rows = []
    inference_total = 0.0
    audio_seconds = 0.0
    patch_total = 0
    temperatures: list[float] = []
    rss_readings: list[float] = []
    process_cpu_start = time.process_time()
    system_cpu_start = _system_cpu_counters()
    benchmark_start = time.perf_counter()

    if (temp := _temperature_c()) is not None:
        temperatures.append(temp)
    if (rss := _current_rss_mb()) is not None:
        rss_readings.append(rss)

    for path, expected in samples:
        start = time.perf_counter()
        waveform, duration = read_wav(path, target_sr=frontend.sample_rate)
        patches = frontend.extract_patches(waveform)
        preprocessing_seconds = time.perf_counter() - start

        result = classifier.classify_patches(patches)
        clip_seconds = time.perf_counter() - start

        inference_total += result.inference_seconds
        audio_seconds += duration
        patch_total += len(patches)
        rows.append({
            "file": str(path.relative_to(path.parents[1])),
            "true_label": expected,
            "predicted_label": result.label,
            "correct": result.label == expected,
            "patches": len(patches),
            "audio_seconds": duration,
            "preprocess_seconds": preprocessing_seconds,
            "inference_seconds": result.inference_seconds,
            "end_to_end_seconds": clip_seconds,
            "inference_ms_per_patch": result.inference_seconds * 1000.0 / len(patches),
            "real_time_factor": duration / result.inference_seconds if result.inference_seconds else None,
            "end_to_end_real_time_factor": duration / clip_seconds if clip_seconds else None,
        })
        if (temp := _temperature_c()) is not None:
            temperatures.append(temp)
        if (rss := _current_rss_mb()) is not None:
            rss_readings.append(rss)

    benchmark_seconds = time.perf_counter() - benchmark_start
    process_cpu_seconds = time.process_time() - process_cpu_start
    system_cpu = _cpu_percent(system_cpu_start, _system_cpu_counters())
    temperature_end = _temperature_c()
    if temperature_end is not None:
        temperatures.append(temperature_end)

    correct_count = sum(row["correct"] for row in rows)
    summary = {
        "model": model_path.name,
        "samples": len(rows),
        "correct": correct_count,
        "accuracy": correct_count / len(rows),
        "patches": patch_total,
        "audio_seconds": audio_seconds,
        "benchmark_seconds": benchmark_seconds,
        "clips_per_benchmark_second": len(rows) / benchmark_seconds if benchmark_seconds else None,
        "audio_realtime_factor_end_to_end": audio_seconds / benchmark_seconds if benchmark_seconds else None,
        "inference_seconds": inference_total,
        "inference_ms_per_clip": inference_total * 1000.0 / len(rows),
        "inference_ms_per_patch": inference_total * 1000.0 / patch_total,
        "clips_per_inference_second": len(rows) / inference_total if inference_total else None,
        "patches_per_inference_second": patch_total / inference_total if inference_total else None,
        "audio_realtime_factor": audio_seconds / inference_total if inference_total else None,
        "process_cpu_percent_of_one_core": 100.0 * process_cpu_seconds / benchmark_seconds if benchmark_seconds else None,
        "system_cpu_percent": system_cpu,
        "current_rss_mb": _current_rss_mb(),
        "peak_rss_mb": max(rss_readings) if rss_readings else _peak_rss_mb(),
        "temperature_start_c": temperatures[0] if temperatures else None,
        "temperature_end_c": temperature_end,
        "temperature_max_c": max(temperatures) if temperatures else None,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = model_path.stem
    csv_path = output_dir / f"{stem}_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    json_path = output_dir / f"{stem}_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n{model_path.name}")
    print(f"  Accuracy: {correct_count}/{len(rows)} ({summary['accuracy']:.1%})")
    print(f"  Inference: {summary['inference_ms_per_clip']:.2f} ms/clip, {summary['inference_ms_per_patch']:.2f} ms/patch")
    print(f"  Speed: {summary['audio_realtime_factor']:.2f}x real time; {summary['clips_per_inference_second']:.2f} clips/inference-second")
    print(f"  End-to-end speed: {summary['audio_realtime_factor_end_to_end']:.2f}x real time; {summary['clips_per_benchmark_second']:.2f} clips/second")
    print(f"  RAM: current {_round_or_none(summary['current_rss_mb'])} MB, peak {summary['peak_rss_mb']:.1f} MB")
    print(f"  Results: {csv_path}")
    print(f"  Summary: {json_path}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=PROJECT_ROOT / "data" / "audio_test")
    parser.add_argument("--labels-csv", type=Path, default=PROJECT_ROOT / "data" / "audio_test" / "labels.csv")
    parser.add_argument("--models", nargs="+", default=[str(p) for p in DEFAULT_MODELS if p.is_file()])
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "benchmark_results")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")

    labels_path = PROJECT_ROOT / "models" / "labels.json"
    weights_path = PROJECT_ROOT / "models" / "class_prior_weights.json"
    valid_labels = json.loads(labels_path.read_text(encoding="utf-8"))["labels"]
    samples = read_labels(args.labels_csv, args.audio_dir, valid_labels)

    summaries = []
    for model in args.models:
        summaries.append(
            run_model(Path(model).resolve(), samples, labels_path, weights_path, args.output_dir, args.threads)
        )
    print(f"\nProcessed {len(samples)} labeled WAV files with {len(summaries)} model(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
