#!/usr/bin/env python3
"""Measure model prediction accuracy across confidence ranges using shared audio_node code."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from audio_node.config import PROJECT_ROOT
from audio_node.dsp.logmel import LogMelFrontend
from audio_node.inference.tflite_classifier import TFLiteSoundClassifier
from benchmark_models import read_labels, read_wav


def _confidence_report(rows: list[dict], bins: int, model_name: str) -> dict:
    correct_conf = [row["confidence"] for row in rows if row["correct"]]
    incorrect_conf = [row["confidence"] for row in rows if not row["correct"]]
    counts = [0] * bins
    correct_counts = [0] * bins
    conf_totals = [0.0] * bins

    for row in rows:
        index = min(int(row["confidence"] * bins), bins - 1)
        counts[index] += 1
        correct_counts[index] += int(row["correct"])
        conf_totals[index] += row["confidence"]

    ranges = []
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        count = counts[index]
        ranges.append({
            "confidence_range": f"{lower:.2f}-{upper:.2f}",
            "samples": count,
            "correct": correct_counts[index],
            "accuracy": correct_counts[index] / count if count else None,
            "mean_confidence": conf_totals[index] / count if count else None,
        })

    correct_count = sum(row["correct"] for row in rows)
    return {
        "model": model_name,
        "samples": len(rows),
        "correct": correct_count,
        "accuracy": correct_count / len(rows),
        "correct_prediction_confidence": {
            "min": min(correct_conf) if correct_conf else None,
            "max": max(correct_conf) if correct_conf else None,
            "mean": sum(correct_conf) / len(correct_conf) if correct_conf else None,
        },
        "incorrect_prediction_confidence": {
            "min": min(incorrect_conf) if incorrect_conf else None,
            "max": max(incorrect_conf) if incorrect_conf else None,
            "mean": sum(incorrect_conf) / len(incorrect_conf) if incorrect_conf else None,
        },
        "confidence_ranges": ranges,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=PROJECT_ROOT / "data" / "audio_test")
    parser.add_argument("--labels-csv", type=Path, default=PROJECT_ROOT / "data" / "audio_test" / "labels.csv")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "sound_classifier_int8_mixed.tflite")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "benchmark_results")
    parser.add_argument("--bins", type=int, default=10, help="Number of confidence ranges")
    args = parser.parse_args()
    if args.bins < 1:
        parser.error("--bins must be at least 1")

    labels_path = PROJECT_ROOT / "models" / "labels.json"
    weights_path = PROJECT_ROOT / "models" / "class_prior_weights.json"
    frontend = LogMelFrontend()
    classifier = TFLiteSoundClassifier(args.model.resolve(), labels_path, weights_path, threads=1)
    samples = read_labels(args.labels_csv, args.audio_dir, classifier.labels)

    rows = []
    for path, expected in samples:
        waveform, _ = read_wav(path, target_sr=frontend.sample_rate)
        result = classifier.classify_patches(frontend.extract_patches(waveform))
        rows.append({
            "file": str(path.relative_to(path.parents[1])),
            "true_label": expected,
            "predicted_label": result.label,
            "correct": result.label == expected,
            "confidence": result.confidence,
        })

    summary = _confidence_report(rows, args.bins, args.model.name)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.model.stem
    csv_path = args.output_dir / f"{stem}_confidence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    json_path = args.output_dir / f"{stem}_confidence_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"{summary['model']}: {summary['correct']}/{summary['samples']} correct ({summary['accuracy']:.1%})")
    print("\nConfidence range  Samples  Accuracy  Mean confidence")
    for row in summary["confidence_ranges"]:
        acc = f"{row['accuracy']:.1%}" if row["accuracy"] is not None else "N/A"
        mean = f"{row['mean_confidence']:.3f}" if row["mean_confidence"] is not None else "N/A"
        print(f"{row['confidence_range']:>16}  {row['samples']:>7}  {acc:>8}  {mean:>15}")
    print(f"\nPer-file results: {csv_path}")
    print(f"Summary: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
