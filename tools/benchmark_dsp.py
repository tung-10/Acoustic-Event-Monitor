"""Time the live Log-Mel frontend on labeled WAV windows, without capture or AI."""
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from audio_node.config import PROJECT_ROOT, load_audio_dsp_config
from audio_node.dsp.logmel import LogMelFrontend
from benchmark_models import read_labels, read_wav

DATA = PROJECT_ROOT / "data" / "audio_test"
OUT = PROJECT_ROOT / "data" / "benchmark_results"


def dataset():
    labels = json.loads((PROJECT_ROOT / "models/labels.json").read_text())["labels"]
    return read_labels(DATA / "labels.csv", DATA, labels)


def windows(path, frontend):
    """Follow the live hop grid. Only pad clips shorter than one window."""
    audio = load_audio_dsp_config()["audio"]
    size = round(audio["window_duration_sec"] * frontend.sample_rate)
    step = round(audio["hop_duration_sec"] * frontend.sample_rate)
    x, _ = read_wav(path, frontend.sample_rate)
    if not x.size:
        raise ValueError(f"Empty WAV: {path}")
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    for start in range(0, len(x) - size + 1, step):
        yield start, x[start:start + size]


def main():
    frontend = LogMelFrontend()
    audio = load_audio_dsp_config()["audio"]
    budget = audio["hop_duration_sec"] * 1000
    files = dataset()
    rows = []
    for path, label in files:
        for start, x in windows(path, frontend):
            if not rows:
                for _ in range(5):
                    frontend.extract_patches(x)
            before = perf_counter_ns()
            features = frontend.extract_patches(x)
            ms = (perf_counter_ns() - before) / 1e6
            if features.shape != (1, frontend.patch_frames, frontend.n_mels) or not np.isfinite(features).all():
                raise ValueError(f"Invalid features: {path} at sample {start}")
            rows.append((path.relative_to(DATA), label, start, ms))

    times = np.array([row[-1] for row in rows])
    summary = dict(
        operation="LogMelFrontend.extract_patches (offline WAV)",
        files=len(files), windows=len(rows), sample_rate=frontend.sample_rate,
        window_ms=audio["window_duration_sec"] * 1000, hop_ms=budget,
        mean_ms=float(times.mean()), p95_ms=float(np.percentile(times, 95)),
        max_ms=float(times.max()), over_hop=int((times > budget).sum()),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "dsp_windows.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "class", "start_sample", "dsp_ms"])
        writer.writerows(rows)
    report = json.dumps(summary, indent=2)
    (OUT / "dsp_summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

