"""Render an example of each labeled sound, using the live frontend parameters."""
import argparse
import os
from pathlib import Path

from benchmark_dsp import PROJECT_ROOT, LogMelFrontend, dataset, windows

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".venv/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = PROJECT_ROOT / "data" / "dsp_plots"


def render(path, label, frontend):
    f = frontend
    start, x = max(windows(path, f), key=lambda pair: np.mean(pair[1] ** 2))
    patch = f.extract_patches(x)[0]
    frames = np.lib.stride_tricks.sliding_window_view(f.pad_min(x), f.win_length)[::f.hop_length]
    magnitude = np.abs(np.fft.rfft(frames * f.window, n=f.n_fft))
    mel = magnitude @ f.mel_matrix
    np.testing.assert_allclose(np.log(mel + f.log_offset), patch, atol=1e-5)

    fig, axes = plt.subplots(5, 1, figsize=(11, 14), layout="constrained")
    fig.suptitle(f"{label}   /   {path.name}   /   start {start / f.sample_rate:.3f} s",
                 fontsize=16, weight="bold")
    axes[0].plot(np.arange(len(x)) / f.sample_rate, x, lw=.6, color="#087e81")
    axes[0].set(xlabel="Time (s)", ylabel="Amplitude")
    freq = np.fft.rfftfreq(f.n_fft, 1 / f.sample_rate)
    axes[1].plot(freq, magnitude.mean(axis=0), lw=1.4, color="#364eb4")
    axes[1].set(xlabel="Frequency (Hz)", ylabel="Mean magnitude")
    for ax in axes[:2]:
        ax.grid(alpha=.2)
        ax.margins(x=0)
    duration = len(frames) * f.hop_length / f.sample_rate
    for ax, values, scale, upper in [
        (axes[2], magnitude, "Magnitude", f.sample_rate / 2),
        (axes[3], mel, "Mel magnitude", f.n_mels),
        (axes[4], patch, "Natural log", f.n_mels),
    ]:
        image = ax.imshow(values.T, origin="lower", aspect="auto", cmap="magma",
                          interpolation="nearest", extent=(0, duration, 0, upper))
        ax.set(xlabel="Frame start (s)", ylabel="Frequency (Hz)" if ax is axes[2] else "Mel band")
        fig.colorbar(image, ax=ax, label=scale)
    titles = ["Waveform", "Mean frequency spectrum", "STFT magnitude",
              "Mel spectrogram", f"Log-Mel model input  ·  {patch.shape[0]} × {patch.shape[1]}"]
    for i, (ax, title) in enumerate(zip(axes, titles), 1):
        ax.set_title(f"{i:02d}   {title}", loc="left", weight="bold", color="#18304b")
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"{label}.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, help="Plot one WAV as custom.png")
    args = parser.parse_args()
    f = LogMelFrontend()
    if args.wav:
        render(args.wav, "custom", f)
        return
    examples = {}
    for path, label in dataset():
        examples.setdefault(label, path)
    for label, path in examples.items():
        render(path, label, f)


if __name__ == "__main__":
    main()

