"""YAMNet-compatible Log-Mel spectrogram frontend (pure NumPy)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from audio_node.config import load_audio_dsp_config


def _hz2mel(freq_hz: np.ndarray | float) -> np.ndarray:
    """Convert frequency in Hz to YAMNet/Kaldi Mel scale."""
    return 1127.0 * np.log1p(np.asarray(freq_hz, dtype=np.float64) / 700.0)


def build_yamnet_mel_matrix(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 64,
    f_min: float = 125.0,
    f_max: float = 7500.0,
) -> np.ndarray:
    """Precompute YAMNet Mel filterbank matrix of shape (n_fft // 2 + 1, n_mels)."""
    bins = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)[1:]  # skip DC bin
    spec_mel = _hz2mel(bins)[:, None]
    edges = np.linspace(_hz2mel(f_min), _hz2mel(f_max), n_mels + 2)
    lo, center, hi = edges[:-2], edges[1:-1], edges[2:]
    weights = np.maximum(
        0.0,
        np.minimum((spec_mel - lo) / (center - lo), (hi - spec_mel) / (hi - center)),
    )
    return np.vstack([np.zeros((1, n_mels)), weights]).astype(np.float32)


class LogMelFrontend:
    """Precomputed STFT + Mel filterbank matching the YAMNet training frontend."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        cfg = load_audio_dsp_config(config_path)
        audio_cfg = cfg["audio"]
        mel_cfg = cfg["log_mel"]

        self.sample_rate = int(audio_cfg["sample_rate"])
        self.win_length = int(mel_cfg["win_length"])
        self.hop_length = int(mel_cfg["hop_length"])
        self.n_fft = int(mel_cfg["n_fft"])
        self.n_mels = int(mel_cfg["n_mels"])
        self.f_min = float(mel_cfg["f_min"])
        self.f_max = float(mel_cfg["f_max"])
        self.log_offset = float(mel_cfg["log_offset"])
        self.patch_frames = int(mel_cfg["patch_frames"])
        self.patch_hop = int(mel_cfg["patch_hop"])
        self.min_samples = int(mel_cfg["min_samples"])

        self.window = (
            0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(self.win_length) / self.win_length)
        ).astype(np.float32)
        self.mel_matrix = build_yamnet_mel_matrix(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=self.n_mels,
            f_min=self.f_min,
            f_max=self.f_max,
        )

    def pad_min(self, waveform: np.ndarray) -> np.ndarray:
        """Zero-pad short waveforms to min_samples so at least one 96-frame patch is produced."""
        x = np.asarray(waveform, dtype=np.float32)
        if len(x) < self.min_samples:
            return np.pad(x, (0, self.min_samples - len(x)))
        return x

    def log_mel(self, waveform: np.ndarray, *, stages: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Convert 1D float32 audio in [-1, 1] at 16 kHz to shape (n_frames, 64)."""
        x = np.asarray(waveform, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError(f"Expected 1D audio waveform, got shape {x.shape}")
        n_frames = 1 + (len(x) - self.win_length) // self.hop_length
        if n_frames <= 0:
            return np.zeros((0, self.n_mels), dtype=np.float32)
        indices = np.arange(self.win_length)[None, :] + self.hop_length * np.arange(n_frames)[:, None]
        spectrum = np.abs(np.fft.rfft(x[indices] * self.window, n=self.n_fft))
        mel = spectrum @ self.mel_matrix
        if stages is not None:
            stages.update(spectrum=spectrum, mel=mel)
        return np.log(mel + self.log_offset).astype(np.float32)

    def patches(self, log_mel_frames: np.ndarray) -> np.ndarray:
        """Slice (n_frames, 64) spectrogram into overlapping patches of shape (n_patches, 96, 64)."""
        n_patches = 1 + (len(log_mel_frames) - self.patch_frames) // self.patch_hop
        if n_patches <= 0:
            return np.zeros((0, self.patch_frames, self.n_mels), dtype=np.float32)
        return np.stack(
            [
                log_mel_frames[i * self.patch_hop : i * self.patch_hop + self.patch_frames]
                for i in range(n_patches)
            ]
        ).astype(np.float32)

    def extract_patches(self, waveform: np.ndarray, *, stages: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Extract patches and optionally expose the same STFT magnitude and Mel arrays."""
        return self.patches(self.log_mel(self.pad_min(waveform), stages=stages))


_DEFAULT_FRONTEND: LogMelFrontend | None = None


def _get_default_frontend() -> LogMelFrontend:
    global _DEFAULT_FRONTEND
    if _DEFAULT_FRONTEND is None:
        _DEFAULT_FRONTEND = LogMelFrontend()
    return _DEFAULT_FRONTEND


def pad_min(waveform: np.ndarray) -> np.ndarray:
    """Pad waveform to minimum sample length using default DSP configuration."""
    return _get_default_frontend().pad_min(waveform)


def log_mel(waveform: np.ndarray) -> np.ndarray:
    """Compute Log-Mel frames using default DSP configuration."""
    return _get_default_frontend().log_mel(waveform)


def patches(log_mel_frames: np.ndarray) -> np.ndarray:
    """Slice Log-Mel frames into (N, 96, 64) patches using default DSP configuration."""
    return _get_default_frontend().patches(log_mel_frames)
