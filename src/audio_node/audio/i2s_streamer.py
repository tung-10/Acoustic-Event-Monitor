"""Thread-safe real-time I2S ring buffer streamer and window pacing."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any

import numpy as np

from audio_node.config import load_audio_dsp_config

ARECORD_CARD_RE = re.compile(r"^card\s+\d+:\s+(\S+)", re.MULTILINE)


class I2SAudioStreamer:
    """Continuously capture mono I2S audio into a sliding ring buffer and pace reads."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        device_index: int | None = None,
        wait_for_fill: bool = True,
        fill_timeout_sec: float = 3.0,
    ) -> None:
        cfg = load_audio_dsp_config(config_path)
        audio_cfg = cfg["audio"]

        self.sample_rate = int(audio_cfg["sample_rate"])
        self.channels = int(audio_cfg["channels"])
        self.window_duration_sec = float(audio_cfg["window_duration_sec"])
        self.hop_duration_sec = float(audio_cfg["hop_duration_sec"])
        self.device_name_hint = str(audio_cfg.get("device_name_hint", "snd_rpi_i2s_card"))
        self.device_index = device_index
        self.wait_for_fill = wait_for_fill
        self.fill_timeout_sec = fill_timeout_sec

        self.window_samples = int(round(self.sample_rate * self.window_duration_sec))
        self._ring = np.zeros(self.window_samples, dtype=np.float32)
        self._write_idx = 0
        self._filled = 0
        self._lock = threading.Lock()

        self._stream = None
        self._arecord_proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self.backend_name = "uninitialized"

    def _write_samples(self, mono_samples: np.ndarray) -> None:
        """Append 1D float32 samples into the circular ring buffer."""
        samples = np.asarray(mono_samples, dtype=np.float32).reshape(-1)
        n = samples.shape[0]
        if n == 0:
            return
        if n >= self.window_samples:
            samples = samples[-self.window_samples :]
            n = self.window_samples

        with self._lock:
            first = min(n, self.window_samples - self._write_idx)
            self._ring[self._write_idx : self._write_idx + first] = samples[:first]
            rem = n - first
            if rem > 0:
                self._ring[0:rem] = samples[first:]
            self._write_idx = (self._write_idx + n) % self.window_samples
            self._filled = min(self.window_samples, self._filled + n)

    @staticmethod
    def _to_mono_float32(indata: np.ndarray) -> np.ndarray:
        """Extract channel 0 (INMP441 L/R tied to GND) and normalize to [-1.0, 1.0]."""
        arr = np.asarray(indata)
        if arr.ndim == 2:
            arr = arr[:, 0]
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), info.max))
            return (arr.astype(np.float32) / scale).astype(np.float32, copy=False)
        return arr.astype(np.float32, copy=False)

    def _find_sd_device(self, sd_mod: Any) -> int | None:
        """Locate I2S input device via sounddevice.query_devices()."""
        if self.device_index is not None:
            return self.device_index
        devices = sd_mod.query_devices()
        hints = (self.device_name_hint.lower(), "snd_rpi", "googlevoi", "voicehat", "i2s")
        for hint in hints:
            for idx, dev in enumerate(devices):
                if int(dev.get("max_input_channels", 0)) > 0 and hint in str(dev.get("name", "")).lower():
                    return idx
        default_in = sd_mod.default.device[0] if isinstance(sd_mod.default.device, (list, tuple)) else None
        return int(default_in) if default_in is not None and int(default_in) >= 0 else None

    def _start_sounddevice(self) -> bool:
        """Try starting live capture via sounddevice (PortAudio)."""
        try:
            import sounddevice as sd
        except (ImportError, OSError):
            return False

        dev_idx = self._find_sd_device(sd)
        blocksize = max(160, int(round(self.sample_rate * 0.04)))

        def callback(indata, _frames, _time_info, _status):
            self._write_samples(self._to_mono_float32(indata))

        for ch in (self.channels, 2) if self.channels == 1 else (self.channels,):
            for dtype in ("float32", "int32"):
                try:
                    stream = sd.InputStream(
                        device=dev_idx,
                        channels=ch,
                        samplerate=self.sample_rate,
                        dtype=dtype,
                        blocksize=blocksize,
                        callback=callback,
                    )
                    stream.start()
                    self._stream = stream
                    self.backend_name = f"sounddevice(dev={dev_idx}, ch={ch}, dtype={dtype})"
                    return True
                except Exception:
                    continue
        return False

    @staticmethod
    def _detect_arecord_device() -> str:
        res = subprocess.run(["arecord", "-l"], capture_output=True, text=True, check=False)
        for line in res.stdout.splitlines():
            if any(tag in line.lower() for tag in ("googlevoi", "voicehat", "i2s", "snd_rpi")):
                match = ARECORD_CARD_RE.match(line)
                if match:
                    return f"plughw:CARD={match.group(1)},DEV=0"
        return "plughw:CARD=sndrpigooglevoi,DEV=0"

    def _start_arecord_fallback(self) -> None:
        """Fallback capture using ALSA arecord when PortAudio is unavailable."""
        device = self._detect_arecord_device()
        hw_channels = 2
        chunk_frames = max(160, int(round(self.sample_rate * 0.04)))
        chunk_bytes = chunk_frames * hw_channels * 4

        cmd = [
            "arecord",
            "-D", device,
            "-c", str(hw_channels),
            "-r", str(self.sample_rate),
            "-f", "S32_LE",
            "-t", "raw",
            "-q",
        ]
        self._arecord_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert self._arecord_proc.stdout is not None
        self.backend_name = f"arecord-fallback({device}, ch=2->0, S32_LE)"

        def reader() -> None:
            assert self._arecord_proc is not None and self._arecord_proc.stdout is not None
            while not self._stop_event.is_set():
                raw = self._arecord_proc.stdout.read(chunk_bytes)
                if not raw:
                    break
                pcm = np.frombuffer(raw, dtype="<i4").reshape(-1, hw_channels)[:, 0]
                self._write_samples(pcm.astype(np.float32) / 2147483648.0)

        self._reader_thread = threading.Thread(target=reader, daemon=True)
        self._reader_thread.start()

    def start(self) -> "I2SAudioStreamer":
        """Open the I2S audio stream and begin filling the ring buffer."""
        self._stop_event.clear()
        if not self._start_sounddevice():
            self._start_arecord_fallback()
        return self

    def stop(self) -> None:
        """Stop the audio stream and release hardware resources."""
        self._stop_event.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        if self._arecord_proc is not None:
            if self._arecord_proc.poll() is None:
                self._arecord_proc.terminate()
                try:
                    self._arecord_proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self._arecord_proc.kill()
            self._arecord_proc = None
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=1)
            self._reader_thread = None

    def read_window(self) -> np.ndarray:
        """Return a contiguous 1D float32 array of shape (window_samples,) ordered oldest-to-newest."""
        with self._lock:
            idx = self._write_idx
            if idx == 0:
                return self._ring.copy()
            return np.concatenate((self._ring[idx:], self._ring[:idx])).astype(np.float32, copy=False)

    def wait_until_filled(self, timeout_sec: float | None = None) -> bool:
        """Wait until the ring buffer holds a full window or timeout expires."""
        timeout = self.fill_timeout_sec if timeout_sec is None else timeout_sec
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._filled >= self.window_samples:
                    return True
            time.sleep(0.02)
        return False

    def wait_for_next_window(self, iteration_started: float) -> None:
        """Sleep the remaining time in the current hop interval."""
        remaining = self.hop_duration_sec - (time.monotonic() - iteration_started)
        time.sleep(max(0.0, remaining))

    def __enter__(self) -> "I2SAudioStreamer":
        self.start()
        if self.wait_for_fill and not self.wait_until_filled():
            self.stop()
            raise TimeoutError("Timed out waiting for the I2S audio window to fill")
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.stop()
