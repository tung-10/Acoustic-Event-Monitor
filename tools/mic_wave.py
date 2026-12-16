#!/usr/bin/env python3
"""Real-time I2S microphone waveform monitor for Raspberry Pi 4."""

import argparse
from collections import deque
import math
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

SAMPLE_RATE = 48000
CHANNELS = 2
CHUNK_FRAMES = 2400  # 50 ms per update (~20 FPS)
BYTES_PER_FRAME = CHANNELS * 4  # S32_LE stereo
SPARKS = " ▁▂▃▄▅▆▇█"
DEFAULT_CARD_PATTERN = re.compile(r"^card\s+\d+:\s+(\S+)", re.MULTILINE)


def detect_alsa_device() -> str:
    """Return the ALSA plughw device for the I2S voiceHAT capture card."""
    res = subprocess.run(
        ["arecord", "-l"], capture_output=True, text=True, check=False
    )
    for line in res.stdout.splitlines():
        if any(tag in line.lower() for tag in ("googlevoi", "voicehat", "i2s")):
            match = DEFAULT_CARD_PATTERN.match(line)
            if match:
                return f"plughw:CARD={match.group(1)},DEV=0"
    return "plughw:CARD=sndrpigooglevoi,DEV=0"


def compute_dbfs(ac: np.ndarray) -> tuple[float, float]:
    """Return (rms_dbfs, peak_dbfs) calibrated to full-scale int32."""
    rms = float(np.sqrt(np.mean(ac * ac)))
    peak = float(np.max(np.abs(ac)))
    rms_db = 20.0 * math.log10(rms) if rms > 1e-9 else -120.0
    peak_db = 20.0 * math.log10(peak) if peak > 1e-9 else -120.0
    return rms_db, peak_db


def render_meter(rms_db: float, peak_db: float, width: int) -> str:
    """Render a compact horizontal dBFS bar meter."""
    bar_w = max(12, width - 34)
    norm = min(1.0, max(0.0, (rms_db + 70.0) / 70.0))
    filled = int(round(norm * bar_w))
    bar = "#" * filled + "-" * (bar_w - filled)
    return f"Level [{bar}] {rms_db:6.1f} dBFS (peak {peak_db:6.1f})"


def render_oscilloscope(ac: np.ndarray, width: int, half_h: int, gain: float) -> list[str]:
    """Render a bipolar time-domain waveform centered on a zero line."""
    usable_w = max(20, width)
    step = max(1, len(ac) // usable_w)
    trimmed = ac[: step * usable_w].reshape(usable_w, step)
    # Pick the sample with max absolute amplitude per bin to preserve transients.
    idx = np.argmax(np.abs(trimmed), axis=1)
    binned = np.clip(trimmed[np.arange(usable_w), idx] * gain, -1.0, 1.0)
    levels = np.rint(binned * half_h).astype(int)

    rows = []
    for y in range(half_h, -half_h - 1, -1):
        if y == 0:
            chars = ["─" if lv == 0 else "│" for lv in levels]
        elif y > 0:
            chars = ["█" if lv >= y else " " for lv in levels]
        else:
            chars = ["█" if lv <= y else " " for lv in levels]
        rows.append("".join(chars))
    return rows


def render_sparkline(history: deque[float], width: int) -> str:
    """Render a scrolling RMS dBFS history strip."""
    usable_w = max(10, width - 10)
    vals = list(history)[-usable_w:]
    chars = []
    for db in vals:
        norm = min(1.0, max(0.0, (db + 65.0) / 55.0))
        chars.append(SPARKS[int(round(norm * (len(SPARKS) - 1)))])
    pad = " " * max(0, usable_w - len(chars))
    return f"History: [{pad}{"".join(chars)}]"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mic_wave.py",
        description="Real-time I2S microphone waveform monitor",
    )
    parser.add_argument("-D", "--device", help="ALSA capture device (auto-detected by default)")
    parser.add_argument("-c", "--channel", type=int, default=0, choices=(0, 1), help="Channel index (default: 0 / Left)")
    parser.add_argument("-g", "--gain", type=float, default=16.0, help="Display waveform gain (default: 16.0)")
    parser.add_argument("-d", "--duration", type=float, default=0.0, help="Run for N seconds then exit (0 = continuous)")
    parser.add_argument("--plain", action="store_true", help="Print scrolling single-line frames instead of full-screen TUI")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = args.device or detect_alsa_device()
    cmd = [
        "arecord",
        "-D", device,
        "-c", str(CHANNELS),
        "-r", str(SAMPLE_RATE),
        "-f", "S32_LE",
        "-t", "raw",
        "-q",
    ]

    stop = False

    def handle_sig(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    dc_offset = None
    history: deque[float] = deque(maxlen=200)
    use_tui = sys.stdout.isatty() and not args.plain
    chunk_bytes = CHUNK_FRAMES * BYTES_PER_FRAME
    start_t = time.monotonic()

    if use_tui:
        sys.stdout.write("\033[?1049h\033[?25l")
        sys.stdout.flush()

    try:
        while not stop:
            if args.duration > 0 and (time.monotonic() - start_t) >= args.duration:
                break

            raw = proc.stdout.read(chunk_bytes)
            if len(raw) < chunk_bytes:
                break

            pcm = np.frombuffer(raw, dtype="<i4").reshape(-1, CHANNELS)[:, args.channel]
            norm = pcm.astype(np.float64) / 2147483648.0
            chunk_mean = float(np.mean(norm))
            dc_offset = chunk_mean if dc_offset is None else (0.95 * dc_offset + 0.05 * chunk_mean)
            ac = norm - dc_offset

            rms_db, peak_db = compute_dbfs(ac)
            history.append(rms_db)

            cols, rows = shutil.get_terminal_size((80, 24))
            if use_tui:
                half_h = max(3, min(8, (rows - 6) // 2))
                wave_lines = render_oscilloscope(ac, cols, half_h, args.gain)
                header = f"mic_wave.py | {device} | {SAMPLE_RATE} Hz Ch{args.channel} | gain {args.gain:g}x | Ctrl+C to quit"
                frame = [
                    header[:cols].ljust(cols),
                    render_meter(rms_db, peak_db, cols)[:cols].ljust(cols),
                    *wave_lines,
                    render_sparkline(history, cols)[:cols].ljust(cols),
                ]
                sys.stdout.write("\033[H" + "\n".join(frame))
                sys.stdout.flush()
            else:
                meter = render_meter(rms_db, peak_db, min(cols, 72))
                spark = SPARKS[int(round(min(1.0, max(0.0, (rms_db + 65.0) / 55.0)) * (len(SPARKS) - 1)))]
                print(f"{meter} | {spark * 3}", flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        if use_tui:
            sys.stdout.write("\033[?25h\033[?1049l")
            sys.stdout.flush()

    if proc.returncode not in (0, -signal.SIGTERM, -signal.SIGINT, None):
        err = proc.stderr.read().decode(errors="replace").strip() if proc.stderr else ""
        if err:
            print(f"arecord error: {err}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
