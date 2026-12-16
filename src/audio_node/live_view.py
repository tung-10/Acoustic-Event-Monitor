"""Read-only loopback display shared by audio-node and the standalone demo."""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import time

import numpy as np

from audio_node.audio.i2s_streamer import I2SAudioStreamer
from audio_node.dsp.logmel import LogMelFrontend


def pack(values):
    return base64.b64encode(values.astype("<f4", copy=False).tobytes()).decode("ascii")


@dataclass
class Frame:
    stream: I2SAudioStreamer
    frontend: LogMelFrontend
    seq: int
    samples: np.ndarray
    stages: dict[str, np.ndarray]
    tensor: np.ndarray
    elapsed: float

    @cached_property
    def payload(self) -> bytes:
        # Only HTTP workers encode data. No browser means no serialization.
        stream, frontend, seq = self.stream, self.frontend, self.seq
        samples, stages = self.samples, self.stages
        tensor, elapsed = self.tensor, self.elapsed
        spectrum = stages["spectrum"]
        # Preserve short peaks in the display envelope without sending raw PCM.
        stride = max(1, len(samples) // 768)
        indices = np.arange(0, len(samples), stride)
        envelope = np.column_stack((np.minimum.reduceat(samples, indices),
                                    np.maximum.reduceat(samples, indices)))
        return json.dumps(dict(
            seq=seq, ms=elapsed, rate=stream.sample_rate, backend=stream.backend_name,
            window=stream.window_duration_sec, hop=stream.hop_duration_sec,
            fft=frontend.n_fft, frame=frontend.win_length, step=frontend.hop_length,
            low=frontend.f_min, high=frontend.f_max, shape=tensor.shape,
            frames=len(spectrum), wave=pack(envelope), avg=pack(spectrum.mean(axis=0)),
            stft=pack(spectrum), mel=pack(stages["mel"]), log=pack(tensor[0]),
        ), allow_nan=False).encode()


class Viewer(BaseHTTPRequestHandler):


    def log_message(self, *args):
        pass

    def do_GET(self):
        host = self.headers.get("Host", "").split(":")[0]
        if host not in ("localhost", "127.0.0.1"):
            return self.send_error(403)
        if self.path == "/":
            data, mime = self.server.page, "text/html; charset=utf-8"
        elif self.path == "/frame":
            frame = self.server.latest
            if frame is None:
                return self.send_error(503, "Waiting for audio")
            data, mime = frame.payload, "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (ConnectionResetError, BrokenPipeError):
            pass


class LiveView(ThreadingHTTPServer):
    latest: Frame | None = None

    def extract(self, stream, frontend):
        # read_window returns a fresh array. Replace the whole frame, never queue it.
        samples = stream.read_window()
        stages = {}
        before = time.perf_counter_ns()
        tensor = frontend.extract_patches(samples, stages=stages)
        elapsed = (time.perf_counter_ns() - before) / 1e6
        seq = 1 if self.latest is None else self.latest.seq + 1
        self.latest = Frame(stream, frontend, seq, samples, stages, tensor, elapsed)
        return tensor


@contextmanager
def live_view(port=8080, *, optional=False):
    try:
        page = Path(__file__).with_suffix(".html").read_bytes()
        server = LiveView(("127.0.0.1", port), Viewer)
    except OSError as exc:
        if not optional:
            raise
        print(f"Live viewer unavailable ({exc}). Continuing without visualization.", flush=True)
        yield None
        return

    with server:
        server.page = page
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            print(f"Live DSP: http://127.0.0.1:{server.server_port}", flush=True)
            yield server
        finally:
            server.shutdown()
            worker.join()
