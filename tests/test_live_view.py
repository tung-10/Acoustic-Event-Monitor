"""Test that the viewer serves exactly the features handed to inference."""
import base64
import json
from unittest.mock import Mock
from urllib.request import urlopen

import numpy as np

from audio_node.dsp.logmel import LogMelFrontend
from audio_node.live_view import live_view


def test_shared_frame():
    stream = Mock(sample_rate=16000, backend_name="test", window_duration_sec=.96,
                  hop_duration_sec=.48)
    stream.read_window.return_value = np.random.default_rng(7).normal(size=15360).astype("f")
    frontend = LogMelFrontend()
    with live_view(0) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        tensor = server.extract(stream, frontend)
        assert "payload" not in vars(server.latest)
        with urlopen(url, timeout=3) as page:
            assert b"<canvas>" in page.read()
        for _ in range(2):
            with urlopen(url + "/frame", timeout=3) as res:
                frame = json.load(res)
            shown = np.frombuffer(base64.b64decode(frame["log"]), dtype="<f4")
            np.testing.assert_array_equal(shown.reshape(frame["shape"]), tensor)
            assert frame["seq"] == 1
        stream.read_window.assert_called_once()
        server.extract(stream, frontend)
        assert server.latest.seq == 2
        with live_view(server.server_port, optional=True) as unavailable:
            assert unavailable is None

