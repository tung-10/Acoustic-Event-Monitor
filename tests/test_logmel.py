"""Unit tests for YAMNet-compatible LogMelFrontend."""

import time
import numpy as np

from audio_node.dsp.logmel import LogMelFrontend


def test_logmel_patch_shape_and_stability_silence():
    frontend = LogMelFrontend()
    silence = np.zeros(15360, dtype=np.float32)  # 0.96s live window

    patches = frontend.extract_patches(silence)
    assert patches.shape == (1, 96, 64)
    assert patches.dtype == np.float32
    assert not np.isnan(patches).any()
    assert not np.isinf(patches).any()


def test_logmel_multiframe_clip_shape():
    frontend = LogMelFrontend()
    rng = np.random.default_rng(123)
    clip = (0.05 * rng.standard_normal(16000 * 3)).astype(np.float32)  # 3s

    patches = frontend.extract_patches(clip)
    assert patches.ndim == 3
    assert patches.shape[1:] == (96, 64)
    assert patches.shape[0] > 1
    assert patches.dtype == np.float32
    assert not np.isnan(patches).any()
    assert not np.isinf(patches).any()


def test_logmel_latency_within_hop_budget():
    frontend = LogMelFrontend()
    rng = np.random.default_rng(7)
    window = (0.05 * rng.standard_normal(15360)).astype(np.float32)

    _ = frontend.extract_patches(window)
    t0 = time.perf_counter_ns()
    _ = frontend.extract_patches(window)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6

    assert elapsed_ms < 100.0


def test_live_stages_match_classifier_input():
    frontend = LogMelFrontend()
    samples = np.random.default_rng(5).normal(size=15360).astype(np.float32)
    stages = {}
    actual = frontend.extract_patches(samples, stages=stages)
    np.testing.assert_array_equal(actual, frontend.extract_patches(samples))
    assert stages["spectrum"].shape == (96, 257)
    expected = np.log(stages["mel"] + frontend.log_offset)
    np.testing.assert_allclose(actual[0], expected, atol=1e-6)
