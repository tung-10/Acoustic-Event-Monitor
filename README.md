# Smart Building Edge Audio Node (`prj7_embeddedsystem`)

Real-time I2S microphone capture, YAMNet-compatible Log-Mel extraction, TFLite acoustic event classification (`alarm`, `background`, `glass_break`, `machinery`, `shouting`), and MQTT alerting for Raspberry Pi 4.

## Directory Layout

- `config/` — Centralized audio/DSP (`audio_dsp.json`) and MQTT/inference (`app_config.json`) configuration.
- `src/audio_node/` — Unified Python package (`audio`, `dsp`, `inference`, `comms`, `main.py`).
- `models/` — Runtime TFLite model (`sound_classifier_int8_mixed.tflite`), `labels.json`, `class_prior_weights.json`, `manifest.json`, and `archive/`.
- `tools/` — Hardware diagnostic (`mic_wave.py`) and offline evaluation tools (`benchmark_models.py`, `analyze_confidence.py`).
- `tests/` — Unit tests (`test_logmel.py`, `test_classifier.py`).
- `data/` — Labeled WAV test set (`audio_test/`) and benchmark outputs (`benchmark_results/`).
- `docs/` — Hardware GPIO wiring and I2S kernel setup.
- `deploy/` — `systemd` service unit template (`audio-node.service`).
- `MIGRATION_DECISIONS.md` — File-by-file record of how legacy workspace directories were consolidated.

## Setup

```bash
cd ~/workspace/prj7_embeddedsystem
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[dev]"
cp .env.example .env
# Edit .env with your MQTT credentials (MQTT_BROKER, MQTT_USERNAME, MQTT_PASSWORD, ...)
```

## Usage

```bash
# Run live I2S classification & MQTT alerting
.venv/bin/audio-node

# Run unit tests
.venv/bin/pytest -v

# Diagnose I2S microphone hardware
.venv/bin/python tools/mic_wave.py

# Benchmark models on data/audio_test/
.venv/bin/python tools/benchmark_models.py

# Analyze confidence distribution
.venv/bin/python tools/analyze_confidence.py
```

## Audio DSP evaluation on the Pi

Run from the project root. Install the optional plotting dependency once.

```bash
.venv/bin/pip install -e ".[plots]"
.venv/bin/python tools/benchmark_dsp.py
.venv/bin/python tools/visualize_logmel.py
# Optional single clip
.venv/bin/python tools/visualize_logmel.py --wav data/audio_test/alarm/fsd50k_57771.wav
```

- The benchmark writes per-window timings to `data/benchmark_results/dsp_windows.csv` and summary statistics to `dsp_summary.json` in the same directory. It times only `extract_patches` after five warm-ups. WAV decoding, microphone capture, inference and MQTT are excluded. The live window and hop come from `config/audio_dsp.json`. Short clips are zero-padded. Incomplete trailing windows are skipped. The over_hop count measures DSP time alone and cannot establish live capture reliability.
- The plotter saves five PNGs in `data/dsp_plots/`, one per class. It selects the highest mean-square window in the first listed clip for each label. The label comes from the dataset. The frequency spectrum averages STFT magnitudes over frames. The last panel shows the actual model input, verified against the intermediate Mel values. Each panel uses its own scale. A custom WAV writes `custom.png`.
- Rerunning each command replaces its previous outputs.

## Live microphone DSP viewer

### Shared demo with AI and MQTT

TV3 starts the normal `audio-node` application with a reachable broker. Once it prints `Live DSP` and `Listening for I2S audio`, TV1 runs this on a separate laptop:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8080:127.0.0.1:8080 pi4
```

Open http://127.0.0.1:8080 and keep the tunnel open. Ctrl+C in TV1's terminal only closes that tunnel. Do not run a second capture tool. The same loop feeds the viewer and classifier. HTTP workers serialize the most recent frame on demand. If port 8080 is occupied on the Pi, audio-node logs a warning and continues without the viewer. If MQTT stalls or the application stops, the shared display stops updating.

### Standalone demo without AI or MQTT

Only use this when audio-node is stopped and the mic is free. From the laptop run:

```bash
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:8080:127.0.0.1:8080 pi4 'cd /home/pi/workspace/prj7_embeddedsystem && exec .venv/bin/python tools/live_logmel.py'
```

Open http://127.0.0.1:8080 on the laptop. If the laptop port is busy, change the first 8080 to 8081 and open port 8081. Press Ctrl+C in the terminal to release the microphone. Closing the browser or freezing the display does not stop capture.

The Pi serves only on loopback. No audio files are saved. The display shows a min/max waveform envelope, the mean STFT magnitude across frames, STFT magnitude, Mel magnitudes and the first Log-Mel patch returned by the same frontend used by the classifier. Each chart rescales independently. Heatmap times indicate frame starts. DSP timing covers extract_patches only. Browser refresh is best effort and may skip windows. No model, broker or dashboard is required.
