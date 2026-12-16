# Bảng quyết định tái cấu trúc dự án vào `prj7_embeddedsystem/`

Tài liệu này ghi lại nguồn gốc của **toàn bộ các file cũ** trong `~/workspace/` (`interface/`, `model/`, `pi4-i2s-mic/`) và cách xử lý khi hợp nhất sang cấu trúc chuẩn trong `~/workspace/prj7_embeddedsystem/`.
**Lưu ý:** Toàn bộ các thư mục cũ được giữ nguyên trạng (không xóa, không chỉnh sửa).

---

## 1. Thư mục gốc `~/workspace/interface/`

| File gốc | Hành động | Đích mới trong `prj7_embeddedsystem/` | Chi tiết thay đổi (tách / gộp / sửa) |
|---|---|---|---|
| `interface/mqtt_publisher.py` | **Tách thành 4 phần** | `src/audio_node/config.py`<br>`src/audio_node/inference/tflite_classifier.py`<br>`src/audio_node/comms/mqtt_client.py`<br>`src/audio_node/main.py`<br>`config/app_config.json`, `.env.example` | - Tách cấu hình cứng (`BROKER`, `PORT`, `USERNAME`, `PASSWORD`, `TOPIC`, `DEVICE_ID`, `MIN_EVENT_CONFIDENCE`, `SEVERITY`) ra `config/app_config.json` + biến môi trường `.env` (`config.py`).<br>- Tách `load_interpreter`, `load_classifier`, `_encode_input`, `_decode_output`, suy luận patch & nhân `class_prior_weights` sang `TFLiteSoundClassifier` để `tools/` dùng lại được.<br>- Tách `create_client`, `resolve_event`, `publish_alert` sang `comms/mqtt_client.py`.<br>- `main.py` chỉ còn CLI args và vòng lặp điều phối chính; bỏ `sys.path.insert(...)`. |
| `interface/i2s_capture.py` | **Gộp** | `src/audio_node/audio/i2s_streamer.py` | - Gộp logic chờ đầy buffer lúc mở stream (`wait_until_filled` + ném `TimeoutError` trong `__enter__`) và hàm giữ nhịp `wait_for_next_window()` trực tiếp vào `I2SAudioStreamer`.<br>- Bỏ lớp wrapper trung gian và bỏ hack `sys.path.insert(...)`. |
| `interface/README.md` | **Gộp / Viết lại** | `README.md` | Cập nhật hướng dẫn cài đặt theo `pyproject.toml`, `.env`, lệnh chạy `audio-node` và cấu trúc thư mục mới. |
| `interface/.venv/`, `__pycache__/` | **Bỏ qua (tạo mới)** | `.venv/` (ở root project) | Thay bằng 1 virtualenv thống nhất cài `pip install -e ".[dev]"`. |

---

## 2. Thư mục gốc `~/workspace/model/`

| File gốc | Hành động | Đích mới trong `prj7_embeddedsystem/` | Chi tiết thay đổi (tách / gộp / sửa) |
|---|---|---|---|
| `model/logmel.py` | **Sao chép & Chuẩn hóa** | `src/audio_node/dsp/logmel.py`<br>`config/audio_dsp.json` | - Giữ nguyên toàn bộ công thức toán học chuẩn YAMNet (`_hz2mel` dùng `1127 * log1p(f/700)`, bỏ DC bin, `LOG_OFFSET=0.001`, không z-score, output `(N, 96, 64)`).<br>- Đóng gói thành class `LogMelFrontend` đọc siêu tham số từ `config/audio_dsp.json` (vẫn giữ các hàm `pad_min`, `log_mel`, `patches` để tương thích). |
| `model/sound_classifier_int8_mixed.tflite` | **Sao chép giữ nguyên** | `models/sound_classifier_int8_mixed.tflite` | Model runtime mặc định. |
| `model/labels.json` | **Sao chép giữ nguyên** | `models/labels.json` | Thứ tự 5 nhãn đầu ra chuẩn. |
| `model/class_prior_weights.json` | **Sao chép giữ nguyên** | `models/class_prior_weights.json` | Trọng số hiệu chỉnh xác suất theo prior của 5 lớp. |
| `model/manifest.json` | **Sao chép giữ nguyên** | `models/manifest.json` | Metadata kiểm tra SHA-256 và sai số đối chiếu Keras. |
| `model/sound_classifier_int16x8.tflite` | **Chuyển vào archive** | `models/archive/sound_classifier_int16x8.tflite` | Không dùng mặc định vì chậm hơn ~10 lần `int8_mixed`, tách vào `models/archive/` để chỉ dùng khi benchmark/so sánh. |
| `model/class_weight.json` | **Loại bỏ** | *(Không copy)* | File weight lúc training theo key `"0".."4"`, không có code runtime hay benchmark nào sử dụng. |
| `model/README.txt` | **Loại bỏ** | *(Không copy)* | Nội dung hướng dẫn bàn giao và lệnh benchmark đã được tích hợp vào `README.md`. |
| `model/benchmark.py` | **Sửa & Chuyển sang `tools/`** | `tools/benchmark_models.py` | - Xóa các hàm trùng lặp (`_WINDOW`, `_hz2mel`, `_mel_matrix`, `log_mel_patches`, `load_interpreter`, `_quantize`, `_dequantize`, `predict_patches`).<br>- Sửa để import dùng chung `LogMelFrontend` và `TFLiteSoundClassifier` từ `audio_node`.<br>- Trỏ đường dẫn mặc định tới `data/audio_test/`, `models/`, `data/benchmark_results/`. |
| `model/confidence_int8_mixed.py` | **Sửa & Chuyển sang `tools/`** | `tools/analyze_confidence.py` | - Sửa để dùng chung `LogMelFrontend`, `TFLiteSoundClassifier`, và `read_wav`/`read_labels` từ `benchmark_models.py`.<br>- Trỏ đường dẫn mặc định tới `data/` và `models/`. |
| `model/audio_test/` (100 WAV + `labels.csv`) | **Sao chép** | `data/audio_test/` | Tách dữ liệu test nặng ra khỏi thư mục `models/`. |
| `model/benchmark_results/` (6 file CSV/JSON) | **Sao chép** | `data/benchmark_results/` | Tách kết quả benchmark ra thư mục `data/`. |

---

## 3. Thư mục gốc `~/workspace/pi4-i2s-mic/`

| File gốc | Hành động | Đích mới trong `prj7_embeddedsystem/` | Chi tiết thay đổi (tách / gộp / sửa) |
|---|---|---|---|
| `pi4-i2s-mic/edge_audio_node/src/audio_capture.py` | **Gộp & Chuyển** | `src/audio_node/audio/i2s_streamer.py` | Giữ nguyên logic `sounddevice` + `arecord` fallback + ring buffer thread-safe; gộp thêm cơ chế `wait_for_fill` trong `__enter__` và `wait_for_next_window()` từ `interface/i2s_capture.py`; đổi đường dẫn config mặc định sang `config/audio_dsp.json`. |
| `pi4-i2s-mic/edge_audio_node/config/dsp_config.json` | **Gộp** | `config/audio_dsp.json` | - Giữ phần `audio` (`16000 Hz`, `0.96s` window, `0.48s` hop, `device_name_hint`).<br>- Thay phần `log_mel` (trước đây dùng `log_offset=1e-6`, không có `patch_hop`/`min_samples`) bằng tham số chuẩn YAMNet khớp `model/logmel.py` (`log_offset=0.001`, `patch_frames=96`, `patch_hop=48`, `min_samples=15600`). |
| `pi4-i2s-mic/edge_audio_node/src/__init__.py` | **Tổ chức lại** | `src/audio_node/__init__.py` (và các `__init__.py` con) | Chuẩn hóa thành hệ thống package `audio_node.*` cài qua `pyproject.toml`. |
| `pi4-i2s-mic/edge_audio_node/src/feature_extractor.py` | **Loại bỏ** | *(Không copy)* | Dùng HTK Mel + SciPy STFT + z-score + output `(1, 96, 64, 1)` **không khớp** model YAMNet nên không sử dụng. |
| `pi4-i2s-mic/edge_audio_node/src/benchmark_pipeline.py` | **Loại bỏ** | *(Không copy)* | Chỉ viết để profile riêng `feature_extractor.py` cũ; đã có `tools/benchmark_models.py` cho pipeline thật. |
| `pi4-i2s-mic/edge_audio_node/tests/test_dsp_shapes.py` | **Thay thế** | `tests/test_logmel.py`<br>`tests/test_classifier.py` | Viết lại bộ test mới kiểm tra đúng `LogMelFrontend` `(N, 96, 64)` và `TFLiteSoundClassifier` + `mqtt_client`. |
| `pi4-i2s-mic/edge_audio_node/requirements.txt`<br>`pi4-i2s-mic/edge_audio_node/README.md` | **Gộp / Thay thế** | `pyproject.toml`<br>`README.md` | Chuyển dependency sang `pyproject.toml` (bỏ `scipy` vì `logmel.py` chỉ cần `numpy`); tài liệu gộp vào `README.md`. |
| `pi4-i2s-mic/mic_wave.py` | **Sao chép giữ nguyên** | `tools/mic_wave.py` | Giữ nguyên công cụ chẩn đoán dạng sóng/dBFS của mic I2S ở 48 kHz. |
| `pi4-i2s-mic/feature_extraction.py` | **Loại bỏ** | *(Không copy)* | Script prototype thử nghiệm ban đầu (trước khi có `edge_audio_node/`), không còn dùng. |
| `pi4-i2s-mic/README.md` | **Tách phần cứng** | `docs/hardware_i2s_setup.md` | Trích phần sơ đồ chân GPIO INMP441 và cấu hình `/boot/firmware/config.txt` sang tài liệu phần cứng riêng. |
| `pi4-i2s-mic/.gitignore` | **Gộp & Mở rộng** | `.gitignore` | Bổ sung ignore `.env`, `*.egg-info/`, `data/benchmark_results/*.csv`, `*.json`. |
| `pi4-i2s-mic/.git/`, `.venv/`, `.pytest_cache/` | **Bỏ qua** | *(Không copy)* | Không copy lịch sử Git và cache/venv của repo cũ. |

---

## 4. File mới tạo thêm trong `prj7_embeddedsystem/`
- `pyproject.toml` — Khai báo package `audio-node` (`src/` layout) và script entrypoint `audio-node`.
- `.env.example` — Template khai báo biến môi trường MQTT để tránh lưu password trong code nguồn.
- `deploy/audio-node.service` — Unit file `systemd` mẫu để chạy tự động dịch vụ trên Raspberry Pi 4.
