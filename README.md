# Caller Attribute Inference — Dialflo Engineering Assessment

Low-latency FastAPI + ONNX Runtime service (with a browser UI) that infers **caller `gender`** (`male | female | unknown`), **`age_bracket`** (`18-30 | 31-45 | 46-60 | 60+ | unknown`), and **spoken `language`** (`en | es | fr | ... | unknown`) from raw speech alone, with calibrated confidence scores and an `audio_quality` flag.

> Full experimental methodology, reasoning, noise-removal ablation, and 16-model benchmark tables are documented in [`REPORT.md`](REPORT.md).

---

## Web UI

### Live Streaming & Attribute Results
![Caller Attribute Inference Web UI](images/Screenshot%202026-12-21%20231530.png)

### Expanded JSON Response Payload (`WS /ws/analyze`)
![Expanded JSON Response Payload](images/Screenshot%202026-12-21%20231548.png)

---

## Architecture & Model Choices

| Component | Implementation | Footprint / Latency |
| :--- | :--- | :--- |
| **Audio Decoding** (`app/audio.py`) | In-memory PCM WAV fast path + `ffmpeg` stdin/stdout pipes (`WebM/Opus`, `MP3`, `OGG`, `FLAC`, `M4A`) → 16 kHz mono `float32` | ~1–30 ms (zero disk I/O) |
| **Signal Quality** (`app/audio.py`) | Duration, active speech ratio, RMS energy, clipping ratio, and p90/p15 SNR (`good` / `degraded` / `insufficient`) | < 2 ms |
| **Gender Inference** (`app/inference.py`) | `AswanthCManoj/campplus-gender-classifier` (WeSpeaker CAM++ ONNX + Kaldi 80-mel frontend, temperature-calibrated sigmoid) | 29.7 MB · **~54 ms p50** |
| **Age Bracket Inference** (`app/inference.py`) | `AlphaAvatar/persona-speaker-attribute-onnx` (`wav2vec2-large-robust` 6-layer FP32 ONNX) on the highest-energy 3.0s speech slice + `-1.8 yr` bias offset + Gaussian CDF bracket probabilities | 347 MB · **~146 ms p50** |
| **Language Inference** (`app/inference.py`) | `kawshikbuet17/realtime-language-detection-onnx` (`whisper-tiny-language-id` ONNX, MIT) with conditional pure-NumPy Wiener denoising on `degraded` inputs | 69.1 MB · **~147 ms p50** |
| **Web UI** (`app/static/index.html`) | Light-mode single-page app supporting live mic recording (`MediaRecorder`), **real-time WebSocket streaming (`WS /ws/analyze`)**, drag-and-drop file upload, audio preview, and confidence visualization | Self-contained HTML/JS |

**Total full-clock CPU latency on a 5-second clip:** **~372–397 ms** across all three models (`< 500 ms` target), using pure `onnxruntime` + `numpy` with **no PyTorch dependency** in the production image. *(Individual heads can also be toggled via `ENABLE_AGE_MODEL=0` / `ENABLE_LANGUAGE_MODEL=0`.)*

### Confidence Calibration & `"unknown"` Abstention
- **`insufficient` audio** (corrupt payload, `< 0.8s`, silence, `< 6 dB` SNR, or `> 5%` clipping) short-circuits safely to HTTP `200` with `audio_quality="insufficient"` and `"unknown"` attributes instead of returning `500` or guessing on noise.
- **`gender`:** If trimmed speech energy is too low or calibrated probability `< 0.65` (`GENDER_CONFIDENCE_THRESHOLD`), the service returns `"unknown"`.
- **`age_bracket`:** Continuous age predictions are converted into probabilities over `18-30`, `31-45`, `46-60`, and `60+` by integrating a normal distribution centered on the bias-corrected estimate with `sigma = 10 yrs` on `good` audio and `sigma = 14 yrs` on `degraded` audio. If peak bracket probability `< 0.38` (`AGE_CONFIDENCE_THRESHOLD`), it returns `"unknown"`.
- **`language`:** Softmax confidence `< 0.50` (`LANGUAGE_CONFIDENCE_THRESHOLD`) abstains to `"unknown"`. On `degraded` audio, a lightweight Wiener spectral filter improves `whisper-tiny` accuracy (`54.0%` → `55.6%`) without hurting clean clips.

---

## Privacy Guarantee (No Audio Persistence)

Uploaded caller audio is treated as PII and **never written to disk or logged**:
1. `POST /analyze` reads upload bytes strictly into RAM (`raw = await audio.read()`) and explicitly deletes the reference in a `finally` block (`del raw`).
2. `load_audio()` decodes uncompressed WAVs via `io.BytesIO` and compressed formats (`WebM/Opus`, `MP3`, etc.) via `ffmpeg` **memory pipes** (`-i pipe:0 ... pipe:1`), using no temporary files.
3. Application logs record only `contact_id`, `audio_quality`, predicted labels/confidences, and `processing_ms`.

---

## Benchmark & Evaluation Harness (`eval_results/`)

Models were evaluated against a **240-speaker stratified subset** of the **Speech Accent Archive** (`120` female / `120` male across `34` native languages and all 4 adult age brackets), tested on both **clean** 5s clips and simulated **degraded** telephony audio (300–3400 Hz bandpass + 12 dB SNR noise):

### 1. Gender Benchmarks (`scripts/benchmark_models.py`)

| Split | Model | Acc (%) | Unknown (%) | p50 / p95 (ms) | ECE |
| :--- | :--- | ---: | ---: | :---: | ---: |
| clean | `dsp-acoustic-baseline` (0 MB, F0 + formants) | 75.0% | 8.8% | 21.8 / 27.4 | 0.070 |
| degraded | `dsp-acoustic-baseline` (0 MB) | 69.6% | 15.4% | 23.4 / 30.4 | 0.121 |
| clean | **`campplus-onnx` (29.7 MB, selected)** | **99.2%** | 0.0% | **54.0 / 284.4** | **0.005** |
| degraded | **`campplus-onnx` (29.7 MB, selected)** | **98.3%** | 0.0% | **53.0 / 277.2** | **0.021** |
| clean | `ecapa-q8-onnx` (16.1 MB) | 97.5% | 0.0% | 90.4 / 96.9 | 0.029 |
| degraded | `ecapa-q8-onnx` (16.1 MB) | 97.5% | 0.0% | 92.0 / 156.2 | 0.032 |
| clean | `wav2vec2-6layer-q8-onnx` (91.4 MB, 5s) | 97.9% | 0.4% | 375.3 / 2405.4 | 0.025 |
| degraded | `wav2vec2-6layer-q8-onnx` (91.4 MB, 5s) | 95.8% | 0.0% | 373.7 / 400.6 | 0.013 |

*Why CAM++ won:* The classic DSP baseline dropped from `93.8%` (`18-30`) to `59.1%` (`60+`) due to age-related pitch overlap, whereas CAM++ maintained `97.7%` clean / `95.5%` degraded even on `60+` speakers at ~53 ms median latency.

### 2. Age Bracket Benchmarks (`scripts/benchmark_age.py`, 3.0s window)

| Split | Model | MAE (yrs) | Raw Acc | Bias-Cal Acc | p50 / p95 (ms) | Notes |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| clean | **`wav2vec2-6L-fp32-onnx` (347 MB, selected)** | **10.20** | **49.6%** | **54.2%** | **146.5** / 840.6 | Fastest & best `< 500 ms` model |
| degraded | **`wav2vec2-6L-fp32-onnx` (347 MB, selected)** | 14.23 | 35.0% | 36.2% | **140.8 / 152.3** | Consistent latency under noise |
| clean | `empiriolabs-speaker-age-q8` (818 MB) | 7.13 | 60.4% | 62.1% | 553.8 / 3388.9 | Best accuracy, exceeds 500 ms & size budget |
| clean | `audeering-24L-fp32` (1.2 GB) | 11.40 | 44.2% | 52.1% | 431.9 / 2565.8 | Slower & higher bias than 6L FP32 |
| clean | `wav2vec2-6L-int8-onnx` (91 MB) | 10.80 | 46.2% | 50.4% | 770.0* / 862.6 | *124 ms standalone; slight INT8 drop |
| clean | `coscan-age-group` (378 MB) | 14.95 | 35.8% | 31.7% | 162.7 / 181.2 | Over-predicts `18-30` |
| clean | `cv-age-multi-3epoch` (189 MB) | 16.88 | 26.7% | 27.9% | 983.7 / 1017.9 | Collapses toward `twenties`/`thirties` |
| clean | `dsp-age-baseline` (0 MB) | 15.48 | 25.4% | 25.8% | 70.9 / 100.8 | Near 25% 4-class random baseline |

*Quality gating check:* On the 240-speaker dataset, `assess_quality()` flagged **95.8%** (`230/240`) of clean clips as `"good"` and **99.6%** (`239/240`) of noisy 8 kHz telephony clips as `"degraded"`.

### 3. Spoken Language ID Benchmarks (`scripts/benchmark_language.py`, 198 CommonLanguage Speakers, 16 Languages)

| Split | Model | Acc (%) | `en` Acc | p50 / p95 (ms) | ECE |
| :--- | :--- | ---: | ---: | :---: | ---: |
| clean | **`whisper-tiny-lid-onnx` (69.1 MB, selected)** | **77.8%** | **100%** | **146.7 / 160.8** | 0.065 |
| degraded | **`whisper-tiny-lid-onnx` (69.1 MB, selected)** | **54.0%** *(55.6% denoised)* | **93%** | **145.7 / 160.7** | **0.081** |
| clean | `ambernet-langid-onnx` (111.5 MB) | 82.3% | 40% | 101.4 / 1360.0 | 0.092 |
| clean | `voxlingua107-ecapa-onnx` (82.6 MB) | 80.3% | 53% | 91.6 / 129.1 | 0.056 |
| clean | `cabin-ecapa-int8-onnx` (20.9 MB) | 77.3% | 47% | 66.8 / 77.3 | 0.065 |
| clean | `silero-lang-95-onnx` (16.2 MB) | 72.2% | 67% | 15.5 / 18.4 | 0.124 |

---

## Running Locally & Docker

### Docker Compose (Recommended)
Public ONNX weights (`~445 MB` total) are pre-cached during image build so the container starts immediately:

```bash
docker compose up --build
```
Open `http://localhost:8000` for the web UI, or `http://localhost:8000/docs` for OpenAPI docs. *(If port `8000` is already in use on your machine, map another host port in `docker-compose.yml` or run `docker run -p 8001:8000 ...`.)*

### Local Python
```bash
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
*(Note: `ffmpeg` must be installed and available on `PATH` for non-WAV formats such as MP3/WebM/Opus.)*

### Quick Smoke Check (`curl`)
```bash
curl http://localhost:8000/healthz
curl -F "audio=@samples/sample.wav" http://localhost:8000/analyze
```

### Configuration (Optional Environment Variables)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GENDER_CONFIDENCE_THRESHOLD` | `0.65` | Minimum confidence to emit `male`/`female` instead of `unknown` |
| `AGE_CONFIDENCE_THRESHOLD` | `0.38` | Minimum Gaussian-CDF bracket probability before abstaining to `unknown` |
| `LANGUAGE_CONFIDENCE_THRESHOLD` | `0.50` | Minimum softmax confidence to emit ISO code instead of `unknown` |
| `ENABLE_AGE_MODEL` | `1` | Set to `0` to disable age inference (`gender` + `language` only, ~200 ms faster) |
| `ENABLE_LANGUAGE_MODEL` | `1` | Set to `0` to disable spoken language ID |
| `ORT_GENDER_THREADS` / `ORT_AGE_THREADS` / `ORT_LANG_THREADS` | `4` | ONNX Runtime intra-op CPU threads per session |
| `MODEL_CACHE_DIR` | *(HF default)* | Custom directory for cached Hugging Face ONNX weights |

### Repository Structure

```text
├── app/
│   ├── main.py              # FastAPI endpoints (GET /, GET /healthz, POST /analyze, WS /ws/analyze)
│   ├── models.py            # Pydantic response schemas (AnalyzeResponse, StreamAnalyzeResponse)
│   ├── audio.py             # In-memory WAV/ffmpeg pipe decoder & SNR/clipping quality assessment
│   ├── inference.py         # ONNX Runtime Predictor (CAM++ gender, AlphaAvatar age, Whisper-tiny LID)
│   ├── dsp_baseline.py      # Pure-NumPy F0 + spectral gender baseline (for ablation/comparison)
│   ├── dsp_age_baseline.py  # Pure-NumPy jitter/HNR/tilt age baseline (for ablation/comparison)
│   └── static/index.html    # Light-mode UI (mic batch record, live WS stream, drag-and-drop upload)
├── scripts/
│   ├── prepare_eval_dataset.py   # Stratified 240-speaker Speech Accent Archive builder
│   ├── prepare_lang_dataset.py   # Stratified 198-speaker CommonLanguage builder
│   ├── benchmark_models.py       # 4-model gender comparison benchmark
│   ├── benchmark_age.py          # 7-model age comparison benchmark
│   ├── benchmark_language.py     # 5-model spoken language comparison benchmark
│   └── eval_harness.py           # Unified production accuracy + ECE calibration harness
├── eval_results/            # Saved Markdown & JSON benchmark reports
├── images/                  # Web UI screenshots
├── tests/                   # 16 unit, integration, and WebSocket streaming tests
├── REPORT.md                # Full methodology, dataset selection, denoising ablation & findings
├── Dockerfile               # Python 3.12-slim + ffmpeg + pre-cached public ONNX weights
└── docker-compose.yml
```

### Tests & Reproducing Benchmarks
```bash
# Run unit & API integration tests
pytest -v

# Run unified production evaluation harness (accuracy + confidence calibration + ECE)
python scripts/eval_harness.py

# Or run all candidate comparison scripts + production harness
python scripts/eval_harness.py --prepare-missing --all-candidates
```

### API Contract
`POST /analyze` (`multipart/form-data` with field `audio`)

```json
{
  "contact_id": "uuid",
  "gender":      { "prediction": "male|female|unknown", "confidence": 0.9912 },
  "age_bracket": { "prediction": "18-30|31-45|46-60|60+|unknown", "confidence": 0.5621 },
  "language":    { "prediction": "en|es|fr|...|unknown", "confidence": 0.8740 },
  "processing_ms": 372,
  "audio_quality": "good|degraded|insufficient"
}
```

`WS /ws/analyze?format=pcm_s16le&sample_rate=16000` — streams raw binary audio frames (`pcm_s16le`, `pcm_f32le`, or `encoded`) over a rolling 10s in-memory buffer and emits progressive updates every ~1.0s (`chunk_index`, `duration_s`, `is_final`), finalizing on `{"type": "end"}`.
