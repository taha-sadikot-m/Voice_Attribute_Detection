# Model Benchmark Report (Speech Accent Archive Stratified Subset)

- **Dataset size:** 240 unique speakers (5s mono 16 kHz clips, clean + noisy 8 kHz telephony degraded splits)

## Overall Gender Accuracy, Calibration & CPU Latency

| Split | Model | Acc (%) | Known Acc (%) | Unknown (%) | p50 (ms) | p95 (ms) | Conf (OK / Err) | ECE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| clean | `dsp-acoustic-baseline (0 MB)` | 75.0% | 82.2% | 8.8% | 21.8 | 27.4 | 0.86 / 0.66 | 0.070 |
| degraded | `dsp-acoustic-baseline (0 MB)` | 69.6% | 82.3% | 15.4% | 23.4 | 30.4 | 0.79 / 0.62 | 0.121 |
| clean | `campplus-onnx (29.7 MB)` | 99.2% | 99.2% | 0.0% | 54.0 | 284.4 | 0.99 / 0.84 | 0.005 |
| degraded | `campplus-onnx (29.7 MB)` | 98.3% | 98.3% | 0.0% | 53.0 | 277.2 | 0.98 / 0.76 | 0.021 |
| clean | `ecapa-q8-onnx (16.1 MB)` | 97.5% | 97.5% | 0.0% | 90.4 | 96.9 | 0.98 / 0.66 | 0.029 |
| degraded | `ecapa-q8-onnx (16.1 MB)` | 97.5% | 97.5% | 0.0% | 92.0 | 156.2 | 0.98 / 0.81 | 0.032 |
| clean | `wav2vec2-6layer-q8-onnx (91.4 MB)` | 97.9% | 98.3% | 0.4% | 375.3 | 2405.4 | 0.96 / 0.75 | 0.025 |
| degraded | `wav2vec2-6layer-q8-onnx (91.4 MB)` | 95.8% | 95.8% | 0.0% | 373.7 | 400.6 | 0.95 / 0.78 | 0.013 |

## Gender Accuracy by Age Bracket

| Split | Model | 18-30 | 31-45 | 46-60 | 60+ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| clean | `dsp-acoustic-baseline (0 MB)` | 93.8% | 78.1% | 64.2% | 59.1% |
| degraded | `dsp-acoustic-baseline (0 MB)` | 86.2% | 70.3% | 59.7% | 59.1% |
| clean | `campplus-onnx (29.7 MB)` | 100.0% | 100.0% | 98.5% | 97.7% |
| degraded | `campplus-onnx (29.7 MB)` | 98.5% | 100.0% | 98.5% | 95.5% |
| clean | `ecapa-q8-onnx (16.1 MB)` | 98.5% | 98.4% | 97.0% | 95.5% |
| degraded | `ecapa-q8-onnx (16.1 MB)` | 98.5% | 98.4% | 97.0% | 95.5% |
| clean | `wav2vec2-6layer-q8-onnx (91.4 MB)` | 98.5% | 96.9% | 98.5% | 97.7% |
| degraded | `wav2vec2-6layer-q8-onnx (91.4 MB)` | 100.0% | 100.0% | 95.5% | 84.1% |

## Age Prediction (Wav2Vec2 6-Layer Q8 ONNX)

| Split | Model | Age MAE (years) | 4-Class Bracket Acc (%) |
| :--- | :--- | ---: | ---: |
| clean | `wav2vec2-6layer-q8-onnx (91.4 MB)` | 10.08 | 47.1% |
| degraded | `wav2vec2-6layer-q8-onnx (91.4 MB)` | 13.51 | 34.2% |
