# Age Model Benchmark Report (Speech Accent Archive Stratified Subset)

- **Clips evaluated per split:** 240 speakers (3.0s 16 kHz audio, clean + noisy 8 kHz telephony splits)
- **Random 4-class baseline:** 25.0%

| Split | Model | MAE (yrs) | Bias (yrs) | Raw Bracket Acc | Bias-Calibrated Acc | p50 (ms) | p95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | `dsp-age-baseline (0 MB)` | 15.48 | -0.99 | 25.4% | 25.8% | 70.9 | 100.8 |
| degraded | `dsp-age-baseline (0 MB)` | 14.91 | -2.40 | 27.1% | 25.8% | 65.9 | 86.0 |
| clean | `wav2vec2-6L-int8-onnx (91 MB)` | 10.80 | +2.98 | 46.2% | 50.4% | 770.0 | 862.6 |
| degraded | `wav2vec2-6L-int8-onnx (91 MB)` | 13.95 | +1.00 | 34.6% | 35.0% | 744.8 | 820.3 |
| clean | `wav2vec2-6L-fp32-onnx (347 MB)` | 10.20 | +1.83 | 49.6% | 54.2% | 146.5 | 840.6 |
| degraded | `wav2vec2-6L-fp32-onnx (347 MB)` | 14.23 | +1.33 | 35.0% | 36.2% | 140.8 | 152.3 |
| clean | `cv-age-multi-3epoch (189 MB)` | 16.88 | -12.19 | 26.7% | 27.9% | 983.7 | 1017.9 |
| degraded | `cv-age-multi-3epoch (189 MB)` | 17.64 | -14.14 | 30.0% | 25.8% | 981.8 | 1003.8 |
| clean | `coscan-age-group (378 MB)` | 14.95 | -7.85 | 35.8% | 31.7% | 162.7 | 181.2 |
| degraded | `coscan-age-group (378 MB)` | 17.95 | -14.35 | 28.3% | 27.1% | 163.3 | 180.4 |
| clean | `empiriolabs-speaker-age-q8 (818 MB)` | 7.13 | +0.43 | 60.4% | 62.1% | 553.8 | 3388.9 |
| degraded | `empiriolabs-speaker-age-q8 (818 MB)` | 10.35 | -1.83 | 48.8% | 44.2% | 3242.4 | 3345.5 |
| clean | `audeering-24L-fp32 (1.2 GB)` | 11.40 | +5.46 | 44.2% | 52.1% | 431.9 | 2565.8 |
| degraded | `audeering-24L-fp32 (1.2 GB)` | 14.32 | +4.92 | 35.8% | 38.3% | 469.2 | 608.1 |

## Raw Accuracy Breakdown by True Age Bracket

| Split | Model | 18-30 | 31-45 | 46-60 | 60+ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| clean | `dsp-age-baseline (0 MB)` | 4.6% | 64.1% | 25.4% | 0.0% |
| degraded | `dsp-age-baseline (0 MB)` | 7.7% | 81.2% | 11.9% | 0.0% |
| clean | `wav2vec2-6L-int8-onnx (91 MB)` | 36.9% | 43.8% | 49.3% | 59.1% |
| degraded | `wav2vec2-6L-int8-onnx (91 MB)` | 21.5% | 48.4% | 50.7% | 9.1% |
| clean | `wav2vec2-6L-fp32-onnx (347 MB)` | 41.5% | 45.3% | 61.2% | 50.0% |
| degraded | `wav2vec2-6L-fp32-onnx (347 MB)` | 23.1% | 46.9% | 52.2% | 9.1% |
| clean | `cv-age-multi-3epoch (189 MB)` | 7.7% | 92.2% | 0.0% | 0.0% |
| degraded | `cv-age-multi-3epoch (189 MB)` | 92.3% | 17.2% | 1.5% | 0.0% |
| clean | `coscan-age-group (378 MB)` | 89.2% | 4.7% | 35.8% | 2.3% |
| degraded | `coscan-age-group (378 MB)` | 100.0% | 1.6% | 3.0% | 0.0% |
| clean | `empiriolabs-speaker-age-q8 (818 MB)` | 66.2% | 62.5% | 44.8% | 72.7% |
| degraded | `empiriolabs-speaker-age-q8 (818 MB)` | 55.4% | 64.1% | 37.3% | 34.1% |
| clean | `audeering-24L-fp32 (1.2 GB)` | 32.3% | 32.8% | 50.7% | 68.2% |
| degraded | `audeering-24L-fp32 (1.2 GB)` | 24.6% | 31.2% | 56.7% | 27.3% |
