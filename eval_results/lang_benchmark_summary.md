# Spoken Language ID Benchmark Report (CommonLanguage Stratified Subset)

- **Dataset size:** 198 unique speakers across 16 languages (up to 5s 16 kHz audio, clean + 8 kHz 12 dB SNR degraded)

| Split | Model | Acc (%) | p50 (ms) | p95 (ms) | Conf (OK / Err) | ECE |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: |
| clean | `silero-lang-95-onnx (16.2 MB)` | 72.2% | 15.5 | 18.4 | 0.90 / 0.65 | 0.124 |
| degraded | `silero-lang-95-onnx (16.2 MB)` | 32.3% | 15.7 | 18.5 | 0.62 / 0.43 | 0.170 |
| clean | `cabin-ecapa-int8-onnx (20.9 MB)` | 77.3% | 66.8 | 77.3 | 0.92 / 0.51 | 0.065 |
| degraded | `cabin-ecapa-int8-onnx (20.9 MB)` | 44.4% | 66.2 | 75.5 | 0.82 / 0.53 | 0.215 |
| clean | `whisper-tiny-lid-onnx (69.1 MB)` | 77.8% | 146.7 | 160.8 | 0.86 / 0.47 | 0.065 |
| degraded | `whisper-tiny-lid-onnx (69.1 MB)` | 54.0% | 145.7 | 160.7 | 0.75 / 0.43 | 0.081 |
| clean | `voxlingua107-ecapa-onnx (82.6 MB)` | 80.3% | 91.6 | 129.1 | 0.90 / 0.54 | 0.056 |
| degraded | `voxlingua107-ecapa-onnx (82.6 MB)` | 43.4% | 90.3 | 102.0 | 0.82 / 0.53 | 0.222 |
| clean | `ambernet-langid-onnx (111.5 MB)` | 82.3% | 101.4 | 1360.0 | 0.94 / 0.56 | 0.092 |
| degraded | `ambernet-langid-onnx (111.5 MB)` | 52.0% | 126.4 | 1429.4 | 0.85 / 0.54 | 0.181 |

## Per-Language Accuracy (%)

| Split | Model | ar | de | en | es | fa | fr | id | it | ja | nl | pl | pt | ru | ta | tr | zh |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | `silero-lang-95-onnx (16.2 MB)` | 67% | 73% | 67% | 73% | 87% | 73% | 100% | 73% | 100% | 87% | 53% | 80% | 33% | 100% | 80% | 87% |
| degraded | `silero-lang-95-onnx (16.2 MB)` | 40% | 7% | 27% | 47% | 40% | 33% | 0% | 27% | 0% | 40% | 33% | 33% | 0% | 100% | 20% | 73% |
| clean | `cabin-ecapa-int8-onnx (20.9 MB)` | 60% | 60% | 47% | 53% | 80% | 93% | 0% | 73% | 100% | 87% | 80% | 87% | 100% | 100% | 100% | 87% |
| degraded | `cabin-ecapa-int8-onnx (20.9 MB)` | 33% | 7% | 40% | 27% | 60% | 27% | 0% | 53% | 0% | 87% | 53% | 73% | 0% | 0% | 73% | 53% |
| clean | `whisper-tiny-lid-onnx (69.1 MB)` | 47% | 67% | 100% | 87% | 27% | 93% | 0% | 73% | 100% | 80% | 60% | 93% | 100% | 0% | 100% | 93% |
| degraded | `whisper-tiny-lid-onnx (69.1 MB)` | 27% | 67% | 93% | 67% | 13% | 47% | 0% | 53% | 0% | 27% | 33% | 67% | 93% | 0% | 67% | 60% |
| clean | `voxlingua107-ecapa-onnx (82.6 MB)` | 67% | 60% | 53% | 53% | 87% | 93% | 0% | 80% | 100% | 87% | 87% | 93% | 100% | 100% | 100% | 87% |
| degraded | `voxlingua107-ecapa-onnx (82.6 MB)` | 27% | 7% | 40% | 27% | 60% | 27% | 0% | 53% | 0% | 80% | 60% | 73% | 0% | 0% | 73% | 47% |
| clean | `ambernet-langid-onnx (111.5 MB)` | 60% | 60% | 40% | 73% | 93% | 87% | 0% | 87% | 100% | 100% | 93% | 100% | 93% | 100% | 100% | 87% |
| degraded | `ambernet-langid-onnx (111.5 MB)` | 33% | 13% | 33% | 53% | 73% | 47% | 0% | 53% | 0% | 60% | 60% | 80% | 27% | 0% | 80% | 73% |
