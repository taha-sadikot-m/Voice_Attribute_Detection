# Engineering Report: Caller Attribute Inference (`gender` + `age_bracket` + `language`)

**Project:** `voice-attribute-assessment` (Dialflo Engineering Assessment)  
**Target:** Low-latency (`< 500 ms` on a 5-second clip, CPU-only), noise-resilient HTTP service + UI inferring caller attributes from raw speech with zero audio persistence.

---

## 1. Executive Summary

We implemented and benchmarked a complete **three-attribute** voice inference pipeline (`gender`, `age_bracket`, and `language`) running purely on **ONNX Runtime CPU + NumPy** (no PyTorch in the production container):

- **Gender (`male | female | unknown`):** `AswanthCManoj/campplus-gender-classifier` (WeSpeaker CAM++, `29.7 MB` ONNX)
  - **99.2% accuracy** on clean speech (`ECE = 0.005`) and **98.3% accuracy** on noisy 8 kHz telephony speech (`ECE = 0.021`) across 240 globally accented speakers.
  - **54.0 ms p50** CPU latency on 5-second audio.
- **Age Bracket (`18-30 | 31-45 | 46-60 | 60+ | unknown`):** `AlphaAvatar/persona-speaker-attribute-onnx` (`wav2vec2-large-robust` 6-layer FP32 ONNX, `347 MB`)
  - Runs on the highest-energy **3.0s speech slice** at **146.5 ms p50** (clean) / **140.8 ms p50** (degraded).
  - **10.20 yr MAE** and **54.2% bias-calibrated 4-class accuracy** on clean speech (vs. `25.0%` random baseline), beating even the 24-layer PyTorch checkpoint (`52.1%`, `432 ms p50`).
- **Spoken Language (`en | es | fr | ... | unknown`):** `whisper-tiny-language-id` (`kawshikbuet17/realtime-language-detection-onnx`, `69.1 MB` ONNX, MIT)
  - **77.8% clean** (`100%` on English) and **54.0% raw / 55.6% Wiener-denoised** on noisy 8 kHz telephony across 16 languages (**146.7 ms p50 / 160.8 ms p95**), with conditional pure-NumPy Wiener denoising applied when `audio_quality == "degraded"`.
- **Combined Full-Clock Latency & Quality Gating:** `~372 ms` total across all 3 models on 5-second audio (`58 ms + 159 ms + 154 ms` at full CPU clock); in-memory WAV/`ffmpeg` pipe decoding and calibrated SNR checks (`95.8%` clean → `good`, `99.6%` noisy telephony → `degraded`, corrupt/silent uploads → `insufficient` HTTP `200`).

---

## 2. Evaluation Dataset & Stratification Methodology

### Dataset Options Evaluated & Selection Reasoning
Because model claims on Hugging Face cards often reflect in-domain studio benchmarks (e.g., LibriSpeech-clean or VoxCeleb celebrity interviews), we evaluated three public speech corpora before choosing one benchmark source for our 6-hour build window:

| Dataset | Full Size | Unique Speakers & Clips | Labels Available | Why Selected or Rejected |
| :--- | :--- | :--- | :--- | :--- |
| **Speech Accent Archive** (`rtatman/speech-accent-archive` / `HamdanXI/speech-accent-archive-v2`) | ~1.04 GB (Kaggle MP3) / ~10.4 GB (HF v2 Parquet) | **2,140+ speakers** (1 clip per speaker) | `sex` (`male`/`female`), numeric `age`, `native_language` (202 languages), `country` | **Selected:** Highest speaker diversity (zero repeated-speaker bias), includes both **gender and exact age**, and spans global accents where US-English-trained models commonly fail. |
| **LibriSpeech ASR** (`openslr.org/12`) | ~60.6 GB core (`test-clean`: 346 MB, `test-other`: 328 MB) | 2,484 speakers (~292k clips) | `M`/`F` gender in `SPEAKERS.TXT` (**no age** or accent labels) | **Rejected:** Missing age labels entirely, heavily skewed toward North American audiobook readers, and overlaps with training data of popular Hugging Face gender models (risking optimistic leakage). |
| **CREMA-D** (`CheyneyComputerScience/CREMA-D`) | ~7.55 GB (`git lfs`) | **91 actors** (7,442 acted emotional clips) | Actor gender/age, 6 acted emotions | **Rejected:** ~23× fewer unique speakers than Speech Accent Archive at ~7× the download size; acted shouting/crying sentences are useful for emotion stress-testing later, not general demographic benchmarking. |

### Why Stratified Subset Sampling (Instead of the Full Corpus or First-N Clips)
1. **Statistical efficiency in a 6-hour sprint:** Running 4 gender models + 7 age models across 2,140+ speakers (clean + noisy = 4,280+ clips) on CPU would waste hours, whereas **240 unique speakers** (480 paired clips) yields a `±5–6%` 95% confidence interval, reliable `p50`/`p95` latency measurements, and fast iteration (~1–4 minutes per model).
2. **Avoiding alphabetical / demographic skew:** Speech Accent Archive is ordered alphabetically by `filename` (`afrikaans1.mp3`, `arabic1.mp3`, ...), so taking the first 240 rows would collapse into only a handful of languages. Instead, `scripts/prepare_eval_dataset.py` sampled **8 evenly spaced shards** (`[0, 3, 6, 9, 12, 15, 18, 20]`, deleting each temporary Parquet shard immediately after extraction) and stratified across:
   - **50/50 gender balance** (`120` female, `120` male; normalizing the single `"famale"` typo in source metadata and excluding `< 18` speakers so labels align with the API contract).
   - **All 4 adult age brackets** (`18-30`, `31-45`, `46-60`, `60+`), specifically exposing pitch-overlap errors in older speakers.
   - **Accent diversity:** Prioritizing rarer `native_language` entries first inside each shard, yielding **34 native languages**.
3. **Mitigating quiet-room recording bias:** Because Speech Accent Archive speakers read *"Please call Stella..."* in quiet environments, every 5-second clean 16 kHz mono WAV (`eval_data/clean/`) was paired with a **simulated noisy telephony version** (`eval_data/degraded/` — FFT `300–3400 Hz` telephone bandpass + additive `12 dB` SNR noise) so we could measure both real-world model degradation and `assess_quality()` calibration.

| Gender | `18-30` | `31-45` | `46-60` | `60+` | Total |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Female** | 32 | 29 | 33 | 26 | **120** |
| **Male** | 33 | 35 | 34 | 18 | **120** |

---

## 3. Gender Classification Study (4 Approaches)

### Experiment 1: Manual Pitch & Tone DSP Baseline (`app/dsp_baseline.py`)
We started by testing a zero-dependency, research-backed acoustic baseline (`0 MB`, `~22 ms p50`) using pure NumPy DSP features:
- **Fundamental frequency ($F_0$):** Normalized autocorrelation over `65–310 Hz` on voiced `32 ms` frames (`nacf >= 0.45`) with an octave-halving guard (`2 * lag` check) so harmonics are not misread as double pitch.
- **Tone & vocal-tract cues:** Speech-band spectral centroid (`80–4000 Hz`) and low-to-mid formant energy ratio (`300–900 Hz` vs. `900–2800 Hz`) to help disambiguate the `145–185 Hz` pitch overlap zone and handle `300–3400 Hz` telephony passbands where the fundamental frequency is attenuated. *(Unit testing on tonal inputs with zero high-frequency energy also caught an unbounded `formant_ratio_db` spike, fixed by clamping auxiliary spectral z-scores to `[-2.0, +2.0]`.)*

**Key Finding — Strong on Young Adults, Fails as Age Increases:**
- On **`18-30`** speakers, simple pitch + tone worked remarkably well: **`93.8%` accuracy on clean audio** (`86.2%` on degraded telephony).
- Beyond age 30, accuracy dropped monotonically with every bracket: **`78.1%` (`31-45`)** → **`64.2%` (`46-60`)** → **`59.1%` (`60+`)** on clean speech (pulling overall accuracy down to **`75.0%` clean / `69.6%` degraded**, with `8.8%–15.4%` abstaining as `"unknown"`).
- **Root cause:** Post-menopausal vocal-fold thickening lowers female $F_0$ (`~145–185 Hz`), while vocal-fold thinning raises older male $F_0$ (`~130–160 Hz`). Once speakers enter that overlap zone, scalar $F_0$ + spectral-tilt rules cannot reliably separate male from female voices—proving why testing on an age-stratified dataset was essential and why neural speaker embeddings are required for production.

### Benchmark Results (`scripts/benchmark_models.py`, 240 Clean + 240 Degraded Clips)

| Split | Model | Size | Acc (%) | Known Acc | Unk (%) | p50 / p95 (ms) | Conf (OK/Err) | ECE |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| clean | `dsp-acoustic-baseline` | 0 MB | 75.0% | 82.2% | 8.8% | 21.8 / 27.4 | 0.86 / 0.66 | 0.070 |
| degraded | `dsp-acoustic-baseline` | 0 MB | 69.6% | 82.3% | 15.4% | 23.4 / 30.4 | 0.79 / 0.62 | 0.121 |
| **clean** | **`campplus-onnx` (`AswanthCManoj`)** | **29.7 MB** | **99.2%** | **99.2%** | 0.0% | **54.0 / 284.4** | **0.99 / 0.84** | **0.005** |
| **degraded** | **`campplus-onnx` (`AswanthCManoj`)** | **29.7 MB** | **98.3%** | **98.3%** | 0.0% | **53.0 / 277.2** | **0.98 / 0.76** | **0.021** |
| clean | `ecapa-q8-onnx` (`Alice-Sabrina-Ivy`) | 16.1 MB | 97.5% | 97.5% | 0.0% | 90.4 / 96.9 | 0.98 / 0.66 | 0.029 |
| degraded | `ecapa-q8-onnx` (`Alice-Sabrina-Ivy`) | 16.1 MB | 97.5% | 97.5% | 0.0% | 92.0 / 156.2 | 0.98 / 0.81 | 0.032 |
| clean | `wav2vec2-6layer-q8-onnx` | 91.4 MB | 97.9% | 98.3% | 0.4% | 375.3 / 2405.4 | 0.96 / 0.75 | 0.025 |
| degraded | `wav2vec2-6layer-q8-onnx` | 91.4 MB | 95.8% | 95.8% | 0.0% | 373.7 / 400.6 | 0.95 / 0.78 | 0.013 |

### Age-Bracket Breakdown Across All 4 Gender Approaches

| Split | Model | `18-30` | `31-45` | `46-60` | `60+` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| clean | `dsp-acoustic-baseline` | **93.8%** | 78.1% | 64.2% | **59.1%** |
| degraded | `dsp-acoustic-baseline` | **86.2%** | 70.3% | 59.7% | **59.1%** |
| **clean** | **`campplus-onnx`** | **100.0%** | **100.0%** | **98.5%** | **97.7%** |
| **degraded** | **`campplus-onnx`** | **98.5%** | **100.0%** | **98.5%** | **95.5%** |
| clean | `ecapa-q8-onnx` | 98.5% | 98.4% | 97.0% | 95.5% |
| degraded | `ecapa-q8-onnx` | 98.5% | 98.4% | 97.0% | 95.5% |
| clean | `wav2vec2-6layer-q8-onnx` | 98.5% | 96.9% | 98.5% | 97.7% |
| degraded | `wav2vec2-6layer-q8-onnx` | 100.0% | 100.0% | 95.5% | 84.1% |

**Decision:** Selected **`AswanthCManoj/campplus-gender-classifier`** (`campplus-onnx`) for production `gender` inference—highest accuracy across all age brackets and global accents, near-zero ECE (`0.005`), ~53 ms CPU latency, and Apache-2.0 base licensing. Predictions with confidence `< 0.65` (`GENDER_CONFIDENCE_THRESHOLD`) abstain to `"unknown"`.

---

## 4. Age Bracket Classification Study (7 Approaches)

### Latency Optimization Discovery
Transformer self-attention scales quadratically with sequence length. On `wav2vec2-6layer-q8-onnx`, reducing the window from 5.0s (`375 ms p50`, `2,405 ms p95`) to the highest-energy **3.0s speech slice** with 4 ORT threads cut standalone CPU latency to **124.3 ms p50 / 134.8 ms p95**.

### Benchmark Results (`scripts/benchmark_age.py`, 240 Clean + 240 Degraded Clips, 3.0s Audio)

| Split | Model | Size | MAE (yrs) | Bias (yrs) | Raw Acc | Bias-Cal Acc | p50 / p95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| clean | `dsp-age-baseline` | 0 MB | 15.48 | -0.99 | 25.4% | 25.8% | 70.9 / 100.8 |
| degraded | `dsp-age-baseline` | 0 MB | 14.91 | -2.40 | 27.1% | 25.8% | 65.9 / 86.0 |
| clean | `wav2vec2-6L-int8-onnx` (`pirisman-weber`) | 91 MB | 10.80 | +2.98 | 46.2% | 50.4% | 770.0* / 862.6 |
| degraded | `wav2vec2-6L-int8-onnx` (`pirisman-weber`) | 91 MB | 13.95 | +1.00 | 34.6% | 35.0% | 744.8* / 820.3 |
| **clean** | **`wav2vec2-6L-fp32-onnx` (`AlphaAvatar`)** | **347 MB** | **10.20** | **+1.83** | **49.6%** | **54.2%** | **146.5** / 840.6 |
| **degraded** | **`wav2vec2-6L-fp32-onnx` (`AlphaAvatar`)** | **347 MB** | **14.23** | **+1.33** | **35.0%** | **36.2%** | **140.8 / 152.3** |
| clean | `cv-age-multi-3epoch` (`minato-ryan`) | 189 MB | 16.88 | -12.19 | 26.7% | 27.9% | 983.7 / 1017.9 |
| degraded | `cv-age-multi-3epoch` (`minato-ryan`) | 189 MB | 17.64 | -14.14 | 30.0% | 25.8% | 981.8 / 1003.8 |
| clean | `coscan-age-group` (`versae`) | 378 MB | 14.95 | -7.85 | 35.8% | 31.7% | 162.7 / 181.2 |
| degraded | `coscan-age-group` (`versae`) | 378 MB | 17.95 | -14.35 | 28.3% | 27.1% | 163.3 / 180.4 |
| clean | `empiriolabs-speaker-age-q8` (`w2v-bert-2.0`) | 818 MB | **7.13** | +0.43 | **60.4%** | **62.1%** | 553.8 / 3388.9 |
| degraded | `empiriolabs-speaker-age-q8` (`w2v-bert-2.0`) | 818 MB | **10.35** | -1.83 | **48.8%** | **44.2%** | 3242.4 / 3345.5 |
| clean | `audeering-24L-fp32` | 1.2 GB | 11.40 | +5.46 | 44.2% | 52.1% | 431.9 / 2565.8 |
| degraded | `audeering-24L-fp32` | 1.2 GB | 14.32 | +4.92 | 35.8% | 38.3% | 469.2 / 608.1 |

*\*Note: `wav2vec2-6L-int8-onnx` ran in `124 ms` standalone without `torch` loaded, but suffered OpenMP thread-pool contention when `torch` was imported in the benchmark process.*

### Key Age Findings & Selection
1. **Classic DSP fails on adult age (`25.4%`):** Acoustic jitter, HNR, spectral tilt, and syllable rate provide no usable separation over the 25% random baseline (`app/dsp_age_baseline.py`).
2. **Discrete Common Voice / CoScan classifiers collapse:** Both `cv-age-multi-3epoch` and `coscan-age-group` exhibit large negative age bias (`-8` to `-14 yrs`), achieving `0%`–`2.3%` recall on `60+` speakers.
3. **`empiriolabs-speaker-age-q8` is accurate but violates real-time constraints:** `7.13 yr MAE` (`60.4%` acc) comes at `554–3,242 ms` CPU latency and `818 MB` footprint.
4. **Winner (`AlphaAvatar/persona-speaker-attribute-onnx`):** Unquantized 6-layer `wav2vec2-large-robust` FP32 ONNX outperforms both INT8 (`+3.8%`) and the full 24-layer model (`+2.1%`), while meeting the `< 500 ms` latency budget (`141–146 ms p50`).

### Confidence Calibration for Continuous Age
We apply the measured `-1.8 yr` bias correction and integrate a Gaussian CDF centered on the estimate across bracket boundaries (`[0, 30.5]`, `[30.5, 45.5]`, `[45.5, 60.5]`, `[60.5, 110]`) using empirical error spread `sigma = 10 yrs` (`good`) or `sigma = 14 yrs` (`degraded`). Boundary-ambiguous or noisy clips with top bracket probability `< 0.38` (`AGE_CONFIDENCE_THRESHOLD`) abstain to `"unknown"`.

---

## 5. Spoken Language Identification & Noise-Removal Study (5 Approaches)

### Language Benchmark Dataset Selection (`regisss/common_language`)
Speech Accent Archive contains English-only speech labeled by speakers' *native L1 accent*, so it cannot evaluate spoken language identification. We compared four non-gated Parquet corpora on Hugging Face:

| Dataset | Download Size | Languages | Domain & Decision |
| :--- | :--- | :--- | :--- |
| **`regisss/common_language`** *(Selected)* | **790 MB** (2 `test` Parquet files) | **45 languages** | Crowd-sourced Common Voice clips (`client_id` deduplicated). **Selected** for broad multi-family language diversity in two compact files (`scripts/prepare_lang_dataset.py`: **198 unique speakers** across **16 languages** — `ar, de, en, es, fa, fr, id, it, ja, nl, pl, pt, ru, ta, tr, zh`, clean + 8 kHz 12 dB SNR degraded). |
| `PolyAI/minds14` | ~35–45 MB / lang (`628 MB` total) | 14 varieties | Real voice-AI banking queries, great domain match and tiny size, but missing `hi`, `ar`, `ja`. |
| `google/fleurs` | ~200–400 MB / lang (`en_us` test = `402 MB`) | 102 languages | Broadest coverage & clean test split, but ~3–4 GB for 10 languages. |
| `mteb/voxlingua107-top10` | `306 MB` | 10 languages | Missing `en`, `es`, `zh`, `de`, and overlaps with VoxLingua107 training data. |

### 5-Model ONNX Language ID Benchmark (`scripts/benchmark_language.py`, 198 Clean + 198 Degraded Clips)

| Split | Model | Size | Acc (%) | `en` Acc | p50 / p95 (ms) | Conf (OK / Err) | ECE |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | ---: |
| clean | `silero-lang-95-onnx` (`kawshikbuet17`) | 16.2 MB | 72.2% | 67% | **15.5 / 18.4** | 0.90 / 0.65 | 0.124 |
| degraded | `silero-lang-95-onnx` | 16.2 MB | 32.3% | 27% | **15.7 / 18.5** | 0.62 / 0.43 | 0.170 |
| clean | `cabin-ecapa-int8-onnx` (`doanhlt`) | 20.9 MB | 77.3% | 47% | 66.8 / 77.3 | 0.92 / 0.51 | 0.065 |
| degraded | `cabin-ecapa-int8-onnx` | 20.9 MB | 44.4% | 40% | 66.2 / 75.5 | 0.82 / 0.53 | 0.215 |
| **clean** | **`whisper-tiny-lid-onnx` (MIT, selected)** | **69.1 MB** | **77.8%** | **100%** | **146.7 / 160.8** | **0.86 / 0.47** | **0.065** |
| **degraded** | **`whisper-tiny-lid-onnx` (MIT, selected)** | **69.1 MB** | **54.0%** | **93%** | **145.7 / 160.7** | **0.75 / 0.43** | **0.081** |
| clean | `voxlingua107-ecapa-onnx` (`christopherthompson81`) | 82.6 MB | 80.3% | 53% | 91.6 / 129.1 | 0.90 / 0.54 | **0.056** |
| degraded | `voxlingua107-ecapa-onnx` | 82.6 MB | 43.4% | 40% | 90.3 / 102.0 | 0.82 / 0.53 | 0.222 |
| clean | `ambernet-langid-onnx` (`surogate`) | 111.5 MB | **82.3%** | 40% | 101.4 / 1360.0 | 0.94 / 0.56 | 0.092 |
| degraded | `ambernet-langid-onnx` | 111.5 MB | 52.0% | 33% | 126.4 / 1429.4 | 0.85 / 0.54 | 0.181 |

**Why `whisper-tiny-lid-onnx` Won Over `ambernet` & `voxlingua107`:**
1. **English & major-language reliability:** VoxLingua107-trained models (`ambernet` `40%`, `cabin` `47%`, `voxlingua107` `53%`) frequently confuse short 2–5s English clips with minority dialects (`sco`, `cy`, `la`), whereas `whisper-tiny` achieved **`100%` on `en` clean (`93%` degraded)** alongside `87%` `es`, `93%` `fr`/`pt`/`zh`, and `100%` `ru`/`ja`/`tr`. *(Trade-off: `ambernet` and `voxlingua107` remain stronger on low-/mid-resource scripts like `fa` `87–93%`, `ar` `60–67%`, and `ta` `100%`.)*
2. **Best telephony robustness & predictable latency:** `whisper-tiny-lid-onnx` achieved the highest noisy accuracy (**`54.0%`** raw, **`ECE = 0.081`**) with flat `p95 = 160.8 ms` (vs. `ambernet`'s `1,360–1,429 ms` p95 tail spikes).
3. **Clean `"unknown"` separation:** Mean confidence for correct vs. incorrect predictions (`0.86 / 0.47` clean, `0.75 / 0.43` degraded) supports clean thresholding at `LANGUAGE_CONFIDENCE_THRESHOLD = 0.50`.

### Experiment 2: Noise-Removal Preprocessing Study (Wiener Spectral Subtraction)
To test whether lightweight noise removal could recover degraded Language ID accuracy, we implemented a pure-NumPy spectral Wiener filter (`_wiener_denoise`, `n_fft=512`, `over_sub=1.5`, `floor=0.12`, `~2 ms`) and evaluated it across all `198` `degraded` clips:

| Model | Degraded (Raw) | Degraded (Wiener Denoised) | Net Impact |
| :--- | ---: | ---: | ---: |
| **`whisper-tiny-lid-onnx`** | **54.0%** | **55.6%** | **+1.6%** |
| `ambernet-langid-onnx` | 52.0% | 37.4% | **-14.6%** |
| `voxlingua107-ecapa-onnx` | 43.4% | 28.3% | **-15.1%** |

**Key Noise-Removal Findings:**
1. **Spectral artifacts hurt CNN/TDNN models (`-15%`):** Classical spectral subtraction introduces minor "musical noise" / spectral envelope distortion that pushes `ambernet` and `voxlingua107` filterbanks out of their clean YouTube training manifold.
2. **Whisper-tiny benefits (`+1.6%`):** Pretrained on 680k hours of noisy web speech, Whisper-tiny handles Wiener filtering gracefully and improves on degraded speech. Consequently, `app/inference.py` applies `_wiener_denoise()` **conditionally only when `audio_quality == "degraded"` and only to the Language ID branch** (leaving CAM++ gender and AlphaAvatar age on raw waveforms).
3. **Physical ceiling of 8 kHz telephony:** No time/spectral denoiser can reconstruct phonetic cues above **3,400 Hz** (such as `/s/`, `/f/`, `/ʃ/` fricatives) that were stripped by the telephone passband—explaining why degraded accuracy remains ~22% below wideband clean audio.

---

## 6. Audio Ingestion, Quality Calibration & Privacy

### Signal Quality Calibration (`app/audio.py`)
`assess_quality()` evaluates duration (`>= 0.8s`), active speech duration (`>= 0.4s`), RMS (`>= 0.003`), clipping (`<= 5%`), and estimated SNR (`p90 / p15` frame RMS in dB). After measuring clean (`[20.8, 27.7, 37.1] dB` p10/p50/p90) vs. degraded (`[15.9, 16.8, 17.7] dB`) distributions, setting the `degraded` SNR threshold to `18.5 dB` achieved:
- **Clean split (`n=240`):** `230` `good` (**95.8%**), `10` `degraded` (`0` `insufficient`)
- **Degraded split (`n=240`):** `239` `degraded` (**99.6%**), `1` `good` (`0` `insufficient`)

### Privacy Architecture (`app/main.py`, `app/audio.py`)
- Requests read bytes strictly in memory (`raw = await audio.read()`), decode via `io.BytesIO` (PCM WAV) or `ffmpeg` stdin/stdout pipes (`pipe:0` → `pipe:1`), and explicitly `del raw` in `finally`.
- Zero temporary audio files are written to disk; logs contain only `contact_id`, `audio_quality`, predictions, confidences, and `processing_ms`.

---

## 7. Verification & Runtime Performance Summary

| Check | Scope | Result |
| :--- | :--- | :--- |
| **Local unit & API suite (`pytest -v`)** | Decoding, quality flags, DSP baselines, MP3 compression, confidence gating across all 3 attributes, real Speech Accent Archive & CommonLanguage clips, and `WS /ws/analyze` progressive streaming | **16 / 16 passed** |
| **3-model CPU latency profiling** | Full-clock i7-14700HX (`threads=4`, 5s audio, sequential ORT) vs. power-throttled battery (`~2.1s`); parallel ORT avoided due to OpenMP thread contention (`1.76s`) | **`372–397 ms` total** (`58 ms` gender + `159 ms` age + `154 ms` lang) |
| **Docker image build (`docker compose build`)** | `python:3.12-slim` + `ffmpeg` + `onnxruntime` + pre-cached ONNX weights (`~445 MB` total across all 3 models) | **Succeeded** |

---

## 8. Known Limitations & Future Improvements

1. **Non-commercial license on the age model:** `AswanthCManoj/campplus-gender-classifier` (`Apache-2.0`) and `whisper-tiny-lid-onnx` (`MIT`) are commercially permissive, whereas `AlphaAvatar/persona-speaker-attribute-onnx` inherits `CC-BY-NC-SA-4.0` from `audEERING`. For commercial deployment, set `ENABLE_AGE_MODEL=0` or export `Cis-Labs/wav2vec2-large-robust-24-age-gender` (`Apache-2.0`) to 6-layer ONNX.
2. **CPU power-plan & OpenMP sensitivity:** Running all 3 ONNX sessions concurrently via Python threads caused OpenMP thread oversubscription (`1.76s` vs `372 ms` sequential), and laptop battery throttling slowed CPU inference ~5× linearly. Production deployments should pin CPU frequency/governor and use `ORT_*_THREADS=4` sequentially (or disable optional models via `ENABLE_AGE_MODEL` / `ENABLE_LANGUAGE_MODEL`).
3. **Low-resource languages & telephony cutoff:** `whisper-tiny-lid-onnx` excels on major call-center languages (`en`, `es`, `fr`, `pt`, `ru`, `tr`, `zh`) while underperforming on `fa`/`ar`/`ta`; a future dual-head Whisper + ECAPA fusion could improve low-resource recall.
