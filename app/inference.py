"""Speaker gender, age-bracket, and spoken language inference (ONNX Runtime CPU).

- Gender (`male` | `female` | `unknown`): WeSpeaker CAM++
  (`AswanthCManoj/campplus-gender-classifier`, ~29.7 MB ONNX, ~53 ms CPU).
- Age bracket (`18-30` | `31-45` | `46-60` | `60+` | `unknown`): 6-layer
  Wav2Vec2-Large-Robust (`AlphaAvatar/persona-speaker-attribute-onnx`,
  ~347 MB FP32 ONNX) on the highest-energy 3.0s speech slice (~145 ms CPU),
  with `-1.8 yr` bias correction and Gaussian CDF bracket confidence gating.
- Language (`en` | `es` | `fr` | ... | `unknown`): Whisper-Tiny LID ONNX
  (`kawshikbuet17/realtime-language-detection-onnx`, ~69.1 MB FP32 ONNX,
  ~146 ms CPU), with lightweight Wiener denoising when `audio_quality == 'degraded'`.
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

from app.models import Attribute

logger = logging.getLogger(__name__)

DEFAULT_GENDER_REPO = "AswanthCManoj/campplus-gender-classifier"
DEFAULT_AGE_REPO = "AlphaAvatar/persona-speaker-attribute-onnx"
DEFAULT_LANG_REPO = "kawshikbuet17/realtime-language-detection-onnx"

DEFAULT_GENDER_THRESHOLD = float(os.getenv("GENDER_CONFIDENCE_THRESHOLD", "0.65"))
DEFAULT_AGE_THRESHOLD = float(os.getenv("AGE_CONFIDENCE_THRESHOLD", "0.38"))
DEFAULT_LANG_THRESHOLD = float(os.getenv("LANGUAGE_CONFIDENCE_THRESHOLD", "0.50"))

AGE_WINDOW_SECONDS = 3.0
AGE_BIAS_CORRECTION_YEARS = -1.8

AGE_BRACKETS: tuple[tuple[str, float, float], ...] = (
    ("18-30", 0.0, 30.5),
    ("31-45", 30.5, 45.5),
    ("46-60", 45.5, 60.5),
    ("60+", 60.5, 110.0),
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _select_active_window(wave: np.ndarray, sr: int, max_seconds: float) -> np.ndarray:
    """Pick the highest-RMS contiguous speech window up to `max_seconds`."""
    max_len = int(max_seconds * sr)
    if len(wave) <= max_len or max_len <= 0:
        return wave
    hop = max(1, int(0.1 * sr))
    n_hops = 1 + (len(wave) - max_len) // hop
    if n_hops <= 1:
        return wave[:max_len]

    best_idx = 0
    best_energy = -1.0
    for i in range(n_hops):
        start = i * hop
        seg = wave[start : start + max_len]
        energy = float(np.dot(seg, seg))
        if energy > best_energy:
            best_energy = energy
            best_idx = start
    return wave[best_idx : best_idx + max_len]


def _wiener_denoise(
    w: np.ndarray,
    n_fft: int = 512,
    hop: int = 160,
    over_sub: float = 1.5,
    floor: float = 0.12,
) -> np.ndarray:
    """Fast pure-NumPy spectral Wiener filter (~2 ms) for noisy Whisper LID inputs."""
    if len(w) < n_fft:
        return w
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(w, n_fft)[::hop].astype(np.float32)
    spec = np.fft.rfft(frames * win, axis=1)
    mag = np.abs(spec)
    noise_mag = np.percentile(mag, 15, axis=0, keepdims=True)
    gain = np.maximum(floor, 1.0 - over_sub * (noise_mag / (mag + 1e-8)))
    clean_frames = np.fft.irfft(spec * gain, n=n_fft, axis=1).astype(np.float32)

    out = np.zeros(len(w), dtype=np.float32)
    norm = np.zeros(len(w), dtype=np.float32)
    for i, cf in enumerate(clean_frames):
        s = i * hop
        out[s : s + n_fft] += cf * win
        norm[s : s + n_fft] += win * win
    return (out / np.maximum(norm, 1e-6)).astype(np.float32)


class Predictor:
    """Load ONNX models once at startup and reuse across requests."""

    def __init__(
        self,
        gender_repo_id: str = DEFAULT_GENDER_REPO,
        age_repo_id: str = DEFAULT_AGE_REPO,
        lang_repo_id: str = DEFAULT_LANG_REPO,
        cache_dir: str | None = None,
        confidence_threshold: float = DEFAULT_GENDER_THRESHOLD,
        age_confidence_threshold: float = DEFAULT_AGE_THRESHOLD,
        language_confidence_threshold: float = DEFAULT_LANG_THRESHOLD,
        gender_threads: int = int(os.getenv("ORT_GENDER_THREADS", "4")),
        age_threads: int = int(os.getenv("ORT_AGE_THREADS", "4")),
        lang_threads: int = int(os.getenv("ORT_LANG_THREADS", "4")),
        enable_age: bool = os.getenv("ENABLE_AGE_MODEL", "1") != "0",
        enable_language: bool = os.getenv("ENABLE_LANGUAGE_MODEL", "1") != "0",
    ) -> None:
        self.gender_repo_id = gender_repo_id
        self.age_repo_id = age_repo_id
        self.lang_repo_id = lang_repo_id
        self.confidence_threshold = confidence_threshold
        self.age_confidence_threshold = age_confidence_threshold
        self.language_confidence_threshold = language_confidence_threshold
        self.enable_age = enable_age
        self.enable_language = enable_language

        resolved_cache = cache_dir or os.getenv("MODEL_CACHE_DIR") or None
        self._init_gender_model(resolved_cache, gender_threads)

        self._age_session: ort.InferenceSession | None = None
        if self.enable_age:
            self._init_age_model(resolved_cache, age_threads)

        self._lang_session: ort.InferenceSession | None = None
        if self.enable_language:
            self._init_lang_model(resolved_cache, lang_threads)

        self._warmup()

    def _warmup(self) -> None:
        """Warm up ONNX Runtime memory arenas once at startup."""
        try:
            dummy = np.sin(2.0 * np.pi * 150.0 * np.arange(self._sr * 3, dtype=np.float32) / self._sr) * 0.1
            self.predict(dummy.astype(np.float32), self._sr, quality="good")
        except Exception as exc:
            logger.debug("Warmup skipped: %s", exc)

    def _init_gender_model(self, cache_dir: str | None, threads: int) -> None:
        cfg_path = hf_hub_download(
            repo_id=self.gender_repo_id,
            filename="config.json",
            cache_dir=cache_dir,
        )
        model_path = hf_hub_download(
            repo_id=self.gender_repo_id,
            filename="gender_classifier.onnx",
            cache_dir=cache_dir,
        )

        self.cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        fe = self.cfg["frontend"]
        self._sr = int(self.cfg["sample_rate"])
        self._win = int(fe["frame_length"])
        self._hop = int(fe["frame_shift"])
        self._nfft = int(fe["n_fft"])
        self._temperature = float(self.cfg.get("temperature", 1.0))
        self._trim_floor_db = float(self.cfg.get("trim_floor_db", 30.0))
        self._min_speech_s = float(self.cfg.get("min_speech_s", 0.3))

        self._hamming = np.hamming(self._win).astype(np.float32)
        self._banks = self._mel_banks(int(fe["num_mel_bins"]), float(fe["low_freq"]))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            model_path,
            opts,
            providers=["CPUExecutionProvider"],
        )
        logger.info("Loaded gender model %s (%s)", self.gender_repo_id, Path(model_path).name)

    def _init_age_model(self, cache_dir: str | None, threads: int) -> None:
        model_path = hf_hub_download(
            repo_id=self.age_repo_id,
            filename="model.onnx",
            cache_dir=cache_dir,
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        self._age_session = ort.InferenceSession(
            model_path,
            opts,
            providers=["CPUExecutionProvider"],
        )
        self._age_input_name = self._age_session.get_inputs()[0].name
        self._age_output_names = [o.name for o in self._age_session.get_outputs()]
        logger.info("Loaded age model %s (%s)", self.age_repo_id, Path(model_path).name)

    def _init_lang_model(self, cache_dir: str | None, threads: int) -> None:
        model_path = hf_hub_download(
            repo_id=self.lang_repo_id,
            filename="whisper-tiny-language-id/model.onnx",
            cache_dir=cache_dir,
        )
        labels_path = hf_hub_download(
            repo_id=self.lang_repo_id,
            filename="whisper-tiny-language-id/labels.json",
            cache_dir=cache_dir,
        )
        raw_labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        self._lang_codes = [str(item["code"]).strip().lower() for item in raw_labels]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        self._lang_session = ort.InferenceSession(
            model_path,
            opts,
            providers=["CPUExecutionProvider"],
        )
        self._lang_input_name = self._lang_session.get_inputs()[0].name
        logger.info("Loaded language model %s (whisper-tiny-language-id)", self.lang_repo_id)

    def _mel_banks(self, n_mels: int, low_freq: float) -> np.ndarray:
        mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
        lo, hi = mel(low_freq), mel(self._sr / 2)
        delta = (hi - lo) / (n_mels + 1)
        left = lo + np.arange(n_mels)[:, None] * delta
        center, right = left + delta, left + 2 * delta
        m = mel(np.arange(self._nfft // 2) * self._sr / self._nfft)[None]
        banks = np.maximum(
            0.0,
            np.minimum((m - left) / (center - left), (right - m) / (right - center)),
        )
        return np.pad(banks, ((0, 0), (0, 1))).astype(np.float32)

    def _trim(self, pcm16: np.ndarray) -> np.ndarray:
        n = len(pcm16) // self._hop
        if n == 0:
            return pcm16[:0]
        rms = np.sqrt(
            (pcm16[: n * self._hop].astype(np.float32).reshape(n, self._hop) ** 2).mean(1)
        )
        thresh = max(float(rms.max()) * 10 ** (-self._trim_floor_db / 20.0), 100.0)
        on = np.flatnonzero(rms > thresh)
        if len(on) == 0:
            return pcm16[:0]
        return pcm16[on[0] * self._hop : (on[-1] + 1) * self._hop]

    def _fbank(self, pcm16: np.ndarray) -> np.ndarray:
        x = pcm16.astype(np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(x, self._win)[:: self._hop].astype(
            np.float32
        )
        frames = frames - frames.mean(1, keepdims=True)
        frames = frames - 0.97 * np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
        power = np.abs(np.fft.rfft(frames * self._hamming, n=self._nfft)) ** 2
        feats = np.log(
            np.maximum(power.astype(np.float32) @ self._banks.T, np.finfo(np.float32).eps)
        )
        return (feats - feats.mean(0)).astype(np.float32)

    def _normalize_rate(self, wave: np.ndarray, sr: int) -> np.ndarray | None:
        if wave.size == 0 or sr <= 0:
            return None
        w = np.asarray(wave, dtype=np.float32)
        if sr != self._sr:
            new_len = max(1, int(round(len(w) * self._sr / sr)))
            w = np.interp(
                np.linspace(0.0, 1.0, new_len, endpoint=False),
                np.linspace(0.0, 1.0, len(w), endpoint=False),
                w,
            ).astype(np.float32)
        return w

    def _predict_gender_prob(self, w: np.ndarray) -> float | None:
        pcm16 = np.clip(w * 32767.0, -32768, 32767).astype(np.int16)
        trimmed = self._trim(pcm16)
        if len(trimmed) < int(self._min_speech_s * self._sr):
            if float(np.sqrt(np.mean(w * w))) < 0.005:
                return None
            trimmed = pcm16
        if len(trimmed) < self._win:
            return None

        feats = self._fbank(trimmed)
        logit = float(self._session.run(None, {"feats": feats[None]})[0][0])
        return 1.0 / (1.0 + float(np.exp(-logit / self._temperature)))

    def _predict_age_years(self, w: np.ndarray) -> float | None:
        if self._age_session is None or len(w) < int(0.8 * self._sr):
            return None
        if float(np.sqrt(np.mean(w * w))) < 0.005:
            return None

        window = _select_active_window(w, self._sr, AGE_WINDOW_SECONDS)
        std = float(np.std(window))
        if std < 1e-5:
            return None
        norm = ((window - float(np.mean(window))) / std).astype(np.float32)
        outs = self._age_session.run(None, {self._age_input_name: norm[None, :]})
        out_map = dict(zip(self._age_output_names, outs))
        age_tensor = out_map.get("logits_age", out_map.get("age", outs[0]))
        raw_age = float(age_tensor[0][0]) * 100.0
        return max(18.0, min(95.0, raw_age + AGE_BIAS_CORRECTION_YEARS))

    def _age_to_attribute(self, age_years: float | None, quality: str) -> Attribute:
        if age_years is None:
            return Attribute(prediction="unknown", confidence=0.0)

        sigma = 14.0 if quality == "degraded" else 10.0
        probs: dict[str, float] = {}
        for label, lo, hi in AGE_BRACKETS:
            p = _norm_cdf((hi - age_years) / sigma) - _norm_cdf((lo - age_years) / sigma)
            probs[label] = p

        total = sum(probs.values()) or 1.0
        best_label, best_prob = max(probs.items(), key=lambda kv: kv[1])
        conf = best_prob / total

        if conf < self.age_confidence_threshold:
            return Attribute(prediction="unknown", confidence=round(conf, 4))
        return Attribute(prediction=best_label, confidence=round(conf, 4))

    def _predict_language(self, w: np.ndarray, quality: str) -> Attribute:
        if self._lang_session is None or len(w) < int(0.8 * self._sr):
            return Attribute(prediction="unknown", confidence=0.0)
        if float(np.sqrt(np.mean(w * w))) < 0.005:
            return Attribute(prediction="unknown", confidence=0.0)

        # Whisper pads up to 30s internally; cap at 10s active window for speed
        lang_wave = _select_active_window(w, self._sr, 10.0)
        if quality == "degraded":
            lang_wave = _wiener_denoise(lang_wave)

        logits = self._lang_session.run(None, {self._lang_input_name: lang_wave[None, :]})[0][0]
        exps = np.exp(logits - np.max(logits))
        probs = exps / np.sum(exps)
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        code = self._lang_codes[idx]

        if conf < self.language_confidence_threshold:
            return Attribute(prediction="unknown", confidence=round(conf, 4))
        return Attribute(prediction=code, confidence=round(conf, 4))

    def _run_gender(self, w: np.ndarray) -> Attribute:
        p_female = self._predict_gender_prob(w)
        if p_female is None:
            return Attribute(prediction="unknown", confidence=0.0)
        label = "female" if p_female >= 0.5 else "male"
        conf = p_female if p_female >= 0.5 else 1.0 - p_female
        if conf < self.confidence_threshold:
            return Attribute(prediction="unknown", confidence=round(conf, 4))
        return Attribute(prediction=label, confidence=round(conf, 4))

    def predict(self, wave: np.ndarray, sr: int, quality: str = "good") -> dict[str, Attribute]:
        """Return gender, age_bracket, and language predictions sequentially."""
        w = self._normalize_rate(wave, sr)
        if w is None:
            return {
                "gender": Attribute(),
                "age_bracket": Attribute(),
                "language": Attribute(),
            }

        gender_attr = self._run_gender(w)
        age_attr = self._age_to_attribute(self._predict_age_years(w), quality=quality)
        lang_attr = self._predict_language(w, quality=quality)

        return {
            "gender": gender_attr,
            "age_bracket": age_attr,
            "language": lang_attr,
        }
