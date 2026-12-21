"""Unit tests for in-memory audio decoding, quality assessment, and DSP baseline."""
from __future__ import annotations

import io
import wave

import numpy as np
from fastapi.testclient import TestClient

from app.audio import AudioDecodeError, assess_quality, load_audio
from app.dsp_baseline import predict_gender_dsp
from app.main import app

client = TestClient(app)


def _make_harmonic_wav_bytes(
    f0_hz: float,
    duration_s: float = 3.0,
    sr: int = 16000,
    amplitude: float = 0.25,
    noise_std: float = 0.0,
) -> bytes:
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    sig = (
        0.55 * np.sin(2 * np.pi * f0_hz * t)
        + 0.30 * np.sin(2 * np.pi * 2 * f0_hz * t)
        + 0.15 * np.sin(2 * np.pi * 3 * f0_hz * t)
    )
    sig = sig * amplitude
    if noise_std > 0:
        rng = np.random.default_rng(0)
        sig = sig + rng.normal(0.0, noise_std, size=len(sig)).astype(np.float32)
    # Add short pause at start/end so SNR percentile check reflects speech vs silence
    silence = np.zeros(int(0.4 * sr), dtype=np.float32)
    if noise_std > 0:
        silence = np.random.default_rng(1).normal(0.0, noise_std, size=len(silence)).astype(np.float32)
    full = np.clip(np.concatenate([silence, sig, silence]), -0.99, 0.99)
    pcm = (full * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_load_audio_wav_and_resample():
    wav_44k = _make_harmonic_wav_bytes(120.0, duration_s=2.0, sr=44100)
    wave_arr, sr = load_audio(wav_44k, target_sr=16000)
    assert sr == 16000
    assert wave_arr.dtype == np.float32
    assert 2.5 < len(wave_arr) / sr < 3.0


def test_load_audio_rejects_corrupt_bytes():
    try:
        load_audio(b"not-valid-audio-bytes")
    except AudioDecodeError:
        return
    raise AssertionError("Expected AudioDecodeError for invalid bytes")


def test_assess_quality_flags_good_degraded_insufficient():
    clean_wav = _make_harmonic_wav_bytes(120.0, duration_s=2.5, sr=16000, amplitude=0.3, noise_std=0.001)
    w_clean, sr = load_audio(clean_wav)
    assert assess_quality(w_clean, sr) == "good"

    noisy_wav = _make_harmonic_wav_bytes(120.0, duration_s=2.5, sr=16000, amplitude=0.2, noise_std=0.04)
    w_noisy, sr = load_audio(noisy_wav)
    assert assess_quality(w_noisy, sr) in {"degraded", "insufficient"}

    silence = np.zeros(16000 * 2, dtype=np.float32)
    assert assess_quality(silence, 16000) == "insufficient"

    too_short = np.ones(int(0.3 * 16000), dtype=np.float32) * 0.2
    assert assess_quality(too_short, 16000) == "insufficient"


def test_dsp_baseline_separates_male_and_female_pitches():
    w_male, sr = load_audio(_make_harmonic_wav_bytes(115.0, duration_s=2.5, sr=16000))
    attr_m, feats_m = predict_gender_dsp(w_male, sr)
    assert attr_m.prediction == "male"
    assert attr_m.confidence > 0.6
    assert 105.0 <= feats_m.f0_median_hz <= 125.0

    w_female, sr = load_audio(_make_harmonic_wav_bytes(220.0, duration_s=2.5, sr=16000))
    attr_f, feats_f = predict_gender_dsp(w_female, sr)
    assert attr_f.prediction == "female"
    assert attr_f.confidence > 0.6
    assert 205.0 <= feats_f.f0_median_hz <= 235.0


def test_analyze_handles_bad_upload_gracefully():
    res = client.post("/analyze", files={"audio": ("bad.wav", b"corrupt-payload", "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "insufficient"
    assert body["gender"]["prediction"] == "unknown"
    assert body["age_bracket"]["prediction"] == "unknown"
    assert body["language"]["prediction"] == "unknown"
