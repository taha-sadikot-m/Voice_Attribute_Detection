"""Classic DSP acoustic baseline for speaker age-bracket estimation.

Uses zero-dependency NumPy speech-science proxies linked to vocal aging
(F0 perturbation/jitter, normalized autocorrelation HNR, spectral tilt,
and syllable-rate envelope modulation).
"""
from __future__ import annotations

import math

import numpy as np

from app.models import Attribute

AGE_BRACKETS: tuple[tuple[str, float, float], ...] = (
    ("18-30", 0.0, 30.5),
    ("31-45", 30.5, 45.5),
    ("46-60", 45.5, 60.5),
    ("60+", 60.5, 110.0),
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def predict_age_dsp(wave_arr: np.ndarray, sr: int = 16000) -> tuple[Attribute, float]:
    """Estimate speaker age (years) and 4-class age_bracket from acoustic proxies."""
    if sr <= 0 or wave_arr.size < int(0.8 * sr):
        return Attribute(prediction="unknown", confidence=0.0), 0.0

    x = np.asarray(wave_arr, dtype=np.float32)
    x = x - float(np.mean(x))

    frame_len = int(0.032 * sr)
    hop = int(0.010 * sr)
    if len(x) < frame_len:
        return Attribute(prediction="unknown", confidence=0.0), 0.0

    n_frames = 1 + (len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = x[idx]
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    energy_thresh = max(0.006, 0.18 * float(np.percentile(frame_rms, 90)))

    lag_min = max(1, sr // 310)
    lag_max = min(frame_len - 2, sr // 65)
    window = np.hanning(frame_len).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
    low_band = (freqs >= 80.0) & (freqs <= 800.0)
    high_band = (freqs > 800.0) & (freqs <= 3500.0)

    f0_list: list[float] = []
    hnr_peaks: list[float] = []
    tilts: list[float] = []

    for i in range(n_frames):
        if frame_rms[i] < energy_thresh:
            continue
        frame = frames[i] - float(np.mean(frames[i]))
        win_frame = frame * window
        nfft = 1 << (2 * frame_len - 1).bit_length()
        spec = np.fft.rfft(win_frame, n=nfft)
        acf = np.fft.irfft(spec * np.conj(spec), n=nfft)[:frame_len]
        if acf[0] <= 1e-9:
            continue
        nacf = acf / acf[0]
        search = nacf[lag_min : lag_max + 1]
        if search.size == 0:
            continue
        rel = int(np.argmax(search))
        peak = float(search[rel])
        if peak < 0.40:
            continue

        lag = lag_min + rel
        if lag * 2 <= lag_max and float(nacf[lag * 2]) >= 0.85 * peak:
            lag *= 2
        f0_list.append(float(sr / lag))
        hnr_peaks.append(peak)

        pwr = np.abs(np.fft.rfft(win_frame)) ** 2
        e_lo = float(np.sum(pwr[low_band])) + 1e-9
        e_hi = float(np.sum(pwr[high_band])) + 1e-9
        tilts.append(10.0 * math.log10(e_lo / e_hi))

    if len(f0_list) < 6:
        return Attribute(prediction="unknown", confidence=0.0), 0.0

    f0_arr = np.asarray(f0_list, dtype=np.float32)
    # Local cycle-to-cycle F0 jitter proxy (ignore large octave jumps > 25%)
    diffs = np.abs(np.diff(f0_arr)) / np.maximum(f0_arr[:-1], 1.0)
    valid_diffs = diffs[diffs < 0.25]
    jitter = float(np.median(valid_diffs)) if valid_diffs.size > 0 else 0.03

    med_hnr = float(np.median(hnr_peaks))
    med_tilt = float(np.median(tilts))

    # Envelope modulation rate (syllable-rate proxy) at 100 Hz frame rate
    env = frame_rms - float(np.mean(frame_rms))
    env_spec = np.abs(np.fft.rfft(env))
    env_freqs = np.fft.rfftfreq(len(env), d=0.01)
    mod_band = (env_freqs >= 1.5) & (env_freqs <= 8.0)
    if np.any(mod_band):
        mod_pwr = env_spec[mod_band] ** 2
        syl_rate = float(np.sum(env_freqs[mod_band] * mod_pwr) / (np.sum(mod_pwr) + 1e-9))
    else:
        syl_rate = 4.0

    # Heuristic linear scoring from acoustic aging norms:
    # higher jitter, lower HNR peak, slower syllable rate -> older speaker
    z_jitter = (jitter - 0.022) / 0.015
    z_hnr = -(med_hnr - 0.72) / 0.12
    z_rate = -(syl_rate - 4.2) / 0.9
    z_tilt = (med_tilt - 6.0) / 5.0

    est_age = 38.0 + 4.5 * z_jitter + 4.0 * z_hnr + 3.5 * z_rate + 2.0 * z_tilt
    est_age = max(18.0, min(80.0, est_age))

    sigma = 16.0
    probs = {
        label: _norm_cdf((hi - est_age) / sigma) - _norm_cdf((lo - est_age) / sigma)
        for label, lo, hi in AGE_BRACKETS
    }
    total = sum(probs.values()) or 1.0
    best_label, best_p = max(probs.items(), key=lambda kv: kv[1])
    return Attribute(prediction=best_label, confidence=round(best_p / total, 4)), est_age
