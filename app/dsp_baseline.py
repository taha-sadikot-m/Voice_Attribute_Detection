"""Classic DSP acoustic baseline for speaker gender estimation.

Based on speech-science literature (F0 distributions across adult ages + vocal
tract / formant spectral proxies) implemented purely with NumPy so it runs in
~5-15 ms on CPU with zero ML dependencies.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.models import Attribute


@dataclass(frozen=True)
class AcousticFeatures:
    voiced_frames: int
    f0_median_hz: float
    f0_iqr_hz: float
    spectral_centroid_hz: float
    formant_ratio_db: float  # log-ratio E(300-900 Hz) / E(900-2800 Hz)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def extract_acoustic_features(wave_arr: np.ndarray, sr: int = 16000) -> AcousticFeatures:
    """Extract voiced F0 and vocal-tract spectral proxies from a mono waveform."""
    if sr <= 0 or wave_arr.size < int(0.05 * sr):
        return AcousticFeatures(0, 0.0, 0.0, 0.0, 0.0)

    x = np.asarray(wave_arr, dtype=np.float32)
    x = x - float(np.mean(x))

    frame_len = int(0.032 * sr)  # 32 ms
    hop = int(0.010 * sr)        # 10 ms
    if len(x) < frame_len:
        return AcousticFeatures(0, 0.0, 0.0, 0.0, 0.0)

    n_frames = 1 + (len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = x[idx]

    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    energy_thresh = max(0.006, 0.15 * float(np.percentile(frame_rms, 90)))

    lag_min = max(1, sr // 310)  # ~310 Hz upper F0 bound
    lag_max = min(frame_len - 2, sr // 65)  # ~65 Hz lower F0 bound

    window = np.hanning(frame_len).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
    speech_band = (freqs >= 80.0) & (freqs <= 4000.0)
    low_formant_band = (freqs >= 300.0) & (freqs <= 900.0)
    high_formant_band = (freqs > 900.0) & (freqs <= 2800.0)

    f0_list: list[float] = []
    centroids: list[float] = []
    formant_ratios: list[float] = []

    for i in range(n_frames):
        if frame_rms[i] < energy_thresh:
            continue

        frame = frames[i] - float(np.mean(frames[i]))
        win_frame = frame * window

        # Normalized autocorrelation via FFT for speed
        nfft = 1 << (2 * frame_len - 1).bit_length()
        spec_full = np.fft.rfft(win_frame, n=nfft)
        acf = np.fft.irfft(spec_full * np.conj(spec_full), n=nfft)[:frame_len]
        if acf[0] <= 1e-9:
            continue
        nacf = acf / acf[0]

        search = nacf[lag_min : lag_max + 1]
        if search.size == 0:
            continue
        rel_idx = int(np.argmax(search))
        peak_val = float(search[rel_idx])
        if peak_val < 0.45:
            continue

        best_lag = lag_min + rel_idx
        # Octave-halving check: prefer fundamental if 2*lag is also strongly periodic
        double_lag = best_lag * 2
        if double_lag <= lag_max and float(nacf[double_lag]) >= 0.85 * peak_val:
            best_lag = double_lag

        f0 = float(sr / best_lag)
        f0_list.append(f0)

        mag = np.abs(np.fft.rfft(win_frame)) + 1e-9
        power = mag * mag
        speech_pwr = power[speech_band]
        total_speech_pwr = float(np.sum(speech_pwr)) + 1e-9
        centroid = float(np.sum(freqs[speech_band] * speech_pwr) / total_speech_pwr)
        centroids.append(centroid)

        e_low = float(np.sum(power[low_formant_band])) + 1e-9
        e_high = float(np.sum(power[high_formant_band])) + 1e-9
        formant_ratios.append(10.0 * math.log10(e_low / e_high))

    if not f0_list:
        return AcousticFeatures(0, 0.0, 0.0, 0.0, 0.0)

    f0_arr = np.asarray(f0_list, dtype=np.float32)
    return AcousticFeatures(
        voiced_frames=len(f0_list),
        f0_median_hz=float(np.median(f0_arr)),
        f0_iqr_hz=float(np.percentile(f0_arr, 75) - np.percentile(f0_arr, 25)),
        spectral_centroid_hz=float(np.median(centroids)),
        formant_ratio_db=float(np.median(formant_ratios)),
    )


def predict_gender_dsp(wave_arr: np.ndarray, sr: int = 16000) -> tuple[Attribute, AcousticFeatures]:
    """Predict gender using age-aware F0 + formant/spectral-centroid cues."""
    feats = extract_acoustic_features(wave_arr, sr)
    if feats.voiced_frames < 5 or feats.f0_median_hz <= 0.0:
        return Attribute(prediction="unknown", confidence=0.0), feats

    # Log-F0 score centered between typical male (~122 Hz) and female (~205 Hz)
    # Age shifts push older males up (~145-160 Hz) and older females down (~150-185 Hz),
    # so we combine F0 with spectral proxies that track vocal-tract length.
    log_f0 = math.log(feats.f0_median_hz)
    midpoint_log_f0 = 0.5 * (math.log(122.0) + math.log(205.0))  # ~158 Hz
    f0_z = (log_f0 - midpoint_log_f0) / 0.22

    # Higher spectral centroid & lower low/mid formant ratio favor female vocal tract.
    # Clamp auxiliary spectral z-scores so muffled mics or tonal inputs don't swamp F0.
    centroid_z = max(-2.0, min(2.0, (feats.spectral_centroid_hz - 1250.0) / 350.0))
    formant_z = max(-2.0, min(2.0, -(feats.formant_ratio_db - 2.0) / 4.5))

    logit = 1.85 * f0_z + 0.45 * centroid_z + 0.35 * formant_z
    p_female = _sigmoid(logit)

    if p_female >= 0.5:
        pred = "female"
        conf = p_female
    else:
        pred = "male"
        conf = 1.0 - p_female

    if conf < 0.56:
        return Attribute(prediction="unknown", confidence=round(conf, 4)), feats

    return Attribute(prediction=pred, confidence=round(conf, 4)), feats
