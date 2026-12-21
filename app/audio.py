"""Audio loading / decoding helpers and signal quality assessment.

Decodes uploaded audio (WAV, MP3, WebM/Opus, OGG, FLAC, M4A, etc.) strictly in
memory—never persisting uploaded bytes to disk—to a mono float32 waveform at
16 kHz, and evaluates duration, energy, clipping, and SNR.
"""
from __future__ import annotations

import io
import logging
import subprocess
import wave
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

TARGET_SR = 16000
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB safety guard


class AudioDecodeError(ValueError):
    """Raised when uploaded bytes cannot be decoded into a valid audio waveform."""


@dataclass(frozen=True)
class SignalMetrics:
    duration_s: float
    active_duration_s: float
    active_ratio: float
    rms: float
    peak: float
    clipping_ratio: float
    snr_db: float


def _resample_linear(wave_arr: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(wave_arr) == 0:
        return wave_arr.astype(np.float32, copy=False)
    new_len = max(1, int(round(len(wave_arr) * target_sr / orig_sr)))
    x_old = np.linspace(0.0, 1.0, num=len(wave_arr), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(x_new, x_old, wave_arr).astype(np.float32)


def _decode_pcm_wav_fast(raw: bytes, target_sr: int) -> tuple[np.ndarray, int] | None:
    """Fast in-memory decode for standard uncompressed PCM WAV files."""
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return None
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            if wf.getcomptype() != "NONE":
                return None
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            orig_sr = wf.getframerate()
            n_frames = wf.getnframes()
            if n_channels <= 0 or orig_sr <= 0 or n_frames <= 0:
                return None
            frames = wf.readframes(n_frames)
    except (wave.Error, EOFError):
        return None

    if sampwidth == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        return None

    if n_channels > 1:
        usable = (len(data) // n_channels) * n_channels
        data = data[:usable].reshape(-1, n_channels).mean(axis=1, dtype=np.float32)

    if orig_sr != target_sr:
        # Use ffmpeg for high-quality anti-aliased downsampling when sample rates differ
        return None

    return np.clip(data, -1.0, 1.0).astype(np.float32, copy=False), target_sr


def _decode_via_ffmpeg(raw: bytes, target_sr: int) -> tuple[np.ndarray, int]:
    """Decode compressed/container audio formats in memory via ffmpeg pipes."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=raw,
            capture_output=True,
            timeout=15,
        )
    except FileNotFoundError as exc:
        raise AudioDecodeError("ffmpeg binary not found in environment") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("audio decoding timed out") from exc

    if proc.returncode != 0 or not proc.stdout:
        err_msg = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise AudioDecodeError(f"ffmpeg failed to decode audio: {err_msg or 'empty output'}")

    usable_bytes = (len(proc.stdout) // 4) * 4
    if usable_bytes == 0:
        raise AudioDecodeError("decoded audio contained zero samples")

    wave_arr = np.frombuffer(proc.stdout[:usable_bytes], dtype="<f4").copy()
    wave_arr = np.nan_to_num(wave_arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(wave_arr, -1.0, 1.0).astype(np.float32, copy=False), target_sr


def load_audio(raw: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Decode raw bytes to a mono float32 waveform at `target_sr` without disk I/O."""
    if not raw:
        raise AudioDecodeError("empty audio payload")
    if len(raw) > MAX_AUDIO_BYTES:
        raise AudioDecodeError(f"audio payload exceeds max size ({len(raw)} bytes)")

    fast = _decode_pcm_wav_fast(raw, target_sr)
    if fast is not None:
        return fast

    return _decode_via_ffmpeg(raw, target_sr)


def analyze_signal_metrics(wave_arr: np.ndarray, sr: int) -> SignalMetrics:
    """Compute duration, RMS, clipping, active speech ratio, and estimated SNR."""
    if sr <= 0 or wave_arr.size == 0:
        return SignalMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    x = np.asarray(wave_arr, dtype=np.float32)
    x = x - float(np.mean(x))  # remove DC offset
    duration_s = float(len(x) / sr)
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    clipping_ratio = float(np.mean(np.abs(x) >= 0.99))

    frame_len = max(1, int(0.02 * sr))  # 20 ms frames
    hop = max(1, int(0.01 * sr))        # 10 ms hop
    if len(x) < frame_len:
        frame_rms = np.array([rms], dtype=np.float32)
    else:
        n_frames = 1 + (len(x) - frame_len) // hop
        idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * hop
        frames = x[idx]
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

    p90 = float(np.percentile(frame_rms, 90))
    p15 = float(np.percentile(frame_rms, 15))
    snr_db = float(20.0 * np.log10((p90 + 1e-7) / (p15 + 1e-7)))
    snr_db = max(0.0, min(60.0, snr_db))

    activity_thresh = max(0.005, 0.20 * p90)
    active_mask = frame_rms >= activity_thresh
    active_ratio = float(np.mean(active_mask))
    active_duration_s = active_ratio * duration_s

    return SignalMetrics(
        duration_s=duration_s,
        active_duration_s=active_duration_s,
        active_ratio=active_ratio,
        rms=rms,
        peak=peak,
        clipping_ratio=clipping_ratio,
        snr_db=snr_db,
    )


def assess_quality(wave_arr: np.ndarray, sr: int) -> str:
    """Return 'good' | 'degraded' | 'insufficient' based on acoustic signal checks."""
    m = analyze_signal_metrics(wave_arr, sr)

    if (
        m.duration_s < 0.8
        or m.rms < 0.003
        or m.active_duration_s < 0.4
        or m.active_ratio < 0.08
        or m.clipping_ratio > 0.05
        or m.snr_db < 6.0
    ):
        return "insufficient"

    if (
        m.duration_s < 1.5
        or m.rms < 0.010
        or m.active_ratio < 0.20
        or m.clipping_ratio > 0.005
        or m.snr_db < 18.5
    ):
        return "degraded"

    return "good"
