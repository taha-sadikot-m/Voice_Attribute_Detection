"""Prepare a stratified ~240-clip evaluation subset from Speech Accent Archive (HF v2).

Downloads evenly spaced Parquet shards into a temporary cache, selects a balanced
subset across gender (50/50), age brackets (18-30, 31-45, 46-60, 60+), and diverse
native languages, exports 5-second 16 kHz mono WAVs (clean + degraded phone-call
variants), and removes downloaded Parquet shards to save disk space.
"""
from __future__ import annotations

import csv
import os
import random
import subprocess
import tempfile
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "HamdanXI/speech-accent-archive-v2"
CACHE_DIR = Path("C:/Users/taha/.gemini/tmp/voice-attribute-assessment/hf_cache")
OUT_DIR = Path("eval_data")
CLEAN_DIR = OUT_DIR / "clean"
DEGRADED_DIR = OUT_DIR / "degraded"
MANIFEST_PATH = OUT_DIR / "manifest.csv"

TARGET_TOTAL = 240
SHARD_INDICES = [0, 3, 6, 9, 12, 15, 18, 20]
SEED = 42
SAMPLE_RATE = 16000
CLIP_SECONDS = 5


def map_gender(raw_sex: str | None) -> str | None:
    if not raw_sex:
        return None
    s = str(raw_sex).strip().lower()
    if s in {"male", "m"}:
        return "male"
    if s in {"female", "famale", "f"}:
        return "female"
    return None


def map_age_bracket(raw_age: float | int | None) -> str | None:
    if raw_age is None or np.isnan(raw_age):
        return None
    age = float(raw_age)
    if age < 18:
        return None
    if age <= 30:
        return "18-30"
    if age <= 45:
        return "31-45"
    if age <= 60:
        return "46-60"
    return "60+"


def save_audio_to_clean_wav(audio_cell: object, out_wav: Path) -> bool:
    """Decode HF audio struct (array+sampling_rate or bytes) into a 5s 16 kHz mono WAV."""
    if not isinstance(audio_cell, dict):
        return False

    arr = audio_cell.get("array")
    sr = audio_cell.get("sampling_rate")
    if arr is not None and sr:
        samples = np.asarray(arr, dtype=np.float32)
        if samples.ndim > 1:
            samples = np.mean(samples, axis=-1, dtype=np.float32)
        sr_int = int(sr)
        start = min(sr_int, max(0, len(samples) - sr_int * CLIP_SECONDS))
        end = start + sr_int * CLIP_SECONDS
        clip = samples[start:end]
        if len(clip) < sr_int * 2:  # require at least 2 seconds of audio
            return False

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sr_int),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ]
        res = subprocess.run(cmd, input=clip.tobytes(), capture_output=True)
        return res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size >= 16000

    audio_bytes = audio_cell.get("bytes")
    if isinstance(audio_bytes, (bytes, bytearray)):
        with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp:
            tmp.write(bytes(audio_bytes))
            tmp_path = Path(tmp.name)
        try:
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                "1",
                "-t",
                str(CLIP_SECONDS),
                "-i",
                str(tmp_path),
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            return res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size >= 16000
        finally:
            tmp_path.unlink(missing_ok=True)

    return False


def make_degraded_wav(clean_wav: Path, degraded_wav: Path, rng: np.random.Generator) -> None:
    """Simulate noisy 8 kHz telephony audio (300-3400 Hz bandlimit + 12 dB SNR noise)."""
    with wave.open(str(clean_wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    freqs = np.fft.rfftfreq(len(samples), d=1.0 / SAMPLE_RATE)
    spec = np.fft.rfft(samples)
    spec[(freqs < 300.0) | (freqs > 3400.0)] = 0.0
    bandlimited = np.fft.irfft(spec, n=len(samples)).astype(np.float32)

    sig_rms = float(np.sqrt(np.mean(bandlimited**2)) + 1e-8)
    target_snr_db = 12.0
    noise_rms = sig_rms / (10.0 ** (target_snr_db / 20.0))
    noise = rng.normal(0.0, noise_rms, size=len(bandlimited)).astype(np.float32)

    noisy = np.clip(bandlimited + noise, -0.99, 0.99)
    pcm = (noisy * 32767.0).astype(np.int16)

    with wave.open(str(degraded_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    random.seed(SEED)
    rng = np.random.default_rng(SEED)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    DEGRADED_DIR.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    all_files = sorted(
        f for f in api.list_repo_files(REPO_ID, repo_type="dataset")
        if f.startswith("data/train-") and f.endswith(".parquet")
    )
    selected_shards = [all_files[i] for i in SHARD_INDICES if i < len(all_files)]
    print(f"Found {len(all_files)} shards; sampling from {len(selected_shards)} shards.", flush=True)

    # Stratum quotas: 8 strata (gender x age_bracket) -> 30 per stratum = 240 total
    brackets = ["18-30", "31-45", "46-60", "60+"]
    genders = ["female", "male"]
    per_stratum_cap = TARGET_TOTAL // (len(genders) * len(brackets))  # 30
    stratum_counts: dict[tuple[str, str], int] = defaultdict(int)
    lang_counts: dict[str, int] = defaultdict(int)

    candidates: list[dict] = []
    seen_speakers: set[str] = set()

    for shard_idx, shard_rel in enumerate(selected_shards):
        print(f"[{shard_idx + 1}/{len(selected_shards)}] Downloading {shard_rel}...", flush=True)
        local_parquet = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=shard_rel,
                repo_type="dataset",
                cache_dir=str(CACHE_DIR),
            )
        )
        try:
            table = pq.read_table(local_parquet)
            rows = table.to_pylist()
            random.shuffle(rows)

            # Prefer rarer languages in this shard first to maximize accent diversity
            rows.sort(key=lambda r: lang_counts.get(str(r.get("native_language", "")).lower(), 0))

            for row in rows:
                speaker_id = str(row.get("speakerid") or row.get("filename") or "").strip()
                if not speaker_id or speaker_id in seen_speakers:
                    continue
                gender = map_gender(row.get("sex"))
                bracket = map_age_bracket(row.get("age"))
                if not gender or not bracket:
                    continue

                key = (gender, bracket)
                # Allow slight overflow in younger brackets if 60+ is sparse
                if stratum_counts[key] >= per_stratum_cap + 6:
                    continue

                stem = f"{speaker_id}_{Path(str(row.get('filename', speaker_id))).stem}"
                clean_wav = CLEAN_DIR / f"{stem}.wav"
                degraded_wav = DEGRADED_DIR / f"{stem}.wav"

                if not save_audio_to_clean_wav(row.get("audio"), clean_wav):
                    continue
                make_degraded_wav(clean_wav, degraded_wav, rng)

                seen_speakers.add(speaker_id)
                stratum_counts[key] += 1
                lang = str(row.get("native_language", "unknown")).strip().lower()
                lang_counts[lang] += 1

                candidates.append(
                    {
                        "speaker_id": speaker_id,
                        "filename": row.get("filename", ""),
                        "gender": gender,
                        "age": int(round(float(row["age"]))),
                        "age_bracket": bracket,
                        "native_language": lang,
                        "country": str(row.get("country", "")).strip().lower(),
                        "clean_path": str(clean_wav.as_posix()),
                        "degraded_path": str(degraded_wav.as_posix()),
                    }
                )
        finally:
            # Remove downloaded shard + blob target from cache to keep disk usage small
            try:
                resolved = local_parquet.resolve()
                local_parquet.unlink(missing_ok=True)
                if resolved.exists() and resolved != local_parquet:
                    resolved.unlink(missing_ok=True)
            except OSError:
                pass

        print(
            f"  Collected {len(candidates)} clips so far across {len(lang_counts)} languages.",
            flush=True,
        )

    # Rebalance to exact TARGET_TOTAL (50/50 gender) if we collected more than TARGET_TOTAL
    females = [c for c in candidates if c["gender"] == "female"]
    males = [c for c in candidates if c["gender"] == "male"]
    half = min(TARGET_TOTAL // 2, len(females), len(males))
    random.shuffle(females)
    random.shuffle(males)
    final_rows = females[:half] + males[:half]
    final_paths = {r["clean_path"] for r in final_rows}

    # Remove unused extra wav files if we trimmed
    for row in candidates:
        if row["clean_path"] not in final_paths:
            Path(row["clean_path"]).unlink(missing_ok=True)
            Path(row["degraded_path"]).unlink(missing_ok=True)

    final_rows.sort(key=lambda r: (r["gender"], r["age_bracket"], r["speaker_id"]))
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "speaker_id",
                "filename",
                "gender",
                "age",
                "age_bracket",
                "native_language",
                "country",
                "clean_path",
                "degraded_path",
            ],
        )
        writer.writeheader()
        writer.writerows(final_rows)

    print(f"Done! Saved {len(final_rows)} paired clips to {OUT_DIR}/ and {MANIFEST_PATH}.", flush=True)
    for g in genders:
        for b in brackets:
            cnt = sum(1 for r in final_rows if r["gender"] == g and r["age_bracket"] == b)
            print(f"  {g:6s} | {b:5s} : {cnt}", flush=True)


if __name__ == "__main__":
    main()
