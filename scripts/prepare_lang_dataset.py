"""Prepare a 240-speaker stratified Language ID eval set from regisss/common_language.

Downloads the 2 test Parquet shards (~790 MB total) into the temp cache,
selects 15 unique speakers across 16 diverse major languages (240 clips total),
exports 16 kHz mono WAVs (clean + 8 kHz noisy telephony degraded variants),
writes eval_lang_data/manifest.csv, and cleans up the Parquet shards.
"""
from __future__ import annotations

import csv
import io
import random
import subprocess
import tempfile
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ID = "regisss/common_language"
CACHE_DIR = Path("C:/Users/taha/.gemini/tmp/voice-attribute-assessment/hf_cache")
OUT_DIR = Path("eval_lang_data")
CLEAN_DIR = OUT_DIR / "clean"
DEGRADED_DIR = OUT_DIR / "degraded"
MANIFEST_PATH = OUT_DIR / "manifest.csv"

SEED = 42
SAMPLE_RATE = 16000
MAX_SECONDS = 5
PER_LANG_CAP = 15

# CommonLanguage ClassLabel order (0..44)
ID_TO_NAME = [
    "Arabic", "Basque", "Breton", "Catalan", "Chinese_China", "Chinese_Hongkong",
    "Chinese_Taiwan", "Chuvash", "Czech", "Dhivehi", "Dutch", "English",
    "Esperanto", "Estonian", "French", "Frisian", "Georgian", "German",
    "Greek", "Hakha_Chin", "Indonesian", "Interlingua", "Italian", "Japanese",
    "Kabyle", "Kinyarwanda", "Kyrgyz", "Latvian", "Maltese", "Mangolian",
    "Persian", "Polish", "Portuguese", "Romanian", "Romansh_Sursilvan", "Russian",
    "Sakha", "Slovenian", "Spanish", "Swedish", "Tamil", "Tatar",
    "Turkish", "Ukranian", "Welsh",
]

# 16 diverse major languages -> standard ISO 639-1 codes
TARGET_LANGS: dict[str, str] = {
    "Arabic": "ar",
    "Chinese_China": "zh",
    "Dutch": "nl",
    "English": "en",
    "French": "fr",
    "German": "de",
    "Indonesian": "id",
    "Italian": "it",
    "Japanese": "ja",
    "Persian": "fa",
    "Polish": "pl",
    "Portuguese": "pt",
    "Russian": "ru",
    "Spanish": "es",
    "Tamil": "ta",
    "Turkish": "tr",
}


def save_audio_to_clean_wav(audio_cell: object, out_wav: Path) -> bool:
    if not isinstance(audio_cell, dict):
        return False

    arr = audio_cell.get("array")
    sr = audio_cell.get("sampling_rate")
    if arr is not None and sr:
        samples = np.asarray(arr, dtype=np.float32)
        if samples.ndim > 1:
            samples = np.mean(samples, axis=-1, dtype=np.float32)
        sr_int = int(sr)
        if len(samples) < int(1.8 * sr_int):
            return False
        clip = samples[: int(MAX_SECONDS * sr_int)]
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "f32le", "-ar", str(sr_int), "-ac", "1", "-i", "pipe:0",
            "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(out_wav),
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
                "ffmpeg", "-y", "-loglevel", "error",
                "-t", str(MAX_SECONDS), "-i", str(tmp_path),
                "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(out_wav),
            ]
            res = subprocess.run(cmd, capture_output=True)
            return res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size >= 16000
        finally:
            tmp_path.unlink(missing_ok=True)
    return False


def make_degraded_wav(clean_wav: Path, degraded_wav: Path, rng: np.random.Generator) -> None:
    with wave.open(str(clean_wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    freqs = np.fft.rfftfreq(len(samples), d=1.0 / SAMPLE_RATE)
    spec = np.fft.rfft(samples)
    spec[(freqs < 300.0) | (freqs > 3400.0)] = 0.0
    bandlimited = np.fft.irfft(spec, n=len(samples)).astype(np.float32)

    sig_rms = float(np.sqrt(np.mean(bandlimited**2)) + 1e-8)
    noise_rms = sig_rms / (10.0 ** (12.0 / 20.0))
    noise = rng.normal(0.0, noise_rms, size=len(bandlimited)).astype(np.float32)
    pcm = (np.clip(bandlimited + noise, -0.99, 0.99) * 32767.0).astype(np.int16)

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

    shards = [
        "data/test-00000-of-00002.parquet",
        "data/test-00001-of-00002.parquet",
    ]

    lang_counts: dict[str, int] = defaultdict(int)
    seen_clients: set[str] = set()
    rows_out: list[dict] = []

    for idx, shard_rel in enumerate(shards, 1):
        print(f"[{idx}/{len(shards)}] Downloading {shard_rel}...", flush=True)
        local_pq = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=shard_rel,
                repo_type="dataset",
                cache_dir=str(CACHE_DIR),
            )
        )
        try:
            table = pq.read_table(local_pq)
            rows = table.to_pylist()
            random.shuffle(rows)

            for row in rows:
                raw_lang = row.get("language")
                if isinstance(raw_lang, int) and 0 <= raw_lang < len(ID_TO_NAME):
                    lang_name = ID_TO_NAME[raw_lang]
                else:
                    lang_name = str(raw_lang)
                iso = TARGET_LANGS.get(lang_name)
                if not iso or lang_counts[iso] >= PER_LANG_CAP:
                    continue

                client_id = str(row.get("client_id") or "").strip()
                if client_id and client_id in seen_clients:
                    continue

                stem = f"{iso}_{lang_counts[iso]:02d}"
                clean_wav = CLEAN_DIR / f"{stem}.wav"
                degraded_wav = DEGRADED_DIR / f"{stem}.wav"
                if not save_audio_to_clean_wav(row.get("audio"), clean_wav):
                    continue
                make_degraded_wav(clean_wav, degraded_wav, rng)

                if client_id:
                    seen_clients.add(client_id)
                lang_counts[iso] += 1
                rows_out.append(
                    {
                        "clip_id": stem,
                        "language_iso": iso,
                        "language_name": lang_name,
                        "client_id": client_id,
                        "clean_path": str(clean_wav.as_posix()),
                        "degraded_path": str(degraded_wav.as_posix()),
                    }
                )
        finally:
            try:
                resolved = local_pq.resolve()
                local_pq.unlink(missing_ok=True)
                if resolved.exists() and resolved != local_pq:
                    resolved.unlink(missing_ok=True)
            except OSError:
                pass
        print(f"  Collected {len(rows_out)} clips across {len(lang_counts)} languages.", flush=True)

    rows_out.sort(key=lambda r: (r["language_iso"], r["clip_id"]))
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["clip_id", "language_iso", "language_name", "client_id", "clean_path", "degraded_path"],
        )
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Done! Saved {len(rows_out)} clips to {OUT_DIR}/ and {MANIFEST_PATH}.", flush=True)
    for iso in sorted(lang_counts):
        print(f"  {iso}: {lang_counts[iso]}", flush=True)


if __name__ == "__main__":
    main()
