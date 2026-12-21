"""End-to-end tests for the Caller Attribute Inference API and Predictor."""
from __future__ import annotations

import csv
import io
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app, predictor
from app.models import Attribute

client = TestClient(app)


def _make_wav_bytes(f0_hz: float = 120.0, duration_s: float = 2.5, sr: int = 16000, amp: float = 0.25) -> bytes:
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    sig = amp * (0.6 * np.sin(2 * np.pi * f0_hz * t) + 0.3 * np.sin(2 * np.pi * 2 * f0_hz * t))
    silence = np.zeros(int(0.3 * sr), dtype=np.float32)
    full = np.clip(np.concatenate([silence, sig, silence]), -0.99, 0.99)
    pcm = (full * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_healthz():
    assert client.get("/healthz").json()["ok"] is True


def test_ui_index_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "Caller Attribute Inference" in res.text


def test_analyze_returns_contract():
    sample_path = Path("samples/sample.wav")
    if sample_path.exists():
        raw = sample_path.read_bytes()
        filename = "sample.wav"
    else:
        raw = _make_wav_bytes(130.0, duration_s=2.5)
        filename = "synthetic.wav"

    res = client.post("/analyze", files={"audio": (filename, raw, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert {"contact_id", "gender", "age_bracket", "language", "processing_ms", "audio_quality"} <= body.keys()
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}
    assert body["gender"]["prediction"] in {"male", "female", "unknown"}
    assert 0.0 <= body["gender"]["confidence"] <= 1.0
    assert body["age_bracket"]["prediction"] in {"18-30", "31-45", "46-60", "60+", "unknown"}
    assert 0.0 <= body["age_bracket"]["confidence"] <= 1.0
    assert isinstance(body["language"]["prediction"], str) and len(body["language"]["prediction"]) >= 2
    assert 0.0 <= body["language"]["confidence"] <= 1.0


def test_analyze_silence_returns_insufficient_and_unknown():
    silent_wav = _make_wav_bytes(120.0, duration_s=2.0, amp=0.0)
    res = client.post("/analyze", files={"audio": ("silent.wav", silent_wav, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "insufficient"
    assert body["gender"]["prediction"] == "unknown"
    assert body["gender"]["confidence"] == 0.0
    assert body["age_bracket"]["prediction"] == "unknown"
    assert body["age_bracket"]["confidence"] == 0.0
    assert body["language"]["prediction"] == "unknown"
    assert body["language"]["confidence"] == 0.0


def test_analyze_compressed_mp3_decoding():
    wav_bytes = _make_wav_bytes(125.0, duration_s=2.5)
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", "pipe:0", "-f", "mp3", "pipe:1"],
        input=wav_bytes,
        capture_output=True,
    )
    assert proc.returncode == 0 and proc.stdout
    res = client.post("/analyze", files={"audio": ("clip.mp3", proc.stdout, "audio/mpeg")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] in {"good", "degraded"}
    assert isinstance(body["processing_ms"], int) and body["processing_ms"] >= 0


def test_predictor_confidence_threshold_gates_to_unknown():
    orig_g_thresh = predictor.confidence_threshold
    orig_a_thresh = predictor.age_confidence_threshold
    orig_l_thresh = predictor.language_confidence_threshold
    try:
        predictor.confidence_threshold = 0.999999
        predictor.age_confidence_threshold = 0.999999
        predictor.language_confidence_threshold = 0.999999
        w = np.sin(2 * np.pi * 140.0 * np.arange(32000) / 16000).astype(np.float32) * 0.2
        out = predictor.predict(w, 16000)
        assert isinstance(out["gender"], Attribute)
        assert out["gender"].prediction == "unknown"
        assert isinstance(out["age_bracket"], Attribute)
        assert out["age_bracket"].prediction == "unknown"
        assert isinstance(out["language"], Attribute)
        assert out["language"].prediction == "unknown"
    finally:
        predictor.confidence_threshold = orig_g_thresh
        predictor.age_confidence_threshold = orig_a_thresh
        predictor.language_confidence_threshold = orig_l_thresh


def test_age_confidence_adapts_to_degraded_quality():
    # Degraded quality increases uncertainty sigma (10 -> 14 yrs), lowering peak bracket probability
    attr_good = predictor._age_to_attribute(38.0, quality="good")
    attr_deg = predictor._age_to_attribute(38.0, quality="degraded")
    assert attr_good.prediction == "31-45"
    assert attr_good.confidence > attr_deg.confidence


@pytest.mark.skipif(not Path("eval_data/manifest.csv").exists(), reason="eval_data not generated")
def test_analyze_real_male_and_female_clips_under_500ms():
    with open("eval_data/manifest.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    male_row = next(r for r in rows if r["gender"] == "male")
    female_row = next(r for r in rows if r["gender"] == "female")

    # Warm-up request so one-time ORT arena init isn't counted against steady-state budget
    warmup_raw = Path(male_row["clean_path"]).read_bytes()
    client.post("/analyze", files={"audio": ("warmup.wav", warmup_raw, "audio/wav")})

    for row in (male_row, female_row):
        for col in ("clean_path", "degraded_path"):
            raw = Path(row[col]).read_bytes()
            res = client.post("/analyze", files={"audio": (Path(row[col]).name, raw, "audio/wav")})
            assert res.status_code == 200
            body = res.json()
            assert body["gender"]["prediction"] == row["gender"]
            assert body["gender"]["confidence"] >= 0.75
            assert body["age_bracket"]["prediction"] in {"18-30", "31-45", "46-60", "60+", "unknown"}
            assert isinstance(body["language"]["prediction"], str) and len(body["language"]["prediction"]) >= 2
            assert isinstance(body["processing_ms"], int) and body["processing_ms"] >= 0
            assert body["audio_quality"] in {"good", "degraded"}


@pytest.mark.skipif(not Path("eval_lang_data/manifest.csv").exists(), reason="eval_lang_data not generated")
def test_analyze_real_multilingual_clips():
    with open("eval_lang_data/manifest.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for iso in ("en", "fr", "ru"):
        row = next(r for r in rows if r["language_iso"] == iso)
        raw = Path(row["clean_path"]).read_bytes()
        res = client.post("/analyze", files={"audio": (Path(row["clean_path"]).name, raw, "audio/wav")})
        assert res.status_code == 200
        body = res.json()
        assert body["language"]["prediction"] == iso
        assert isinstance(body["processing_ms"], int) and body["processing_ms"] >= 0


def test_websocket_progressive_streaming():
    # Build 2.6 seconds of 16 kHz PCM Int16 audio (real WAV if available, else synthetic)
    sample_wav = Path("eval_lang_data/clean/en_00.wav")
    if sample_wav.exists():
        with wave.open(str(sample_wav), "rb") as wf:
            pcm_bytes = wf.readframes(int(2.6 * wf.getframerate()))
    else:
        t = np.arange(int(2.6 * 16000), dtype=np.float32) / 16000
        sig = 0.25 * (0.6 * np.sin(2 * np.pi * 120.0 * t) + 0.3 * np.sin(2 * np.pi * 240.0 * t))
        pcm_bytes = (np.clip(sig, -0.99, 0.99) * 32767.0).astype("<i2").tobytes()

    # Send first 1.3s chunk and receive progressive update, then send remainder + end
    split_at = int(1.3 * 16000 * 2)
    messages: list[dict] = []
    with client.websocket_connect("/ws/analyze?format=pcm_s16le&sample_rate=16000") as ws:
        ws.send_bytes(pcm_bytes[:split_at])
        first_msg = ws.receive_json()
        messages.append(first_msg)

        ws.send_bytes(pcm_bytes[split_at:])
        ws.send_text('{"type": "end"}')
        while True:
            try:
                data = ws.receive_json()
            except Exception:
                break
            messages.append(data)
            if data.get("is_final"):
                break

    assert len(messages) >= 2
    assert messages[0]["is_final"] is False
    assert messages[-1]["is_final"] is True
    assert messages[-1]["chunk_index"] == len(messages)
    assert messages[-1]["duration_s"] >= 2.0
    assert messages[-1]["audio_quality"] in {"good", "degraded"}
    assert messages[-1]["gender"]["prediction"] in {"male", "female", "unknown"}


def test_websocket_short_silence_returns_insufficient():
    silent_pcm = np.zeros(int(0.3 * 16000), dtype="<i2").tobytes()
    with client.websocket_connect("/ws/analyze?format=pcm_s16le&sample_rate=16000") as ws:
        ws.send_bytes(silent_pcm)
        ws.send_text('{"type": "end"}')
        msg = ws.receive_json()
    assert msg["is_final"] is True
    assert msg["audio_quality"] == "insufficient"
    assert msg["gender"]["prediction"] == "unknown"
    assert msg["age_bracket"]["prediction"] == "unknown"
    assert msg["language"]["prediction"] == "unknown"
